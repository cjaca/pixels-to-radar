"""Constant-speed test: checks the calibration on a recording, without a radar.

The idea: a car driving straight through the frame has an almost CONSTANT speed
over 2-3 seconds. If the calibration is good, the speed computed at the start, in
the middle and at the end of the pass comes out the same. If it is bad (for example
a homography without a lens model), the car "speeds up" or "brakes" depending on
where it is in the frame.

The script:
  1. runs the clip through the same detector and tracker as the app (ROI crop),
  2. saves the trajectories (the point that touches the road, in pixels + time) to JSON,
  3. for each calibration (config.yaml and, with --compare, other files) computes
     the speed in short windows along the trajectory and gives the spread
     (the coefficient of variation). The smaller it is, the better the calibration.

    python -m tools.replay_speeds data/bench/clip4k.mp4
    python -m tools.replay_speeds data/bench/clip4k.mp4 --compare config.yaml.bak
    python -m tools.replay_speeds --tracks tracks.json --compare old.yaml   # no detection
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import yaml

from speedcam.speed import SpeedEstimator


def estimator_from(path: str) -> SpeedEstimator:
    cfg = yaml.safe_load(open(path, encoding="utf-8")) or {}
    cal = (cfg.get("speed") or {}).get("calibration") or {}
    return SpeedEstimator(
        cal.get("image_points"), cal.get("world_points"),
        world_crs=cal.get("world_crs", "meters"), lens=cal.get("lens"),
    )


def extract_tracks(clip: str, config: str, max_frames: int = 0) -> dict:
    from speedcam.detector import VehicleDetector
    from tools.bench_platform import roi_crop_rect

    cfg = yaml.safe_load(open(config, encoding="utf-8")) or {}
    det_cfg = cfg.get("detection") or {}
    det = VehicleDetector(
        model_path=det_cfg.get("model", "yolo26l.pt"),
        device=det_cfg.get("device", "auto"),
        confidence=det_cfg.get("confidence", 0.25),
        imgsz=det_cfg.get("imgsz", 640),
        vehicle_classes=det_cfg.get("vehicle_classes", [2, 3, 5, 7]),
        tracker_cfg=(cfg.get("tracker") or {}).get("config", "bytetrack.yaml"),
        tiling=None,
    )
    roi = (cfg.get("roi") or {}).get("polygon")
    poly = np.array(roi, np.float32) if roi and len(roi) >= 3 else None
    cap = cv2.VideoCapture(clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracks: dict[str, list] = {}
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = roi_crop_rect(roi, w, h)
        for t in det.track(np.ascontiguousarray(frame[y1:y2, x1:x2])):
            gx, gy = t.ground_point
            gx, gy = gx + x1, gy + y1
            if poly is not None and cv2.pointPolygonTest(poly, (gx, gy), False) < 0:
                continue
            tracks.setdefault(str(t.track_id), []).append(
                [round(i / fps, 4), round(gx, 1), round(gy, 1), t.cls_name]
            )
        i += 1
    cap.release()
    return {"clip": clip, "fps": fps, "frames": i, "backend": det.backend, "tracks": tracks}


def window_speeds(est: SpeedEstimator, pts: list, win_s: float) -> list[float]:
    """Speeds [km/h] from consecutive, non-overlapping windows of length win_s."""
    t = np.array([p[0] for p in pts])
    w = est.to_world([[p[1], p[2]] for p in pts])
    out, start = [], 0
    while start < len(t):
        end = np.searchsorted(t, t[start] + win_s)
        if end - start >= 4 and t[end - 1] - t[start] >= 0.8 * win_s:
            tt = t[start:end] - t[start:end].mean()
            vx = np.dot(tt, w[start:end, 0] - w[start:end, 0].mean()) / np.dot(tt, tt)
            vy = np.dot(tt, w[start:end, 1] - w[start:end, 1].mean()) / np.dot(tt, tt)
            out.append(float(np.hypot(vx, vy) * 3.6))
        start = end
    return out


def evaluate(data: dict, configs: list[str], win_s: float, min_kmh: float) -> None:
    ests = {c: estimator_from(c) for c in configs}
    rows = {c: [] for c in configs}
    for tid, pts in data["tracks"].items():
        if len(pts) < 10 or pts[-1][0] - pts[0][0] < 3 * win_s:
            continue
        per = {c: window_speeds(e, pts, win_s) for c, e in ests.items()}
        ref = per[configs[0]]
        if len(ref) < 3 or np.median(ref) < min_kmh:
            continue
        for c, sp in per.items():
            sp = np.array(sp)
            # spread along the pass: standard deviation / median
            rows[c].append((tid, float(np.median(sp)), float(sp.std() / np.median(sp)),
                            float((sp[-1] - sp[0]) / np.median(sp))))
    n = len(rows[configs[0]])
    print(f"passes evaluated: {n} (window {win_s} s, at least 3 windows, median at least {min_kmh} km/h)")
    if not n:
        return
    for c in configs:
        r = np.array([x[1:] for x in rows[c]])
        print(f"  {c:34s} spread along the pass: mean {100 * r[:, 1].mean():4.1f}%  "
              f"median {100 * np.median(r[:, 1]):4.1f}%   "
              f"end-start: mean {100 * np.abs(r[:, 2]).mean():4.1f}%   "
              f"median speed {np.median(r[:, 0]):.0f} km/h")
    print("single passes [median km/h / spread %]:")
    for k in range(n):
        print("  #" + rows[configs[0]][k][0].ljust(5),
              "  ".join(f"{rows[c][k][1]:5.1f} / {100 * rows[c][k][2]:4.1f}%" for c in configs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clip", nargs="?")
    ap.add_argument("-c", "--config", default="config.yaml")
    ap.add_argument("--compare", nargs="*", default=[], help="other config files to compare")
    ap.add_argument("--tracks", help="ready trajectories (JSON) instead of detection")
    ap.add_argument("--save", default="data/bench/tracks.json")
    ap.add_argument("--window", type=float, default=0.5, help="window for measuring speed [s]")
    ap.add_argument("--min-kmh", type=float, default=15.0)
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    if args.tracks:
        data = json.load(open(args.tracks, encoding="utf-8"))
    else:
        if not args.clip:
            raise SystemExit("Give a clip or --tracks")
        data = extract_tracks(args.clip, args.config, args.max_frames)
        json.dump(data, open(args.save, "w", encoding="utf-8"))
        print(f"{data['frames']} frames, {len(data['tracks'])} trajectories "
              f"({data['backend']}) -> {args.save}")
    evaluate(data, [args.config, *args.compare], args.window, args.min_kmh)


if __name__ == "__main__":
    main()
