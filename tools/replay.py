"""Measures a recording frame by frame, through the same steps as the live app.

    python -m tools.replay sample/cam_20261205_114028.mp4
    python -m tools.replay my_video.mp4 --out result.json --seconds 60

No frame is skipped, however slow the computer is, so this is the way to check speeds
on a laptop without a graphics card. Steps: crop to the road -> shrink -> grey when dark ->
model -> road area filter -> GroundTracker -> SpeedEstimator -> LineCounter.
All settings come from config.yaml. Prints every car that crosses the counting line.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from speedcam.config import Config
from speedcam.counter import LineCounter
from speedcam.detector import VehicleDetector
from speedcam.ground_tracker import GroundTracker
from speedcam.speed import SpeedEstimator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def is_dark(img: np.ndarray, threshold: float) -> bool:
    small = np.ascontiguousarray(img[::8, ::8])
    return float(np.mean(cv2.mean(small)[:3])) < threshold


def grey(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def replay(video: str, cfg: Config, max_seconds: float = 0.0) -> dict:
    from ultralytics import YOLO

    weights = os.path.join(ROOT, "weights", cfg.get("detection.model"))
    model = YOLO(weights if os.path.isfile(weights) else cfg.get("detection.model"), task="detect")
    device = cfg.get("detection.device")
    size = int(cfg.get("detection.imgsz", 1536))
    dark_thr = float(cfg.get("detection.enhance.dark_threshold", 150))
    use_grey = bool(cfg.get("detection.enhance.grayscale", False))

    sp, cal = cfg.get("speed"), cfg.get("speed.calibration")
    speed = SpeedEstimator(
        image_points=cal.get("image_points"), world_points=cal.get("world_points"),
        smoothing_window=sp.get("smoothing_window", 8), min_track_seconds=sp.get("min_track_seconds", 0.35),
        max_speed_kmh=sp.get("max_speed_kmh", 200), world_crs=cal.get("world_crs", "meters"),
        min_move_m=sp.get("min_move_m", 1.0), ema_alpha=sp.get("ema_alpha", 0.35), lens=cal.get("lens"))
    if not speed.calibrated:
        raise SystemExit("No map points in config.yaml (speed.calibration): nothing to measure with.")
    ground = GroundTracker(speed.to_world, **(cfg.get("tracker.ground") or {}))
    counter = LineCounter(line=cfg.get("counting.line"),
                          forget_after_seconds=cfg.get("counting.forget_after_seconds", 5))

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {video}")
    speeds: dict[int, float] = {}
    kinds: dict[int, Counter] = defaultdict(Counter)
    half = VehicleDetector._fp16_kwargs(device != "cpu")  # 16-bit numbers on a graphics card
    crossings, frames, pts, wall0 = [], 0, 0.0, time.time()
    roi = box = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if max_seconds and pts > max_seconds:
            break
        h, w = frame.shape[:2]
        if box is None:  # the app's crop: the road area plus 2 %, cut to the picture
            poly = cfg.get("roi.polygon") or [[0, 0], [w, 0], [w, h], [0, h]]
            roi = np.array(poly, np.int32).reshape(-1, 1, 2)
            x, y, bw, bh = cv2.boundingRect(roi)
            pad = max(8, int(0.02 * max(bw, bh)))
            box = (max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad))
        x1, y1, x2, y2 = box
        crop = frame[y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        r = min(size / ch, size / cw)
        nw, nh = max(1, round(cw * r)), max(1, round(ch * r))
        small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if use_grey and is_dark(small, dark_thr):
            small = grey(small)
        b = model.predict(small, imgsz=[(nh + 31) // 32 * 32, (nw + 31) // 32 * 32],
                          classes=list(cfg.get("detection.vehicle_classes")),
                          conf=float(cfg.get("detection.confidence", 0.05)),
                          device=device, verbose=False, **half)[0].boxes
        xyxy = b.xyxy.cpu().numpy().astype(np.float64)
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]] * (cw / nw) + x1
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]] * (ch / nh) + y1
        on_road = np.array([cv2.pointPolygonTest(roi, (float((q[0] + q[2]) / 2), float(q[3])), False) >= 0
                            for q in xyxy], dtype=bool)
        conf = b.conf.cpu().numpy().astype(np.float64)
        cls = b.cls.cpu().numpy().astype(np.float64)
        frames += 1
        for tid, bb, _conf, k in ground.update(xyxy[on_road], conf[on_road], cls[on_road], pts):
            tid = int(tid)
            kinds[tid][str(model.names.get(int(k), k))] += 1
            gx, gy = float(bb[0] + bb[2]) / 2.0, float(bb[3])  # where the car touches the road
            s = speed.update(tid, gx, gy, pts)
            if s is not None:
                speeds[tid] = s
            crossed, direction = counter.update(tid, gx, gy, pts)
            if crossed:
                crossings.append({"t": round(pts, 2), "id": tid, "kind": kinds[tid].most_common(1)[0][0],
                                  "direction": direction, "speed_kmh": speeds.get(tid)})
        speed.cleanup(pts)
        counter.cleanup(pts)
    cap.release()
    return {"video": os.path.basename(video), "frames": frames, "seconds": round(pts, 2),
            "frames_per_second": round(frames / max(time.time() - wall0, 1e-6), 1), "crossings": crossings}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video")
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this much video (0 = all)")
    ap.add_argument("--out", help="also write the result to this JSON file")
    args = ap.parse_args()

    res = replay(args.video, Config.load(args.config), args.seconds)
    labels = {"down": "outbound", "up": "inbound"}
    for c in res["crossings"]:
        v = f"{c['speed_kmh']:6.1f} km/h" if c["speed_kmh"] is not None else "     no speed"
        print(f"{c['t']:7.2f} s  {c['kind']:<10} {labels.get(c['direction'], c['direction'] or ''):<9} {v}")
    v = [c["speed_kmh"] for c in res["crossings"] if c["speed_kmh"] is not None]
    print(f"\n{res['frames']} frames ({res['seconds']} s of video) at {res['frames_per_second']} frames/s")
    print(f"{len(res['crossings'])} vehicles crossed the line, {len(res['crossings']) - len(v)} without a speed"
          + (f"; median {statistics.median(v):.1f} km/h, top {max(v):.1f} km/h" if v else ""))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
