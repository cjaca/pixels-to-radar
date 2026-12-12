"""Benchmark YOLO26 models on a real camera frame.

Usage:
  .venv/bin/python -m tools.benchmark_models [/path/to/frame.jpg]

Measures track() latency (MPS), detection count, and estimated throughput.
"""
from __future__ import annotations

import statistics
import sys
import time

import cv2
import yaml

from speedcam.detector import VehicleDetector

MODELS = ["yolo26n.pt", "yolo26s.pt", "yolo26m.pt", "yolo26l.pt", "yolo26x.pt"]
IMGSZ = [640, 768, 960]
WARMUP = 2
RUNS = 8
INPUT_WIDTH = 960  # match production downscale before inference


def downscale(frame, max_w: int):
    h, w = frame.shape[:2]
    if max_w <= 0 or w <= max_w:
        return frame
    scale = max_w / w
    return cv2.resize(frame, (max_w, int(h * scale)), interpolation=cv2.INTER_LINEAR)


def bench_one(det: VehicleDetector, frame) -> tuple[float, int]:
    for _ in range(WARMUP):
        det.track(frame)
    times: list[float] = []
    last_n = 0
    for _ in range(RUNS):
        t0 = time.perf_counter()
        tracks = det.track(frame)
        times.append((time.perf_counter() - t0) * 1000)
        last_n = len(tracks)
    return statistics.median(times), last_n


def main() -> None:
    img_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/speedcam_bench.jpg"
    frame_full = cv2.imread(img_path)
    if frame_full is None:
        raise SystemExit(f"cannot read: {img_path}")

    with open("config.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    d = cfg["detection"]

    device = d.get("device", "auto")
    if device == "auto":
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"

    frame = downscale(frame_full, INPUT_WIDTH)
    fh, fw = frame.shape[:2]
    print(f"Frame: {img_path} ({frame_full.shape[1]}x{frame_full.shape[0]})")
    print(f"Inference input: {fw}x{fh} (input_width={INPUT_WIDTH})")
    print(f"Device: {device}, warmup={WARMUP}, runs={RUNS}")
    print()
    print(f"{'model':<14} {'imgsz':>5} {'track ms':>9} {'est FPS':>8} {'dets':>5}")
    print("-" * 48)

    rows: list[tuple[str, int, float, int]] = []
    for model in MODELS:
        for imgsz in IMGSZ:
            det = VehicleDetector(
                model_path=model,
                device=device,
                confidence=d["confidence"],
                imgsz=imgsz,
                vehicle_classes=d["vehicle_classes"],
                tracker_cfg=cfg["tracker"]["config"],
                tiling={"enabled": False},
            )
            try:
                ms, n = bench_one(det, frame)
            except Exception as exc:
                print(f"{model:<14} {imgsz:>5}  ERROR: {exc}")
                continue
            est_fps = 1000.0 / ms if ms > 0 else 0
            rows.append((model, imgsz, ms, n))
            print(f"{model:<14} {imgsz:>5} {ms:>8.1f} {est_fps:>7.1f} {n:>5}")

    if not rows:
        return

    baseline = next((r for r in rows if r[0] == "yolo26l.pt" and r[1] == 960), rows[-1])
    b_ms = baseline[2]
    print()
    print(f"Baseline (current-ish): {baseline[0]} @ imgsz {baseline[1]} = {b_ms:.1f} ms")
    print()
    print("Relative GPU work (track ms vs baseline):")
    for model, imgsz, ms, n in sorted(rows, key=lambda r: r[2]):
        rel = ms / b_ms * 100
        print(f"  {model:<14} imgsz {imgsz:<4} {ms:>6.1f} ms  ({rel:>5.0f}% GPU)  dets={n}")


if __name__ == "__main__":
    main()
