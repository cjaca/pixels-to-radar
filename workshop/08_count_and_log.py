"""Step 8 — the complete mini speed camera: region of interest, counting line, CSV log.

    python 08_count_and_log.py ../sample/cam_20261205_114028.mp4 calibration_lens.json \\
        --roi 0,1000,3840,2160 --line 1439,1132,827,1594 --csv passes.csv

New compared to step 7:
  * ROI crop (x1,y1,x2,y2): YOLO only sees the road. A 4K frame squeezed into 1280 px
    makes far cars tiny; the crop keeps more pixels per car for the same cost.
  * counting line: when the ground point crosses it, the car is counted ONCE and its
    speed at that moment is written to the CSV (time, id, class, direction, km/h).
  * end-of-run summary + "constant speed test": a car driving straight should have the
    same speed at the beginning and at the end of its pass. A big systematic difference
    means the calibration is wrong in part of the picture (no radar needed!).
"""
import csv
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO

from calib import Calibration, speed_kmh
from wsio import Output, base_args, frame_time, label, open_source


def side(p, a, b) -> float:
    """Sign tells on which side of the line a->b the point p is."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


ap = base_args(__doc__.splitlines()[0])
ap.add_argument("calibration")
ap.add_argument("--model", default="yolo26s.pt")
ap.add_argument("--imgsz", type=int, default=1920)
ap.add_argument("--roi", help="x1,y1,x2,y2 crop in pixels (default: whole frame)")
ap.add_argument("--line", required=True, help="u1,v1,u2,v2 counting line in pixels")
ap.add_argument("--csv", default="passes.csv")
ap.add_argument("--window", type=float, default=0.7)
args = ap.parse_args()

cal = Calibration.load(args.calibration)
la, lb = np.array(args.line.split(","), float).reshape(2, 2)
model = YOLO(args.model)
cap = open_source(args.source)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
rx1, ry1, rx2, ry2 = (int(v) for v in args.roi.split(",")) if args.roi else (0, 0, W, H)
out = Output(args.out, cap.get(cv2.CAP_PROP_FPS) or 30, args.display_width)

history = defaultdict(lambda: deque(maxlen=300))
last_side, counted, speeds_along = {}, set(), defaultdict(list)
log = csv.writer(open(args.csv, "w", newline=""))
log.writerow(["time_s", "track_id", "class", "direction", "speed_kmh"])
n = 0
while True:
    ok, frame = cap.read()
    if not ok or (args.max_frames and n >= args.max_frames):
        break
    t = frame_time(cap, args.source, n)
    n += 1
    crop = frame[ry1:ry2, rx1:rx2]
    res = model.track(crop, persist=True, imgsz=args.imgsz, conf=0.1,
                      classes=[2, 3, 5, 7], verbose=False)[0]
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 255, 0), 2)
    cv2.line(frame, tuple(la.astype(int)), tuple(lb.astype(int)), (255, 0, 255), 4)
    if res.boxes.id is not None:
        boxes = res.boxes.xyxy.cpu().numpy() + [rx1, ry1, rx1, ry1]  # back to full frame
        ids = res.boxes.id.int().tolist()
        classes = [res.names[c] for c in res.boxes.cls.int().tolist()]
        ground = np.column_stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
        world = cal.to_world(ground)
        for box, tid, cls, g, (wx, wy) in zip(boxes, ids, classes, ground, world):
            h = history[tid]
            h.append((t, wx, wy))
            recent = [p for p in h if p[0] >= t - args.window]
            v = speed_kmh([p[0] for p in recent], [(p[1], p[2]) for p in recent])
            if v is not None:
                speeds_along[tid].append(v)
            s = np.sign(side(g, la, lb))
            if tid in last_side and s != last_side[tid] and s != 0 and tid not in counted:
                counted.add(tid)
                direction = "A->B" if s > 0 else "B->A"
                log.writerow([round(t, 2), tid, cls, direction, None if v is None else round(v, 1)])
                print(f"t={t:7.2f}s  #{tid:<4} {cls:10s} {direction}  "
                      f"{'?' if v is None else f'{v:.0f}'} km/h")
            last_side[tid] = s
            x1, y1, x2, y2 = box.astype(int)
            col = (0, 0, 255) if tid in counted else (0, 220, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3)
            if v is not None:
                label(frame, f"{v:.0f}", (x1, y1 - 10), col, scale=0.7)
    label(frame, f"count {len(counted)}", (30, 110), (255, 0, 255), scale=1.0)
    if not out.write(frame):
        break
out.close()

# ---- constant speed test
rows = []
for tid, sp in speeds_along.items():
    if len(sp) >= 30:  # ~1 s of estimates
        k = max(3, len(sp) // 5)
        start, end = np.median(sp[:k]), np.median(sp[-k:])
        rows.append((tid, start, end, (end - start) / np.median(sp)))
print(f"\n{len(counted)} vehicles counted -> {args.csv}")
if rows:
    diff = np.array([r[3] for r in rows])
    print(f"constant speed test on {len(rows)} long tracks: end vs start "
          f"{100 * diff.mean():+.1f} % on average (|diff| {100 * np.abs(diff).mean():.1f} %)."
          "\nClose to 0 % = calibration consistent across the picture.")
