"""Step 7 — speed = distance on the road / time.

    python 07_speed.py ../sample/cam_20261205_114028.mp4 calibration_lens.json --model yolo26s.pt

For every tracked car: ground point (bottom-centre of the box) -> metres with the
calibration from step 5/6 -> keep the last ~0.7 s of (time, x, y) -> fit a straight
line through those positions (least squares) -> slope = velocity.

Why not just "distance between the last two frames / frame time"?
  * the box jitters by a few pixels = tens of centimetres far away,
  * at 30 fps one frame is 33 ms: 20 cm of jitter = 22 km/h of fake speed!
A regression over ~20 positions averages the jitter out.

Time: for a FILE use frame_number / fps (exact, even if processing is slow);
for a LIVE stream use the capture time of each frame.
"""
from collections import defaultdict, deque

import cv2
from ultralytics import YOLO

from calib import Calibration, speed_kmh
from wsio import Output, base_args, frame_time, label, open_source

ap = base_args(__doc__.splitlines()[0])
ap.add_argument("calibration", help="JSON from step 5 or 6")
ap.add_argument("--model", default="yolo26s.pt")
ap.add_argument("--imgsz", type=int, default=1920)
ap.add_argument("--window", type=float, default=0.7, help="seconds of history per estimate")
args = ap.parse_args()

cal = Calibration.load(args.calibration)
model = YOLO(args.model)
cap = open_source(args.source)
out = Output(args.out, cap.get(cv2.CAP_PROP_FPS) or 30, args.display_width)
history = defaultdict(lambda: deque(maxlen=120))  # track id -> (t, x, y)
n = 0
while True:
    ok, frame = cap.read()
    if not ok or (args.max_frames and n >= args.max_frames):
        break
    t = frame_time(cap, args.source, n)
    n += 1
    res = model.track(frame, persist=True, imgsz=args.imgsz, conf=0.1,
                      classes=[2, 3, 5, 7], verbose=False)[0]
    if res.boxes.id is None:
        out.write(frame)
        continue
    boxes = res.boxes.xyxy.cpu().numpy()
    ids = res.boxes.id.int().tolist()
    ground = [((x1 + x2) / 2, y2) for x1, _, x2, y2 in boxes]
    world = cal.to_world(ground)  # all cars of this frame at once
    for (x1, y1, x2, y2), tid, (wx, wy) in zip(boxes, ids, world):
        h = history[tid]
        h.append((t, wx, wy))
        recent = [p for p in h if p[0] >= t - args.window]
        v = speed_kmh([p[0] for p in recent], [(p[1], p[2]) for p in recent])
        color = (0, 220, 0) if v is None or v < 60 else (0, 140, 255) if v < 80 else (0, 0, 255)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
        if v is not None:
            label(frame, f"{v:.0f} km/h", (int(x1), int(y1) - 10), color, scale=0.7)
    if not out.write(frame):
        break
out.close()
