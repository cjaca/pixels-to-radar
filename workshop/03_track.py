"""Step 3 — track vehicles across frames (same ID for the same car).

    python 03_track.py ../sample/cam_20261205_114028.mp4 --model yolo26s.pt

Speed needs the SAME car in several frames. ByteTrack links detections frame to frame
(motion prediction + box overlap, also keeps low-confidence boxes alive).

Which point of the box is "the car on the road"? The bottom-centre of the box —
roughly where the car touches the road. That point goes into the calibration later.
We draw its trail: it should be a smooth line along the lane.

ByteTrack needs only pixels, which is why it fits here: there is no calibration yet.
Once you have one (steps 5-6), fast cars at night track better on the map, in metres:
the full app does it with  tracker.type: ground  (speedcam/ground_tracker.py, README).

Also try: crop the frame to the road (region of interest) before YOLO — fewer pixels
to process, smaller downscale, far cars detected better (the full app does this).
"""
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO

from wsio import Output, base_args, label, open_source

ap = base_args(__doc__.splitlines()[0])
ap.add_argument("--model", default="yolo26s.pt")
ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--conf", type=float, default=0.15)
args = ap.parse_args()

model = YOLO(args.model)
cap = open_source(args.source)
out = Output(args.out, cap.get(5) or 30, args.display_width)
trails = defaultdict(lambda: deque(maxlen=60))
n = 0
while True:
    ok, frame = cap.read()
    if not ok or (args.max_frames and n >= args.max_frames):
        break
    n += 1
    res = model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=args.imgsz,
                      conf=args.conf, classes=[2, 3, 5, 7], verbose=False)[0]
    if res.boxes.id is not None:
        for (x1, y1, x2, y2), tid in zip(res.boxes.xyxy.tolist(), res.boxes.id.int().tolist()):
            ground = (int((x1 + x2) / 2), int(y2))  # bottom-centre = contact with the road
            trails[tid].append(ground)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
            if len(trails[tid]) > 1:
                cv2.polylines(frame, [np.array(trails[tid], np.int32)], False, (0, 255, 255), 2)
            cv2.circle(frame, ground, 5, (0, 0, 255), -1)
            label(frame, f"#{tid}", (int(x1), int(y1) - 8), (0, 255, 0))
    label(frame, f"frame {n}  tracks {len(trails)}", (30, 110), scale=0.8)
    if not out.write(frame):
        break
out.close()
