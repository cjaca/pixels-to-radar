"""Step 2 — detect vehicles with YOLO26.

    python 02_detect.py ../sample/cam_20261205_114028.mp4 --model yolo26n.pt
    python 02_detect.py ../sample/cam_20261205_114028.mp4 --model yolo26l.pt --imgsz 1280

YOLO26 (Ultralytics, 2025/26) is NMS-free end-to-end: the network outputs final boxes,
no Non-Maximum-Suppression step — lower and more predictable latency on edge devices.
COCO classes we keep: 2 car, 3 motorcycle, 5 bus, 7 truck.

Things to try:
  * n / s / m / l model: accuracy vs ms per frame,
  * --imgsz: from 45 m up, far cars are only ~20 px long — at imgsz 640 a 4K frame is
    shrunk 6x and they disappear. Bigger imgsz = more detections, more ms.
"""
import time

from ultralytics import YOLO

from wsio import Output, base_args, label, open_source

VEHICLES = [2, 3, 5, 7]

ap = base_args(__doc__.splitlines()[0])
ap.add_argument("--model", default="yolo26n.pt")
ap.add_argument("--imgsz", type=int, default=1280)
ap.add_argument("--conf", type=float, default=0.25)
args = ap.parse_args()

model = YOLO(args.model)  # downloads the weights on first use
cap = open_source(args.source)
out = Output(args.out, cap.get(5) or 30, args.display_width)
n, total_ms = 0, 0.0
while True:
    ok, frame = cap.read()
    if not ok or (args.max_frames and n >= args.max_frames):
        break
    t = time.perf_counter()
    res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, classes=VEHICLES, verbose=False)[0]
    ms = (time.perf_counter() - t) * 1000
    n, total_ms = n + 1, total_ms + ms
    annotated = res.plot(line_width=2)
    label(annotated, f"{args.model} @ {args.imgsz}: {len(res.boxes)} vehicles, {ms:.0f} ms",
          (30, 110), scale=0.8)
    if not out.write(annotated):
        break
out.close()
print(f"mean inference {total_ms / max(n, 1):.1f} ms/frame on {model.device}")
