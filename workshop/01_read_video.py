"""Step 1 — read the camera stream and measure what we get.

    python 01_read_video.py ../sample/cam_20261205_114028.mp4
    python 01_read_video.py "rtsp://user:pass@192.168.1.10:554/stream1"
    python 01_read_video.py ../sample/cam_20261205_114028.mp4 --snapshot snapshot.jpg   # for step 4

Questions to answer before any AI:
  * resolution and real FPS (the camera setting is not always what arrives),
  * how much CPU the decoding costs (4K H.264 on a CPU is heavy!),
  * is the camera static? (a PTZ that moves breaks the calibration).
"""
import time

import cv2

from wsio import Output, base_args, label, open_source

ap = base_args(__doc__.splitlines()[0])
ap.add_argument("--snapshot", help="save the first frame (full resolution) here")
args = ap.parse_args()

cap = open_source(args.source)
w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_nominal = cap.get(cv2.CAP_PROP_FPS) or 0
print(f"source: {w}x{h} @ {fps_nominal:.1f} fps (nominal)")

out = Output(args.out, fps_nominal or 30, args.display_width)
n, t0, t_decode = 0, time.perf_counter(), 0.0
while True:
    t = time.perf_counter()
    ok, frame = cap.read()
    t_decode += time.perf_counter() - t
    if not ok or (args.max_frames and n >= args.max_frames):
        break
    if n == 0 and args.snapshot:
        cv2.imwrite(args.snapshot, frame)
        print("snapshot ->", args.snapshot)
    n += 1
    fps = n / (time.perf_counter() - t0)
    label(frame, f"{w}x{h}  frame {n}  {fps:.1f} fps  decode {1000 * t_decode / n:.1f} ms",
          (30, 110), scale=0.8)
    if not out.write(frame):
        break
out.close()
print(f"{n} frames, {n / (time.perf_counter() - t0):.1f} fps incl. display, "
      f"decode {1000 * t_decode / max(n, 1):.1f} ms/frame")
