# Step 9 — make it fast on the edge (NVIDIA Jetson)

Steps 1–8 run anywhere (laptop CPU, Apple GPU, NVIDIA GPU). On a Jetson we want the
whole pipeline local, 24/7, at 15–25 W. Measured on a Jetson Orin NX 16 GB
(JetPack 6.2, `MAXN_SUPER`), 4K camera, YOLO26-L at 1536 px:

| Change | Detection FPS in the app |
| --- | --- |
| Start: PyTorch FP16, CPU video decoding | ~5.5 |
| TensorRT FP16 engine + hardware video decoding (NVDEC) | ~7 (!) |
| + idle OpenMP threads stopped (`OMP_NUM_THREADS=1`), no GIL-holding frame copy, cheaper per-frame maths | **~22–23** |
| MacBook Pro M5 Pro (PyTorch MPS), for comparison | ~21 |

Pure model time (`track()` on a recorded clip): Jetson PyTorch 87.8 ms → TensorRT 53.3 ms;
MacBook M5 Pro 34.1 ms.

Lesson: the model was not the bottleneck. **Profile first** (`py-spy top`,
`py-spy dump --gil`, `tegrastats`, `top -H`), then fix what the profiler shows.

## 1. Docker image with GPU

```bash
sudo docker run --runtime nvidia -it --ipc host --network host \
    -v $PWD:/work -w /work ultralytics/ultralytics:latest-jetson-jetpack6
```

## 2. TensorRT FP16 engine (2–3x faster inference)

```bash
yolo export model=yolo26l.pt format=engine half=True imgsz=576,1536 device=0
```

* The engine is built for ONE input shape — use your cropped ROI shape
  (letterboxed: long side = imgsz, short side rounded up to a multiple of 32).
* Building takes 5–20 minutes on the Jetson; do it once, keep the `.engine` file.
* `YOLO("yolo26l.engine")` then works exactly like the `.pt` model in steps 2–8.
* INT8 (`int8=True data=...`) is faster still but needs calibration images.

## 3. Hardware video decoding (NVDEC)

4K H.264 decoding on the CPU costs ~2 cores. The Jetson has a separate decoder.
OpenCV from pip has no GStreamer, so we let `ffmpeg` only receive the stream (no
decoding) and GStreamer decode it on NVDEC:

```text
ffmpeg -rtsp_transport tcp -i rtsps://... -c:v copy -f mpegts pipe:1
   | fdsrc ! tsdemux ! parsebin ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! appsink
```

See `speedcam/nvdec.py` in the full app (`python3 -m speedcam.nvdec <url>` = self-test).

## 4. Threads, not just models

* Pipeline threads: capture → preprocess (crop/resize) → detect+track → speed/count →
  preview encode. A queue of size 1 between them: always process the NEWEST frame,
  never build up latency.
* `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=passive` — without this,
  NumPy/OpenCV/PyTorch thread pools busy-wait and steal CPU from the pipeline.
* Use real capture timestamps for speed, not "frame count / nominal FPS".

## 5. The full application

```bash
git clone https://github.com/cjaca/pixels-to-radar.git && cd pixels-to-radar
docker compose -f docker-compose.jetson.yml up -d --build
# dashboard: http://<jetson-ip>:8000   settings + calibration: /calibrate
```

Record the original camera stream for later tests (no re-encoding, 10 min files):

```bash
RECORD_UNTIL="2026-12-05 12:00" docker compose -f docker-compose.jetson.yml --profile record up -d recorder
```
