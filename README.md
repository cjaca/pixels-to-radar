# From Pixels to Radar

**Measure the speed of cars with one ordinary camera.** No radar, no laser, nothing added to the road:
only video, a map and some maths.

This is the complete program from the workshop *From Pixels to Radar*
(Alpha Camp, Maker Faire Shenzhen, 13 December 2026): it finds vehicles in a video, follows each one,
measures its speed, counts the traffic and shows everything on a dashboard.

![The dashboard: live picture with a box and a speed on every car](docs/dashboard.jpg)

- **No camera?** Run it on the [sample recordings](#sample-recordings), played in a loop.
- **Have a camera?** Connect any [RTSP stream, USB camera or video file](#use-your-own-video-or-camera).
- **Want to understand it?** Build it yourself in [nine small steps](workshop/README.md).

> This is a measuring experiment, not a legal speed camera. It has not been checked against a known speed yet.

## Quick start

You need Python 3.10 or newer and about 2 GB of disk space. No `git`? Use
[Download ZIP](https://github.com/cjaca/pixels-to-radar/archive/refs/heads/main.zip) instead of the first line.

**Mac or Linux**

```bash
git clone https://github.com/cjaca/pixels-to-radar.git
cd pixels-to-radar
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_sample.py
```

**Windows**

```bat
git clone https://github.com/cjaca/pixels-to-radar.git
cd pixels-to-radar
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_sample.py
```

Open **<http://localhost:8000>**. The sample recordings are included, so nothing else has to be downloaded.

- Night recording: `python run_sample.py night`
- Another port: `python run_sample.py --port 8010`
- Linux without an NVIDIA card: run `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` before
  `pip install -r requirements.txt`. It takes 1.5 GB instead of 5.8 GB.
- Slow downloads in China: add `-i https://pypi.tuna.tsinghua.edu.cn/simple` to `pip install`.
- Photos and short videos (clips) of fast cars need [ffmpeg](https://ffmpeg.org/download.html) to play in every browser.

**How fast is it?** A MacBook with an Apple graphics chip keeps up with all 30 frames a second. A computer
without a graphics card manages only a few frames a second: the app works, but do not trust the live speeds there.
Use the [frame-by-frame check](#check-the-speeds) instead; it never skips a frame.

## Sample recordings

They are in [`sample/`](sample/), so you already have them after `git clone` or
[Download ZIP](https://github.com/cjaca/pixels-to-radar/archive/refs/heads/main.zip). One by one:

| Download | What it is |
|---|---|
| [`cam_20261205_114028.mp4`](https://github.com/cjaca/pixels-to-radar/raw/main/sample/cam_20261205_114028.mp4) | Day: 45 s at noon, 4K, 30 frames a second, with a bus and a truck (30 MB) |
| [`cam_20261205_042836.mp4`](https://github.com/cjaca/pixels-to-radar/raw/main/sample/cam_20261205_042836.mp4) | Night: 30 s, 4K (18 MB) |
| [`speedcam.db`](https://github.com/cjaca/pixels-to-radar/raw/main/sample/speedcam.db) | A real database from this camera: 42,620 passes, 3–5 December 2026 (SQLite, 3 MB) |
| [`captures/`](sample/captures/) | Photos and clips of the 10 fastest passes |

If a direct link does not open (this can happen in China), use `git clone` or the ZIP.

They come from a 4K security camera in a 14th-floor window above a city road in Rzeszów, Poland.
The speed limit there is 50 km/h. The number in a file name is the local start time. The videos are re-compressed to
about 5 Mb/s (the camera sends 15 Mb/s), and number plates cannot be read in them.

## Use your own video or camera

**A video file**, played in a loop:

```bash
python app.py --source my_video.mp4
```

**A USB camera**: `python app.py --source 0`

**A network camera (RTSP)**. Its address usually has a password or a token inside, so it has its own file that
git ignores:

```bash
cp config.local.example.yaml config.local.yaml
```

Write the address in `config.local.yaml`, then start the app:

```yaml
camera:
  source: "rtsp://USER:PASSWORD@CAMERA-ADDRESS:554/STREAM"
```

```bash
python app.py
```

Where to find the address: in your camera's app or manual, under *RTSP*, *ONVIF* or *streaming*. Test it first in
VLC (*Media → Open Network Stream*). You can also use the variable `SPEEDCAM_CAMERA_SOURCE`.

> **Speeds are only right with your own map.** The map in `config.yaml` belongs to the sample camera. With another
> camera the app still finds and follows vehicles, but the km/h mean nothing until you make your own map:
> [Build your own, step 4](docs/BUILD-YOUR-OWN.md#4-make-the-map). Also change the model to `yolo26s.pt` or
> `yolo26l.pt` in `config.yaml`: the one in `weights/` was trained on the sample road only.

## How it works

```
video ─▶ find ─▶ follow ─▶ pixels → metres ─▶ speed ─▶ count ─▶ dashboard
```

| Step | What happens | Made with | Code |
|---|---|---|---|
| 1. Read | Every frame, with the time it was taken | OpenCV and FFmpeg; NVDEC on a Jetson | `camera.py`, `nvdec.py` |
| 2. Find | A box around every vehicle | **YOLO26** by Ultralytics, on PyTorch; TensorRT on a Jetson | `detector.py` |
| 3. Follow | Every car keeps its number from frame to frame | **Our own tracker, in metres on the road**; we started with **ByteTrack** and it is still an option | `ground_tracker.py` |
| 4. Map | Pixels become metres: 34 points found in the picture and on an aerial photo, plus a lens model | OpenCV: homography, lens calibration | `speed.py`, `lens.py` |
| 5. Speed | A straight line through the car's positions over about a third of a second | NumPy: least squares | `speed.py` |
| 6. Count | Each car is saved once, when it crosses a line on the road | Python, SQLite | `counter.py`, `database.py` |
| 7. Show | Live picture, counters, charts, fastest cars | Flask, plain JavaScript, Chart.js | `web.py`, `templates/`, `static/` |
| Save energy | The model rests when nothing moves on the road | OpenCV: difference between frames | `idle_gate.py` |

The whole program is written in **Python**; all files in the last column are in `speedcam/` (except the two web folders).

### Why not just ByteTrack?

ByteTrack is the standard tool: it matches boxes by how much they overlap. From our window a car at 120 km/h moves more
than its own length between two frames we could process, so the boxes do not overlap and the car gets a new number.
Our tracker keeps ByteTrack's good idea (strong boxes first, then weak ones) but predicts where each car should be
**on the road, in metres**. In one hour of night video it followed 47 of 48 fast cars; ByteTrack followed 39.
To try ByteTrack, set `tracker.type: bytetrack` in `config.yaml`.

### The model

`weights/yolo26s-ft2.pt` is a small YOLO26-S that we trained on 5,100 frames from this camera. A bigger model (YOLO26-L)
made the labels, so nobody had to draw boxes by hand. On our test frames it finds 99.2 % of the vehicles; the bigger
model finds 97.6 % and needs twice the time on the Jetson. On any other road, start with a general model.

## Make your own speed camera

1. Read [docs/BUILD-YOUR-OWN.md](docs/BUILD-YOUR-OWN.md): where to put the camera, how to make the map, how to check it.
2. Open **<http://localhost:8000/calibrate>** in the running app: click the map points, the road area and the counting line.
3. Or do it step by step with the small scripts in [workshop/](workshop/README.md).

## Check the speeds

Speed breaks silently: the counters can look fine while the km/h are wrong. After every change:

```bash
python -m tools.replay sample/cam_20261205_114028.mp4   # measure a video frame by frame, print every car
python -m tools.check_speeds                            # look at the database: medians, maxima, cars without a speed
```

Measured on a MacBook: the day sample gives 37 vehicles, none without a speed, median 38.2 km/h, top 72.2 km/h; the night
sample gives 3 vehicles, top 82.1 km/h. Your numbers should be within a few tenths of a km/h.

## The hardware we used

| | What | Details | Link |
|---|---|---|---|
| Camera | **Ubiquiti UniFi G6 PTZ** | 4K at 30 frames a second, RTSP stream, power over the network cable (PoE+). It can turn and zoom, but we keep it still: every move breaks the map | [store.ui.com](https://store.ui.com/us/en/products/uvc-g6-ptz) · [specification](https://techspecs.ui.com/unifi/cameras-nvrs/uvc-g6-ptz) |
| Computer | **Seeed Studio reComputer Robotics J4012** | NVIDIA Jetson Orin NX with 16 GB of memory, up to 157 TOPS, JetPack 6.2 | [seeedstudio.com](https://www.seeedstudio.com/reComputer-Robotics-J4012-p-6505.html) |

You do not need either of them to start: any camera with an RTSP stream will do, and a laptop can run the program.

## Docker and NVIDIA Jetson

```bash
docker compose up --build                                  # any computer, sample recording, no graphics card
docker compose -f docker-compose.jetson.yml up -d --build  # NVIDIA Jetson with JetPack 6, your camera
```

The Docker files come from our own setup, but they have not been tested in this repository yet. If something does not
work, use the Quick start above and open an issue.

On a Jetson Orin NX 16 GB the app checks all 30 frames a second of a 4K stream at about 18 W.
How we got there: [workshop/09_jetson.md](workshop/09_jetson.md).

## Keep it private

- The camera address goes only in `config.local.yaml`. The dashboard and the logs show it without the password and token.
- The dashboard has no password, so only your own computer can open it. To open it to your network, set `web.host: 0.0.0.0`,
  and do that only in a network you trust.
- Filming a public road has rules that differ from country to country. Check yours. This program does not read number plates.

## Limits

- Not certified, and not checked against a known speed (a drive with GPS is still to do).
- The road is treated as flat. Near the map points that is fine; far from them it is wrong.
- The camera must not move. After every move the map has to be made again.
- At night fast cars are blurred and some are missed.

## Licence

[AGPL-3.0](LICENSE), the same as Ultralytics YOLO, which this program and the trained model are built on.
Chart.js: MIT. Fonts Inter and JetBrains Mono: [OFL](static/fonts/OFL.txt).

Made by [Jacek Ciuba](https://github.com/cjaca).
