# Build your own speed camera

A blueprint for measuring vehicle speed with **one ordinary camera and maths only**:
no radar, no laser, no second camera, no number plates, nothing added to the road.

It is the recipe behind the workshop *From Pixels to Radar* (Maker Faire Shenzhen, 13 December 2026).
Everything here was built and measured on one real camera: a 4K security camera in a 14th-floor
window above a city road in Rzeszów, Poland, with an NVIDIA Jetson Orin NX next to it
([the exact camera and computer, with links](../README.md#the-hardware-we-used)).

> This is a measuring experiment, not a legal speed camera. Certified speed cameras are tested and
> checked regularly; this one has not been checked against a known speed yet (see [Limits](#limits)).

## How it works

```
camera ─▶ read frames ─▶ find vehicles ─▶ follow each one ─▶ pixels → metres ─▶ speed ─▶ count line ─▶ database
          (video file    (YOLO26 model)   (same number       (map + lens       (straight line    (one row per car:
           or stream)                      frame to frame)     model)            through ~1/3 s)   time, direction, kind, speed)
```

Speed is distance over time. The **map** gives the distance: 34 points clicked in the camera picture and
found again on a public aerial photo turn every road pixel into metres. The **clock** comes free: every
video frame carries the camera's own time stamp.

## 1. Try it without a camera

Follow the [quick start](../README.md#quick-start): `python run_sample.py` runs the whole app on a sample recording in a
loop. Measured: a MacBook with an Apple graphics chip keeps up with all 30 frames a second (about 40 passes per loop of the
day sample, median 36 km/h, top 72 km/h); a 4-core cloud machine without a graphics card manages about 3 frames a second,
which is enough to see the app work but not to judge the speeds. To check speeds on a slow machine, use the frame-by-frame
replay in [step 5](#5-check-the-speeds-every-time).

## 2. Learn it step by step

[`workshop/`](../workshop/) has nine small scripts. Each one adds **one idea** to the previous one, and each
runs on its own. Run them from the `workshop/` folder. Add `--out result.mp4` to write a video instead of
opening a window, and `--max-frames 300` to stop early.

| # | Script | Idea |
|---|---|---|
| 1 | `01_read_video.py` | read the video, real frame rate, decoding cost, save a snapshot |
| 2 | `02_detect.py` | YOLO26 finds vehicles; model size and picture size against far cars |
| 3 | `03_track.py` | each car keeps its number; the bottom middle of the box is where it touches the road |
| 4 | `04_pick_points.py` | click road features in the snapshot, then read their coordinates from a map |
| 5 | `05_homography.py` | from point pairs to metres; leave-one-out error; a metre grid drawn on the picture |
| 6 | `06_lens.py` | add the wide-angle lens; the camera height comes out as a check |
| 7 | `07_speed.py` | speed from a straight line through the car's positions, not from two frames |
| 8 | `08_count_and_log.py` | road crop, counting line, CSV log, constant-speed self-test: a complete mini speed camera |
| 9 | [`09_jetson.md`](../workshop/09_jetson.md) | what made it fast on the Jetson: hardware decoding, TensorRT, profiling |

With the files that come with the repository:

```bash
cd workshop
python 01_read_video.py ../sample/cam_20261205_114028.mp4 --snapshot snap.jpg
python 02_detect.py     ../sample/cam_20261205_114028.mp4 --model yolo26s.pt
python 03_track.py      ../sample/cam_20261205_114028.mp4 --model yolo26s.pt
python 05_homography.py example/snapshot_night_4k.jpg example/points_local.csv --four
python 05_homography.py example/snapshot_night_4k.jpg example/points_local.csv
python 06_lens.py       example/snapshot_night_4k.jpg example/points_local.csv
python 07_speed.py      ../sample/cam_20261205_114028.mp4 calibration_lens.json --model ../weights/yolo26s-ft2.pt
python 08_count_and_log.py ../sample/cam_20261205_114028.mp4 calibration_lens.json \
    --roi 20,797,3785,2155 --line 1439,1132,827,1594 --model ../weights/yolo26s-ft2.pt
```

`example/points_local.csv` holds the 34 measured map points of the sample camera, so you can skip
step 4 the first time. `yolo26s.pt` downloads by itself on first use; `weights/yolo26s-ft2.pt` is the small
model taught on this camera (section 7).

What you should see in steps 5 and 6: four points fit perfectly and are still 3.8 m off on average on the
other 30 points; all 34 points without a lens model are 1.53 m off; with the lens model about 0.2 m,
and the camera height comes out at 45.6 m, which matches the 14th floor.

## 3. Your own camera: the blueprint

### Pick the place

- **The camera must not move.** Every map point depends on it. A pan-tilt-zoom camera has to stay
  locked in one position, or the map has to be found again after every move.
- **Look down at the road.** The higher, the better: from above, cars hide each other less and a pixel
  covers less road. Ours looks down at 25° to 35° from 45.6 m.
- **Measure close.** Far away one pixel covers much more road (here 4 cm at 50 m, 30 cm at 200 m), so a
  box that wobbles by one pixel there is a few km/h of fake speed.
- **Night:** a short shutter beats a bright picture. A long exposure smears fast cars into streaks.

### Record before you build

Keep raw video of real days and nights before you change anything. It becomes your test material.

```bash
python -m tools.record_stream                  # 10-minute files in data/recordings/<day>/, until Ctrl+C
python -m tools.make_samples --at "2026-12-04 07:45" --seconds 60 --name day_rush --hd
```

### Keep the camera address secret

Security cameras usually stream at an address with a password or a token in it.

- Put it in `config.local.yaml` (not in the repository) or in the `SPEEDCAM_CAMERA_SOURCE` variable.
- Start from `config.local.example.yaml`. Leave `camera.source` in `config.yaml` empty.
- Never paste it into code, commits or logs. If it ever got into a commit, change the token on the camera.

```yaml
# config.local.yaml
camera:
  source: "rtsps://<camera address with its token>"
```

## 4. Make the map

This is the critical step. A wrong map gives confident, wrong speeds.

1. **Click points in the camera picture** (`workshop/04_pick_points.py`, or the `/calibrate` page of the
   app): corners of zebra stripes, ends of dashed lines, arrow tips, bases of lamp posts, kerb corners.
   Aim for 15 to 40 points, **spread over the whole road you will measure**, near and far, left and right.
2. **Find the same points on an aerial photo with coordinates.** Many countries publish one for free
   (Poland: Geoportal; also the USA, New Zealand, France, Spain, the Netherlands, most German states;
   China: Tianditu). Google Maps satellite works too, with less detail. Check the photo is sharp enough by
   measuring something you know: a lane is about 3.5 m wide.
3. **Fit the lens model**, not only a flat stretching of the picture:
   `python -m tools.fit_lens --write` (or the “Fit lens model” button on `/calibrate`).
   It writes `speed.calibration.lens` into `config.yaml`.
4. **Check it three ways:**
   - the leave-one-out error: each point predicted from the others (ours: about 0.2 m on average);
   - the metre grid drawn back on the picture must follow the lane lines;
   - the camera height that comes out of the fit must match reality.

Then set in `config.yaml`:

| Key | What it is |
|---|---|
| `speed.calibration.image_points`, `world_points` | the point pairs: pixels and map metres |
| `speed.calibration.lens` | focal length and lens bending, from the fit |
| `roi.polygon` | the road area the app looks at; everything else is ignored |
| `counting.line` | two pixels; each car is saved once, with its speed, when it crosses this line |
| `detection.model`, `detection.imgsz` | which model and at what picture size |
| `tracker.type: ground` | follow cars on the map, in metres (better at night than following in pixels) |

**Put the counting line inside the area covered by your map points.** The speed saved for each car is the
one at the moment it crosses that line, so this is where the map has to be right.

**The road is not flat.** The app treats the road as one flat surface. Near the map points that works even
on a hill: here the ground drops 13 m across the measured road area, yet the 34 points lie on one tilted surface to
within 15 cm, and the error at the counting line is about −2 %. Far from the points the same model is off
by +13 % to +28 %. `speed.py` can take a height for every point (a third coordinate); the full terrain is
not built in yet.

## 5. Check the speeds, every time

Speed is the main result, and it breaks silently. On 5 December 2026 a change that made detection faster
left 55 % of the cars without a speed and gave trucks 112 km/h, while the counters looked fine.
After **every** change to the model, the tracking, the timing or the empty-road check:

1. **Look at the database.**
   ```bash
   python -m tools.check_speeds                     # last 24 h of data/speedcam.db
   python -m tools.check_speeds data/sample/speedcam.db --hours 0
   ```
   Cars without a speed should be close to 0 %. Medians and maxima per kind should look like before
   (here: cars about 50 km/h; trucks never above about 98 km/h).
2. **Count the same video twice.** Run a recording through the app live, and again frame by frame with
   `python -m tools.replay <recording.mp4>`.
   Here the typical difference is 0.2 km/h per car, and none of 284 cars is more than 5 km/h apart.
3. **Steady cars stay steady.** `python -m tools.replay_speeds <clip.mp4>` measures how much each car's
   speed wobbles along its pass. A good map keeps it flat; a wrong one makes cars seem to speed up and brake.
4. **Still missing here, and the only test that catches a constant error:** drive past at a known speed
   with a phone logging GPS, and compare.

## 6. Run it on the edge

The video never needs to leave the building: each frame is read, measured and dropped next to the camera.
Here: about 160 GB of 4K video a day goes in, and 2.8 MB of database came out for 42,620 cars in 40 hours.

```bash
docker compose up --build                             # any computer with Docker (no graphics card)
docker compose -f docker-compose.jetson.yml up -d     # NVIDIA Jetson (JetPack 6): GPU, TensorRT
docker compose -f docker-compose.jetson.yml --profile record up -d recorder   # also record continuously
```

On the Jetson, the model was not the bottleneck: video decoding, a frame copy and idle threads were.
Profile first. The details, with the measured speed-ups, are in [`workshop/09_jetson.md`](../workshop/09_jetson.md).

## 7. Make it better: the loop

```
record ─▶ measure ─▶ change one thing ─▶ check the speeds ─▶ deploy to the edge ─▶ watch it live ─┐
   ▲                                                                                              │
   └──────────────────────────────────────────────────────────────────────────────────────────────┘
```

One change per lap. What worked on this camera, in the order we did it:

1. **A fair test first.** 250 frames from our own recordings at five times of day; the answer key made by the
   big model run slowly at high resolution; far cars (under 60 pixels tall) scored on their own.
   Every later change is scored on the same frames.
2. **The usual tricks did not help.** 8-bit numbers and smaller pictures made the model faster but lost far
   cars (8-bit: 75.0 % of far cars found instead of 96.2 %).
3. **Fit the pixels.** Crop the picture to the road before the model sees it (`roi.polygon`): 70 % of the 4K
   frame instead of all of it.
4. **Fit the model: teach a small model one road.** The big model labels frames from your own recordings,
   wrong labels on painted road arrows are removed by comparing with the empty road, and the small YOLO26-S
   learns from them (standard Ultralytics training). Here: 5,100 frames from 22 hours
   of video, 3 hours 5 minutes of training on a MacBook, no hand labelling. Result on the fair test: 99.2 % of
   vehicles found (big model 97.6 %), 98.7 % of far cars (96.2 %), 27 ms per frame on the Jetson instead of 57.
5. **Fit the schedule.** The camera never moves, so a very cheap check can tell when nothing moves on the road;
   the model runs only then (`detection.idle_gate`). Run it in shadow mode first (`shadow: true`): it only
   reports what it would skip. Here at night: −4.3 W, and the same traffic counted both ways gave 220 = 220 cars.

Together: every one of the 30 frames a second checked, 25.0 W → 18.2 W at the Jetson's power input.

## Rules that held

1. **Spread the map points over the road. Keep some out to check.** Four points always fit perfectly.
2. **Take time from the camera, never from frame counts.** Streams lose frames.
3. **Average over a short stretch.** Between two frames a box wobbles 10–20 cm, which alone looks like 20 km/h.
4. **Save the speed only where the map fits.** Counting line inside the map points.
5. **Build a fair test first. Change one thing at a time.**
6. **After every change, check the speeds, not only the counts.**
7. **Keep the video local and the camera address out of the code.**
8. **Write down every number you measure, and only numbers you measured.**

## Limits

- Not certified, and not yet checked against a known speed (GPS drive still to do).
- The road is treated as flat; fine near the map points, wrong far from them.
- At night fast cars smear; following cars on the map instead of in the picture raised the count of fast
  cars in one hour of night video from 39 to 47 of 48, not to all of them.
- A camera that moves needs a new map in every frame. That is the next experiment, not built yet.

## Where things are

| Path | What is there |
|---|---|
| `run_sample.py` | runs the app on a sample recording in a loop |
| `app.py`, `speedcam/` | the app: video, model, tracking, speed, counting, database, dashboard |
| `config.yaml` | all settings; your camera address in `config.local.yaml` |
| `workshop/` | the nine steps, example map points and snapshot |
| `tools/` | map fitting, speed checks, frame-by-frame replay, recording |
| `weights/yolo26s-ft2.pt` | the small model taught on the sample camera |
