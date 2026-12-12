# From Pixels to Radar — workshop materials

Build a speed camera from one static video camera, a map and an NVIDIA Jetson.
No radar, no cloud, no labelled training data.

```
camera ─▶ decode ─▶ YOLO26 detect ─▶ ByteTrack ─▶ ground point ─▶ pixels→metres ─▶ speed ─▶ count/log
 (RTSP)   (NVDEC)    (TensorRT)       (IDs)       (box bottom)    (map calibration)  (regression)
```

## What you need

* Python 3.10+, `pip install ultralytics opencv-python numpy`
  (laptop CPU works; Apple Silicon uses its GPU automatically; NVIDIA GPU / Jetson best),
* a sample clip from `../sample/` (45 s of day, 30 s of night; recorded from a 14th-floor window in Rzeszów, Poland, [UniFi G6 PTZ](https://store.ui.com/us/en/products/uvc-g6-ptz), 4K 30 fps) — or your own camera,
* a map with aerial imagery: Google Maps (satellite) or your national geoportal.

The whole recipe for your own camera: [`../docs/BUILD-YOUR-OWN.md`](../docs/BUILD-YOUR-OWN.md).

## Steps

Every step is a small, standalone script that adds ONE idea to the previous one.
All accept a video file, a webcam index or an `rtsp://` URL; add `--out result.mp4` to
write a video instead of opening a window.

| # | Script | Idea | Try |
| --- | --- | --- | --- |
| 1 | `01_read_video.py` | read the stream, real FPS, decoding cost, snapshot | `python 01_read_video.py ../sample/cam_20261205_114028.mp4 --snapshot snap.jpg` |
| 2 | `02_detect.py` | YOLO26 detection, model size vs speed, `imgsz` vs small far cars | `--model yolo26n.pt` vs `yolo26l.pt`, `--imgsz 640` vs `1920` |
| 3 | `03_track.py` | ByteTrack IDs, ground point = bottom-centre of the box | watch the trails |
| 4 | `04_pick_points.py` | click road features, read their coordinates from a map | `python 04_pick_points.py snap.jpg points.csv` |
| 5 | `05_homography.py` | 4+ points → homography; leave-one-out error, metric grid overlay | `--four` (minimum) vs all points |
| 6 | `06_lens.py` | wide-angle lens: camera model with distortion; camera height check | compare the two grid images |
| 7 | `07_speed.py` | speed = regression of position over ~0.7 s | `python 07_speed.py clip.mp4 calibration_lens.json` |
| 8 | `08_count_and_log.py` | ROI crop, counting line, CSV log, constant-speed self-test | the complete mini speed camera |
| 9 | `09_jetson.md` | TensorRT, NVDEC, threads — what made the Jetson 4x faster | then run the full app in `../` |

Shortcut for steps 4–6: `example/points_local.csv` has 34 measured points for the
sample camera (4K pixel coordinates). For the 1080p clips divide `u, v` by 2.

```bash
python 05_homography.py example/snapshot_night_4k.jpg example/points_local.csv --four
python 05_homography.py example/snapshot_night_4k.jpg example/points_local.csv
python 06_lens.py       example/snapshot_night_4k.jpg example/points_local.csv
python 08_count_and_log.py ../sample/cam_20261205_114028.mp4 calibration_lens.json \
    --roi 20,797,3785,2155 --line 1439,1132,827,1594 --model yolo26s.pt
```

## Results on the sample camera

* Camera height from the lens model: **45.6 m** above the road (14th floor ✓),
  focal length 2344 px (79° horizontal FOV), barrel distortion k1 = −0.39.
* Leave-one-out error over 34 points: homography **1.53 m** mean / 5.5 m max,
  lens model **0.22 m** mean / 0.7 m max.
* The original 4-point homography was right only near the counting line (+2–4 %);
  elsewhere in the measured area the speed was off by **−40 % … +14 %**.
* Constant-speed test on a recorded clip (spread of a car's speed along its pass):
  15.5 % with the 4-point homography → **7.9 %** with the lens model.
* Jetson Orin NX 16 GB: ~5.5 → **~22 detections/s** on 4K (YOLO26-L @1536, TensorRT FP16).

## Mistakes we made (so you don't have to)

1. **4 calibration points close together.** Exact at those points, wrong elsewhere —
   and you cannot see it without extra check points. Always keep some points out of the
   fit and measure the error on them.
2. **Ignoring lens distortion.** Wide-angle security cameras bend straight lines.
   A homography cannot. The metric grid overlay shows it immediately.
3. **Map coordinates in the wrong axis order.** PL-2000 / PL-1992 are (northing,
   easting); Google Maps gives (lat, lon). Mixing them up mirrors the road.
4. **Speed from two consecutive frames.** Box jitter of 20 cm at 30 fps = 22 km/h of
   noise. Use a regression over ~0.5–1 s.
5. **Nominal FPS as time base.** Live streams drop frames; use capture timestamps.
6. **Optimising the model first.** On the Jetson, TensorRT alone gave almost nothing:
   decoding, a GIL-holding frame copy and busy-waiting OpenMP threads were the real
   bottlenecks. Profile first.
7. **A PTZ camera that moves.** Any pan/tilt/zoom invalidates the calibration —
   lock the position (or re-calibrate automatically).
8. **Night = motion blur.** Long exposure smears cars into streaks; choose a short
   shutter ("frame clarity") over brightness.

## Your own clips

Record your camera with `python -m tools.record_stream`, then cut short clips with
`python -m tools.make_samples --at "YYYY-MM-DD HH:MM" --seconds 60 --name day_rush --hd`:
the original 4K, a light 1080p version and a 4K snapshot for the map. They land in `data/samples/`.
