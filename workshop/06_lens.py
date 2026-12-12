"""Step 6 — add the lens: pinhole camera + radial distortion (k1, k2).

    python 06_lens.py snapshot.jpg points.csv --out grid_lens.jpg

Wide-angle cameras (most IP / security cameras, 80–110° field of view) have strong
barrel distortion: straight lines bow outwards, more towards the image edges. One
homography cannot follow that. With 8+ (better 15–40) points spread over the road we
fit a full camera model with OpenCV's calibrateCamera on a single view:
  * focal length f (pixels)  -> field of view,
  * k1, k2                   -> how much straight lines bend,
  * camera position          -> HEIGHT above the road: a great sanity check
                                (we got 45.6 m for a 14th-floor window — correct!).
Then: undistort pixels -> homography. Exact for a flat road.

Our camera (UniFi G6, 79° FOV), 34 points from a 5 cm orthophoto, leave-one-out:
    homography          1.53 m mean, 5.51 m max
    lens model          0.22 m mean, 0.70 m max
Speed error of the old 4-point homography across the area: -40 % ... +14 %.
"""
import argparse

import cv2
import numpy as np

from calib import draw_grid, fit_homography, fit_lens, leave_one_out, load_points

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("snapshot")
ap.add_argument("points")
ap.add_argument("--out", default="grid_lens.jpg")
ap.add_argument("--step", type=float, default=10.0, help="grid spacing [m]")
ap.add_argument("--save", default="calibration_lens.json")
args = ap.parse_args()

img = cv2.imread(args.snapshot)
h, w = img.shape[:2]
uv, world = load_points(args.points)
if len(uv) < 8:
    raise SystemExit("need at least 8 points for the lens model (15-40 recommended)")

cal, info = fit_lens(uv, world, (w, h))
cal.save(args.save)
print(f"f = {info['f_px']:.0f} px (horizontal FOV {info['hfov_deg']:.0f} deg), "
      f"k1 = {info['k1']:.3f}, k2 = {info['k2']:.3f}, reprojection {info['rms_px']:.1f} px")
print(f"camera height above the road: {info['camera_height_m']:.1f} m   <- does it match reality?")

for name, fit in (("homography", fit_homography),
                  ("lens model", lambda a, b: fit_lens(a, b, (w, h))[0])):
    err = leave_one_out(uv, world, fit)
    print(f"leave-one-out {name:11s}: mean {err.mean():.2f} m, max {err.max():.2f} m")

draw_grid(img, cal, world, step=args.step)
for u, v in uv:
    cv2.drawMarker(img, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 25, 3)
cv2.imwrite(args.out, img)
print(f"grid -> {args.out}, calibration -> {args.save}")
