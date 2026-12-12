"""Step 5 — homography: pixels -> metres on the road, and how to see if it is right.

    python 05_homography.py snapshot.jpg points.csv --out grid_homography.jpg

A homography is a 3x3 matrix that maps one plane onto another. The road is (almost)
a plane, the image is a plane -> 4 point pairs are enough to compute it.

Checks (do them, a wrong calibration gives confident but wrong speeds!):
  1. leave-one-out error: predict every point from the OTHER points [metres],
  2. a 5 m grid drawn back onto the image: grid lines must follow the lane lines,
  3. measure something you know (lane width ~3.5 m, a car ~4.5 m).
With a wide-angle lens the grid bends away from the real lanes towards the edges of
the picture -> step 6.
"""
import argparse

import cv2
import numpy as np

from calib import draw_grid, fit_homography, leave_one_out, load_points, spread_four

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("snapshot")
ap.add_argument("points")
ap.add_argument("--four", action="store_true",
                help="use only 4 points (the minimum) — the 4 most spread out")
ap.add_argument("--out", default="grid_homography.jpg")
ap.add_argument("--step", type=float, default=10.0, help="grid spacing [m]")
ap.add_argument("--save", default="calibration_homography.json")
args = ap.parse_args()

uv, world = load_points(args.points)
all_uv, all_world = uv, world
if args.four:
    idx = spread_four(uv)
    uv, world = uv[idx], world[idx]
print(f"{len(uv)} points")
cal = fit_homography(uv, world)
cal.save(args.save)

if len(uv) > 4:
    err = leave_one_out(uv, world, fit_homography)
    print(f"leave-one-out error: mean {err.mean():.2f} m, median {np.median(err):.2f} m, "
          f"max {err.max():.2f} m (point #{err.argmax() + 1})")
elif len(all_uv) > 4:
    # 4 points fit exactly (zero error) — check them against the points we did NOT use
    err = np.hypot(*(cal.to_world(all_uv) + cal.origin - all_world).T)
    print(f"error on all {len(all_uv)} points: mean {err.mean():.2f} m, max {err.max():.2f} m")

img = cv2.imread(args.snapshot)
draw_grid(img, cal, all_world, step=args.step)
for i, (u, v) in enumerate(uv):
    cv2.drawMarker(img, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 25, 3)
cv2.imwrite(args.out, img)
print(f"grid -> {args.out}, calibration -> {args.save}")
