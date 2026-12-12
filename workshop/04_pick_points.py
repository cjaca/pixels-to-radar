"""Step 4 — pick calibration points on the image, then read their coordinates from a map.

    python 04_pick_points.py snapshot.jpg points.csv

Click road features that you can ALSO find on an aerial photo / map:
  * corners of zebra-crossing stripes, ends of dashed lane lines, arrow tips,
  * bases of lamp posts (where the pole meets the ground — not the top!),
  * corners of kerbs, manholes, stop lines.
Spread them over the WHOLE area where you will measure speed — near and far, left and
right. 4 points = minimum (homography); 15–40 points = lens model in step 6.

Keys: left click = add point, u = undo, s / q = save & quit, mouse wheel = zoom.

Then open the map and fill X, Y for every row of points.csv:
  * Google Maps (satellite): right-click a spot -> first menu line = "lat, lon"
    -> paste as X=lat, Y=lon (degrees are detected automatically),
  * national geoportals (here: polska.e-mapa.net / geoportal.gov.pl orthophoto, 5–25 cm
    per pixel) — metric coordinates (e.g. PL-2000) are more precise, use them if you can.
Measure a known distance with the map ruler first (lane width ~3.5 m, zebra stripe
0.5 m + 0.5 m gap) to check the map is sharp enough.
"""
import csv
import os
import sys

import cv2
import numpy as np

if len(sys.argv) < 3:
    raise SystemExit(__doc__)
img_path, csv_path = sys.argv[1], sys.argv[2]
img = cv2.imread(img_path)
if img is None:
    raise SystemExit(f"cannot read {img_path}")
H, W = img.shape[:2]

points = []
if os.path.exists(csv_path):  # continue an existing file
    for row in csv.reader(open(csv_path)):
        if row and not row[0].startswith("#") and row[0] != "u":
            points.append([float(row[0]), float(row[1])] + row[2:4])

SCALE = min(1.0, 1600 / W)
DW, DH = int(W * SCALE), int(H * SCALE)  # window size
view = {"zoom": 1.0, "cx": W / 2, "cy": H / 2}  # image point shown in the window centre


def to_image(x, y):
    s = SCALE * view["zoom"]
    return (x - DW / 2) / s + view["cx"], (y - DH / 2) / s + view["cy"]


def render():
    s = SCALE * view["zoom"]
    canvas = img.copy()
    for i, p in enumerate(points):
        cv2.drawMarker(canvas, (int(p[0]), int(p[1])), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
        cv2.putText(canvas, str(i + 1), (int(p[0]) + 12, int(p[1]) - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    M = np.float32([[s, 0, DW / 2 - view["cx"] * s], [0, s, DH / 2 - view["cy"] * s]])
    return cv2.warpAffine(canvas, M, (DW, DH), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def on_mouse(event, x, y, flags, _):
    if event == cv2.EVENT_LBUTTONDOWN:
        u, v = to_image(x, y)
        points.append([round(u, 1), round(v, 1), "", ""])
        print(f"#{len(points)}: u={u:.1f} v={v:.1f}")
    elif event == cv2.EVENT_MOUSEWHEEL:
        u, v = to_image(x, y)
        view["zoom"] = max(1.0, min(8.0, view["zoom"] * (1.25 if flags > 0 else 0.8)))
        if view["zoom"] == 1.0:
            u, v = W / 2, H / 2
        view["cx"], view["cy"] = u, v


cv2.namedWindow("pick", cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback("pick", on_mouse)
while True:
    cv2.imshow("pick", render())
    k = cv2.waitKey(30) & 0xFF
    if k == ord("u") and points:
        points.pop()
    elif k in (ord("s"), ord("q"), 27):
        break
cv2.destroyAllWindows()

with open(csv_path, "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["u", "v", "X", "Y"])
    fh.write("# u,v = pixels in the snapshot; X,Y = map coordinates (metres, or lat,lon)\n")
    for p in points:
        wr.writerow(p[:4])
print(f"{len(points)} points -> {csv_path}. Now fill in X, Y from the map.")
