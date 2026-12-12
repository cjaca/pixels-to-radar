"""An interactive tool to calibrate the perspective and the counting line.

Run:  python -m tools.calibrate
  or: python -m tools.calibrate --image path/to/photo.png

It grabs one frame from the source in config.yaml (or uses the photo you give),
lets you click points on the picture, and then prints a ready YAML piece for config.yaml.

How to use it:
  1. Click 4 points on the road that make a rectangle with KNOWN size
     (e.g. the corners of a pedestrian crossing, or a piece of lane between two lines).
  2. For each clicked point, type its coordinates in metres in the terminal
     (X = across the road, Y = along the road).
  3. Then click 2 points that define the counting line.
"""
from __future__ import annotations

import argparse
import re
import sys

import cv2
import yaml

from speedcam.config import Config


def parse_latlon(raw: str) -> list[float]:
    """Parses WGS 84 into [lat, lon] in decimal degrees.

    Supports: '50.0408 22.0001' (decimal) and DMS formats, e.g.
    '50 2 27 22 0 5' (deg min sec x2) or '50 2.45 22 0.08' (deg min x2).
    """
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", raw)]

    def dms(parts: list[float]) -> float:
        deg = parts[0]
        rest = sum(p / 60 ** (i + 1) for i, p in enumerate(parts[1:]))
        return deg + (rest if deg >= 0 else -rest)

    if len(nums) == 2:
        return [nums[0], nums[1]]
    if len(nums) == 4:
        return [dms(nums[0:2]), dms(nums[2:4])]
    if len(nums) == 6:
        return [dms(nums[0:3]), dms(nums[3:6])]
    raise ValueError(f"Cannot understand the coordinates: {raw!r}")


def grab_frame(cfg: Config):
    source = cfg.get("camera.source", 0)
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Cannot open the source: {source}")
        sys.exit(1)
    for _ in range(5):  # warm up the camera
        ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        print("Could not grab a frame.")
        sys.exit(1)
    rotate = int(cfg.get("camera.rotate", 0))
    rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    if rotate in rot:
        frame = cv2.rotate(frame, rot[rotate])
    return frame


def collect_points(frame, n, title):
    pts: list[list[int]] = []
    clone = frame.copy()

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append([x, y])
            cv2.circle(clone, (x, y), 5, (0, 165, 255), -1)
            cv2.putText(clone, str(len(pts)), (x + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    win = title
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    print(f"\n{title}: click {n} points. ENTER = accept, r = reset, q = quit.")
    while True:
        cv2.imshow(win, clone)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 10) and len(pts) == n:
            break
        if key == ord("r"):
            pts.clear()
            clone = frame.copy()
        if key == ord("q"):
            cv2.destroyAllWindows()
            sys.exit(0)
    cv2.destroyWindow(win)
    return pts


def main() -> None:
    parser = argparse.ArgumentParser(description="speed-camera calibration")
    parser.add_argument("--image", help="calibrate from a photo instead of the camera")
    args = parser.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Cannot read the image: {args.image}")
            sys.exit(1)
    else:
        cfg = Config.load("config.yaml")
        frame = grab_frame(cfg)

    img_pts = collect_points(frame, 4, "1/2 Perspective calibration points (4)")

    print("\nIn which system will you give the point coordinates?")
    print("  [1] metres (local XY, or PL-1992/PL-2000/PL-UTM from the geoportal)")
    print("  [2] WGS 84 - degrees (latitude longitude), also from the geoportal")
    mode = input("Choice [1/2] (default 1): ").strip() or "1"

    world_pts = []
    if mode == "2":
        world_crs = "wgs84"
        print("\nGive WGS 84 for each point as: LATITUDE LONGITUDE")
        print("Accepted formats: '50.0408 22.0001' or '50 2 27 22 0 5' (deg min sec)")
        for i, p in enumerate(img_pts, 1):
            raw = input(f"  point {i} {tuple(p)} -> lat lon: ").strip()
            world_pts.append(parse_latlon(raw))
    else:
        world_crs = "meters"
        print("\nGive the WORLD coordinates (metres) for each point, format: X Y")
        for i, p in enumerate(img_pts, 1):
            raw = input(f"  point {i} {tuple(p)} -> X Y: ").strip().split()
            world_pts.append([float(raw[0]), float(raw[1])])

    use_elev = input(
        "\nInclude the terrain height (above sea level) at the points? [y/N]: "
    ).strip().lower() in ("t", "tak", "y", "yes")
    if use_elev:
        print("\nGive the height (metres above sea level) for each point:")
        for i, p in enumerate(img_pts, 1):
            raw = input(f"  point {i} {tuple(p)} -> height [m]: ").strip()
            world_pts[i - 1].append(float(raw))

    line_pts = collect_points(frame, 2, "2/2 Counting line (2 points)")

    snippet = {
        "speed": {
            "calibration": {
                "world_crs": world_crs,
                "image_points": img_pts,
                "world_points": world_pts,
            }
        },
        "counting": {"line": line_pts},
    }
    print("\n=== Paste the values below into config.yaml ===\n")
    print(yaml.safe_dump(snippet, allow_unicode=True, sort_keys=False))


if __name__ == "__main__":
    main()
