"""Fits a lens model (focal length + distortion) to the calibration points.

It does the same as the "Fit lens model" button on the /calibrate page, but from the
command line. Details of the method: speedcam/lens.py.

    python -m tools.fit_lens                 # points from config.yaml
    python -m tools.fit_lens --write         # + save speed.calibration.lens
    python -m tools.fit_lens --csv pts.csv   # rows u,v,X,Y (pixels, metres)
"""
from __future__ import annotations

import argparse
import csv

import yaml

from speedcam.config import save_updates
from speedcam.lens import fit_lens_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-c", "--config", default="config.yaml")
    ap.add_argument("--csv", help="a file u,v,X,Y instead of the points from the config")
    ap.add_argument("--crs", help="meters | wgs84 (default: from the config)")
    ap.add_argument("--width", type=int, help="image width (default: calibration_ref_width)")
    ap.add_argument("--height", type=int)
    ap.add_argument("--write", action="store_true", help="save speed.calibration.lens")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8")) or {}
    cam = cfg.get("camera") or {}
    w = args.width or int(cam.get("calibration_ref_width") or cam.get("width") or 0)
    h = args.height or int(cam.get("calibration_ref_height") or cam.get("height") or 0)
    if not (w and h):
        raise SystemExit("Give --width/--height (the resolution in which the points were clicked).")

    cal = (cfg.get("speed") or {}).get("calibration") or {}
    if args.csv:
        rows = [r for r in csv.reader(open(args.csv, encoding="utf-8"))
                if r and not r[0].lstrip().startswith("#")]
        uv = [[float(r[0]), float(r[1])] for r in rows]
        world = [[float(r[2]), float(r[3])] for r in rows]
        crs = args.crs or "meters"
    else:
        uv, world = cal.get("image_points") or [], cal.get("world_points") or []
        crs = args.crs or cal.get("world_crs", "meters")

    try:
        r = fit_lens_model(uv, world, (w, h), crs)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    def fmt(s):
        return f"mean {s['mean']:5.2f} m   median {s['median']:5.2f} m   max {s['max']:5.2f} m"

    lens = r["lens"]
    print(f"points: {r['points']}, image {w}×{h}")
    print("cross-validation (each point predicted by a model fitted without it):")
    print(f"  homography                  {fmt(r['loo_homography'])}")
    print(f"  camera without distortion   {fmt(r['loo_pinhole'])}")
    print(f"  camera with distortion (k1,k2)  {fmt(r['loo_lens'])}")
    print(f"model: reprojection rms {r['rms_px']} px, f = {lens['f']} px "
          f"(horizontal field of view {r['hfov_deg']:.0f}°), k1 = {lens['k1']}, k2 = {lens['k2']}")
    print(f"camera: {r['camera_height_m']:.1f} m above the road; world coordinates ≈ "
          f"{r['camera_world'][0]:.2f}, {r['camera_world'][1]:.2f}")
    print(f"horizontal distance camera→points: {r['distance_m'][0]:.0f}–{r['distance_m'][1]:.0f} m")
    errs = r["point_errors_m"]
    worst = sorted(range(len(errs)), key=lambda i: -(errs[i] or 0))[:3]
    print("weakest points (no.: error), worth checking:",
          ", ".join(f"#{i + 1}: {errs[i]:.2f} m" for i in worst))
    if args.write:
        save_updates(args.config, {"speed": {"calibration": {"lens": lens}}})
        print(f"saved speed.calibration.lens in {args.config}: {lens}")
    else:
        print("lens:", lens, "(add --write to save it)")


if __name__ == "__main__":
    main()
