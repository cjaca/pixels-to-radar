"""Calibration helpers shared by workshop steps 05–08.

Pixel (u, v) on the image  ->  metres (x, y) on the road plane.

Two models:
  * homography   — 4+ points, assumes a perfect pinhole lens,
  * lens model   — 8+ points, pinhole camera + radial distortion (k1, k2).
                   Needed for wide-angle cameras: straight lanes look curved.
"""
from __future__ import annotations

import csv
import json
import math

import cv2
import numpy as np


# ---------------------------------------------------------------- points file
def load_points(path: str):
    """CSV rows: u, v, X, Y  (pixels, map coordinates). Lines starting with # are comments.

    X, Y may be metres (local, UTM, PL-2000 ...) or "lat, lon" in degrees (Google Maps):
    degrees are detected automatically and converted to local metres.
    """
    uv, world = [], []
    for row in csv.reader(open(path, encoding="utf-8")):
        if not row or row[0].strip().startswith("#") or len(row) < 4:
            continue
        try:
            u, v, a, b = (float(x) for x in row[:4])
        except ValueError:
            continue  # header or not yet filled in
        uv.append((u, v))
        world.append((a, b))
    uv, world = np.array(uv, float), np.array(world, float)
    if len(world) and np.all(np.abs(world[:, 0]) <= 90) and np.all(np.abs(world[:, 1]) <= 180):
        world = latlon_to_metres(world)
    return uv, world


def latlon_to_metres(latlon: np.ndarray) -> np.ndarray:
    """[lat, lon] in degrees -> [east, north] metres around the mean point."""
    lat0, lon0 = latlon.mean(axis=0)
    r = 6378137.0
    east = np.radians(latlon[:, 1] - lon0) * r * math.cos(math.radians(lat0))
    north = np.radians(latlon[:, 0] - lat0) * r
    return np.column_stack([east, north])


# ---------------------------------------------------------------- models
class Calibration:
    """Maps image pixels to road-plane metres. Optional lens model (K, D)."""

    def __init__(self, H, K=None, D=None, origin=(0.0, 0.0)):
        self.H = np.asarray(H, float)
        self.K = None if K is None else np.asarray(K, float)
        self.D = None if D is None else np.asarray(D, float)
        self.origin = np.asarray(origin, float)  # subtracted from world coords (numerics)

    def undistort(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 1, 2)
        if self.K is None:
            return uv
        return cv2.undistortPoints(uv, self.K, self.D, P=self.K)

    def to_world(self, uv) -> np.ndarray:
        """[[u, v], ...] pixels -> [[x, y], ...] metres (relative to origin)."""
        return cv2.perspectiveTransform(self.undistort(uv), self.H).reshape(-1, 2)

    def to_image(self, xy) -> np.ndarray:
        """Inverse mapping (metres -> pixels), used to draw grids.

        Points beyond the horizon (behind the camera) come back as NaN.
        """
        xy = np.asarray(xy, float).reshape(-1, 2)
        p = np.linalg.inv(self.H) @ np.column_stack([xy, np.ones(len(xy))]).T
        ref = np.linalg.inv(self.H) @ np.array([0.0, 0.0, 1.0])  # calibration centre
        p[:, np.sign(p[2]) != np.sign(ref[2])] = np.nan
        und = (p[:2] / p[2]).T
        if self.K is None:
            return und
        # re-apply lens distortion: pixels -> normalised rays -> projectPoints with D
        n = (und - self.K[:2, 2]) / self.K[0, 0]
        pts3 = np.column_stack([n, np.ones(len(n))])
        bad = ~np.isfinite(pts3).all(axis=1)
        pts3[bad] = 0.0
        img, _ = cv2.projectPoints(pts3, np.zeros(3), np.zeros(3), self.K, self.D)
        img = img.reshape(-1, 2)
        # distortion polynomial is only valid inside the field of view
        r = np.hypot(n[:, 0], n[:, 1])
        img[bad | (r > 1.6)] = np.nan
        return img

    # save / load as JSON so later steps don't need to refit
    def save(self, path: str) -> None:
        json.dump({"H": self.H.tolist(),
                   "K": None if self.K is None else self.K.tolist(),
                   "D": None if self.D is None else self.D.ravel().tolist(),
                   "origin": self.origin.tolist()}, open(path, "w"), indent=2)

    @classmethod
    def load(cls, path: str) -> "Calibration":
        d = json.load(open(path))
        return cls(d["H"], d.get("K"), d.get("D"), d.get("origin", (0, 0)))


def fit_homography(uv, world) -> Calibration:
    origin = world.mean(axis=0)
    H, _ = cv2.findHomography(uv, world - origin)
    if H is None:
        raise ValueError("homography failed: points are collinear or duplicated")
    return Calibration(H, origin=origin)


def spread_four(uv) -> list[int]:
    """Indices of 4 points enclosing the largest area (a good minimal calibration)."""
    from itertools import combinations
    hull = cv2.convexHull(np.float32(uv), returnPoints=False).ravel()
    best, best_area = list(hull[:4]), -1.0
    for combo in combinations(hull, 4):
        area = cv2.contourArea(cv2.convexHull(np.float32(uv[list(combo)])))
        if area > best_area:
            best, best_area = list(combo), area
    return best


def fit_lens(uv, world, image_size) -> tuple[Calibration, dict]:
    """Pinhole camera + k1, k2 from ONE view of a flat road (needs 8+ points).

    The principal point is fixed at the image centre (cannot be recovered from a
    single planar view). Returns the calibration and diagnostics.
    """
    w, h = image_size
    origin = world.mean(axis=0)
    best = None
    # Map coordinates like PL-2000 are [north, east] (left-handed): try both axis orders.
    for swap in (False, True):
        xy = (world - origin)[:, ::-1] if swap else world - origin
        obj = np.column_stack([xy, np.zeros(len(xy))]).astype(np.float32)
        for f0 in (0.3, 0.45, 0.6, 0.8, 1.1):
            K0 = np.array([[f0 * w, 0, w / 2], [0, f0 * w, h / 2], [0, 0, 1]])
            flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT
                     | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST
                     | cv2.CALIB_FIX_K3)
            try:
                rms, K, D, rv, tv = cv2.calibrateCamera(
                    [obj], [uv.astype(np.float32).reshape(-1, 1, 2)], (w, h), K0,
                    np.zeros(5), flags=flags)
            except cv2.error:
                continue
            R, _ = cv2.Rodrigues(rv[0])
            height = float((-R.T @ tv[0].ravel())[2])
            if height > 0 and (best is None or rms < best[0]):
                best = (rms, K, D, height, R, tv[0])
    rms, K, D, height, R, tv = best
    cam = Calibration(np.eye(3), K, D, origin)
    # with distortion removed, the road plane is an exact homography of the image
    H, _ = cv2.findHomography(cam.undistort(uv).reshape(-1, 2), world - origin)
    cam.H = H
    info = {"rms_px": rms, "f_px": K[0, 0], "k1": D.ravel()[0], "k2": D.ravel()[1],
            "camera_height_m": height,
            "hfov_deg": math.degrees(2 * math.atan(w / 2 / K[0, 0]))}
    return cam, info


def leave_one_out(uv, world, fit) -> np.ndarray:
    """Honest accuracy: predict each point with a model fitted WITHOUT it [metres]."""
    errs = []
    for i in range(len(uv)):
        keep = np.arange(len(uv)) != i
        cal = fit(uv[keep], world[keep])
        p = cal.to_world(uv[i:i + 1])[0] + cal.origin
        errs.append(np.hypot(*(p - world[i])))
    return np.array(errs)


# ---------------------------------------------------------------- drawing
def draw_grid(img, cal: Calibration, world, step=5.0, margin=30.0, color=(0, 255, 255),
              thickness=2):
    """Draw a metric grid (every `step` metres) around the calibration points.

    The grid is rotated to the main direction of the points (usually along the road),
    so grid lines should run PARALLEL to straight lane markings. If they visibly bend
    away from the lanes, the calibration is wrong there.
    """
    rel = np.asarray(world, float) - cal.origin
    c = rel.mean(axis=0)
    _, _, vt = np.linalg.svd(rel - c)
    ax = vt  # rows: along-road, across-road unit vectors
    loc = (rel - c) @ ax.T
    (a0, b0), (a1, b1) = loc.min(axis=0) - margin, loc.max(axis=0) + margin
    h, w = img.shape[:2]
    lines = []
    for a in np.arange(np.floor(a0 / step) * step, a1 + step, step):
        lines.append(np.column_stack([np.full(300, a), np.linspace(b0, b1, 300)]))
    for b in np.arange(np.floor(b0 / step) * step, b1 + step, step):
        lines.append(np.column_stack([np.linspace(a0, a1, 300), np.full(300, b)]))
    for line in lines:
        p = cal.to_image(c + line @ ax)
        ok = np.isfinite(p).all(axis=1) & (np.abs(p[:, 0]) < 3 * w) & (np.abs(p[:, 1]) < 3 * h)
        idx = np.flatnonzero(ok)  # draw each continuous visible run separately
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(run) > 1:
                cv2.polylines(img, [p[run].astype(np.int32)], False, color, thickness, cv2.LINE_AA)
    return img


def speed_kmh(times, xy) -> float | None:
    """Least-squares velocity over a window of positions (robust to box jitter)."""
    t = np.asarray(times, float)
    if len(t) < 3 or t[-1] - t[0] < 0.3:
        return None
    xy = np.asarray(xy, float)
    tc = t - t.mean()
    v = (tc @ (xy - xy.mean(axis=0))) / (tc @ tc)
    return float(np.hypot(*v) * 3.6)
