"""A camera model with lens distortion, fitted to the road calibration points.

A homography from 4 points assumes an ideal pinhole camera. Wide-angle cameras
(UniFi, IP cameras, GoPro) have strong barrel distortion. A straight road looks
bent in the picture, so one homography fits well only near its own points. Farther
away, the error in distance (and in speed) can reach tens of percent.

``fit_lens_model`` takes MORE points (8 or more, best 15-40 spread over the whole
measuring area). It fits a pinhole camera with radial distortion (k1, k2) and
returns the lens parameters (``speed.calibration.lens``) with an honest measure of
accuracy: "leave one out" cross-validation. Each point is predicted by a model
that was fitted WITHOUT it.
"""
from __future__ import annotations

import cv2
import numpy as np

MIN_POINTS = 8


def wgs84_to_local_meters(latlon: np.ndarray) -> np.ndarray:
    """[lat, lon] (degrees) -> local [east, north] in metres."""
    lat, lon = latlon[:, 0], latlon[:, 1]
    lat0, lon0 = float(lat.mean()), float(lon.mean())
    r = 6378137.0
    east = np.radians(lon - lon0) * r * np.cos(np.radians(lat0))
    north = np.radians(lat - lat0) * r
    return np.column_stack([east, north])


def fit_camera(uv: np.ndarray, xy: np.ndarray, size: tuple[int, int], dist: bool = True):
    """A pinhole camera (+ k1, k2) for one view of the plane Z=0.

    The image centre is fixed at the middle of the frame. One view of a plane is
    not enough to find it reliably, and in IP cameras it is very close to the middle.
    Returns (rms_px, K, D, rvec, tvec) or None.
    """
    w, h = size
    obj = np.column_stack([xy, np.zeros(len(xy))]).astype(np.float32)
    img = uv.astype(np.float32).reshape(-1, 1, 2)
    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT
        | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    )
    if not dist:
        flags |= cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2
    best = None
    # Several starting focal lengths (from wide angle to tele). The Levenberg-Marquardt
    # method can be sensitive to where it starts.
    for f0 in (0.3, 0.45, 0.6, 0.8, 1.1):
        K0 = np.array([[f0 * w, 0, w / 2], [0, f0 * w, h / 2], [0, 0, 1]], dtype=np.float64)
        try:
            rms, K, D, rv, tv = cv2.calibrateCamera(
                [obj], [img], (w, h), K0, np.zeros(5), flags=flags
            )
        except cv2.error:
            continue
        if best is None or rms < best[0]:
            best = (rms, K, D, rv[0], tv[0])
    return best


def camera_center(model) -> np.ndarray:
    _, _, _, rv, tv = model
    R, _ = cv2.Rodrigues(rv)
    return -R.T @ tv.ravel()


def project_to_plane(model, uv: np.ndarray) -> np.ndarray:
    """Pixel -> where the camera ray meets the road plane Z=0."""
    _, K, D, rv, _ = model
    und = cv2.undistortPoints(uv.reshape(-1, 1, 2).astype(np.float64), K, D).reshape(-1, 2)
    R, _ = cv2.Rodrigues(rv)
    C = camera_center(model)
    rays = (R.T @ np.column_stack([und, np.ones(len(und))]).T).T
    s = -C[2] / rays[:, 2]
    return C[:2] + rays[:, :2] * s[:, None]


def _loo(uv, xy, size, dist=True) -> np.ndarray:
    errs = np.full(len(uv), np.nan)
    for i in range(len(uv)):
        m = np.arange(len(uv)) != i
        model = fit_camera(uv[m], xy[m], size, dist)
        if model is not None:
            errs[i] = np.hypot(*(project_to_plane(model, uv[i:i + 1])[0] - xy[i]))
    return errs


def _loo_homography(uv, xy) -> np.ndarray:
    errs = np.full(len(uv), np.nan)
    for i in range(len(uv)):
        m = np.arange(len(uv)) != i
        H, _ = cv2.findHomography(uv[m], xy[m])
        if H is not None:
            p = cv2.perspectiveTransform(uv[i:i + 1].reshape(1, 1, 2), H).reshape(2)
            errs[i] = np.hypot(*(p - xy[i]))
    return errs


def _stats(e: np.ndarray) -> dict:
    e = e[np.isfinite(e)]
    if not len(e):
        return {"mean": None, "median": None, "max": None}
    return {"mean": round(float(e.mean()), 3), "median": round(float(np.median(e)), 3),
            "max": round(float(e.max()), 3)}


def fit_lens_model(image_points, world_points, size: tuple[int, int],
                   world_crs: str = "meters", compare: bool = True) -> dict:
    """Fits the lens model. Returns a dict with ``lens`` and diagnostics.

    world_points: [[X, Y(, Z)], ...] in metres (local, PL-2000, PL-1992, UTM) or
    [[lat, lon(, Z)], ...] for ``world_crs: wgs84``. The height is ignored.
    """
    uv = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    world = np.asarray([p[:2] for p in world_points], dtype=np.float64)
    n = len(uv)
    if n < MIN_POINTS or len(world) != n:
        raise ValueError(
            f"The lens model needs at least {MIN_POINTS} points with coordinates "
            f"(got {n}); best 15-40 spread over the whole road."
        )
    if str(world_crs).lower() in ("wgs84", "wgs-84", "epsg:4326"):
        world = wgs84_to_local_meters(world)
    origin = world.mean(axis=0)
    xy = world - origin

    # Survey systems PL-2000/PL-1992 give [north, east] (a left-handed system); the
    # camera model needs a right-handed one. We try both axis orders and keep the better.
    candidates = []
    for swapped in (False, True):
        pts = xy[:, ::-1] if swapped else xy
        model = fit_camera(uv, pts, size)
        if model is not None and camera_center(model)[2] > 0:
            candidates.append((model[0], swapped, model, pts))
    if not candidates:
        raise ValueError("Could not fit the camera model. Check the points.")
    rms, swapped, model, pts = min(candidates, key=lambda c: c[0])
    _, K, D, _, _ = model
    C = camera_center(model)
    w, _ = size

    loo = _loo(uv, pts, size)
    result = {
        "lens": {
            "f": round(float(K[0, 0]), 2),
            "cx": round(float(K[0, 2]), 2),
            "cy": round(float(K[1, 2]), 2),
            "k1": round(float(D.ravel()[0]), 5),
            "k2": round(float(D.ravel()[1]), 5),
        },
        "points": n,
        "image_size": list(size),
        "rms_px": round(float(rms), 2),
        "hfov_deg": round(float(np.degrees(2 * np.arctan(w / 2 / K[0, 0]))), 1),
        "camera_height_m": round(float(C[2]), 2),
        "camera_world": [round(float(v), 2) for v in
                         (origin + (C[:2][::-1] if swapped else C[:2]))],
        "distance_m": [round(float(v), 1) for v in
                       (np.hypot(*(pts - C[:2]).T).min(), np.hypot(*(pts - C[:2]).T).max())],
        "loo_lens": _stats(loo),
        "point_errors_m": [None if not np.isfinite(e) else round(float(e), 3) for e in loo],
    }
    if compare:
        result["loo_homography"] = _stats(_loo_homography(uv, pts))
        result["loo_pinhole"] = _stats(_loo(uv, pts, size, dist=False))
    return result
