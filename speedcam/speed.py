"""Estimates vehicle speed from a homography (a perspective map from image to road)."""
from __future__ import annotations

import math
import time
from collections import defaultdict, deque

import cv2
import numpy as np


class SpeedEstimator:
    """Maps the point where a vehicle touches the road to metres, then computes speed.

    Calibration uses a homography: 4 or more image points (pixels) are matched to
    known positions on the road plane (metres). For each tracked vehicle we turn its
    position into metres and divide the distance it moved by the time it took.
    """

    def __init__(
        self,
        image_points: list[list[float]] | None,
        world_points: list[list[float]] | None,
        smoothing_window: int = 6,
        min_track_seconds: float = 0.35,
        max_speed_kmh: float = 200.0,
        world_crs: str = "meters",
        min_move_m: float = 1.0,
        ema_alpha: float = 0.35,
        lens: dict | None = None,
        jump_rms_m: float = 1.0,
    ):
        self.H: np.ndarray | None = None
        self._calib_world: np.ndarray | None = None
        self.calibrated = False
        self.uses_elevation = False
        self.fit_error_m: float | None = None
        # Lens model (optional): wide-angle cameras have strong barrel distortion.
        # It bends straight lines on the road, so ONE homography does not fit the
        # whole road (the error grows toward the edges of the picture). If we pass
        # f, cx, cy, k1, k2 (for example from `python -m tools.fit_lens`), we first
        # "straighten" the pixels and only then compute the homography. For a flat
        # road this is exactly the pinhole camera model.
        self.K, self.D = self._lens_matrices(lens)
        if image_points and world_points and len(image_points) >= 4:
            src = self._undistort(np.array(image_points, dtype=np.float64))
            rows = [[float(v) for v in p] for p in world_points]
            # Height above sea level is the 3rd coordinate, if it is given for ALL
            # points. This way the slope of the road counts in the distance.
            has_z = bool(rows) and all(len(r) >= 3 for r in rows)
            horiz = np.array([[r[0], r[1]] for r in rows], dtype=np.float64)
            if str(world_crs).lower() in ("wgs84", "wgs-84", "epsg:4326"):
                # world_points are given as [latitude, longitude, (height)] in degrees / metres.
                horiz = self._wgs84_to_local_meters(horiz)
            if has_z:
                z = np.array([r[2] for r in rows], dtype=np.float64)
                # Project onto the best-fitting (tilted) road plane. This gives 2D
                # coordinates in metres that include the height differences.
                dst = self._project_to_plane(np.column_stack([horiz, z]))
                self.uses_elevation = True
            else:
                dst = horiz
            # Re-centre the world coordinates: metric systems (PL-1992/PL-2000/UTM)
            # give values of hundreds of thousands of metres, which hurts the
            # numbers in the homography. Speed uses DIFFERENCES between positions,
            # so a constant shift changes nothing.
            self._origin = dst.mean(axis=0)
            dst = dst - self._origin
            # calibration points in metres (only for drawing a metre grid)
            self._calib_world = dst.copy()
            self.H, _ = cv2.findHomography(src, dst)
            self.calibrated = self.H is not None
            if self.calibrated:
                res = cv2.perspectiveTransform(src.reshape(-1, 1, 2), self.H).reshape(-1, 2) - dst
                # Mean fit error of the calibration points [m]. Shown in /api/stats for diagnosis.
                self.fit_error_m = float(np.hypot(res[:, 0], res[:, 1]).mean())

        self.smoothing_window = max(2, smoothing_window)
        self.min_track_seconds = min_track_seconds
        self.max_speed_kmh = max_speed_kmh
        self.min_move_m = min_move_m
        self.ema_alpha = min(1.0, max(0.05, ema_alpha))
        # We drop a reading when the points in the window do not lie on a straight
        # line (rms of the regression residuals > jump_rms_m + 2 x position noise
        # at that spot). That is a track that jumped to a neighbouring car (for
        # example two cars side by side on the line -> 175 km/h).
        # 0 = off.
        self.jump_rms_m = jump_rms_m
        self._tracks: dict[int, deque] = defaultdict(lambda: deque(maxlen=64))
        self._last_seen: dict[int, float] = {}
        self._smoothed: dict[int, float] = {}

    @staticmethod
    def _wgs84_to_local_meters(latlon: np.ndarray) -> np.ndarray:
        """Converts [lat, lon] (degrees) to local metres (a flat tangent plane).

        Accurate for small areas (tens or hundreds of metres), like a piece of road.
        """
        lat = latlon[:, 0]
        lon = latlon[:, 1]
        lat0 = float(lat.mean())
        lon0 = float(lon.mean())
        r = 6378137.0  # Earth radius (WGS84)
        east = np.radians(lon - lon0) * r * np.cos(np.radians(lat0))
        north = np.radians(lat - lat0) * r
        return np.column_stack([east, north])

    @staticmethod
    def _project_to_plane(points3d: np.ndarray) -> np.ndarray:
        """Projects 3D points (X, Y, Z in metres) onto the best-fitting plane
        and returns 2D coordinates in metres inside that plane.

        We treat the piece of road as one plane (it may be tilted). The basis in
        the plane is orthonormal, so distances are kept, slope included. Speed
        comes from the slanted distance, not from the flat (horizontal) one.
        Needs at least 3 points that are not on one line (we have 4 or more).
        """
        c = points3d.mean(axis=0)
        q = points3d - c
        # SVD: the first two vectors span the plane, the third is the normal.
        _, _, vt = np.linalg.svd(q, full_matrices=False)
        basis = vt[:2]  # 2x3 orthonormal basis in the plane
        return q @ basis.T

    @staticmethod
    def _lens_matrices(lens: dict | None):
        if not lens:
            return None, None
        try:
            f = float(lens["f"])
            cx, cy = float(lens["cx"]), float(lens["cy"])
            k1, k2 = float(lens.get("k1", 0.0)), float(lens.get("k2", 0.0))
        except (KeyError, TypeError, ValueError):
            return None, None
        if f <= 0:
            return None, None
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
        return K, np.array([k1, k2, 0.0, 0.0, 0.0])

    def _undistort(self, pts: np.ndarray) -> np.ndarray:
        """Image pixels -> pixels of an ideal pinhole camera (same K)."""
        if self.K is None:
            return pts
        return cv2.undistortPoints(
            pts.reshape(-1, 1, 2), self.K, self.D, P=self.K
        ).reshape(-1, 2)

    def to_world(self, pts) -> np.ndarray | None:
        """Vectorised: pixels [[x, y], ...] -> metres on the road plane."""
        if self.H is None:
            return None
        src = self._undistort(np.asarray(pts, dtype=np.float64).reshape(-1, 2))
        return cv2.perspectiveTransform(src.reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def _to_world(self, x: float, y: float) -> tuple[float, float] | None:
        w = self.to_world([[x, y]])
        if w is None:
            return None
        return float(w[0, 0]), float(w[0, 1])

    def update(
        self, track_id: int, image_x: float, image_y: float, ts: float | None = None
    ) -> float | None:
        ts = ts if ts is not None else time.time()
        self._last_seen[track_id] = ts
        w = self.to_world([[image_x, image_y], [image_x + 1.0, image_y], [image_x, image_y + 1.0]])
        if w is None:
            return None
        # position noise of about 3 px, in metres, at this spot in the image
        mpp = max(float(np.hypot(*(w[1] - w[0]))), float(np.hypot(*(w[2] - w[0]))))
        self._tracks[track_id].append((ts, float(w[0, 0]), float(w[0, 1]), 3.0 * mpp))
        return self._compute(track_id)

    def _compute(self, track_id: int) -> float | None:
        pts = list(self._tracks[track_id])
        if len(pts) < 2:
            return None
        # Window: at least ``smoothing_window`` gaps, but made longer until it
        # covers ``min_track_seconds``. A frame count alone is not enough: at 30
        # detections/s, 8 gaps are 0.27 s < 0.35 s, so no reading was made at all
        # (the first, random value stayed). A window measured in time does not
        # depend on the detection rate.
        n = self.smoothing_window + 1
        while n < len(pts) and pts[-1][0] - pts[-n][0] < self.min_track_seconds:
            n += 1
        window = pts[-n:]
        ts = np.array([p[0] for p in window], dtype=np.float64)
        xs = np.array([p[1] for p in window], dtype=np.float64)
        ys = np.array([p[2] for p in window], dtype=np.float64)
        dt = ts[-1] - ts[0]
        if dt < self.min_track_seconds:
            return None
        # Standing vehicle: jitter of the box gives fake movement. If the net
        # move inside the window is smaller than the limit, we call it a stop
        # (0 km/h).
        if math.hypot(xs[-1] - xs[0], ys[-1] - ys[0]) < self.min_move_m:
            self._smoothed[track_id] = 0.0
            return 0.0
        # We get speed from a straight-line fit of position against time (least
        # squares) over ALL points in the window, not from the difference of the
        # two end samples. This averages out the noise of single detections (box
        # shake, perspective), so the reading is steady. It does not jump
        # 40 -> 30 -> 40 for a car that drives at a constant speed.
        tc = ts - ts.mean()
        denom = float(np.dot(tc, tc))
        if denom <= 0.0:
            return None
        vx = float(np.dot(tc, xs - xs.mean()) / denom)
        vy = float(np.dot(tc, ys - ys.mean()) / denom)
        if self.jump_rms_m > 0:
            rx = xs - xs.mean() - vx * tc
            ry = ys - ys.mean() - vy * tc
            rms = math.sqrt(float(np.mean(rx * rx + ry * ry)))
            noise = max(p[3] for p in window)
            if rms > self.jump_rms_m + 2.0 * noise:
                return None  # the track jumped: we skip this reading
        speed_kmh = math.hypot(vx, vy) * 3.6
        if speed_kmh > self.max_speed_kmh:
            return None
        # Extra exponential smoothing (EMA), so that successive readings do not shake.
        prev = self._smoothed.get(track_id)
        if prev is None or prev == 0.0:
            smoothed = speed_kmh
        else:
            smoothed = self.ema_alpha * speed_kmh + (1.0 - self.ema_alpha) * prev
        self._smoothed[track_id] = smoothed
        return round(smoothed, 1)

    def cleanup(self, now: float, ttl: float = 5.0) -> None:
        stale = [tid for tid, t in self._last_seen.items() if now - t > ttl]
        for tid in stale:
            self._tracks.pop(tid, None)
            self._last_seen.pop(tid, None)
            self._smoothed.pop(tid, None)
