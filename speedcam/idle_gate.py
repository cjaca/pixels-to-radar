"""Idle gate: do not run the model when nothing happens on the road.

The camera does not move, so a cheap test (the difference between two shrunken
frames inside the ROI) is enough to tell whether anything moves. The model runs when:

* there is motion in the ROI (or there was in the last ``hold_s`` seconds),
* the last model run saw a vehicle in the ROI (for example a car waiting at the lights),
* ``heartbeat_s`` has passed since the last model run (a regular check).

The motion test. A plain limit like "N pixels changed" does not work at night: snow
under the street lamps and compression noise flicker all the time (in empty frames
more than 1000 pixels are over the limit). So each pixel has its own limit:
``diff_threshold + noise_k x noise``, where "noise" is the typical change of that
pixel, smoothed over time. The map learns only from pixels below the limit, so road
traffic does not raise it. Motion = one compact blob of at least ``min_pixels`` such
pixels (after a morphological opening), not the sum of them.
On a 90 s night recording (3:20, snow) this test slept through about 55% of the
frames without losing a vehicle. With continuous traffic (evening) it simply does
not fall asleep.

Mode ``shadow: true`` skips nothing. The model runs as usual, and the gate
simulates the real mode faithfully: it counts how many model runs it would have
skipped (``skip_pct``) and in how many skipped frames the model saw a vehicle
(``missed_*``). Only when the misses are zero or negligible is it worth turning
shadow off.

The gate does not raise the peak number of detections per second. It saves power and
heat when the road is empty (mostly at night).
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

_K3 = np.ones((3, 3), np.uint8)
_STRONG_CONF = 0.25     # a detection with this confidence counts as a vehicle even without a track
_NOISE_EVERY = 4        # we update the noise map every this many frames (CPU cost)


class IdleGate:
    def __init__(self, cfg: dict | None = None):
        self.configure(cfg)
        self._ref: deque[np.ndarray] = deque(maxlen=self.lag_frames)
        self._noise: np.ndarray | None = None
        self._thr: np.ndarray | None = None
        self._tick = 0
        self._mask: np.ndarray | None = None
        self._mask_key = None
        self._last_motion_t = 0.0
        self._last_infer_t = 0.0
        self._had_vehicle = True     # until the first model run we assume something is there
        self._miss_run = 0
        self.frames = 0
        self.skipped = 0             # skipped model runs (in shadow: the ones it would skip)
        self.missed_frames = 0       # shadow: a skipped frame in which the model saw a vehicle
        self.missed_episodes = 0
        self.missed_longest = 0      # longest run of such frames
        self.last_events: deque[dict] = deque(maxlen=30)
        self.motion_px = 0           # biggest motion blob in the last frame [px]
        # distribution of motion_px (buckets of powers of two), kept apart for frames
        # where the model found something in the ROI and for empty ones. Used to tune
        # the limit in shadow mode
        self.hist = {"empty": [0] * 12, "busy": [0] * 12}
        # shadow: counts on the same traffic, full (all frames) and "gated"
        # (the second tracker sees only the frames the gate would not skip)
        self.paired_full: deque[float] = deque(maxlen=2000)
        self.paired_gated: deque[float] = deque(maxlen=2000)
        self.paired_n = [0, 0]

    def configure(self, cfg: dict | None) -> None:
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", False))
        self.shadow = bool(cfg.get("shadow", True))
        self.diff_threshold = float(cfg.get("diff_threshold", 6))  # fixed part of the limit (0-255)
        self.noise_k = float(cfg.get("noise_k", 4))                # x noise of that pixel
        self.min_pixels = int(cfg.get("min_pixels", 10))           # min. blob (frame shrunk 2x)
        self.hold_s = float(cfg.get("hold_s", 1.5))
        self.heartbeat_s = float(cfg.get("heartbeat_s", 1.0))
        self.lag_frames = max(1, int(cfg.get("lag_frames", 6)))
        self.noise_alpha = float(cfg.get("noise_alpha", 0.02))
        ref = getattr(self, "_ref", None)
        if ref is not None and ref.maxlen != self.lag_frames:
            self._ref = deque(maxlen=self.lag_frames)

    # ------------------------------------------------------------------ motion
    def _roi_mask(self, shape: tuple[int, int], roi_pts: np.ndarray | None) -> np.ndarray | None:
        """Mask of the inside of the ROI (slightly widened), in the coordinates of the gate's shrunken frame."""
        if roi_pts is None:
            return None
        key = (shape, roi_pts.shape, float(roi_pts.sum()))
        if key != self._mask_key:
            mask = np.zeros(shape, np.uint8)
            cv2.fillPoly(mask, [np.round(roi_pts).astype(np.int32)], 255)
            self._mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
            self._mask_key = key
            self._ref.clear()
        return self._mask

    def motion(self, crop: np.ndarray, roi_pts: np.ndarray | None) -> bool:
        """``crop``: the frame given to the model (BGR); ``roi_pts``: the ROI polygon in
        its coordinates (Nx2). Compares with the frame from ``lag_frames`` calls ago."""
        g = crop[:, :, 1] if crop.ndim == 3 else crop
        h, w = g.shape[:2]
        small = cv2.resize(g, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        small = cv2.blur(small, (3, 3))
        mask = self._roi_mask(small.shape[:2], None if roi_pts is None else roi_pts * 0.5)
        if self._ref and self._ref[0].shape != small.shape:
            self._ref.clear()
        if not self._ref:
            self._ref.append(small)
            self._noise = np.full(small.shape, 3.0, np.float32)
            self._thr = None
            self.motion_px = -1
            return True                      # no reference yet: play safe and say "there is motion"
        diff = cv2.absdiff(small, self._ref[0])
        self._ref.append(small)
        if self._thr is None:
            self._thr = self._thr_map()
        hot = cv2.compare(diff, self._thr, cv2.CMP_GT)          # 255 where over the limit
        # Noise map (every ``_NOISE_EVERY`` frames, because it is the only part in
        # float): pixels below the limit learn normally, "hot" ones 10x slower and
        # with clipping. A car does not raise the limit, but constant flicker (snow
        # under a lamp) does, over time.
        self._tick += 1
        if self._tick % _NOISE_EVERY == 0:
            noise = self._noise
            a = self.noise_alpha * _NOISE_EVERY
            rate = np.where(hot > 0, np.float32(0.1 * a), np.float32(a))
            noise += rate * (np.minimum(diff, 4.0 * noise + 2.0) - noise)
            self._thr = self._thr_map()
        if mask is not None:
            hot = cv2.bitwise_and(hot, mask)
        hot = cv2.morphologyEx(hot, cv2.MORPH_OPEN, _K3)
        n, _, stats, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
        self.motion_px = int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
        return self.motion_px >= self.min_pixels

    def _thr_map(self) -> np.ndarray:
        """Limit of each pixel (uint8): fixed part + noise_k x its noise."""
        return np.clip(self.diff_threshold + self.noise_k * self._noise, 0, 255).astype(np.uint8)

    # --------------------------------------------------------------- decision
    def should_skip(self, crop: np.ndarray, roi_pts: np.ndarray | None, now: float) -> bool:
        """True = the road is empty and it is not time for a regular check: no model needed.
        In shadow mode the caller runs the model anyway, and the result goes to ``observe``."""
        self.frames += 1
        if self.motion(crop, roi_pts):
            self._last_motion_t = now
        idle = (now - self._last_motion_t) > self.hold_s and not self._had_vehicle
        skip = idle and (now - self._last_infer_t) < self.heartbeat_s
        if skip:
            self.skipped += 1
        return skip

    def observe(self, skipped: bool, dets: list, tracks: list, now: float) -> None:
        """After a model run. ``dets``: detections in the ROI, ``tracks``: confirmed tracks.
        ``skipped`` = True only in shadow mode (the gate would have skipped this frame).
        Then we do not update the state. We only count whether something would have been missed."""
        vehicle = bool(tracks) or any(d.conf >= _STRONG_CONF for d in dets)
        if self.motion_px >= 0:
            b = min(11, int(self.motion_px).bit_length())   # 0, 1, 2-3, 4-7, 8-15, …
            self.hist["busy" if vehicle else "empty"][b] += 1
        if not skipped:
            self._last_infer_t = now
            self._had_vehicle = vehicle
            self._miss_run = 0
            return
        if not vehicle:
            self._miss_run = 0
            return
        self.missed_frames += 1
        self._miss_run += 1
        self.missed_longest = max(self.missed_longest, self._miss_run)
        if self._miss_run == 1:
            self.missed_episodes += 1
            best = max(list(tracks) + list(dets), key=lambda t: t.conf)
            self.last_events.append({
                "t": round(now, 2), "n": max(len(tracks), len(dets)),
                "conf": round(float(best.conf), 2), "cls": best.cls_name,
                "gp": [round(v) for v in best.ground_point], "motion_px": self.motion_px,
            })

    def paired(self, gated: bool, now: float) -> None:
        """Shadow: a line crossing counted by the full (False) / gated (True) track."""
        (self.paired_gated if gated else self.paired_full).append(now)
        self.paired_n[1 if gated else 0] += 1

    def _paired_unmatched(self, tol: float = 3.0) -> dict:
        """Crossings that only one of the two trackers counted (times; up to ``tol`` seconds apart)."""
        full, gated = list(self.paired_full), list(self.paired_gated)
        out = {}
        for name, a, b in (("only_full", full, gated), ("only_gated", gated, full)):
            b = list(b)
            miss = []
            for t in a:
                j = next((k for k, u in enumerate(b) if abs(u - t) <= tol), None)
                if j is None:
                    miss.append(round(t, 1))
                else:
                    b.pop(j)
            out[name] = miss[-20:]
            out[name + "_n"] = len(miss)
        return out

    def stats(self) -> dict:
        f = max(1, self.frames)
        return {
            "paired": {"full": self.paired_n[0], "gated": self.paired_n[1], **self._paired_unmatched()},
            "mode": "off" if not self.enabled else ("shadow" if self.shadow else "on"),
            "frames": self.frames,
            "skipped": self.skipped,
            "skip_pct": round(100.0 * self.skipped / f, 1),
            "missed_frames": self.missed_frames,
            "missed_episodes": self.missed_episodes,
            "missed_longest": self.missed_longest,
            "motion_px": self.motion_px,
            "hist": self.hist,
            "events": list(self.last_events),
        }
