"""Tracker in road coordinates (metres) instead of image overlap.

Why: ByteTrack pairs a box with a track by IoU between the predicted box and the new
box (times the detector score). A car at 120 km/h close to the camera moves by more
than its own length between two processed frames, so the overlap is ~0 and the car
gets a new ID every few frames; a brand-new track has no velocity yet, so it never
gets its second match and is never shown at all. At night the detector scores are
0.05-0.2, which makes IoU x score even smaller.

Here every detection's ground point (bottom-centre of the box) is mapped to the
road plane with the same calibration the speed uses. A track predicts where the car
should be now from its speed in m/s; a detection is accepted if it lies within a
gate around that point. The gate grows with:
  * the position noise at that spot of the image (metres per pixel: 3 cm near,
    30 cm far away),
  * the time since the last match (a missed frame = more uncertainty),
  * for a track with a single point: the farthest a car can go at ``max_speed_kmh``.
Matching is global (Hungarian), two-stage like ByteTrack: confident boxes first,
then weak boxes may only continue an existing track, never start one.

Daytime fixes (4.12.2026, morning rush, snow):
  * position noise follows the box size (noise_frac): with a fixed 6 px a far,
    20 px car had a 14 m gate, and tracks hopped between far cars and parked ones
    for a minute before taking over a car that then crossed the line uncounted;
  * a track is shown only while it is plausibly a vehicle (vehicle_speed): it
    drives steadily now or it was confidently detected; a dashed lane marking in
    snow (score 0.05-0.4, never moves) stays hidden as "car stopped" no more.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:  # scipy is pulled in by ultralytics; fall back to greedy matching without it
    from scipy.optimize import linear_sum_assignment
except Exception:  # noqa: BLE001
    linear_sum_assignment = None


def _overlap(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Intersection over the SMALLER box: a small duplicate inside a big box -> ~1."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
    return inter / (np.minimum(area(box), area(boxes)) + 1e-9)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / (ua + 1e-9))


@dataclass(eq=False)  # identity: two tracks are never 'equal'
class _GTrack:
    tid: int
    t: list = field(default_factory=list)    # timestamps
    w: list = field(default_factory=list)    # world points (x, y) [m]
    box: np.ndarray | None = None
    conf: float = 0.0
    cls: int = 0
    hits: int = 0
    sigma: float = 0.5                       # position noise at the last point [m]
    strong: int = 0                          # confident boxes among the last 10 hits
    recent: list = field(default_factory=list)  # scores of the last 10 hits
    moving: bool = False                     # drives now (steady motion, not jitter)
    vmax_cap: float = 60.0                   # [m/s] predictions never faster than this

    def velocity(self) -> np.ndarray | None:
        """Least-squares velocity over the last points [m/s]."""
        if len(self.t) < 2:
            return None
        t = np.asarray(self.t[-6:])
        w = np.asarray(self.w[-6:])
        tc = t - t.mean()
        den = float(tc @ tc)
        if den <= 1e-9:
            return None
        return (tc @ (w - w.mean(0))) / den

    def predict(self, now: float) -> tuple[np.ndarray, np.ndarray | None]:
        v = self.velocity()
        p = np.asarray(self.w[-1], float)
        if v is None:
            return p, None
        # predict from the regression line (less noisy than the last point)
        t = np.asarray(self.t[-6:])
        w = np.asarray(self.w[-6:])
        p_fit = w.mean(0) + v * (t[-1] - t.mean())
        sp = float(np.hypot(*v))
        if sp > self.vmax_cap:  # noise, not a car: cap the prediction
            v = v * (self.vmax_cap / sp)
        return p_fit + v * (now - self.t[-1]), v


class GroundTracker:
    def __init__(
        self,
        to_world,
        high_thresh: float = 0.1,
        low_thresh: float = 0.05,
        new_thresh: float = 0.08,
        max_speed_kmh: float = 200.0,
        max_age_s: float = 1.0,
        tentative_age_s: float = 0.35,
        min_hits: int = 2,
        pixel_noise: float = 6.0,
        accel_mps2: float = 6.0,
        dup_dist_m: float = 2.0,
        dup_overlap: float = 0.6,
        nested: float = 0.8,
        merge_iou: float = 0.5,
        rescue_gate: float = 2.0,
        merge_dist_m: float = 2.0,
        merge_dv: float = 3.0,
        vel_gate: float = 0.0,
        noise_frac: float = 0.15,
        size_ratio: float = 0.0,
        vehicle_speed: float = 1.0,
        vehicle_conf: float = 0.5,
        vehicle_hits: int = 3,
        unproven_cost: float = 0.5,
    ):
        """``to_world``: callable mapping Nx2 image points to Nx2 metres (or None)."""
        self.to_world = to_world
        self.high = high_thresh
        self.low = low_thresh
        self.new = new_thresh
        self.vmax = max_speed_kmh / 3.6
        self.max_age = max_age_s
        self.tentative_age = tentative_age_s
        self.min_hits = min_hits
        self.pixel_noise = pixel_noise
        self.accel = accel_mps2
        self.dup = dup_dist_m
        self.dup_overlap = dup_overlap
        self.nested = nested
        self.merge_iou = merge_iou
        self.rescue_gate = rescue_gate
        self.merge_dist_m = merge_dist_m
        self.merge_dv = merge_dv
        self.vel_gate = vel_gate
        # ground-point jitter scales with the box: a 20 px car far away does not
        # jump by 6 px; pixel noise = min(pixel_noise, noise_frac x box height)
        self.noise_frac = noise_frac
        # a box much bigger or smaller than the track's last box is another object
        self.size_ratio = size_ratio
        # A track is shown only while it is plausibly a vehicle: it had vehicle_hits
        # confident boxes (a parked or queued car in daylight scores 0.8), or it
        # drives now: over its last ~1.4 s a straight constant-speed line fits its
        # points (a box that jumped to the next lane dash does not fit) and the
        # speed is >= vehicle_speed m/s and above the noise. A dashed lane marking in
        # snow scores 0.05-0.4 and never drives. 0 = off (show every track).
        self.vehicle_speed = vehicle_speed
        self.vehicle_conf = vehicle_conf
        self.vehicle_hits = vehicle_hits
        self.unproven_cost = unproven_cost
        self.tracks: list[_GTrack] = []
        self._next = 1
        self._pred: dict[int, tuple] = {}   # predictions for the current frame

    def reset(self) -> None:
        self.tracks = []

    # ------------------------------------------------------------------ helpers
    def _world_and_noise(self, gp: np.ndarray, h: np.ndarray | None = None
                         ) -> tuple[np.ndarray, np.ndarray]:
        """World points and position noise [m] = pixel noise x metres-per-pixel (local)."""
        w = self.to_world(gp)
        if w is None:
            return None, None
        # local scale: move the image point by 1 px down and 1 px right
        wy = self.to_world(gp + [0.0, 1.0])
        wx = self.to_world(gp + [1.0, 0.0])
        mpp = np.maximum(np.hypot(*(wy - w).T), np.hypot(*(wx - w).T))
        px = self.pixel_noise
        if self.noise_frac > 0 and h is not None:
            px = np.clip(self.noise_frac * h, 1.5, self.pixel_noise)
        sigma = np.clip(px * mpp, 0.25, 4.0)
        return w, sigma

    def _gate_extra(self, tr: _GTrack, v, dt: float) -> float:
        """Gate radius [m] = 2.5 x hypot(track noise, box noise) + this."""
        if v is None:  # one point so far: the car may be anywhere a fast car can reach
            return self.vmax * dt
        # speed from a few close points is uncertain (far away 2 points 45 ms apart
        # with 1.8 m noise each -> +-56 m/s): widen the gate by that uncertainty
        span = max(1e-3, tr.t[-1] - tr.t[max(0, len(tr.t) - 6)])
        sig_v = min(self.vmax, 2.0 * tr.sigma / span)
        return (0.5 * self.accel * dt * dt + 0.15 * float(np.hypot(*v)) * dt + 0.5
                + self.vel_gate * sig_v * dt)

    def _assign(self, cost: np.ndarray) -> list[tuple[int, int]]:
        if cost.size == 0:
            return []
        if linear_sum_assignment is not None:
            big = 1e6
            c = np.where(np.isfinite(cost), cost, big)
            r, k = linear_sum_assignment(c)
            return [(i, j) for i, j in zip(r, k) if c[i, j] < big]
        pairs, used_r, used_c = [], set(), set()
        for flat in np.argsort(cost, axis=None):
            i, j = np.unravel_index(flat, cost.shape)
            if not np.isfinite(cost[i, j]):
                break
            if i in used_r or j in used_c:
                continue
            pairs.append((int(i), int(j)))
            used_r.add(i)
            used_c.add(j)
        return pairs

    def _cost(self, trs, now, W, S, idx, widen: float = 1.0, H=None) -> np.ndarray:
        cost = np.full((len(trs), len(idx)), np.inf)
        if not len(trs) or not len(idx):
            return cost
        idx = np.asarray(idx, int)
        Wi, Si = W[idx], S[idx]
        Hi = H[idx] if H is not None else None
        for a, tr in enumerate(trs):
            p, v = self._pred[tr.tid] if tr.tid in self._pred else tr.predict(now)
            dt = max(1e-3, now - tr.t[-1])
            d = np.hypot(Wi[:, 0] - p[0], Wi[:, 1] - p[1])
            g = (2.5 * np.hypot(tr.sigma, Si) + self._gate_extra(tr, v, dt)) * widen
            ok = d < g
            if self.size_ratio > 0 and Hi is not None and tr.box is not None:
                th = float(tr.box[3] - tr.box[1])
                if th > 0:
                    r = Hi / th
                    ok &= (r <= self.size_ratio) & (r >= 1.0 / self.size_ratio)
            # normalised distance; tracks with a velocity and proven vehicles preferred
            bonus = ((0.0 if v is not None else 0.3)
                     + (0.0 if self._vehicle(tr) else self.unproven_cost))
            cost[a, ok] = d[ok] / g[ok] + bonus
        return cost

    def _vehicle(self, tr: _GTrack) -> bool:
        return self.vehicle_speed <= 0 or tr.moving or tr.strong >= self.vehicle_hits

    def _drives(self, tr: _GTrack) -> bool:
        """Steady motion over the stored points (up to 30, ~1.4 s)."""
        if len(tr.t) < 4:
            return False
        t = np.asarray(tr.t)
        w = np.asarray(tr.w)
        tc = t - t.mean()
        den = float(tc @ tc)
        span = float(t[-1] - t[0])
        if den <= 1e-9 or span <= 0:
            return False
        v = (tc @ (w - w.mean(0))) / den
        sp = float(np.hypot(*v))
        res = w - w.mean(0) - np.outer(tc, v)
        rms = float(np.sqrt((res ** 2).sum(1).mean()))
        if sp < max(self.vehicle_speed, 4.0 * tr.sigma / span) or rms > 2.0 * tr.sigma + 0.3:
            return False
        if len(t) >= 8:
            # both halves must drive the same way: a still box that jumped once to
            # the next lane dash is still before and after the jump
            k = len(t) // 2
            for a, b in ((0, k), (k, len(t))):
                tt = t[a:b] - t[a:b].mean()
                dd = float(tt @ tt)
                if dd <= 1e-9:
                    return False
                vh = (tt @ (w[a:b] - w[a:b].mean(0))) / dd
                if float(vh @ v) < 0.5 * sp * sp:  # projection < half the speed
                    return False
        return True

    # ------------------------------------------------------------------- update
    def update(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, now: float):
        """Boxes in full-frame pixels. Returns [(tid, box, conf, cls)] of confirmed
        tracks that got a detection in this frame."""
        xyxy = np.asarray(xyxy, float).reshape(-1, 4)
        conf = np.asarray(conf, float).reshape(-1)
        cls = np.asarray(cls, float).reshape(-1)
        keep = conf >= self.low
        xyxy, conf, cls = xyxy[keep], conf[keep], cls[keep]
        # class-agnostic: the same car boxed twice (car + truck, or a box inside a box)
        order = np.argsort(-conf)
        kept: list[int] = []
        for j in order:
            if kept and _overlap(xyxy[j], xyxy[kept]).max() > self.nested:
                continue
            kept.append(int(j))
        xyxy, conf, cls = xyxy[kept], conf[kept], cls[kept]

        # drop expired tracks
        alive = []
        for tr in self.tracks:
            age = now - tr.t[-1]
            if age > self.max_age or (tr.hits < self.min_hits and age > self.tentative_age):
                continue
            alive.append(tr)
        self.tracks = alive

        if len(conf):
            gp = np.column_stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]])
            W, S = self._world_and_noise(gp, xyxy[:, 3] - xyxy[:, 1])
            H = xyxy[:, 3] - xyxy[:, 1]
            if W is None:
                return []
        else:
            W, S, H = np.zeros((0, 2)), np.zeros(0), np.zeros(0)

        self._pred = {tr.tid: tr.predict(now) for tr in self.tracks}
        hi = [j for j in np.argsort(-conf) if conf[j] >= self.high]
        lo = [j for j in np.argsort(-conf) if conf[j] < self.high]
        matched_det: dict[int, _GTrack] = {}

        # stage 1: confident boxes vs all tracks (confirmed first via cost bonus)
        trs = list(self.tracks)
        pairs = self._assign(self._cost(trs, now, W, S, hi, H=H))
        used_tr = set()
        for a, b in pairs:
            matched_det[hi[b]] = trs[a]
            used_tr.add(a)
        # stage 2: weak boxes may only continue confirmed tracks that are still free
        rest = [tr for a, tr in enumerate(trs) if a not in used_tr and tr.hits >= self.min_hits]
        pairs = self._assign(self._cost(rest, now, W, S, lo, H=H))
        for a, b in pairs:
            matched_det[lo[b]] = rest[a]

        # stage 3: a confident box left over is far more likely a car we already
        # follow (its box jumped: blur, a merged pair of headlights) than a new car
        # appearing mid-road -> try free confirmed tracks with a gate x rescue_gate
        free = [tr for tr in self.tracks if tr not in matched_det.values() and tr.hits >= self.min_hits]
        left = [j for j in hi if j not in matched_det]
        if free and left:
            pairs = self._assign(self._cost(free, now, W, S, left, widen=self.rescue_gate, H=H))
            for a, b in pairs:
                matched_det[left[b]] = free[a]

        self._pred = {}  # tracks move now: predictions are stale
        for j, tr in matched_det.items():
            tr.t.append(now)
            tr.w.append(W[j])
            tr.box, tr.conf, tr.cls = xyxy[j], float(conf[j]), int(cls[j])
            tr.sigma = float(S[j])
            tr.hits += 1
            # recent, not lifetime: a car's track that slid onto a lane dash after the
            # car left must not stay 'confident' forever
            tr.recent.append(float(conf[j]))
            if len(tr.recent) > 10:
                del tr.recent[0]
            tr.strong = sum(c >= self.vehicle_conf for c in tr.recent)
            if len(tr.t) > 30:
                del tr.t[:-30], tr.w[:-30]
            if self.vehicle_speed > 0 and tr.strong < self.vehicle_hits:
                tr.moving = self._drives(tr)  # a confident (strong) track needs no test

        # new tracks: confident, unmatched, and not a duplicate box of a car that
        # already has a track (close in metres, or overlapping in the image)
        taken = [W[j] for j in matched_det]
        taken_boxes = [xyxy[j] for j in matched_det]
        for j in hi:
            if j in matched_det or conf[j] < self.new:
                continue
            if any(np.hypot(*(W[j] - q)) < self.dup for q in taken):
                continue
            if taken_boxes and _overlap(xyxy[j], np.array(taken_boxes)).max() > self.dup_overlap:
                continue
            tr = _GTrack(tid=self._next, t=[now], w=[W[j]], box=xyxy[j],
                         conf=float(conf[j]), cls=int(cls[j]), hits=1, sigma=float(S[j]),
                         vmax_cap=self.vmax, strong=int(conf[j] >= self.vehicle_conf),
                         recent=[float(conf[j])])
            self._next += 1
            self.tracks.append(tr)
            taken.append(W[j])
            taken_boxes.append(xyxy[j])

        # two tracks on one car: if their boxes in this frame overlap strongly,
        # keep the older track (it has the longer history) and drop the younger one
        cur = sorted(matched_det.values(), key=lambda tr: tr.tid)
        dead: set[int] = set()
        for a in range(len(cur)):
            if cur[a].tid in dead:
                continue
            for b in range(a + 1, len(cur)):
                if cur[b].tid in dead:
                    continue
                if _iou(cur[a].box, cur[b].box) > self.merge_iou:
                    dead.add(cur[b].tid)
        # ... or if two confirmed tracks predict the same place with the same velocity
        conf_tr = sorted((tr for tr in self.tracks if tr.hits >= self.min_hits and tr.tid not in dead),
                         key=lambda tr: tr.tid)
        pred = [tr.predict(now) for tr in conf_tr]
        mv = [k for k, pr in enumerate(pred) if pr[1] is not None]
        if len(mv) > 1:
            P = np.array([pred[k][0] for k in mv])
            V = np.array([pred[k][1] for k in mv])
            sg = np.array([conf_tr[k].sigma for k in mv])
            D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
            DV = np.hypot(V[:, None, 0] - V[None, :, 0], V[:, None, 1] - V[None, :, 1])
            lim = np.maximum(self.merge_dist_m, np.hypot(sg[:, None], sg[None, :]))
            cand = np.argwhere(np.triu((D < lim) & (DV < self.merge_dv), 1))
            for ia, ib in cand:  # row-major = the order of the plain double loop
                ta, tb = conf_tr[mv[ia]], conf_tr[mv[ib]]
                if ta.tid in dead or tb.tid in dead:
                    continue
                # also the last boxes must overlap in the picture: two cars driving side
                # by side in neighbouring lanes are close in metres far away, but apart here
                if _overlap(ta.box, tb.box[None])[0] > 0.3:
                    dead.add(tb.tid)
        if dead:
            self.tracks = [tr for tr in self.tracks if tr.tid not in dead]
        return [(tr.tid, tr.box, tr.conf, tr.cls) for tr in matched_det.values()
                if tr.hits >= self.min_hits and tr.tid not in dead and self._vehicle(tr)]
