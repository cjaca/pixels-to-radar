"""Counts vehicles that cross a virtual line."""
from __future__ import annotations


class LineCounter:
    """Counts passes at the moment the centre/base of a vehicle crosses the line.

    The direction depends on the side of the line the vehicle came from:
    'down' (toward the positive side) or 'up'.
    """

    def __init__(self, line: list[list[float]], forget_after_seconds: float = 5.0):
        (self.x1, self.y1), (self.x2, self.y2) = line
        self.forget_after = forget_after_seconds
        self._len2 = (self.x2 - self.x1) ** 2 + (self.y2 - self.y1) ** 2 or 1.0
        self._last_side: dict[int, float] = {}
        self._counted: set[int] = set()
        self._last_seen: dict[int, float] = {}

    def _side(self, x: float, y: float) -> float:
        return (self.x2 - self.x1) * (y - self.y1) - (self.y2 - self.y1) * (x - self.x1)

    def _within_segment(self, x: float, y: float) -> bool:
        """Does the point, projected onto the line, fall BETWEEN its ends (the counting zone)?"""
        t = ((x - self.x1) * (self.x2 - self.x1) + (y - self.y1) * (self.y2 - self.y1)) / self._len2
        return -0.02 <= t <= 1.02

    def update(self, track_id: int, x: float, y: float, ts: float):
        """Returns (crossed: bool, direction: str|None)."""
        self._last_seen[track_id] = ts
        side = self._side(x, y)
        prev = self._last_side.get(track_id)
        self._last_side[track_id] = side

        if (
            prev is not None
            and prev != 0
            and side != 0
            and (prev > 0) != (side > 0)
            and track_id not in self._counted
            and self._within_segment(x, y)
        ):
            self._counted.add(track_id)
            direction = "down" if side > 0 else "up"
            return True, direction
        return False, None

    def cleanup(self, now: float) -> None:
        stale = [
            tid for tid, t in self._last_seen.items() if now - t > self.forget_after
        ]
        for tid in stale:
            self._last_side.pop(tid, None)
            self._counted.discard(tid)
            self._last_seen.pop(tid, None)
