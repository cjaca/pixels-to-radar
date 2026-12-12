"""Permanent storage of counts and speed measurements in SQLite."""
from __future__ import annotations

import sqlite3
import threading
import time
from datetime import datetime


class Database:
    def __init__(self, path: str):
        self._lock = threading.Lock()
        self._conn = self._connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()

    @staticmethod
    def _connect(path: str) -> sqlite3.Connection:
        return sqlite3.connect(path, check_same_thread=False)

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vehicles (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts        REAL    NOT NULL,
                    day       TEXT    NOT NULL,
                    hour      INTEGER NOT NULL,
                    speed_kmh REAL,
                    direction TEXT,
                    vclass    TEXT
                )
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_day ON vehicles(day)")
            # Captures (the gallery): photos of vehicles that went over the speed limit.
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS captures (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts        REAL    NOT NULL,
                    day       TEXT    NOT NULL,
                    speed_kmh REAL,
                    direction TEXT,
                    vclass    TEXT,
                    image     TEXT    NOT NULL,
                    video     TEXT
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cap_ts ON captures(ts)"
            )
            # Migration of existing databases (add the column video if it is missing).
            cols = [r[1] for r in self._conn.execute(
                "PRAGMA table_info(captures)"
            ).fetchall()]
            if "video" not in cols:
                self._conn.execute("ALTER TABLE captures ADD COLUMN video TEXT")
            self._conn.commit()

    def add_vehicle(
        self,
        speed_kmh: float | None,
        direction: str | None,
        vclass: str | None,
        ts: float | None = None,
    ) -> None:
        ts = ts if ts is not None else time.time()
        dt = datetime.fromtimestamp(ts)
        with self._lock:
            self._conn.execute(
                "INSERT INTO vehicles (ts, day, hour, speed_kmh, direction, vclass) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (ts, dt.strftime("%Y-%m-%d"), dt.hour, speed_kmh, direction, vclass),
            )
            self._conn.commit()

    # ---------------------------------------------------------------- captures
    def add_capture(
        self,
        image: str,
        speed_kmh: float | None,
        direction: str | None,
        vclass: str | None,
        ts: float | None = None,
    ) -> int:
        ts = ts if ts is not None else time.time()
        dt = datetime.fromtimestamp(ts)
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO captures (ts, day, speed_kmh, direction, vclass, image) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (ts, dt.strftime("%Y-%m-%d"), speed_kmh, direction, vclass, image),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def set_capture_video(self, capture_id: int, video: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE captures SET video = ? WHERE id = ?", (video, capture_id)
            )
            self._conn.commit()

    def count_captures(self) -> int:
        rows = self._query("SELECT COUNT(*) AS c FROM captures")
        return rows[0]["c"] if rows else 0

    def captures(self, limit: int = 60, offset: int = 0) -> list[dict]:
        rows = self._query(
            "SELECT id, ts, speed_kmh, direction, vclass, image, video FROM captures "
            "ORDER BY ts DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        return [self._capture_row(r) for r in rows]

    def capture(self, capture_id: int) -> dict | None:
        rows = self._query(
            "SELECT id, ts, speed_kmh, direction, vclass, image, video FROM captures "
            "WHERE id = ?",
            (capture_id,),
        )
        return self._capture_row(rows[0]) if rows else None

    def oldest_captures(self, limit: int) -> list[dict]:
        """Captures to delete when the file limit is reached: the slowest first
        (and the oldest among them), so the gallery keeps the fastest cars."""
        if limit <= 0:
            return []
        rows = self._query(
            "SELECT id, image, video FROM captures "
            "ORDER BY COALESCE(speed_kmh, 0) ASC, ts ASC LIMIT ?",
            (limit,),
        )
        return [
            {"id": r["id"], "image": r["image"], "video": r["video"]} for r in rows
        ]

    def delete_capture(self, capture_id: int) -> dict | None:
        """Deletes the capture record and returns the file names (to delete from disk)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT image, video FROM captures WHERE id = ?", (capture_id,)
            ).fetchone()
            if row is None:
                return None
            self._conn.execute("DELETE FROM captures WHERE id = ?", (capture_id,))
            self._conn.commit()
            return {"image": row["image"], "video": row["video"]}

    @staticmethod
    def _capture_row(r: sqlite3.Row) -> dict:
        dt = datetime.fromtimestamp(r["ts"])
        keys = r.keys()
        return {
            "id": r["id"],
            "ts": r["ts"],
            "date": dt.strftime("%Y-%m-%d"),
            "time": dt.strftime("%H:%M:%S"),
            "datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "speed_kmh": round(r["speed_kmh"], 1)
            if r["speed_kmh"] is not None
            else None,
            "direction": r["direction"],
            "vclass": r["vclass"],
            "image": r["image"],
            "video": r["video"] if "video" in keys else None,
        }

    def _query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    def count_today(self) -> int:
        today = datetime.now().strftime("%Y-%m-%d")
        rows = self._query("SELECT COUNT(*) AS c FROM vehicles WHERE day = ?", (today,))
        return rows[0]["c"] if rows else 0

    def count_total(self) -> int:
        rows = self._query("SELECT COUNT(*) AS c FROM vehicles")
        return rows[0]["c"] if rows else 0

    def avg_speed_today(self) -> float | None:
        today = datetime.now().strftime("%Y-%m-%d")
        rows = self._query(
            "SELECT AVG(speed_kmh) AS a FROM vehicles "
            "WHERE day = ? AND speed_kmh IS NOT NULL",
            (today,),
        )
        return round(rows[0]["a"], 1) if rows and rows[0]["a"] is not None else None

    def max_speed_today(self) -> float | None:
        today = datetime.now().strftime("%Y-%m-%d")
        rows = self._query(
            "SELECT MAX(speed_kmh) AS m FROM vehicles "
            "WHERE day = ? AND speed_kmh > 0",
            (today,),
        )
        return round(rows[0]["m"], 1) if rows and rows[0]["m"] is not None else None

    def counts_by_direction_today(self) -> dict[str, int]:
        today = datetime.now().strftime("%Y-%m-%d")
        rows = self._query(
            "SELECT direction, COUNT(*) AS c FROM vehicles "
            "WHERE day = ? GROUP BY direction",
            (today,),
        )
        return {r["direction"]: r["c"] for r in rows if r["direction"]}

    def counts_by_class_today(self) -> dict[str, int]:
        today = datetime.now().strftime("%Y-%m-%d")
        rows = self._query(
            "SELECT vclass, COUNT(*) AS c FROM vehicles "
            "WHERE day = ? GROUP BY vclass ORDER BY c DESC",
            (today,),
        )
        return {r["vclass"]: r["c"] for r in rows if r["vclass"]}

    def hourly_today(self) -> list[int]:
        today = datetime.now().strftime("%Y-%m-%d")
        rows = self._query(
            "SELECT hour, COUNT(*) AS c FROM vehicles WHERE day = ? GROUP BY hour",
            (today,),
        )
        buckets = [0] * 24
        for r in rows:
            buckets[int(r["hour"])] = r["c"]
        return buckets

    def daily_history(self, days: int = 14) -> list[dict]:
        rows = self._query(
            "SELECT day, COUNT(*) AS c, AVG(speed_kmh) AS a "
            "FROM vehicles GROUP BY day ORDER BY day DESC LIMIT ?",
            (days,),
        )
        return [
            {
                "day": r["day"],
                "count": r["c"],
                "avg_speed": round(r["a"], 1) if r["a"] is not None else None,
            }
            for r in reversed(rows)
        ]

    def top_speeds(self, limit: int = 10) -> list[dict]:
        rows = self._query(
            "SELECT ts, speed_kmh, direction, vclass FROM vehicles "
            "WHERE speed_kmh IS NOT NULL AND speed_kmh > 0 "
            "ORDER BY speed_kmh DESC, ts DESC LIMIT ?",
            (limit,),
        )
        return [
            {
                "speed_kmh": round(r["speed_kmh"], 1),
                "date": datetime.fromtimestamp(r["ts"]).strftime("%Y-%m-%d"),
                "time": datetime.fromtimestamp(r["ts"]).strftime("%H:%M:%S"),
                "direction": r["direction"],
                "vclass": r["vclass"],
            }
            for r in rows
        ]

    def top_vehicles(self, limit: int = 50, since_ts: float = 0.0) -> list[dict]:
        """The fastest measurements since ``since_ts``, plus the gallery capture of the
        same car (saved at the same moment with the same speed), if one exists."""
        rows = self._query(
            "SELECT id, ts, speed_kmh, direction, vclass FROM vehicles "
            "WHERE speed_kmh IS NOT NULL AND speed_kmh > 0 AND ts >= ? "
            "ORDER BY speed_kmh DESC, ts DESC LIMIT ?",
            (since_ts, limit),
        )
        out = []
        for r in rows:
            caps = self._query(
                "SELECT id, ts, speed_kmh, direction, vclass, image, video FROM captures "
                "WHERE ts BETWEEN ? AND ? AND ABS(COALESCE(speed_kmh, -1) - ?) < 0.5",
                (r["ts"] - 2, r["ts"] + 2, r["speed_kmh"]),
            )
            caps = sorted(caps, key=lambda c: abs(c["ts"] - r["ts"]))
            cap = self._capture_row(caps[0]) if caps else None
            out.append({
                "id": r["id"],
                "ts": r["ts"],
                "speed_kmh": round(r["speed_kmh"], 1),
                "direction": r["direction"],
                "vclass": r["vclass"],
                "capture": cap,
            })
        return out

    def vehicle(self, vehicle_id: int) -> dict | None:
        rows = self._query(
            "SELECT id, ts, speed_kmh, direction, vclass FROM vehicles WHERE id = ?",
            (vehicle_id,),
        )
        return dict(rows[0]) if rows else None

    def recent(self, limit: int = 15) -> list[dict]:
        rows = self._query(
            "SELECT ts, speed_kmh, direction, vclass FROM vehicles "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        )
        return [
            {
                "ts": r["ts"],
                "time": datetime.fromtimestamp(r["ts"]).strftime("%H:%M:%S"),
                "speed_kmh": round(r["speed_kmh"], 1)
                if r["speed_kmh"] is not None
                else None,
                "direction": r["direction"],
                "vclass": r["vclass"],
            }
            for r in rows
        ]
