"""Short clips from the continuous recordings (tools.record_stream), for browsing the fastest cars.

The recorder writes 10-minute files ``<dir>/<YYYY-MM-DD>/cam_YYYYmmdd_HHMMSS.mp4``
named with local time (``recordings.timezone``, default Europe/Warsaw). We cut a
clip on request (ffmpeg, low priority, one at a time) and keep it in a cache.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
from datetime import datetime, timedelta

try:
    from zoneinfo import ZoneInfo
except Exception:  # noqa: BLE001
    ZoneInfo = None

_cut_lock = threading.Lock()


def _tz(name: str | None):
    if not name or ZoneInfo is None:
        return None
    try:
        return ZoneInfo(name)
    except Exception:  # noqa: BLE001
        return None


def local_dt(ts: float, tz_name: str | None) -> datetime:
    tz = _tz(tz_name)
    return datetime.fromtimestamp(ts, tz) if tz else datetime.fromtimestamp(ts)


def find_recording(rec_dir: str, ts: float, tz_name: str | None,
                   max_len_s: float = 620.0) -> tuple[str, float] | None:
    """(file, second in the file) of the recording that contains the moment ``ts``."""
    t = local_dt(ts, tz_name)
    best = None
    for day in sorted({t.date(), (t - timedelta(seconds=max_len_s)).date()}):
        d = os.path.join(rec_dir, day.isoformat())
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for f in names:
            if not (f.startswith("cam_") and f.endswith(".mp4")):
                continue
            try:
                start = datetime.strptime(f[4:19], "%Y%m%d_%H%M%S").replace(tzinfo=t.tzinfo)
            except ValueError:
                continue
            off = (t - start).total_seconds()
            if 0 <= off < max_len_s and (best is None or off < best[1]):
                best = (os.path.join(d, f), off)
    return best


def cut_clip(src: str, offset_s: float, dst: str, pre_s: float = 6.0,
             duration_s: float = 10.0, width: int = 1280) -> bool:
    """Cuts ``duration_s`` seconds, starting ``pre_s`` before the event (H.264 for <video>)."""
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    tmp = dst + ".part.mp4"
    cmd = ["ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
           "-ss", f"{max(0.0, offset_s - pre_s):.2f}", "-i", src, "-t", f"{duration_s:.1f}",
           "-an", "-vf", f"scale={width}:-2", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "26", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp]
    if shutil.which("nice"):
        cmd = ["nice", "-n", "19"] + cmd
    with _cut_lock:  # one encode at a time: the live detector shares this CPU
        if os.path.exists(dst):
            return True
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=180, check=False)
        except Exception:  # noqa: BLE001
            return False
        if r.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) < 1000:
            try:
                os.remove(tmp)
            except OSError:
                pass
            return False
        os.replace(tmp, dst)
    return True


def prune(clip_dir: str, keep: int = 300) -> None:
    """Clip cache: keep the ``keep`` newest clips."""
    try:
        files = [os.path.join(clip_dir, f) for f in os.listdir(clip_dir) if f.endswith(".mp4")
                 and not f.endswith(".part.mp4")]
    except OSError:
        return
    files.sort(key=os.path.getmtime, reverse=True)
    for f in files[keep:]:
        try:
            os.remove(f)
        except OSError:
            pass
