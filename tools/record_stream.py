"""Continuous recording of the camera stream into files (the original, no new compression).

Independent of the app: a separate RTSP/RTSPS connection. ffmpeg copies the stream
1:1 (``-c copy``: no CPU/GPU load, quality identical to the camera) and cuts it into
MP4 segments aligned to the clock (every 10 min by default). Later the recordings
are test material: playback through the pipeline (``camera.source: file.mp4``),
benchmarks, the constant-speed test (``tools.replay_speeds``) and samples for workshops.

    python -m tools.record_stream                         # do Ctrl+C
    python -m tools.record_stream --until "2026-12-05 12:00"
    python -m tools.record_stream --out data/recordings --segment 600 --min-free-gb 30

Robustness:
  * fragmented MP4: a file that was cut off in the middle (power loss, restart) still opens,
  * a broken connection = ffmpeg is started again after a few seconds,
  * it stops when less than --min-free-gb is left on the disk (it will not fill the system),
  * the camera address comes from config.yaml (the token does not go into compose/README files).
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import shutil
import signal
import subprocess
import sys
import time

import yaml

_log = logging.getLogger("record_stream")
_stop = False


def _on_signal(signum, _frame):  # noqa: ANN001
    global _stop
    _stop = True
    _log.info("signal %s: finishing after the current segment", signum)


def redact(text: str) -> str:
    """Hides the path/token of an RTSP address in the logs."""
    if "://" not in text:
        return text
    scheme, rest = text.split("://", 1)
    host = rest.split("/", 1)[0].rsplit("@", 1)[-1]
    return f"{scheme}://{host}/<hidden>"


def free_gb(path: str) -> float:
    return shutil.disk_usage(path).free / 1e9


def build_cmd(source: str, out_dir: str, segment: int, audio: bool) -> list[str]:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostdin"]
    if source.lower().startswith(("rtsp://", "rtsps://")):
        # (no -timeout/-stimeout: their meaning changes between ffmpeg versions;
        #  a frozen connection is found by the watchdog in main(), when the file stops growing)
        cmd += ["-rtsp_transport", "tcp"]
    cmd += ["-i", source, "-map", "0:v:0"]
    if audio:
        cmd += ["-map", "0:a:0?"]
    cmd += [
        "-c", "copy",
        "-f", "segment",
        "-segment_time", str(segment),
        "-segment_atclocktime", "1",
        "-reset_timestamps", "1",
        "-strftime", "1",
        "-segment_format", "mp4",
        # fragmented MP4: each fragment, starting at a key frame, can be read at once
        "-segment_format_options", "movflags=+frag_keyframe+empty_moov+default_base_moof",
        os.path.join(out_dir, "%Y-%m-%d", "cam_%Y%m%d_%H%M%S.mp4"),
    ]
    return cmd


def ensure_day_dirs(out_dir: str) -> None:
    """ffmpeg does not create folders, so we create today and tomorrow (a segment at midnight)."""
    now = dt.datetime.now()
    for d in (now, now + dt.timedelta(days=1)):
        os.makedirs(os.path.join(out_dir, d.strftime("%Y-%m-%d")), exist_ok=True)


def newest_size(out_dir: str) -> tuple[str, int]:
    """The newest segment and its size, used to detect a frozen stream."""
    best, best_m = ("", 0), 0.0
    for d in sorted(os.listdir(out_dir))[-2:]:
        full = os.path.join(out_dir, d)
        if not os.path.isdir(full):
            continue
        for f in os.listdir(full):
            path = os.path.join(full, f)
            m = os.path.getmtime(path)
            if m > best_m:
                best_m, best = m, (path, os.path.getsize(path))
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-c", "--config", default="config.yaml")
    ap.add_argument("--source", help="stream address (default: camera.source from the config)")
    ap.add_argument("--out", default="data/recordings")
    ap.add_argument("--segment", type=int, default=600, help="length of a file [s]")
    ap.add_argument("--until", default=os.environ.get("RECORD_UNTIL") or None,
                    help='end of recording, local time "YYYY-MM-DD HH:MM" (or env RECORD_UNTIL)')
    ap.add_argument("--min-free-gb", type=float, default=30.0)
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--stall", type=float, default=60.0,
                    help="restart ffmpeg after this many seconds without the file growing")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    source = args.source
    if not source:
        cfg = yaml.safe_load(open(args.config, encoding="utf-8")) or {}
        cam = dict(cfg.get("camera") or {})
        # the camera address is kept outside the repository: config.local.yaml or an environment variable
        local = os.path.splitext(args.config)[0] + ".local.yaml"
        if os.path.isfile(local):
            cam.update((yaml.safe_load(open(local, encoding="utf-8")) or {}).get("camera") or {})
        source = os.environ.get("SPEEDCAM_CAMERA_SOURCE") or str(cam.get("source", "") or "")
    if not source:
        raise SystemExit("No source: give --source or camera.source in the config")
    until = dt.datetime.strptime(args.until, "%Y-%m-%d %H:%M") if args.until else None
    os.makedirs(args.out, exist_ok=True)
    _log.info("recording %s -> %s (segment %d s, until %s, free %.0f GB)",
              redact(source), args.out, args.segment, until or "interrupt", free_gb(args.out))

    while not _stop:
        if until and dt.datetime.now() >= until:
            _log.info("reached --until, done")
            break
        if free_gb(args.out) < args.min_free_gb:
            _log.error("not enough space (%.1f GB < %.0f GB), stopping", free_gb(args.out), args.min_free_gb)
            break
        ensure_day_dirs(args.out)
        proc = subprocess.Popen(build_cmd(source, args.out, args.segment, not args.no_audio),
                                stdin=subprocess.DEVNULL)
        started = time.time()
        last_size, last_growth = newest_size(args.out), time.time()
        # We watch the end time, the free disk space and the folder for the next day.
        while proc.poll() is None:
            time.sleep(5)
            ensure_day_dirs(args.out)
            over = until and dt.datetime.now() >= until
            full = free_gb(args.out) < args.min_free_gb
            size = newest_size(args.out)
            if size != last_size:
                last_size, last_growth = size, time.time()
            elif time.time() - last_growth > args.stall:
                _log.warning("no new data for %.0f s, restarting ffmpeg", args.stall)
                proc.kill()
                proc.wait()
                break
            if _stop or over or full:
                proc.send_signal(signal.SIGINT)  # ffmpeg closes the current file
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
        if _stop:
            break
        rc = proc.returncode
        alive = time.time() - started
        _log.warning("ffmpeg ended (code %s after %.0f s), trying again in 5 s", rc, alive)
        time.sleep(5 if alive > 60 else 15)
    _log.info("recording finished")
    sys.exit(0)


if __name__ == "__main__":
    main()
