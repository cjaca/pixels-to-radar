"""Cut workshop sample clips out of the continuous recordings (tools/record_stream.py).

    python -m tools.make_samples --at "2026-12-04 07:45" --seconds 60 --name day_rush
    python -m tools.make_samples --at "2026-12-04 07:45" --seconds 60 --name day_rush --hd

* 4K original: stream copy (no quality loss, cut at the nearest keyframe),
* --hd: an extra 1920x1080 H.264 copy — light enough for any laptop in the workshop,
* a full-resolution snapshot (first frame) for picking calibration points.
Output goes to data/samples/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import os
import subprocess


def find_segments(rec_dir: str, start: dt.datetime, seconds: float) -> list[tuple[str, dt.datetime]]:
    """Recording files that overlap [start, start + seconds]."""
    segs = []
    for path in sorted(glob.glob(os.path.join(rec_dir, "*", "cam_*.mp4"))):
        stamp = os.path.basename(path)[4:19]
        segs.append((path, dt.datetime.strptime(stamp, "%Y%m%d_%H%M%S")))
    end = start + dt.timedelta(seconds=seconds)
    out = []
    for i, (path, t0) in enumerate(segs):
        t1 = segs[i + 1][1] if i + 1 < len(segs) else t0 + dt.timedelta(hours=1)
        if t0 < end and t1 > start:
            out.append((path, t0))
    return out


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rec", default="data/recordings")
    ap.add_argument("--out", default="data/samples")
    ap.add_argument("--at", required=True, help='local start time "YYYY-MM-DD HH:MM[:SS]"')
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--name", required=True)
    ap.add_argument("--hd", action="store_true", help="also write a 1080p copy")
    ap.add_argument("--wait", action="store_true",
                    help="sleep until the recordings covering the clip are complete "
                         "(local time; for scheduling clips in the future)")
    args = ap.parse_args()

    fmt = "%Y-%m-%d %H:%M:%S" if args.at.count(":") == 2 else "%Y-%m-%d %H:%M"
    start = dt.datetime.strptime(args.at, fmt)
    if args.wait:
        import time
        ready = start + dt.timedelta(seconds=args.seconds + 11 * 60)  # segment closed
        while dt.datetime.now() < ready:
            time.sleep(min(300.0, max(1.0, (ready - dt.datetime.now()).total_seconds())))
    segs = find_segments(args.rec, start, args.seconds)
    if not segs:
        raise SystemExit("no recording covers that time")
    os.makedirs(args.out, exist_ok=True)
    end = start + dt.timedelta(seconds=args.seconds)
    out4k = os.path.join(args.out, f"{args.name}_4k.mp4")
    # Each overlapping recording file is cut on its own (input -ss on a single file seeks
    # to the keyframe before the offset — the piece starts with a decodable frame), then
    # the pieces are joined with the concat demuxer. Everything is stream copy.
    pieces = []
    for i, (path, t0) in enumerate(segs):
        a = max(0.0, (start - t0).total_seconds())
        b = (end - t0).total_seconds()
        piece = os.path.join(args.out, f".{args.name}.{i}.mp4")
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{a:.2f}",
             "-i", path, "-t", f"{b - a:.2f}", "-map", "0:v:0", "-c", "copy",
             "-avoid_negative_ts", "make_zero", piece])
        pieces.append(piece)
    lst = os.path.join(args.out, f".{args.name}.txt")
    with open(lst, "w") as fh:
        for piece in pieces:
            fh.write(f"file '{os.path.abspath(piece)}'\n")
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", lst, "-c", "copy", "-movflags", "+faststart", out4k])
    for f in pieces + [lst]:
        os.remove(f)
    print("->", out4k)
    snap = os.path.join(args.out, f"{args.name}_snapshot.jpg")
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", out4k,
         "-frames:v", "1", "-q:v", "2", snap])
    print("->", snap)
    if args.hd:
        outhd = os.path.join(args.out, f"{args.name}_1080p.mp4")
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", out4k,
             "-vf", "scale=1920:1080", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
             "-an", "-movflags", "+faststart", outhd])
        print("->", outhd)


if __name__ == "__main__":
    main()
