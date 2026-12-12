"""Runs the whole app without a camera, on a sample recording played in a loop.

    python run_sample.py              # day: 45 s at noon
    python run_sample.py night        # night: 30 s
    python run_sample.py --port 8010  # another dashboard port

The dashboard starts with a copy of a real database (42,620 passes), so the charts are
not empty. Dashboard: http://localhost:8000
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SAMPLE = os.path.join(ROOT, "sample")
CLIPS = {"day": "cam_20261205_114028.mp4", "night": "cam_20261205_042836.mp4"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("clip", nargs="?", choices=sorted(CLIPS), default="day")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()

    clip = os.path.join(SAMPLE, CLIPS[args.clip])
    if not os.path.isfile(clip):
        sys.exit(f"Missing {clip}\nDownload it from https://github.com/cjaca/pixels-to-radar/tree/main/sample")

    # A working copy: the app writes to data/sample/, the files in sample/ never change.
    work = os.path.join(ROOT, "data", "sample")
    captures = os.path.join(work, "captures")
    os.makedirs(captures, exist_ok=True)
    if not os.path.isfile(os.path.join(work, "speedcam.db")):
        shutil.copy(os.path.join(SAMPLE, "speedcam.db"), work)
        shutil.copytree(os.path.join(SAMPLE, "captures"), captures, dirs_exist_ok=True)

    os.chdir(ROOT)
    os.environ["SPEEDCAM_CAMERA_SOURCE"] = clip
    os.environ["SPEEDCAM_DB"] = os.path.join(work, "speedcam.db")
    os.environ["SPEEDCAM_CAPTURE_DIR"] = captures
    sys.argv = [sys.argv[0]] + (["--port", str(args.port)] if args.port else [])
    import app

    app.main()


if __name__ == "__main__":
    main()
