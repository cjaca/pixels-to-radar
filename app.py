"""Entry point: loads configuration, starts the video pipeline and the web server."""
from __future__ import annotations

import argparse
import os
import sys


def warmup_camera(source) -> bool:
    """Opens the camera on the MAIN thread so macOS can prompt for permissions.

    On macOS, OpenCV/AVFoundation can show the camera access prompt only from
    the main thread. The pipeline runs on a background thread, so we initialize
    access here. Returns True if a frame was successfully grabbed.
    """
    import cv2

    if isinstance(source, str) and source.isdigit():
        source = int(source)
    if not isinstance(source, int):
        return True  # video file / RTSP - no system permissions needed

    cap = cv2.VideoCapture(source)
    ok = False
    for _ in range(10):
        ok, _frame = cap.read()
        if ok:
            break
    cap.release()
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Speed-camera dashboard")
    parser.add_argument("-c", "--config", default="config.yaml", help="path to config.yaml")
    parser.add_argument("-s", "--source", help="video file (played in a loop) or USB camera number. "
                        "For a network camera use config.local.yaml: a command line is visible to others")
    parser.add_argument("--port", type=int, help="dashboard port (default: web.port)")
    args = parser.parse_args()
    if args.source:
        os.environ["SPEEDCAM_CAMERA_SOURCE"] = args.source
    if args.port:
        os.environ["SPEEDCAM_WEB_PORT"] = str(args.port)

    from speedcam.camera import mask_source
    from speedcam.config import Config
    from speedcam.database import Database
    from speedcam.pipeline import Pipeline
    from speedcam.web import create_app

    cfg = Config.load(args.config)
    db = Database(cfg.get("storage.database", "data/speedcam.db"))

    source = cfg.get("camera.source", 0)
    if source in ("", None):
        print("No video source yet. Try `python run_sample.py`, or give your own:\n"
              "  python app.py --source my_video.mp4     a video file, played in a loop\n"
              "  python app.py --source 0                a USB camera\n"
              "  config.local.yaml                       a network camera (RTSP), see README.md", file=sys.stderr)
        sys.exit(2)
    if isinstance(source, str) and "://" not in source and not source.isdigit() and not os.path.isfile(source):
        print(f"No such video file: {source}", file=sys.stderr)
        sys.exit(2)
    print(f"Video source: {mask_source(source)}")
    if not warmup_camera(source):
        print(
            "\n[WARNING] Could not grab a frame from the camera (source="
            f"{mask_source(source)}). The app will start — pick another camera in /calibrate.\n"
            "On macOS: System Settings → Privacy & Security → Camera.",
            file=sys.stderr,
        )
    else:
        print("Camera OK.")

    pipeline = Pipeline(cfg, db)
    pipeline.start()

    app = create_app(pipeline, db, cfg)
    host = cfg.get("web.host", "127.0.0.1")
    port = int(cfg.get("web.port", 8000))
    print(f"Dashboard: http://localhost:{port}  (device={cfg.get('detection.device')})")
    try:
        app.run(host=host, port=port, threaded=True, use_reloader=False)
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
