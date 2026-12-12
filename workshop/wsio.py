"""Tiny video in/out helpers so every step works with a file, a webcam or RTSP,
with a window (--show) or headless (--out result.mp4)."""
from __future__ import annotations

import argparse
import time

import cv2


def base_args(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("source", help="video file, camera index (0) or rtsp://... URL")
    ap.add_argument("--out", help="write the annotated video here instead of showing a window")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = all)")
    ap.add_argument("--display-width", type=int, default=1280)
    return ap


def open_source(src: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {src}")
    return cap


def frame_time(cap: cv2.VideoCapture, src: str, index: int) -> float:
    """Timestamp of a frame [s]. Files: from the frame number (exact, even if we process
    slower than real time). Live streams: wall clock at capture."""
    if src.isdigit() or "://" in src:
        return time.time()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    return index / fps


class Output:
    def __init__(self, path: str | None, fps: float, width: int):
        self.path, self.fps, self.width, self.writer = path, fps, width, None

    def write(self, frame) -> bool:
        """Returns False when the user pressed q / Esc."""
        h, w = frame.shape[:2]
        if w > self.width:
            frame = cv2.resize(frame, (self.width, int(h * self.width / w)), interpolation=cv2.INTER_AREA)
        if self.path:
            if self.writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self.writer = cv2.VideoWriter(self.path, fourcc, self.fps, frame.shape[1::-1])
            self.writer.write(frame)
            return True
        cv2.imshow("workshop", frame)
        return (cv2.waitKey(1) & 0xFF) not in (ord("q"), 27)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()
        cv2.destroyAllWindows()


def label(img, text, org, color=(255, 255, 255), scale=0.8):
    """Readable text: dark outline + coloured fill. `scale` is relative to a 1280 px
    wide frame, so labels stay readable on 4K video shown downscaled."""
    k = img.shape[1] / 1280
    s, t = scale * k, max(1, int(2 * k))
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 0), t + max(2, int(2 * k)), cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, s, color, t, cv2.LINE_AA)
