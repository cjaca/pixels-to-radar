"""Saving and serving capture clips: H.264 that works in a browser <video>."""
from __future__ import annotations

import os
import subprocess


def web_mp4_sidecar(path: str) -> str:
    return path + ".web.mp4"


def mp4_is_browser_compatible(path: str) -> bool:
    try:
        out = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name",
                "-of",
                "csv=p=0",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return out.stdout.strip() in ("h264", "avc1")
    except Exception:
        return False


def transcode_mp4_for_web(src: str, dst: str) -> bool:
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                src,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                dst,
            ],
            capture_output=True,
            timeout=300,
            check=False,
        )
        return proc.returncode == 0 and os.path.isfile(dst)
    except Exception:
        return False


def resolve_browser_mp4(cap_dir: str, filename: str) -> str:
    """Relative path of an MP4 file that is ready to play in the gallery."""
    src = os.path.join(cap_dir, filename)
    if not os.path.isfile(src):
        return filename
    if mp4_is_browser_compatible(src):
        return filename
    cached_name = filename + ".web.mp4"
    cached = os.path.join(cap_dir, cached_name)
    if os.path.isfile(cached) and os.path.getmtime(cached) >= os.path.getmtime(src):
        return cached_name
    if transcode_mp4_for_web(src, cached):
        return cached_name
    return filename


def write_mp4_from_bgr_frames(
    path: str,
    frames: list,
    fps: float,
    width: int,
    height: int,
) -> bool:
    """Writes a list of BGR frames (numpy) to an H.264 MP4 through ffmpeg."""
    if not frames:
        return False
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{max(1.0, min(60.0, fps)):.3f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames:
            if fr.shape[1] != width or fr.shape[0] != height:
                import cv2

                fr = cv2.resize(fr, (width, height))
            proc.stdin.write(fr.tobytes())
    finally:
        proc.stdin.close()
        proc.wait(timeout=120)
    if proc.returncode != 0:
        try:
            os.remove(path)
        except OSError:
            pass
        return False
    return os.path.isfile(path)
