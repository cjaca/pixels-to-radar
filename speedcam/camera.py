"""Finding and normalising camera sources (USB, RTSP, file)."""
from __future__ import annotations

import base64
import os
import platform
import re
import subprocess
import time


CAMERA_RES_PRESETS: dict[str, dict] = {
    "auto": {"width": 0, "height": 0, "label": "Auto (highest available)"},
    "2160": {"width": 3840, "height": 2160, "label": "4K (3840×2160)"},
    "1080": {"width": 1920, "height": 1080, "label": "1080p (1920×1080)"},
    "720": {"width": 1280, "height": 720, "label": "720p (1280×720)"},
}

STREAM_QUALITY_FOR_PRESET = {
    "auto": "auto",
    "2160": "2160",
    "1080": "1080",
    "720": "720",
}


def resolution_preset_id(width: int, height: int) -> str:
    w, h = int(width or 0), int(height or 0)
    if w <= 0 or h <= 0:
        return "auto"
    for key, preset in CAMERA_RES_PRESETS.items():
        if key == "auto":
            continue
        if w == preset["width"] and h == preset["height"]:
            return key
    return "custom"


def resolution_from_preset(preset_id: str) -> tuple[int, int]:
    preset = CAMERA_RES_PRESETS.get(str(preset_id))
    if not preset:
        return 0, 0
    return int(preset["width"]), int(preset["height"])


def normalize_source(source) -> int | str:
    """Returns an int (USB index) or a str (RTSP / path)."""
    if isinstance(source, int):
        return source
    if isinstance(source, str) and source.isdigit():
        return int(source)
    return str(source)


class PacedFileCapture:
    """A video file served like a live camera (work without a camera, e.g. on the sample from sample/).

    Plain ``cv2.VideoCapture`` hands out frames as fast as it decodes them, and the
    pipeline then took the frame time from the moment of arrival. So speeds from a
    file depended on how fast the computer was. Here a frame waits for its moment in
    the recording, and its time is the start of playback + PTS (``frame_time``).
    If the decoder is slower than the recording, we do not wait. Frame times still
    come from PTS, so the speeds stay correct and only the picture is late. When the
    file ends, the pipeline opens it again (a loop)."""

    def __init__(self, cap):
        self._cap = cap
        self._mono0: float | None = None
        self._wall0 = 0.0
        self.frame_time: float | None = None

    def read(self):
        import cv2

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return ok, frame
        pts = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        now = time.monotonic()
        if self._mono0 is None:
            self._mono0 = now - pts
            self._wall0 = time.time() - pts
        wait = self._mono0 + pts - now
        if wait > 0:
            time.sleep(wait)
        self.frame_time = self._wall0 + pts
        return ok, frame

    def __getattr__(self, name):
        return getattr(self._cap, name)


def mask_source(source):
    """Camera address that is safe to show: no password, no token.

    ``rtsps://user:pass@host:7441/TOKEN?x`` -> ``rtsps://host:7441/•••``. Security cameras
    often carry the access key in the path, so everything after the host is hidden.
    Camera numbers and file paths are returned unchanged."""
    if not isinstance(source, str) or "://" not in source:
        return source
    scheme, rest = source.split("://", 1)
    host = re.split(r"[/?#]", rest, maxsplit=1)[0].rsplit("@", 1)[-1]
    return f"{scheme}://{host}/•••"


def source_label(source, names: dict[int, str] | None = None) -> str:
    s = normalize_source(source)
    if isinstance(s, int):
        name = (names or {}).get(s)
        return f"{name} (camera {s})" if name else f"Camera {s}"
    if "://" not in s:
        return f"File: {os.path.basename(s)}"
    return f"URL: {mask_source(s)}"


def macos_camera_names() -> dict[int, str]:
    """Names of video devices from AVFoundation (ffmpeg), macOS only."""
    if platform.system() != "Darwin":
        return {}
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-f",
                "avfoundation",
                "-list_devices",
                "true",
                "-i",
                "",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        text = proc.stderr
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return {}

    names: dict[int, str] = {}
    in_video = False
    for line in text.splitlines():
        if "AVFoundation video devices" in line:
            in_video = True
            continue
        if "AVFoundation audio devices" in line:
            break
        if not in_video:
            continue
        m = re.search(r"\[(\d+)\]\s+(.+)", line)
        if m:
            names[int(m.group(1))] = m.group(2).strip()
    return names


def _device_label(
    cam_id: int,
    w: int | None,
    h: int | None,
    names: dict[int, str],
    *,
    in_use: bool = False,
) -> str:
    name = names.get(cam_id)
    base = name if name else f"Camera {cam_id}"
    if w and h:
        suffix = f" ({w}×{h})"
        if in_use:
            suffix += " — in use"
        return base + suffix
    if in_use:
        return f"{base} — in use"
    return base


# Patterns of device names that are left out of the camera list (case-insensitive):
# - screen capture,
# - built-in MacBook cameras (also "Widok blatu" = Desk View in Polish, and FaceTime),
#   because we use an external source (Elgato), and the laptop cameras only clutter the menu.
_SKIP_CAMERA_PATTERNS = (
    "capture screen",
    "screen capture",
    "macbook",
    "desk view",
    "widok blatu",
    "facetime",
    "built-in",
    "built in",
)


def _is_skipped_camera(label: str) -> bool:
    low = label.lower()
    return any(p in low for p in _SKIP_CAMERA_PATTERNS)


def _camera_ids_to_list(names: dict[int, str], max_fallback: int = 4) -> list[int]:
    """USB camera indexes from AVFoundation (without the screen and the MacBook cameras)."""
    if names:
        return sorted(
            i for i, label in names.items() if not _is_skipped_camera(label)
        )
    return list(range(max_fallback))


def _trim_phantom_devices(devices: list[dict]) -> list[dict]:
    """Removes trailing indexes that have no real device (when the system gives no list)."""
    while devices and not devices[-1].get("available") and not devices[-1].get("in_use"):
        devices.pop()
    return devices


_RESOLUTION_CANDIDATES = [
    (3840, 2160),
    (1920, 1080),
    (1280, 720),
]


def negotiate_resolution(
    cap,
    req_w: int = 0,
    req_h: int = 0,
    fourcc: str | None = None,
) -> tuple[int, int]:
    """Sets the requested resolution, or picks the highest one that works."""
    import cv2

    if fourcc and len(fourcc) == 4:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))

    if req_w > 0 and req_h > 0:
        for _ in range(4):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
            for _ in range(8):
                cap.read()
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            aw, ah = frame.shape[1], frame.shape[0]
            if aw == req_w and ah == req_h:
                return (aw, ah)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
        return (req_w, req_h)

    best = (0, 0)
    for w, h in _RESOLUTION_CANDIDATES:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        aw, ah = frame.shape[1], frame.shape[0]
        if aw * ah > best[0] * best[1]:
            best = (aw, ah)

    if best[0] <= 0:
        ok, frame = cap.read()
        if ok and frame is not None:
            best = (frame.shape[1], frame.shape[0])

    if best[0] > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, best[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, best[1])
    return best


def _frame_preview_data_url(frame, max_width: int = 360) -> str | None:
    import cv2

    h, w = frame.shape[:2]
    out = frame
    if w > max_width:
        scale = max_width / w
        out = cv2.resize(frame, (max_width, int(h * scale)))
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
    if not ok:
        return None
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def capture_preview_jpeg(cam_id: int, max_width: int = 360) -> bytes | None:
    """Grabs one frame from a USB camera as a JPEG thumbnail."""
    import cv2

    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    frame = None
    for _ in range(15):
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            break
        time.sleep(0.05)
    cap.release()
    if frame is None:
        return None
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame = cv2.resize(frame, (max_width, int(h * scale)))
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
    return buf.tobytes() if ok else None


def attach_camera_previews(
    devices: list[dict],
    current_source,
    get_active_preview,
) -> None:
    """Fills in the ``preview`` entries (data URL) for each USB camera."""
    current = normalize_source(current_source)
    for d in devices:
        cam_id = d.get("id")
        if not isinstance(cam_id, int):
            continue
        if d.get("preview"):
            continue
        if cam_id == current:
            jpeg = get_active_preview() or capture_preview_jpeg(cam_id)
        else:
            time.sleep(0.25)
            jpeg = capture_preview_jpeg(cam_id)
        if jpeg:
            b64 = base64.b64encode(jpeg).decode("ascii")
            d["preview"] = f"data:image/jpeg;base64,{b64}"


def probe_cameras(
    current_source,
    max_index: int = 4,
    live_dims: dict | None = None,
) -> list[dict]:
    """Tries to open USB cameras 0..max_index-1.

    Always returns an entry for every index (even when the device is busy with the
    pipeline, or does not exist). On macOS an active camera often cannot be opened
    a second time. Then we fill in the size from ``live_dims``.
    """
    import cv2

    current = normalize_source(current_source)
    live_dims = live_dims or {}
    names = macos_camera_names()
    camera_ids = _camera_ids_to_list(names, max_fallback=max_index)
    devices: list[dict] = []

    for i in camera_ids:
        if isinstance(current, int) and i != current:
            time.sleep(0.25)
        cap = cv2.VideoCapture(i)
        opened = cap.isOpened()
        ok, frame = (False, None)
        if opened:
            ok, frame = cap.read()
        w = frame.shape[1] if ok and frame is not None else 0
        h = frame.shape[0] if ok and frame is not None else 0
        if opened and (w <= 0 or h <= 0):
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or w
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or h
        cap.release()

        if ok and w > 0 and h > 0:
            entry = {
                "id": i,
                "label": _device_label(i, w, h, names),
                "width": w,
                "height": h,
                "available": True,
            }
            preview = _frame_preview_data_url(frame)
            if preview:
                entry["preview"] = preview
            devices.append(entry)
            continue

        entry: dict = {
            "id": i,
            "label": _device_label(i, None, None, names),
            "width": None,
            "height": None,
            "available": False,
        }
        if isinstance(current, int) and i == current:
            cw = live_dims.get("camera_w") or live_dims.get("frame_w")
            ch = live_dims.get("camera_h") or live_dims.get("frame_h")
            if cw and ch:
                entry["label"] = _device_label(i, cw, ch, names, in_use=True)
                entry["width"] = cw
                entry["height"] = ch
                entry["in_use"] = True
                entry["available"] = True
        devices.append(entry)

    if isinstance(current, str):
        devices.insert(
            0,
            {
                "id": mask_source(current),
                "label": source_label(current),
                "width": live_dims.get("camera_w") or live_dims.get("frame_w"),
                "height": live_dims.get("camera_h") or live_dims.get("frame_h"),
                "available": True,
                "in_use": True,
            },
        )

    return devices if names else _trim_phantom_devices(devices)
