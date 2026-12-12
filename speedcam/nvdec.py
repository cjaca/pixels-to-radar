"""Hardware decoding of a video stream on NVIDIA Jetson (NVDEC through GStreamer).

Software decoding of 4K H.264 takes almost two CPU cores on a Jetson Orin, while
the chip has a separate hardware decoder. This module gives an object with the
interface of ``cv2.VideoCapture`` (read/isOpened/release/set), where:

  * ``ffmpeg`` only receives the stream (RTSP/RTSPS, also with SRTP) and repacks it
    into MPEG-TS on a pipe, without decoding,
  * GStreamer decodes it with the ``nvv4l2decoder`` element and converts it to BGRx
    with the VIC unit (``nvvidconv``),
  * Python always gets only the NEWEST frame (older ones are dropped before they
    are copied to CPU memory), so the delay does not grow.

Needs PyGObject (python3-gi) and the NVIDIA plugins in the container. See Dockerfile.jetson.
If anything is missing, ``available()`` returns False and the pipeline uses OpenCV/FFmpeg.
"""
from __future__ import annotations

import ctypes
import logging
import os
import re
import subprocess
import threading
import time

import cv2
import numpy as np

_log = logging.getLogger(__name__)

_NVDEC_DEV = "/dev/v4l2-nvdec"
_BUFFER_FRAMES = max(1, int(os.environ.get("SPEEDCAM_NVDEC_BUFFER", "4")))
_gst = None  # lazily loaded module gi.repository.Gst (None = not checked yet)
_gst_ok: bool | None = None


def _load_gst():
    global _gst, _gst_ok
    if _gst_ok is not None:
        return _gst if _gst_ok else None
    try:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        ok = all(
            Gst.ElementFactory.find(name) is not None
            for name in ("nvv4l2decoder", "nvvidconv", "tsdemux", "parsebin", "appsink")
        )
        _gst, _gst_ok = Gst, ok
    except Exception as exc:  # noqa: BLE001
        _log.info("NVDEC: GStreamer not available (%s)", exc)
        _gst_ok = False
    return _gst if _gst_ok else None


class _GstMapInfo(ctypes.Structure):
    _fields_ = [
        ("memory", ctypes.c_void_p),
        ("flags", ctypes.c_int),
        ("data", ctypes.POINTER(ctypes.c_ubyte)),
        ("size", ctypes.c_size_t),
        ("maxsize", ctypes.c_size_t),
        ("user_data", ctypes.c_void_p * 4),
        ("_gst_reserved", ctypes.c_void_p * 4),
    ]


_libgst = None


def _load_libgst():
    """libgstreamer through ctypes: maps the buffer WITHOUT a copy and without holding the GIL.

    With ``buf.map().data``, PyGObject copies the whole buffer into a ``bytes`` object
    while the interpreter is locked. For a 4K frame this is 33 MB and about 10 ms per
    frame, and during that time the detection thread, among others, is stopped.
    A call through ctypes releases the GIL and gives a pointer straight to the
    buffer memory.
    """
    global _libgst
    if _libgst is None:
        try:
            lib = ctypes.CDLL("libgstreamer-1.0.so.0")
            lib.gst_buffer_map.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(_GstMapInfo), ctypes.c_int,
            ]
            lib.gst_buffer_map.restype = ctypes.c_int
            lib.gst_buffer_unmap.argtypes = [ctypes.c_void_p, ctypes.POINTER(_GstMapInfo)]
            lib.gst_buffer_unmap.restype = None
            _libgst = lib
        except OSError:
            _libgst = False
    return _libgst or None


def is_stream_source(source) -> bool:
    return isinstance(source, str) and source.lower().startswith(
        ("rtsp://", "rtsps://", "http://", "https://")
    )


def available() -> bool:
    """True on a Jetson with the hardware decoder and all the GStreamer plugins."""
    return os.path.exists(_NVDEC_DEV) and _load_gst() is not None


class NvdecCapture:
    """The same as cv2.VideoCapture for network streams, decoded by NVDEC."""

    def __init__(self, source: str, first_frame_timeout: float = 12.0) -> None:
        self._gst = _load_gst()
        self._proc: subprocess.Popen | None = None
        self._pipeline = None
        self._sink = None
        self._pending: np.ndarray | None = None
        self._pending_pts: float | None = None
        # Timestamp of the last returned frame [s]. It comes from the camera (the
        # stream PTS), not from the moment of arrival. None if the pipeline did not
        # give one. See Pipeline._pts_clock.
        self.last_pts: float | None = None
        self._pull_pts: float | None = None
        self._opened = False
        self._fast_map = True
        if self._gst is None:
            return
        Gst = self._gst

        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
        if source.lower().startswith(("rtsp://", "rtsps://")):
            cmd += ["-rtsp_transport", "tcp"]
        cmd += [
            "-fflags", "nobuffer", "-flags", "low_delay",
            "-i", source,
            "-map", "0:v:0", "-an", "-c:v", "copy",
            "-muxdelay", "0", "-muxpreload", "0", "-flush_packets", "1",
            "-f", "mpegts", "pipe:1",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, bufsize=0,
            )
        except OSError as exc:
            _log.warning("NVDEC: cannot start ffmpeg: %s", exc)
            return
        threading.Thread(target=self._drain_stderr, daemon=True).start()

        desc = (
            f"fdsrc fd={self._proc.stdout.fileno()} ! tsdemux ! parsebin ! "
            "nvv4l2decoder enable-max-performance=true ! "
            # Queues that drop the OLDEST frames when Python cannot keep up. 4 frames,
            # not 1: the RTSP stream arrives in bursts of 2-3 frames, and with a buffer
            # of 1 some of them were lost (about 1% of frames). With a "steady beat"
            # clock this made the speed too high.
            f"queue leaky=downstream max-size-buffers={_BUFFER_FRAMES} max-size-bytes=0 max-size-time=0 ! "
            "nvvidconv ! video/x-raw,format=BGRx ! "
            f"appsink name=sink sync=false max-buffers={_BUFFER_FRAMES} drop=true"
        )
        try:
            self._pipeline = Gst.parse_launch(desc)
            self._sink = self._pipeline.get_by_name("sink")
            self._pipeline.set_state(Gst.State.PLAYING)
        except Exception as exc:  # noqa: BLE001
            _log.warning("NVDEC: error while building the GStreamer pipeline: %s", exc)
            self.release()
            return

        # The first frame confirms that the whole chain works (we wait for a key frame).
        frame = self._pull(first_frame_timeout)
        if frame is None:
            _log.warning("NVDEC: no frame in %.0f s, going back to software decoding",
                         first_frame_timeout)
            self.release()
            return
        self._pending = frame
        self._pending_pts = self._pull_pts
        self._opened = True

    def _drain_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        for line in proc.stderr:
            text = line.decode(errors="replace").strip()
            if text:
                _log.warning("NVDEC ffmpeg: %s", re.sub(r"rtsps?://\S+", "<camera address>", text))

    def _pull(self, timeout: float) -> np.ndarray | None:
        Gst = self._gst
        if self._sink is None:
            return None
        sample = self._sink.emit("try-pull-sample", int(timeout * Gst.SECOND))
        if sample is None:
            return None
        buf = sample.get_buffer()
        pts = buf.pts
        self._pull_pts = None if pts is None or pts == Gst.CLOCK_TIME_NONE else pts / 1e9
        st = sample.get_caps().get_structure(0)
        w, h = st.get_value("width"), st.get_value("height")
        lib = _load_libgst()
        if lib is not None and self._fast_map:
            info = _GstMapInfo()
            # In PyGObject, hash(buf) is the address of the GstBuffer structure.
            if lib.gst_buffer_map(hash(buf), ctypes.byref(info), 1):  # 1 = GST_MAP_READ
                try:
                    if info.size == buf.get_size() and info.size >= w * h * 4:
                        data = np.ctypeslib.as_array(info.data, shape=(info.size,))
                        return self._to_bgr(data, w, h)
                finally:
                    lib.gst_buffer_unmap(hash(buf), ctypes.byref(info))
            self._fast_map = False  # something does not match, so we use the safe path from now on
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            return self._to_bgr(np.frombuffer(info.data, dtype=np.uint8), w, h)
        finally:
            buf.unmap(info)

    @staticmethod
    def _to_bgr(data: np.ndarray, w: int, h: int) -> np.ndarray:
        stride = data.size // h
        bgrx = data.reshape(h, stride)[:, : w * 4].reshape(h, w, 4)
        return cv2.cvtColor(bgrx, cv2.COLOR_BGRA2BGR)

    # ------------------------------------------------ cv2.VideoCapture interface
    def isOpened(self) -> bool:
        return (
            self._opened
            and self._proc is not None
            and self._proc.poll() is None
        )

    def read(self):
        if self._pending is not None:
            frame, self._pending = self._pending, None
            self.last_pts = self._pending_pts
            return True, frame
        if not self._opened:
            return False, None
        frame = self._pull(5.0)
        if frame is None:
            return False, None
        self.last_pts = self._pull_pts
        return True, frame

    def set(self, _prop, _value) -> bool:  # noqa: ANN001
        return False

    def get(self, _prop) -> float:  # noqa: ANN001
        return 0.0

    def release(self) -> None:
        self._opened = False
        if self._pipeline is not None:
            try:
                self._pipeline.set_state(self._gst.State.NULL)
            except Exception:  # noqa: BLE001
                pass
            self._pipeline = None
            self._sink = None
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                pass
            for stream in (self._proc.stdout, self._proc.stderr):
                try:
                    if stream:
                        stream.close()
                except Exception:  # noqa: BLE001
                    pass
            self._proc = None


def _selftest(source: str, seconds: float = 10.0) -> None:
    """python3 -m speedcam.nvdec <url>: a quick test of the chain (frames/s and CPU time)."""
    import resource

    t0 = time.perf_counter()
    cap = NvdecCapture(source)
    print("opened:", cap.isOpened(), f"({time.perf_counter() - t0:.1f} s)")
    if not cap.isOpened():
        return
    ru0, t0, n, shape = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter(), 0, None
    pts, arr = [], []
    while time.perf_counter() - t0 < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        n, shape = n + 1, frame.shape
        pts.append(cap.last_pts)
        arr.append(time.perf_counter())
    dt = time.perf_counter() - t0
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu = (ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)
    cap.release()
    print(f"{n} frames {shape} in {dt:.1f} s = {n / dt:.1f} fps, "
          f"CPU {cpu / max(n, 1) * 1000:.1f} ms/frame (without the ffmpeg process)")
    good = [p for p in pts if p is not None]
    print(f"buffer {_BUFFER_FRAMES} frames; timestamp in {len(good)} of {len(pts)} frames")
    if len(good) > 2:
        d = np.diff(np.array(good))
        per = float(np.median(d))
        a = np.diff(np.array(arr))
        print(f"timestamp gap: median {per * 1000:.2f} ms, min {d.min() * 1000:.2f}, max {d.max() * 1000:.2f}; "
              f"lost frames (gap >= 1.5 periods): {int((d > 1.5 * per).sum())}, "
              f"{int(round((good[-1] - good[0]) / per)) - (len(good) - 1)} frames missing in total")
        print(f"arrival gap: median {np.median(a) * 1000:.2f} ms, min {a.min() * 1000:.2f}, max {a.max() * 1000:.2f}; "
              f"< 5 ms (burst): {int((a < 0.005).sum())}")


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    _selftest(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 10.0)
