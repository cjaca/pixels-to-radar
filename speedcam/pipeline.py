"""Main pipeline: camera -> detection -> tracking -> speed -> counting -> annotation."""
from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections import Counter, defaultdict, deque
from datetime import datetime

import cv2
import numpy as np

from . import nvdec
from .camera import PacedFileCapture, mask_source, negotiate_resolution, normalize_source
from .config import Config
from .counter import LineCounter
from .database import Database
from .detector import Track, VehicleDetector
from .ground_tracker import GroundTracker
from .idle_gate import IdleGate
from .speed import SpeedEstimator


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}

_log = logging.getLogger(__name__)

# Brightness as a plain mean of the B, G, R channels (matrix for cv2.transform).
_GRAY_MEAN = np.full((1, 3), 1.0 / 3.0, dtype=np.float32)


# Preview quality presets for the browser (width in px, JPEG quality).
STREAM_PRESETS: dict[str, dict] = {
    "auto": {"width": 0, "quality": 92, "label": "Auto"},
    "2160": {"width": 3840, "quality": 88, "label": "4K"},
    "1080": {"width": 1920, "quality": 90, "label": "1080p"},
    "720": {"width": 1280, "quality": 82, "label": "720p"},
    "480": {"width": 854, "quality": 75, "label": "480p"},
    "360": {"width": 640, "quality": 65, "label": "360p"},
}


class Pipeline:
    def __init__(self, cfg: Config, db: Database):
        self.cfg = cfg
        self.db = db
        # We create the detector once (loading the weights is slow); settings can be refreshed.
        self.detector = VehicleDetector(
            model_path=cfg.get("detection.model", "yolo26s.pt"),
            device=cfg.get("detection.device", "cpu"),
            confidence=cfg.get("detection.confidence", 0.35),
            imgsz=cfg.get("detection.imgsz", 640),
            vehicle_classes=cfg.get("detection.vehicle_classes", [2, 3, 5, 7]),
            tracker_cfg=cfg.get("tracker.config", "bytetrack.yaml"),
            tiling=cfg.get("detection.tiling"),
            tensorrt=cfg.get("detection.tensorrt", "auto"),
            trt_precision=cfg.get("detection.tensorrt_precision", "fp16"),
        )

        self._jpegs: dict[str, bytes] = {}
        self._latest_raw: np.ndarray | None = None
        self._lock = threading.Lock()
        self._web_live_preview = bool(cfg.get("web.live_preview", False))
        self.preview_enabled = self._web_live_preview
        self._stream_encode_key = str(cfg.get("web.stream_quality", "1080") or "1080")
        self._raw_tick = 0
        # State of the anti-flicker filter (recursive, kept in the encoder thread).
        self._flicker_prev: np.ndarray | None = None

        # Queues that link the pipeline stages. maxsize=1 = we keep only the newest
        # frame; older ones are dropped, so the delay does not grow (important for
        # a correct speed measurement and a low preview lag).
        self._cap_queue: queue.Queue = queue.Queue(maxsize=1)
        self._detect_queue: queue.Queue = queue.Queue(maxsize=1)
        self._encode_queue: queue.Queue = queue.Queue(maxsize=1)

        self._dropped_capture = 0
        self._dropped_detect = 0

        self._capture_thread: threading.Thread | None = None
        self._preprocess_thread: threading.Thread | None = None
        # Preview in two stages (two cores instead of one): ① scaling + flicker filter
        # + annotations, ② JPEG compression and the video clip buffer.
        self._jpeg_queue: queue.Queue = queue.Queue(maxsize=1)
        self._encode_thread = threading.Thread(target=self._encode_worker, daemon=True)
        self._encode_thread.start()
        self._jpeg_thread = threading.Thread(target=self._jpeg_worker, daemon=True)
        self._jpeg_thread.start()

        # Video clip around a measurement: a ring buffer of frames (pre-roll) plus
        # recording of the post-roll; a separate thread writes the .mp4 file (so it
        # does not block the pipeline). The frame ring holds compressed JPEGs (little memory).
        self._video_lock = threading.Lock()
        self._frame_ring: deque = deque()
        self._video_triggers: list[dict] = []
        self._active_recordings: list[dict] = []
        self._video_write_queue: queue.Queue = queue.Queue(maxsize=8)
        self._video_last_buf_t = 0.0
        self._video_writer_thread = threading.Thread(
            target=self._video_writer_loop, daemon=True
        )
        self._video_writer_thread.start()

        self._camera_source = normalize_source(cfg.get("camera.source", 0))
        self._camera_size = (
            int(cfg.get("camera.width", 0) or 0),
            int(cfg.get("camera.height", 0) or 0),
        )
        self._camera_reload = threading.Event()
        # A separate, light source for the PREVIEW (e.g. a 1080p substream). Empty =
        # the preview comes from the main source. Detection always uses 'source' (e.g. 4K).
        self._preview_source: str | None = None
        self._preview_reload = threading.Event()
        self._preview_capture_thread: threading.Thread | None = None
        self._probe_pause = False
        self._cap_released = threading.Event()
        self._cap_released.set()
        self._cap_ready = threading.Event()
        self._cap_ready.set()
        self._probe_callback = None
        self._probe_result: list = []
        self._probe_done = threading.Event()
        self._running = False
        self._thread: threading.Thread | None = None
        self._speed_by_track: dict[int, float] = {}
        self._class_votes: dict[int, Counter] = defaultdict(Counter)
        # Limit on how often the model runs (saves GPU). 0 = no limit.
        self._detect_min_interval = 0.0
        self._idle_gate = IdleGate()
        self._hw_fallback = None        # source for which we wait for NVDEC to come back
        self._hw_ready = None
        self._hw_retrying = False
        self._hw_retry_t = 0.0
        self._gate_roi_pts = None
        self._gate_roi_key = None
        self._last_tracks: list = []
        # The preview runs at ~25-30 fps, detection is slower: boxes from the last
        # detection are 50-200 ms older than the preview frame (at 50 km/h that is
        # half a car). We shift them by the box speed in pixels x detection age.
        self._last_tracks_ts: float = 0.0
        self._px_vel: dict[int, tuple[float, float]] = {}
        self._px_prev: dict[int, tuple[float, float, float]] = {}
        self._preview_prev_t = 0.0
        self._preview_fps_ema = 0.0
        self._preview_lag_ema = 0.0
        self._encoded_prev_t = 0.0
        self._encoded_fps_ema = 0.0
        self.live = {
            "active_vehicles": 0,
            "fps": 0.0,
            "preview_fps": 0.0,
            "calibrated": False,
            "frame_w": int(cfg.get("camera.width", 3840) or 3840),
            "frame_h": int(cfg.get("camera.height", 2160) or 2160),
            "detection_device": str(self.detector.device),
        }
        self._capture_frame_seq = 0
        self._clock: dict | None = None
        self._apply_config(cfg)

    # ----------------------------------------------------- (re)configuration
    def _apply_config(self, cfg: Config) -> None:
        """Builds/refreshes the parts that depend on the config (no process restart)."""
        self.cfg = cfg
        self.speed = SpeedEstimator(
            image_points=cfg.get("speed.calibration.image_points"),
            world_points=cfg.get("speed.calibration.world_points"),
            smoothing_window=cfg.get("speed.smoothing_window", 8),
            min_track_seconds=cfg.get("speed.min_track_seconds", 0.35),
            max_speed_kmh=cfg.get("speed.max_speed_kmh", 200),
            world_crs=cfg.get("speed.calibration.world_crs", "meters"),
            min_move_m=cfg.get("speed.min_move_m", 1.0),
            ema_alpha=cfg.get("speed.ema_alpha", 0.35),
            lens=cfg.get("speed.calibration.lens"),
        )
        self.counter = LineCounter(
            line=cfg.get("counting.line", [[0, 0], [1, 0]]),
            forget_after_seconds=cfg.get("counting.forget_after_seconds", 5),
        )
        self.line = cfg.get("counting.line")
        # Tracker: "bytetrack" (ultralytics, IoU between boxes) or "ground" (our own,
        # distance in metres on the road — see speedcam/ground_tracker.py).
        if str(cfg.get("tracker.type", "bytetrack")).lower() == "ground":
            self._ground = GroundTracker(self._world_or_pixels, **(cfg.get("tracker.ground") or {}))
        else:
            self._ground = None
        self._shadow_ground = None      # gate in shadow mode: a second counting path
        self._shadow_counter = None
        self.roi = self._build_roi(cfg.get("roi.polygon"))
        self._roi_mask = None  # cache (uint8 0/255) of the ROI inside mask
        self._roi_crop: tuple[int, int, int, int] | None = None  # x1,y1,x2,y2 in detect_frame
        self._counts = (0, 0)  # cache (today, total), refreshed rarely
        self._counts_t = 0.0

        self.rotate = int(cfg.get("camera.rotate", 0))
        # The "auto" preset from config.yaml (default preview quality).
        auto_w = int(cfg.get("web.stream_width", 0) or 0)
        auto_q = int(cfg.get("web.jpeg_quality", 92))
        auto_label = cfg.get("web.stream_auto_label") or "Auto"
        STREAM_PRESETS["auto"] = {
            "width": auto_w,
            "quality": auto_q,
            "label": auto_label,
        }
        if cfg.get("web.stream_quality"):
            self._stream_encode_key = str(cfg.get("web.stream_quality"))

        # Filter that reduces lamp flicker in the image sent to the browser.
        ff = cfg.get("web.flicker_filter") or {}
        self._flicker_enabled = bool(ff.get("enabled", False))
        self._flicker_strength = max(0.0, min(0.95, float(ff.get("strength", 0.7) or 0.0)))
        self._flicker_dark_only = bool(ff.get("dark_only", True))
        # Show the counting line on the browser image (does not affect counting).
        self._show_counting_line = bool(cfg.get("web.show_counting_line", True))
        self._flicker_dark_threshold = float(ff.get("dark_threshold", 130) or 0.0)
        # Motion threshold on the brightness-normalised image (~0.05-0.20). Lower =
        # more sensitive to motion (less smearing, weaker flicker suppression).
        self._flicker_motion_threshold = max(
            0.01, float(ff.get("motion_threshold", 0.10) or 0.10)
        )
        # Reset the time buffer: avoids smearing after a change of settings/resolution.
        self._flicker_prev = None

        self._web_live_preview = bool(cfg.get("web.live_preview", False))
        if not self._web_live_preview:
            self.preview_enabled = False
            with self._lock:
                self._jpegs = {}

        self.detector.set_model(cfg.get("detection.model", "yolo26s.pt"))
        self.detector.confidence = cfg.get("detection.confidence", 0.35)
        self.detector.imgsz = cfg.get("detection.imgsz", 640)

        max_fps = float(cfg.get("detection.max_fps", 0) or 0)
        self._detect_min_interval = (1.0 / max_fps) if max_fps > 0 else 0.0
        self._idle_gate.configure(cfg.get("detection.idle_gate"))

        # Better detection in low light. Applied ONLY to the frame that goes into
        # the model (does not change the preview or the saved files).
        enh = cfg.get("detection.enhance") or {}
        self._enh_enabled = bool(enh.get("enabled", False))
        self._enh_grayscale = bool(enh.get("grayscale", False))
        self._enh_clahe_clip = max(0.0, float(enh.get("clahe_clip", 2.0) or 0.0))
        self._enh_clahe_grid = max(1, int(enh.get("clahe_grid", 8) or 8))
        self._enh_gamma = max(0.1, float(enh.get("gamma", 1.0) or 1.0))
        self._enh_dark_only = bool(enh.get("dark_only", True))
        self._enh_dark_threshold = float(enh.get("dark_threshold", 110) or 0.0)
        self._enh_clahe = None  # CLAHE object, created on first use (cache)
        self._enh_gamma_lut = None

        tiling = cfg.get("detection.tiling") or {}
        if tiling != getattr(self, "_tiling_cfg", None):
            self._tiling_cfg = tiling
            self.detector.configure_tiling(tiling)

        # Captures (gallery) when the speed threshold is exceeded.
        self._capture_enabled = bool(cfg.get("capture.enabled", False))
        self._capture_min_speed = float(cfg.get("capture.min_speed_kmh", 100) or 0.0)
        self._capture_max_files = int(cfg.get("capture.max_files", 2000) or 0)
        self._capture_max_width = int(cfg.get("capture.max_width", 1920) or 0)
        self._capture_jpeg_quality = int(cfg.get("capture.jpeg_quality", 88) or 88)
        cap_dir = str(cfg.get("capture.dir", "data/captures") or "data/captures")
        if not os.path.isabs(cap_dir):
            cap_dir = os.path.join(_ROOT, cap_dir)
        self.capture_dir = cap_dir

        vid = cfg.get("capture.video") or {}
        self._video_enabled = self._capture_enabled and bool(vid.get("enabled", False))
        self._video_pre = max(0.0, float(vid.get("pre_seconds", 5) or 0))
        self._video_post = max(0.0, float(vid.get("post_seconds", 5) or 0))
        self._video_fps = max(1, int(vid.get("fps", 15) or 15))
        self._video_width = int(vid.get("width", 1280) or 0)
        # Set of track_ids already saved, so we do not take many captures of the same car.
        if not hasattr(self, "_captured_ids"):
            self._captured_ids: set[int] = set()
        if self._capture_enabled:
            try:
                os.makedirs(self.capture_dir, exist_ok=True)
            except OSError:
                pass

        self.live["calibrated"] = self.speed.calibrated
        self._speed_by_track.clear()

        new_source = normalize_source(cfg.get("camera.source", 0))
        new_size = (
            int(cfg.get("camera.width", 0) or 0),
            int(cfg.get("camera.height", 0) or 0),
        )
        if new_source != self._camera_source or new_size != self._camera_size:
            self._camera_source = new_source
            self._camera_size = new_size
            self._camera_reload.set()

        new_preview = str(cfg.get("camera.preview_source", "") or "").strip() or None
        if new_preview != self._preview_source:
            self._preview_source = new_preview
            self._preview_reload.set()

    def reload_config(self, cfg: Config) -> None:
        self._apply_config(cfg)

    @staticmethod
    def _build_roi(polygon) -> np.ndarray | None:
        if polygon and len(polygon) >= 3:
            return np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
        return None

    def _gate_roi(self, sx, sy, ox, oy, msx, msy) -> np.ndarray | None:
        """ROI polygon in the coordinates of the frame given to the model (for the idle gate)."""
        if self.roi is None:
            return None
        key = (sx, sy, ox, oy, msx, msy, id(self.roi))
        if key != self._gate_roi_key:
            p = self.roi.reshape(-1, 2).astype(np.float32)
            p[:, 0] = (p[:, 0] / sx - ox) / msx
            p[:, 1] = (p[:, 1] / sy - oy) / msy
            self._gate_roi_pts, self._gate_roi_key = p, key
        return self._gate_roi_pts

    def _in_roi(self, x: float, y: float) -> bool:
        if self.roi is None:
            return True
        return cv2.pointPolygonTest(self.roi, (float(x), float(y)), False) >= 0

    def _crop_detect_frame(
        self, frame: np.ndarray, sx: float, sy: float
    ) -> tuple[np.ndarray, int, int]:
        """Cuts out the rectangle around the ROI. Only this part goes to YOLO."""
        if self.roi is None:
            self._roi_crop = None
            return frame, 0, 0

        h, w = frame.shape[:2]
        pts = self.roi.reshape(-1, 2).astype(np.float32)
        pts[:, 0] /= sx
        pts[:, 1] /= sy
        x, y, bw, bh = cv2.boundingRect(pts.astype(np.int32))
        pad = max(8, int(0.02 * max(bw, bh)))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + bw + pad)
        y2 = min(h, y + bh + pad)
        if x2 - x1 < 32 or y2 - y1 < 32:
            self._roi_crop = None
            return frame, 0, 0

        self._roi_crop = (x1, y1, x2, y2)
        return frame[y1:y2, x1:x2], x1, y1

    def _shrink_for_model(self, crop: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Shrinks the crop to the model input size already in the preprocess thread.

        This is exactly the scaling that ultralytics would do anyway in the detection
        thread (letterbox: longer side = imgsz, INTER_LINEAR). We move it one stage
        earlier, to relieve the detection thread and so that the next steps (mono
        mode, CLAHE) work on an image several times smaller. It also returns the
        factors to convert the bboxes back. Does not apply to tiling (tiles are cut
        from the full resolution).
        """
        if self.detector.tiling:
            return crop, 1.0, 1.0
        size = int(self.detector.imgsz or 0)
        h, w = crop.shape[:2]
        if size <= 0 or max(h, w) <= size:
            return crop, 1.0, 1.0
        r = min(size / h, size / w)
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return small, w / nw, h / nh

    @staticmethod
    def _offset_tracks(tracks: list[Track], ox: float, oy: float) -> list[Track]:
        if ox == 0.0 and oy == 0.0:
            return tracks
        out: list[Track] = []
        for t in tracks:
            x1, y1, x2, y2 = t.bbox
            out.append(
                Track(
                    track_id=t.track_id,
                    bbox=(x1 + ox, y1 + oy, x2 + ox, y2 + oy),
                    cls_id=t.cls_id,
                    cls_name=t.cls_name,
                    conf=t.conf,
                )
            )
        return out

    # ----------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._preprocess_thread = threading.Thread(
            target=self._preprocess_loop, daemon=True
        )
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._capture_thread.start()
        self._preprocess_thread.start()
        self._thread.start()
        if self._web_live_preview:
            self._preview_capture_thread = threading.Thread(
                target=self._preview_capture_loop, daemon=True
            )
            self._preview_capture_thread.start()

    def stop(self) -> None:
        self._running = False
        try:
            self._encode_queue.put_nowait(None)
        except queue.Full:
            pass
        try:
            self._video_write_queue.put_nowait(None)
        except queue.Full:
            pass
        for t in (
            self._thread,
            self._preprocess_thread,
            self._capture_thread,
            self._preview_capture_thread,
        ):
            if t and t.is_alive():
                t.join(timeout=3)
        if self._encode_thread.is_alive():
            self._encode_thread.join(timeout=2)
        if self._video_writer_thread.is_alive():
            self._video_writer_thread.join(timeout=3)

    @staticmethod
    def _put_latest(q: queue.Queue, item) -> bool:
        """Puts an item in, dropping the oldest one when the queue is full.

        Returns True if something was dropped (used to count 'dropped').
        """
        try:
            q.put_nowait(item)
            return False
        except queue.Full:
            pass
        dropped = False
        try:
            q.get_nowait()
            dropped = True
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass
        return dropped

    def set_preview(self, enabled: bool) -> None:
        """Turns preview encoding (annotation + JPEG) on or off. Detection keeps running."""
        if not self._web_live_preview:
            enabled = False
        self.preview_enabled = enabled
        if not enabled:
            with self._lock:
                self._jpegs = {}

    def set_stream_quality(self, preset: str) -> None:
        """Sets the only preset that is encoded in the hot path (the rest do not slow the loop)."""
        if preset in STREAM_PRESETS:
            self._stream_encode_key = preset

    def reload_camera(self, *, wait: bool = False, timeout: float = 10.0) -> bool:
        """Opens the video source again (e.g. after the source is changed in the settings)."""
        self._capture_frame_seq = 0
        self._cap_ready.clear()
        self._camera_reload.set()
        if not wait:
            return True
        if not self._cap_ready.wait(timeout):
            return False
        return True

    def with_capture_released(self, callback, timeout: float = 45.0):
        """Releases the camera and runs the callback on the pipeline thread (macOS AVFoundation)."""
        self._probe_result = []
        self._probe_done.clear()
        self._probe_callback = callback
        self._probe_pause = True
        self._cap_released.clear()
        self._camera_reload.set()
        if not self._cap_released.wait(3.0):
            self._probe_callback = None
            self._probe_pause = False
            self._camera_reload.set()
            return callback()
        if not self._probe_done.wait(timeout):
            self._probe_callback = None
            self._probe_pause = False
            self._camera_reload.set()
            raise TimeoutError("Camera scan took too long")
        result = self._probe_result[0] if self._probe_result else None
        self._probe_callback = None
        self._probe_pause = False
        self._camera_reload.set()
        if isinstance(result, Exception):
            raise result
        return result

    def get_jpeg(self, preset: str = "auto") -> bytes | None:
        if not self.preview_enabled:
            return None
        with self._lock:
            if preset in self._jpegs:
                return self._jpegs[preset]
            if self._stream_encode_key in self._jpegs:
                return self._jpegs[self._stream_encode_key]
            return self._jpegs.get("auto")

    def get_raw_jpeg(self) -> bytes | None:
        """Full-resolution, clean frame (no annotations), for calibration."""
        return self._encode_frame_jpeg(self._copy_latest_raw(), quality=95)

    def get_preview_jpeg(self, max_width: int = 360) -> bytes | None:
        """Thumbnail of the current frame from the active camera."""
        return self._encode_frame_jpeg(
            self._copy_latest_raw(), quality=72, max_width=max_width
        )

    def _copy_latest_raw(self) -> np.ndarray | None:
        with self._lock:
            if self._latest_raw is None:
                return None
            return self._latest_raw.copy()

    @staticmethod
    def _encode_frame_jpeg(
        frame: np.ndarray | None,
        *,
        quality: int,
        max_width: int = 0,
    ) -> bytes | None:
        if frame is None:
            return None
        h, w = frame.shape[:2]
        if max_width and w > max_width:
            scale = max_width / w
            frame = cv2.resize(frame, (max_width, int(h * scale)))
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        )
        return buf.tobytes() if ok else None

    def _target_size(self) -> tuple[int, int]:
        tw = int(self.cfg.get("camera.width", 0) or 0)
        th = int(self.cfg.get("camera.height", 0) or 0)
        return tw, th

    def _frame_for_detect(self, frame: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Shrinks the frame only for YOLO inference (the stream stays at full resolution)."""
        max_w = int(self.cfg.get("detection.input_width", 0) or 0)
        h, w = frame.shape[:2]
        tw, th = self._target_size()
        if max_w <= 0 or w <= max_w:
            sx = (tw / w) if tw > 0 and w > 0 else 1.0
            sy = (th / h) if th > 0 and h > 0 else 1.0
            return frame, sx, sy
        scale = max_w / w
        small = cv2.resize(
            frame, (max_w, int(h * scale)), interpolation=cv2.INTER_LINEAR
        )
        sx = (tw / max_w) if tw > 0 else 1.0 / scale
        sy = (th / int(h * scale)) if th > 0 else 1.0 / scale
        return small, sx, sy

    @staticmethod
    def _scale_tracks(tracks: list[Track], sx: float, sy: float) -> list[Track]:
        if sx == 1.0 and sy == 1.0:
            return tracks
        out: list[Track] = []
        for t in tracks:
            x1, y1, x2, y2 = t.bbox
            out.append(
                Track(
                    track_id=t.track_id,
                    bbox=(x1 * sx, y1 * sy, x2 * sx, y2 * sy),
                    cls_id=t.cls_id,
                    cls_name=t.cls_name,
                    conf=t.conf,
                )
            )
        return out

    def _apply_capture_size(self, frame: np.ndarray) -> np.ndarray:
        """Scales the frame to the resolution from the config (when the camera ignores cap.set)."""
        req_w = int(self.cfg.get("camera.width", 0) or 0)
        req_h = int(self.cfg.get("camera.height", 0) or 0)
        if req_w <= 0 or req_h <= 0:
            return frame
        h, w = frame.shape[:2]
        if w == req_w and h == req_h:
            return frame
        return cv2.resize(frame, (req_w, req_h), interpolation=cv2.INTER_LINEAR)

    def _enhance_for_detect(self, frame: np.ndarray) -> np.ndarray:
        """Raises the brightness/contrast of the frame before inference, so the model
        finds dark vehicles better at night.

        Gamma (<1) brightens shadows, and CLAHE evens out contrast locally. A dark
        car no longer blends into the dark background. It works only on the image
        for the model; the preview and the saved files are not touched. It can be
        limited to dark scenes.
        """
        if (not self._enh_enabled and not self._enh_grayscale) or frame is None:
            return frame
        if frame.size == 0:
            return frame
        if self._enh_dark_only and self._enh_dark_threshold > 0:
            # Mean brightness from every 8th pixel. Same criterion, but ~64x cheaper than
            # numpy.mean over the whole frame (on ARM tens of ms per 4K frame).
            sample = np.ascontiguousarray(frame[::8, ::8])
            if float(np.mean(cv2.mean(sample)[: sample.shape[2] if sample.ndim == 3 else 1])) >= self._enh_dark_threshold:
                return frame

        out = frame
        # Gamma and CLAHE work only when enhancement is on.
        if self._enh_enabled and abs(self._enh_gamma - 1.0) > 1e-3:
            if self._enh_gamma_lut is None:
                # gamma < 1 brightens shadows: out = (in/255)^gamma * 255.
                lut = np.array(
                    [
                        min(255, ((i / 255.0) ** self._enh_gamma) * 255)
                        for i in range(256)
                    ],
                    dtype=np.uint8,
                )
                self._enh_gamma_lut = lut
            out = cv2.LUT(out, self._enh_gamma_lut)

        clahe_on = self._enh_enabled and self._enh_clahe_clip > 0
        if clahe_on and self._enh_clahe is None:
            self._enh_clahe = cv2.createCLAHE(
                clipLimit=self._enh_clahe_clip,
                tileGridSize=(self._enh_clahe_grid, self._enh_clahe_grid),
            )

        if self._enh_grayscale:
            # Mono image given to the AI (after dark). It copies the camera night mode:
            # full luminance without colour noise or glare. CLAHE is computed directly
            # on grey; the result is copied to 3 channels (the model expects BGR).
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            if clahe_on:
                gray = self._enh_clahe.apply(gray)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        if clahe_on:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = self._enh_clahe.apply(l)
            out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
        return out

    # --------------------------------------------------------------------- video
    @staticmethod
    def _open_ffmpeg_capture(source) -> cv2.VideoCapture:
        """Opens RTSP/a file through FFmpeg with hardware decoding (if available).

        Decoding 4K H.264/H.265 on the CPU is very costly and can choke the whole
        pipeline (even though the native RTSP preview in VLC runs smoothly, because
        it uses a hardware decoder). We try to turn on acceleration
        (VideoToolbox/NVDEC/VAAPI) and TCP transport with small buffering. If that
        fails, we go back to the plain open.
        """
        if isinstance(source, str):
            low = source.lower()
            if low.startswith(("rtsp://", "rtsps://")):
                # Low delay for RTSP streams.
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
                )
            else:
                # Files: no RTSP options, only small buffering for low latency.
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    "fflags;nobuffer|flags;low_delay"
                )
        try:
            if hasattr(cv2, "CAP_PROP_HW_ACCELERATION") and hasattr(
                cv2, "VIDEO_ACCELERATION_ANY"
            ):
                params = [
                    int(cv2.CAP_PROP_HW_ACCELERATION),
                    int(cv2.VIDEO_ACCELERATION_ANY),
                ]
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
                if cap.isOpened():
                    return cap
        except Exception:
            pass
        return cv2.VideoCapture(source)

    def _open_capture(self):
        import platform

        source = self.cfg.get("camera.source", 0)
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        req_w = int(self.cfg.get("camera.width", 0) or 0)
        req_h = int(self.cfg.get("camera.height", 0) or 0)
        self.live["decoder"] = "software"
        # Jetson: we decode the network stream in hardware (NVDEC). camera.hw_decode:
        # auto (default, when the decoder is available) | off.
        hw = str(self.cfg.get("camera.hw_decode", "auto")).strip().lower()
        if hw not in ("off", "false", "0", "no") and nvdec.is_stream_source(source):
            if nvdec.available():
                cap = nvdec.NvdecCapture(source)
                if cap.isOpened():
                    self.live["decoder"] = "nvdec"
                    self.live["camera_w"] = req_w
                    self.live["camera_h"] = req_h
                    self._hw_fallback = None
                    return cap
                cap.release()
                # the hardware decoder should work, but it did not open now (e.g.
                # a broken stream): the read loop will try to get it back
                self._hw_fallback = source
                self._hw_retry_t = time.time()
        if platform.system() == "Darwin" and isinstance(source, int):
            cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
        else:
            cap = self._open_ffmpeg_capture(source)
        fourcc = self.cfg.get("camera.fourcc") or None
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, self.cfg.get("camera.fps", 30))
        aw, ah = negotiate_resolution(cap, req_w, req_h, fourcc=fourcc)
        self.live["camera_w"] = aw
        self.live["camera_h"] = ah
        if isinstance(source, str) and os.path.isfile(source):
            # a file instead of a camera: frames at the recording speed, frame time from PTS
            cap = PacedFileCapture(cap)
        return cap

    def _maybe_restore_nvdec(self, cap):
        """After an emergency switch to software decoding (broken stream), tries every
        minute in the background to open the hardware decoder. When it works, it
        swaps the frame source. Without this the app stayed on software decoding
        (a few fps) until a restart."""
        ready = self._hw_ready
        if ready is not None:
            self._hw_ready = None
            cap.release()
            self._hw_fallback = None
            self.live["decoder"] = "nvdec"
            self._clock = None
            return ready
        src = self._hw_fallback
        if src is None or self._hw_retrying or time.time() - self._hw_retry_t < 60.0:
            return cap
        self._hw_retrying = True
        self._hw_retry_t = time.time()

        def attempt():
            try:
                new = nvdec.NvdecCapture(src)
                if new.isOpened() and self._running and self._hw_fallback == src:
                    self._hw_ready = new
                else:
                    new.release()
            except Exception:
                pass
            finally:
                self._hw_retry_t = time.time()
                self._hw_retrying = False

        threading.Thread(target=attempt, name="nvdec-retry", daemon=True).start()
        return cap

    # ----- thread ①: only reads from the camera (HDMI rhythm) + handles reload/probe
    def _capture_loop(self) -> None:
        cap = None
        prev_t = time.time()
        fps_ema = 0.0
        while self._running:
            if cap is None or self._camera_reload.is_set():
                self._cap_ready.clear()
                if cap is not None:
                    cap.release()
                    cap = None
                    self._cap_released.set()
                self._camera_reload.clear()
                if self._probe_pause:
                    if self._probe_callback is not None:
                        cb = self._probe_callback
                        self._probe_callback = None
                        try:
                            self._probe_result = [cb()]
                        except Exception as exc:
                            self._probe_result = [exc]
                        self._probe_done.set()
                    else:
                        time.sleep(0.05)
                    continue
                cap = self._open_capture()
                self._cap_released.clear()
                if not cap.isOpened():
                    self._render_message(
                        f"Cannot open camera ({mask_source(self.cfg.get('camera.source'))})"
                    )
                    time.sleep(1.0)
                    continue
                self._capture_frame_seq = 0
                self._clock = None
                self._cap_ready.set()

            t0 = time.perf_counter()
            ok, frame = cap.read()
            t1 = time.perf_counter()
            if not ok or frame is None:
                cap.release()
                cap = None
                time.sleep(0.1)
                continue

            cap = self._maybe_restore_nvdec(cap)
            if self.rotate in _ROTATIONS:
                frame = cv2.rotate(frame, _ROTATIONS[self.rotate])
            native_h, native_w = frame.shape[:2]
            self.live["capture_w"] = native_w
            self.live["capture_h"] = native_h
            self.live["t_read"] = round((t1 - t0) * 1000, 1)

            now = time.time()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                inst = 1.0 / dt
                fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
                self.live["capture_fps"] = round(fps_ema, 1)

            self._capture_frame_seq += 1
            cap_seq = self._capture_frame_seq
            pts = getattr(cap, "last_pts", None)
            file_ts = getattr(cap, "frame_time", None)
            if file_ts is not None:
                ts = file_ts
                self.live["clock_src"] = "file"
            elif pts is not None:
                ts = self._pts_clock(pts, now)
            else:
                ts = self._frame_clock(now)
            if self._put_latest(self._cap_queue, (frame, ts, cap_seq)):
                self._dropped_capture += 1
                self.live["dropped_capture"] = self._dropped_capture

        if cap is not None:
            cap.release()

    def _pts_clock(self, pts: float, arrival: float) -> float:
        """Frame time from the camera timestamp (stream PTS): ``ts = pts + offset``.

        The gap between two frames is then what the camera measured, even when a
        frame was lost on the way (gap of 2/30 s instead of 1/30 s). The "even
        rhythm" clock (``_frame_clock``) assumed a fixed gap, so every lost frame
        made the speed about 9% too high in the measurement window (for about 6% of
        cars, +5..18 km/h).

        The offset ties the timestamp to the system clock. It is set at the first
        frame, then kept so that the frame time never runs ahead of the arrival time
        (the smallest delay seen) and follows the camera clock drift slowly (at most
        20 µs per frame = 0.06%, no effect on speed). A jump in the timestamp
        (new connection, counter wrap) = a new offset."""
        c = self._clock
        if (c is None or "off" not in c or pts <= c["pts"] or pts - c["pts"] > 2.0
                or abs(arrival - (pts + c["off"])) > 2.0):
            self._clock = {"off": arrival - pts, "pts": pts, "period": 0.0, "gaps": 0}
            self.live["clock_src"] = "pts"
            return arrival
        d = pts - c["pts"]
        c["pts"] = pts
        # diagnostics: typical frame period and how many frames were lost before Python
        if c["period"] <= 0.0:
            c["period"] = d
        elif d < 1.5 * c["period"]:
            c["period"] += 0.01 * (d - c["period"])
        else:
            c["gaps"] += int(round(d / c["period"])) - 1
            self.live["clock_lost_frames"] = c["gaps"]
        err = arrival - (pts + c["off"])
        c["off"] += err if err < 0.0 else min(2e-5, 0.002 * err)
        ts = pts + c["off"]
        self.live["clock_lag_ms"] = round((arrival - ts) * 1000.0, 1)
        return ts

    def _frame_clock(self, arrival: float) -> float:
        """Frame time for speed measurement: an even frame rhythm instead of the arrival time.

        The RTSP stream arrives in bursts (after a network/decoder stall several
        frames come within a few ms; capture_fps showed 39.8 for a 30 fps camera).
        A frame recorded a second earlier but received in a burst got a timestamp
        almost equal to the previous one -> the car 'travelled' metres in
        milliseconds and 150-290 km/h ended up in the database. Here: next frame =
        previous + the mean frame period (from the last 30 s of arrivals), slowly
        pulled towards the arrival time (at most 3% of a period per frame). If the
        difference is > 2 s (a pause, a new connection) the clock jumps to the
        arrival time."""
        c = self._clock
        nominal = 1.0 / max(1.0, float(self.cfg.get("camera.fps", 30) or 30))
        if c is None or "arr" not in c:
            self._clock = {"ts": arrival, "arr": deque([arrival], maxlen=901), "period": nominal}
            self.live["clock_src"] = "rhythm"
            return arrival
        arr = c["arr"]
        arr.append(arrival)
        if len(arr) >= 300:  # mean period of the last up to 30 s (bursts and stalls together)
            c["period"] = min(max((arr[-1] - arr[0]) / (len(arr) - 1), 0.5 * nominal), 2.0 * nominal)
        pred = c["ts"] + c["period"]
        err = arrival - pred
        # pull at most 3% of a period per frame: a burst after a stall (0.3-1 s)
        # must not 'speed up' the clock, and a slow drift is corrected anyway
        corr = max(-0.03 * c["period"], min(0.03 * c["period"], 0.01 * err))
        ts = arrival if abs(err) > 2.0 else min(arrival, pred + corr)
        c["ts"] = ts
        self.live["clock_lag_ms"] = round((arrival - ts) * 1000.0, 1)
        return ts

    # ----- thread ①b: a separate decoder of a light substream for the PREVIEW
    def _preview_capture_loop(self) -> None:
        """Decodes a separate, light stream (e.g. the 1080p camera substream) only
        for the preview in the browser. Active only when camera.preview_source is
        set; detection uses the main source independently (e.g. 4K). This keeps
        the preview smooth without decoding 4K on the CPU."""
        cap = None
        prev_t = time.time()
        fps_ema = 0.0
        while self._running:
            src = self._preview_source
            if not src:
                if cap is not None:
                    cap.release()
                    cap = None
                time.sleep(0.3)
                continue
            if cap is None or self._preview_reload.is_set():
                self._preview_reload.clear()
                if cap is not None:
                    cap.release()
                    cap = None
                src = self._preview_source
                if not src:
                    continue
                cap = self._open_ffmpeg_capture(src)
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                if not cap.isOpened():
                    cap.release()
                    cap = None
                    time.sleep(1.0)
                    continue

            ok, frame = cap.read()
            if not ok or frame is None:
                cap.release()
                cap = None
                time.sleep(0.3)
                continue

            if self.rotate in _ROTATIONS:
                frame = cv2.rotate(frame, _ROTATIONS[self.rotate])

            now = time.time()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                inst = 1.0 / dt
                fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
                self.live["preview_fps"] = round(fps_ema, 1)
            self.live["preview_src_w"] = frame.shape[1]
            self.live["preview_src_h"] = frame.shape[0]

            if self.preview_enabled:
                self._enqueue_preview(frame, ts=now)

        if cap is not None:
            cap.release()

    # ----- thread ②: CPU scaling (4K→1080 for the stream, 4K→960 for detection)
    def _preprocess_loop(self) -> None:
        while self._running:
            try:
                frame, ts, cap_seq = self._cap_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            t0 = time.perf_counter()
            detect_frame, sx, sy = self._frame_for_detect(frame)
            detect_crop, roi_ox, roi_oy = self._crop_detect_frame(detect_frame, sx, sy)
            detect_crop, msx, msy = self._shrink_for_model(detect_crop)
            stream_frame = self._apply_capture_size(frame)
            t1 = time.perf_counter()
            self.live["t_resize"] = round((t1 - t0) * 1000, 1)
            if self._roi_crop:
                x1, y1, x2, y2 = self._roi_crop
                self.live["detect_crop"] = f"{x2 - x1}×{y2 - y1}"
            else:
                self.live["detect_crop"] = None

            self._raw_tick += 1
            if self._raw_tick % 6 == 0:
                with self._lock:
                    self._latest_raw = stream_frame
            fh, fw = stream_frame.shape[:2]
            self.live["frame_h"], self.live["frame_w"] = fh, fw
            self.live["camera_w"], self.live["camera_h"] = fw, fh

            if self._put_latest(
                self._detect_queue,
                (stream_frame, detect_crop, sx, sy, roi_ox, roi_oy, msx, msy, ts, cap_seq),
            ):
                self._dropped_detect += 1
                self.live["dropped_detect"] = self._dropped_detect

            # The preview in the browser runs at the full camera FPS (last bboxes),
            # whatever the max_fps inference limit is. When a separate preview
            # substream is set, _preview_capture_loop serves the preview, and here
            # we skip encoding from the heavy main frame (e.g. 4K).
            if self.preview_enabled and not self._preview_source:
                now_p = time.perf_counter()
                if self._preview_prev_t > 0:
                    dt_p = now_p - self._preview_prev_t
                    if dt_p > 0:
                        inst_p = 1.0 / dt_p
                        self._preview_fps_ema = (
                            inst_p
                            if self._preview_fps_ema == 0
                            else 0.9 * self._preview_fps_ema + 0.1 * inst_p
                        )
                        self.live["preview_fps"] = round(self._preview_fps_ema, 1)
                self._preview_prev_t = now_p
                self._enqueue_preview(stream_frame, ts=ts)

    # ----- thread ③: detection (the only owner of MPS) + logic + DB
    def _loop(self) -> None:
        prev_detect_t = 0.0
        fps_ema = 0.0
        last_detect = 0.0
        while self._running:
            try:
                (stream_frame, detect_crop, sx, sy, roi_ox, roi_oy, msx, msy, ts,
                 cap_seq) = self._detect_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            now = time.time()
            # Inference rate limit: if it is too soon after the last detection,
            # we skip the model run (saves GPU). The preprocess thread encodes the preview.
            if (
                self._detect_min_interval > 0.0
                and (now - last_detect) < self._detect_min_interval
            ):
                continue

            last_detect = now
            # Idle gate: empty road (no motion in the ROI and no vehicles in the
            # last inference) → the model is not needed. In shadow mode we only
            # count what it would skip.
            gate = self._idle_gate
            gate_skip = False
            if gate.enabled:
                gate_skip = gate.should_skip(
                    detect_crop, self._gate_roi(sx, sy, roi_ox, roi_oy, msx, msy), now
                )
                if gate.frames % 30 == 0:
                    self.live["gate"] = gate.stats()
                if gate_skip and not gate.shadow:
                    self.live["active_vehicles"] = 0
                    continue
            t0 = time.perf_counter()
            detect_crop = self._enhance_for_detect(detect_crop)
            ground = self._ground
            if ground is not None:
                tracks = self.detector.detect(detect_crop)
            else:
                tracks = self.detector.track(detect_crop)
            tracks = self._scale_tracks(tracks, msx, msy)
            tracks = self._offset_tracks(tracks, roi_ox, roi_oy)
            tracks = self._scale_tracks(tracks, sx, sy)
            tracks = [t for t in tracks if self._in_roi(*t.ground_point)]
            roi_dets = tracks
            if ground is not None:
                tracks = self._ground_track(ground, tracks, ts)
            t1 = time.perf_counter()
            if gate.enabled:
                gate.observe(gate_skip, roi_dets, tracks, now)
                if gate.shadow and ground is not None:
                    self._gate_paired(gate_skip, roi_dets, ts, now)
            self._update_px_vel(tracks, ts)
            with self._lock:
                self._last_tracks = tracks
                self._last_tracks_ts = ts
            capture_events = self._process(tracks, now, ts)
            if capture_events:
                self._save_captures(stream_frame, tracks, capture_events)
            self.speed.cleanup(now)
            self.counter.cleanup(now)
            self._class_votes = defaultdict(
                Counter,
                {k: v for k, v in self._class_votes.items() if k in self.counter._last_seen},
            )
            self._captured_ids &= set(self.counter._last_seen)
            t2 = time.perf_counter()

            detect_done = time.perf_counter()
            if prev_detect_t > 0:
                dt = detect_done - prev_detect_t
                if dt > 0:
                    inst = 1.0 / dt
                    fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
            prev_detect_t = detect_done
            self.live["active_vehicles"] = len(tracks)
            self.live["fps"] = round(fps_ema, 1)
            self.live["process_fps"] = round(fps_ema, 1)
            self.live["t_track"] = round((t1 - t0) * 1000, 1)
            self.live["t_logic"] = round((t2 - t1) * 1000, 1)

    # ------------------------------------------------------------------- logic
    def _world_or_pixels(self, pts):
        """Ground tracker coordinates: metres on the road, or (no calibration yet)
        pixels scaled to roughly metres so the tracker still works."""
        w = self.speed.to_world(pts)
        if w is None:
            return np.asarray(pts, dtype=np.float64).reshape(-1, 2) * 0.05
        return w

    def _ground_track(self, ground: GroundTracker, dets: list, ts: float) -> list:
        """Detections (full-frame pixels, inside the ROI) -> tracks with IDs."""
        if dets:
            xyxy = np.array([d.bbox for d in dets], dtype=np.float64)
            conf = np.array([d.conf for d in dets], dtype=np.float64)
            cls = np.array([d.cls_id for d in dets], dtype=np.float64)
        else:
            xyxy, conf, cls = np.zeros((0, 4)), np.zeros(0), np.zeros(0)
        names = self.detector.names
        out = []
        for tid, box, c, k in ground.update(xyxy, conf, cls, ts):
            out.append(Track(track_id=int(tid), bbox=tuple(float(v) for v in box),
                             cls_id=int(k), cls_name=str(names.get(int(k), str(k))), conf=float(c)))
        return out

    def _gate_paired(self, gate_skip: bool, dets: list, ts: float, now: float) -> None:
        """Shadow mode: a second tracker and a second counting line get only the frames
        that the gate would let through. Their count next to the real one shows the
        effect of the gate on counting for exactly the same traffic (no random
        spread in traffic volume)."""
        if self._shadow_ground is None:
            self._shadow_ground = GroundTracker(
                self._world_or_pixels, **(self.cfg.get("tracker.ground") or {}))
            self._shadow_counter = LineCounter(
                line=self.cfg.get("counting.line", [[0, 0], [1, 0]]),
                forget_after_seconds=self.cfg.get("counting.forget_after_seconds", 5),
            )
        if gate_skip:
            return
        for t in self._ground_track(self._shadow_ground, dets, ts):
            crossed, _ = self._shadow_counter.update(t.track_id, *t.ground_point, now)
            if crossed:
                self._idle_gate.paired(True, now)
        self._shadow_counter.cleanup(now)

    def _process(self, tracks, now: float, frame_ts: float | None = None) -> list[dict]:
        """Updates speeds/counting. Returns a list of events worth a capture
        (vehicles that went over the speed threshold when crossing the line).

        ``frame_ts`` = the time the frame was taken from the camera. We compute
        speed in frame time, not in the time the inference ended: the detection
        delay varies by a few to a dozen ms, which with a ~0.35 s window gave
        a few % of noise."""
        captures: list[dict] = []
        t_speed = frame_ts if frame_ts is not None else now
        for t in tracks:
            gx, gy = t.ground_point
            self._class_votes[t.track_id][t.cls_name] += 1
            speed = self.speed.update(t.track_id, gx, gy, t_speed)
            if speed is not None:
                self._speed_by_track[t.track_id] = speed

            crossed, direction = self.counter.update(t.track_id, gx, gy, now)
            if crossed:
                if self._idle_gate.enabled and self._idle_gate.shadow:
                    self._idle_gate.paired(False, now)
                speed_kmh = self._speed_by_track.get(t.track_id)
                vclass = self._dominant_class(t.track_id, t.cls_name)
                self.db.add_vehicle(
                    speed_kmh=speed_kmh,
                    direction=direction,
                    vclass=vclass,
                    ts=now,
                )
                if (
                    self._capture_enabled
                    and speed_kmh is not None
                    and self._capture_min_speed > 0
                    and speed_kmh >= self._capture_min_speed
                    and t.track_id not in self._captured_ids
                ):
                    self._captured_ids.add(t.track_id)
                    captures.append(
                        {
                            "track_id": t.track_id,
                            "speed_kmh": speed_kmh,
                            "direction": direction,
                            "vclass": vclass,
                            "ts": now,
                        }
                    )
        return captures

    def _dominant_class(self, track_id: int, fallback: str) -> str:
        votes = self._class_votes.get(track_id)
        return votes.most_common(1)[0][0] if votes else fallback

    # ------------------------------------------------------------- captures/gallery
    def _save_captures(self, frame: np.ndarray, tracks, events: list[dict]) -> None:
        """Saves an annotated photo of the offender(s) (with time and speed)
        to disk + a record in the database. Offenders are marked with a red box."""
        try:
            ev_ids = {e["track_id"] for e in events}
            snap = frame.copy()
            self._annotate(
                snap,
                tracks,
                speeds=self._speed_by_track,
                labels=self._class_labels_snapshot(tracks),
                line=self.line,
            )
            sc = self._overlay_scale(snap.shape[0])
            for t in tracks:
                if t.track_id in ev_ids:
                    x1, y1, x2, y2 = (int(v) for v in t.bbox)
                    cv2.rectangle(
                        snap, (x1, y1), (x2, y2), (0, 0, 255), sc["stroke"] + 2
                    )

            h, w = snap.shape[:2]
            mw = self._capture_max_width
            if mw and w > mw:
                snap = cv2.resize(snap, (mw, int(h * (mw / w))))

            ts = events[0]["ts"]
            top_speed = max(e["speed_kmh"] for e in events)
            stamp = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
            banner_scale = max(0.6, snap.shape[0] / 1080.0 * 0.8)
            self._label(
                snap,
                f"{stamp}   {top_speed:.0f} km/h",
                (12, int(28 * banner_scale) + 8),
                (0, 255, 255),
                scale=banner_scale,
                thickness=max(1, round(banner_scale * 1.5)),
            )

            ok, buf = cv2.imencode(
                ".jpg",
                snap,
                [int(cv2.IMWRITE_JPEG_QUALITY), self._capture_jpeg_quality],
            )
            if not ok:
                return
            data = buf.tobytes()
            os.makedirs(self.capture_dir, exist_ok=True)
            for e in events:
                fname = "cap_{stamp}_{spd:03d}kmh_{tid}.jpg".format(
                    stamp=datetime.fromtimestamp(e["ts"]).strftime("%Y%m%d_%H%M%S"),
                    spd=int(round(e["speed_kmh"])),
                    tid=e["track_id"],
                )
                with open(os.path.join(self.capture_dir, fname), "wb") as fh:
                    fh.write(data)
                cap_id = self.db.add_capture(
                    image=fname,
                    speed_kmh=e["speed_kmh"],
                    direction=e["direction"],
                    vclass=e["vclass"],
                    ts=e["ts"],
                )
                if self._video_enabled:
                    with self._video_lock:
                        self._video_triggers.append(
                            {
                                "capture_id": cap_id,
                                "ts": e["ts"],
                                "speed_kmh": e["speed_kmh"],
                                "track_id": e["track_id"],
                            }
                        )
            self._prune_captures()
        except Exception:  # noqa: BLE001
            pass

    def _prune_captures(self) -> None:
        """Keeps the number of captures within max_files (deletes the oldest)."""
        if self._capture_max_files <= 0:
            return
        over = self.db.count_captures() - self._capture_max_files
        if over <= 0:
            return
        for row in self.db.oldest_captures(over):
            for name in (row.get("image"), row.get("video")):
                if not name:
                    continue
                try:
                    os.remove(os.path.join(self.capture_dir, name))
                except OSError:
                    pass
                if name.lower().endswith(".mp4"):
                    try:
                        os.remove(os.path.join(self.capture_dir, name + ".web.mp4"))
                    except OSError:
                        pass
            self.db.delete_capture(row["id"])

    # ------------------------------------------------------------- video clip
    def _feed_video_buffer(self, frame: np.ndarray, ts: float) -> None:
        """Adds the READY, annotated stream frame (with bounding boxes) to the
        ring buffer (pre-roll) and to the active recordings (post-roll). This way
        the clip has the same boxes/speeds as the preview. Frames are kept as
        JPEG (saves memory). Throttled to capture.video.fps. Called from the
        encoder thread (the preview rhythm)."""
        if self._video_fps > 0 and (ts - self._video_last_buf_t) < (
            1.0 / self._video_fps
        ):
            return
        self._video_last_buf_t = ts
        h, w = frame.shape[:2]
        mw = self._video_width
        small = (
            cv2.resize(frame, (mw, int(h * (mw / w)))) if mw and w > mw else frame
        )
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return
        item = (ts, buf.tobytes())
        with self._video_lock:
            self._frame_ring.append(item)
            cutoff = ts - (self._video_pre + 1.0)
            while self._frame_ring and self._frame_ring[0][0] < cutoff:
                self._frame_ring.popleft()

            # Add post-roll frames to the running recordings; finish them after the deadline.
            finished = []
            for rec in self._active_recordings:
                rec["frames"].append(item)
                if ts >= rec["deadline"]:
                    finished.append(rec)
            for rec in finished:
                self._active_recordings.remove(rec)
                try:
                    self._video_write_queue.put_nowait(rec)
                except queue.Full:
                    pass

            # New triggers -> active recordings (pre-roll = a snapshot of the ring).
            if self._video_triggers:
                for trg in self._video_triggers:
                    pre = [
                        it
                        for it in self._frame_ring
                        if it[0] >= trg["ts"] - self._video_pre
                    ]
                    self._active_recordings.append(
                        {
                            "capture_id": trg["capture_id"],
                            "deadline": trg["ts"] + self._video_post,
                            "meta": trg,
                            "frames": pre,
                        }
                    )
                self._video_triggers = []

    def _video_writer_loop(self) -> None:
        while True:
            rec = self._video_write_queue.get()
            if rec is None:
                break
            try:
                self._write_video(rec)
            except Exception:  # noqa: BLE001
                pass

    def _write_video(self, rec: dict) -> None:
        frames = rec.get("frames") or []
        if not frames:
            return
        first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
        if first is None:
            return
        h, w = first.shape[:2]
        # We compute the real FPS of the clip from the timestamps (not from the
        # nominal target fps). Otherwise, when the real frame rate differs from the
        # target, playback runs faster/slower than real time.
        span = frames[-1][0] - frames[0][0]
        if span > 0 and len(frames) > 1:
            fps = (len(frames) - 1) / span
        else:
            fps = float(self._video_fps)
        fps = max(1.0, min(60.0, fps))
        meta = rec.get("meta", {})
        ts0 = meta.get("ts", time.time())
        fname = "cap_{stamp}_{spd:03d}kmh_{tid}.mp4".format(
            stamp=datetime.fromtimestamp(ts0).strftime("%Y%m%d_%H%M%S"),
            spd=int(round(meta.get("speed_kmh") or 0)),
            tid=meta.get("track_id", 0),
        )
        path = os.path.join(self.capture_dir, fname)
        decoded: list = []
        for ts, jb in frames:
            fr = cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_COLOR)
            if fr is None:
                continue
            if fr.shape[1] != w or fr.shape[0] != h:
                fr = cv2.resize(fr, (w, h))
            self._label(
                fr,
                datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S"),
                (8, 22),
                (0, 255, 255),
                scale=0.55,
                thickness=1,
            )
            decoded.append(fr)
        if not decoded:
            return

        from .capture_media import write_mp4_from_bgr_frames

        if not write_mp4_from_bgr_frames(path, decoded, fps, w, h):
            return

        cap_id = meta.get("capture_id")
        if cap_id is not None:
            self.db.set_capture_video(cap_id, fname)

    # ---------------------------------------------------------------- rendering
    @staticmethod
    def _overlay_scale(frame_h: int) -> dict:
        """Annotation scale relative to 1080p. At 4K the text and boxes are 2x bigger."""
        s = max(0.75, frame_h / 1080.0)
        return {
            "font": 0.5 * s,
            "thick": max(1, round(s)),
            "stroke": max(1, round(2 * s)),
            "circle": max(3, round(3 * s)),
            "label_gap": max(6, round(6 * s)),
        }

    def _update_px_vel(self, tracks, ts: float) -> None:
        """Speed of the boxes in pixels/s (smoothed), from successive detections."""
        seen = set()
        for t in tracks:
            gx, gy = t.ground_point
            prev = self._px_prev.get(t.track_id)
            if prev is not None and 0.0 < ts - prev[2] < 0.5:
                dt = ts - prev[2]
                vx, vy = (gx - prev[0]) / dt, (gy - prev[1]) / dt
                old = self._px_vel.get(t.track_id)
                if old is not None:
                    vx, vy = 0.5 * vx + 0.5 * old[0], 0.5 * vy + 0.5 * old[1]
                self._px_vel[t.track_id] = (vx, vy)
            else:
                self._px_vel.pop(t.track_id, None)
            self._px_prev[t.track_id] = (gx, gy, ts)
            seen.add(t.track_id)
        for tid in [k for k, v in self._px_prev.items() if k not in seen and ts - v[2] > 2.0]:
            self._px_prev.pop(tid, None)
            self._px_vel.pop(tid, None)

    def _extrapolate(self, tracks, age: float) -> list:
        """Boxes shifted by speed x detection age (0-0.3 s), for the preview frame."""
        if not tracks or not (0.0 < age <= 0.3):
            return list(tracks)
        out = []
        for t in tracks:
            v = self._px_vel.get(t.track_id)
            if v is None:
                out.append(t)
                continue
            dx, dy = v[0] * age, v[1] * age
            x1, y1, x2, y2 = t.bbox
            out.append(Track(track_id=t.track_id, bbox=(x1 + dx, y1 + dy, x2 + dx, y2 + dy),
                             cls_id=t.cls_id, cls_name=t.cls_name, conf=t.conf))
        return out

    def _class_labels_snapshot(self, tracks) -> dict[int, str]:
        labels: dict[int, str] = {}
        for t in tracks:
            labels[t.track_id] = self._dominant_class(t.track_id, t.cls_name)
        return labels

    def _enqueue_preview(
        self, frame: np.ndarray, tracks: list | None = None, *, ts: float | None = None
    ) -> None:
        if ts is None:
            ts = time.time()
        with self._lock:
            if tracks is not None:
                track_list = list(tracks)
            else:
                track_list = self._extrapolate(self._last_tracks, ts - self._last_tracks_ts)
            # Coordinates of tracks/line are at the DETECTION resolution (main frame,
            # e.g. 4K). We pass it as a reference so the encoder can scale the
            # bboxes also when the preview comes from a light substream of a different size.
            ref_w = int(self.live.get("frame_w") or frame.shape[1])
            ref_h = int(self.live.get("frame_h") or frame.shape[0])
            # No copy: the encoder thread makes a fresh frame anyway (resize or copy),
            # so the raw preview (_latest_raw) is never annotated.
            job = (
                frame,
                track_list,
                dict(self._speed_by_track),
                self._class_labels_snapshot(track_list),
                list(self.line) if self.line else None,
                ref_w,
                ref_h,
                ts,
            )
        try:
            self._encode_queue.put_nowait(job)
        except queue.Full:
            try:
                self._encode_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._encode_queue.put_nowait(job)
            except queue.Full:
                pass

    def _annotate(
        self,
        frame: np.ndarray,
        tracks,
        *,
        speeds: dict[int, float] | None = None,
        labels: dict[int, str] | None = None,
        line=None,
    ) -> np.ndarray:
        speeds = speeds if speeds is not None else self._speed_by_track
        line = line if line is not None else self.line
        sc = self._overlay_scale(frame.shape[0])
        if line and self._show_counting_line:
            p1 = (int(line[0][0]), int(line[0][1]))
            p2 = (int(line[1][0]), int(line[1][1]))
            cv2.line(frame, p1, p2, (0, 200, 255), sc["stroke"])

        for t in tracks:
            x1, y1, x2, y2 = (int(v) for v in t.bbox)
            speed = speeds.get(t.track_id)
            color = (0, 220, 0) if speed is None else (0, 165, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, sc["stroke"])
            label = (labels or {}).get(t.track_id) or self._dominant_class(
                t.track_id, t.cls_name
            )
            if speed is not None:
                label += " stopped" if speed == 0.0 else f" {speed:.0f} km/h"
            self._label(
                frame,
                label,
                (x1, y1 - sc["label_gap"]),
                color,
                scale=sc["font"],
                thickness=sc["thick"],
            )
            gx, gy = t.ground_point
            cv2.circle(frame, (int(gx), int(gy)), sc["circle"], (255, 0, 0), -1)
        return frame

    def _draw_roi(self, frame: np.ndarray) -> None:
        """Darkens the area OUTSIDE the ROI and draws the outline of the analysed zone."""
        h, w = frame.shape[:2]
        if self._roi_mask is None or self._roi_mask.shape[:2] != (h, w):
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m, [self.roi], 255)
            self._roi_mask = m
        dark = cv2.convertScaleAbs(frame, alpha=0.45)
        # We take the ROI inside from the original, the rest from the darkened copy (a C operation).
        cv2.copyTo(frame, self._roi_mask, dark)
        frame[:] = dark
        cv2.polylines(frame, [self.roi], True, (80, 220, 80), 2)

    @staticmethod
    def _label(img, text, org, color, scale=0.5, thickness=1):
        x, y = int(org[0]), int(org[1])
        pad = max(2, round(2 * scale))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        cv2.rectangle(
            img,
            (x - pad, y - th - pad),
            (x + tw + pad, y + pad),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            img,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    def _deflicker(self, frame: np.ndarray) -> np.ndarray:
        """Reduces lamp flicker in the image sent to the browser.

        A time filter: static parts (a lit pavement/road at night) are
        averaged between frames, which removes flicker and noise, while areas with
        real motion (vehicles, pedestrians) take the current pixels, with no smearing.

        The key idea: flicker is a change of BRIGHTNESS, not of structure. So we
        compute motion on an image normalised by local brightness. This way
        the pulsing of the light alone is NOT taken for motion (and is smoothed),
        while a moving edge (motion) is. It works only on the preview;
        detection uses the raw frame.
        """
        if not self._flicker_enabled or self._flicker_strength <= 0.0:
            self._flicker_prev = None
            return frame

        # Performance (important on ARM/Jetson, where this filter choked the preview
        # to ~5 fps): we compute the motion mask on an image shrunk 2x (4x fewer
        # pixels; the blur windows are smaller to match), and the full resolution
        # is touched only by one blend of the frame with the history
        # (cv2.blendLinear, SIMD) instead of a series of temporary float arrays in numpy.
        h, w = frame.shape[:2]
        sw, sh = max(1, w // 2), max(1, h // 2)
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
        g_cur = cv2.transform(small.astype(np.float32), _GRAY_MEAN)

        strength = self._flicker_strength
        if self._flicker_dark_only and self._flicker_dark_threshold > 0:
            luma = float(cv2.mean(g_cur)[0])
            lo = self._flicker_dark_threshold * 0.5
            if luma >= self._flicker_dark_threshold:
                factor = 0.0
            elif luma <= lo:
                factor = 1.0
            else:
                factor = (self._flicker_dark_threshold - luma) / (
                    self._flicker_dark_threshold - lo
                )
            strength *= factor
            if strength <= 0.0:
                # Bright scene: no filter and no cost; the history will start again.
                self._flicker_prev = None
                return frame

        prev = self._flicker_prev
        if prev is None or prev[0].shape != frame.shape:
            self._flicker_prev = (frame.astype(np.float32), g_cur)
            return frame
        prev_f, g_prev = prev

        # Local brightness (a big blur). Dividing by it removes the pure light
        # pulsing (flicker) from the difference and leaves changes of structure (motion).
        mc = cv2.blur(g_cur, (15, 15))
        mp = cv2.blur(g_prev, (15, 15))
        mc += 1.0
        mp += 1.0
        sdiff = cv2.absdiff(cv2.divide(g_cur, mc), cv2.divide(g_prev, mp))
        motion = cv2.blur(sdiff, (3, 3))
        m = np.clip(motion * (1.0 / self._flicker_motion_threshold), 0.0, 1.0)
        # Weight towards the history: max for static/flicker, ~0 for real motion.
        w_hist = cv2.resize(
            (strength * (1.0 - m)).astype(np.float32), (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        w_cur = 1.0 - w_hist
        out = cv2.blendLinear(frame.astype(np.float32), prev_f, w_cur, w_hist)
        g_out = cv2.transform(
            cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA), _GRAY_MEAN
        )
        self._flicker_prev = (out, g_out)
        return out.astype(np.uint8)

    def _encode_one(self, frame: np.ndarray, key: str) -> bytes | None:
        preset = STREAM_PRESETS.get(key)
        if preset is None:
            return None
        h, w = frame.shape[:2]
        sw, q = preset["width"], preset["quality"]
        out = frame
        if sw and w > sw:
            scale = sw / w
            out = cv2.resize(frame, (sw, int(h * scale)))
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        return buf.tobytes() if ok else None

    @staticmethod
    def _encode_jpeg(frame: np.ndarray, quality: int) -> bytes | None:
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        )
        return buf.tobytes() if ok else None

    def _encode_worker(self) -> None:
        while True:
            job = self._encode_queue.get()
            if job is None:
                self._jpeg_queue.put(None)
                break
            frame, tracks, speeds, labels, line, ref_w, ref_h, ts = job
            key = self._stream_encode_key
            preset = STREAM_PRESETS.get(key, {})
            sw = int(preset.get("width", 0) or 0)
            quality = int(preset.get("quality", 90))

            # First we shrink to the target preview resolution, and ONLY then
            # filter/annotate/encode. With a 4K camera and a 1080p stream
            # that is ~4x less work (deflicker, drawing, JPEG) than working on the full frame.
            h, w = frame.shape[:2]
            if sw and w > sw:
                work = cv2.resize(frame, (sw, int(h * (sw / w))))
            else:
                work = frame.copy()  # already small enough / a raw frame, so we copy it
            # We scale the coordinates from the detection resolution (ref) to the real
            # preview frame. This handles both modes: a single stream (ref ==
            # the 4K frame) and dual-stream (ref=4K, preview from the 1080p substream).
            fh, fw = work.shape[:2]
            sx = (fw / ref_w) if ref_w else 1.0
            sy = (fh / ref_h) if ref_h else 1.0
            if abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6:
                tracks = self._scale_tracks(tracks, sx, sy)
                if line:
                    line = [
                        [line[0][0] * sx, line[0][1] * sy],
                        [line[1][0] * sx, line[1][1] * sy],
                    ]

            tf0 = time.perf_counter()
            work = self._deflicker(work)
            tf1 = time.perf_counter()
            self._annotate(work, tracks, speeds=speeds, labels=labels, line=line)
            t2 = time.perf_counter()
            self.live["t_flicker"] = round((tf1 - tf0) * 1000, 1)
            self.live["t_annot"] = round((t2 - tf1) * 1000, 1)
            self._put_latest(self._jpeg_queue, (work, key, preset, quality, ts))

    def _jpeg_worker(self) -> None:
        """Preview stage ②: JPEG of the finished (annotated) frame + the clip buffer."""
        while True:
            job = self._jpeg_queue.get()
            if job is None:
                break
            work, key, preset, quality, ts = job
            t2 = time.perf_counter()
            jpeg = self._encode_jpeg(work, quality)
            t3 = time.perf_counter()
            lag_ms = (time.time() - ts) * 1000.0
            self._preview_lag_ema = (
                lag_ms
                if self._preview_lag_ema == 0
                else 0.9 * self._preview_lag_ema + 0.1 * lag_ms
            )
            self.live["preview_lag_ms"] = round(self._preview_lag_ema, 0)
            # Cache of the annotated stream for the video clips (with bounding boxes).
            if self._video_enabled:
                self._feed_video_buffer(work, ts)
            self.live["t_encode"] = round((t3 - t2) * 1000, 1)
            # The real number of preview frames sent to the browser.
            now_e = time.perf_counter()
            if self._encoded_prev_t > 0 and now_e > self._encoded_prev_t:
                inst = 1.0 / (now_e - self._encoded_prev_t)
                self._encoded_fps_ema = (
                    inst if self._encoded_fps_ema == 0
                    else 0.9 * self._encoded_fps_ema + 0.1 * inst
                )
                self.live["stream_fps"] = round(self._encoded_fps_ema, 1)
            self._encoded_prev_t = now_e
            if jpeg is None:
                continue
            jpegs = {key: jpeg}
            auto = STREAM_PRESETS.get("auto", {})
            if key != "auto" and auto.get("width") == preset.get("width") and auto.get(
                "quality"
            ) == preset.get("quality"):
                jpegs["auto"] = jpeg
            with self._lock:
                self._jpegs = jpegs

    def _render_message(self, text: str) -> None:
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        self._label(frame, text, (20, 180), (0, 0, 255), scale=0.7)
        jpeg = self._encode_one(frame, self._stream_encode_key)
        if jpeg:
            with self._lock:
                self._jpegs = {self._stream_encode_key: jpeg}
