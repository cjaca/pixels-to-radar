"""Detecting and tracking vehicles with YOLO (ultralytics) + ByteTrack.

Two detection modes:
- standard: one pass of the model over the whole frame (fast),
- tiling/SAHI: the frame is cut into overlapping tiles, plus a separate pass over
  the whole frame; the detections are merged (NMS). This greatly improves the
  detection of small, far-away objects (e.g. motorbikes seen from the 14th floor)
  at the cost of FPS.

In tiling mode the ByteTrack tracker is driven by hand: we feed it the merged
detections (ultralytics does not let us pass our own detections through model.track).
"""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

_log = logging.getLogger(__name__)


@dataclass
class Track:
    track_id: int
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    cls_id: int
    cls_name: str
    conf: float

    @property
    def ground_point(self) -> tuple[float, float]:
        """The point that touches the road: the middle of the bottom edge of the box."""
        x1, _, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, y2

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0


class _Detections:
    """A minimal detection object that matches the interface BYTETracker needs.

    The tracker reads: ``conf``, ``cls``, ``xywh`` (centre + size), indexing with a
    boolean mask, and ``len()``.
    """

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx) -> "_Detections":
        return _Detections(self.xyxy[idx], self.conf[idx], self.cls[idx])

    @property
    def xywh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1], axis=1)


# A fixed folder for the YOLO weights, independent of the folder the app was started from.
# This way a model that was downloaded once is never downloaded again (e.g. after the cwd changes).
_WEIGHTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights"
)


def _resolve_weights_path(name: str) -> str:
    """Maps a bare model name (e.g. 'yolo26s.pt') to a path in the weights/ folder.

    Absolute paths, or paths that contain a separator, stay as they are. This lets you
    point to your own weights. For a bare file name we give a stable cache.
    """
    if not name or os.path.sep in name or os.path.isabs(name):
        return name
    os.makedirs(_WEIGHTS_DIR, exist_ok=True)
    return os.path.join(_WEIGHTS_DIR, name)


class VehicleDetector:
    def __init__(
        self,
        model_path: str,
        device: str,
        confidence: float,
        imgsz: int,
        vehicle_classes: list[int],
        tracker_cfg: str,
        tiling: dict | None = None,
        tensorrt: str | bool = "auto",
        trt_precision: str = "fp16",
    ):
        from ultralytics import YOLO

        self.model = YOLO(_resolve_weights_path(model_path))
        self.model_path = model_path
        self.device = self._resolve_device(device)
        self.half = self.device in ("mps", "cuda", 0)
        self._fp16 = self._fp16_kwargs(self.half)
        self.confidence = confidence
        self.imgsz = imgsz
        self.vehicle_classes = vehicle_classes
        self.tracker_cfg = tracker_cfg
        self.names = self.model.names
        # Offset for the track IDs: after the model is swapped (PyTorch <-> TensorRT) the
        # tracker starts from 1, so we add a base to keep the IDs from clashing with earlier ones.
        self._track_model = None
        self._tid_base = 0
        self._tid_max = 0

        self.trt_precision = "int8" if str(trt_precision).lower() == "int8" else "fp16"
        self.configure_tensorrt(tensorrt)
        self.configure_tiling(tiling)

    @staticmethod
    def _fp16_kwargs(half: bool) -> dict:
        """The half-precision argument that fits the ultralytics version: newer releases
        replaced ``half=True`` with ``quantize=16`` (the old one warns on every frame)."""
        if not half:
            return {}
        try:
            from ultralytics.utils import DEFAULT_CFG_DICT

            if "quantize" in DEFAULT_CFG_DICT:
                return {"quantize": 16}
        except Exception:
            pass
        return {"half": True}

    @staticmethod
    def _resolve_device(device: str):
        if device and device != "auto":
            return device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        return "cpu"

    # --------------------------------------------------------------- configuration
    def set_model(self, model_path: str) -> None:
        """Reloads the model weights (e.g. yolo26s -> yolo26m). No change = no-op.

        Ultralytics downloads the weights if they are missing (this can take a moment).
        """
        if not model_path or model_path == self.model_path:
            return
        from ultralytics import YOLO

        model = YOLO(_resolve_weights_path(model_path))
        self.model = model
        self.model_path = model_path
        self.names = model.names
        self._trt_engines = {}
        self._trt_failed = set()
        self._reset_tracker()

    # ------------------------------------------------------------------ TensorRT
    def configure_tensorrt(self, mode) -> None:
        """Turns on the TensorRT engines (FP16) for standard detection on CUDA.

        ``auto`` (default): active only on a CUDA device that has the ``tensorrt``
        package installed (e.g. Jetson). Nothing changes anywhere else.
        The engine is built in the background for one exact input shape (the ROI crop
        after letterboxing) and saved in weights/. Until the build ends, and if the
        build fails, detection uses the normal PyTorch model.
        """
        self._trt_engines: dict[tuple[int, int], object] = {}
        self._trt_failed: set[tuple[int, int]] = set()
        self._trt_build: tuple[tuple[int, int], subprocess.Popen] | None = None
        self._trt_next_check = 0.0
        self.backend = "pytorch"
        enabled = str(mode).strip().lower() not in ("false", "0", "off", "no", "none", "")
        if enabled and not str(self.device).startswith(("cuda", "0")):
            enabled = False
        if enabled:
            try:
                import tensorrt  # noqa: F401
            except Exception:
                enabled = False
        self.trt_enabled = enabled

    def _rect_shape(self, frame_shape) -> tuple[int, int]:
        """Input shape (h, w) after letterboxing. It is the same shape ultralytics
        picks for the PyTorch model (longer side = imgsz, shorter side up to a multiple of 32)."""
        h, w = frame_shape[:2]
        size = int(self.imgsz)
        r = min(size / h, size / w)
        nw, nh = round(w * r), round(h * r)
        return nh + (size - nh) % 32, nw + (size - nw) % 32

    def _engine_path(self, shape: tuple[int, int]) -> str:
        # -e2e: an engine with an NMS-free head (YOLO26 one-to-one, output 300x6), with no
        # NMS in Python, which at conf 0.05 cost about 13 ms per frame.
        base, _ext = os.path.splitext(_resolve_weights_path(self.model_path))
        return f"{base}-{shape[0]}x{shape[1]}-{self.trt_precision}-e2e.engine"

    def _trt_model_for(self, shape: tuple[int, int]):
        """Returns the loaded engine for the shape, or None (then PyTorch is used)."""
        eng = self._trt_engines.get(shape)
        if eng is not None:
            return eng
        now = time.monotonic()
        if shape in self._trt_failed or now < self._trt_next_check:
            return None
        self._trt_next_check = now + 2.0

        if self._trt_build is not None:
            b_shape, proc = self._trt_build
            rc = proc.poll()
            if rc is None:
                return None  # budowa trwa (jedna naraz)
            self._trt_build = None
            if rc != 0 or not os.path.isfile(self._engine_path(b_shape)):
                _log.warning("TensorRT: budowa silnika %s nieudana (rc=%s)", b_shape, rc)
                self._trt_failed.add(b_shape)
                if b_shape == shape:
                    return None

        path = self._engine_path(shape)
        if os.path.isfile(path):
            try:
                from ultralytics import YOLO

                eng = YOLO(path, task="detect")
                self._trt_engines[shape] = eng
                _log.warning("TensorRT: using engine %s", os.path.basename(path))
                return eng
            except Exception as exc:  # noqa: BLE001
                _log.warning("TensorRT: cannot load %s: %s", path, exc)
                self._trt_failed.add(shape)
                return None

        pt_path = _resolve_weights_path(self.model_path)
        if not os.path.isfile(pt_path):
            self._trt_failed.add(shape)
            return None
        try:
            log = open(path + ".log", "w")  # noqa: SIM115
            proc = subprocess.Popen(
                [sys.executable, "-m", "speedcam.trt_export", pt_path,
                 str(shape[0]), str(shape[1]), path, self.trt_precision],
                cwd=os.path.dirname(_WEIGHTS_DIR),
                stdout=log,
                stderr=subprocess.STDOUT,
                preexec_fn=lambda: os.nice(10),
            )
            self._trt_build = (shape, proc)
            _log.warning(
                "TensorRT: building engine %s in the background (about ten to twenty minutes; PyTorch until then)",
                os.path.basename(path),
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning("TensorRT: cannot start the build: %s", exc)
            self._trt_failed.add(shape)
        return None

    def configure_tiling(self, tiling: dict | None) -> None:
        tiling = tiling or {}
        self.tiling = bool(tiling.get("enabled", False))
        self.tile_rows = max(1, int(tiling.get("rows", 2)))
        self.tile_cols = max(1, int(tiling.get("cols", 2)))
        self.tile_overlap = float(tiling.get("overlap", 0.2))
        self.tile_imgsz = int(tiling.get("imgsz", 960))
        self.nms_iou = float(tiling.get("nms_iou", 0.5))
        self._reset_tracker()

    def _reset_tracker(self) -> None:
        """Builds a fresh ByteTrack (used only in tiling mode)."""
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(**self._tracker_args())
        self._tracker = BYTETracker(args)

    def _tracker_args(self) -> dict:
        """ByteTrack settings: the ultralytics defaults, overridden by the tracker.config
        file (if it is a path to an existing YAML). It is the same file as for model.track()."""
        args = {
            "tracker_type": "bytetrack",
            "track_high_thresh": 0.25,
            "track_low_thresh": 0.1,
            "new_track_thresh": 0.25,
            "track_buffer": 30,
            "match_thresh": 0.8,
            "fuse_score": True,
        }
        path = self.tracker_cfg
        if path and os.path.isfile(path):
            try:
                import yaml

                with open(path, encoding="utf-8") as fh:
                    loaded = yaml.safe_load(fh) or {}
                args.update({k: v for k, v in loaded.items() if k in args})
            except Exception as exc:  # noqa: BLE001
                _log.warning("Could not load %s: %s. Using the default ByteTrack", path, exc)
        return args

    # -------------------------------------------------------------------- detection
    def track(self, frame: np.ndarray) -> list[Track]:
        if self.tiling:
            return self._track_tiled(frame)
        return self._track_builtin(frame)

    def _pick_model(self, frame: np.ndarray):
        """The PyTorch model, or a ready TensorRT engine for the shape of this frame."""
        model = self.model
        kwargs = {"imgsz": self.imgsz, **self._fp16}
        if self.trt_enabled:
            shape = self._rect_shape(frame.shape)
            engine = self._trt_model_for(shape)
            if engine is not None:
                # The engine has a fixed input shape, and its precision (FP16) is fixed when it is built.
                model = engine
                kwargs = {"imgsz": list(shape)}
        self.backend = "tensorrt" if model is not self.model else "pytorch"
        return model, kwargs

    def detect(self, frame: np.ndarray) -> list[Track]:
        """Same detections, no tracking (track_id=0): for an external tracker such as
        speedcam.ground_tracker.GroundTracker, which works in road coordinates."""
        if self.tiling:
            d = self._detect_tiled(frame)
            return [self._make_track(0, box, int(c), float(s))
                    for box, s, c in zip(d.xyxy, d.conf, d.cls)]
        model, kwargs = self._pick_model(frame)
        r = model.predict(
            frame,
            classes=self.vehicle_classes,
            conf=self.confidence,
            device=self.device,
            verbose=False,
            **kwargs,
        )[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        return [self._make_track(0, box, int(c), float(s)) for box, c, s in zip(xyxy, clss, confs)]

    def _track_builtin(self, frame: np.ndarray) -> list[Track]:
        model, kwargs = self._pick_model(frame)
        if model is not self._track_model:
            self._track_model = model
            self._tid_base = self._tid_max

        results = model.track(
            frame,
            persist=True,
            classes=self.vehicle_classes,
            conf=self.confidence,
            device=self.device,
            tracker=self.tracker_cfg,
            verbose=False,
            **kwargs,
        )
        out: list[Track] = []
        if not results:
            return out
        r = results[0]
        if r.boxes is None or r.boxes.id is None:
            return out

        xyxy = r.boxes.xyxy.cpu().numpy()
        ids = r.boxes.id.cpu().numpy().astype(int) + self._tid_base
        if len(ids):
            self._tid_max = max(self._tid_max, int(ids.max()))
        clss = r.boxes.cls.cpu().numpy().astype(int)
        confs = r.boxes.conf.cpu().numpy()
        for box, tid, cls_id, conf in zip(xyxy, ids, clss, confs):
            out.append(self._make_track(int(tid), box, int(cls_id), float(conf)))
        return out

    def _track_tiled(self, frame: np.ndarray) -> list[Track]:
        dets = self._detect_tiled(frame)
        tracks_arr = self._tracker.update(dets, img=None)
        out: list[Track] = []
        for row in tracks_arr:
            x1, y1, x2, y2 = row[0], row[1], row[2], row[3]
            tid, cls_id, score = int(row[4]), int(row[6]), float(row[5])
            out.append(
                self._make_track(tid, (x1, y1, x2, y2), cls_id, score)
            )
        return out

    def _make_track(self, tid: int, box, cls_id: int, conf: float) -> Track:
        return Track(
            track_id=tid,
            bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            cls_id=cls_id,
            cls_name=str(self.names.get(cls_id, str(cls_id))),
            conf=conf,
        )

    def _tiles(self, w: int, h: int) -> list[tuple[int, int, int, int]]:
        """Returns the tile rectangles (x0, y0, x1, y1) with overlap, + the whole frame."""
        rects: list[tuple[int, int, int, int]] = [(0, 0, w, h)]  # whole frame
        tw = w / self.tile_cols
        th = h / self.tile_rows
        ox = tw * self.tile_overlap
        oy = th * self.tile_overlap
        for r in range(self.tile_rows):
            for c in range(self.tile_cols):
                x0 = int(max(0, c * tw - ox))
                y0 = int(max(0, r * th - oy))
                x1 = int(min(w, (c + 1) * tw + ox))
                y1 = int(min(h, (r + 1) * th + oy))
                if x1 > x0 and y1 > y0:
                    rects.append((x0, y0, x1, y1))
        return rects

    def _detect_full(self, frame: np.ndarray) -> _Detections:
        """One pass of the model over the whole frame (no tracking), for comparisons."""
        res = self.model.predict(
            frame,
            classes=self.vehicle_classes,
            conf=self.confidence,
            imgsz=self.imgsz,
            device=self.device,
            **self._fp16,
            verbose=False,
        )[0]
        b = res.boxes
        if b is None or len(b) == 0:
            return _Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
        return _Detections(
            b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()
        )

    def _detect_tiled(self, frame: np.ndarray) -> _Detections:
        h, w = frame.shape[:2]
        rects = self._tiles(w, h)
        imgs = [frame[y0:y1, x0:x1] for (x0, y0, x1, y1) in rects]

        results = self.model.predict(
            imgs,
            classes=self.vehicle_classes,
            conf=self.confidence,
            imgsz=self.tile_imgsz,
            device=self.device,
            **self._fp16,
            verbose=False,
        )

        boxes_all: list[np.ndarray] = []
        conf_all: list[np.ndarray] = []
        cls_all: list[np.ndarray] = []
        for (x0, y0, _x1, _y1), res in zip(rects, results):
            b = res.boxes
            if b is None or len(b) == 0:
                continue
            xyxy = b.xyxy.cpu().numpy().astype(np.float32)
            xyxy[:, [0, 2]] += x0
            xyxy[:, [1, 3]] += y0
            boxes_all.append(xyxy)
            conf_all.append(b.conf.cpu().numpy().astype(np.float32))
            cls_all.append(b.cls.cpu().numpy().astype(np.float32))

        if not boxes_all:
            return _Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0))

        xyxy = np.concatenate(boxes_all, axis=0)
        conf = np.concatenate(conf_all, axis=0)
        cls = np.concatenate(cls_all, axis=0)
        keep = self._nms(xyxy, conf, self.nms_iou)
        return _Detections(xyxy[keep], conf[keep], cls[keep])

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
        """Class-agnostic NMS (merges the duplicates between tiles and the whole frame)."""
        if len(boxes) == 0:
            return []
        x1, y1, x2, y2 = boxes.T
        areas = (x2 - x1).clip(min=0) * (y2 - y1).clip(min=0)
        order = scores.argsort()[::-1]
        keep: list[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])
            inter = (xx2 - xx1).clip(min=0) * (yy2 - yy1).clip(min=0)
            iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
            order = rest[iou <= iou_thr]
        return keep
