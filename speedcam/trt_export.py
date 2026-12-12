"""Builds a TensorRT engine (FP16 or INT8) for a YOLO model, for one exact input shape.

The detector starts this module by itself, in the background, when a CUDA device with
TensorRT (Jetson) has no engine for the current shape of the ROI crop. You can also
build an engine by hand (best with the app stopped, because then TensorRT picks
its kernels without disturbance):

    python3 -m speedcam.trt_export weights/yolo26l.pt 608 1536 [out.engine] [fp16|int8]

The engine has an NMS-free head (YOLO26 one-to-one, ``nms=False``): the output is
the finished 300 detections, with no NMS in Python (at conf 0.05 NMS cost about
13 ms per frame).

INT8 here is mixed precision: backbone and neck in INT8, the whole Detect head in
FP16, sigmoids in FP32. Pure INT8 squeezes the detection confidences (recall@0.10
fell from 0.94 to 0.77, mostly far-away cars). FP16 only in the final convolutions,
or only in the class branch, is not enough (0.76 and worse box positions). Note:
on Orin the gain from such an engine is only about 5% compared with FP16, because
the head on the P3 map (stride 8) is a big part of the work. FP16 stays the default.
MinMax calibration uses frames from this camera: the folder ``data/trt_calib/images``
(ROI crops in full resolution, about 400 frames from different times of day;
``.jpg``/``.png``), prepared the same way as in the app (including the conversion to
grayscale).

The engine is tied to the TensorRT version and the GPU it was built on.
"""
from __future__ import annotations

import ast
import glob
import json
import os
import re
import shutil
import sys
import tempfile

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIB_DIR = os.path.join(_ROOT, "data", "trt_calib")


def _calib_files(limit: int = 400) -> list[str]:
    images = os.path.join(CALIB_DIR, "images")
    files = sorted(glob.glob(os.path.join(images, "*.jpg")) + glob.glob(os.path.join(images, "*.png")))
    if not files:
        raise FileNotFoundError(f"INT8: no calibration frames in {images}")
    if len(files) > limit:  # evenly across the whole set
        step = len(files) / limit
        files = [files[int(i * step)] for i in range(limit)]
    return files


def _onnx_metadata(onnx_path: str) -> dict:
    """Ultralytics metadata from the ONNX file, in the format of the engine (.engine) header."""
    import onnx

    meta = {}
    for p in onnx.load(onnx_path, load_external_data=False).metadata_props:
        try:
            meta[p.key] = ast.literal_eval(p.value)
        except (ValueError, SyntaxError):
            meta[p.key] = p.value
    meta.setdefault("args", {})["quantize"] = 8
    return meta


def _build_int8(onnx_path: str, h: int, w: int, out_path: str) -> None:
    import cv2
    import numpy as np
    import tensorrt as trt
    import torch

    files = _calib_files()

    def prep(path):  # like LetterBox in Ultralytics predict: scale, centre, pad 114, RGB, /255
        img = cv2.imread(path)
        ih, iw = img.shape[:2]
        r = min(w / iw, h / ih)
        nw, nh = round(iw * r), round(ih * r)
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = (h - nh) // 2, (w - nw) // 2
        img = cv2.copyMakeBorder(img, top, h - nh - top, left, w - nw - left,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.ascontiguousarray(x[None])

    class Calibrator(trt.IInt8MinMaxCalibrator):
        def __init__(self):
            trt.IInt8MinMaxCalibrator.__init__(self)
            self.i = 0
            self.buf = torch.empty((1, 3, h, w), dtype=torch.float32, device="cuda")

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.i >= len(files):
                return None
            self.buf.copy_(torch.from_numpy(prep(files[self.i])))
            self.i += 1
            return [int(self.buf.data_ptr())]

        def read_calibration_cache(self):
            return None

        def write_calibration_cache(self, cache):
            pass

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    config.int8_calibrator = Calibrator()

    idx = [int(m.group(1)) for i in range(network.num_layers)
           if (m := re.search(r"/model\.(\d+)/", network.get_layer(i).name))]
    head = max(idx)
    float_types = (trt.LayerType.CONVOLUTION, trt.LayerType.MATRIX_MULTIPLY, trt.LayerType.ACTIVATION,
                   trt.LayerType.ELEMENTWISE, trt.LayerType.POOLING, trt.LayerType.CONCATENATION)
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        m = re.search(r"/model\.(\d+)/", layer.name)
        if m and int(m.group(1)) < head:
            continue
        if layer.type == trt.LayerType.ACTIVATION and "sigmoid" in layer.name.lower():
            dt = trt.float32
        elif layer.type in float_types:
            dt = trt.float16
        else:
            continue
        layer.precision = dt
        for j in range(layer.num_outputs):
            if layer.get_output(j).dtype in (trt.float32, trt.float16):
                layer.set_output_type(j, dt)

    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT: building the INT8 engine failed")
    meta = json.dumps(_onnx_metadata(onnx_path))
    with open(out_path, "wb") as f:  # metadata header as in the Ultralytics export
        f.write(len(meta).to_bytes(4, "little", signed=True))
        f.write(meta.encode())
        f.write(engine)


def export(pt_path: str, h: int, w: int, out_path: str, precision: str = "fp16") -> str:
    from ultralytics import YOLO

    out_path = os.path.abspath(out_path)
    # The export writes .onnx/.engine next to the weights file. We work on a copy in a
    # temporary folder, so we do not litter weights/ and do not clash with another export.
    tmpdir = tempfile.mkdtemp(prefix=".trt-", dir=os.path.dirname(out_path))
    try:
        tmp_pt = os.path.join(tmpdir, os.path.basename(pt_path))
        shutil.copy2(pt_path, tmp_pt)
        model = YOLO(tmp_pt)
        common = dict(imgsz=(h, w), device=0, simplify=True, batch=1, nms=False)
        if precision == "int8":
            onnx_path = model.export(format="onnx", **common)
            tmp_out = os.path.join(tmpdir, "int8.engine")
            _build_int8(onnx_path, h, w, tmp_out)
            os.replace(tmp_out, out_path)
        else:
            os.replace(model.export(format="engine", quantize=16, **common), out_path)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return out_path


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    pt_path, h, w = argv[0], int(argv[1]), int(argv[2])
    precision = argv[4] if len(argv) > 4 else "fp16"
    out = argv[3] if len(argv) > 3 else (
        f"{os.path.splitext(pt_path)[0]}-{h}x{w}-{precision}-e2e.engine"
    )
    print("TensorRT engine:", export(pt_path, h, w, out, precision))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
