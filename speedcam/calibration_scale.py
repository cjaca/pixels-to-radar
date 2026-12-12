"""Scales the calibration points when the camera resolution changes."""
from __future__ import annotations

from typing import Any


def _scale_points(points: list, sx: float, sy: float) -> list[list[float]]:
    return [[round(float(x) * sx, 1), round(float(y) * sy, 1)] for x, y in points]


def resolve_working_size(
    width: int,
    height: int,
    live: dict[str, Any] | None = None,
) -> tuple[int, int] | None:
    """Working resolution: from the config, or from the current pipeline frame."""
    w, h = int(width or 0), int(height or 0)
    if w > 0 and h > 0:
        return w, h
    live = live or {}
    lw = int(live.get("camera_w") or live.get("frame_w") or 0)
    lh = int(live.get("camera_h") or live.get("frame_h") or 0)
    if lw > 0 and lh > 0:
        return lw, lh
    return None


def calibration_ref_size(cfg, live: dict | None = None) -> tuple[int, int] | None:
    w = int(cfg.get("camera.calibration_ref_width", 0) or 0)
    h = int(cfg.get("camera.calibration_ref_height", 0) or 0)
    if w > 0 and h > 0:
        return w, h
    return resolve_working_size(
        cfg.get("camera.width", 0),
        cfg.get("camera.height", 0),
        live,
    )


def stream_settings_for_preset(preset_id: str) -> dict:
    """Web preview settings that match the camera resolution."""
    mapping = {
        "auto": {"stream_width": 0, "stream_quality": "auto", "auto_label": "Auto"},
        "2160": {
            "stream_width": 3840,
            "stream_quality": "2160",
            "auto_label": "Auto (4K)",
        },
        "1080": {
            "stream_width": 1920,
            "stream_quality": "1080",
            "auto_label": "Auto (1080p)",
        },
        "720": {
            "stream_width": 1280,
            "stream_quality": "720",
            "auto_label": "Auto (720p)",
        },
    }
    return mapping.get(preset_id, mapping["auto"])


def build_resolution_change_updates(
    cfg,
    old_w: int,
    old_h: int,
    new_w: int,
    new_h: int,
    preset_id: str,
) -> tuple[dict, dict]:
    """Returns (YAML fragment, stream metadata) after a resolution change."""
    updates: dict = {"camera": {}}

    if new_w > 0 and new_h > 0:
        updates["camera"]["width"] = new_w
        updates["camera"]["height"] = new_h
        updates["camera"]["calibration_ref_width"] = new_w
        updates["camera"]["calibration_ref_height"] = new_h
    else:
        updates["camera"]["width"] = 0
        updates["camera"]["height"] = 0
        updates["camera"]["calibration_ref_width"] = 0
        updates["camera"]["calibration_ref_height"] = 0

    if (
        old_w > 0
        and old_h > 0
        and new_w > 0
        and new_h > 0
        and (old_w != new_w or old_h != new_h)
    ):
        sx = new_w / old_w
        sy = new_h / old_h

        image_points = cfg.get("speed.calibration.image_points") or []
        if image_points:
            updates.setdefault("speed", {}).setdefault("calibration", {})[
                "image_points"
            ] = _scale_points(image_points, sx, sy)

        lens = cfg.get("speed.calibration.lens") or {}
        if lens and "f" in lens:
            # Focal length and image centre scale with the resolution. k1/k2 have no
            # unit (they work on normalised coordinates), so they stay the same.
            scaled = dict(lens)
            scaled["f"] = round(float(lens["f"]) * sx, 2)
            scaled["cx"] = round(float(lens["cx"]) * sx, 2)
            scaled["cy"] = round(float(lens["cy"]) * sy, 2)
            updates.setdefault("speed", {}).setdefault("calibration", {})["lens"] = scaled

        roi = cfg.get("roi.polygon") or []
        if roi:
            updates["roi"] = {"polygon": _scale_points(roi, sx, sy)}

        line = cfg.get("counting.line") or []
        if line:
            updates["counting"] = {"line": _scale_points(line, sx, sy)}

    stream = stream_settings_for_preset(preset_id)
    updates["web"] = {"stream_width": stream["stream_width"]}

    return updates, stream
