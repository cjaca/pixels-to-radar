"""Loading and checking the configuration from a YAML file."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import yaml


def _pick_device(pref: str) -> str:
    if pref and pref != "auto":
        return pref
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


@dataclass
class Config:
    raw: dict[str, Any] = field(default_factory=dict)
    path: str = "config.yaml"

    @classmethod
    def load(cls, path: str = "config.yaml") -> "Config":
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        cfg = cls(raw=data, path=path)
        # Settings only for this machine (the camera address with its token): a file
        # next to config.yaml, outside the repository. The app still saves changes
        # to config.yaml.
        local = local_path(path)
        if os.path.isfile(local):
            with open(local, "r", encoding="utf-8") as fh:
                _deep_merge(cfg.raw, yaml.safe_load(fh) or {})
        # Overrides from environment variables (handy for containers).
        _apply_env_overrides(cfg.raw)
        # resolve the device 'auto' once, at start
        cfg.raw.setdefault("detection", {})
        cfg.raw["detection"]["device"] = _pick_device(
            cfg.raw["detection"].get("device", "auto")
        )
        os.makedirs(
            os.path.dirname(cfg.get("storage.database", "data/speedcam.db")) or ".",
            exist_ok=True,
        )
        return cfg

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for key in dotted.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node


def local_path(path: str) -> str:
    """config.yaml -> config.local.yaml (the same folder)."""
    root, ext = os.path.splitext(path)
    return f"{root}.local{ext or '.yaml'}"


def _env(*names: str) -> str | None:
    for n in names:
        v = os.environ.get(n)
        if v is not None and v != "":
            return v
    return None


def _apply_env_overrides(raw: dict) -> None:
    """Lets environment variables override key settings, without editing
    config.yaml. Handy when the same image is deployed in the cloud.

    Supported:
      SPEEDCAM_CAMERA_SOURCE   -> camera.source        (e.g. rtsp://...)
      SPEEDCAM_PREVIEW_SOURCE  -> camera.preview_source
      SPEEDCAM_DEVICE          -> detection.device     (cpu | cuda | mps | auto)
      SPEEDCAM_WEB_HOST        -> web.host         (0.0.0.0 = the whole network)
      SPEEDCAM_WEB_PORT        -> web.port
      SPEEDCAM_DB              -> storage.database
      SPEEDCAM_CAPTURE_DIR     -> capture.dir
      SPEEDCAM_WEB_LIVE_PREVIEW -> web.live_preview (1/0, true/false)
    """
    src = _env("SPEEDCAM_CAMERA_SOURCE")
    if src is not None:
        raw.setdefault("camera", {})["source"] = src
    prev = _env("SPEEDCAM_PREVIEW_SOURCE")
    if prev is not None:
        raw.setdefault("camera", {})["preview_source"] = prev
    dev = _env("SPEEDCAM_DEVICE")
    if dev is not None:
        raw.setdefault("detection", {})["device"] = dev
    host = _env("SPEEDCAM_WEB_HOST")
    if host is not None:
        raw.setdefault("web", {})["host"] = host
    port = _env("SPEEDCAM_WEB_PORT")
    if port is not None:
        try:
            raw.setdefault("web", {})["port"] = int(port)
        except ValueError:
            pass
    db = _env("SPEEDCAM_DB")
    if db is not None:
        raw.setdefault("storage", {})["database"] = db
    cap_dir = _env("SPEEDCAM_CAPTURE_DIR")
    if cap_dir is not None:
        raw.setdefault("capture", {})["dir"] = cap_dir
    live = _env("SPEEDCAM_WEB_LIVE_PREVIEW")
    if live is not None:
        raw.setdefault("web", {})["live_preview"] = live.strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )


def _deep_merge(base: dict, updates: dict) -> None:
    for key, val in updates.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val


def merge_updates(base: dict, updates: dict) -> None:
    """Merges the dict `updates` into `base` (changes base in place)."""
    _deep_merge(base, updates)


_LOCAL_HEADER = (
    "# Settings only for this machine, outside the repository (.gitignore).\n"
    "# Applied on top of config.yaml when the app starts.\n"
)


def _save_local(path: str, updates: dict[str, Any]) -> None:
    local = local_path(path)
    data: dict[str, Any] = {}
    if os.path.isfile(local):
        with open(local, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    _deep_merge(data, updates)
    with open(local, "w", encoding="utf-8") as fh:
        fh.write(_LOCAL_HEADER)
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)
    try:
        os.chmod(local, 0o600)
    except OSError:
        pass


def save_updates(path: str, updates: dict[str, Any]) -> None:
    """Merges `updates` into a YAML file and keeps the comments where it can.

    The camera address (``camera.source``, contains a token) goes to config.local.yaml,
    never to config.yaml, because the second one is in the repository."""
    updates = dict(updates)
    cam = updates.get("camera")
    private = [k for k in ("source", "preview_source") if isinstance(cam, dict) and k in cam]
    if private:
        cam = dict(cam)
        _save_local(path, {"camera": {k: cam.pop(k) for k in private}})
        if cam:
            updates["camera"] = cam
        else:
            updates.pop("camera")
    if not updates:
        return
    try:
        from ruamel.yaml import YAML

        ry = YAML()
        ry.preserve_quotes = True
        ry.indent(mapping=2, sequence=4, offset=2)
        with open(path, "r", encoding="utf-8") as fh:
            data = ry.load(fh)
        _deep_merge(data, updates)
        with open(path, "w", encoding="utf-8") as fh:
            ry.dump(data, fh)
    except Exception:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        _deep_merge(data, updates)
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)
