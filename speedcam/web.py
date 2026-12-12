"""Web server: an MJPEG stream with the annotated picture + a REST API with statistics."""
from __future__ import annotations

import os
import time

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
)

from .camera import (
    CAMERA_RES_PRESETS,
    attach_camera_previews,
    mask_source,
    normalize_source,
    probe_cameras,
    resolution_from_preset,
    resolution_preset_id,
    source_label,
)
from .calibration_scale import (
    build_resolution_change_updates,
    calibration_ref_size,
    resolve_working_size,
)
from .config import Config, merge_updates, save_updates
from .database import Database
from .pipeline import STREAM_PRESETS, Pipeline

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def create_app(pipeline: Pipeline, db: Database, cfg: Config) -> Flask:
    app = Flask(
        __name__,
        template_folder=os.path.join(_ROOT, "templates"),
        static_folder=os.path.join(_ROOT, "static"),
    )

    @app.route("/")
    def index():
        # live_preview: a panel with the MJPEG picture (local, e.g. Jetson) instead of the
        # placeholder of the cloud variant, where the overlay is put together by the gate.
        return render_template(
            "dashboard.html",
            live_preview=bool(cfg.get("web.live_preview", False)),
            place=str(cfg.get("web.place", "") or "my road"),
        )

    @app.route("/calibrate")
    def calibrate():
        return render_template("calibrate.html")

    @app.route("/gallery")
    def gallery():
        return render_template("gallery.html")

    @app.route("/captures/<path:filename>")
    def capture_file(filename: str):
        cap_dir = getattr(pipeline, "capture_dir", None)
        if not cap_dir:
            return Response("captures disabled", status=404)
        if filename.lower().endswith(".mp4"):
            from .capture_media import resolve_browser_mp4

            filename = resolve_browser_mp4(cap_dir, filename)
        return send_from_directory(cap_dir, filename)

    @app.route("/api/captures", methods=["GET"])
    def api_captures():
        try:
            limit = max(1, min(200, int(request.args.get("limit", 60))))
        except (TypeError, ValueError):
            limit = 60
        try:
            offset = max(0, int(request.args.get("offset", 0)))
        except (TypeError, ValueError):
            offset = 0
        return jsonify(
            {
                "total": db.count_captures(),
                "limit": limit,
                "offset": offset,
                "captures": db.captures(limit, offset),
                "min_speed_kmh": float(cfg.get("capture.min_speed_kmh", 100) or 0),
                "enabled": bool(cfg.get("capture.enabled", False)),
            }
        )

    @app.route("/api/captures/<int:capture_id>", methods=["DELETE"])
    def api_capture_delete(capture_id: int):
        files = db.delete_capture(capture_id)
        if files is None:
            return jsonify({"ok": False, "error": "not found"}), 404
        cap_dir = getattr(pipeline, "capture_dir", None)
        if cap_dir:
            for name in (files.get("image"), files.get("video")):
                if not name:
                    continue
                try:
                    os.remove(os.path.join(cap_dir, name))
                except OSError:
                    pass
                if name.lower().endswith(".mp4"):
                    try:
                        os.remove(os.path.join(cap_dir, name + ".web.mp4"))
                    except OSError:
                        pass
        return jsonify({"ok": True})

    # ---------------------------------------------- top N: the fastest measurements
    def _rec_cfg() -> tuple[str, str, str]:
        rec_dir = str(cfg.get("recordings.dir", "data/recordings") or "data/recordings")
        tz_name = str(cfg.get("recordings.timezone", "Europe/Warsaw") or "")
        clip_dir = str(cfg.get("recordings.clip_dir", "data/clips/top") or "data/clips/top")
        return rec_dir, tz_name, clip_dir

    @app.route("/api/top")
    def api_top():
        from .recording_clips import find_recording, local_dt

        try:
            limit = max(1, min(200, int(request.args.get("limit", 50))))
        except (TypeError, ValueError):
            limit = 50
        period = request.args.get("period", "24h")
        span = {"24h": 86400, "7d": 7 * 86400}.get(period)
        since = time.time() - span if span else 0.0
        rec_dir, tz_name, _ = _rec_cfg()
        rows = db.top_vehicles(limit, since)
        for r in rows:
            dt = local_dt(r["ts"], tz_name)
            r["datetime"] = dt.strftime("%Y-%m-%d %H:%M:%S")
            r["clip"] = (f"/api/vehicles/{r['id']}/clip"
                         if find_recording(rec_dir, r["ts"], tz_name) else None)
            if r["capture"]:
                r["capture"]["datetime"] = r["datetime"]
        return jsonify({"period": period if span else "all", "limit": limit,
                        "timezone": tz_name, "top": rows})

    @app.route("/api/vehicles/<int:vehicle_id>/clip")
    def vehicle_clip(vehicle_id: int):
        """10 s from the continuous recording around a measurement (the event is at about second 6 of the clip)."""
        from .recording_clips import cut_clip, find_recording, prune

        v = db.vehicle(vehicle_id)
        if v is None:
            return Response("not found", status=404)
        rec_dir, tz_name, clip_dir = _rec_cfg()
        clip_dir = os.path.abspath(clip_dir)
        name = f"veh_{vehicle_id}.mp4"
        if not os.path.exists(os.path.join(clip_dir, name)):
            if time.time() - float(v["ts"]) < 20:
                return Response("recording not written yet, try in a moment", status=409)
            rec = find_recording(rec_dir, float(v["ts"]), tz_name)
            if rec is None:
                return Response("no recording for this time", status=404)
            if not cut_clip(rec[0], rec[1], os.path.join(clip_dir, name)):
                return Response("could not cut the clip", status=500)
            prune(clip_dir)
        return send_from_directory(clip_dir, name, mimetype="video/mp4", conditional=True)

    @app.route("/video_feed")
    def video_feed():
        if not cfg.get("web.live_preview", False):
            return Response("live preview disabled", status=404)
        preset = request.args.get("q", "auto")
        if preset not in STREAM_PRESETS:
            preset = "auto"

        def gen():
            boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
            last = None
            while True:
                jpeg = pipeline.get_jpeg(preset)
                # We send only a NEW frame, never the same one twice. This saves
                # bandwidth and decoding in the browser, which matters a lot at 4K.
                if jpeg is not None and jpeg is not last:
                    last = jpeg
                    yield boundary + jpeg + b"\r\n"
                time.sleep(0.012)

        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/stream", methods=["GET", "POST"])
    def stream_api():
        if request.method == "GET":
            return jsonify(
                {
                    "presets": [
                        {"id": k, "label": v["label"]}
                        for k, v in STREAM_PRESETS.items()
                    ],
                    "default": "auto",
                    "live_preview": bool(cfg.get("web.live_preview", False)),
                    "preview_enabled": pipeline.preview_enabled,
                }
            )
        data = request.get_json(force=True) or {}
        if "preview" in data and cfg.get("web.live_preview", False):
            pipeline.set_preview(bool(data["preview"]))
        if "quality" in data and data["quality"]:
            preset = str(data["quality"])
            if preset in STREAM_PRESETS:
                pipeline.set_stream_quality(preset)
                # We save the chosen preview quality, so it survives a page reload
                # and a restart (without this the dashboard went back to the config value).
                try:
                    save_updates(cfg.path, {"web": {"stream_quality": preset}})
                    cfg.raw.setdefault("web", {})["stream_quality"] = preset
                except Exception:  # noqa: BLE001
                    pass
        return jsonify(
            {
                "ok": True,
                "live_preview": bool(cfg.get("web.live_preview", False)),
                "preview_enabled": pipeline.preview_enabled,
                "quality": pipeline._stream_encode_key,
            }
        )

    @app.route("/snapshot")
    @app.route("/snapshot.jpg")
    def snapshot():
        jpeg = pipeline.get_raw_jpeg()
        if jpeg is None:
            return Response("no frame (camera not ready)", status=503)
        headers = {"Content-Disposition": "inline; filename=snapshot.jpg"}
        return Response(jpeg, mimetype="image/jpeg", headers=headers)

    @app.route("/api/gate", methods=["POST"])
    def gate_switch():
        """Switches the idle gate on the fly (without saving to config.yaml), for A/B
        measurements of power and counts. Body: {"shadow": true|false} and/or {"enabled": true|false}."""
        data = request.get_json(silent=True) or {}
        gate = pipeline._idle_gate
        if "shadow" in data:
            gate.shadow = bool(data["shadow"])
        if "enabled" in data:
            gate.enabled = bool(data["enabled"])
        return jsonify({"ok": True, "gate": gate.stats()})

    def _recent_local(limit: int = 15) -> list[dict]:
        """Latest passes with the time in the camera time zone (recordings.timezone), not
        in the container time zone (UTC), the same as the /api/top ranking."""
        from .recording_clips import local_dt

        tz_name = _rec_cfg()[1]
        rows = db.recent(limit)
        for r in rows:
            if r.get("ts") is not None:
                r["time"] = local_dt(r["ts"], tz_name).strftime("%H:%M:%S")
        return rows

    @app.route("/api/stats")
    def stats():
        labels = cfg.get("counting.direction_labels", {}) or {}
        raw_dir = db.counts_by_direction_today()
        by_direction = [
            {"key": key, "label": labels.get(key, key), "count": raw_dir.get(key, 0)}
            for key in ("down", "up")
        ]
        return jsonify(
            {
                "today": db.count_today(),
                "total": db.count_total(),
                "avg_speed_today": db.avg_speed_today(),
                "max_speed_today": db.max_speed_today(),
                "active_vehicles": pipeline.live["active_vehicles"],
                "fps": pipeline.live["fps"],
                "capture_fps": pipeline.live.get("capture_fps"),
                "process_fps": pipeline.live.get("process_fps"),
                "preview_fps": pipeline.live.get("preview_fps"),
                "preview_lag_ms": pipeline.live.get("preview_lag_ms"),
                "max_fps": int(cfg.get("detection.max_fps", 0) or 0),
                "dropped_capture": pipeline.live.get("dropped_capture", 0),
                "dropped_detect": pipeline.live.get("dropped_detect", 0),
                "clock_src": pipeline.live.get("clock_src"),
                "clock_lost_frames": pipeline.live.get("clock_lost_frames", 0),
                "clock_lag_ms": pipeline.live.get("clock_lag_ms"),
                "gate": pipeline.live.get("gate"),
                "calibrated": pipeline.live["calibrated"],
                "calibration": {
                    "points": len(cfg.get("speed.calibration.image_points") or []),
                    "lens": pipeline.speed.K is not None,
                    "fit_error_m": (
                        round(pipeline.speed.fit_error_m, 3)
                        if pipeline.speed.fit_error_m is not None
                        else None
                    ),
                },
                "live_preview": bool(cfg.get("web.live_preview", False)),
                "preview_enabled": pipeline.preview_enabled,
                "detection_device": pipeline.live.get("detection_device"),
                # pytorch | tensorrt (a TensorRT engine on the Jetson) and software | nvdec.
                "detection_backend": pipeline.detector.backend,
                "stream_fps": pipeline.live.get("stream_fps"),
                "decoder": pipeline.live.get("decoder"),
                "camera_resolution": (
                    f"{pipeline.live.get('camera_w')}×{pipeline.live.get('camera_h')}"
                    if pipeline.live.get("camera_w")
                    else None
                ),
                "capture_native": (
                    f"{pipeline.live.get('capture_w')}×{pipeline.live.get('capture_h')}"
                    if pipeline.live.get("capture_w")
                    else None
                ),
                "timing": {
                    "read": pipeline.live.get("t_read"),
                    "resize": pipeline.live.get("t_resize"),
                    "track": pipeline.live.get("t_track"),
                    "logic": pipeline.live.get("t_logic"),
                    "flicker": pipeline.live.get("t_flicker"),
                    "annot": pipeline.live.get("t_annot"),
                    "encode": pipeline.live.get("t_encode"),
                },
                "by_direction": by_direction,
                "by_class": db.counts_by_class_today(),
                "hourly": db.hourly_today(),
                "recent": _recent_local(15),
            }
        )

    @app.route("/api/history")
    def history():
        return jsonify(
            {
                "daily": db.daily_history(14),
                "top_speeds": db.top_speeds(10),
            }
        )

    @app.route("/api/cameras")
    def cameras():
        src = cfg.get("camera.source", 0)
        live = pipeline.live
        want_previews = request.args.get("previews") in ("1", "true", "yes")

        def scan():
            devices = probe_cameras(src, live_dims=live)
            if want_previews:
                attach_camera_previews(
                    devices,
                    src,
                    pipeline.get_preview_jpeg,
                )
            return devices

        devices = pipeline.with_capture_released(scan)
        return jsonify(
            {
                "current": mask_source(src),
                "current_label": source_label(src),
                "devices": devices,
            }
        )

    @app.route("/api/config", methods=["GET"])
    def get_config():
        return jsonify(
            {
                "frame_w": pipeline.live.get("frame_w"),
                "frame_h": pipeline.live.get("frame_h"),
                "world_crs": cfg.get("speed.calibration.world_crs", "meters"),
                "image_points": cfg.get("speed.calibration.image_points") or [],
                "world_points": cfg.get("speed.calibration.world_points") or [],
                "lens": cfg.get("speed.calibration.lens") or None,
                "world_has_elevation": bool(
                    (cfg.get("speed.calibration.world_points") or [])
                )
                and all(
                    len(p) >= 3
                    for p in (cfg.get("speed.calibration.world_points") or [])
                ),
                "line": cfg.get("counting.line") or [],
                "roi_polygon": cfg.get("roi.polygon") or [],
                "model": cfg.get("detection.model", "yolo26s.pt"),
                "imgsz": cfg.get("detection.imgsz", 1920),
                "max_fps": int(cfg.get("detection.max_fps", 0) or 0),
                "tiling_enabled": bool(cfg.get("detection.tiling.enabled", False)),
                "enhance_enabled": bool(cfg.get("detection.enhance.enabled", False)),
                "enhance_grayscale": bool(
                    cfg.get("detection.enhance.grayscale", False)
                ),
                "enhance_gamma": float(cfg.get("detection.enhance.gamma", 0.7) or 1.0),
                "enhance_clahe": float(cfg.get("detection.enhance.clahe_clip", 2.0) or 0.0),
                "camera_source": mask_source(cfg.get("camera.source", 0)),
                "preview_source": mask_source(str(cfg.get("camera.preview_source", "") or "")),
                "camera_width": int(cfg.get("camera.width", 0) or 0),
                "camera_height": int(cfg.get("camera.height", 0) or 0),
                "camera_resolution": resolution_preset_id(
                    cfg.get("camera.width", 0),
                    cfg.get("camera.height", 0),
                ),
                "camera_resolutions": [
                    {"id": k, "label": v["label"]}
                    for k, v in CAMERA_RES_PRESETS.items()
                ],
                "calibration_ref_width": int(
                    cfg.get("camera.calibration_ref_width", 0) or 0
                ),
                "calibration_ref_height": int(
                    cfg.get("camera.calibration_ref_height", 0) or 0
                ),
                "stream_quality": cfg.get("web.stream_quality", "auto"),
                "flicker_enabled": bool(cfg.get("web.flicker_filter.enabled", False)),
                "flicker_strength": float(
                    cfg.get("web.flicker_filter.strength", 0.7) or 0.0
                ),
                "flicker_dark_only": bool(
                    cfg.get("web.flicker_filter.dark_only", True)
                ),
                "show_counting_line": bool(
                    cfg.get("web.show_counting_line", True)
                ),
                "capture_enabled": bool(cfg.get("capture.enabled", False)),
                "capture_min_speed": float(
                    cfg.get("capture.min_speed_kmh", 100) or 0
                ),
                "capture_video_enabled": bool(
                    cfg.get("capture.video.enabled", False)
                ),
                "capture_video_pre": float(
                    cfg.get("capture.video.pre_seconds", 5) or 0
                ),
                "capture_video_post": float(
                    cfg.get("capture.video.post_seconds", 5) or 0
                ),
                # Only the YOLO26 family (NMS-free, edge-first, ProgLoss/STAL for
                # small objects). COCO mAP50-95 @640. Older models are left out on purpose.
                "models": [
                    {"id": "yolo26x.pt", "map": 57.5},
                    {"id": "yolo26l.pt", "map": 55.0},
                    {"id": "yolo26m.pt", "map": 53.1},
                    {"id": "yolo26s.pt", "map": 48.6},
                    {"id": "yolo26n.pt", "map": 40.9},
                ],
            }
        )

    @app.route("/api/config", methods=["POST"])
    def set_config():
        data = request.get_json(force=True) or {}
        response_meta: dict = {}
        speed_cal: dict = {}
        if "image_points" in data:
            speed_cal["image_points"] = [[float(x), float(y)] for x, y in data["image_points"]]
        if "world_points" in data:
            parsed_world = []
            for row in data["world_points"]:
                vals = [float(v) for v in row]
                # We keep the optional 3rd coordinate (height above sea level, in metres).
                parsed_world.append(vals[:3] if len(vals) >= 3 else vals[:2])
            speed_cal["world_points"] = parsed_world
        if "world_crs" in data:
            speed_cal["world_crs"] = str(data["world_crs"])

        updates: dict = {}
        if speed_cal:
            updates["speed"] = {"calibration": speed_cal}
        if "line" in data:
            updates["counting"] = {
                "line": [[float(x), float(y)] for x, y in data["line"]]
            }
        if "roi_polygon" in data:
            updates["roi"] = {
                "polygon": [[float(x), float(y)] for x, y in data["roi_polygon"]]
            }

        detection: dict = {}
        if "model" in data and data["model"]:
            model_name = str(data["model"])
            # We allow only the YOLO26 family (NMS-free, edge-first).
            if not os.path.basename(model_name).lower().startswith("yolo26"):
                return (
                    jsonify({"ok": False, "error": "only YOLO26 models are allowed"}),
                    400,
                )
            detection["model"] = model_name
        if "imgsz" in data and data["imgsz"]:
            iv = int(data["imgsz"])
            iv = max(320, min(2560, iv - iv % 32))  # YOLO likes multiples of 32
            detection["imgsz"] = iv
            # The resolution also applies to tiling mode (inference per tile).
            detection["tiling"] = {"imgsz": iv}
        if "tiling_enabled" in data:
            detection.setdefault("tiling", {})["enabled"] = bool(data["tiling_enabled"])
        if "max_fps" in data and data["max_fps"] is not None:
            detection["max_fps"] = max(0, int(data["max_fps"]))
        enhance: dict = {}
        if "enhance_enabled" in data:
            enhance["enabled"] = bool(data["enhance_enabled"])
        if "enhance_grayscale" in data:
            enhance["grayscale"] = bool(data["enhance_grayscale"])
        if "enhance_gamma" in data and data["enhance_gamma"] is not None:
            enhance["gamma"] = max(0.1, min(1.5, float(data["enhance_gamma"])))
        if "enhance_clahe" in data and data["enhance_clahe"] is not None:
            enhance["clahe_clip"] = max(0.0, min(8.0, float(data["enhance_clahe"])))
        if enhance:
            detection["enhance"] = enhance
        if detection:
            updates["detection"] = detection

        if "camera_resolution" in data and data["camera_resolution"]:
            preset = str(data["camera_resolution"])
            if preset in CAMERA_RES_PRESETS:
                old_size = calibration_ref_size(cfg, pipeline.live)
                if not old_size:
                    old_size = resolve_working_size(
                        cfg.get("camera.width", 0),
                        cfg.get("camera.height", 0),
                        pipeline.live,
                    )
                new_w, new_h = resolution_from_preset(preset)
                if old_size:
                    old_w, old_h = old_size
                    res_updates, stream_meta = build_resolution_change_updates(
                        cfg, old_w, old_h, new_w, new_h, preset
                    )
                    merge_updates(updates, res_updates)
                    updates.setdefault("web", {})["stream_auto_label"] = stream_meta[
                        "auto_label"
                    ]
                    updates.setdefault("web", {})["stream_quality"] = stream_meta[
                        "stream_quality"
                    ]
                    if old_w != new_w or old_h != new_h:
                        response_meta["scaled_calibration"] = True
                        response_meta["scale_from"] = [old_w, old_h]
                        response_meta["scale_to"] = [new_w, new_h]
                    response_meta["stream_quality"] = stream_meta["stream_quality"]

        camera_update: dict = {}
        if "camera_source" in data and data["camera_source"] is not None:
            raw = str(data["camera_source"]).strip()
            # The page only ever sees the masked address: sending it back means "no change".
            if raw and raw != str(mask_source(cfg.get("camera.source", 0))):
                camera_update["source"] = int(raw) if raw.isdigit() else raw
        elif "camera_width" in data or "camera_height" in data:
            camera_update["width"] = int(data.get("camera_width", 0) or 0)
            camera_update["height"] = int(data.get("camera_height", 0) or 0)
        if camera_update:
            updates.setdefault("camera", {}).update(camera_update)

        if "preview_source" in data:
            raw = str(data.get("preview_source") or "").strip()
            if raw != mask_source(str(cfg.get("camera.preview_source", "") or "")):
                updates.setdefault("camera", {})["preview_source"] = raw

        flicker_update: dict = {}
        if "flicker_enabled" in data:
            flicker_update["enabled"] = bool(data["flicker_enabled"])
        if "flicker_strength" in data and data["flicker_strength"] is not None:
            flicker_update["strength"] = max(0.0, min(0.95, float(data["flicker_strength"])))
        if "flicker_dark_only" in data:
            flicker_update["dark_only"] = bool(data["flicker_dark_only"])
        if flicker_update:
            updates.setdefault("web", {})["flicker_filter"] = flicker_update
        if "show_counting_line" in data:
            updates.setdefault("web", {})["show_counting_line"] = bool(
                data["show_counting_line"]
            )

        capture_update: dict = {}
        if "capture_enabled" in data:
            capture_update["enabled"] = bool(data["capture_enabled"])
        if "capture_min_speed" in data and data["capture_min_speed"] is not None:
            capture_update["min_speed_kmh"] = max(
                1.0, min(400.0, float(data["capture_min_speed"]))
            )
        video_update: dict = {}
        if "capture_video_enabled" in data:
            video_update["enabled"] = bool(data["capture_video_enabled"])
        if "capture_video_pre" in data and data["capture_video_pre"] is not None:
            video_update["pre_seconds"] = max(0.0, min(30.0, float(data["capture_video_pre"])))
        if "capture_video_post" in data and data["capture_video_post"] is not None:
            video_update["post_seconds"] = max(0.0, min(30.0, float(data["capture_video_post"])))
        if video_update:
            capture_update["video"] = video_update
        if capture_update:
            updates.setdefault("capture", {}).update(capture_update)

        if speed_cal or "line" in data or "roi_polygon" in data:
            fw = int(pipeline.live.get("frame_w") or 0)
            fh = int(pipeline.live.get("frame_h") or 0)
            if fw > 0 and fh > 0:
                updates.setdefault("camera", {})
                updates["camera"]["calibration_ref_width"] = fw
                updates["camera"]["calibration_ref_height"] = fh

        if not updates:
            return jsonify({"ok": False, "error": "no data to save"}), 400

        try:
            save_updates(cfg.path, updates)
            new_cfg = Config.load(cfg.path)
            cfg.raw = new_cfg.raw
            pipeline.reload_config(new_cfg)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False, "error": str(exc)}), 500

        return jsonify(
            {
                "ok": True,
                "calibrated": pipeline.live["calibrated"],
                **response_meta,
            }
        )

    @app.route("/api/calibration/lens", methods=["POST"])
    def fit_lens():
        """Fits the lens model to the saved points and (optionally) saves it.

        {"save": true}  - fit and save speed.calibration.lens
        {"save": false} - only preview the result
        {"clear": true} - remove the lens model (go back to the homography alone)
        """
        from .lens import fit_lens_model

        data = request.get_json(silent=True) or {}
        if data.get("clear"):
            save_updates(cfg.path, {"speed": {"calibration": {"lens": None}}})
            new_cfg = Config.load(cfg.path)
            cfg.raw = new_cfg.raw
            pipeline.reload_config(new_cfg)
            return jsonify({"ok": True, "cleared": True})
        size = calibration_ref_size(cfg, pipeline.live)
        if not size:
            return jsonify({"ok": False, "error": "unknown calibration image size"}), 400
        try:
            result = fit_lens_model(
                cfg.get("speed.calibration.image_points") or [],
                cfg.get("speed.calibration.world_points") or [],
                size,
                cfg.get("speed.calibration.world_crs", "meters"),
            )
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        if data.get("save", True):
            save_updates(cfg.path, {"speed": {"calibration": {"lens": result["lens"]}}})
            new_cfg = Config.load(cfg.path)
            cfg.raw = new_cfg.raw
            pipeline.reload_config(new_cfg)
            result["saved"] = True
        return jsonify({"ok": True, **result})

    return app
