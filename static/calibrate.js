const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const img = new Image();

const state = {
  frameW: 1280,
  frameH: 720,
  mode: "roi",
  worldCrs: "meters",
  useElevation: false,
  roi: [],
  line: [],
  calib: [], // [[x,y],...] image points
  world: [], // [[a,b],...] aligned with calib
};

function renderLens(result) {
  const box = document.getElementById("lens-status");
  if (!box) return;
  const l = state.lens;
  let html = l
    ? `Lens model <b>on</b>: f = ${l.f} px, k1 = ${l.k1}, k2 = ${l.k2}`
    : "Lens model <b>off</b> — plain homography (fine for narrow lenses).";
  if (result) {
    const s = (x) => (x && x.mean != null ? `${x.mean.toFixed(2)} m (max ${x.max.toFixed(2)})` : "–");
    html +=
      `<br>Cross-validated error: lens <b>${s(result.loo_lens)}</b>, ` +
      `homography ${s(result.loo_homography)}` +
      `<br>Camera ${result.camera_height_m} m above the road, ` +
      `${result.distance_m[0]}–${result.distance_m[1]} m from the points, ` +
      `horizontal FOV ${result.hfov_deg}°`;
  }
  box.innerHTML = html;
}

async function lensRequest(body) {
  const box = document.getElementById("lens-status");
  box.textContent = "Fitting…";
  try {
    const r = await fetch("/api/calibration/lens", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const res = await r.json();
    if (!res.ok) {
      box.textContent = "Error: " + (res.error || "unknown");
      return;
    }
    state.lens = res.cleared ? null : res.lens;
    state.pointErr = res.point_errors_m || [];
    rebuildCalibTable();
    renderLens(res.cleared ? null : res);
  } catch (e) {
    box.textContent = "Connection error.";
  }
}

document.getElementById("lens-fit")?.addEventListener("click", () => lensRequest({ save: true }));
document.getElementById("lens-clear")?.addEventListener("click", () => lensRequest({ clear: true }));

const COLORS = { roi: "#4fd06a", line: "#ffb01f", calib: "#ff8c2b" };

function loadSnapshot() {
  img.onload = () => {
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    state.frameW = img.naturalWidth;
    state.frameH = img.naturalHeight;
    draw();
  };
  img.src = "/snapshot?t=" + Date.now();
}

async function loadConfig() {
  try {
    const r = await fetch("/api/config");
    const c = await r.json();
    if (c.roi_polygon) state.roi = c.roi_polygon.map((p) => [p[0], p[1]]);
    if (c.line) state.line = c.line.map((p) => [p[0], p[1]]);
    if (c.image_points) state.calib = c.image_points.map((p) => [p[0], p[1]]);
    if (c.world_points) state.world = c.world_points.map((p) => p.slice(0, 3));
    if (c.world_crs) state.worldCrs = c.world_crs;
    state.lens = c.lens || null;
    renderLens();
    state.useElevation = !!c.world_has_elevation;
    const ue = document.getElementById("use-elevation");
    if (ue) ue.checked = state.useElevation;
    document.getElementById("crs").value = state.worldCrs;
    populateDetection(c);
    populateCameraResolution(c);
    populateStream(c);
    updateTabBadges(c);
    // Lazy: we do not scan the cameras on page load (a scan releases the physical
    // camera on macOS, see /api/cameras -> with_capture_released). We show only
    // the current source from the config; the full scan + previews come only after "Refresh list".
    renderCameraSelect([], c.camera_source ?? 0);
    const previewUrlEl = document.getElementById("preview-url");
    if (previewUrlEl) previewUrlEl.value = c.preview_source || "";
    const capEnabled = document.getElementById("capture-enabled");
    if (capEnabled) capEnabled.checked = !!c.capture_enabled;
    const capSpeed = document.getElementById("capture-min-speed");
    if (capSpeed && c.capture_min_speed) capSpeed.value = Math.round(c.capture_min_speed);
    const capVid = document.getElementById("capture-video-enabled");
    if (capVid) capVid.checked = !!c.capture_video_enabled;
    const capPre = document.getElementById("capture-video-pre");
    if (capPre && c.capture_video_pre != null) capPre.value = Math.round(c.capture_video_pre);
    const capPost = document.getElementById("capture-video-post");
    if (capPost && c.capture_video_post != null) capPost.value = Math.round(c.capture_video_post);
    showPreviewScanHint();
    rebuildCalibTable();
    updateCounters();
  } catch (e) {}
}

function showPreviewScanHint() {
  const box = document.getElementById("camera-previews");
  if (box && !box.innerHTML.trim()) {
    box.innerHTML =
      '<div class="camera-preview-empty">Click "Refresh list" to scan cameras and load previews.</div>';
  }
}

function populateDetection(c) {
  const sel = document.getElementById("model");
  // Models may arrive as {id, map} objects (sorted by quality) or as plain
  // strings (older API) — we support both variants.
  let models = (c.models && c.models.length ? c.models : [c.model]).map((m) =>
    typeof m === "string" ? { id: m, map: null } : m
  );
  if (c.model && !models.some((m) => m.id === c.model)) {
    models.unshift({ id: c.model, map: null });
  }
  // Best detection on top; models without a known mAP go last.
  models.sort((a, b) => (b.map ?? -1) - (a.map ?? -1));
  sel.innerHTML = models
    .map((m) => {
      const label = m.map != null ? `${m.id} · mAP ${m.map}` : m.id;
      return `<option value="${m.id}">${label}</option>`;
    })
    .join("");
  if (c.model) sel.value = c.model;

  const IMGSZ_OPTS = [640, 768, 960, 1280, 1536, 1920, 2560];
  const cur = Number(c.imgsz) || 1536;
  const isz = document.getElementById("imgsz");
  if (!isz || isz.tagName !== "SELECT") return;
  if (!IMGSZ_OPTS.includes(cur)) {
    const opt = document.createElement("option");
    opt.value = String(cur);
    opt.textContent = `${cur} px`;
    isz.appendChild(opt);
  }
  isz.value = String(cur);

  const maxFps = document.getElementById("max-fps");
  if (maxFps && maxFps.tagName === "SELECT") {
    const mf = String(Number(c.max_fps) || 0);
    if (!Array.from(maxFps.options).some((o) => o.value === mf)) {
      const opt = document.createElement("option");
      opt.value = mf;
      opt.textContent = mf === "0" ? "Unlimited (every frame)" : `${mf} FPS`;
      maxFps.appendChild(opt);
    }
    maxFps.value = mf;
  }

  document.getElementById("tiling").checked = !!c.tiling_enabled;

  const enh = document.getElementById("enhance");
  if (enh) enh.checked = !!c.enhance_enabled;
  const enhGray = document.getElementById("enhance-grayscale");
  if (enhGray) enhGray.checked = !!c.enhance_grayscale;
  const enhStrength = document.getElementById("enhance-strength");
  if (enhStrength) {
    const g = Number(c.enhance_gamma);
    // Map the saved gamma to the nearest strength preset.
    let best = "medium";
    let bestd = Infinity;
    for (const [id, p] of Object.entries(ENHANCE_PRESETS)) {
      const d = Math.abs(p.gamma - (isNaN(g) ? 0.7 : g));
      if (d < bestd) {
        bestd = d;
        best = id;
      }
    }
    enhStrength.value = best;
  }
}

const ENHANCE_PRESETS = {
  low: { gamma: 0.85, clahe: 1.5 },
  medium: { gamma: 0.7, clahe: 2.0 },
  high: { gamma: 0.55, clahe: 3.0 },
};

function populateStream(c) {
  const line = document.getElementById("show-line");
  if (line) line.checked = c.show_counting_line !== false;
  const en = document.getElementById("flicker-enabled");
  if (en) en.checked = !!c.flicker_enabled;
  const st = document.getElementById("flicker-strength");
  if (st) {
    const v = isNaN(Number(c.flicker_strength)) ? 0.7 : Number(c.flicker_strength);
    let best = st.value;
    let bestd = Infinity;
    Array.from(st.options).forEach((o) => {
      const d = Math.abs(Number(o.value) - v);
      if (d < bestd) {
        bestd = d;
        best = o.value;
      }
    });
    st.value = best;
  }
  const dk = document.getElementById("flicker-dark-only");
  if (dk) dk.checked = c.flicker_dark_only !== false;
}

const RES_HINTS = {
  auto: "Auto tries 4K — best image quality, but slower detection and preview.",
  "2160":
    "4K: lots of camera data. Recommended: yolo26s/m + imgsz 960, 1080p stream in the dashboard.",
  "1080":
    "1080p: recommended for ~25–30 FPS — model yolo26s.pt, imgsz 960, tiling off.",
  "720": "720p: fastest, but shorter detection range for distant vehicles.",
};

function updateTabBadges(c) {
  const camBadge = document.getElementById("badge-camera");
  const detBadge = document.getElementById("badge-detection");
  if (camBadge) {
    const res = c.camera_resolution;
    const labels = { auto: "Auto", "2160": "4K", "1080": "1080p", "720": "720p" };
    camBadge.textContent = labels[res] || (c.camera_width ? `${c.camera_width}p` : "");
  }
  if (detBadge) {
    const parts = [];
    if (c.model) parts.push(c.model.replace(".pt", ""));
    if (c.imgsz) parts.push(c.imgsz);
    detBadge.textContent = parts.join(" · ");
  }
  const streamBadge = document.getElementById("badge-stream");
  if (streamBadge) {
    streamBadge.textContent = c.flicker_enabled ? "Deflicker" : "";
  }
}

function populateCameraResolution(c) {
  const sel = document.getElementById("camera-res");
  if (!sel) return;
  const preset = c.camera_resolution || "auto";
  if (preset === "custom" && c.camera_width && c.camera_height) {
    const val = "custom";
    if (!sel.querySelector('option[value="custom"]')) {
      const opt = document.createElement("option");
      opt.value = val;
      opt.textContent = `${c.camera_width}×${c.camera_height}`;
      sel.appendChild(opt);
    }
    sel.value = val;
  } else {
    sel.value = CAMERA_RES_PRESETS.has(preset) ? preset : "auto";
  }
  updateCameraResHint();
}

const CAMERA_RES_PRESETS = new Set(["auto", "2160", "1080", "720"]);

function updateCameraResHint() {
  const hint = document.getElementById("camera-res-hint");
  const sel = document.getElementById("camera-res");
  if (!hint || !sel) return;
  hint.textContent = RES_HINTS[sel.value] || "";
}

document.getElementById("camera-res")?.addEventListener("change", updateCameraResHint);

function toNative(evt) {
  const rect = canvas.getBoundingClientRect();
  const sx = canvas.width / rect.width;
  const sy = canvas.height / rect.height;
  return [
    Math.round((evt.clientX - rect.left) * sx),
    Math.round((evt.clientY - rect.top) * sy),
  ];
}

canvas.addEventListener("click", (evt) => {
  const [x, y] = toNative(evt);
  if (state.mode === "roi") {
    state.roi.push([x, y]);
  } else if (state.mode === "line") {
    if (state.line.length >= 2) state.line = [];
    state.line.push([x, y]);
  } else if (state.mode === "calib") {
    if (state.calib.length >= 80) return;
    state.pointErr = [];
    state.calib.push([x, y]);
    state.world.push(state.useElevation ? ["", "", ""] : ["", ""]);
    rebuildCalibTable();
  }
  updateCounters();
  draw();
});

function drawPolyline(pts, color, closed) {
  if (pts.length === 0) return;
  ctx.strokeStyle = color;
  ctx.fillStyle = color + "33";
  ctx.lineWidth = Math.max(2, canvas.width / 500);
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  if (closed && pts.length >= 3) {
    ctx.closePath();
    ctx.fill();
  }
  ctx.stroke();
  pts.forEach((p, i) => marker(p, color, i + 1));
}

function marker(p, color, label) {
  const r = Math.max(4, canvas.width / 220);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(p[0], p[1], r, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#000";
  ctx.font = `${Math.max(12, canvas.width / 90)}px sans-serif`;
  ctx.fillText(label, p[0] + r + 2, p[1] - r);
}

function draw() {
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  drawPolyline(state.roi, COLORS.roi, true);
  drawPolyline(state.line, COLORS.line, false);
  state.calib.forEach((p, i) => marker(p, COLORS.calib, i + 1));
}

function updateCounters() {
  document.getElementById("roi-count").textContent = state.roi.length;
  document.getElementById("line-count").textContent = state.line.length;
  const labels = state.worldCrs === "wgs84"
    ? ["lat [°]", "lon [°]"]
    : ["X [m]", "Y [m]"];
  document.getElementById("c1").textContent = labels[0];
  document.getElementById("c2").textContent = labels[1];
  const c3 = document.getElementById("c3");
  if (c3) {
    c3.textContent = "Elev [m]";
    c3.classList.toggle("hidden", !state.useElevation);
  }
}

function rebuildCalibTable() {
  const tbody = document.querySelector("#calib-table tbody");
  tbody.innerHTML = "";
  state.calib.forEach((p, i) => {
    const tr = document.createElement("tr");
    const w = state.world[i] || ["", "", ""];
    let cells =
      `<td>${i + 1}</td>` +
      `<td><input data-i="${i}" data-j="0" value="${w[0] ?? ""}"></td>` +
      `<td><input data-i="${i}" data-j="1" value="${w[1] ?? ""}"></td>`;
    if (state.useElevation) {
      cells += `<td><input data-i="${i}" data-j="2" value="${w[2] ?? ""}"></td>`;
    }
    // Point error from the cross-validation of the lens model: a big one means the point
    // was clicked wrongly or read wrongly from the map.
    const e = (state.pointErr || [])[i];
    cells += `<td class="pt-err ${e == null ? "" : e > 1 ? "bad" : e > 0.5 ? "warn" : "ok"}">${
      e == null ? "" : e.toFixed(2) + " m"}</td>`;
    tr.innerHTML = cells;
    tbody.appendChild(tr);
  });
  tbody.querySelectorAll("input").forEach((inp) => {
    inp.addEventListener("input", (e) => {
      const i = +e.target.dataset.i;
      const j = +e.target.dataset.j;
      if (!state.world[i]) state.world[i] = ["", ""];
      state.world[i][j] = e.target.value;
    });
  });
}

document.getElementById("use-elevation")?.addEventListener("change", (e) => {
  state.useElevation = e.target.checked;
  rebuildCalibTable();
  updateCounters();
});

function switchPage(pageId) {
  document.querySelectorAll(".page-tab").forEach((btn) => {
    const on = btn.dataset.page === pageId;
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.querySelectorAll(".page-view").forEach((view) => {
    view.classList.toggle("hidden", view.id !== `page-${pageId}`);
  });
  if (pageId === "calibration") {
    document.querySelector(".mode-btn.active")?.click();
  }
}

document.querySelectorAll(".page-tab").forEach((btn) => {
  btn.addEventListener("click", () => switchPage(btn.dataset.page));
});

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.mode = btn.dataset.mode;
    document.querySelectorAll(".mode-pane").forEach((p) => p.classList.add("hidden"));
    document.getElementById("pane-" + state.mode).classList.remove("hidden");
    const hints = {
      roi: "Mode: Area — click to add polygon vertices.",
      line: "Mode: Line — click 2 points across the lanes.",
      calib: "Mode: Speed — click 4+ points (8+ for the lens model) and enter their map coordinates.",
    };
    document.getElementById("hint").textContent = hints[state.mode];
  });
});

document.getElementById("crs").addEventListener("change", (e) => {
  state.worldCrs = e.target.value;
  updateCounters();
});

document.getElementById("undo").addEventListener("click", () => {
  if (state.mode === "roi") state.roi.pop();
  else if (state.mode === "line") state.line.pop();
  else if (state.mode === "calib") {
    state.calib.pop();
    state.world.pop();
    rebuildCalibTable();
  }
  updateCounters();
  draw();
});

document.getElementById("clear").addEventListener("click", () => {
  if (state.mode === "roi") state.roi = [];
  else if (state.mode === "line") state.line = [];
  else if (state.mode === "calib") {
    state.calib = [];
    state.world = [];
    rebuildCalibTable();
  }
  updateCounters();
  draw();
});

document.getElementById("reload").addEventListener("click", loadSnapshot);

function renderCameraSelect(devices, current) {
  const sel = document.getElementById("camera");
  if (!sel) return;
  const cur = String(current);
  const ids = new Set(devices.map((d) => String(d.id)));
  let html = devices
    .map((d) => `<option value="${d.id}">${d.label}</option>`)
    .join("");
  if (cur && !ids.has(cur)) {
    html =
      `<option value="${cur}">${typeof current === "string" && !/^\d+$/.test(cur) ? current : "Camera " + cur} (current)</option>` +
      html;
  }
  sel.innerHTML = html || '<option value="0">Camera 0</option>';
  sel.value = cur;
  const url = document.getElementById("camera-url");
  if (url && typeof current === "string" && !/^\d+$/.test(String(current))) {
    url.value = current;
  }
}

function renderCameraPreviews(devices, current) {
  const box = document.getElementById("camera-previews");
  if (!box) return;
  const cur = String(current);
  const usb = (devices ?? []).filter((d) => typeof d.id === "number");
  if (!usb.length) {
    box.innerHTML = "";
    return;
  }
  box.innerHTML = usb
    .map((d) => {
      const active = String(d.id) === cur;
      const thumb = d.preview
        ? `<img src="${d.preview}" alt="" loading="lazy" />`
        : `<div class="camera-preview-empty">No preview</div>`;
      return `<button type="button" class="camera-preview-card${active ? " active" : ""}" data-id="${d.id}">
        ${thumb}
        <span class="camera-preview-cap">${d.label}</span>
      </button>`;
    })
    .join("");
  box.querySelectorAll(".camera-preview-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sel = document.getElementById("camera");
      if (sel) sel.value = btn.dataset.id;
      box.querySelectorAll(".camera-preview-card").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
    });
  });
}

async function loadCameras(current, withPreviews = true) {
  const url = withPreviews ? "/api/cameras?previews=1" : "/api/cameras";
  try {
    const r = await fetch(url);
    const data = await r.json();
    const cur = data.current ?? current ?? 0;
    renderCameraSelect(data.devices ?? [], cur);
    renderCameraPreviews(data.devices ?? [], cur);
  } catch (e) {
    renderCameraSelect([{ id: 0, label: "Camera 0" }], current ?? 0);
    renderCameraPreviews([], current ?? 0);
  }
}

document.getElementById("refresh-cameras")?.addEventListener("click", async () => {
  const status = document.getElementById("cam-status");
  if (status) status.textContent = "Scanning and previewing…";
  const sel = document.getElementById("camera");
  await loadCameras(sel?.value ?? 0, true);
  if (status) {
    status.className = "save-status ok";
    status.textContent = "List and thumbnails refreshed.";
  }
});

document.getElementById("apply-camera")?.addEventListener("click", async () => {
  const status = document.getElementById("cam-status");
  const url = document.getElementById("camera-url")?.value.trim();
  const sel = document.getElementById("camera")?.value;
  const source = url || sel;
  if (!source) {
    if (status) {
      status.className = "save-status err";
      status.textContent = "Select a camera or enter a URL.";
    }
    return;
  }
  if (status) {
    status.className = "save-status";
    status.textContent = "Switching camera…";
  }
  try {
    const r = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        camera_source: source,
        camera_resolution: document.getElementById("camera-res")?.value || "auto",
        preview_source: document.getElementById("preview-url")?.value.trim() || "",
      }),
    });
    const res = await r.json();
    if (res.ok) {
      if (res.stream_quality) {
        localStorage.setItem("streamQuality", res.stream_quality);
      }
      if (status) {
        status.className = "save-status ok";
        let msg = "Camera and resolution applied.";
        if (res.scaled_calibration) {
          msg += " Calibration points rescaled.";
        }
        if (res.stream_quality) {
          msg += ` Stream: ${res.stream_quality}.`;
        }
        status.textContent = msg;
      }
      setTimeout(async () => {
        await loadConfig();
        loadSnapshot();
        loadCameras(source, true);
      }, 800);
    } else {
      if (status) {
        status.className = "save-status err";
        status.textContent = "Error: " + (res.error || "unknown");
      }
    }
  } catch (e) {
    if (status) {
      status.className = "save-status err";
      status.textContent = "Connection error.";
    }
  }
});

document
  .getElementById("apply-detection")
  .addEventListener("click", async () => {
    const status = document.getElementById("det-status");
    const enhPreset =
      ENHANCE_PRESETS[document.getElementById("enhance-strength").value] ||
      ENHANCE_PRESETS.medium;
    const payload = {
      model: document.getElementById("model").value,
      imgsz: parseInt(document.getElementById("imgsz").value, 10),
      max_fps: parseInt(document.getElementById("max-fps").value, 10) || 0,
      tiling_enabled: document.getElementById("tiling").checked,
      enhance_enabled: document.getElementById("enhance").checked,
      enhance_grayscale: document.getElementById("enhance-grayscale").checked,
      enhance_gamma: enhPreset.gamma,
      enhance_clahe: enhPreset.clahe,
    };
    status.className = "save-status";
    status.textContent = "Applying… (changing the model may take a moment)";
    try {
      const r = await fetch("/api/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const res = await r.json();
      if (res.ok) {
        status.className = "save-status ok";
        status.textContent = "Detection settings applied.";
      } else {
        status.className = "save-status err";
        status.textContent = "Error: " + (res.error || "unknown");
      }
    } catch (e) {
      status.className = "save-status err";
      status.textContent = "Connection error.";
    }
  });

document.getElementById("apply-stream")?.addEventListener("click", async () => {
  const status = document.getElementById("stream-status");
  const payload = {
    show_counting_line: document.getElementById("show-line").checked,
    flicker_enabled: document.getElementById("flicker-enabled").checked,
    flicker_strength: parseFloat(document.getElementById("flicker-strength").value),
    flicker_dark_only: document.getElementById("flicker-dark-only").checked,
  };
  status.className = "save-status";
  status.textContent = "Applying…";
  try {
    const r = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const res = await r.json();
    if (res.ok) {
      status.className = "save-status ok";
      status.textContent = "Stream settings applied.";
      const badge = document.getElementById("badge-stream");
      if (badge) badge.textContent = payload.flicker_enabled ? "Deflicker" : "";
    } else {
      status.className = "save-status err";
      status.textContent = "Error: " + (res.error || "unknown");
    }
  } catch (e) {
    status.className = "save-status err";
    status.textContent = "Connection error.";
  }
});

document.getElementById("apply-captures")?.addEventListener("click", async () => {
  const status = document.getElementById("captures-status");
  const speed = parseFloat(document.getElementById("capture-min-speed").value);
  const pre = parseFloat(document.getElementById("capture-video-pre").value);
  const post = parseFloat(document.getElementById("capture-video-post").value);
  const payload = {
    capture_enabled: document.getElementById("capture-enabled").checked,
    capture_min_speed: Number.isFinite(speed) ? speed : 100,
    capture_video_enabled: document.getElementById("capture-video-enabled").checked,
    capture_video_pre: Number.isFinite(pre) ? pre : 5,
    capture_video_post: Number.isFinite(post) ? post : 5,
  };
  status.className = "save-status";
  status.textContent = "Applying…";
  try {
    const r = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const res = await r.json();
    if (res.ok) {
      status.className = "save-status ok";
      status.textContent = "Capture settings applied.";
    } else {
      status.className = "save-status err";
      status.textContent = "Error: " + (res.error || "unknown");
    }
  } catch (e) {
    status.className = "save-status err";
    status.textContent = "Connection error.";
  }
});

document.getElementById("save").addEventListener("click", async () => {
  const status = document.getElementById("status");
  const payload = {};
  if (state.roi.length >= 3) payload.roi_polygon = state.roi;
  if (state.line.length === 2) payload.line = state.line;
  if (state.calib.length >= 4) {
    const filled = state.world.every((w) => {
      if (!w || w[0] === "" || w[0] == null || w[1] === "" || w[1] == null) return false;
      if (state.useElevation && (w[2] === "" || w[2] == null)) return false;
      return true;
    });
    if (!filled) {
      status.className = "save-status err";
      status.textContent = state.useElevation
        ? "Fill in X/Y and elevation for all speed points."
        : "Fill in all speed point coordinates.";
      return;
    }
    payload.image_points = state.calib;
    payload.world_points = state.world.map((w) =>
      state.useElevation
        ? [parseFloat(w[0]), parseFloat(w[1]), parseFloat(w[2])]
        : [parseFloat(w[0]), parseFloat(w[1])]
    );
    payload.world_crs = state.worldCrs;
  }
  if (Object.keys(payload).length === 0) {
    status.className = "save-status err";
    status.textContent = "Nothing to save (ROI≥3 pts, line=2 pts, speed≥4 pts).";
    return;
  }
  status.className = "save-status";
  status.textContent = "Saving…";
  try {
    const r = await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const res = await r.json();
    if (res.ok) {
      status.className = "save-status ok";
      status.textContent =
        "Saved and applied. " +
        (res.calibrated ? "Speed calibrated." : "");
    } else {
      status.className = "save-status err";
      status.textContent = "Error: " + (res.error || "unknown");
    }
  } catch (e) {
    status.className = "save-status err";
    status.textContent = "Connection error.";
  }
});

switchPage("calibration");
loadConfig();
loadSnapshot();
