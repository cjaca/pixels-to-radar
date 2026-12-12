const DIR_LABEL = { up: "inbound", down: "outbound" };
const CLASS_LABEL = {
  car: "Cars",
  bus: "Buses",
  truck: "Trucks",
  motorcycle: "Motorcycles",
  bicycle: "Bicycles",
};
const CLASS_ORDER = ["car", "bus", "truck", "motorcycle", "bicycle"];
const GRID = "rgba(122, 138, 162, 0.07)";
const TICK = "#54606f";
const CYAN = "#6f9ed6";
const GREEN = "#93b9e6";

let hourlyChart, dailyChart;

function initCharts() {
  const hourlyCtx = document.getElementById("hourlyChart");
  hourlyChart = new Chart(hourlyCtx, {
    type: "bar",
    data: {
      labels: Array.from({ length: 24 }, (_, h) => `${h}:00`),
      datasets: [{ label: "Vehicles", data: [], backgroundColor: "rgba(111, 158, 214, 0.45)", borderColor: CYAN, borderWidth: 1 }],
    },
    options: baseOptions(),
  });

  const dailyCtx = document.getElementById("dailyChart");
  dailyChart = new Chart(dailyCtx, {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "Vehicles / day",
          data: [],
          borderColor: GREEN,
          backgroundColor: "rgba(147, 185, 230, 0.08)",
          pointBackgroundColor: GREEN,
          pointRadius: 2,
          fill: true,
          tension: 0.15,
        },
      ],
    },
    options: baseOptions(),
  });
}

function baseOptions() {
  return {
    responsive: true,
    plugins: {
      legend: { display: false },
    },
    scales: {
      x: {
        ticks: { color: TICK, font: { family: "'JetBrains Mono', monospace", size: 9 } },
        grid: { color: GRID },
        border: { color: "rgba(148, 163, 184, 0.15)" },
      },
      y: {
        ticks: { color: TICK, font: { family: "'JetBrains Mono', monospace", size: 9 } },
        grid: { color: GRID },
        border: { color: "rgba(148, 163, 184, 0.15)" },
        beginAtZero: true,
      },
    },
  };
}

// number + a smaller unit, so "153.4 km/h" fits a narrow tile on one line
function kmh(v) {
  return v != null ? `${Number(v)}<span class="unit">km/h</span>` : "—";
}

async function refreshStats() {
  try {
    const r = await fetch("/api/stats");
    const s = await r.json();

    document.getElementById("today").textContent = s.today;
    document.getElementById("avg").innerHTML = kmh(s.avg_speed_today);
    document.getElementById("maxspeed").innerHTML = kmh(s.max_speed_today);
    document.getElementById("active").textContent = s.active_vehicles;
    const detectFps = s.process_fps ?? s.fps;
    const cap = s.max_fps;
    const fpsEl = document.getElementById("fps");
    if (cap > 0) {
      fpsEl.textContent = `${detectFps} / ${cap}`;
      fpsEl.title =
        detectFps < cap - 0.5
          ? "Detect FPS is below the cap — model inference is the bottleneck"
          : "Detect FPS (capped)";
    } else {
      fpsEl.textContent = detectFps;
      fpsEl.title = "Detect FPS (unlimited)";
    }

    const captureFpsEl = document.getElementById("capture-fps");
    if (captureFpsEl) {
      captureFpsEl.textContent =
        s.capture_fps != null ? s.capture_fps : "—";
      captureFpsEl.title =
        "How fast the server decodes frames from camera/FIFO (cap.read). " +
        "Can exceed camera FPS when draining a buffer — not the camera's native rate.";
    }
    const previewLagEl = document.getElementById("preview-lag");
    if (previewLagEl) {
      const lag = s.preview_lag_ms;
      previewLagEl.textContent =
        lag != null && lag > 0 ? `${Math.round(lag)} ms` : "—";
      previewLagEl.title =
        "Server-side delay: time from frame decode to JPEG ready for Live feed.";
    }

    for (const d of s.by_direction ?? []) {
      const val = document.getElementById(`dir-${d.key}`);
      const lab = document.getElementById(`dir-${d.key}-label`);
      if (val) val.textContent = d.count;
      if (lab) lab.textContent = d.label;
      DIR_LABEL[d.key] = d.label;
    }

    renderByType(s.by_class ?? {});

    const camRes = document.getElementById("camera-res");
    if (camRes && s.camera_resolution) {
      camRes.textContent = `CAM · ${s.camera_resolution}`;
    }

    const status = document.getElementById("status");
    status.classList.remove("live", "wait");
    if (s.capture_fps > 0) {
      status.textContent = s.calibrated ? "LIVE" : "LIVE · UNCAL.";
      status.classList.add("live");
    } else {
      status.textContent = s.calibrated ? "NO VIDEO" : "NO VIDEO · UNCAL.";
      status.classList.add("wait");
    }

    hourlyChart.data.datasets[0].data = s.hourly;
    hourlyChart.update("none");

    const tbody = document.querySelector("#recent tbody");
    tbody.innerHTML = "";
    for (const row of s.recent) {
      const tr = document.createElement("tr");
      const dir = row.direction === "up" ? "IN" : row.direction === "down" ? "OUT" : "—";
      const dirLabel = DIR_LABEL[row.direction] ?? dir;
      tr.innerHTML =
        `<td>${row.time}</td>` +
        `<td>${(row.vclass ?? "—").toUpperCase()}</td>` +
        `<td>${row.speed_kmh != null ? row.speed_kmh + " km/h" : "—"}</td>` +
        `<td><span class="dir-tag dir-${row.direction ?? ""}">${dirLabel}</span></td>`;
      tbody.appendChild(tr);
    }
  } catch (e) {
    const status = document.getElementById("status");
    status.textContent = "OFFLINE";
    status.classList.remove("live", "wait");
  }
}

function renderByType(byClass) {
  const ul = document.getElementById("bytype");
  if (!ul) return;
  const keys = [
    ...CLASS_ORDER.filter((k) => k in byClass),
    ...Object.keys(byClass).filter((k) => !CLASS_ORDER.includes(k)),
  ];
  if (keys.length === 0) {
    ul.innerHTML = '<li class="empty">—</li>';
    return;
  }
  ul.innerHTML = keys
    .map(
      (k) =>
        `<li><span>${CLASS_LABEL[k] ?? k}</span><b>${byClass[k]}</b></li>`
    )
    .join("");
}

async function refreshHistory() {
  try {
    const r = await fetch("/api/history");
    const h = await r.json();
    dailyChart.data.labels = h.daily.map((d) => d.day.slice(5));
    dailyChart.data.datasets[0].data = h.daily.map((d) => d.count);
    dailyChart.update("none");
  } catch (e) {}
}

// ── top speeds: a row opens the measurement's video ─────────────────────────
const TOP_KEY = "topPeriod";
const TOP_PERIODS = ["24h", "7d", "all"];
let topPeriod = TOP_PERIODS.includes(localStorage.getItem(TOP_KEY))
  ? localStorage.getItem(TOP_KEY)
  : "all";
let topRows = [];
let topSignature = "";

// "2026-12-05 05:17:26" -> "05.12 05:17:26" (time zone of the camera, from /api/top)
function topWhen(dt) {
  const m = /^(\d{4})-(\d\d)-(\d\d) (\d\d:\d\d:\d\d)$/.exec(dt ?? "");
  return m ? `<span class="top-date">${m[3]}.${m[2]}</span> ${m[4]}` : dt ?? "—";
}

function renderTopSpeeds(rows) {
  const tbody = document.querySelector("#top-speeds tbody");
  if (!tbody) return;
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="5" class="td-empty">No measurements in this period</td></tr>';
    return;
  }
  tbody.innerHTML = rows
    .map((row, i) => {
      const type = CLASS_LABEL[row.vclass] ?? (row.vclass ?? "—").toUpperCase();
      const hasVideo = Boolean((row.capture && row.capture.video) || row.clip);
      const playable = topHasMedia(row);
      const speed = row.speed_kmh != null ? `${row.speed_kmh.toFixed(1)} km/h` : "—";
      const what = hasVideo ? "Play the video" : "Show the photo";
      const attrs = playable
        ? ` class="top-row playable" data-i="${i}" tabindex="0" role="button" ` +
          `aria-label="${what}: ${speed}, ${row.datetime}"`
        : ' class="top-row" title="No video or photo saved for this measurement"';
      const media = !playable ? "" : hasVideo ? "▶" : "▣";
      return (
        `<tr${attrs}>` +
        `<td>${i + 1}</td>` +
        `<td>${speed}</td>` +
        `<td>${topWhen(row.datetime)}</td>` +
        `<td>${type}</td>` +
        `<td class="top-media" aria-hidden="true">${media}</td>` +
        `</tr>`
      );
    })
    .join("");
}

async function refreshTop() {
  const period = topPeriod;
  try {
    const r = await fetch(`/api/top?limit=10&period=${period}`);
    const data = await r.json();
    if (period !== topPeriod) return; // the user switched while we were loading
    const rows = data.top ?? [];
    const signature = period + JSON.stringify(rows.map((v) => [v.id, v.clip, v.capture && v.capture.id]));
    if (signature === topSignature) return;
    topSignature = signature;
    topRows = rows;
    renderTopSpeeds(rows);
  } catch (e) {}
}

function initTop() {
  const tbody = document.querySelector("#top-speeds tbody");
  if (!tbody) return;
  const open = (target) => {
    const tr = target.closest("tr[data-i]");
    if (tr) openTop(topRows[Number(tr.dataset.i)]);
  };
  tbody.addEventListener("click", (e) => open(e.target));
  tbody.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" && e.key !== " ") return;
    e.preventDefault();
    open(e.target);
  });
  const buttons = document.querySelectorAll("#top-period [data-period]");
  const mark = () =>
    buttons.forEach((b) => {
      const on = b.dataset.period === topPeriod;
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
  buttons.forEach((b) =>
    b.addEventListener("click", () => {
      topPeriod = b.dataset.period;
      localStorage.setItem(TOP_KEY, topPeriod);
      mark();
      refreshTop();
    })
  );
  mark();
}

const QUALITY_KEY = "streamQuality";
const PREVIEW_KEY = "streamPreview";
let streamPresets = [];
let currentQuality = localStorage.getItem(QUALITY_KEY) || "auto";
let previewEnabled = localStorage.getItem(PREVIEW_KEY) !== "off";
let livePreviewAvailable = false;

function applyStreamQuality(id) {
  if (!previewEnabled) return;
  const stream = document.getElementById("stream");
  if (!stream) return;
  currentQuality = id;
  localStorage.setItem(QUALITY_KEY, id);
  stream.src = `/video_feed?q=${encodeURIComponent(id)}&t=${Date.now()}`;
  const preset = streamPresets.find((p) => p.id === id);
  const label = document.getElementById("quality-label");
  if (label) label.textContent = preset?.label ?? id;
  document.querySelectorAll(".quality-option").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.id === id);
  });
  fetch("/api/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ quality: id }),
  }).catch(() => {});
}

async function setPreview(enabled) {
  previewEnabled = enabled;
  localStorage.setItem(PREVIEW_KEY, enabled ? "on" : "off");

  const stream = document.getElementById("stream");
  const off = document.getElementById("stream-off");
  const quality = document.querySelector(".quality-control");
  const toggle = document.getElementById("preview-toggle");

  if (enabled) {
    off?.classList.add("hidden");
    stream?.classList.remove("hidden");
    quality?.classList.remove("hidden");
    applyStreamQuality(currentQuality);
    if (toggle) {
      toggle.textContent = "Preview: ON";
      toggle.classList.remove("off");
    }
  } else {
    if (stream) {
      stream.src = "";
      stream.classList.add("hidden");
    }
    off?.classList.remove("hidden");
    quality?.classList.add("hidden");
    closeQualityMenu();
    if (toggle) {
      toggle.textContent = "Preview: OFF";
      toggle.classList.add("off");
    }
  }

  try {
    await fetch("/api/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preview: enabled }),
    });
  } catch (e) {}
}

function closeQualityMenu() {
  const menu = document.getElementById("quality-menu");
  const btn = document.getElementById("quality-btn");
  if (menu) menu.classList.add("hidden");
  if (btn) btn.setAttribute("aria-expanded", "false");
}

function openQualityMenu() {
  const menu = document.getElementById("quality-menu");
  const btn = document.getElementById("quality-btn");
  if (menu) menu.classList.remove("hidden");
  if (btn) btn.setAttribute("aria-expanded", "true");
}

function renderQualityMenu() {
  const menu = document.getElementById("quality-menu");
  if (!menu) return;
  menu.innerHTML = streamPresets
    .map(
      (p) =>
        `<button type="button" class="quality-option${p.id === currentQuality ? " active" : ""}" ` +
        `data-id="${p.id}" role="menuitem">${p.label}</button>`
    )
    .join("");
  menu.querySelectorAll(".quality-option").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      applyStreamQuality(btn.dataset.id);
      closeQualityMenu();
    });
  });
}

async function initQuality() {
  const stream = document.getElementById("stream");
  if (!stream) {
    livePreviewAvailable = false;
    return;
  }
  try {
    const [streamRes, cfgRes] = await Promise.all([
      fetch("/api/stream"),
      fetch("/api/config"),
    ]);
    const data = await streamRes.json();
    livePreviewAvailable = Boolean(data.live_preview);
    if (!livePreviewAvailable) {
      previewEnabled = false;
      return;
    }
    const cfg = await cfgRes.json().catch(() => ({}));
    streamPresets = data.presets ?? [];
    if (cfg.stream_quality) {
      currentQuality = cfg.stream_quality;
      localStorage.setItem(QUALITY_KEY, cfg.stream_quality);
    } else if (!streamPresets.some((p) => p.id === currentQuality)) {
      currentQuality = data.default || "auto";
    }
    renderQualityMenu();
    await setPreview(previewEnabled);

    const pToggle = document.getElementById("preview-toggle");
    if (pToggle) {
      pToggle.addEventListener("click", () => setPreview(!previewEnabled));
    }

    const qBtn = document.getElementById("quality-btn");
    if (qBtn) {
      qBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const menu = document.getElementById("quality-menu");
        if (menu?.classList.contains("hidden")) openQualityMenu();
        else closeQualityMenu();
      });
    }
    document.addEventListener("click", closeQualityMenu);
  } catch (e) {
    if (previewEnabled && livePreviewAvailable) applyStreamQuality("auto");
  }
}

initCharts();
initQuality();
refreshStats();
refreshHistory();
initTop();
refreshTop();
setInterval(refreshStats, 500);
setInterval(refreshHistory, 30000);
setInterval(refreshTop, 30000);
