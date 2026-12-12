"use strict";

const PAGE = 60;
const state = { offset: 0, total: 0, loading: false, mode: "latest" };

const grid = document.getElementById("gallery-grid");
const emptyEl = document.getElementById("gallery-empty");
const moreBtn = document.getElementById("gallery-more");
const metaEl = document.getElementById("gallery-meta");
const thresholdEl = document.getElementById("gallery-threshold");
const titleEl = document.getElementById("gallery-title");
const modeBtns = document.querySelectorAll(".gallery-modes [data-mode]");

// dirLabel, speedText and the lightbox (openLightbox / openTop) come from lightbox.js.

// ------------------------------------------------------------- latest captures
function card(c) {
  const el = document.createElement("figure");
  el.className = "gallery-card";
  el.dataset.id = c.id;
  const vclass = c.vclass ? c.vclass : "vehicle";
  const playBadge = c.video
    ? '<span class="gallery-play" title="Video clip available">▶</span>'
    : "";
  el.innerHTML = `
    <div class="gallery-thumb">
      <img loading="lazy" src="/captures/${c.image}" alt="${c.datetime}" />
      <span class="gallery-speed">${speedText(c.speed_kmh)}</span>
      ${playBadge}
      <button class="gallery-del" title="Delete capture" aria-label="Delete">✕</button>
    </div>
    <figcaption>
      <span class="gallery-time">${c.datetime}</span>
      <span class="gallery-sub">${vclass} · ${dirLabel(c.direction)}</span>
    </figcaption>`;
  el.querySelector(".gallery-thumb img").addEventListener("click", () =>
    openLightbox(c)
  );
  const play = el.querySelector(".gallery-play");
  if (play) {
    play.addEventListener("click", (e) => {
      e.stopPropagation();
      openLightbox(c);
    });
  }
  el.querySelector(".gallery-del").addEventListener("click", (e) => {
    e.stopPropagation();
    deleteCapture(c.id, el);
  });
  return el;
}

// ---------------------------------------------------------------- top 50 cards
function topCard(v, rank) {
  const el = document.createElement("figure");
  el.className = "gallery-card";
  const cap = v.capture;
  const thumb = cap
    ? `<img loading="lazy" src="/captures/${cap.image}" alt="${v.datetime}" />`
    : `<div class="gallery-nothumb">${v.clip ? "camera recording<br><small>no boxes saved</small>" : "no video"}</div>`;
  const canPlay = (cap && cap.video) || v.clip;
  el.innerHTML = `
    <div class="gallery-thumb">
      ${thumb}
      <span class="gallery-rank">#${rank}</span>
      <span class="gallery-speed">${speedText(v.speed_kmh)}</span>
      ${canPlay ? '<span class="gallery-play" title="Play">▶</span>' : ""}
    </div>
    <figcaption>
      <span class="gallery-time">${v.datetime}</span>
      <span class="gallery-sub">${v.vclass || "vehicle"} · ${dirLabel(v.direction)}${
        cap && cap.video ? " · boxes" : ""
      }</span>
    </figcaption>`;
  const open = () => openTop(v);
  el.querySelector(".gallery-thumb").addEventListener("click", open);
  return el;
}

// ----------------------------------------------------------------------- load
async function loadLatest(reset) {
  if (reset) {
    state.offset = 0;
    grid.innerHTML = "";
  }
  const r = await fetch(`/api/captures?limit=${PAGE}&offset=${state.offset}`);
  const data = await r.json();
  state.total = data.total;
  titleEl.textContent = "Speeding captures";
  if (thresholdEl) {
    thresholdEl.textContent = data.enabled
      ? `≥ ${Math.round(data.min_speed_kmh)} km/h`
      : "capture disabled";
  }
  (data.captures || []).forEach((c) => grid.appendChild(card(c)));
  state.offset += (data.captures || []).length;
  metaEl.textContent = `${state.total} capture${state.total === 1 ? "" : "s"}`;
  emptyEl.classList.toggle("hidden", state.total > 0);
  moreBtn.classList.toggle("hidden", state.offset >= state.total);
}

async function loadTop(period) {
  grid.innerHTML = "";
  moreBtn.classList.add("hidden");
  const r = await fetch(`/api/top?limit=50&period=${period}`);
  const data = await r.json();
  const rows = data.top || [];
  const label = { "24h": "last 24 h", "7d": "last 7 days", all: "all time" }[period];
  titleEl.textContent = `Fastest 50 · ${label}`;
  const boxed = rows.filter((v) => v.capture && v.capture.video).length;
  thresholdEl.textContent = `${boxed} with boxes · time ${data.timezone || "local"}`;
  rows.forEach((v, i) => grid.appendChild(topCard(v, i + 1)));
  metaEl.textContent = `${rows.length} measurements`;
  emptyEl.classList.toggle("hidden", rows.length > 0);
}

async function load(reset) {
  if (state.loading) return;
  state.loading = true;
  try {
    if (state.mode === "latest") await loadLatest(reset);
    else await loadTop(state.mode.slice(4));
  } catch (e) {
    metaEl.textContent = "connection error";
  } finally {
    state.loading = false;
  }
}

function setMode(mode) {
  state.mode = mode;
  modeBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  if (location.hash.slice(1) !== mode) history.replaceState(null, "", `#${mode}`);
  load(true);
}

async function deleteCapture(id, el) {
  if (!confirm("Delete this capture?")) return;
  try {
    const r = await fetch(`/api/captures/${id}`, { method: "DELETE" });
    const res = await r.json();
    if (res.ok) {
      el.remove();
      state.total = Math.max(0, state.total - 1);
      state.offset = Math.max(0, state.offset - 1);
      metaEl.textContent = `${state.total} capture${state.total === 1 ? "" : "s"}`;
      emptyEl.classList.toggle("hidden", state.total > 0);
    }
  } catch (e) {}
}

modeBtns.forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
moreBtn.addEventListener("click", () => load(false));
const initial = location.hash.slice(1);
setMode([...modeBtns].some((b) => b.dataset.mode === initial) ? initial : "latest");
