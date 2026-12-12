"use strict";

// Shared viewer for a measurement's photo / clip. Used by the gallery and by the
// dashboard's "Top speeds" table. Needs the markup from templates/_lightbox.html.

function dirLabel(d) {
  if (d === "up") return "inbound";
  if (d === "down") return "outbound";
  return d || "—";
}

function speedText(v) {
  return v != null ? `${v.toFixed(0)} km/h` : "—";
}

const lightbox = document.getElementById("lightbox");
const lightboxImg = document.getElementById("lightbox-img");
const lightboxVideo = document.getElementById("lightbox-video");
const lightboxCaption = document.getElementById("lightbox-caption");
const lightboxSwitch = document.getElementById("lightbox-switch");
let lightboxReturnFocus = null;

function showVideo(src, poster, note) {
  lightboxImg.classList.add("hidden");
  lightboxImg.src = "";
  lightboxVideo.classList.remove("hidden");
  lightboxVideo.onerror = () => {
    lightboxCaption.textContent = `${lightboxCaption.dataset.base} · video failed to load`;
  };
  lightboxVideo.oncanplay = () => {
    lightboxCaption.textContent = `${lightboxCaption.dataset.base}${note ? " · " + note : ""}`;
  };
  if (poster) lightboxVideo.poster = poster;
  else lightboxVideo.removeAttribute("poster");
  lightboxVideo.src = src;
  lightboxVideo.load();
  lightboxVideo.play().catch(() => {});
}

function showImage(src) {
  lightboxVideo.classList.add("hidden");
  lightboxVideo.pause();
  lightboxVideo.removeAttribute("src");
  lightboxImg.classList.remove("hidden");
  lightboxImg.src = src;
}

function setCaption(text) {
  lightboxCaption.dataset.base = text;
  lightboxCaption.textContent = text;
}

function revealLightbox() {
  lightboxReturnFocus = document.activeElement;
  lightbox.classList.remove("hidden");
  document.body.classList.add("lightbox-open");
  document.getElementById("lightbox-close").focus({ preventScroll: true });
}

// A gallery capture: {image, video, datetime, speed_kmh, vclass, direction}.
function openLightbox(c) {
  lightboxSwitch.classList.add("hidden");
  setCaption(`${c.datetime} · ${speedText(c.speed_kmh)} · ${c.vclass || "vehicle"} · ${dirLabel(c.direction)}`);
  if (c.video) showVideo(`/captures/${c.video}`, `/captures/${c.image}`, "");
  else showImage(`/captures/${c.image}`);
  revealLightbox();
}

// A row of /api/top: {datetime, speed_kmh, vclass, direction, capture, clip}.
// Prefers the app's own clip with boxes; falls back to a cut from the camera recording.
function topHasMedia(v) {
  return Boolean(v && (v.capture || v.clip));
}

function openTop(v) {
  if (!topHasMedia(v)) return;
  const cap = v.capture;
  const base = `${v.datetime} · ${speedText(v.speed_kmh)} · ${v.vclass || "vehicle"} · ${dirLabel(v.direction)}`;
  const play = (which) => {
    lightboxSwitch.querySelectorAll("[data-src]").forEach((b) =>
      b.classList.toggle("active", b.dataset.src === which)
    );
    if (which === "boxes" && cap) {
      setCaption(base);
      if (cap.video) showVideo(`/captures/${cap.video}`, `/captures/${cap.image}`, "red box = the measured track");
      else showImage(`/captures/${cap.image}`);
    } else if (v.clip) {
      setCaption(base);
      lightboxCaption.textContent = `${base} · cutting the clip from the camera recording…`;
      showVideo(v.clip, cap ? `/captures/${cap.image}` : "", "camera recording, the car crosses the line at ~6 s");
    }
  };
  const both = cap && v.clip;
  lightboxSwitch.classList.toggle("hidden", !both);
  lightboxSwitch.querySelectorAll("[data-src]").forEach((b) => {
    b.onclick = (e) => {
      e.stopPropagation();
      play(b.dataset.src);
    };
  });
  play(cap ? "boxes" : "raw");
  revealLightbox();
}

function closeLightbox() {
  if (lightbox.classList.contains("hidden")) return;
  lightbox.classList.add("hidden");
  document.body.classList.remove("lightbox-open");
  lightboxImg.src = "";
  lightboxVideo.pause();
  lightboxVideo.removeAttribute("src");
  lightboxVideo.load();
  if (lightboxReturnFocus && document.contains(lightboxReturnFocus)) {
    lightboxReturnFocus.focus({ preventScroll: true });
  }
  lightboxReturnFocus = null;
}

document.getElementById("lightbox-close").addEventListener("click", closeLightbox);
lightbox.addEventListener("click", (e) => {
  if (e.target === lightbox) closeLightbox();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeLightbox();
});
