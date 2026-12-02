/**
 * Unified 3-Page Audio Routing & Web-Client Presence Coordinator:
 * - Live & Sentinel real-time audio plays natively via PipeWire on backend (zero stutter),
 *   strictly gated by active Web client presence & active page (closing the tab silences
 *   immediately via sendBeacon + SSE disconnect without interrupting any backend logic).
 * - All browser <audio> elements (Sentinel previews, Replay WAV & offline redemod previews)
 *   are muted in-place whenever their owning page is not active, and share the same top-level
 *   0~200% global volume & mute setting.
 */

import { ICON_VOL_OFF, ICON_VOL_ON } from "./format.js";
import { $, api, state } from "./state.js";

const WEB_CLIENT_ID = `c_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;

let audioCtx = null;
const mediaElementGains = new WeakMap();

export function getWebClientId() {
  return WEB_CLIENT_ID;
}

function ensureMediaAudioContext() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    try { audioCtx = new AC(); } catch (_) { return null; }
  }
  if (audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

function hookMediaElementGain(el) {
  if (!(el instanceof HTMLAudioElement) || mediaElementGains.has(el)) return;
  const ctx = ensureMediaAudioContext();
  if (!ctx) return;
  try {
    const src = ctx.createMediaElementSource(el);
    const gain = ctx.createGain();
    src.connect(gain);
    gain.connect(ctx.destination);
    el.volume = 1.0;
    mediaElementGains.set(el, gain);
  } catch (_) {}
}

function updateMuteButtonUI() {
  const btn = $("btnMute");
  if (!btn) return;
  btn.classList.toggle("danger", !!state.muted);
  if (state.muted || state.volume <= 0) {
    btn.innerHTML = ICON_VOL_OFF;
    btn.title = "当前已静音 — 点击取消静音 (快捷键: 空格)";
  } else {
    btn.innerHTML = ICON_VOL_ON;
    btn.title = "全局静音开关 (快捷键: 空格)";
  }
}

export function syncAudioRouting() {
  const vol = Math.max(0, Math.min(2.0, Number(state.volume) || 0));
  document.querySelectorAll(".page audio").forEach((el) => {
    const pageEl = el.closest(".page");
    const ownerPage = pageEl ? pageEl.id.replace("page-", "") : "";
    const localMuted = el.dataset.localMuted === "1";
    const audible = (ownerPage === state.activePage) && !state.muted && !localMuted && vol > 0;
    el.muted = !audible;
    const g = mediaElementGains.get(el);
    if (g && audioCtx) {
      g.gain.setTargetAtTime(audible ? vol : 0.0, audioCtx.currentTime, 0.012);
    } else {
      el.volume = Math.min(1.0, vol);
    }
  });
  updateMuteButtonUI();
}

export function reportActivePage(pageName) {
  api("/api/ui/page", { client_id: WEB_CLIENT_ID, page: pageName }).catch(() => {});
}

export function initAudioEvents() {
  document.addEventListener("play", (ev) => {
    if (ev.target instanceof HTMLAudioElement) {
      hookMediaElementGain(ev.target);
      syncAudioRouting();
    }
  }, true);

  const notifyDisconnect = () => {
    const payload = JSON.stringify({ client_id: WEB_CLIENT_ID });
    if (navigator.sendBeacon) {
      navigator.sendBeacon("/api/ui/disconnect", payload);
    }
  };
  window.addEventListener("pagehide", notifyDisconnect);
  window.addEventListener("beforeunload", notifyDisconnect);
}
