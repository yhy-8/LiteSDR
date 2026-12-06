/**
 * Application Entrypoint & Coordinator:
 * - Wires cross-module hooks, 3-page navigation, SSE /api/stream dispatcher,
 *   global keyboard shortcuts, window resize, and boot sequence.
 */

import { getWebClientId, initAudioEvents, reportActivePage, syncAudioRouting } from "./audio.js";
import {
  applyLiveState, applyLiveStreamHeader, applyLiveUiSettings, initLive,
  isLiveDragging, setMode, togglePause, tuneFreq, updateLiveSignalHealth,
  updateOperatingModeUI, updateRecordingStripUI, updateSMeter,
} from "./live.js";
import {
  autoRangeSpec, pushLiveWaterfallRow, resizeCanvases, setZoom, syncViewCenter,
} from "./live_canvas.js";
import { hasActiveReplay, initReplay, loadSessionsList, renderReplayWaterfall } from "./replay.js";
import {
  applySentinelStreamStatus, drawSentinelMiniSpectrum, initSentinel, loadSentinelEvents,
  renderSentinelState, resizeSentMini, syncSentinelLiveBadges,
} from "./sentinel.js";
import { decodeSpecU8 } from "./spectrum.js";
import { $, api, appHooks, applyUiSettings, isSentinelActive, state, toast } from "./state.js";
import { applyTopbarState, initTopbar, syncTopbarStreamState } from "./topbar.js";

let sentinelPollTimer = null;

function switchPage(pageName) {
  state.activePage = pageName;
  document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.page === pageName));
  document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.id === `page-${pageName}`));
  syncAudioRouting();
  reportActivePage(pageName);
  clearInterval(sentinelPollTimer); sentinelPollTimer = null;
  if (pageName === "live") {
    requestAnimationFrame(() => resizeCanvases());
  } else if (pageName === "sentinel") {
    loadSentinelEvents();
    requestAnimationFrame(() => resizeSentMini());
    sentinelPollTimer = setInterval(() => { if (isSentinelActive()) loadSentinelEvents(); }, 4000);
  } else if (pageName === "replay") {
    loadSessionsList();
    requestAnimationFrame(() => { if (hasActiveReplay()) renderReplayWaterfall(); });
  }
}

function applyState(st) {
  const prevCenter = state.center_hz, prevSr = state.sample_rate_hz;
  Object.assign(state, st);
  applyTopbarState();
  applyLiveState(st, prevCenter, prevSr);
  syncSentinelLiveBadges();
  if (st.ui_settings) applyUiSettings(st.ui_settings);
}

function applyStreamFrame(f) {
  const prevCenter = state.center_hz, prevSr = state.sample_rate_hz;
  const draggingLive = isLiveDragging();
  state.center_hz = f.center_hz;
  if (!draggingLive) state.tuned_hz = f.tuned_hz;
  state.vfo_offset_hz = f.vfo_offset_hz; state.sample_rate_hz = f.sample_rate_hz;
  state.fft_size = f.fft_size || state.fft_size; state.bandwidth_hz = f.bandwidth_hz;
  if (f.mode) state.mode = f.mode;
  state.signal_db = f.signal_db; state.squelch_open = f.squelch_open;
  if (f.rec_status) state.rec_status = f.rec_status;
  state.paused = !!f.paused;
  state.ai_denoise = !!f.ai_denoise;
  if (f.ai_denoise_profile) state.ai_denoise_profile = f.ai_denoise_profile;
  if (!state.sentinel) state.sentinel = {};
  state.sentinel.running = !!f.sentinel_running;
  state.sentinel.phase = f.sentinel_phase || "idle";
  state.sentinel.status_text = f.sentinel_text || "";
  state.sentinel.recording_sec = f.sentinel_rec_sec || 0;
  if (f.sentinel_monitor_audio !== undefined) state.sentinel.monitor_audio = !!f.sentinel_monitor_audio;
  if (f.sentinel_monitor_mode) state.sentinel.monitor_mode = f.sentinel_monitor_mode;
  state.sentinel.active_demod_mode = f.sentinel_demod_mode ?? null;
  state.sentinel.active_demod_bw_hz = f.sentinel_demod_bw_hz ?? null;
  state.sentinel.active_detect_bw_hz = f.sentinel_detect_bw_hz ?? null;
  state.sentinel.active_capture_sr_hz = f.sentinel_capture_sr_hz ?? null;
  if (f.sentinel_session_count !== undefined) state.sentinel.session_count = f.sentinel_session_count;
  if (f.sentinel_blocked_count !== undefined) state.sentinel.blocked_count = f.sentinel_blocked_count;
  state.specDbMin = f.db_min; state.specDbMax = f.db_max;

  if (!draggingLive) syncViewCenter(prevCenter, prevSr);

  const u8 = decodeSpecU8(f.spec);
  state.latestSpecU8 = u8;
  state.latestSpecCenterHz = f.center_hz; state.latestSpecSr = f.sample_rate_hz;
  if (!state.autoRangedOnce) { state.autoRangedOnce = true; autoRangeSpec(false); }
  if (!state.paused || isSentinelActive()) {
    pushLiveWaterfallRow(u8, f.center_hz, f.sample_rate_hz, f.db_min, f.db_max);
    if (state.activePage === "sentinel") drawSentinelMiniSpectrum(u8, f.db_min, f.db_max);
  }

  updateSMeter();
  if (f.signal_health !== undefined) updateLiveSignalHealth(f.signal_health);
  updateOperatingModeUI();
  updateRecordingStripUI();
  syncSentinelLiveBadges();
  syncTopbarStreamState();
  applySentinelStreamStatus(f);
  applyLiveStreamHeader(f, draggingLive);
}

function connectStream() {
  const url = `/api/stream?client_id=${encodeURIComponent(getWebClientId())}&page=${encodeURIComponent(state.activePage)}`;
  const es = new EventSource(url);
  es.onopen = () => {
    $("connDot").classList.remove("offline");
    reportActivePage(state.activePage);
  };
  es.onerror = () => $("connDot").classList.add("offline");
  es.onmessage = (ev) => {
    try { applyStreamFrame(JSON.parse(ev.data)); } catch (_) {}
  };
}

// Register acyclic cross-module hooks
appHooks.applyState = applyState;
appHooks.switchPage = switchPage;
appHooks.renderSentinelState = renderSentinelState;
appHooks.setZoom = setZoom;
appHooks.autoRangeSpec = autoRangeSpec;
appHooks.updateOperatingModeUI = updateOperatingModeUI;
appHooks.applyLiveUiSettings = applyLiveUiSettings;

// Initialize all modules
initAudioEvents();
initTopbar();
initLive();
initSentinel();
initReplay();

// Navigation tabs, window resize & global shortcuts
document.querySelectorAll(".nav-tab").forEach((b) => { b.onclick = () => switchPage(b.dataset.page); });
window.addEventListener("resize", () => {
  resizeCanvases();
  resizeSentMini();
  if (state.activePage === "replay" && hasActiveReplay()) renderReplayWaterfall();
});

window.addEventListener("keydown", (e) => {
  const tag = document.activeElement ? document.activeElement.tagName : "";
  if (["INPUT", "SELECT", "TEXTAREA"].includes(tag)) return;
  if (e.key === " ") {
    if (["AUDIO", "BUTTON"].includes(tag)) return;
    e.preventDefault();
    $("btnMute").click();
    return;
  }
  if (e.key.toLowerCase() === "p") { e.preventDefault(); togglePause(); return; }
  if (isSentinelActive() || state.activePage !== "live") return;
  if (e.key === "ArrowLeft") { e.preventDefault(); tuneFreq(state.tuned_hz - state.step_hz); }
  else if (e.key === "ArrowRight") { e.preventDefault(); tuneFreq(state.tuned_hz + state.step_hz); }
  else if (e.key.toLowerCase() === "r") { $("btnContRec").click(); }
  else if (e.key.toLowerCase() === "f") { e.preventDefault(); $("freqInput").focus(); }
  else if ("123456".includes(e.key)) { setMode(["WFM", "NFM", "AM", "USB", "LSB", "CW"][Number(e.key) - 1]); }
});

// Boot
(async () => {
  try {
    const st = await api("/api/state");
    applyState(st);
    if (st.sentinel) renderSentinelState(st.sentinel, true);
    connectStream();
  } catch (e) {
    $("devBadge").textContent = "无法连接后端";
    $("connDot").classList.add("offline");
    toast(e.message);
  }
})();
