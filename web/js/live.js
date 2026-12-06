/**
 * Page 1: Live Manual Console
 * - Digit-by-digit frequency display (built once, updated in-place), mode pills, S-meter
 * - Live Spectrum & Waterfall with 1x~32x zoom, history ring buffer & smooth relative-VFO drag pan
 * - Squelch, filter bandwidth, pre-record / continuous recording controls
 * - Collapsible bottom drawers (Bands, Bookmarks, Pre-Record config) & Band Scanner modal
 */

import {
  buildSignalHealthTipHtml, escapeHtml, fmtCompactHz, fmtMediaTime, formatSignalHealthBadge, parseHzInput,
} from "./format.js";
import {
  adaptiveStepDelta, attachBrightnessPair, attachSteppableHzInput, attachSteppableNumInput,
  attachSteppableZoomInput, bindModal, iqBandwidthStepDelta,
} from "./inputs.js";
import {
  CMAP, clampBrightnessRange, getMonoFont, getPassbandEdges, pickTickStep,
  sampleRowDbAtPixel, u8ToFloatDb,
} from "./spectrum.js";
import { $, api, appHooks, getModeBwBounds, isSentinelActive, saveUiSettings, state, toast } from "./state.js";
import { reconnectDevice } from "./topbar.js";

const DIGIT_POWERS = [1e9, 1e8, 1e7, 1e6, 1e5, 1e4, 1e3, 1e2, 1e1, 1];
const WF_MAX_ROWS = 480;
const SPEC_RATIO = 0.36;
const BANDPLAN_BAR_H = 16;

const CATEGORY_RGB = {
  broadcast: "245, 158, 11",
  air: "56, 189, 248",
  amateur: "34, 197, 94",
  maritime: "6, 182, 212",
  sat: "167, 139, 250",
  public: "236, 72, 153",
  ism: "20, 184, 166",
  land: "100, 116, 139",
  cellular: "249, 115, 22",
  time: "234, 179, 8",
  custom: "232, 121, 249",
};

const wfHistory = [];
let wrap, specCanvas, wfCanvas, sCtx, wCtx;
let cw = 800, ch = 400, specH = 144, wfY = 144, wfH = 256;
let wfRowImg = null;
const wfShiftBuf = document.createElement("canvas");
const wfShiftCtx = wfShiftBuf.getContext("2d");
let lastWfViewCenter = null, lastWfViewSpan = null, hoverX = -1;

let freqDigitEls = null;
let tunePending = false, queuedTargetHz = null, queuedRecenter = false;
let dragging = false, dragButton = 0, dragStartX = 0, dragMoved = false;
let dragStartCenter = 0, dragStartViewCenter = 0, dragStartTuned = 0;
let suppressCtxUntil = 0;
let panInFlight = false, panQueued = null, lastPanSentMs = 0;
let recCfgInFlight = false;
let liveHealthHovered = false, lastHealthTipRenderMs = 0;

function lookupBandplanAt(freqHz) {
  const segs = state.bandplan;
  if (!Array.isArray(segs) || !segs.length) return null;
  let best = null, bestSpan = Infinity;
  for (let i = 0; i < segs.length; i++) {
    const s = segs[i];
    if (freqHz >= s.start_hz && freqHz <= s.end_hz) {
      const span = s.end_hz - s.start_hz;
      if (s.custom && (!best || !best.custom || span < bestSpan)) {
        best = s; bestSpan = span;
      } else if (!best || (!best.custom && span < bestSpan)) {
        best = s; bestSpan = span;
      }
    }
  }
  return best;
}

function fmtBandplanHoverTag(seg, includeNote = false) {
  if (!seg) return "";
  const parts = [seg.label];
  if (seg.mode) parts.push(seg.mode);
  if (seg.step_hz > 0) parts.push(`${fmtCompactHz(seg.step_hz)}栅格`);
  let out = ` · [${parts.join(" · ")}]`;
  if (includeNote && seg.note) out += ` (${seg.note})`;
  return out;
}

export function updateLiveSignalHealth(health, forceTip = false) {
  state.signalHealth = health || null;
  const wrapEl = $("liveHealthWrap");
  const badgeEl = $("liveHealthBadge");
  const tipEl = $("liveHealthTip");
  if (!wrapEl || !badgeEl || !tipEl) return;

  const show = state.device_connected && !isSentinelActive() && !!health && !!health.verdict;
  wrapEl.style.display = show ? "inline-flex" : "none";
  if (!show) return;

  const info = formatSignalHealthBadge(health);
  if (!info) return;
  badgeEl.className = `health-badge ${info.tone}`;
  badgeEl.textContent = `● ${info.text}`;

  const now = performance.now();
  // Throttle detailed tooltip text refresh to ~1.2 Hz while hovered so metrics remain calm & readable
  if (forceTip || !liveHealthHovered || (now - lastHealthTipRenderMs >= 850)) {
    tipEl.innerHTML = buildSignalHealthTipHtml(health);
    lastHealthTipRenderMs = now;
  }
}

export function isLiveDragging() {
  return dragging && dragMoved;
}

function getViewSpanHz() {
  return state.sample_rate_hz / Math.max(1.0, state.zoom);
}

function getLatestSpecRow() {
  return {
    u8: state.latestSpecU8,
    center_hz: state.latestSpecCenterHz || state.center_hz,
    sr: state.latestSpecSr || state.sample_rate_hz,
    dbMin: state.specDbMin,
    dbMax: state.specDbMax,
  };
}

function isTargetInHwSpan(targetViewCenter, startCenter) {
  const halfSr = state.sample_rate_hz / 2, halfView = getViewSpanHz() / 2;
  return state.zoom > 1.001
    && targetViewCenter >= startCenter - halfSr + halfView
    && targetViewCenter <= startCenter + halfSr - halfView;
}

export function clampViewCenter() {
  if (state.zoom <= 1.001) { state.zoom = 1.0; state.viewCenterHz = state.center_hz; return; }
  const halfHw = state.sample_rate_hz / 2, halfView = getViewSpanHz() / 2;
  const minC = state.center_hz - halfHw + halfView, maxC = state.center_hz + halfHw - halfView;
  state.viewCenterHz = minC > maxC ? state.center_hz : Math.max(minC, Math.min(maxC, state.viewCenterHz));
}

export function syncViewCenter(prevCenter, prevSr) {
  if (state.zoom <= 1.001 || prevSr !== state.sample_rate_hz) {
    state.viewCenterHz = state.center_hz;
  } else if (prevCenter !== state.center_hz) {
    state.viewCenterHz += (state.center_hz - prevCenter);
    clampViewCenter();
  }
}

function updateZoomUI() {
  if (document.activeElement !== $("inpLiveZoom")) {
    $("inpLiveZoom").value = state.zoom.toFixed(1);
  }
  const span = getViewSpanHz();
  const spanTxt = span >= 1e6 ? `${(span / 1e6).toFixed(2)} MHz` : `${(span / 1e3).toFixed(0)} kHz`;
  $("inpLiveZoom").title = `无损缩放倍率 (1× ~ 32×，当前视宽 ${spanTxt})：支持直接输入、滚轮或↑/↓键调整 (Shift微调0.1×，双击恢复1×)`;
}

export function setZoom(newZoom, anchorFreqHz = null) {
  const clamped = Math.max(1.0, Math.min(32.0, newZoom));
  const oldSpan = getViewSpanHz(), oldLeft = state.viewCenterHz - oldSpan / 2;
  const anchor = anchorFreqHz !== null ? anchorFreqHz : state.tuned_hz;
  const frac = oldSpan > 0 ? (anchor - oldLeft) / oldSpan : 0.5;
  state.zoom = clamped < 1.03 ? 1.0 : clamped;
  const newSpan = getViewSpanHz();
  if (state.zoom <= 1.0) state.viewCenterHz = state.center_hz;
  else { state.viewCenterHz = (anchor - frac * newSpan) + newSpan / 2; clampViewCenter(); }
  updateZoomUI();
  redrawWaterfallFromHistory();
  if (state.latestSpecU8) drawSpectrumOverlay();
}

function xToFreq(x) { return (state.viewCenterHz - getViewSpanHz() / 2) + (x / cw) * getViewSpanHz(); }
function freqToX(hz) { return ((hz - (state.viewCenterHz - getViewSpanHz() / 2)) / getViewSpanHz()) * cw; }

function ensureFreqReadoutDom(box) {
  if (freqDigitEls) return;
  box.innerHTML = "";
  freqDigitEls = [];
  for (let i = 0; i < 10; i++) {
    if (i === 4 || i === 7) {
      const sep = document.createElement("span");
      sep.className = "freq-sep";
      sep.textContent = ".";
      box.appendChild(sep);
    }
    const sp = document.createElement("span");
    sp.className = "freq-digit";
    sp.dataset.step = String(DIGIT_POWERS[i]);
    sp.title = `滚轮步进: ${fmtCompactHz(DIGIT_POWERS[i])}`;
    box.appendChild(sp);
    freqDigitEls.push(sp);
  }
  const u = document.createElement("span");
  u.className = "freq-unit";
  u.textContent = "MHz";
  box.appendChild(u);

  box.addEventListener("wheel", (ev) => {
    const digit = ev.target instanceof Element ? ev.target.closest(".freq-digit") : null;
    if (!digit) return;
    ev.preventDefault();
    if (isSentinelActive()) { toast("后台循环监听运行中，请先停止再调频"); return; }
    const step = Number(digit.dataset.step) || 0;
    if (step > 0) tuneFreq(state.tuned_hz + (ev.deltaY < 0 ? 1 : -1) * step);
  }, { passive: false });
}

export function renderFreqReadout(hz) {
  const s = String(Math.max(0, Math.round(hz))).padStart(10, "0");
  const box = $("freqReadout");
  if (box.dataset.val === s && freqDigitEls) return;
  ensureFreqReadoutDom(box);
  box.dataset.val = s;
  let leading = true;
  for (let i = 0; i < 10; i++) {
    const chChar = s[i];
    if (chChar !== "0" || i >= 3) leading = false;
    const sp = freqDigitEls[i];
    if (sp.textContent !== chChar) sp.textContent = chChar;
    sp.style.opacity = leading ? "0.25" : "";
  }
}

export function applyLiveStreamHeader(f, draggingLive) {
  if (!draggingLive) $("centerFreqTxt").textContent = `中心 ${(state.center_hz / 1e6).toFixed(3)}M`;
  renderFreqReadout(state.tuned_hz);
  $("vfoOffsetTxt").textContent = `VFO ${state.vfo_offset_hz >= 0 ? "+" : ""}${(state.vfo_offset_hz / 1000).toFixed(1)}k`;
  $("fpsBadge").textContent = `${f.fps.toFixed(0)} fps`;
}

export function applyLiveUiSettings(ui, force = false) {
  if (ui.scan_start !== undefined) $("scanStart").value = String(ui.scan_start);
  if (ui.scan_end !== undefined) $("scanEnd").value = String(ui.scan_end);
  if (ui.scan_step_khz !== undefined) $("scanStep").value = String(ui.scan_step_khz);
  if (ui.scan_snr !== undefined) $("scanSnr").value = String(ui.scan_snr);
  if (ui.bandplan_enabled !== undefined) {
    state.bandplanEnabled = !!ui.bandplan_enabled;
    const btnBp = $("btnBandplan");
    if (btnBp) btnBp.classList.toggle("active", state.bandplanEnabled);
  }
  if (typeof ui.db_view_min === "number" && typeof ui.db_view_max === "number") {
    state.dbViewMin = ui.db_view_min;
    state.dbViewMax = ui.db_view_max;
    $("inpDbMin").value = String(Math.round(state.dbViewMin));
    $("inpDbMax").value = String(Math.round(state.dbViewMax));
    state.autoRangedOnce = true;
  } else if (force) {
    state.autoRangedOnce = false;
  }
  if (state.latestSpecU8) drawSpectrumOverlay();
}

function renderRecIqModeUI(isFullBw, iqBwHz) {
  $("btnRecModeFull").classList.toggle("active", isFullBw);
  $("btnRecModeNarrow").classList.toggle("active", !isFullBw);
  $("inpRecIqBw").disabled = isFullBw;
  if (document.activeElement !== $("inpRecIqBw")) {
    $("inpRecIqBw").value = fmtCompactHz(isFullBw ? (state.sample_rate_hz || 2400000) : iqBwHz);
  }
  $("recIqModeHint").textContent = isFullBw
    ? "全视宽：以硬件中心频为基准，无损保存整屏原始 IQ (cu8)，保留全部频点供事后回溯；单条录制锁定同一带宽。"
    : "选区窄带：以当前选区中心为基准截取窄带 IQ (ci16)，大幅省空间；选区贴边时窗口自动内贴边界，无黑区与混叠。单条录制锁定同一带宽。";
}

export function updateRecordingStripUI() {
  const rs = state.rec_status;
  if (!rs) return;
  const offline = !state.device_connected;
  if (!recCfgInFlight) {
    if (document.activeElement !== $("inpPreSec")) $("inpPreSec").value = String(Math.round(rs.pre_record_sec || 30));
    $("chkPreRec").checked = !!rs.pre_record_enabled;
    const iqBwHz = Number(rs.iq_bandwidth_hz ?? (rs.iq_mode === "full_span" ? 0 : 240000));
    const isFullBw = iqBwHz <= 0;
    if (!isFullBw) state.last_rec_iq_bw_hz = iqBwHz;
    renderRecIqModeUI(isFullBw, iqBwHz);
  }
  $("drawerBar").classList.toggle("live-rec", !!rs.active);

  if (offline) {
    $("recBufBadge").textContent = "离线待机";
    $("recBufBadge").style.color = "var(--muted)";
    $("btnSavePreRec").disabled = true;
    $("btnContRec").disabled = true;
    $("btnContRec").classList.remove("recording");
    $("btnContRec").textContent = "🔴 接续连续录制";
    return;
  }
  $("btnContRec").disabled = false;
  if (rs.active) {
    const durTxt = fmtMediaTime(rs.duration_sec);
    $("recBufBadge").textContent = `🔴 录制 ${durTxt} (${rs.band_count || rs.segment_count || 1}频段)`;
    $("recBufBadge").style.color = "#fecaca";
    $("btnSavePreRec").disabled = true;
    $("btnContRec").classList.add("recording");
    $("btnContRec").textContent = `■ 停止录制 ${durTxt}`;
  } else if (rs.pre_record_enabled) {
    const bufMb = Number(rs.buffer_mb || 0).toFixed(1);
    $("recBufBadge").textContent = `🔄 预录 ${rs.buffered_sec.toFixed(0)}/${Math.round(rs.pre_record_sec)}s (${bufMb}MB)`;
    $("recBufBadge").style.color = "#ddd6fe";
    $("btnSavePreRec").disabled = isSentinelActive() || rs.buffered_sec < 0.5;
    $("btnContRec").classList.remove("recording");
    $("btnContRec").textContent = "🔴 接续连续录制";
  } else {
    $("recBufBadge").textContent = "预录关";
    $("recBufBadge").style.color = "var(--muted)";
    $("btnSavePreRec").disabled = true;
    $("btnContRec").classList.remove("recording");
    $("btnContRec").textContent = "● 开始连续录制";
  }
}

export function updateOperatingModeUI() {
  const offline = !state.device_connected;
  const sRun = !offline && isSentinelActive();
  const paused = !offline && !sRun && !!state.paused;
  const isRec = sRun && state.sentinel && state.sentinel.phase === "recording";

  $("connDot").classList.toggle("paused", paused || offline);
  const btnP = $("btnPause");
  btnP.disabled = sRun || offline;
  btnP.classList.toggle("paused-btn", paused);
  btnP.textContent = paused ? "▶ 继续" : "⏸ 暂停";
  $("pausedOverlay").classList.toggle("show", paused);
  $("offlineOverlay").classList.toggle("show", offline);

  $("mutexBanner").classList.toggle("open", sRun);
  $("mutexBanner").classList.toggle("recording", isRec);
  if (sRun) $("mutexStatus").textContent = (state.sentinel && state.sentinel.status_text) || "巡检中...";

  $("tunerDeck").classList.toggle("manual-locked", sRun);
  $("controlsStrip").classList.toggle("manual-locked", sRun);
  $("drawerWrap").classList.toggle("manual-locked", sRun);
  $("btnScanModal").disabled = sRun || offline;
  $("btnTuneFree").disabled = sRun || offline;
  $("btnTuneCenter").disabled = sRun || offline;

  $("tabSentinel").classList.toggle("sentinel-live", sRun);
  $("tabSentinel").textContent = sRun ? (isRec ? "🔴 正在录制IQ" : "🛡️ 巡逻监听中") : "🛡️ 循环监听";
  if (offline || sRun) {
    const hw = $("liveHealthWrap");
    if (hw) hw.style.display = "none";
  }
}

export function updateSMeter() {
  const db = state.signal_db;
  $("smeterFill").style.width = `${Math.max(0, Math.min(100, ((db + 95) / 80) * 100))}%`;
  $("sigText").textContent = `${db.toFixed(1)} dB` + (state.squelch_db !== null ? (state.squelch_open ? " · 开" : " · 静噪") : "");
  $("sigText").style.color = state.squelch_open ? "var(--green)" : "var(--muted)";
  if (state.squelch_db !== null && state.squelch_db !== undefined) {
    $("smeterSql").style.display = "block";
    $("smeterSql").style.left = `${Math.max(0, Math.min(100, ((state.squelch_db + 95) / 80) * 100))}%`;
  } else $("smeterSql").style.display = "none";
}

function closeDrawers() {
  ["bandsPanel", "bookmarksPanel", "preRecPanel"].forEach((id) => $(id).classList.remove("open"));
  ["btnToggleBands", "btnToggleBms", "btnTogglePreRec"].forEach((id) => $(id).classList.remove("active"));
}
function toggleDrawer(panelId, btnId) {
  const was = $(panelId).classList.contains("open");
  closeDrawers();
  if (!was) { $(panelId).classList.add("open"); $(btnId).classList.add("active"); }
}

function renderBookmarks(list) {
  $("bmCount").textContent = String(list.length);
  const wrapEl = $("bookmarkList"); wrapEl.innerHTML = "";
  if (!list.length) { wrapEl.innerHTML = `<span style="color:var(--muted);font-size:12px;">暂无收藏。</span>`; return; }
  list.forEach((bm, idx) => {
    const chip = document.createElement("span"); chip.className = "chip";
    chip.innerHTML = `<span>${escapeHtml(bm.name)}</span><span class="meta">${(bm.freq_hz / 1e6).toFixed(3)}M ${escapeHtml(bm.mode)}</span><span class="del">×</span>`;
    chip.onclick = async (ev) => {
      if (ev.target.classList.contains("del")) {
        try { renderBookmarks((await api("/api/bookmarks", { action: "delete", index: idx })).bookmarks); }
        catch (e) { toast(e.message); }
        return;
      }
      try {
        await api("/api/mode", { mode: bm.mode, bandwidth_hz: bm.bandwidth_hz || undefined });
        appHooks.applyState(await api("/api/tune", { freq_hz: bm.freq_hz, recenter: true }));
        closeDrawers(); toast(`已调至 ${bm.name}`);
      } catch (e) { toast(e.message); }
    };
    wrapEl.appendChild(chip);
  });
}

export async function tuneFreq(hz, recenter = false) {
  if (isSentinelActive()) { toast("后台循环监听运行中，请先停止再人工调谐"); return; }
  const rounded = Math.round(hz);
  if (tunePending) { queuedTargetHz = rounded; queuedRecenter = queuedRecenter || recenter; return; }
  tunePending = true;
  try {
    const next = await api("/api/tune", { freq_hz: rounded, recenter, tune_mode: state.tune_mode });
    appHooks.applyState(next);
    if (state.zoom > 1.0) {
      const span = getViewSpanHz(), left = state.viewCenterHz - span / 2, right = state.viewCenterHz + span / 2;
      if (state.tuned_hz < left + span * 0.12 || state.tuned_hz > right - span * 0.12) {
        state.viewCenterHz = state.tuned_hz; clampViewCenter(); redrawWaterfallFromHistory();
      }
    }
    if (state.latestSpecU8) drawSpectrumOverlay();
  } catch (e) { toast(e.message); }
  finally {
    tunePending = false;
    if (queuedTargetHz !== null) {
      const nh = queuedTargetHz, nr = queuedRecenter;
      queuedTargetHz = null; queuedRecenter = false; tuneFreq(nh, nr);
    }
  }
}

export async function setMode(mode) {
  try { appHooks.applyState(await api("/api/mode", { mode })); } catch (e) { toast(e.message); }
}

export async function togglePause() {
  if (isSentinelActive()) { toast("后台循环监听运行中，请先停止循环监听"); return; }
  try {
    const next = await api("/api/pause", { paused: !state.paused });
    appHooks.applyState(next);
    if (next.saved_session) toast(`⏸ 已暂停并自动保存连续录制 (${next.saved_session.duration_sec}s)，恢复后自动切回预录`);
    else toast(next.paused ? "⏸ 已暂停接收与瀑布图" : "▶ 已恢复实时接收");
  } catch (e) { toast(e.message); }
}

export function resizeCanvases() {
  if (!wrap) return;
  const r = wrap.getBoundingClientRect();
  if (r.width < 10 || r.height < 10) return;
  cw = Math.max(200, Math.floor(r.width)); ch = Math.max(160, Math.floor(r.height));
  specCanvas.width = cw; specCanvas.height = ch; wfCanvas.width = cw; wfCanvas.height = ch;
  wfShiftBuf.width = cw; wfShiftBuf.height = ch;
  specH = Math.floor(ch * SPEC_RATIO); wfY = specH; wfH = ch - wfY;
  wfRowImg = wCtx.createImageData(cw, 1);
  redrawWaterfallFromHistory();
  if (state.latestSpecU8) drawSpectrumOverlay();
}

function paintRowIntoBuffer(row, viewLeftHz, viewSpanHz, dMin, dSpan, outData, rowOffsetBytes) {
  for (let x = 0; x < cw; x++) {
    const db = sampleRowDbAtPixel(row, viewLeftHz, viewSpanHz, x, cw);
    const off = rowOffsetBytes + x * 4;
    if (db === null) { outData[off] = 6; outData[off + 1] = 9; outData[off + 2] = 14; outData[off + 3] = 255; }
    else {
      let norm = (db - dMin) / dSpan;
      if (norm < 0) norm = 0; else if (norm > 1) norm = 1;
      const ci = Math.floor(norm * 255) * 4;
      outData[off] = CMAP[ci]; outData[off + 1] = CMAP[ci + 1]; outData[off + 2] = CMAP[ci + 2]; outData[off + 3] = 255;
    }
  }
}

function redrawWaterfallFromHistory() {
  if (!wCtx) return;
  wCtx.fillStyle = "#06090e"; wCtx.fillRect(0, 0, cw, ch);
  if (wfH <= 2 || !wfHistory.length) return;
  const dMin = state.dbViewMin, dMax = Math.max(dMin + 10, state.dbViewMax), dSpan = dMax - dMin;
  const viewSpanHz = getViewSpanHz(), viewLeftHz = state.viewCenterHz - viewSpanHz / 2;
  const rowsToDraw = Math.min(wfH, wfHistory.length);
  const img = wCtx.createImageData(cw, rowsToDraw);
  for (let r = 0; r < rowsToDraw; r++) paintRowIntoBuffer(wfHistory[r], viewLeftHz, viewSpanHz, dMin, dSpan, img.data, r * cw * 4);
  wCtx.putImageData(img, 0, wfY);
  lastWfViewCenter = state.viewCenterHz; lastWfViewSpan = viewSpanHz;
}

function shiftWaterfallHorizontally() {
  const viewSpanHz = getViewSpanHz();
  if (lastWfViewCenter === null || lastWfViewSpan !== viewSpanHz) { redrawWaterfallFromHistory(); return; }
  const df = state.viewCenterHz - lastWfViewCenter;
  if (Math.abs(df) < 1) return;
  lastWfViewCenter = state.viewCenterHz;
  const dx = Math.round(-(df / viewSpanHz) * cw);
  if (dx === 0) return;
  if (Math.abs(dx) >= cw) { redrawWaterfallFromHistory(); return; }
  wfShiftCtx.clearRect(0, wfY, cw, wfH); wfShiftCtx.drawImage(wfCanvas, 0, wfY, cw, wfH, 0, wfY, cw, wfH);
  wCtx.fillStyle = "#06090e"; wCtx.fillRect(0, wfY, cw, wfH);
  wCtx.drawImage(wfShiftBuf, 0, wfY, cw, wfH, dx, wfY, cw, wfH);
}

function drawBandplanBar(leftF, rightF) {
  const segs = state.bandplan;
  if (!state.bandplanEnabled || !Array.isArray(segs) || !segs.length) return 0;

  sCtx.fillStyle = "rgba(10, 15, 22, 0.92)";
  sCtx.fillRect(0, 0, cw, BANDPLAN_BAR_H);

  sCtx.save();
  sCtx.font = "600 10px " + getMonoFont(10).replace(/^10px\s*/, "");
  sCtx.textBaseline = "middle";
  for (let i = 0; i < segs.length; i++) {
    const seg = segs[i];
    if (seg.end_hz <= leftF || seg.start_hz >= rightF) continue;
    const x1 = Math.max(0, freqToX(seg.start_hz));
    const x2 = Math.min(cw, freqToX(seg.end_hz));
    const w = x2 - x1;
    if (w < 1) continue;

    const rgb = CATEGORY_RGB[seg.category] || CATEGORY_RGB.land;
    sCtx.fillStyle = `rgba(${rgb}, ${seg.custom ? 0.28 : 0.17})`;
    sCtx.fillRect(x1, 0, w, BANDPLAN_BAR_H - 1);

    // Crisp 2px top semantic accent line
    sCtx.fillStyle = `rgba(${rgb}, 0.78)`;
    sCtx.fillRect(x1, 0, w, 2);

    // Subtle vertical divider at segment edge
    if (x1 > 0.5) {
      sCtx.fillStyle = "rgba(148, 163, 184, 0.22)";
      sCtx.fillRect(Math.round(x1), 0, 1, BANDPLAN_BAR_H);
    }

    // Adaptive anti-overlap: only draw Chinese short label when width >= 44px
    if (w >= 44) {
      const txt = seg.short || seg.label || "";
      if (txt) {
        sCtx.save();
        sCtx.beginPath();
        sCtx.rect(x1 + 3, 1, w - 6, BANDPLAN_BAR_H - 2);
        sCtx.clip();
        sCtx.fillStyle = `rgba(${rgb}, 0.95)`;
        const tw = sCtx.measureText(txt).width;
        const tx = x1 + Math.max(4, (w - tw) * 0.5);
        sCtx.fillText(txt, tx, BANDPLAN_BAR_H * 0.5 + 0.5);
        sCtx.restore();
      }
    }
  }
  sCtx.restore();

  // Bottom hairline separator under bandplan bar
  sCtx.strokeStyle = "rgba(148, 163, 184, 0.16)";
  sCtx.lineWidth = 1;
  sCtx.beginPath();
  sCtx.moveTo(0, BANDPLAN_BAR_H - 0.5);
  sCtx.lineTo(cw, BANDPLAN_BAR_H - 0.5);
  sCtx.stroke();
  return BANDPLAN_BAR_H;
}

function drawSpectrumOverlay() {
  if (!sCtx) return;
  const dMin = state.dbViewMin, dMax = Math.max(dMin + 10, state.dbViewMax), dSpan = dMax - dMin;
  const viewSpanHz = getViewSpanHz(), leftF = state.viewCenterHz - viewSpanHz / 2, rightF = state.viewCenterHz + viewSpanHz / 2;

  sCtx.clearRect(0, 0, cw, ch);
  sCtx.fillStyle = "#080c12"; sCtx.fillRect(0, 0, cw, specH);

  const topPad = drawBandplanBar(leftF, rightF);
  const plotBottom = specH - 18;
  const plotTop = topPad + 4;
  const plotH = Math.max(24, plotBottom - plotTop);

  sCtx.strokeStyle = "rgba(148, 163, 184, 0.12)"; sCtx.lineWidth = 1;
  sCtx.font = getMonoFont(10);
  sCtx.fillStyle = "#64748b";
  for (let db = Math.ceil(dMin / 15) * 15; db <= dMax; db += 15) {
    const y = plotBottom - ((db - dMin) / dSpan) * plotH;
    if (y < plotTop + 4 || y > specH - 16) continue;
    sCtx.beginPath(); sCtx.moveTo(0, y); sCtx.lineTo(cw, y); sCtx.stroke();
    sCtx.fillText(`${db}`, 4, y - 2);
  }

  const tickStep = pickTickStep(viewSpanHz, cw);
  const dec = tickStep < 10000 ? 4 : (tickStep < 100000 ? 3 : 2);
  for (let f = Math.ceil(leftF / tickStep) * tickStep; f <= rightF; f += tickStep) {
    const x = freqToX(f);
    sCtx.beginPath(); sCtx.moveTo(x, topPad); sCtx.lineTo(x, specH - 15); sCtx.stroke();
    const lbl = (f / 1e6).toFixed(dec);
    sCtx.fillText(lbl, x - lbl.length * 3.1, specH - 4);
  }

  const vfoX = freqToX(state.tuned_hz);
  const [bwL, bwR] = getPassbandEdges(state.tuned_hz, state.bandwidth_hz, state.mode);
  const x1 = freqToX(bwL), x2 = freqToX(bwR), bwW = Math.max(2, x2 - x1);
  sCtx.fillStyle = "rgba(56, 189, 248, 0.14)"; sCtx.fillRect(x1, topPad, bwW, specH - 15 - topPad);
  sCtx.fillStyle = "rgba(56, 189, 248, 0.06)"; sCtx.fillRect(x1, wfY, bwW, wfH);
  sCtx.strokeStyle = "rgba(56, 189, 248, 0.35)"; sCtx.lineWidth = 1;
  sCtx.beginPath(); sCtx.moveTo(x1, topPad); sCtx.lineTo(x1, ch); sCtx.moveTo(x2, topPad); sCtx.lineTo(x2, ch); sCtx.stroke();

  if (state.latestSpecU8) {
    const grad = sCtx.createLinearGradient(0, plotTop, 0, specH - 16);
    grad.addColorStop(0, "rgba(56, 189, 248, 0.45)"); grad.addColorStop(1, "rgba(56, 189, 248, 0.02)");
    const rowObj = getLatestSpecRow();
    sCtx.beginPath();
    for (let x = 0; x < cw; x++) {
      const db = sampleRowDbAtPixel(rowObj, leftF, viewSpanHz, x, cw);
      const norm = Math.max(0, Math.min(1, ((db === null ? dMin : db) - dMin) / dSpan));
      const y = plotBottom - norm * plotH;
      if (x === 0) sCtx.moveTo(x, y); else sCtx.lineTo(x, y);
    }
    sCtx.strokeStyle = "#38bdf8"; sCtx.lineWidth = 1.4; sCtx.stroke();
    sCtx.lineTo(cw, plotBottom); sCtx.lineTo(0, plotBottom); sCtx.closePath();
    sCtx.fillStyle = grad; sCtx.fill();
  }

  sCtx.strokeStyle = "#243041"; sCtx.lineWidth = 1;
  sCtx.beginPath(); sCtx.moveTo(0, specH); sCtx.lineTo(cw, specH); sCtx.stroke();

  if (vfoX >= -2 && vfoX <= cw + 2) {
    sCtx.strokeStyle = "rgba(239, 68, 68, 0.9)"; sCtx.lineWidth = 1.4;
    sCtx.beginPath(); sCtx.moveTo(vfoX, topPad); sCtx.lineTo(vfoX, specH); sCtx.stroke();
    sCtx.strokeStyle = "rgba(239, 68, 68, 0.45)"; sCtx.lineWidth = 1;
    sCtx.beginPath(); sCtx.moveTo(vfoX, wfY); sCtx.lineTo(vfoX, ch); sCtx.stroke();
  }

  if (hoverX >= 0 && hoverX <= cw) {
    sCtx.strokeStyle = "rgba(255, 255, 255, 0.35)"; sCtx.lineWidth = 1; sCtx.setLineDash([4, 4]);
    sCtx.beginPath(); sCtx.moveTo(hoverX, topPad); sCtx.lineTo(hoverX, ch); sCtx.stroke(); sCtx.setLineDash([]);
  }
}

export function pushLiveWaterfallRow(u8, centerHz, sr, dbMin, dbMax) {
  const row = { u8, center_hz: centerHz, sr, dbMin, dbMax };
  wfHistory.unshift(row);
  if (wfHistory.length > WF_MAX_ROWS) wfHistory.pop();
  if (state.activePage === "live") {
    shiftWaterfallHorizontally();
    if (wfH > 2 && wfRowImg) {
      const dMin = state.dbViewMin, dMax = Math.max(dMin + 10, state.dbViewMax), dSpan = dMax - dMin;
      const viewSpanHz = getViewSpanHz(), viewLeftHz = state.viewCenterHz - viewSpanHz / 2;
      wCtx.drawImage(wfCanvas, 0, wfY, cw, wfH - 1, 0, wfY + 1, cw, wfH - 1);
      paintRowIntoBuffer(row, viewLeftHz, viewSpanHz, dMin, dSpan, wfRowImg.data, 0);
      wCtx.putImageData(wfRowImg, 0, wfY);
    }
    drawSpectrumOverlay();
  }
}

export function autoRangeSpec(showToast = true, persist = false) {
  if (!state.latestSpecU8) return;
  const specF32 = u8ToFloatDb(state.latestSpecU8, state.specDbMin, state.specDbMax);
  const sorted = Array.from(specF32).sort((a, b) => a - b);
  state.dbViewMin = Math.max(-115, Math.floor(sorted[Math.floor(sorted.length * 0.25)] - 6));
  state.dbViewMax = Math.min(0, Math.max(state.dbViewMin + 28, Math.ceil(sorted[Math.floor(sorted.length * 0.995)] + 10)));
  $("inpDbMin").value = String(state.dbViewMin); $("inpDbMax").value = String(state.dbViewMax);
  redrawWaterfallFromHistory(); if (state.latestSpecU8) drawSpectrumOverlay();
  if (persist) saveUiSettings({ db_view_min: state.dbViewMin, db_view_max: state.dbViewMax });
  if (showToast) toast(`亮度已适配: ${state.dbViewMin} ~ ${state.dbViewMax} dB`);
}

async function flushDragPan(finalCommit = false) {
  if (panInFlight || !panQueued) return;
  const now = performance.now();
  if (!finalCommit && now - lastPanSentMs < 55) return;
  const req = panQueued;
  panQueued = null;
  panInFlight = true;
  lastPanSentMs = now;
  try {
    const next = req.type === "tune"
      ? await api("/api/tune", { freq_hz: req.tuned_hz, recenter: false, tune_mode: "free" })
      : await api("/api/center", { center_hz: req.center_hz, keep_relative_vfo: true });
    if (!dragging) {
      appHooks.applyState(next);
      if (req.viewCenterHz !== undefined) {
        state.viewCenterHz = req.type === "center" ? (next.center_hz + req.viewOffFromCenter) : req.viewCenterHz;
        clampViewCenter();
        redrawWaterfallFromHistory();
        if (state.latestSpecU8) drawSpectrumOverlay();
      }
    } else {
      state.center_hz = next.center_hz;
      $("centerFreqTxt").textContent = `中心 ${(next.center_hz / 1e6).toFixed(3)}M`;
    }
  } catch (e) {
    if (finalCommit) toast(e.message);
  } finally {
    panInFlight = false;
    if (panQueued) {
      if (!dragging) flushDragPan(true);
      else setTimeout(() => flushDragPan(false), 55);
    }
  }
}

export function applyLiveState(st, prevCenter, prevSr) {
  syncViewCenter(prevCenter, prevSr);
  updateZoomUI();

  renderFreqReadout(state.tuned_hz);
  $("vfoOffsetTxt").textContent = `VFO ${state.vfo_offset_hz >= 0 ? "+" : ""}${(state.vfo_offset_hz / 1000).toFixed(1)}k`;

  if (st.modes && !$("modePills").children.length) {
    st.modes.forEach((m, idx) => {
      const b = document.createElement("button");
      b.textContent = m.name; b.title = `${m.desc} (快捷键 ${idx + 1})`;
      b.dataset.mode = m.name; b.onclick = () => setMode(m.name);
      $("modePills").appendChild(b);
    });
  }
  for (const b of $("modePills").children) b.classList.toggle("active", b.dataset.mode === state.mode);

  const [bwLo, bwHi] = getModeBwBounds(state.mode);
  if (document.activeElement !== $("inpBw")) $("inpBw").value = fmtCompactHz(state.bandwidth_hz);
  $("inpBw").title = `${state.mode} 滤波带宽 (${fmtCompactHz(bwLo)} ~ ${fmtCompactHz(bwHi)})，悬停/聚焦后支持滚轮与↑/↓键调整`;
  const isCenter = state.tune_mode === "center";
  $("btnTuneFree").classList.toggle("active", !isCenter);
  $("btnTuneCenter").classList.toggle("active", isCenter);
  $("centerFreqTxt").textContent = `中心 ${(state.center_hz / 1e6).toFixed(3)}M`;

  const sqlOn = state.squelch_db !== null && state.squelch_db !== undefined;
  if (sqlOn) state.last_sql_val = state.squelch_db;
  if (document.activeElement !== $("inpSql")) {
    $("inpSql").value = String(Math.round(sqlOn ? state.squelch_db : state.last_sql_val));
  }
  $("inpSql").style.opacity = sqlOn ? "1" : "0.55";
  $("btnSqlToggle").textContent = sqlOn ? "静噪 开" : "静噪 关";
  $("btnSqlToggle").classList.toggle("active", sqlOn);

  updateOperatingModeUI();
  updateRecordingStripUI();

  if (st.band_presets && !$("bandGroups").children.length) {
    const grouped = new Map();
    st.band_presets.forEach((p) => { const g = p.group || "常用频段"; if (!grouped.has(g)) grouped.set(g, []); grouped.get(g).push(p); });
    for (const [gName, items] of grouped.entries()) {
      const sec = document.createElement("div"); sec.innerHTML = `<div class="band-group-title">${escapeHtml(gName)}</div>`;
      const box = document.createElement("div"); box.className = "band-group-items";
      items.forEach((p) => {
        const el = document.createElement("span"); el.className = "chip";
        el.innerHTML = `${escapeHtml(p.label)} <span class="meta">${(p.start_hz / 1e6).toFixed(p.start_hz < 10e6 ? 2 : 0)}-${(p.end_hz / 1e6).toFixed(p.end_hz < 10e6 ? 2 : 0)}M ${escapeHtml(p.mode)}</span>`;
        el.onclick = async () => {
          try {
            await api("/api/mode", { mode: p.mode });
            appHooks.applyState(await api("/api/tune", { freq_hz: p.default_hz, recenter: true }));
            $("scanStart").value = (p.start_hz / 1e6).toFixed(2);
            $("scanEnd").value = (p.end_hz / 1e6).toFixed(2);
            $("scanStep").value = String(Math.max(5, Math.round(p.step_hz / 1000)));
            closeDrawers(); toast(`已切换到 ${p.label} (${p.mode})`);
          } catch (e) { toast(e.message); }
        };
        box.appendChild(el);
      });
      sec.appendChild(box); $("bandGroups").appendChild(sec);
    }
  }
  if (Array.isArray(st.bandplan)) state.bandplan = st.bandplan;
  if (st.bandplan_categories) state.bandplanCategories = st.bandplan_categories;
  if (st.signal_health !== undefined) updateLiveSignalHealth(st.signal_health);
  if (st.bookmarks) renderBookmarks(st.bookmarks);
  updateSMeter();
  if (state.latestSpecU8) drawSpectrumOverlay();
}

function initLiveDrawers() {
  $("btnToggleBands").onclick = (e) => { e.stopPropagation(); toggleDrawer("bandsPanel", "btnToggleBands"); };
  $("btnToggleBms").onclick = (e) => { e.stopPropagation(); toggleDrawer("bookmarksPanel", "btnToggleBms"); };
  $("btnTogglePreRec").onclick = (e) => { e.stopPropagation(); toggleDrawer("preRecPanel", "btnTogglePreRec"); };
  document.addEventListener("click", (e) => { if (!$("drawerWrap").contains(e.target)) closeDrawers(); });
}

function initLiveWaterfallInteraction() {
  attachSteppableZoomInput($("inpLiveZoom"), { max: 32, onCommit: (z) => setZoom(z, state.tuned_hz) });

  wrap.addEventListener("contextmenu", (e) => e.preventDefault());
  window.addEventListener("contextmenu", (e) => { if (dragging || performance.now() < suppressCtxUntil) e.preventDefault(); });
  wrap.addEventListener("mousedown", (ev) => {
    if (ev.button !== 0 && ev.button !== 2) return;
    if (ev.button === 2) ev.preventDefault();
    dragging = true; dragButton = ev.button; dragMoved = false; dragStartX = ev.clientX;
    dragStartCenter = state.center_hz; dragStartViewCenter = state.viewCenterHz; dragStartTuned = state.tuned_hz;
    panQueued = null;
  });

  window.addEventListener("mousemove", (ev) => {
    if (state.activePage !== "live") return;
    const r = wrap.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
    if (x >= 0 && x <= cw && y >= 0 && y <= ch) {
      hoverX = x;
      const f = xToFreq(x);
      let dbTxt = "";
      if (state.latestSpecU8) {
        const db = sampleRowDbAtPixel(getLatestSpecRow(), state.viewCenterHz - getViewSpanHz() / 2, getViewSpanHz(), x, cw);
        if (db !== null) dbTxt = ` · ${db.toFixed(1)} dB`;
      }
      const bpSeg = state.bandplanEnabled ? lookupBandplanAt(f) : null;
      const bpTxt = bpSeg ? fmtBandplanHoverTag(bpSeg, y <= BANDPLAN_BAR_H + 4) : "";
      const tipEl = $("hoverTip");
      tipEl.textContent = `${(f / 1e6).toFixed(4)} MHz${dbTxt}${bpTxt}`;
      tipEl.style.top = state.bandplanEnabled ? `${BANDPLAN_BAR_H + 6}px` : "8px";
      tipEl.style.opacity = "1";
      if (state.paused && state.latestSpecU8) drawSpectrumOverlay();
    } else if (hoverX !== -1) {
      hoverX = -1; $("hoverTip").style.opacity = "0";
      if (state.paused && state.latestSpecU8) drawSpectrumOverlay();
    }
    if (dragging && (dragMoved || Math.abs(ev.clientX - dragStartX) > 3)) {
      dragMoved = true;
      const df = -((ev.clientX - dragStartX) / cw) * getViewSpanHz();
      const targetViewCenter = dragStartViewCenter + df;
      const targetTuned = dragStartTuned + df;
      const inHwSpan = isTargetInHwSpan(targetViewCenter, dragStartCenter);

      state.viewCenterHz = targetViewCenter;
      state.tuned_hz = targetTuned;
      renderFreqReadout(state.tuned_hz);
      $("centerFreqTxt").textContent = `中心 ${((inHwSpan ? dragStartCenter : (dragStartCenter + df)) / 1e6).toFixed(3)}M`;
      shiftWaterfallHorizontally();
      if (state.latestSpecU8) drawSpectrumOverlay();

      if (!isSentinelActive() && state.device_connected && !state.paused) {
        if (inHwSpan) {
          panQueued = { type: "tune", tuned_hz: Math.round(targetTuned), viewCenterHz: targetViewCenter };
        } else {
          panQueued = {
            type: "center",
            center_hz: Math.round(dragStartCenter + df),
            viewOffFromCenter: dragStartViewCenter - dragStartCenter,
          };
        }
        flushDragPan(false);
      }
    }
  });

  window.addEventListener("mouseup", (ev) => {
    if (!dragging) return;
    const btn = dragButton;
    if (btn === 2) suppressCtxUntil = performance.now() + 250;
    dragging = false;
    const r = wrap.getBoundingClientRect(), x = ev.clientX - r.left;
    if (dragMoved) {
      const df = -((ev.clientX - dragStartX) / cw) * getViewSpanHz();
      if (isSentinelActive()) {
        panQueued = null;
        state.viewCenterHz = dragStartViewCenter; state.tuned_hz = dragStartTuned;
        renderFreqReadout(state.tuned_hz); redrawWaterfallFromHistory(); if (state.latestSpecU8) drawSpectrumOverlay();
        toast("后台循环监听运行中，无法手动拖动频率"); return;
      }
      const targetViewCenter = dragStartViewCenter + df;
      const inHwSpan = isTargetInHwSpan(targetViewCenter, dragStartCenter);

      if (inHwSpan) {
        state.viewCenterHz = targetViewCenter;
        clampViewCenter();
        const actualDf = state.viewCenterHz - dragStartViewCenter;
        const targetTuned = Math.round(dragStartTuned + actualDf);
        if (state.device_connected && !state.paused) {
          panQueued = { type: "tune", tuned_hz: targetTuned, viewCenterHz: state.viewCenterHz };
          flushDragPan(true);
        }
        redrawWaterfallFromHistory(); if (state.latestSpecU8) drawSpectrumOverlay();
      } else if (!state.device_connected || state.paused) {
        panQueued = null;
        if (state.zoom > 1.001) {
          state.viewCenterHz = targetViewCenter;
          clampViewCenter();
          state.tuned_hz = dragStartTuned + (state.viewCenterHz - dragStartViewCenter);
        } else {
          state.viewCenterHz = dragStartViewCenter;
          state.tuned_hz = dragStartTuned;
          toast(!state.device_connected ? "未连接 SDR 设备" : "已暂停，无法平移硬件中心频率");
        }
        renderFreqReadout(state.tuned_hz);
        redrawWaterfallFromHistory(); if (state.latestSpecU8) drawSpectrumOverlay();
      } else {
        panQueued = {
          type: "center",
          center_hz: Math.round(dragStartCenter + df),
          viewOffFromCenter: dragStartViewCenter - dragStartCenter,
        };
        flushDragPan(true);
      }
    } else if (btn === 0 && x >= 0 && x <= cw) {
      if (isSentinelActive()) { toast("后台循环监听运行中，请先停止再选台"); return; }
      const f = xToFreq(x);
      const snap = state.mode === "WFM" ? 50000 : (state.step_hz >= 5000 ? 1000 : 100);
      tuneFreq(Math.round(f / snap) * snap, false);
    }
  });

  wrap.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const r = wrap.getBoundingClientRect(), x = Math.max(0, Math.min(cw, ev.clientX - r.left));
    if (ev.ctrlKey || ev.shiftKey) { setZoom(state.zoom * (ev.deltaY < 0 ? 1.35 : 1 / 1.35), xToFreq(x)); return; }
    if (isSentinelActive()) { toast("后台循环监听运行中；按住 Ctrl/Shift+滚轮 可缩放瀑布屏"); return; }
    tuneFreq(state.tuned_hz + (ev.deltaY < 0 ? 1 : -1) * state.step_hz, false);
  }, { passive: false });
}

function initLiveRecordingControls() {
  async function pushRecConfig(overrideBwHz = null) {
    const isFull = $("btnRecModeFull").classList.contains("active");
    const bwHz = overrideBwHz !== null
      ? overrideBwHz
      : (isFull ? 0 : Math.max(8000, Math.min(3200000, parseHzInput($("inpRecIqBw").value) || state.last_rec_iq_bw_hz || 240000)));
    recCfgInFlight = true;
    try {
      appHooks.applyState(await api("/api/recording/config", {
        pre_record_enabled: $("chkPreRec").checked,
        pre_record_sec: Number($("inpPreSec").value) || 30,
        iq_bandwidth_hz: bwHz,
      }));
    } catch (e) { toast(e.message); }
    finally { recCfgInFlight = false; updateRecordingStripUI(); }
  }
  $("chkPreRec").onchange = () => pushRecConfig();
  $("btnRecModeFull").onclick = () => {
    renderRecIqModeUI(true, 0);
    pushRecConfig(0);
  };
  $("btnRecModeNarrow").onclick = () => {
    const bw = state.last_rec_iq_bw_hz || 240000;
    renderRecIqModeUI(false, bw);
    pushRecConfig(bw);
    $("inpRecIqBw").focus();
    $("inpRecIqBw").select();
  };
  attachSteppableHzInput($("inpRecIqBw"), {
    min: 8_000, max: 3_200_000,
    deltaFn: iqBandwidthStepDelta,
    onCommit: (hz) => {
      state.last_rec_iq_bw_hz = hz;
      pushRecConfig(hz);
    },
  });
  attachSteppableNumInput($("inpPreSec"), { min: 5, max: 180, step: 5, fineStep: 1, onCommit: () => pushRecConfig() });

  $("btnSavePreRec").onclick = async () => {
    $("btnSavePreRec").disabled = true;
    try {
      const r = await api("/api/recording/action", { action: "save_prerecord" });
      if (r.state) appHooks.applyState(r.state);
      toast(`💾 已保存过去 ${r.session.duration_sec}s 预录（.wav + .sdrraw），预录继续运行`);
    } catch (e) { toast(e.message); }
    finally { updateRecordingStripUI(); }
  };
  $("btnContRec").onclick = async () => {
    const active = !!(state.rec_status && state.rec_status.active);
    try {
      if (active) {
        const r = await api("/api/recording/action", { action: "stop_continuous" });
        if (r.state) appHooks.applyState(r.state);
        if (r.session) toast(`✅ 连续录制已保存 (${r.session.duration_sec}s · ${r.session.band_count || r.session.segment_count}频段)，自动切回预录`);
      } else {
        const inc = $("chkPreRec").checked;
        const r = await api("/api/recording/action", { action: "start_continuous", include_prerecord: inc });
        if (r.state) appHooks.applyState(r.state);
        toast(inc ? "🔴 已接续预录开始连续录制（暂停/停止自动保存）" : "🔴 开始同步连续录制");
      }
    } catch (e) { toast(e.message); }
  };
}

function initLiveTunerControls() {
  $("btnOfflineReconnect").onclick = reconnectDevice;
  attachSteppableHzInput($("inpBw"), {
    min: () => getModeBwBounds(state.mode)[0],
    max: () => getModeBwBounds(state.mode)[1],
    deltaFn: adaptiveStepDelta,
    onCommit: async (hz) => { try { appHooks.applyState(await api("/api/bandwidth", { bandwidth_hz: hz })); } catch (e) { toast(e.message); } },
  });
  $("btnAutoBw").onclick = async () => {
    try {
      const res = await api("/api/bandwidth/auto", {});
      if (res.state) appHooks.applyState(res.state);
      const ad = res.adaptive || {};
      const bwTxt = fmtCompactHz(ad.bandwidth_hz || state.bandwidth_hz);
      if (!ad.signal_detected) toast(`未检测到明显信号，已适配默认 ${bwTxt}`);
      else if (ad.adj_limited) toast(`⚡ 自适应带宽 ${bwTxt}（已避让邻频干扰）`);
      else toast(`⚡ 自适应带宽 ${bwTxt}（实测占用 ${fmtCompactHz(ad.obw_hz || ad.bandwidth_hz)}）`);
    } catch (e) { toast(e.message); }
  };
  $("btnPause").onclick = togglePause;
  $("btnBannerGotoSentinel").onclick = () => appHooks.switchPage("sentinel");
  $("btnBannerStop").onclick = async () => {
    try {
      const r = await api("/api/sentinel/control", { action: "stop", restore_manual: true });
      if (r.state) appHooks.applyState(r.state);
      if (r.sentinel) appHooks.renderSentinelState(r.sentinel);
      toast("已停止循环监听，切回人工模式");
    } catch (e) { toast(e.message); }
  };

  async function jumpFromInput() {
    const txt = $("freqInput").value.trim(); if (!txt) return;
    try { appHooks.applyState(await api("/api/tune", { text: txt, recenter: true })); $("freqInput").value = ""; $("freqInput").blur(); }
    catch (e) { toast(e.message); }
  }
  $("btnGoFreq").onclick = jumpFromInput;
  $("freqInput").addEventListener("keydown", (e) => { if (e.key === "Enter") jumpFromInput(); });
  $("btnTuneFree").onclick = async () => { try { appHooks.applyState(await api("/api/hardware", { tune_mode: "free" })); } catch (e) { toast(e.message); } };
  $("btnTuneCenter").onclick = async () => { try { appHooks.applyState(await api("/api/hardware", { tune_mode: "center" })); } catch (e) { toast(e.message); } };

  function commitLiveBrightness(minVal, maxVal) {
    const [lo, hi] = clampBrightnessRange(minVal, maxVal);
    state.dbViewMin = lo;
    state.dbViewMax = hi;
    $("inpDbMin").value = String(lo);
    $("inpDbMax").value = String(hi);
    redrawWaterfallFromHistory(); if (state.latestSpecU8) drawSpectrumOverlay();
    saveUiSettings({ db_view_min: lo, db_view_max: hi });
  }
  attachBrightnessPair($("inpDbMin"), $("inpDbMax"), () => [state.dbViewMin, state.dbViewMax], commitLiveBrightness);
  $("btnAutoRange").onclick = () => autoRangeSpec(true, true);

  const btnBp = $("btnBandplan");
  if (btnBp) {
    btnBp.onclick = () => {
      state.bandplanEnabled = !state.bandplanEnabled;
      btnBp.classList.toggle("active", state.bandplanEnabled);
      if (state.latestSpecU8) drawSpectrumOverlay();
      saveUiSettings({ bandplan_enabled: state.bandplanEnabled });
    };
  }

  const healthWrap = $("liveHealthWrap");
  if (healthWrap) {
    healthWrap.addEventListener("mouseenter", () => {
      liveHealthHovered = true;
      if (state.signalHealth) updateLiveSignalHealth(state.signalHealth, true);
    });
    healthWrap.addEventListener("mouseleave", () => {
      liveHealthHovered = false;
    });
  }

  let sqlSaveTimer = null;
  function commitSquelchVal(val) {
    const v = Math.max(-110, Math.min(-15, Math.round(Number(val) || -62)));
    state.last_sql_val = v;
    state.squelch_db = v;
    $("inpSql").value = String(v);
    $("inpSql").style.opacity = "1";
    $("btnSqlToggle").textContent = "静噪 开";
    $("btnSqlToggle").classList.add("active");
    updateSMeter();
    clearTimeout(sqlSaveTimer);
    sqlSaveTimer = setTimeout(async () => {
      try { appHooks.applyState(await api("/api/audio", { squelch_db: v })); }
      catch (err) { toast(err.message); }
    }, 60);
  }
  $("btnSqlToggle").onclick = async () => {
    const off = state.squelch_db === null || state.squelch_db === undefined;
    try { appHooks.applyState(await api("/api/audio", { squelch_db: off ? state.last_sql_val : null })); } catch (e) { toast(e.message); }
  };
  attachSteppableNumInput($("inpSql"), { min: -110, max: -15, step: 2, fineStep: 1, onCommit: commitSquelchVal });

  async function addCurrentBookmark() {
    const defName = `${(state.tuned_hz / 1e6).toFixed(2)}M ${state.mode}`;
    const name = prompt("给当前频率起个名字：", defName); if (name === null) return;
    try {
      renderBookmarks((await api("/api/bookmarks", { action: "add", name: name.trim() || defName, freq_hz: state.tuned_hz, mode: state.mode, bandwidth_hz: state.bandwidth_hz })).bookmarks);
      toast("已添加到收藏");
    } catch (e) { toast(e.message); }
  }
  $("btnAddBm").onclick = addCurrentBookmark;
  $("btnAddBmInner").onclick = addCurrentBookmark;
}

function initBandScannerModal() {
  attachSteppableNumInput($("scanStart"), { min: 0.5, max: 1766, step: 1, fineStep: 0.1, decimals: 2, onCommit: (v) => saveUiSettings({ scan_start: String(v) }) });
  attachSteppableNumInput($("scanEnd"), { min: 0.5, max: 1766, step: 1, fineStep: 0.1, decimals: 2, onCommit: (v) => saveUiSettings({ scan_end: String(v) }) });
  attachSteppableNumInput($("scanStep"), { min: 1, max: 1000, step: 10, fineStep: 1, onCommit: (v) => saveUiSettings({ scan_step_khz: v }) });
  attachSteppableNumInput($("scanSnr"), { min: 3, max: 30, step: 1, fineStep: 1, onCommit: (v) => saveUiSettings({ scan_snr: v }) });

  let lastScanStations = [];
  let scanSortBy = "snr";

  function renderScanResults() {
    const listEl = $("scanResults");
    listEl.innerHTML = "";
    const sortWrap = $("scanSortToggle");
    if (sortWrap) {
      sortWrap.style.display = lastScanStations.length > 1 ? "inline-flex" : "none";
      sortWrap.querySelectorAll("button[data-sort]").forEach((b) => {
        b.classList.toggle("active", b.dataset.sort === scanSortBy);
      });
    }
    const sorted = [...lastScanStations].sort((a, b) => (
      scanSortBy === "freq"
        ? (a.freq_hz - b.freq_hz)
        : ((b.snr_db - a.snr_db) || (a.freq_hz - b.freq_hz))
    ));
    sorted.forEach((st) => {
      const row = document.createElement("div"); row.className = "scan-row";
      row.innerHTML = `<span style="color:var(--amber);font-weight:700">${(st.freq_hz / 1e6).toFixed(3)} MHz</span><div class="snr-bar"><div class="snr-fill" style="width:${Math.min(100, Math.max(8, (st.snr_db / 35) * 100))}%"></div></div><span style="color:var(--green)">+${st.snr_db.toFixed(1)} dB</span><button style="padding:2px 7px;font-size:11px;">+收藏</button>`;
      row.onclick = async (ev) => {
        try {
          if (ev.target.tagName === "BUTTON") {
            renderBookmarks((await api("/api/bookmarks", { action: "add", name: `${(st.freq_hz / 1e6).toFixed(2)}M`, freq_hz: st.freq_hz, mode: state.mode, bandwidth_hz: state.bandwidth_hz })).bookmarks);
            toast("已收藏该台"); return;
          }
          appHooks.applyState(await api("/api/tune", { freq_hz: st.freq_hz, recenter: true }));
          $("scanModal").classList.remove("open"); appHooks.switchPage("live");
        } catch (e) { toast(e.message); }
      };
      listEl.appendChild(row);
    });
  }

  $("scanSortToggle").querySelectorAll("button[data-sort]").forEach((btn) => {
    btn.onclick = () => {
      scanSortBy = btn.dataset.sort === "freq" ? "freq" : "snr";
      renderScanResults();
    };
  });

  bindModal("scanModal", "btnScanModal", "btnCloseScan");
  bindModal("helpModal", "btnHelp", "btnCloseHelp");
  $("btnRunScan").onclick = async () => {
    $("btnRunScan").disabled = true; $("scanStatus").textContent = "正在扫描频段...";
    lastScanStations = []; renderScanResults();
    try {
      const res = await api("/api/scan", {
        start_text: $("scanStart").value, end_text: $("scanEnd").value,
        step_hz: Math.round(Number($("scanStep").value) * 1000), snr_db: Number($("scanSnr").value) || 7,
      });
      lastScanStations = res.stations || [];
      $("scanStatus").textContent = `扫描完成，发现 ${res.count} 个活跃信号：`;
      renderScanResults();
    } catch (e) { $("scanStatus").textContent = `扫描出错: ${e.message}`; }
    finally { $("btnRunScan").disabled = false; }
  };
}

export function initLive() {
  wrap = $("canvasWrap");
  specCanvas = $("specCanvas");
  wfCanvas = $("wfCanvas");
  sCtx = specCanvas.getContext("2d");
  wCtx = wfCanvas.getContext("2d");
  resizeCanvases();

  initLiveDrawers();
  initLiveWaterfallInteraction();
  initLiveRecordingControls();
  initLiveTunerControls();
  initBandScannerModal();
}
