/**
 * Page 3: Global 2D Time x Frequency Session Replay Studio
 * - Recording library (.wav + .sdrraw)
 * - 2D zoomable (1x~256x) & right-drag pannable microscope waterfall (on-demand HD FFT up to 65536)
 * - Top-3 RF band quick-focus chips + smart box-selection convergence validation
 * - Offline raw-IQ re-demodulation with unified topbar AI denoise
 */

import { syncAudioRouting } from "./audio.js";
import {
  ICON_VOL_OFF, ICON_VOL_ON, buildAudioAiTipHtml, buildAudioDownloadHtml, escapeHtml, fmtCompactHz, fmtMediaTime, parseHzInput,
} from "./format.js";
import {
  adaptiveStepDelta, attachBrightnessPair, attachSteppableHzInput, attachSteppableInput,
  attachSteppableZoomInput, bindModal,
} from "./inputs.js";
import {
  CMAP, clampBrightnessRange, decodeSpecU8, getMonoFont, getPassbandEdges, pickTickStep,
} from "./spectrum.js";
import { $, api, getAiDenoisePayload, getModeBwBounds, state, toast } from "./state.js";
import { handleAiActionError } from "./topbar.js";

const REP_AXIS_H = 18;
const REP_LEFT_PAD = 44;
const REP_MAX_ZOOM = 256.0;
const REPLAY_PAGE_SIZE = 10;
let replayOffset = 0;

let activeReplaySession = null;
let replayGroups = [];
let repOverviewTile = null;
let repDetailTile = null;
let repSpecTimer = null;
let repSpecAbort = null;
let repSpecSeq = 0;

let repGlobalF0 = 98e6, repGlobalF1 = 102e6, repGlobalDur = 10.0;
let repViewF0 = 98e6, repViewF1 = 102e6, repViewT0 = 0.0, repViewT1 = 10.0;
let repDbMin = -98, repDbMax = -25;
let repSel = { t0: 0, t1: 5, freqHz: 100e6, valid: true, groupIdx: 0 };
let repDraftBox = null;
let repSeeking = false;

export function hasActiveReplay() {
  return !!activeReplaySession;
}

function clearReplayTiles() {
  if (repSpecTimer) { clearTimeout(repSpecTimer); repSpecTimer = null; }
  if (repSpecAbort) { repSpecAbort.abort(); repSpecAbort = null; }
  repSpecSeq += 1;
  repOverviewTile = null;
  repDetailTile = null;
}

function buildReplayGroups(session) {
  const groups = [];
  if (session.segments && session.segments.length) {
    const isFull = !session.iq_mode || session.iq_mode === "full_span";
    session.segments.forEach((seg) => {
      const c = isFull ? seg.center_hz : (seg.rec_center_hz ?? seg.tuned_hz);
      const sr = isFull ? (seg.iq_sample_rate || seg.sample_rate_hz) : (seg.iq_sample_rate || seg.sample_rate_hz);
      const last = groups[groups.length - 1];
      if (last && last.center_hz === c && last.sr === sr) {
        last.t_end = Math.max(last.t_end, seg.t_end);
      } else {
        groups.push({ idx: groups.length, center_hz: c, sr, f_min: c - sr / 2, f_max: c + sr / 2, t_start: seg.t_start, t_end: seg.t_end });
      }
    });
    if (groups.length && session.duration_sec > groups[groups.length - 1].t_end) {
      groups[groups.length - 1].t_end = session.duration_sec;
    }
  }
  return groups;
}

function initReplayGlobalBounds(autoRange = false) {
  if (!replayGroups.length) return;
  repGlobalDur = Math.max(0.2, activeReplaySession?.duration_sec || replayGroups[replayGroups.length - 1].t_end);
  repGlobalF0 = Math.min(...replayGroups.map((g) => g.f_min));
  repGlobalF1 = Math.max(...replayGroups.map((g) => g.f_max));
  if (repGlobalF1 <= repGlobalF0) { repGlobalF0 -= 1.2e6; repGlobalF1 += 1.2e6; }
  resetReplayViewport(autoRange);
}

function resetReplayViewport(autoRange = false) {
  repViewF0 = repGlobalF0; repViewF1 = repGlobalF1;
  repViewT0 = 0.0; repViewT1 = repGlobalDur;
  repDetailTile = null;
  updateRepZoomUI();
  renderReplayWaterfall();
  const hasMatchingOverview = repOverviewTile && activeReplaySession && repOverviewTile.sid === activeReplaySession.id;
  if (!hasMatchingOverview) {
    scheduleReplaySpectrogram({ immediate: true, autoRange, isOverview: true });
  }
}

function getRepMinSpanF() {
  const gSpan = Math.max(1000, repGlobalF1 - repGlobalF0);
  return Math.max(1000, Math.min(10000, gSpan / REP_MAX_ZOOM));
}

function clampReplayViewport() {
  const spanF = Math.min(repGlobalF1 - repGlobalF0, Math.max(getRepMinSpanF(), repViewF1 - repViewF0));
  const spanT = Math.min(repGlobalDur, Math.max(0.25, repViewT1 - repViewT0));
  if (repViewF0 < repGlobalF0) { repViewF0 = repGlobalF0; repViewF1 = repViewF0 + spanF; }
  if (repViewF1 > repGlobalF1) { repViewF1 = repGlobalF1; repViewF0 = repViewF1 - spanF; }
  if (repViewT0 < 0) { repViewT0 = 0; repViewT1 = spanT; }
  if (repViewT1 > repGlobalDur) { repViewT1 = repGlobalDur; repViewT0 = repViewT1 - spanT; }
}

function getRepZoomFactor() {
  const gSpan = Math.max(1, repGlobalF1 - repGlobalF0);
  return Math.max(1.0, gSpan / Math.max(1, repViewF1 - repViewF0));
}

function updateRepZoomUI() {
  const z = getRepZoomFactor();
  const spF = repViewF1 - repViewF0;
  if (document.activeElement !== $("inpRepZoom")) $("inpRepZoom").value = z.toFixed(1);
  const spanTxt = spF >= 1e6 ? `${(spF / 1e6).toFixed(2)} MHz` : `${(spF / 1e3).toFixed(1)} kHz`;
  const activeTile = repDetailTile || repOverviewTile;
  const fftTxt = activeTile && activeTile.fftSize
    ? ` · FFT ${activeTile.fftSize} / RBW ${activeTile.rbwHz >= 1000 ? `${(activeTile.rbwHz / 1000).toFixed(1)}kHz` : `${activeTile.rbwHz.toFixed(0)}Hz`}`
    : "";
  $("inpRepZoom").title = `无损显微缩放 (1× ~ ${REP_MAX_ZOOM}×，当前视宽 ${spanTxt}${fftTxt})：支持直接输入、滚轮或↑/↓键调整 (Shift微调0.1×，双击恢复1×)`;
}

function zoomReplayAt(newZ, anchorF = null, anchorT = null) {
  const z = Math.max(1.0, Math.min(REP_MAX_ZOOM, newZ));
  if (z < 1.03) { resetReplayViewport(); return; }
  const oldSpanF = repViewF1 - repViewF0, oldSpanT = repViewT1 - repViewT0;
  const af = anchorF !== null ? anchorF : (repSel.freqHz || (repViewF0 + oldSpanF / 2));
  const at = anchorT !== null ? anchorT : ((repSel.t0 + repSel.t1) / 2 || (repViewT0 + oldSpanT / 2));
  const fracF = Math.max(0, Math.min(1, (af - repViewF0) / Math.max(1, oldSpanF)));
  const fracT = Math.max(0, Math.min(1, (at - repViewT0) / Math.max(0.01, oldSpanT)));

  const newSpanF = Math.max(getRepMinSpanF(), (repGlobalF1 - repGlobalF0) / z);
  const tz = Math.min(z, 12.0);
  const newSpanT = Math.max(0.5, repGlobalDur / tz);

  repViewF0 = af - fracF * newSpanF; repViewF1 = repViewF0 + newSpanF;
  repViewT0 = at - fracT * newSpanT; repViewT1 = repViewT0 + newSpanT;
  clampReplayViewport();
  updateRepZoomUI();
  renderReplayWaterfall();
  scheduleReplaySpectrogram({ delayMs: 95 });
}

function findSegmentAtTime(t) {
  const segs = activeReplaySession?.segments || [];
  for (const seg of segs) if (t >= seg.t_start && t <= seg.t_end + 0.05) return seg;
  return segs[0] || null;
}

function syncRedemodInputsFromSel(seg = null, overrideBwHz = null) {
  $("rdStart").value = repSel.t0.toFixed(1);
  $("rdEnd").value = repSel.t1.toFixed(1);
  $("rdFreq").value = (repSel.freqHz / 1e6).toFixed(4);
  if (overrideBwHz !== null) {
    $("rdBw").value = fmtCompactHz(overrideBwHz);
  } else if (seg) {
    $("rdMode").value = seg.mode || "NFM";
    $("rdBw").value = fmtCompactHz(seg.bandwidth_hz || 12500);
  }
}

function focusReplayGroup(idx, jumpAudio = true) {
  const g = replayGroups[idx]; if (!g) return;
  repViewF0 = g.f_min; repViewF1 = g.f_max;
  const padT = Math.min(1.0, Math.max(0.2, (g.t_end - g.t_start) * 0.08));
  repViewT0 = Math.max(0, g.t_start - padT);
  repViewT1 = Math.min(repGlobalDur, g.t_end + padT);
  clampReplayViewport();
  document.querySelectorAll(".rf-group-chip").forEach((el) => el.classList.toggle("active", el.dataset.groupIdx === String(idx)));
  const seg = findSegmentAtTime((g.t_start + g.t_end) * 0.5) || findSegmentAtTime(g.t_start);
  repSel = {
    t0: g.t_start,
    t1: Math.min(g.t_end, g.t_start + 15),
    freqHz: seg ? seg.tuned_hz : g.center_hz,
    valid: true,
    groupIdx: idx,
  };
  syncRedemodInputsFromSel(seg);
  if (jumpAudio) $("repAudio").currentTime = g.t_start;
  updateRepZoomUI();
  renderReplayWaterfall();
  scheduleReplaySpectrogram({ immediate: true });
}

function validateAndConvergeSelection(rawT0, rawT1, rawF0, rawF1) {
  const t0 = Math.min(rawT0, rawT1), t1 = Math.max(rawT0, rawT1);
  const f0 = Math.min(rawF0, rawF1), f1 = Math.max(rawF0, rawF1);
  const fMid = (f0 + f1) * 0.5;

  const hitGroups = replayGroups.filter((g) => g.t_end > t0 + 0.02 && g.t_start < t1 - 0.02);
  if (hitGroups.length === 0) return { ok: false, reason: "black", msg: "选区不合法：所选时间落在空白未录制区" };
  if (hitGroups.length > 1) return { ok: false, reason: "cross_band", msg: "不允许跨频段选区：跨越多个不同中心频率会导致声音不连贯，请在单个连续频段内选择" };
  const g = hitGroups[0];
  const gLo = g.center_hz - g.sr * 0.48, gHi = g.center_hz + g.sr * 0.48;
  if (f1 < gLo || f0 > gHi) {
    return { ok: false, reason: "black", msg: `选区不合法：所选频率落在空白黑区（该时段有效范围 ${(gLo / 1e6).toFixed(3)} ~ ${(gHi / 1e6).toFixed(3)} MHz）` };
  }

  const ct0 = Math.max(g.t_start, t0);
  const ct1 = Math.min(g.t_end, t1);
  if (ct1 - ct0 < 0.08) return { ok: false, reason: "black", msg: "选区有效时长过短，请在有频谱信号的区域内框选" };
  const overlapF0 = Math.max(gLo, f0), overlapF1 = Math.min(gHi, f1);
  const cf = Math.max(gLo, Math.min(gHi, overlapF0 <= overlapF1 ? (overlapF0 + overlapF1) * 0.5 : fMid));
  const bwHz = overlapF0 <= overlapF1 ? (overlapF1 - overlapF0) : 0;
  const converged = (ct0 > t0 + 0.05) || (ct1 < t1 - 0.05) || (f0 < gLo - 1000) || (f1 > gHi + 1000) || (Math.abs(cf - fMid) > 1000);
  return { ok: true, group: g, t0: ct0, t1: ct1, f0: overlapF0, f1: overlapF1, bwHz, freqHz: cf, converged };
}

function repXToFreq(x, w) { return repViewF0 + ((x - REP_LEFT_PAD) / Math.max(1, w - REP_LEFT_PAD)) * (repViewF1 - repViewF0); }
function repFreqToX(hz, w) { return REP_LEFT_PAD + ((hz - repViewF0) / Math.max(1, repViewF1 - repViewF0)) * Math.max(1, w - REP_LEFT_PAD); }
function repYToTime(y, h) {
  const plotH = Math.max(1, h - REP_AXIS_H);
  return repViewT0 + Math.max(0, Math.min(1, y / plotH)) * Math.max(0.05, repViewT1 - repViewT0);
}
function repTimeToY(t, h) {
  const plotH = Math.max(1, h - REP_AXIS_H);
  return ((t - repViewT0) / Math.max(0.05, repViewT1 - repViewT0)) * plotH;
}

function ensureTileColoredCanvas(tile) {
  if (!tile || !tile.u8) return null;
  if (tile.canvas && tile.coloredMin === repDbMin && tile.coloredMax === repDbMax) {
    return tile.canvas;
  }
  const canvas = tile.canvas || document.createElement("canvas");
  if (canvas.width !== tile.cols || canvas.height !== tile.rows) {
    canvas.width = tile.cols;
    canvas.height = tile.rows;
  }
  const tCtx = canvas.getContext("2d");
  const img = tCtx.createImageData(tile.cols, tile.rows);
  const d = img.data;
  const u8 = tile.u8;
  const spanDb = Math.max(1, tile.dbMax - tile.dbMin);
  const lo = 1 + ((repDbMin - tile.dbMin) / spanDb) * 254;
  const hi = Math.max(lo + 8, 1 + ((repDbMax - tile.dbMin) / spanDb) * 254);
  const invSpan = 255 / (hi - lo);

  for (let i = 0, n = u8.length; i < n; i++) {
    const v = u8[i];
    const off = i * 4;
    if (v === 0) {
      d[off] = 5; d[off + 1] = 7; d[off + 2] = 11; d[off + 3] = 255;
    } else {
      let c = Math.floor((v - lo) * invSpan);
      if (c < 0) c = 0;
      else if (c > 255) c = 255;
      const ci = c * 4;
      d[off] = CMAP[ci]; d[off + 1] = CMAP[ci + 1]; d[off + 2] = CMAP[ci + 2]; d[off + 3] = 255;
    }
  }
  tCtx.putImageData(img, 0, 0);
  tile.canvas = canvas;
  tile.coloredMin = repDbMin;
  tile.coloredMax = repDbMax;
  return canvas;
}

function drawProjectedTile(ctx, tile, plotW, plotH) {
  if (!tile || !activeReplaySession || tile.sid !== activeReplaySession.id) return;
  const canvas = ensureTileColoredCanvas(tile);
  if (!canvas) return;
  const viewSpanF = Math.max(1, repViewF1 - repViewF0);
  const viewSpanT = Math.max(0.01, repViewT1 - repViewT0);
  const dx = REP_LEFT_PAD + ((tile.f0 - repViewF0) / viewSpanF) * plotW;
  const dy = ((tile.t0 - repViewT0) / viewSpanT) * plotH;
  const dw = ((tile.f1 - tile.f0) / viewSpanF) * plotW;
  const dh = ((tile.t1 - tile.t0) / viewSpanT) * plotH;
  if (dw <= 0.5 || dh <= 0.5) return;
  ctx.drawImage(canvas, dx, dy, dw, dh);
}

function scheduleReplaySpectrogram({ immediate = false, delayMs = 100, autoRange = false, isOverview = false } = {}) {
  if (!activeReplaySession) return;
  if (repSpecTimer) { clearTimeout(repSpecTimer); repSpecTimer = null; }
  const run = () => {
    repSpecTimer = null;
    fetchReplaySpectrogram({ autoRange, isOverview });
  };
  if (immediate) run();
  else repSpecTimer = setTimeout(run, delayMs);
}

async function fetchReplaySpectrogram({ autoRange = false, isOverview = false } = {}) {
  if (!activeReplaySession) return;
  const wrapEl = $("repWfWrap");
  const r = wrapEl ? wrapEl.getBoundingClientRect() : null;
  if (!r || r.width < 20 || r.height < 20) return;

  const sid = activeReplaySession.id;
  const plotW = Math.max(128, Math.min(1400, Math.floor(r.width - REP_LEFT_PAD)));
  const plotH = Math.max(64, Math.min(400, Math.floor(r.height - REP_AXIS_H)));
  const t0 = repViewT0, t1 = repViewT1, f0 = repViewF0, f1 = repViewF1;

  if (repSpecAbort) repSpecAbort.abort();
  const controller = new AbortController();
  repSpecAbort = controller;
  const seq = ++repSpecSeq;

  try {
    const qs = new URLSearchParams({
      id: String(sid),
      t0: t0.toFixed(4),
      t1: t1.toFixed(4),
      f0: String(Math.round(f0)),
      f1: String(Math.round(f1)),
      w: String(plotW),
      h: String(plotH),
    });
    const resp = await fetch(`/api/recordings/spectrogram?${qs.toString()}`, { signal: controller.signal });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    if (seq !== repSpecSeq || !activeReplaySession || activeReplaySession.id !== sid) return;

    const tile = {
      sid,
      t0: data.t_start,
      t1: data.t_end,
      f0: data.f_start,
      f1: data.f_end,
      rows: data.rows,
      cols: data.cols,
      dbMin: data.db_min ?? -115,
      dbMax: data.db_max ?? -15,
      fftSize: data.fft_size || 0,
      rbwHz: data.rbw_hz || 0,
      u8: data.spec_b64 ? decodeSpecU8(data.spec_b64) : null,
      canvas: null,
      coloredMin: null,
      coloredMax: null,
    };

    const fullCoverage = isOverview || (
      Math.abs(tile.f0 - repGlobalF0) <= 100 && Math.abs(tile.f1 - repGlobalF1) <= 100
      && tile.t0 <= 0.05 && tile.t1 >= repGlobalDur - 0.05
    );
    if (fullCoverage) {
      repOverviewTile = tile;
      repDetailTile = null;
    } else {
      repDetailTile = tile;
    }

    if (autoRange) autoRangeReplay(false);
    else renderReplayWaterfall();
    updateRepZoomUI();
  } catch (e) {
    if (e && e.name === "AbortError") return;
  } finally {
    if (repSpecAbort === controller) repSpecAbort = null;
  }
}

function autoRangeReplay(showToast = true) {
  const tile = repDetailTile || repOverviewTile;
  if (!tile || !tile.u8 || !tile.u8.length) return;
  const spanDb = tile.dbMax - tile.dbMin;
  const step = Math.max(1, Math.floor(tile.u8.length / 8192));
  const samples = [];
  for (let i = 0; i < tile.u8.length; i += step) {
    const v = tile.u8[i];
    if (v > 0) samples.push(v);
  }
  if (!samples.length) return;
  samples.sort((a, b) => a - b);
  const p20 = samples[Math.floor(samples.length * 0.20)] ?? 20;
  const p995 = samples[Math.floor(samples.length * 0.995)] ?? 220;
  const loDb = Math.max(-115, Math.min(-20, Math.floor(tile.dbMin + ((p20 - 1) / 254) * spanDb - 4)));
  const hiDb = Math.min(0, Math.max(loDb + 20, Math.ceil(tile.dbMin + ((p995 - 1) / 254) * spanDb + 6)));
  repDbMin = loDb;
  repDbMax = hiDb;
  $("inpRepDbMin").value = String(repDbMin);
  $("inpRepDbMax").value = String(repDbMax);
  renderReplayWaterfall();
  if (showToast) toast(`复现亮度已适配: ${repDbMin} ~ ${repDbMax} dB`);
}

function commitReplayBrightness(minVal, maxVal) {
  const [lo, hi] = clampBrightnessRange(minVal, maxVal);
  repDbMin = lo;
  repDbMax = hi;
  $("inpRepDbMin").value = String(lo);
  $("inpRepDbMax").value = String(hi);
  if (activeReplaySession) renderReplayWaterfall();
}

export function renderReplayWaterfall() {
  const wrapEl = $("repWfWrap"), r = wrapEl.getBoundingClientRect();
  if (r.width < 20 || r.height < 20 || !activeReplaySession) return;
  const w = Math.floor(r.width), h = Math.floor(r.height);
  const plotW = Math.max(10, w - REP_LEFT_PAD), plotH = Math.max(10, h - REP_AXIS_H);
  const c = $("repWfCanvas"), ov = $("repWfOverlay");
  const sizeChanged = c.width !== w || c.height !== h;
  if (sizeChanged) { c.width = w; c.height = h; }
  if (ov.width !== w || ov.height !== h) { ov.width = w; ov.height = h; }
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#05070b"; ctx.fillRect(0, 0, w, h);

  ctx.save();
  ctx.beginPath();
  ctx.rect(REP_LEFT_PAD, 0, plotW, plotH);
  ctx.clip();
  ctx.imageSmoothingEnabled = false;
  drawProjectedTile(ctx, repOverviewTile, plotW, plotH);
  drawProjectedTile(ctx, repDetailTile, plotW, plotH);
  ctx.restore();

  if (!repOverviewTile && !repDetailTile && !repSpecTimer && !repSpecAbort) {
    scheduleReplaySpectrogram({ immediate: true, autoRange: true, isOverview: getRepZoomFactor() < 1.03 });
  } else if (sizeChanged && (repOverviewTile || repDetailTile)) {
    scheduleReplaySpectrogram({ delayMs: 140 });
  }

  ctx.fillStyle = "#0b1018";
  ctx.fillRect(0, 0, REP_LEFT_PAD, h);
  ctx.fillRect(0, plotH, w, REP_AXIS_H);
  ctx.font = getMonoFont(10);
  ctx.fillStyle = "#94a3b8";
  const durV = Math.max(0.1, repViewT1 - repViewT0);
  const tSteps = Math.max(3, Math.floor(plotH / 38));
  for (let i = 0; i <= tSteps; i++) {
    const t = repViewT0 + (i / tSteps) * durV;
    const y = (i / tSteps) * plotH;
    ctx.fillText(`${t.toFixed(1)}s`, 4, Math.min(plotH - 3, Math.max(10, y + 3)));
  }
  const viewSpanF = repViewF1 - repViewF0;
  const tick = pickTickStep(viewSpanF, plotW);
  const dec = tick < 1000 ? 5 : (tick < 10000 ? 4 : (tick < 100000 ? 3 : 2));
  for (let f = Math.ceil(repViewF0 / tick) * tick; f <= repViewF1; f += tick) {
    const x = repFreqToX(f, w);
    const lbl = (f / 1e6).toFixed(dec);
    ctx.fillText(lbl, Math.max(REP_LEFT_PAD + 2, x - lbl.length * 3), h - 4);
  }
  drawReplayOverlay($("repAudio").currentTime || 0);
}

function drawReplayOverlay(t) {
  const ov = $("repWfOverlay");
  const w = ov.width, h = ov.height;
  if (!w || !h || !activeReplaySession) return;
  const plotH = Math.max(1, h - REP_AXIS_H);
  const ctx = ov.getContext("2d");
  ctx.clearRect(0, 0, w, h);

  ctx.font = getMonoFont(10);
  replayGroups.forEach((g, idx) => {
    const bx1 = Math.max(REP_LEFT_PAD, repFreqToX(g.f_min, w));
    const bx2 = Math.min(w, repFreqToX(g.f_max, w));
    const by1 = Math.max(0, repTimeToY(g.t_start, h));
    const by2 = Math.min(plotH, repTimeToY(g.t_end, h));
    if (bx2 <= REP_LEFT_PAD || bx1 >= w || by2 <= 0 || by1 >= plotH) return;
    ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
    ctx.lineWidth = 1;
    ctx.strokeRect(bx1, by1, Math.max(2, bx2 - bx1), Math.max(2, by2 - by1));
    if (by2 - by1 >= 14 && bx2 - bx1 >= 24) {
      ctx.fillStyle = "rgba(56, 189, 248, 0.85)";
      const cDec = g.sr < 500_000 ? 4 : 2;
      ctx.fillText(`#${idx + 1} ${(g.center_hz / 1e6).toFixed(cDec)}M (${fmtCompactHz(g.sr)})`, bx1 + 4, by1 + 11);
    }
  });

  const bwHz = parseHzInput($("rdBw").value) || 12500;
  const mode = $("rdMode").value;
  if (repDraftBox) {
    const dx1 = Math.max(REP_LEFT_PAD, repFreqToX(Math.min(repDraftBox.f0, repDraftBox.f1), w));
    const dx2 = Math.min(w, repFreqToX(Math.max(repDraftBox.f0, repDraftBox.f1), w));
    const dy1 = Math.max(0, Math.min(plotH, repTimeToY(Math.min(repDraftBox.t0, repDraftBox.t1), h)));
    const dy2 = Math.max(0, Math.min(plotH, repTimeToY(Math.max(repDraftBox.t0, repDraftBox.t1), h)));
    ctx.fillStyle = repDraftBox.valid ? "rgba(34, 197, 94, 0.22)" : "rgba(239, 68, 68, 0.26)";
    ctx.strokeStyle = repDraftBox.valid ? "#22c55e" : "#ef4444";
    ctx.lineWidth = 1.6;
    ctx.fillRect(dx1, dy1, Math.max(4, dx2 - dx1), Math.max(4, dy2 - dy1));
    ctx.strokeRect(dx1, dy1, Math.max(4, dx2 - dx1), Math.max(4, dy2 - dy1));
    const draftBw = Math.abs(repDraftBox.f1 - repDraftBox.f0);
    const draftDt = Math.abs(repDraftBox.t1 - repDraftBox.t0);
    if (draftBw >= 300 || draftDt >= 0.2) {
      const lbl = `${draftBw >= 300 ? "BW " + fmtCompactHz(Math.min(300000, Math.round(draftBw))) + " · " : ""}${draftDt.toFixed(1)}s`;
      const lx = Math.min(w - lbl.length * 6.5 - 8, Math.max(REP_LEFT_PAD + 4, dx1 + 4));
      const ly = Math.max(12, dy1 - 4);
      ctx.fillStyle = "rgba(11, 15, 20, 0.85)";
      ctx.fillRect(lx - 3, ly - 10, lbl.length * 6.2 + 6, 13);
      ctx.fillStyle = repDraftBox.valid ? "#86efac" : "#fca5a5";
      ctx.fillText(lbl, lx, ly);
    }
  } else if (repSel.valid) {
    const [fL, fR] = getPassbandEdges(repSel.freqHz, bwHz, mode);
    const x1 = Math.max(REP_LEFT_PAD, repFreqToX(fL, w));
    const x2 = Math.min(w, repFreqToX(fR, w));
    const y1 = Math.max(0, Math.min(plotH, repTimeToY(repSel.t0, h)));
    const y2 = Math.max(0, Math.min(plotH, repTimeToY(repSel.t1, h)));
    const fx = repFreqToX(repSel.freqHz, w);
    ctx.fillStyle = "rgba(245, 158, 11, 0.24)";
    ctx.fillRect(x1, Math.min(y1, y2), Math.max(4, x2 - x1), Math.max(6, Math.abs(y2 - y1)));
    ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 1.5;
    ctx.strokeRect(x1, Math.min(y1, y2), Math.max(4, x2 - x1), Math.max(6, Math.abs(y2 - y1)));
    if (fx >= REP_LEFT_PAD && fx <= w) {
      ctx.strokeStyle = "rgba(245, 158, 11, 0.85)"; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(fx, Math.min(y1, y2)); ctx.lineTo(fx, Math.max(y1, y2)); ctx.stroke(); ctx.setLineDash([]);
    }
  }

  if (t >= repViewT0 - 0.1 && t <= repViewT1 + 0.1) {
    const py = Math.max(0, Math.min(plotH - 1, repTimeToY(t, h)));
    ctx.strokeStyle = "rgba(239, 68, 68, 0.9)"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(REP_LEFT_PAD, py); ctx.lineTo(w, py); ctx.stroke();
  }
}

function syncRepPlayerUI() {
  const aud = $("repAudio");
  const dur = (Number.isFinite(aud.duration) && aud.duration > 0) ? aud.duration : (activeReplaySession?.duration_sec || 0);
  const cur = aud.currentTime || 0;
  $("btnRepPlay").textContent = aud.paused ? "▶" : "⏸";
  $("btnRepPlay").classList.toggle("active", !aud.paused);
  $("repTimeTxt").textContent = `${fmtMediaTime(cur)} / ${fmtMediaTime(dur)}`;
  if (!repSeeking && dur > 0) {
    $("rngRepSeek").value = String(Math.max(0, Math.min(1000, Math.round((cur / dur) * 1000))));
  }
  const localMuted = aud.dataset.localMuted === "1";
  $("btnRepMute").innerHTML = localMuted ? ICON_VOL_OFF : ICON_VOL_ON;
  $("btnRepMute").classList.toggle("danger", localMuted);
}

function fmtSessionIqTag(s) {
  if (!s || s.iq_mode === "full_span") return "全视宽 cu8";
  const segSr = s.segments && s.segments.length ? s.segments[0].iq_sample_rate : null;
  if (segSr) return `${fmtCompactHz(segSr)} ci16`;
  const m = String(s.iq_mode || "").match(/^vfo_(.+)$/);
  return m ? `${m[1]} ci16` : "窄带 ci16";
}

function updateReplayHud(t) {
  if (!activeReplaySession) return;
  const seg = findSegmentAtTime(t);
  if (seg) $("repHud").textContent = `t=${t.toFixed(1)}s · ${(seg.tuned_hz / 1e6).toFixed(4)}M · ${seg.mode} · BW ${fmtCompactHz(seg.bandwidth_hz)}`;
  syncRepPlayerUI();
  drawReplayOverlay(t);
}

function renderRedemodAudioHtml(res, autoplay = false) {
  if (!res || !res.audio_url) return "";
  const labelHtml = (res.freq_hz && res.mode)
    ? `<span style="color:var(--green);font-family:var(--mono);font-size:11px;">${(res.freq_hz / 1e6).toFixed(4)}M ${escapeHtml(res.mode)}${res.duration_sec !== undefined ? ` (${res.duration_sec}s)` : ""}</span>`
    : "";
  return `
    ${labelHtml}
    <audio controls${autoplay ? " autoplay" : ""} src="${escapeHtml(res.audio_url)}" style="height:28px;max-width:250px;"></audio>
    ${buildAudioAiTipHtml(res)}
    ${buildAudioDownloadHtml(res)}
  `;
}

async function openReplaySession(sid) {
  try {
    clearReplayTiles();
    const res = await api(`/api/recordings/${encodeURIComponent(sid)}`);
    activeReplaySession = res.session;
    $("replayEmpty").style.display = "none"; $("replayDetail").style.display = "flex";
    const s = activeReplaySession;
    const dispNo = s.display_no ?? s.id;
    $("repTitle").textContent = `#${dispNo} · ${s.created_at} (${s.duration_sec}s)`;
    $("repDlWav").href = s.wav_url; $("repDlRaw").href = s.raw_url;
    $("repAudio").src = s.wav_url;
    $("rdAudioWrap").innerHTML = renderRedemodAudioHtml(s.preview, false);
    syncAudioRouting();

    replayGroups = buildReplayGroups(s);
    $("repMetaTags").innerHTML = `<span class="tag ok">${replayGroups.length} 频段</span><span class="tag purple">${fmtSessionIqTag(s)}</span>`;
    const gb = $("repGroupBar"); gb.innerHTML = "";
    const allChip = document.createElement("span");
    allChip.className = "rf-group-chip active";
    allChip.dataset.groupIdx = "all";
    allChip.textContent = "全局 1× (完整时间)";
    allChip.onclick = () => {
      document.querySelectorAll(".rf-group-chip").forEach((c) => c.classList.remove("active"));
      allChip.classList.add("active");
      resetReplayViewport(false);
    };
    gb.appendChild(allChip);

    const topGroups = [...replayGroups]
      .sort((a, b) => (b.t_end - b.t_start) - (a.t_end - a.t_start))
      .slice(0, 3);
    topGroups.forEach((g) => {
      const idx = g.idx;
      const chip = document.createElement("span");
      chip.className = "rf-group-chip";
      chip.dataset.groupIdx = String(idx);
      chip.textContent = `频段${idx + 1}: ${(g.center_hz / 1e6).toFixed(3)}M (${g.t_start.toFixed(1)}~${g.t_end.toFixed(1)}s)`;
      chip.onclick = () => {
        document.querySelectorAll(".rf-group-chip").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        focusReplayGroup(idx, true);
      };
      gb.appendChild(chip);
    });

    if (replayGroups.length) {
      const g0 = replayGroups[0];
      const seg0 = findSegmentAtTime(g0.t_start);
      repSel = { t0: g0.t_start, t1: Math.min(g0.t_end, g0.t_start + 15), freqHz: seg0 ? seg0.tuned_hz : g0.center_hz, valid: true, groupIdx: 0 };
      syncRedemodInputsFromSel(seg0);
    }
    initReplayGlobalBounds(true);
    updateReplayHud(0);
    document.querySelectorAll(".session-item").forEach((el) => el.classList.toggle("selected", el.dataset.sid === String(s.id)));
  } catch (e) { toast(e.message); }
}

function updateReplayPager(info) {
  const el = $("sessionPager");
  if (!el) return;
  const total = Number(info.total || 0);
  if (total <= 0) {
    el.style.display = "none";
    el.innerHTML = "";
    return;
  }
  const limit = Math.max(1, Number(info.limit || REPLAY_PAGE_SIZE));
  const offset = Math.max(0, Number(info.offset || 0));
  const pages = Math.max(1, Math.ceil(total / limit));
  const page = Math.min(pages, Math.floor(offset / limit) + 1);
  el.style.display = "flex";
  el.innerHTML = `
    <button data-pg="prev" ${offset <= 0 ? "disabled" : ""}>‹ 上一页</button>
    <span>第 ${page} / ${pages} 页 · 共 ${total} 条</span>
    <button data-pg="next" ${!info.has_more ? "disabled" : ""}>下一页 ›</button>
  `;
  const prev = el.querySelector("[data-pg='prev']");
  const next = el.querySelector("[data-pg='next']");
  if (prev) prev.onclick = () => {
    replayOffset = Math.max(0, offset - limit);
    loadSessionsList();
  };
  if (next) next.onclick = () => {
    replayOffset = offset + limit;
    loadSessionsList();
  };
}

export async function loadSessionsList() {
  try {
    const res = await api(`/api/recordings?limit=${REPLAY_PAGE_SIZE}&offset=${replayOffset}`);
    const total = Number(res.total ?? (res.sessions || []).length);
    if (total > 0 && replayOffset >= total) {
      replayOffset = Math.max(0, Math.floor((total - 1) / REPLAY_PAGE_SIZE) * REPLAY_PAGE_SIZE);
      return loadSessionsList();
    }
    if (total <= 0) replayOffset = 0;
    updateReplayPager({ ...res, total });
    const list = $("sessionList"); list.innerHTML = "";
    if (!res.sessions || !res.sessions.length) { list.innerHTML = `<div style="color:var(--muted);font-size:12px;padding:18px;text-align:center;">暂无录制记录。</div>`; return; }
    res.sessions.forEach((s) => {
      const el = document.createElement("div");
      el.dataset.sid = String(s.id);
      el.className = "session-item" + (activeReplaySession && activeReplaySession.id === s.id ? " selected" : "");
      const dispNo = s.display_no ?? s.id;
      const trig = s.trigger_type === "prerecord_only" ? "回溯预录" : (s.trigger_type === "prerecord_continuous" ? "预录+连续" : "手动连续");
      const safeSum = escapeHtml(s.freqs_summary);
      el.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
          <span style="font-family:var(--mono);font-size:12px;font-weight:700;color:var(--amber);">#${dispNo} · ${escapeHtml(s.created_at)}</span>
          <span class="tag purple">${trig} · ${s.duration_sec}s</span>
        </div>
        <div style="font-family:var(--mono);font-size:11px;color:#cbd5e1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${safeSum}">${safeSum}</div>
        <div style="font-family:var(--mono);font-size:10px;color:var(--muted);display:flex;justify-content:space-between;">
          <span>${s.band_count || s.segment_count} 频段 · ${fmtSessionIqTag(s)}</span>
          <span>WAV ${s.wav_mb}M / RAW ${s.raw_mb}M</span>
        </div>
      `;
      el.onclick = () => openReplaySession(s.id);
      list.appendChild(el);
    });
    if (activeReplaySession) {
      const matched = res.sessions.find((s) => s.id === activeReplaySession.id);
      if (matched) {
        activeReplaySession.display_no = matched.display_no;
        $("repTitle").textContent = `#${matched.display_no ?? matched.id} · ${activeReplaySession.created_at} (${activeReplaySession.duration_sec}s)`;
      }
    } else if (res.sessions.length) {
      openReplaySession(res.sessions[0].id);
    }
  } catch (e) { toast(e.message); }
}

function initReplayPlayer() {
  const repAud = $("repAudio");
  repAud.addEventListener("timeupdate", () => updateReplayHud(repAud.currentTime));
  repAud.addEventListener("seeked", () => updateReplayHud(repAud.currentTime));
  repAud.addEventListener("loadedmetadata", syncRepPlayerUI);
  repAud.addEventListener("play", syncRepPlayerUI);
  repAud.addEventListener("pause", syncRepPlayerUI);
  repAud.addEventListener("ended", syncRepPlayerUI);

  $("btnRepPlay").onclick = () => {
    if (!repAud.src) return;
    if (repAud.paused) repAud.play().catch(() => {});
    else repAud.pause();
  };
  $("btnRepMute").onclick = () => {
    repAud.dataset.localMuted = repAud.dataset.localMuted === "1" ? "0" : "1";
    syncAudioRouting();
    syncRepPlayerUI();
  };
  $("rngRepSeek").addEventListener("pointerdown", () => { repSeeking = true; });
  $("rngRepSeek").addEventListener("pointerup", () => { repSeeking = false; });
  $("rngRepSeek").oninput = (e) => {
    const dur = (Number.isFinite(repAud.duration) && repAud.duration > 0) ? repAud.duration : (activeReplaySession?.duration_sec || 0);
    if (dur > 0) {
      const targetT = (Number(e.target.value) / 1000) * dur;
      repAud.currentTime = targetT;
      $("repTimeTxt").textContent = `${fmtMediaTime(targetT)} / ${fmtMediaTime(dur)}`;
    }
  };
  $("rngRepSeek").onchange = () => { repSeeking = false; syncRepPlayerUI(); };
}

function initReplayWaterfallInteraction() {
  attachSteppableZoomInput($("inpRepZoom"), { max: REP_MAX_ZOOM, onCommit: (z) => zoomReplayAt(z) });
  attachBrightnessPair($("inpRepDbMin"), $("inpRepDbMax"), () => [repDbMin, repDbMax], commitReplayBrightness);
  $("btnRepAutoRange").onclick = () => autoRangeReplay(true);

  let repDragging = false, repPanning = false, repDragStartX = 0, repDragStartT = 0, repDragStartF = 0, repDragMoved = false;
  let repPanStartX = 0, repPanStartY = 0, repPanF0 = 0, repPanF1 = 0, repPanT0 = 0, repPanT1 = 0, repPanMoved = false;

  function expandClickTimeWindow(rawT0) {
    const gHit = replayGroups.find((g) => rawT0 >= g.t_start - 0.02 && rawT0 <= g.t_end + 0.02);
    if (gHit) {
      const t0 = Math.max(gHit.t_start, Math.min(rawT0, Math.max(gHit.t_start, gHit.t_end - 0.5)));
      return [t0, Math.min(gHit.t_end, t0 + 8.0)];
    }
    return null;
  }

  $("repWfWrap").addEventListener("contextmenu", (e) => e.preventDefault());
  $("repWfWrap").addEventListener("mousedown", (ev) => {
    if (!activeReplaySession) return;
    const r = $("repWfWrap").getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
    if (ev.button === 2) {
      repPanning = true; repPanMoved = false; repPanStartX = ev.clientX; repPanStartY = ev.clientY;
      repPanF0 = repViewF0; repPanF1 = repViewF1; repPanT0 = repViewT0; repPanT1 = repViewT1;
      return;
    }
    if (ev.button !== 0 || x < REP_LEFT_PAD || y > r.height - REP_AXIS_H) return;
    repDragging = true; repDragMoved = false;
    repDragStartX = ev.clientX;
    repDragStartT = repYToTime(y, r.height);
    repDragStartF = repXToFreq(x, r.width);
    const v = validateAndConvergeSelection(repDragStartT, repDragStartT + 0.5, repDragStartF, repDragStartF);
    repDraftBox = { t0: repDragStartT, t1: repDragStartT + 0.5, f0: repDragStartF, f1: repDragStartF, valid: v.ok, reason: v.reason };
    drawReplayOverlay($("repAudio").currentTime || 0);
  });

  window.addEventListener("mousemove", (ev) => {
    if (state.activePage !== "replay" || !activeReplaySession) return;
    const r = $("repWfWrap").getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
    if (x >= REP_LEFT_PAD && x <= r.width && y >= 0 && y <= r.height - REP_AXIS_H) {
      $("repWfHover").textContent = `t=${repYToTime(y, r.height).toFixed(1)}s · ${(repXToFreq(x, r.width) / 1e6).toFixed(4)} MHz`;
    }
    if (repPanning) {
      repPanMoved = true;
      const plotW = Math.max(1, r.width - REP_LEFT_PAD), plotH = Math.max(1, r.height - REP_AXIS_H);
      const df = -((ev.clientX - repPanStartX) / plotW) * (repPanF1 - repPanF0);
      const dt = -((ev.clientY - repPanStartY) / plotH) * (repPanT1 - repPanT0);
      repViewF0 = repPanF0 + df; repViewF1 = repPanF1 + df;
      repViewT0 = repPanT0 + dt; repViewT1 = repPanT1 + dt;
      clampReplayViewport(); updateRepZoomUI(); renderReplayWaterfall();
      scheduleReplaySpectrogram({ delayMs: 140 });
      return;
    }
    if (repDragging) {
      repDragMoved = true;
      const curT = repYToTime(y, r.height);
      const curF = repXToFreq(Math.max(REP_LEFT_PAD, Math.min(r.width, x)), r.width);
      const v = validateAndConvergeSelection(repDragStartT, curT, repDragStartF, curF);
      repDraftBox = { t0: repDragStartT, t1: curT, f0: repDragStartF, f1: curF, valid: v.ok, reason: v.reason };
      drawReplayOverlay($("repAudio").currentTime || 0);
    }
  });

  window.addEventListener("mouseup", (ev) => {
    if (repPanning) {
      repPanning = false;
      if (repPanMoved) scheduleReplaySpectrogram({ immediate: true });
      repPanMoved = false;
    }
    if (!repDragging) return;
    repDragging = false;
    const box = repDraftBox; repDraftBox = null;
    if (!box) return;

    const dragPxW = Math.abs(ev.clientX - repDragStartX);
    let t0 = box.t0, t1 = box.t1, f0 = box.f0, f1 = box.f1;
    const isClick = !repDragMoved || (Math.abs(t1 - t0) < 0.25 && dragPxW < 5);
    if (isClick || Math.abs(t1 - t0) < 0.25) {
      const expanded = expandClickTimeWindow(box.t0);
      if (expanded) {
        [t0, t1] = expanded;
      } else if (isClick) {
        t0 = box.t0; t1 = box.t0 + 0.5;
      }
      if (isClick) { f0 = box.f0; f1 = box.f0; }
    }
    const v = validateAndConvergeSelection(t0, t1, f0, f1);
    if (!v.ok) {
      toast(`⚠️ ${v.msg}`);
      drawReplayOverlay($("repAudio").currentTime || 0);
      return;
    }

    let boxBwHz = null;
    let selFreqHz = v.freqHz;
    if (!isClick && dragPxW >= 5 && v.bwHz >= 300) {
      const curMode = $("rdMode").value;
      const [bwLo, bwHi] = getModeBwBounds(curMode);
      const rawBw = Math.max(bwLo, Math.min(bwHi, v.bwHz));
      const snapBw = rawBw < 5000 ? 100 : (rawBw < 30000 ? 500 : 1000);
      boxBwHz = Math.max(bwLo, Math.min(bwHi, Math.round(rawBw / snapBw) * snapBw));
      if (curMode === "USB") selFreqHz = v.f0;
      else if (curMode === "LSB") selFreqHz = v.f1;
      else selFreqHz = (v.f0 + v.f1) * 0.5;
    }

    repSel = { t0: v.t0, t1: v.t1, freqHz: selFreqHz, valid: true, groupIdx: v.group.idx };
    syncRedemodInputsFromSel(null, boxBwHz);
    $("repAudio").currentTime = v.t0;
    if (v.converged && !isClick) {
      toast(`已自动收敛黑区 → ${v.t0.toFixed(1)}s~${v.t1.toFixed(1)}s · ${(selFreqHz / 1e6).toFixed(4)} MHz${boxBwHz ? " · BW " + fmtCompactHz(boxBwHz) : ""}`);
    }
    drawReplayOverlay($("repAudio").currentTime || 0);
  });

  $("repWfWrap").addEventListener("wheel", (ev) => {
    if (!activeReplaySession) return;
    ev.preventDefault();
    const r = $("repWfWrap").getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
    const factor = ev.shiftKey ? 1.2 : 1.45;
    zoomReplayAt(getRepZoomFactor() * (ev.deltaY < 0 ? factor : 1 / factor), repXToFreq(x, r.width), repYToTime(y, r.height));
  }, { passive: false });
}

function initReplayRedemodControls() {
  const updateRdBwTooltip = () => {
    const m = $("rdMode").value;
    const [lo, hi] = getModeBwBounds(m);
    $("rdBw").title = `${m} 离线解调滤波带宽 (${fmtCompactHz(lo)} ~ ${fmtCompactHz(hi)})：支持直接输入、滚轮或↑/↓键调整`;
  };
  updateRdBwTooltip();
  attachSteppableHzInput($("rdBw"), {
    min: () => getModeBwBounds($("rdMode").value)[0],
    max: () => getModeBwBounds($("rdMode").value)[1],
    deltaFn: adaptiveStepDelta,
    onCommit: () => { if (activeReplaySession) drawReplayOverlay($("repAudio").currentTime || 0); },
  });

  function applyManualReplayInputs(newT0, newT1, newF) {
    const v = validateAndConvergeSelection(newT0, newT1, newF, newF);
    if (!v.ok) {
      toast(`⚠️ ${v.msg}`);
      syncRedemodInputsFromSel();
      return;
    }
    repSel = { t0: v.t0, t1: v.t1, freqHz: v.freqHz, valid: true, groupIdx: v.group.idx };
    syncRedemodInputsFromSel();
    drawReplayOverlay($("repAudio").currentTime || 0);
  }

  function attachTimeInput(el, isEnd) {
    const commit = () => {
      const v = Number(el.value);
      if (Number.isFinite(v)) applyManualReplayInputs(isEnd ? repSel.t0 : v, isEnd ? v : repSel.t1, repSel.freqHz);
    };
    attachSteppableInput(el, {
      onStep: (dir, fine) => {
        const cur = Number(el.value), base = Number.isFinite(cur) ? cur : (isEnd ? repSel.t1 : repSel.t0);
        const val = base + dir * (fine ? 0.1 : 0.5);
        applyManualReplayInputs(isEnd ? repSel.t0 : val, isEnd ? val : repSel.t1, repSel.freqHz);
      },
      onEnter: commit,
      onChange: commit,
    });
  }
  attachTimeInput($("rdStart"), false);
  attachTimeInput($("rdEnd"), true);

  function parseReplayFreqHz(raw) {
    const s = String(raw || "").trim();
    let fHz = parseHzInput(s);
    if (fHz && !/[km]/i.test(s) && Number(s) <= 5000) fHz = Math.round(Number(s) * 1e6);
    return fHz;
  }
  const commitRdFreq = () => {
    const f = parseReplayFreqHz($("rdFreq").value);
    if (f) applyManualReplayInputs(repSel.t0, repSel.t1, f);
  };
  attachSteppableInput($("rdFreq"), {
    onStep: (dir, fine) => {
      const cur = parseReplayFreqHz($("rdFreq").value) || repSel.freqHz;
      const m = $("rdMode").value;
      const step = fine ? 1000 : (m === "WFM" ? 25000 : (m === "CW" ? 500 : 5000));
      applyManualReplayInputs(repSel.t0, repSel.t1, cur + dir * step);
    },
    onEnter: commitRdFreq,
    onChange: commitRdFreq,
  });
  $("rdMode").addEventListener("change", () => {
    const [lo, hi] = getModeBwBounds($("rdMode").value);
    const cur = parseHzInput($("rdBw").value);
    if (cur && (cur < lo || cur > hi)) {
      $("rdBw").value = fmtCompactHz(Math.max(lo, Math.min(hi, cur)));
    }
    updateRdBwTooltip();
    drawReplayOverlay($("repAudio").currentTime || 0);
  });

  $("btnRunRedemod").onclick = async () => {
    if (!activeReplaySession) return;
    const btn = $("btnRunRedemod"); btn.disabled = true; btn.textContent = "解调中...";
    try {
      const fHz = parseReplayFreqHz($("rdFreq").value);
      const res = await api("/api/recordings/redemod", {
        id: activeReplaySession.id,
        t_start: Number($("rdStart").value) || 0,
        t_end: Number($("rdEnd").value) || 10,
        freq_hz: fHz,
        mode: $("rdMode").value,
        bandwidth_hz: parseHzInput($("rdBw").value) || undefined,
        ...getAiDenoisePayload(),
      });
      $("rdAudioWrap").innerHTML = renderRedemodAudioHtml(res, true);
      syncAudioRouting();
    } catch (e) {
      handleAiActionError(e);
    }
    finally { btn.disabled = false; btn.textContent = "▶ 离线解调播放"; }
  };
}

function initReplaySessionControls() {
  $("btnRefreshSessions").onclick = loadSessionsList;
  $("btnClearSessions").onclick = async () => {
    if (!confirm("确定清空所有录制会话 (.wav + .sdrraw) 吗？")) return;
    try {
      await api("/api/recordings/delete", { action: "clear" });
      clearReplayTiles();
      activeReplaySession = null; $("replayDetail").style.display = "none"; $("replayEmpty").style.display = "block";
      replayOffset = 0;
      loadSessionsList();
    } catch (e) { toast(e.message); }
  };
  $("repBtnDelete").onclick = async () => {
    if (!activeReplaySession) return;
    try {
      await api("/api/recordings/delete", { id: activeReplaySession.id });
      clearReplayTiles();
      activeReplaySession = null; $("replayDetail").style.display = "none"; $("replayEmpty").style.display = "block";
      loadSessionsList();
    } catch (e) { toast(e.message); }
  };
  bindModal("repHelpModal", "btnRepHelp", "btnCloseRepHelp");
}

export function initReplay() {
  initReplayPlayer();
  initReplayWaterfallInteraction();
  initReplayRedemodControls();
  initReplaySessionControls();
}
