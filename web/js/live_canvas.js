/**
 * Live Spectrum, Waterfall & ITU/China Bandplan Canvas Renderer.
 * - Maintains the 480-row waterfall history ring buffer for lossless 1x~32x zoom & drag pan
 * - Renders the 16px Bandplan Overlay bar, passband shading, VFO crosshair, and spectrum curve
 */

import { fmtCompactHz } from "./format.js";
import {
  CMAP, getMonoFont, getPassbandEdges, pickTickStep, sampleRowDbAtPixel, u8ToFloatDb,
} from "./spectrum.js";
import { $, saveUiSettings, state, toast } from "./state.js";

const WF_MAX_ROWS = 480;
const SPEC_RATIO = 0.36;
export const BANDPLAN_BAR_H = 16;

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

export function initLiveCanvas() {
  wrap = $("canvasWrap");
  specCanvas = $("specCanvas");
  wfCanvas = $("wfCanvas");
  sCtx = specCanvas.getContext("2d");
  wCtx = wfCanvas.getContext("2d");
  resizeCanvases();
  return wrap;
}

export function getCanvasMetrics() {
  return { wrap, cw, ch, specH, wfY, wfH, hoverX };
}

export function setHoverX(x) {
  hoverX = x;
}

export function lookupBandplanAt(freqHz) {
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

export function fmtBandplanHoverTag(seg, includeNote = false) {
  if (!seg) return "";
  const parts = [seg.label];
  if (seg.mode) parts.push(seg.mode);
  if (seg.step_hz > 0) parts.push(`${fmtCompactHz(seg.step_hz)}栅格`);
  let out = ` · [${parts.join(" · ")}]`;
  if (includeNote && seg.note) out += ` (${seg.note})`;
  return out;
}

export function getViewSpanHz() {
  return state.sample_rate_hz / Math.max(1.0, state.zoom);
}

export function getLatestSpecRow() {
  return {
    u8: state.latestSpecU8,
    center_hz: state.latestSpecCenterHz || state.center_hz,
    sr: state.latestSpecSr || state.sample_rate_hz,
    dbMin: state.specDbMin,
    dbMax: state.specDbMax,
  };
}

export function isTargetInHwSpan(targetViewCenter, startCenter) {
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

export function updateZoomUI() {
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

export function xToFreq(x) {
  return (state.viewCenterHz - getViewSpanHz() / 2) + (x / cw) * getViewSpanHz();
}

export function freqToX(hz) {
  return ((hz - (state.viewCenterHz - getViewSpanHz() / 2)) / getViewSpanHz()) * cw;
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

export function redrawWaterfallFromHistory() {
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

export function shiftWaterfallHorizontally() {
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

    sCtx.fillStyle = `rgba(${rgb}, 0.78)`;
    sCtx.fillRect(x1, 0, w, 2);

    if (x1 > 0.5) {
      sCtx.fillStyle = "rgba(148, 163, 184, 0.22)";
      sCtx.fillRect(Math.round(x1), 0, 1, BANDPLAN_BAR_H);
    }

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

  sCtx.strokeStyle = "rgba(148, 163, 184, 0.16)";
  sCtx.lineWidth = 1;
  sCtx.beginPath();
  sCtx.moveTo(0, BANDPLAN_BAR_H - 0.5);
  sCtx.lineTo(cw, BANDPLAN_BAR_H - 0.5);
  sCtx.stroke();
  return BANDPLAN_BAR_H;
}

export function drawSpectrumOverlay() {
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
