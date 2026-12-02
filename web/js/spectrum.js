/**
 * Pure DSP/canvas spectrum & waterfall utilities shared by Live, Sentinel, and Replay views.
 */

// Waterfall colormap LUT (256 RGBA entries)
export const CMAP = new Uint8ClampedArray(256 * 4);
{
  const stops = [
    [0.00, 6, 10, 22], [0.20, 18, 28, 86], [0.42, 92, 26, 128],
    [0.64, 198, 46, 78], [0.82, 245, 146, 22], [0.95, 254, 232, 92], [1.00, 255, 255, 240],
  ];
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0], s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) { s0 = stops[k]; s1 = stops[k + 1]; break; }
    }
    const f = s1[0] === s0[0] ? 0 : (t - s0[0]) / (s1[0] - s0[0]);
    CMAP[i * 4 + 0] = Math.round(s0[1] + (s1[1] - s0[1]) * f);
    CMAP[i * 4 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * f);
    CMAP[i * 4 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * f);
    CMAP[i * 4 + 3] = 255;
  }
}

let _cachedMonoFont = null;
export function getMonoFont(px = 10) {
  if (!_cachedMonoFont) {
    _cachedMonoFont = getComputedStyle(document.body).getPropertyValue("--mono").trim() || "monospace";
  }
  return `${px}px ${_cachedMonoFont}`;
}

export function clampBrightnessRange(minVal, maxVal) {
  let lo = Math.max(-115, Math.min(-20, Math.round(minVal)));
  let hi = Math.max(-105, Math.min(0, Math.round(maxVal)));
  if (hi < lo + 10) hi = Math.min(0, lo + 10);
  if (lo > hi - 10) lo = Math.max(-115, hi - 10);
  return [lo, hi];
}

export function getPassbandEdges(freqHz, bwHz, mode) {
  if (mode === "USB") return [freqHz, freqHz + bwHz];
  if (mode === "LSB") return [freqHz - bwHz, freqHz];
  return [freqHz - bwHz / 2, freqHz + bwHz / 2];
}

export function decodeSpecU8(b64) {
  const binStr = atob(b64), n = binStr.length, u8 = new Uint8Array(n);
  for (let i = 0; i < n; i++) u8[i] = binStr.charCodeAt(i);
  return u8;
}

export function u8ToFloatDb(u8, dbMin, dbMax) {
  const n = u8.length, arr = new Float32Array(n), span = dbMax - dbMin;
  for (let i = 0; i < n; i++) arr[i] = dbMin + (u8[i] / 255) * span;
  return arr;
}

export function pickTickStep(spanHz, widthPx) {
  const cands = [500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000];
  const target = Math.max(4, Math.floor(widthPx / 105));
  for (const s of cands) if (spanHz / s <= target) return s;
  return 1000000;
}

export function sampleRowDbAtPixel(row, viewLeftHz, viewSpanHz, x, width) {
  const n = row.u8.length, hwLeft = row.center_hz - row.sr / 2;
  const f0 = viewLeftHz + (x / width) * viewSpanHz, f1 = viewLeftHz + ((x + 1) / width) * viewSpanHz;
  const b0 = ((f0 - hwLeft) / row.sr) * n, b1 = ((f1 - hwLeft) / row.sr) * n;
  if (b1 < 0 || b0 >= n) return null;
  const spanDb = row.dbMax - row.dbMin;
  if (b1 - b0 > 1.25) {
    const i0 = Math.max(0, Math.floor(b0)), i1 = Math.min(n - 1, Math.ceil(b1));
    let mx = 0;
    for (let i = i0; i <= i1; i++) if (row.u8[i] > mx) mx = row.u8[i];
    return row.dbMin + (mx / 255) * spanDb;
  }
  const bf = Math.max(0, Math.min(n - 1, (b0 + b1) * 0.5));
  const i0 = Math.floor(bf), i1 = Math.min(n - 1, i0 + 1);
  const v = row.u8[i0] * (1 - (bf - i0)) + row.u8[i1] * (bf - i0);
  return row.dbMin + (v / 255) * spanDb;
}
