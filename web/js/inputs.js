/**
 * Reusable direct-input + mouse-wheel + Up/Down arrow input primitives, brightness pairs, and modal helpers.
 */

import { fmtCompactHz, parseHzInput } from "./format.js";
import { $, toast } from "./state.js";

export function adaptiveStepDelta(v, dir) {
  const ref = dir < 0 ? v - 1 : v;
  if (ref < 1000) return 100;
  if (ref < 5000) return 500;
  if (ref < 25000) return 1000;
  if (ref < 100000) return 5000;
  if (ref < 500000) return 10000;
  return 100000;
}

export function iqBandwidthStepDelta(v, dir) {
  const ref = dir < 0 ? v - 1 : v;
  if (ref < 24_000) return 2_000;
  if (ref < 60_000) return 4_000;
  if (ref < 120_000) return 12_000;
  if (ref < 500_000) return 24_000;
  if (ref < 1_000_000) return 60_000;
  return 120_000;
}

/**
 * Generic steppable input primitive handling wheel, ArrowUp/ArrowDown, Enter, change, and optional dblclick.
 */
export function attachSteppableInput(el, { onStep, onEnter = null, onChange = null, onDblClick = null, cursor = null }) {
  if (!el) return;
  if (cursor) el.style.cursor = cursor;
  el.addEventListener("wheel", (ev) => {
    if (el.disabled) return;
    ev.preventDefault();
    onStep(ev.deltaY < 0 ? 1 : -1, ev.shiftKey);
  }, { passive: false });
  el.addEventListener("keydown", (ev) => {
    if (el.disabled) return;
    if (ev.key === "ArrowUp") { ev.preventDefault(); ev.stopPropagation(); onStep(1, ev.shiftKey); }
    else if (ev.key === "ArrowDown") { ev.preventDefault(); ev.stopPropagation(); onStep(-1, ev.shiftKey); }
    else if (ev.key === "Enter") {
      ev.preventDefault();
      if (onEnter) onEnter();
      else if (onChange) onChange();
      el.blur();
    }
  });
  if (onChange) {
    el.addEventListener("change", () => {
      if (!el.disabled) onChange();
    });
  }
  if (onDblClick) {
    el.addEventListener("dblclick", () => {
      if (!el.disabled) onDblClick();
    });
  }
}

export function attachSteppableHzInput(inputEl, { min, max, deltaFn, onCommit }) {
  if (!inputEl) return;
  const resolveBounds = () => {
    const lo = typeof min === "function" ? Number(min()) : Number(min);
    const hi = typeof max === "function" ? Number(max()) : Number(max);
    return [lo, Math.max(lo, hi)];
  };
  const commitParsed = (notifyClamped) => {
    const [lo, hi] = resolveBounds();
    const v = parseHzInput(inputEl.value);
    if (!v) {
      if (notifyClamped) toast(`有效范围: ${fmtCompactHz(lo)} ~ ${fmtCompactHz(hi)}`);
      return;
    }
    const clamped = Math.max(lo, Math.min(hi, v));
    inputEl.value = fmtCompactHz(clamped);
    if (notifyClamped && clamped !== v) {
      toast(`已卡住有效范围: ${fmtCompactHz(lo)} ~ ${fmtCompactHz(hi)}`);
    }
    onCommit(clamped);
  };
  attachSteppableInput(inputEl, {
    onStep: (dir) => {
      const [lo, hi] = resolveBounds();
      const rawCur = parseHzInput(inputEl.value);
      const cur = rawCur || lo;
      const delta = deltaFn(cur, dir);
      const next = Math.max(lo, Math.min(hi, Math.round(cur + dir * delta)));
      inputEl.value = fmtCompactHz(next);
      if (next !== rawCur) onCommit(next);
    },
    onEnter: () => commitParsed(true),
    onChange: () => commitParsed(true),
  });
}

export function attachSteppableNumInput(el, { min, max, step = 1, fineStep = null, decimals = 0, onCommit = null }) {
  if (!el) return;
  const fStep = fineStep !== null ? fineStep : step;
  function formatNum(v) {
    const clamped = Math.max(min, Math.min(max, v));
    const mult = Math.pow(10, decimals);
    const rounded = Math.round(clamped * mult) / mult;
    return decimals > 0 ? Number(rounded.toFixed(decimals)).toString() : String(Math.round(rounded));
  }
  function commitVal(v) {
    const s = formatNum(v);
    el.value = s;
    if (onCommit) onCommit(Number(s));
  }
  function commitCurrent() {
    const cur = Number(el.value);
    if (Number.isFinite(cur)) commitVal(cur);
  }
  attachSteppableInput(el, {
    cursor: "ns-resize",
    onStep: (dir, fine) => {
      const cur = Number(el.value);
      const base = Number.isFinite(cur) ? cur : min;
      commitVal(base + dir * (fine ? fStep : step));
    },
    onEnter: commitCurrent,
    onChange: commitCurrent,
  });
}

export function attachSteppableZoomInput(el, { max = 32, onCommit }) {
  if (!el) return;
  function stepFor(z, fine) {
    if (fine) return 0.1;
    if (z < 2) return 0.2;
    if (z < 5) return 0.5;
    if (z < 15) return 1.0;
    return 2.0;
  }
  function commit(v) {
    const clamped = Math.max(1.0, Math.min(max, Number(v) || 1.0));
    const rounded = Math.round(clamped * 10) / 10;
    el.value = rounded.toFixed(1);
    onCommit(rounded);
  }
  attachSteppableInput(el, {
    cursor: "ns-resize",
    onStep: (dir, fine) => {
      const cur = Number(el.value);
      const base = Number.isFinite(cur) ? cur : 1.0;
      commit(base + dir * stepFor(base, fine));
    },
    onEnter: () => commit(Number(el.value)),
    onChange: () => commit(Number(el.value)),
    onDblClick: () => commit(1.0),
  });
}

export function attachBrightnessPair(minEl, maxEl, getRange, onCommit) {
  attachSteppableNumInput(minEl, {
    min: -115, max: -20, step: 2, fineStep: 1,
    onCommit: (v) => onCommit(v, Math.max(getRange()[1], v + 10)),
  });
  attachSteppableNumInput(maxEl, {
    min: -105, max: 0, step: 2, fineStep: 1,
    onCommit: (v) => onCommit(Math.min(getRange()[0], v - 10), v),
  });
}

export function bindModal(modalId, openBtnId, closeBtnId, onBeforeOpen = null) {
  const modal = $(modalId);
  if (!modal) return;
  if (openBtnId && $(openBtnId)) {
    $(openBtnId).onclick = () => {
      if (onBeforeOpen) onBeforeOpen();
      modal.classList.add("open");
    };
  }
  if (closeBtnId && $(closeBtnId)) {
    $(closeBtnId).onclick = () => modal.classList.remove("open");
  }
  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.classList.remove("open");
  });
}
