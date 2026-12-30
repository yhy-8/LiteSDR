/**
 * Shared frontend state, late-bound cross-module hooks, API client, toast & UI settings persistence.
 */

export const $ = (id) => document.getElementById(id);

/** Late-bound cross-module hooks registered by main.js to keep module graph acyclic. */
export const appHooks = {
  applyState: (_st) => {},
  switchPage: (_page) => {},
  renderSentinelState: (_s, _force) => {},
  setZoom: (_z, _anchor) => {},
  autoRangeSpec: (_showToast, _persist) => {},
  updateOperatingModeUI: () => {},
  applyLiveUiSettings: (_ui, _force) => {},
};

export const state = {
  activePage: "live",
  device_connected: false,
  reconnecting: false,
  device_error: null,
  center_hz: 100000000,
  tuned_hz: 100000000,
  vfo_offset_hz: 0,
  sample_rate_hz: 2400000,
  if_bandwidth_hz: null,
  gain_db: null,
  ppm: 0,
  fft_size: 4096,
  bandwidth_hz: 220000,
  step_hz: 100000,
  tune_mode: "free",
  paused: false,
  mode: "WFM",
  modes: [],
  volume: 0.8,
  muted: false,
  audio_epoch: 0,
  audioLocalLockUntil: 0,
  squelch_db: null,
  last_sql_val: -62,
  squelch_open: true,
  signal_db: -90,
  rec_status: null,
  ai_denoise: false,
  ai_denoise_strength: 0.92,
  ai_denoise_profile: "mpsenet_purify",
  ai: null,
  sentinel: null,
  device: null,
  dbViewMin: -98,
  dbViewMax: -25,
  latestSpecU8: null,
  latestSpecCenterHz: 100000000,
  latestSpecSr: 2400000,
  specDbMin: -115,
  specDbMax: -15,
  zoom: 1.0,
  viewCenterHz: 100000000,
  autoRangedOnce: false,
  last_manual_gain_db: null,
  last_rec_iq_bw_hz: 240000,
  bandplan: [],
  bandplanCategories: {},
  bandplanEnabled: true,
  signalHealth: null,
};

const DEFAULT_MODE_BW_BOUNDS = {
  WFM: [5000, 240000],
  NFM: [2000, 40000],
  AM: [1000, 40000],
  USB: [500, 16000],
  LSB: [500, 16000],
  CW: [300, 4000],
};

export function getModeBwBounds(mode) {
  const m = String(mode || state.mode || "NFM").toUpperCase();
  if (Array.isArray(state.modes)) {
    const spec = state.modes.find((x) => x && String(x.name).toUpperCase() === m);
    if (spec && Number(spec.min_bw_hz) > 0 && Number(spec.max_bw_hz) >= Number(spec.min_bw_hz)) {
      return [Number(spec.min_bw_hz), Number(spec.max_bw_hz)];
    }
  }
  return DEFAULT_MODE_BW_BOUNDS[m] || [300, 40000];
}

const AI_PROFILE_META = [
  { id: "mossformer2_48k", label: "MossFormer2 48k 旗舰提纯", sub: "55M 全频带 48kHz 超重型人声提纯 (211 MB)", model: "mossformer2_48k" },
  { id: "mpsenet_purify", label: "MP-SENet 深度提纯", sub: "幅相并行 + 人声门控 (8.7 MB)", model: "mpsenet" },
  { id: "mpsenet_balanced", label: "MP-SENet 均衡降噪", sub: "保留自然音色与细节 (共用权重)", model: "mpsenet" },
  { id: "gtcrn_fast", label: "GTCRN 极速降噪", sub: "超轻量超低延迟 (0.6 MB)", model: "gtcrn" },
];

export function getAiProfiles() {
  const backendProfiles = state.ai && state.ai.profiles;
  if (Array.isArray(backendProfiles) && backendProfiles.length) {
    return backendProfiles.map((p) => ({
      id: p.id,
      label: p.label || p.id,
      sub: p.sub || p.desc || "",
      model: p.model || "",
    }));
  }
  return AI_PROFILE_META;
}

export function getAiDenoisePayload() {
  const el = $("inpDenoiseStr");
  const pct = el ? (Number(el.value) || 92) : Math.round((state.ai_denoise_strength ?? 0.92) * 100);
  return {
    denoise: !!state.ai_denoise,
    denoise_profile: state.ai_denoise_profile,
    denoise_strength: Math.max(20, Math.min(100, pct)) / 100,
  };
}

export const STRATEGY_HINTS = {
  sudden: "多轮学习环境常驻信号基线（邻频容差防抖动+连续帧复核），自动屏蔽常驻干扰与常驻台，仅捕捉突发/新出现信号。",
  strong: "简单直接，无需等待基线；只要信号显著高于自动底噪（强信号门限）即立刻录制。",
  all_active: "灵敏普查，无需等待基线；任何超过自动动态门限的活跃信号均触发录制（适合发现弱台）。",
};

export const NOISE_FILTER_HINTS = {
  tag_only: "零拦截：按原策略完整录制，归档后附带物理体检判定与可信度标签（适合初次探索陌生频段）。",
  balanced: "推荐默认：宽带高把握梳状干扰快筛 + 锁定 1.5s 终审弃录杂音/死载波，仅触发临时冷却（120s），绝不误拉黑。",
  strict: "严格纯净：仅保留物理体检判定为「有效信号」（可信度 ≥ 65%）的归档，其余干扰/死载波/低可信信号均自动丢弃。",
  speech: "组合语音识别：在标准物理净化基础上，对捕获的原生 SigMF IQ 自动按模式离线解调（NFM/AM/WFM/SSB）并运行 Silero VAD 确认真人语音；保留通过确认的原生 IQ 归档并自动生成试听，非语音丢弃并临时冷却。",
};

let toastTimer = null;
export function toast(msg) {
  const el = $("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
}

export async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) {
    const err = new Error(data.error || `HTTP ${res.status}`);
    err.code = data.code || null;
    err.data = data;
    throw err;
  }
  return data;
}

export function isSentinelActive() {
  return !!(state.sentinel && state.sentinel.running);
}

let uiSettingsLoadedOnce = false;
let uiSaveTimer = null;
let uiSavePending = {};

export function resetUiSettingsLoaded() {
  uiSettingsLoadedOnce = false;
}

export function saveUiSettings(patch) {
  Object.assign(uiSavePending, patch);
  clearTimeout(uiSaveTimer);
  uiSaveTimer = setTimeout(async () => {
    const payload = { ...uiSavePending };
    uiSavePending = {};
    try { await api("/api/settings/ui", payload); } catch (_) {}
  }, 220);
}

export function applyUiSettings(ui, force = false) {
  if (!ui || (!force && uiSettingsLoadedOnce)) return;
  uiSettingsLoadedOnce = true;
  appHooks.applyLiveUiSettings(ui, force);
}
