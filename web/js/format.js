/**
 * Pure formatting, HTML escaping, SVG speaker icons, and AI tooltip HTML builders.
 */

/** Clean monochrome speaker & download arrow SVG icons matching native UI chrome. */
export const ICON_VOL_ON = `<svg class="vol-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" fill="currentColor" stroke="none"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>`;
export const ICON_VOL_OFF = `<svg class="vol-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" fill="currentColor" stroke="none"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>`;
export const ICON_DL_ARROW = `<svg class="dl-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 2.5v10"/><path d="M4 8.5 8 12.5l4-4"/></svg>`;

const _HTML_ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

export function escapeHtml(str) {
  return String(str ?? "").replace(/[&<>"']/g, (ch) => _HTML_ESC[ch]);
}

export function parseHzInput(raw) {
  const s = String(raw || "").trim().toLowerCase().replace(/\s+/g, "").replace(/hz$/i, "");
  if (!s) return null;
  let mul = 1, numStr = s;
  if (s.endsWith("m")) { mul = 1e6; numStr = s.slice(0, -1); }
  else if (s.endsWith("k")) { mul = 1e3; numStr = s.slice(0, -1); }
  const v = Number(numStr);
  if (!Number.isFinite(v) || v <= 0) return null;
  return Math.round(v * mul);
}

export function fmtCompactHz(hz) {
  if (hz >= 1e6) {
    const m = hz / 1e6;
    return (Number.isInteger(m) ? m.toFixed(0) : Number(m.toFixed(3)).toString()) + "M";
  }
  if (hz >= 1000) {
    const k = hz / 1000;
    return (Number.isInteger(k) ? k.toFixed(0) : Number(k.toFixed(2)).toString()) + "k";
  }
  return String(Math.round(hz));
}

export function fmtMediaTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "00:00";
  const s = Math.floor(sec);
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

export function formatAiDeviceLabel(ai, cudaPrefix = "") {
  if (!ai) return "";
  if (ai.device === "cuda") {
    return `${cudaPrefix}${String(ai.gpu_name || "GPU").replace("NVIDIA GeForce ", "")}${ai.bf16 ? " BF16" : ""}`;
  }
  return cudaPrefix ? "AI: CPU" : "CPU";
}

export function buildAudioAiTipHtml(res) {
  if (res && res.has_meta === false) {
    return `<span class="tip-wrap"><span class="tip-badge">?</span><span class="tip-box"><div><b>说明：</b>历史缓存音频</div><span class="tip-muted">重新解调后将保存并展示完整参数</span></span></span>`;
  }
  const segRow = (res && res.freq_hz && res.t_start !== undefined && res.t_end !== undefined)
    ? `<div><b>选区：</b>${(res.freq_hz / 1e6).toFixed(4)} MHz (${res.t_start}~${res.t_end}s)</div>`
    : "";
  const modeRow = `<div><b>解调类型：</b>${escapeHtml((res && res.mode) || "--")}</div>`;
  const bwRow = (res && res.bandwidth_hz)
    ? `<div><b>滤波带宽：</b>${escapeHtml(fmtCompactHz(Number(res.bandwidth_hz)))}</div>`
    : "";
  if (res && res.denoise) {
    const lbl = escapeHtml(res.denoise_profile_label || res.denoise_profile || "AI 降噪");
    const pct = Math.round((res.denoise_strength ?? 0.92) * 100);
    return `<span class="tip-wrap"><span class="tip-badge">?</span><span class="tip-box">${segRow}${modeRow}${bwRow}<div><b>AI 降噪：</b>已开启</div><div><b>使用模型：</b>${lbl}</div><div><b>降噪程度：</b>${pct}%</div></span></span>`;
  }
  return `<span class="tip-wrap"><span class="tip-badge">?</span><span class="tip-box">${segRow}${modeRow}${bwRow}<div><b>AI 降噪：</b>未开启</div><span class="tip-muted">当前为原始解调音频</span></span></span>`;
}

export function buildAudioDownloadHtml(res) {
  if (!res || !res.audio_url) return "";
  const rawUrl = String(res.audio_url);
  const pathOnly = rawUrl.split("?")[0];
  let baseName = "demod.wav";
  try {
    baseName = decodeURIComponent(pathOnly.split("/").pop() || "demod.wav");
  } catch (_) {
    baseName = pathOnly.split("/").pop() || "demod.wav";
  }
  const stem = baseName.replace(/\.wav$/i, "") || "demod";
  const isReplayPreview = pathOnly.includes("/recordings/preview/");
  const parts = [stem];
  if (isReplayPreview && res.freq_hz) {
    parts.push(`${(Number(res.freq_hz) / 1e6).toFixed(4)}M`);
  }
  if (res.mode) {
    parts.push(String(res.mode).toUpperCase());
  }
  if (res.denoise) {
    parts.push("AI");
  }
  if (isReplayPreview && parts.length === 1) {
    parts.push("demod");
  }
  const dlName = `${parts.join("_").replace(/[^A-Za-z0-9._-]/g, "_")}.wav`;
  const sep = rawUrl.includes("?") ? "&" : "?";
  const dlUrl = `${rawUrl}${sep}download=1&filename=${encodeURIComponent(dlName)}`;
  return `<a class="audio-dl-btn" href="${escapeHtml(dlUrl)}" download="${escapeHtml(dlName)}" title="下载当前解调音频 (${escapeHtml(dlName)})" aria-label="下载当前解调音频">${ICON_DL_ARROW}</a>`;
}

export function formatSignalHealthBadge(h) {
  if (!h || !h.verdict) return null;
  const tone = h.tone || "muted";
  const label = h.label || "无信号";
  const sub = String(h.sub_label || "").trim().replace(/\s+/g, "");
  const conf = Number(h.confidence);
  if (h.verdict === "noise_floor" || !Number.isFinite(conf)) {
    return { tone, text: label };
  }
  const pct = `${Math.round(conf)}%`;
  if (h.verdict === "valid" && sub) {
    return { tone, text: `有效·${sub} ${pct}` };
  }
  if (h.verdict === "interference" && sub) {
    return { tone, text: `干扰·${sub} ${pct}` };
  }
  return { tone, text: `${label} ${pct}` };
}

export function buildSignalHealthTipHtml(h) {
  if (!h || !h.verdict) {
    return `<div class="htip-head">物理体检初始化中...</div>`;
  }
  const sub = h.sub_label ? `（${escapeHtml(h.sub_label)}）` : "";
  const confStr = (h.verdict === "noise_floor" || h.confidence === undefined)
    ? ""
    : ` · 可信度 ${Math.round(Number(h.confidence))}%`;
  const tone = escapeHtml(h.tone || "muted");
  const head = `<div class="htip-head"><span class="htip-dot ${tone}"></span><b>判定：${escapeHtml(h.label || h.verdict)}${sub}</b><span class="htip-conf">${confStr}</span></div>`;

  const reasons = Array.isArray(h.reasons) ? h.reasons : [];
  const rows = reasons.map((r) => {
    const sign = r && r.sign;
    const cls = sign === "+" ? "pos" : (sign === "-" ? "neg" : "info");
    const sym = sign === "+" ? "✓" : (sign === "-" ? "✕" : "•");
    return `<div class="htip-row ${cls}"><span class="htip-sym">${sym}</span><span>${escapeHtml((r && r.text) || "")}</span></div>`;
  }).join("");

  const m = h.metrics || {};
  const chips = [];
  if (m.snr_db !== undefined) chips.push(`SNR +${Number(m.snr_db).toFixed(1)}dB`);
  if (m.core_to_shoulder_db !== undefined && h.verdict !== "noise_floor") {
    chips.push(`主核/肩部 +${Number(m.core_to_shoulder_db).toFixed(1)}dB`);
  }
  if (m.shoulder_spur_count !== undefined && h.verdict !== "noise_floor") {
    chips.push(`旁瓣毛刺 ${m.shoulder_spur_count}`);
  }
  if (m.comb_order > 0) chips.push(`梳状 ${m.comb_order}阶`);
  const foot = chips.length
    ? `<div class="htip-foot">${escapeHtml(chips.join(" · "))}</div>`
    : "";

  return `${head}<div class="htip-body">${rows || '<div class="htip-row info"><span class="htip-sym">•</span><span>等待更多射频特征样本</span></div>'}</div>${foot}`;
}

let _floatingTipEl = null;
function _ensureFloatingTip() {
  if (!_floatingTipEl) {
    _floatingTipEl = document.createElement("div");
    _floatingTipEl.id = "floatingHealthTip";
    _floatingTipEl.className = "floating-health-tip";
    document.body.appendChild(_floatingTipEl);
  }
  return _floatingTipEl;
}

export function showFloatingHealthTip(anchorEl, health) {
  if (!anchorEl || !health) return;
  const tip = _ensureFloatingTip();
  tip.innerHTML = buildSignalHealthTipHtml(health);
  tip.style.display = "block";
  tip.style.visibility = "hidden";
  const ar = anchorEl.getBoundingClientRect();
  const tr = tip.getBoundingClientRect();
  const vw = window.innerWidth, vh = window.innerHeight;
  const pad = 10;

  // Prefer opening below anchor; flip above if insufficient space below
  let top = ar.bottom + 8;
  if (top + tr.height > vh - pad && ar.top - 8 - tr.height >= pad) {
    top = ar.top - tr.height - 8;
  } else {
    top = Math.max(pad, Math.min(vh - tr.height - pad, top));
  }
  // Align left with anchor, shifting left if overflowing right viewport edge
  let left = ar.left;
  if (left + tr.width > vw - pad) {
    left = Math.max(pad, ar.right - tr.width);
  }
  left = Math.max(pad, Math.min(vw - tr.width - pad, left));

  tip.style.top = `${Math.round(top)}px`;
  tip.style.left = `${Math.round(left)}px`;
  tip.style.visibility = "visible";
}

export function hideFloatingHealthTip() {
  if (_floatingTipEl) {
    _floatingTipEl.style.display = "none";
  }
}
