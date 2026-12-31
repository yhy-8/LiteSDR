/**
 * Page 2: Smart Autonomous Cyclic Monitor (Sentinel)
 * - Mini live patrol spectrum monitor
 * - Sentinel strategy, patrol bands, timing & raw IQ bandwidth controls
 * - Incremental Raw IQ archive cards (preserves playing <audio> across polls)
 * - Editable calibrated noise ignore list
 */

import { syncAudioRouting } from "./audio.js";
import {
  ICON_DL_ARROW, ICON_VOL_OFF, ICON_VOL_ON, buildAudioAiTipHtml, buildAudioDownloadHtml, escapeHtml,
  fmtCompactHz, formatSignalHealthBadge, hideFloatingHealthTip, parseHzInput, showFloatingHealthTip,
} from "./format.js";
import { attachSteppableNumInput } from "./inputs.js";
import { getMonoFont, sampleRowDbAtPixel } from "./spectrum.js";
import {
  $, NOISE_FILTER_HINTS, STRATEGY_HINTS, api, appHooks, getAiDenoisePayload, isSentinelActive, state, toast,
} from "./state.js";
import { handleAiActionError } from "./topbar.js";

let sentMiniCanvas, smCtx;
let sentMiniDbMin = null, sentMiniDbMax = null;
let lastBandsSig = "";
let sentFormInitialized = false;
let sentCfgTimer = null;
let activeSentSubTab = "archive";
const sentArchiveCards = new Map();
let recModelsState = null;
let recPollTimer = null;
const SENT_EVENTS_PAGE_SIZE = 10;
const SENT_NOISE_PAGE_SIZE = 10;
let sentEventsOffset = 0;
let sentNoiseOffset = 0;

export function resizeSentMini() {
  if (!sentMiniCanvas) return;
  const r = sentMiniCanvas.parentElement.getBoundingClientRect();
  if (r.width < 10) return;
  sentMiniCanvas.width = Math.floor(r.width);
  sentMiniCanvas.height = Math.floor(r.height);
}

export function drawSentinelMiniSpectrum(u8, dbMin, dbMax) {
  if (!sentMiniCanvas || !smCtx) return;
  const w = sentMiniCanvas.width, h = sentMiniCanvas.height;
  if (w < 20 || h < 20) return;

  const spanDb = dbMax - dbMin;
  const n = u8.length;
  const sampleStep = Math.max(1, Math.floor(n / 128));
  const vals = [];
  for (let i = Math.floor(n * 0.10); i < Math.floor(n * 0.90); i += sampleStep) {
    vals.push(dbMin + (u8[i] / 255) * spanDb);
  }
  if (vals.length >= 8) {
    vals.sort((a, b) => a - b);
    const tMin = Math.max(-115, vals[Math.floor(vals.length * 0.18)] - 5);
    const tMax = Math.min(-5, Math.max(tMin + 28, vals[Math.floor(vals.length * 0.98)] + 10));
    if (sentMiniDbMin === null) { sentMiniDbMin = tMin; sentMiniDbMax = tMax; }
    else {
      sentMiniDbMin = sentMiniDbMin * 0.78 + tMin * 0.22;
      sentMiniDbMax = sentMiniDbMax * 0.78 + tMax * 0.22;
    }
  }
  const dMin = sentMiniDbMin ?? state.dbViewMin;
  const dMax = Math.max(dMin + 18, sentMiniDbMax ?? state.dbViewMax);
  const dSpan = dMax - dMin;

  smCtx.fillStyle = "#080c12"; smCtx.fillRect(0, 0, w, h);
  const plotH = h - 18;
  smCtx.strokeStyle = "rgba(148, 163, 184, 0.10)"; smCtx.lineWidth = 1;
  for (let k = 1; k <= 3; k++) {
    const gy = Math.round((k / 4) * plotH);
    smCtx.beginPath(); smCtx.moveTo(0, gy); smCtx.lineTo(w, gy); smCtx.stroke();
  }

  const row = { u8, center_hz: state.center_hz, sr: state.sample_rate_hz, dbMin, dbMax };
  const leftF = state.center_hz - state.sample_rate_hz / 2;
  const rightF = state.center_hz + state.sample_rate_hz / 2;
  const isRec = isSentinelActive() && state.sentinel?.phase === "recording";

  smCtx.beginPath();
  for (let x = 0; x < w; x++) {
    const db = sampleRowDbAtPixel(row, leftF, state.sample_rate_hz, x, w);
    const norm = Math.max(0, Math.min(1, ((db === null ? dMin : db) - dMin) / dSpan));
    const y = (plotH - 2) - norm * (plotH - 8);
    if (x === 0) smCtx.moveTo(x, y); else smCtx.lineTo(x, y);
  }
  smCtx.strokeStyle = isRec ? "#ef4444" : "#22c55e";
  smCtx.lineWidth = 1.4; smCtx.stroke();
  smCtx.lineTo(w, plotH); smCtx.lineTo(0, plotH); smCtx.closePath();
  smCtx.fillStyle = isRec ? "rgba(239, 68, 68, 0.14)" : "rgba(34, 197, 94, 0.12)";
  smCtx.fill();

  if (isRec) {
    const vx = ((state.tuned_hz - leftF) / state.sample_rate_hz) * w;
    smCtx.strokeStyle = "rgba(239, 68, 68, 0.85)"; smCtx.lineWidth = 1.3;
    smCtx.beginPath(); smCtx.moveTo(vx, 0); smCtx.lineTo(vx, plotH); smCtx.stroke();
  }

  smCtx.fillStyle = "#0b1018"; smCtx.fillRect(0, plotH, w, h - plotH);
  smCtx.font = getMonoFont(10);
  smCtx.fillStyle = "#64748b";
  smCtx.fillText(`${(leftF / 1e6).toFixed(2)}M`, 4, h - 4);
  const cTxt = `${(state.center_hz / 1e6).toFixed(3)}M`;
  smCtx.fillStyle = isRec ? "#fca5a5" : "#94a3b8";
  smCtx.fillText(cTxt, Math.max(46, w / 2 - cTxt.length * 3), h - 4);
  const rTxt = `${(rightF / 1e6).toFixed(2)}M`;
  smCtx.fillStyle = "#64748b";
  smCtx.fillText(rTxt, Math.max(90, w - rTxt.length * 6.2 - 4), h - 4);

  if (isRec) {
    $("sentLiveFreq").textContent = `🔴 ${(state.tuned_hz / 1e6).toFixed(4)} MHz`;
    $("sentLiveFreq").style.color = "#fca5a5";
  } else if (isSentinelActive()) {
    $("sentLiveFreq").textContent = "巡逻守候中";
    $("sentLiveFreq").style.color = "#4ade80";
  } else {
    $("sentLiveFreq").textContent = `${(state.tuned_hz / 1e6).toFixed(3)} MHz`;
    $("sentLiveFreq").style.color = "var(--amber)";
  }
}

function syncStatusPillAndSkip(statusText, isRec) {
  $("sentinelStatusPill").textContent = statusText;
  $("sentinelStatusPill").title = statusText;
  $("btnSentinelSkip").style.display = isRec ? "" : "none";
  $("btnSentinelSkipIgnore").style.display = isRec ? "" : "none";
}

export function applySentinelStreamStatus(f) {
  if (f.sentinel_text) {
    syncStatusPillAndSkip(f.sentinel_text, f.sentinel_phase === "recording");
  }
  if (state.activePage === "sentinel") {
    renderSentinelSessionStats(state.sentinel);
    updateSentinelFoldSummaries();
  }
}

function switchSentSubTab(which) {
  activeSentSubTab = which === "noise" ? "noise" : "archive";
  const showArchive = activeSentSubTab === "archive";
  $("sentSubArchive").classList.toggle("active", showArchive);
  $("sentSubNoise").classList.toggle("active", !showArchive);
  $("sentArchiveView").style.display = showArchive ? "flex" : "none";
  $("sentNoiseView").style.display = showArchive ? "none" : "flex";
  $("sentArchivePager").style.display = "none";
  $("sentNoisePager").style.display = "none";
  $("btnClearEvents").textContent = showArchive ? "清空归档" : "清空噪音名单";
}

function updatePager(el, info, onOffset) {
  if (!el) return;
  const total = Number(info.total || 0);
  if (total <= 0) {
    el.style.display = "none";
    el.innerHTML = "";
    return;
  }
  const limit = Math.max(1, Number(info.limit || 1));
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
  if (prev) prev.onclick = () => onOffset(Math.max(0, offset - limit));
  if (next) next.onclick = () => onOffset(offset + limit);
}

function buildSparklineSvg(arr) {
  if (!arr || arr.length < 2) return "";
  const minV = Math.min(...arr), maxV = Math.max(minV + 6, ...arr);
  const pts = arr.map((v, i) => `${((i / (arr.length - 1)) * 300).toFixed(1)},${(32 - ((v - minV) / (maxV - minV)) * 28).toFixed(1)}`).join(" ");
  return `<svg class="sparkline" viewBox="0 0 300 34" preserveAspectRatio="none"><polyline fill="none" stroke="#38bdf8" stroke-width="1.3" points="${pts}"/></svg>`;
}

function renderNoiseList(ignores, total = 0) {
  const list = ignores || [];
  $("sentNoiseCount").textContent = String(total || list.length);
  const box = $("noiseList"); box.innerHTML = "";
  if (!list.length) {
    box.innerHTML = `<div style="color:var(--muted);font-size:12px;padding:16px;text-align:center;">暂无已标定噪音频点。可在录制时点「标为噪音并跳过」、归档卡片上点「标为噪音」，或在上方手动添加。</div>`;
    return;
  }
  list.forEach((x) => {
    const row = document.createElement("div"); row.className = "noise-row";
    row.innerHTML = `
      <input type="checkbox" data-en="1" ${x.enabled ? "checked" : ""} title="启用/停用此噪音屏蔽">
      <span class="tag ${x.source === "auto" ? "auto" : "purple"}">${x.source === "auto" ? "自动" : "人工"}</span>
      <input type="text" data-freq="1" value="${(x.freq_hz / 1e6).toFixed(4)}M" title="噪音中心频率">
      <input type="number" data-tol="1" value="${Math.round(x.tolerance_hz / 1000)}" min="1" max="500" title="屏蔽容差 ±kHz">
      <input type="text" data-reason="1" value="${escapeHtml(x.reason || "")}" title="原因/备注">
      <button data-save="1" style="padding:3px 7px;font-size:11px;">保存</button>
      <button data-del="1" class="danger" style="padding:3px 6px;font-size:11px;">删</button>
    `;
    const commitEdit = async () => {
      try {
        const r = await api("/api/sentinel/events", {
          action: "update_ignore",
          id: x.id,
          freq_text: row.querySelector("[data-freq]").value.trim(),
          tolerance_hz: Math.round((Number(row.querySelector("[data-tol]").value) || 25) * 1000),
          reason: row.querySelector("[data-reason]").value.trim(),
          enabled: row.querySelector("[data-en]").checked,
        });
        renderSentinelState(r.sentinel, true);
        await loadSentinelIgnores();
        toast("噪音标定已更新");
      } catch (err) { toast(err.message); }
    };
    attachSteppableNumInput(row.querySelector("[data-tol]"), { min: 1, max: 500, step: 5, fineStep: 1 });
    row.querySelector("[data-en]").onchange = commitEdit;
    row.querySelector("[data-save]").onclick = commitEdit;
    row.querySelector("[data-del]").onclick = async () => {
      try {
        const r = await api("/api/sentinel/events", { action: "unignore", id: x.id });
        renderSentinelState(r.sentinel, true);
        await loadSentinelIgnores();
        toast("已移出噪音名单");
      } catch (err) { toast(err.message); }
    };
    box.appendChild(row);
  });
}

function renderSentinelBands(bands, force = false) {
  const list = bands || [];
  const sig = JSON.stringify(list.map((b) => [b.id, b.label, b.start_hz, b.end_hz, b.step_hz, !!b.enabled, !!b.custom]));
  if (!force && sig === lastBandsSig) return;
  lastBandsSig = sig;
  const bc = $("sentBandChecks");
  bc.innerHTML = "";
  list.forEach((b, idx) => {
    const row = document.createElement("div");
    row.className = "band-row";
    const rngTxt = `${(b.start_hz / 1e6).toFixed(b.start_hz < 10e6 ? 2 : 3).replace(/\.?0+$/, "")}-${(b.end_hz / 1e6).toFixed(b.end_hz < 10e6 ? 2 : 3).replace(/\.?0+$/, "")}M`;
    const safeLabel = escapeHtml(b.label);
    row.innerHTML = `
      <label title="${safeLabel} (${rngTxt}, 步进 ${fmtCompactHz(b.step_hz || 25000)})">
        <input type="checkbox" data-idx="${idx}" ${b.enabled ? "checked" : ""}>
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${safeLabel}</span>
      </label>
      ${b.custom ? `<span class="band-meta">${rngTxt}</span><button data-del-band="${escapeHtml(b.id)}" class="danger" style="padding:1px 6px;font-size:11px;" title="删除自定义频段">×</button>` : ""}
    `;
    row.querySelector("input[type='checkbox']").onchange = () => {
      if (state.sentinel && state.sentinel.bands && state.sentinel.bands[idx]) {
        state.sentinel.bands[idx].enabled = row.querySelector("input[type='checkbox']").checked;
      }
      lastBandsSig = JSON.stringify((state.sentinel?.bands || []).map((x) => [x.id, x.label, x.start_hz, x.end_hz, x.step_hz, !!x.enabled, !!x.custom]));
      schedulePushSentinelConfig();
    };
    const delBtn = row.querySelector("[data-del-band]");
    if (delBtn) {
      delBtn.onclick = async () => {
        try {
          const r = await api("/api/sentinel/control", { action: "remove_band", id: b.id });
          if (r.sentinel) renderSentinelState(r.sentinel, true);
          toast(`已删除自定义频段: ${b.label}`);
        } catch (err) { toast(err.message); }
      };
    }
    bc.appendChild(row);
  });
}

function updateThresholdModeUI(mode) {
  const manual = mode === "manual";
  const box = $("sentThresholdInputs");
  const metrics = $("sentAutoMetrics");
  if (box) box.style.display = manual ? "grid" : "none";
  if (metrics) metrics.style.display = manual ? "none" : "";
  const sel = $("sentThresholdMode");
  if (sel) {
    sel.title = manual
      ? "当前手动底噪/门限/强门限；切回自动按频段底噪波动实时计算"
      : "当前自动 CFAR 门限；切到手动可固定底噪、门限与强门限";
  }
}

function clampManualStrongToSnr() {
  const snrEl = $("sentManualSnr");
  const strongEl = $("sentManualStrong");
  if (!snrEl || !strongEl) return;
  const snr = Number(snrEl.value) || 9;
  const strong = Number(strongEl.value) || 14;
  if (strong < snr) strongEl.value = snr.toFixed(1);
}

function renderAutoAnalysis(a) {
  const manualMode = !!(a && a.threshold_mode === "manual");
  if (!a || a.auto_snr_db === null || a.auto_snr_db === undefined) {
    $("sentAutoSource").textContent = (a && a.source_label) || "待分析";
    $("sentAutoMetrics").textContent = "底噪 -- · 门限 +-- · 强 +-- dB";
    return;
  }
  $("sentAutoSource").textContent = manualMode ? "手动门限" : (a.source_label || "自动分析");
  const floorTxt = (a.floor_db === null || a.floor_db === undefined) ? "--" : Number(a.floor_db).toFixed(1);
  const line = `底噪 ${floorTxt} · 门限 +${Number(a.auto_snr_db).toFixed(1)} · 强 +${Number(a.strong_snr_db).toFixed(1)} dB`;
  $("sentAutoMetrics").textContent = line;
  const sigmaTxt = (a.sigma_db === null || a.sigma_db === undefined) ? "--" : Number(a.sigma_db).toFixed(1);
  const pkTxt = (a.auto_min_peak_db === null || a.auto_min_peak_db === undefined) ? "--" : Number(a.auto_min_peak_db).toFixed(1);
  $("sentAutoMetrics").title = `${line} (波动 σ=${sigmaTxt} dB · 功率下限 ${pkTxt} dB${manualMode ? " · 手动门限模式" : ""})`;
}

function updateStrategyUI(strat) {
  const key = STRATEGY_HINTS[strat] ? strat : "sudden";
  $("sentStrategyHint").textContent = STRATEGY_HINTS[key];
  $("btnResetBaseline").style.display = key === "sudden" ? "" : "none";
}

function isSpeechCoreReady() {
  if (recModelsState) return !!recModelsState.core_ready;
  return !!(state.sentinel && state.sentinel.recognition && state.sentinel.recognition.core_ready);
}

function renderRecognitionModels() {
  const box = $("sentRecBox");
  if (!box) return;
  const mode = ($("sentNoiseFilter") && $("sentNoiseFilter").value) || "balanced";
  if (mode !== "speech") {
    box.style.display = "none";
    return;
  }
  box.style.display = "flex";
  const st = recModelsState;
  const readyEl = $("sentRecReady");
  if (!readyEl) return;
  if (!st) {
    readyEl.textContent = "检查中...";
    readyEl.style.color = "var(--muted)";
    return;
  }
  const hasMissingDeps = !!(st.missing_deps && st.missing_deps.length);
  if (hasMissingDeps) {
    readyEl.textContent = `缺 ${st.missing_deps.join("/")}`;
    readyEl.style.color = "var(--amber)";
  } else if (st.core_ready) {
    readyEl.textContent = "✓ 已就绪";
    readyEl.style.color = "var(--green)";
  } else {
    readyEl.textContent = "需下载核心模型";
    readyEl.style.color = "var(--amber)";
  }
  const dep = $("sentRecDepHint");
  if (dep) {
    if (hasMissingDeps) {
      dep.style.display = "flex";
      const cmd = $("sentRecInstallCmd");
      if (cmd) cmd.textContent = st.install_cmd || "pip install sherpa-onnx";
    } else {
      dep.style.display = "none";
    }
  }
  const list = $("sentRecModelList");
  if (!list) return;
  list.innerHTML = "";
  (st.models || []).forEach((m) => {
    const row = document.createElement("div");
    row.className = "rec-m-row";
    let act = "";
    let dotCls = "";
    if (!m.deps_ok) {
      act = `<span class="ai-m-miss">缺 ${escapeHtml((m.missing_deps || []).join("/"))}</span>`;
    } else if (m.downloading) {
      dotCls = " dl";
      const pct = Math.max(2, Math.min(99, Math.round((m.progress || 0) * 100)));
      const stageTxt = escapeHtml(m.stage || "下载中");
      act = `<span style="font-size:10px;font-family:var(--mono);color:var(--accent);white-space:nowrap;">${stageTxt} ${pct}%</span><div class="ai-m-bar" style="width:68px;"><div class="ai-m-bar-fill" style="width:${pct}%"></div></div>`;
    } else if (m.downloaded) {
      dotCls = " ok";
      act = `<span class="ai-m-ok">✓ 已就绪</span>`;
    } else {
      if (m.error) dotCls = " err";
      act = `<button data-recdl="${escapeHtml(m.id)}" class="active" style="padding:2px 8px;font-size:11px;">⬇ 下载</button>`;
    }
    row.innerHTML = `
      <div class="ai-p-left">
        <span class="rec-dot${dotCls}"></span>
        <div class="ai-m-info">
          <div class="ai-m-name" style="font-size:12px;">${escapeHtml(m.name)}${m.required ? "" : " <span style=\"font-size:10px;color:var(--muted);\">（可选）</span>"}</div>
          <div class="ai-m-desc" style="font-size:10.5px;">${escapeHtml(m.desc)} · ${m.size_mb} MB</div>
          ${m.error ? `<div class="ai-m-err">${escapeHtml(m.error)}</div>` : ""}
        </div>
      </div>
      <div class="ai-m-act" style="min-width:72px;">${act}</div>
    `;
    const btn = row.querySelector("button[data-recdl]");
    if (btn) btn.onclick = (ev) => { ev.stopPropagation(); downloadRecognitionModel(m.id); };
    list.appendChild(row);
  });
}

function maybeActivateSpeech(notify = false) {
  const sel = $("sentNoiseFilter");
  if (!sel || sel.value !== "speech") return false;
  if (!recModelsState || !recModelsState.core_ready) return false;
  if (state.sentinel && state.sentinel.noise_filter_mode === "speech") return false;
  schedulePushSentinelConfig();
  if (notify) toast("✅ Silero VAD 已就绪，已自动启用「组合语音识别」");
  return true;
}

async function refreshRecognitionModels() {
  try {
    const res = await api("/api/sentinel/recognition/models");
    if (res.recognition) {
      recModelsState = res.recognition;
      renderRecognitionModels();
      updateSentinelFoldSummaries();
      if (recModelsState.any_downloading) startRecPoll();
      maybeActivateSpeech(false);
    }
  } catch (_) {}
}

function startRecPoll() {
  if (recPollTimer) return;
  const prevCore = !!(recModelsState && recModelsState.core_ready);
  recPollTimer = setInterval(async () => {
    try {
      const res = await api("/api/sentinel/recognition/models");
      if (res.recognition) {
        recModelsState = res.recognition;
        renderRecognitionModels();
        updateSentinelFoldSummaries();
        if (!recModelsState.any_downloading) {
          clearInterval(recPollTimer); recPollTimer = null;
          const failed = (recModelsState.models || []).find((m) => m.error);
          if (failed) {
            toast(`模型 ${failed.name} 下载失败: ${failed.error}`);
          } else if (!prevCore && recModelsState.core_ready) {
            if (!maybeActivateSpeech(true)) toast("✅ Silero VAD 核心模型已就绪");
          } else {
            maybeActivateSpeech(false);
          }
        }
      }
    } catch (_) {
      clearInterval(recPollTimer); recPollTimer = null;
    }
  }, 500);
}

async function downloadRecognitionModel(modelId) {
  try {
    const res = await api("/api/sentinel/recognition/models/download", { model: modelId });
    if (res.recognition) {
      recModelsState = res.recognition;
      renderRecognitionModels();
      if (recModelsState.any_downloading) startRecPoll();
    }
  } catch (e) { toast(e.message); }
}

function updateNoiseFilterUI(mode, { refresh = true } = {}) {
  const key = NOISE_FILTER_HINTS[mode] ? mode : "balanced";
  const hint = $("sentNoiseFilterHint");
  if (hint) hint.textContent = NOISE_FILTER_HINTS[key];
  renderRecognitionModels();
  if (key === "speech" && refresh) refreshRecognitionModels();
}

function renderSentinelSessionStats(s) {
  const el = $("sentSessionStats");
  if (!el) return;
  const cap = Number(s?.session_count || 0);
  const physBlk = Number(s?.blocked_count || 0);
  const recDrop = Number(s?.recognition?.dropped_session || 0);
  const totalBlk = physBlk + recDrop;
  if (!s?.running && cap === 0 && totalBlk === 0) {
    el.textContent = "";
    return;
  }
  el.textContent = totalBlk > 0 ? `已录 ${cap} · 拦截 ${totalBlk}` : `本次已录 ${cap}`;
  el.title = recDrop > 0
    ? `本次已归档 ${cap} 条（物理体检拦截 ${physBlk} 次 · 非语音过滤 ${recDrop} 次）`
    : `本次循环监听已捕获归档 ${cap} 条，物理体检拦截干扰/死载波 ${physBlk} 次`;
}

function renderSentinelLiveBwAndMode(s) {
  const monMode = (s?.monitor_mode || "AUTO").toUpperCase();
  const isRec = !!(s?.running && s?.phase === "recording");
  const bwBadge = $("sentLiveBwBadge");
  if (bwBadge) {
    if (isRec && s.active_demod_bw_hz) {
      bwBadge.textContent = `滤波 ${fmtCompactHz(s.active_demod_bw_hz)}`;
      bwBadge.style.color = "var(--accent)";
    } else {
      bwBadge.textContent = "滤波 随窗口";
      bwBadge.style.color = "var(--muted)";
    }
  }
  if (isRec && s.active_demod_mode) {
    $("sentActiveModeBadge").textContent = monMode === "AUTO" ? `自动(${s.active_demod_mode})` : `当前: ${s.active_demod_mode}`;
  } else {
    $("sentActiveModeBadge").textContent = monMode === "AUTO" ? "自动匹配" : `固定: ${monMode}`;
  }
}

function updateSentinelMonitorAudioUI(s) {
  const monOn = s.monitor_audio !== false;
  const monMode = (s.monitor_mode || "AUTO").toUpperCase();
  const btnA = $("btnSentAudioToggle");
  btnA.innerHTML = monOn ? `${ICON_VOL_ON}<span>监听出声</span>` : `${ICON_VOL_OFF}<span>监听静音</span>`;
  btnA.classList.toggle("active", monOn);
  btnA.classList.toggle("danger", !monOn);
  $("sentModePills").querySelectorAll("button[data-smode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.smode === monMode);
  });
  renderSentinelLiveBwAndMode(s);
}

function fmtShortBw(hz) {
  if (hz >= 1e6) return `${Number((hz / 1e6).toFixed(2))}M`;
  if (hz >= 1000) return `${Number((hz / 1000).toFixed(hz >= 100_000 ? 0 : 1))}k`;
  return `${Math.round(hz)}`;
}

function updateSentinelFoldSummaries() {
  const modeMap = { patrol: "巡逻", monitor_span: "守候视宽", bookmarks: "收藏轮询" };
  const stratMap = { sudden: "突发", strong: "强信号", all_active: "全捕捉" };
  const nfMap = { tag_only: "仅标注", balanced: "标准净化", strict: "严格纯净", speech: "语音识别" };
  const wm = $("sentMode").value || "patrol";
  const st = $("sentStrategy").value || "sudden";
  const nf = ($("sentNoiseFilter") && $("sentNoiseFilter").value) || "balanced";
  const nfLabel = (nf === "speech" && !isSpeechCoreReady()) ? "语音识别(待就绪)" : (nfMap[nf] || nf);
  $("foldMetaStrategy").textContent = `${modeMap[wm] || wm} · ${stratMap[st] || st} · ${nfLabel}`;

  const hang = Number($("sentHangover").value) || 2.5;
  const maxR = Number($("sentMaxRec").value) || 60;
  const cdRaw = Number($("sentCooldown").value);
  const cd = Number.isFinite(cdRaw) ? Math.max(0, cdRaw) : 45;
  const detBw = state.sentinel?.active_detect_bw_hz;
  const capSr = state.sentinel?.active_capture_sr_hz;
  const syncEl = $("sentSyncBwReadout");
  if (detBw && capSr) {
    const capTxt = `${fmtShortBw(detBw)}→${fmtShortBw(capSr)}`;
    if (syncEl) syncEl.textContent = capTxt;
    const full = `延${hang}s 限${maxR}s 冷${cd}s ${capTxt}`;
    $("foldMetaParams").textContent = full.length <= 23 ? full : capTxt;
  } else {
    if (syncEl) syncEl.textContent = "随检测窗口同步";
    $("foldMetaParams").textContent = `延${hang}s 限${maxR}s 冷${cd}s`;
  }

  const bands = (state.sentinel && state.sentinel.bands) ? state.sentinel.bands : [];
  const onCnt = bands.filter((b, idx) => {
    const cb = $("sentBandChecks").querySelector(`input[data-idx="${idx}"]`);
    return cb ? cb.checked : !!b.enabled;
  }).length;
  $("foldMetaBands").textContent = onCnt > 0 ? `已开 ${onCnt}/${bands.length}` : "未开启频段";
  $("foldMetaBands").style.color = (wm === "patrol" && onCnt === 0) ? "var(--amber)" : "var(--muted)";
}

export function renderSentinelState(s, forceFormSync = false) {
  state.sentinel = s;
  appHooks.updateOperatingModeUI();
  const isRec = !!(s.running && s.phase === "recording");
  syncStatusPillAndSkip(s.status_text || "待机中", isRec);
  $("btnSentinelToggle").textContent = s.running ? "■ 停止并切回人工" : "▶ 启动循环监听";
  $("btnSentinelToggle").classList.toggle("danger", !!s.running);
  $("btnSentinelToggle").classList.toggle("active", !s.running);
  $("sentBaseCount").textContent = String(s.baseline_count ?? 0);
  renderSentinelSessionStats(s);
  renderAutoAnalysis(s.auto_analysis);
  updateSentinelMonitorAudioUI(s);

  const doSync = forceFormSync || !sentFormInitialized;
  sentFormInitialized = true;
  if (doSync) {
    const strat = STRATEGY_HINTS[s.strategy] ? s.strategy : "sudden";
    $("sentStrategy").value = strat;
    updateStrategyUI(strat);
    const nfm = NOISE_FILTER_HINTS[s.noise_filter_mode] ? s.noise_filter_mode : "balanced";
    const keepPendingSpeech = !!(recModelsState?.any_downloading && $("sentNoiseFilter")?.value === "speech");
    if ($("sentNoiseFilter") && !keepPendingSpeech) $("sentNoiseFilter").value = nfm;
    updateNoiseFilterUI(keepPendingSpeech ? "speech" : nfm);
    $("sentMode").value = s.watch_mode || "patrol";
    const tm = s.threshold_mode === "manual" ? "manual" : "auto";
    if ($("sentThresholdMode")) $("sentThresholdMode").value = tm;
    updateThresholdModeUI(tm);
    if ($("sentManualFloor") && document.activeElement !== $("sentManualFloor")) {
      const fl = (s.manual_floor_db !== null && s.manual_floor_db !== undefined)
        ? s.manual_floor_db
        : (s.auto_analysis && s.auto_analysis.floor_db);
      if (fl !== null && fl !== undefined) $("sentManualFloor").value = Number(fl).toFixed(1);
    }
    if ($("sentManualSnr") && document.activeElement !== $("sentManualSnr")) {
      $("sentManualSnr").value = Number(s.manual_snr_db ?? 9).toFixed(1);
    }
    if ($("sentManualStrong") && document.activeElement !== $("sentManualStrong")) {
      $("sentManualStrong").value = Number(s.manual_strong_snr_db ?? 14).toFixed(1);
    }
    clampManualStrongToSnr();
    if (document.activeElement !== $("sentHangover")) $("sentHangover").value = String(s.hangover_sec ?? 2.5);
    if (document.activeElement !== $("sentMaxRec")) $("sentMaxRec").value = String(s.max_record_sec ?? 60);
    if (document.activeElement !== $("sentCooldown")) $("sentCooldown").value = String(s.cooldown_sec ?? 45);
  }

  if (s.bands) renderSentinelBands(s.bands, forceFormSync);
  if (s.ignore_count !== undefined) $("sentNoiseCount").textContent = String(s.ignore_count);
  updateSentinelFoldSummaries();
}

function collectSentinelConfig() {
  const bands = (state.sentinel && state.sentinel.bands ? state.sentinel.bands : []).map((b, idx) => {
    const cb = $("sentBandChecks").querySelector(`input[data-idx="${idx}"]`);
    return { ...b, enabled: cb ? cb.checked : !!b.enabled };
  });
  const activeModeBtn = $("sentModePills").querySelector("button.active");
  const cdVal = Number($("sentCooldown").value);
  const floorTxt = $("sentManualFloor") ? $("sentManualFloor").value.trim() : "";
  const floorVal = floorTxt === "" ? NaN : Number(floorTxt);
  const snrVal = Number($("sentManualSnr") && $("sentManualSnr").value) || 9;
  const strongVal = Math.max(snrVal, Number($("sentManualStrong") && $("sentManualStrong").value) || 14);
  const selectedNf = ($("sentNoiseFilter") && $("sentNoiseFilter").value) || "balanced";
  const effectiveNf = (selectedNf === "speech" && !isSpeechCoreReady())
    ? ((state.sentinel && state.sentinel.noise_filter_mode && state.sentinel.noise_filter_mode !== "speech")
      ? state.sentinel.noise_filter_mode
      : "balanced")
    : selectedNf;
  return {
    watch_mode: $("sentMode").value,
    strategy: $("sentStrategy").value,
    noise_filter_mode: effectiveNf,
    threshold_mode: ($("sentThresholdMode") && $("sentThresholdMode").value) || "auto",
    manual_floor_db: Number.isFinite(floorVal) ? floorVal : (state.sentinel?.manual_floor_db ?? -90),
    manual_snr_db: snrVal,
    manual_strong_snr_db: strongVal,
    monitor_audio: $("btnSentAudioToggle").classList.contains("active"),
    monitor_mode: activeModeBtn ? activeModeBtn.dataset.smode : "AUTO",
    hangover_sec: Number($("sentHangover").value) || 2.5,
    max_record_sec: Number($("sentMaxRec").value) || 60,
    cooldown_sec: Number.isFinite(cdVal) ? Math.max(0, cdVal) : 45,
    bands,
  };
}

function schedulePushSentinelConfig() {
  updateSentinelFoldSummaries();
  clearTimeout(sentCfgTimer);
  sentCfgTimer = setTimeout(async () => {
    try {
      const res = await api("/api/sentinel/control", { action: "configure", ...collectSentinelConfig() });
      if (res.sentinel) {
        state.sentinel = res.sentinel;
        renderAutoAnalysis(res.sentinel.auto_analysis);
        $("sentBaseCount").textContent = String(res.sentinel.baseline_count ?? 0);
      }
    } catch (_) {}
  }, 180);
}

function renderPreviewAudioHtml(preview, autoplay = false) {
  if (!preview || !preview.audio_url) return "";
  return `<audio controls${autoplay ? " autoplay" : ""} src="${escapeHtml(preview.audio_url)}"></audio>${buildAudioAiTipHtml(preview)}${buildAudioDownloadHtml(preview)}`;
}

function createSentinelEventCard(ev) {
  const card = document.createElement("div");
  card.className = "ev-card";
  card.dataset.evId = String(ev.id);
  const tel = ev.telemetry || {};
  const health = tel.signal_health || null;
  const hInfo = formatSignalHealthBadge(health);
  const healthBadgeHtml = hInfo
    ? `<span class="health-badge ${escapeHtml(hInfo.tone)}" data-health-badge="1" style="cursor:help;">● ${escapeHtml(hInfo.text)}</span>`
    : "";
  const trigTag = tel.trigger_strategy ? `<span class="tag purple">${escapeHtml(tel.trigger_strategy)}</span>` : "";
  const rec = tel.recognition || null;
  let recHtml = "";
  if (rec) {
    if (rec.verdict === "error") {
      recHtml = `<div style="font-size:11px;color:var(--amber);">⚠ 语音识别异常（已保留原生 IQ）${rec.reason ? ` · ${escapeHtml(rec.reason)}` : ""}</div>`;
    } else {
      recHtml = `<div style="font-size:11px;color:var(--muted);">🗣 语音 VAD ${Number(rec.vad_speech_sec || 0).toFixed(2)}s (${Math.round(Number(rec.vad_ratio || 0) * 100)}%) · ${escapeHtml(rec.modulation || "")}</div>`;
    }
  }
  const initAudioHtml = renderPreviewAudioHtml(ev.preview, false);
  card.innerHTML = `
    <div class="ev-head">
      <div style="display:flex;align-items:center;gap:7px;flex-wrap:wrap;">
        <span style="font-family:var(--mono);color:var(--amber);font-weight:700;">${(ev.freq_hz / 1e6).toFixed(4)} MHz</span>
        <span class="tag ok">${ev.duration_sec}s</span>
        <span class="tag">+${ev.snr_db} dB / 峰 ${ev.peak_db} dB</span>
        ${healthBadgeHtml}
        ${trigTag}
        <span class="tag ${ev.end_reason === "auto_noise" ? "auto" : "warn"}">${escapeHtml(ev.end_reason_label)}</span>
      </div>
      <div style="display:flex;align-items:center;gap:5px;">
        <span style="font-family:var(--mono);font-size:11px;color:var(--muted);">${escapeHtml(ev.created_at)} · ${fmtCompactHz(ev.sample_rate_hz)} IQ · ${ev.file_size_mb} MB</span>
        <button data-listen="1" style="padding:2px 7px;font-size:11px;">切回监听</button>
        <button data-ignore="1" style="padding:2px 7px;font-size:11px;">标为噪音</button>
        <button data-del="1" class="danger" style="padding:2px 6px;font-size:11px;">删</button>
      </div>
    </div>
    <div style="font-family:var(--mono);font-size:11px;color:var(--muted);">
      自适 ${fmtCompactHz(Number(tel.auto_bw_hz || tel.detect_bw_hz))} · 占用带宽 ${(ev.occupied_bw_hz / 1000).toFixed(1)} kHz · 噪底 ${ev.noise_floor_db} dB · 平坦度 ${tel.spectral_flatness ?? '--'} · 占空比 ${tel.duty_cycle !== undefined ? Math.round(tel.duty_cycle * 100) + '%' : '--'}
    </div>
    ${recHtml}
    ${buildSparklineSvg(tel.spectrum_preview_db)}
    <div class="ev-preview-bar">
      <span style="color:var(--muted);">试听:</span>
      <select data-pmode="1" style="padding:2px 5px;font-size:11px;"><option>NFM</option><option>AM</option><option>WFM</option><option>USB</option><option>LSB</option><option>CW</option></select>
      <button data-preview="1" style="padding:2px 8px;font-size:11px;" title="使用与检测窗口同步的滤波带宽解调试听">▶ 解调播放</button>
      <span data-paudio="1" style="display:inline-flex;align-items:center;gap:6px;">${initAudioHtml}</span>
      <span style="flex:1"></span>
      ${ev.iq_url ? `<a class="dl-link" href="${ev.iq_url}" download>${ICON_DL_ARROW}.sigmf-data</a>` : ""}
      ${ev.meta_url ? `<a class="dl-link" href="${ev.meta_url}" download>${ICON_DL_ARROW}.sigmf-meta</a>` : ""}
    </div>
  `;
  const healthEl = card.querySelector("[data-health-badge]");
  if (healthEl && health) {
    healthEl.addEventListener("mouseenter", () => showFloatingHealthTip(healthEl, health));
    healthEl.addEventListener("mouseleave", () => hideFloatingHealthTip());
    healthEl.addEventListener("click", (evClick) => {
      evClick.stopPropagation();
      showFloatingHealthTip(healthEl, health);
    });
  }
  const pmodeSel = card.querySelector("[data-pmode]");
  const defaultMode = ev.preview?.mode || tel.demod_mode;
  if (defaultMode && [...pmodeSel.options].some((o) => o.value === defaultMode)) {
    pmodeSel.value = defaultMode;
  }
  card.querySelector("[data-preview]").onclick = async (e) => {
    const btn = e.target; btn.disabled = true; btn.textContent = "解调中...";
    try {
      const p = await api("/api/sentinel/preview", {
        id: ev.id,
        mode: pmodeSel.value,
        ...getAiDenoisePayload(),
      });
      card.querySelector("[data-paudio]").innerHTML = renderPreviewAudioHtml(p, true);
      syncAudioRouting();
    } catch (err) {
      handleAiActionError(err);
    }
    finally { btn.disabled = false; btn.textContent = "▶ 解调播放"; }
  };
  card.querySelector("[data-listen]").onclick = async () => {
    try {
      if (isSentinelActive()) appHooks.applyState((await api("/api/sentinel/control", { action: "stop", restore_manual: false })).state);
      appHooks.applyState(await api("/api/tune", { freq_hz: ev.freq_hz, recenter: true }));
      appHooks.switchPage("live"); toast(`已切回人工模式并调谐至 ${(ev.freq_hz / 1e6).toFixed(4)} MHz`);
    } catch (err) { toast(err.message); }
  };
  card.querySelector("[data-ignore]").onclick = async () => {
    try {
      const res = await api("/api/sentinel/events", {
        action: "ignore",
        freq_hz: ev.freq_hz,
        ev_id: ev.id,
        reason: "人工标定噪音",
      });
      if (res.sentinel) renderSentinelState(res.sentinel, true);
      loadSentinelEvents();
      toast(`已将 ${(ev.freq_hz / 1e6).toFixed(3)} MHz 加入噪音名单并删除该条归档`);
    } catch (err) { toast(err.message); }
  };
  card.querySelector("[data-del]").onclick = async () => {
    try {
      await api("/api/sentinel/events", { action: "delete", id: ev.id });
      loadSentinelEvents();
    } catch (err) { toast(err.message); }
  };
  return card;
}

export async function loadSentinelEvents() {
  try {
    const res = await api(`/api/sentinel/events?limit=${SENT_EVENTS_PAGE_SIZE}&offset=${sentEventsOffset}`);
    if (res.sentinel) renderSentinelState(res.sentinel, false);
    const list = $("sentArchiveView");
    const events = res.events || [];
    const total = Number(res.total ?? events.length);
    if (total > 0 && sentEventsOffset >= total) {
      sentEventsOffset = Math.max(0, Math.floor((total - 1) / SENT_EVENTS_PAGE_SIZE) * SENT_EVENTS_PAGE_SIZE);
      return loadSentinelEvents();
    }
    if (total <= 0) sentEventsOffset = 0;
    $("sentEvCount").textContent = String(total);
    if (activeSentSubTab === "archive") {
      updatePager($("sentArchivePager"), { ...res, total }, (off) => {
        sentEventsOffset = off;
        loadSentinelEvents();
      });
    }
    if (!events.length) {
      sentArchiveCards.clear();
      list.innerHTML = `<div data-empty="1" style="color:var(--muted);font-size:12px;padding:24px;text-align:center;">暂无循环监听捕获归档。启动循环监听后，命中策略的信号将自动录制并保存在此。</div>`;
      return;
    }
    const emptyEl = list.querySelector("[data-empty='1']");
    if (emptyEl) emptyEl.remove();

    const validIds = new Set(events.map((ev) => ev.id));
    for (const [id, card] of sentArchiveCards.entries()) {
      if (!validIds.has(id)) {
        card.remove();
        sentArchiveCards.delete(id);
      }
    }
    let addedWithAudio = false;
    events.forEach((ev, idx) => {
      let card = sentArchiveCards.get(ev.id);
      if (!card) {
        card = createSentinelEventCard(ev);
        sentArchiveCards.set(ev.id, card);
        list.insertBefore(card, list.children[idx] || null);
        if (ev.preview && ev.preview.audio_url) addedWithAudio = true;
      } else if (list.children[idx] !== card) {
        list.insertBefore(card, list.children[idx] || null);
      }
    });
    if (addedWithAudio) syncAudioRouting();
  } catch (e) { toast(e.message); }
}

export async function loadSentinelIgnores() {
  try {
    const res = await api(`/api/sentinel/ignores?limit=${SENT_NOISE_PAGE_SIZE}&offset=${sentNoiseOffset}`);
    const ignores = res.ignores || [];
    const total = Number(res.total ?? ignores.length);
    if (total > 0 && sentNoiseOffset >= total) {
      sentNoiseOffset = Math.max(0, Math.floor((total - 1) / SENT_NOISE_PAGE_SIZE) * SENT_NOISE_PAGE_SIZE);
      return loadSentinelIgnores();
    }
    if (total <= 0) sentNoiseOffset = 0;
    renderNoiseList(ignores, total);
    $("sentNoiseCount").textContent = String(total);
    if (activeSentSubTab === "noise") {
      updatePager($("sentNoisePager"), { ...res, total }, (off) => {
        sentNoiseOffset = off;
        loadSentinelIgnores();
      });
    }
  } catch (e) { toast(e.message); }
}

export function refreshSentinelView(auto = false) {
  if (activeSentSubTab === "noise") {
    if (auto) return;
    return loadSentinelIgnores();
  }
  return loadSentinelEvents();
}

export function syncSentinelLiveBadges() {
  if (state.sentinel) renderSentinelLiveBwAndMode(state.sentinel);
}

function initSentinelConfigControls() {
  $("sentStrategy").onchange = (e) => { updateStrategyUI(e.target.value); schedulePushSentinelConfig(); };
  if ($("sentNoiseFilter")) {
    $("sentNoiseFilter").onchange = async (e) => {
      const mode = e.target.value;
      updateNoiseFilterUI(mode, { refresh: false });
      updateSentinelFoldSummaries();
      if (mode === "speech") {
        await refreshRecognitionModels();
        if (!recModelsState || !recModelsState.core_ready) {
          toast("组合语音识别需要可选依赖 sherpa-onnx 与 Silero VAD 模型，请先在下方安装/下载");
          renderRecognitionModels();
          return;
        }
      }
      schedulePushSentinelConfig();
    };
  }
  if ($("btnCopyRecCmd")) {
    $("btnCopyRecCmd").onclick = async () => {
      const cmd = ($("sentRecInstallCmd") && $("sentRecInstallCmd").textContent) || "pip install sherpa-onnx";
      try { await navigator.clipboard.writeText(cmd); toast("已复制安装命令"); }
      catch (_) { toast(cmd); }
    };
  }
  $("sentMode").onchange = schedulePushSentinelConfig;
  if ($("sentThresholdMode")) {
    $("sentThresholdMode").onchange = (e) => {
      const mode = e.target.value;
      updateThresholdModeUI(mode);
      if (mode === "manual" && state.sentinel && state.sentinel.manual_floor_db == null) {
        const a = state.sentinel.auto_analysis || {};
        if ($("sentManualFloor") && a.floor_db != null) $("sentManualFloor").value = Number(a.floor_db).toFixed(1);
        if ($("sentManualSnr") && a.auto_snr_db != null) $("sentManualSnr").value = Number(a.auto_snr_db).toFixed(1);
        if ($("sentManualStrong")) {
          const base = a.auto_snr_db != null ? Number(a.auto_snr_db) : (Number($("sentManualSnr")?.value) || 9);
          const strong = a.strong_snr_db != null ? Math.max(base, Number(a.strong_snr_db)) : Math.max(base, 14);
          $("sentManualStrong").value = strong.toFixed(1);
        }
      }
      clampManualStrongToSnr();
      schedulePushSentinelConfig();
    };
  }
  attachSteppableNumInput($("sentManualFloor"), { min: -120, max: -10, step: 1, fineStep: 0.5, decimals: 1, onCommit: schedulePushSentinelConfig });
  attachSteppableNumInput($("sentManualSnr"), { min: 3, max: 30, step: 0.5, fineStep: 0.1, decimals: 1, onCommit: () => { clampManualStrongToSnr(); schedulePushSentinelConfig(); } });
  attachSteppableNumInput($("sentManualStrong"), { min: 3, max: 40, step: 0.5, fineStep: 0.1, decimals: 1, onCommit: () => { clampManualStrongToSnr(); schedulePushSentinelConfig(); } });
  attachSteppableNumInput($("sentHangover"), { min: 0.5, max: 30, step: 0.5, fineStep: 0.1, decimals: 1, onCommit: schedulePushSentinelConfig });
  attachSteppableNumInput($("sentMaxRec"), { min: 5, max: 600, step: 5, fineStep: 1, onCommit: schedulePushSentinelConfig });
  attachSteppableNumInput($("sentCooldown"), { min: 0, max: 600, step: 5, fineStep: 1, onCommit: schedulePushSentinelConfig });

  async function addCustomPatrolBand() {
    const startTxt = $("customBandStart").value.trim();
    const endTxt = $("customBandEnd").value.trim();
    if (!startTxt || !endTxt) { toast("请输入起始与结束频率，如 144M 和 146M"); return; }
    const stepHz = parseHzInput($("customBandStep").value) || 25000;
    try {
      const r = await api("/api/sentinel/control", {
        action: "add_band",
        start_text: startTxt, end_text: endTxt, step_hz: stepHz,
        label: $("customBandLabel").value.trim(), enabled: true,
      });
      if (r.sentinel) renderSentinelState(r.sentinel, true);
      $("customBandStart").value = ""; $("customBandEnd").value = ""; $("customBandLabel").value = "";
      toast("已添加并启用自定义巡逻频段");
    } catch (e) { toast(e.message); }
  }
  $("btnAddCustomBand").onclick = addCustomPatrolBand;
  [$("customBandStart"), $("customBandEnd"), $("customBandLabel"), $("customBandStep")].forEach((el) => {
    el.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); addCustomPatrolBand(); } });
  });
}

function initSentinelMonitorControls() {
  $("btnSentAudioToggle").onclick = async () => {
    const nextOn = !$("btnSentAudioToggle").classList.contains("active");
    try {
      const r = await api("/api/sentinel/control", { action: "configure", monitor_audio: nextOn });
      if (r.sentinel) renderSentinelState(r.sentinel, false);
      toast(nextOn ? "🔊 已开启循环监听实时出声" : "🔇 已静音循环监听实时声音");
    } catch (e) { toast(e.message); }
  };
  $("sentModePills").querySelectorAll("button[data-smode]").forEach((btn) => {
    btn.onclick = async () => {
      const m = btn.dataset.smode;
      try {
        const r = await api("/api/sentinel/control", { action: "configure", monitor_mode: m });
        if (r.sentinel) renderSentinelState(r.sentinel, false);
        toast(m === "AUTO" ? "监听解调已设为自动匹配" : `监听解调已实时切换为 ${m}`);
      } catch (e) { toast(e.message); }
    };
  });
}

function initSentinelActions() {
  $("sentSubArchive").onclick = () => { switchSentSubTab("archive"); loadSentinelEvents(); };
  $("sentSubNoise").onclick = () => { switchSentSubTab("noise"); loadSentinelIgnores(); };
  attachSteppableNumInput($("newNoiseTol"), { min: 1, max: 500, step: 5, fineStep: 1 });

  $("btnAddNoise").onclick = async () => {
    const fTxt = $("newNoiseFreq").value.trim(); if (!fTxt) { toast("请输入频率，如 125.5M"); return; }
    try {
      const r = await api("/api/sentinel/events", {
        action: "ignore", freq_text: fTxt,
        tolerance_hz: Math.round((Number($("newNoiseTol").value) || 25) * 1000),
        reason: $("newNoiseReason").value.trim() || "手动添加噪音",
      });
      renderSentinelState(r.sentinel, true);
      $("newNoiseFreq").value = ""; $("newNoiseReason").value = "";
      await loadSentinelIgnores();
      toast("已添加至噪音屏蔽名单");
    } catch (e) { toast(e.message); }
  };
  $("btnResetBaseline").onclick = async () => {
    try { renderSentinelState((await api("/api/sentinel/control", { action: "reset_baseline" })).sentinel, false); toast("环境基线已重置，下轮巡检将重新多轮学习"); }
    catch (e) { toast(e.message); }
  };
  $("btnRefreshEvents").onclick = () => {
    if (activeSentSubTab === "noise") loadSentinelIgnores();
    else loadSentinelEvents();
  };
  $("btnClearEvents").onclick = async () => {
    try {
      if (activeSentSubTab === "noise") {
        if (!confirm("清空所有已标定的噪音屏蔽名单？")) return;
        const res = await api("/api/sentinel/events", { action: "clear_ignores" });
        if (res.sentinel) renderSentinelState(res.sentinel, true);
        sentNoiseOffset = 0;
        await loadSentinelIgnores();
        toast("已清空噪音名单");
      } else {
        if (!confirm("清空所有循环监听归档？")) return;
        await api("/api/sentinel/events", { action: "clear" });
        sentEventsOffset = 0;
        loadSentinelEvents();
      }
    } catch (e) { toast(e.message); }
  };
  $("btnSentinelSkip").onclick = async () => {
    try { await api("/api/sentinel/control", { action: "skip", ignore: false }); toast("已跳过当前信号（不存档）"); }
    catch (e) { toast(e.message); }
  };
  $("btnSentinelSkipIgnore").onclick = async () => {
    try { await api("/api/sentinel/control", { action: "skip", ignore: true }); toast("已标为噪音并跳过（不存档）"); }
    catch (e) { toast(e.message); }
  };
  $("btnSentinelToggle").onclick = async () => {
    const running = isSentinelActive();
    try {
      if (!running && $("sentNoiseFilter")?.value === "speech" && !isSpeechCoreReady()) {
        $("foldSentStrategy").open = true;
        toast("请先安装 sherpa-onnx 并下载 Silero VAD 核心模型，或切换其他过滤策略");
        return;
      }
      const cfg = collectSentinelConfig();
      if (!running && cfg.watch_mode === "patrol" && !cfg.bands.some((b) => b.enabled)) {
        $("foldSentBands").open = true;
        toast("请先勾选至少一个巡逻频段，或添加自定义频段");
        return;
      }
      const res = await api("/api/sentinel/control", { action: running ? "stop" : "start", ...cfg });
      if (res.state) appHooks.applyState(res.state);
      if (res.sentinel) renderSentinelState(res.sentinel, true);
      toast(res.sentinel.running ? "🛡️ 后台循环监听已启动" : "已停止循环监听，切回人工模式");
    } catch (e) { toast(e.message); }
  };
}

export function initSentinel() {
  sentMiniCanvas = $("sentMiniCanvas");
  smCtx = sentMiniCanvas.getContext("2d");
  initSentinelConfigControls();
  initSentinelMonitorControls();
  initSentinelActions();
  const archView = $("sentArchiveView");
  if (archView) archView.addEventListener("scroll", hideFloatingHealthTip, { passive: true });
  document.addEventListener("click", hideFloatingHealthTip);
}
