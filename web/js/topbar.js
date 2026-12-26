/**
 * Topbar global controls:
 * - Global Volume & Mute (0~200%)
 * - Global AI Denoise Popover & On-Demand Model Downloader
 * - Global System Settings Modal (RF Span, IF BW, FFT, RF Gain, PPM, Factory Reset)
 * - Device Badge & Hot-Plug Reconnect
 */

import { syncAudioRouting } from "./audio.js";
import { escapeHtml, fmtCompactHz, formatAiDeviceLabel, parseHzInput } from "./format.js";
import { attachSteppableHzInput, attachSteppableInput, attachSteppableNumInput, bindModal } from "./inputs.js";
import {
  $, api, appHooks, applyUiSettings, getAiProfiles, resetUiSettingsLoaded, state, toast,
} from "./state.js";

let aiPollTimer = null;
let volSaveTimer = null;

export function handleAiActionError(err) {
  if (err && err.data && err.data.ai) {
    state.ai = err.data.ai;
    updateAiModelUI();
  }
  toast(err && err.message ? err.message : String(err));
  if (err && (err.code === "MODEL_NOT_DOWNLOADED" || err.code === "MISSING_DEPS")) {
    openAiPopover();
  }
}

export function syncAiTriggerBtn() {
  const btn = $("btnAiTogglePop");
  const ai = state.ai;
  const isDl = !!(ai && ai.any_downloading);
  btn.classList.toggle("active", !!state.ai_denoise);
  if (isDl) btn.textContent = "⏳ AI 降噪 ▾";
  else if (state.ai_denoise) btn.textContent = "✨ AI 降噪 · 开 ▾";
  else btn.textContent = "✨ AI 降噪 ▾";

  const pMeta = getAiProfiles().find((p) => p.id === state.ai_denoise_profile);
  const pct = Math.round((state.ai_denoise_strength ?? 0.92) * 100);
  btn.title = state.ai_denoise
    ? `全局 AI 降噪已开启 · ${pMeta ? pMeta.label : state.ai_denoise_profile} (${pct}%) — 点击展开设置`
    : "点击展开全局 AI 降噪设置（开关、模型选择与按需下载）";
}

export function syncTopbarStreamState() {
  $("chkAiDenoise").checked = !!state.ai_denoise;
  syncAiTriggerBtn();
}

function updateAiModelUI() {
  syncTopbarStreamState();
  if ($("aiPopover").classList.contains("open")) renderAiPopover();
}

function renderAiPopover() {
  const ai = state.ai;
  if (!ai) return;
  const rt = $("aiPopRuntime");
  if (!ai.available) {
    rt.textContent = "未安装 PyTorch";
    rt.classList.add("warn");
  } else {
    rt.classList.remove("warn");
    rt.textContent = formatAiDeviceLabel(ai);
  }
  const hint = $("aiDepHint");
  if (ai.missing_deps && ai.missing_deps.length) {
    hint.style.display = "flex";
    $("aiInstallCmd").textContent = ai.install_cmd || `pip install ${ai.missing_deps.join(" ")}`;
  } else {
    hint.style.display = "none";
  }

  const models = ai.models || [];
  const byId = Object.fromEntries(models.map((m) => [m.id, m]));
  const listEl = $("aiProfileList");
  listEl.innerHTML = "";

  getAiProfiles().forEach((p) => {
    const m = byId[p.model] || { id: p.model, deps_ok: false, missing_deps: ["torch"], downloaded: false, downloading: false, progress: 0 };
    const isSel = state.ai_denoise_profile === p.id;
    const row = document.createElement("div");
    row.className = "ai-p-row" + (isSel ? " selected" : "");

    let actHtml = "";
    if (m.downloading) {
      const pct = Math.max(2, Math.min(99, Math.round((m.progress || 0) * 100)));
      actHtml = `
        <span style="font-size:10px;font-family:var(--mono);color:var(--accent);">${pct}%</span>
        <div class="ai-m-bar" style="width:68px;"><div class="ai-m-bar-fill" style="width:${pct}%"></div></div>
      `;
    } else if (!m.deps_ok) {
      const depsStr = escapeHtml((m.missing_deps || []).join(", "));
      const depsSlash = escapeHtml((m.missing_deps || []).join("/"));
      actHtml = `<span class="ai-m-miss" title="需安装: ${depsStr}">缺 ${depsSlash}</span>`;
    } else if (m.downloaded) {
      actHtml = `<span class="ai-m-ok">${isSel ? "✓ 使用中" : "✓ 已就绪"}</span>`;
    } else {
      actHtml = `<button data-dl="${escapeHtml(m.id)}" class="active" style="padding:2px 8px;font-size:11px;">⬇ 下载</button>`;
    }

    row.innerHTML = `
      <div class="ai-p-left">
        <span class="ai-p-dot"></span>
        <div class="ai-m-info">
          <div class="ai-m-name" style="font-size:12px;">${escapeHtml(p.label)}</div>
          <div class="ai-m-desc" style="font-size:10.5px;">${escapeHtml(p.sub)}</div>
          ${m.error ? `<div class="ai-m-err">${escapeHtml(m.error)}</div>` : ""}
        </div>
      </div>
      <div class="ai-m-act" style="min-width:68px;">${actHtml}</div>
    `;

    const dlBtn = row.querySelector("button[data-dl]");
    if (dlBtn) dlBtn.onclick = (ev) => { ev.stopPropagation(); triggerAiModelDownload(m.id); };
    row.onclick = () => {
      if (!m.deps_ok) { toast(`缺少依赖 (${(m.missing_deps || []).join(", ")})，请先安装`); return; }
      if (!m.downloaded) { if (!m.downloading) triggerAiModelDownload(m.id); return; }
      commitLiveDenoiseProfile(p.id);
    };
    listEl.appendChild(row);
  });

  const downloadableMissing = models.filter((m) => m.deps_ok && !m.downloaded);
  const totalMissingMb = downloadableMissing.reduce((acc, m) => acc + Number(m.size_mb || 0), 0);
  const foot = $("aiVadFoot");
  if (ai.any_downloading) {
    foot.style.display = "flex";
    foot.innerHTML = `<span style="color:var(--muted);">模型下载中</span><span style="font-family:var(--mono);color:var(--accent);font-size:10px;">⏳ 请稍候...</span>`;
  } else if (downloadableMissing.length > 1) {
    foot.style.display = "flex";
    foot.innerHTML = `<span style="color:var(--muted);">还有 ${downloadableMissing.length} 个降噪模型未下载</span><button id="btnAiDownloadAll" class="active" style="padding:2px 8px;font-size:10.5px;">⬇ 全部下载 (${totalMissingMb.toFixed(1)}M)</button>`;
    const btnAll = $("btnAiDownloadAll");
    if (btnAll) btnAll.onclick = (ev) => { ev.stopPropagation(); triggerAiModelDownload("all"); };
  } else {
    foot.style.display = "none";
    foot.innerHTML = "";
  }
}

function startAiModelPoll() {
  if (aiPollTimer) return;
  aiPollTimer = setInterval(async () => {
    try {
      const res = await api("/api/ai/models");
      if (res.ai) {
        const wasDl = !!(state.ai && state.ai.any_downloading);
        state.ai = res.ai;
        updateAiModelUI();
        if (!res.ai.any_downloading) {
          clearInterval(aiPollTimer); aiPollTimer = null;
          if (wasDl) toast("✅ AI 模型已准备就绪");
        }
      }
    } catch (_) {
      clearInterval(aiPollTimer); aiPollTimer = null;
    }
  }, 500);
}

async function openAiPopover() {
  $("aiPopover").classList.add("open");
  try {
    const res = await api("/api/ai/models");
    if (res.ai) state.ai = res.ai;
  } catch (_) {}
  updateAiModelUI();
  if (state.ai && state.ai.any_downloading) startAiModelPoll();
}

function closeAiPopover() {
  $("aiPopover").classList.remove("open");
}

async function triggerAiModelDownload(modelId) {
  try {
    const res = await api("/api/ai/models/download", { model: modelId });
    if (res.ai) state.ai = res.ai;
    updateAiModelUI();
    if (state.ai && state.ai.any_downloading) startAiModelPoll();
  } catch (e) { toast(e.message); }
}

async function setAiDenoiseEnabled(wantEnabled) {
  try {
    const pct = Math.max(20, Math.min(100, Number($("inpDenoiseStr").value) || 92));
    const next = await api("/api/ai/denoise", { enabled: !!wantEnabled, profile: state.ai_denoise_profile, strength: pct / 100 });
    appHooks.applyState(next);
    const pMeta = getAiProfiles().find((p) => p.id === next.ai_denoise_profile);
    toast(next.ai_denoise ? `✨ 已开启全局 AI 降噪 · ${pMeta ? pMeta.label : next.ai_denoise_profile} (${pct}%)` : "已关闭全局 AI 降噪");
  } catch (e) {
    $("chkAiDenoise").checked = !!state.ai_denoise;
    handleAiActionError(e);
  }
}

async function commitLiveDenoiseProfile(prof) {
  try {
    const next = await api("/api/ai/denoise", { profile: prof });
    appHooks.applyState(next);
    const pMeta = getAiProfiles().find((p) => p.id === prof);
    toast(`已切换 AI 模型：${pMeta ? pMeta.label : prof}`);
  } catch (err) {
    handleAiActionError(err);
  }
  updateAiModelUI();
}

async function commitLiveDenoiseStrength(pct) {
  try {
    const n = await api("/api/ai/denoise", { strength: pct / 100 });
    state.ai_denoise_strength = n.ai_denoise_strength;
    if (document.activeElement !== $("inpDenoiseStr")) $("inpDenoiseStr").value = String(pct);
    syncAiTriggerBtn();
  } catch (err) { toast(err.message); }
}

function commitGlobalVolume(pct, persistNow = false) {
  const clampedPct = Math.max(0, Math.min(200, Math.round(Number(pct) || 0)));
  const v = clampedPct / 100;
  state.audioLocalLockUntil = performance.now() + 350;
  state.volume = v;
  state.muted = false;
  $("rngVol").value = String(clampedPct);
  $("valVol").textContent = `${clampedPct}%`;
  syncAudioRouting();
  clearTimeout(volSaveTimer);
  const push = async () => {
    try { await api("/api/audio", { volume: v, muted: false }); }
    catch (err) { toast(err.message); }
  };
  if (persistNow) push();
  else volSaveTimer = setTimeout(push, 80);
}

export async function reconnectDevice() {
  const btns = [$("btnReconnect"), $("btnOfflineReconnect")].filter(Boolean);
  const prevLabels = btns.map((b) => b.textContent);
  btns.forEach((b) => { b.disabled = true; b.textContent = "检测中..."; });
  try {
    const next = await api("/api/hardware/reconnect", {});
    appHooks.applyState(next);
    toast(`📡 已连接设备: ${next.device?.tuner || next.device?.name || "RTL-SDR"}`);
  } catch (e) { toast(e.message); }
  finally {
    btns.forEach((b, i) => { b.disabled = false; b.textContent = prevLabels[i]; });
  }
}

async function commitManualGain(valDb) {
  const gains = state.device?.available_gains_db || [];
  let v = Number(valDb);
  if (!Number.isFinite(v)) return;
  if (gains.length) v = Math.max(gains[0], Math.min(gains[gains.length - 1], v));
  state.last_manual_gain_db = v;
  try { appHooks.applyState(await api("/api/hardware", { gain_db: v })); } catch (err) { toast(err.message); }
}

function stepManualGain(dir) {
  if ($("inpGainDb").disabled) return;
  const gains = state.device?.available_gains_db || [];
  const cur = Number($("inpGainDb").value);
  const base = Number.isFinite(cur) ? cur : (state.last_manual_gain_db ?? 28.0);
  if (gains.length) {
    let bestIdx = 0, bestDiff = Infinity;
    for (let i = 0; i < gains.length; i++) {
      const d = Math.abs(gains[i] - base);
      if (d < bestDiff) { bestDiff = d; bestIdx = i; }
    }
    const nextIdx = Math.max(0, Math.min(gains.length - 1, bestIdx + dir));
    $("inpGainDb").value = gains[nextIdx].toFixed(1);
    commitManualGain(gains[nextIdx]);
  } else {
    const next = Math.max(0, Math.min(50, Math.round((base + dir) * 10) / 10));
    $("inpGainDb").value = next.toFixed(1);
    commitManualGain(next);
  }
}

export function applyTopbarState() {
  if ([...$("selSpan").options].some((o) => Number(o.value) === state.sample_rate_hz)) $("selSpan").value = String(state.sample_rate_hz);
  if ([...$("selFft").options].some((o) => Number(o.value) === state.fft_size)) $("selFft").value = String(state.fft_size);

  const ifAuto = !state.if_bandwidth_hz;
  $("chkIfAuto").checked = ifAuto;
  $("inpIfBw").disabled = ifAuto || !(state.device && state.device.supports_bandwidth);
  if (document.activeElement !== $("inpIfBw")) {
    $("inpIfBw").value = fmtCompactHz(state.if_bandwidth_hz || state.sample_rate_hz);
  }

  const rbwHz = state.sample_rate_hz / Math.max(1, state.fft_size || 4096);
  const actualIfHz = state.if_bandwidth_hz || state.sample_rate_hz;
  const ifTipTxt = state.if_bandwidth_hz ? `手动 (${fmtCompactHz(state.if_bandwidth_hz)})` : `自动 (${fmtCompactHz(actualIfHz)})`;
  const rbwTxt = rbwHz >= 1000 ? `${(rbwHz / 1000).toFixed(2)} kHz/bin` : `${rbwHz.toFixed(0)} Hz/bin`;

  if (state.device && state.device_connected) {
    $("devBadge").textContent = `${state.device.tuner || state.device.name}`;
    $("devBadge").classList.remove("warn");
    $("btnReconnect").style.display = "none";
    const rngTxt = `${(state.device.freq_min_hz / 1e6).toFixed(2)} ~ ${(state.device.freq_max_hz / 1e6).toFixed(1)} MHz`;
    $("hwRangeTxt").textContent = rngTxt;
    $("devInfoTip").innerHTML = `
      <div><b>设备名称：</b>${escapeHtml(state.device.name)} (${escapeHtml(state.device.backend)})</div>
      <div><b>调谐芯片：</b>${escapeHtml(state.device.tuner || "--")}</div>
      <div><b>频率范围：</b>${rngTxt}</div>
      <div><b>采样带宽：</b>${(state.sample_rate_hz / 1e6).toFixed(2)} MHz（上限 ${(state.device.max_sample_rate_hz / 1e6).toFixed(2)} MHz）</div>
      <div><b>硬件 IF：</b>${ifTipTxt}</div>
      <div><b>FFT 点数：</b>${state.fft_size} 点</div>
      <div><b>频率分辨率：</b>${rbwTxt}</div>
    `;
    if (state.device.supports_manual_gain && state.device.available_gains_db.length) {
      $("gainAgcBadge").style.display = "none";
      $("gainManualWrap").style.display = "flex";
      const gains = state.device.available_gains_db;
      const gMin = gains[0], gMax = gains[gains.length - 1];
      const gainAuto = state.gain_db === null || state.gain_db === undefined;
      $("chkGainAuto").checked = gainAuto;
      $("inpGainDb").disabled = gainAuto;
      $("inpGainDb").min = String(gMin); $("inpGainDb").max = String(gMax);
      $("inpGainDb").title = `关闭自动后可直接输入或用滚轮/↑↓键调节 RF 增益 (${gMin.toFixed(1)} ~ ${gMax.toFixed(1)} dB，自动贴合硬件步进)`;
      if (!gainAuto) state.last_manual_gain_db = Number(state.gain_db);
      if (document.activeElement !== $("inpGainDb")) {
        const dispGain = !gainAuto ? Number(state.gain_db) : (state.last_manual_gain_db ?? gains[Math.floor(gains.length * 0.55)]);
        $("inpGainDb").value = Number(dispGain).toFixed(1);
      }
    } else {
      $("gainAgcBadge").style.display = "";
      $("gainManualWrap").style.display = "none";
    }
  } else {
    $("devBadge").textContent = state.reconnecting ? "重连 SDR 中..." : "未连接 SDR";
    $("devBadge").classList.add("warn");
    $("btnReconnect").style.display = "";
    $("devInfoTip").innerHTML = `
      <div><b>状态：</b>${state.reconnecting ? "USB 断流自动重连中" : "离线模式（未检测到 SDR）"}</div>
      ${state.device_error ? `<div><b>详情：</b>${escapeHtml(state.device_error)}</div>` : ""}
      <div><b>采样带宽：</b>${(state.sample_rate_hz / 1e6).toFixed(2)} MHz</div>
      <div><b>硬件 IF：</b>${ifTipTxt}</div>
      <div><b>FFT 点数：</b>${state.fft_size} 点</div>
      <div><b>参考分辨率：</b>${rbwTxt}</div>
    `;
    $("hwRangeTxt").textContent = "未连接设备";
    $("gainAgcBadge").style.display = "";
    $("gainManualWrap").style.display = "none";
  }

  $("rngVol").value = String(Math.round(state.volume * 100));
  $("valVol").textContent = `${Math.round(state.volume * 100)}%`;
  syncAudioRouting();

  if (state.ai && state.ai.available) {
    $("gpuBadge").style.display = "inline-flex";
    $("gpuBadge").textContent = formatAiDeviceLabel(state.ai, "GPU: ");
  } else {
    $("gpuBadge").style.display = "none";
  }

  if (typeof state.ai_denoise_strength === "number") {
    const pct = Math.round(state.ai_denoise_strength * 100);
    if (document.activeElement !== $("inpDenoiseStr")) $("inpDenoiseStr").value = String(pct);
  }
  updateAiModelUI();
  if (state.ai && state.ai.any_downloading) startAiModelPoll();
  if (document.activeElement !== $("inpPpm")) $("inpPpm").value = String(state.ppm || 0);
}

export function initTopbar() {
  // Volume & Mute
  $("rngVol").oninput = (e) => commitGlobalVolume(e.target.value, false);
  $("rngVol").onchange = (e) => commitGlobalVolume(e.target.value, true);
  $("rngVol").addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const step = ev.shiftKey ? 1 : 5;
    commitGlobalVolume((Number($("rngVol").value) || 0) + (ev.deltaY < 0 ? step : -step), false);
  }, { passive: false });
  $("btnMute").onclick = async () => {
    const nextMuted = !state.muted;
    state.audioLocalLockUntil = performance.now() + 350;
    state.muted = nextMuted;
    syncAudioRouting();
    try { appHooks.applyState(await api("/api/audio", { muted: nextMuted })); }
    catch (e) { toast(e.message); }
  };

  // AI Denoise Popover
  $("btnAiTogglePop").onclick = (e) => {
    e.stopPropagation();
    if ($("aiPopover").classList.contains("open")) closeAiPopover();
    else openAiPopover();
  };
  document.addEventListener("click", (e) => {
    if (!$("aiDropWrap").contains(e.target)) closeAiPopover();
  });
  $("chkAiDenoise").onchange = (e) => setAiDenoiseEnabled(e.target.checked);
  attachSteppableNumInput($("inpDenoiseStr"), { min: 20, max: 100, step: 5, fineStep: 1, onCommit: commitLiveDenoiseStrength });
  $("btnCopyAiCmd").onclick = async () => {
    const cmd = $("aiInstallCmd").textContent;
    try { await navigator.clipboard.writeText(cmd); toast("已复制安装命令"); }
    catch (_) { toast(cmd); }
  };

  // Device reconnect & System Settings Modal
  $("btnReconnect").onclick = reconnectDevice;
  bindModal("sysSettingsModal", "btnSysSettings", "btnCloseSysSettings", closeAiPopover);

  $("selSpan").onchange = async (e) => { try { appHooks.applyState(await api("/api/hardware", { sample_rate_hz: Number(e.target.value) })); } catch (err) { toast(err.message); } };
  $("selFft").onchange = async (e) => { try { const n = await api("/api/hardware", { fft_size: Number(e.target.value) }); appHooks.applyState(n); toast(`FFT 已设为 ${n.fft_size} 点`); } catch (err) { toast(err.message); } };

  attachSteppableHzInput($("inpIfBw"), {
    min: 100_000, max: 8_000_000,
    deltaFn: (v) => (v < 1_000_000 ? 50_000 : 100_000),
    onCommit: async (hz) => { try { appHooks.applyState(await api("/api/hardware", { if_bandwidth_hz: hz })); } catch (e) { toast(e.message); } },
  });
  $("chkIfAuto").onchange = async (e) => {
    const isAuto = e.target.checked;
    $("inpIfBw").disabled = isAuto;
    const reqBw = isAuto ? null : (parseHzInput($("inpIfBw").value) || state.sample_rate_hz);
    try { appHooks.applyState(await api("/api/hardware", { if_bandwidth_hz: reqBw })); } catch (err) { toast(err.message); }
  };
  attachSteppableNumInput($("inpPpm"), {
    min: -150, max: 150, step: 1, fineStep: 1,
    onCommit: async (v) => { try { appHooks.applyState(await api("/api/hardware", { ppm: v })); } catch (err) { toast(err.message); } },
  });

  $("chkGainAuto").onchange = async (e) => {
    const isAuto = e.target.checked;
    $("inpGainDb").disabled = isAuto;
    if (isAuto) {
      try { appHooks.applyState(await api("/api/hardware", { gain_db: null })); } catch (err) { toast(err.message); }
    } else {
      const cur = Number($("inpGainDb").value);
      commitManualGain(Number.isFinite(cur) ? cur : (state.last_manual_gain_db ?? 28.0));
    }
  };
  attachSteppableInput($("inpGainDb"), {
    cursor: "ns-resize",
    onStep: (dir) => stepManualGain(dir),
    onEnter: () => commitManualGain(Number($("inpGainDb").value)),
    onChange: () => commitManualGain(Number($("inpGainDb").value)),
  });

  $("btnResetAllSettings").onclick = async () => {
    if (!confirm("确定将所有调谐、音频、AI降噪、硬件、预录及循环监听设置恢复为默认值吗？（不会删除已保存的录制文件、收藏夹与归档）")) return;
    try {
      const next = await api("/api/settings/reset", {});
      resetUiSettingsLoaded();
      appHooks.applyState(next);
      if (next.ui_settings) applyUiSettings(next.ui_settings, true);
      if (next.sentinel) appHooks.renderSentinelState(next.sentinel, true);
      appHooks.setZoom(1.0);
      if (state.latestSpecU8) appHooks.autoRangeSpec(false, false);
      $("sysSettingsModal").classList.remove("open");
      toast("✅ 所有设置已恢复为出厂默认值");
    } catch (e) { toast(e.message); }
  };
}
