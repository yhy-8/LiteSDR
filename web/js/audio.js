/**
 * Pure Web Audio Engine & Unified 3-Page Audio Router:
 * - Streams live / sentinel 48 kHz mono s16le PCM directly from `/api/audio/stream?source=...`
 *   to the browser using Web Audio API (zero host soundcard / PipeWire / ALSA dependency;
 *   works identically on localhost, remote LAN Raspberry Pi, phones, and headless servers).
 * - Uses AudioWorklet (`pcm_worklet.js`) on any secure context (regardless of 44.1 / 48 / 96 kHz
 *   hardware rate) with smooth fractional resampling + soft PLL drift control.
 * - On plain LAN HTTP origins (`http://192.168.x.x:8080`, where AudioWorklet is unavailable),
 *   uses a coalesced 48 ms overlap-add crossfaded `AudioBufferSourceNode` scheduler with
 *   `playbackRate` soft PLL so 44.1 kHz devices and long listening sessions stay click-free.
 * - Unifies global 0~200% volume & mute across live Web Audio streams AND all `<audio>`
 *   preview/replay elements, strictly muting inactive tabs with 0 ms latency.
 */

import { ICON_VOL_OFF, ICON_VOL_ON } from "./format.js";
import { $, isSentinelActive, state } from "./state.js";

const STREAM_SAMPLE_RATE = 48000;
const FALLBACK_CHUNK_SAMPLES = 2304;  // 48 ms @ 48 kHz (~21 nodes/sec)
const FALLBACK_XFADE_SAMPLES = 144;   // 3 ms overlap-add crossfade (hides 44.1k resampler seams)
const FALLBACK_TARGET_LAG_SEC = 0.135;
const FALLBACK_MAX_LAG_SEC = 0.38;

let audioCtx = null;
let liveGainNode = null;
let workletNode = null;
let workletState = "idle"; // "idle" | "loading" | "ready" | "fallback"
let workletReadyPromise = null;
const mediaElementGains = new WeakMap();

// Coalesced overlap-add PLL fallback scheduler state (plain LAN HTTP)
const scheduledSources = new Set();
let fbPending = new Float32Array(0);
let fbOverlapTail = null;
let nextPlayTime = 0;

// Streaming fetch lifecycle
let activeStreamSource = null;
let streamAbort = null;
let streamSeq = 0;
let reconnectTimer = null;
let streamRetryDelayMs = 1000;

function isContextNeedsResume(ctx) {
  return !!ctx && (ctx.state === "suspended" || ctx.state === "interrupted");
}

function ensureAudioContext() {
  if (!audioCtx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    try {
      audioCtx = new AC({ sampleRate: STREAM_SAMPLE_RATE, latencyHint: "interactive" });
    } catch (_) {
      try { audioCtx = new AC(); } catch (__) { return null; }
    }
    liveGainNode = audioCtx.createGain();
    liveGainNode.gain.value = computeLiveGain();
    liveGainNode.connect(audioCtx.destination);
    audioCtx.addEventListener("statechange", () => {
      updateAutoplayUnlockUI();
      if (audioCtx && audioCtx.state === "running") {
        syncLiveStreamConnection();
      }
    });
  }
  return audioCtx;
}

function computeLiveGain() {
  const vol = Math.max(0, Math.min(2.0, Number(state.volume) || 0));
  return (!state.muted && vol > 0) ? vol : 0.0;
}

function ensureWorkletOrFallback(ctx) {
  if (!ctx || workletState === "ready" || workletState === "fallback") return null;
  if (workletState === "loading") return workletReadyPromise;
  // AudioWorklet requires a secure context (localhost / HTTPS), but handles ANY device sampleRate.
  if (!ctx.audioWorklet) {
    workletState = "fallback";
    return null;
  }
  workletState = "loading";
  workletReadyPromise = ctx.audioWorklet.addModule("/js/pcm_worklet.js")
    .then(() => {
      if (!audioCtx || !liveGainNode) { workletState = "fallback"; return; }
      workletNode = new AudioWorkletNode(audioCtx, "pcm-ring-player", {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [1],
      });
      workletNode.connect(liveGainNode);
      workletState = "ready";
    })
    .catch(() => {
      workletState = "fallback";
    })
    .finally(() => {
      workletReadyPromise = null;
    });
  return workletReadyPromise;
}

function scheduleFallbackChunk(ctx, chunk) {
  const now = ctx.currentTime;
  const xfade = FALLBACK_XFADE_SAMPLES;

  // Extreme burst guard (e.g. waking a backgrounded mobile tab):
  // snap back cleanly to target lag instead of oscillating on the ceiling edge.
  if (nextPlayTime > now + FALLBACK_MAX_LAG_SEC) {
    for (const src of scheduledSources) {
      try { src.stop(); src.disconnect(); } catch (_) {}
    }
    scheduledSources.clear();
    fbOverlapTail = null;
    nextPlayTime = now + FALLBACK_TARGET_LAG_SEC;
  }

  let hasOverlap = fbOverlapTail !== null;
  if (nextPlayTime < now + 0.015) {
    hasOverlap = false;
    fbOverlapTail = null;
    nextPlayTime = now + FALLBACK_TARGET_LAG_SEC;
  }

  const outLen = hasOverlap ? (xfade + chunk.length) : chunk.length;
  const bufData = new Float32Array(outLen);
  if (hasOverlap) {
    bufData.set(fbOverlapTail, 0);
    bufData.set(chunk, xfade);
  } else {
    bufData.set(chunk, 0);
  }

  // Save unmodified tail BEFORE applying fade-out ramp so next chunk's fade-in reconstructs exact waveform
  const nextTail = new Float32Array(xfade);
  nextTail.set(chunk.subarray(chunk.length - xfade));
  fbOverlapTail = nextTail;

  // Apply 3 ms fade-in at head and 3 ms fade-out at tail (prevents 44.1k resampler edge clicks & underrun pops)
  for (let k = 0; k < xfade; k++) {
    bufData[k] *= (k / xfade);
    bufData[outLen - xfade + k] *= (1.0 - k / xfade);
  }

  const lag = nextPlayTime - now;
  const rate = Math.max(0.994, Math.min(1.006, 1.0 + (lag - FALLBACK_TARGET_LAG_SEC) * 0.04));

  const buf = ctx.createBuffer(1, outLen, STREAM_SAMPLE_RATE);
  buf.copyToChannel(bufData, 0);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.playbackRate.value = rate;
  src.connect(liveGainNode);
  scheduledSources.add(src);
  src.onended = () => scheduledSources.delete(src);
  src.start(nextPlayTime);

  const advanceSamples = outLen - xfade;
  nextPlayTime += advanceSamples / (STREAM_SAMPLE_RATE * rate);
}

function pushSamplesToFallback(ctx, samples) {
  if (!liveGainNode || samples.length === 0) return;
  let merged = new Float32Array(fbPending.length + samples.length);
  merged.set(fbPending, 0);
  merged.set(samples, fbPending.length);

  // If a Wi-Fi burst delivers > 240 ms at once, drop stale leading samples and keep newest audio
  const maxBurst = FALLBACK_CHUNK_SAMPLES * 5;
  if (merged.length > maxBurst) {
    merged = merged.subarray(merged.length - maxBurst);
    fbOverlapTail = null;
  }

  let off = 0;
  while (merged.length - off >= FALLBACK_CHUNK_SAMPLES) {
    scheduleFallbackChunk(ctx, merged.subarray(off, off + FALLBACK_CHUNK_SAMPLES));
    off += FALLBACK_CHUNK_SAMPLES;
  }
  fbPending = off < merged.length ? merged.slice(off) : new Float32Array(0);
}

function pushDecodedPcm(samples) {
  if (!audioCtx || audioCtx.state !== "running" || samples.length === 0) return;
  if (workletState === "ready" && workletNode) {
    workletNode.port.postMessage({ type: "pcm", samples }, [samples.buffer]);
  } else {
    pushSamplesToFallback(audioCtx, samples);
  }
}

export function flushLiveAudio() {
  if (workletNode) {
    try { workletNode.port.postMessage({ type: "flush" }); } catch (_) {}
  }
  for (const src of scheduledSources) {
    try { src.stop(); src.disconnect(); } catch (_) {}
  }
  scheduledSources.clear();
  fbPending = new Float32Array(0);
  fbOverlapTail = null;
  nextPlayTime = 0;
}

function desiredLiveAudioSource() {
  const vol = Math.max(0, Math.min(2.0, Number(state.volume) || 0));
  if (state.muted || vol <= 0 || !state.device_connected) return null;
  if (state.activePage === "live" && !state.paused && !isSentinelActive()) return "live";
  // Only connect Sentinel audio while actively locked & recording (avoids silent idle TCP drops during patrol)
  if (
    state.activePage === "sentinel"
    && isSentinelActive()
    && state.sentinel?.phase === "recording"
    && state.sentinel?.monitor_audio !== false
  ) {
    return "sentinel";
  }
  return null;
}

function updateAutoplayUnlockUI() {
  const btn = $("btnAudioUnlock");
  if (!btn) return;
  const want = desiredLiveAudioSource() !== null;
  const blocked = want && (!audioCtx || audioCtx.state !== "running");
  btn.style.display = blocked ? "inline-flex" : "none";
}

function stopLiveStream(flush = true) {
  clearTimeout(reconnectTimer);
  reconnectTimer = null;
  activeStreamSource = null;
  streamSeq += 1;
  if (streamAbort) {
    try { streamAbort.abort(); } catch (_) {}
    streamAbort = null;
  }
  if (flush) flushLiveAudio();
}

function startLiveStream(source) {
  stopLiveStream(true);
  const ctx = ensureAudioContext();
  if (!ctx) return;
  ensureWorkletOrFallback(ctx);
  if (ctx.state !== "running") {
    updateAutoplayUnlockUI();
    return;
  }

  activeStreamSource = source;
  const seq = ++streamSeq;
  const ctrl = new AbortController();
  streamAbort = ctrl;

  (async () => {
    let carry = -1;
    try {
      if (workletReadyPromise) await workletReadyPromise;
      if (seq !== streamSeq) return;
      const resp = await fetch(`/api/audio/stream?source=${encodeURIComponent(source)}`, {
        signal: ctrl.signal,
        cache: "no-store",
      });
      if (!resp.ok || !resp.body) throw new Error(`HTTP ${resp.status}`);
      const reader = resp.body.getReader();
      while (seq === streamSeq) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value || value.byteLength === 0) continue;
        streamRetryDelayMs = 1000;

        let bytes = value;
        if (carry >= 0) {
          const merged = new Uint8Array(1 + value.byteLength);
          merged[0] = carry;
          merged.set(value, 1);
          bytes = merged;
          carry = -1;
        }
        const total = bytes.byteLength;
        const evenLen = total & ~1;
        if (total !== evenLen) carry = bytes[evenLen];
        const nSamples = evenLen >> 1;
        if (nSamples > 0) {
          const samples = new Float32Array(nSamples);
          const scale = 1 / 32768;
          for (let i = 0, j = 0; i < nSamples; i++, j += 2) {
            const s16 = ((bytes[j] | (bytes[j + 1] << 8)) << 16) >> 16;
            samples[i] = s16 * scale;
          }
          pushDecodedPcm(samples);
        }
      }
    } catch (err) {
      if (err && err.name === "AbortError") return;
    } finally {
      if (streamAbort === ctrl) streamAbort = null;
      if (seq === streamSeq && activeStreamSource === source) {
        activeStreamSource = null;
        if (desiredLiveAudioSource() === source && audioCtx && audioCtx.state === "running") {
          clearTimeout(reconnectTimer);
          const delay = streamRetryDelayMs;
          streamRetryDelayMs = Math.min(5000, Math.round(streamRetryDelayMs * 1.8));
          reconnectTimer = setTimeout(() => syncLiveStreamConnection(), delay);
        }
      }
    }
  })();
}

function syncLiveStreamConnection() {
  const want = desiredLiveAudioSource();
  if (!want) {
    if (activeStreamSource !== null || reconnectTimer !== null) stopLiveStream(true);
    updateAutoplayUnlockUI();
    return;
  }
  const ctx = ensureAudioContext();
  if (!ctx) return;
  if (isContextNeedsResume(ctx)) {
    ctx.resume().catch(() => {});
  }
  updateAutoplayUnlockUI();
  if (ctx.state !== "running") return;
  if (activeStreamSource !== want) {
    startLiveStream(want);
  }
}

export function unlockWebAudio() {
  const ctx = ensureAudioContext();
  if (!ctx) return;
  ensureWorkletOrFallback(ctx);
  if (isContextNeedsResume(ctx)) {
    ctx.resume().then(() => {
      updateAutoplayUnlockUI();
      syncLiveStreamConnection();
    }).catch(() => {});
  } else {
    updateAutoplayUnlockUI();
    syncLiveStreamConnection();
  }
}

function hookMediaElementGain(el) {
  if (!(el instanceof HTMLAudioElement) || mediaElementGains.has(el)) return;
  const ctx = ensureAudioContext();
  if (!ctx) return;
  if (isContextNeedsResume(ctx)) ctx.resume().catch(() => {});
  try {
    const src = ctx.createMediaElementSource(el);
    const gain = ctx.createGain();
    src.connect(gain);
    gain.connect(ctx.destination);
    el.volume = 1.0;
    mediaElementGains.set(el, gain);
  } catch (_) {}
}

function updateMuteButtonUI() {
  const btn = $("btnMute");
  if (!btn) return;
  btn.classList.toggle("danger", !!state.muted);
  if (state.muted || state.volume <= 0) {
    btn.innerHTML = ICON_VOL_OFF;
    btn.title = "当前已静音 — 点击取消静音 (快捷键: 空格)";
  } else {
    btn.innerHTML = ICON_VOL_ON;
    btn.title = "全局静音开关 (快捷键: 空格)";
  }
}

export function syncAudioRouting() {
  const vol = Math.max(0, Math.min(2.0, Number(state.volume) || 0));
  if (liveGainNode && audioCtx) {
    liveGainNode.gain.setTargetAtTime(computeLiveGain(), audioCtx.currentTime, 0.012);
  }
  document.querySelectorAll(".page audio").forEach((el) => {
    const pageEl = el.closest(".page");
    const ownerPage = pageEl ? pageEl.id.replace("page-", "") : "";
    const localMuted = el.dataset.localMuted === "1";
    const audible = (ownerPage === state.activePage) && !state.muted && !localMuted && vol > 0;
    el.muted = !audible;
    const g = mediaElementGains.get(el);
    if (g && audioCtx) {
      g.gain.setTargetAtTime(audible ? vol : 0.0, audioCtx.currentTime, 0.012);
    } else {
      el.volume = Math.min(1.0, vol);
    }
  });
  updateMuteButtonUI();
  syncLiveStreamConnection();
}

export function initAudioEvents() {
  const unlockBtn = $("btnAudioUnlock");
  if (unlockBtn) {
    unlockBtn.onclick = () => unlockWebAudio();
  }

  const onUserGesture = () => {
    if (!audioCtx || audioCtx.state !== "running") {
      unlockWebAudio();
    }
  };
  // Include click & touchend alongside pointerdown for iOS Safari WebKit autoplay compliance
  window.addEventListener("pointerdown", onUserGesture, { capture: true, passive: true });
  window.addEventListener("touchend", onUserGesture, { capture: true, passive: true });
  window.addEventListener("click", onUserGesture, { capture: true, passive: true });
  window.addEventListener("keydown", onUserGesture, { capture: true, passive: true });

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) {
      if (isContextNeedsResume(audioCtx)) {
        audioCtx.resume().catch(() => {});
      }
      syncLiveStreamConnection();
    }
  });

  document.addEventListener("play", (ev) => {
    if (ev.target instanceof HTMLAudioElement) {
      hookMediaElementGain(ev.target);
      syncAudioRouting();
    }
  }, true);

  window.addEventListener("pagehide", () => stopLiveStream(true));
  window.addEventListener("beforeunload", () => stopLiveStream(true));
}
