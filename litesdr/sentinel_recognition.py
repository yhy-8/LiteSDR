"""Deterministic combined signal recognition for Sentinel's speech-recognition filter.

Pipeline (no LLM or ASR required):
1. Spectrum gate: evaluate peak SNR inside the captured target channel window without
   notching centered 0 Hz AM/NFM carriers or latching onto out-of-channel neighbors.
2. Offline demodulate using the capture's inferred/configured mode (NFM/AM/WFM/USB/LSB)
   with narrowband fallback to 48 kHz preview audio.
3. Resample to 16 kHz and run Silero VAD (via optional sherpa-onnx + downloaded model)
   to verify real human speech activity.

Optional runtime/model availability is managed by recognition_models.py, mirroring
the AI denoise optional-model flow. Core LiteSDR still only requires numpy/scipy.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Callable, Optional

import numpy as np
from scipy import signal as sp_signal

from .audio_stream import AUDIO_RATE_HZ, write_wav_f32
from .dsp import clamp_mode_bandwidth, demodulate_iq_offline, resample_audio
from .settings_store import DEFAULT_RECOGNITION_CONFIG

VAD_SR = 16_000
PREVIEW_SR = AUDIO_RATE_HZ
_DEFAULT_MODE_BW: dict[str, int] = {
    "WFM": 180_000,
    "NFM": 12_500,
    "AM": 10_000,
    "USB": 2_700,
    "LSB": 2_700,
}


def merge_recognition_config(
    current: Optional[dict[str, Any]], patch: Optional[dict[str, Any]]
) -> dict[str, Any]:
    """Validate and merge a partial recognition config patch into the current config."""
    out = dict(DEFAULT_RECOGNITION_CONFIG)
    if isinstance(current, dict):
        out.update(current)
    if patch is None:
        return out
    if not isinstance(patch, dict):
        raise ValueError("recognition config must be an object")
    allowed = set(DEFAULT_RECOGNITION_CONFIG.keys())
    for key, val in patch.items():
        if key not in allowed:
            raise ValueError(f"Unsupported recognition config key: {key}")
        if key == "min_vad_sec":
            out[key] = max(0.1, min(30.0, float(val)))
        elif key == "min_vad_ratio":
            out[key] = max(0.0, min(1.0, float(val)))
        elif key == "peak_snr_min_db":
            out[key] = max(0.0, min(60.0, float(val)))
        elif key == "suppress_threshold":
            out[key] = max(1, int(val))
        elif key == "suppress_sec":
            out[key] = max(0.0, min(86400.0, float(val)))
    return out


class SpeechDetector:
    """Thread-safe Silero VAD detector with a reused ONNX session."""

    def __init__(self, vad_model_path: str) -> None:
        self._sherpa = None
        self._vad_cfg = None
        self._vad_ready = False
        self._vad = None
        self._vad_lock = threading.Lock()
        try:
            import sherpa_onnx  # type: ignore

            self._sherpa = sherpa_onnx
        except Exception:
            self._sherpa = None

        vad_path = str(vad_model_path or "")
        if self._sherpa is not None and vad_path and os.path.isfile(vad_path):
            try:
                vcfg = self._sherpa.VadModelConfig()
                vcfg.sample_rate = VAD_SR
                vcfg.num_threads = 1
                vcfg.provider = "cpu"
                vcfg.silero_vad.model = vad_path
                vcfg.silero_vad.threshold = 0.5
                vcfg.silero_vad.min_silence_duration = 0.25
                vcfg.silero_vad.min_speech_duration = 0.25
                self._vad_cfg = vcfg
                self._vad_ready = True
            except Exception:
                self._vad_cfg = None
                self._vad_ready = False

    @property
    def vad_backend(self) -> str:
        return "silero" if self._vad_ready else "unavailable"

    def _acquire_vad_locked(self) -> tuple[Any, bool]:
        """Return `(vad_instance, reusable)` while holding `self._vad_lock`."""
        if self._vad is None:
            inst = self._sherpa.VoiceActivityDetector(self._vad_cfg, buffer_size_in_seconds=60)
            if hasattr(inst, "reset"):
                self._vad = inst
                return self._vad, True
            return inst, False
        self._vad.reset()
        return self._vad, True

    def speech_sec(self, audio16: np.ndarray) -> float:
        """Run Silero VAD and return total detected speech duration in seconds."""
        if not self._vad_ready or self._sherpa is None or self._vad_cfg is None:
            raise RuntimeError("Silero VAD 模型或 sherpa-onnx 运行库未就绪")
        arr = np.asarray(audio16, dtype=np.float32)
        with self._vad_lock:
            vad, reusable = self._acquire_vad_locked()
            try:
                total = 0
                step = 512
                for i in range(0, len(arr), step):
                    chunk = arr[i : i + step]
                    if chunk.size < step:
                        chunk = np.pad(chunk, (0, step - chunk.size), mode="constant")
                    vad.accept_waveform(chunk)
                    while not vad.empty():
                        total += len(vad.front.samples)
                        vad.pop()
                vad.flush()
                while not vad.empty():
                    total += len(vad.front.samples)
                    vad.pop()
                return total / float(VAD_SR)
            finally:
                if reusable:
                    try:
                        vad.reset()
                    except Exception:
                        self._vad = None


def _target_window_hz(sr: int, telemetry: Optional[dict[str, Any]]) -> tuple[float, float]:
    max_edge = float(sr) * 0.40
    raw = (telemetry or {}).get("detect_window_hz")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            lo, hi = float(raw[0]), float(raw[1])
            if hi > lo:
                lo = max(-max_edge, lo)
                hi = min(max_edge, hi)
                if hi - lo >= 200.0:
                    return lo, hi
        except (TypeError, ValueError):
            pass
    half = min(max_edge, 12_500.0)
    return -half, half


def _analyze_iq_spectrum(
    iq: np.ndarray,
    sr: int,
    telemetry: Optional[dict[str, Any]],
) -> Optional[dict[str, float]]:
    """Measure peak SNR, in-channel offset, centroid & occupied BW without notching 0 Hz."""
    n = min(4096, iq.size)
    # Do NOT subtract IQ mean: Sentinel baseband IQ is centered at 0 Hz (AM/NFM carriers sit at DC).
    f, power = sp_signal.welch(
        iq, fs=sr, nperseg=n, noverlap=n // 2, return_onesided=False, detrend=False
    )
    f = np.fft.fftshift(f)
    power = np.fft.fftshift(power)
    db = 10.0 * np.log10(power + 1e-20)

    # Stay inside the decimator passband (|f| <= 0.40*sr) so FIR roll-off never biases the floor.
    passband = np.abs(f) <= float(sr) * 0.40
    pb_idx = np.flatnonzero(passband)
    if pb_idx.size == 0:
        return None

    win_lo, win_hi = _target_window_hz(sr, telemetry)
    in_win = passband & (f >= win_lo) & (f <= win_hi)
    win_idx = np.flatnonzero(in_win)
    if win_idx.size == 0:
        win_idx = pb_idx

    # Estimate noise floor from out-of-window passband bins when available, else lower-30% passband.
    out_win = passband & ~in_win
    if int(np.count_nonzero(out_win)) >= 16:
        floor = float(np.median(db[out_win]))
    else:
        floor = float(np.percentile(db[pb_idx], 30))

    pk_idx = win_idx[int(np.argmax(db[win_idx]))]
    peak_offset = float(f[pk_idx])
    peak_snr = max(0.0, float(db[pk_idx] - floor))
    near = passband & (np.abs(f - peak_offset) <= 250.0)
    frac_near = float(power[near].sum() / (power[pb_idx].sum() + 1e-20))

    # Energy-weighted centroid inside target window: ~0 Hz for centered AM/NFM, tracks true offset
    # when a narrowband transmission sits slightly off the patrol step grid.
    above_sig = win_idx[db[win_idx] >= floor + 6.0]
    if above_sig.size > 0:
        w = power[above_sig]
        centroid_hz = float(np.sum(f[above_sig] * w) / (np.sum(w) + 1e-20))
    else:
        centroid_hz = peak_offset

    span_half = max(12_000.0, 0.5 * (win_hi - win_lo))
    bw_mask = passband & (f >= peak_offset - span_half) & (f <= peak_offset + span_half)
    wf = f[bw_mask]
    wd = db[bw_mask]
    mid = int(np.argmin(np.abs(wf - peak_offset))) if wf.size else 0
    above3 = wd >= floor + 3.0
    if wf.size and above3[mid]:
        left = mid
        while left > 0 and above3[left - 1]:
            left -= 1
        right = mid
        while right < len(above3) - 1 and above3[right + 1]:
            right += 1
        bw3 = float(wf[right] - wf[left])
    else:
        bw3 = 0.0

    # Sideband occupancy: real AM/NFM voice spreads energy across the channel; a pure
    # carrier or noisy spur leaves almost all non-peak bins at the noise floor (+<=4 dB).
    win_vals = db[win_idx]
    if win_vals.size >= 5:
        pk_local = int(np.argmax(win_vals))
        sb_mask = np.ones(win_vals.size, dtype=bool)
        sb_mask[max(0, pk_local - 2) : min(win_vals.size, pk_local + 3)] = False
        sideband_frac = float(np.mean(win_vals[sb_mask] >= floor + 4.0)) if np.any(sb_mask) else 1.0
    else:
        sideband_frac = 0.0
    return {
        "peak_offset_hz": peak_offset,
        "centroid_hz": centroid_hz,
        "peak_snr_db": peak_snr,
        "peak_frac_near": frac_near,
        "occupied_bw_hz": bw3,
        "sideband_frac_db4": round(sideband_frac, 4),
    }


def _candidate_modes(sr: int, telemetry: Optional[dict[str, Any]]) -> list[tuple[str, int]]:
    tel = telemetry or {}
    preferred = str(tel.get("demod_mode") or "").upper()
    raw_auto_bw = tel.get("auto_bw_hz")
    try:
        auto_bw = int(round(float(raw_auto_bw))) if raw_auto_bw else 0
    except (TypeError, ValueError):
        auto_bw = 0

    if preferred == "WFM":
        order = ["WFM"]
    elif preferred in ("USB", "LSB"):
        order = [preferred, "AM"]
    elif preferred == "AM":
        order = ["AM", "NFM"]
    else:
        order = ["NFM", "AM"]

    out: list[tuple[str, int]] = []
    for mode in order:
        default_bw = _DEFAULT_MODE_BW[mode]
        # Never let a narrow adaptive OBW estimate starve speech verification: VAD needs
        # the full voice channel (e.g. airband AM 10 kHz), not just the carrier core.
        req_bw = max(default_bw, auto_bw) if (mode == preferred and auto_bw > 0) else default_bw
        bw = clamp_mode_bandwidth(mode, req_bw, sample_rate_hz=sr, audio_rate_hz=PREVIEW_SR)
        out.append((mode, bw))
    return out


def _effective_vfo_offset(mode: str, centroid_hz: float, sr: int) -> float:
    """Keep 0 Hz for WFM/SSB and near-centered signals; only nudge visibly off-grid NFM/AM."""
    if mode not in ("NFM", "AM"):
        return 0.0
    if abs(centroid_hz) <= 800.0:
        return 0.0
    limit = min(float(sr) * 0.25, 4_000.0)
    return float(max(-limit, min(limit, centroid_hz)))


def recognize_capture(
    iq: np.ndarray,
    sample_rate_hz: int,
    cfg: dict[str, Any],
    detector: SpeechDetector,
    telemetry: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run deterministic combined recognition on one captured IQ buffer.

    Returns a result dict with verdict ('speech' | 'no_speech' | 'junk'), evidence and
    temporary '_audio48' preview audio for accepted speech.
    """
    sr = int(sample_rate_hz or 0)
    out: dict[str, Any] = {
        "verdict": "junk",
        "category": "short",
        "reason": "capture too short",
        "duration_sec": 0.0,
        "vad_speech_sec": 0.0,
        "vad_ratio": 0.0,
        "modulation": "",
        "bandwidth_hz": 0,
        "vfo_offset_hz": 0.0,
        "peak_offset_hz": 0.0,
        "peak_snr_db": 0.0,
        "occupied_bw_hz": 0.0,
        "peak_frac_near": 0.0,
        "sideband_frac_db4": 0.0,
        "vad_backend": detector.vad_backend,
        "_audio48": None,
    }
    if sr <= 0 or iq.size < max(4096, int(sr * 0.2)):
        return out

    spec = _analyze_iq_spectrum(iq, sr, telemetry)
    if spec is None:
        out["category"] = "empty"
        out["reason"] = "no usable spectral bins"
        return out

    peak_snr = spec["peak_snr_db"]
    out.update(
        {
            "peak_offset_hz": round(spec["peak_offset_hz"], 1),
            "peak_snr_db": round(peak_snr, 1),
            "peak_frac_near": round(spec["peak_frac_near"], 3),
            "occupied_bw_hz": round(spec["occupied_bw_hz"], 1),
            "sideband_frac_db4": round(float(spec.get("sideband_frac_db4", 0.0)), 4),
        }
    )
    if peak_snr < float(cfg.get("peak_snr_min_db", 5.5)):
        out["category"] = "wideband_or_noise"
        out["reason"] = f"peak SNR {peak_snr:.1f} dB below speech gate"
        return out

    # A pure narrow carrier/noisy spur leaves almost all non-peak channel bins at noise.
    # Real AM/NFM voice spreads sideband energy across the channel; reject before VAD.
    sb_frac = float(spec.get("sideband_frac_db4", 1.0))
    if sr >= 14_000 and sb_frac < 0.10:
        out["category"] = "narrow_carrier"
        out["reason"] = f"sideband occupancy {sb_frac:.2f} below speech gate"
        return out

    min_vad_sec = float(cfg.get("min_vad_sec", 0.8))
    min_vad_ratio = float(cfg.get("min_vad_ratio", 0.05))
    best: Optional[dict[str, Any]] = None

    for mode, req_bw in _candidate_modes(sr, telemetry):
        vfo_off = _effective_vfo_offset(mode, spec["centroid_hz"], sr)
        try:
            audio48, used_bw = demodulate_iq_offline(
                iq,
                sr,
                mode=mode,
                bandwidth_hz=req_bw,
                vfo_offset_hz=vfo_off,
                output_rate_hz=PREVIEW_SR,
            )
        except Exception:
            continue
        if audio48.size < int(PREVIEW_SR * 0.2):
            continue
        audio48 = np.asarray(audio48, dtype=np.float32)
        peak_audio = float(np.max(np.abs(audio48))) if audio48.size else 0.0
        if peak_audio > 1e-4:
            audio48 = np.clip(audio48 * min(50.0, 0.95 / peak_audio), -1.0, 1.0).astype(
                np.float32, copy=False
            )
        x16 = resample_audio(audio48, PREVIEW_SR, VAD_SR)
        speech_sec = float(detector.speech_sec(x16))
        duration = max(0.1, audio48.size / float(PREVIEW_SR))
        speech_ratio = speech_sec / duration
        is_hit = speech_sec >= min_vad_sec and speech_ratio >= min_vad_ratio
        candidate = {
            "modulation": mode,
            "bandwidth_hz": int(used_bw),
            "vfo_offset_hz": vfo_off,
            "audio48": audio48,
            "x16": x16,
            "duration_sec": duration,
            "vad_speech_sec": speech_sec,
            "vad_ratio": speech_ratio,
            "is_speech": is_hit,
        }
        if best is None or (is_hit and not best["is_speech"]) or (
            is_hit == best["is_speech"] and speech_sec > best["vad_speech_sec"]
        ):
            best = candidate
        if is_hit:
            break

    if best is None:
        out["category"] = "demod_failed"
        out["reason"] = "no demodulated audio"
        return out

    duration = float(best["duration_sec"])
    speech_ratio = float(best["vad_ratio"])
    is_speech = bool(best["is_speech"])
    out.update(
        {
            "verdict": "speech" if is_speech else "no_speech",
            "category": "narrowband_speech" if is_speech else "narrowband_no_speech",
            "reason": (
                f"{best['modulation']} {duration:.1f}s speech {best['vad_speech_sec']:.2f}s "
                f"({speech_ratio:.2f}) via {detector.vad_backend}"
                if is_speech
                else f"{best['modulation']} {duration:.1f}s no speech ({best['vad_speech_sec']:.2f}s)"
            ),
            "duration_sec": round(duration, 2),
            "vad_speech_sec": round(float(best["vad_speech_sec"]), 2),
            "vad_ratio": round(speech_ratio, 3),
            "modulation": best["modulation"],
            "bandwidth_hz": best["bandwidth_hz"],
            "vfo_offset_hz": round(float(best["vfo_offset_hz"]), 1),
            "_audio48": best["audio48"],
        }
    )
    return out


def write_preview_wav(
    output_path: str,
    audio48: np.ndarray,
    *,
    on_before_replace: Optional[Callable[[int], None]] = None,
) -> int:
    """Atomically write 48 kHz mono s16 WAV for native Sentinel preview clips."""
    tmp_path = f"{output_path}.tmp"
    try:
        n_frames = write_wav_f32(tmp_path, audio48, sample_rate=PREVIEW_SR, channels=1)
        if on_before_replace is not None:
            on_before_replace(n_frames)
        os.replace(tmp_path, output_path)
        return n_frames
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
