"""Autonomous Background Cyclic Monitor (Sentinel) & Raw SigMF IQ Archiving Store.

Features:
1. Mutually exclusive with manual listening & manual pause.
2. Fully automatic CFAR/MAD spectrum noise-floor & SNR threshold analysis (per-band & live).
3. Three clean RF monitoring strategies:
   - sudden: multi-pass baseline learning + neighbor-tolerant matching +
     consecutive-frame confirmation to detect genuinely new/surging burst signals.
   - strong: simple, immediate recording of strong signals above auto strong-threshold.
   - all_active: sensitive recording of all signals exceeding auto dynamic threshold.
4. Patrol bands default all OFF, with full manual custom band creation/removal & enable toggles.
5. Persistent configuration via SettingsStore + dwell-until-end raw SigMF IQ recording.
"""

from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from .band_scanner import (
    analyze_spectrum_thresholds,
    compute_max_hold_psd_db,
    estimate_adaptive_bandwidth,
    extract_rf_telemetry,
    extract_spectrum_peaks,
)
from .bandplan import infer_channel_profile, infer_default_mode
from .bookmarks import format_frequency
from .dsp import build_complex_decimator_chain, clamp_mode_bandwidth, compute_avg_psd_power, freq_shift_iq
from .gpu_ai import render_demod_preview_wav
from .recording_store import complex_to_ci16_bytes
from .sdr_device import SDRDeviceError
from .sentinel_baseline import DEFAULT_BASELINE_TOL_HZ, DEFAULT_BUCKET_HZ, SentinelBaselineTracker
from .recognition_models import RecognitionModelManager
from .sentinel_recognition import (
    PREVIEW_SR,
    SpeechDetector,
    merge_recognition_config,
    recognize_capture,
    write_preview_wav,
)
from .sentinel_store import EventStore, build_patrol_band, load_sigmf_iq, normalize_patrol_bands
from .settings_store import DEFAULT_PATROL_BANDS, SettingsStore, get_default_settings
from .signal_inspector import inspect_signal_physics, inspect_wideband_candidate

if TYPE_CHECKING:
    from .gpu_ai import GPUNeuralEngine
    from .radio_engine import RadioEngine

STRATEGY_LABELS = {
    "sudden": "突发信号",
    "strong": "强信号即录",
    "all_active": "灵敏全捕捉",
}
VALID_STRATEGIES = tuple(STRATEGY_LABELS.keys())
NOISE_FILTER_LABELS = {
    "tag_only": "仅标注",
    "balanced": "标准净化",
    "strict": "严格纯净",
    "speech": "组合语音识别",
}
VALID_NOISE_FILTER_MODES = tuple(NOISE_FILTER_LABELS.keys())
VALID_MONITOR_MODES = ("AUTO", "WFM", "NFM", "AM", "USB", "LSB", "CW")
VALID_THRESHOLD_MODES = ("auto", "manual")
_MIN_MANUAL_FLOOR_DB = -120.0
_MAX_MANUAL_FLOOR_DB = -10.0
_MIN_MANUAL_SNR_DB = 3.0
_MAX_MANUAL_SNR_DB = 30.0
_MAX_MANUAL_STRONG_SNR_DB = 40.0

# Sentinel DSP & trigger constants
_BUCKET_HZ = DEFAULT_BUCKET_HZ
_BASELINE_TOL_HZ = DEFAULT_BASELINE_TOL_HZ
_SPAN_MARGIN_RATIO = 0.10
_CHUNK_MARGIN_RATIO = 0.12
_FALSE_TRIGGER_WINDOW_SEC = 0.45
_MID_AUDIT_ELAPSED_SEC = 1.5
_PHYSICS_FILTER_COOLDOWN_SEC = 120.0
_RECOGNITION_MAX_SEC = 120.0
_TELEMETRY_MAX_SAMPLES = 720_000
_TIMELINE_MAX_POINTS = 240
_TIMELINE_INTERVAL_SEC = 0.25


def _bookmark_detect_window(bm: dict[str, Any]) -> tuple[float, float, int]:
    """Derive exact `(lo_off_hz, hi_off_hz, tol_hz)` detection window from a bookmark's saved mode & bandwidth."""
    f_hz = int(bm["freq_hz"])
    mode = str(bm.get("mode", "")).upper()
    bw_raw = bm.get("bandwidth_hz")
    if bw_raw is not None:
        try:
            bw_num = int(round(float(bw_raw)))
        except (TypeError, ValueError):
            bw_num = 0
    else:
        bw_num = 0
    if bw_num <= 0:
        lo_off, hi_off, sep_hz, _ = infer_channel_profile(f_hz)
        return lo_off, hi_off, sep_hz

    bw = float(clamp_mode_bandwidth(mode or "NFM", bw_num))
    if mode == "USB":
        lo_off, hi_off = 0.0, bw
    elif mode == "LSB":
        lo_off, hi_off = -bw, 0.0
    else:
        half = bw * 0.5
        lo_off, hi_off = -half, half
    tol_hz = max(2_000, min(50_000, int(round((hi_off - lo_off) * 0.6))))
    return lo_off, hi_off, tol_hz


def _capture_sr_for_window(lo_off_hz: float, hi_off_hz: float, src_sr: int) -> int:
    """Compute conservative complex IQ capture sample rate with generous margin (~1.85x) around
    `[lo_off_hz, hi_off_hz]` so archived IQ retains adjacent context for offline adaptive demodulation.
    """
    max_half = max(abs(float(lo_off_hz)), abs(float(hi_off_hz)))
    target = int(math.ceil(2.0 * max_half * 1.85))
    return max(12_000, min(int(src_sr), target))


def _demod_bw_for_window(
    mode: str,
    detect_window_hz: tuple[float, float],
    *,
    sample_rate_hz: Optional[int] = None,
    audio_rate_hz: int = 48_000,
) -> int:
    """Derive demodulation filter bandwidth synced to `detect_window_hz`, clamped to `mode` physical bounds."""
    win_w = max(300, int(round(float(detect_window_hz[1]) - float(detect_window_hz[0]))))
    return clamp_mode_bandwidth(mode, win_w, sample_rate_hz=sample_rate_hz, audio_rate_hz=audio_rate_hz)


class SentinelAgent:
    """Smart Background Cyclic Monitor with Automatic CFAR Thresholds & Reliable Strategies."""

    def __init__(
        self,
        engine: RadioEngine,
        ai: GPUNeuralEngine,
        data_dir: str,
        settings: Optional[SettingsStore] = None,
    ) -> None:
        self.engine = engine
        self.ai = ai
        self.store = EventStore(data_dir)
        self.settings = settings
        self.recognition_models = RecognitionModelManager()
        self.recognition_cfg: dict[str, Any] = merge_recognition_config(None, None)

        self.running = False
        self.watch_mode = "patrol"  # "patrol" | "monitor_span" | "bookmarks"
        self.bands: list[dict[str, Any]] = [dict(b) for b in DEFAULT_PATROL_BANDS]

        # Timing parameters (dB floor, SNR threshold & capture/demod BW are 100% auto-synced!)
        self.hangover_sec: float = 2.5
        self.max_record_sec: float = 60.0
        self.min_record_sec: float = 0.6
        self.cooldown_sec: float = 45.0

        # Mutually exclusive RF trigger strategy: "sudden" | "strong" | "all_active"
        self.strategy: str = "sudden"
        # Orthogonal signal filter mode: "tag_only" | "balanced" | "strict" | "speech"
        self.noise_filter_mode: str = "balanced"
        self.monitor_audio: bool = True           # Play live demodulated audio when locked & recording
        self.monitor_mode: str = "AUTO"           # "AUTO" | "WFM" | "NFM" | "AM" | "USB" | "LSB" | "CW"
        self.threshold_mode: str = "auto"         # "auto" | "manual"
        self.manual_floor_db: Optional[float] = None  # None = follow live noise floor
        self.manual_snr_db: float = 9.0
        self.manual_strong_snr_db: float = 14.0

        # Baseline, burst-confirmation, expiration cooldown, and CFAR auto-threshold tracker
        self._tracker = SentinelBaselineTracker()

        self._status_text: str = "待机中（人工模式）"
        self._phase: str = "idle"
        self._current_freq_hz: Optional[int] = None
        self._active_detect_window_hz: Optional[tuple[float, float]] = None
        self._active_detect_bw_hz: Optional[int] = None
        self._active_capture_sr_hz: Optional[int] = None
        self._active_preferred_mode: Optional[str] = None
        self._recording_sec: float = 0.0
        self._recording_snr_db: float = 0.0
        self._events_captured_session: int = 0
        self._blocked_count_session: int = 0
        self._recognition_detector: Optional[SpeechDetector] = None
        self._recognition_detector_key: Optional[str] = None
        self._recognition_vad_backend: str = ""
        self._recognition_kept_session: int = 0
        self._recognition_dropped_session: int = 0
        self._recognition_rejects: dict[int, int] = {}

        self._stop_evt = threading.Event()
        self._skip_evt = threading.Event()
        self._skip_and_ignore = False
        self._thread: Optional[threading.Thread] = None
        # Lock hierarchy: NEVER acquire engine locks or perform disk I/O while holding self._lock.
        self._lock = threading.RLock()

        if self.settings is not None:
            self._apply_config_dict(self.settings.get_section("sentinel"), persist=False)

    @property
    def _uses_baseline(self) -> bool:
        return self.strategy == "sudden"

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def status_text(self) -> str:
        return self._status_text

    @property
    def recording_sec(self) -> float:
        return self._recording_sec

    @property
    def active_detect_bw_hz(self) -> Optional[int]:
        return self._active_detect_bw_hz

    @property
    def active_capture_sr_hz(self) -> Optional[int]:
        return self._active_capture_sr_hz

    @property
    def is_stopping(self) -> bool:
        return self._stop_evt.is_set()

    @property
    def session_count(self) -> int:
        return self._events_captured_session

    @property
    def blocked_count_session(self) -> int:
        return self._blocked_count_session

    def _custom_bandplan(self) -> Any:
        if self.settings is not None:
            return self.settings.get_section("ui").get("custom_bandplan")
        return None

    def get_recognition_models_status(self) -> dict[str, Any]:
        return self.recognition_models.status()

    def start_recognition_model_download(self, model_id: str = "all") -> dict[str, Any]:
        self.recognition_models.start_download(model_id)
        return self.recognition_models.status()

    def _get_recognition_detector(self) -> tuple[SpeechDetector, dict[str, Any]]:
        with self._lock:
            cfg = dict(self.recognition_cfg)
            cached_det = self._recognition_detector
            cached_key = self._recognition_detector_key
        if not self.recognition_models.core_ready():
            raise RuntimeError("组合语音识别需要可选依赖 sherpa-onnx 与 Silero VAD 模型，请先下载并安装")
        vad_path = self.recognition_models.vad_model_path()
        if cached_det is not None and cached_key == vad_path:
            return cached_det, cfg
        # Construct outside self._lock (imports sherpa_onnx and touches filesystem).
        new_det = SpeechDetector(vad_path)
        with self._lock:
            if self._recognition_detector is None or self._recognition_detector_key != vad_path:
                self._recognition_detector = new_det
                self._recognition_detector_key = vad_path
            det = self._recognition_detector
        return det, cfg

    def _run_recognition(
        self, iq_path: str, sample_rate_hz: int, telemetry: dict[str, Any]
    ) -> tuple[dict[str, Any], Optional[np.ndarray]]:
        vad_be = "unavailable"
        try:
            detector, cfg = self._get_recognition_detector()
            vad_be = detector.vad_backend
            max_samples = int(sample_rate_hz * _RECOGNITION_MAX_SEC) if sample_rate_hz > 0 else None
            iq = load_sigmf_iq(iq_path, max_samples=max_samples)
            result = recognize_capture(iq, sample_rate_hz, cfg, detector, telemetry=telemetry)
        except Exception as exc:
            result = {
                "verdict": "error",
                "category": "recognition_error",
                "reason": f"recognition error: {exc}",
                "vad_backend": vad_be,
                "_audio48": None,
            }
        with self._lock:
            self._recognition_vad_backend = str(result.get("vad_backend") or "")
        audio48 = result.pop("_audio48", None)
        return result, audio48

    def _handle_recognition_drop(self, freq_hz: int, tol_hz: int) -> None:
        with self._lock:
            cfg = dict(self.recognition_cfg)
            key = int(round(int(freq_hz) / 12_500.0)) * 12_500
            count = self._recognition_rejects.get(key, 0) + 1
            threshold = int(cfg.get("suppress_threshold", 2))
            if count >= threshold:
                self._recognition_rejects.pop(key, None)
                self._tracker.mark_cooldown(
                    key,
                    float(cfg.get("suppress_sec", 1800.0)),
                    tol_hz=max(int(tol_hz), 15_000),
                )
            else:
                self._recognition_rejects[key] = count
                if len(self._recognition_rejects) > 512:
                    oldest = next(iter(self._recognition_rejects))
                    self._recognition_rejects.pop(oldest, None)

    def resolve_monitor_mode(self, freq_hz: Optional[int] = None) -> str:
        with self._lock:
            mm = self.monitor_mode
            cur_f = self._current_freq_hz
            pref_m = self._active_preferred_mode
        if mm != "AUTO":
            return mm
        if pref_m:
            return pref_m
        f = int(freq_hz if freq_hz is not None else (cur_f or self.engine.tuned_freq_hz))
        return infer_default_mode(f)

    def _manual_threshold_or_none(self) -> Optional[float]:
        with self._lock:
            if self.threshold_mode != "manual":
                return None
            return float(self.manual_snr_db)

    def _manual_floor_or_none(self) -> Optional[float]:
        with self._lock:
            if self.threshold_mode != "manual" or self.manual_floor_db is None:
                return None
            return float(self.manual_floor_db)

    def _effective_rf_stats(self, stats: dict[str, Any]) -> dict[str, Any]:
        """Apply optional manual floor/SNR/strong thresholds while preserving auto diagnostics."""
        out = dict(stats)
        with self._lock:
            mode = self.threshold_mode
            manual_floor = self.manual_floor_db
            manual = float(self.manual_snr_db)
            strong = float(self.manual_strong_snr_db)
        out["threshold_mode"] = mode
        out["manual_floor_db"] = None if manual_floor is None else round(float(manual_floor), 1)
        out["manual_snr_db"] = round(manual, 1)
        out["manual_strong_snr_db"] = round(strong, 1)
        if mode != "manual":
            return out
        live_floor = out.get("floor_db")
        eff_floor: Optional[float] = None
        if manual_floor is not None:
            eff_floor = float(manual_floor)
        elif live_floor is not None:
            eff_floor = float(live_floor)
        out["auto_snr_db"] = round(manual, 1)
        out["strong_snr_db"] = round(strong, 1)
        if eff_floor is not None:
            out["floor_db"] = round(eff_floor, 1)
            out["auto_min_peak_db"] = round(eff_floor + manual, 1)
            out["strong_min_peak_db"] = round(eff_floor + strong, 1)
        return out

    def _snapshot_config_locked(self) -> dict[str, Any]:
        return {
            "watch_mode": self.watch_mode,
            "strategy": self.strategy,
            "noise_filter_mode": self.noise_filter_mode,
            "monitor_audio": self.monitor_audio,
            "monitor_mode": self.monitor_mode,
            "threshold_mode": self.threshold_mode,
            "manual_floor_db": self.manual_floor_db,
            "manual_snr_db": self.manual_snr_db,
            "manual_strong_snr_db": self.manual_strong_snr_db,
            "bands": [dict(b) for b in self.bands],
            "hangover_sec": self.hangover_sec,
            "max_record_sec": self.max_record_sec,
            "cooldown_sec": self.cooldown_sec,
            "recognition": dict(self.recognition_cfg),
        }

    def _persist_config_snapshot(self, snap: dict[str, Any]) -> None:
        if self.settings is not None:
            self.settings.update_section("sentinel", snap)

    def _apply_config_dict(self, cfg: dict[str, Any], persist: bool = False) -> None:
        audio_changed = False
        mode_changed = False
        persist_snap: Optional[dict[str, Any]] = None
        with self._lock:
            wm = cfg.get("watch_mode")
            if wm in ("patrol", "monitor_span", "bookmarks"):
                if wm != self.watch_mode:
                    self._clear_baseline_locked()
                self.watch_mode = wm
            if "bands" in cfg and cfg["bands"] is not None:
                self.bands = normalize_patrol_bands(cfg["bands"])
            if cfg.get("hangover_sec") is not None:
                self.hangover_sec = max(0.5, min(30.0, float(cfg["hangover_sec"])))
            if cfg.get("max_record_sec") is not None:
                self.max_record_sec = max(5.0, min(600.0, float(cfg["max_record_sec"])))
            if cfg.get("cooldown_sec") is not None:
                self.cooldown_sec = max(0.0, min(600.0, float(cfg["cooldown_sec"])))
            if cfg.get("recognition") is not None:
                patch = cfg["recognition"]
                if isinstance(patch, dict):
                    allowed = set(self.recognition_cfg.keys())
                    patch = {k: v for k, v in patch.items() if k in allowed}
                self.recognition_cfg = merge_recognition_config(self.recognition_cfg, patch)

            if cfg.get("monitor_audio") is not None:
                new_ma = bool(cfg["monitor_audio"])
                if new_ma != self.monitor_audio:
                    audio_changed = True
                self.monitor_audio = new_ma
            if cfg.get("monitor_mode") is not None:
                mm = str(cfg["monitor_mode"]).upper()
                if mm in VALID_MONITOR_MODES:
                    if mm != self.monitor_mode:
                        mode_changed = True
                    self.monitor_mode = mm
            tm = str(cfg.get("threshold_mode") or "").strip().lower()
            if tm in VALID_THRESHOLD_MODES:
                self.threshold_mode = tm
            if "manual_floor_db" in cfg:
                raw_floor = cfg.get("manual_floor_db")
                if raw_floor is None:
                    self.manual_floor_db = None
                else:
                    try:
                        fv = float(raw_floor)
                    except (TypeError, ValueError):
                        fv = None
                    if fv is not None and math.isfinite(fv):
                        self.manual_floor_db = round(
                            max(_MIN_MANUAL_FLOOR_DB, min(_MAX_MANUAL_FLOOR_DB, fv)), 1
                        )
            if cfg.get("manual_snr_db") is not None:
                try:
                    mv = float(cfg["manual_snr_db"])
                except (TypeError, ValueError):
                    mv = self.manual_snr_db
                if math.isfinite(mv):
                    self.manual_snr_db = round(max(_MIN_MANUAL_SNR_DB, min(_MAX_MANUAL_SNR_DB, mv)), 1)
            if cfg.get("manual_strong_snr_db") is not None:
                try:
                    sv = float(cfg["manual_strong_snr_db"])
                except (TypeError, ValueError):
                    sv = self.manual_strong_snr_db
                if math.isfinite(sv):
                    self.manual_strong_snr_db = round(
                        max(_MIN_MANUAL_SNR_DB, min(_MAX_MANUAL_STRONG_SNR_DB, sv)), 1
                    )
            self.manual_strong_snr_db = max(self.manual_strong_snr_db, self.manual_snr_db)

            strat = cfg.get("strategy")
            if strat in VALID_STRATEGIES:
                if strat != self.strategy:
                    self._clear_baseline_locked()
                self.strategy = str(strat)

            nfm = cfg.get("noise_filter_mode")
            if nfm in VALID_NOISE_FILTER_MODES:
                if nfm == "speech" and not self.recognition_models.core_ready():
                    nfm = "balanced"
                self.noise_filter_mode = str(nfm)

            if persist:
                persist_snap = self._snapshot_config_locked()
            is_running = self.running
            cur_mon_audio = self.monitor_audio
            active_win = self._active_detect_window_hz

        if persist_snap is not None:
            self._persist_config_snapshot(persist_snap)

        if is_running:
            if mode_changed:
                eff_mode = self.resolve_monitor_mode()
                synced_bw = _demod_bw_for_window(eff_mode, active_win) if active_win is not None else None
                self.engine.apply_sentinel_demod_mode(eff_mode, bandwidth_hz=synced_bw)
            if audio_changed and not cur_mon_audio:
                self.engine.flush_sentinel_audio()

    def reset_settings(self) -> dict[str, Any]:
        defaults = get_default_settings()["sentinel"]
        with self._lock:
            self._clear_baseline_locked()
        self._apply_config_dict(defaults, persist=True)
        return self.get_status()

    def _clear_baseline_locked(self) -> None:
        self._tracker.clear()
        self._recognition_rejects.clear()

    def _get_live_auto_stats(self, running: bool, cached_auto: dict[str, Any]) -> dict[str, Any]:
        """Return the latest effective thresholds (auto-analyzed or manual override)."""
        if cached_auto.get("auto_snr_db") is not None and running:
            return self._effective_rf_stats(cached_auto)
        spec = self.engine.get_latest_spectrum()
        if spec is not None and spec.size >= 64:
            margin = int(spec.size * _CHUNK_MARGIN_RATIO)
            inner = spec[margin : spec.size - margin]
            st = analyze_spectrum_thresholds(inner)
            st["source_label"] = "当前实时频谱"
            return self._effective_rf_stats(st)
        return self._effective_rf_stats(cached_auto)

    def _active_strategy_summary(self) -> str:
        return STRATEGY_LABELS.get(self.strategy, self.strategy)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            snap = {
                "running": self.running,
                "phase": self._phase,
                "watch_mode": self.watch_mode,
                "strategy": self.strategy,
                "strategy_label": self._active_strategy_summary(),
                "noise_filter_mode": self.noise_filter_mode,
                "noise_filter_label": NOISE_FILTER_LABELS.get(self.noise_filter_mode, self.noise_filter_mode),
                "monitor_audio": self.monitor_audio,
                "monitor_mode": self.monitor_mode,
                "threshold_mode": self.threshold_mode,
                "manual_floor_db": self.manual_floor_db,
                "manual_snr_db": self.manual_snr_db,
                "manual_strong_snr_db": self.manual_strong_snr_db,
                "status_text": self._status_text,
                "current_freq_hz": self._current_freq_hz,
                "active_detect_bw_hz": self._active_detect_bw_hz,
                "active_capture_sr_hz": self._active_capture_sr_hz,
                "capture_bw_mode": "window_sync",
                "recording_sec": round(self._recording_sec, 1),
                "recording_snr_db": round(self._recording_snr_db, 1),
                "hangover_sec": self.hangover_sec,
                "max_record_sec": self.max_record_sec,
                "cooldown_sec": self.cooldown_sec,
                "baseline_count": self._tracker.baseline_count,
                "session_count": self._events_captured_session,
                "blocked_count": self._blocked_count_session,
                "bands": [dict(b) for b in self.bands],
            }
            cached_auto = self._tracker.get_auto_stats_snapshot()
            rec_cfg = dict(self.recognition_cfg)
            rec_kept = self._recognition_kept_session
            rec_dropped = self._recognition_dropped_session
            rec_vad_be = self._recognition_vad_backend

        if snap["running"]:
            snap["active_demod_mode"] = self.engine.demod.mode
            snap["active_demod_bw_hz"] = self.engine.demod.bandwidth_hz
        else:
            snap["active_demod_mode"] = None
            snap["active_demod_bw_hz"] = None
        snap["auto_analysis"] = self._get_live_auto_stats(snap["running"], cached_auto)
        snap["ignore_count"] = self.store.count_ignores()
        core_ready = self.recognition_models.core_ready()
        snap["recognition"] = {
            **rec_cfg,
            "kept_session": rec_kept,
            "dropped_session": rec_dropped,
            "vad_backend": rec_vad_be or ("silero" if core_ready else "unavailable"),
            "core_ready": core_ready,
        }
        return snap

    def configure(
        self,
        watch_mode: Optional[str] = None,
        strategy: Optional[str] = None,
        noise_filter_mode: Optional[str] = None,
        threshold_mode: Optional[str] = None,
        manual_floor_db: Optional[float] = None,
        manual_snr_db: Optional[float] = None,
        manual_strong_snr_db: Optional[float] = None,
        monitor_audio: Optional[bool] = None,
        monitor_mode: Optional[str] = None,
        bands: Optional[list[dict[str, Any]]] = None,
        hangover_sec: Optional[float] = None,
        max_record_sec: Optional[float] = None,
        cooldown_sec: Optional[float] = None,
        recognition: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if watch_mode is not None:
            payload["watch_mode"] = watch_mode
        if strategy is not None:
            if strategy not in VALID_STRATEGIES:
                raise ValueError(f"Unsupported strategy: {strategy}")
            payload["strategy"] = strategy
        if noise_filter_mode is not None:
            if noise_filter_mode not in VALID_NOISE_FILTER_MODES:
                raise ValueError(f"Unsupported noise_filter_mode: {noise_filter_mode}")
            if noise_filter_mode == "speech" and not self.recognition_models.core_ready():
                raise ValueError("组合语音识别需要可选依赖 sherpa-onnx 与 Silero VAD 模型，请先在面板中安装/下载")
            payload["noise_filter_mode"] = noise_filter_mode
        if threshold_mode is not None:
            tmode = str(threshold_mode).strip().lower()
            if tmode not in VALID_THRESHOLD_MODES:
                raise ValueError(f"Unsupported threshold_mode: {threshold_mode}")
            payload["threshold_mode"] = tmode
        if manual_floor_db is not None:
            try:
                fv = float(manual_floor_db)
            except (TypeError, ValueError) as exc:
                raise ValueError("manual_floor_db must be a number") from exc
            if not math.isfinite(fv):
                raise ValueError("manual_floor_db must be finite")
            payload["manual_floor_db"] = round(
                max(_MIN_MANUAL_FLOOR_DB, min(_MAX_MANUAL_FLOOR_DB, fv)), 1
            )
        if manual_snr_db is not None:
            try:
                mv = float(manual_snr_db)
            except (TypeError, ValueError) as exc:
                raise ValueError("manual_snr_db must be a number") from exc
            if not math.isfinite(mv):
                raise ValueError("manual_snr_db must be finite")
            payload["manual_snr_db"] = round(max(_MIN_MANUAL_SNR_DB, min(_MAX_MANUAL_SNR_DB, mv)), 1)
        if manual_strong_snr_db is not None:
            try:
                sv = float(manual_strong_snr_db)
            except (TypeError, ValueError) as exc:
                raise ValueError("manual_strong_snr_db must be a number") from exc
            if not math.isfinite(sv):
                raise ValueError("manual_strong_snr_db must be finite")
            payload["manual_strong_snr_db"] = round(
                max(_MIN_MANUAL_SNR_DB, min(_MAX_MANUAL_STRONG_SNR_DB, sv)), 1
            )
        if monitor_audio is not None:
            payload["monitor_audio"] = bool(monitor_audio)
        if monitor_mode is not None:
            mm = str(monitor_mode).upper()
            if mm not in VALID_MONITOR_MODES:
                raise ValueError(f"Unsupported monitor_mode: {monitor_mode}")
            payload["monitor_mode"] = mm
        if bands is not None:
            payload["bands"] = bands
        if hangover_sec is not None:
            payload["hangover_sec"] = hangover_sec
        if max_record_sec is not None:
            payload["max_record_sec"] = max_record_sec
        if cooldown_sec is not None:
            payload["cooldown_sec"] = cooldown_sec
        if recognition is not None:
            with self._lock:
                cur_rec = dict(self.recognition_cfg)
            payload["recognition"] = merge_recognition_config(cur_rec, recognition)

        self._apply_config_dict(payload, persist=True)
        return self.get_status()

    def add_custom_band(
        self,
        start_hz: int,
        end_hz: int,
        step_hz: int = 25_000,
        label: str = "",
        enabled: bool = True,
    ) -> dict[str, Any]:
        lo, hi = min(int(start_hz), int(end_hz)), max(int(start_hz), int(end_hz))
        if hi - lo < 10_000:
            raise ValueError("频段跨度太小（至少需要 10 kHz）")
        if self.engine.info is not None:
            lo = max(self.engine.info.freq_min_hz, lo)
            hi = min(self.engine.info.freq_max_hz, hi)
            if hi - lo < 10_000:
                raise ValueError("频段超出当前设备调谐范围")
        bid = f"custom_{int(time.time() * 1000)}_{lo // 1000}"
        new_band = build_patrol_band(
            lo, hi, step_hz=step_hz, label=label, band_id=bid, enabled=enabled, custom=True
        )
        with self._lock:
            self.bands.append(new_band)
            snap = self._snapshot_config_locked()
        self._persist_config_snapshot(snap)
        return self.get_status()

    def remove_band(self, band_id: str) -> dict[str, Any]:
        with self._lock:
            self.bands = [b for b in self.bands if not (b.get("id") == band_id and b.get("custom"))]
            self._tracker.remove_band(band_id)
            snap = self._snapshot_config_locked()
        self._persist_config_snapshot(snap)
        return self.get_status()

    def set_bands_enabled(
        self,
        *,
        enable: Optional[list[str] | str] = None,
        disable: Optional[list[str] | str] = None,
    ) -> dict[str, Any]:
        """Atomically enable/disable patrol bands by ID (or 'all') without full read-modify-write."""
        def _norm(raw: Optional[list[str] | str]) -> list[str]:
            if raw is None:
                return []
            if isinstance(raw, str):
                return [x.strip() for x in raw.split(",") if x.strip()]
            return [str(x).strip() for x in raw if str(x).strip()]

        en_ids = _norm(enable)
        dis_ids = _norm(disable)
        with self._lock:
            known = {str(b["id"]) for b in self.bands}
            for bid in (*en_ids, *dis_ids):
                if bid != "all" and bid not in known:
                    raise ValueError(f"未知频段 ID: {bid}（可用: {', '.join(sorted(known))}）")
            if "all" in dis_ids:
                for b in self.bands:
                    b["enabled"] = False
            if "all" in en_ids:
                for b in self.bands:
                    b["enabled"] = True
            dis_set = {x for x in dis_ids if x != "all"}
            en_set = {x for x in en_ids if x != "all"}
            for b in self.bands:
                bid = str(b["id"])
                if bid in dis_set:
                    b["enabled"] = False
                if bid in en_set:
                    b["enabled"] = True
            snap = self._snapshot_config_locked()
        self._persist_config_snapshot(snap)
        return self.get_status()

    def reset_baseline(self) -> dict[str, Any]:
        with self._lock:
            self._clear_baseline_locked()
        return self.get_status()

    def start(self) -> dict[str, Any]:
        with self._lock:
            if self.running:
                return self.get_status()
            if self.engine.sdr is None:
                raise RuntimeError("未检测到 SDR 设备，请插入 RTL-SDR 并连接后再启动循环监听")
            watch_mode = self.watch_mode
            noise_filter_mode = self.noise_filter_mode
            if watch_mode == "patrol" and not any(b.get("enabled") for b in self.bands):
                raise ValueError("请先勾选至少一个巡逻频段，或添加自定义频段")

        if noise_filter_mode == "speech" and not self.recognition_models.core_ready():
            raise ValueError("组合语音识别需要可选依赖 sherpa-onnx 与 Silero VAD 模型，请先在面板中安装/下载")

        if watch_mode == "bookmarks" and not self.engine.bookmarks.to_dicts():
            raise ValueError("收藏夹为空，请先收藏频点或切换其他监听方式")

        # Notify engine outside self._lock to maintain strict lock hierarchy
        self.engine.on_sentinel_start()
        with self._lock:
            if self.running:
                return self.get_status()
            self._stop_evt.clear()
            self._skip_evt.clear()
            self._skip_and_ignore = False
            self._clear_baseline_locked()
            self._events_captured_session = 0
            self._blocked_count_session = 0
            self._recognition_kept_session = 0
            self._recognition_dropped_session = 0
            self.running = True
            self._phase = "scanning"
            self._recording_sec = 0.0
            self._recording_snr_db = 0.0
            self._status_text = f"正在启动后台循环监听 ({self._active_strategy_summary()})..."
            self._thread = threading.Thread(target=self._loop, name="cyclic-monitor", daemon=True)
            self._thread.start()
        return self.get_status()

    def stop(self, restore_manual: bool = True) -> dict[str, Any]:
        self._stop_evt.set()
        self._skip_evt.set()
        with self._lock:
            t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=4.0)
        with self._lock:
            was_running = self.running or self._thread is not None
            self.running = False
            self._thread = None
            self._phase = "idle"
            self._current_freq_hz = None
            self._active_detect_window_hz = None
            self._active_detect_bw_hz = None
            self._active_capture_sr_hz = None
            self._active_preferred_mode = None
            self._recording_sec = 0.0
            self._recording_snr_db = 0.0
            self._status_text = "已停止（人工模式）"
        if was_running:
            self.engine.on_sentinel_stop(restore_manual=restore_manual)
        return self.get_status()

    def skip_current(self, add_ignore: bool = False) -> dict[str, Any]:
        with self._lock:
            if self.running and self._phase == "recording":
                self._skip_and_ignore = bool(add_ignore)
                self._skip_evt.set()
        return self.get_status()

    # ------------------------------------------------------------------
    # Reliable Multi-Pass Baseline & Trigger Evaluation Helpers
    # ------------------------------------------------------------------
    def _mark_cooldown(
        self,
        freq_hz: int,
        tol_hz: int = _BUCKET_HZ,
        duration_sec: Optional[float] = None,
    ) -> None:
        dur = self.cooldown_sec if duration_sec is None else float(duration_sec)
        self._tracker.mark_cooldown(freq_hz, dur, tol_hz=tol_hz)

    def _stage1_should_skip(
        self,
        wb_health: Optional[dict[str, Any]],
        freq_hz: int,
        tol_hz: int,
    ) -> bool:
        """Stage-1 wideband fast pre-screen: only skips obvious high-confidence broadband comb/shoulder EMI."""
        if self.noise_filter_mode == "tag_only" or not wb_health:
            return False
        if not wb_health.get("is_obvious_interference"):
            return False
        self._blocked_count_session += 1
        # Stage-1 rejects are cheap (no capture is started); keep the cooldown short so a
        # wideband bump near a real channel never hides that channel for minutes.
        self._mark_cooldown(freq_hz, tol_hz=tol_hz, duration_sec=5.0)
        conf = int(wb_health.get("confidence", 85))
        self._status_text = f"🛡 快筛拦截干扰 {freq_hz/1e6:.4f}M ({conf}%)"
        return True

    def _should_trigger_candidate(
        self,
        freq_hz: int,
        peak_db: float,
        snr_db: float,
        rf_stats: dict[str, float],
        band_key: str,
        tol_hz: int = _BASELINE_TOL_HZ,
    ) -> tuple[bool, str]:
        """Evaluate the selected mutually-exclusive strategy against automatic CFAR thresholds."""
        if self.store.is_ignored(freq_hz) or self._tracker.in_cooldown(freq_hz, tol_hz=tol_hz):
            return False, ""
        eff_stats = self._effective_rf_stats(rf_stats)
        auto_snr = eff_stats["auto_snr_db"]
        auto_min_pk = eff_stats["auto_min_peak_db"]
        strong_snr = eff_stats["strong_snr_db"]
        strong_min_pk = eff_stats["strong_min_peak_db"]

        if snr_db < auto_snr or peak_db < auto_min_pk:
            return False, ""

        with self._lock:
            strat = self.strategy

        if strat == "all_active":
            return True, STRATEGY_LABELS["all_active"]

        if strat == "strong":
            if snr_db >= strong_snr and peak_db >= strong_min_pk:
                return True, STRATEGY_LABELS["strong"]
            return False, ""

        if strat == "sudden":
            if self._tracker.is_ready(band_key) and self._tracker.is_sudden_candidate(freq_hz, snr_db, tol_hz=tol_hz):
                return True, STRATEGY_LABELS["sudden"]
            return False, ""

        return False, ""

    @staticmethod
    def _measure_chunk_strength(
        iq: np.ndarray,
        sr: int,
        vfo_off_hz: float,
        pwr_ema: Optional[np.ndarray] = None,
        detect_window_hz: tuple[float, float] = (-7_500.0, 7_500.0),
    ) -> tuple[float, float, float, dict[str, float], np.ndarray]:
        lo_off, hi_off = float(detect_window_hz[0]), float(detect_window_hz[1])
        win_span = max(500.0, hi_off - lo_off)
        target_fft = (
            16384
            if win_span < 5_000.0
            else (8192 if win_span < 10_000.0 else (4096 if win_span < 20_000.0 else 2048))
        )
        fft_n = min(target_fft, 1 << int(math.floor(math.log2(max(256, iq.size)))))
        pwr = compute_avg_psd_power(iq, fft_n, max_frames=4)
        if pwr_ema is not None and pwr_ema.size == pwr.size:
            pwr_s = 0.78 * pwr_ema + 0.22 * pwr
        else:
            pwr_s = pwr
        db = 10.0 * np.log10(pwr_s + 1e-12)

        bin_hz = sr / float(fft_n)
        margin = int(fft_n * _CHUNK_MARGIN_RATIO)
        inner = db[margin : fft_n - margin]
        stats = dict(analyze_spectrum_thresholds(inner))

        center_f = fft_n / 2.0 + vfo_off_hz / bin_hz
        lo = max(0, int(math.floor(center_f + lo_off / bin_hz)))
        hi = min(fft_n, int(math.ceil(center_f + hi_off / bin_hz)) + 1)
        if hi <= lo:
            cb = max(0, min(fft_n - 1, int(round(center_f))))
            lo, hi = max(0, cb - 1), min(fft_n, cb + 2)

        # Local floor around the target channel (not the whole 2.4 MHz span): broadband
        # noise shelves inside the channel must not masquerade as high-SNR signals.
        tbin = int(round(center_f))
        core_bins = max(1, int(math.ceil(max(abs(lo_off), abs(hi_off)) / max(1e-6, bin_hz))) + 1)
        ring_outer_bins = core_bins + max(
            4, int(round(max(40_000.0, 1.5 * win_span) / max(1e-6, bin_hz)))
        )
        rlo = max(0, tbin - ring_outer_bins)
        rhi = min(fft_n, tbin + ring_outer_bins + 1)
        idx = np.arange(rlo, rhi)
        if idx.size:
            keep = (np.abs(idx - tbin) > core_bins) & (np.abs(idx - (fft_n // 2)) > 2)
            ring = db[idx[keep]]
        else:
            ring = np.empty(0, dtype=np.float32)
        if ring.size >= 4:
            local_floor_db = float(np.median(ring))
        else:
            local_floor_db = float(stats["floor_db"])
        local_snr_db = max(0.0, float(np.max(db[lo:hi])) - local_floor_db) if hi > lo else 0.0

        # In-channel prominence: a narrow carrier/voice occupies far fewer bins than the
        # whole detection window; a flat broadband shelf fills it and has low prominence.
        win_db = db[lo:hi]
        if win_db.size:
            win_prom_db = max(0.0, float(np.max(win_db)) - float(np.median(win_db)))
            peak_db = float(np.max(win_db))
        else:
            win_prom_db = 0.0
            peak_db = local_floor_db
        effective_snr_db = min(local_snr_db, win_prom_db)
        stats["local_floor_db"] = round(local_floor_db, 1)
        stats["local_snr_db"] = round(local_snr_db, 1)
        stats["window_prominence_db"] = round(win_prom_db, 1)
        return peak_db, local_floor_db, max(0.0, effective_snr_db), stats, pwr_s

    def _capture_offset_hz(self, detect_window_hz: tuple[float, float]) -> int:
        sr = int(getattr(self.engine.demod, "sample_rate_hz", 0) or 2_400_000)
        half = max(abs(float(detect_window_hz[0])), abs(float(detect_window_hz[1])))
        needed = int(math.ceil(half * 1.8 + 20_000.0))
        offset = max(100_000, needed)
        return max(20_000, min(offset, int(sr * 0.40)))

    def _tune_with_dc_offset(self, freq_hz: int, detect_window_hz: tuple[float, float]) -> float:
        """Tune hardware center off-target so the RTL-SDR DC spike never lands in the channel."""
        info = getattr(self.engine, "info", None)
        fmin = int(getattr(info, "freq_min_hz", 50_000_000)) if info is not None else 50_000_000
        fmax = int(getattr(info, "freq_max_hz", 1_766_000_000)) if info is not None else 1_766_000_000
        target = int(freq_hz)
        offset = self._capture_offset_hz(detect_window_hz)
        center: Optional[int] = None
        for cand in (target - offset, target + offset):
            if fmin <= cand <= fmax:
                center = int(cand)
                break
        if center is None:
            center = max(fmin, min(fmax, target))
        self.engine.tune_internal(center, recenter=True)
        sdr = getattr(self.engine, "sdr", None)
        actual_center = int(getattr(sdr, "center_freq_hz", center)) if sdr is not None else center
        vfo_off = float(target - actual_center)
        self.engine.set_vfo_display_internal(target, vfo_off)
        return vfo_off

    def _alloc_capture_paths(self, freq_hz: int) -> tuple[str, str, str, str]:
        ts_file = time.strftime("%Y%m%d_%H%M%S")
        base_stem = f"iq_{ts_file}_{freq_hz // 1000}k"
        base_name = base_stem
        stem_idx = 2
        while os.path.exists(os.path.join(self.store.raw_dir, f"{base_name}.sigmf-data")):
            base_name = f"{base_stem}_{stem_idx}"
            stem_idx += 1
        iq_filename = f"{base_name}.sigmf-data"
        meta_filename = f"{base_name}.sigmf-meta"
        return (
            iq_filename,
            meta_filename,
            os.path.join(self.store.raw_dir, iq_filename),
            os.path.join(self.store.raw_dir, meta_filename),
        )

    def _run_capture_loop(
        self,
        iq_path: str,
        freq_hz: int,
        sr: int,
        vfo_off: float,
        decimators: list[Any],
        actual_cap_sr: int,
        detect_window_hz: tuple[float, float] = (-7_500.0, 7_500.0),
        band_key: str = "span",
    ) -> dict[str, Any]:
        stream_q = self.engine.start_iq_stream()
        vfo_phase = 0.0
        pwr_ema: Optional[np.ndarray] = None
        pwr_max: Optional[np.ndarray] = None
        refined_live_bw = False
        mid_audited = False
        mid_health_result: Optional[dict[str, Any]] = None
        start_mono = time.monotonic()
        last_active_mono = start_mono
        in_hangover = False
        rearm_streak = 0
        confirmed_chunks = 0
        confirmed_active = False
        peak_db_max = -120.0
        snr_db_max = 0.0
        floor_samples: list[float] = []
        power_timeline: list[dict[str, float]] = []
        last_timeline_t = -1.0
        total_iq_samples = 0
        telemetry_buf: list[np.ndarray] = []
        telemetry_samples = 0
        telemetry_cap = min(actual_cap_sr * 3, _TELEMETRY_MAX_SAMPLES)
        end_reason = "signal_ended"

        try:
            with open(iq_path, "wb") as f_iq:
                while not self._stop_evt.is_set() and not self._skip_evt.is_set():
                    try:
                        chunk = stream_q.get(timeout=0.3)
                    except queue.Empty:
                        continue
                    if chunk is None:
                        end_reason = "device_disconnected"
                        break
                    if chunk.size == 0:
                        continue

                    now = time.monotonic()
                    elapsed = now - start_mono
                    self._recording_sec = elapsed

                    pk_db, fl_db, snr_db, chunk_stats, pwr_ema = self._measure_chunk_strength(
                        chunk, sr, vfo_off, pwr_ema=pwr_ema, detect_window_hz=detect_window_hz
                    )
                    manual_floor = self._manual_floor_or_none()
                    if manual_floor is not None:
                        win_prom = max(0.0, float(chunk_stats.get("window_prominence_db", 0.0)))
                        snr_db = max(0.0, min(pk_db - manual_floor, win_prom))
                        fl_db = manual_floor
                    self._recording_snr_db = snr_db
                    floor_samples.append(fl_db)
                    if pk_db > peak_db_max:
                        peak_db_max = pk_db
                    if snr_db > snr_db_max:
                        snr_db_max = snr_db

                    # Smoothed-PSD adaptive thresholds anchored above empirical p99 noise headroom:
                    # prevents random noise spikes from resetting hangover countdown!
                    manual_snr = self._manual_threshold_or_none()
                    if manual_snr is not None:
                        dyn_confirm_snr = manual_snr
                        dyn_release_snr = max(1.0, manual_snr * 0.72)
                        dyn_confirm_pk = fl_db + dyn_confirm_snr
                        dyn_release_pk = fl_db + dyn_release_snr
                    else:
                        noise_headroom = float(chunk_stats.get("noise_headroom_db", 3.5))
                        dyn_confirm_snr = max(6.5, chunk_stats["auto_snr_db"], noise_headroom + 2.5)
                        dyn_release_snr = max(5.0, noise_headroom + 1.8, dyn_confirm_snr * 0.72)
                        dyn_confirm_pk = max(-105.0, fl_db + dyn_confirm_snr)
                        dyn_release_pk = max(-108.0, fl_db + dyn_release_snr)

                    above_confirm = (snr_db >= dyn_confirm_snr) and (pk_db >= dyn_confirm_pk)
                    above_release = (snr_db >= dyn_release_snr) and (pk_db >= dyn_release_pk)
                    if above_release:
                        if pwr_max is None or pwr_max.size != pwr_ema.size:
                            pwr_max = pwr_ema.copy()
                        else:
                            np.maximum(pwr_max, pwr_ema, out=pwr_max)
                    if above_confirm:
                        confirmed_chunks += 1
                        if confirmed_chunks >= 2:
                            confirmed_active = True

                    # One-shot adaptive refinement for live monitor audio once signal stabilizes
                    # (zero breathing/pumping; honors mode changes cleanly)
                    if confirmed_active and not refined_live_bw and elapsed >= 0.25 and pwr_max is not None:
                        refined_live_bw = True
                        max_db = (10.0 * np.log10(pwr_max + 1e-12)).astype(np.float32, copy=False)
                        cur_mode = self.resolve_monitor_mode(freq_hz)
                        est = estimate_adaptive_bandwidth(max_db, sr, vfo_off, cur_mode, freq_hz=freq_hz)
                        if est["signal_detected"]:
                            est_bw = int(est["bandwidth_hz"])
                            cur_bw = int(self.engine.demod.bandwidth_hz)
                            if abs(est_bw - cur_bw) >= max(300, int(cur_bw * 0.15)):
                                self.engine.apply_sentinel_demod_mode(cur_mode, bandwidth_hz=est_bw)

                    if not in_hangover:
                        if above_release:
                            last_active_mono = now
                        else:
                            in_hangover = True
                            rearm_streak = 0
                    else:
                        if above_confirm or (above_release and rearm_streak >= 3):
                            in_hangover = False
                            last_active_mono = now
                            rearm_streak = 0
                        elif above_release:
                            rearm_streak += 1
                        else:
                            rearm_streak = 0

                    if elapsed - last_timeline_t >= _TIMELINE_INTERVAL_SEC:
                        last_timeline_t = elapsed
                        power_timeline.append(
                            {"t": round(elapsed, 2), "peak_db": round(pk_db, 1), "snr_db": round(snr_db, 1)}
                        )

                    shifted, vfo_phase = freq_shift_iq(chunk, vfo_off, sr, vfo_phase)
                    bb = shifted
                    for dec in decimators:
                        bb = dec.process(bb)
                        if bb.size == 0:
                            break
                    if bb.size > 0:
                        f_iq.write(complex_to_ci16_bytes(bb))
                        total_iq_samples += bb.size
                        if telemetry_samples < telemetry_cap:
                            telemetry_buf.append(bb.copy())
                            telemetry_samples += bb.size

                    # Stage-2 1.5s mid-capture physical audit (balanced / strict / speech modes)
                    if (
                        confirmed_active
                        and not mid_audited
                        and elapsed >= _MID_AUDIT_ELAPSED_SEC
                        and self.noise_filter_mode in ("balanced", "strict", "speech")
                        and telemetry_buf
                    ):
                        mid_audited = True
                        try:
                            mid_iq = np.concatenate(telemetry_buf)
                            wb_db = (
                                (10.0 * np.log10(pwr_max + 1e-12)).astype(np.float32, copy=False)
                                if pwr_max is not None and pwr_max.size >= 64
                                else None
                            )
                            cur_mode = self.resolve_monitor_mode(freq_hz)
                            mid_h = inspect_signal_physics(
                                mid_iq,
                                actual_cap_sr,
                                freq_hz,
                                mode=cur_mode,
                                wideband_spec_db=wb_db,
                                wideband_center_hz=float(freq_hz) - float(vfo_off),
                                wideband_sr_hz=sr,
                                sample_duration_sec=elapsed,
                                custom_bandplan=self._custom_bandplan(),
                            )
                            mid_health_result = mid_h
                            verdict = mid_h.get("verdict")
                            conf = int(mid_h.get("confidence", 0))
                            is_bm = band_key == "bookmarks"
                            mh_metrics = mid_h.get("metrics") or {}
                            bw_mismatch = (
                                mh_metrics.get("bw_sane") is False
                                and float(mh_metrics.get("snr_db") or 0.0) >= 8.0
                            )
                            reject = False
                            if self.noise_filter_mode in ("balanced", "speech"):
                                if (verdict == "interference" and conf >= 80) or (
                                    verdict == "carrier" and conf >= 80 and not is_bm
                                ) or bw_mismatch:
                                    reject = True
                            elif self.noise_filter_mode == "strict":
                                if (verdict == "interference" and conf >= 72) or (
                                    verdict == "carrier" and conf >= 75 and not is_bm
                                ) or bw_mismatch:
                                    reject = True
                            if reject:
                                end_reason = "physics_filtered"
                                break
                        except Exception:
                            pass

                    silence_for = now - last_active_mono
                    if not in_hangover:
                        self._status_text = f"🔴 {freq_hz/1e6:.4f}M +{snr_db:.1f}dB · {elapsed:.1f}s"
                    else:
                        self._status_text = (
                            f"🔴 {freq_hz/1e6:.4f}M · {elapsed:.1f}s · 结束 {silence_for:.1f}/{self.hangover_sec:.1f}s"
                        )

                    if not confirmed_active and elapsed >= _FALSE_TRIGGER_WINDOW_SEC:
                        end_reason = "false_trigger"
                        break
                    if silence_for >= self.hangover_sec:
                        end_reason = "signal_ended"
                        break
                    if elapsed >= self.max_record_sec:
                        end_reason = "max_duration"
                        break

                if self._stop_evt.is_set():
                    end_reason = "user_stopped"
                elif self._skip_evt.is_set():
                    end_reason = "user_skipped"
        finally:
            self.engine.stop_iq_stream(stream_q)
            self._phase = "scanning"
            self.engine.flush_sentinel_audio()

        return {
            "end_reason": end_reason,
            "total_iq_samples": total_iq_samples,
            "peak_db_max": peak_db_max,
            "snr_db_max": snr_db_max,
            "floor_samples": floor_samples,
            "power_timeline": power_timeline,
            "telemetry_buf": telemetry_buf,
            "pwr_max": pwr_max,
            "mid_health": mid_health_result,
        }

    def _record_signal_until_end(
        self,
        freq_hz: int,
        use_current_span: bool = False,
        trigger_tag: str = "",
        band_key: str = "span",
        detect_window_hz: Optional[tuple[float, float]] = None,
        tol_hz: Optional[int] = None,
        preferred_mode: Optional[str] = None,
    ) -> None:
        self._skip_evt.clear()
        self._skip_and_ignore = False
        self._current_freq_hz = freq_hz
        self._recording_sec = 0.0

        lo_def, hi_def, sep_def, _ = infer_channel_profile(freq_hz)
        win_hz = detect_window_hz if detect_window_hz is not None else (lo_def, hi_def)
        detect_bw_hz = max(300, int(round(float(win_hz[1]) - float(win_hz[0]))))
        eff_tol = int(tol_hz) if tol_hz is not None else sep_def

        # Apply live monitor demod mode & bandwidth synced directly to the detection window
        pref_mode_u = str(preferred_mode).upper() if preferred_mode else None
        with self._lock:
            self._active_detect_window_hz = win_hz
            self._active_detect_bw_hz = detect_bw_hz
            self._active_preferred_mode = pref_mode_u
        use_mode = self.resolve_monitor_mode(freq_hz)
        use_bw = _demod_bw_for_window(use_mode, win_hz)
        self.engine.apply_sentinel_demod_mode(use_mode, bandwidth_hz=use_bw)

        try:
            if not use_current_span:
                self._status_text = f"锁定 {freq_hz/1e6:.4f}M [{trigger_tag or '信号'}]"
                vfo_off = self._tune_with_dc_offset(freq_hz, win_hz)
                if self._stop_evt.wait(0.08):
                    return
            else:
                center = self.engine.sdr.center_freq_hz if self.engine.sdr else freq_hz
                vfo_off = float(freq_hz - center)
                max_half = max(abs(float(win_hz[0])), abs(float(win_hz[1])))
                min_guard = max(30_000.0, max_half * 2.0 + 20_000.0)
                if abs(vfo_off) < min_guard:
                    vfo_off = self._tune_with_dc_offset(freq_hz, win_hz)
                    if self._stop_evt.wait(0.08):
                        return
                else:
                    self.engine.set_vfo_display_internal(freq_hz, vfo_off)

            # Enter recording phase AFTER tuning settles so live monitor audio has zero tuning pop
            self._phase = "recording"

            sr = self.engine.demod.sample_rate_hz
            target_sr = _capture_sr_for_window(win_hz[0], win_hz[1], sr)
            decimators, actual_cap_sr = build_complex_decimator_chain(sr, target_sr, min_rate_hz=8_000)
            with self._lock:
                self._active_capture_sr_hz = actual_cap_sr

            ts_start_str = time.strftime("%Y-%m-%d %H:%M:%S")
            ts_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            iq_filename, meta_filename, iq_path, meta_path = self._alloc_capture_paths(freq_hz)

            cap = self._run_capture_loop(
                iq_path, freq_hz, sr, vfo_off, decimators, actual_cap_sr, detect_window_hz=win_hz, band_key=band_key
            )
            end_reason = cap["end_reason"]
            total_iq_samples = cap["total_iq_samples"]
            duration_sec = total_iq_samples / float(actual_cap_sr) if actual_cap_sr > 0 else 0.0

            if end_reason == "physics_filtered":
                self.store._remove_file_quietly(iq_path)
                self._blocked_count_session += 1
                self._mark_cooldown(freq_hz, tol_hz=eff_tol, duration_sec=_PHYSICS_FILTER_COOLDOWN_SEC)
                mh = cap.get("mid_health") or {}
                lbl = mh.get("label", "干扰")
                conf = int(mh.get("confidence", 80))
                self._status_text = f"🛡 体检弃录{lbl} {freq_hz/1e6:.4f}M ({conf}%)"
                return

            self._mark_cooldown(freq_hz, tol_hz=eff_tol)

            if self._skip_and_ignore:
                self.store.add_ignore(
                    freq_hz=freq_hz, tolerance_hz=eff_tol, reason="手动跳过并标定为噪音", source="manual"
                )

            # User explicitly skipped (with or without noise marking): discard capture without archiving
            if end_reason == "user_skipped":
                self.store._remove_file_quietly(iq_path)
                self._status_text = (
                    f"🔇 已标噪音并跳过 {freq_hz/1e6:.4f}M"
                    if self._skip_and_ignore
                    else f"⏭ 已跳过 {freq_hz/1e6:.4f}M"
                )
                return

            min_samples = max(512, int(actual_cap_sr * 0.25))
            if end_reason == "false_trigger" or duration_sec < self.min_record_sec or total_iq_samples < min_samples:
                self.store._remove_file_quietly(iq_path)
                self._status_text = f"忽略瞬态毛刺 {freq_hz/1e6:.4f}M"
                return

            self._archive_capture(
                freq_hz=freq_hz,
                src_sr=sr,
                vfo_off=vfo_off,
                actual_cap_sr=actual_cap_sr,
                duration_sec=duration_sec,
                ts_start_str=ts_start_str,
                ts_iso=ts_iso,
                iq_filename=iq_filename,
                meta_filename=meta_filename,
                iq_path=iq_path,
                meta_path=meta_path,
                trigger_tag=trigger_tag,
                band_key=band_key,
                detect_window_hz=win_hz,
                detect_bw_hz=detect_bw_hz,
                tol_hz=eff_tol,
                demod_mode_used=self.resolve_monitor_mode(freq_hz),
                cap=cap,
            )
        finally:
            with self._lock:
                self._active_detect_window_hz = None
                self._active_detect_bw_hz = None
                self._active_capture_sr_hz = None
                self._active_preferred_mode = None

    def _archive_capture(
        self,
        *,
        freq_hz: int,
        src_sr: int,
        vfo_off: float,
        actual_cap_sr: int,
        duration_sec: float,
        ts_start_str: str,
        ts_iso: str,
        iq_filename: str,
        meta_filename: str,
        iq_path: str,
        meta_path: str,
        trigger_tag: str,
        band_key: str,
        detect_window_hz: tuple[float, float],
        detect_bw_hz: int,
        tol_hz: int,
        demod_mode_used: str,
        cap: dict[str, Any],
    ) -> None:
        end_reason = cap["end_reason"]
        peak_db_max = cap["peak_db_max"]
        snr_db_max = cap["snr_db_max"]
        floor_samples = cap["floor_samples"]
        telemetry_buf = cap["telemetry_buf"]
        pwr_max = cap.get("pwr_max")

        tel_iq = np.concatenate(telemetry_buf) if telemetry_buf else np.empty(0, dtype=np.complex64)
        telemetry = extract_rf_telemetry(tel_iq, actual_cap_sr, freq_hz)
        telemetry["power_timeline"] = cap["power_timeline"][:_TIMELINE_MAX_POINTS]
        telemetry["peak_db_max"] = round(peak_db_max, 1)
        telemetry["snr_db_max"] = round(snr_db_max, 1)
        telemetry["trigger_strategy"] = trigger_tag or "自动"
        telemetry["detect_bw_hz"] = int(detect_bw_hz)
        telemetry["detect_window_hz"] = [round(float(detect_window_hz[0]), 1), round(float(detect_window_hz[1]), 1)]
        mode_u = str(demod_mode_used).upper()
        telemetry["demod_mode"] = mode_u

        # Full-recording Max-Hold PSD adaptive bandwidth (accurate across widest speech excursion + neighbor valleys)
        wb_max_db: Optional[np.ndarray] = None
        if pwr_max is not None and pwr_max.size >= 64:
            wb_max_db = (10.0 * np.log10(pwr_max + 1e-12)).astype(np.float32, copy=False)
            ad = estimate_adaptive_bandwidth(wb_max_db, src_sr, vfo_off, mode_u, freq_hz=freq_hz)
        elif tel_iq.size >= 512:
            max_db = compute_max_hold_psd_db(tel_iq, 4096, max_frames=32)
            ad = estimate_adaptive_bandwidth(max_db, actual_cap_sr, 0.0, mode_u, freq_hz=freq_hz)
        else:
            ad = {"signal_detected": False, "adj_limited": False}

        # Final physical signal health inspection over full captured telemetry IQ
        signal_health = inspect_signal_physics(
            tel_iq if tel_iq.size >= 512 else None,
            actual_cap_sr,
            freq_hz,
            mode=mode_u,
            wideband_spec_db=wb_max_db,
            wideband_center_hz=float(freq_hz) - float(vfo_off),
            wideband_sr_hz=src_sr if wb_max_db is not None else None,
            sample_duration_sec=duration_sec,
            custom_bandplan=self._custom_bandplan(),
        )

        # Strict mode final gate: keep only high-confidence valid signals (never permanently blacklists)
        if self.noise_filter_mode == "strict" and end_reason != "user_stopped":
            if not (signal_health.get("verdict") == "valid" and int(signal_health.get("confidence", 0)) >= 65):
                self.store._remove_file_quietly(iq_path)
                self._blocked_count_session += 1
                self._mark_cooldown(freq_hz, tol_hz=tol_hz, duration_sec=_PHYSICS_FILTER_COOLDOWN_SEC)
                lbl = signal_health.get("label", "非有效信号")
                conf = int(signal_health.get("confidence", 0))
                self._status_text = f"🛡 严格纯净弃录 {freq_hz/1e6:.4f}M ({lbl} {conf}%)"
                return

        telemetry["signal_health"] = signal_health
        auto_bw_hz = (
            int(ad["bandwidth_hz"])
            if ad.get("signal_detected")
            else _demod_bw_for_window(mode_u, detect_window_hz)
        )
        telemetry["auto_bw_hz"] = auto_bw_hz
        telemetry["adj_limited"] = bool(ad.get("adj_limited", False))

        med_floor = float(np.median(floor_samples)) if floor_samples else telemetry.get("noise_floor_db", -90.0)
        telemetry["noise_floor_db"] = round(med_floor, 1)

        # Absorb persistent signal into baseline so sudden strategy won't repeatedly re-trigger on it
        if end_reason == "max_duration":
            self._tracker.upsert(freq_hz, snr_db_max, band_key)

        telemetry["end_reason"] = end_reason
        recognition: Optional[dict[str, Any]] = None
        recognition_audio: Optional[np.ndarray] = None
        with self._lock:
            use_recognition = self.noise_filter_mode == "speech"
        if use_recognition and end_reason != "user_stopped":
            self._status_text = f"🗣 语音识别中 {freq_hz/1e6:.4f}M..."
            recognition, recognition_audio = self._run_recognition(iq_path, actual_cap_sr, telemetry)
            verdict = str(recognition.get("verdict") or "")
            if verdict == "error":
                # Keep the already physics-validated IQ on runtime/model error; never penalize frequency.
                telemetry["recognition"] = {
                    k: v for k, v in recognition.items() if not str(k).startswith("_")
                }
                recognition_audio = None
            elif verdict != "speech":
                self.store._remove_file_quietly(iq_path)
                with self._lock:
                    self._recognition_dropped_session += 1
                self._handle_recognition_drop(freq_hz, tol_hz)
                category = str(recognition.get("category") or verdict or "non-speech")
                self._status_text = f"🗣 非语音丢弃 {freq_hz/1e6:.4f}M ({category})"
                return
            else:
                telemetry["recognition"] = {
                    k: v for k, v in recognition.items() if not str(k).startswith("_")
                }

        info = self.engine.info
        sigmf_meta = {
            "global": {
                "core:datatype": "ci16_le",
                "core:sample_rate": int(actual_cap_sr),
                "core:version": "1.0.0",
                "core:hw": f"{info.device_name} ({info.tuner_name})" if info else "RTL-SDR",
                "core:recorder": "LiteSDR Cyclic Monitor",
                "core:description": f"Raw baseband IQ capture at {format_frequency(freq_hz)} ({duration_sec:.2f}s, +{snr_db_max:.1f} dB SNR)",
                "litesdr:gain_db": self.engine.sdr.gain_db if self.engine.sdr else None,
                "litesdr:ppm": self.engine.sdr.ppm if self.engine.sdr else 0.0,
                "litesdr:end_reason": end_reason,
                "litesdr:trigger_strategy": trigger_tag,
                "litesdr:detect_bw_hz": int(detect_bw_hz),
                "litesdr:auto_bw_hz": int(auto_bw_hz),
                "litesdr:detect_window_hz": telemetry["detect_window_hz"],
                "litesdr:demod_mode": mode_u,
                "litesdr:telemetry": telemetry,
            },
            "captures": [{"core:sample_start": 0, "core:frequency": int(freq_hz), "core:datetime": ts_iso}],
            "annotations": [],
        }
        with open(meta_path, "w", encoding="utf-8") as fm:
            json.dump(sigmf_meta, fm, ensure_ascii=False, indent=2)

        file_size = os.path.getsize(iq_path) if os.path.isfile(iq_path) else 0
        ev = self.store.add_capture(
            created_at=ts_start_str,
            ended_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            freq_hz=freq_hz,
            sample_rate_hz=actual_cap_sr,
            duration_sec=duration_sec,
            peak_db=peak_db_max,
            noise_floor_db=med_floor,
            snr_db=snr_db_max,
            occupied_bw_hz=float(telemetry.get("occupied_bw_hz", 0.0)),
            end_reason=end_reason,
            iq_file=iq_filename,
            meta_file=meta_filename,
            file_size_bytes=file_size,
            telemetry=telemetry,
        )
        if recognition is not None and recognition.get("verdict") == "speech":
            if recognition_audio is not None:
                clip_path = os.path.join(self.store.clips_dir, self.store.clip_filename(str(ev["id"])))
                ev_id_str = str(ev["id"])
                try:
                    write_preview_wav(
                        clip_path,
                        recognition_audio,
                        on_before_replace=lambda nframes: self.store.set_event_preview(
                            ev_id_str,
                            {
                                "mode": str(recognition.get("modulation") or mode_u),
                                "bandwidth_hz": int(recognition.get("bandwidth_hz") or auto_bw_hz),
                                "denoise": False,
                                "denoise_profile": "",
                                "denoise_strength": 0.0,
                                "duration_sec": round(nframes / float(PREVIEW_SR), 2),
                            },
                        ),
                    )
                except Exception:
                    self.store._remove_file_quietly(clip_path)
            with self._lock:
                self._recognition_kept_session += 1
                # A kept speech capture resets the non-speech reject streak so interleaved
                # noise bursts cannot suppress an active voice channel for suppress_sec.
                self._recognition_rejects.pop(int(round(int(freq_hz) / 12_500.0)) * 12_500, None)
        self._events_captured_session += 1
        if recognition is not None and recognition.get("verdict") == "speech":
            self._status_text = f"🗣 已录语音 {freq_hz/1e6:.4f}M ({duration_sec:.1f}s)"
        elif recognition is not None and recognition.get("verdict") == "error":
            self._status_text = f"⚠ 语音识别异常，已保留原 IQ {freq_hz/1e6:.4f}M"
        else:
            self._status_text = f"✅ 已录 {freq_hz/1e6:.4f}M ({duration_sec:.1f}s)"

    def demodulate_capture_preview(
        self,
        ev_id: str,
        mode: str = "NFM",
        bandwidth_hz: Optional[int] = None,
        denoise: bool = False,
        denoise_profile: str = "mpsenet_purify",
        denoise_strength: float = 0.92,
        max_sec: float = 120.0,
    ) -> dict[str, Any]:
        key = str(ev_id)
        ev = self.store.get_event(key)
        if not ev:
            raise ValueError(f"Capture {key} not found")
        iq_path = os.path.join(self.store.raw_dir, ev["iq_file"])
        if not os.path.isfile(iq_path):
            raise FileNotFoundError("原始 IQ 文件不存在")

        sr = int(ev["sample_rate_hz"])
        iq = load_sigmf_iq(iq_path, max_samples=int(sr * max(1.0, min(180.0, float(max_sec)))))
        if iq.size < 256:
            raise ValueError("IQ 文件内容为空")

        mode_u = mode.upper()
        if bandwidth_hz is not None:
            eff_bw = int(bandwidth_hz)
        else:
            tel = ev["telemetry"]
            if mode_u == tel.get("demod_mode") and tel.get("auto_bw_hz"):
                eff_bw = int(round(float(tel["auto_bw_hz"])))
            else:
                max_db = compute_max_hold_psd_db(iq, 4096, max_frames=32)
                ad = estimate_adaptive_bandwidth(max_db, sr, 0.0, mode_u, freq_hz=int(ev["freq_hz"]))
                eff_bw = int(ad["bandwidth_hz"])

        tag = self.store.clip_filename(key)
        out_path = os.path.join(self.store.clips_dir, tag)
        rec_meta = ev["telemetry"].get("recognition")
        vfo_off = 0.0
        if (
            isinstance(rec_meta, dict)
            and str(rec_meta.get("modulation") or "").upper() == mode_u
            and rec_meta.get("vfo_offset_hz")
        ):
            try:
                vfo_off = float(rec_meta["vfo_offset_hz"])
            except (TypeError, ValueError):
                vfo_off = 0.0

        # Denoise and write to temp file BEFORE removing old clips, then atomically replace
        n_frames, used_bw, eff_strength, prof_label = render_demod_preview_wav(
            iq,
            sr,
            out_path,
            mode=mode_u,
            bandwidth_hz=eff_bw,
            vfo_offset_hz=vfo_off,
            denoise=bool(denoise),
            denoise_profile=denoise_profile,
            denoise_strength=denoise_strength,
            ai=self.ai,
            on_before_replace=lambda: self.store.remove_clips(key),
        )

        dur_sec = round(n_frames / 48_000.0, 1)
        result = {
            "id": key,
            "mode": mode_u,
            "bandwidth_hz": used_bw,
            "denoise": bool(denoise),
            "denoise_profile": denoise_profile,
            "denoise_profile_label": prof_label,
            "denoise_strength": round(eff_strength, 3),
            "audio_url": f"/api/clips/{tag}?t={int(time.time() * 1000)}",
            "file_path": os.path.abspath(out_path),
            "duration_sec": dur_sec,
        }
        self.store.set_event_preview(key, result)
        return result

    # ------------------------------------------------------------------
    # Cyclic Monitoring Loops with Automatic CFAR Thresholds & Reliable Baseline
    # ------------------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                wm = self.watch_mode
                if wm == "monitor_span":
                    self._step_monitor_span()
                elif wm == "bookmarks":
                    self._step_bookmarks()
                else:
                    self._step_patrol()
            except (SDRDeviceError, OSError) as exc:
                self._status_text = f"SDR 硬件断流，等待自动重连: {exc}"
                if hasattr(self.engine, "report_sdr_io_error"):
                    self.engine.report_sdr_io_error(exc)
                self._stop_evt.wait(1.0)
            except Exception as exc:
                self._status_text = f"循环监听异常: {exc}"
                self._stop_evt.wait(1.5)

    @staticmethod
    def _extract_span_peaks(
        spec: np.ndarray,
        center: int,
        sr: int,
        rf_stats: dict[str, float],
        min_snr_db: float,
        min_sep_hz: int = _BUCKET_HZ,
        snap_hz: int = 2_500,
    ) -> list[tuple[int, float, float]]:
        floor_db = rf_stats["floor_db"]
        min_pk = max(-108.0, floor_db + min_snr_db)
        entries = extract_spectrum_peaks(
            spec,
            center,
            sr,
            min_snr_db,
            margin_ratio=_SPAN_MARGIN_RATIO,
            floor_db=floor_db,
            min_peak_db=min_pk,
            min_sep_hz=min_sep_hz,
        )
        step = max(100, int(snap_hz))
        return [(int(round(e["freq_hz"] / step) * step), float(e["power_db"]), float(e["snr_db"])) for e in entries]

    def _step_monitor_span(self) -> None:
        self._phase = "scanning"
        self._current_freq_hz = None
        spec = self.engine.get_latest_spectrum()
        if spec is None or self.engine.sdr is None:
            self._stop_evt.wait(0.25)
            return
        center = self.engine.sdr.center_freq_hz
        sr = self.engine.sdr.sample_rate_hz
        lo_off, hi_off, sep_hz, snap_hz = infer_channel_profile(center)
        tol_hz = max(sep_hz, int(round(sep_hz * 1.2)))
        n = spec.size
        margin = int(n * _SPAN_MARGIN_RATIO)
        inner = spec[margin : n - margin]
        rf_stats = self._effective_rf_stats(
            self._tracker.update_auto_stats("span", "当前视宽", analyze_spectrum_thresholds(inner))
        )

        min_sub_snr = 3.0 if self._manual_threshold_or_none() is not None else 4.5

        # Multi-frame baseline learning (6 frames over ~2.1s) for reliable sudden detection
        if self._uses_baseline and not self._tracker.is_ready("span"):
            req_passes = 6
            sub_snr = max(min_sub_snr, rf_stats["auto_snr_db"] * 0.55)
            peaks = self._extract_span_peaks(
                spec, center, sr, rf_stats, min_snr_db=sub_snr, min_sep_hz=sep_hz, snap_hz=snap_hz
            )
            for f_hz, _val, snr in peaks:
                self._tracker.upsert(f_hz, snr, "span", tol_hz=tol_hz)
            done, ready = self._tracker.advance_pass("span", req_passes)
            with self._lock:
                self._status_text = (
                    f"守候中 · 当前视宽 [{self._active_strategy_summary()}]"
                    if ready
                    else f"基线学习 ({done}/{req_passes}) · 当前视宽"
                )
            self._stop_evt.wait(0.35)
            return

        sub_snr = max(min_sub_snr, rf_stats["auto_snr_db"] * 0.65)
        all_peaks = self._extract_span_peaks(
            spec, center, sr, rf_stats, min_snr_db=sub_snr, min_sep_hz=sep_hz, snap_hz=snap_hz
        )

        # Slowly decay baseline entries that genuinely disappeared over 12 consecutive checks
        if self._uses_baseline:
            seen_freqs = [f for f, _, _ in all_peaks]
            self._tracker.decay_region(
                seen_freqs,
                int(center - sr * 0.42),
                int(center + sr * 0.42),
                tol_hz=tol_hz,
                max_quiet=60,
            )

        self._status_text = f"守候中 · 当前视宽 [{self._active_strategy_summary()}]"

        # Evaluate candidates
        all_peaks.sort(key=lambda x: x[2], reverse=True)
        active_sudden_buckets: set[int] = set()
        for f_hz, val, snr in all_peaks:
            ok, tag = self._should_trigger_candidate(f_hz, val, snr, rf_stats, "span", tol_hz=tol_hz)
            if not ok:
                continue
            if self._uses_baseline:
                # Require 2 consecutive frames to eliminate single-frame RF spikes
                b = self._tracker.bucket(f_hz, bucket_hz=sep_hz)
                active_sudden_buckets.add(b)
                if not self._tracker.confirm_pending(b, required=2):
                    continue
            sig_lo, sig_hi, sig_sep, _ = infer_channel_profile(f_hz)
            sig_tol = max(sig_sep, int(round(sig_sep * 1.2)))
            if self.noise_filter_mode != "tag_only":
                wb_h = inspect_wideband_candidate(
                    spec, center, sr, f_hz, mode=self.monitor_mode, custom_bandplan=self._custom_bandplan()
                )
                if self._stage1_should_skip(wb_h, f_hz, sig_tol):
                    continue
            self._record_signal_until_end(
                f_hz,
                use_current_span=True,
                trigger_tag=tag,
                band_key="span",
                detect_window_hz=(sig_lo, sig_hi),
                tol_hz=sig_tol,
            )
            return

        self._tracker.prune_pending(active_sudden_buckets)

        self._stop_evt.wait(0.25)

    def _step_bookmarks(self) -> None:
        bms = self.engine.bookmarks.to_dicts()
        if not bms:
            self._status_text = "收藏夹为空，请先收藏频点或切换至多频段巡逻"
            self._stop_evt.wait(1.0)
            return

        req_passes = 2
        learning = self._uses_baseline and not self._tracker.is_ready("bookmarks")
        pass_no = self._tracker.get_pass_count("bookmarks") + 1

        for bm in bms:
            if self._stop_evt.is_set():
                return
            f_hz = int(bm["freq_hz"])
            lo_off, hi_off, bm_tol = _bookmark_detect_window(bm)
            if not learning and (self.store.is_ignored(f_hz) or self._tracker.in_cooldown(f_hz, tol_hz=bm_tol)):
                continue
            self._phase = "scanning"
            self._current_freq_hz = f_hz
            self._status_text = (
                f"基线学习 ({pass_no}/{req_passes}) · 收藏夹"
                if learning
                else f"轮询收藏 · {bm['name']} ({f_hz/1e6:.3f}M)"
            )
            self._tune_with_dc_offset(f_hz, (lo_off, hi_off))
            if self._stop_evt.wait(0.20):
                return
            spec = self.engine.get_latest_spectrum()
            if spec is None:
                continue
            n = spec.size
            margin = int(n * _CHUNK_MARGIN_RATIO)
            inner = spec[margin : n - margin]
            rf_stats = self._effective_rf_stats(
                self._tracker.update_auto_stats(f"bm_{f_hz}", bm["name"], analyze_spectrum_thresholds(inner))
            )
            floor_db = rf_stats["floor_db"]
            bin_hz = self.engine.demod.sample_rate_hz / float(n)
            center_hz = self.engine.sdr.center_freq_hz if self.engine.sdr else f_hz
            mid = n / 2.0 + (f_hz - center_hz) / bin_hz
            lo_bin = max(0, int(math.floor(mid + lo_off / bin_hz)))
            hi_bin = min(n, int(math.ceil(mid + hi_off / bin_hz)) + 1)
            if hi_bin <= lo_bin:
                cb = max(0, min(n - 1, int(round(mid))))
                lo_bin, hi_bin = max(0, cb - 1), min(n, cb + 2)
            peak_db = float(np.max(spec[lo_bin:hi_bin]))
            snr = max(0.0, peak_db - floor_db)
            min_sub_snr = 3.0 if self._manual_threshold_or_none() is not None else 4.5

            if learning:
                if snr >= max(min_sub_snr, rf_stats["auto_snr_db"] * 0.55):
                    self._tracker.upsert(f_hz, snr, "bookmarks", tol_hz=bm_tol)
                continue

            ok, tag = self._should_trigger_candidate(f_hz, peak_db, snr, rf_stats, "bookmarks", tol_hz=bm_tol)
            if ok:
                if self.noise_filter_mode != "tag_only":
                    wb_h = inspect_wideband_candidate(
                        spec,
                        center_hz,
                        self.engine.demod.sample_rate_hz,
                        f_hz,
                        mode=bm.get("mode") or self.monitor_mode,
                        custom_bandplan=self._custom_bandplan(),
                    )
                    if self._stage1_should_skip(wb_h, f_hz, bm_tol):
                        continue
                self._record_signal_until_end(
                    f_hz,
                    use_current_span=False,
                    trigger_tag=tag,
                    band_key="bookmarks",
                    detect_window_hz=(lo_off, hi_off),
                    tol_hz=bm_tol,
                    preferred_mode=bm.get("mode"),
                )
            elif self._uses_baseline:
                if snr >= max(min_sub_snr, rf_stats["auto_snr_db"] * 0.65):
                    self._tracker.upsert(f_hz, snr, "bookmarks", tol_hz=bm_tol)
                else:
                    self._tracker.decay_region([], f_hz - bm_tol, f_hz + bm_tol, tol_hz=bm_tol, max_quiet=30)

        if learning:
            self._tracker.advance_pass("bookmarks", req_passes)

    def _step_patrol(self) -> None:
        with self._lock:
            active_bands = [dict(b) for b in self.bands if b.get("enabled")]
        if not active_bands:
            self._status_text = "请至少勾选一个巡逻频段（默认全关）或手动添加频段"
            self._stop_evt.wait(1.0)
            return

        for band in active_bands:
            if self._stop_evt.is_set():
                return
            self._phase = "scanning"
            self._current_freq_hz = None
            band_id = str(band.get("id", band.get("label", "")))
            label = band.get("label", "")
            b_lo, b_hi = int(band["start_hz"]), int(band["end_hz"])
            lo_off, hi_off, band_sep, _ = infer_channel_profile((b_lo + b_hi) // 2)
            b_step = int(band.get("step_hz", band_sep))
            tol_hz = max(band_sep, int(round(b_step * 0.85)))

            req_passes = 2 if (b_hi - b_lo) > 5_000_000 else 3
            learning = self._uses_baseline and not self._tracker.is_ready(band_id)
            pass_no = self._tracker.get_pass_count(band_id) + 1

            self._status_text = (
                f"基线学习 ({pass_no}/{req_passes}) · {label}"
                if learning
                else f"巡逻中 · {label}"
            )

            stations, band_rf = self.engine.scan_band_auto_internal(
                start_hz=b_lo,
                end_hz=b_hi,
                step_hz=b_step,
                snr_scale=0.60 if learning else 1.0,
                manual_floor_db=self._manual_floor_or_none(),
                manual_snr_db=self._manual_threshold_or_none(),
                restore_prev=False,
                inspect_candidates=(not learning and self.noise_filter_mode != "tag_only"),
            )
            rf_stats = self._effective_rf_stats(self._tracker.update_auto_stats(band_id, label, band_rf))

            if learning:
                for st in stations:
                    self._tracker.upsert(int(st["freq_hz"]), float(st["snr_db"]), band_id, tol_hz=tol_hz)
                self._tracker.advance_pass(band_id, req_passes)
                self._stop_evt.wait(0.20)
                continue

            if self._uses_baseline:
                seen_freqs = [int(st["freq_hz"]) for st in stations]
                self._tracker.decay_region(seen_freqs, b_lo, b_hi, tol_hz=tol_hz, max_quiet=60)

            candidates: list[tuple[dict[str, Any], str]] = []
            for st in stations:
                f_hz = int(st["freq_hz"])
                pk_db = float(st["power_db"])
                snr_db = float(st["snr_db"])
                local_stats = st.get("auto_stats") or rf_stats
                ok, tag = self._should_trigger_candidate(f_hz, pk_db, snr_db, local_stats, band_id, tol_hz=tol_hz)
                if ok:
                    candidates.append((st, tag))
                elif self._uses_baseline and not self._tracker.is_sudden_candidate(f_hz, snr_db, tol_hz=tol_hz):
                    self._tracker.upsert(f_hz, snr_db, band_id, tol_hz=tol_hz)

            candidates.sort(key=lambda pair: float(pair[0]["snr_db"]), reverse=True)

            for st, tag in candidates[:4]:
                if self._stop_evt.is_set():
                    return
                st_freq = int(st["freq_hz"])
                sig_lo, sig_hi, sig_sep, _ = infer_channel_profile(st_freq)
                sig_tol = max(sig_sep, int(round(b_step * 0.85)))
                if self._stage1_should_skip(st.get("wb_health"), st_freq, sig_tol):
                    continue
                self._record_signal_until_end(
                    st_freq,
                    use_current_span=False,
                    trigger_tag=tag,
                    band_key=band_id,
                    detect_window_hz=(sig_lo, sig_hi),
                    tol_hz=sig_tol,
                )
                if self._stop_evt.wait(0.15):
                    return

            self._stop_evt.wait(0.30)
