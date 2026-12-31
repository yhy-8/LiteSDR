"""Real-time SDR Radio Engine coordinating hardware IQ capture, DSP demodulation,
dedicated asynchronous GPU/CPU audio purification worker (zero-stutter),
synchronized dual-stream (.wav + .sdrraw) pre-record / continuous recording,
high-res 4096-bin FFT streaming, manual pause, and mutually-exclusive cyclic monitoring.
"""

from __future__ import annotations

import base64
from collections import deque
import os
import queue
import threading
import time
from typing import Any, Optional

import numpy as np

from . import PROJECT_ROOT
from .audio_stream import AUDIO_CHANNELS, AUDIO_RATE_HZ, AudioStreamHub
from .band_scanner import compute_max_hold_psd_db, estimate_adaptive_bandwidth, sweep_rf_band
from .bandplan import BANDPLAN_CATEGORIES, get_bandplan_segments
from .bookmarks import BAND_PRESETS, BookmarkStore
from .dsp import MODE_SPECS, MODES, Demodulator, SpectrumAnalyzer, StatefulLinearResampler
from .gpu_ai import AIModelUnavailableError, DENOISE_PROFILES, GPUNeuralEngine
from .recording_store import WF_DB_MAX, WF_DB_MIN
from .sdr_device import BaseSDRDevice, DeviceInfo, SDRDeviceError, open_sdr
from .sentinel import SentinelAgent
from .session_recorder import SessionRecorder
from .settings_store import SettingsStore, get_default_settings
from .signal_inspector import LiveSignalHealthTracker

FFT_SIZE = 4096
DB_MIN = WF_DB_MIN
DB_MAX = WF_DB_MAX

IQ_CHUNK_SAMPLES = 32768
DEFAULT_FLOOR_DB = -90.0
UNCHANGED = "UNCHANGED"

VFO_EDGE_RATIO = 0.40
VFO_KEEP_RATIO = 0.42
VFO_MAX_OFFSET_RATIO = 0.44
SSE_MIN_FRAME_INTERVAL = 0.044
SWEEP_FRAME_INTERVAL = 0.035

_ALLOWED_UI_SETTINGS = frozenset(
    {"db_view_min", "db_view_max", "scan_start", "scan_end", "scan_step_khz", "scan_snr", "bandplan_enabled"}
)


def _put_drop_oldest(q: queue.Queue, item: Any) -> None:
    """Non-blocking queue enqueue that drops the oldest element when full."""
    if q.full():
        try:
            q.get_nowait()
        except queue.Empty:
            pass
    try:
        q.put_nowait(item)
    except queue.Full:
        pass


class ManualModeConflictError(RuntimeError):
    """Raised when a manual operation is attempted while background cyclic monitoring is active."""


class RadioEngine:
    """Thread-safe controller for a live RTL-SDR receiver.

    Lock hierarchy (never invert): `_hw_lock` -> `_state_lock` -> `_subs_lock`.
    External subsystem calls (`sentinel`, `session_recorder`, `ai`, `bookmarks`, `settings`)
    are invoked outside `_state_lock`.
    """

    def __init__(
        self,
        backend: str = "auto",
        device: Optional[str] = None,
        sample_rate_hz: Optional[int] = None,
        freq_hz: Optional[int] = None,
        mode: Optional[str] = None,
        recordings_dir: Optional[str] = None,
        sentinel_dir: Optional[str] = None,
        bookmarks_path: Optional[str] = None,
        settings_path: Optional[str] = None,
        persist_settings: bool = True,
        autostart_sentinel: bool = False,
        auto_reconnect: bool = True,
        reconnect_backoff_sec: tuple[float, ...] = (2.0, 4.0, 8.0, 15.0, 30.0),
        rx_stall_timeout_sec: float = 10.0,
    ) -> None:
        self.backend_req = backend
        self.device_req = device
        self.autostart_sentinel = bool(autostart_sentinel)
        self.auto_reconnect_on_drop = bool(auto_reconnect)
        self._reconnect_backoff_sec = tuple(max(0.01, float(x)) for x in reconnect_backoff_sec) or (2.0,)
        self._rx_stall_timeout_sec = max(0.2, float(rx_stall_timeout_sec))
        base_dir = PROJECT_ROOT
        self.recordings_dir = recordings_dir or os.path.join(base_dir, "recordings")

        self._persist_enabled = bool(persist_settings)
        self.settings = SettingsStore(settings_path, persist=self._persist_enabled)
        saved = self.settings.get_all() if self._persist_enabled else get_default_settings()
        t_cfg = saved["tuner"]
        a_cfg = saved["audio"]
        ai_cfg = saved["ai"]
        hw_cfg = saved["hardware"]
        rec_cfg = saved["recording"]

        init_sr = int(sample_rate_hz) if sample_rate_hz is not None else int(hw_cfg.get("sample_rate_hz", 2_400_000))
        init_freq = int(freq_hz) if freq_hz is not None else int(t_cfg.get("tuned_freq_hz", 100_000_000))
        init_mode = str(mode).upper() if mode is not None else str(t_cfg.get("mode", "WFM")).upper()
        if init_mode not in MODE_SPECS:
            init_mode = "WFM"
        init_fft = int(hw_cfg.get("fft_size", FFT_SIZE))
        if init_fft not in SpectrumAnalyzer.VALID_FFT_SIZES:
            init_fft = FFT_SIZE

        self.sdr: Optional[BaseSDRDevice] = None
        self.info: Optional[DeviceInfo] = None
        self.demod = Demodulator(sample_rate_hz=init_sr, audio_rate_hz=AUDIO_RATE_HZ, mode=init_mode)
        if mode is None and t_cfg.get("bandwidth_hz"):
            try:
                self.demod.set_bandwidth(int(t_cfg["bandwidth_hz"]))
            except (TypeError, ValueError):
                pass
        self.volume: float = max(0.0, min(2.0, float(a_cfg.get("volume", 0.8))))
        self.muted: bool = bool(a_cfg.get("muted", False))
        self.demod.squelch_db = None if a_cfg.get("squelch_db") is None else float(a_cfg["squelch_db"])

        self.spectrum = SpectrumAnalyzer(fft_size=init_fft, avg_alpha=0.38)
        self.audio_hub = AudioStreamHub(sample_rate=AUDIO_RATE_HZ, channels=AUDIO_CHANNELS)
        self._live_resampler = StatefulLinearResampler()
        self.session_recorder = SessionRecorder(self.recordings_dir, audio_rate=AUDIO_RATE_HZ, channels=1)
        self.session_recorder.configure(
            pre_record_enabled=rec_cfg.get("pre_record_enabled", True),
            pre_record_sec=rec_cfg.get("pre_record_sec", 30.0),
            iq_mode=rec_cfg.get("iq_mode", "full_span"),
            iq_bandwidth_hz=rec_cfg.get("iq_bandwidth_hz"),
        )
        self.bookmarks = BookmarkStore(bookmarks_path)

        self.ai = GPUNeuralEngine()
        self.sentinel = SentinelAgent(
            self,
            self.ai,
            sentinel_dir or os.path.join(base_dir, "sentinel_data"),
            settings=self.settings if self._persist_enabled else None,
        )

        self.ai_denoise_strength: float = max(0.2, min(1.0, float(ai_cfg.get("denoise_strength", 0.92))))
        prof = str(ai_cfg.get("denoise_profile", "mpsenet_purify"))
        self.ai_denoise_profile: str = prof if prof in DENOISE_PROFILES else "mpsenet_purify"
        want_ai = bool(ai_cfg.get("denoise_enabled", False))
        ok_ai, _, _ = self.ai.check_profile_ready(self.ai_denoise_profile)
        self.ai_denoise_enabled: bool = want_ai and ok_ai

        # Non-intrusive continuous IQ stream subscribers (used by Sentinel recording)
        self._iq_streams_lock = threading.Lock()
        self._iq_streams: set[queue.Queue] = set()

        # Dedicated async audio/GPU worker queue (completely decouples GPU inference from USB RX!)
        self._audio_in_q: queue.Queue[Optional[tuple[np.ndarray, bool, float, str, bool]]] = queue.Queue(maxsize=64)
        self._audio_worker: Optional[threading.Thread] = None

        # Low-rate (~3 Hz) physical signal health telemetry worker (zero impact on 45ms RX/FFT loop)
        self._health_lock = threading.Lock()
        self._health_tracker = LiveSignalHealthTracker(window_sec=1.6, spec_window_frames=8, warmup_sec=0.55)
        self._latest_health: Optional[dict[str, Any]] = None
        self._health_worker: Optional[threading.Thread] = None

        self._initial_sr = init_sr
        self._initial_freq = init_freq
        self._initial_gain_db = hw_cfg.get("gain_db")
        self._initial_if_bw_hz = hw_cfg.get("if_bandwidth_hz")
        self._initial_ppm = float(hw_cfg.get("ppm", 0.0))

        self.tuned_freq_hz: int = init_freq
        self.step_hz: int = (
            int(t_cfg.get("step_hz", MODE_SPECS[init_mode].default_step_hz))
            if mode is None
            else MODE_SPECS[init_mode].default_step_hz
        )
        tm = str(t_cfg.get("tune_mode", "free")).lower()
        self.tune_mode: str = tm if tm in ("free", "center") else "free"

        self._state_lock = threading.RLock()
        self._hw_lock = threading.Lock()
        self._running = False
        self._paused = False
        self._scanning = False
        self._manual_snapshot: Optional[dict[str, Any]] = None
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[str] = None
        self._device_error: Optional[str] = None

        self._rx_wake_evt = threading.Event()
        self._reconnect_requested: bool = False
        self._reconnecting: bool = False
        self._reconnect_count: int = 0
        self._last_reconnect_at: Optional[str] = None
        self._resume_sentinel_after_reconnect: bool = False

        self._subs_lock = threading.Lock()
        self._subscribers: set[queue.Queue] = set()
        self._sse_closed: bool = False
        self._last_spectrum_db: np.ndarray = np.full(init_fft, DEFAULT_FLOOR_DB, dtype=np.float32)
        self._recent_iq: deque[np.ndarray] = deque(maxlen=4)
        self._last_frame_ts: float = 0.0
        self._fps: float = 0.0

    def _save_settings(self, section: str, values: dict[str, Any]) -> None:
        if self._persist_enabled:
            self.settings.update_section(section, values)

    @property
    def device_connected(self) -> bool:
        return self.sdr is not None

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def operating_mode(self) -> str:
        if self.sdr is None:
            return "offline"
        if self.sentinel.running:
            return "sentinel"
        if self._paused:
            return "paused"
        return "manual"

    def _require_sdr(self) -> None:
        if self.sdr is None or self.info is None:
            raise RuntimeError("未检测到 SDR 设备，请插入 RTL-SDR 后点击顶部「重连」")

    def _require_manual_mode(self) -> None:
        if self.sentinel.running:
            raise ManualModeConflictError("后台循环监听运行中，与人工使用互斥，请先停止循环监听后再操作")

    def _drain_audio_in_q(self) -> None:
        while True:
            try:
                self._audio_in_q.get_nowait()
            except queue.Empty:
                break

    def _reset_audio_pipeline(self, *, flush_output: bool = True, reset_ai: bool = True) -> None:
        self._drain_audio_in_q()
        with self._state_lock:
            self._live_resampler.reset()
        if flush_output:
            self.audio_hub.flush()
        if reset_ai:
            self.ai.reset_live_state()

    def _start_workers(self) -> None:
        if self._audio_worker is None or not self._audio_worker.is_alive():
            self._audio_worker = threading.Thread(target=self._audio_worker_loop, name="sdr-gpu-audio", daemon=True)
            self._audio_worker.start()
        if self._health_worker is None or not self._health_worker.is_alive():
            self._health_worker = threading.Thread(target=self._health_worker_loop, name="sdr-signal-health", daemon=True)
            self._health_worker.start()
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._rx_loop, name="sdr-rx", daemon=True)
            self._thread.start()

    def _recording_summary(self, rec_st: dict[str, Any]) -> tuple[bool, float]:
        return bool(rec_st["active"]), float(rec_st["duration_sec"])

    def _open_and_init_sdr(self) -> None:
        sdr = open_sdr(
            backend=self.backend_req,
            device=self.device_req,
            sample_rate=self._initial_sr,
            center_freq=self.tuned_freq_hz or self._initial_freq,
        )
        info = sdr.get_info()
        try:
            if self._initial_gain_db is not None and info.supports_manual_gain:
                sdr.set_gain(float(self._initial_gain_db))
            else:
                sdr.set_gain(None)
        except (SDRDeviceError, OSError, ValueError):
            pass
        try:
            if self._initial_if_bw_hz is not None and info.supports_bandwidth:
                sdr.set_bandwidth(int(self._initial_if_bw_hz))
            else:
                sdr.set_bandwidth(None)
        except (SDRDeviceError, OSError, ValueError):
            pass
        try:
            if self._initial_ppm:
                sdr.set_ppm(float(self._initial_ppm))
        except (SDRDeviceError, OSError, ValueError):
            pass

        with self._state_lock:
            self.sdr = sdr
            self.info = info
            actual_sr = sdr.sample_rate_hz
            self.demod.set_sample_rate(actual_sr)
            self._live_resampler.reset()
            self.tuned_freq_hz = sdr.center_freq_hz
            self.demod.set_vfo_offset(0.0)
            self.spectrum.reset()
            self._device_error = None
            self._error = None

    def start(self, allow_no_device: bool = False) -> bool:
        if self._running:
            return self.sdr is not None
        connected = False
        try:
            self._open_and_init_sdr()
            connected = True
        except SDRDeviceError as exc:
            if not allow_no_device:
                raise
            self.sdr = None
            self.info = None
            self._device_error = str(exc)

        self._running = True
        self._paused = False
        self._rx_wake_evt.clear()
        with self._subs_lock:
            self._sse_closed = False
        self.audio_hub.reopen()
        if connected:
            self._reconnecting = False
            self._reconnect_requested = False
            self._start_workers()
            if self.autostart_sentinel:
                try:
                    self.sentinel.start()
                except (ValueError, RuntimeError) as exc:
                    self._error = f"自动启动循环监听失败: {exc}"
        elif self.auto_reconnect_on_drop:
            with self._state_lock:
                self._reconnecting = True
                self._reconnect_requested = False
                self._resume_sentinel_after_reconnect = bool(self.autostart_sentinel)
                if not self._device_error:
                    self._device_error = "等待 RTL-SDR 设备上线"
            self._start_workers()
        if self.ai.available:
            self.ai.preload_async(active_profile=self.ai_denoise_profile)
        return connected

    def _notify_iq_streams_eof(self) -> None:
        with self._iq_streams_lock:
            for q in list(self._iq_streams):
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass

    def report_sdr_io_error(self, exc: Exception) -> None:
        """Signal the single `sdr-rx` hardware loop to tear down and reconnect with backoff."""
        if not self._running or not self.auto_reconnect_on_drop:
            return
        self._notify_iq_streams_eof()
        with self._state_lock:
            self._reconnect_requested = True
            self._reconnecting = True
            self._device_error = f"USB 断流，正在自动重连: {exc}"
            if self.sentinel.running or self.autostart_sentinel:
                self._resume_sentinel_after_reconnect = True
        self._rx_wake_evt.set()

    def _handle_reconnect_cycle(self) -> None:
        """Single-threaded hardware teardown & backoff reconnect executed exclusively inside `sdr-rx`."""
        if self.sentinel.running:
            with self._state_lock:
                self._resume_sentinel_after_reconnect = True
            try:
                self.sentinel.stop(restore_manual=False)
            except Exception:
                pass

        with self._hw_lock:
            old_sdr = self.sdr
            with self._state_lock:
                self.sdr = None
                self.info = None
                self._reconnect_requested = False
                self._reconnecting = True
            if old_sdr is not None:
                try:
                    old_sdr.close()
                except Exception:
                    pass
        self._publish_frame(self._last_spectrum_db, force=True)

        attempt = 0
        while self._running and self.sdr is None:
            delay = self._reconnect_backoff_sec[min(attempt, len(self._reconnect_backoff_sec) - 1)]
            self._rx_wake_evt.clear()
            if not self._running or self.sdr is not None:
                break
            self._rx_wake_evt.wait(delay)
            if not self._running or self.sdr is not None:
                break
            attempt += 1
            try:
                with self._hw_lock:
                    if self.sdr is None:
                        self._open_and_init_sdr()
            except Exception as exc:
                self._device_error = f"自动重连失败 (第 {attempt} 次): {exc}"
                self._publish_frame(self._last_spectrum_db, force=True)
                continue

            with self._state_lock:
                self._reconnecting = False
                self._reconnect_requested = False
                self._reconnect_count += 1
                self._last_reconnect_at = time.strftime("%Y-%m-%d %H:%M:%S")
                should_resume = self._resume_sentinel_after_reconnect
                self._resume_sentinel_after_reconnect = False
                self._paused = False
            if should_resume and self._running and not self.sentinel.running:
                try:
                    self.sentinel.start()
                except (ValueError, RuntimeError) as exc:
                    self._error = f"重连后恢复循环监听失败: {exc}"
            self._publish_frame(self._last_spectrum_db, force=True)
            return

        with self._state_lock:
            if not self._running or self.sdr is not None:
                self._reconnecting = False
                self._reconnect_requested = False
        self._publish_frame(self._last_spectrum_db, force=True)

    def reconnect_device(self) -> dict[str, Any]:
        """Attempt to detect and attach an RTL-SDR device immediately while the server is running."""
        if self.sdr is not None:
            return self.get_state(include_static=False, include_modes=False)
        with self._hw_lock:
            if self.sdr is not None:
                return self.get_state(include_static=False, include_modes=False)
            try:
                self._open_and_init_sdr()
            except SDRDeviceError as exc:
                self._device_error = str(exc)
                raise
            with self._state_lock:
                self._paused = False
                self._reconnecting = False
                self._reconnect_requested = False
                self._resume_sentinel_after_reconnect = False
                self._last_reconnect_at = time.strftime("%Y-%m-%d %H:%M:%S")
            if self._running:
                self._start_workers()
                self._rx_wake_evt.set()
        self._publish_frame(self._last_spectrum_db, force=True)
        return self.get_state(include_static=False, include_modes=False)

    def stop(self) -> None:
        self._running = False
        self._rx_wake_evt.set()
        self.sentinel.stop(restore_manual=False)
        self.session_recorder.stop_continuous()
        self._paused = False
        _put_drop_oldest(self._audio_in_q, None)
        with self._iq_streams_lock:
            for q in list(self._iq_streams):
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
            self._iq_streams.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._audio_worker is not None:
            self._audio_worker.join(timeout=2.0)
            self._audio_worker = None
        if self._health_worker is not None:
            self._health_worker.join(timeout=1.5)
            self._health_worker = None
        self.audio_hub.close_all()
        with self._hw_lock, self._state_lock:
            if self.sdr is not None:
                self.sdr.close()
                self.sdr = None
        for store in (self.sentinel.store, self.session_recorder.store):
            try:
                store.checkpoint_wal("TRUNCATE")
            except Exception:
                pass
        with self._subs_lock:
            self._sse_closed = True
            for q in list(self._subscribers):
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
            self._subscribers.clear()

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=4)
        with self._subs_lock:
            if self._sse_closed:
                q.put_nowait(None)
            else:
                self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._subs_lock:
            self._subscribers.discard(q)

    def _has_sse_subscribers(self) -> bool:
        with self._subs_lock:
            return bool(self._subscribers)

    # ------------------------------------------------------------------
    # Dedicated Async GPU Audio Worker (Zero-Stutter Pure Web Audio!)
    # ------------------------------------------------------------------
    def _sentinel_audio_allowed(self) -> bool:
        return bool(
            self.sentinel.running
            and self.sentinel.phase == "recording"
            and self.sentinel.monitor_audio
            and (not self._scanning)
            and self.audio_hub.has_listeners("sentinel")
        )

    def _should_deliver_audio(self, is_sentinel: bool) -> bool:
        if is_sentinel:
            return self._sentinel_audio_allowed()
        return (not self._paused) and (not self.sentinel.running)

    def _audio_worker_loop(self) -> None:
        while self._running:
            try:
                item = self._audio_in_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            try:
                audio_f32, use_denoise, strength, profile, is_sentinel = item
                if audio_f32.size == 0 or not self._should_deliver_audio(is_sentinel):
                    continue

                if use_denoise and self.ai.available:
                    audio_out = self.ai.process_live_chunk(audio_f32, strength=strength, profile=profile)
                else:
                    audio_out = audio_f32

                if audio_out.size == 0 or not self._should_deliver_audio(is_sentinel):
                    continue

                if not is_sentinel:
                    # Feed clean unity-gain audio (post-denoise) so browser volume/mute never corrupts .wav files
                    self.session_recorder.push_audio(audio_out)
                    self.audio_hub.publish("live", audio_out)
                else:
                    self.audio_hub.publish("sentinel", audio_out)
            except Exception as exc:
                self._error = f"音频处理异常: {exc}"

    def _reset_health_tracker(self) -> None:
        with self._health_lock:
            self._health_tracker.reset()
            self._latest_health = None

    def _health_worker_loop(self) -> None:
        """Low-rate (~3 Hz) physical signal health evaluator decoupled from USB RX & FFT streaming."""
        while self._running:
            time.sleep(0.32)
            if not self._running:
                break
            if self.sdr is None or self._scanning or self.sentinel.running or not self._has_sse_subscribers():
                if self._latest_health is not None:
                    self._reset_health_tracker()
                continue
            if self._paused:
                continue
            with self._state_lock:
                if self.sdr is None or self._last_spectrum_db is None or self._last_spectrum_db.size < 64:
                    continue
                spec_copy = self._last_spectrum_db.copy()
                center_hz = int(self.sdr.center_freq_hz)
                sr_hz = int(self.demod.sample_rate_hz)
                tuned_hz = int(self.tuned_freq_hz)
                mode = str(self.demod.mode)
            try:
                custom_bp = self.settings.get_section("ui").get("custom_bandplan")
                with self._health_lock:
                    res = self._health_tracker.evaluate(
                        wideband_spec_db=spec_copy,
                        center_hz=center_hz,
                        sample_rate_hz=sr_hz,
                        tuned_hz=tuned_hz,
                        mode=mode,
                        custom_bandplan=custom_bp,
                    )
                    self._latest_health = res
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Sentinel Mutual Exclusion & Live IQ Streaming Hooks
    # ------------------------------------------------------------------
    def apply_sentinel_demod_mode(self, mode: str, bandwidth_hz: Optional[int] = None) -> None:
        m = str(mode).upper()
        if m not in MODE_SPECS:
            return
        with self._state_lock:
            lo, hi = self.demod.bandwidth_bounds(m)
            req_bw = int(bandwidth_hz) if bandwidth_hz is not None else MODE_SPECS[m].default_bw_hz
            target_bw = max(lo, min(hi, req_bw))
            if self.demod.mode != m or self.demod.bandwidth_hz != target_bw:
                self.demod.set_mode(m, bandwidth_hz=target_bw)
            else:
                self.demod.reset_state()
        self._reset_audio_pipeline(flush_output=False, reset_ai=True)

    def flush_sentinel_audio(self) -> None:
        self._reset_audio_pipeline(flush_output=True, reset_ai=True)

    def _enter_idle_standby_if_paused(self) -> None:
        """Power down SDR hardware while live reception is paused and Sentinel is idle."""
        with self._hw_lock:
            with self._state_lock:
                should_sleep = self._paused and not self.sentinel.running and not self._scanning
            if not should_sleep:
                return
            self.audio_hub.flush()
            if self.sdr is not None:
                self.sdr.enter_standby()

    def _wake_from_standby_locked(self) -> None:
        """Wake SDR hardware from standby (caller MUST hold `_hw_lock`)."""
        if self.sdr is not None and self.sdr.is_standby:
            self.sdr.exit_standby()

    def on_sentinel_start(self) -> None:
        with self._hw_lock:
            self._wake_from_standby_locked()
            with self._state_lock:
                was_paused = bool(self._paused)
                self._paused = False
                self._manual_snapshot = {
                    "tuned_hz": self.tuned_freq_hz,
                    "center_hz": self.sdr.center_freq_hz if self.sdr else self.tuned_freq_hz,
                    "mode": self.demod.mode,
                    "bandwidth_hz": self.demod.bandwidth_hz,
                    "squelch_db": self.demod.squelch_db,
                    "was_paused": was_paused,
                }
                # Disable manual squelch during sentinel live monitor so captured signals are always audible
                self.demod.squelch_db = None
        self.session_recorder.set_sentinel_suspended(True)
        self._reset_audio_pipeline(flush_output=True, reset_ai=True)

    def on_sentinel_stop(self, restore_manual: bool = True) -> None:
        with self._state_lock:
            snap = self._manual_snapshot
            self._manual_snapshot = None
            was_paused = bool(snap.get("was_paused", False)) if (snap and restore_manual) else False
            self._paused = was_paused
        self._reset_audio_pipeline(flush_output=True, reset_ai=True)
        if snap and self.sdr is not None:
            try:
                if restore_manual:
                    self.tune_internal(int(snap["tuned_hz"]), recenter=True)
                with self._state_lock:
                    self.demod.set_mode(str(snap["mode"]), bandwidth_hz=int(snap["bandwidth_hz"]))
                    self.demod.squelch_db = snap.get("squelch_db")
            except (SDRDeviceError, RuntimeError, ValueError):
                pass
        self.session_recorder.set_sentinel_suspended(False)
        if was_paused and restore_manual:
            self._enter_idle_standby_if_paused()

    def start_iq_stream(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=128)
        with self._iq_streams_lock:
            self._iq_streams.add(q)
        return q

    def stop_iq_stream(self, q: queue.Queue) -> None:
        with self._iq_streams_lock:
            self._iq_streams.discard(q)

    def _publish_frame(
        self,
        spec_db: np.ndarray,
        center_override: Optional[int] = None,
        tuned_override: Optional[int] = None,
        sr_override: Optional[int] = None,
        min_interval: float = SSE_MIN_FRAME_INTERVAL,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        with self._subs_lock:
            if not self._subscribers:
                return
            if not force and now - self._last_frame_ts < min_interval:
                return
            dt = now - self._last_frame_ts
            if dt > 0 and self._last_frame_ts > 0 and not force:
                self._fps = 0.85 * self._fps + 0.15 * (1.0 / dt)
            self._last_frame_ts = now
            fps_val = round(self._fps, 1)

        norm = np.clip((spec_db - DB_MIN) / (DB_MAX - DB_MIN), 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        b64 = base64.b64encode(u8.tobytes()).decode("ascii")

        rec_st = self.session_recorder.get_status()
        rec_active, rec_sec = self._recording_summary(rec_st)
        with self._state_lock:
            c_hz = int(center_override) if center_override is not None else (self.sdr.center_freq_hz if self.sdr else self.tuned_freq_hz)
            t_hz = int(tuned_override) if tuned_override is not None else self.tuned_freq_hz
            sr_hz = int(sr_override) if sr_override is not None else self.demod.sample_rate_hz
            frame = {
                "spec": b64,
                "fft_size": int(spec_db.size),
                "db_min": DB_MIN,
                "db_max": DB_MAX,
                "center_hz": c_hz,
                "tuned_hz": t_hz,
                "vfo_offset_hz": round(self.demod.vfo_offset_hz, 1) if tuned_override is None else 0.0,
                "sample_rate_hz": sr_hz,
                "bandwidth_hz": self.demod.bandwidth_hz,
                "mode": self.demod.mode,
                "signal_db": round(float(self.demod.signal_db), 1),
                "squelch_db": self.demod.squelch_db,
                "squelch_open": bool(self.demod.squelch_open),
                "volume": round(float(self.volume), 2),
                "muted": bool(self.muted),
                "audio_epoch": self.audio_hub.epoch,
                "audio_clients": self.audio_hub.listener_count(),
                "device_connected": self.sdr is not None,
                "reconnecting": self._reconnecting,
                "reconnect_count": self._reconnect_count,
                "device_error": self._device_error,
                "recording": rec_active,
                "rec_sec": rec_sec,
                "rec_status": rec_st,
                "scanning": self._scanning,
                "paused": self._paused,
                "operating_mode": self.operating_mode,
                "ai_denoise": self.ai_denoise_enabled,
                "ai_denoise_profile": self.ai_denoise_profile,
                "sentinel_running": self.sentinel.running,
                "sentinel_phase": self.sentinel.phase,
                "sentinel_text": self.sentinel.status_text,
                "sentinel_rec_sec": round(self.sentinel.recording_sec, 1),
                "sentinel_monitor_audio": self.sentinel.monitor_audio,
                "sentinel_monitor_mode": self.sentinel.monitor_mode,
                "sentinel_demod_mode": self.demod.mode if self.sentinel.running else None,
                "sentinel_demod_bw_hz": self.demod.bandwidth_hz if self.sentinel.running else None,
                "sentinel_detect_bw_hz": self.sentinel.active_detect_bw_hz,
                "sentinel_capture_sr_hz": self.sentinel.active_capture_sr_hz,
                "sentinel_session_count": getattr(self.sentinel, "session_count", 0),
                "sentinel_blocked_count": getattr(self.sentinel, "blocked_count_session", 0),
                "signal_health": None if (self.sentinel.running or self.sdr is None) else self._latest_health,
                "fps": fps_val,
            }

        with self._subs_lock:
            for q in list(self._subscribers):
                _put_drop_oldest(q, frame)

    def _rx_loop(self) -> None:
        if self.sdr is not None:
            try:
                with self._hw_lock:
                    if (
                        self.sdr is not None
                        and not self._scanning
                        and not (self._paused and not self.sentinel.running)
                        and not self.sdr.is_standby
                    ):
                        self.sdr.read_iq(IQ_CHUNK_SAMPLES)
            except Exception as exc:
                self._error = str(exc)
                time.sleep(0.1)

        error_streak = 0
        last_valid_iq_mono = time.monotonic()

        while self._running:
            if self.sdr is None or self._reconnect_requested:
                if not self.auto_reconnect_on_drop:
                    break
                self._handle_reconnect_cycle()
                error_streak = 0
                last_valid_iq_mono = time.monotonic()
                continue
            if self._scanning:
                last_valid_iq_mono = time.monotonic()
                time.sleep(0.025)
                continue
            if self._paused and not self.sentinel.running:
                last_valid_iq_mono = time.monotonic()
                time.sleep(0.05)
                continue

            standby_skip = False
            try:
                with self._hw_lock:
                    if self.sdr is None or not self._running:
                        continue
                    if self._scanning or (self._paused and not self.sentinel.running) or self.sdr.is_standby:
                        standby_skip = True
                    else:
                        iq = self.sdr.read_iq(IQ_CHUNK_SAMPLES)
            except (SDRDeviceError, OSError) as exc:
                self._error = str(exc)
                error_streak += 1
                if self.auto_reconnect_on_drop and error_streak >= 3:
                    self.report_sdr_io_error(exc)
                    continue
                time.sleep(0.1)
                continue
            except Exception as exc:
                self._error = str(exc)
                time.sleep(0.1)
                continue

            if standby_skip:
                last_valid_iq_mono = time.monotonic()
                time.sleep(0.025)
                continue

            if iq.size == 0:
                if (
                    self.auto_reconnect_on_drop
                    and (time.monotonic() - last_valid_iq_mono) >= self._rx_stall_timeout_sec
                ):
                    self.report_sdr_io_error(
                        SDRDeviceError(f"USB IQ 流静默超时 ({self._rx_stall_timeout_sec:.1f}s 无数据)")
                    )
                    continue
                time.sleep(0.05)
                continue

            error_streak = 0
            last_valid_iq_mono = time.monotonic()

            # Feed continuous raw IQ stream subscribers (used by Sentinel recording)
            if self._iq_streams:
                with self._iq_streams_lock:
                    for sq in list(self._iq_streams):
                        try:
                            sq.put_nowait(iq)
                        except queue.Full:
                            pass

            sentinel_active = self.sentinel.running
            sentinel_listen = self._sentinel_audio_allowed()
            has_sse = self._has_sse_subscribers()
            live_audio_needed = (not self._paused) and (not sentinel_active) and (
                self.audio_hub.has_listeners("live") or self.session_recorder.needs_audio
            )
            need_rec_snap = (not sentinel_active) and (not self._paused) and self.session_recorder.needs_audio
            need_spectrum = has_sse or (sentinel_active and self.sentinel.watch_mode != "patrol")
            need_live_demod = live_audio_needed or has_sse
            state_snap: Optional[dict[str, Any]] = None
            health_bb: Optional[tuple[np.ndarray, float, int, str]] = None
            with self._state_lock:
                self._recent_iq.append(iq)
                if need_spectrum:
                    spec_db = self.spectrum.update(iq)
                    self._last_spectrum_db = spec_db
                else:
                    spec_db = self._last_spectrum_db
                if need_rec_snap:
                    state_snap = {
                        "center_hz": self.sdr.center_freq_hz if self.sdr else self.tuned_freq_hz,
                        "tuned_hz": self.tuned_freq_hz,
                        "vfo_offset_hz": self.demod.vfo_offset_hz,
                        "sample_rate_hz": self.demod.sample_rate_hz,
                        "mode": self.demod.mode,
                        "bandwidth_hz": self.demod.bandwidth_hz,
                        "gain_db": self.sdr.gain_db if self.sdr else None,
                        "ai_denoise": self.ai_denoise_enabled,
                    }
                if sentinel_active:
                    if sentinel_listen:
                        audio_f32 = self.demod.process(iq)
                        use_denoise = self.ai_denoise_enabled
                    else:
                        audio_f32 = np.empty(0, dtype=np.float32)
                        use_denoise = False
                elif need_live_demod:
                    audio_f32 = self.demod.process(iq)
                    use_denoise = self.ai_denoise_enabled and self.demod.squelch_open
                    if not self._paused and self.demod.last_baseband_iq is not None:
                        health_bb = (
                            self.demod.last_baseband_iq,
                            float(self.demod.last_baseband_rate_hz),
                            int(self.tuned_freq_hz),
                            str(self.demod.mode),
                        )
                else:
                    audio_f32 = np.empty(0, dtype=np.float32)
                    use_denoise = False
                if audio_f32.size > 0 and abs(self.demod.actual_audio_rate_hz - AUDIO_RATE_HZ) > 1.0:
                    audio_f32 = self._live_resampler.process(
                        audio_f32, self.demod.actual_audio_rate_hz, float(AUDIO_RATE_HZ)
                    )
                denoise_strength = self.ai_denoise_strength
                denoise_profile = self.ai_denoise_profile

            if health_bb is not None:
                with self._health_lock:
                    self._health_tracker.push_baseband(*health_bb)

            if state_snap is not None:
                # Feed raw IQ + state snapshot into always-on pre-record / continuous recorder
                self.session_recorder.push_iq(iq, state_snap)

            if (live_audio_needed or sentinel_listen) and audio_f32.size > 0:
                # Hand audio off asynchronously to dedicated audio/GPU worker (NEVER blocks USB RX!)
                _put_drop_oldest(
                    self._audio_in_q,
                    (audio_f32, use_denoise, denoise_strength, denoise_profile, sentinel_active),
                )

            if has_sse and (not self._paused or sentinel_active):
                self._publish_frame(spec_db)

    # ------------------------------------------------------------------
    # Manual Pause Control (Auto-finalizes active continuous recording -> back to pre-record!)
    # ------------------------------------------------------------------
    def set_paused(self, paused: bool) -> dict[str, Any]:
        self._require_sdr()
        self._require_manual_mode()
        want = bool(paused)
        saved_session = None

        if want:
            with self._state_lock:
                already_paused = self._paused
                self._paused = True
            if already_paused:
                return self.get_state(include_static=False, include_modes=False)
            # Per user design: pausing while continuously recording finalizes & auto-returns to pre-record
            if self.session_recorder.active:
                saved_session = self.session_recorder.stop_continuous()
            self._reset_audio_pipeline(flush_output=True, reset_ai=True)
            self._enter_idle_standby_if_paused()
        else:
            with self._hw_lock:
                with self._state_lock:
                    was_paused = self._paused
                if not was_paused:
                    need_wake = False
                else:
                    need_wake = True
                    # Wake SDR & audio, drain stale buffers, and reset DSP BEFORE clearing _paused
                    # so _rx_loop never races with demod.reset_state() or standby wake.
                    self._wake_from_standby_locked()
                    if self.sdr is not None:
                        self.sdr.flush_buffer()
                    self._reset_audio_pipeline(flush_output=True, reset_ai=True)
                    with self._state_lock:
                        self.demod.reset_state()
                        self.spectrum.reset()
                        self._recent_iq.clear()
                        self._paused = False
            if not need_wake:
                return self.get_state(include_static=False, include_modes=False)

        st = self.get_state(include_static=False, include_modes=False)
        if saved_session is not None:
            st["saved_session"] = saved_session
        return st

    # ------------------------------------------------------------------
    # Tuning & Control Methods
    # ------------------------------------------------------------------
    def set_vfo_display_internal(self, freq_hz: int, vfo_offset_hz: float) -> None:
        with self._state_lock:
            self.tuned_freq_hz = int(freq_hz)
            self.demod.set_vfo_offset(float(vfo_offset_hz))

    def _tune_hw_and_vfo(
        self,
        freq_hz: int,
        *,
        recenter: bool = False,
        tune_mode: Optional[str] = None,
        reset_ai: bool = False,
    ) -> int:
        self._require_sdr()
        assert self.sdr is not None and self.info is not None
        target = max(self.info.freq_min_hz, min(self.info.freq_max_hz, int(freq_hz)))
        vfo_only = False
        with self._state_lock:
            mode = (tune_mode or self.tune_mode).lower()
            sr = self.sdr.sample_rate_hz
            center = self.sdr.center_freq_hz
            edge = int(sr * VFO_EDGE_RATIO)

            if recenter or mode == "center":
                new_center = target
            else:
                offset = target - center
                if abs(offset) <= edge:
                    self.tuned_freq_hz = target
                    self.demod.set_vfo_offset(float(offset))
                    vfo_only = True
                else:
                    new_center = (target - edge) if offset > edge else (target + edge)
                    new_center = max(self.info.freq_min_hz, min(self.info.freq_max_hz, new_center))

        if vfo_only:
            self._reset_audio_pipeline(flush_output=True, reset_ai=reset_ai)
            return target

        with self._hw_lock:
            actual_center = self.sdr.set_center_freq(new_center)
        with self._state_lock:
            self.tuned_freq_hz = target
            new_off = float(target - actual_center)
            max_off = float(int(self.sdr.sample_rate_hz * VFO_MAX_OFFSET_RATIO))
            new_off = max(-max_off, min(max_off, new_off))
            self.demod.set_vfo_offset(new_off)
            self.spectrum.reset()
            self._recent_iq.clear()
        self._reset_audio_pipeline(flush_output=True, reset_ai=reset_ai)
        return target

    def tune_internal(self, freq_hz: int, recenter: bool = False, tune_mode: Optional[str] = None) -> dict[str, Any]:
        self._tune_hw_and_vfo(freq_hz, recenter=recenter, tune_mode=tune_mode, reset_ai=False)
        return self.get_state(include_static=False, include_modes=False)

    def tune(
        self,
        freq_hz: int,
        recenter: bool = False,
        tune_mode: Optional[str] = None,
        mode: Optional[str] = None,
        bandwidth_hz: Optional[int] = None,
    ) -> dict[str, Any]:
        self._require_sdr()
        self._require_manual_mode()
        tuner_patch: dict[str, Any] = {}
        mode_changed = False
        if mode is not None:
            m = str(mode).upper()
            if m not in MODE_SPECS:
                raise ValueError(f"Unsupported mode: {mode}")
            with self._state_lock:
                self.demod.set_mode(m, bandwidth_hz=bandwidth_hz)
                self.step_hz = MODE_SPECS[m].default_step_hz
                tuner_patch.update({
                    "mode": self.demod.mode,
                    "bandwidth_hz": int(self.demod.bandwidth_hz),
                    "step_hz": int(self.step_hz),
                })
            mode_changed = True
        elif bandwidth_hz is not None:
            with self._state_lock:
                self.demod.set_bandwidth(int(bandwidth_hz))
                tuner_patch["bandwidth_hz"] = int(self.demod.bandwidth_hz)

        tuned_target = self._tune_hw_and_vfo(
            freq_hz,
            recenter=recenter,
            tune_mode=tune_mode,
            reset_ai=mode_changed,
        )
        tuner_patch["tuned_freq_hz"] = tuned_target
        self._save_settings("tuner", tuner_patch)
        return self.get_state(include_static=False, include_modes=False)

    def set_center_freq(self, center_hz: int, keep_vfo: bool = True, keep_relative_vfo: bool = False) -> dict[str, Any]:
        self._require_sdr()
        self._require_manual_mode()
        assert self.sdr is not None and self.info is not None
        with self._state_lock:
            prev_rel_offset = float(self.demod.vfo_offset_hz)
        target_center = max(self.info.freq_min_hz, min(self.info.freq_max_hz, int(center_hz)))
        with self._hw_lock:
            actual_center = self.sdr.set_center_freq(target_center)
        with self._state_lock:
            sr = self.sdr.sample_rate_hz
            half_usable = int(sr * VFO_MAX_OFFSET_RATIO)
            if keep_relative_vfo:
                clamped_off = max(-half_usable, min(half_usable, int(round(prev_rel_offset))))
                new_tuned = max(self.info.freq_min_hz, min(self.info.freq_max_hz, actual_center + clamped_off))
                self.tuned_freq_hz = new_tuned
                self.demod.set_vfo_offset(float(new_tuned - actual_center))
            elif keep_vfo and abs(self.tuned_freq_hz - actual_center) <= int(sr * VFO_KEEP_RATIO):
                self.demod.set_vfo_offset(float(self.tuned_freq_hz - actual_center))
            else:
                self.tuned_freq_hz = actual_center
                self.demod.set_vfo_offset(0.0)
            self.spectrum.reset()
            self._recent_iq.clear()
            tuned_snap = int(self.tuned_freq_hz)
        self._reset_audio_pipeline(flush_output=True, reset_ai=False)
        self._save_settings("tuner", {"tuned_freq_hz": tuned_snap})
        return self.get_state(include_static=False, include_modes=False)

    def set_mode(self, mode: str, bandwidth_hz: Optional[int] = None) -> dict[str, Any]:
        self._require_manual_mode()
        m = mode.upper()
        if m not in MODE_SPECS:
            raise ValueError(f"Unsupported mode: {mode}")
        with self._state_lock:
            self.demod.set_mode(m, bandwidth_hz=bandwidth_hz)
            self.step_hz = MODE_SPECS[m].default_step_hz
            tuner_patch = {
                "mode": self.demod.mode,
                "bandwidth_hz": int(self.demod.bandwidth_hz),
                "step_hz": int(self.step_hz),
            }
        self._reset_audio_pipeline(flush_output=True, reset_ai=True)
        self._save_settings("tuner", tuner_patch)
        return self.get_state(include_static=False, include_modes=False)

    def set_bandwidth(self, bandwidth_hz: int) -> dict[str, Any]:
        self._require_manual_mode()
        with self._state_lock:
            self.demod.set_bandwidth(bandwidth_hz)
            bw_snap = int(self.demod.bandwidth_hz)
        self._save_settings("tuner", {"bandwidth_hz": bw_snap})
        return self.get_state(include_static=False, include_modes=False)

    def auto_tune_bandwidth(self) -> dict[str, Any]:
        """Measure current tuned signal's occupied BW & adjacent-channel valleys and apply optimal filter BW."""
        self._require_sdr()
        self._require_manual_mode()
        with self._state_lock:
            iq_chunks = list(self._recent_iq)
            spec_fallback = self._last_spectrum_db.copy() if self._last_spectrum_db is not None else None
            sr = int(self.demod.sample_rate_hz)
            vfo_off = float(self.demod.vfo_offset_hz)
            mode = str(self.demod.mode)
            tuned_hz = int(self.tuned_freq_hz)

        iq_all = np.concatenate(iq_chunks) if iq_chunks else np.empty(0, dtype=np.complex64)
        if iq_all.size >= 16384:
            psd_db = compute_max_hold_psd_db(iq_all, 16384, max_frames=8)
        elif spec_fallback is not None and spec_fallback.size >= 64:
            psd_db = spec_fallback
        else:
            psd_db = np.full(2048, DEFAULT_FLOOR_DB, dtype=np.float32)

        est = estimate_adaptive_bandwidth(psd_db, sr, vfo_off, mode, freq_hz=tuned_hz)
        with self._state_lock:
            self.demod.set_bandwidth(int(est["bandwidth_hz"]))
            bw_snap = int(self.demod.bandwidth_hz)
        est["bandwidth_hz"] = bw_snap
        self._save_settings("tuner", {"bandwidth_hz": bw_snap})
        return {"state": self.get_state(include_static=False, include_modes=False), "adaptive": est}

    def set_audio(
        self,
        volume: Optional[float] = None,
        muted: Optional[bool] = None,
        squelch_db: Any = UNCHANGED,
    ) -> dict[str, Any]:
        if squelch_db != UNCHANGED:
            self._require_manual_mode()
        with self._state_lock:
            if volume is not None:
                self.volume = max(0.0, min(2.0, float(volume)))
            if muted is not None:
                self.muted = bool(muted)
            if squelch_db != UNCHANGED:
                self.demod.squelch_db = None if squelch_db is None else float(squelch_db)
            vol_snap = round(float(self.volume), 3)
            muted_snap = bool(self.muted)
            sql_snap = self.demod.squelch_db
        if muted_snap or vol_snap <= 0.0:
            self.audio_hub.flush()
        if self.sentinel.running:
            audio_patch: dict[str, Any] = {}
            if volume is not None:
                audio_patch["volume"] = vol_snap
            if muted is not None:
                audio_patch["muted"] = muted_snap
            if audio_patch:
                self._save_settings("audio", audio_patch)
        else:
            self._save_settings(
                "audio",
                {
                    "volume": vol_snap,
                    "muted": muted_snap,
                    "squelch_db": sql_snap,
                },
            )
        return self.get_state(include_static=False, include_modes=False)

    def set_ai_denoise(
        self,
        enabled: Optional[bool] = None,
        strength: Optional[float] = None,
        profile: Optional[str] = None,
    ) -> dict[str, Any]:
        target_profile = self.ai_denoise_profile
        if profile is not None:
            p = str(profile)
            if p not in DENOISE_PROFILES:
                raise ValueError(f"Unsupported denoise profile: {p}")
            target_profile = p
        target_enabled = self.ai_denoise_enabled if enabled is None else bool(enabled)

        if target_enabled:
            ok, code, msg = self.ai.check_profile_ready(target_profile)
            if not ok:
                raise AIModelUnavailableError(msg, code=code)

        with self._state_lock:
            self.ai_denoise_enabled = target_enabled
            if strength is not None:
                self.ai_denoise_strength = max(0.2, min(1.0, float(strength)))
            self.ai_denoise_profile = target_profile
            ai_patch = {
                "denoise_enabled": bool(self.ai_denoise_enabled),
                "denoise_strength": round(float(self.ai_denoise_strength), 3),
                "denoise_profile": self.ai_denoise_profile,
            }
        self.ai.reset_live_state()
        self._save_settings("ai", ai_patch)
        if ai_patch["denoise_enabled"] and self.ai.available:
            self.ai.preload_async(active_profile=ai_patch["denoise_profile"])
        return self.get_state(include_static=False, include_modes=False)

    def configure_recording(
        self,
        pre_record_enabled: Optional[bool] = None,
        pre_record_sec: Optional[float] = None,
        iq_mode: Optional[str] = None,
        iq_bandwidth_hz: Optional[int] = None,
    ) -> dict[str, Any]:
        st = self.session_recorder.configure(
            pre_record_enabled=pre_record_enabled,
            pre_record_sec=pre_record_sec,
            iq_mode=iq_mode,
            iq_bandwidth_hz=iq_bandwidth_hz,
        )
        self._save_settings(
            "recording",
            {
                "pre_record_enabled": bool(st["pre_record_enabled"]),
                "pre_record_sec": float(st["pre_record_sec"]),
                "iq_mode": str(st["iq_mode"]),
                "iq_bandwidth_hz": int(st["iq_bandwidth_hz"]),
            },
        )
        return self.get_state(include_static=False, include_modes=False)

    def save_prerecord_session(self) -> dict[str, Any]:
        """Dump the rolling pre-record ring buffer into a dual-file session (allowed in manual or paused mode)."""
        self._require_manual_mode()
        return self.session_recorder.save_prerecord()

    def start_continuous_recording(self, include_prerecord: bool = True) -> dict[str, Any]:
        """Start continuous dual-file (.wav + .sdrraw) recording, auto-resuming if paused."""
        self._require_sdr()
        self._require_manual_mode()
        if self._paused:
            self.set_paused(False)
        self.session_recorder.start_continuous(include_prerecord=include_prerecord)
        return self.get_state(include_static=False, include_modes=False)

    def stop_continuous_recording(self) -> Optional[dict[str, Any]]:
        """Finalize active continuous dual-file recording and resume rolling pre-record."""
        return self.session_recorder.stop_continuous()

    def update_ui_settings(self, values: dict[str, Any]) -> dict[str, Any]:
        clean = {k: v for k, v in values.items() if k in _ALLOWED_UI_SETTINGS}
        if clean:
            self._save_settings("ui", clean)
        return self.settings.get_section("ui")

    def reset_all_settings(self) -> dict[str, Any]:
        """Restore every persistent setting across tuner, audio, AI, hardware, recording, sentinel & UI to factory defaults."""
        self._require_manual_mode()
        defaults = self.settings.reset_defaults() if self._persist_enabled else get_default_settings()
        t_cfg = defaults["tuner"]
        a_cfg = defaults["audio"]
        ai_cfg = defaults["ai"]
        hw_cfg = defaults["hardware"]
        rec_cfg = defaults["recording"]

        # Keep desired offline hardware config in sync for any future reconnect
        self._initial_sr = int(hw_cfg["sample_rate_hz"])
        self._initial_freq = int(t_cfg["tuned_freq_hz"])
        self._initial_gain_db = hw_cfg["gain_db"]
        self._initial_if_bw_hz = hw_cfg["if_bandwidth_hz"]
        self._initial_ppm = float(hw_cfg["ppm"])

        # Apply hardware settings
        if self.sdr is not None:
            self.set_hardware(
                sample_rate_hz=int(hw_cfg["sample_rate_hz"]),
                gain_db=hw_cfg["gain_db"],
                if_bandwidth_hz=hw_cfg["if_bandwidth_hz"],
                ppm=float(hw_cfg["ppm"]),
                step_hz=int(t_cfg["step_hz"]),
                tune_mode=str(t_cfg["tune_mode"]),
                fft_size=int(hw_cfg["fft_size"]),
            )
            self.set_mode(str(t_cfg["mode"]), bandwidth_hz=int(t_cfg["bandwidth_hz"]))
            self.tune(int(t_cfg["tuned_freq_hz"]), recenter=True)
        else:
            with self._state_lock:
                self.spectrum.set_fft_size(int(hw_cfg["fft_size"]))
                self._last_spectrum_db = np.full(self.spectrum.fft_size, DEFAULT_FLOOR_DB, dtype=np.float32)
                self.demod.set_sample_rate(int(hw_cfg["sample_rate_hz"]))
                self.demod.set_mode(str(t_cfg["mode"]), bandwidth_hz=int(t_cfg["bandwidth_hz"]))
                self.tuned_freq_hz = int(t_cfg["tuned_freq_hz"])
                self.step_hz = int(t_cfg["step_hz"])
                self.tune_mode = str(t_cfg["tune_mode"])

        # Apply audio, AI denoise, recording & sentinel defaults
        self.set_audio(
            volume=float(a_cfg["volume"]),
            muted=bool(a_cfg["muted"]),
            squelch_db=a_cfg["squelch_db"],
        )
        self.set_ai_denoise(
            enabled=bool(ai_cfg["denoise_enabled"]),
            strength=float(ai_cfg["denoise_strength"]),
            profile=str(ai_cfg["denoise_profile"]),
        )
        self.configure_recording(
            pre_record_enabled=bool(rec_cfg["pre_record_enabled"]),
            pre_record_sec=float(rec_cfg["pre_record_sec"]),
            iq_mode=str(rec_cfg["iq_mode"]),
            iq_bandwidth_hz=int(rec_cfg.get("iq_bandwidth_hz", 0)),
        )
        self.sentinel.reset_settings()
        return self.get_state(include_static=False, include_modes=True)

    def get_latest_spectrum(self) -> Optional[np.ndarray]:
        with self._state_lock:
            return self._last_spectrum_db.copy() if self._last_spectrum_db is not None else None

    def set_hardware(
        self,
        sample_rate_hz: Optional[int] = None,
        gain_db: Any = UNCHANGED,
        if_bandwidth_hz: Any = UNCHANGED,
        ppm: Optional[float] = None,
        step_hz: Optional[int] = None,
        tune_mode: Optional[str] = None,
        fft_size: Optional[int] = None,
    ) -> dict[str, Any]:
        needs_rf = (
            sample_rate_hz is not None
            or gain_db != UNCHANGED
            or if_bandwidth_hz != UNCHANGED
            or ppm is not None
        )
        if needs_rf:
            self._require_sdr()
        if sample_rate_hz is not None or tune_mode is not None:
            self._require_manual_mode()
        if fft_size is not None:
            with self._state_lock:
                self.spectrum.set_fft_size(int(fft_size))
                self._last_spectrum_db = np.full(self.spectrum.fft_size, DEFAULT_FLOOR_DB, dtype=np.float32)
        if tune_mode is not None:
            tm = str(tune_mode).lower()
            if tm not in ("free", "center"):
                raise ValueError(f"Unsupported tune_mode: {tune_mode}")
            with self._state_lock:
                self.tune_mode = tm
            if tm == "center" and self.sdr is not None:
                self.tune_internal(self.tuned_freq_hz, recenter=True, tune_mode="center")
        if sample_rate_hz is not None:
            assert self.sdr is not None
            req_sr = int(sample_rate_hz)
            with self._hw_lock:
                actual_sr = self.sdr.set_sample_rate(req_sr)
                actual_c = self.sdr.set_center_freq(self.tuned_freq_hz)
            with self._state_lock:
                self._initial_sr = actual_sr
                self.demod.set_sample_rate(actual_sr)
                self._live_resampler.reset()
                self.tuned_freq_hz = actual_c
                self.demod.set_vfo_offset(0.0)
                self.spectrum.reset()
                self._recent_iq.clear()
                self.info = self.sdr.get_info()
            self._reset_audio_pipeline(flush_output=True, reset_ai=False)
        if gain_db != UNCHANGED:
            assert self.sdr is not None
            with self._hw_lock:
                self._initial_gain_db = self.sdr.set_gain(None if gain_db is None else float(gain_db))
        if if_bandwidth_hz != UNCHANGED:
            assert self.sdr is not None
            with self._hw_lock:
                self._initial_if_bw_hz = self.sdr.set_bandwidth(None if if_bandwidth_hz is None else int(if_bandwidth_hz))
        if ppm is not None:
            assert self.sdr is not None
            with self._hw_lock:
                self._initial_ppm = self.sdr.set_ppm(float(ppm))
        if step_hz is not None:
            with self._state_lock:
                self.step_hz = max(10, min(10_000_000, int(step_hz)))

        with self._state_lock:
            hw_patch = {
                "sample_rate_hz": int(self.demod.sample_rate_hz),
                "gain_db": self.sdr.gain_db if self.sdr else self._initial_gain_db,
                "if_bandwidth_hz": self.sdr.bandwidth_hz if self.sdr else self._initial_if_bw_hz,
                "ppm": float(self.sdr.ppm) if self.sdr else self._initial_ppm,
                "fft_size": int(self.spectrum.fft_size),
            }
            tuner_patch = {
                "step_hz": int(self.step_hz),
                "tune_mode": str(self.tune_mode),
            }
        self._save_settings("hardware", hw_patch)
        self._save_settings("tuner", tuner_patch)
        return self.get_state(include_static=False, include_modes=True)

    def _run_band_sweep(
        self,
        start_hz: int,
        end_hz: int,
        *,
        step_hz: int,
        fixed_snr_db: Optional[float],
        manual_floor_db: Optional[float] = None,
        manual_snr_db: Optional[float] = None,
        snr_scale: float = 1.0,
        restore_prev: bool = True,
        publish_frames: bool = False,
        inspect_candidates: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        self._require_sdr()
        assert self.sdr is not None and self.info is not None

        with self._state_lock:
            prev_tuned = self.tuned_freq_hz
            prev_offset = self.demod.vfo_offset_hz
            last_center = self.sdr.center_freq_hz
        self._scanning = True
        try:
            with self._hw_lock:
                woke_for_scan = bool(self.sdr.is_standby)
                if woke_for_scan:
                    self.sdr.exit_standby()
                try:
                    merged, agg_stats, last_center = sweep_rf_band(
                        self.sdr,
                        self.info,
                        start_hz,
                        end_hz,
                        step_hz=step_hz,
                        fixed_snr_db=fixed_snr_db,
                        manual_floor_db=manual_floor_db,
                        manual_snr_db=manual_snr_db,
                        snr_scale=snr_scale,
                        restore_prev=restore_prev,
                        should_abort=(lambda: self.sentinel.is_stopping) if not restore_prev else None,
                        on_window_spectrum=(
                            lambda db, c_hz, sr_hz: self._publish_frame(
                                db,
                                center_override=c_hz,
                                tuned_override=c_hz,
                                sr_override=sr_hz,
                                min_interval=SWEEP_FRAME_INTERVAL,
                            )
                        )
                        if publish_frames
                        else None,
                        inspect_candidates=inspect_candidates,
                    )
                finally:
                    if woke_for_scan and self._paused and not self.sentinel.running:
                        try:
                            self.sdr.enter_standby()
                        except Exception:
                            pass
        finally:
            self._scanning = False
            with self._state_lock:
                if restore_prev:
                    self.tuned_freq_hz = prev_tuned
                    self.demod.set_vfo_offset(prev_offset)
                else:
                    self.tuned_freq_hz = last_center
                    self.demod.set_vfo_offset(0.0)
                self.spectrum.reset()
        return merged, agg_stats

    def scan_band_auto_internal(
        self,
        start_hz: int,
        end_hz: int,
        step_hz: int = 25_000,
        snr_scale: float = 1.0,
        manual_floor_db: Optional[float] = None,
        manual_snr_db: Optional[float] = None,
        restore_prev: bool = True,
        inspect_candidates: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """Auto-CFAR band scan used by Sentinel patrol with live mini-monitor spectrum streaming."""
        return self._run_band_sweep(
            start_hz,
            end_hz,
            step_hz=step_hz,
            fixed_snr_db=None,
            manual_floor_db=manual_floor_db,
            manual_snr_db=manual_snr_db,
            snr_scale=snr_scale,
            restore_prev=restore_prev,
            publish_frames=True,
            inspect_candidates=inspect_candidates,
        )

    def scan_band(
        self,
        start_hz: int,
        end_hz: int,
        step_hz: int = 100_000,
        snr_db: float = 8.0,
    ) -> list[dict[str, Any]]:
        self._require_manual_mode()
        merged, _ = self._run_band_sweep(
            start_hz,
            end_hz,
            step_hz=step_hz,
            fixed_snr_db=float(snr_db),
            restore_prev=True,
            publish_frames=False,
        )
        return merged

    def get_state(self, *, include_static: bool = True, include_modes: bool = True) -> dict[str, Any]:
        # Gather subsystem states outside `_state_lock` to avoid stalling RX DSP or lock inversion
        rec_st = self.session_recorder.get_status()
        rec_active, rec_sec = self._recording_summary(rec_st)
        ai_st = self.ai.get_status()
        sent_st = self.sentinel.get_status()
        bms = self.bookmarks.to_dicts()
        ui_st = self.settings.get_section("ui")

        with self._state_lock:
            info = self.info
            bw_min_hz, bw_max_hz = self.demod.bandwidth_bounds()
            out: dict[str, Any] = {
                "center_hz": self.sdr.center_freq_hz if self.sdr else self.tuned_freq_hz,
                "tuned_hz": self.tuned_freq_hz,
                "vfo_offset_hz": round(self.demod.vfo_offset_hz, 1),
                "sample_rate_hz": self.demod.sample_rate_hz,
                "fft_size": self.spectrum.fft_size,
                "valid_fft_sizes": list(SpectrumAnalyzer.VALID_FFT_SIZES),
                "step_hz": self.step_hz,
                "tune_mode": self.tune_mode,
                "operating_mode": self.operating_mode,
                "paused": self._paused,
                "mode": self.demod.mode,
                "bandwidth_hz": self.demod.bandwidth_hz,
                "bandwidth_min_hz": bw_min_hz,
                "bandwidth_max_hz": bw_max_hz,
                "volume": round(float(self.volume), 2),
                "muted": bool(self.muted),
                "squelch_db": self.demod.squelch_db,
                "squelch_open": self.demod.squelch_open,
                "signal_db": round(float(self.demod.signal_db), 1),
                "ai_denoise": self.ai_denoise_enabled,
                "ai_denoise_strength": self.ai_denoise_strength,
                "ai_denoise_profile": self.ai_denoise_profile,
                "ai": ai_st,
                "sentinel": sent_st,
                "rec_status": rec_st,
                "recording": rec_active,
                "rec_sec": rec_sec,
                "gain_db": self.sdr.gain_db if self.sdr else None,
                "if_bandwidth_hz": self.sdr.bandwidth_hz if self.sdr else None,
                "ppm": self.sdr.ppm if self.sdr else 0.0,
                "audio_backend": "web",
                "audio_rate_hz": AUDIO_RATE_HZ,
                "audio_channels": AUDIO_CHANNELS,
                "audio_clients": self.audio_hub.listener_count(),
                "audio_epoch": self.audio_hub.epoch,
                "device_connected": self.sdr is not None,
                "reconnecting": self._reconnecting,
                "reconnect_count": self._reconnect_count,
                "last_reconnect_at": self._last_reconnect_at,
                "device_error": self._device_error,
                "paths": {
                    "recordings_dir": os.path.abspath(self.recordings_dir),
                    "sentinel_dir": os.path.abspath(self.sentinel.store.base_dir),
                    "sentinel_raw_dir": os.path.abspath(self.sentinel.store.raw_dir),
                    "sentinel_clips_dir": os.path.abspath(self.sentinel.store.clips_dir),
                },
                "device": {
                    "backend": info.backend,
                    "name": info.device_name,
                    "tuner": info.tuner_name,
                    "freq_min_hz": info.freq_min_hz,
                    "freq_max_hz": info.freq_max_hz,
                    "max_sample_rate_hz": info.max_sample_rate_hz,
                    "if_bw_min_hz": info.if_bw_min_hz,
                    "if_bw_max_hz": info.if_bw_max_hz,
                    "supports_manual_gain": info.supports_manual_gain,
                    "supports_bandwidth": info.supports_bandwidth,
                    "available_gains_db": info.available_gains_db,
                }
                if info
                else None,
                "bookmarks": bms,
                "signal_health": None if (self.sentinel.running or self.sdr is None) else self._latest_health,
                "ui_settings": ui_st,
                "error": self._error,
            }
            if include_modes:
                out["modes"] = [
                    {
                        "name": m,
                        "desc": MODE_SPECS[m].description,
                        "default_bw_hz": MODE_SPECS[m].default_bw_hz,
                        "default_step_hz": MODE_SPECS[m].default_step_hz,
                        "min_bw_hz": self.demod.bandwidth_bounds(m)[0],
                        "max_bw_hz": self.demod.bandwidth_bounds(m)[1],
                    }
                    for m in MODES
                ]
            if include_static:
                out["band_presets"] = BAND_PRESETS
                out["bandplan"] = get_bandplan_segments(ui_st.get("custom_bandplan"))
                out["bandplan_categories"] = BANDPLAN_CATEGORIES
            return out
