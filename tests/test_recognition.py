"""Tests for deterministic Silero VAD speech filter and optional model manager."""

from __future__ import annotations

import os
import tempfile
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import signal as sp_signal

import litesdr.recognition_models as rec_models_mod
from litesdr.recognition_models import RecognitionModelManager
from litesdr.recording_store import complex_to_ci16_bytes
from litesdr.sentinel import SentinelAgent
from litesdr.sentinel_store import load_sigmf_iq as load_sigmf_iq_real
from litesdr.sentinel_recognition import (
    SpeechDetector,
    merge_recognition_config,
    recognize_capture,
    write_preview_wav,
)


class _FakeDetector:
    vad_backend = "fake"

    def __init__(self, speech_sec: float | list[float] = 0.9) -> None:
        self._speech_sec = speech_sec
        self.calls = 0

    def speech_sec(self, _audio16: np.ndarray) -> float:
        self.calls += 1
        if isinstance(self._speech_sec, list):
            idx = min(self.calls - 1, len(self._speech_sec) - 1)
            return float(self._speech_sec[idx])
        return float(self._speech_sec)


def _fm_iq(sr: int = 96_000, seconds: float = 1.0, offset_hz: float = 0.0) -> np.ndarray:
    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float64) / float(sr)
    phase = 2.0 * np.pi * offset_hz * t + (3_000.0 / 800.0) * np.sin(2.0 * np.pi * 800.0 * t)
    rng = np.random.default_rng(7)
    noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 1e-4
    return (0.6 * np.exp(1j * phase) + noise).astype(np.complex64)


class _DummyEngine:
    tuned_freq_hz = 100_000_000
    info = None
    sdr = None

    def get_latest_spectrum(self):
        return None


class RecognitionTest(unittest.TestCase):
    def test_merge_recognition_config_defaults_and_validation(self) -> None:
        cfg = merge_recognition_config(None, None)
        self.assertEqual(cfg["min_vad_sec"], 0.8)
        self.assertNotIn("asr_enabled", cfg)
        self.assertNotIn("vad_model", cfg)
        cfg2 = merge_recognition_config(cfg, {"min_vad_sec": 0.5, "suppress_threshold": 3})
        self.assertAlmostEqual(cfg2["min_vad_sec"], 0.5)
        self.assertEqual(cfg2["suppress_threshold"], 3)
        with self.assertRaises(ValueError):
            merge_recognition_config(cfg, {"not_a_key": 1})
        with self.assertRaises(ValueError):
            merge_recognition_config(cfg, {"asr_enabled": True})

    def test_candidate_modes_never_shrink_below_voice_default_bandwidth(self) -> None:
        from litesdr.sentinel_recognition import _candidate_modes

        default_am = next(bw for mode, bw in _candidate_modes(18_461, {"demod_mode": "AM"}) if mode == "AM")
        narrow_am = next(
            bw
            for mode, bw in _candidate_modes(18_461, {"demod_mode": "AM", "auto_bw_hz": 4_500})
            if mode == "AM"
        )
        self.assertEqual(narrow_am, default_am)
        self.assertGreaterEqual(narrow_am, 8_000)

    def test_recognize_capture_speech_no_speech_and_junk_gate(self) -> None:
        sr = 96_000
        cfg = merge_recognition_config(None, None)
        speech = recognize_capture(_fm_iq(sr, offset_hz=1_000.0), sr, cfg, _FakeDetector(0.9))
        self.assertEqual(speech["verdict"], "speech")
        self.assertEqual(speech["category"], "narrowband_speech")
        self.assertAlmostEqual(speech["vad_speech_sec"], 0.9)
        self.assertNotIn("asr_text", speech)
        self.assertIsNotNone(speech["_audio48"])

        no_speech = recognize_capture(_fm_iq(sr), sr, cfg, _FakeDetector(0.0))
        self.assertEqual(no_speech["verdict"], "no_speech")

        noise = (
            np.random.default_rng(1).standard_normal(sr)
            + 1j * np.random.default_rng(2).standard_normal(sr)
        ).astype(np.complex64)
        junk_cfg = merge_recognition_config(None, {"peak_snr_min_db": 50.0})
        junk = recognize_capture(noise, sr, junk_cfg, _FakeDetector(0.9))
        self.assertEqual(junk["verdict"], "junk")
        self.assertEqual(junk["category"], "wideband_or_noise")
        self.assertIsNone(junk["_audio48"])

    def test_recognize_capture_rejects_noisy_narrow_carrier_before_vad(self) -> None:
        sr = 18_461
        n = int(sr * 1.5)
        t = np.arange(n, dtype=np.float64) / sr
        rng = np.random.default_rng(711)
        iq = (
            0.02 * np.exp(1j * 2.0 * np.pi * 1_400.0 * t)
            + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.022
        ).astype(np.complex64)
        det = _FakeDetector(1.0)
        cfg = merge_recognition_config(None, None)
        res = recognize_capture(
            iq,
            sr,
            cfg,
            det,
            telemetry={"demod_mode": "AM", "detect_window_hz": [-5000.0, 5000.0]},
        )
        self.assertEqual(res["verdict"], "junk")
        self.assertEqual(res["category"], "narrow_carrier")
        self.assertEqual(det.calls, 0)

    def test_recognize_capture_zero_hz_am_adjacent_immunity_and_modes(self) -> None:
        sr = 23_076
        n = sr * 2
        rng = np.random.default_rng(123)
        sos = sp_signal.butter(4, [300, 3000], btype="bandpass", fs=sr, output="sos")
        t = np.arange(n, dtype=np.float64) / float(sr)
        voice = sp_signal.sosfilt(sos, rng.standard_normal(n))
        voice = voice / (np.max(np.abs(voice)) + 1e-9)
        noise = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.03

        # 0 Hz low-modulation AM carrier must not be notched out as DC.
        iq_am_low = (0.5 * (1.0 + 0.25 * voice) + noise).astype(np.complex64)
        cfg = merge_recognition_config(None, None)
        res_low = recognize_capture(
            iq_am_low,
            sr,
            cfg,
            _FakeDetector(1.0),
            telemetry={"demod_mode": "AM", "detect_window_hz": [-5000.0, 5000.0]},
        )
        self.assertEqual(res_low["verdict"], "speech")
        self.assertEqual(res_low["modulation"], "AM")
        self.assertEqual(res_low["vfo_offset_hz"], 0.0)
        self.assertGreater(res_low["peak_snr_db"], 15.0)

        # Out-of-window strong adjacent carrier at +7.5 kHz must not hijack target window.
        adj = 0.8 * np.exp(1j * 2.0 * np.pi * 7500.0 * t)
        iq_am_adj = (0.5 * (1.0 + 0.7 * voice) + adj + noise).astype(np.complex64)
        res_adj = recognize_capture(
            iq_am_adj,
            sr,
            cfg,
            _FakeDetector(1.0),
            telemetry={"demod_mode": "AM", "detect_window_hz": [-5000.0, 5000.0]},
        )
        self.assertEqual(res_adj["verdict"], "speech")
        self.assertEqual(res_adj["vfo_offset_hz"], 0.0)
        self.assertLess(abs(res_adj["peak_offset_hz"]), 1000.0)

        # WFM and USB modes respect telemetry demod_mode instead of forcing NFM/AM.
        res_wfm = recognize_capture(
            _fm_iq(240_000, seconds=1.0),
            240_000,
            cfg,
            _FakeDetector(0.9),
            telemetry={"demod_mode": "WFM", "auto_bw_hz": 180_000},
        )
        self.assertEqual(res_wfm["modulation"], "WFM")
        self.assertEqual(res_wfm["vfo_offset_hz"], 0.0)

        res_usb = recognize_capture(
            _fm_iq(24_000, seconds=1.0),
            24_000,
            cfg,
            _FakeDetector(0.9),
            telemetry={"demod_mode": "USB", "auto_bw_hz": 2_700},
        )
        self.assertEqual(res_usb["modulation"], "USB")
        self.assertEqual(res_usb["vfo_offset_hz"], 0.0)

    def test_recognize_capture_does_not_break_before_ratio_gate_passes(self) -> None:
        sr = 48_000
        # 2.0s capture with min_vad_sec=0.8 and min_vad_ratio=0.5 (requires >=1.0s).
        # First mode (NFM) yields 0.85s (ratio 0.425 < 0.5), fallback mode (AM) yields 1.4s (pass).
        cfg = merge_recognition_config(None, {"min_vad_sec": 0.8, "min_vad_ratio": 0.5})
        det = _FakeDetector([0.85, 1.4])
        res = recognize_capture(_fm_iq(sr, seconds=2.0), sr, cfg, det, telemetry={"demod_mode": "NFM"})
        self.assertEqual(det.calls, 2)
        self.assertEqual(res["verdict"], "speech")
        self.assertEqual(res["modulation"], "AM")

    def test_speech_detector_reuses_vad_and_hot_detects_dependency(self) -> None:
        vad_inits = 0
        vad_resets = 0

        class _MockVad:
            def __init__(self, _cfg, buffer_size_in_seconds=60):
                nonlocal vad_inits
                vad_inits += 1
                self.buf_sec = buffer_size_in_seconds
                self._items: list[SimpleNamespace] = []

            def reset(self):
                nonlocal vad_resets
                vad_resets += 1
                self._items.clear()

            def accept_waveform(self, chunk):
                self._items.append(SimpleNamespace(samples=chunk))

            def flush(self):
                pass

            def empty(self):
                return not self._items

            @property
            def front(self):
                return self._items[0]

            def pop(self):
                self._items.pop(0)

        class _MockVadCfg:
            def __init__(self):
                self.silero_vad = SimpleNamespace()

        fake_sherpa = SimpleNamespace(
            VadModelConfig=_MockVadCfg,
            VoiceActivityDetector=_MockVad,
        )

        with tempfile.TemporaryDirectory() as tmp:
            vad_path = os.path.join(tmp, "silero_vad.onnx")
            with open(vad_path, "wb") as f:
                f.write(b"1" * 1024)

            with patch.dict("sys.modules", {"sherpa_onnx": fake_sherpa}):
                det = SpeechDetector(vad_path)

            self.assertEqual(det.vad_backend, "silero")

            # Multiple VAD runs reuse one VoiceActivityDetector session and reset it cleanly.
            s1 = det.speech_sec(np.zeros(1600, dtype=np.float32))
            s2 = det.speech_sec(np.zeros(1600, dtype=np.float32))
            self.assertGreater(s1, 0.0)
            self.assertAlmostEqual(s1, s2)
            self.assertEqual(vad_inits, 1)
            self.assertGreaterEqual(vad_resets, 2)

            # Hot-install detection invalidates importlib caches when sherpa_onnx appears mid-process.
            calls = {"n": 0}

            def _fake_find_spec(_name: str):
                calls["n"] += 1
                return None if calls["n"] == 1 else object()

            with patch.object(rec_models_mod.importlib.util, "find_spec", side_effect=_fake_find_spec), patch.object(
                rec_models_mod.importlib, "invalidate_caches"
            ) as mock_inv:
                self.assertTrue(rec_models_mod.has_sherpa_onnx())
                mock_inv.assert_called_once()

    def test_write_preview_wav_atomic_and_unavailable_detector(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "clips", "event.wav")
            hook_frames: list[int] = []
            n = write_preview_wav(
                path,
                np.zeros(48_000, dtype=np.float32),
                on_before_replace=lambda frames: hook_frames.append(frames),
            )
            self.assertEqual(n, 48_000)
            self.assertEqual(hook_frames, [48_000])
            self.assertFalse(os.path.exists(path + ".tmp"))
            with wave.open(path, "rb") as wf:
                self.assertEqual(wf.getframerate(), 48_000)
                self.assertEqual(wf.getnchannels(), 1)
        det = SpeechDetector("/nonexistent/silero.onnx")
        self.assertEqual(det.vad_backend, "unavailable")
        with self.assertRaises(RuntimeError):
            det.speech_sec(np.zeros(1600, dtype=np.float32))

    def test_recognition_model_manager_discovers_silero_vad_and_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_dir = rec_models_mod.MODELS_DIR
            rec_models_mod.MODELS_DIR = tmp
            try:
                mgr = RecognitionModelManager()
                st = mgr.status()
                self.assertEqual([m["id"] for m in st["models"]], ["silero_vad"])
                self.assertFalse(st["core_ready"])
                self.assertFalse(mgr.is_model_downloaded("silero_vad"))
                with open(os.path.join(tmp, "silero_vad.onnx"), "wb") as f:
                    f.write(b"0" * 500_001)
                self.assertTrue(mgr.is_model_downloaded("silero_vad"))
                with patch.object(rec_models_mod, "has_sherpa_onnx", return_value=True):
                    st = mgr.status()
                    self.assertTrue(st["core_ready"])
                    self.assertEqual(mgr.vad_model_path(), os.path.join(tmp, "silero_vad.onnx"))
                    # Already downloaded single model should be a no-op unless forced.
                    self.assertFalse(mgr.start_download("silero_vad"))
            finally:
                rec_models_mod.MODELS_DIR = old_dir

    def test_speech_filter_mode_and_suppression_without_permanent_ignore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = SentinelAgent(_DummyEngine(), None, tmp, settings=None)  # type: ignore[arg-type]
            # Without sherpa-onnx + Silero VAD model, speech mode is rejected explicitly.
            with patch.object(RecognitionModelManager, "core_ready", return_value=False):
                with self.assertRaises(ValueError):
                    agent.configure(noise_filter_mode="speech")
            with patch.object(RecognitionModelManager, "core_ready", return_value=True):
                agent.configure(
                    noise_filter_mode="speech",
                    recognition={"suppress_threshold": 2, "suppress_sec": 60.0},
                )
            self.assertTrue(agent._uses_baseline)
            status = agent.get_status()
            self.assertEqual(status["noise_filter_mode"], "speech")
            self.assertEqual(status["noise_filter_label"], "组合语音识别")
            self.assertEqual(status["recognition"]["suppress_threshold"], 2)

            # Stage-1 physics filter is active for speech mode too (balanced-like) and never pollutes ignores.
            wb_bad = {"is_obvious_interference": True, "confidence": 91}
            self.assertTrue(agent._stage1_should_skip(wb_bad, 108_000_000, 20_000))
            self.assertEqual(agent.store.list_ignores(), [])

            agent._handle_recognition_drop(150_013_000, 12_500)
            self.assertFalse(agent._tracker.in_cooldown(150_013_000, tol_hz=12_500))
            agent._handle_recognition_drop(150_013_000, 12_500)
            self.assertTrue(agent._tracker.in_cooldown(150_013_000, tol_hz=12_500))
            self.assertEqual(agent.store.list_ignores(), [])
            # Resetting baseline clears temporary reject counters as well.
            agent.reset_baseline()
            self.assertEqual(agent._recognition_rejects, {})
            with self.assertRaises(ValueError):
                agent.configure(recognition={"bad": 1})

    def test_sentinel_archive_capture_speech_drop_error_and_user_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = SentinelAgent(_DummyEngine(), None, tmp, settings=None)  # type: ignore[arg-type]
            with patch.object(RecognitionModelManager, "core_ready", return_value=True):
                agent.configure(
                    noise_filter_mode="speech",
                    recognition={"suppress_threshold": 1, "suppress_sec": 120.0},
                )

            def _make_capture(freq_hz: int, end_reason: str = "signal_ended"):
                iq_fn, meta_fn, iq_path, meta_path = agent._alloc_capture_paths(freq_hz)
                iq = _fm_iq(48_000, seconds=1.0)
                with open(iq_path, "wb") as f:
                    f.write(complex_to_ci16_bytes(iq))
                cap = {
                    "end_reason": end_reason,
                    "peak_db_max": -25.0,
                    "snr_db_max": 28.0,
                    "floor_samples": [-55.0],
                    "power_timeline": [],
                    "telemetry_buf": [iq[:16_384]],
                    "pwr_max": None,
                }
                return dict(
                    freq_hz=freq_hz,
                    src_sr=2_400_000,
                    vfo_off=0.0,
                    actual_cap_sr=48_000,
                    duration_sec=1.0,
                    ts_start_str="2026-12-31 00:00:00",
                    ts_iso="2026-12-31T00:00:00Z",
                    iq_filename=iq_fn,
                    meta_filename=meta_fn,
                    iq_path=iq_path,
                    meta_path=meta_path,
                    trigger_tag="突发信号",
                    band_key="2m",
                    detect_window_hz=(-6250.0, 6250.0),
                    detect_bw_hz=12_500,
                    tol_hz=12_500,
                    demod_mode_used="NFM",
                    cap=cap,
                )

            # 1. Speech accepted -> IQ archived + preview WAV & metadata written + kept_session incremented.
            # Also verify _run_recognition caps IQ reads at max_samples (120s) to bound RAM.
            kw1 = _make_capture(145_000_000)
            with patch.object(
                agent, "_get_recognition_detector", return_value=(_FakeDetector(0.95), dict(agent.recognition_cfg))
            ), patch("litesdr.sentinel.load_sigmf_iq", wraps=load_sigmf_iq_real) as mock_load:
                agent._archive_capture(**kw1)
                self.assertEqual(mock_load.call_args.kwargs.get("max_samples"), 48_000 * 120)
            evs = agent.store.list_events()
            self.assertEqual(len(evs), 1)
            self.assertIsNotNone(evs[0]["preview"])
            self.assertEqual(evs[0]["preview"]["mode"], "NFM")
            self.assertEqual(evs[0]["telemetry"]["recognition"]["verdict"], "speech")
            self.assertEqual(agent.get_status()["recognition"]["kept_session"], 1)

            # 2. Non-speech -> IQ removed, dropped_session incremented, cooldown applied.
            kw2 = _make_capture(145_100_000)
            with patch.object(
                agent, "_get_recognition_detector", return_value=(_FakeDetector(0.0), dict(agent.recognition_cfg))
            ):
                agent._archive_capture(**kw2)
            self.assertFalse(os.path.exists(kw2["iq_path"]))
            self.assertEqual(len(agent.store.list_events()), 1)
            self.assertEqual(agent.get_status()["recognition"]["dropped_session"], 1)
            self.assertTrue(agent._tracker.in_cooldown(145_100_000, tol_hz=12_500))

            # 3. Runtime recognition error -> preserves IQ, does NOT drop or penalize frequency.
            kw3 = _make_capture(145_200_000)
            with patch.object(agent, "_get_recognition_detector", side_effect=RuntimeError("model missing")):
                agent._archive_capture(**kw3)
            self.assertTrue(os.path.exists(kw3["iq_path"]))
            self.assertFalse(agent._tracker.in_cooldown(145_200_000, tol_hz=12_500))
            evs = agent.store.list_events()
            self.assertEqual(len(evs), 2)
            err_ev = next(e for e in evs if e["freq_hz"] == 145_200_000)
            self.assertEqual(err_ev["telemetry"]["recognition"]["verdict"], "error")

            # 4. user_stopped skips slow offline recognition and retains the IQ cleanly.
            kw4 = _make_capture(145_300_000, end_reason="user_stopped")
            with patch.object(agent, "_run_recognition") as mock_rec:
                agent._archive_capture(**kw4)
                mock_rec.assert_not_called()
            self.assertTrue(os.path.exists(kw4["iq_path"]))
            self.assertEqual(len(agent.store.list_events()), 3)

    def test_speech_keep_resets_recognition_drop_streak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = SentinelAgent(_DummyEngine(), None, tmp, settings=None)  # type: ignore[arg-type]
            with patch.object(RecognitionModelManager, "core_ready", return_value=True):
                agent.configure(
                    noise_filter_mode="speech",
                    recognition={"suppress_threshold": 2, "suppress_sec": 60.0},
                )

            freq = 124_451_000
            agent._handle_recognition_drop(freq, 25_000)
            self.assertEqual(len(agent._recognition_rejects), 1)

            iq_fn, meta_fn, iq_path, meta_path = agent._alloc_capture_paths(freq)
            iq = _fm_iq(48_000, seconds=1.0)
            with open(iq_path, "wb") as f:
                f.write(complex_to_ci16_bytes(iq))
            cap = {
                "end_reason": "signal_ended",
                "peak_db_max": -25.0,
                "snr_db_max": 28.0,
                "floor_samples": [-55.0],
                "power_timeline": [],
                "telemetry_buf": [iq[:16_384]],
                "pwr_max": None,
            }
            speech_result = {
                "verdict": "speech",
                "category": "narrowband_speech",
                "reason": "test speech",
                "modulation": "AM",
                "bandwidth_hz": 10_000,
            }
            with patch.object(agent, "_run_recognition", return_value=(speech_result, None)):
                agent._archive_capture(
                    freq_hz=freq,
                    src_sr=2_400_000,
                    vfo_off=0.0,
                    actual_cap_sr=48_000,
                    duration_sec=1.0,
                    ts_start_str="2026-12-31 00:00:00",
                    ts_iso="2026-12-31T00:00:00Z",
                    iq_filename=iq_fn,
                    meta_filename=meta_fn,
                    iq_path=iq_path,
                    meta_path=meta_path,
                    trigger_tag="突发信号",
                    band_key="airband",
                    detect_window_hz=(-5000.0, 5000.0),
                    detect_bw_hz=10_000,
                    tol_hz=25_000,
                    demod_mode_used="AM",
                    cap=cap,
                )
            self.assertEqual(agent._recognition_rejects, {})

            # Two consecutive non-speech drops are still required to suppress the channel.
            agent._handle_recognition_drop(freq, 25_000)
            self.assertFalse(agent._tracker.in_cooldown(freq, tol_hz=25_000))
            agent._handle_recognition_drop(freq, 25_000)
            self.assertTrue(agent._tracker.in_cooldown(freq, tol_hz=25_000))


if __name__ == "__main__":
    unittest.main()
