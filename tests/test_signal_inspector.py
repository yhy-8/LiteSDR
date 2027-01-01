"""Comprehensive unit tests for mode-independent physical signal classification & health inspection."""

from __future__ import annotations

import unittest

import numpy as np

from litesdr.dsp import MODES, Demodulator, compute_avg_psd_power
from litesdr.signal_inspector import (
    LiveSignalHealthTracker,
    ProfileMatch,
    SIGNAL_PROFILES,
    SignalProfile,
    inspect_signal_physics,
    inspect_wideband_candidate,
    register_signal_profile,
    unregister_signal_profile,
)


def _add_awgn(sig: np.ndarray, sigma: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (sig + sigma * (rng.standard_normal(sig.size) + 1j * rng.standard_normal(sig.size))).astype(np.complex64)


def _psd_db(iq: np.ndarray, fft_n: int = 4096) -> np.ndarray:
    pwr = compute_avg_psd_power(iq, fft_n, max_frames=16)
    return (10.0 * np.log10(pwr + 1e-12)).astype(np.float32)


def _synth_wfm_broadcast(sr: int = 240_000, dur: float = 0.8) -> np.ndarray:
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(101)
    # Realistic FM broadcast modulation (~60 kHz deviation, ~140 kHz Carson BW)
    raw = rng.standard_normal(n)
    k = np.hanning(max(5, sr // 12_000))
    k /= np.sum(k)
    audio = np.convolve(raw, k, mode="same")
    audio /= np.std(audio) + 1e-9
    audio = np.clip(audio * 0.45, -1.0, 1.0)
    base = 0.90 * audio + 0.08 * np.sin(2.0 * np.pi * 19_000.0 * t)
    phase = 2.0 * np.pi * 72_000.0 * np.cumsum(base) / sr
    return _add_awgn(0.45 * np.exp(1j * phase), 0.015, seed=102)


def _synth_am_voice(sr: int = 48_000, dur: float = 1.2) -> np.ndarray:
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(201)
    # Speech-like syllabic modulation (3 Hz syllable envelope over multi-formant audio)
    syl = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.2 * t + 0.4 * np.sin(2.0 * np.pi * 0.9 * t))
    voice = syl * (
        0.5 * np.sin(2.0 * np.pi * 420.0 * t)
        + 0.35 * np.sin(2.0 * np.pi * 1_130.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 2_180.0 * t)
        + 0.15 * np.convolve(rng.standard_normal(n), np.ones(16) / 16.0, mode="same")
    )
    voice /= np.max(np.abs(voice)) + 1e-9
    sig = 0.4 * (1.0 + 0.65 * voice)
    return _add_awgn(sig.astype(np.complex64), 0.006, seed=202)


def _synth_nfm_voice(sr: int = 48_000, dur: float = 1.2) -> np.ndarray:
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(301)
    # Realistic bandlimited speech (300-2800 Hz continuous spectrum, syllabic envelope)
    raw = rng.standard_normal(n)
    k = np.hanning(max(5, sr // 2_400))
    k /= np.sum(k)
    speech = np.convolve(raw, k, mode="same")
    speech /= np.std(speech) + 1e-9
    syl = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.4 * t)
    voice = np.clip(syl * speech * 0.45, -1.0, 1.0)
    phase = 2.0 * np.pi * 3_200.0 * np.cumsum(voice) / sr
    return _add_awgn(0.42 * np.exp(1j * phase), 0.015, seed=302)


def _synth_2fsk_digital(sr: int = 48_000, dur: float = 1.0) -> np.ndarray:
    n = int(sr * dur)
    rng = np.random.default_rng(401)
    sym_len = max(1, sr // 1_200)
    bits = rng.choice([-1.0, 1.0], size=n // sym_len + 2)
    raw_seq = np.repeat(bits, sym_len)[:n]
    # Gaussian/Hann pulse-shaped GFSK (realistic RF transmitter with clean sidelobes)
    k = np.hanning(max(5, sym_len // 2))
    k /= np.sum(k)
    freq_seq = np.convolve(raw_seq, k, mode="same") * 2_400.0
    phase = 2.0 * np.pi * np.cumsum(freq_seq) / sr
    return _add_awgn(0.42 * np.exp(1j * phase), 0.015, seed=402)


def _synth_cw_morse(sr: int = 48_000, dur: float = 1.5) -> np.ndarray:
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    # Irregular Morse-like keying (dit/dah pattern, non-periodic!)
    pattern = [1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1]
    unit = int(0.065 * sr)
    env = np.zeros(n, dtype=np.float64)
    pos = 0
    idx = 0
    while pos < n:
        val = float(pattern[idx % len(pattern)])
        end = min(n, pos + unit)
        env[pos:end] = val
        pos = end
        idx += 1
    # Smooth key edges (5 ms raised-cosine-ish window)
    k = np.hanning(max(5, int(0.006 * sr)))
    k /= np.sum(k)
    env = np.convolve(env, k, mode="same")
    return _add_awgn(0.45 * env * np.exp(1j * 2.0 * np.pi * 600.0 * t), 0.005, seed=502)


def _synth_usb_1khz_sof_emi(sr: int = 240_000, dur: float = 1.0) -> np.ndarray:
    """Synthetic 1 kHz USB SOF periodic impulse train + fine 1 kHz comb sidebands."""
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    period = sr // 1_000
    env = np.zeros(n, dtype=np.float64)
    pulse_w = max(3, period // 14)
    for start in range(0, n, period):
        end = min(n, start + pulse_w)
        env[start:end] = 1.0
    # Slight RF phase jitter + carrier
    sig = 0.55 * env * np.exp(1j * 2.0 * np.pi * 120.0 * t)
    return _add_awgn(sig, 0.004, seed=602)


class SignalInspectorTest(unittest.TestCase):
    def test_pure_noise_floor(self) -> None:
        iq = _add_awgn(np.zeros(48_000, dtype=np.complex64), 0.01, seed=1)
        res = inspect_signal_physics(iq, 48_000, 438_500_000, mode="NFM")
        self.assertEqual(res["verdict"], "noise_floor")

    def test_wfm_broadcast_valid_and_mode_independent(self) -> None:
        iq = _synth_wfm_broadcast(240_000, 0.8)
        wb_spec = _psd_db(_synth_wfm_broadcast(2_400_000, 0.15), 4096)
        for user_mode in ("WFM", "NFM", "AM", "CW"):
            with self.subTest(user_mode=user_mode):
                res = inspect_signal_physics(
                    iq,
                    240_000,
                    100_000_000,
                    mode=user_mode,
                    wideband_spec_db=wb_spec,
                    wideband_center_hz=100_000_000,
                    wideband_sr_hz=2_400_000,
                )
                self.assertEqual(res["verdict"], "valid")
                self.assertEqual(res["suggested_mode"], "WFM")
                self.assertIn("WFM", res["sub_label"])

    def test_am_voice_valid(self) -> None:
        iq = _synth_am_voice(48_000, 1.2)
        res = inspect_signal_physics(iq, 48_000, 121_500_000, mode="NFM")
        self.assertEqual(res["verdict"], "valid")
        self.assertEqual(res["suggested_mode"], "AM")

    def test_nfm_voice_valid(self) -> None:
        iq = _synth_nfm_voice(48_000, 1.2)
        res = inspect_signal_physics(iq, 48_000, 438_500_000, mode="AM")
        self.assertEqual(res["verdict"], "valid")
        self.assertEqual(res["suggested_mode"], "NFM")

    def test_2fsk_digital_valid(self) -> None:
        iq = _synth_2fsk_digital(48_000, 1.0)
        res = inspect_signal_physics(iq, 48_000, 433_920_000, mode="NFM")
        self.assertEqual(res["verdict"], "valid")
        self.assertIn("FSK", res["sub_label"])

    def test_cw_morse_valid(self) -> None:
        iq = _synth_cw_morse(48_000, 1.5)
        res = inspect_signal_physics(iq, 48_000, 7_020_000, mode="NFM")
        self.assertEqual(res["verdict"], "valid")
        self.assertEqual(res["suggested_mode"], "CW")

    def test_dead_unmodulated_carrier(self) -> None:
        sr = 48_000
        t = np.arange(sr, dtype=np.float64) / sr
        iq = _add_awgn(0.45 * np.exp(1j * 2.0 * np.pi * 500.0 * t), 0.005, seed=701)
        res = inspect_signal_physics(iq, sr, 438_500_000, mode="NFM")
        self.assertEqual(res["verdict"], "carrier")

    def test_noisy_dead_carrier_not_misclassified_as_am_voice(self) -> None:
        """A dead carrier in a high-noise-floor 240 kHz band (e.g. local oscillator spur at 104.45 MHz)
        must never trigger false AM voice detection from wideband noise beating against the carrier.
        """
        sr = 240_000
        n = int(sr * 0.8)
        t = np.arange(n, dtype=np.float64) / sr
        # Carrier at +2146 Hz with strong wideband noise (reproducing real FM-band noise floor)
        iq = _add_awgn(0.08 * np.exp(1j * 2.0 * np.pi * 2_146.0 * t), 0.08, seed=709)
        for user_mode in MODES:
            with self.subTest(user_mode=user_mode):
                res = inspect_signal_physics(iq, sr, 104_450_000, mode=user_mode, is_live=True)
                self.assertEqual(res["verdict"], "carrier")

    def test_low_rate_noisy_dead_carrier_not_am_voice_or_cw(self) -> None:
        """Airband captures run at ~18.5 kS/s where filter rolloff/short Welch windows used
        to make pure carriers look like noisy AM voice or CW. Must classify as dead carrier."""
        sr = 18_461
        n = int(sr * 3.0)
        t = np.arange(n, dtype=np.float64) / sr
        for seed in (701, 702, 703):
            rng = np.random.default_rng(seed)
            iq = (
                0.02 * np.exp(1j * 2.0 * np.pi * 1_400.0 * t)
                + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.022
            ).astype(np.complex64)
            res = inspect_signal_physics(iq, sr, 125_000_000, mode="AM", sample_duration_sec=3.0)
            self.assertEqual(res["verdict"], "carrier", msg=f"seed={seed} {res['sub_label']}")

    def test_usb_1khz_periodic_emi_rejected_across_all_modes(self) -> None:
        iq = _synth_usb_1khz_sof_emi(240_000, 1.0)
        for user_mode in MODES:
            with self.subTest(user_mode=user_mode):
                res = inspect_signal_physics(iq, 240_000, 108_000_000, mode=user_mode)
                self.assertEqual(res["verdict"], "interference")
                self.assertTrue(res["metrics"]["periodic_emi"] or res["metrics"]["fine_comb_order"] >= 4)

    def test_low_pitch_voiced_am_voice_not_misclassified_as_clock_emi(self) -> None:
        """Voiced AM speech with a low ~73 Hz glottal pitch puts periodic harmonics in its
        envelope; it must not be vetoed as mechanical clock/USB pulse EMI before VAD."""
        sr = 18_461
        dur = 1.1
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / sr
        ph = 73.0 * t
        ph = ph - np.floor(ph)
        pulse = np.where(ph < 0.22, np.sin(np.pi * ph / 0.22) ** 2, 0.0)
        pulse = (pulse - pulse.mean()) / (pulse.std() + 1e-9)
        syl = 0.8 + 0.2 * np.sin(2.0 * np.pi * 2.1 * t)
        env = 1.0 + 0.32 * syl * pulse
        sig = 0.35 * env * np.exp(1j * 2.0 * np.pi * 120.0 * t)
        iq = _add_awgn(sig.astype(np.complex64), 0.003, seed=778).astype(np.complex64)
        res = inspect_signal_physics(iq, sr, 133_350_000, mode="AM", sample_duration_sec=dur)
        self.assertFalse(res["metrics"]["periodic_emi"])
        self.assertEqual(res["verdict"], "valid")
        self.assertIn("AM 语音", res["sub_label"])

    def test_wideband_smps_comb_stage1_obvious_interference(self) -> None:
        sr = 2_400_000
        n = 4096
        bin_hz = sr / float(n)
        rng = np.random.default_rng(801)
        spec_db = (-92.0 + 1.2 * rng.standard_normal(n)).astype(np.float32)
        center_hz = 145_000_000
        # Inject strong equal-spaced 50 kHz SMPS comb + noisy shoulder spurs around 145.000 MHz
        for k in range(-5, 6):
            off_hz = k * 50_000.0
            b = int(round(n / 2.0 + off_hz / bin_hz))
            if 2 <= b < n - 2:
                spec_db[b - 1 : b + 2] = [-62.0, -52.0, -62.0]
        # Add messy shoulder spurs around target
        for spur_off in (-16_000.0, -11_000.0, 11_000.0, 16_000.0):
            sb = int(round(n / 2.0 + spur_off / bin_hz))
            spec_db[sb] = -60.0

        wb_res = inspect_wideband_candidate(spec_db, center_hz, sr, center_hz, mode="NFM")
        self.assertEqual(wb_res["verdict"], "interference")
        self.assertGreaterEqual(wb_res["metrics"]["comb_order"], 4)
        self.assertTrue(wb_res["is_obvious_interference"])

    def test_erratic_drifting_signal_flagged_as_interference(self) -> None:
        sr = 48_000
        n = int(sr * 1.2)
        t = np.arange(n, dtype=np.float64) / sr
        # Realistic chaotic switching-inverter EMI: wide non-linear frequency wander + ragged harmonics
        drift_hz = 6_500.0 * np.sin(2.0 * np.pi * 3.7 * t) + 4_200.0 * np.cos(2.0 * np.pi * 6.3 * t)
        phase = 2.0 * np.pi * np.cumsum(drift_hz) / sr
        ripple = 0.5 + 0.5 * np.sign(np.sin(2.0 * np.pi * 240.0 * t))
        iq = _add_awgn(0.4 * (0.4 + 0.6 * ripple) * np.exp(1j * phase), 0.008, seed=902)
        hist = [0.0, 2400.0, -1900.0, 3100.0, -2300.0, 2800.0, -2100.0, 2500.0]
        res = inspect_signal_physics(iq, sr, 438_500_000, mode="NFM", peak_freq_history=hist)
        self.assertEqual(res["verdict"], "interference")
        self.assertGreater(res["metrics"]["freq_jitter_hz"], 500.0)

    def test_end_to_end_demodulator_cross_mode_invariance(self) -> None:
        sr = 2_400_000
        n = 240_000  # 0.1s x 6 chunks = 0.6s
        full = _synth_wfm_broadcast(sr=sr, dur=0.6)
        spec_db = _psd_db(full[: 4096 * 8], 4096)

        for mode in ("WFM", "NFM", "AM", "CW"):
            with self.subTest(demod_mode=mode):
                demod = Demodulator(sample_rate_hz=sr, audio_rate_hz=48_000, mode=mode)
                tracker = LiveSignalHealthTracker(window_sec=0.72)
                for start in range(0, full.size, 65_536):
                    chunk = full[start : start + 65_536]
                    if chunk.size < 4096:
                        break
                    demod.process(chunk)
                    tracker.push_baseband(demod.last_baseband_iq, demod.last_baseband_rate_hz, 100_000_000, mode)
                res = tracker.evaluate(
                    wideband_spec_db=spec_db,
                    center_hz=100_000_000,
                    sample_rate_hz=sr,
                    tuned_hz=100_000_000,
                    mode=mode,
                )
                self.assertEqual(res["verdict"], "valid")
                self.assertEqual(res["suggested_mode"], "WFM")

    def test_wfm_with_usb_supply_ripple_not_false_periodic_emi(self) -> None:
        """A clean constant-envelope WFM station with 3% 1 kHz USB supply ripple must NEVER
        be falsely flagged as periodic clock EMI due to envelope unit-normalization.
        """
        sr = 240_000
        iq = _synth_wfm_broadcast(sr=sr, dur=0.8)
        t = np.arange(iq.size, dtype=np.float64) / sr
        ripple = 1.0 + 0.03 * np.sign(np.sin(2.0 * np.pi * 1_000.0 * t))
        iq_rippled = (iq * ripple).astype(np.complex64)
        wb_spec = _psd_db(_synth_wfm_broadcast(2_400_000, 0.15), 4096)
        res = inspect_signal_physics(
            iq_rippled,
            sr,
            100_000_000,
            mode="WFM",
            wideband_spec_db=wb_spec,
            wideband_center_hz=100_000_000,
            wideband_sr_hz=2_400_000,
        )
        self.assertEqual(res["verdict"], "valid")
        self.assertFalse(res["metrics"]["periodic_emi"])
        self.assertIn("WFM", res["sub_label"])

    def test_noisy_nfm_voice_with_residual_envelope_am_still_nfm(self) -> None:
        """Real NFM voice has residual envelope ripple from AGC/noise/multipath; it must
        not be misclassified as AM voice just because am_mod_index exceeds a tight cap."""
        iq = _synth_nfm_voice(48_000, 1.2)
        rng = np.random.default_rng(515)
        noisy = (iq + 0.15 * (rng.standard_normal(iq.size) + 1j * rng.standard_normal(iq.size))).astype(np.complex64)
        res = inspect_signal_physics(noisy, 48_000, 438_500_000, mode="NFM")
        self.assertEqual(res["verdict"], "valid")
        self.assertEqual(res["suggested_mode"], "NFM")
        self.assertIn("NFM 语音", res["sub_label"])
        self.assertGreater(res["metrics"]["inst_freq_std_hz"], 130.0)

    def test_noisy_am_voice_not_misclassified_as_nfm(self) -> None:
        iq = _synth_am_voice(48_000, 1.2)
        rng = np.random.default_rng(516)
        noisy = (iq + 0.04 * (rng.standard_normal(iq.size) + 1j * rng.standard_normal(iq.size))).astype(np.complex64)
        res = inspect_signal_physics(noisy, 48_000, 121_500_000, mode="NFM")
        self.assertEqual(res["verdict"], "valid")
        self.assertEqual(res["suggested_mode"], "AM")
        self.assertIn("AM 语音", res["sub_label"])

    def test_live_tracker_warmup_and_wfm_silence_pause_immunity(self) -> None:
        """Option A warmup emits 'analyzing', then locks onto WFM and resists brief speech pauses."""
        sr = 240_000
        wb_sr = 2_400_000
        tracker = LiveSignalHealthTracker(window_sec=1.6, spec_window_frames=8, warmup_sec=0.55)
        wb_active = _psd_db(_synth_wfm_broadcast(wb_sr, 0.15), 4096)

        # 1. During warmup (<0.55s): must show calm 'analyzing'
        wfm_chunk = _synth_wfm_broadcast(sr=sr, dur=0.25)
        tracker.push_baseband(wfm_chunk, sr, 100_000_000, "WFM")
        r0 = tracker.evaluate(
            wideband_spec_db=wb_active, center_hz=100_000_000, sample_rate_hz=wb_sr, tuned_hz=100_000_000, mode="WFM"
        )
        self.assertEqual(r0["verdict"], "analyzing")

        # 2. Push more WFM chunks past warmup -> locks onto valid WFM broadcast
        for _ in range(3):
            tracker.push_baseband(_synth_wfm_broadcast(sr=sr, dur=0.32), sr, 100_000_000, "WFM")
            r_lock = tracker.evaluate(
                wideband_spec_db=wb_active, center_hz=100_000_000, sample_rate_hz=wb_sr, tuned_hz=100_000_000, mode="WFM"
            )
        self.assertEqual(r_lock["verdict"], "valid")
        self.assertIn("WFM", r_lock["sub_label"])

        # 3. Simulate a 0.64s announcer pause (unmodulated carrier + 19 kHz pilot, narrow instantaneous spectrum)
        t_pause = np.arange(int(sr * 0.32), dtype=np.float64) / sr
        pause_iq = _add_awgn(0.45 * np.exp(1j * 0.1 * np.sin(2.0 * np.pi * 19_000.0 * t_pause)), 0.015, seed=911)
        wb_pause = _psd_db(
            _add_awgn(0.45 * np.ones(int(wb_sr * 0.05), dtype=np.complex64), 0.015, seed=912), 4096
        )
        for _ in range(2):
            tracker.push_baseband(pause_iq, sr, 100_000_000, "WFM")
            r_pause = tracker.evaluate(
                wideband_spec_db=wb_pause, center_hz=100_000_000, sample_rate_hz=wb_sr, tuned_hz=100_000_000, mode="WFM"
            )
            self.assertEqual(r_pause["verdict"], "valid")
            self.assertIn("WFM", r_pause["sub_label"])

    def test_pluggable_signal_profile_registry(self) -> None:
        """Custom decoder profiles can be registered cleanly without touching core inspector logic."""
        base_count = len(SIGNAL_PROFILES)
        custom = SignalProfile(
            profile_id="test_custom_beacon",
            priority=5,
            track_narrow_drift=False,
            matcher=lambda f: ProfileMatch("custom_beacon", "测试信标", "NFM", 1.8, track_narrow_drift=False)
            if f.snr_db >= 15.0
            else None,
        )
        try:
            register_signal_profile(custom)
            self.assertEqual(len(SIGNAL_PROFILES), base_count + 1)
            iq = _synth_nfm_voice(48_000, 0.8)
            res = inspect_signal_physics(iq, 48_000, 438_500_000, mode="NFM")
            self.assertEqual(res["verdict"], "valid")
            self.assertEqual(res["sub_label"], "测试信标")
        finally:
            unregister_signal_profile("test_custom_beacon")
            self.assertEqual(len(SIGNAL_PROFILES), base_count)


if __name__ == "__main__":
    unittest.main()
