"""Unit tests for DSP demodulation, Stage-1 baseband export, CFAR scanner, and frequency parser."""

from __future__ import annotations

import unittest

import numpy as np

from litesdr.band_scanner import (
    analyze_spectrum_thresholds,
    estimate_adaptive_bandwidth,
    extract_spectrum_peaks,
    measure_peak_local_metrics,
    sweep_rf_band,
)
from litesdr.bandplan import lookup_bandplan
from litesdr.bookmarks import format_frequency, parse_frequency
from litesdr.dsp import MODES, Demodulator, SpectrumAnalyzer, compute_avg_psd_power
from litesdr.sdr_device import DeviceInfo
from litesdr.signal_inspector import _check_bandplan_prior


class DspAndScannerTest(unittest.TestCase):
    def test_frequency_parse_and_format(self) -> None:
        self.assertEqual(parse_frequency("98.5"), 98_500_000)
        self.assertEqual(parse_frequency("98.5M"), 98_500_000)
        self.assertEqual(parse_frequency("433.92mhz"), 433_920_000)
        self.assertEqual(parse_frequency("145000k"), 145_000_000)
        self.assertEqual(parse_frequency("1.09G"), 1_090_000_000)
        self.assertEqual(parse_frequency("100000000"), 100_000_000)
        self.assertEqual(parse_frequency("7050kHz"), 7_050_000)
        self.assertEqual(format_frequency(103_200_000), "103.200000 MHz")
        self.assertEqual(format_frequency(12_500), "12.500 kHz")
        self.assertEqual(format_frequency(800), "800 Hz")
        with self.assertRaises(ValueError):
            parse_frequency("not_a_freq")
        with self.assertRaises(ValueError):
            parse_frequency("100xyz")

    def test_demodulator_all_modes_and_pre_channel_baseband(self) -> None:
        sr = 2_400_000
        n = 65_536
        t = np.arange(n, dtype=np.float64) / sr
        tone = np.sin(2.0 * np.pi * 1_000.0 * t)
        rng = np.random.default_rng(7)
        iq = (
            (0.6 * (1.0 + 0.4 * tone) * np.exp(1j * 2.0 * np.pi * 3_000.0 * t))
            + 0.01 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        ).astype(np.complex64)

        for mode in MODES:
            with self.subTest(mode=mode):
                demod = Demodulator(sample_rate_hz=sr, audio_rate_hz=48_000, mode=mode)
                audio = demod.process(iq)
                self.assertEqual(audio.dtype, np.float32)
                self.assertGreater(audio.size, 0)
                self.assertTrue(np.all(np.isfinite(audio)))
                self.assertIsNotNone(demod.last_baseband_iq)
                self.assertGreater(demod.last_baseband_iq.size, 0)
                # Stage-1 VFO baseband must stay wide (~240 kHz) across ALL modes
                self.assertGreaterEqual(demod.last_baseband_rate_hz, 180_000.0)

    def test_spectrum_analyzer_and_cfar_peak_detection(self) -> None:
        sr = 2_400_000
        fft_n = 4096
        rng = np.random.default_rng(11)
        t = np.arange(fft_n * 8, dtype=np.float64) / sr
        iq = (
            0.008 * (rng.standard_normal(t.size) + 1j * rng.standard_normal(t.size))
            + 0.25 * np.exp(1j * 2.0 * np.pi * 200_000.0 * t)
            + 0.15 * np.exp(1j * 2.0 * np.pi * (-350_000.0) * t)
        ).astype(np.complex64)

        sa = SpectrumAnalyzer(fft_size=fft_n)
        spec_db = sa.update(iq)
        self.assertEqual(spec_db.shape, (fft_n,))
        self.assertTrue(np.all(np.isfinite(spec_db)))

        stats = analyze_spectrum_thresholds(spec_db[256 : fft_n - 256])
        self.assertGreater(stats["auto_snr_db"], 6.0)
        self.assertGreater(stats["strong_snr_db"], stats["auto_snr_db"])

        peaks = extract_spectrum_peaks(
            spec_db,
            center_hz=100_000_000,
            sample_rate_hz=sr,
            floor_db=stats["floor_db"],
            min_snr_db=stats["auto_snr_db"],
            min_sep_hz=25_000,
        )
        found_freqs = [p["freq_hz"] for p in peaks]
        self.assertTrue(any(abs(f - 100_200_000) <= 3_000 for f in found_freqs))
        self.assertTrue(any(abs(f - 99_650_000) <= 3_000 for f in found_freqs))

    def test_sweep_manual_snr_override_keeps_auto_noise_stats(self) -> None:
        class _FakeSDR:
            def __init__(self, iq: np.ndarray) -> None:
                self.center_freq_hz = 144_000_000
                self.sample_rate_hz = 2_400_000
                self._iq = iq

            def set_center_freq(self, freq_hz: int) -> None:
                self.center_freq_hz = int(freq_hz)

            def read_iq(self, _num_samples: int = 32768) -> np.ndarray:
                return self._iq

        sr = 2_400_000
        n = 65_536
        rng = np.random.default_rng(5)
        t = np.arange(n, dtype=np.float64) / sr
        iq = (
            0.02 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
            + 0.02 * np.exp(2j * np.pi * 120_000.0 * t)
        ).astype(np.complex64)
        info = DeviceInfo(
            "fake", "fake", "fake", 50_000_000, 1_766_000_000, sr, False, False, []
        )
        low_peaks, low_stats, _ = sweep_rf_band(
            _FakeSDR(iq), info, 144_000_000, 145_000_000,
            step_hz=25_000, fixed_snr_db=None, manual_snr_db=8.0, restore_prev=False,
        )
        high_peaks, high_stats, _ = sweep_rf_band(
            _FakeSDR(iq), info, 144_000_000, 145_000_000,
            step_hz=25_000, fixed_snr_db=None, manual_snr_db=25.0, restore_prev=False,
        )
        high_floor_peaks, high_floor_stats, _ = sweep_rf_band(
            _FakeSDR(iq), info, 144_000_000, 145_000_000,
            step_hz=25_000, fixed_snr_db=None,
            manual_floor_db=-10.0, manual_snr_db=8.0, restore_prev=False,
        )
        self.assertEqual(len(low_peaks), 1)
        self.assertEqual(len(high_peaks), 0)
        self.assertEqual(len(high_floor_peaks), 0)
        # Manual overrides change only detection gating; auto noise statistics stay live.
        self.assertEqual(low_stats["auto_snr_db"], high_stats["auto_snr_db"])
        self.assertEqual(high_stats["floor_db"], high_floor_stats["floor_db"])

    def test_adaptive_bandwidth_obw_and_adjacent_channel_avoidance(self) -> None:
        sr = 240_000
        n = 65_536
        t = np.arange(n, dtype=np.float64) / sr
        rng = np.random.default_rng(19)
        # Broadband AM signal at 0 Hz (~3.5 kHz sidebands) + strong adjacent interferer at +5 kHz
        raw = rng.standard_normal(n)
        k = np.hanning(max(5, sr // 3_500))
        k /= np.sum(k)
        mod = np.convolve(raw, k, mode="same")
        mod = 0.75 * mod / (np.max(np.abs(mod)) + 1e-9)
        sig = (1.0 + mod) * 0.4
        adj = 0.55 * np.exp(1j * 2.0 * np.pi * 5_000.0 * t)
        noise = 0.004 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        iq = (sig + adj + noise).astype(np.complex64)

        pwr = compute_avg_psd_power(iq, 4096, max_frames=16)
        psd_db = (10.0 * np.log10(pwr + 1e-12)).astype(np.float32)

        est = estimate_adaptive_bandwidth(psd_db, sr, 0.0, "AM", freq_hz=7_250_000)
        self.assertTrue(est["signal_detected"])
        self.assertLessEqual(est["bandwidth_hz"], 9_000)

    def test_peak_local_metrics_reject_flat_hump_and_keep_narrow_carrier(self) -> None:
        n = 2048
        bin_hz = 1_171.875
        rng = np.random.default_rng(3)
        db = np.full(n, -60.0, dtype=np.float32) + rng.normal(0.0, 0.2, n).astype(np.float32)
        # Broad flat noise shelf around bin 500 (cannot masquerade as a narrow carrier)
        db[460:540] += 10.0
        prom_hump, _width_hump = measure_peak_local_metrics(
            db, 500, bin_hz=bin_hz, margin=286, half_window_hz=5_000.0
        )
        self.assertLess(prom_hump, 5.0)

        # Narrow carrier near bin 700 stands well above its local ring
        db2 = np.full(n, -60.0, dtype=np.float32) + rng.normal(0.0, 0.2, n).astype(np.float32)
        db2[700] = -35.0
        prom_carrier, width_carrier = measure_peak_local_metrics(
            db2, 700, bin_hz=bin_hz, margin=286, half_window_hz=5_000.0
        )
        self.assertGreater(prom_carrier, 18.0)
        self.assertLess(width_carrier, 5_000.0)

        # Bandplan sanity must flag wideband signal in a narrow airband channel even when bw_scale="wide"
        bp = lookup_bandplan(125_000_000)
        self.assertFalse(_check_bandplan_prior(125_000_000, 60_000.0, "wide", bp)["bw_sane"])
        self.assertTrue(_check_bandplan_prior(125_000_000, 8_000.0, "narrow", bp)["bw_sane"])


if __name__ == "__main__":
    unittest.main()
