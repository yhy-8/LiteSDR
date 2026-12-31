"""Unit tests for SettingsStore, BookmarkStore, EventStore, RecordingStore, SentinelBaselineTracker, and Sentinel filtering."""

from __future__ import annotations

from contextlib import closing
import os
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from litesdr.bookmarks import BookmarkStore
from litesdr.recording_store import RecordingStore, complex_to_ci16_bytes, complex_to_cu8_bytes, decode_raw_bytes
from litesdr.sentinel import SentinelAgent
from litesdr.sentinel_baseline import SentinelBaselineTracker
from litesdr.sentinel_store import EventStore, load_sigmf_iq, normalize_patrol_bands
from litesdr.settings_store import SettingsStore


class StoresAndSentinelTest(unittest.TestCase):
    def test_settings_store_deep_merge_corrupt_recovery_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "settings.json")
            store = SettingsStore(path=path, persist=True)
            self.assertTrue(os.path.isfile(path))
            self.assertEqual(store.get_section("sentinel")["noise_filter_mode"], "balanced")

            store.update_section("ui", {"bandplan_enabled": False, "scan_snr": 12})
            reloaded = SettingsStore(path=path, persist=True)
            self.assertFalse(reloaded.get_section("ui")["bandplan_enabled"])
            self.assertEqual(reloaded.get_section("ui")["scan_snr"], 12)

            # Corrupt file triggers graceful fallback + .corrupt backup
            with open(path, "w", encoding="utf-8") as f:
                f.write("{invalid json")
            recovered = SettingsStore(path=path, persist=True)
            self.assertTrue(os.path.isfile(f"{path}.corrupt"))
            self.assertTrue(recovered.get_section("ui")["bandplan_enabled"])

            recovered.update_section("sentinel", {"noise_filter_mode": "strict"})
            recovered.reset_defaults()
            self.assertEqual(recovered.get_section("sentinel")["noise_filter_mode"], "balanced")

    def test_bookmark_store_crud_and_sorting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bookmarks.json")
            bs = BookmarkStore(path=path)
            init_n = len(bs.to_dicts())
            bms = bs.add("测试台", 50_110_000, "USB", 2_700)
            self.assertEqual(len(bms), init_n + 1)
            freqs = [b["freq_hz"] for b in bms]
            self.assertEqual(freqs, sorted(freqs))
            idx = next(i for i, b in enumerate(bms) if b["name"] == "测试台")
            bms2 = bs.delete(idx)
            self.assertEqual(len(bms2), init_n)

    def test_event_store_clean_schema_crud_and_disk_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = EventStore(tmp)
            # Verify no dead legacy columns exist in clean schema
            with closing(sqlite3.connect(store.db_path)) as c:
                cols = {r[1] for r in c.execute("PRAGMA table_info(raw_captures)").fetchall()}
            for dead in ("analysis_status", "analysis_json", "starred"):
                self.assertNotIn(dead, cols)

            iq_name = "iq_20261206_120000_438500k.sigmf-data"
            meta_name = "iq_20261206_120000_438500k.sigmf-meta"
            samples = (0.25 + 0.15j) * np.ones(1024, dtype=np.complex64)
            with open(os.path.join(store.raw_dir, iq_name), "wb") as f:
                f.write(complex_to_ci16_bytes(samples))
            with open(os.path.join(store.raw_dir, meta_name), "w", encoding="utf-8") as f:
                f.write("{}")

            loaded = load_sigmf_iq(os.path.join(store.raw_dir, iq_name))
            self.assertEqual(loaded.size, 1024)
            self.assertAlmostEqual(float(np.mean(loaded.real)), 0.25, places=3)

            ev = store.add_capture(
                created_at="2026-12-06 12:00:00",
                ended_at="2026-12-06 12:00:05",
                freq_hz=438_500_000,
                sample_rate_hz=48_000,
                duration_sec=5.0,
                peak_db=-50.0,
                noise_floor_db=-90.0,
                snr_db=40.0,
                occupied_bw_hz=12_000,
                end_reason="signal_ended",
                iq_file=iq_name,
                meta_file=meta_name,
                file_size_bytes=4096,
                telemetry={"signal_health": {"verdict": "valid", "confidence": 92}},
            )
            self.assertEqual(ev["id"], "iq_20261206_120000_438500k")
            self.assertIsNone(ev["preview"])

            # Preview metadata persistence without legacy has_meta
            clip_path = os.path.join(store.clips_dir, store.clip_filename(ev["id"]))
            with open(clip_path, "wb") as f:
                f.write(b"RIFF0000WAVE")
            store.set_event_preview(ev["id"], {"mode": "NFM", "bandwidth_hz": 12500, "denoise": False})
            ev2 = store.get_event(ev["id"])
            self.assertIsNotNone(ev2["preview"])
            self.assertNotIn("has_meta", ev2["preview"])
            self.assertEqual(ev2["preview"]["mode"], "NFM")

            # Ignore list CRUD
            ignores = store.add_ignore(438_500_000, tolerance_hz=20_000, reason="测试忽略")
            self.assertEqual(len(ignores), 1)
            self.assertTrue(store.is_ignored(438_505_000))
            self.assertFalse(store.is_ignored(439_000_000))
            store.remove_ignore(ignores[0]["id"])
            self.assertFalse(store.is_ignored(438_505_000))

            # Removing raw IQ file on disk prunes DB row & orphan clip automatically
            os.remove(os.path.join(store.raw_dir, iq_name))
            self.assertEqual(store.list_events(), [])
            self.assertFalse(os.path.exists(clip_path))

    def test_recording_store_and_iq_codecs(self) -> None:
        iq = np.array([0.5 - 0.25j, -0.75 + 0.125j], dtype=np.complex64)
        cu8 = decode_raw_bytes(complex_to_cu8_bytes(iq), "cu8")
        ci16 = decode_raw_bytes(complex_to_ci16_bytes(iq), "ci16")
        self.assertTrue(np.allclose(cu8, iq, atol=0.01))
        self.assertTrue(np.allclose(ci16, iq, atol=1e-4))

        with tempfile.TemporaryDirectory() as tmp:
            store = RecordingStore(tmp)
            wav_name = "rec_20261206_120000.wav"
            raw_name = "rec_20261206_120000.sdrraw"
            with open(os.path.join(tmp, wav_name), "wb") as f:
                f.write(b"RIFF0000WAVE")
            with open(os.path.join(tmp, raw_name), "wb") as f:
                f.write(b"LSDRRAW1" + b"\x00" * 16)
            meta = {
                "created_at": "2026-12-06 12:00:00",
                "ended_at": "2026-12-06 12:00:10",
                "trigger_type": "continuous",
                "iq_mode": "full_span",
                "iq_format": "cu8",
                "duration_sec": 10.0,
                "wav_file": wav_name,
                "raw_file": raw_name,
                "segments": [{"tuned_hz": 100_000_000, "center_hz": 100_000_000, "sample_rate_hz": 2_400_000, "mode": "WFM"}],
            }
            sess = store.add_session(meta, wav_bytes=12, raw_bytes=24)
            self.assertEqual(sess["id"], "rec_20261206_120000")
            self.assertEqual(sess["band_count"], 1)
            self.assertEqual(len(store.list_sessions()), 1)
            store.delete_session(sess["id"])
            self.assertEqual(store.list_sessions(), [])

    def test_store_pagination_events_ignores_and_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            es = EventStore(os.path.join(tmp, "sentinel_data"))
            for i in range(5):
                iq_name = f"iq_20261206_12000{i}_438500k.sigmf-data"
                meta_name = f"iq_20261206_12000{i}_438500k.sigmf-meta"
                with open(os.path.join(es.raw_dir, iq_name), "wb") as f:
                    f.write(b"\x00" * 8)
                with open(os.path.join(es.raw_dir, meta_name), "w", encoding="utf-8") as f:
                    f.write("{}")
                es.add_capture(
                    created_at=f"2026-12-06 12:00:0{i}",
                    ended_at=f"2026-12-06 12:00:1{i}",
                    freq_hz=438_500_000 + i * 1000,
                    sample_rate_hz=48_000,
                    duration_sec=1.0,
                    peak_db=-40.0,
                    noise_floor_db=-90.0,
                    snr_db=50.0,
                    occupied_bw_hz=10_000,
                    end_reason="signal_ended",
                    iq_file=iq_name,
                    meta_file=meta_name,
                    file_size_bytes=8,
                    telemetry={},
                )
            p0 = es.list_events_page(limit=2, offset=0)
            self.assertEqual((p0["total"], p0["limit"], p0["offset"]), (5, 2, 0))
            self.assertEqual(len(p0["events"]), 2)
            self.assertTrue(p0["has_more"])
            p1 = es.list_events_page(limit=2, offset=2)
            p2 = es.list_events_page(limit=2, offset=4)
            self.assertFalse(p2["has_more"])
            self.assertEqual(len(p2["events"]), 1)
            ids = [e["id"] for p in (p0, p1, p2) for e in p["events"]]
            self.assertEqual(ids, [e["id"] for e in es.list_events()])
            self.assertEqual(len(set(ids)), 5)

            for idx in range(5):
                es.add_ignore(100_000_000 * (idx + 1), tolerance_hz=1_000, reason=f"ign{idx}")
            self.assertEqual(es.count_ignores(), 5)
            ip = es.list_ignores_page(limit=2, offset=2)
            self.assertEqual((ip["total"], ip["limit"], ip["offset"]), (5, 2, 2))
            self.assertTrue(ip["has_more"])
            self.assertEqual([x["freq_hz"] for x in ip["ignores"]], [300_000_000, 400_000_000])
            ip_last = es.list_ignores_page(limit=2, offset=4)
            self.assertFalse(ip_last["has_more"])
            self.assertEqual([x["freq_hz"] for x in ip_last["ignores"]], [500_000_000])
            full = [x["freq_hz"] for x in es.list_ignores()]
            paged = [x["freq_hz"] for p in (es.list_ignores_page(limit=2, offset=0), ip, ip_last) for x in p["ignores"]]
            self.assertEqual(paged, full)

            rs = RecordingStore(os.path.join(tmp, "recordings"))
            for i in range(5):
                wav_name = f"rec_20261206_12000{i}.wav"
                raw_name = f"rec_20261206_12000{i}.sdrraw"
                with open(os.path.join(rs.recordings_dir, wav_name), "wb") as f:
                    f.write(b"RIFF0000WAVE")
                with open(os.path.join(rs.recordings_dir, raw_name), "wb") as f:
                    f.write(b"LSDRRAW1" + b"\x00" * 16)
                rs.add_session(
                    {
                        "created_at": f"2026-12-06 12:00:0{i}",
                        "ended_at": f"2026-12-06 12:00:1{i}",
                        "trigger_type": "continuous",
                        "iq_mode": "full_span",
                        "iq_format": "cu8",
                        "duration_sec": 1.0,
                        "wav_file": wav_name,
                        "raw_file": raw_name,
                        "segments": [{"tuned_hz": 100_000_000, "center_hz": 100_000_000, "sample_rate_hz": 2_400_000, "mode": "WFM"}],
                    },
                    wav_bytes=12,
                    raw_bytes=24,
                )
            sp = rs.list_sessions_page(limit=2, offset=2)
            self.assertEqual((sp["total"], sp["limit"], sp["offset"]), (5, 2, 2))
            self.assertTrue(sp["has_more"])
            self.assertEqual([s["display_no"] for s in sp["sessions"]], [3, 2])
            sp_last = rs.list_sessions_page(limit=2, offset=4)
            self.assertFalse(sp_last["has_more"])
            self.assertEqual([s["display_no"] for s in sp_last["sessions"]], [1])
            self.assertEqual([s["id"] for s in rs.list_sessions()], [
                "rec_20261206_120004", "rec_20261206_120003", "rec_20261206_120002",
                "rec_20261206_120001", "rec_20261206_120000",
            ])

    def test_baseline_tracker_learning_surge_decay_and_cooldown(self) -> None:
        tr = SentinelBaselineTracker()
        self.assertFalse(tr.is_ready("span"))
        tr.upsert(145_000_000, 18.0, "span", tol_hz=15_000)
        tr.upsert(145_005_000, 19.0, "span", tol_hz=15_000)  # Neighbor merges into same entry
        self.assertEqual(tr.baseline_count, 1)

        done, ready = tr.advance_pass("span", 2)
        self.assertEqual((done, ready), (1, False))
        done, ready = tr.advance_pass("span", 2)
        self.assertEqual((done, ready), (2, True))
        self.assertTrue(tr.is_ready("span"))

        # Steady neighbor does NOT trigger sudden; massive +15 dB surge DOES; brand-new freq DOES
        self.assertFalse(tr.is_sudden_candidate(145_002_000, 21.0, tol_hz=15_000))
        self.assertTrue(tr.is_sudden_candidate(145_002_000, 35.0, tol_hz=15_000))
        self.assertTrue(tr.is_sudden_candidate(146_000_000, 16.0, tol_hz=15_000))

        # Pending confirmation requires 2 consecutive hits
        b = tr.bucket(146_000_000, 10_000)
        self.assertFalse(tr.confirm_pending(b, required=2))
        self.assertTrue(tr.confirm_pending(b, required=2))

        # Decay removes quiet entries after max_quiet misses
        for _ in range(3):
            tr.decay_region([], 144_000_000, 148_000_000, tol_hz=15_000, max_quiet=3)
        self.assertEqual(tr.baseline_count, 0)

        # Expiration cooldown with custom duration
        tr.mark_cooldown(108_000_000, duration_sec=120.0, tol_hz=20_000, now=1000.0)
        self.assertTrue(tr.in_cooldown(108_010_000, tol_hz=10_000, now=1050.0))
        self.assertFalse(tr.in_cooldown(108_010_000, tol_hz=10_000, now=1125.0))

    def test_sentinel_manual_threshold_config_override_and_trigger(self) -> None:
        class _DummyEngine:
            tuned_freq_hz = 100_000_000
            info = None
            sdr = None
            demod = SimpleNamespace(mode="NFM", bandwidth_hz=12_500)

            def get_latest_spectrum(self):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            settings_path = os.path.join(tmp, "settings.json")
            store = SettingsStore(path=settings_path, persist=True)
            self.assertEqual(store.get_section("sentinel")["threshold_mode"], "auto")
            self.assertIsNone(store.get_section("sentinel")["manual_floor_db"])
            self.assertEqual(store.get_section("sentinel")["manual_snr_db"], 9.0)
            self.assertEqual(store.get_section("sentinel")["manual_strong_snr_db"], 14.0)

            agent = SentinelAgent(_DummyEngine(), None, tmp, settings=store)  # type: ignore[arg-type]
            st = agent.get_status()
            self.assertEqual(st["threshold_mode"], "auto")
            self.assertIsNone(st["manual_floor_db"])
            self.assertEqual((st["manual_snr_db"], st["manual_strong_snr_db"]), (9.0, 14.0))

            st = agent.configure(
                threshold_mode="manual",
                manual_floor_db=-82.0,
                manual_snr_db=12.5,
                manual_strong_snr_db=18.0,
            )
            self.assertEqual(st["threshold_mode"], "manual")
            self.assertEqual((st["manual_floor_db"], st["manual_snr_db"], st["manual_strong_snr_db"]), (-82.0, 12.5, 18.0))
            self.assertEqual(st["auto_analysis"]["threshold_mode"], "manual")
            self.assertEqual(st["auto_analysis"]["floor_db"], -82.0)
            self.assertEqual(st["auto_analysis"]["auto_snr_db"], 12.5)
            self.assertEqual(st["auto_analysis"]["strong_snr_db"], 18.0)
            self.assertEqual(st["auto_analysis"]["auto_min_peak_db"], -69.5)
            self.assertEqual(st["auto_analysis"]["strong_min_peak_db"], -64.0)

            # Persisted through settings store
            reloaded = SettingsStore(path=settings_path, persist=True)
            self.assertEqual(reloaded.get_section("sentinel")["threshold_mode"], "manual")
            self.assertEqual(reloaded.get_section("sentinel")["manual_floor_db"], -82.0)
            self.assertEqual(reloaded.get_section("sentinel")["manual_snr_db"], 12.5)
            self.assertEqual(reloaded.get_section("sentinel")["manual_strong_snr_db"], 18.0)

            # Factory reset also clears the optional fixed floor override back to live-follow mode.
            reset_st = agent.reset_settings()
            self.assertEqual(reset_st["threshold_mode"], "auto")
            self.assertIsNone(reset_st["manual_floor_db"])
            self.assertEqual((reset_st["manual_snr_db"], reset_st["manual_strong_snr_db"]), (9.0, 14.0))
            agent.configure(threshold_mode="manual", manual_floor_db=-82.0, manual_snr_db=12.5, manual_strong_snr_db=18.0)

            # Values are clamped and strong threshold is never below normal threshold
            self.assertEqual(agent.configure(manual_floor_db=99)["manual_floor_db"], -10.0)
            self.assertEqual(agent.configure(manual_floor_db=-999)["manual_floor_db"], -120.0)
            self.assertEqual(agent.configure(manual_snr_db=99)["manual_snr_db"], 30.0)
            self.assertEqual(agent.configure(manual_strong_snr_db=99)["manual_strong_snr_db"], 40.0)
            clamped = agent.configure(manual_snr_db=15.0, manual_strong_snr_db=5.0)
            self.assertEqual(clamped["manual_strong_snr_db"], 15.0)
            with self.assertRaises(ValueError):
                agent.configure(threshold_mode="bogus")
            with self.assertRaises(ValueError):
                agent.configure(manual_floor_db="bad")
            with self.assertRaises(ValueError):
                agent.configure(manual_snr_db="not-number")
            with self.assertRaises(ValueError):
                agent.configure(manual_strong_snr_db="not-number")

            # Trigger uses manual floor/SNR/strong independently
            agent.configure(
                strategy="all_active",
                threshold_mode="auto",
                manual_floor_db=-90.0,
                manual_snr_db=12.5,
                manual_strong_snr_db=18.0,
            )
            rf_stats = {
                "floor_db": -90.0,
                "auto_snr_db": 8.0,
                "strong_snr_db": 13.0,
                "auto_min_peak_db": -82.0,
                "strong_min_peak_db": -77.0,
            }
            ok, _tag = agent._should_trigger_candidate(108_000_000, -79.0, 11.0, rf_stats, "band")
            self.assertTrue(ok)
            agent.configure(threshold_mode="manual")
            eff = agent._effective_rf_stats(rf_stats)
            self.assertEqual(eff["floor_db"], -90.0)
            self.assertEqual(eff["auto_snr_db"], 12.5)
            self.assertEqual(eff["strong_snr_db"], 18.0)
            self.assertEqual(eff["auto_min_peak_db"], -77.5)
            self.assertEqual(eff["strong_min_peak_db"], -72.0)
            ok, _tag = agent._should_trigger_candidate(108_000_000, -79.0, 11.0, rf_stats, "band")
            self.assertFalse(ok)
            ok, _tag = agent._should_trigger_candidate(108_000_000, -77.0, 13.0, rf_stats, "band")
            self.assertTrue(ok)
            agent.configure(manual_floor_db=-85.0)
            ok, _tag = agent._should_trigger_candidate(108_000_000, -74.0, 13.0, rf_stats, "band")
            self.assertFalse(ok)
            ok, _tag = agent._should_trigger_candidate(108_000_000, -72.0, 13.0, rf_stats, "band")
            self.assertTrue(ok)

    def test_sentinel_stage1_filtering_never_pollutes_permanent_ignore_list(self) -> None:
        class _DummyEngine:
            tuned_freq_hz = 100_000_000
            info = None
            sdr = None

            def get_latest_spectrum(self):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            agent = SentinelAgent(_DummyEngine(), None, tmp, settings=None)  # type: ignore[arg-type]
            wb_bad = {"is_obvious_interference": True, "confidence": 91}

            # tag_only never skips
            agent.configure(noise_filter_mode="tag_only")
            self.assertFalse(agent._stage1_should_skip(wb_bad, 108_000_000, 20_000))
            self.assertEqual(agent.blocked_count_session, 0)

            # balanced skips obvious wideband EMI, increments session counter, sets temp cooldown,
            # and NEVER writes into permanent ignore_list!
            agent.configure(noise_filter_mode="balanced")
            self.assertTrue(agent._stage1_should_skip(wb_bad, 108_000_000, 20_000))
            self.assertEqual(agent.blocked_count_session, 1)
            self.assertTrue(agent._tracker.in_cooldown(108_000_000, tol_hz=20_000))
            self.assertEqual(agent.store.list_ignores(), [])

            # Invalid noise_filter_mode raises ValueError
            with self.assertRaises(ValueError):
                agent.configure(noise_filter_mode="invalid_mode")

            # Patrol bands normalization always returns valid bands
            bands = normalize_patrol_bands([{"start_hz": 144_000_000, "end_hz": 148_000_000, "label": "2m"}])
            self.assertEqual(len(bands), 1)
            self.assertEqual(bands[0]["label"], "2m")

    def test_measure_chunk_strength_rejects_dc_and_broadband_hump_accepts_am_voice(self) -> None:
        sr = 2_400_000
        n = 32768
        rng = np.random.default_rng(123)
        t = np.arange(n, dtype=np.float64) / sr
        offset = 100_000.0
        win = (-5_000.0, 5_000.0)

        # Large hardware DC offset at 0 Hz must not inflate the target window at +offset.
        iq_dc = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.04 + (0.03 - 0.02j)).astype(
            np.complex64
        )
        _, _, snr_dc, st_dc, _ = SentinelAgent._measure_chunk_strength(iq_dc, sr, offset, None, win)
        self.assertLess(snr_dc, 5.0)
        self.assertGreater(st_dc["local_floor_db"], -120.0)

        # Flat broadband hump spanning +/-25 kHz around target has high local SNR but no peak prominence.
        w = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.04
        W = np.fft.fft(w)
        freqs = np.fft.fftfreq(n, d=1.0 / sr)
        W[np.abs(freqs - offset) < 25_000.0] *= 4.0
        hump = np.fft.ifft(W).astype(np.complex64)
        _, _, snr_hump, st_hump, _ = SentinelAgent._measure_chunk_strength(hump, sr, offset, None, win)
        self.assertLess(snr_hump, 4.5)
        self.assertLess(st_hump["window_prominence_db"], 5.0)

        # Real AM voice carrier at target offset must confirm clearly.
        mod = 0.5 * np.sin(2.0 * np.pi * 700.0 * t) + 0.25 * np.sin(2.0 * np.pi * 1_900.0 * t)
        sig = 0.012 * (1.0 + mod) * np.exp(2j * np.pi * offset * t)
        iq_am = (
            sig
            + (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * 0.04
            + (0.02 - 0.02j)
        ).astype(np.complex64)
        ema = None
        snrs = []
        for _ in range(4):
            _, _, s_h, _, ema = SentinelAgent._measure_chunk_strength(iq_am, sr, offset, ema, win)
            snrs.append(s_h)
        self.assertGreater(min(snrs), 7.5)

    def test_tune_with_dc_offset_keeps_target_off_hardware_center(self) -> None:
        class _TuneEngine:
            def __init__(self) -> None:
                self.info = SimpleNamespace(freq_min_hz=50_000_000, freq_max_hz=1_766_000_000)
                self.demod = SimpleNamespace(sample_rate_hz=2_400_000)
                self.sdr = SimpleNamespace(center_freq_hz=100_000_000)
                self.last_vfo = (0, 0.0)

            def tune_internal(self, freq_hz, recenter=False):
                self.sdr.center_freq_hz = int(freq_hz)

            def set_vfo_display_internal(self, freq_hz, vfo_offset_hz):
                self.last_vfo = (int(freq_hz), float(vfo_offset_hz))

        with tempfile.TemporaryDirectory() as tmp:
            eng = _TuneEngine()
            agent = SentinelAgent(eng, None, tmp, settings=None)  # type: ignore[arg-type]
            off = agent._tune_with_dc_offset(125_000_000, (-5_000.0, 5_000.0))
            self.assertGreaterEqual(abs(off), 100_000.0)
            self.assertEqual(eng.sdr.center_freq_hz, int(round(125_000_000 - off)))
            self.assertEqual(eng.last_vfo[0], 125_000_000)
            self.assertAlmostEqual(eng.last_vfo[1], off)

            # Near the lower tuning bound, flip to the valid positive side instead of clamping onto target.
            off_low = agent._tune_with_dc_offset(50_010_000, (-5_000.0, 5_000.0))
            self.assertLess(off_low, 0.0)
            self.assertEqual(eng.sdr.center_freq_hz, 50_110_000)


if __name__ == "__main__":
    unittest.main()
