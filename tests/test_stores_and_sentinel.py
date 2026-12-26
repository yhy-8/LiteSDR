"""Unit tests for SettingsStore, BookmarkStore, EventStore, RecordingStore, SentinelBaselineTracker, and Sentinel filtering."""

from __future__ import annotations

from contextlib import closing
import os
import sqlite3
import tempfile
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


if __name__ == "__main__":
    unittest.main()
