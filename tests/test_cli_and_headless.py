"""Tests for self-describing HTTP API + thin CLI bridge, Web Audio streaming, USB reconnect & WAL."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from urllib.request import urlopen

import numpy as np

import litesdr.app as LiteSDR
from litesdr.audio_stream import AudioStreamHub
from litesdr.band_scanner import sweep_rf_band
from litesdr.cli import parse_cli_value
from litesdr.dsp import StatefulLinearResampler
from litesdr.instance_lock import (
    DEFAULT_API_URL,
    InstanceLock,
    discover_running_instance,
    resolve_default_api_url,
)
from litesdr.radio_engine import RadioEngine
from litesdr.recording_store import RecordingStore, complex_to_ci16_bytes, read_sdrraw_footer
from litesdr.sdr_device import BaseSDRDevice, DeviceInfo, SDRDeviceError
from litesdr.sentinel_store import EventStore
from litesdr.session_recorder import SessionRecorder
import litesdr.web_server as web_server
from litesdr.web_server import start_web_server


class _FakeSDRDevice(BaseSDRDevice):
    """In-memory mock SDR producing deterministic IQ noise for API, audio & reconnect tests."""

    def __init__(self, *, fail_after_reads: int | None = None, sample_rate_hz: int = 2_400_000) -> None:
        self._info = DeviceInfo(
            backend="mock",
            device_name="Mock RTL-SDR V4",
            tuner_name="R828D",
            freq_min_hz=500_000,
            freq_max_hz=1_766_000_000,
            sample_rate_hz=sample_rate_hz,
            max_sample_rate_hz=3_200_000,
            supports_manual_gain=True,
            supports_bandwidth=True,
            available_gains_db=[0.0, 9.0, 19.7, 29.7, 49.6],
            if_bw_min_hz=200_000,
            if_bw_max_hz=3_000_000,
        )
        self._center_freq_hz = 100_000_000
        self._sample_rate_hz = sample_rate_hz
        self._gain_db: float | None = None
        self._bandwidth_hz: int | None = None
        self._ppm = 0.0
        self._standby = False
        self._closed = False
        self._reads = 0
        self._fail_after_reads = fail_after_reads

    @property
    def center_freq_hz(self) -> int:
        return self._center_freq_hz

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    @property
    def gain_db(self) -> float | None:
        return self._gain_db

    @property
    def bandwidth_hz(self) -> int | None:
        return self._bandwidth_hz

    @property
    def ppm(self) -> float:
        return self._ppm

    @property
    def is_standby(self) -> bool:
        return self._standby

    def get_info(self) -> DeviceInfo:
        return self._info

    def set_center_freq(self, freq_hz: int) -> int:
        self._center_freq_hz = int(freq_hz)
        return self._center_freq_hz

    def set_sample_rate(self, rate_hz: int) -> int:
        self._sample_rate_hz = int(rate_hz)
        return self._sample_rate_hz

    def set_gain(self, gain_db: float | None) -> float | None:
        self._gain_db = gain_db
        return self._gain_db

    def set_bandwidth(self, bw_hz: int | None) -> int | None:
        self._bandwidth_hz = bw_hz
        return self._bandwidth_hz

    def set_ppm(self, ppm: float) -> float:
        self._ppm = float(ppm)
        return self._ppm

    def flush_buffer(self) -> None:
        pass

    def enter_standby(self) -> None:
        self._standby = True

    def exit_standby(self) -> None:
        self._standby = False

    def read_iq(self, num_samples: int) -> np.ndarray:
        if self._closed:
            raise SDRDeviceError("device closed")
        self._reads += 1
        if self._fail_after_reads is not None and self._reads > self._fail_after_reads:
            raise SDRDeviceError("Simulated USB disconnect")
        time.sleep(0.01)
        rng = np.random.default_rng(self._reads)
        return (rng.standard_normal(num_samples) + 1j * rng.standard_normal(num_samples)).astype(np.complex64) * 0.05

    def close(self) -> None:
        self._closed = True


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = LiteSDR.main(argv)
    return rc, out.getvalue(), err.getvalue()


class CliCoreHelpersTest(unittest.TestCase):
    def test_cli_value_parsing(self) -> None:
        self.assertIs(parse_cli_value("true"), True)
        self.assertIs(parse_cli_value("false"), False)
        self.assertIsNone(parse_cli_value("null"))
        self.assertIsNone(parse_cli_value("none"))
        self.assertEqual(parse_cli_value("42"), 42)
        self.assertAlmostEqual(parse_cli_value("-55.5"), -55.5)
        self.assertEqual(parse_cli_value('["ism433","70cm"]'), ["ism433", "70cm"])
        self.assertEqual(parse_cli_value("433.92M"), "433.92M")
        self.assertEqual(parse_cli_value("NFM"), "NFM")
        self.assertEqual(parse_cli_value("NaN"), "NaN")
        self.assertEqual(parse_cli_value("Infinity"), "Infinity")

    def test_cli_entry_lazy_imports_without_heavy_dsp_deps(self) -> None:
        """Importing litesdr.app for CLI control must NOT eagerly load numpy/scipy/torch."""
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        code = (
            "import sys, litesdr.app; "
            "heavy = [m for m in ('numpy', 'scipy', 'torch', 'litesdr.radio_engine') if m in sys.modules]; "
            "assert not heavy, f'Unexpected heavy imports: {heavy}'"
        )
        res = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)


class AgentSchemaAndThinCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.engine = RadioEngine(
            recordings_dir=os.path.join(cls._tmp.name, "recordings"),
            sentinel_dir=os.path.join(cls._tmp.name, "sentinel_data"),
            bookmarks_path=os.path.join(cls._tmp.name, "bookmarks.json"),
            settings_path=os.path.join(cls._tmp.name, "settings.json"),
            persist_settings=True,
        )
        cls.server, cls.port = start_web_server(cls.engine, host="127.0.0.1", port=18940)
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.engine.stop()
        cls.server.shutdown()
        cls.server.server_close()
        cls._tmp.cleanup()

    def test_schema_status_and_generic_api_calls(self) -> None:
        # 1. Single-call self-describing schema for Agent discovery
        rc, out, err = _run_cli(["--url", self.base_url, "schema"])
        self.assertEqual(rc, 0, err)
        schema = json.loads(out)
        self.assertEqual(schema["service"], "LiteSDR")
        self.assertIn("mode", schema["enums"])
        paths = {ep["path"] for ep in schema["endpoints"]}
        expected_routes = (
            set(web_server._GET_ROUTES.keys())
            | set(web_server._POST_ROUTES.keys())
            | {"/api/stream", "/api/audio/stream"}
        )
        self.assertTrue(expected_routes.issubset(paths), f"Missing from schema: {expected_routes - paths}")
        self.assertLess(len(out), 9_000)

        # Unknown actions and non-object bodies must return HTTP 400 (never silent 200 OK)
        for bad_args in (
            ["call", "POST", "/api/sentinel/control", "action=nonexistent", "--url", self.base_url],
            ["call", "POST", "/api/sentinel/events", "action=nonexistent", "--url", self.base_url],
            ["call", "POST", "/api/recordings/delete", "action=nonexistent", "--url", self.base_url],
            ["call", "POST", "/api/mode", "--data", "[1,2,3]", "--url", self.base_url],
        ):
            rc, _o, err = _run_cli(bad_args)
            self.assertEqual(rc, 1, bad_args)
            self.assertIn("error", json.loads(err))

        # Offline atomic tune+mode must fail cleanly without mutating demod.mode
        mode_before = self.engine.demod.mode
        rc, _o, err = _run_cli(["call", "POST", "/api/tune", "text=100M", "mode=AM", "--url", self.base_url])
        self.assertEqual(rc, 1)
        self.assertEqual(self.engine.demod.mode, mode_before)

        # 2. Compact status omits 24 KB static bandplan by default; --full includes it
        rc, out, err = _run_cli(["status", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        self.assertLess(len(out), 8_000)
        st = json.loads(out)
        self.assertFalse(st["device_connected"])
        self.assertEqual(st["audio_backend"], "web")
        self.assertNotIn("bandplan", st)
        self.assertEqual(st["paths"]["sentinel_dir"], os.path.abspath(self.engine.sentinel.store.base_dir))

        rc, out_full, err = _run_cli(["status", "--full", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        self.assertIn("bandplan", json.loads(out_full))

        # 3. POST via key=val (explicit POST and inferred POST when path starts with /)
        rc, out, err = _run_cli(["call", "POST", "/api/mode", "mode=NFM", "bandwidth_hz=12500", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        d = json.loads(out)
        self.assertEqual(d["mode"], "NFM")
        self.assertEqual(d["bandwidth_hz"], 12_500)
        self.assertNotIn("bandplan", d)

        rc, out, err = _run_cli(["call", "/api/audio", "volume=0.65", "muted=true", "squelch_db=-55", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        d = json.loads(out)
        self.assertAlmostEqual(d["volume"], 0.65, places=2)
        self.assertTrue(d["muted"])
        self.assertAlmostEqual(d["squelch_db"], -55.0, places=1)

        rc, out, err = _run_cli(["call", "/api/audio", "muted=false", "squelch_db=null", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        d = json.loads(out)
        self.assertFalse(d["muted"])
        self.assertIsNone(d["squelch_db"])

        # 4. Raw --data JSON body & inferred GET
        rc, out, err = _run_cli(
            ["call", "POST", "/api/hardware", "--data", '{"step_hz":25000,"tune_mode":"center","fft_size":2048}', "--url", self.base_url]
        )
        self.assertEqual(rc, 0, err)
        d = json.loads(out)
        self.assertEqual(d["step_hz"], 25_000)
        self.assertEqual(d["tune_mode"], "center")
        self.assertEqual(d["fft_size"], 2048)

        rc, out, err = _run_cli(["call", "/api/ai/status", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        self.assertIn("ai", json.loads(out))

        # 5. Reset restores defaults
        rc, out, err = _run_cli(["call", "POST", "/api/settings/reset", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["mode"], "WFM")

    def test_sentinel_set_bands_compact_events_and_preview_paths(self) -> None:
        # Atomic set_bands without read-modify-write of the full band list
        rc, out, err = _run_cli(
            [
                "call",
                "POST",
                "/api/sentinel/control",
                "action=set_bands",
                'enable=["fm","ism433"]',
                "--url",
                self.base_url,
            ]
        )
        self.assertEqual(rc, 0, err)
        enabled = {b["id"] for b in json.loads(out)["sentinel"]["bands"] if b["enabled"]}
        self.assertTrue({"fm", "ism433"}.issubset(enabled))

        rc, out, err = _run_cli(
            [
                "call",
                "POST",
                "/api/sentinel/control",
                "action=set_bands",
                "disable=fm",
                "--url",
                self.base_url,
            ]
        )
        self.assertEqual(rc, 0, err)
        enabled = {b["id"] for b in json.loads(out)["sentinel"]["bands"] if b["enabled"]}
        self.assertNotIn("fm", enabled)
        self.assertIn("ism433", enabled)

        # Synthetic SigMF capture -> GET compact events vs full detail + preview WAV
        store = self.engine.sentinel.store
        sr = 48_000
        t = np.arange(sr // 2, dtype=np.float32) / sr
        iq = (0.5 * np.exp(1j * 2.0 * np.pi * 1000.0 * t)).astype(np.complex64)
        iq_name = "iq_agent_test.sigmf-data"
        meta_name = "iq_agent_test.sigmf-meta"
        iq_path = os.path.join(store.raw_dir, iq_name)
        meta_path = os.path.join(store.raw_dir, meta_name)
        with open(iq_path, "wb") as f:
            f.write(complex_to_ci16_bytes(iq))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"global": {"core:sample_rate": sr}}, f)
        ev = store.add_capture(
            created_at="2026-01-01 12:00:00",
            ended_at="2026-01-01 12:00:01",
            freq_hz=433_920_000,
            sample_rate_hz=sr,
            duration_sec=0.5,
            peak_db=-30.0,
            noise_floor_db=-70.0,
            snr_db=40.0,
            occupied_bw_hz=5_000.0,
            end_reason="signal_ended",
            iq_file=iq_name,
            meta_file=meta_name,
            file_size_bytes=os.path.getsize(iq_path),
            telemetry={
                "demod_mode": "NFM",
                "auto_bw_hz": 12_500,
                "power_timeline": [{"t": 0.1, "peak_db": -30.0, "snr_db": 40.0}] * 20,
                "spectrum_preview_db": [-70.0] * 128,
            },
        )
        ev_id = ev["id"]

        # GET with key=val query parameters
        rc, out, err = _run_cli(["call", "GET", "/api/sentinel/events", "limit=20", "compact=1", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        evs = json.loads(out)["events"]
        self.assertEqual(len(evs), 1)
        self.assertEqual(evs[0]["iq_path"], os.path.abspath(iq_path))
        self.assertNotIn("power_timeline", evs[0]["telemetry"])
        self.assertNotIn("spectrum_preview_db", evs[0]["telemetry"])

        # Single event detail keeps full telemetry + absolute path
        rc, out, err = _run_cli(["call", f"/api/sentinel/events/{ev_id}", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        ev_detail = json.loads(out)["event"]
        self.assertIn("power_timeline", ev_detail["telemetry"])
        self.assertEqual(ev_detail["iq_path"], os.path.abspath(iq_path))

        # Offline preview returns absolute WAV file_path
        rc, out, err = _run_cli(["call", "POST", "/api/sentinel/preview", f"id={ev_id}", "mode=NFM", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        prev = json.loads(out)
        self.assertTrue(os.path.isfile(prev["file_path"]))
        self.assertTrue(prev["file_path"].endswith(".wav"))

        # Mutating /api/sentinel/events returns compact events by default (omitting bulky waveforms)
        rc, out, err = _run_cli(
            ["call", "POST", "/api/sentinel/events", "action=ignore", "freq_text=100M", "--url", self.base_url]
        )
        self.assertEqual(rc, 0, err)
        mut_evs = json.loads(out)["events"]
        self.assertEqual(len(mut_evs), 1)
        self.assertNotIn("power_timeline", mut_evs[0]["telemetry"])
        self.assertNotIn("spectrum_preview_db", mut_evs[0]["telemetry"])
        rc, _o, err = _run_cli(["call", "POST", "/api/sentinel/events", "action=clear_ignores", "--url", self.base_url])
        self.assertEqual(rc, 0, err)

        # Delete capture
        rc, out, err = _run_cli(["call", "POST", "/api/sentinel/events", "action=delete", f"id={ev_id}", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["events"], [])

    def test_unreachable_server_error_reporting(self) -> None:
        rc, _out, err = _run_cli(["status", "--url", "http://127.0.0.1:1", "--timeout", "1"])
        self.assertEqual(rc, 1)
        self.assertIn("error", json.loads(err))

    def test_single_instance_lock_auto_discovery_and_duplicate_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = os.path.join(tmp, ".litesdr.lock")

            with open(lock_path, "w", encoding="utf-8") as f:
                json.dump({"pid": 999999, "url": "http://127.0.0.1:19999"}, f)
            self.assertIsNone(discover_running_instance(lock_path))
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LITESDR_URL", None)
                self.assertEqual(resolve_default_api_url(lock_path), DEFAULT_API_URL)

            lock1 = InstanceLock(lock_path)
            ok1, existing1 = lock1.acquire()
            self.assertTrue(ok1)
            self.assertIsNone(existing1)
            try:
                published_url = lock1.publish("0.0.0.0", self.port)
                self.assertEqual(published_url, self.base_url)

                lock2 = InstanceLock(lock_path)
                ok2, existing2 = lock2.acquire()
                self.assertFalse(ok2)
                self.assertIsNotNone(existing2)
                self.assertEqual(existing2["url"], self.base_url)
                self.assertEqual(existing2["pid"], os.getpid())

                # CLI status WITHOUT --url automatically discovers live port from lockfile
                with mock.patch("litesdr.cli.resolve_default_api_url", side_effect=lambda: resolve_default_api_url(lock_path)):
                    with mock.patch.dict(os.environ, {}, clear=False):
                        os.environ.pop("LITESDR_URL", None)
                        rc, out, err = _run_cli(["status"])
                self.assertEqual(rc, 0, err)
                self.assertIn("tuned_hz", json.loads(out))

                # Duplicate `./LiteSDR.sh --no-browser` exits 1 without spawning a second server
                with mock.patch("litesdr.app.InstanceLock", return_value=InstanceLock(lock_path)):
                    rc, _out, err = _run_cli(["--no-browser"])
                self.assertEqual(rc, 1)
                self.assertIn("已在运行", err)
                self.assertIn(self.base_url, err)

                # Duplicate interactive `./LiteSDR.sh` opens existing UI URL and exits 0
                with mock.patch("litesdr.app.InstanceLock", return_value=InstanceLock(lock_path)), mock.patch(
                    "litesdr.app._open_browser_quietly"
                ) as m_open:
                    rc, out, _err = _run_cli([])
                self.assertEqual(rc, 0)
                self.assertIn(self.base_url, out)
                m_open.assert_called_once_with(self.base_url)
            finally:
                lock1.release()

            self.assertIsNone(discover_running_instance(lock_path))
            lock3 = InstanceLock(lock_path)
            ok3, _ = lock3.acquire()
            self.assertTrue(ok3)
            lock3.release()


class ConnectedControlAndWebAudioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.fake_dev = _FakeSDRDevice()
        with mock.patch("litesdr.radio_engine.open_sdr", return_value=cls.fake_dev):
            cls.engine = RadioEngine(
                recordings_dir=os.path.join(cls._tmp.name, "recordings"),
                sentinel_dir=os.path.join(cls._tmp.name, "sentinel_data"),
                bookmarks_path=os.path.join(cls._tmp.name, "bookmarks.json"),
                settings_path=os.path.join(cls._tmp.name, "settings.json"),
                persist_settings=False,
            )
            cls.engine.start(allow_no_device=False)
        cls.server, cls.port = start_web_server(cls.engine, host="127.0.0.1", port=18960)
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.engine.stop()
        cls.server.shutdown()
        cls.server.server_close()
        cls._tmp.cleanup()

    def test_web_pcm_audio_stream_delivers_chunked_pcm_and_flushes_on_tune_and_mode(self) -> None:
        self.assertEqual(self.engine.audio_hub.listener_count(), 0)
        epoch_before = self.engine.audio_hub.epoch

        with urlopen(f"{self.base_url}/api/audio/stream?source=live", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get("Content-Type"), "application/octet-stream")
            self.assertEqual(resp.headers.get("Transfer-Encoding"), "chunked")
            self.assertEqual(resp.headers.get("X-Audio-Sample-Rate"), "48000")
            self.assertEqual(resp.headers.get("X-Audio-Channels"), "1")
            self.assertEqual(resp.headers.get("X-Audio-Format"), "s16le")
            self.assertEqual(resp.headers.get("X-Audio-Source"), "live")

            pcm_data = resp.read(3840)
            self.assertEqual(len(pcm_data), 3840)
            self.assertGreaterEqual(self.engine.audio_hub.listener_count("live"), 1)

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and self.engine.audio_hub.listener_count("live") > 0:
            time.sleep(0.05)
        self.assertEqual(self.engine.audio_hub.listener_count("live"), 0)

        # Atomic tune + mode + bw and standalone mode switch both bump audio_epoch
        rc, out, err = _run_cli(
            ["call", "POST", "/api/tune", "text=433.92M", "recenter=true", "mode=NFM", "bandwidth_hz=25000", "--url", self.base_url]
        )
        self.assertEqual(rc, 0, err)
        d = json.loads(out)
        self.assertEqual(d["tuned_hz"], 433_920_000)
        self.assertEqual(d["mode"], "NFM")
        self.assertEqual(d["bandwidth_hz"], 25_000)
        ep_after_tune = d["audio_epoch"]
        self.assertGreater(ep_after_tune, epoch_before)

        # In-span VFO-only tune (no hardware recenter) must also flush audio and advance epoch
        rc, out, err = _run_cli(
            ["call", "POST", "/api/tune", "text=433.95M", "recenter=false", "--url", self.base_url]
        )
        self.assertEqual(rc, 0, err)
        ep_after_vfo = json.loads(out)["audio_epoch"]
        self.assertGreater(ep_after_vfo, ep_after_tune)

        rc, out, err = _run_cli(["call", "POST", "/api/mode", "mode=AM", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        self.assertGreater(json.loads(out)["audio_epoch"], ep_after_vfo)

    def test_connected_center_scan_pause_sentinel_and_info_json_fallback(self) -> None:
        rc, out, err = _run_cli(["call", "POST", "/api/center", "text=434M", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["center_hz"], 434_000_000)

        rc, out, err = _run_cli(["call", "POST", "/api/pause", "paused=true", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        self.assertTrue(json.loads(out)["paused"])

        rc, out, err = _run_cli(["call", "POST", "/api/pause", "paused=false", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        self.assertFalse(json.loads(out)["paused"])

        rc, out, err = _run_cli(
            ["call", "POST", "/api/scan", "start_text=433M", "end_text=434M", "step_hz=500000", "snr_db=10", "--url", self.base_url]
        )
        self.assertEqual(rc, 0, err)
        self.assertIn("stations", json.loads(out))

        rc, out, err = _run_cli(
            [
                "call",
                "POST",
                "/api/sentinel/control",
                "action=start",
                "watch_mode=monitor_span",
                "monitor_audio=false",
                "--url",
                self.base_url,
            ]
        )
        self.assertEqual(rc, 0, err)
        self.assertTrue(json.loads(out)["sentinel"]["running"])

        rc, out, err = _run_cli(["call", "POST", "/api/sentinel/control", "action=stop", "--url", self.base_url])
        self.assertEqual(rc, 0, err)
        self.assertFalse(json.loads(out)["sentinel"]["running"])

        # `./LiteSDR.sh info --url ...` queries the target daemon directly WITHOUT touching local USB
        with mock.patch("litesdr.sdr_device.open_sdr", side_effect=AssertionError("must not probe local USB when --url is given")):
            rc, out, err = _run_cli(["info", "--url", self.base_url])
            self.assertEqual(rc, 0, err)
            self.assertIn("Mock RTL-SDR V4", out)

            rc, out, err = _run_cli(["--url", self.base_url, "--json", "info"])
            self.assertEqual(rc, 0, err)
            info_json = json.loads(out)
            self.assertEqual(info_json["source"], "daemon")
            self.assertEqual(info_json["device"]["name"], "Mock RTL-SDR V4")


class HeadlessReliabilityAndWalTest(unittest.TestCase):
    def test_audio_stream_hub_packetization_backpressure_and_flush(self) -> None:
        hub = AudioStreamHub(packet_ms=20.0, max_queue_chunks=4)
        self.assertEqual(hub.packet_bytes, 1920)
        self.assertFalse(hub.has_listeners())

        hub.publish("live", np.ones(960, dtype=np.float32) * 0.5)

        src_l, q_live = hub.subscribe("live")
        src_s, q_sent = hub.subscribe("sentinel")
        self.assertEqual((src_l, src_s), ("live", "sentinel"))
        self.assertTrue(hub.has_listeners("live"))
        self.assertEqual(hub.listener_count(), 2)

        # Four 5 ms chunks coalesce cleanly into one exact 20 ms (1920 B) packet
        for _ in range(3):
            hub.publish("live", np.ones(240, dtype=np.float32) * 0.25)
        self.assertEqual(q_live.qsize(), 0)
        hub.publish("live", np.ones(240, dtype=np.float32) * 0.25)
        self.assertEqual(q_live.qsize(), 1)
        self.assertEqual(len(q_live.get_nowait() or b""), 1920)

        # Large 96 ms bursts slice into 20 ms packets with bounded drop-oldest backpressure
        for _ in range(3):
            hub.publish("live", np.ones(4608, dtype=np.float32) * 0.25)
        self.assertEqual(q_live.qsize(), 4)
        self.assertTrue(q_sent.empty())

        ep0 = hub.epoch
        ep1 = hub.flush("live")
        self.assertEqual(ep1, ep0 + 1)
        self.assertTrue(q_live.empty())

        hub.close_all()
        self.assertIsNone(q_live.get_nowait())
        self.assertIsNone(q_sent.get_nowait())
        self.assertEqual(hub.listener_count(), 0)

    def test_stateful_linear_resampler_phase_continuity_and_exact_rate(self) -> None:
        src_rate = 1_024_000.0 / 21.0
        dst_rate = 48_000.0
        tone_hz = 1_000.0
        n_total = int(round(src_rate * 0.5))
        t = np.arange(n_total, dtype=np.float64) / src_rate
        sig = np.sin(2.0 * np.pi * tone_hz * t).astype(np.float32)

        rs = StatefulLinearResampler()
        chunks = [rs.process(sig[i : i + 655], src_rate, dst_rate) for i in range(0, n_total, 655)]
        out = np.concatenate([c for c in chunks if c.size > 0])

        expected_n = int(round(n_total * dst_rate / src_rate))
        self.assertLessEqual(abs(out.size - expected_n), 2)
        t_out = np.arange(out.size, dtype=np.float64) / dst_rate
        ref = np.sin(2.0 * np.pi * tone_hz * t_out).astype(np.float32)
        self.assertLess(float(np.max(np.abs(out - ref))), 0.01)

    def test_patrol_sweep_empty_iq_stall_raises_sdr_error(self) -> None:
        class _StalledSDR(_FakeSDRDevice):
            def read_iq(self, num_samples: int) -> np.ndarray:
                return np.empty(0, dtype=np.complex64)

        dev = _StalledSDR()
        with self.assertRaises(SDRDeviceError):
            sweep_rf_band(dev, dev.get_info(), 430_000_000, 440_000_000, step_hz=25_000, fixed_snr_db=None)

    def test_session_recorder_writes_valid_sdrraw_footer_and_o1_ring_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rec = SessionRecorder(tmp)
            snap = {
                "center_hz": 100_000_000,
                "tuned_hz": 100_000_000,
                "vfo_offset_hz": 0.0,
                "sample_rate_hz": 960_000,
                "mode": "WFM",
                "bandwidth_hz": 200_000,
                "gain_db": None,
                "ai_denoise": False,
            }
            iq = np.ones(4096, dtype=np.complex64) * (0.25 + 0.1j)
            aud = np.zeros(4800, dtype=np.float32)

            # Verify O(1) pre-record byte counters stay exact across push & clear
            rec.configure(pre_record_enabled=True, iq_mode="full_span")
            rec.push_iq(iq, snap)
            rec.push_audio(aud)
            self.assertEqual(rec._iq_ring_bytes, 4096 * 2)
            self.assertEqual(rec._audio_ring_bytes, 4800 * 2)

            rec.configure(pre_record_enabled=False, iq_mode="full_span")
            self.assertEqual(rec._iq_ring_bytes, 0)
            self.assertEqual(rec._audio_ring_bytes, 0)

            rec.start_continuous(include_prerecord=False)
            for _ in range(5):
                rec.push_iq(iq, snap)
                rec.push_audio(aud)
            sess = rec.stop_continuous()
            self.assertIsNotNone(sess)
            self.assertTrue(os.path.isfile(sess["raw_path"]))
            self.assertTrue(os.path.isfile(sess["wav_path"]))
            footer = read_sdrraw_footer(sess["raw_path"])
            self.assertEqual(footer["iq_mode"], "full_span")
            self.assertGreaterEqual(len(footer["segments"]), 1)

    def test_offline_startup_auto_attaches_when_usb_plugged_in(self) -> None:
        """Starting offline (even without --autostart-sentinel) automatically attaches once USB appears."""
        with tempfile.TemporaryDirectory() as tmp:
            dev = _FakeSDRDevice()
            calls = {"n": 0}

            def _fake_open(**_kwargs):
                calls["n"] += 1
                if calls["n"] <= 2:
                    raise SDRDeviceError("No RTL-SDR plugged yet")
                return dev

            with mock.patch("litesdr.radio_engine.open_sdr", side_effect=_fake_open):
                engine = RadioEngine(
                    recordings_dir=os.path.join(tmp, "recordings"),
                    sentinel_dir=os.path.join(tmp, "sentinel_data"),
                    bookmarks_path=os.path.join(tmp, "bookmarks.json"),
                    settings_path=os.path.join(tmp, "settings.json"),
                    persist_settings=False,
                    autostart_sentinel=False,
                    auto_reconnect=True,
                    reconnect_backoff_sec=(0.04, 0.04),
                )
                try:
                    self.assertFalse(engine.start(allow_no_device=True))
                    self.assertTrue(engine.get_state(include_static=False)["reconnecting"])
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline and not engine.device_connected:
                        time.sleep(0.04)
                    st = engine.get_state(include_static=False)
                    self.assertTrue(st["device_connected"])
                    self.assertFalse(st["reconnecting"])
                    self.assertGreaterEqual(st["reconnect_count"], 1)
                    self.assertFalse(st["sentinel"]["running"])
                finally:
                    engine.stop()

    def test_usb_disconnect_auto_reconnect_and_sentinel_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first_dev = _FakeSDRDevice(fail_after_reads=2)
            second_dev = _FakeSDRDevice(fail_after_reads=None)
            open_calls = {"n": 0}

            def _fake_open(**_kwargs):
                open_calls["n"] += 1
                if open_calls["n"] == 1:
                    return first_dev
                if open_calls["n"] == 2:
                    raise SDRDeviceError("Transient USB re-enumeration")
                return second_dev

            with mock.patch("litesdr.radio_engine.open_sdr", side_effect=_fake_open):
                engine = RadioEngine(
                    recordings_dir=os.path.join(tmp, "recordings"),
                    sentinel_dir=os.path.join(tmp, "sentinel_data"),
                    bookmarks_path=os.path.join(tmp, "bookmarks.json"),
                    settings_path=os.path.join(tmp, "settings.json"),
                    persist_settings=False,
                    auto_reconnect=True,
                    reconnect_backoff_sec=(0.05, 0.05, 0.05),
                )
                sse_q = engine.subscribe()
                seen_conn_states: list[bool] = []
                try:
                    engine.sentinel.configure(watch_mode="monitor_span", monitor_audio=False)
                    self.assertTrue(engine.start(allow_no_device=False))
                    engine.sentinel.start()

                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        while True:
                            try:
                                fr = sse_q.get_nowait()
                            except Exception:
                                break
                            if isinstance(fr, dict) and "device_connected" in fr:
                                seen_conn_states.append(bool(fr["device_connected"]))
                        st = engine.get_state()
                        if st["reconnect_count"] >= 1 and st["device_connected"] and st["sentinel"]["running"]:
                            break
                        time.sleep(0.05)

                    st = engine.get_state()
                    self.assertGreaterEqual(st["reconnect_count"], 1)
                    self.assertTrue(st["device_connected"])
                    self.assertTrue(st["sentinel"]["running"])
                    self.assertIn(False, seen_conn_states)
                    self.assertIn(True, seen_conn_states)
                finally:
                    engine.unsubscribe(sse_q)
                    engine.stop()

    def test_sqlite_wal_mode_and_no_per_delete_vacuum(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ev_store = EventStore(os.path.join(tmp, "sentinel_data"))
            rec_store = RecordingStore(os.path.join(tmp, "recordings"))

            with ev_store._conn() as c:
                mode_ev = c.execute("PRAGMA journal_mode").fetchone()[0]
            with rec_store._conn() as c:
                mode_rec = c.execute("PRAGMA journal_mode").fetchone()[0]
            self.assertEqual(str(mode_ev).lower(), "wal")
            self.assertEqual(str(mode_rec).lower(), "wal")

            with mock.patch.object(ev_store, "_vacuum_locked") as m_ev_vac:
                ev_store.delete_event("nonexistent_id")
                m_ev_vac.assert_not_called()

            with mock.patch.object(rec_store, "_vacuum_locked") as m_rec_vac:
                rec_store.delete_session("nonexistent_sid")
                m_rec_vac.assert_not_called()


if __name__ == "__main__":
    unittest.main()
