"""End-to-end HTTP API & static asset smoke tests (hardware-free, isolated temp workspace)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from litesdr.radio_engine import RadioEngine
from litesdr.web_server import start_web_server


class WebApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.engine = RadioEngine(
            recordings_dir=os.path.join(cls._tmp.name, "recordings"),
            sentinel_dir=os.path.join(cls._tmp.name, "sentinel_data"),
            bookmarks_path=os.path.join(cls._tmp.name, "bookmarks.json"),
            settings_path=os.path.join(cls._tmp.name, "settings.json"),
            persist_settings=False,
        )
        cls.server, cls.port = start_web_server(cls.engine, host="127.0.0.1", port=18920)
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.engine.stop()
        cls._tmp.cleanup()

    def _get(self, path: str) -> tuple[int, str, bytes]:
        with urlopen(f"{self.base_url}{path}", timeout=5) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        req = Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_state_and_bandplan_payload(self) -> None:
        status, ctype, raw = self._get("/api/state")
        self.assertEqual(status, 200)
        self.assertIn("application/json", ctype)
        data = json.loads(raw.decode("utf-8"))
        self.assertFalse(data["device_connected"])
        self.assertEqual(data["audio_backend"], "web")
        self.assertEqual(data["audio_rate_hz"], 48_000)
        self.assertEqual(data["audio_channels"], 1)
        self.assertIn("bandplan", data)
        self.assertGreaterEqual(len(data["bandplan"]), 100)
        self.assertIn("bandplan_categories", data)
        self.assertEqual(data["sentinel"]["noise_filter_mode"], "balanced")

    def test_sentinel_noise_filter_control_and_validation(self) -> None:
        for mode in ("tag_only", "strict", "balanced"):
            code, res = self._post_json("/api/sentinel/control", {"action": "configure", "noise_filter_mode": mode})
            self.assertEqual(code, 200)
            self.assertEqual(res["sentinel"]["noise_filter_mode"], mode)

        code, err = self._post_json("/api/sentinel/control", {"action": "configure", "noise_filter_mode": "bogus"})
        self.assertEqual(code, 400)
        self.assertIn("error", err)

    def test_sentinel_manual_threshold_control_and_schema(self) -> None:
        code, res = self._post_json(
            "/api/sentinel/control",
            {
                "action": "configure",
                "threshold_mode": "manual",
                "manual_floor_db": -82.0,
                "manual_snr_db": 12.5,
                "manual_strong_snr_db": 18.0,
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(res["sentinel"]["threshold_mode"], "manual")
        self.assertEqual(res["sentinel"]["manual_floor_db"], -82.0)
        self.assertEqual(res["sentinel"]["manual_snr_db"], 12.5)
        self.assertEqual(res["sentinel"]["manual_strong_snr_db"], 18.0)
        analysis = res["sentinel"]["auto_analysis"]
        self.assertEqual(analysis["floor_db"], -82.0)
        self.assertEqual(analysis["auto_snr_db"], 12.5)
        self.assertEqual(analysis["strong_snr_db"], 18.0)

        code, res = self._post_json(
            "/api/sentinel/control",
            {"action": "configure", "manual_floor_db": -999, "manual_snr_db": 99, "manual_strong_snr_db": 5},
        )
        self.assertEqual(code, 200)
        self.assertEqual(res["sentinel"]["manual_floor_db"], -120.0)
        self.assertEqual(res["sentinel"]["manual_snr_db"], 30.0)
        self.assertEqual(res["sentinel"]["manual_strong_snr_db"], 30.0)

        code, err = self._post_json("/api/sentinel/control", {"action": "configure", "threshold_mode": "bogus"})
        self.assertEqual(code, 400)
        self.assertIn("error", err)
        code, err = self._post_json("/api/sentinel/control", {"action": "configure", "manual_floor_db": "bad"})
        self.assertEqual(code, 400)
        self.assertIn("error", err)

        _s, _ct, raw = self._get("/api/schema")
        schema = json.loads(raw.decode("utf-8"))
        self.assertIn("threshold_mode", schema["enums"])
        ctrl = next(ep for ep in schema["endpoints"] if ep["path"] == "/api/sentinel/control")
        self.assertIn("manual_floor_db", ctrl["body"])
        self.assertIn("manual_snr_db", ctrl["body"])
        self.assertIn("manual_strong_snr_db", ctrl["body"])

        code, res = self._post_json(
            "/api/sentinel/control",
            {
                "action": "configure",
                "threshold_mode": "auto",
                "manual_floor_db": -90.0,
                "manual_snr_db": 9.0,
                "manual_strong_snr_db": 14.0,
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(res["sentinel"]["threshold_mode"], "auto")

    def test_sentinel_recognition_filter_and_model_api(self) -> None:
        from unittest.mock import patch
        from litesdr.recognition_models import RecognitionModelManager

        # Speech recognition is a signal-filter level, never a trigger strategy.
        code, err = self._post_json("/api/sentinel/control", {"action": "configure", "strategy": "speech"})
        self.assertEqual(code, 400)
        self.assertIn("error", err)

        # Without sherpa-onnx + Silero VAD model, enabling speech filter is rejected clearly.
        with patch.object(RecognitionModelManager, "core_ready", return_value=False):
            code, err = self._post_json("/api/sentinel/control", {"action": "configure", "noise_filter_mode": "speech"})
        self.assertEqual(code, 400)
        self.assertIn("sherpa-onnx", err.get("error", "").lower())

        status, _ctype, raw = self._get("/api/sentinel/recognition/models")
        self.assertEqual(status, 200)
        rec = json.loads(raw.decode("utf-8"))["recognition"]
        self.assertEqual([m["id"] for m in rec["models"]], ["silero_vad"])
        self.assertIn("install_cmd", rec)
        self.assertIn("core_ready", rec)

        # Schema documents concrete recognition config keys for self-describing clients.
        sc_status, _sc_ctype, sc_raw = self._get("/api/schema")
        self.assertEqual(sc_status, 200)
        sc = json.loads(sc_raw.decode("utf-8"))
        ctrl_ep = next(ep for ep in sc["endpoints"] if ep["path"] == "/api/sentinel/control")
        self.assertIsInstance(ctrl_ep["body"]["recognition"], dict)
        self.assertIn("min_vad_sec", ctrl_ep["body"]["recognition"])
        self.assertNotIn("asr_enabled", ctrl_ep["body"]["recognition"])

        # Passing {"model": null} to download falls back to "all" (not "None").
        with patch.object(RecognitionModelManager, "missing_deps", return_value=["sherpa-onnx"]):
            code, err = self._post_json("/api/sentinel/recognition/models/download", {"model": None})
        self.assertEqual(code, 400)
        self.assertNotIn("None", err.get("error", ""))
        self.assertIn("sherpa-onnx", err.get("error", "").lower())

        with patch.object(RecognitionModelManager, "core_ready", return_value=True):
            try:
                code, res = self._post_json(
                    "/api/sentinel/control",
                    {
                        "action": "configure",
                        "noise_filter_mode": "speech",
                        "recognition": {"min_vad_sec": 0.5, "suppress_threshold": 3},
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(res["sentinel"]["noise_filter_mode"], "speech")
                self.assertEqual(res["sentinel"]["noise_filter_label"], "组合语音识别")
                self.assertAlmostEqual(res["sentinel"]["recognition"]["min_vad_sec"], 0.5)
                self.assertEqual(res["sentinel"]["recognition"]["suppress_threshold"], 3)
                code, err = self._post_json(
                    "/api/sentinel/control", {"action": "configure", "recognition": {"asr_enabled": True}}
                )
                self.assertEqual(code, 400)
            finally:
                # Restore defaults for other tests sharing this engine.
                code, res = self._post_json(
                    "/api/sentinel/control",
                    {
                        "action": "configure",
                        "noise_filter_mode": "balanced",
                        "recognition": {"min_vad_sec": 0.8, "suppress_threshold": 2},
                    },
                )
                self.assertEqual(code, 200)

    def test_paginated_events_ignores_and_recordings_api(self) -> None:
        es = self.engine.sentinel.store
        rs = self.engine.session_recorder.store
        es.clear_events()
        es.clear_ignores()
        rs.clear_sessions()
        try:
            for i in range(5):
                iq_name = f"iq_20261206_12000{i}_438500k.sigmf-data"
                meta_name = f"iq_20261206_12000{i}_438500k.sigmf-meta"
                with open(os.path.join(es.raw_dir, iq_name), "wb") as f:
                    f.write(b"\x00" * 8)
                with open(os.path.join(es.raw_dir, meta_name), "w", encoding="utf-8") as f:
                    f.write("{}")
                es.add_capture(
                    created_at=f"2026-12-06 12:00:0{i}", ended_at=f"2026-12-06 12:00:1{i}",
                    freq_hz=438_500_000 + i * 1000, sample_rate_hz=48_000, duration_sec=1.0,
                    peak_db=-40.0, noise_floor_db=-90.0, snr_db=50.0, occupied_bw_hz=10_000,
                    end_reason="signal_ended", iq_file=iq_name, meta_file=meta_name,
                    file_size_bytes=8, telemetry={},
                )
                es.add_ignore(100_000_000 * (i + 1), tolerance_hz=1_000, reason=f"ign{i}")
                wav_name = f"rec_20261206_12000{i}.wav"
                raw_name = f"rec_20261206_12000{i}.sdrraw"
                with open(os.path.join(rs.recordings_dir, wav_name), "wb") as f:
                    f.write(b"RIFF0000WAVE")
                with open(os.path.join(rs.recordings_dir, raw_name), "wb") as f:
                    f.write(b"LSDRRAW1" + b"\x00" * 16)
                rs.add_session(
                    {
                        "created_at": f"2026-12-06 12:00:0{i}", "ended_at": f"2026-12-06 12:00:1{i}",
                        "trigger_type": "continuous", "iq_mode": "full_span", "iq_format": "cu8",
                        "duration_sec": 1.0, "wav_file": wav_name, "raw_file": raw_name,
                        "segments": [{"tuned_hz": 100_000_000, "center_hz": 100_000_000, "sample_rate_hz": 2_400_000, "mode": "WFM"}],
                    },
                    wav_bytes=12, raw_bytes=24,
                )

            _ds, _dct, draw = self._get("/api/sentinel/events?compact=1")
            ev_default = json.loads(draw.decode("utf-8"))
            self.assertEqual(ev_default["limit"], 10)
            self.assertEqual(len(ev_default["events"]), 5)

            status, _ct, raw = self._get("/api/sentinel/events?limit=2&offset=0&compact=1")
            self.assertEqual(status, 200)
            ev0 = json.loads(raw.decode("utf-8"))
            self.assertEqual((ev0["total"], ev0["limit"], ev0["offset"], ev0["has_more"]), (5, 2, 0, True))
            self.assertEqual(len(ev0["events"]), 2)
            self.assertIn("sentinel", ev0)
            self.assertEqual(ev0["sentinel"]["ignore_count"], 5)
            self.assertNotIn("ignores", ev0["sentinel"])
            _s, _ct, raw1 = self._get("/api/sentinel/events?limit=2&offset=2&compact=1")
            ev1 = json.loads(raw1.decode("utf-8"))
            self.assertEqual([e["id"] for e in ev0["events"] + ev1["events"]], [
                "iq_20261206_120004_438500k", "iq_20261206_120003_438500k",
                "iq_20261206_120002_438500k", "iq_20261206_120001_438500k",
            ])

            status, _ct, raw = self._get("/api/sentinel/ignores?limit=2&offset=2")
            self.assertEqual(status, 200)
            ig = json.loads(raw.decode("utf-8"))
            self.assertEqual((ig["total"], ig["limit"], ig["offset"], ig["has_more"]), (5, 2, 2, True))
            self.assertEqual([x["freq_hz"] for x in ig["ignores"]], [300_000_000, 400_000_000])
            _s, _ct, raw = self._get("/api/sentinel/ignores?limit=2&offset=4")
            self.assertFalse(json.loads(raw.decode("utf-8"))["has_more"])

            status, _ct, raw = self._get("/api/recordings?limit=2&offset=2")
            self.assertEqual(status, 200)
            rec = json.loads(raw.decode("utf-8"))
            self.assertEqual((rec["total"], rec["limit"], rec["offset"], rec["has_more"]), (5, 2, 2, True))
            self.assertEqual([s["display_no"] for s in rec["sessions"]], [3, 2])
            self.assertIn("rec_status", rec)

            _s, _ct, raw = self._get("/api/state?compact=1")
            st_sent = json.loads(raw.decode("utf-8"))["sentinel"]
            self.assertEqual(st_sent["ignore_count"], 5)
            self.assertNotIn("ignores", st_sent)

            for bad in ("/api/sentinel/events?limit=0", "/api/sentinel/events?limit=201", "/api/sentinel/events?offset=-1", "/api/sentinel/ignores?limit=x", "/api/recordings?offset=-5"):
                with self.subTest(bad=bad):
                    with self.assertRaises(HTTPError) as ctx:
                        self._get(bad)
                    self.assertEqual(ctx.exception.code, 400)

            code, res = self._post_json("/api/sentinel/events", {"action": "unignore", "id": ig["ignores"][0]["id"]})
            self.assertEqual(code, 200)
            self.assertEqual(res["total"], 5)
            self.assertIn("has_more", res)
            self.assertIn("limit", res)
            self.assertEqual(res["sentinel"]["ignore_count"], 4)

            _s, _ct, raw = self._get("/api/schema")
            schema = json.loads(raw.decode("utf-8"))
            self.assertTrue(any(ep["path"] == "/api/sentinel/ignores" for ep in schema["endpoints"]))
            self.assertTrue(any("limit (1..200" in n for n in schema["notes"]))
        finally:
            es.clear_events()
            es.clear_ignores()
            rs.clear_sessions()

    def test_ui_settings_and_removed_legacy_record_endpoint(self) -> None:
        code, res = self._post_json("/api/settings/ui", {"bandplan_enabled": False})
        self.assertEqual(code, 200)
        self.assertIn("ui_settings", res)

        # Legacy /api/record and removed host-audio presence endpoints must return 404
        for dead_ep in ("/api/record", "/api/ui/page", "/api/ui/disconnect"):
            code, err = self._post_json(dead_ep, {"action": "toggle"})
            self.assertEqual(code, 404, dead_ep)
            self.assertIn("error", err)

    def test_static_frontend_assets_served(self) -> None:
        assets = [
            "/",
            "/styles.css",
            "/js/main.js",
            "/js/audio.js",
            "/js/pcm_worklet.js",
            "/js/live.js",
            "/js/live_canvas.js",
            "/js/sentinel.js",
            "/js/replay.js",
            "/js/format.js",
            "/js/state.js",
        ]
        for path in assets:
            with self.subTest(path=path):
                status, _ct, body = self._get(path)
                self.assertEqual(status, 200)
                self.assertGreater(len(body), 50)


if __name__ == "__main__":
    unittest.main()
