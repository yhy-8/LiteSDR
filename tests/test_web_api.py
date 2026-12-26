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
