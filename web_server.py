"""Zero-dependency lightweight HTTP + SSE server for the Web SDR UI,
with HTTP Range (206 Partial Content) audio seeking support for instant session replay.
"""

from __future__ import annotations

import json
import os
import queue
import re
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, unquote, urlparse

from bookmarks import parse_frequency
from radio_engine import AIModelUnavailableError, ManualModeConflictError, RadioEngine

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
MAX_JSON_BODY_BYTES = 2 * 1024 * 1024

_STATIC_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".ico": "image/x-icon",
    ".png": "image/png",
}

_SENTINEL_CFG_KEYS = (
    "watch_mode",
    "strategy",
    "noise_filter_mode",
    "monitor_audio",
    "monitor_mode",
    "bands",
    "hangover_sec",
    "max_record_sec",
    "cooldown_sec",
)


def _safe_resolve_under(base_dir: str, rel_path: str) -> str | None:
    """Resolve `rel_path` strictly inside `base_dir`, preventing path traversal."""
    root = os.path.realpath(base_dir)
    full = os.path.realpath(os.path.join(root, rel_path.lstrip("/")))
    try:
        if os.path.commonpath([root, full]) != root:
            return None
    except ValueError:
        return None
    return full if os.path.isfile(full) else None


def _sanitize_download_name(raw_name: str, fallback: str) -> str:
    """Sanitize a client-suggested download filename for safe Content-Disposition use."""
    base = os.path.basename(str(raw_name or "").strip())
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return clean or fallback


def _parse_freq_arg(
    body: dict[str, Any],
    text_key: str,
    hz_key: str,
    *,
    required: bool = True,
) -> Optional[int]:
    """Parse frequency from a human text field or integer Hz field in a JSON request body."""
    if body.get(text_key):
        return parse_frequency(str(body[text_key]))
    if body.get(hz_key) is not None:
        return int(body[hz_key])
    if required:
        raise ValueError(f"Missing required frequency field ({text_key} or {hz_key})")
    return None


class _SDRHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls, engine: RadioEngine):
        self.engine = engine
        super().__init__(server_address, handler_cls)

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError)):
            return
        super().handle_error(request, client_address)


class _SDRRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def handle(self) -> None:
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError):
            pass

    def log_message(self, format: str, *args: Any) -> None:
        pass

    @property
    def engine(self) -> RadioEngine:
        return self.server.engine  # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    # Response & Streaming Primitives
    # ------------------------------------------------------------------
    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        if length > MAX_JSON_BODY_BYTES:
            raise ValueError("Request body too large")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, rel_path: str) -> None:
        if rel_path in ("", "/"):
            rel_path = "index.html"
        full = _safe_resolve_under(WEB_DIR, rel_path)
        if full is None:
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return
        ext = os.path.splitext(full)[1].lower()
        ctype = _STATIC_CONTENT_TYPES.get(ext, "application/octet-stream")
        with open(full, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _serve_sse(self, qs: dict[str, list[str]]) -> None:
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        q = self.engine.subscribe()
        client_id = (qs.get("client_id") or [f"sse_{id(q)}"])[0]
        page = (qs.get("page") or ["live"])[0]
        self.engine.register_web_client(client_id, page)
        try:
            while True:
                try:
                    frame = q.get(timeout=2.0)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    continue
                if frame is None:
                    break
                msg = f"data: {json.dumps(frame, separators=(',', ':'))}\n\n".encode("utf-8")
                self.wfile.write(msg)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            self.engine.unregister_web_client(client_id)
            self.engine.unsubscribe(q)

    def _serve_file_from_dir(
        self,
        base_dir: str,
        filename: str,
        default_ctype: str,
        download: bool = False,
        download_name: Optional[str] = None,
    ) -> None:
        safe = os.path.basename(unquote(filename))
        full = _safe_resolve_under(base_dir, safe)
        if full is None:
            self.send_error(HTTPStatus.NOT_FOUND, "File Not Found")
            return

        if safe.endswith(".wav"):
            ctype = "audio/wav"
        elif safe.endswith(".sigmf-meta") or safe.endswith(".json"):
            ctype = "application/json; charset=utf-8"
        else:
            ctype = default_ctype

        size = os.path.getsize(full)
        range_hdr = self.headers.get("Range")
        start = 0
        end = size - 1
        partial = False
        if range_hdr and range_hdr.startswith("bytes=") and size > 0:
            try:
                spec = range_hdr[len("bytes=") :].split(",")[0].strip()
                s_str, e_str = spec.split("-", 1)
                if s_str:
                    start = int(s_str)
                    end = int(e_str) if e_str else size - 1
                else:
                    suffix = int(e_str)
                    if suffix <= 0:
                        raise ValueError("empty suffix")
                    start = max(0, size - suffix)
                    end = size - 1
                if start < 0 or start >= size or end < start:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, size - 1)
                partial = True
            except Exception:
                start, end, partial = 0, size - 1, False

        length = max(0, end - start + 1) if size > 0 else 0
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        if download:
            disp_name = _sanitize_download_name(download_name, safe) if download_name else safe
            self.send_header("Content-Disposition", f'attachment; filename="{disp_name}"')
        self.end_headers()

        if length == 0:
            return
        with open(full, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(262144, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    break
                remaining -= len(chunk)

    # ------------------------------------------------------------------
    # GET Route Handlers
    # ------------------------------------------------------------------
    def _get_state(self, _qs: dict[str, list[str]]) -> None:
        self._send_json(self.engine.get_state())

    def _get_ai_status(self, _qs: dict[str, list[str]]) -> None:
        self._send_json({"ai": self.engine.ai.get_status(), "sentinel": self.engine.sentinel.get_status()})

    def _get_ai_models(self, _qs: dict[str, list[str]]) -> None:
        self._send_json({"ai": self.engine.ai.get_status()})

    def _get_sentinel_events(self, qs: dict[str, list[str]]) -> None:
        limit = int(qs.get("limit", ["80"])[0])
        self._send_json(
            {
                "events": self.engine.sentinel.store.list_events(limit=limit),
                "sentinel": self.engine.sentinel.get_status(),
            }
        )

    def _get_recordings(self, qs: dict[str, list[str]]) -> None:
        limit = int(qs.get("limit", ["80"])[0])
        self._send_json(
            {
                "sessions": self.engine.session_recorder.store.list_sessions(limit=limit),
                "rec_status": self.engine.session_recorder.get_status(),
            }
        )

    def _get_recording_spectrogram(self, qs: dict[str, list[str]]) -> None:
        sid = str((qs.get("id") or [""])[0]).strip()
        if not sid:
            raise ValueError("Missing session id")
        t0 = float(qs["t0"][0]) if "t0" in qs else None
        t1 = float(qs["t1"][0]) if "t1" in qs else None
        f0 = float(qs["f0"][0]) if "f0" in qs else None
        f1 = float(qs["f1"][0]) if "f1" in qs else None
        w = int(qs.get("w", ["960"])[0])
        h = int(qs.get("h", ["320"])[0])
        self._send_json(
            self.engine.session_recorder.render_viewport_spectrogram(
                session_id=sid,
                t_start=t0,
                t_end=t1,
                f_start=f0,
                f_end=f1,
                width=w,
                height=h,
            )
        )

    def _try_serve_api_prefix(self, path: str, qs: dict[str, list[str]]) -> bool:
        file_prefixes = (
            ("/api/recordings/file/", self.engine.recordings_dir, "application/octet-stream", None),
            ("/api/recordings/preview/", self.engine.session_recorder.store.previews_dir, "audio/wav", False),
            ("/api/clips/", self.engine.sentinel.store.clips_dir, "audio/wav", False),
            ("/api/raw/", self.engine.sentinel.store.raw_dir, "application/octet-stream", True),
        )
        want_dl = (qs.get("download") or [""])[0].lower() in ("1", "true", "yes")
        dl_name = (qs.get("filename") or [""])[0] if want_dl else None
        for prefix, base_dir, ctype, force_dl in file_prefixes:
            if path.startswith(prefix):
                fn = path[len(prefix) :]
                dl = True if want_dl else ((not unquote(fn).endswith(".wav")) if force_dl is None else force_dl)
                self._serve_file_from_dir(base_dir, fn, ctype, download=dl, download_name=dl_name)
                return True

        if path.startswith("/api/recordings/"):
            sid_str = unquote(path[len("/api/recordings/") :]).strip("/")
            if sid_str and "/" not in sid_str:
                sess = self.engine.session_recorder.store.get_session(sid_str, include_waterfall=True)
                if not sess:
                    self._send_json({"error": "Session not found"}, status=404)
                else:
                    self._send_json({"session": sess})
                return True
        return False

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/stream":
            self._serve_sse(qs)
            return

        try:
            handler = _GET_ROUTES.get(path)
            if handler is not None:
                handler(self, qs)
                return

            if self._try_serve_api_prefix(path, qs):
                return

            self._serve_static(path)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            try:
                self._send_json({"error": str(exc)}, status=400)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

    # ------------------------------------------------------------------
    # POST Route Handlers
    # ------------------------------------------------------------------
    def _post_pause(self, body: dict[str, Any]) -> None:
        want = bool(body["paused"]) if "paused" in body else (not self.engine.paused)
        self._send_json(self.engine.set_paused(want))

    def _post_tune(self, body: dict[str, Any]) -> None:
        freq_hz = _parse_freq_arg(body, "text", "freq_hz")
        assert freq_hz is not None
        self._send_json(
            self.engine.tune(freq_hz, recenter=bool(body.get("recenter", False)), tune_mode=body.get("tune_mode"))
        )

    def _post_center(self, body: dict[str, Any]) -> None:
        self._send_json(
            self.engine.set_center_freq(
                int(body["center_hz"]),
                keep_vfo=bool(body.get("keep_vfo", True)),
                keep_relative_vfo=bool(body.get("keep_relative_vfo", False)),
            )
        )

    def _post_mode(self, body: dict[str, Any]) -> None:
        self._send_json(self.engine.set_mode(str(body["mode"]), bandwidth_hz=body.get("bandwidth_hz")))

    def _post_bandwidth(self, body: dict[str, Any]) -> None:
        self._send_json(self.engine.set_bandwidth(int(body["bandwidth_hz"])))

    def _post_bandwidth_auto(self, _body: dict[str, Any]) -> None:
        self._send_json(self.engine.auto_tune_bandwidth())

    def _post_audio(self, body: dict[str, Any]) -> None:
        kwargs = {k: body[k] for k in ("volume", "muted", "squelch_db") if k in body}
        self._send_json(self.engine.set_audio(**kwargs))

    def _post_ai_denoise(self, body: dict[str, Any]) -> None:
        self._send_json(
            self.engine.set_ai_denoise(
                enabled=body.get("enabled"),
                strength=body.get("strength"),
                profile=body.get("profile"),
            )
        )

    def _post_ai_download(self, body: dict[str, Any]) -> None:
        self._send_json({"ai": self.engine.ai.start_download(model_id=str(body.get("model", "all")))})

    def _post_hw_reconnect(self, _body: dict[str, Any]) -> None:
        self._send_json(self.engine.reconnect_device())

    def _post_hardware(self, body: dict[str, Any]) -> None:
        keys = ("sample_rate_hz", "gain_db", "if_bandwidth_hz", "ppm", "step_hz", "tune_mode", "fft_size")
        self._send_json(self.engine.set_hardware(**{k: body[k] for k in keys if k in body}))

    def _post_recording_config(self, body: dict[str, Any]) -> None:
        self._send_json(
            self.engine.configure_recording(
                pre_record_enabled=body.get("pre_record_enabled"),
                pre_record_sec=body.get("pre_record_sec"),
                iq_mode=body.get("iq_mode"),
                iq_bandwidth_hz=body.get("iq_bandwidth_hz"),
            )
        )

    def _post_recording_action(self, body: dict[str, Any]) -> None:
        action = str(body.get("action", ""))
        if action == "save_prerecord":
            sess = self.engine.save_prerecord_session()
            self._send_json({"session": sess, "state": self.engine.get_state()})
        elif action == "start_continuous":
            st = self.engine.start_continuous_recording(include_prerecord=bool(body.get("include_prerecord", True)))
            self._send_json({"state": st})
        elif action == "stop_continuous":
            sess = self.engine.stop_continuous_recording()
            self._send_json({"session": sess, "state": self.engine.get_state()})
        else:
            raise ValueError(f"Unknown recording action: {action}")

    def _post_recordings_delete(self, body: dict[str, Any]) -> None:
        store = self.engine.session_recorder.store
        if str(body.get("action", "delete")) == "clear":
            store.clear_sessions()
        else:
            store.delete_session(str(body["id"]))
        self._send_json(
            {
                "sessions": store.list_sessions(),
                "rec_status": self.engine.session_recorder.get_status(),
            }
        )

    def _post_recordings_redemod(self, body: dict[str, Any]) -> None:
        res = self.engine.session_recorder.redemodulate_slice(
            session_id=str(body["id"]),
            t_start=float(body.get("t_start", 0.0)),
            t_end=float(body.get("t_end", 10.0)),
            target_freq_hz=int(body["freq_hz"]) if body.get("freq_hz") is not None else None,
            mode=str(body.get("mode", "NFM")),
            bandwidth_hz=int(body["bandwidth_hz"]) if body.get("bandwidth_hz") is not None else None,
            denoise=bool(body.get("denoise", False)),
            denoise_profile=str(body.get("denoise_profile", self.engine.ai_denoise_profile)),
            denoise_strength=float(body.get("denoise_strength", self.engine.ai_denoise_strength)),
            ai=self.engine.ai,
        )
        self._send_json(res)

    def _post_ui_page(self, body: dict[str, Any]) -> None:
        cid = str(body.get("client_id", ""))
        page = str(body.get("page", "live"))
        if cid:
            self.engine.set_web_client_page(cid, page)
        self._send_json({"ok": True, "page": page})

    def _post_ui_disconnect(self, body: dict[str, Any]) -> None:
        cid = str(body.get("client_id", ""))
        if cid:
            self.engine.unregister_web_client(cid)
        self._send_json({"ok": True})

    def _post_ui_settings(self, body: dict[str, Any]) -> None:
        self._send_json({"ui_settings": self.engine.update_ui_settings(body if isinstance(body, dict) else {})})

    def _post_settings_reset(self, _body: dict[str, Any]) -> None:
        self._send_json(self.engine.reset_all_settings())

    def _post_sentinel_control(self, body: dict[str, Any]) -> None:
        action = str(body.get("action", "status"))
        if action in ("configure", "start") and any(k in body for k in _SENTINEL_CFG_KEYS):
            self.engine.sentinel.configure(
                watch_mode=body.get("watch_mode"),
                strategy=body.get("strategy"),
                noise_filter_mode=body.get("noise_filter_mode"),
                monitor_audio=body.get("monitor_audio"),
                monitor_mode=body.get("monitor_mode"),
                bands=body.get("bands"),
                hangover_sec=body.get("hangover_sec"),
                max_record_sec=body.get("max_record_sec"),
                cooldown_sec=body.get("cooldown_sec"),
            )
        if action == "start":
            st = self.engine.sentinel.start()
        elif action == "stop":
            st = self.engine.sentinel.stop(restore_manual=bool(body.get("restore_manual", True)))
        elif action == "skip":
            st = self.engine.sentinel.skip_current(add_ignore=bool(body.get("ignore", False)))
        elif action == "reset_baseline":
            st = self.engine.sentinel.reset_baseline()
        elif action == "add_band":
            start_hz = _parse_freq_arg(body, "start_text", "start_hz")
            end_hz = _parse_freq_arg(body, "end_text", "end_hz")
            assert start_hz is not None and end_hz is not None
            step_raw = body.get("step_text") or body.get("step_hz") or 25_000
            step_hz = parse_frequency(str(step_raw)) if isinstance(step_raw, str) else int(step_raw)
            st = self.engine.sentinel.add_custom_band(
                start_hz=start_hz,
                end_hz=end_hz,
                step_hz=step_hz,
                label=str(body.get("label", "")),
                enabled=bool(body.get("enabled", True)),
            )
        elif action == "remove_band":
            st = self.engine.sentinel.remove_band(str(body["id"]))
        else:
            st = self.engine.sentinel.get_status()
        self._send_json({"sentinel": st, "state": self.engine.get_state()})

    def _post_sentinel_preview(self, body: dict[str, Any]) -> None:
        res = self.engine.sentinel.demodulate_capture_preview(
            ev_id=str(body["id"]),
            mode=str(body.get("mode", "NFM")),
            bandwidth_hz=body.get("bandwidth_hz"),
            denoise=bool(body.get("denoise", False)),
            denoise_profile=str(body.get("denoise_profile", self.engine.ai_denoise_profile)),
            denoise_strength=float(body.get("denoise_strength", self.engine.ai_denoise_strength)),
        )
        self._send_json(res)

    def _post_sentinel_events(self, body: dict[str, Any]) -> None:
        action = str(body.get("action", ""))
        store = self.engine.sentinel.store
        if action == "delete":
            store.delete_event(str(body["id"]))
        elif action == "clear":
            store.clear_events()
        elif action == "ignore":
            f_hz = _parse_freq_arg(body, "freq_text", "freq_hz")
            assert f_hz is not None
            store.add_ignore(
                freq_hz=f_hz,
                tolerance_hz=int(body.get("tolerance_hz", 25_000)),
                reason=str(body.get("reason", "手动标记噪音")),
                source="manual",
            )
            if body.get("ev_id"):
                store.delete_event(str(body["ev_id"]))
        elif action == "clear_ignores":
            store.clear_ignores()
        elif action == "update_ignore":
            f_hz = _parse_freq_arg(body, "freq_text", "freq_hz", required=False)
            store.update_ignore(
                ig_id=int(body["id"]),
                freq_hz=f_hz,
                tolerance_hz=int(body["tolerance_hz"]) if body.get("tolerance_hz") is not None else None,
                reason=body.get("reason"),
                enabled=body.get("enabled"),
            )
        elif action == "unignore":
            store.remove_ignore(int(body["id"]))
        self._send_json({"events": store.list_events(), "sentinel": self.engine.sentinel.get_status()})

    def _post_record(self, body: dict[str, Any]) -> None:
        self._send_json(self.engine.toggle_recording(action=str(body.get("action", "toggle"))))

    def _post_scan(self, body: dict[str, Any]) -> None:
        start_hz = _parse_freq_arg(body, "start_text", "start_hz")
        end_hz = _parse_freq_arg(body, "end_text", "end_hz")
        assert start_hz is not None and end_hz is not None
        stations = self.engine.scan_band(
            start_hz, end_hz, step_hz=int(body.get("step_hz", 100_000)), snr_db=float(body.get("snr_db", 8.0))
        )
        self._send_json({"stations": stations, "count": len(stations)})

    def _post_bookmarks(self, body: dict[str, Any]) -> None:
        action = str(body.get("action", "add"))
        if action == "add":
            bms = self.engine.bookmarks.add(
                name=str(body.get("name", "")),
                freq_hz=int(body.get("freq_hz", self.engine.tuned_freq_hz)),
                mode=str(body.get("mode", self.engine.demod.mode)),
                bandwidth_hz=body.get("bandwidth_hz", self.engine.demod.bandwidth_hz),
            )
        elif action == "delete":
            bms = self.engine.bookmarks.delete(int(body["index"]))
        else:
            raise ValueError(f"Unknown bookmark action: {action}")
        self._send_json({"bookmarks": bms})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json()
            handler = _POST_ROUTES.get(path)
            if handler is None:
                self._send_json({"error": f"Unknown endpoint: {path}"}, status=404)
                return
            handler(self, body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except ManualModeConflictError as exc:
            self._send_json({"error": str(exc), "code": "SENTINEL_ACTIVE"}, status=409)
        except AIModelUnavailableError as exc:
            self._send_json({"error": str(exc), "code": exc.code, "ai": self.engine.ai.get_status()}, status=400)
        except Exception as exc:
            try:
                self._send_json({"error": str(exc)}, status=400)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return


_GET_ROUTES: dict[str, Callable[[_SDRRequestHandler, dict[str, list[str]]], None]] = {
    "/api/state": _SDRRequestHandler._get_state,
    "/api/ai/status": _SDRRequestHandler._get_ai_status,
    "/api/ai/models": _SDRRequestHandler._get_ai_models,
    "/api/sentinel/events": _SDRRequestHandler._get_sentinel_events,
    "/api/recordings": _SDRRequestHandler._get_recordings,
    "/api/recordings/spectrogram": _SDRRequestHandler._get_recording_spectrogram,
}

_POST_ROUTES: dict[str, Callable[[_SDRRequestHandler, dict[str, Any]], None]] = {
    "/api/pause": _SDRRequestHandler._post_pause,
    "/api/tune": _SDRRequestHandler._post_tune,
    "/api/center": _SDRRequestHandler._post_center,
    "/api/mode": _SDRRequestHandler._post_mode,
    "/api/bandwidth": _SDRRequestHandler._post_bandwidth,
    "/api/bandwidth/auto": _SDRRequestHandler._post_bandwidth_auto,
    "/api/audio": _SDRRequestHandler._post_audio,
    "/api/ai/denoise": _SDRRequestHandler._post_ai_denoise,
    "/api/ai/models/download": _SDRRequestHandler._post_ai_download,
    "/api/hardware/reconnect": _SDRRequestHandler._post_hw_reconnect,
    "/api/hardware": _SDRRequestHandler._post_hardware,
    "/api/recording/config": _SDRRequestHandler._post_recording_config,
    "/api/recording/action": _SDRRequestHandler._post_recording_action,
    "/api/recordings/delete": _SDRRequestHandler._post_recordings_delete,
    "/api/recordings/redemod": _SDRRequestHandler._post_recordings_redemod,
    "/api/ui/page": _SDRRequestHandler._post_ui_page,
    "/api/ui/disconnect": _SDRRequestHandler._post_ui_disconnect,
    "/api/settings/ui": _SDRRequestHandler._post_ui_settings,
    "/api/settings/reset": _SDRRequestHandler._post_settings_reset,
    "/api/sentinel/control": _SDRRequestHandler._post_sentinel_control,
    "/api/sentinel/preview": _SDRRequestHandler._post_sentinel_preview,
    "/api/sentinel/events": _SDRRequestHandler._post_sentinel_events,
    "/api/record": _SDRRequestHandler._post_record,
    "/api/scan": _SDRRequestHandler._post_scan,
    "/api/bookmarks": _SDRRequestHandler._post_bookmarks,
}


def start_web_server(engine: RadioEngine, host: str = "127.0.0.1", port: int = 8080) -> tuple[_SDRHTTPServer, int]:
    chosen_port = int(port)
    for attempt in range(20):
        try:
            srv = _SDRHTTPServer((host, chosen_port + attempt), _SDRRequestHandler, engine)
            t = threading.Thread(target=srv.serve_forever, name="web-http", daemon=True)
            t.start()
            return srv, chosen_port + attempt
        except OSError:
            continue
    raise OSError(f"Cannot bind web server on {host}:{port}..{port + 19}")
