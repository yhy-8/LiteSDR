"""Zero-dependency lightweight HTTP + SSE server for the Web SDR UI,
with HTTP Range (206 Partial Content) audio seeking support for instant session replay.
"""

from __future__ import annotations

import json
import os
import queue
import re
import select
import socket
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, unquote, urlparse

from . import PROJECT_ROOT
from .bookmarks import parse_frequency
from .dsp import MODES, SpectrumAnalyzer
from .gpu_ai import DENOISE_PROFILES
from .radio_engine import AIModelUnavailableError, ManualModeConflictError, RadioEngine
from .sentinel import VALID_MONITOR_MODES, VALID_NOISE_FILTER_MODES, VALID_STRATEGIES

WEB_DIR = os.path.join(PROJECT_ROOT, "web")
MAX_JSON_BODY_BYTES = 2 * 1024 * 1024
PAGE_SIZE_DEFAULT = 10
PAGE_SIZE_MAX = 200

def _parse_page_params(qs: dict[str, list[str]]) -> tuple[int, int]:
    """Parse validated limit/offset pagination query parameters."""
    def _int_param(name: str, default: int) -> int:
        vals = qs.get(name)
        raw = vals[0] if vals else str(default)
        try:
            return int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer") from exc

    limit = _int_param("limit", PAGE_SIZE_DEFAULT)
    offset = _int_param("offset", 0)
    if not 1 <= limit <= PAGE_SIZE_MAX:
        raise ValueError(f"limit must be between 1 and {PAGE_SIZE_MAX}")
    if offset < 0:
        raise ValueError("offset must be >= 0")
    return limit, offset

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
    "threshold_mode",
    "manual_floor_db",
    "manual_snr_db",
    "manual_strong_snr_db",
    "bands",
    "hangover_sec",
    "max_record_sec",
    "cooldown_sec",
    "recognition",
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


def build_api_schema() -> dict[str, Any]:
    """Build a compact, self-describing API contract directly from live server definitions."""
    return {
        "service": "LiteSDR",
        "cli": {
            "status": "./LiteSDR.sh status",
            "schema": "./LiteSDR.sh schema",
            "call": "./LiteSDR.sh call [GET|POST] <path> [key=val ...] [--data JSON]",
            "info": "./LiteSDR.sh info --json",
        },
        "notes": [
            "GET /api/state?compact=1 and GET /api/sentinel/events?compact=1 omit bulky static/waveform arrays (recommended for Agents).",
            "Frequencies accept integer Hz (freq_hz/start_hz/end_hz) or human text (text/start_text/end_text, e.g. '433.92M', '98.5').",
            "Sentinel and manual tuner controls are mutually exclusive (returns HTTP 409 code=SENTINEL_ACTIVE while sentinel runs).",
            "Event & session payloads include absolute local file paths (iq_path/meta_path/wav_path/raw_path/preview.file_path).",
            "Paginated list endpoints (/api/sentinel/events, /api/sentinel/ignores, /api/recordings) accept limit (1..200, default 10) and offset (>=0) and return total/limit/offset/has_more.",
        ],
        "enums": {
            "mode": list(MODES),
            "monitor_mode": list(VALID_MONITOR_MODES),
            "watch_mode": ["patrol", "monitor_span", "bookmarks"],
            "strategy": list(VALID_STRATEGIES),
            "noise_filter_mode": list(VALID_NOISE_FILTER_MODES),
            "threshold_mode": ["auto", "manual"],
            "tune_mode": ["free", "center"],
            "fft_size": list(SpectrumAnalyzer.VALID_FFT_SIZES),
            "denoise_profile": list(DENOISE_PROFILES.keys()),
            "audio_source": ["live", "sentinel"],
        },
        "endpoints": [
            {"method": "GET", "path": "/api/schema", "desc": "Return this API contract"},
            {"method": "GET", "path": "/api/state", "query": {"compact": "1|0 (1 omits bandplan/presets/modes)"}, "desc": "Runtime status, paths, hardware, sentinel & recording state"},
            {"method": "GET", "path": "/api/stream", "desc": "Chunked SSE stream of live spectrum, S-meter, health & status frames"},
            {"method": "GET", "path": "/api/audio/stream", "query": {"source": "live|sentinel"}, "desc": "Chunked 48 kHz mono s16le raw PCM audio stream"},
            {"method": "GET", "path": "/api/sentinel/events", "query": {"limit": "int 1..200 (default 10)", "offset": "int>=0 (default 0)", "compact": "1|0 (1 omits timeline/sparkline)"}, "desc": "List sentinel SigMF captures (paginated: events/total/limit/offset/has_more)"},
            {"method": "GET", "path": "/api/sentinel/ignores", "query": {"limit": "int 1..200 (default 10)", "offset": "int>=0 (default 0)"}, "desc": "List calibrated noise ignore list (paginated: ignores/total/limit/offset/has_more)"},
            {"method": "GET", "path": "/api/sentinel/events/<id>", "desc": "Full single capture detail including telemetry & iq_path"},
            {"method": "GET", "path": "/api/sentinel/recognition/models", "desc": "Optional Silero VAD speech recognition model status (sherpa-onnx)"},
            {"method": "GET", "path": "/api/recordings", "query": {"limit": "int 1..200 (default 10)", "offset": "int>=0 (default 0)"}, "desc": "List manual/pre-record (.wav + .sdrraw) sessions (paginated: sessions/total/limit/offset/has_more)"},
            {"method": "GET", "path": "/api/recordings/<id>", "desc": "Single recording session detail with segments & paths"},
            {"method": "GET", "path": "/api/recordings/spectrogram", "query": {"id": "session_id", "t0": "float", "t1": "float", "f0": "float", "f1": "float", "w": "int", "h": "int"}, "desc": "Render on-demand viewport spectrogram from .sdrraw"},
            {"method": "GET", "path": "/api/ai/status", "desc": "Optional AI denoise runtime, models & sentinel status"},
            {"method": "GET", "path": "/api/ai/models", "desc": "Optional AI denoise model download status"},
            {"method": "POST", "path": "/api/hardware/reconnect", "desc": "Detect and attach RTL-SDR hardware"},
            {"method": "POST", "path": "/api/hardware", "body": {"sample_rate_hz": "int", "gain_db": "float|null", "if_bandwidth_hz": "int|null", "ppm": "float", "step_hz": "int", "tune_mode": "free|center", "fft_size": "int"}, "desc": "Configure RF hardware & FFT"},
            {"method": "POST", "path": "/api/tune", "body": {"freq_hz|text": "int|str", "recenter": "bool", "tune_mode": "free|center", "mode": "enum", "bandwidth_hz": "int"}, "desc": "Tune frequency (optionally switching mode & filter BW atomically)"},
            {"method": "POST", "path": "/api/center", "body": {"center_hz|text": "int|str", "keep_vfo": "bool", "keep_relative_vfo": "bool"}, "desc": "Set RF hardware center frequency"},
            {"method": "POST", "path": "/api/mode", "body": {"mode": "enum", "bandwidth_hz": "int"}, "desc": "Switch demodulation mode"},
            {"method": "POST", "path": "/api/bandwidth", "body": {"bandwidth_hz": "int"}, "desc": "Set demodulation filter bandwidth"},
            {"method": "POST", "path": "/api/bandwidth/auto", "desc": "Auto-estimate optimal filter bandwidth from live spectrum"},
            {"method": "POST", "path": "/api/audio", "body": {"volume": "0.0..2.0", "muted": "bool", "squelch_db": "float|null"}, "desc": "Set global audio volume, mute, or squelch"},
            {"method": "POST", "path": "/api/pause", "body": {"paused": "bool (omit to toggle)"}, "desc": "Pause/resume live RX & USB standby"},
            {"method": "POST", "path": "/api/scan", "body": {"start_hz|start_text": "int|str", "end_hz|end_text": "int|str", "step_hz": "int", "snr_db": "float"}, "desc": "Sweep frequency range and list active peaks"},
            {"method": "POST", "path": "/api/bookmarks", "body": {"action": "add|delete", "name": "str", "freq_hz|text": "int|str", "mode": "enum", "bandwidth_hz": "int", "index": "int"}, "desc": "Manage bookmarks"},
            {"method": "POST", "path": "/api/sentinel/control", "body": {"action": "status|configure|start|stop|skip|reset_baseline|add_band|remove_band|set_bands", "watch_mode": "enum", "strategy": "enum", "noise_filter_mode": "enum", "monitor_audio": "bool", "monitor_mode": "enum", "threshold_mode": "auto|manual", "manual_floor_db": "float (-120..-10 dB, optional; manual mode default=live floor)", "manual_snr_db": "float (3..30 dB)", "manual_strong_snr_db": "float (>= manual_snr_db, max 40 dB)", "bands": "list[band]", "hangover_sec": "float", "max_record_sec": "float", "cooldown_sec": "float", "recognition": {"min_vad_sec": "0.1..30", "min_vad_ratio": "0..1", "peak_snr_min_db": "0..60", "suppress_threshold": "int>=1", "suppress_sec": "0..86400"}, "enable": "list[band_id]|'all'", "disable": "list[band_id]|'all'", "start_hz|start_text": "int|str", "end_hz|end_text": "int|str", "step_hz|step_text": "int|str", "label": "str", "enabled": "bool", "id": "band_id", "ignore": "bool", "restore_manual": "bool"}, "desc": "Control autonomous cyclic monitor & patrol bands"},
            {"method": "POST", "path": "/api/sentinel/preview", "body": {"id": "event_id", "mode": "enum", "bandwidth_hz": "int", "denoise": "bool", "denoise_profile": "enum", "denoise_strength": "0.2..1.0"}, "desc": "Offline-demodulate a SigMF capture to WAV and return file_path"},
            {"method": "POST", "path": "/api/sentinel/events", "body": {"action": "delete|clear|ignore|clear_ignores|update_ignore|unignore", "id": "event_or_ignore_id", "ev_id": "event_id", "freq_hz|freq_text": "int|str", "tolerance_hz": "int", "reason": "str", "enabled": "bool", "compact": "bool (default true)"}, "desc": "Delete captures or manage noise ignore list"},
            {"method": "POST", "path": "/api/sentinel/recognition/models/download", "body": {"model": "all|silero_vad"}, "desc": "Download optional Silero VAD model on demand"},
            {"method": "POST", "path": "/api/recording/config", "body": {"pre_record_enabled": "bool", "pre_record_sec": "5..180", "iq_mode": "full_span|vfo_240k", "iq_bandwidth_hz": "int (0=full_span)"}, "desc": "Configure rolling pre-record & IQ capture width"},
            {"method": "POST", "path": "/api/recording/action", "body": {"action": "save_prerecord|start_continuous|stop_continuous", "include_prerecord": "bool"}, "desc": "Save pre-record buffer or start/stop continuous recording"},
            {"method": "POST", "path": "/api/recordings/delete", "body": {"action": "delete|clear", "id": "session_id"}, "desc": "Delete recording session(s)"},
            {"method": "POST", "path": "/api/recordings/redemod", "body": {"id": "session_id", "t_start": "float", "t_end": "float", "freq_hz": "int", "mode": "enum", "bandwidth_hz": "int", "denoise": "bool", "denoise_profile": "enum", "denoise_strength": "0.2..1.0"}, "desc": "Offline re-demodulate a time/frequency slice to WAV"},
            {"method": "POST", "path": "/api/ai/denoise", "body": {"enabled": "bool", "profile": "enum", "strength": "0.2..1.0"}, "desc": "Configure optional neural audio denoise"},
            {"method": "POST", "path": "/api/ai/models/download", "body": {"model": "all|mossformer2_48k|mpsenet|gtcrn"}, "desc": "Download optional AI denoise weights"},
            {"method": "POST", "path": "/api/settings/ui", "body": {"db_view_min": "float", "db_view_max": "float", "bandplan_enabled": "bool", "scan_start": "str", "scan_end": "str", "scan_step_khz": "int", "scan_snr": "float"}, "desc": "Persist Web UI preferences"},
            {"method": "POST", "path": "/api/settings/reset", "desc": "Reset all persistent settings to factory defaults"},
        ],
    }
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
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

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

    def _peer_closed(self) -> bool:
        """Non-blocking check for TCP peer close so idle streaming handlers clean up immediately."""
        try:
            rlist, _, _ = select.select([self.connection], [], [], 0.0)
            if rlist:
                peek = self.connection.recv(1, socket.MSG_PEEK)
                return not peek
        except OSError:
            return True
        return False

    def _configure_stream_socket(self, write_timeout_sec: float = 10.0) -> None:
        """Enable TCP keepalive & bounded write timeout so dead Wi-Fi/mobile peers clean up fast."""
        try:
            self.connection.settimeout(float(write_timeout_sec))
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            if hasattr(socket, "TCP_KEEPIDLE"):
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 15)
            if hasattr(socket, "TCP_KEEPINTVL"):
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 5)
            if hasattr(socket, "TCP_KEEPCNT"):
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
        except OSError:
            pass

    def _write_chunked(self, data: bytes) -> None:
        if not data:
            return
        # Single write so unbuffered TCP_NODELAY sockets emit 1 TCP segment per chunk instead of 3.
        self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
        self.wfile.flush()

    def _end_chunked(self) -> None:
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except OSError:
            pass

    def _serve_sse(self) -> None:
        self.close_connection = True
        self._configure_stream_socket(10.0)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.wfile.flush()

        q = self.engine.subscribe()
        try:
            while True:
                try:
                    frame = q.get(timeout=2.0)
                except queue.Empty:
                    self._write_chunked(b": ping\n\n")
                    continue
                if frame is None:
                    self._end_chunked()
                    break
                msg = f"data: {json.dumps(frame, separators=(',', ':'))}\n\n".encode("utf-8")
                self._write_chunked(msg)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
            pass
        finally:
            self.engine.unsubscribe(q)

    def _serve_audio_stream(self, qs: dict[str, list[str]]) -> None:
        """Stream live 48 kHz mono s16le PCM over HTTP/1.1 chunked encoding for Web Audio & CLI."""
        req_source = (qs.get("source") or ["live"])[0]
        hub = self.engine.audio_hub
        src, q = hub.subscribe(req_source)
        self.close_connection = True
        self._configure_stream_socket(10.0)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("X-Audio-Source", src)
            self.send_header("X-Audio-Sample-Rate", str(hub.sample_rate))
            self.send_header("X-Audio-Channels", str(hub.channels))
            self.send_header("X-Audio-Format", "s16le")
            self.end_headers()
            self.wfile.flush()

            while True:
                try:
                    chunk = q.get(timeout=0.5)
                except queue.Empty:
                    if self._peer_closed():
                        break
                    continue
                if chunk is None:
                    self._end_chunked()
                    break
                self._write_chunked(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
            pass
        finally:
            hub.unsubscribe(src, q)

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
    def _get_schema(self, _qs: dict[str, list[str]]) -> None:
        self._send_json(build_api_schema())

    def _get_state(self, qs: dict[str, list[str]]) -> None:
        compact = (qs.get("compact") or [""])[0].lower() in ("1", "true", "yes")
        self._send_json(self.engine.get_state(include_static=not compact, include_modes=not compact))

    def _get_ai_status(self, _qs: dict[str, list[str]]) -> None:
        self._send_json({"ai": self.engine.ai.get_status(), "sentinel": self.engine.sentinel.get_status()})

    def _get_ai_models(self, _qs: dict[str, list[str]]) -> None:
        self._send_json({"ai": self.engine.ai.get_status()})

    def _get_sentinel_events(self, qs: dict[str, list[str]]) -> None:
        limit, offset = _parse_page_params(qs)
        compact = (qs.get("compact") or [""])[0].lower() in ("1", "true", "yes")
        page = self.engine.sentinel.store.list_events_page(limit=limit, offset=offset, compact=compact)
        self._send_json({**page, "sentinel": self.engine.sentinel.get_status()})

    def _get_sentinel_ignores(self, qs: dict[str, list[str]]) -> None:
        limit, offset = _parse_page_params(qs)
        self._send_json(self.engine.sentinel.store.list_ignores_page(limit=limit, offset=offset))

    def _get_recognition_models(self, _qs: dict[str, list[str]]) -> None:
        self._send_json({"recognition": self.engine.sentinel.get_recognition_models_status()})

    def _get_recordings(self, qs: dict[str, list[str]]) -> None:
        limit, offset = _parse_page_params(qs)
        page = self.engine.session_recorder.store.list_sessions_page(limit=limit, offset=offset)
        self._send_json({**page, "rec_status": self.engine.session_recorder.get_status()})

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

        if path.startswith("/api/sentinel/events/"):
            ev_id = unquote(path[len("/api/sentinel/events/") :]).strip("/")
            if ev_id and "/" not in ev_id:
                ev = self.engine.sentinel.store.get_event(ev_id)
                if not ev:
                    self._send_json({"error": "Event not found"}, status=404)
                else:
                    self._send_json({"event": ev})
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
            self._serve_sse()
            return
        if path == "/api/audio/stream":
            self._serve_audio_stream(qs)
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
            self.engine.tune(
                freq_hz,
                recenter=bool(body.get("recenter", False)),
                tune_mode=body.get("tune_mode"),
                mode=body.get("mode"),
                bandwidth_hz=int(body["bandwidth_hz"]) if body.get("bandwidth_hz") is not None else None,
            )
        )

    def _post_center(self, body: dict[str, Any]) -> None:
        center_hz = _parse_freq_arg(body, "text", "center_hz")
        assert center_hz is not None
        self._send_json(
            self.engine.set_center_freq(
                center_hz,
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
            self._send_json({"session": sess, "state": self.engine.get_state(include_static=False, include_modes=False)})
        elif action == "start_continuous":
            st = self.engine.start_continuous_recording(include_prerecord=bool(body.get("include_prerecord", True)))
            self._send_json({"state": st})
        elif action == "stop_continuous":
            sess = self.engine.stop_continuous_recording()
            self._send_json({"session": sess, "state": self.engine.get_state(include_static=False, include_modes=False)})
        else:
            raise ValueError(f"Unknown recording action: {action}")

    def _post_recordings_delete(self, body: dict[str, Any]) -> None:
        store = self.engine.session_recorder.store
        action = str(body.get("action", "delete"))
        if action == "clear":
            store.clear_sessions()
        elif action == "delete":
            store.delete_session(str(body["id"]))
        else:
            raise ValueError(f"Unknown recordings delete action: {action}")
        page = store.list_sessions_page(limit=PAGE_SIZE_DEFAULT, offset=0)
        self._send_json({**page, "rec_status": self.engine.session_recorder.get_status()})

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
                threshold_mode=body.get("threshold_mode"),
                manual_floor_db=body.get("manual_floor_db"),
                manual_snr_db=body.get("manual_snr_db"),
                manual_strong_snr_db=body.get("manual_strong_snr_db"),
                bands=body.get("bands"),
                hangover_sec=body.get("hangover_sec"),
                max_record_sec=body.get("max_record_sec"),
                cooldown_sec=body.get("cooldown_sec"),
                recognition=body.get("recognition"),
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
        elif action == "set_bands":
            st = self.engine.sentinel.set_bands_enabled(
                enable=body.get("enable"),
                disable=body.get("disable"),
            )
        elif action in ("status", "configure"):
            st = self.engine.sentinel.get_status()
        else:
            raise ValueError(f"Unknown sentinel control action: {action}")
        self._send_json({"sentinel": st, "state": self.engine.get_state(include_static=False, include_modes=False)})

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
        else:
            raise ValueError(f"Unknown sentinel events action: {action}")
        compact = bool(body.get("compact", True))
        page = store.list_events_page(limit=PAGE_SIZE_DEFAULT, offset=0, compact=compact)
        self._send_json({**page, "sentinel": self.engine.sentinel.get_status()})

    def _post_recognition_models_download(self, body: dict[str, Any]) -> None:
        status = self.engine.sentinel.start_recognition_model_download(str(body.get("model") or "all"))
        self._send_json({"recognition": status})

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
            freq_hz = _parse_freq_arg(body, "text", "freq_hz", required=False)
            bms = self.engine.bookmarks.add(
                name=str(body.get("name", "")),
                freq_hz=int(freq_hz if freq_hz is not None else self.engine.tuned_freq_hz),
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
    "/api/schema": _SDRRequestHandler._get_schema,
    "/api/state": _SDRRequestHandler._get_state,
    "/api/ai/status": _SDRRequestHandler._get_ai_status,
    "/api/ai/models": _SDRRequestHandler._get_ai_models,
    "/api/sentinel/events": _SDRRequestHandler._get_sentinel_events,
    "/api/sentinel/ignores": _SDRRequestHandler._get_sentinel_ignores,
    "/api/sentinel/recognition/models": _SDRRequestHandler._get_recognition_models,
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
    "/api/settings/ui": _SDRRequestHandler._post_ui_settings,
    "/api/settings/reset": _SDRRequestHandler._post_settings_reset,
    "/api/sentinel/control": _SDRRequestHandler._post_sentinel_control,
    "/api/sentinel/preview": _SDRRequestHandler._post_sentinel_preview,
    "/api/sentinel/events": _SDRRequestHandler._post_sentinel_events,
    "/api/sentinel/recognition/models/download": _SDRRequestHandler._post_recognition_models_download,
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
