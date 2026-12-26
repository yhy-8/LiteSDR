"""Kernel-managed single-instance lock (`fcntl.flock`) & live daemon URL discovery.

Shared by the LiteSDR server entrypoint (`litesdr/app.py`) and the zero-dependency CLI
client (`cli.py`). Never unlinks the lockfile on release so POSIX flock-vs-unlink
inode races are impossible; the OS kernel automatically releases the lock on crash
or SIGKILL.
"""

from __future__ import annotations

import fcntl
import json
import os
from typing import Any, Optional

from . import PROJECT_ROOT

DEFAULT_API_URL = "http://127.0.0.1:8080"
DEFAULT_LOCK_PATH = os.path.join(PROJECT_ROOT, ".litesdr.lock")


def _format_url(host: str, port: int) -> str:
    h = str(host).strip()
    if h in ("0.0.0.0", "", "::"):
        h = "127.0.0.1"
    elif ":" in h and not h.startswith("["):
        h = f"[{h}]"
    return f"http://{h}:{int(port)}"


def _read_lock_json(fd: int) -> Optional[dict[str, Any]]:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        raw = os.read(fd, 4096).decode("utf-8", errors="replace").strip()
        if not raw:
            return None
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_lock_json(fd: int, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    os.lseek(fd, 0, os.SEEK_SET)
    os.ftruncate(fd, 0)
    os.write(fd, data)
    os.fsync(fd)


class InstanceLock:
    """Prevent duplicate LiteSDR server processes and publish active `{pid, host, port, url}`."""

    def __init__(self, path: str = DEFAULT_LOCK_PATH) -> None:
        self.path = path
        self._fd: Optional[int] = None

    def acquire(self) -> tuple[bool, Optional[dict[str, Any]]]:
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            existing = _read_lock_json(fd)
            os.close(fd)
            return False, existing
        self._fd = fd
        try:
            _write_lock_json(fd, {"pid": os.getpid()})
        except OSError:
            pass
        return True, None

    def publish(self, host: str, port: int) -> str:
        client_url = _format_url(host, port)
        if self._fd is not None:
            try:
                _write_lock_json(
                    self._fd,
                    {"pid": os.getpid(), "host": str(host), "port": int(port), "url": client_url},
                )
            except OSError:
                pass
        return client_url

    def release(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is None:
            return
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
        except OSError:
            pass
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


def discover_running_instance(lock_path: str = DEFAULT_LOCK_PATH) -> Optional[dict[str, Any]]:
    """Return running daemon metadata `{pid, host, port, url}` iff the kernel lock is actively held."""
    if not os.path.isfile(lock_path):
        return None
    try:
        fd = os.open(lock_path, os.O_RDONLY)
    except OSError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            return _read_lock_json(fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        return None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def resolve_default_api_url(lock_path: str = DEFAULT_LOCK_PATH) -> str:
    """Resolve API base URL: `LITESDR_URL` -> live daemon lockfile -> `http://127.0.0.1:8080`."""
    env_url = os.environ.get("LITESDR_URL")
    if env_url:
        return env_url
    running = discover_running_instance(lock_path)
    if running and running.get("url"):
        return str(running["url"])
    return DEFAULT_API_URL
