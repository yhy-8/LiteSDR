"""Shared SQLite persistence, stem-ID allocation, preview metadata & IQ decoding utilities.

Internal foundation shared by `recording_store.py` and `sentinel_store.py`.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
import time
from typing import Any, Iterator, Sequence

import numpy as np


def extract_file_stem(filename: str, suffixes: Sequence[str], fallback_prefix: str) -> str:
    """Derive a clean natural primary key stem from a backing media/IQ filename."""
    name = os.path.basename(str(filename or "").strip())
    for suffix in suffixes:
        if name.endswith(suffix):
            stem = name[: -len(suffix)]
            if stem:
                return stem
    stem = os.path.splitext(name)[0]
    return stem or f"{fallback_prefix}_{int(time.time() * 1000)}"


def decode_interleaved_iq(raw: bytes | np.ndarray, iq_format: str) -> np.ndarray:
    """Decode interleaved `cu8` or `ci16` / `ci16_le` bytes/array into complex64 IQ."""
    if isinstance(raw, np.ndarray):
        arr = raw
    else:
        if not raw:
            return np.empty(0, dtype=np.complex64)
        dtype = np.uint8 if iq_format == "cu8" else "<i2"
        arr = np.frombuffer(raw, dtype=dtype)
    n = (arr.size // 2) * 2
    if n == 0:
        return np.empty(0, dtype=np.complex64)
    if iq_format == "cu8":
        vals = (arr[:n].astype(np.float32) - 127.5) * (1.0 / 127.5)
    else:
        vals = arr[:n].astype(np.float32) * (1.0 / 32767.0)
    return vals.view(np.complex64)


class SQLiteStoreBase:
    """Thread-safe base class for LiteSDR SQLite stores with guaranteed connection closure."""

    def __init__(self, db_path: str, *, wal_mode: bool = True) -> None:
        self.db_path = db_path
        self._wal_mode = bool(wal_mode)
        self._lock = threading.Lock()
        self._last_vacuum_mono: float = 0.0

    @contextlib.contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        """Context manager that commits/rolls back AND always closes the SQLite connection."""
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        if self._wal_mode:
            try:
                conn.execute("PRAGMA synchronous=NORMAL")
            except sqlite3.Error:
                pass
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _enable_wal_locked(self, c: sqlite3.Connection) -> None:
        if not self._wal_mode:
            return
        try:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.Error:
            pass

    def _vacuum_locked(self) -> None:
        conn = sqlite3.connect(self.db_path, isolation_level=None, timeout=5.0)
        try:
            conn.execute("VACUUM")
            self._last_vacuum_mono = time.monotonic()
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    def checkpoint_wal(self, mode: str = "PASSIVE") -> None:
        if not self._wal_mode:
            return
        safe = mode if mode in ("PASSIVE", "FULL", "RESTART", "TRUNCATE") else "PASSIVE"
        with self._lock:
            conn = sqlite3.connect(self.db_path, isolation_level=None, timeout=5.0)
            try:
                conn.execute(f"PRAGMA wal_checkpoint({safe})")
            except sqlite3.Error:
                pass
            finally:
                conn.close()

    def _maybe_vacuum_locked(
        self,
        *,
        min_free_pages: int = 64,
        min_free_ratio: float = 0.30,
        min_interval_sec: float = 3600.0,
        force: bool = False,
    ) -> bool:
        now = time.monotonic()
        if not force and self._last_vacuum_mono > 0.0 and (now - self._last_vacuum_mono) < float(min_interval_sec):
            return False
        with self._conn() as c:
            row_free = c.execute("PRAGMA freelist_count").fetchone()
            row_total = c.execute("PRAGMA page_count").fetchone()
            free_pages = int(row_free[0]) if row_free else 0
            total_pages = max(1, int(row_total[0]) if row_total else 1)
        if free_pages < int(min_free_pages) or (free_pages / float(total_pages)) < float(min_free_ratio):
            return False
        self._vacuum_locked()
        return True

    @staticmethod
    def _alloc_unique_id_locked(c: sqlite3.Connection, table: str, stem: str) -> str:
        candidate = stem
        suffix_idx = 2
        while c.execute(f"SELECT 1 FROM {table} WHERE id = ?", (candidate,)).fetchone():
            candidate = f"{stem}_{suffix_idx}"
            suffix_idx += 1
        return candidate

    @staticmethod
    def _parse_json_dict(raw_json: Any) -> dict[str, Any]:
        try:
            parsed = json.loads(raw_json or "{}")
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _build_preview_dict(
        preview_dir: str,
        preview_name: str,
        url_prefix: str,
        raw_prev: dict[str, Any],
        allowed_keys: Sequence[str],
    ) -> dict[str, Any] | None:
        prev_path = os.path.join(preview_dir, preview_name)
        if not os.path.isfile(prev_path):
            return None
        try:
            mtime_ms = int(os.path.getmtime(prev_path) * 1000)
        except OSError:
            mtime_ms = int(time.time() * 1000)
        preview: dict[str, Any] = {
            "audio_url": f"{url_prefix}/{preview_name}?t={mtime_ms}",
        }
        for k in allowed_keys:
            if k in raw_prev:
                preview[k] = raw_prev[k]
        return preview

    def _update_preview_meta(
        self,
        table: str,
        row_id: str,
        preview_meta: dict[str, Any],
        allowed_keys: Sequence[str],
    ) -> None:
        clean = {k: preview_meta[k] for k in allowed_keys if k in preview_meta}
        with self._lock, self._conn() as c:
            c.execute(
                f"UPDATE {table} SET preview_json = ? WHERE id = ?",
                (json.dumps(clean, ensure_ascii=False), str(row_id)),
            )

    @staticmethod
    def _remove_file_quietly(path: str) -> None:
        if os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                pass

    @classmethod
    def _remove_files_by_stem(
        cls,
        directory: str,
        stem: str,
        exact_names: set[str],
        prefixes: tuple[str, ...],
    ) -> None:
        key = os.path.basename(str(stem).strip())
        if not key or not os.path.isdir(directory):
            return
        try:
            for fn in os.listdir(directory):
                if fn in exact_names or fn.startswith(prefixes):
                    cls._remove_file_quietly(os.path.join(directory, fn))
        except OSError:
            pass

    @classmethod
    def _prune_orphan_wavs_locked(cls, directory: str, valid_names: set[str]) -> None:
        if not os.path.isdir(directory):
            return
        try:
            for fn in os.listdir(directory):
                full = os.path.join(directory, fn)
                if os.path.isfile(full) and fn.endswith(".wav") and fn not in valid_names:
                    cls._remove_file_quietly(full)
        except OSError:
            pass

    @classmethod
    def _clear_dir_files(cls, directory: str) -> None:
        if not os.path.isdir(directory):
            return
        try:
            for fn in os.listdir(directory):
                cls._remove_file_quietly(os.path.join(directory, fn))
        except OSError:
            pass
