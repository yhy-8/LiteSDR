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

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        """Context manager that commits/rolls back AND always closes the SQLite connection."""
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _vacuum_locked(self) -> None:
        conn = sqlite3.connect(self.db_path, isolation_level=None, timeout=5.0)
        try:
            conn.execute("VACUUM")
        except sqlite3.Error:
            pass
        finally:
            conn.close()

    def _vacuum_if_fragmented(self) -> None:
        with self._lock:
            with self._conn() as c:
                row = c.execute("PRAGMA freelist_count").fetchone()
                free_pages = int(row[0]) if row else 0
            if free_pages > 0:
                self._vacuum_locked()

    @staticmethod
    def _cleanup_sqlite_sequence_locked(c: sqlite3.Connection) -> None:
        seq_tbl = c.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='sqlite_sequence'"
        ).fetchone()
        if seq_tbl:
            try:
                c.execute("DELETE FROM sqlite_sequence")
            except sqlite3.OperationalError:
                pass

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
            "has_meta": bool(raw_prev),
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
