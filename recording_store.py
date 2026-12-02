"""SQLite index & `.sdrraw` container codec for dual-file (.wav + .sdrraw) recording sessions."""

from __future__ import annotations

import json
import os
import sqlite3
import struct
from typing import Any, Optional

import numpy as np

from bookmarks import format_frequency
from sqlite_store import SQLiteStoreBase, decode_interleaved_iq, extract_file_stem

RAW_MAGIC = b"LSDRRAW1"
HEADER_SIZE = 16
WF_DB_MIN = -115.0
WF_DB_MAX = -15.0

_REPLAY_PREVIEW_META_KEYS = (
    "t_start",
    "t_end",
    "freq_hz",
    "mode",
    "bandwidth_hz",
    "denoise",
    "denoise_profile",
    "denoise_profile_label",
    "denoise_strength",
    "duration_sec",
)


def _session_stem(raw_file: str) -> str:
    return extract_file_stem(raw_file, (".sdrraw",), "rec")


def complex_to_cu8_bytes(iq: np.ndarray) -> bytes:
    """Bit-exact lossless packing of RTL-SDR complex64 back to interleaved uint8 I/Q."""
    inter = np.empty(iq.size * 2, dtype=np.float32)
    inter[0::2] = iq.real
    inter[1::2] = iq.imag
    return np.clip(np.rint(inter * 127.5 + 127.5), 0.0, 255.0).astype(np.uint8).tobytes()


def complex_to_ci16_bytes(iq: np.ndarray) -> bytes:
    inter = np.empty(iq.size * 2, dtype=np.float32)
    inter[0::2] = iq.real
    inter[1::2] = iq.imag
    return np.clip(inter * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()


def decode_raw_bytes(raw: bytes, iq_format: str) -> np.ndarray:
    return decode_interleaved_iq(raw, iq_format)


def read_sdrraw_footer(raw_path: str) -> dict[str, Any]:
    """Read the self-describing JSON footer from a `.sdrraw` file."""
    with open(raw_path, "rb") as f:
        hdr = f.read(HEADER_SIZE)
        if len(hdr) < HEADER_SIZE or hdr[:8] != RAW_MAGIC:
            raise ValueError("Invalid .sdrraw file header")
        (iq_len,) = struct.unpack("<Q", hdr[8:16])
        f.seek(HEADER_SIZE + iq_len)
        footer_bytes = f.read()
    return json.loads(footer_bytes.decode("utf-8"))


class RecordingStore(SQLiteStoreBase):
    """Thread-safe SQLite index for dual-file (.wav + .sdrraw) recording sessions.

    Uses natural file-stem primary keys (`id TEXT PRIMARY KEY` derived from `raw_file`) so there
    is no unbounded auto-increment counter (`sqlite_sequence`) and offline re-demodulation preview
    WAVs map 1-to-1 to their session (`_previews/{stem}.wav`) with persisted `?` metadata.
    """

    def __init__(self, recordings_dir: str) -> None:
        self.recordings_dir = recordings_dir
        self.previews_dir = os.path.join(recordings_dir, "_previews")
        os.makedirs(self.recordings_dir, exist_ok=True)
        os.makedirs(self.previews_dir, exist_ok=True)
        super().__init__(os.path.join(recordings_dir, "recordings.db"))
        self._init_db()
        self.sync_with_disk(vacuum_if_changed=True)
        self._vacuum_if_fragmented()

    def _create_tables_locked(self, c: sqlite3.Connection) -> None:
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                ended_at TEXT NOT NULL,
                trigger_type TEXT NOT NULL,
                iq_mode TEXT NOT NULL,
                iq_format TEXT NOT NULL,
                duration_sec REAL NOT NULL,
                pre_record_sec REAL NOT NULL DEFAULT 0.0,
                segment_count INTEGER NOT NULL DEFAULT 1,
                primary_freq_hz INTEGER NOT NULL,
                primary_mode TEXT NOT NULL,
                freqs_summary TEXT NOT NULL,
                wav_file TEXT NOT NULL,
                raw_file TEXT NOT NULL,
                wav_bytes INTEGER NOT NULL,
                raw_bytes INTEGER NOT NULL,
                segments_json TEXT NOT NULL,
                preview_json TEXT NOT NULL DEFAULT '{}'
            )
            """
        )

    def _init_db(self) -> None:
        migrated = False
        rename_previews: list[tuple[str, str]] = []
        with self._lock:
            with self._conn() as c:
                self._create_tables_locked(c)
                cols = {r["name"]: r["type"].upper() for r in c.execute("PRAGMA table_info(sessions)").fetchall()}
                if "preview_json" not in cols:
                    c.execute("ALTER TABLE sessions ADD COLUMN preview_json TEXT NOT NULL DEFAULT '{}'")
                if cols.get("id", "TEXT") != "TEXT":
                    rows = c.execute("SELECT * FROM sessions ORDER BY id ASC").fetchall()
                    c.execute("ALTER TABLE sessions RENAME TO _sessions_legacy")
                    self._create_tables_locked(c)
                    used_stems: set[str] = set()
                    for r in rows:
                        old_id = r["id"]
                        stem = _session_stem(r["raw_file"])
                        base_stem = stem
                        suffix_idx = 2
                        while stem in used_stems:
                            stem = f"{base_stem}_{suffix_idx}"
                            suffix_idx += 1
                        used_stems.add(stem)
                        c.execute(
                            """
                            INSERT INTO sessions (
                                id, created_at, ended_at, trigger_type, iq_mode, iq_format,
                                duration_sec, pre_record_sec, segment_count, primary_freq_hz,
                                primary_mode, freqs_summary, wav_file, raw_file,
                                wav_bytes, raw_bytes, segments_json, preview_json
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                stem,
                                r["created_at"],
                                r["ended_at"],
                                r["trigger_type"],
                                r["iq_mode"],
                                r["iq_format"],
                                float(r["duration_sec"]),
                                float(r["pre_record_sec"]),
                                int(r["segment_count"]),
                                int(r["primary_freq_hz"]),
                                r["primary_mode"],
                                r["freqs_summary"],
                                r["wav_file"],
                                r["raw_file"],
                                int(r["wav_bytes"]),
                                int(r["raw_bytes"]),
                                r["segments_json"],
                                r["preview_json"] if "preview_json" in r.keys() else "{}",
                            ),
                        )
                        old_prev = os.path.join(self.previews_dir, f"replay_{old_id}.wav")
                        new_prev = os.path.join(self.previews_dir, f"{stem}.wav")
                        if os.path.isfile(old_prev) and not os.path.exists(new_prev):
                            rename_previews.append((old_prev, new_prev))
                    c.execute("DROP TABLE _sessions_legacy")
                    migrated = True

                self._cleanup_sqlite_sequence_locked(c)

            for old_p, new_p in rename_previews:
                try:
                    os.replace(old_p, new_p)
                except OSError:
                    pass
            if migrated:
                self._vacuum_locked()

    def preview_filename(self, sid: str) -> str:
        safe = os.path.basename(str(sid).strip())
        return f"{safe}.wav"

    def add_session(self, meta: dict[str, Any], wav_bytes: int, raw_bytes: int) -> dict[str, Any]:
        segs = meta.get("segments", [])
        prim_freq = int(segs[0]["tuned_hz"]) if segs else 0
        prim_mode = str(segs[0]["mode"]) if segs else "WFM"
        uniq_freqs: list[str] = []
        for s in segs:
            lbl = f"{s['tuned_hz']/1e6:.3f}M {s['mode']}"
            if not uniq_freqs or uniq_freqs[-1] != lbl:
                uniq_freqs.append(lbl)
        summary = " → ".join(uniq_freqs[:6]) + (f" (+{len(uniq_freqs)-6})" if len(uniq_freqs) > 6 else "")

        stem = _session_stem(meta["raw_file"])
        with self._lock, self._conn() as c:
            sid = self._alloc_unique_id_locked(c, "sessions", stem)
            c.execute(
                """
                INSERT INTO sessions (
                    id, created_at, ended_at, trigger_type, iq_mode, iq_format,
                    duration_sec, pre_record_sec, segment_count, primary_freq_hz,
                    primary_mode, freqs_summary, wav_file, raw_file,
                    wav_bytes, raw_bytes, segments_json, preview_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '{}')
                """,
                (
                    sid,
                    meta["created_at"],
                    meta["ended_at"],
                    meta["trigger_type"],
                    meta["iq_mode"],
                    meta["iq_format"],
                    round(float(meta["duration_sec"]), 2),
                    round(float(meta.get("pre_record_included_sec", 0.0)), 1),
                    len(segs),
                    prim_freq,
                    prim_mode,
                    summary or format_frequency(prim_freq),
                    meta["wav_file"],
                    meta["raw_file"],
                    int(wav_bytes),
                    int(raw_bytes),
                    json.dumps(segs, ensure_ascii=False),
                ),
            )
            row = c.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
            if not row:
                return {}
            d = self._row_to_dict(row)
            rank = c.execute(
                "SELECT COUNT(*) FROM sessions WHERE created_at < ? OR (created_at = ? AND id <= ?)",
                (row["created_at"], row["created_at"], sid),
            ).fetchone()[0]
            d["display_no"] = int(rank)
            return d

    @staticmethod
    def count_rf_bands(
        segments: list[dict[str, Any]],
        iq_mode: str = "full_span",
    ) -> int:
        is_full = (not iq_mode) or (iq_mode == "full_span")
        count = 0
        prev = None
        for seg in segments or []:
            if is_full:
                key = (int(seg.get("center_hz", 0)), int(seg.get("sample_rate_hz", 0)))
            else:
                key = (
                    int(seg.get("rec_center_hz", seg.get("tuned_hz", 0))),
                    int(seg.get("iq_sample_rate", seg.get("sample_rate_hz", 0))),
                )
            if key != prev:
                count += 1
                prev = key
        return count

    # Backwards-compatible internal alias
    _count_rf_bands = count_rf_bands

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        sid = str(d["id"])
        d["id"] = sid
        d["wav_url"] = f"/api/recordings/file/{d['wav_file']}"
        d["raw_url"] = f"/api/recordings/file/{d['raw_file']}"
        d["wav_mb"] = round(d["wav_bytes"] / (1024 * 1024), 2)
        d["raw_mb"] = round(d["raw_bytes"] / (1024 * 1024), 2)
        try:
            d["segments"] = json.loads(d.pop("segments_json", "[]"))
        except Exception:
            d["segments"] = []
        raw_prev = self._parse_json_dict(d.pop("preview_json", "{}"))
        d["band_count"] = self.count_rf_bands(d["segments"], iq_mode=d.get("iq_mode", "full_span"))
        d["preview"] = self._build_preview_dict(
            self.previews_dir,
            self.preview_filename(sid),
            "/api/recordings/preview",
            raw_prev,
            _REPLAY_PREVIEW_META_KEYS,
        )
        return d

    def set_session_preview(self, sid: str, preview_meta: dict[str, Any]) -> None:
        """Persist offline re-demodulation preview metadata so audio & '?' tooltip restore on reload."""
        self._update_preview_meta("sessions", sid, preview_meta, _REPLAY_PREVIEW_META_KEYS)

    def list_sessions(self, limit: int = 80) -> list[dict[str, Any]]:
        self.sync_with_disk(vacuum_if_changed=True)
        with self._lock, self._conn() as c:
            total = int(c.execute("SELECT COUNT(*) FROM sessions").fetchone()[0])
            rows = c.execute(
                "SELECT * FROM sessions ORDER BY created_at DESC, id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            out = []
            for idx, r in enumerate(rows):
                d = self._row_to_dict(r)
                d["display_no"] = max(1, total - idx)
                out.append(d)
            return out

    def get_session(self, sid: str, include_waterfall: bool = True) -> Optional[dict[str, Any]]:
        key = str(sid)
        d: Optional[dict[str, Any]] = None
        with self._lock:
            stale = False
            with self._conn() as c:
                row = c.execute("SELECT * FROM sessions WHERE id = ?", (key,)).fetchone()
                if not row:
                    return None
                wav_ok = bool(row["wav_file"]) and os.path.isfile(os.path.join(self.recordings_dir, row["wav_file"]))
                raw_ok = bool(row["raw_file"]) and os.path.isfile(os.path.join(self.recordings_dir, row["raw_file"]))
                if not wav_ok or not raw_ok:
                    c.execute("DELETE FROM sessions WHERE id = ?", (key,))
                    stale = True
                else:
                    d = self._row_to_dict(row)
                    rank = c.execute(
                        "SELECT COUNT(*) FROM sessions WHERE created_at < ? OR (created_at = ? AND id <= ?)",
                        (row["created_at"], row["created_at"], key),
                    ).fetchone()[0]
                    d["display_no"] = int(rank)
            if stale:
                self._vacuum_locked()
                self._remove_previews_locked(key)
                return None

        assert d is not None
        if include_waterfall:
            raw_path = os.path.join(self.recordings_dir, d["raw_file"])
            if os.path.isfile(raw_path):
                try:
                    footer = read_sdrraw_footer(raw_path)
                    d["segments"] = footer.get("segments", d["segments"])
                except Exception:
                    pass
            d["band_count"] = self.count_rf_bands(d["segments"], iq_mode=d.get("iq_mode", "full_span"))
        return d

    def _remove_previews_locked(self, sid: str) -> None:
        key = os.path.basename(str(sid).strip())
        self._remove_files_by_stem(
            self.previews_dir,
            key,
            {f"{key}.wav", f"replay_{key}.wav"},
            (f"{key}_", f"replay_{key}_", f"redemod_{key}_"),
        )

    def remove_previews(self, sid: str) -> None:
        with self._lock:
            self._remove_previews_locked(sid)

    # Backwards-compatible internal alias
    _remove_previews_for_session = remove_previews

    def sync_with_disk(self, vacuum_if_changed: bool = True) -> int:
        """Prune stale session rows whose .wav or .sdrraw backing file was deleted on disk, plus orphan previews."""
        stale_ids: list[str] = []
        valid_ids: set[str] = set()
        with self._lock:
            with self._conn() as c:
                rows = c.execute("SELECT id, wav_file, raw_file FROM sessions").fetchall()
                for r in rows:
                    sid = str(r["id"])
                    wav_ok = bool(r["wav_file"]) and os.path.isfile(os.path.join(self.recordings_dir, r["wav_file"]))
                    raw_ok = bool(r["raw_file"]) and os.path.isfile(os.path.join(self.recordings_dir, r["raw_file"]))
                    if wav_ok and raw_ok:
                        valid_ids.add(sid)
                    else:
                        stale_ids.append(sid)
                if stale_ids:
                    c.executemany("DELETE FROM sessions WHERE id = ?", [(i,) for i in stale_ids])
            if stale_ids and vacuum_if_changed:
                self._vacuum_locked()

            valid_preview_names = {self.preview_filename(vid) for vid in valid_ids}
            self._prune_orphan_wavs_locked(self.previews_dir, valid_preview_names)
        return len(stale_ids)

    def prune_orphan_previews(self) -> int:
        """Backwards-compatible alias for sync_with_disk()."""
        return self.sync_with_disk(vacuum_if_changed=True)

    def delete_session(self, sid: str) -> None:
        key = str(sid)
        with self._lock:
            with self._conn() as c:
                row = c.execute("SELECT wav_file, raw_file FROM sessions WHERE id = ?", (key,)).fetchone()
                if row:
                    for k in ("wav_file", "raw_file"):
                        self._remove_file_quietly(os.path.join(self.recordings_dir, row[k]))
                c.execute("DELETE FROM sessions WHERE id = ?", (key,))
            self._vacuum_locked()
            self._remove_previews_locked(key)

    def clear_sessions(self) -> None:
        with self._lock:
            with self._conn() as c:
                rows = c.execute("SELECT wav_file, raw_file FROM sessions").fetchall()
                for row in rows:
                    for k in ("wav_file", "raw_file"):
                        self._remove_file_quietly(os.path.join(self.recordings_dir, row[k]))
                c.execute("DELETE FROM sessions")
            self._vacuum_locked()
            self._clear_dir_files(self.previews_dir)
