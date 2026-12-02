"""SQLite storage & SigMF IQ helpers for the Autonomous Sentinel Monitor."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from typing import Any, Optional

import numpy as np

from bookmarks import format_frequency
from settings_store import DEFAULT_PATROL_BANDS
from sqlite_store import SQLiteStoreBase, decode_interleaved_iq, extract_file_stem

END_REASON_LABELS = {
    "signal_ended": "信号自然结束",
    "max_duration": "达单次时长上限",
    "auto_noise": "已标定为常驻噪音",
    "user_stopped": "用户手动暂停",
    "user_skipped": "用户手动跳过",
    "manual_snapshot": "手动抓拍",
}

_PREVIEW_META_KEYS = (
    "mode",
    "bandwidth_hz",
    "denoise",
    "denoise_profile",
    "denoise_profile_label",
    "denoise_strength",
    "duration_sec",
)


def _capture_stem(iq_file: str) -> str:
    return extract_file_stem(iq_file, (".sigmf-data", ".sigmf-meta"), "iq")


def load_sigmf_iq(data_path: str, max_samples: Optional[int] = None) -> np.ndarray:
    """Load complex64 IQ from a SigMF ci16_le .sigmf-data file."""
    count = (max_samples * 2) if max_samples is not None else -1
    raw = np.fromfile(data_path, dtype="<i2", count=count)
    return decode_interleaved_iq(raw, "ci16")


def build_patrol_band(
    start_hz: int,
    end_hz: int,
    *,
    step_hz: int = 25_000,
    label: str = "",
    band_id: str = "",
    enabled: bool = True,
    custom: bool = True,
) -> dict[str, Any]:
    """Validate and construct a normalized patrol band definition dict."""
    lo, hi = min(int(start_hz), int(end_hz)), max(int(start_hz), int(end_hz))
    if hi - lo < 10_000:
        raise ValueError("频段跨度不能小于 10 kHz")
    step = max(5_000, min(1_000_000, int(step_hz)))
    clean_label = str(label or "").strip() or f"自定义 ({lo/1e6:.3f}-{hi/1e6:.3f}M)"
    bid = str(band_id or "").strip() or f"custom_{int(time.time() * 1000) % 1000000}"
    return {
        "id": bid,
        "label": clean_label,
        "start_hz": lo,
        "end_hz": hi,
        "step_hz": step,
        "enabled": bool(enabled),
        "custom": bool(custom),
    }


def normalize_patrol_bands(raw_bands: Optional[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Validate and normalize patrol band definitions (built-in + custom)."""
    if not raw_bands or not isinstance(raw_bands, list):
        return [dict(b) for b in DEFAULT_PATROL_BANDS]
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    builtin_ids = {b["id"] for b in DEFAULT_PATROL_BANDS}
    for idx, b in enumerate(raw_bands):
        if not isinstance(b, dict):
            continue
        try:
            s_hz = int(b["start_hz"])
            e_hz = int(b["end_hz"])
            lo = min(s_hz, e_hz)
            bid = str(b.get("id") or f"custom_{idx}_{lo // 1000}")
            while bid in seen_ids:
                bid = f"{bid}_{idx}"
            is_custom = bool(b.get("custom", bid not in builtin_ids))
            entry = build_patrol_band(
                s_hz,
                e_hz,
                step_hz=int(b.get("step_hz", 25_000)),
                label=str(b.get("label") or ""),
                band_id=bid,
                enabled=bool(b.get("enabled", False)),
                custom=is_custom,
            )
        except (KeyError, TypeError, ValueError):
            continue
        seen_ids.add(entry["id"])
        out.append(entry)
    return out if out else [dict(b) for b in DEFAULT_PATROL_BANDS]


class EventStore(SQLiteStoreBase):
    """Thread-safe SQLite store for raw IQ capture events and editable noise calibration list.

    Uses natural file-stem primary keys (`id TEXT PRIMARY KEY` derived from `iq_file`) so there
    is no unbounded auto-increment counter (`sqlite_sequence`) and preview WAVs map 1-to-1 to
    their source IQ files (`clips/{stem}.wav`).
    """

    def __init__(self, base_dir: str) -> None:
        self.base_dir = base_dir
        self.clips_dir = os.path.join(base_dir, "clips")
        self.raw_dir = os.path.join(base_dir, "raw_iq")
        os.makedirs(self.clips_dir, exist_ok=True)
        os.makedirs(self.raw_dir, exist_ok=True)
        super().__init__(os.path.join(base_dir, "events.db"))
        self._active_ignores_cache: list[tuple[int, int]] = []
        self._init_db()
        self._refresh_ignore_cache()
        self.sync_with_disk(vacuum_if_changed=True)
        self._vacuum_if_fragmented()

    def _create_tables_locked(self, c: sqlite3.Connection) -> None:
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS raw_captures (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                ended_at TEXT NOT NULL,
                freq_hz INTEGER NOT NULL,
                sample_rate_hz INTEGER NOT NULL,
                duration_sec REAL NOT NULL,
                peak_db REAL NOT NULL,
                noise_floor_db REAL NOT NULL,
                snr_db REAL NOT NULL,
                occupied_bw_hz REAL NOT NULL,
                end_reason TEXT NOT NULL,
                iq_file TEXT NOT NULL,
                meta_file TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                analysis_status TEXT NOT NULL DEFAULT '',
                analysis_json TEXT NOT NULL DEFAULT '{}',
                telemetry_json TEXT NOT NULL DEFAULT '{}',
                preview_json TEXT NOT NULL DEFAULT '{}',
                starred INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS ignore_list (
                id INTEGER PRIMARY KEY,
                freq_hz INTEGER NOT NULL,
                tolerance_hz INTEGER NOT NULL DEFAULT 25000,
                reason TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT 'manual',
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            )
            """
        )

    def _init_db(self) -> None:
        migrated = False
        rename_clips: list[tuple[str, str]] = []
        with self._lock:
            with self._conn() as c:
                self._create_tables_locked(c)

                # Migrate legacy INTEGER AUTOINCREMENT `raw_captures` to natural stem TEXT PK
                cap_info = {r["name"]: r["type"].upper() for r in c.execute("PRAGMA table_info(raw_captures)").fetchall()}
                if "preview_json" not in cap_info:
                    c.execute("ALTER TABLE raw_captures ADD COLUMN preview_json TEXT NOT NULL DEFAULT '{}'")
                if cap_info.get("id", "TEXT") != "TEXT":
                    rows = c.execute("SELECT * FROM raw_captures ORDER BY id ASC").fetchall()
                    c.execute("ALTER TABLE raw_captures RENAME TO _raw_captures_legacy")
                    self._create_tables_locked(c)
                    used_stems: set[str] = set()
                    for r in rows:
                        old_id = r["id"]
                        stem = _capture_stem(r["iq_file"])
                        base_stem = stem
                        suffix_idx = 2
                        while stem in used_stems:
                            stem = f"{base_stem}_{suffix_idx}"
                            suffix_idx += 1
                        used_stems.add(stem)
                        c.execute(
                            """
                            INSERT INTO raw_captures (
                                id, created_at, ended_at, freq_hz, sample_rate_hz, duration_sec,
                                peak_db, noise_floor_db, snr_db, occupied_bw_hz, end_reason,
                                iq_file, meta_file, file_size_bytes, analysis_status,
                                analysis_json, telemetry_json, preview_json, starred
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                stem,
                                r["created_at"],
                                r["ended_at"],
                                int(r["freq_hz"]),
                                int(r["sample_rate_hz"]),
                                float(r["duration_sec"]),
                                float(r["peak_db"]),
                                float(r["noise_floor_db"]),
                                float(r["snr_db"]),
                                float(r["occupied_bw_hz"]),
                                r["end_reason"],
                                r["iq_file"],
                                r["meta_file"],
                                int(r["file_size_bytes"]),
                                r["analysis_status"],
                                r["analysis_json"],
                                r["telemetry_json"],
                                r["preview_json"] if "preview_json" in r.keys() else "{}",
                                int(r["starred"]),
                            ),
                        )
                        old_clip = os.path.join(self.clips_dir, f"cap_{old_id}.wav")
                        new_clip = os.path.join(self.clips_dir, f"{stem}.wav")
                        if os.path.isfile(old_clip) and not os.path.exists(new_clip):
                            rename_clips.append((old_clip, new_clip))
                    c.execute("DROP TABLE _raw_captures_legacy")
                    migrated = True

                # Migrate legacy `ignore_list` off AUTOINCREMENT so `sqlite_sequence` is eliminated
                ig_cols = {r["name"] for r in c.execute("PRAGMA table_info(ignore_list)").fetchall()}
                if "source" not in ig_cols:
                    c.execute("ALTER TABLE ignore_list ADD COLUMN source TEXT NOT NULL DEFAULT 'manual'")
                if "enabled" not in ig_cols:
                    c.execute("ALTER TABLE ignore_list ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1")
                ig_sql_row = c.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='ignore_list'"
                ).fetchone()
                if ig_sql_row and "AUTOINCREMENT" in (ig_sql_row["sql"] or "").upper():
                    ig_rows = c.execute("SELECT * FROM ignore_list ORDER BY freq_hz ASC").fetchall()
                    c.execute("ALTER TABLE ignore_list RENAME TO _ignore_list_legacy")
                    self._create_tables_locked(c)
                    for idx, r in enumerate(ig_rows, start=1):
                        c.execute(
                            """
                            INSERT INTO ignore_list (id, freq_hz, tolerance_hz, reason, source, enabled, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                idx,
                                int(r["freq_hz"]),
                                int(r["tolerance_hz"]),
                                str(r["reason"]),
                                str(r["source"]),
                                int(r["enabled"]),
                                str(r["created_at"]),
                            ),
                        )
                    c.execute("DROP TABLE _ignore_list_legacy")
                    migrated = True

                # Drop empty legacy table from older versions if present
                legacy = c.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='events'"
                ).fetchone()
                if legacy:
                    cnt = int(c.execute("SELECT COUNT(*) FROM events").fetchone()[0])
                    if cnt == 0:
                        c.execute("DROP TABLE events")
                        migrated = True

                self._cleanup_sqlite_sequence_locked(c)

            for old_p, new_p in rename_clips:
                try:
                    os.replace(old_p, new_p)
                except OSError:
                    pass
            if migrated:
                self._vacuum_locked()

    def clip_filename(self, ev_id: str) -> str:
        safe = os.path.basename(str(ev_id).strip())
        return f"{safe}.wav"

    def add_capture(
        self,
        created_at: str,
        ended_at: str,
        freq_hz: int,
        sample_rate_hz: int,
        duration_sec: float,
        peak_db: float,
        noise_floor_db: float,
        snr_db: float,
        occupied_bw_hz: float,
        end_reason: str,
        iq_file: str,
        meta_file: str,
        file_size_bytes: int,
        telemetry: dict[str, Any],
    ) -> dict[str, Any]:
        stem = _capture_stem(iq_file)
        with self._lock, self._conn() as c:
            cap_id = self._alloc_unique_id_locked(c, "raw_captures", stem)
            c.execute(
                """
                INSERT INTO raw_captures (
                    id, created_at, ended_at, freq_hz, sample_rate_hz, duration_sec,
                    peak_db, noise_floor_db, snr_db, occupied_bw_hz, end_reason,
                    iq_file, meta_file, file_size_bytes, analysis_status,
                    analysis_json, telemetry_json, preview_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', '{}', ?, '{}')
                """,
                (
                    cap_id,
                    created_at,
                    ended_at,
                    int(freq_hz),
                    int(sample_rate_hz),
                    round(float(duration_sec), 2),
                    round(float(peak_db), 1),
                    round(float(noise_floor_db), 1),
                    round(float(snr_db), 1),
                    round(float(occupied_bw_hz), 0),
                    str(end_reason),
                    iq_file,
                    meta_file,
                    int(file_size_bytes),
                    json.dumps(telemetry, ensure_ascii=False),
                ),
            )
            row = c.execute("SELECT * FROM raw_captures WHERE id = ?", (cap_id,)).fetchone()
            return self._row_to_dict(row) if row else {}

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        ev_id = str(d["id"])
        d["id"] = ev_id
        d["starred"] = bool(d.get("starred", 0))
        d["freq_text"] = format_frequency(d["freq_hz"])
        d["end_reason_label"] = END_REASON_LABELS.get(d.get("end_reason", ""), d.get("end_reason", ""))
        d["iq_url"] = f"/api/raw/{d['iq_file']}" if d.get("iq_file") else None
        d["meta_url"] = f"/api/raw/{d['meta_file']}" if d.get("meta_file") else None
        d["file_size_mb"] = round(d.get("file_size_bytes", 0) / (1024 * 1024), 2)
        d["telemetry"] = self._parse_json_dict(d.pop("telemetry_json", "{}"))
        raw_prev = self._parse_json_dict(d.pop("preview_json", "{}"))
        d.pop("analysis_json", None)
        d["preview"] = self._build_preview_dict(
            self.clips_dir,
            self.clip_filename(ev_id),
            "/api/clips",
            raw_prev,
            _PREVIEW_META_KEYS,
        )
        return d

    def set_event_preview(self, ev_id: str, preview_meta: dict[str, Any]) -> None:
        """Persist preview demodulation metadata so audio player & '?' tooltip restore on reload."""
        self._update_preview_meta("raw_captures", ev_id, preview_meta, _PREVIEW_META_KEYS)

    def get_event(self, ev_id: str) -> Optional[dict[str, Any]]:
        key = str(ev_id)
        with self._lock:
            stale = False
            with self._conn() as c:
                row = c.execute("SELECT * FROM raw_captures WHERE id = ?", (key,)).fetchone()
                if not row:
                    return None
                iq_file = row["iq_file"]
                if not iq_file or not os.path.isfile(os.path.join(self.raw_dir, iq_file)):
                    c.execute("DELETE FROM raw_captures WHERE id = ?", (key,))
                    if row["meta_file"]:
                        self._remove_file_quietly(os.path.join(self.raw_dir, row["meta_file"]))
                    stale = True
                else:
                    return self._row_to_dict(row)
            if stale:
                self._vacuum_locked()
                self._remove_clips_locked(key)
        return None

    def list_events(self, limit: int = 80) -> list[dict[str, Any]]:
        self.sync_with_disk(vacuum_if_changed=True)
        with self._lock, self._conn() as c:
            rows = c.execute(
                "SELECT * FROM raw_captures ORDER BY created_at DESC, id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def _remove_clips_locked(self, ev_id: str) -> None:
        key = os.path.basename(str(ev_id).strip())
        self._remove_files_by_stem(
            self.clips_dir,
            key,
            {f"{key}.wav", f"cap_{key}.wav"},
            (f"{key}_", f"cap_{key}_"),
        )

    def remove_clips(self, ev_id: str) -> None:
        with self._lock:
            self._remove_clips_locked(ev_id)

    # Backwards-compatible internal alias
    _remove_clips_for_event = remove_clips

    def sync_with_disk(self, vacuum_if_changed: bool = True) -> int:
        """Prune stale DB rows whose raw IQ files were deleted on disk, plus orphan clips/meta."""
        stale_ids: list[str] = []
        orphan_metas: list[str] = []
        valid_ids: set[str] = set()
        with self._lock:
            with self._conn() as c:
                rows = c.execute("SELECT id, iq_file, meta_file FROM raw_captures").fetchall()
                for r in rows:
                    ev_id = str(r["id"])
                    iq_fn = r["iq_file"]
                    if iq_fn and os.path.isfile(os.path.join(self.raw_dir, iq_fn)):
                        valid_ids.add(ev_id)
                    else:
                        stale_ids.append(ev_id)
                        if r["meta_file"]:
                            orphan_metas.append(str(r["meta_file"]))
                if stale_ids:
                    c.executemany("DELETE FROM raw_captures WHERE id = ?", [(i,) for i in stale_ids])
            if stale_ids and vacuum_if_changed:
                self._vacuum_locked()

            for fn in orphan_metas:
                self._remove_file_quietly(os.path.join(self.raw_dir, fn))

            # Clean up orphan .sigmf-meta files in raw_dir whose .sigmf-data is gone
            if os.path.isdir(self.raw_dir):
                try:
                    for fn in os.listdir(self.raw_dir):
                        if fn.endswith(".sigmf-meta"):
                            data_fn = fn[: -len(".sigmf-meta")] + ".sigmf-data"
                            if not os.path.isfile(os.path.join(self.raw_dir, data_fn)):
                                self._remove_file_quietly(os.path.join(self.raw_dir, fn))
                except OSError:
                    pass

            # Clean up orphan preview clips inside lock (eliminates TOCTOU race with preview writers)
            valid_clip_names = {self.clip_filename(vid) for vid in valid_ids}
            self._prune_orphan_wavs_locked(self.clips_dir, valid_clip_names)
        return len(stale_ids)

    def prune_orphan_clips(self) -> int:
        """Backwards-compatible alias for sync_with_disk()."""
        return self.sync_with_disk(vacuum_if_changed=True)

    def delete_event(self, ev_id: str) -> None:
        key = str(ev_id)
        with self._lock:
            with self._conn() as c:
                row = c.execute("SELECT iq_file, meta_file FROM raw_captures WHERE id = ?", (key,)).fetchone()
                if row:
                    for k in ("iq_file", "meta_file"):
                        if row[k]:
                            self._remove_file_quietly(os.path.join(self.raw_dir, row[k]))
                c.execute("DELETE FROM raw_captures WHERE id = ?", (key,))
            self._vacuum_locked()
            self._remove_clips_locked(key)

    def clear_events(self) -> None:
        with self._lock:
            with self._conn() as c:
                rows = c.execute("SELECT iq_file, meta_file FROM raw_captures").fetchall()
                for row in rows:
                    for k in ("iq_file", "meta_file"):
                        if row[k]:
                            self._remove_file_quietly(os.path.join(self.raw_dir, row[k]))
                c.execute("DELETE FROM raw_captures")
            self._vacuum_locked()
            self._clear_dir_files(self.clips_dir)

    # ------------------------------------------------------------------
    # Editable Noise Calibration / Ignore List (Smallest-Free Integer IDs)
    # ------------------------------------------------------------------
    def _refresh_ignore_cache_locked(self, c: sqlite3.Connection) -> None:
        rows = c.execute("SELECT freq_hz, tolerance_hz FROM ignore_list WHERE enabled = 1").fetchall()
        self._active_ignores_cache = [(int(r["freq_hz"]), int(r["tolerance_hz"])) for r in rows]

    def _refresh_ignore_cache(self) -> None:
        with self._lock, self._conn() as c:
            self._refresh_ignore_cache_locked(c)

    @staticmethod
    def _next_free_ignore_id(c: sqlite3.Connection) -> int:
        used = {int(r[0]) for r in c.execute("SELECT id FROM ignore_list").fetchall()}
        nxt = 1
        while nxt in used:
            nxt += 1
        return nxt

    def add_ignore(
        self,
        freq_hz: int,
        tolerance_hz: int = 25_000,
        reason: str = "手动标记噪音",
        source: str = "manual",
    ) -> list[dict[str, Any]]:
        f = int(freq_hz)
        tol = max(1_000, min(500_000, int(tolerance_hz)))
        src = "auto" if source == "auto" else "manual"
        with self._lock, self._conn() as c:
            existing = c.execute("SELECT id, freq_hz, tolerance_hz FROM ignore_list").fetchall()
            for r in existing:
                if abs(f - int(r["freq_hz"])) <= max(tol, int(r["tolerance_hz"])):
                    c.execute(
                        "UPDATE ignore_list SET enabled = 1, reason = ?, tolerance_hz = ? WHERE id = ?",
                        (reason, max(tol, int(r["tolerance_hz"])), int(r["id"])),
                    )
                    self._refresh_ignore_cache_locked(c)
                    return self._list_ignores_locked(c)
            new_id = self._next_free_ignore_id(c)
            c.execute(
                "INSERT INTO ignore_list (id, freq_hz, tolerance_hz, reason, source, enabled, created_at) VALUES (?, ?, ?, ?, ?, 1, ?)",
                (new_id, f, tol, reason, src, time.strftime("%Y-%m-%d %H:%M:%S")),
            )
            self._refresh_ignore_cache_locked(c)
            return self._list_ignores_locked(c)

    def update_ignore(
        self,
        ig_id: int,
        freq_hz: Optional[int] = None,
        tolerance_hz: Optional[int] = None,
        reason: Optional[str] = None,
        enabled: Optional[bool] = None,
    ) -> list[dict[str, Any]]:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM ignore_list WHERE id = ?", (int(ig_id),)).fetchone()
            if row:
                new_f = int(freq_hz) if freq_hz is not None else int(row["freq_hz"])
                new_tol = max(1_000, min(500_000, int(tolerance_hz))) if tolerance_hz is not None else int(row["tolerance_hz"])
                new_reason = str(reason) if reason is not None else str(row["reason"])
                new_en = (1 if enabled else 0) if enabled is not None else int(row["enabled"])
                c.execute(
                    "UPDATE ignore_list SET freq_hz = ?, tolerance_hz = ?, reason = ?, enabled = ? WHERE id = ?",
                    (new_f, new_tol, new_reason, new_en, int(ig_id)),
                )
            self._refresh_ignore_cache_locked(c)
            return self._list_ignores_locked(c)

    def remove_ignore(self, ig_id: int) -> list[dict[str, Any]]:
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM ignore_list WHERE id = ?", (int(ig_id),))
            self._refresh_ignore_cache_locked(c)
            return self._list_ignores_locked(c)

    def clear_ignores(self) -> list[dict[str, Any]]:
        with self._lock:
            with self._conn() as c:
                c.execute("DELETE FROM ignore_list")
            self._active_ignores_cache = []
            self._vacuum_locked()
        return []

    def _list_ignores_locked(self, c: sqlite3.Connection) -> list[dict[str, Any]]:
        rows = c.execute("SELECT * FROM ignore_list ORDER BY freq_hz ASC").fetchall()
        return [
            {
                **dict(r),
                "enabled": bool(r["enabled"]),
                "freq_text": format_frequency(r["freq_hz"]),
            }
            for r in rows
        ]

    def list_ignores(self) -> list[dict[str, Any]]:
        with self._lock, self._conn() as c:
            return self._list_ignores_locked(c)

    def is_ignored(self, freq_hz: int) -> bool:
        f = int(freq_hz)
        with self._lock:
            for ig_f, ig_tol in self._active_ignores_cache:
                if abs(f - ig_f) <= ig_tol:
                    return True
            return False
