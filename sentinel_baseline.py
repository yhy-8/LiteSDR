"""Thread-safe RF environment baseline, cooldown, and auto-threshold state tracker
for the autonomous Sentinel cyclic monitor.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional

DEFAULT_BUCKET_HZ = 25_000
DEFAULT_BASELINE_TOL_HZ = 30_000


def _empty_auto_stats() -> dict[str, Any]:
    return {
        "floor_db": None,
        "sigma_db": None,
        "auto_snr_db": None,
        "strong_snr_db": None,
        "auto_min_peak_db": None,
        "strong_min_peak_db": None,
        "source_label": "待分析",
    }


class SentinelBaselineTracker:
    """Tracks steady background RF carriers, burst confirmation counters,
    per-frequency expiration cooldowns, and smoothed per-band CFAR RF statistics.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._baseline: list[dict[str, Any]] = []
        self._baseline_passes: dict[str, int] = {}
        self._baseline_ready: set[str] = set()
        self._pending_sudden: dict[int, int] = {}
        self._cooldown: dict[int, tuple[float, int]] = {}  # freq_hz -> (expires_at_mono, tol_hz)
        self._band_rf_stats: dict[str, dict[str, float]] = {}
        self._auto_stats: dict[str, Any] = _empty_auto_stats()

    @staticmethod
    def bucket(freq_hz: int, bucket_hz: int = DEFAULT_BUCKET_HZ) -> int:
        step = max(1_000, int(bucket_hz))
        return int(round(freq_hz / float(step))) * step

    @property
    def baseline_count(self) -> int:
        with self._lock:
            return len(self._baseline)

    def clear(self) -> None:
        with self._lock:
            self._baseline.clear()
            self._baseline_passes.clear()
            self._baseline_ready.clear()
            self._pending_sudden.clear()
            self._cooldown.clear()

    def remove_band(self, band_key: str) -> None:
        with self._lock:
            self._baseline_passes.pop(band_key, None)
            self._baseline_ready.discard(band_key)
            self._baseline = [e for e in self._baseline if e.get("band_key") != band_key]

    def is_ready(self, band_key: str) -> bool:
        with self._lock:
            return band_key in self._baseline_ready

    def get_pass_count(self, band_key: str) -> int:
        with self._lock:
            return self._baseline_passes.get(band_key, 0)

    def advance_pass(self, band_key: str, req_passes: int) -> tuple[int, bool]:
        """Increment baseline learning pass counter; returns `(done_passes, is_now_ready)`."""
        with self._lock:
            done = self._baseline_passes.get(band_key, 0) + 1
            self._baseline_passes[band_key] = done
            ready = done >= int(req_passes)
            if ready:
                self._baseline_ready.add(band_key)
            return done, ready

    def upsert(
        self,
        freq_hz: int,
        snr_db: float,
        band_key: str,
        tol_hz: int = DEFAULT_BASELINE_TOL_HZ,
    ) -> None:
        """Record or refine a steady background signal with neighbor-tolerant frequency matching."""
        f = int(freq_hz)
        s = float(snr_db)
        with self._lock:
            best = None
            best_diff = tol_hz + 1
            for entry in self._baseline:
                diff = abs(entry["freq_hz"] - f)
                if diff <= tol_hz and diff < best_diff:
                    best = entry
                    best_diff = diff
            if best is None:
                self._baseline.append(
                    {
                        "freq_hz": f,
                        "max_snr": s,
                        "ema_snr": s,
                        "jitter_db": 1.5,
                        "hits": 1,
                        "quiet_passes": 0,
                        "band_key": band_key,
                    }
                )
            else:
                delta = abs(s - best["ema_snr"])
                best["ema_snr"] = best["ema_snr"] * 0.72 + s * 0.28
                best["max_snr"] = max(best["max_snr"] * 0.99, s)
                best["jitter_db"] = max(1.0, min(8.0, best["jitter_db"] * 0.75 + delta * 0.25))
                best["hits"] += 1
                best["quiet_passes"] = 0

    def decay_region(
        self,
        seen_freqs: list[int],
        f_lo: int,
        f_hi: int,
        tol_hz: int = DEFAULT_BASELINE_TOL_HZ,
        max_quiet: int = 6,
    ) -> None:
        with self._lock:
            kept: list[dict[str, Any]] = []
            for entry in self._baseline:
                ef = entry["freq_hz"]
                if f_lo <= ef <= f_hi:
                    if any(abs(sf - ef) <= tol_hz for sf in seen_freqs):
                        entry["quiet_passes"] = 0
                        kept.append(entry)
                    else:
                        entry["quiet_passes"] += 1
                        if entry["quiet_passes"] < max_quiet:
                            kept.append(entry)
                else:
                    kept.append(entry)
            self._baseline = kept

    def is_sudden_candidate(
        self,
        freq_hz: int,
        snr_db: float,
        tol_hz: int = DEFAULT_BASELINE_TOL_HZ,
    ) -> bool:
        """Reliable sudden/burst check:
        1. Neighbor-tolerant matching (+-tol_hz) prevents FFT/bucket boundary jitter false triggers.
        2. Existing baseline carriers only re-trigger if they surge well above max_snr + fading jitter.
        """
        with self._lock:
            matches = [e for e in self._baseline if abs(e["freq_hz"] - freq_hz) <= tol_hz]
            if not matches:
                return True
            ref_max = max(e["max_snr"] for e in matches)
            ref_jitter = max(e["jitter_db"] for e in matches)
        surge_margin = max(9.0, 2.5 * ref_jitter)
        return float(snr_db) >= (ref_max + surge_margin)

    def confirm_pending(self, bucket_key: int, required: int = 2) -> bool:
        """Increment consecutive-frame confirmation counter; returns True and resets once `required` hits reached."""
        with self._lock:
            cnt = self._pending_sudden.get(bucket_key, 0) + 1
            if cnt >= required:
                self._pending_sudden.pop(bucket_key, None)
                return True
            self._pending_sudden[bucket_key] = cnt
            return False

    def prune_pending(self, active_buckets: set[int]) -> None:
        with self._lock:
            for b in list(self._pending_sudden.keys()):
                if b not in active_buckets:
                    self._pending_sudden.pop(b, None)

    def in_cooldown(self, freq_hz: int, tol_hz: int = DEFAULT_BUCKET_HZ, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else float(now)
        f = int(freq_hz)
        tol = max(1_000, int(tol_hz))
        with self._lock:
            for cf, (exp_ts, ctol) in list(self._cooldown.items()):
                if t >= exp_ts:
                    self._cooldown.pop(cf, None)
                elif abs(f - cf) <= max(tol, ctol):
                    return True
            return False

    def mark_cooldown(
        self,
        freq_hz: int,
        duration_sec: float,
        tol_hz: int = DEFAULT_BUCKET_HZ,
        now: Optional[float] = None,
    ) -> None:
        dur = float(duration_sec)
        if dur <= 0.0:
            return
        t = time.monotonic() if now is None else float(now)
        with self._lock:
            self._cooldown[int(freq_hz)] = (t + dur, max(1_000, int(tol_hz)))

    def update_auto_stats(self, band_key: str, label: str, stats: dict[str, float]) -> dict[str, float]:
        with self._lock:
            prev = self._band_rf_stats.get(band_key)
            if prev is None:
                merged = dict(stats)
            else:
                alpha = 0.35
                merged = {
                    "floor_db": round(prev["floor_db"] * (1 - alpha) + stats["floor_db"] * alpha, 1),
                    "sigma_db": round(prev["sigma_db"] * (1 - alpha) + stats["sigma_db"] * alpha, 2),
                    "auto_snr_db": round(prev["auto_snr_db"] * (1 - alpha) + stats["auto_snr_db"] * alpha, 1),
                    "strong_snr_db": round(prev["strong_snr_db"] * (1 - alpha) + stats["strong_snr_db"] * alpha, 1),
                    "auto_min_peak_db": round(
                        prev["auto_min_peak_db"] * (1 - alpha) + stats["auto_min_peak_db"] * alpha, 1
                    ),
                    "strong_min_peak_db": round(
                        prev["strong_min_peak_db"] * (1 - alpha) + stats["strong_min_peak_db"] * alpha, 1
                    ),
                }
            self._band_rf_stats[band_key] = merged
            self._auto_stats = {**merged, "source_label": label}
            return merged

    def get_auto_stats_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._auto_stats)
