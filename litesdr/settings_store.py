"""Thread-safe persistent JSON settings store with factory defaults for LiteSDR."""

from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import threading
from typing import Any, Optional

from . import PROJECT_ROOT

DEFAULT_RECOGNITION_CONFIG: dict[str, Any] = {
    "min_vad_sec": 0.8,
    "min_vad_ratio": 0.05,
    "peak_snr_min_db": 5.5,
    "suppress_threshold": 2,
    "suppress_sec": 1800.0,
}

DEFAULT_PATROL_BANDS: list[dict[str, Any]] = [
    {"id": "fm", "label": "FM 广播 (88-108M)", "start_hz": 87_500_000, "end_hz": 108_000_000, "step_hz": 100_000, "enabled": False, "custom": False},
    {"id": "air", "label": "航空通信 (118-137M)", "start_hz": 118_000_000, "end_hz": 137_000_000, "step_hz": 25_000, "enabled": False, "custom": False},
    {"id": "2m", "label": "业余 2m (144-148M)", "start_hz": 144_000_000, "end_hz": 148_000_000, "step_hz": 12_500, "enabled": False, "custom": False},
    {"id": "409m", "label": "公众对讲 (409.75-410M)", "start_hz": 409_750_000, "end_hz": 410_000_000, "step_hz": 12_500, "enabled": False, "custom": False},
    {"id": "70cm", "label": "业余 70cm (430-440M)", "start_hz": 430_000_000, "end_hz": 440_000_000, "step_hz": 12_500, "enabled": False, "custom": False},
    {"id": "ism433", "label": "ISM 遥控 (433-434.8M)", "start_hz": 433_050_000, "end_hz": 434_790_000, "step_hz": 25_000, "enabled": False, "custom": False},
    {"id": "sw25", "label": "短波 25m (11.5-12.1M)", "start_hz": 11_500_000, "end_hz": 12_100_000, "step_hz": 5_000, "enabled": False, "custom": False},
]


def get_default_settings() -> dict[str, Any]:
    return {
        "tuner": {
            "tuned_freq_hz": 100_000_000,
            "mode": "WFM",
            "bandwidth_hz": 220_000,
            "step_hz": 100_000,
            "tune_mode": "free",
        },
        "audio": {
            "volume": 0.8,
            "muted": False,
            "squelch_db": None,
        },
        "ai": {
            "denoise_enabled": False,
            "denoise_strength": 0.92,
            "denoise_profile": "mpsenet_purify",
        },
        "hardware": {
            "sample_rate_hz": 2_400_000,
            "gain_db": None,
            "if_bandwidth_hz": None,
            "ppm": 0.0,
            "fft_size": 4096,
        },
        "recording": {
            "pre_record_enabled": True,
            "pre_record_sec": 30.0,
            "iq_mode": "full_span",
            "iq_bandwidth_hz": 0,
        },
        "sentinel": {
            "watch_mode": "patrol",
            "strategy": "sudden",
            "noise_filter_mode": "balanced",
            "monitor_audio": True,
            "monitor_mode": "AUTO",
            "threshold_mode": "auto",
            "manual_floor_db": None,
            "manual_snr_db": 9.0,
            "manual_strong_snr_db": 14.0,
            "bands": [dict(b) for b in DEFAULT_PATROL_BANDS],
            "hangover_sec": 2.5,
            "max_record_sec": 60.0,
            "cooldown_sec": 45.0,
            "recognition": dict(DEFAULT_RECOGNITION_CONFIG),
        },
        "ui": {
            "db_view_min": None,
            "db_view_max": None,
            "scan_start": "88.0",
            "scan_end": "108.0",
            "scan_step_khz": 100,
            "scan_snr": 7,
            "bandplan_enabled": True,
            "custom_bandplan": [],
        },
    }


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    if not isinstance(override, dict):
        return out
    for k, v in override.items():
        if k not in out:
            continue
        if isinstance(v, dict) and isinstance(out[k], dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class SettingsStore:
    """Atomic JSON persistence for all LiteSDR configuration."""

    def __init__(self, path: Optional[str] = None, persist: bool = True) -> None:
        if path is None:
            path = os.path.join(PROJECT_ROOT, "settings.json")
        self.path = path
        self.persist = bool(persist)
        self._lock = threading.RLock()
        self._data: dict[str, Any] = get_default_settings()
        self.load()

    def load(self) -> dict[str, Any]:
        with self._lock:
            defaults = get_default_settings()
            if not os.path.exists(self.path):
                self._data = defaults
                if self.persist:
                    self._save_locked()
                return copy.deepcopy(self._data)
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self._data = _deep_merge(defaults, raw)
            except Exception as exc:
                if self.persist:
                    try:
                        shutil.copy2(self.path, f"{self.path}.corrupt")
                    except OSError:
                        pass
                print(f"[LiteSDR] settings.json 解析失败 ({exc})，已回退默认配置", file=sys.stderr)
                self._data = defaults
            return copy.deepcopy(self._data)

    def _save_locked(self) -> None:
        if not self.persist:
            return
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def get_all(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    def get_section(self, section: str) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data.get(section, {}))

    def update_section(self, section: str, values: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            cur = self._data.get(section)
            if not isinstance(cur, dict):
                cur = {}
            for k, v in values.items():
                cur[k] = copy.deepcopy(v)
            self._data[section] = cur
            self._save_locked()
            return copy.deepcopy(cur)

    def reset_defaults(self) -> dict[str, Any]:
        with self._lock:
            self._data = get_default_settings()
            self._save_locked()
            return copy.deepcopy(self._data)
