"""Persistent frequency bookmarks & quick-jump radio band presets."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class Bookmark:
    name: str
    freq_hz: int
    mode: str = "WFM"
    bandwidth_hz: Optional[int] = None


DEFAULT_BOOKMARKS: list[dict] = [
    {"name": "FM 广播起端", "freq_hz": 88_000_000, "mode": "WFM", "bandwidth_hz": 180_000},
    {"name": "FM 广播中段", "freq_hz": 100_000_000, "mode": "WFM", "bandwidth_hz": 180_000},
    {"name": "航空塔台/ATIS", "freq_hz": 118_500_000, "mode": "AM", "bandwidth_hz": 10_000},
    {"name": "航空应急频道", "freq_hz": 121_500_000, "mode": "AM", "bandwidth_hz": 10_000},
    {"name": "业余 2m 呼叫", "freq_hz": 145_000_000, "mode": "NFM", "bandwidth_hz": 12_500},
    {"name": "海事安全 Ch16", "freq_hz": 156_800_000, "mode": "NFM", "bandwidth_hz": 12_500},
    {"name": "公众对讲机 (409M)", "freq_hz": 409_750_000, "mode": "NFM", "bandwidth_hz": 12_500},
    {"name": "ISM / 遥控 433.92", "freq_hz": 433_920_000, "mode": "NFM", "bandwidth_hz": 25_000},
    {"name": "业余 70cm 呼叫", "freq_hz": 438_500_000, "mode": "NFM", "bandwidth_hz": 12_500},
]

BAND_PRESETS: list[dict] = [
    {"group": "HF 中短波", "label": "中波 AM 广播", "start_hz": 530_000, "end_hz": 1_710_000, "default_hz": 1_000_000, "mode": "AM", "step_hz": 9_000},
    {"group": "HF 中短波", "label": "短波 40m 业余", "start_hz": 7_000_000, "end_hz": 7_200_000, "default_hz": 7_050_000, "mode": "LSB", "step_hz": 1_000},
    {"group": "HF 中短波", "label": "短波 25m 广播", "start_hz": 11_600_000, "end_hz": 12_100_000, "default_hz": 11_600_000, "mode": "AM", "step_hz": 5_000},
    {"group": "HF 中短波", "label": "短波 20m 业余", "start_hz": 14_000_000, "end_hz": 14_350_000, "default_hz": 14_200_000, "mode": "USB", "step_hz": 1_000},
    {"group": "VHF 甚高频", "label": "FM 调频广播", "start_hz": 87_500_000, "end_hz": 108_000_000, "default_hz": 103_200_000, "mode": "WFM", "step_hz": 100_000},
    {"group": "VHF 甚高频", "label": "航空通信", "start_hz": 118_000_000, "end_hz": 137_000_000, "default_hz": 118_500_000, "mode": "AM", "step_hz": 25_000},
    {"group": "VHF 甚高频", "label": "业余 2m", "start_hz": 144_000_000, "end_hz": 148_000_000, "default_hz": 145_000_000, "mode": "NFM", "step_hz": 12_500},
    {"group": "VHF 甚高频", "label": "海事 VHF", "start_hz": 156_000_000, "end_hz": 162_000_000, "default_hz": 156_800_000, "mode": "NFM", "step_hz": 25_000},
    {"group": "UHF 特高频", "label": "公众对讲 409M", "start_hz": 409_750_000, "end_hz": 409_987_500, "default_hz": 409_750_000, "mode": "NFM", "step_hz": 12_500},
    {"group": "UHF 特高频", "label": "业余 70cm", "start_hz": 430_000_000, "end_hz": 440_000_000, "default_hz": 438_500_000, "mode": "NFM", "step_hz": 12_500},
    {"group": "UHF 特高频", "label": "ISM 433.92", "start_hz": 433_050_000, "end_hz": 434_790_000, "default_hz": 433_920_000, "mode": "NFM", "step_hz": 25_000},
]


def parse_frequency(text: str) -> int:
    """Parse human-friendly frequency strings into Hz.

    Examples:
      '98.5'      -> 98_500_000 (numbers < 3000 without unit default to MHz)
      '98.5M'     -> 98_500_000
      '433.92mhz' -> 433_920_000
      '145000k'   -> 145_000_000
      '1.09G'     -> 1_090_000_000
      '100000000' -> 100_000_000
    """
    s = text.strip().replace(" ", "").replace("_", "").replace(",", "")
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([a-zA-Z]*)", s)
    if not m:
        raise ValueError(f"无法解析频率: {text!r}")
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit in ("g", "ghz"):
        return int(round(val * 1e9))
    if unit in ("m", "mhz"):
        return int(round(val * 1e6))
    if unit in ("k", "khz"):
        return int(round(val * 1e3))
    if unit in ("hz", "h"):
        return int(round(val))
    if unit == "":
        # Heuristic: radio users almost always type MHz like "98.5" or "433.92"
        if val < 3000.0:
            return int(round(val * 1e6))
        return int(round(val))
    raise ValueError(f"不支持的频率单位: {unit!r}")


def format_frequency(hz: int) -> str:
    if hz >= 1_000_000:
        return f"{hz / 1e6:.6f} MHz"
    if hz >= 1_000:
        return f"{hz / 1e3:.3f} kHz"
    return f"{hz} Hz"


class BookmarkStore:
    """Thread-safe atomic JSON store for user frequency bookmarks."""

    def __init__(self, path: Optional[str] = None) -> None:
        if path is None:
            base = os.path.dirname(os.path.abspath(__file__))
            path = os.path.join(base, "bookmarks.json")
        self.path = path
        self._lock = threading.RLock()
        self.bookmarks: list[Bookmark] = []
        self.load()

    def load(self) -> None:
        with self._lock:
            if not os.path.exists(self.path):
                self.bookmarks = [Bookmark(**item) for item in DEFAULT_BOOKMARKS]
                self._save_locked()
                return
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.bookmarks = [
                    Bookmark(
                        name=str(item["name"]),
                        freq_hz=int(item["freq_hz"]),
                        mode=str(item.get("mode", "WFM")).upper(),
                        bandwidth_hz=item.get("bandwidth_hz"),
                    )
                    for item in raw
                ]
            except Exception as exc:
                try:
                    shutil.copy2(self.path, f"{self.path}.corrupt")
                except OSError:
                    pass
                print(f"[LiteSDR] bookmarks.json 解析失败 ({exc})，已恢复默认收藏夹", file=sys.stderr)
                self.bookmarks = [Bookmark(**item) for item in DEFAULT_BOOKMARKS]

    def _save_locked(self) -> None:
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = f"{self.path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump([asdict(b) for b in self.bookmarks], f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    def save(self) -> None:
        with self._lock:
            self._save_locked()

    def add(self, name: str, freq_hz: int, mode: str, bandwidth_hz: Optional[int] = None) -> list[dict]:
        with self._lock:
            self.bookmarks.append(
                Bookmark(
                    name=name.strip() or format_frequency(freq_hz),
                    freq_hz=int(freq_hz),
                    mode=mode.upper(),
                    bandwidth_hz=bandwidth_hz,
                )
            )
            self.bookmarks.sort(key=lambda b: b.freq_hz)
            self._save_locked()
            return [asdict(b) for b in self.bookmarks]

    def delete(self, index: int) -> list[dict]:
        with self._lock:
            if 0 <= index < len(self.bookmarks):
                self.bookmarks.pop(index)
                self._save_locked()
            return [asdict(b) for b in self.bookmarks]

    def to_dicts(self) -> list[dict]:
        with self._lock:
            return [asdict(b) for b in self.bookmarks]
