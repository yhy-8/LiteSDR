"""Shared zero-dependency HTTP model downloader & proxy normalizer.

Used by both AI denoise (`ai_registry.py`) and Sentinel speech recognition
(`recognition_models.py`) without pulling heavy ML dependencies on import.
"""

from __future__ import annotations

import os
import urllib.request
from typing import Callable, Optional, Sequence


def normalize_proxy_env() -> None:
    """Normalize Clash/system `socks://` proxy URLs so urllib/huggingface_hub/httpx work cleanly."""
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        for k in ("ALL_PROXY", "all_proxy"):
            if os.environ.get(k, "").startswith("socks"):
                os.environ.pop(k, None)
    else:
        for k in ("ALL_PROXY", "all_proxy"):
            v = os.environ.get(k, "")
            if v.startswith("socks://"):
                os.environ[k] = "socks5://" + v[len("socks://") :]


def download_http_file(
    urls: Sequence[str],
    dst_path: str,
    min_bytes: int,
    *,
    timeout: float = 60.0,
    estimated_bytes: int = 0,
    progress_lo: float = 0.02,
    progress_hi: float = 0.95,
    on_stage: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[float, int, int], None]] = None,
) -> None:
    """Download a file via HTTP with retries, progress callbacks, size check & atomic replace."""
    normalize_proxy_env()
    parent = os.path.dirname(os.path.abspath(dst_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = dst_path + ".tmp"
    last_exc: Optional[Exception] = None
    est_total = max(1, int(estimated_bytes or (int(min_bytes) * 2)))

    for url in urls:
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "LiteSDR/1.0"})
                if on_stage:
                    on_stage("正在连接...")
                if on_progress:
                    on_progress(progress_lo, 0, 0)
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    total = int(resp.headers.get("Content-Length") or 0)
                    done = 0
                    if on_stage:
                        on_stage("下载中...")
                    if on_progress:
                        on_progress(progress_lo, 0, total)
                    with open(tmp_path, "wb") as f:
                        while True:
                            chunk = resp.read(262_144)
                            if not chunk:
                                break
                            f.write(chunk)
                            done += len(chunk)
                            if total > 0:
                                frac = min(0.98, done / float(total))
                            else:
                                frac = min(0.92, done / float(est_total))
                            if on_progress:
                                on_progress(
                                    progress_lo + (progress_hi - progress_lo) * frac,
                                    done,
                                    total,
                                )
                if os.path.getsize(tmp_path) < int(min_bytes):
                    raise RuntimeError("下载的文件不完整或为空")
                os.replace(tmp_path, dst_path)
                return
            except Exception as exc:
                last_exc = exc
                try:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except OSError:
                    pass
                if attempt == 0 and on_stage:
                    on_stage("重试连接...")
    raise last_exc or RuntimeError("下载失败")
