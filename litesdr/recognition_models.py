"""Optional Silero VAD model registry, local discovery & on-demand downloader.

Mirrors the AI denoise optional-model principle: model weights are never tracked in
git. Silero VAD is the sole model for Sentinel speech-recognition mode, uses
sherpa-onnx as an optional runtime dependency, and is only downloaded after explicit
user action in the Web UI.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import threading
from typing import Any

from . import PROJECT_ROOT
from .model_download import download_http_file, normalize_proxy_env

normalize_proxy_env()

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RECOGNITION_MODEL_ORDER: tuple[str, ...] = ("silero_vad",)

RECOGNITION_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "silero_vad": {
        "id": "silero_vad",
        "name": "Silero VAD",
        "desc": "语音活动检测模型（组合语音识别的核心门限）",
        "size_mb": 0.6,
        "min_bytes": 500_000,
        "filename": "silero_vad.onnx",
        "required": True,
        "urls": (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
        ),
    },
}

OPTIONAL_INSTALL_CMD = "pip install sherpa-onnx"


def has_sherpa_onnx() -> bool:
    try:
        if importlib.util.find_spec("sherpa_onnx") is not None:
            return True
        importlib.invalidate_caches()
        return importlib.util.find_spec("sherpa_onnx") is not None
    except Exception:
        return False


class RecognitionModelManager:
    """Thread-safe local model discovery and background downloader for Silero VAD."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, dict[str, Any]] = {
            mid: {
                "downloading": False,
                "progress": 0.0,
                "downloaded_bytes": 0,
                "total_bytes": 0,
                "stage": "",
                "error": None,
            }
            for mid in RECOGNITION_MODEL_ORDER
        }

    @staticmethod
    def model_path(model_id: str = "silero_vad") -> str:
        spec = RECOGNITION_MODEL_SPECS[model_id]
        return os.path.join(MODELS_DIR, spec["filename"])

    @staticmethod
    def is_model_downloaded(model_id: str = "silero_vad") -> bool:
        spec = RECOGNITION_MODEL_SPECS.get(model_id)
        if not spec:
            return False
        path = os.path.join(MODELS_DIR, spec["filename"])
        try:
            return os.path.isfile(path) and os.path.getsize(path) >= int(spec.get("min_bytes", 10_000))
        except OSError:
            return False

    @classmethod
    def vad_model_path(cls) -> str:
        return cls.model_path("silero_vad") if cls.is_model_downloaded("silero_vad") else ""

    @classmethod
    def missing_deps(cls) -> list[str]:
        return [] if has_sherpa_onnx() else ["sherpa-onnx"]

    @classmethod
    def core_ready(cls) -> bool:
        return has_sherpa_onnx() and cls.is_model_downloaded("silero_vad")

    def _set(self, mid: str, **kwargs: Any) -> None:
        with self._lock:
            self._state[mid].update(kwargs)

    def status(self) -> dict[str, Any]:
        with self._lock:
            dl = {k: dict(v) for k, v in self._state.items()}
        missing = self.missing_deps()
        models: list[dict[str, Any]] = []
        for mid in RECOGNITION_MODEL_ORDER:
            spec = RECOGNITION_MODEL_SPECS[mid]
            state = dl[mid]
            models.append(
                {
                    "id": mid,
                    "name": spec["name"],
                    "desc": spec["desc"],
                    "size_mb": spec["size_mb"],
                    "required": bool(spec.get("required")),
                    "deps_ok": not missing,
                    "missing_deps": missing,
                    "downloaded": self.is_model_downloaded(mid),
                    "downloading": bool(state["downloading"]),
                    "progress": round(float(state["progress"]), 3),
                    "downloaded_bytes": int(state["downloaded_bytes"]),
                    "total_bytes": int(state["total_bytes"]),
                    "stage": state["stage"],
                    "error": state["error"],
                }
            )
        return {
            "deps_ok": not missing,
            "missing_deps": missing,
            "install_cmd": OPTIONAL_INSTALL_CMD,
            "core_ready": self.core_ready(),
            "models_dir": MODELS_DIR,
            "any_downloading": any(bool(x["downloading"]) for x in dl.values()),
            "models": models,
        }

    def _download_worker(self, model_ids: list[str]) -> None:
        for mid in model_ids:
            spec = RECOGNITION_MODEL_SPECS[mid]
            try:
                self._set(
                    mid,
                    downloading=True,
                    progress=0.01,
                    downloaded_bytes=0,
                    total_bytes=0,
                    stage="准备下载...",
                    error=None,
                )
                dst = os.path.join(MODELS_DIR, spec["filename"])
                est = int(max(1.0, float(spec["size_mb"]) * 1024 * 1024))
                download_http_file(
                    tuple(spec["urls"]),
                    dst,
                    int(spec.get("min_bytes", 10_000)),
                    timeout=60.0,
                    estimated_bytes=est,
                    progress_lo=0.02,
                    progress_hi=0.96,
                    on_stage=lambda s, _m=mid: self._set(_m, stage=s, error=None),
                    on_progress=lambda p, d, t, _m=mid: self._set(
                        _m, progress=p, downloaded_bytes=d, total_bytes=t
                    ),
                )
                self._set(mid, stage="校验模型...", progress=0.98)
                if not self.is_model_downloaded(mid):
                    raise RuntimeError("模型文件校验失败")
                self._set(mid, downloading=False, progress=1.0, stage="已就绪", error=None)
            except Exception as exc:
                self._set(mid, downloading=False, progress=0.0, stage="下载失败", error=str(exc))

    def start_download(self, model_id: str = "all", *, force: bool = False) -> bool:
        if model_id in ("all", "all_recognition"):
            if self.missing_deps():
                raise RuntimeError(f"缺少依赖 (sherpa-onnx)，请先执行: {OPTIONAL_INSTALL_CMD}")
            targets = [
                mid for mid in RECOGNITION_MODEL_ORDER if force or not self.is_model_downloaded(mid)
            ]
            if not targets:
                return False
        else:
            if model_id not in RECOGNITION_MODEL_SPECS:
                raise ValueError(f"未知的语音识别模型 ID: {model_id}")
            if self.missing_deps():
                raise RuntimeError(f"缺少依赖 (sherpa-onnx)，请先执行: {OPTIONAL_INSTALL_CMD}")
            if not force and self.is_model_downloaded(model_id):
                return False
            targets = [model_id]
        to_start: list[str] = []
        with self._lock:
            for mid in targets:
                if not self._state[mid]["downloading"]:
                    self._state[mid].update(
                        downloading=True,
                        progress=0.01,
                        downloaded_bytes=0,
                        total_bytes=0,
                        stage="排队中...",
                        error=None,
                    )
                    to_start.append(mid)
        if not to_start:
            return False
        threading.Thread(
            target=self._download_worker,
            args=(to_start,),
            name=f"recog-dl-{'-'.join(to_start)}",
            daemon=True,
        ).start()
        return True
