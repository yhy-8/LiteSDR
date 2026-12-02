"""AI model registry, dependency checks, local weight discovery & on-demand HTTP/HF downloader.

All neural denoising model weights are excluded from git and downloaded strictly on demand
via explicit user action in the Web UI (never automatically on startup).
"""

from __future__ import annotations

import importlib.util
import os
import threading
import urllib.request
from typing import Any, Callable, Optional


def normalize_proxy_env() -> None:
    """Normalize Clash/system `socks://` proxy URLs so huggingface_hub/httpx never crashes."""
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        for k in ("ALL_PROXY", "all_proxy"):
            if os.environ.get(k, "").startswith("socks"):
                os.environ.pop(k, None)
    else:
        for k in ("ALL_PROXY", "all_proxy"):
            v = os.environ.get(k, "")
            if v.startswith("socks://"):
                os.environ[k] = "socks5://" + v[len("socks://") :]


normalize_proxy_env()

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

DENOISE_PROFILES: dict[str, dict[str, Any]] = {
    "mossformer2_48k": {
        "label": "MossFormer2 48k 旗舰提纯",
        "sub": "55M 全频带 48kHz 超重型人声提纯 (211 MB)",
        "desc": "55M 参数全频带 48kHz 语音增强旗舰，强力清除强底噪与弱台干扰（离线长窗重叠深度解析）",
        "model": "mossformer2_48k",
    },
    "mpsenet_purify": {
        "label": "MP-SENet 深度提纯",
        "sub": "幅相并行 + 清晰度增强 (8.7 MB)",
        "desc": "幅相并行 Conformer (480ms上下文) + 自适应底噪门控 + 人声清晰度增强",
        "model": "mpsenet",
    },
    "mpsenet_balanced": {
        "label": "MP-SENet 均衡降噪",
        "sub": "保留自然音色与细节 (共用权重)",
        "desc": "幅相并行降噪，保留自然音色与环境细节",
        "model": "mpsenet",
    },
    "gtcrn_fast": {
        "label": "GTCRN 极速降噪",
        "sub": "超轻量超低延迟 (0.6 MB)",
        "desc": "超轻量级超低延迟降噪 (滑动上下文 + 平滑交叉淡化)",
        "model": "gtcrn",
    },
}

MODEL_ORDER: tuple[str, ...] = (
    "mossformer2_48k",
    "mpsenet",
    "gtcrn",
)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "mossformer2_48k": {
        "id": "mossformer2_48k",
        "name": "MossFormer2-SE-48K",
        "desc": "55M 全频带 48kHz 超重型语音提纯模型",
        "size_mb": 211.3,
        "min_bytes": 50_000_000,
        "deps": ("torch", "torchaudio", "einops"),
        "filename": "mossformer2_se_48k.pt",
        "urls": (
            "https://huggingface.co/alibabasglab/MossFormer2_SE_48K/resolve/main/last_best_checkpoint.pt",
        ),
    },
    "mpsenet": {
        "id": "mpsenet",
        "name": "MP-SENet-DNS",
        "desc": "深度提纯 / 均衡降噪轻量模型",
        "size_mb": 8.7,
        "min_bytes": 1_000_000,
        "deps": ("torch", "MPSENet"),
        "repo_id": "JacobLinCool/MP-SENet-DNS",
        "hf_files": ("config.json", "model.safetensors"),
    },
    "gtcrn": {
        "id": "gtcrn",
        "name": "GTCRN-DNS3",
        "desc": "超轻量极速低延迟降噪",
        "size_mb": 0.6,
        "min_bytes": 100_000,
        "deps": ("torch", "einops"),
        "filename": "gtcrn_dns3.tar",
        "urls": (
            "https://raw.githubusercontent.com/Xiaobin-Rong/gtcrn/main/checkpoints/model_trained_on_dns3.tar",
        ),
    },
}

try:
    import torch

    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

HAS_TORCHAUDIO = importlib.util.find_spec("torchaudio") is not None
HAS_EINOPS = importlib.util.find_spec("einops") is not None
HAS_MPSENET = importlib.util.find_spec("MPSENet") is not None

ALL_AI_DEPS: tuple[str, ...] = ("torch", "torchaudio", "einops", "MPSENet")

DEP_MAP: dict[str, bool] = {
    "torch": HAS_TORCH,
    "torchaudio": HAS_TORCHAUDIO,
    "einops": HAS_EINOPS,
    "MPSENet": HAS_MPSENET,
}


class AIModelUnavailableError(RuntimeError):
    """Raised when an AI feature is requested without installed deps or downloaded weights."""

    def __init__(self, message: str, code: str = "MODEL_NOT_DOWNLOADED") -> None:
        super().__init__(message)
        self.code = code


class ModelDownloadManager:
    """Manages local model discovery, dependency checks, and on-demand background downloads."""

    def __init__(self, on_downloaded: Optional[Callable[[str], None]] = None) -> None:
        self._on_downloaded = on_downloaded
        self._dl_lock = threading.Lock()
        self._dl_state: dict[str, dict[str, Any]] = {
            mid: {
                "downloading": False,
                "progress": 0.0,
                "downloaded_bytes": 0,
                "total_bytes": 0,
                "stage": "",
                "error": None,
            }
            for mid in MODEL_ORDER
        }

    @staticmethod
    def missing_deps_for(model_id: str) -> list[str]:
        spec = MODEL_SPECS[model_id]
        return [d for d in spec["deps"] if not DEP_MAP.get(d, False)]

    @staticmethod
    def model_file_path(model_id: str) -> str:
        return os.path.join(MODELS_DIR, MODEL_SPECS[model_id]["filename"])

    @staticmethod
    def _is_hf_repo_cached(repo_id: str, files: tuple[str, ...]) -> bool:
        try:
            from huggingface_hub import try_to_load_from_cache

            for fn in files:
                p = try_to_load_from_cache(repo_id, fn)
                if not (isinstance(p, str) and os.path.isfile(p)):
                    return False
            return True
        except Exception:
            hub_root = os.path.join(
                os.path.expanduser("~"),
                ".cache",
                "huggingface",
                "hub",
                f"models--{repo_id.replace('/', '--')}",
                "snapshots",
            )
            if os.path.isdir(hub_root):
                for snap in os.listdir(hub_root):
                    snap_dir = os.path.join(hub_root, snap)
                    if all(os.path.isfile(os.path.join(snap_dir, fn)) for fn in files):
                        return True
            return False

    @classmethod
    def is_model_downloaded(cls, model_id: str) -> bool:
        spec = MODEL_SPECS.get(model_id)
        if not spec:
            return False
        if "repo_id" in spec:
            hf_files = tuple(spec.get("hf_files", ("config.json", "model.safetensors")))
            return cls._is_hf_repo_cached(spec["repo_id"], hf_files)
        path = os.path.join(MODELS_DIR, spec["filename"])
        min_bytes = int(spec.get("min_bytes", 10_000))
        return os.path.isfile(path) and os.path.getsize(path) >= min_bytes

    def check_model_ready(self, model_id: str, purpose_hint: str = "AI 降噪") -> tuple[bool, str, str]:
        spec = MODEL_SPECS[model_id]
        missing = self.missing_deps_for(model_id)
        if missing:
            return (
                False,
                "MISSING_DEPS",
                f"缺少 {purpose_hint} 依赖 ({', '.join(missing)})，请先安装: pip install {' '.join(missing)}",
            )
        if not self.is_model_downloaded(model_id):
            return (
                False,
                "MODEL_NOT_DOWNLOADED",
                f"模型 {spec['name']} 尚未下载，请先在「AI 降噪」中下载权重 ({spec['size_mb']} MB)",
            )
        return True, "OK", ""

    def check_profile_ready(self, profile: str) -> tuple[bool, str, str]:
        spec_p = DENOISE_PROFILES.get(profile) or DENOISE_PROFILES["mpsenet_purify"]
        return self.check_model_ready(spec_p["model"], purpose_hint="AI 降噪")

    def get_models_status(self, is_loaded_fn: Callable[[str], bool]) -> list[dict[str, Any]]:
        with self._dl_lock:
            dl_snap = {k: dict(v) for k, v in self._dl_state.items()}
        out: list[dict[str, Any]] = []
        for mid in MODEL_ORDER:
            spec = MODEL_SPECS[mid]
            missing = self.missing_deps_for(mid)
            dl = dl_snap[mid]
            out.append(
                {
                    "id": mid,
                    "name": spec["name"],
                    "desc": spec["desc"],
                    "size_mb": spec["size_mb"],
                    "deps_ok": len(missing) == 0,
                    "missing_deps": missing,
                    "downloaded": self.is_model_downloaded(mid),
                    "loaded": bool(is_loaded_fn(mid)),
                    "downloading": bool(dl["downloading"]),
                    "progress": round(float(dl["progress"]), 3),
                    "downloaded_bytes": int(dl["downloaded_bytes"]),
                    "total_bytes": int(dl["total_bytes"]),
                    "stage": dl["stage"],
                    "error": dl["error"],
                }
            )
        return out

    def _set_dl(self, mid: str, **kwargs: Any) -> None:
        with self._dl_lock:
            self._dl_state[mid].update(kwargs)

    def _download_http_with_mirrors(self, mid: str, urls: tuple[str, ...], dst_path: str, min_bytes: int) -> None:
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        tmp_path = dst_path + ".tmp"
        last_exc: Optional[Exception] = None

        for url in urls:
            for attempt in range(2):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "LiteSDR/1.0"})
                    self._set_dl(mid, stage="正在连接...", progress=0.02, error=None)
                    with urllib.request.urlopen(req, timeout=45) as resp:
                        total = int(resp.headers.get("Content-Length") or 0)
                        downloaded = 0
                        self._set_dl(mid, stage="下载中...", total_bytes=total)
                        with open(tmp_path, "wb") as f:
                            while True:
                                chunk = resp.read(262_144)
                                if not chunk:
                                    break
                                f.write(chunk)
                                downloaded += len(chunk)
                                if total > 0:
                                    prog = min(0.95, downloaded / float(total))
                                else:
                                    est = max(1.0, float(MODEL_SPECS[mid]["size_mb"]) * 1024 * 1024)
                                    prog = min(0.92, downloaded / est)
                                self._set_dl(mid, downloaded_bytes=downloaded, progress=prog)
                    if os.path.getsize(tmp_path) < min_bytes:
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
                    if attempt == 0:
                        self._set_dl(mid, stage="重试连接...")
        raise last_exc or RuntimeError("下载失败")

    def _download_worker(self, model_ids: list[str]) -> None:
        for mid in model_ids:
            spec = MODEL_SPECS[mid]
            try:
                self._set_dl(
                    mid,
                    downloading=True,
                    progress=0.02,
                    downloaded_bytes=0,
                    total_bytes=0,
                    stage="准备下载...",
                    error=None,
                )
                if "repo_id" in spec:
                    from huggingface_hub import hf_hub_download

                    hf_files = tuple(spec.get("hf_files", ("config.json", "model.safetensors")))
                    for idx, fn in enumerate(hf_files):
                        stage = "下载配置..." if idx == 0 else f"下载权重 ({spec['size_mb']} MB)..."
                        prog = 0.12 if idx == 0 else 0.35
                        self._set_dl(mid, stage=stage, progress=prog)
                        hf_hub_download(repo_id=spec["repo_id"], filename=fn, local_files_only=False)
                    self._set_dl(mid, stage="加载到计算设备...", progress=0.95)
                else:
                    dst = self.model_file_path(mid)
                    self._download_http_with_mirrors(
                        mid,
                        tuple(spec["urls"]),
                        dst,
                        min_bytes=int(spec.get("min_bytes", 10_000)),
                    )
                    self._set_dl(mid, stage="加载模型...", progress=0.96)

                if self._on_downloaded is not None:
                    self._on_downloaded(mid)
                self._set_dl(mid, downloading=False, progress=1.0, stage="已就绪", error=None)
            except Exception as exc:
                self._set_dl(mid, downloading=False, progress=0.0, stage="下载失败", error=str(exc))

    def start_download(self, model_id: str = "all") -> bool:
        """Enqueue background download for one model ID or `'all'`; returns True if any started."""
        if model_id in ("all", "all_denoise"):
            targets = [
                mid
                for mid in MODEL_ORDER
                if not self.missing_deps_for(mid) and not self.is_model_downloaded(mid)
            ]
            if not targets:
                if not any(not self.missing_deps_for(mid) for mid in MODEL_ORDER):
                    raise RuntimeError(f"请先安装 AI 降噪可选依赖: pip install {' '.join(ALL_AI_DEPS)}")
                return False
        else:
            if model_id not in MODEL_SPECS:
                raise ValueError(f"未知的模型 ID: {model_id}")
            missing = self.missing_deps_for(model_id)
            if missing:
                raise RuntimeError(f"缺少依赖 ({', '.join(missing)})，请先执行: pip install {' '.join(missing)}")
            targets = [model_id]

        to_start: list[str] = []
        with self._dl_lock:
            for mid in targets:
                if not self._dl_state[mid]["downloading"]:
                    self._dl_state[mid]["downloading"] = True
                    self._dl_state[mid]["progress"] = 0.01
                    self._dl_state[mid]["stage"] = "排队中..."
                    self._dl_state[mid]["error"] = None
                    to_start.append(mid)

        if to_start:
            threading.Thread(
                target=self._download_worker,
                args=(to_start,),
                name=f"ai-dl-{'-'.join(to_start)}",
                daemon=True,
            ).start()
            return True
        return False
