"""GPU/CPU Neural Audio Denoising Engine.

Supports three on-demand downloadable neural denoising models:
  - MossFormer2-SE-48K (55M, 48kHz Full-Band): flagship heavy voice purification for weak/noisy radio
  - MP-SENet-DNS (8.7M, 16kHz): balanced / purified Conformer speech denoiser
  - GTCRN-DNS3 (0.6M, 16kHz): ultra-low-latency lightweight denoiser

All model weights are downloaded purely on demand via the Web UI (zero git weights).
Core SDR features operate cleanly with zero AI packages installed (`numpy` + `scipy` only).
"""

from __future__ import annotations

import math
import os
import threading
from typing import Any, Callable, Optional

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from .ai_registry import (
    ALL_AI_DEPS,
    AIModelUnavailableError,
    DENOISE_PROFILES,
    DEP_MAP,
    HAS_TORCH,
    HAS_TORCHAUDIO,
    MODEL_ORDER,
    MODEL_SPECS,
    ModelDownloadManager,
    torch,
)
from .audio_stream import write_wav_f32
from .band_scanner import extract_rf_telemetry
from .dsp import demodulate_iq_offline, resample_audio

if HAS_TORCHAUDIO:
    import torchaudio
else:
    torchaudio = None  # type: ignore[assignment]

__all__ = [
    "AIModelUnavailableError",
    "DENOISE_PROFILES",
    "GPUNeuralEngine",
    "MODEL_ORDER",
    "MODEL_SPECS",
    "render_demod_preview_wav",
]


def render_demod_preview_wav(
    iq: np.ndarray,
    sample_rate_hz: int,
    out_path: str,
    *,
    mode: str,
    bandwidth_hz: Optional[int] = None,
    vfo_offset_hz: float = 0.0,
    denoise: bool = False,
    denoise_profile: str = "mpsenet_purify",
    denoise_strength: float = 0.92,
    ai: Optional["GPUNeuralEngine"] = None,
    on_before_replace: Optional[Callable[[], None]] = None,
) -> tuple[int, int, float, str]:
    """Offline demodulate IQ + optional 48 kHz AI denoise + atomic mono WAV write.

    Computes denoising and writes to a `.tmp` file *before* invoking `on_before_replace()`
    and atomically `os.replace()`-ing `out_path`, so failures never destroy an existing preview.
    Returns `(n_frames, used_bandwidth_hz, effective_strength, profile_label)`.
    """
    mode_u = mode.upper()
    audio_48k, used_bw = demodulate_iq_offline(
        iq,
        int(sample_rate_hz),
        mode=mode_u,
        bandwidth_hz=int(bandwidth_hz) if bandwidth_hz else None,
        vfo_offset_hz=float(vfo_offset_hz),
        output_rate_hz=48_000,
    )

    eff_profile = denoise_profile if denoise_profile in DENOISE_PROFILES else "mpsenet_purify"
    eff_strength = max(0.2, min(1.0, float(denoise_strength)))
    out_audio = (
        ai.denoise_48k(audio_48k, strength=eff_strength, profile=eff_profile)
        if (denoise and ai is not None)
        else audio_48k
    )

    tmp_path = f"{out_path}.tmp"
    try:
        n_frames = write_wav_f32(tmp_path, out_audio, sample_rate=48_000, channels=1)
        if on_before_replace is not None:
            on_before_replace()
        os.replace(tmp_path, out_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    prof_label = DENOISE_PROFILES.get(eff_profile, {}).get("label", eff_profile)
    return n_frames, used_bw, eff_strength, prof_label


def _to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 2:
        return np.mean(audio, axis=1).astype(np.float32, copy=False)
    return audio.astype(np.float32, copy=False)


def _design_presence_peaking_sos(
    fs: float = 16_000.0, f0: float = 2500.0, gain_db: float = 3.2, q: float = 1.05
) -> np.ndarray:
    """Biquad peaking EQ filter (RBJ cookbook) to boost speech consonant/formant clarity."""
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f0 / fs
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _unwrap_state_dict(ckpt: Any) -> dict[str, Any]:
    """Unwrap nested checkpoint dicts (`model` / `state_dict`) and strip `module.` DDP prefixes."""
    sd = ckpt
    if isinstance(sd, dict):
        for k in ("state_dict", "model"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    if not isinstance(sd, dict):
        raise RuntimeError("无法解析模型权重格式")
    cleaned: dict[str, Any] = {}
    for k, v in sd.items():
        nk = k[7:] if k.startswith("module.") else k
        cleaned[nk] = v
    return cleaned


def _overlap_add_1d(
    wav: np.ndarray,
    win_len: int,
    hop: int,
    infer_fn: Callable[[np.ndarray], np.ndarray],
    min_seg_len: int = 0,
) -> np.ndarray:
    """Seamless 50% Hann-windowed overlap-add for long 1D mono audio clips."""
    n = wav.size
    hann = np.hanning(win_len).astype(np.float32)
    acc = np.zeros(n, dtype=np.float32)
    wsum = np.zeros(n, dtype=np.float32)
    pos = 0
    while pos < n:
        end = min(n, pos + win_len)
        seg = wav[pos:end]
        seg_len = seg.size
        if min_seg_len > 0 and seg_len < min_seg_len:
            seg_in = np.pad(seg, (0, min_seg_len - seg_len))
        else:
            seg_in = seg
        est = infer_fn(seg_in)[:seg_len]
        w = hann.copy() if seg_len == win_len else np.hanning(seg_len).astype(np.float32)
        if pos == 0:
            w[: seg_len // 2] = 1.0
        if end >= n:
            w[seg_len // 2 :] = 1.0
        acc[pos:end] += est * w
        wsum[pos:end] += w
        if end >= n:
            break
        pos += hop
    return (acc / np.maximum(wsum, 1e-6)).astype(np.float32, copy=False)


class _SlidingContextOLA:
    """Stateful sliding-context overlap-add streamer unifying 16 kHz and 48 kHz live mono paths."""

    def __init__(
        self,
        *,
        block_48k: int,
        work_rate: int,
        ctx_len: int,
        fade_len: int,
        track_rms: bool = False,
    ) -> None:
        self.block_48k = int(block_48k)
        self.work_rate = int(work_rate)
        self.ctx_len = int(ctx_len)
        self.fade_len = int(fade_len)
        self.track_rms = bool(track_rms)

        fade_in_1d = (
            0.5 * (1.0 - np.cos(np.pi * np.arange(self.fade_len, dtype=np.float32) / float(self.fade_len)))
        ).astype(np.float32)
        self._fade_in = fade_in_1d
        self._fade_out = (1.0 - fade_in_1d).astype(np.float32)

        self._in_buf = np.empty(0, dtype=np.float32)
        self._ctx = np.zeros(self.ctx_len, dtype=np.float32)
        self._tail = np.zeros(self.fade_len, dtype=np.float32)
        self._has_prev = False
        self.rms = 0.08

    def reset(self) -> None:
        self._in_buf = np.empty(0, dtype=np.float32)
        self._ctx.fill(0.0)
        self._tail.fill(0.0)
        self._has_prev = False
        self.rms = 0.08

    def process(
        self,
        audio_48k: np.ndarray,
        strength: float,
        infer_fn: Callable[[np.ndarray, Optional[float]], np.ndarray],
        post_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> np.ndarray:
        inp = _to_mono(audio_48k)
        self._in_buf = np.concatenate((self._in_buf, inp))
        if self._in_buf.size < self.block_48k:
            return np.empty(0, dtype=np.float32)

        out_chunks: list[np.ndarray] = []
        fade_len = self.fade_len
        while self._in_buf.size >= self.block_48k:
            seg_48 = self._in_buf[: self.block_48k]
            self._in_buf = self._in_buf[self.block_48k :]

            if self.work_rate != 48_000:
                seg_work = resample_audio(seg_48, 48_000, self.work_rate)
            else:
                seg_work = seg_48
            hop_len = seg_work.size

            ref_rms: Optional[float] = None
            if self.track_rms:
                seg_rms = float(np.sqrt(np.mean(seg_work * seg_work) + 1e-10))
                self.rms = 0.88 * self.rms + 0.12 * seg_rms
                ref_rms = self.rms

            comb = np.concatenate((self._ctx, seg_work))
            self._ctx = comb[-self.ctx_len :].copy()

            clean_comb = infer_fn(comb, ref_rms)
            if strength < 0.99:
                clean_comb = strength * clean_comb + (1.0 - strength) * comb

            cur_overlap = clean_comb[-(hop_len + fade_len) : -hop_len]
            cur_body = clean_comb[-hop_len : -fade_len]
            next_tail = clean_comb[-fade_len:].copy()

            if self._has_prev:
                blended = self._tail * self._fade_out + cur_overlap * self._fade_in
                clean_hop = np.concatenate((blended, cur_body))
            else:
                clean_hop = clean_comb[-hop_len:].copy()
                self._has_prev = True
            self._tail = next_tail

            if post_fn is not None:
                clean_hop = post_fn(clean_hop)
            else:
                clean_hop = np.clip(clean_hop, -1.0, 1.0).astype(np.float32, copy=False)

            if self.work_rate != 48_000:
                clean_48 = resample_audio(clean_hop, self.work_rate, 48_000)
                if clean_48.size >= self.block_48k:
                    clean_48 = clean_48[: self.block_48k]
                else:
                    clean_48 = np.pad(clean_48, (0, self.block_48k - clean_48.size))
            else:
                clean_48 = clean_hop

            out_chunks.append(clean_48)

        return np.concatenate(out_chunks) if len(out_chunks) > 1 else out_chunks[0]


class GPUNeuralEngine:
    """Manages GPU/CPU neural speech denoising plus on-demand downloads."""

    extract_rf_telemetry = staticmethod(extract_rf_telemetry)

    def __init__(self) -> None:
        self.available = bool(HAS_TORCH)
        self.device_str = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
        self.use_bf16 = bool(
            HAS_TORCH and torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        )
        self.gpu_name = (
            torch.cuda.get_device_name(0) if (HAS_TORCH and torch.cuda.is_available()) else "CPU"
        )
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self.downloads = ModelDownloadManager(on_downloaded=self._on_model_downloaded)

        # Loaded model handles (published only after auxiliary windows + warmup complete)
        self._mossformer2 = None
        self._mossformer2_win = None
        self._mossformer2_error: Optional[str] = None
        self._mpsenet = None
        self._mpsenet_win = None
        self._mp_stft = None
        self._mp_istft = None
        self._mpsenet_error: Optional[str] = None
        self._gtcrn = None
        self._gtcrn_win = None
        self._gtcrn_error: Optional[str] = None

        # Live streaming state (protected by _live_lock)
        self._live_lock = threading.Lock()
        self._live_profile: Optional[str] = None
        self._live_loading_models: set[str] = set()

        # Unified sliding-context OLA streamers (16 kHz & 48 kHz mono)
        self._ola_16k = _SlidingContextOLA(
            block_48k=3072, work_rate=16_000, ctx_len=6656, fade_len=256, track_rms=True
        )
        self._ola_48k = _SlidingContextOLA(
            block_48k=4608, work_rate=48_000, ctx_len=46080, fade_len=768, track_rms=True
        )
        self._live16_gain = 1.0

        # Speech purification filterbank for `mpsenet_purify`
        self._hp_sos = butter(2, 110.0, btype="highpass", fs=16_000.0, output="sos")
        self._eq_sos = _design_presence_peaking_sos(16_000.0, f0=2500.0, gain_db=3.2, q=1.05)
        self._hp_zi = sosfilt_zi(self._hp_sos) * 0.0
        self._eq_zi = sosfilt_zi(self._eq_sos) * 0.0

    # ------------------------------------------------------------------
    # Status, Discovery & Readiness Checks (No Automatic Network Access)
    # ------------------------------------------------------------------
    def _is_model_loaded(self, model_id: str) -> bool:
        return {
            "mossformer2_48k": self._mossformer2 is not None,
            "mpsenet": self._mpsenet is not None,
            "gtcrn": self._gtcrn is not None,
        }.get(model_id, False)

    def is_model_downloaded(self, model_id: str) -> bool:
        return self.downloads.is_model_downloaded(model_id)

    def check_profile_ready(self, profile: str) -> tuple[bool, str, str]:
        return self.downloads.check_profile_ready(profile)

    def get_models_status(self) -> list[dict[str, Any]]:
        return self.downloads.get_models_status(self._is_model_loaded)

    def get_status(self) -> dict[str, Any]:
        vram_used_mb = 0
        vram_total_mb = 0
        if HAS_TORCH and torch.cuda.is_available():
            try:
                free_b, total_b = torch.cuda.mem_get_info()
                vram_total_mb = int(total_b // (1024 * 1024))
                vram_used_mb = int((total_b - free_b) // (1024 * 1024))
            except Exception:
                pass
        models = self.get_models_status()
        by_id = {m["id"]: m for m in models}
        missing_deps = [d for d in ALL_AI_DEPS if not DEP_MAP.get(d, False)]
        any_downloading = any(m["downloading"] for m in models)
        ready_count = sum(1 for m in models if m["downloaded"] and m["deps_ok"])
        return {
            "available": self.available,
            "device": self.device_str,
            "bf16": self.use_bf16,
            "gpu_name": self.gpu_name,
            "vram_used_mb": vram_used_mb,
            "vram_total_mb": vram_total_mb,
            "deps": dict(DEP_MAP),
            "missing_deps": missing_deps,
            "install_cmd": f"pip install {' '.join(missing_deps)}" if missing_deps else "",
            "mossformer2_loaded": self._mossformer2 is not None,
            "mossformer2_downloaded": bool(by_id.get("mossformer2_48k", {}).get("downloaded", False)),
            "mossformer2_error": self._mossformer2_error,
            "mpsenet_loaded": self._mpsenet is not None,
            "mpsenet_downloaded": bool(by_id.get("mpsenet", {}).get("downloaded", False)),
            "mpsenet_error": self._mpsenet_error,
            "gtcrn_loaded": self._gtcrn is not None,
            "gtcrn_downloaded": bool(by_id.get("gtcrn", {}).get("downloaded", False)),
            "any_downloading": any_downloading,
            "ready_count": ready_count,
            "total_models": len(models),
            "models": models,
            "profiles": [
                {
                    "id": pid,
                    "label": spec["label"],
                    "sub": spec["sub"],
                    "desc": spec["desc"],
                    "model": spec["model"],
                }
                for pid, spec in DENOISE_PROFILES.items()
            ],
        }

    # ------------------------------------------------------------------
    # Local-Only Model Loading & Explicit On-Demand Download
    # ------------------------------------------------------------------
    def _on_model_downloaded(self, model_id: str) -> None:
        self.ensure_model_loaded(model_id)

    def _load_single_model_locked(self, model_id: str) -> None:
        """Load, initialize auxiliary tensors, and warm up a single model before atomic publication."""
        if not self.available or self._is_model_loaded(model_id):
            return
        if self.downloads.missing_deps_for(model_id) or not self.is_model_downloaded(model_id):
            return
        dev = torch.device(self.device_str)

        if model_id == "mossformer2_48k":
            try:
                from models.mossformer2_se_48k import MossFormer2SE48KNet

                m = MossFormer2SE48KNet().eval()
                ckpt = torch.load(
                    self.downloads.model_file_path("mossformer2_48k"),
                    map_location="cpu",
                    weights_only=False,
                )
                sd = _unwrap_state_dict(ckpt)
                model_sd = m.state_dict()
                matched = {k: sd[k] for k in model_sd if k in sd and model_sd[k].shape == sd[k].shape}
                if len(matched) < len(model_sd) * 0.95:
                    raise RuntimeError(f"MossFormer2 权重键不匹配 ({len(matched)}/{len(model_sd)})")
                m.load_state_dict(matched, strict=False)
                m = m.to(dev)
                win = torch.hamming_window(1920, periodic=False, device=dev)
                self._infer_mossformer2_chunk_48k(m, win, np.zeros(9600, dtype=np.float32))
                self._mossformer2_win = win
                self._mossformer2_error = None
                self._mossformer2 = m
            except Exception as exc:
                self._mossformer2_error = str(exc)
                self._mossformer2 = None

        elif model_id == "gtcrn":
            try:
                from models.gtcrn import GTCRN

                m = GTCRN().to(dev).eval()
                ckpt = torch.load(
                    self.downloads.model_file_path("gtcrn"),
                    map_location=dev,
                    weights_only=False,
                )
                m.load_state_dict(ckpt["model"])
                win = torch.hann_window(512, device=dev).pow(0.5)
                with self._infer_lock, torch.no_grad():
                    dummy = torch.zeros(4096, device=dev)
                    sp = torch.stft(dummy, 512, 256, 512, win, return_complex=True)
                    inp = torch.stack([sp.real, sp.imag], dim=-1).unsqueeze(0)
                    m(inp)
                self._gtcrn_win = win
                self._gtcrn_error = None
                self._gtcrn = m
            except Exception as exc:
                self._gtcrn_error = str(exc)
                self._gtcrn = None

        elif model_id == "mpsenet":
            try:
                from MPSENet import MPSENet

                mp = MPSENet.from_pretrained(MODEL_SPECS["mpsenet"]["repo_id"], local_files_only=True)
                mp = mp.to(dev).eval()
                g = MPSENet.__call__.__wrapped__.__globals__
                mp_stft = g["mag_pha_stft"]
                mp_istft = g["mag_pha_istft"]
                win = mp.hann_window.to(dev)
                self._infer_mpsenet_16k(
                    mp, win, mp_stft, mp_istft, np.random.randn(7680).astype(np.float32) * 0.02
                )
                self._mp_stft = mp_stft
                self._mp_istft = mp_istft
                self._mpsenet_win = win
                self._mpsenet_error = None
                self._mpsenet = mp
            except Exception as exc:
                self._mpsenet_error = str(exc)
                self._mpsenet = None

    def ensure_model_loaded(self, model_id: str) -> None:
        """Load one locally downloaded model into GPU/CPU (never downloads)."""
        if not self.available or self._is_model_loaded(model_id):
            return
        with self._lock:
            self._load_single_model_locked(model_id)

    def ensure_core_models(self, active_profile: Optional[str] = None) -> None:
        """Load the requested denoising profile's model (or lightweight models) if already downloaded."""
        if not self.available:
            return
        targets: list[str] = []
        if active_profile and active_profile in DENOISE_PROFILES:
            targets.append(DENOISE_PROFILES[active_profile]["model"])
        else:
            targets.extend(("mpsenet", "gtcrn"))
        with self._lock:
            for mid in targets:
                self._load_single_model_locked(mid)

    def preload_async(self, active_profile: Optional[str] = None, **_kwargs: Any) -> None:
        if not self.available:
            return

        def _run() -> None:
            try:
                self.ensure_core_models(active_profile=active_profile)
            except Exception:
                pass

        threading.Thread(target=_run, name="gpu-ai-preload", daemon=True).start()

    def _preload_model_async(self, model_id: str) -> None:
        if not self.available:
            return
        with self._lock:
            if model_id in self._live_loading_models:
                return
            self._live_loading_models.add(model_id)

        def _run() -> None:
            try:
                self.ensure_model_loaded(model_id)
            finally:
                with self._lock:
                    self._live_loading_models.discard(model_id)

        threading.Thread(target=_run, name=f"gpu-ai-load-{model_id}", daemon=True).start()

    def start_download(self, model_id: str = "all") -> dict[str, Any]:
        started = self.downloads.start_download(model_id=model_id)
        if not started and model_id == "all":
            self.preload_async()
        return self.get_status()

    # ------------------------------------------------------------------
    # Neural Inference Backends (RTX BF16 Tensor Core + FlashAttention SDPA)
    # ------------------------------------------------------------------
    def _infer_mossformer2_chunk_48k(
        self, model: Any, win: Any, wav_48k: np.ndarray, ref_rms: Optional[float] = None
    ) -> np.ndarray:
        if model is None or torchaudio is None:
            return wav_48k
        n = wav_48k.size
        if n < 1920:
            return wav_48k
        rms = float(ref_rms if ref_rms is not None else np.sqrt(np.mean(wav_48k * wav_48k) + 1e-12))
        if rms < 1e-5:
            return np.zeros(n, dtype=np.float32)

        # Pad to exact STFT framing alignment (1920 + k*384)
        rem = (n - 1920) % 384
        pad_n = (384 - rem) if rem > 0 else 0
        x_np = np.pad(wav_48k, (0, pad_n)) if pad_n > 0 else wav_48k

        # Scale into int16 amplitude range expected by Kaldi fbank (consistent with ClearerVoice)
        scale = min(4.0, 0.14 / max(rms, 1e-4))
        wav_scaled = (x_np * scale * 32768.0).astype(np.float32, copy=False)

        dev = torch.device(self.device_str)
        audio_cpu = torch.from_numpy(wav_scaled)
        with self._infer_lock, torch.no_grad():
            fb = torchaudio.compliance.kaldi.fbank(
                audio_cpu.unsqueeze(0),
                dither=0.0,
                frame_length=40.0,
                frame_shift=8.0,
                num_mel_bins=60,
                sample_frequency=48_000,
                window_type="hamming",
            )
            fb_t = fb.transpose(0, 1)
            d1 = torchaudio.functional.compute_deltas(fb_t).transpose(0, 1)
            d2 = torchaudio.functional.compute_deltas(d1.transpose(0, 1)).transpose(0, 1)
            feat = torch.cat((fb, d1, d2), dim=1).unsqueeze(0).to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                pred_mask = model(feat)  # (1, T, 961)
            pred_mask = pred_mask[0].float().transpose(0, 1)  # (961, T)

            audio_dev = audio_cpu.to(dev, non_blocking=True)
            spec = torch.stft(
                audio_dev,
                n_fft=1920,
                hop_length=384,
                win_length=1920,
                center=False,
                window=win,
                onesided=True,
                return_complex=True,
            )
            t_min = min(spec.shape[1], pred_mask.shape[1])
            masked_spec = spec[:, :t_min] * pred_mask[:, :t_min]
            rec = torch.istft(
                masked_spec,
                n_fft=1920,
                hop_length=384,
                win_length=1920,
                center=False,
                window=win,
                onesided=True,
                length=x_np.size,
            )
            clean = rec.cpu().numpy() / (scale * 32768.0)

        clean = clean[:n]
        return np.nan_to_num(clean, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    def _run_mossformer2_chunk_48k(self, wav_48k: np.ndarray, ref_rms: Optional[float] = None) -> np.ndarray:
        return self._infer_mossformer2_chunk_48k(self._mossformer2, self._mossformer2_win, wav_48k, ref_rms=ref_rms)

    def _run_mossformer2_offline_48k(self, mono_48k: np.ndarray) -> np.ndarray:
        """Offline native 48 kHz MossFormer2-SE with long global context & 50% Hann overlap-add."""
        one_pass_max = 48_000 * 16  # Up to 16s in a single global self-attention pass
        if mono_48k.size <= one_pass_max:
            return self._run_mossformer2_chunk_48k(mono_48k)
        win_len = 48_000 * 6  # 6.0s window
        return _overlap_add_1d(
            mono_48k,
            win_len=win_len,
            hop=win_len // 2,
            infer_fn=self._run_mossformer2_chunk_48k,
            min_seg_len=3840,
        )

    def _run_gtcrn_16k(self, wav_16k: np.ndarray, ref_rms: Optional[float] = None) -> np.ndarray:
        if self._gtcrn is None:
            return wav_16k
        dev = torch.device(self.device_str)
        rms = float(ref_rms if ref_rms is not None else np.sqrt(np.mean(wav_16k * wav_16k) + 1e-10))
        if rms < 1e-5:
            return np.zeros_like(wav_16k, dtype=np.float32)
        scale = min(6.0, 0.14 / max(rms, 1e-4))
        x = (wav_16k * scale).astype(np.float32, copy=False)
        with self._infer_lock, torch.no_grad():
            t = torch.from_numpy(x).to(dev, non_blocking=True)
            spec = torch.stft(t, 512, 256, 512, self._gtcrn_win, return_complex=True)
            inp = torch.stack([spec.real, spec.imag], dim=-1).unsqueeze(0)
            out = self._gtcrn(inp)[0]
            out_c = torch.complex(out[..., 0], out[..., 1])
            rec = torch.istft(out_c, 512, 256, 512, self._gtcrn_win, length=t.shape[0])
            clean = rec.cpu().numpy() / scale
        return np.nan_to_num(clean, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    def _infer_mpsenet_16k(
        self,
        mp: Any,
        win: Any,
        mp_stft: Any,
        mp_istft: Any,
        wav_16k: np.ndarray,
        ref_rms: Optional[float] = None,
    ) -> np.ndarray:
        if mp is None:
            return wav_16k
        n = wav_16k.size
        if n < 400:
            return wav_16k
        rms = float(ref_rms if ref_rms is not None else np.sqrt(np.mean(wav_16k * wav_16k) + 1e-12))
        if rms < 1e-5:
            return np.zeros(n, dtype=np.float32)

        dev = torch.device(self.device_str)
        h = mp.h
        norm_factor = 1.0 / max(rms, 1e-4)

        def _infer_seg(seg_np: np.ndarray) -> np.ndarray:
            orig_len = seg_np.size
            if orig_len < h.win_size:
                seg_np = np.pad(seg_np, (0, h.win_size - orig_len))
            with self._infer_lock, torch.no_grad():
                t_in = torch.from_numpy((seg_np * norm_factor).astype(np.float32, copy=False)).to(dev).unsqueeze(0)
                amp, pha, _ = mp_stft(t_in, win, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    ag, pg, _ = mp.forward(amp, pha)
                y = mp_istft(ag.float(), pg.float(), win, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
                out = (y.squeeze(0).cpu().numpy() / norm_factor).astype(np.float32, copy=False)
            if out.size >= orig_len:
                return out[:orig_len]
            return np.pad(out, (0, orig_len - out.size))

        seg_max = 64_000  # 4.0s @ 16 kHz
        if n <= seg_max:
            clean = _infer_seg(wav_16k)
        else:
            clean = _overlap_add_1d(wav_16k, win_len=seg_max, hop=seg_max // 2, infer_fn=_infer_seg)
        return np.nan_to_num(clean, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    def _run_mpsenet_16k(self, wav_16k: np.ndarray, ref_rms: Optional[float] = None) -> np.ndarray:
        """Direct GPU STFT -> BF16 Conformer -> iSTFT path with seamless 50% Hann OLA for long clips."""
        return self._infer_mpsenet_16k(
            self._mpsenet, self._mpsenet_win, self._mp_stft, self._mp_istft, wav_16k, ref_rms=ref_rms
        )

    def _purify_voice_16k_streaming(self, clean_16k: np.ndarray, strength: float) -> np.ndarray:
        """Stateful speech clarity post-chain (used exclusively by `mpsenet_purify`)."""
        if clean_16k.size == 0:
            return clean_16k

        y = clean_16k.astype(np.float64, copy=False)
        y, self._hp_zi = sosfilt(self._hp_sos, y, zi=self._hp_zi)
        y, self._eq_zi = sosfilt(self._eq_sos, y, zi=self._eq_zi)
        y32 = y.astype(np.float32)

        chunk_rms = float(np.sqrt(np.mean(y32 * y32) + 1e-10))
        if chunk_rms > 0.008:
            target_gain = min(2.4, max(0.65, 0.21 / max(chunk_rms, 0.02)))
        else:
            target_gain = max(0.25, 1.0 - 0.65 * strength)
        g_alpha = 0.22 if target_gain < self._live16_gain else 0.10
        next_gain = (1.0 - g_alpha) * self._live16_gain + g_alpha * target_gain
        y32 = np.tanh(y32 * np.linspace(self._live16_gain, next_gain, y32.size, dtype=np.float32)).astype(np.float32)
        self._live16_gain = next_gain
        return y32

    # ------------------------------------------------------------------
    # Offline High-Quality Enhancement (Sentinel Previews & Replay Redemod)
    # ------------------------------------------------------------------
    def denoise_16k(
        self,
        wav_16k: np.ndarray,
        strength: float = 0.92,
        profile: str = "mpsenet_purify",
    ) -> np.ndarray:
        """Offline/batch enhance a 16 kHz mono float32 clip."""
        if wav_16k.size < 512:
            return wav_16k
        eff_profile = profile if profile in DENOISE_PROFILES else "mpsenet_purify"
        ok, code, msg = self.check_profile_ready(eff_profile)
        if not ok:
            raise AIModelUnavailableError(msg, code=code)
        spec_p = DENOISE_PROFILES[eff_profile]
        self.ensure_model_loaded(spec_p["model"])

        if eff_profile == "mossformer2_48k":
            a48 = resample_audio(wav_16k, 16_000, 48_000)
            c48 = self._run_mossformer2_offline_48k(a48)
            clean = resample_audio(c48, 48_000, 16_000)[: wav_16k.size]
        elif eff_profile in ("mpsenet_purify", "mpsenet_balanced") and self._mpsenet is not None:
            clean = self._run_mpsenet_16k(wav_16k)
        elif self._gtcrn is not None:
            clean = self._run_gtcrn_16k(wav_16k)
        else:
            raise RuntimeError("AI 降噪模型尚未加载就绪，请检查模型下载状态")

        if eff_profile == "mpsenet_purify":
            y = sosfilt(self._hp_sos, clean.astype(np.float64))
            y = sosfilt(self._eq_sos, y)
            clean = y.astype(np.float32)

        if clean.size < wav_16k.size:
            clean = np.pad(clean, (0, wav_16k.size - clean.size))
        elif clean.size > wav_16k.size:
            clean = clean[: wav_16k.size]

        if strength < 0.99:
            clean = strength * clean + (1.0 - strength) * wav_16k
        return np.clip(clean, -1.0, 1.0).astype(np.float32, copy=False)

    def denoise_48k(
        self,
        audio_48k: np.ndarray,
        strength: float = 0.92,
        profile: str = "mpsenet_purify",
    ) -> np.ndarray:
        """Offline/batch enhance 48 kHz mono float32 audio using maximum-quality overlap-add."""
        mono = _to_mono(audio_48k)
        if mono.size < 1536:
            return mono

        eff_profile = profile if profile in DENOISE_PROFILES else "mpsenet_purify"
        ok, code, msg = self.check_profile_ready(eff_profile)
        if not ok:
            raise AIModelUnavailableError(msg, code=code)
        spec_p = DENOISE_PROFILES[eff_profile]
        self.ensure_model_loaded(spec_p["model"])

        if eff_profile == "mossformer2_48k":
            if self._mossformer2 is None:
                raise RuntimeError(f"MossFormer2-48K 模型加载失败: {self._mossformer2_error or '未知错误'}")
            clean = self._run_mossformer2_offline_48k(mono)
            if strength < 0.99:
                clean = strength * clean + (1.0 - strength) * mono
            return np.clip(clean, -1.0, 1.0).astype(np.float32, copy=False)

        # 16 kHz models (MP-SENet / GTCRN)
        x16 = resample_audio(mono, 48_000, 16_000)
        c16 = self.denoise_16k(x16, strength=strength, profile=eff_profile)
        c48 = resample_audio(c16, 16_000, 48_000)
        if c48.size >= mono.size:
            return c48[: mono.size]
        return np.pad(c48, (0, mono.size - c48.size))

    # ------------------------------------------------------------------
    # Real-Time Streaming Enhancement (Zero-Stutter Sliding-Context OLA)
    # ------------------------------------------------------------------
    def process_live_chunk(
        self,
        audio_48k: np.ndarray,
        strength: float = 0.92,
        profile: str = "mpsenet_purify",
    ) -> np.ndarray:
        """Zero-stutter sliding-context OLA GPU neural enhancement (live audio worker)."""
        if not self.available or audio_48k.size == 0:
            return audio_48k

        eff_profile = profile if profile in DENOISE_PROFILES else "mpsenet_purify"
        spec_p = DENOISE_PROFILES[eff_profile]
        target_mid = spec_p["model"]
        if not self._is_model_loaded(target_mid):
            if not self.downloads.missing_deps_for(target_mid) and self.is_model_downloaded(target_mid):
                self._preload_model_async(target_mid)
            return audio_48k

        with self._live_lock:
            if self._live_profile != eff_profile:
                self._reset_live_buffers_locked()
                self._live_profile = eff_profile

            if eff_profile == "mossformer2_48k" and self._mossformer2 is not None:
                return self._ola_48k.process(
                    audio_48k,
                    strength=strength,
                    infer_fn=lambda comb, rms: self._run_mossformer2_chunk_48k(comb, ref_rms=rms),
                )
            use_mp = eff_profile in ("mpsenet_purify", "mpsenet_balanced") and self._mpsenet is not None
            if use_mp or self._gtcrn is not None:
                infer = (
                    (lambda comb, rms: self._run_mpsenet_16k(comb, ref_rms=rms))
                    if use_mp
                    else (lambda comb, rms: self._run_gtcrn_16k(comb, ref_rms=rms))
                )
                post = (
                    (lambda hop: self._purify_voice_16k_streaming(hop, strength=strength))
                    if eff_profile == "mpsenet_purify"
                    else None
                )
                return self._ola_16k.process(audio_48k, strength=strength, infer_fn=infer, post_fn=post)
            return audio_48k

    def _reset_live_buffers_locked(self) -> None:
        self._ola_16k.reset()
        self._ola_48k.reset()
        self._live16_gain = 1.0
        self._hp_zi = sosfilt_zi(self._hp_sos) * 0.0
        self._eq_zi = sosfilt_zi(self._eq_sos) * 0.0

    def reset_live_state(self) -> None:
        with self._live_lock:
            self._reset_live_buffers_locked()
