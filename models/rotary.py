"""Minimal pure-PyTorch Rotary Positional Embedding matching `rotary_embedding_torch`."""

from __future__ import annotations

import torch
from einops import rearrange, repeat
from torch import Tensor, einsum, nn
from torch.amp import autocast


def _rotate_half(x: Tensor) -> Tensor:
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


@autocast("cuda", enabled=False)
def apply_rotary_emb(freqs: Tensor, t: Tensor, seq_dim: int = -2) -> Tensor:
    dtype = t.dtype
    seq_len = t.shape[seq_dim]
    if freqs.ndim == 2:
        freqs = freqs[-seq_len:]
    rot_dim = freqs.shape[-1]
    t_rot = t[..., :rot_dim]
    t_pass = t[..., rot_dim:]
    f = freqs.to(dtype=torch.float32)
    t_f = t_rot.float()
    t_transformed = (t_f * f.cos()) + (_rotate_half(t_f) * f.sin())
    out = torch.cat((t_transformed.to(dtype), t_pass), dim=-1)
    return out


class RotaryEmbedding(nn.Module):
    """Drop-in state_dict-compatible replacement for `rotary_embedding_torch.RotaryEmbedding`."""

    def __init__(self, dim: int, theta: float = 10000.0, cache_max_seq_len: int = 8192) -> None:
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        self.freqs = nn.Parameter(freqs, requires_grad=False)
        self.cache_max_seq_len = int(cache_max_seq_len)
        self.register_buffer("cached_freqs", torch.zeros(self.cache_max_seq_len, dim), persistent=False)
        self.cached_freqs_seq_len = 0

    @autocast("cuda", enabled=False)
    def forward(self, t: Tensor, seq_len: int) -> Tensor:
        if seq_len <= self.cache_max_seq_len and seq_len <= self.cached_freqs_seq_len:
            return self.cached_freqs[:seq_len].detach()
        freqs = einsum("..., f -> ... f", t.to(self.freqs.dtype), self.freqs)
        freqs = repeat(freqs, "... n -> ... (n r)", r=2)
        if seq_len <= self.cache_max_seq_len:
            self.cached_freqs[:seq_len] = freqs.detach()
            self.cached_freqs_seq_len = seq_len
        return freqs

    def rotate_queries_or_keys(self, t: Tensor, seq_dim: int = -2) -> Tensor:
        seq_len = t.shape[seq_dim]
        seq = torch.arange(seq_len, device=t.device, dtype=self.freqs.dtype)
        freqs = self.forward(seq, seq_len=seq_len)
        return apply_rotary_emb(freqs, t, seq_dim=seq_dim)
