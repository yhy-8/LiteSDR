"""Inference-ready pure-PyTorch Alibaba ClearerVoice `MossFormer2_SE_48K` (55M params, 48 kHz Full-Band).

Matches `alibabasglab/MossFormer2_SE_48K` (`last_best_checkpoint.pt`, 211 MB) state_dict keys 100%,
without requiring the `clearvoice` package (which pins `numpy<2.0`).
Requires only `torch` + `torchaudio` + `einops`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, einsum, nn

from models.rotary import RotaryEmbedding


def _padding_to_multiple_of(n: int, mult: int) -> int:
    rem = n % mult
    return 0 if rem == 0 else (mult - rem)


class ScaleNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.scale = dim**-0.5
        self.eps = eps
        self.g = nn.Parameter(torch.ones(1))

    def forward(self, x: Tensor) -> Tensor:
        norm = torch.norm(x, dim=-1, keepdim=True) * self.scale
        return x / norm.clamp(min=self.eps) * self.g


class ScaledSinuEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x: Tensor) -> Tensor:
        n, device = x.shape[1], x.device
        t = torch.arange(n, device=device, dtype=self.inv_freq.dtype)
        sinu = einsum("i , j -> i j", t, self.inv_freq)
        emb = torch.cat((sinu.sin(), sinu.cos()), dim=-1)
        return emb * self.scale


class OffsetScale(nn.Module):
    def __init__(self, dim: int, heads: int = 1) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(heads, dim))
        self.beta = nn.Parameter(torch.zeros(heads, dim))

    def forward(self, x: Tensor) -> tuple[Tensor, ...]:
        out = einsum("... d, h d -> ... h d", x, self.gamma) + self.beta
        return out.unbind(dim=-2)


class CLayerNorm(nn.LayerNorm):
    """Channel-wise layer normalization on `(B, C, T)` tensors."""

    def forward(self, sample: Tensor) -> Tensor:
        return super().forward(sample.transpose(1, 2)).transpose(1, 2)


class Transpose(nn.Module):
    def __init__(self, shape: tuple[int, int]) -> None:
        super().__init__()
        self.shape = shape

    def forward(self, x: Tensor) -> Tensor:
        return x.transpose(*self.shape)


class DepthwiseConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int, padding: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, groups=channels, padding=padding, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class ConvModule(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int = 17) -> None:
        super().__init__()
        self.sequential = nn.Sequential(
            Transpose((1, 2)),
            DepthwiseConv1d(in_channels, kernel_size, padding=(kernel_size - 1) // 2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.sequential(x).transpose(1, 2)


class FFConvM(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, norm_klass=nn.LayerNorm, dropout: float = 0.1) -> None:
        super().__init__()
        self.mdl = nn.Sequential(
            norm_klass(dim_in),
            nn.Linear(dim_in, dim_out),
            nn.SiLU(),
            ConvModule(dim_out),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.mdl(x)


class UniDeepFsmn(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, lorder: int, hidden_size: int) -> None:
        super().__init__()
        self.lorder = lorder
        self.linear = nn.Linear(input_dim, hidden_size)
        self.project = nn.Linear(hidden_size, output_dim, bias=False)
        self.conv1 = nn.Conv2d(output_dim, output_dim, [lorder * 2 - 1, 1], [1, 1], groups=output_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        f1 = F.relu(self.linear(x))
        p1 = self.project(f1)
        x_per = p1.unsqueeze(1).permute(0, 3, 2, 1)
        y = F.pad(x_per, [0, 0, self.lorder - 1, self.lorder - 1])
        out = x_per + self.conv1(y)
        out1 = out.permute(0, 3, 2, 1).squeeze(1)
        return x + out1


class Gated_FSMN(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, lorder: int, hidden_size: int) -> None:
        super().__init__()
        self.to_u = FFConvM(in_channels, hidden_size, norm_klass=nn.LayerNorm, dropout=0.1)
        self.to_v = FFConvM(in_channels, hidden_size, norm_klass=nn.LayerNorm, dropout=0.1)
        self.fsmn = UniDeepFsmn(in_channels, out_channels, lorder, hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        x_u = self.fsmn(self.to_u(x))
        x_v = self.to_v(x)
        return x_v * x_u + x


class Gated_FSMN_Block(nn.Module):
    def __init__(self, dim: int, inner_channels: int = 256) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv1d(dim, inner_channels, kernel_size=1), nn.PReLU())
        self.norm1 = CLayerNorm(inner_channels)
        self.gated_fsmn = Gated_FSMN(inner_channels, inner_channels, lorder=20, hidden_size=inner_channels)
        self.norm2 = CLayerNorm(inner_channels)
        self.conv2 = nn.Conv1d(inner_channels, dim, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        c1 = self.norm1(self.conv1(x.transpose(2, 1)))
        seq_out = self.gated_fsmn(c1.transpose(2, 1))
        c2 = self.conv2(self.norm2(seq_out.transpose(2, 1)))
        return c2.transpose(2, 1) + x


class FLASH_ShareA_FFConvM(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        group_size: int = 256,
        query_key_dim: int = 128,
        expansion_factor: float = 4.0,
        dropout: float = 0.1,
        rotary_pos_emb: RotaryEmbedding,
        norm_klass=ScaleNorm,
        shift_tokens: bool = True,
    ) -> None:
        super().__init__()
        hidden_dim = int(dim * expansion_factor)
        self.group_size = group_size
        self.shift_tokens = shift_tokens
        self.rotary_pos_emb = rotary_pos_emb
        self.dropout = nn.Dropout(dropout)

        self.to_hidden = FFConvM(dim, hidden_dim, norm_klass=norm_klass, dropout=dropout)
        self.to_qk = FFConvM(dim, query_key_dim, norm_klass=norm_klass, dropout=dropout)
        self.qk_offset_scale = OffsetScale(query_key_dim, heads=4)
        self.to_out = FFConvM(dim * 2, dim, norm_klass=norm_klass, dropout=dropout)
        self.gateActivate = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        normed_x = x
        if self.shift_tokens:
            x_shift, x_pass = normed_x.chunk(2, dim=-1)
            x_shift = F.pad(x_shift, (0, 0, 1, -1), value=0.0)
            normed_x = torch.cat((x_shift, x_pass), dim=-1)

        v, u = self.to_hidden(normed_x).chunk(2, dim=-1)
        qk = self.to_qk(normed_x)
        quad_q, lin_q, quad_k, lin_k = self.qk_offset_scale(qk)
        att_v, att_u = self._cal_attention(x, quad_q, lin_q, quad_k, lin_k, v, u)
        out = (att_u * v) * self.gateActivate(att_v * u)
        return x + self.to_out(out)

    def _cal_attention(
        self,
        x: Tensor,
        quad_q: Tensor,
        lin_q: Tensor,
        quad_k: Tensor,
        lin_k: Tensor,
        v: Tensor,
        u: Tensor,
    ) -> tuple[Tensor, Tensor]:
        b, n, device, g = x.shape[0], x.shape[-2], x.device, self.group_size
        quad_q, lin_q, quad_k, lin_k = (
            self.rotary_pos_emb.rotate_queries_or_keys(t) for t in (quad_q, lin_q, quad_k, lin_k)
        )
        padding = _padding_to_multiple_of(n, g)
        mask = None
        if padding > 0:
            quad_q, quad_k, lin_q, lin_k, v, u = (
                F.pad(t, (0, 0, 0, padding), value=0.0) for t in (quad_q, quad_k, lin_q, lin_k, v, u)
            )
            mask = torch.ones((b, n), device=device, dtype=torch.bool)
            mask = F.pad(mask, (0, padding), value=False)

        quad_q, quad_k, lin_q, lin_k, v, u = (
            rearrange(t, "b (g n) d -> b g n d", n=g) for t in (quad_q, quad_k, lin_q, lin_k, v, u)
        )
        if mask is not None:
            mask = rearrange(mask, "b (g j) -> b g 1 j", j=g)

        sim = einsum("... i d, ... j d -> ... i j", quad_q, quad_k) / g
        attn = F.relu(sim) ** 2
        if mask is not None:
            attn = attn.masked_fill(~mask, 0.0)
        quad_out_v = einsum("... i j, ... j d -> ... i d", attn, v)
        quad_out_u = einsum("... i j, ... j d -> ... i d", attn, u)

        lin_kv = einsum("b g n d, b g n e -> b d e", lin_k, v) / n
        lin_out_v = einsum("b g n d, b d e -> b g n e", lin_q, lin_kv)
        lin_ku = einsum("b g n d, b g n e -> b d e", lin_k, u) / n
        lin_out_u = einsum("b g n d, b d e -> b g n e", lin_q, lin_ku)

        out_v = rearrange(quad_out_v + lin_out_v, "b g n d -> b (g n) d")[:, :n]
        out_u = rearrange(quad_out_u + lin_out_u, "b g n d -> b (g n) d")[:, :n]
        return out_v, out_u


class MossformerBlock_GFSMN(nn.Module):
    def __init__(self, *, dim: int, depth: int = 24, group_size: int = 256, query_key_dim: int = 128, expansion_factor: float = 4.0) -> None:
        super().__init__()
        rotary_pos_emb = RotaryEmbedding(dim=min(32, query_key_dim))
        self.fsmn = nn.ModuleList([Gated_FSMN_Block(dim) for _ in range(depth)])
        self.layers = nn.ModuleList(
            [
                FLASH_ShareA_FFConvM(
                    dim=dim,
                    group_size=group_size,
                    query_key_dim=query_key_dim,
                    expansion_factor=expansion_factor,
                    rotary_pos_emb=rotary_pos_emb,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        for flash, fsmn in zip(self.layers, self.fsmn):
            x = flash(x)
            x = fsmn(x)
        return x


class MossFormerM(nn.Module):
    def __init__(self, num_blocks: int = 24, d_model: int = 512) -> None:
        super().__init__()
        self.mossformerM = MossformerBlock_GFSMN(dim=d_model, depth=num_blocks)
        self.norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, src: Tensor) -> Tensor:
        return self.norm(self.mossformerM(src))


class Computation_Block(nn.Module):
    def __init__(self, num_blocks: int = 24, out_channels: int = 512) -> None:
        super().__init__()
        self.intra_mdl = MossFormerM(num_blocks=num_blocks, d_model=out_channels)
        self.intra_norm = nn.GroupNorm(1, out_channels, eps=1e-8)

    def forward(self, x: Tensor) -> Tensor:
        intra = self.intra_mdl(x.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
        return self.intra_norm(intra) + x


class MossFormer_MaskNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 180,
        out_channels: int = 512,
        out_channels_final: int = 961,
        num_blocks: int = 24,
        num_spks: int = 2,
    ) -> None:
        super().__init__()
        self.num_spks = num_spks
        self.norm = nn.GroupNorm(1, in_channels, eps=1e-8)
        self.conv1d_encoder = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.pos_enc = ScaledSinuEmbedding(out_channels)
        self.mdl = Computation_Block(num_blocks, out_channels)
        self.conv1d_out = nn.Conv1d(out_channels, out_channels * num_spks, kernel_size=1)
        self.conv1_decoder = nn.Conv1d(out_channels, out_channels_final, 1, bias=False)
        self.prelu = nn.PReLU()
        self.activation = nn.ReLU()
        self.output = nn.Sequential(nn.Conv1d(out_channels, out_channels, 1), nn.Tanh())
        self.output_gate = nn.Sequential(nn.Conv1d(out_channels, out_channels, 1), nn.Sigmoid())

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1d_encoder(self.norm(x))
        emb = self.pos_enc(x.transpose(1, -1)).transpose(0, -1)
        x = self.prelu(self.mdl(x + emb))
        x = self.conv1d_out(x)
        b, _, s = x.shape
        x = x.view(b * self.num_spks, -1, s)
        x = self.conv1_decoder(self.output(x) * self.output_gate(x))
        _, n, l = x.shape
        x = self.activation(x.view(b, self.num_spks, n, l))
        return x[:, 0].transpose(1, 2)


class MossFormer2SE48KNet(nn.Module):
    """Top-level module matching `MossFormer2_SE_48K(args).model` (`TestNet`) state_dict keys."""

    def __init__(self) -> None:
        super().__init__()
        self.mossformer = MossFormer_MaskNet(in_channels=180, out_channels=512, out_channels_final=961, num_blocks=24, num_spks=2)

    def forward(self, fbanks: Tensor) -> Tensor:
        """Predict magnitude mask `(B, T, 961)` from `(B, T, 180)` fbank+delta+delta2 features."""
        return self.mossformer(fbanks.transpose(1, 2))
