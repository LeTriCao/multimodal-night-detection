"""Lightweight ResNet-Conformer Audio Encoder (Phase A2.3).

Upgrades the v1 4-block CRNN (1.61M params) to a modern ResNet2D Stem + Macaron Conformer
architecture (~3.1M params, AMP float16 friendly on RTX 4050 6GB) while keeping 100%
compatibility with the standard AudioEncoder Interface Contract:
    Input:  audio [B, 7, 100, 64] (4 Log-Mel + 3 Active Intensity Vector)
    Output: dict {
        "features": FloatTensor [B, 20, 256],
        "pred":     FloatTensor [B, 20, 3]   (ACCDOA via Tanh),
        "quality":  FloatTensor [B, 20, 1]   (confidence in (0, 1) via Sigmoid),
    }

Supports `enable_channels_last()` for CUDA TensorCore throughput and `_backbone_frozen`
for lossless Stage-1 `torch.no_grad()` warm-start freezing (keeping `quality_head` trainable).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modalities.audio_encoder import _compute_audio_quality_cues


class _ResConvBlock2D(nn.Module):
    """2D residual block with BatchNorm + ReLU + MaxPool2d downsampling (optional causal time pad)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        pool_size: Tuple[int, int],
        dropout: float = 0.1,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.causal = bool(causal)
        conv_pad = (0, 1) if self.causal else (1, 1)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=conv_pad, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=conv_pad, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        )
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=pool_size)
        self.drop = nn.Dropout2d(p=dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        h1 = F.pad(x, (0, 0, 2, 0)) if self.causal else x
        out = self.relu(self.bn1(self.conv1(h1)))
        h2 = F.pad(out, (0, 0, 2, 0)) if self.causal else out
        out = self.bn2(self.conv2(h2))
        out = self.relu(out + residual)
        out = self.drop(self.pool(out))
        return out


class _ConformerConvModule(nn.Module):
    """Conformer local convolution module: Pointwise -> GLU -> Depthwise Conv1d -> BN -> SiLU -> Pointwise."""

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 7,
        dropout: float = 0.15,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.causal = bool(causal)
        self.kernel_size = int(kernel_size)
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=self.kernel_size,
            padding=0 if self.causal else self.kernel_size // 2,
            groups=d_model,
            bias=False,
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU(inplace=True)
        self.pw2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = self.norm(x).transpose(1, 2)  # [B, D, T]
        h = self.glu(self.pw1(h))
        if self.causal and self.kernel_size > 1:
            h = F.pad(h, (self.kernel_size - 1, 0))
        h = self.act(self.bn(self.dw(h)))
        h = self.drop(self.pw2(h)).transpose(1, 2)  # [B, T, D]
        return h


class _ConformerBlock(nn.Module):
    """Macaron-style Conformer block (0.5*FFN + MHSA + Depthwise Conv + 0.5*FFN + LayerNorm)."""

    def __init__(
        self,
        d_model: int = 192,
        num_heads: int = 4,
        ffn_mult: int = 2,
        conv_kernel: int = 7,
        dropout: float = 0.15,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.causal = bool(causal)
        ffn_dim = int(d_model) * int(ffn_mult)

        self.ffn1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ffn_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(p=dropout),
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=int(num_heads),
            dropout=dropout,
            batch_first=True,
        )
        self.attn_drop = nn.Dropout(p=dropout)
        self.conv_mod = _ConformerConvModule(
            d_model=d_model,
            kernel_size=conv_kernel,
            dropout=dropout,
            causal=self.causal,
        )
        self.ffn2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ffn_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(p=dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        h = self.attn_norm(x)
        attn_mask = None
        if self.causal:
            t_len = h.shape[1]
            attn_mask = torch.triu(
                torch.ones((t_len, t_len), device=h.device, dtype=torch.bool),
                diagonal=1,
            )
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + self.attn_drop(attn_out)
        x = x + self.conv_mod(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


def _sinusoidal_pos_encoding(max_len: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe.unsqueeze(0)  # [1, max_len, d_model]


class ResNetConformerAudioEncoder(nn.Module):
    """Lightweight ResNet2D-Stem + Conformer Audio Encoder (~3.1M params)."""

    def __init__(
        self,
        in_channels: int = 7,
        feature_dim: int = 256,
        d_model: int = 192,
        num_layers: int = 3,
        num_heads: int = 4,
        ffn_mult: int = 2,
        conv_kernel: int = 7,
        dropout: float = 0.2,
        max_len: int = 64,
        detach_quality_features: bool = False,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.feature_dim = int(feature_dim)
        self.d_model = int(d_model)
        self.detach_quality_features = bool(detach_quality_features)
        self.causal = bool(causal)
        self._backbone_frozen = False

        # Pooling schedule:
        #   Time: 100 -> 100 -> 20 -> 20 -> 20  (exact 5x reduction to 10 Hz)
        #   Freq:  64 ->  16 ->  8 ->  2 ->  1  (exact 64x reduction to 1)
        self.conv_blocks = nn.Sequential(
            _ResConvBlock2D(self.in_channels, 64, pool_size=(1, 4), dropout=dropout * 0.5, causal=self.causal),
            _ResConvBlock2D(64, 128, pool_size=(5, 2), dropout=dropout * 0.5, causal=self.causal),
            _ResConvBlock2D(128, 192, pool_size=(1, 4), dropout=dropout * 0.5, causal=self.causal),
            _ResConvBlock2D(192, self.d_model, pool_size=(1, 2), dropout=0.0, causal=self.causal),
        )

        self.register_buffer("pos_enc", _sinusoidal_pos_encoding(max_len, self.d_model))

        self.conformer = nn.Sequential(
            *[
                _ConformerBlock(
                    d_model=self.d_model,
                    num_heads=num_heads,
                    ffn_mult=ffn_mult,
                    conv_kernel=conv_kernel,
                    dropout=dropout,
                    causal=self.causal,
                )
                for _ in range(int(num_layers))
            ]
        )

        self.out_proj = (
            nn.Identity()
            if self.d_model == self.feature_dim
            else nn.Sequential(
                nn.Linear(self.d_model, self.feature_dim),
                nn.LayerNorm(self.feature_dim),
            )
        )

        self.pred_head = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 3),
            nn.Tanh(),
        )

        self.quality_head = nn.Sequential(
            nn.Linear(self.feature_dim + 3, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "ResNetConformerAudioEncoder":
        a_cfg = cfg.get("audio", cfg)
        return cls(
            in_channels=int(a_cfg.get("in_channels", 7)),
            feature_dim=int(a_cfg.get("feature_dim", 256)),
            d_model=int(a_cfg.get("d_model", 192)),
            num_layers=int(a_cfg.get("conformer_layers", 3)),
            num_heads=int(a_cfg.get("num_heads", 4)),
            ffn_mult=int(a_cfg.get("ffn_mult", 2)),
            conv_kernel=int(a_cfg.get("conv_kernel", 7)),
            dropout=float(a_cfg.get("dropout", 0.2)),
            detach_quality_features=bool(a_cfg.get("detach_quality_features", False)),
            causal=bool(a_cfg.get("causal", False)),
        )

    def enable_channels_last(self) -> None:
        """Convert 4D ResNet2D stem to `channels_last` for lossless CUDA throughput."""
        self.conv_blocks.to(memory_format=torch.channels_last)

    def _forward_trunk(self, audio: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int]:
        a_in = audio
        if a_in.is_cuda and next(self.conv_blocks.parameters()).is_contiguous(memory_format=torch.channels_last):
            a_in = a_in.contiguous(memory_format=torch.channels_last)
        x = self.conv_blocks(a_in)  # [B, d_model, 20, 1]
        if x.shape[-1] != 1:
            x = x.mean(dim=-1, keepdim=True)
        x = x.contiguous().squeeze(-1).permute(0, 2, 1).contiguous()  # [B, T, d_model]
        t_steps = x.shape[1]

        pe = self.pos_enc[:, :t_steps, :].to(device=x.device, dtype=x.dtype)
        x = self.conformer(x + pe)
        features = self.out_proj(x)  # [B, T, feature_dim]
        pred = self.pred_head(features)  # [B, T, 3] in [-1, 1]
        return features, pred, t_steps

    def forward(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        if audio.ndim != 4 or audio.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected audio shape [B, {self.in_channels}, T, M], got {tuple(audio.shape)}."
            )

        if self._backbone_frozen:
            with torch.no_grad():
                features, pred, t_steps = self._forward_trunk(audio)
        else:
            features, pred, t_steps = self._forward_trunk(audio)

        audio_cues = _compute_audio_quality_cues(audio, target_steps=t_steps)
        q_feat = features.detach() if self.detach_quality_features else features
        quality = self.quality_head(torch.cat([q_feat, audio_cues], dim=-1))
        return {
            "features": features,
            "pred": pred,
            "quality": quality,
        }
