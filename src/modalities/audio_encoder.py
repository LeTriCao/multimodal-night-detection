"""Audio Modality Encoder: 4-block FOA CRNN + 2-layer BiGRU.

Conforms to PLAN.md Section 2 Interface Contract:
    Input:  audio [B, 7, 100, 64] (4 Log-Mel + 3 Active Intensity Vector)
    Output: dict {
        "features": FloatTensor [B, 20, 256],
        "pred":     FloatTensor [B, 20, 3]   (ACCDOA via Tanh),
        "quality":  FloatTensor [B, 20, 1]   (confidence in (0, 1) via Sigmoid),
    }
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn


def _compute_audio_quality_cues(audio: torch.Tensor, target_steps: int) -> torch.Tensor:
    """Compute lightweight differentiable per-10Hz-frame acoustic SNR & coherence cues.

    Args:
        audio: FloatTensor [B, 7, T_audio, M] (4 Log-Mel + 3 Active Intensity Vector).
        target_steps: Output 10 Hz temporal length (typically 20).

    Returns:
        FloatTensor [B, target_steps, 3]: [mel_mean, mel_spectral_std, iv_directional_coherence].
    """
    bsz, _, t_audio, n_mels = audio.shape
    group = max(1, t_audio // target_steps)
    usable_t = group * target_steps
    a = audio[:, :, :usable_t, :].reshape(bsz, audio.shape[1], target_steps, group, n_mels)

    log_mel = a[:, :4]  # [B, 4, T_label, group, M]
    iv = a[:, 4:7]  # [B, 3, T_label, group, M]

    mel_mean = log_mel.mean(dim=(1, 3, 4))  # [B, T_label]
    mel_std = log_mel.std(dim=(1, 3, 4))  # [B, T_label]

    # Directional coherence: norm of mean intensity vector across frequency & sub-frames.
    # High (~0.5-1.0) for a coherent directional source; near 0 for isotropic/white noise.
    iv_mean_vec = iv.mean(dim=(3, 4))  # [B, 3, T_label]
    iv_coherence = torch.linalg.norm(iv_mean_vec, dim=1)  # [B, T_label]

    return torch.stack([mel_mean, mel_std, iv_coherence], dim=-1)  # [B, T_label, 3]


class _ConvBlock2D(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        pool_size: Tuple[int, int],
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_size),
            nn.Dropout2d(p=dropout) if dropout > 0.0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AudioEncoder(nn.Module):
    """4-block Conv2D CRNN compressing [B, 7, 100, 64] -> [B, 20, 256] + 2-layer BiGRU."""

    def __init__(
        self,
        in_channels: int = 7,
        feature_dim: int = 256,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.feature_dim = int(feature_dim)
        self.bidirectional = bool(bidirectional)
        self._backbone_frozen = False

        # Pooling schedule:
        #   Time: 100 -> 100 -> 20 -> 20 -> 20  (exact 5x reduction to 10 Hz)
        #   Freq:  64 ->  16 ->  8 ->  2 ->  1  (exact 64x reduction to 1)
        self.conv_blocks = nn.Sequential(
            _ConvBlock2D(self.in_channels, 64, pool_size=(1, 4), dropout=dropout * 0.5),
            _ConvBlock2D(64, 128, pool_size=(5, 2), dropout=dropout * 0.5),
            _ConvBlock2D(128, 256, pool_size=(1, 4), dropout=dropout * 0.5),
            _ConvBlock2D(256, self.feature_dim, pool_size=(1, 2), dropout=0.0),
        )

        self.gru = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=int(gru_hidden),
            num_layers=int(gru_layers),
            batch_first=True,
            bidirectional=self.bidirectional,
            dropout=dropout if int(gru_layers) > 1 else 0.0,
        )

        gru_out_dim = int(gru_hidden) * (2 if self.bidirectional else 1)
        self.out_proj = (
            nn.Identity()
            if gru_out_dim == self.feature_dim
            else nn.Linear(gru_out_dim, self.feature_dim)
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
    def from_config(cls, cfg: Dict[str, Any]) -> "AudioEncoder":
        a_cfg = cfg.get("audio", cfg)
        return cls(
            in_channels=int(a_cfg.get("in_channels", 7)),
            feature_dim=int(a_cfg.get("feature_dim", 256)),
            gru_hidden=int(a_cfg.get("gru_hidden", 128)),
            gru_layers=int(a_cfg.get("gru_layers", 2)),
            bidirectional=bool(a_cfg.get("bidirectional", True)),
            dropout=float(a_cfg.get("dropout", 0.2)),
        )

    def enable_channels_last(self) -> None:
        """Convert 4D Conv2D blocks to `channels_last` for lossless CUDA speedup."""
        self.conv_blocks.to(memory_format=torch.channels_last)

    def _forward_trunk(self, audio: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, int]:
        a_in = audio
        if a_in.is_cuda and next(self.conv_blocks.parameters()).is_contiguous(memory_format=torch.channels_last):
            a_in = a_in.contiguous(memory_format=torch.channels_last)
        x = self.conv_blocks(a_in)  # [B, feature_dim, 20, 1]
        if x.shape[-1] != 1:
            x = x.mean(dim=-1, keepdim=True)
        x = x.contiguous().squeeze(-1).permute(0, 2, 1).contiguous()  # [B, 20, feature_dim]

        t_steps = x.shape[1]
        temporal_feat, _ = self.gru(x)  # [B, 20, 2*gru_hidden]
        features = self.out_proj(temporal_feat)  # [B, 20, 256]
        pred = self.pred_head(features)  # [B, 20, 3] in [-1, 1]
        return features, pred, t_steps

    def forward(self, audio: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run forward pass on FOA acoustic feature batch `[B, 7, 100, 64]`."""
        if audio.ndim != 4 or audio.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected audio shape [B, {self.in_channels}, T, M], got {tuple(audio.shape)}."
            )

        if self._backbone_frozen:
            with torch.no_grad():
                features, pred, t_steps = self._forward_trunk(audio)
        else:
            features, pred, t_steps = self._forward_trunk(audio)

        audio_cues = _compute_audio_quality_cues(audio, target_steps=t_steps)  # [B, 20, 3]
        quality_in = torch.cat([features, audio_cues], dim=-1)  # [B, 20, 259]
        quality = self.quality_head(quality_in)  # [B, 20, 1] in (0, 1)

        return {
            "features": features,
            "pred": pred,
            "quality": quality,
        }
