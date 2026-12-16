"""Baseline Fusion Modules: Fixed-Weight Late Fusion (E03) and Concat Feature Fusion (A01).

Conforms to PLAN.md Section 2 Interface Contract:
    Input:  video_out dict, audio_out dict
    Output: dict {
        "pred":    FloatTensor [B, 20, 3],
        "weights": FloatTensor [B, 20, 2]  (rows sum to 1.0),
    }
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


class LateFusion(nn.Module):
    """Fixed linear combination of unimodal ACCDOA predictions (Baseline E03)."""

    def __init__(self, video_weight: float = 0.5, audio_weight: float = 0.5) -> None:
        super().__init__()
        total = float(video_weight) + float(audio_weight)
        if total <= 0.0:
            raise ValueError("video_weight + audio_weight must be positive.")
        w_v = float(video_weight) / total
        w_a = float(audio_weight) / total
        self.register_buffer("fixed_weights", torch.tensor([w_v, w_a], dtype=torch.float32))

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "LateFusion":
        f_cfg = cfg.get("fusion", cfg)
        return cls(
            video_weight=float(f_cfg.get("late_video_weight", 0.5)),
            audio_weight=float(f_cfg.get("late_audio_weight", 0.5)),
        )

    def forward(
        self,
        video_out: Dict[str, torch.Tensor],
        audio_out: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        pred_v = video_out["pred"]  # [B, T, 3]
        pred_a = audio_out["pred"]  # [B, T, 3]
        bsz, t_steps, _ = pred_v.shape

        weights = self.fixed_weights.to(device=pred_v.device, dtype=pred_v.dtype)
        weights_exp = weights.view(1, 1, 2).expand(bsz, t_steps, 2).contiguous()

        pred = weights_exp[..., 0:1] * pred_v + weights_exp[..., 1:2] * pred_a
        return {
            "pred": pred,
            "weights": weights_exp,
        }


class ConcatFusion(nn.Module):
    """Feature concatenation baseline without gating (Ablation A01 in PLAN.md Table 2)."""

    def __init__(
        self,
        feature_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(self.feature_dim * 2),
            nn.Linear(self.feature_dim * 2, int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(int(hidden_dim), 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 3),
            nn.Tanh(),
        )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "ConcatFusion":
        f_cfg = cfg.get("fusion", cfg)
        return cls(
            feature_dim=int(f_cfg.get("feature_dim", 256)),
            hidden_dim=int(f_cfg.get("feature_dim", 256)),
            dropout=float(f_cfg.get("dropout", 0.2)),
        )

    def forward(
        self,
        video_out: Dict[str, torch.Tensor],
        audio_out: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        feat_v = video_out["features"]  # [B, T, 256]
        feat_a = audio_out["features"]  # [B, T, 256]
        bsz, t_steps, _ = feat_v.shape

        concat_feat = torch.cat([feat_v, feat_a], dim=-1)  # [B, T, 512]
        pred = self.mlp(concat_feat)  # [B, T, 3]
        weights = torch.full(
            (bsz, t_steps, 2),
            0.5,
            device=feat_v.device,
            dtype=feat_v.dtype,
        )
        return {
            "pred": pred,
            "weights": weights,
        }
