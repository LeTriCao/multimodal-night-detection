"""Quality-Aware Gated Fusion Module (Main Academic Contribution: E04, E05, A02-A04).

Conforms to PLAN.md Section 2 Interface Contract:
    Input:  video_out dict {features [B, T, 256], pred [B, T, 3], quality [B, T, 1]}
            audio_out dict {features [B, T, 256], pred [B, T, 3], quality [B, T, 1]}
    Output: dict {
        "pred":    FloatTensor [B, T, 3]  (ACCDOA via Tanh),
        "weights": FloatTensor [B, T, 2]  ([w_video, w_audio] via Softmax, sum == 1.0),
    }
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


class QualityAwareGatedFusion(nn.Module):
    """Per-frame dynamic modality gating conditioned on features and quality scores.

    Concatenates `[feat_v, feat_a, quality_v, quality_a]` -> Gating MLP + Softmax ->
    dynamic frame-wise weights `[w_v, w_a]` -> `fused_feat = w_v * feat_v + w_a * feat_a`
    -> ACCDOA prediction head.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        gate_hidden_dim: int = 128,
        dropout: float = 0.2,
        use_quality_in_gate: bool = True,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.use_quality_in_gate = bool(use_quality_in_gate)

        gate_in_dim = self.feature_dim * 2 + (2 if self.use_quality_in_gate else 0)
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, int(gate_hidden_dim)),
            nn.LayerNorm(int(gate_hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(int(gate_hidden_dim), 2),
        )
        self.gate_softmax = nn.Softmax(dim=-1)

        self.pred_head = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 3),
            nn.Tanh(),
        )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "QualityAwareGatedFusion":
        f_cfg = cfg.get("fusion", cfg)
        return cls(
            feature_dim=int(f_cfg.get("feature_dim", 256)),
            gate_hidden_dim=int(f_cfg.get("gate_hidden_dim", 128)),
            dropout=float(f_cfg.get("dropout", 0.2)),
            use_quality_in_gate=bool(f_cfg.get("use_quality_in_gate", True)),
        )

    def forward(
        self,
        video_out: Dict[str, torch.Tensor],
        audio_out: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        feat_v = video_out["features"]  # [B, T, 256]
        feat_a = audio_out["features"]  # [B, T, 256]
        qual_v = video_out["quality"]  # [B, T, 1]
        qual_a = audio_out["quality"]  # [B, T, 1]

        if self.use_quality_in_gate:
            gate_in = torch.cat([feat_v, feat_a, qual_v, qual_a], dim=-1)  # [B, T, 514]
        else:
            gate_in = torch.cat([feat_v, feat_a], dim=-1)  # [B, T, 512]

        gate_logits = self.gate_mlp(gate_in)  # [B, T, 2]
        weights = self.gate_softmax(gate_logits)  # [B, T, 2], sum == 1.0

        w_v = weights[..., 0:1]  # [B, T, 1]
        w_a = weights[..., 1:2]  # [B, T, 1]
        fused_feat = w_v * feat_v + w_a * feat_a  # [B, T, 256]

        pred = self.pred_head(fused_feat)  # [B, T, 3] in [-1, 1]
        return {
            "pred": pred,
            "weights": weights,
            "fused_features": fused_feat,
        }
