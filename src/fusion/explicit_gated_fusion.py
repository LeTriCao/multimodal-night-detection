"""Explicit Quality-Biased Temperature-Scaled Gated Fusion (Phase A1.2).

Addresses the soft-gate leakage bottleneck of v1 `QualityAwareGatedFusion` (where `w_video`
floored near 0.29 even when `q_video ~ 0.02`) via:

    g_tilde_m = g_m(f_v, f_a) + alpha * log(q_m + eps)
    [w_v, w_a] = Softmax([g_tilde_v, g_tilde_a] / tau)

with strictly positive learnable `alpha > 0` (init 2.0), strictly bounded learnable
temperature `tau in [0.2, 2.0]` (init 1.0), and a differentiable audio-healthy visual-collapse
failover shortcut when `q_v < 0.1` and `q_a > 0.5` so visual corruption never degrades
predictions below the Audio-Only lower bound.

Also exposes an optional `attack_prob [B, T, 1]` input for Phase B1 Self-Healing Failover.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(float(y), 1e-6)))


def _inv_sigmoid_bounded(val: float, low: float, high: float) -> float:
    p = (float(val) - float(low)) / max(float(high) - float(low), 1e-6)
    p = min(max(p, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


class ExplicitQualityBiasedGatedFusion(nn.Module):
    """Explicit quality-biased temperature-scaled fusion with visual-collapse failover."""

    def __init__(
        self,
        feature_dim: int = 256,
        gate_hidden_dim: int = 128,
        dropout: float = 0.2,
        alpha_init: float = 2.0,
        tau_init: float = 1.0,
        tau_min: float = 0.2,
        tau_max: float = 2.0,
        max_mlp_logit: float = 3.0,
        failover_threshold: float = 0.10,
        failover_slope: float = 0.02,
        audio_healthy_threshold: float = 0.50,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.max_mlp_logit = float(max_mlp_logit)
        self.failover_threshold = float(failover_threshold)
        self.failover_slope = float(failover_slope)
        self.audio_healthy_threshold = float(audio_healthy_threshold)
        self.eps = float(eps)

        gate_in_dim = self.feature_dim * 2 + 2
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, int(gate_hidden_dim)),
            nn.LayerNorm(int(gate_hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(int(gate_hidden_dim), 2),
        )

        # Strictly positive learnable log-quality bias multiplier alpha > 0
        self.alpha_raw = nn.Parameter(torch.tensor(_inv_softplus(alpha_init), dtype=torch.float32))
        # Strictly bounded learnable temperature tau in [tau_min, tau_max]
        self.tau_raw = nn.Parameter(
            torch.tensor(_inv_sigmoid_bounded(tau_init, tau_min, tau_max), dtype=torch.float32)
        )

        self.pred_head = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 3),
            nn.Tanh(),
        )

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self.alpha_raw)

    @property
    def tau(self) -> torch.Tensor:
        return self.tau_min + (self.tau_max - self.tau_min) * torch.sigmoid(self.tau_raw)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "ExplicitQualityBiasedGatedFusion":
        f_cfg = cfg.get("fusion", cfg)
        return cls(
            feature_dim=int(f_cfg.get("feature_dim", 256)),
            gate_hidden_dim=int(f_cfg.get("gate_hidden_dim", 128)),
            dropout=float(f_cfg.get("dropout", 0.2)),
            alpha_init=float(f_cfg.get("alpha_init", 2.0)),
            tau_init=float(f_cfg.get("tau_init", 1.0)),
            tau_min=float(f_cfg.get("tau_min", 0.2)),
            tau_max=float(f_cfg.get("tau_max", 2.0)),
            max_mlp_logit=float(f_cfg.get("max_mlp_logit", 3.0)),
            failover_threshold=float(f_cfg.get("failover_threshold", 0.10)),
            failover_slope=float(f_cfg.get("failover_slope", 0.02)),
            audio_healthy_threshold=float(f_cfg.get("audio_healthy_threshold", 0.50)),
            eps=float(f_cfg.get("eps", 1e-4)),
        )

    def forward(
        self,
        video_out: Dict[str, torch.Tensor],
        audio_out: Dict[str, torch.Tensor],
        attack_prob: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        feat_v = video_out["features"]  # [B, T, 256]
        feat_a = audio_out["features"]  # [B, T, 256]
        qual_v = video_out["quality"]  # [B, T, 1]
        qual_a = audio_out["quality"]  # [B, T, 1]

        gate_in = torch.cat([feat_v, feat_a, qual_v, qual_a], dim=-1)  # [B, T, 514]
        raw_mlp = self.gate_mlp(gate_in)

        # Compute log-quality bias, temperature softmax, and failover mask in float32 (AMP-safe)
        g_mlp = self.max_mlp_logit * torch.tanh(raw_mlp.float())
        q_v_f = qual_v.float().clamp(min=self.eps, max=1.0)
        q_a_f = qual_a.float().clamp(min=self.eps, max=1.0)
        q_pair = torch.cat([q_v_f, q_a_f], dim=-1)  # [B, T, 2]

        alpha = self.alpha.float()
        tau = self.tau.float()
        logits = (g_mlp + alpha * torch.log(q_pair)) / tau
        base_weights = F.softmax(logits, dim=-1)  # [B, T, 2], sum == 1.0

        # Smooth failover shortcut when Video collapses (q_v < 0.1) while Audio is healthy (q_a > 0.5)
        video_broken = torch.sigmoid((self.failover_threshold - q_v_f) / self.failover_slope)
        audio_healthy = torch.sigmoid((q_a_f - self.audio_healthy_threshold) / 0.08)
        failover_mask = video_broken * audio_healthy  # [B, T, 1] in (0, 1)

        if attack_prob is not None:
            atk = attack_prob.float().clamp(0.0, 1.0)
            failover_mask = torch.maximum(failover_mask, atk)

        w_v = base_weights[..., 0:1] * (1.0 - failover_mask)
        w_a = 1.0 - w_v
        weights = torch.cat([w_v, w_a], dim=-1).to(dtype=feat_v.dtype)

        w_v_cast = weights[..., 0:1]
        w_a_cast = weights[..., 1:2]
        failover_cast = failover_mask.to(dtype=feat_v.dtype)

        fused_feat = w_v_cast * feat_v + w_a_cast * feat_a  # [B, T, 256]
        pred_fusion = self.pred_head(fused_feat)  # [B, T, 3] in [-1, 1]
        pred = (1.0 - failover_cast) * pred_fusion + failover_cast * audio_out["pred"]

        return {
            "pred": pred,
            "weights": weights,
            "fused_features": fused_feat,
            "failover_mask": failover_cast,
            "gate_alpha": alpha.detach(),
            "gate_tau": tau.detach(),
        }
