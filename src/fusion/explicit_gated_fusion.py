"""Explicit Quality-Biased Temperature-Scaled Gated Fusion (Phase A1.2).

Addresses both root causes of v1 soft-gate leakage (`w_video ~ 0.29` under `q_video ~ 0.02`):
    1. Dedicated modality alignment projections (`v_align`, `a_align`: LayerNorm + Linear)
       map independently warm-started Video (`E01`) and Audio (`A1_E02`) embeddings into a
       shared 256-dim latent coordinate system before gated summation.
    2. Explicit log-quality logit bias with bounded positive gain `alpha in [0.5, 6.0]` and
       bounded temperature `tau in [0.2, 2.0]`:

           g_tilde_m = g_m(f_v_aligned, f_a_aligned) + alpha * log(clamp(q_m, 1e-4, 1.0))
           [w_v, w_a] = Softmax([g_tilde_v, g_tilde_a] / tau)

    3. Differentiable audio-healthy visual-collapse failover shortcut when `q_v < 0.1` and
       `q_a > 0.5` (plus optional `attack_prob [B, T, 1]` hook for Phase B1 Self-Healing
       Failover), preventing visual degradation from ever dropping below Audio-Only.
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
    """Feature-aligned explicit quality-biased temperature-scaled fusion with failover."""

    def __init__(
        self,
        feature_dim: int = 256,
        gate_hidden_dim: int = 128,
        dropout: float = 0.2,
        alpha_init: float = 2.0,
        alpha_min: float = 0.5,
        alpha_max: float = 6.0,
        tau_init: float = 0.7,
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
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.tau_min = float(tau_min)
        self.tau_max = float(tau_max)
        self.max_mlp_logit = float(max_mlp_logit)
        self.failover_threshold = float(failover_threshold)
        self.failover_slope = float(failover_slope)
        self.audio_healthy_threshold = float(audio_healthy_threshold)
        self.eps = float(eps)

        # Modality alignment layers synchronize independently warm-started latent spaces
        self.v_align = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, self.feature_dim),
        )
        self.a_align = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, self.feature_dim),
        )

        # Gate MLP takes aligned feature pairs; quality enters explicitly via alpha * log(q)
        self.gate_mlp = nn.Sequential(
            nn.Linear(self.feature_dim * 2, int(gate_hidden_dim)),
            nn.LayerNorm(int(gate_hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(int(gate_hidden_dim), 2),
        )

        # Learnable positive quality gain alpha in [alpha_min, alpha_max]
        self.alpha_raw = nn.Parameter(torch.tensor(_inv_softplus(alpha_init), dtype=torch.float32))
        # Learnable bounded softmax temperature tau in [tau_min, tau_max]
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
        return F.softplus(self.alpha_raw).clamp(min=self.alpha_min, max=self.alpha_max)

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
            alpha_min=float(f_cfg.get("alpha_min", 0.5)),
            alpha_max=float(f_cfg.get("alpha_max", 6.0)),
            tau_init=float(f_cfg.get("tau_init", 0.7)),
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
        feat_v = self.v_align(video_out["features"])  # [B, T, 256]
        feat_a = self.a_align(audio_out["features"])  # [B, T, 256]
        qual_v = video_out["quality"]  # [B, T, 1]
        qual_a = audio_out["quality"]  # [B, T, 1]

        gate_in = torch.cat([feat_v, feat_a], dim=-1)  # [B, T, 512]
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


class AudioGuidedQualityGatedFusion(ExplicitQualityBiasedGatedFusion):
    """Proposed Full Q2 Architecture (AV-QAGF, Phase A2.2):

    1. Audio-Guided 7x7 Spatial Cross-Attention: Audio's aligned 3D directional embedding
       queries all 49 spherical cells `(x, y, z)` of the 360-degree visual feature grid
       (enriched with YOLOv8n Person Spatial Prior + Motion) to lock onto the active speaker.
    2. Explicit Quality-Biased Temperature-Scaled Gating + Audio-Healthy Failover:
       Suppresses visual weight `w_v -> 0` under low-light/occlusion/attack while enabling
       sharp multimodal synergy on clean & moderately degraded scenes.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        gate_hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.2,
        alpha_init: float = 2.0,
        alpha_min: float = 0.5,
        alpha_max: float = 6.0,
        tau_init: float = 0.7,
        tau_min: float = 0.2,
        tau_max: float = 2.0,
        max_mlp_logit: float = 3.0,
        failover_threshold: float = 0.10,
        failover_slope: float = 0.02,
        audio_healthy_threshold: float = 0.50,
        eps: float = 1e-4,
        use_synergy_residual: bool = False,
        use_gated_fusion_mlp: bool = False,
        bypass_pred_head_on_failover: bool = True,
    ) -> None:
        super().__init__(
            feature_dim=feature_dim,
            gate_hidden_dim=gate_hidden_dim,
            dropout=dropout,
            alpha_init=alpha_init,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            tau_init=tau_init,
            tau_min=tau_min,
            tau_max=tau_max,
            max_mlp_logit=max_mlp_logit,
            failover_threshold=failover_threshold,
            failover_slope=failover_slope,
            audio_healthy_threshold=audio_healthy_threshold,
            eps=eps,
        )
        self.use_synergy_residual = bool(use_synergy_residual)
        self.use_gated_fusion_mlp = bool(use_gated_fusion_mlp)
        self.bypass_pred_head_on_failover = bool(bypass_pred_head_on_failover)

        self.token_norm = nn.LayerNorm(self.feature_dim)
        self.spatial_cross_attn = nn.MultiheadAttention(
            embed_dim=self.feature_dim,
            num_heads=int(num_heads),
            dropout=dropout,
            batch_first=True,
        )
        self.guided_norm = nn.LayerNorm(self.feature_dim)

        self.synergy_mlp: Optional[nn.Sequential] = None
        if self.use_synergy_residual:
            self.synergy_mlp = nn.Sequential(
                nn.Linear(self.feature_dim * 2, self.feature_dim),
                nn.LayerNorm(self.feature_dim),
                nn.GELU(),
                nn.Dropout(p=dropout),
                nn.Linear(self.feature_dim, self.feature_dim),
            )
            # Gentle initialization keeps Stage-1 warm-start stable while providing immediate gradients.
            nn.init.xavier_uniform_(self.synergy_mlp[-1].weight, gain=0.1)
            nn.init.zeros_(self.synergy_mlp[-1].bias)

        self.gated_fusion_mlp: Optional[nn.Sequential] = None
        if self.use_gated_fusion_mlp:
            # Strict superset of CrossModalAttnFusion's fusion_mlp with quality-modulated inputs:
            # v_gated = (2*w_v)*feat_v vanishes identically to 0 when w_v == 0 (zero visual leakage!),
            # while preserving full 512->256 nonlinear capacity across both clean and failover regimes.
            self.gated_fusion_mlp = nn.Sequential(
                nn.Linear(self.feature_dim * 2, self.feature_dim),
                nn.LayerNorm(self.feature_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
            )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "AudioGuidedQualityGatedFusion":
        f_cfg = cfg.get("fusion", cfg)
        return cls(
            feature_dim=int(f_cfg.get("feature_dim", 256)),
            gate_hidden_dim=int(f_cfg.get("gate_hidden_dim", 128)),
            num_heads=int(f_cfg.get("num_heads", 4)),
            dropout=float(f_cfg.get("dropout", 0.2)),
            alpha_init=float(f_cfg.get("alpha_init", 2.0)),
            alpha_min=float(f_cfg.get("alpha_min", 0.5)),
            alpha_max=float(f_cfg.get("alpha_max", 6.0)),
            tau_init=float(f_cfg.get("tau_init", 0.7)),
            tau_min=float(f_cfg.get("tau_min", 0.2)),
            tau_max=float(f_cfg.get("tau_max", 2.0)),
            max_mlp_logit=float(f_cfg.get("max_mlp_logit", 3.0)),
            failover_threshold=float(f_cfg.get("failover_threshold", 0.10)),
            failover_slope=float(f_cfg.get("failover_slope", 0.02)),
            audio_healthy_threshold=float(f_cfg.get("audio_healthy_threshold", 0.50)),
            eps=float(f_cfg.get("eps", 1e-4)),
            use_synergy_residual=bool(f_cfg.get("use_synergy_residual", False)),
            use_gated_fusion_mlp=bool(f_cfg.get("use_gated_fusion_mlp", False)),
            bypass_pred_head_on_failover=bool(f_cfg.get("bypass_pred_head_on_failover", True)),
        )

    def forward(
        self,
        video_out: Dict[str, torch.Tensor],
        audio_out: Dict[str, torch.Tensor],
        attack_prob: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        feat_v_base = self.v_align(video_out["features"])  # [B, T, D]
        feat_a = self.a_align(audio_out["features"])  # [B, T, D]
        qual_v = video_out["quality"]
        qual_a = audio_out["quality"]

        bsz, t_steps, dim = feat_a.shape
        tokens = video_out.get("spatial_tokens")
        spatial_attn: Optional[torch.Tensor] = None
        if tokens is not None:
            q = feat_a.reshape(bsz * t_steps, 1, dim)
            kv = self.token_norm(tokens).reshape(bsz * t_steps, tokens.shape[2], dim)
            attn_out, attn_w = self.spatial_cross_attn(
                q, kv, kv, need_weights=True, average_attn_weights=True
            )
            feat_v = self.guided_norm(feat_v_base + attn_out.reshape(bsz, t_steps, dim))
            spatial_attn = attn_w.reshape(bsz, t_steps, tokens.shape[2])
        else:
            feat_v = feat_v_base

        gate_in = torch.cat([feat_v, feat_a], dim=-1)
        raw_mlp = self.gate_mlp(gate_in)

        g_mlp = self.max_mlp_logit * torch.tanh(raw_mlp.float())
        q_v_f = qual_v.float().clamp(min=self.eps, max=1.0)
        q_a_f = qual_a.float().clamp(min=self.eps, max=1.0)
        q_pair = torch.cat([q_v_f, q_a_f], dim=-1)

        alpha = self.alpha.float()
        tau = self.tau.float()
        logits = (g_mlp + alpha * torch.log(q_pair)) / tau
        base_weights = F.softmax(logits, dim=-1)

        video_broken = torch.sigmoid((self.failover_threshold - q_v_f) / self.failover_slope)
        audio_healthy = torch.sigmoid((q_a_f - self.audio_healthy_threshold) / 0.08)
        failover_mask = video_broken * audio_healthy

        if attack_prob is not None:
            atk = attack_prob.float().clamp(0.0, 1.0)
            failover_mask = torch.maximum(failover_mask, atk)

        w_v = base_weights[..., 0:1] * (1.0 - failover_mask)
        w_a = 1.0 - w_v
        weights = torch.cat([w_v, w_a], dim=-1).to(dtype=feat_v.dtype)

        w_v_cast = weights[..., 0:1]
        w_a_cast = weights[..., 1:2]
        failover_cast = failover_mask.to(dtype=feat_v.dtype)

        if self.gated_fusion_mlp is not None:
            v_gated = (2.0 * w_v_cast) * feat_v
            a_gated = (2.0 * w_a_cast) * feat_a
            fused_feat = self.gated_fusion_mlp(torch.cat([v_gated, a_gated], dim=-1)) + w_a_cast * feat_a
        else:
            fused_feat = w_v_cast * feat_v + w_a_cast * feat_a
            if self.synergy_mlp is not None:
                # Quality-gated nonlinear cross-modal synergy:
                # Equals 1.0 at balanced clean fusion (w_v=w_a=0.5) and vanishes
                # identically to 0.0 when either stream collapses or is attacked.
                synergy_gate = (4.0 * w_v * w_a).to(dtype=feat_v.dtype)
                synergy_in = torch.cat([w_v_cast * feat_v, w_a_cast * feat_a], dim=-1)
                fused_feat = fused_feat + synergy_gate * self.synergy_mlp(synergy_in)

        pred_fusion = self.pred_head(fused_feat)
        if self.bypass_pred_head_on_failover:
            pred = (1.0 - failover_cast) * pred_fusion + failover_cast * audio_out["pred"]
        else:
            pred = pred_fusion

        out: Dict[str, torch.Tensor] = {
            "pred": pred,
            "weights": weights,
            "fused_features": fused_feat,
            "failover_mask": failover_cast,
            "gate_alpha": alpha.detach(),
            "gate_tau": tau.detach(),
        }
        if spatial_attn is not None:
            out["spatial_attn_weights"] = spatial_attn
        return out
