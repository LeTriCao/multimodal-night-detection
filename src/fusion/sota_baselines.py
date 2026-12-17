"""SOTA Multimodal Fusion Baselines for Fair Q2 Comparison (Phase A2.4).

Implements 3 published multimodal fusion paradigms sharing the exact same upgraded
Video (5-ch ResNet18 + 7x7 Spatial Tokens) and Audio (ResNet-Conformer) backbones:
    1. `CrossModalAttnFusion` (`cross_attn_fusion`):
       Audio-guided Multihead Cross-Attention over 7x7 spatial visual tokens WITHOUT
       explicit quality gating — directly ablates our Explicit Quality Gate.
    2. `FiLMFusion` (`film_fusion`):
       Feature-wise Linear Modulation where audio context modulates visual embeddings
       via learned affine parameters `(gamma, beta)`.
    3. `EvidentialFusion` (`evidential_fusion`):
       Uncertainty-Aware Inverse-Variance Fusion (Product-of-Experts / TMC-inspired)
       weighting modalities by learned inverse aleatoric variance `w_m ~ exp(-log_var_m)`.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttnFusion(nn.Module):
    """Audio-Guided Spatial Cross-Attention Fusion without Explicit Quality Gating (SOTA Baseline S1)."""

    def __init__(
        self,
        feature_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)

        self.v_align = nn.Sequential(nn.LayerNorm(self.feature_dim), nn.Linear(self.feature_dim, self.feature_dim))
        self.a_align = nn.Sequential(nn.LayerNorm(self.feature_dim), nn.Linear(self.feature_dim, self.feature_dim))
        self.token_norm = nn.LayerNorm(self.feature_dim)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.feature_dim,
            num_heads=int(num_heads),
            dropout=dropout,
            batch_first=True,
        )
        self.attn_out_norm = nn.LayerNorm(self.feature_dim)

        self.fusion_mlp = nn.Sequential(
            nn.Linear(self.feature_dim * 2, self.feature_dim),
            nn.LayerNorm(self.feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.pred_head = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 3),
            nn.Tanh(),
        )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "CrossModalAttnFusion":
        f_cfg = cfg.get("fusion", cfg)
        return cls(
            feature_dim=int(f_cfg.get("feature_dim", 256)),
            num_heads=int(f_cfg.get("num_heads", 4)),
            dropout=float(f_cfg.get("dropout", 0.2)),
        )

    def forward(
        self,
        video_out: Dict[str, torch.Tensor],
        audio_out: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        feat_v = self.v_align(video_out["features"])  # [B, T, D]
        feat_a = self.a_align(audio_out["features"])  # [B, T, D]
        bsz, t_steps, dim = feat_a.shape

        tokens = video_out.get("spatial_tokens")
        if tokens is not None:
            # tokens: [B, T, N, D] -> audio queries 49 spatial visual tokens per frame
            q = feat_a.reshape(bsz * t_steps, 1, dim)
            kv = self.token_norm(tokens).reshape(bsz * t_steps, tokens.shape[2], dim)
            attn_out, attn_w = self.cross_attn(q, kv, kv, need_weights=True, average_attn_weights=True)
            v_attended = self.attn_out_norm(feat_v + attn_out.reshape(bsz, t_steps, dim))
            spatial_attn = attn_w.reshape(bsz, t_steps, tokens.shape[2])
        else:
            q = feat_a
            kv = self.token_norm(feat_v)
            attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
            v_attended = self.attn_out_norm(feat_v + attn_out)
            spatial_attn = None

        fused = self.fusion_mlp(torch.cat([v_attended, feat_a], dim=-1))
        pred = self.pred_head(fused)
        weights = torch.full((bsz, t_steps, 2), 0.5, device=pred.device, dtype=pred.dtype)

        out: Dict[str, torch.Tensor] = {
            "pred": pred,
            "weights": weights,
            "fused_features": fused,
        }
        if spatial_attn is not None:
            out["spatial_attn_weights"] = spatial_attn
        return out


class FiLMFusion(nn.Module):
    """Feature-wise Linear Modulation (FiLM) Fusion Baseline (SOTA Baseline S2)."""

    def __init__(
        self,
        feature_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)

        self.v_align = nn.Sequential(nn.LayerNorm(self.feature_dim), nn.Linear(self.feature_dim, self.feature_dim))
        self.a_align = nn.Sequential(nn.LayerNorm(self.feature_dim), nn.Linear(self.feature_dim, self.feature_dim))
        self.film_gen = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.feature_dim, self.feature_dim * 2),
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(self.feature_dim * 2, self.feature_dim),
            nn.LayerNorm(self.feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.pred_head = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 3),
            nn.Tanh(),
        )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "FiLMFusion":
        f_cfg = cfg.get("fusion", cfg)
        return cls(
            feature_dim=int(f_cfg.get("feature_dim", 256)),
            dropout=float(f_cfg.get("dropout", 0.2)),
        )

    def forward(
        self,
        video_out: Dict[str, torch.Tensor],
        audio_out: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        feat_v = self.v_align(video_out["features"])
        feat_a = self.a_align(audio_out["features"])
        bsz, t_steps, _ = feat_a.shape

        gamma_beta = self.film_gen(feat_a)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        gamma = torch.tanh(gamma)
        feat_v_mod = (1.0 + gamma) * feat_v + beta

        fused = self.fusion_mlp(torch.cat([feat_v_mod, feat_a], dim=-1))
        pred = self.pred_head(fused)
        weights = torch.full((bsz, t_steps, 2), 0.5, device=pred.device, dtype=pred.dtype)
        return {
            "pred": pred,
            "weights": weights,
            "fused_features": fused,
        }


class EvidentialFusion(nn.Module):
    """Uncertainty-Aware Inverse-Variance Multimodal Fusion (TMC/Evidential Baseline S3)."""

    def __init__(
        self,
        feature_dim: int = 256,
        dropout: float = 0.2,
        log_var_clamp: float = 4.0,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.log_var_clamp = float(log_var_clamp)

        self.v_align = nn.Sequential(nn.LayerNorm(self.feature_dim), nn.Linear(self.feature_dim, self.feature_dim))
        self.a_align = nn.Sequential(nn.LayerNorm(self.feature_dim), nn.Linear(self.feature_dim, self.feature_dim))

        # Estimate per-frame aleatoric log-variance sigma_m^2(t) from modality features + quality
        self.var_head_v = nn.Sequential(
            nn.Linear(self.feature_dim + 1, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )
        self.var_head_a = nn.Sequential(
            nn.Linear(self.feature_dim + 1, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

        self.pred_head = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 3),
            nn.Tanh(),
        )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "EvidentialFusion":
        f_cfg = cfg.get("fusion", cfg)
        return cls(
            feature_dim=int(f_cfg.get("feature_dim", 256)),
            dropout=float(f_cfg.get("dropout", 0.2)),
            log_var_clamp=float(f_cfg.get("log_var_clamp", 4.0)),
        )

    def forward(
        self,
        video_out: Dict[str, torch.Tensor],
        audio_out: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        feat_v = self.v_align(video_out["features"])
        feat_a = self.a_align(audio_out["features"])
        qual_v = video_out["quality"]
        qual_a = audio_out["quality"]

        log_var_v = self.var_head_v(torch.cat([feat_v, qual_v], dim=-1)).float().clamp(
            -self.log_var_clamp, self.log_var_clamp
        )
        log_var_a = self.var_head_a(torch.cat([feat_a, qual_a], dim=-1)).float().clamp(
            -self.log_var_clamp, self.log_var_clamp
        )

        # Product-of-Experts inverse-variance weighting: w_m = exp(-log_var_m) / sum exp(-log_var_k)
        neg_lv = torch.cat([-log_var_v, -log_var_a], dim=-1)  # [B, T, 2]
        weights = F.softmax(neg_lv, dim=-1).to(dtype=feat_v.dtype)

        fused = weights[..., 0:1] * feat_v + weights[..., 1:2] * feat_a
        pred = self.pred_head(fused)
        return {
            "pred": pred,
            "weights": weights,
            "fused_features": fused,
            "log_var_v": log_var_v,
            "log_var_a": log_var_a,
        }
