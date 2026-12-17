"""Fusion modules and unified MultimodalSystem factory for v1, Phase A1, and Phase A2 models."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.fusion.explicit_gated_fusion import (
    AudioGuidedQualityGatedFusion,
    ExplicitQualityBiasedGatedFusion,
)
from src.fusion.gated_fusion import QualityAwareGatedFusion
from src.fusion.late_fusion import ConcatFusion, LateFusion
from src.fusion.sota_baselines import CrossModalAttnFusion, EvidentialFusion, FiLMFusion
from src.modalities.audio_encoder import AudioEncoder
from src.modalities.conformer_audio import ResNetConformerAudioEncoder
from src.modalities.video_encoder import VideoEncoder

VALID_MODEL_TYPES = (
    "video_only",
    "audio_only",
    "late_fusion",
    "concat_fusion",
    "gated_fusion",
    "explicit_gated_fusion",
    "av_qagf",
    "cross_attn_fusion",
    "film_fusion",
    "evidential_fusion",
)


class MultimodalSystem(nn.Module):
    """Unified end-to-end model wrapper supporting unimodal baselines and all fusion variants."""

    def __init__(
        self,
        model_type: str,
        video_encoder: Optional[nn.Module] = None,
        audio_encoder: Optional[nn.Module] = None,
        fusion_module: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        if model_type not in VALID_MODEL_TYPES:
            raise ValueError(f"Unsupported model_type '{model_type}'. Valid: {VALID_MODEL_TYPES}.")

        self.model_type = model_type
        self.video_encoder = video_encoder
        self.audio_encoder = audio_encoder
        self.fusion_module = fusion_module

    def forward(
        self,
        video: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        attack_prob: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if self.model_type == "video_only":
            if video is None or self.video_encoder is None:
                raise ValueError("video_only model requires `video` tensor and video_encoder.")
            v_out = self.video_encoder(video)
            bsz, t_steps, _ = v_out["pred"].shape
            weights = torch.zeros((bsz, t_steps, 2), device=video.device, dtype=v_out["pred"].dtype)
            weights[..., 0] = 1.0
            return {
                "pred": v_out["pred"],
                "weights": weights,
                "video_out": v_out,
                "audio_out": None,
            }

        if self.model_type == "audio_only":
            if audio is None or self.audio_encoder is None:
                raise ValueError("audio_only model requires `audio` tensor and audio_encoder.")
            a_out = self.audio_encoder(audio)
            bsz, t_steps, _ = a_out["pred"].shape
            weights = torch.zeros((bsz, t_steps, 2), device=audio.device, dtype=a_out["pred"].dtype)
            weights[..., 1] = 1.0
            return {
                "pred": a_out["pred"],
                "weights": weights,
                "video_out": None,
                "audio_out": a_out,
            }

        if video is None or audio is None:
            raise ValueError(f"Fusion model '{self.model_type}' requires both video and audio inputs.")
        assert self.video_encoder is not None and self.audio_encoder is not None
        assert self.fusion_module is not None

        v_out = self.video_encoder(video)
        a_out = self.audio_encoder(audio)
        if attack_prob is not None and isinstance(self.fusion_module, ExplicitQualityBiasedGatedFusion):
            f_out = self.fusion_module(v_out, a_out, attack_prob=attack_prob)
        else:
            f_out = self.fusion_module(v_out, a_out)

        result: Dict[str, Any] = {
            "pred": f_out["pred"],
            "weights": f_out["weights"],
            "video_out": v_out,
            "audio_out": a_out,
        }
        for extra_k in ("log_var_v", "log_var_a", "spatial_attn_weights", "failover_mask"):
            if extra_k in f_out:
                result[extra_k] = f_out[extra_k]
        return result


def _build_audio_encoder(m_cfg: Dict[str, Any]) -> nn.Module:
    a_cfg = m_cfg.get("audio", {})
    arch = str(a_cfg.get("arch", "crnn")).lower()
    if arch == "conformer":
        return ResNetConformerAudioEncoder.from_config(m_cfg)
    if arch == "crnn":
        return AudioEncoder.from_config(m_cfg)
    raise ValueError(f"Unsupported audio arch '{arch}'. Valid: 'crnn', 'conformer'.")


def build_model(cfg: Dict[str, Any]) -> MultimodalSystem:
    """Build a MultimodalSystem cleanly from YAML configuration."""
    m_cfg = cfg.get("model", cfg)
    model_type = str(m_cfg.get("type", "gated_fusion"))

    video_enc = VideoEncoder.from_config(m_cfg) if model_type != "audio_only" else None
    audio_enc = _build_audio_encoder(m_cfg) if model_type != "video_only" else None

    fusion_mod: Optional[nn.Module] = None
    if model_type == "late_fusion":
        fusion_mod = LateFusion.from_config(m_cfg)
    elif model_type == "concat_fusion":
        fusion_mod = ConcatFusion.from_config(m_cfg)
    elif model_type == "gated_fusion":
        fusion_mod = QualityAwareGatedFusion.from_config(m_cfg)
    elif model_type == "explicit_gated_fusion":
        fusion_mod = ExplicitQualityBiasedGatedFusion.from_config(m_cfg)
    elif model_type == "av_qagf":
        fusion_mod = AudioGuidedQualityGatedFusion.from_config(m_cfg)
    elif model_type == "cross_attn_fusion":
        fusion_mod = CrossModalAttnFusion.from_config(m_cfg)
    elif model_type == "film_fusion":
        fusion_mod = FiLMFusion.from_config(m_cfg)
    elif model_type == "evidential_fusion":
        fusion_mod = EvidentialFusion.from_config(m_cfg)

    return MultimodalSystem(
        model_type=model_type,
        video_encoder=video_enc,
        audio_encoder=audio_enc,
        fusion_module=fusion_mod,
    )


__all__ = [
    "LateFusion",
    "ConcatFusion",
    "QualityAwareGatedFusion",
    "ExplicitQualityBiasedGatedFusion",
    "AudioGuidedQualityGatedFusion",
    "CrossModalAttnFusion",
    "FiLMFusion",
    "EvidentialFusion",
    "MultimodalSystem",
    "VALID_MODEL_TYPES",
    "build_model",
]
