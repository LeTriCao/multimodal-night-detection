"""Unit tests for Luồng 2: VideoEncoder, AudioEncoder, LateFusion, ConcatFusion, QualityAwareGatedFusion."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from src.data.sync_loader import load_config
from src.fusion import (
    ConcatFusion,
    LateFusion,
    QualityAwareGatedFusion,
    VALID_MODEL_TYPES,
    build_model,
)
from src.modalities import AudioEncoder, VideoEncoder

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_video_encoder_interface_and_backward() -> None:
    enc = VideoEncoder(pretrained=False, feature_dim=256, gru_hidden=128, gru_layers=2)
    video = torch.randn(2, 20, 3, 224, 224)

    out = enc(video)
    assert set(out.keys()) == {"features", "pred", "quality"}
    assert out["features"].shape == (2, 20, 256)
    assert out["pred"].shape == (2, 20, 3)
    assert out["quality"].shape == (2, 20, 1)

    assert (out["pred"] >= -1.0).all() and (out["pred"] <= 1.0).all()
    assert (out["quality"] > 0.0).all() and (out["quality"] < 1.0).all()

    loss = out["pred"].pow(2).mean() + out["quality"].mean()
    loss.backward()
    grads = [p.grad for p in enc.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum().item() > 0 for g in grads)


def test_audio_encoder_interface_and_backward() -> None:
    enc = AudioEncoder(in_channels=7, feature_dim=256, gru_hidden=128, gru_layers=2)
    audio = torch.randn(2, 7, 100, 64)

    out = enc(audio)
    assert set(out.keys()) == {"features", "pred", "quality"}
    assert out["features"].shape == (2, 20, 256)
    assert out["pred"].shape == (2, 20, 3)
    assert out["quality"].shape == (2, 20, 1)

    assert (out["pred"] >= -1.0).all() and (out["pred"] <= 1.0).all()
    assert (out["quality"] > 0.0).all() and (out["quality"] < 1.0).all()

    loss = out["pred"].pow(2).mean() + out["quality"].mean()
    loss.backward()
    grads = [p.grad for p in enc.parameters() if p.requires_grad]
    assert any(g is not None and g.abs().sum().item() > 0 for g in grads)


def test_late_concat_and_gated_fusion_modules() -> None:
    bsz, t_steps = 2, 20
    video_out = {
        "features": torch.randn(bsz, t_steps, 256, requires_grad=True),
        "pred": torch.tanh(torch.randn(bsz, t_steps, 3)).detach().requires_grad_(True),
        "quality": torch.sigmoid(torch.randn(bsz, t_steps, 1)).detach().requires_grad_(True),
    }
    audio_out = {
        "features": torch.randn(bsz, t_steps, 256, requires_grad=True),
        "pred": torch.tanh(torch.randn(bsz, t_steps, 3)).detach().requires_grad_(True),
        "quality": torch.sigmoid(torch.randn(bsz, t_steps, 1)).detach().requires_grad_(True),
    }

    # 1) Late Fusion
    late = LateFusion(video_weight=0.6, audio_weight=0.4)
    out_late = late(video_out, audio_out)
    assert out_late["pred"].shape == (bsz, t_steps, 3)
    assert out_late["weights"].shape == (bsz, t_steps, 2)
    assert torch.allclose(out_late["weights"].sum(dim=-1), torch.ones(bsz, t_steps), atol=1e-6)
    assert torch.allclose(
        out_late["pred"], 0.6 * video_out["pred"] + 0.4 * audio_out["pred"], atol=1e-6
    )

    # 2) Concat Fusion (A01)
    concat = ConcatFusion(feature_dim=256)
    out_concat = concat(video_out, audio_out)
    assert out_concat["pred"].shape == (bsz, t_steps, 3)
    assert out_concat["weights"].shape == (bsz, t_steps, 2)
    assert torch.allclose(out_concat["weights"].sum(dim=-1), torch.ones(bsz, t_steps), atol=1e-6)

    # 3) Quality-Aware Gated Fusion (E04/E05)
    gated = QualityAwareGatedFusion(feature_dim=256, gate_hidden_dim=128)
    out_gated = gated(video_out, audio_out)
    assert out_gated["pred"].shape == (bsz, t_steps, 3)
    assert out_gated["weights"].shape == (bsz, t_steps, 2)
    assert (out_gated["weights"] >= 0.0).all() and (out_gated["weights"] <= 1.0).all()
    assert torch.allclose(out_gated["weights"].sum(dim=-1), torch.ones(bsz, t_steps), atol=1e-5)

    # Verify gradient flows back through both features and quality scores
    out_gated["pred"].pow(2).mean().backward()
    assert video_out["features"].grad is not None
    assert audio_out["features"].grad is not None
    assert video_out["quality"].grad is not None
    assert audio_out["quality"].grad is not None


@pytest.mark.parametrize("model_type", VALID_MODEL_TYPES)
def test_build_model_end_to_end_all_variants(model_type: str) -> None:
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "fusion.yaml"))
    cfg["model"]["type"] = model_type
    cfg["model"]["video"]["pretrained"] = False

    model = build_model(cfg)
    video = torch.randn(2, 20, 3, 224, 224)
    audio = torch.randn(2, 7, 100, 64)

    out = model(video=video, audio=audio)
    assert out["pred"].shape == (2, 20, 3)
    assert out["weights"].shape == (2, 20, 2)
    assert torch.allclose(out["weights"].sum(dim=-1), torch.ones(2, 20), atol=1e-5)

    loss = out["pred"].pow(2).mean()
    loss.backward()
    has_grad = any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in model.parameters()
        if p.requires_grad
    )
    assert has_grad
