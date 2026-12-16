"""Unit tests for Phase A1 Q2 upgrades: Explicit Quality-Biased Gated Fusion & Warm-Start."""

from __future__ import annotations

import copy
from pathlib import Path

import torch

from src.data.sync_loader import load_config
from src.fusion import ExplicitQualityBiasedGatedFusion, build_model
from src.train import run_training


def test_explicit_quality_biased_gate_suppresses_corrupted_video_and_preserves_audio() -> None:
    """When q_v drops to 0.02 with healthy q_a=0.95, w_v must drop << 0.08 and match audio pred."""
    torch.manual_seed(42)
    fusion = ExplicitQualityBiasedGatedFusion(
        feature_dim=256,
        alpha_init=2.0,
        tau_init=1.0,
        tau_min=0.2,
        tau_max=2.0,
    )
    fusion.eval()

    bsz, t_steps = 2, 20
    feat_v = torch.randn(bsz, t_steps, 256)
    feat_a = torch.randn(bsz, t_steps, 256)
    pred_v = torch.tanh(torch.randn(bsz, t_steps, 3))
    pred_a = torch.tanh(torch.randn(bsz, t_steps, 3))

    # Case 1: Clean (q_v=0.95, q_a=0.95) -> weights sum to 1, failover near 0
    out_clean = fusion(
        {"features": feat_v, "pred": pred_v, "quality": torch.full((bsz, t_steps, 1), 0.95)},
        {"features": feat_a, "pred": pred_a, "quality": torch.full((bsz, t_steps, 1), 0.95)},
    )
    assert out_clean["pred"].shape == (bsz, t_steps, 3)
    assert out_clean["weights"].shape == (bsz, t_steps, 2)
    assert torch.allclose(out_clean["weights"].sum(dim=-1), torch.ones(bsz, t_steps), atol=1e-5)
    assert float(out_clean["failover_mask"].mean().item()) < 0.01

    # Case 2: Collapsed video (q_v=0.02) + healthy audio (q_a=0.95) -> w_v < 0.01 & pred ~ pred_a
    out_blur = fusion(
        {"features": feat_v, "pred": pred_v, "quality": torch.full((bsz, t_steps, 1), 0.02)},
        {"features": feat_a, "pred": pred_a, "quality": torch.full((bsz, t_steps, 1), 0.95)},
    )
    mean_wv_blur = float(out_blur["weights"][..., 0].mean().item())
    assert mean_wv_blur < 0.01, f"Expected w_v < 0.01 under video collapse, got {mean_wv_blur:.4f}"
    assert torch.allclose(out_blur["weights"].sum(dim=-1), torch.ones(bsz, t_steps), atol=1e-5)
    assert torch.allclose(out_blur["pred"], pred_a, atol=0.05)

    # Case 3: Phase B hook - attack_prob=1.0 on clean video forces failover w_v -> 0 & pred == pred_a
    out_attack = fusion(
        {"features": feat_v, "pred": pred_v, "quality": torch.full((bsz, t_steps, 1), 0.98)},
        {"features": feat_a, "pred": pred_a, "quality": torch.full((bsz, t_steps, 1), 0.95)},
        attack_prob=torch.ones((bsz, t_steps, 1)),
    )
    assert float(out_attack["weights"][..., 0].max().item()) < 1e-6
    assert torch.allclose(out_attack["pred"], pred_a, atol=1e-5)

    # Parameter bounds check
    assert float(fusion.alpha.item()) > 0.0
    assert 0.2 <= float(fusion.tau.item()) <= 2.0


def test_explicit_gated_fusion_end_to_end_backward_and_grad_flow() -> None:
    """build_model with `explicit_gated_fusion` must forward & backprop cleanly into alpha/tau."""
    cfg = copy.deepcopy(load_config("configs/q2_a1_gated.yaml"))
    cfg["model"]["video"]["pretrained"] = False

    model = build_model(cfg)
    video = torch.randn(2, 20, 3, 224, 224)
    audio = torch.randn(2, 7, 100, 64)

    out = model(video=video, audio=audio)
    assert out["pred"].shape == (2, 20, 3)
    assert out["weights"].shape == (2, 20, 2)
    assert torch.allclose(out["weights"].sum(dim=-1), torch.ones(2, 20), atol=1e-5)

    loss = out["pred"].pow(2).mean() + out["weights"][..., 0].mean() * 0.01
    loss.backward()
    assert model.fusion_module.alpha_raw.grad is not None
    assert model.fusion_module.tau_raw.grad is not None


def test_two_stage_warm_start_freezes_audio_then_unfreezes_and_resumes(tmp_path: Path) -> None:
    """Verify warm-start loading, exact freezing during stage 1, unfreezing in stage 2, and resume."""
    # Step 1: Create a tiny dummy pretrained audio checkpoint
    a_cfg = copy.deepcopy(load_config("configs/q2_a1_audio.yaml"))
    a_cfg["dataset"]["dummy_num_train"] = 8
    a_cfg["dataset"]["dummy_num_val"] = 4
    a_cfg["training"]["epochs"] = 1
    a_cfg["training"]["batch_size"] = 4
    a_cfg["training"]["amp"] = False
    a_cfg["training"]["checkpoint_dir"] = str(tmp_path / "ckpt_audio")
    a_summary = run_training(a_cfg, dummy_mode=True, device=torch.device("cpu"))
    audio_ckpt_path = Path(a_summary["best_checkpoint"])
    assert audio_ckpt_path.exists()

    a_loaded = torch.load(audio_ckpt_path, map_location="cpu", weights_only=False)
    audio_weight_key = next(
        k
        for k, v in a_loaded["model_state_dict"].items()
        if k.startswith("audio_encoder.") and k.endswith(".weight") and v.is_floating_point()
    )
    ref_audio_w = a_loaded["model_state_dict"][audio_weight_key].clone()

    # Step 2: Run 1 epoch of fusion with freeze_audio_epochs=1 -> audio weights MUST stay bit-identical
    f_cfg = copy.deepcopy(load_config("configs/q2_a1_gated.yaml"))
    f_cfg["dataset"]["dummy_num_train"] = 8
    f_cfg["dataset"]["dummy_num_val"] = 4
    f_cfg["model"]["video"]["pretrained"] = False
    f_cfg["training"]["epochs"] = 1
    f_cfg["training"]["batch_size"] = 4
    f_cfg["training"]["amp"] = False
    f_cfg["training"]["checkpoint_dir"] = str(tmp_path / "ckpt_fusion")
    f_cfg["training"]["warm_start"] = {
        "audio_checkpoint": str(audio_ckpt_path),
        "video_checkpoint": None,
        "freeze_audio_epochs": 1,
        "freeze_video_epochs": 0,
    }
    f_sum_1 = run_training(f_cfg, dummy_mode=True, device=torch.device("cpu"))
    stage1_ckpt = torch.load(f_sum_1["last_checkpoint"], map_location="cpu", weights_only=False)
    w_after_stage1 = stage1_ckpt["model_state_dict"][audio_weight_key]
    assert torch.equal(w_after_stage1, ref_audio_w), "Audio encoder weights changed while frozen!"

    # Step 3: Resume for epoch 2 (audio unfrozen) -> audio weights MUST now update cleanly
    f_cfg["training"]["epochs"] = 2
    f_sum_2 = run_training(f_cfg, dummy_mode=True, device=torch.device("cpu"), resume=True)
    stage2_ckpt = torch.load(f_sum_2["last_checkpoint"], map_location="cpu", weights_only=False)
    w_after_stage2 = stage2_ckpt["model_state_dict"][audio_weight_key]
    assert not torch.equal(w_after_stage2, ref_audio_w), "Audio encoder weights did not update after unfreezing!"
    assert len(f_sum_2["history"]) == 2
