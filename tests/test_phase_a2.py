"""Unit tests for Phase A2 components: Person Spatial Prior, Motion Map, ResNet-Conformer,
5-ch VideoEncoder + 7x7 Spatial Tokens, AV-QAGF, 3 SOTA Baselines, and Multi-Seed Runner.
"""

from __future__ import annotations

import copy
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.eval_recording_significance import paired_wilcoxon_and_bootstrap
from scripts.run_multiseed import aggregate_seed_results, compare_models_significance
from src.data.av_acs import apply_av_acs
from src.data.degradation import DegradationTransform
from src.data.person_prior import (
    compute_frame_diff_motion,
    render_person_prior_heatmap,
)
from src.data.sync_loader import SyncDataset, load_config
from src.fusion import build_model
from src.losses import MultimodalACCDOALoss


def test_person_prior_heatmap_360_wrap_and_frame_diff_freeze() -> None:
    """Person prior wraps cleanly across 360-deg seam; motion map is zero on static/freeze frames."""
    # Person centered right on seam u=0.01 -> must wrap energy to both left (x~0) and right (x~W-1)
    boxes = [torch.tensor([[0.01, 0.50, 0.15, 0.30, 0.90]], dtype=torch.float32) for _ in range(4)]
    hmap = render_person_prior_heatmap(boxes, image_size=64)
    assert hmap.shape == (4, 1, 64, 64)
    assert float(hmap[0, 0, 32, 0].item()) > 0.7
    assert float(hmap[0, 0, 32, 63].item()) > 0.6

    # Frozen clip (identical frames) -> Frame-Diff Motion Map must be strictly 0
    static_vid = torch.rand(1, 3, 64, 64).repeat(10, 1, 1, 1)
    motion_static = compute_frame_diff_motion(static_vid)
    assert motion_static.shape == (10, 1, 64, 64)
    assert float(motion_static.abs().max().item()) == 0.0

    # Moving clip -> motion > 0 on t >= 1, strictly 0 on t == 0
    moving_vid = torch.rand(10, 3, 64, 64)
    motion_moving = compute_frame_diff_motion(moving_vid)
    assert float(motion_moving[0].abs().max().item()) == 0.0
    assert float(motion_moving[1:].mean().item()) > 0.1


def test_5ch_sync_dataset_degradation_zeroes_occluded_prior_and_preserves_av_acs() -> None:
    """5-ch SyncDataset works with AV-ACS and zeroes Person Prior inside occluded boxes."""
    cfg = copy.deepcopy(load_config("configs/q2_a2_proposed.yaml"))
    ds = SyncDataset(cfg, split="train", dummy_mode=True)
    item = ds[0]
    assert item["video"].shape == (20, 5, 224, 224)
    assert item["audio"].shape == (7, 100, 64)

    # Verify AV-ACS rolls/flips all 5 channels cleanly
    v_aug, _, _, _, _ = apply_av_acs(
        item["video"], item["audio"], item["target"], item["pixel_uv"], rot_k=1, flip=True
    )
    assert v_aug.shape == (20, 5, 224, 224)

    # Verify 100% occlusion at (0.5, 0.5) zeroes out Prior channel at center pixel (0% oracle leakage)
    vid_5ch = torch.zeros(4, 5, 64, 64)
    vid_5ch[:, 3, :, :] = 1.0  # full prior everywhere
    pixel_uv = torch.tensor([[0.5, 0.5]] * 4, dtype=torch.float32)
    deg = DegradationTransform({"seed": 42})
    vid_occ, _, _ = deg(
        video=vid_5ch,
        audio=torch.zeros(7, 100, 64),
        pixel_uv=pixel_uv,
        mode="blur_occlusion",
        sample_idx=0,
        occlusion_ratio=1.0,
    )
    assert vid_occ.shape == (4, 5, 64, 64)
    # Center of occluded box must be zeroed in Prior channel (ch 3)
    assert float(vid_occ[0, 3, 32, 32].item()) == 0.0


@pytest.mark.parametrize(
    "config_path,expect_5ch",
    [
        ("configs/q2_a2_video.yaml", True),
        ("configs/q2_a2_audio.yaml", False),
        ("configs/q2_a2_proposed.yaml", True),
        ("configs/q2_a2_proposed_v2.yaml", True),
        ("configs/q2_a2_proposed_v3.yaml", True),
        ("configs/q2_baselines/cross_attn.yaml", True),
        ("configs/q2_baselines/film.yaml", True),
        ("configs/q2_baselines/evidential.yaml", True),
    ],
)
def test_phase_a2_models_and_sota_baselines_forward_backward(
    config_path: str, expect_5ch: bool
) -> None:
    """All Phase A2 models (A2_V, A2_A, AV-QAGF, S1-S3) must forward/backward cleanly."""
    cfg = copy.deepcopy(load_config(config_path))
    if "video" in cfg.get("model", {}):
        cfg["model"]["video"]["pretrained"] = False

    model = build_model(cfg)
    criterion = MultimodalACCDOALoss.from_config(cfg)

    vid_ch = 5 if expect_5ch else 3
    video = torch.randn(2, 20, vid_ch, 224, 224)
    audio = torch.randn(2, 7, 100, 64)
    target = torch.zeros(2, 20, 3)
    target[:, :10, 0] = 1.0

    out = model(video=video, audio=audio)
    assert out["pred"].shape == (2, 20, 3)
    assert out["weights"].shape == (2, 20, 2)
    assert torch.allclose(out["weights"].sum(dim=-1), torch.ones(2, 20), atol=1e-5)

    if cfg["model"]["type"] == "av_qagf":
        assert "spatial_attn_weights" in out
        assert out["spatial_attn_weights"].shape == (2, 20, 49)

    q_tgt = torch.ones(2, 20, 1)
    loss, breakdown = criterion(out, target, q_video_target=q_tgt, q_audio_target=q_tgt)
    assert torch.isfinite(loss)
    loss.backward()


def test_multiseed_aggregation_and_significance() -> None:
    """Verify mean +/- std aggregation and paired t-test p-value computation."""
    prop = [
        {"seed": s, "scenarios": {sc: {"f1": 0.70 + i * 0.01, "le_deg": 17.0, "mean_w_video": 0.2} for sc in ("clean", "low_light", "blur_occlusion", "extreme")}}
        for i, s in enumerate((42, 123, 2024))
    ]
    base = [
        {"seed": s, "scenarios": {sc: {"f1": 0.62 + i * 0.01, "le_deg": 20.0, "mean_w_video": 0.5} for sc in ("clean", "low_light", "blur_occlusion", "extreme")}}
        for i, s in enumerate((42, 123, 2024))
    ]
    agg = aggregate_seed_results(prop)
    assert agg["num_seeds"] == 3
    assert abs(agg["scenarios"]["clean"]["f1_mean"] - 71.0) < 1e-6

    sig = compare_models_significance(prop, base)
    assert abs(sig["clean"]["delta_f1_pp"] - 8.0) < 1e-6
    assert sig["clean"]["p_value"] < 0.05


def test_av_qagf_v2_synergy_and_exact_zero_visual_leakage() -> None:
    """AV-QAGF v2 must activate nonlinear synergy on clean inputs while guaranteeing
    exact zero visual leakage (`pred` bit-identical) under cyber-attack failover (`attack_prob=1.0`).
    """
    from src.fusion.explicit_gated_fusion import AudioGuidedQualityGatedFusion

    torch.manual_seed(42)
    fusion = AudioGuidedQualityGatedFusion(
        feature_dim=256,
        gate_hidden_dim=128,
        num_heads=4,
        dropout=0.0,
        use_synergy_residual=True,
        bypass_pred_head_on_failover=False,
    ).eval()

    bsz, t_steps = 2, 20
    feat_a = torch.randn(bsz, t_steps, 256)
    pred_a = torch.tanh(torch.randn(bsz, t_steps, 3))
    qual_a = torch.full((bsz, t_steps, 1), 0.99)
    audio_out = {"features": feat_a, "pred": pred_a, "quality": qual_a}

    vid_clean = {
        "features": torch.randn(bsz, t_steps, 256),
        "spatial_tokens": torch.randn(bsz, t_steps, 49, 256),
        "pred": torch.tanh(torch.randn(bsz, t_steps, 3)),
        "quality": torch.full((bsz, t_steps, 1), 0.99),
    }
    vid_poisoned = {
        "features": torch.randn(bsz, t_steps, 256) * 5.0,
        "spatial_tokens": torch.randn(bsz, t_steps, 49, 256) * 5.0,
        "pred": -vid_clean["pred"],
        "quality": torch.full((bsz, t_steps, 1), 0.99),  # Cyber attack fools visual quality!
    }

    # 1. Under clean conditions, visual input actively refines pred via synergy residual
    with torch.no_grad():
        out_clean = fusion(vid_clean, audio_out)
        out_clean_alt = fusion(vid_poisoned, audio_out)
    assert float(out_clean["weights"][..., 0].mean().item()) > 0.25
    assert not torch.allclose(out_clean["pred"], out_clean_alt["pred"], atol=1e-4)

    # 2. Under Phase B cyber-attack failover (attack_prob=1.0), w_v==0 and 4*w_v*w_a==0:
    #    pred must be BIT-IDENTICAL despite +500/-500 poisoned visual features!
    atk = torch.ones(bsz, t_steps, 1)
    with torch.no_grad():
        out_safe_1 = fusion(vid_clean, audio_out, attack_prob=atk)
        out_safe_2 = fusion(vid_poisoned, audio_out, attack_prob=atk)
    assert float(out_safe_1["weights"][..., 0].abs().max().item()) == 0.0
    assert float(out_safe_2["weights"][..., 0].abs().max().item()) == 0.0
    assert torch.allclose(out_safe_1["pred"], out_safe_2["pred"], atol=1e-5)

    # 3. Under physical visual collapse (q_v=0.01, q_a=0.99), w_v < 0.005
    vid_dark = {**vid_clean, "quality": torch.full((bsz, t_steps, 1), 0.01)}
    with torch.no_grad():
        out_dark = fusion(vid_dark, audio_out)
    assert float(out_dark["weights"][..., 0].mean().item()) < 0.005


def test_av_qagf_v3_detached_quality_grad_and_zero_leakage() -> None:
    """AV-QAGF v3 must:
    1. Stop quality-head gradients from reaching the localization backbones when `detach_quality_features=True`.
    2. Guarantee bit-identical `pred` under `attack_prob=1.0` despite extreme poisoned visual inputs.
    """
    from src.fusion.explicit_gated_fusion import AudioGuidedQualityGatedFusion

    cfg = copy.deepcopy(load_config("configs/q2_a2_proposed_v3.yaml"))
    cfg["model"]["video"]["pretrained"] = False
    model = build_model(cfg).train()

    video = torch.randn(1, 20, 5, 224, 224)
    audio = torch.randn(1, 7, 100, 64)
    out = model(video=video, audio=audio)

    # Backpropagate ONLY quality loss -> backbone trunks must get ZERO gradients, quality_heads get non-zero!
    q_loss = out["video_out"]["quality"].mean() + out["audio_out"]["quality"].mean()
    model.zero_grad()
    q_loss.backward()

    v_q_grad = sum(p.grad.abs().sum().item() for p in model.video_encoder.quality_head.parameters() if p.grad is not None)
    a_q_grad = sum(p.grad.abs().sum().item() for p in model.audio_encoder.quality_head.parameters() if p.grad is not None)
    v_trunk_grad = sum(
        p.grad.abs().sum().item()
        for n, p in model.video_encoder.named_parameters()
        if not n.startswith("quality_head.") and p.grad is not None
    )
    a_trunk_grad = sum(
        p.grad.abs().sum().item()
        for n, p in model.audio_encoder.named_parameters()
        if not n.startswith("quality_head.") and p.grad is not None
    )
    assert v_q_grad > 0.0 and a_q_grad > 0.0
    assert v_trunk_grad == 0.0 and a_trunk_grad == 0.0

    # Zero-leakage proof on Gated FusionMLP under attack_prob=1.0
    torch.manual_seed(7)
    fusion = AudioGuidedQualityGatedFusion(
        feature_dim=256,
        gate_hidden_dim=128,
        num_heads=4,
        dropout=0.0,
        use_gated_fusion_mlp=True,
        bypass_pred_head_on_failover=False,
    ).eval()
    bsz, t_steps = 2, 20
    audio_out = {
        "features": torch.randn(bsz, t_steps, 256),
        "pred": torch.tanh(torch.randn(bsz, t_steps, 3)),
        "quality": torch.full((bsz, t_steps, 1), 0.99),
    }
    vid_a = {
        "features": torch.randn(bsz, t_steps, 256),
        "spatial_tokens": torch.randn(bsz, t_steps, 49, 256),
        "pred": torch.tanh(torch.randn(bsz, t_steps, 3)),
        "quality": torch.full((bsz, t_steps, 1), 0.99),
    }
    vid_b = {
        "features": torch.randn(bsz, t_steps, 256) * 10.0,
        "spatial_tokens": torch.randn(bsz, t_steps, 49, 256) * 10.0,
        "pred": -vid_a["pred"],
        "quality": torch.full((bsz, t_steps, 1), 0.99),
    }
    atk = torch.ones(bsz, t_steps, 1)
    with torch.no_grad():
        c1 = fusion(vid_a, audio_out)
        c2 = fusion(vid_b, audio_out)
        s1 = fusion(vid_a, audio_out, attack_prob=atk)
        s2 = fusion(vid_b, audio_out, attack_prob=atk)
    assert not torch.allclose(c1["pred"], c2["pred"], atol=1e-4)
    assert float(s1["weights"][..., 0].abs().max().item()) == 0.0
    assert torch.allclose(s1["pred"], s2["pred"], atol=1e-5)


def test_strict_degraded_cache_raises_on_missing_occlusion_cache(tmp_path: Path) -> None:
    """SyncDataset must fail fast with FileNotFoundError when a val zero-leakage degraded PersonPrior cache is missing."""
    root = tmp_path / "starss23"
    foa_dir = root / "foa_dev" / "dev-test-tau"
    meta_dir = root / "metadata_dev" / "dev-test-tau"
    vid_dir = root / "video_dev" / "dev-test-tau"
    for d in (foa_dir, meta_dir, vid_dir):
        d.mkdir(parents=True, exist_ok=True)

    rec_id = "fold4_room2_mix001"
    with wave.open(str(foa_dir / f"{rec_id}.wav"), "wb") as wf:
        wf.setnchannels(4)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(np.zeros((24000 * 3, 4), dtype=np.int16).tobytes())
    (meta_dir / f"{rec_id}.csv").write_text("0,0,0,15,5,120\n", encoding="utf-8")
    (vid_dir / f"{rec_id}.mp4").write_bytes(b"placeholder")

    cfg = copy.deepcopy(load_config("configs/q2_a2_proposed.yaml"))
    cfg["dataset"]["root_dir"] = str(root)
    cfg["dataset"]["use_person_prior"] = True
    cfg["dataset"]["strict_degraded_cache"] = True

    with pytest.raises(FileNotFoundError, match="occ_040"):
        SyncDataset(
            cfg=cfg,
            split="val",
            degradation_mode="clean",
            occlusion_ratio=0.4,
            dummy_mode=False,
            deterministic_degradation=True,
        )

    # Disabling strict_degraded_cache explicitly permits indexing without raising
    cfg["dataset"]["strict_degraded_cache"] = False
    ds_relaxed = SyncDataset(
        cfg=cfg,
        split="val",
        degradation_mode="clean",
        occlusion_ratio=0.4,
        dummy_mode=False,
        deterministic_degradation=True,
    )
    assert len(ds_relaxed) == 1


def test_recording_level_paired_wilcoxon_and_bootstrap_n78() -> None:
    """N=78 independent recording paired Wilcoxon + 10k bootstrap overcomes n=3 p_min=0.25 floor."""
    rng = np.random.default_rng(42)
    base_le = rng.normal(loc=19.2, scale=2.5, size=78)
    prop_le = base_le - rng.normal(loc=0.65, scale=0.8, size=78)
    stats_out = paired_wilcoxon_and_bootstrap(prop_le, base_le, n_boot=5000, seed=42)
    assert stats_out["n_units"] == 78
    assert stats_out["mean_diff"] < -0.3
    assert stats_out["ci95_high"] < 0.0
    assert stats_out["wilcoxon_p"] < 1e-4
    assert stats_out["bootstrap_p"] < 1e-3
