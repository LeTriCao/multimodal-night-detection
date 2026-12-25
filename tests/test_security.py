"""Comprehensive unit tests for Phase B1 Security Suite (7 Attacks, Dual-Cue Detector & Self-Healing)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from src.data.degradation import normalize_imagenet, unnormalize_imagenet
from src.data.person_prior import compute_frame_diff_motion
from src.data.sync_loader import SyncDataset, load_config
from src.fusion import build_model
from src.security.attack_detector import (
    DEFAULT_FAILOVER_SLOPE,
    NUM_EXPLICIT_CUES,
    DualCueTamperingDetector,
    SelfHealingMultimodalSystem,
    TemporalFrameDiffAttackBaseline,
    VisionQualityAttackBaseline,
    build_attack_detector,
    extract_tampering_cues,
)
from src.security.attacks import (
    ALL_ATTACK_TYPES,
    ATTACK_CATEGORY_MAP,
    ATTACK_NAME_TO_ID,
    CYBER_ATTACKS,
    PHYSICAL_ATTACKS,
    ZERO_SHOT_TRAIN_ATTACKS,
    ZERO_SHOT_UNSEEN_ATTACKS,
    RGBAttackSimulator,
)
from src.security.eval_security import evaluate_self_healing_localization, run_security_seed


def _make_dummy_5ch_clip(seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    cfg = copy.deepcopy(load_config("configs/q2_a2_proposed.yaml"))
    cfg["dataset"]["use_av_acs"] = False
    cfg["dataset"]["use_person_prior"] = True
    ds = SyncDataset(cfg, split="val", degradation_mode="clean", dummy_mode=True)
    item = ds[seed]
    return item["video"], item["pixel_uv"]


@pytest.mark.parametrize("attack_type", ("clean",) + ALL_ATTACK_TYPES)
def test_all_7_attacks_shapes_labels_reproducibility_and_5ch_motion_consistency(attack_type: str) -> None:
    vid, p_uv = _make_dummy_5ch_clip(seed=3)
    donor_vid, _ = _make_dummy_5ch_clip(seed=11)
    sim = RGBAttackSimulator({"seed": 42, "t_start_min": 4, "t_start_max": 12})

    out1 = sim.apply_single(vid, attack_type=attack_type, pixel_uv=p_uv, donor_video=donor_vid, sample_idx=5)
    out2 = sim.apply_single(vid, attack_type=attack_type, pixel_uv=p_uv, donor_video=donor_vid, sample_idx=5)

    assert out1["video"].shape == vid.shape
    assert torch.isfinite(out1["video"]).all()
    assert torch.allclose(out1["video"], out2["video"], atol=1e-6)
    assert out1["is_attack"].shape == (20,)
    assert out1["attack_type_id"].shape == (20,)
    assert out1["attack_category"].shape == (20,)

    if attack_type == "clean":
        assert out1["t_start"] == -1
        assert float(out1["is_attack"].sum().item()) == 0.0
    else:
        t0 = out1["t_start"]
        assert 4 <= t0 <= 12
        assert torch.all(out1["is_attack"][:t0] == 0.0)
        assert torch.all(out1["is_attack"][t0:] == 1.0)
        assert torch.all(out1["attack_type_id"][t0:] == ATTACK_NAME_TO_ID[attack_type])
        assert torch.all(out1["attack_category"][t0:] == ATTACK_CATEGORY_MAP[attack_type])

        # Verify Channel 4 (MotionMap) matches post-attack RGB frame-diff exactly (zero leakage)
        rgb_01 = unnormalize_imagenet(out1["video"][:, :3])
        expected_motion = compute_frame_diff_motion(rgb_01)
        assert torch.allclose(out1["video"][:, 4:5], expected_motion, atol=1e-5)


def test_cyber_attack_physical_properties_freeze_replay_and_spatial_redirection() -> None:
    vid, p_uv = _make_dummy_5ch_clip(seed=4)
    donor_vid, _ = _make_dummy_5ch_clip(seed=14)
    sim = RGBAttackSimulator({"seed": 42})

    # 1. Freeze frame: zero motion and identical RGB+Prior from t_start onward
    frz = sim.apply_single(vid, "freeze_frame", t_start=8, sample_idx=1)
    assert torch.allclose(frz["video"][8:, :4], frz["video"][7:8, :4].expand(12, -1, -1, -1), atol=1e-6)
    assert float(frz["video"][8:, 4:5].abs().max().item()) < 1e-6

    # 2. Replay timeshift: frames t>=t_start match donor RGB+Prior exactly
    rep = sim.apply_single(vid, "replay_timeshift", donor_video=donor_vid, t_start=6, sample_idx=2)
    assert torch.allclose(rep["video"][6:, :4], donor_vid[6:, :4], atol=1e-5)
    assert torch.allclose(rep["video"][:6, :4], vid[:6, :4], atol=1e-5)

    # 3. Spatial redirection: rolled horizontally by 60..180 deg, preserving brightness/prior mass
    red = sim.apply_single(vid, "spatial_redirection", t_start=5, sample_idx=3)
    deg = abs(red["params"]["redirect_deg"])
    assert 60.0 <= deg <= 180.0
    assert torch.allclose(red["video"][5:, :3].mean(), vid[5:, :3].mean(), atol=1e-4)
    assert torch.allclose(red["video"][5:, 3:4].sum(), vid[5:, 3:4].sum(), atol=1e-3)


def test_zero_shot_attack_splits_are_disjoint_and_cover_all_7_attacks() -> None:
    assert len(PHYSICAL_ATTACKS) == 4
    assert len(CYBER_ATTACKS) == 3
    assert len(ALL_ATTACK_TYPES) == 7
    assert set(ZERO_SHOT_TRAIN_ATTACKS).isdisjoint(set(ZERO_SHOT_UNSEEN_ATTACKS))
    assert set(ZERO_SHOT_TRAIN_ATTACKS) | set(ZERO_SHOT_UNSEEN_ATTACKS) == set(ALL_ATTACK_TYPES)


def test_detector_parameter_budget_under_300k_and_strict_causality() -> None:
    torch.manual_seed(0)
    for det_name in ("dual_cue", "vision_quality", "temporal_framediff"):
        det = build_attack_detector(det_name)
        det.eval()
        n_params = det.count_parameters()
        assert n_params < 300_000, f"{det_name} has {n_params} params >= 300k budget!"

        # Calibrate on clean cues
        clean_cues = torch.randn(8, 20, NUM_EXPLICIT_CUES) * 0.2
        det.fit_clean_reference(clean_cues)

        cues_a = torch.randn(2, 20, NUM_EXPLICIT_CUES) * 0.2
        fv_a = torch.randn(2, 20, 256)
        fa_a = torch.randn(2, 20, 256)

        # Perturb strictly future frames t >= 10 and verify predictions at t < 10 are BIT-IDENTICAL
        cues_b = cues_a.clone()
        fv_b = fv_a.clone()
        fa_b = fa_a.clone()
        cues_b[:, 10:, :] += 5.0
        fv_b[:, 10:, :] -= 3.0
        fa_b[:, 10:, :] += 2.5

        out_a = det(cues=cues_a, feat_v=fv_a, feat_a=fa_a)
        out_b = det(cues=cues_b, feat_v=fv_b, feat_a=fa_b)

        assert torch.allclose(out_a["attack_prob"][:, :10], out_b["attack_prob"][:, :10], atol=1e-6), (
            f"{det_name} leaked future information into past frames!"
        )
        assert out_a["attack_prob"].shape == (2, 20, 1)
        assert out_a["category_logits"].shape == (2, 20, 3)


def test_cross_modal_prior_at_audio_doa_drops_under_spatial_redirection() -> None:
    # Construct synthetic clip with a person at az=0 deg (u=0.5, v=0.5) and matching Audio pred (1, 0, 0)
    vid, _ = _make_dummy_5ch_clip(seed=1)
    bsz, t_steps = 1, 20
    # Place crisp PersonPrior peak at u=0.5, v=0.5 (x=1, y=0, z=0)
    h, w = 224, 224
    ys = torch.linspace(0.0, 1.0, h).view(1, 1, h, 1)
    xs = torch.linspace(0.0, 1.0, w).view(1, 1, 1, w)
    prior_clean = torch.exp(-0.5 * (((xs - 0.5) / 0.04) ** 2 + ((ys - 0.5) / 0.05) ** 2)).expand(t_steps, 1, h, w)
    vid_clean = vid.clone()
    vid_clean[:, 3:4] = prior_clean

    # Redirect by 180 deg (roll W//2 -> person moves to u=0.0, opposite hemisphere x=-1)
    vid_redir = vid_clean.clone()
    vid_redir[:, :4] = torch.roll(vid_clean[:, :4], shifts=w // 2, dims=-1)

    v_out = {
        "features": torch.zeros(bsz, t_steps, 256),
        "pred": torch.tensor([1.0, 0.0, 0.0]).view(1, 1, 3).expand(bsz, t_steps, 3).clone(),
        "quality": torch.full((bsz, t_steps, 1), 0.98),
    }
    a_out = {
        "features": torch.zeros(bsz, t_steps, 256),
        "pred": torch.tensor([1.0, 0.0, 0.0]).view(1, 1, 3).expand(bsz, t_steps, 3).clone(),
        "quality": torch.full((bsz, t_steps, 1), 0.98),
    }

    cues_clean = extract_tampering_cues(vid_clean.unsqueeze(0), v_out, a_out)
    cues_redir = extract_tampering_cues(vid_redir.unsqueeze(0), v_out, a_out)

    # Index 18 = prior_at_audio_doa, Index 20 = prior_audio_cos_align
    assert float(cues_clean[0, :, 18].mean().item()) > 0.85
    assert float(cues_redir[0, :, 18].mean().item()) < 0.05
    assert float(cues_clean[0, :, 20].mean().item()) > 0.85
    assert float(cues_redir[0, :, 20].mean().item()) < -0.50


def test_self_healing_multimodal_system_suppresses_w_v_and_routes_to_audio() -> None:
    cfg = copy.deepcopy(load_config("configs/q2_a2_proposed.yaml"))
    cfg["model"]["video"]["pretrained"] = False
    base_model = build_model(cfg)
    base_model.eval()

    det = DualCueTamperingDetector(use_ood_residual=False)
    det.eval()
    # Force high attack probability (~1.0) via binary head bias
    with torch.no_grad():
        det.binary_head[-1].weight.zero_()
        det.binary_head[-1].bias.fill_(10.0)

    sh = SelfHealingMultimodalSystem(base_model, det, enable_failover=True)
    vid = torch.randn(2, 20, 5, 224, 224)
    aud = torch.randn(2, 7, 100, 64)

    with torch.no_grad():
        out = sh(video=vid, audio=aud)

    assert out["pred"].shape == (2, 20, 3)
    assert out["weights"].shape == (2, 20, 2)
    assert float(out["attack_prob"].mean().item()) > 0.999
    assert float(out["weights"][..., 0].max().item()) < 1e-3
    assert torch.allclose(out["pred"], out["audio_out"]["pred"], atol=1e-3)


def test_phase_b1_end_to_end_dummy_pipeline_smoke() -> None:
    cfg = copy.deepcopy(load_config("configs/q2_b_security.yaml"))
    cfg["dataset"]["dummy_num_train"] = 7
    cfg["dataset"]["dummy_num_val"] = 2
    cfg["security"]["training"]["epochs"] = 2
    cfg["security"]["training"]["batch_size"] = 4
    cfg["security"]["training"]["extract_batch_size"] = 4
    cfg["security"]["evaluation"]["batch_size"] = 2
    cfg["security"]["evaluation"]["baseline_configs"] = {
        "A2_S1": "configs/q2_baselines/cross_attn.yaml"
    }

    res = run_security_seed(
        cfg=cfg,
        seed=42,
        device=torch.device("cpu"),
        dummy_mode=True,
        no_pretrained=True,
        show_progress=False,
        save_checkpoints=False,
    )
    assert res["detector_params"]["dual_cue"] == 140_050
    for det_name in ("vision_quality", "temporal_framediff", "dual_cue"):
        assert det_name in res["seen_benchmark"]
        assert "overall_auroc_sup_only" in res["seen_benchmark"][det_name]
        assert "fpr_at_95_tpr_sup_only" in res["seen_benchmark"][det_name]
        assert det_name in res["zero_shot_4to3"]["results"]
        assert "replay_timeshift" in res["zero_shot_leave_one_cyber_out"]
        assert "spatial_redirection" in res["zero_shot_leave_one_cyber_out"]
    sh = res["self_healing_localization"]
    assert "A2_Full_dual_cue_failover" in sh
    assert "replay_timeshift" in sh["A2_Full_dual_cue_failover"]
    assert "cyber_mean" in sh["A2_Full_dual_cue_failover"]


def test_self_healing_wrapper_and_eval_security_slope_exact_parity() -> None:
    """Verify SelfHealingMultimodalSystem and evaluate_self_healing_localization use identical DEFAULT_FAILOVER_SLOPE."""
    torch.manual_seed(13)
    cfg = copy.deepcopy(load_config("configs/q2_a2_proposed.yaml"))
    cfg["model"]["video"]["pretrained"] = False
    cfg["dataset"]["dummy_num_val"] = 2
    cfg["dataset"]["use_av_acs"] = False
    base_model = build_model(cfg).eval()

    detectors = {
        "vision_quality": build_attack_detector("vision_quality").eval(),
        "temporal_framediff": build_attack_detector("temporal_framediff").eval(),
        "dual_cue": build_attack_detector("dual_cue").eval(),
    }
    assert detectors["dual_cue"].count_parameters() == 140_050

    ds_val = SyncDataset(cfg, split="val", degradation_mode="clean", dummy_mode=True)
    sim = RGBAttackSimulator({"seed": 42})

    sh_eval = evaluate_self_healing_localization(
        a2_full_model=base_model,
        detectors=detectors,
        sota_models={},
        val_dataset=ds_val,
        simulator=sim,
        device=torch.device("cpu"),
        batch_size=2,
        use_amp=False,
        failover_soft_threshold=0.55,
        failover_slope=DEFAULT_FAILOVER_SLOPE,
    )

    sh_wrap = SelfHealingMultimodalSystem(
        base_model=base_model,
        detector=detectors["dual_cue"],
        enable_failover=True,
        failover_soft_threshold=0.55,
        failover_slope=DEFAULT_FAILOVER_SLOPE,
    ).eval()
    vid_b = torch.stack([ds_val[0]["video"], ds_val[1]["video"]], dim=0)
    aud_b = torch.stack([ds_val[0]["audio"], ds_val[1]["audio"]], dim=0)
    with torch.no_grad():
        w_out = sh_wrap(video=vid_b, audio=aud_b)
    mean_wv_wrap = float(w_out["weights"][..., 0].mean().item())
    assert abs(mean_wv_wrap - sh_eval["A2_Full_dual_cue_failover"]["clean"]["mean_w_video"]) < 1e-6
