"""Unit & integration tests for Luồng 3: Metrics, Losses, Modality Dropout, Training & Evaluation."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch

from src.data.sync_loader import az_el_to_accdoa, load_config
from src.evaluate import evaluate_all_scenarios
from src.fusion import build_model
from src.losses import ModalityDropout, MultimodalACCDOALoss
from src.metrics import ACCDOAMetrics, compute_seld_metrics
from src.train import run_training

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_metrics_exact_calculations_and_thresholds() -> None:
    # Construct 4 frames with known exact ground-truth & prediction behaviors:
    # Frame 0: GT=(1,0,0), Pred=(1,0,0) -> ang=0° <= 20° -> TP
    # Frame 1: GT=(1,0,0), Pred at az=15° -> ang=15° <= 20° -> TP
    # Frame 2: GT=(1,0,0), Pred at az=30° -> ang=30° > 20°  -> FP and FN (still contributes 30° to LE)
    # Frame 3: GT=(0,0,0), Pred=(0.8,0,0) -> FP (not in LE because GT inactive)
    # Frame 4: GT=(1,0,0), Pred=(0.2,0,0) -> FN (norm < 0.5, not in LE)
    # Frame 5: GT=(0,0,0), Pred=(0.1,0,0) -> TN
    p1 = az_el_to_accdoa(15.0, 0.0)
    p2 = az_el_to_accdoa(30.0, 0.0)

    targets = torch.tensor(
        [[
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]],
        dtype=torch.float32,
    )
    preds = torch.tensor(
        [[
            [1.0, 0.0, 0.0],
            list(p1),
            list(p2),
            [0.8, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.1, 0.0, 0.0],
        ]],
        dtype=torch.float32,
    )

    m = compute_seld_metrics(preds, targets, det_threshold=0.5, ang_threshold_deg=20.0)
    assert m["tp"] == 2
    assert m["fp"] == 2
    assert m["fn"] == 2
    assert m["precision"] == pytest.approx(0.5, abs=1e-5)
    assert m["recall"] == pytest.approx(0.5, abs=1e-5)
    assert m["f1"] == pytest.approx(0.5, abs=1e-5)
    # LE averaged over frames 0, 1, 2 (both active): (0 + 15 + 30) / 3 = 15.0°
    assert m["le_deg"] == pytest.approx(15.0, abs=1e-3)

    # Perfect predictions across streaming updates
    meter = ACCDOAMetrics()
    meter.update(targets, targets)
    perf = meter.compute()
    assert perf["f1"] == pytest.approx(1.0, abs=1e-6)
    assert perf["le_deg"] == pytest.approx(0.0, abs=1e-3)


def test_modality_dropout_and_multimodal_loss_formula() -> None:
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "fusion.yaml"))
    md = ModalityDropout(cfg)
    criterion = MultimodalACCDOALoss.from_config(cfg)

    bsz, t_steps = 40, 20
    video = torch.randn(bsz, t_steps, 3, 32, 32)
    audio = torch.randn(bsz, 7, 100, 64)
    pixel_uv = torch.full((bsz, t_steps, 2), 0.5)

    gen = torch.Generator().manual_seed(42)
    v_out, a_out, q_v_tgt, q_a_tgt = md(video, audio, pixel_uv, training=True, generator=gen)
    assert v_out.shape == video.shape
    assert a_out.shape == audio.shape
    assert q_v_tgt.shape == (bsz, t_steps, 1)
    assert q_a_tgt.shape == (bsz, t_steps, 1)

    # Confirm some samples had video dropped (low q_v) and some had audio dropped (low q_a), never both
    v_dropped = q_v_tgt[:, 0, 0] < 0.5
    a_dropped = q_a_tgt[:, 0, 0] < 0.5
    assert v_dropped.any(), "Expected video modality dropout to trigger on some samples."
    assert a_dropped.any(), "Expected audio modality dropout to trigger on some samples."
    assert not (v_dropped & a_dropped).any(), "Both modalities should never be dropped simultaneously."

    # Eval mode must be identity with quality targets == 1.0
    v_eval, a_eval, qv_e, qa_e = md(video[:2], audio[:2], pixel_uv[:2], training=False)
    assert torch.allclose(v_eval, video[:2])
    assert torch.allclose(a_eval, audio[:2])
    assert torch.allclose(qv_e, torch.ones_like(qv_e))
    assert torch.allclose(qa_e, torch.ones_like(qa_e))

    # Verify exact loss formula: L_total = L_fused + 0.3*(L_v + L_a) + 0.2*L_quality
    target = torch.zeros(2, t_steps, 3)
    outputs = {
        "pred": torch.ones(2, t_steps, 3, requires_grad=True),
        "video_out": {
            "pred": torch.full((2, t_steps, 3), 0.5, requires_grad=True),
            "quality": torch.full((2, t_steps, 1), 0.2, requires_grad=True),
        },
        "audio_out": {
            "pred": torch.full((2, t_steps, 3), 0.5, requires_grad=True),
            "quality": torch.full((2, t_steps, 1), 0.8, requires_grad=True),
        },
    }
    qv_t = torch.zeros(2, t_steps, 1)
    qa_t = torch.ones(2, t_steps, 1)

    total_loss, breakdown = criterion(outputs, target, q_video_target=qv_t, q_audio_target=qa_t)
    expected_fused = 1.0
    expected_v = 0.25
    expected_a = 0.25
    expected_q = 0.5 * ((0.2 - 0.0) ** 2 + (0.8 - 1.0) ** 2)  # 0.04
    expected_total = expected_fused + 0.3 * (expected_v + expected_a) + 0.2 * expected_q
    assert math.isclose(total_loss.item(), expected_total, rel_tol=1e-5)
    assert math.isclose(breakdown["loss_total"], expected_total, rel_tol=1e-5)

    total_loss.backward()
    assert outputs["pred"].grad is not None
    assert outputs["video_out"]["quality"].grad is not None
    assert outputs["audio_out"]["quality"].grad is not None


def test_full_dummy_training_and_4_scenario_evaluation(tmp_path: Path) -> None:
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "fusion.yaml"))
    cfg["exp_id"] = "E05_smoke"
    cfg["model"]["video"]["pretrained"] = False
    cfg["dataset"]["dummy_num_train"] = 4
    cfg["dataset"]["dummy_num_val"] = 4
    cfg["training"]["epochs"] = 1
    cfg["training"]["batch_size"] = 2
    cfg["training"]["num_workers"] = 0
    cfg["training"]["amp"] = False
    cfg["training"]["checkpoint_dir"] = str(tmp_path / "ckpt")
    cfg["evaluation"]["batch_size"] = 2
    cfg["evaluation"]["num_workers"] = 0
    cfg["evaluation"]["fps_warmup_batches"] = 1
    cfg["evaluation"]["fps_measure_batches"] = 2
    cfg["evaluation"]["occlusion_sweep_ratios"] = [0.0, 0.5, 1.0]

    device = torch.device("cpu")
    train_summary = run_training(
        cfg=cfg,
        dummy_mode=True,
        device=device,
        eval_after_train=False,
        show_progress=False,
    )

    best_ckpt_path = Path(train_summary["best_checkpoint"])
    assert best_ckpt_path.exists()
    assert Path(train_summary["last_checkpoint"]).exists()
    assert Path(train_summary["history_path"]).exists()
    assert len(train_summary["history"]) == 1

    # Reload checkpoint and evaluate across all 4 scenarios + occlusion sweep
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    eval_results = evaluate_all_scenarios(
        model=model,
        cfg=ckpt["config"],
        device=device,
        dummy_mode=True,
        run_occlusion_sweep=True,
        config_label="configs/fusion.yaml",
        show_progress=False,
    )

    assert set(eval_results["scenarios"].keys()) == {"clean", "low_light", "blur_occlusion", "extreme"}
    assert set(eval_results["occlusion_sweep"].keys()) == {"0.0", "0.5", "1.0"}
    assert eval_results["fps"] > 0.0
    assert "| `E05_smoke` |" in eval_results["markdown_row"]
