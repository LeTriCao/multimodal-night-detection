"""Unified Training Pipeline for Multimodal Nighttime Person Detection (T3.3).

Connects SyncDataset + DegradationTransform + MultimodalSystem + ModalityDropout +
MultimodalACCDOALoss + ACCDOAMetrics + 4-Scenario Evaluator.

Features:
    - Reproducible `seed = 42` across Python, NumPy, and PyTorch
    - Mixed precision training (`AMP float16`) optimized for 6GB-8GB GPUs
    - Best checkpoint selection by Validation F1@20° (tie-broken by lower LE°)
    - CLI flag overrides so one config covers E01-E05 and Ablation A01-A04 cleanly
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.sync_loader import build_dataloaders, load_config
from src.evaluate import evaluate_all_scenarios, evaluate_loader
from src.fusion import VALID_MODEL_TYPES, MultimodalSystem, build_model
from src.losses import ModalityDropout, MultimodalACCDOALoss
from src.utils.power import prevent_system_sleep


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _load_branch_warm_start(
    model: MultimodalSystem,
    warm_cfg: Dict[str, Any],
    device: torch.device,
) -> None:
    """Optionally warm-start audio_encoder and/or video_encoder from pretrained checkpoints."""
    if not warm_cfg:
        return

    for branch_name, ckpt_key in (("audio_encoder", "audio_checkpoint"), ("video_encoder", "video_checkpoint")):
        ckpt_path_str = warm_cfg.get(ckpt_key)
        branch_mod = getattr(model, branch_name, None)
        if not ckpt_path_str or branch_mod is None:
            continue
        ckpt_path = Path(ckpt_path_str)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Warm-start checkpoint for {branch_name} not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ckpt.get("model_state_dict", ckpt)
        prefix = f"{branch_name}."
        sub_sd = {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
        if not sub_sd:
            raise ValueError(f"No '{prefix}*' weights found in warm-start checkpoint: {ckpt_path}")
        strict_load = bool(warm_cfg.get("strict", True))
        if strict_load:
            branch_mod.load_state_dict(sub_sd, strict=True)
            print(f"[WARM-START] Loaded {branch_name} ({len(sub_sd)} tensors) from {ckpt_path}")
        else:
            cur_sd = branch_mod.state_dict()
            compatible = {k: v for k, v in sub_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
            skipped = [k for k in sub_sd if k not in compatible]
            branch_mod.load_state_dict(compatible, strict=False)
            print(
                f"[WARM-START] Loaded {branch_name} ({len(compatible)}/{len(sub_sd)} matching tensors; "
                f"skipped {len(skipped)} mismatched) from {ckpt_path}"
            )


def _build_optimizer(model: MultimodalSystem, train_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    """Build AdamW optimizer with optional per-branch differential learning rates."""
    base_lr = float(train_cfg.get("learning_rate", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    has_diff_lr = any(k in train_cfg for k in ("lr_audio", "lr_video", "lr_fusion"))

    if not has_diff_lr:
        return torch.optim.AdamW(
            list(model.parameters()),
            lr=base_lr,
            weight_decay=weight_decay,
        )

    lr_audio = float(train_cfg.get("lr_audio", base_lr))
    lr_video = float(train_cfg.get("lr_video", base_lr))
    lr_fusion = float(train_cfg.get("lr_fusion", base_lr))

    param_groups = []
    assigned_ids = set()

    if model.audio_encoder is not None:
        a_params = list(model.audio_encoder.parameters())
        assigned_ids.update(id(p) for p in a_params)
        param_groups.append({"params": a_params, "lr": lr_audio, "name": "audio_encoder"})

    if model.video_encoder is not None:
        v_params = list(model.video_encoder.parameters())
        assigned_ids.update(id(p) for p in v_params)
        param_groups.append({"params": v_params, "lr": lr_video, "name": "video_encoder"})

    rest_params = [p for p in model.parameters() if id(p) not in assigned_ids]
    if rest_params:
        param_groups.append({"params": rest_params, "lr": lr_fusion, "name": "fusion_module"})

    return torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=weight_decay)


def _apply_branch_freeze(
    model: MultimodalSystem,
    freeze_audio: bool = False,
    freeze_video: bool = False,
    keep_quality_head_trainable: bool = True,
) -> None:
    """Toggle `requires_grad` and BatchNorm eval mode for staged warm-start freezing.

    Keeps `quality_head` trainable by default when a branch is frozen so unimodal
    warm-start checkpoints (trained without ModalityDropout) immediately calibrate
    their quality estimator on degraded inputs from Epoch 1.
    """
    if model.audio_encoder is not None:
        if hasattr(model.audio_encoder, "_backbone_frozen"):
            model.audio_encoder._backbone_frozen = bool(freeze_audio)
        for name, p in model.audio_encoder.named_parameters():
            if keep_quality_head_trainable and name.startswith("quality_head."):
                p.requires_grad = True
            else:
                p.requires_grad = not freeze_audio
        if freeze_audio:
            if hasattr(model.audio_encoder, "conv_blocks"):
                model.audio_encoder.conv_blocks.eval()
            if hasattr(model.audio_encoder, "gru"):
                model.audio_encoder.gru.eval()
            if hasattr(model.audio_encoder, "conformer"):
                model.audio_encoder.conformer.eval()
            if hasattr(model.audio_encoder, "pred_head"):
                model.audio_encoder.pred_head.eval()
            if keep_quality_head_trainable and hasattr(model.audio_encoder, "quality_head"):
                model.audio_encoder.quality_head.train()

    if model.video_encoder is not None:
        if hasattr(model.video_encoder, "_backbone_frozen"):
            model.video_encoder._backbone_frozen = bool(freeze_video)
        for name, p in model.video_encoder.named_parameters():
            if keep_quality_head_trainable and name.startswith("quality_head."):
                p.requires_grad = True
            else:
                p.requires_grad = not freeze_video
        if freeze_video:
            if hasattr(model.video_encoder, "backbone"):
                model.video_encoder.backbone.eval()
            if hasattr(model.video_encoder, "spatial_reducer"):
                model.video_encoder.spatial_reducer.eval()
            if getattr(model.video_encoder, "spatial_token_proj", None) is not None:
                model.video_encoder.spatial_token_proj.eval()
            if hasattr(model.video_encoder, "gru"):
                model.video_encoder.gru.eval()
            if hasattr(model.video_encoder, "pred_head"):
                model.video_encoder.pred_head.eval()
            if keep_quality_head_trainable and hasattr(model.video_encoder, "quality_head"):
                model.video_encoder.quality_head.train()


def train_one_epoch(
    model: MultimodalSystem,
    loader: DataLoader,
    criterion: MultimodalACCDOALoss,
    modality_dropout: ModalityDropout,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool = True,
    grad_clip_norm: float = 1.0,
    epoch: int = 1,
    show_progress: bool = False,
    freeze_audio: bool = False,
    freeze_video: bool = False,
) -> Dict[str, float]:
    """Run one training epoch and return mean loss breakdown."""
    model.train()
    _apply_branch_freeze(model, freeze_audio=freeze_audio, freeze_video=freeze_video)
    totals = {
        "loss_total": 0.0,
        "loss_fused": 0.0,
        "loss_video": 0.0,
        "loss_audio": 0.0,
        "loss_quality": 0.0,
    }
    n_batches = 0

    iterator = tqdm(loader, desc=f"Epoch {epoch:02d} [Train]", leave=False) if show_progress else loader
    for batch in iterator:
        video = batch["video"].to(device, non_blocking=True)
        audio = batch["audio"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        pixel_uv = batch["pixel_uv"].to(device, non_blocking=True)

        # Apply Modality Dropout only when model uses both modalities
        is_fusion = model.model_type not in ("video_only", "audio_only")
        video_in, audio_in, q_v_tgt, q_a_tgt = modality_dropout(
            video=video,
            audio=audio,
            pixel_uv=pixel_uv,
            training=is_fusion,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(video=video_in, audio=audio_in)
            loss, breakdown = criterion(
                outputs=outputs,
                target=target,
                q_video_target=q_v_tgt,
                q_audio_target=q_a_tgt,
            )

        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip_norm > 0.0:
                scaler.unscale_(optimizer)
                trainable = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
                if trainable:
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm > 0.0:
                trainable = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
                if trainable:
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=grad_clip_norm)
            optimizer.step()

        for k in totals:
            totals[k] += breakdown[k]
        n_batches += 1

    if n_batches > 0:
        for k in totals:
            totals[k] /= n_batches
    return totals


def run_training(
    cfg: Dict[str, Any],
    dummy_mode: bool = False,
    device: Optional[torch.device] = None,
    eval_after_train: bool = False,
    config_label: str = "configs/fusion.yaml",
    show_progress: bool = False,
    resume: bool = False,
) -> Dict[str, Any]:
    """Execute full training loop, save best/last checkpoints, and optionally evaluate.

    When `resume=True` and `checkpoints/<exp_id>/last.pt` exists, seamlessly resumes
    from `last_epoch + 1` restoring model, optimizer, scheduler, GradScaler, best_score,
    and history so interrupted runs never lose completed epochs.
    """
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        # Purely lossless CUDA autotuning; explicitly keep TF32 disabled for exact FP32 math
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    train_cfg = cfg.get("training", {})
    eval_cfg = cfg.get("evaluation", {})
    epochs = int(train_cfg.get("epochs", 30))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    warm_cfg = train_cfg.get("warm_start", {}) or {}
    freeze_audio_epochs = int(warm_cfg.get("freeze_audio_epochs", 0))
    freeze_video_epochs = int(warm_cfg.get("freeze_video_epochs", 0))

    ckpt_dir = Path(train_cfg.get("checkpoint_dir", f"checkpoints/{cfg.get('exp_id', 'exp')}"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"
    history_path = ckpt_dir / "history.json"

    train_loader, val_loader = build_dataloaders(cfg, dummy_mode=dummy_mode)
    model = build_model(cfg).to(device)
    if device.type == "cuda":
        if model.video_encoder is not None and hasattr(model.video_encoder, "enable_channels_last"):
            model.video_encoder.enable_channels_last()
        if model.audio_encoder is not None and hasattr(model.audio_encoder, "enable_channels_last"):
            model.audio_encoder.enable_channels_last()
    criterion = MultimodalACCDOALoss.from_config(cfg)
    modality_dropout = ModalityDropout(cfg)

    is_resuming = bool(resume and last_path.exists())
    if not is_resuming:
        _load_branch_warm_start(model, warm_cfg, device=device)

    optimizer = _build_optimizer(model, train_cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=1e-6
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    start_epoch = 1
    best_score: Tuple[float, float] = (-1.0, -180.0)  # (val_f1, -val_le_deg)
    history = []

    if is_resuming:
        ckpt_resume = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_resume["model_state_dict"])
        if "optimizer_state_dict" in ckpt_resume:
            optimizer.load_state_dict(ckpt_resume["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt_resume:
            scheduler.load_state_dict(ckpt_resume["scheduler_state_dict"])
            if scheduler.T_max != max(1, epochs):
                scheduler.T_max = max(1, epochs)
                for pg, new_lr in zip(optimizer.param_groups, scheduler._get_closed_form_lr()):
                    pg["lr"] = new_lr
        else:
            for _ in range(int(ckpt_resume.get("epoch", 0))):
                scheduler.step()
        if use_amp and "scaler_state_dict" in ckpt_resume:
            scaler.load_state_dict(ckpt_resume["scaler_state_dict"])
        start_epoch = int(ckpt_resume.get("epoch", 0)) + 1
        if "best_score" in ckpt_resume:
            best_score = (float(ckpt_resume["best_score"][0]), float(ckpt_resume["best_score"][1]))
        elif best_path.exists():
            best_ck = torch.load(best_path, map_location="cpu", weights_only=False)
            bm = best_ck.get("val_metrics", {})
            best_score = (float(bm.get("f1", -1.0)), -float(bm.get("le_deg", 180.0)))
        if "history" in ckpt_resume and isinstance(ckpt_resume["history"], list):
            history = list(ckpt_resume["history"])
        elif history_path.exists():
            with history_path.open("r", encoding="utf-8") as f:
                history = json.load(f)
        print(
            f"[RESUME] Loaded {last_path} at epoch {start_epoch - 1}/{epochs} "
            f"(best_val_F1={best_score[0] * 100.0:.2f}%, best_val_LE={-best_score[1]:.2f}°)"
        )

    for epoch in range(start_epoch, epochs + 1):
        # Deterministic per-epoch seed ensures resumed runs match uninterrupted runs
        set_seed(seed + epoch * 1009)
        freeze_audio = (freeze_audio_epochs > 0) and (epoch <= freeze_audio_epochs)
        freeze_video = (freeze_video_epochs > 0) and (epoch <= freeze_video_epochs)
        if freeze_audio_epochs > 0 and epoch == freeze_audio_epochs + 1:
            print(f"[STAGE 2] Unfreezing audio_encoder at epoch {epoch:02d}/{epochs:02d}")
        if freeze_video_epochs > 0 and epoch == freeze_video_epochs + 1:
            print(f"[STAGE 2] Unfreezing video_encoder at epoch {epoch:02d}/{epochs:02d}")
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            modality_dropout=modality_dropout,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            grad_clip_norm=grad_clip,
            epoch=epoch,
            show_progress=show_progress,
            freeze_audio=freeze_audio,
            freeze_video=freeze_video,
        )
        scheduler.step()

        _apply_branch_freeze(model, freeze_audio=False, freeze_video=False)
        val_metrics = evaluate_loader(
            model=model,
            loader=val_loader,
            device=device,
            det_threshold=float(eval_cfg.get("det_threshold", 0.5)),
            ang_threshold_deg=float(eval_cfg.get("ang_threshold_deg", 20.0)),
            amp=use_amp,
            desc=f"Epoch {epoch:02d} [Val]" if show_progress else None,
        )

        epoch_record = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            **train_stats,
            "val_f1": val_metrics["f1"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_le_deg": val_metrics["le_deg"],
        }
        history.append(epoch_record)

        score = (val_metrics["f1"], -val_metrics["le_deg"])
        is_best = score > best_score
        if is_best:
            best_score = score

        ckpt_payload = {
            "epoch": epoch,
            "config": cfg,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "val_metrics": val_metrics,
            "best_score": list(best_score),
            "history": history,
        }
        tmp_last = ckpt_dir / "last.pt.tmp"
        torch.save(ckpt_payload, tmp_last)
        tmp_last.replace(last_path)

        if is_best:
            tmp_best = ckpt_dir / "best.pt.tmp"
            torch.save(ckpt_payload, tmp_best)
            tmp_best.replace(best_path)

        with history_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] "
            f"loss={train_stats['loss_total']:.4f} "
            f"(fused={train_stats['loss_fused']:.4f}, q={train_stats['loss_quality']:.4f}) | "
            f"val_F1={val_metrics['f1'] * 100.0:.2f}% val_LE={val_metrics['le_deg']:.2f}°"
            + (" *BEST*" if is_best else "")
        )

    if not history_path.exists():
        with history_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    summary: Dict[str, Any] = {
        "exp_id": cfg.get("exp_id", "exp"),
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history_path": str(history_path),
        "best_val_f1": best_score[0],
        "best_val_le_deg": -best_score[1],
        "history": history,
    }

    if eval_after_train:
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        run_sweep = bool(eval_cfg.get("run_occlusion_sweep", False))
        eval_res = evaluate_all_scenarios(
            model=model,
            cfg=cfg,
            device=device,
            dummy_mode=dummy_mode,
            run_occlusion_sweep=run_sweep,
            config_label=config_label,
            show_progress=show_progress,
        )
        summary["evaluation"] = eval_res
        if not dummy_mode:
            results_dir = Path(train_cfg.get("results_dir", "results"))
            results_dir.mkdir(parents=True, exist_ok=True)
            out_json = results_dir / f"{cfg.get('exp_id', 'exp')}_eval.json"
            with out_json.open("w", encoding="utf-8") as f:
                json.dump(eval_res, f, indent=2)
            print(f"[EVAL] Saved metrics JSON to {out_json}")
        print("\n" + eval_res["markdown_row"])

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    return summary


def _str_to_bool(val: str) -> bool:
    low = val.strip().lower()
    if low in ("true", "1", "yes", "y"):
        return True
    if low in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{val}'.")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Multimodal Nighttime Person Detection model.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--exp-id", type=str, default=None, help="Override experiment ID (e.g. E03, A02).")
    parser.add_argument("--exp-name", type=str, default=None, help="Override human-readable experiment name.")
    parser.add_argument(
        "--model-type",
        type=str,
        default=None,
        choices=list(VALID_MODEL_TYPES),
        help="Override model architecture.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override training batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--modality-dropout", type=_str_to_bool, default=None, help="Enable/disable modality dropout.")
    parser.add_argument("--quality-weight", type=float, default=None, help="Override quality loss weight.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Override checkpoint directory.")
    parser.add_argument("--dummy", action="store_true", help="Train on synthetic dummy data.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ResNet18 pretrained weights.")
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP float16 mixed precision.")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto-detected if omitted).")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/<exp_id>/last.pt if present.")
    parser.add_argument("--eval-after-train", action="store_true", help="Run 4-scenario eval after training.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    cfg = copy.deepcopy(load_config(args.config))

    if args.exp_id is not None:
        cfg["exp_id"] = args.exp_id
        if args.checkpoint_dir is None:
            cfg.setdefault("training", {})["checkpoint_dir"] = f"checkpoints/{args.exp_id}"
    if args.exp_name is not None:
        cfg["exp_name"] = args.exp_name
    if args.model_type is not None:
        cfg.setdefault("model", {})["type"] = args.model_type
    if args.epochs is not None:
        cfg.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg.setdefault("training", {})["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg.setdefault("training", {})["learning_rate"] = args.lr
    if args.modality_dropout is not None:
        cfg.setdefault("loss", {}).setdefault("modality_dropout", {})["enabled"] = args.modality_dropout
    if args.quality_weight is not None:
        cfg.setdefault("loss", {})["quality_loss_weight"] = args.quality_weight
    if args.checkpoint_dir is not None:
        cfg.setdefault("training", {})["checkpoint_dir"] = args.checkpoint_dir
    if args.no_pretrained and "video" in cfg.get("model", {}):
        cfg["model"]["video"]["pretrained"] = False
    if args.no_amp:
        cfg.setdefault("training", {})["amp"] = False

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    with prevent_system_sleep(enabled=not args.dummy):
        return run_training(
            cfg=cfg,
            dummy_mode=args.dummy,
            device=torch.device(device_str),
            eval_after_train=args.eval_after_train,
            config_label=args.config,
            show_progress=True,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
