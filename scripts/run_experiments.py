"""Automated Benchmark Suite Runner (E01-E05 & Ablation A01-A04).

Launches training + 4-scenario deterministic evaluation (+ optional occlusion sweep)
for any subset of the 9 standardized benchmark configurations, tracks GPU peak VRAM
and wall time, saves results to `results/<exp_id>_eval.json`, and prints Markdown
summary rows.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from src.data.sync_loader import load_config
from src.evaluate import evaluate_all_scenarios
from src.fusion import build_model
from src.train import run_training
from src.utils.power import prevent_system_sleep

# Canonical benchmark registry (E01-E05 & Ablations A01-A04)
EXPERIMENT_REGISTRY: Dict[str, Dict[str, Any]] = {
    "E01": {
        "config": "configs/video_only.yaml",
        "exp_name": "Video-Only (`ResNet18 + BiGRU`)",
        "overrides": {},
        "occlusion_sweep": True,
    },
    "E02": {
        "config": "configs/audio_only.yaml",
        "exp_name": "Audio-Only (`FOA CRNN + BiGRU`)",
        "overrides": {},
        "occlusion_sweep": True,
    },
    "E03": {
        "config": "configs/fusion.yaml",
        "exp_name": "Late Fusion (Fixed Weights)",
        "overrides": {
            "model.type": "late_fusion",
            "loss.modality_dropout.enabled": False,
            "loss.quality_loss_weight": 0.0,
        },
        "occlusion_sweep": True,
    },
    "E04": {
        "config": "configs/fusion.yaml",
        "exp_name": "Quality-Aware Gated Fusion",
        "overrides": {
            "model.type": "gated_fusion",
            "loss.modality_dropout.enabled": False,
            "loss.quality_loss_weight": 0.2,
        },
        "occlusion_sweep": False,
    },
    "E05": {
        "config": "configs/fusion.yaml",
        "exp_name": "**Gated Fusion + Modality Dropout (Proposed)**",
        "overrides": {
            "model.type": "gated_fusion",
            "loss.modality_dropout.enabled": True,
            "loss.quality_loss_weight": 0.2,
        },
        "occlusion_sweep": True,
    },
    "A01": {
        "config": "configs/fusion.yaml",
        "exp_name": "Concat Feature Fusion",
        "overrides": {
            "model.type": "concat_fusion",
            "loss.modality_dropout.enabled": False,
            "loss.quality_loss_weight": 0.0,
        },
        "occlusion_sweep": False,
    },
    "A02": {
        "config": "configs/fusion.yaml",
        "exp_name": "Gated Only (No Quality Loss)",
        "overrides": {
            "model.type": "gated_fusion",
            "loss.modality_dropout.enabled": False,
            "loss.quality_loss_weight": 0.0,
        },
        "occlusion_sweep": False,
    },
    "A03": {
        "config": "configs/fusion.yaml",
        "exp_name": "Gated + Quality Aux Loss",
        "overrides": {
            "model.type": "gated_fusion",
            "loss.modality_dropout.enabled": False,
            "loss.quality_loss_weight": 0.2,
        },
        "occlusion_sweep": False,
    },
    "A04": {
        "config": "configs/fusion.yaml",
        "exp_name": "Gated + Quality + Modality Dropout (Full)",
        "overrides": {
            "model.type": "gated_fusion",
            "loss.modality_dropout.enabled": True,
            "loss.quality_loss_weight": 0.2,
        },
        "occlusion_sweep": False,
    },
}


def _set_nested(d: Dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def build_experiment_config(
    exp_id: str,
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    no_pretrained: bool = False,
    no_amp: bool = False,
    results_dir: str = "results",
    checkpoints_root: str = "checkpoints",
) -> Dict[str, Any]:
    if exp_id not in EXPERIMENT_REGISTRY:
        raise ValueError(f"Unknown exp_id '{exp_id}'. Valid: {list(EXPERIMENT_REGISTRY)}")

    spec = EXPERIMENT_REGISTRY[exp_id]
    cfg = copy.deepcopy(load_config(spec["config"]))
    cfg["exp_id"] = exp_id
    cfg["exp_name"] = spec["exp_name"]
    cfg.setdefault("training", {})["checkpoint_dir"] = str(Path(checkpoints_root) / exp_id)
    cfg["training"]["results_dir"] = results_dir

    for k, v in spec["overrides"].items():
        _set_nested(cfg, k, v)

    if epochs_override is not None:
        cfg["training"]["epochs"] = int(epochs_override)
    if batch_size_override is not None:
        cfg["training"]["batch_size"] = int(batch_size_override)
        cfg.setdefault("evaluation", {})["batch_size"] = int(batch_size_override)
    if no_pretrained and "video" in cfg.get("model", {}):
        cfg["model"]["video"]["pretrained"] = False
    if no_amp:
        cfg["training"]["amp"] = False

    return cfg


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multimodal benchmark suite (E01-E05, A01-A04).")
    parser.add_argument(
        "--exps",
        nargs="+",
        default=["E01", "E02", "E03", "E04", "E05", "A01", "A02", "A03", "A04"],
        choices=list(EXPERIMENT_REGISTRY.keys()),
        help="Experiment IDs to run in sequence.",
    )
    parser.add_argument("--dummy", action="store_true", help="Run on synthetic dummy data.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs for all runs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size for all runs.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained ResNet18.")
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP float16.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip exp if results/<exp_id>_eval.json exists.")
    parser.add_argument("--no-resume", action="store_true", help="Start training from epoch 1 instead of resuming last.pt.")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate existing checkpoints/<exp_id>/best.pt.")
    parser.add_argument("--results-dir", type=str, default="results", help="Directory for evaluation JSONs.")
    parser.add_argument("--checkpoints-root", type=str, default="checkpoints", help="Root checkpoint directory.")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    args = parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Benchmark Runner | device={device} | dummy={args.dummy} | exps={args.exps} ===")
    all_evals: List[Dict[str, Any]] = []

    with prevent_system_sleep(enabled=not args.dummy):
        for exp_id in args.exps:
            out_json = results_dir / f"{exp_id}_eval.json"
            if args.skip_existing and out_json.exists():
                print(f"\n[SKIP] {exp_id} already evaluated at {out_json}")
                with out_json.open("r", encoding="utf-8") as f:
                    all_evals.append(json.load(f))
                continue

            spec = EXPERIMENT_REGISTRY[exp_id]
            cfg = build_experiment_config(
                exp_id=exp_id,
                epochs_override=args.epochs,
                batch_size_override=args.batch_size,
                no_pretrained=args.no_pretrained,
                no_amp=args.no_amp,
                results_dir=args.results_dir,
                checkpoints_root=args.checkpoints_root,
            )

            print(f"\n==================== [{exp_id}] {cfg['exp_name']} ====================")
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()

            best_ckpt_path = Path(cfg["training"]["checkpoint_dir"]) / "best.pt"
            if not args.eval_only:
                summary = run_training(
                    cfg=cfg,
                    dummy_mode=args.dummy,
                    device=device,
                    eval_after_train=False,
                    config_label=spec["config"],
                    show_progress=True,
                    resume=not args.no_resume,
                )
                best_ckpt_path = Path(summary["best_checkpoint"])

            if not best_ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found for {exp_id}: {best_ckpt_path}")

            ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            model = build_model(ckpt["config"]).to(device)
            model.load_state_dict(ckpt["model_state_dict"])

            eval_res = evaluate_all_scenarios(
                model=model,
                cfg=ckpt["config"],
                device=device,
                dummy_mode=args.dummy,
                run_occlusion_sweep=bool(spec["occlusion_sweep"]),
                config_label=spec["config"],
                show_progress=True,
            )
            eval_res["elapsed_sec"] = round(time.perf_counter() - t0, 2)
            if device.type == "cuda":
                eval_res["peak_vram_mib"] = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)

            with out_json.open("w", encoding="utf-8") as f:
                json.dump(eval_res, f, indent=2)

            print(eval_res["markdown_row"])
            all_evals.append(eval_res)

            del model, ckpt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()

    print("\n=== Completed Runs ===")
    for res in all_evals:
        print(res["markdown_row"])
    return all_evals


if __name__ == "__main__":
    main()
