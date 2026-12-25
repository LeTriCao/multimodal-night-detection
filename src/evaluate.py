"""Automated 4-Scenario Evaluation & FPS Benchmark Script (T3.1).

Evaluates any checkpoint sequentially across:
    1. clean
    2. low_light
    3. blur_occlusion
    4. extreme
with deterministic `seed = 42` degradation, measures inference FPS, optionally runs
an occlusion-ratio sweep (0% -> 100%), saves JSON metrics to `results/`, and prints
a ready-to-paste Markdown table row matching PLAN.md Section 5 Table 1.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.degradation import VALID_SCENARIOS
from src.data.sync_loader import SyncDataset, load_config
from src.fusion import MultimodalSystem, build_model
from src.metrics import ACCDOAMetrics
from src.utils.power import prevent_system_sleep


@torch.no_grad()
def evaluate_loader(
    model: MultimodalSystem,
    loader: DataLoader,
    device: torch.device,
    det_threshold: float = 0.5,
    ang_threshold_deg: float = 20.0,
    amp: bool = True,
    desc: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate a model over a DataLoader and return SELD metrics dictionary."""
    model.eval()
    meter = ACCDOAMetrics(det_threshold=det_threshold, ang_threshold_deg=ang_threshold_deg)
    use_amp = amp and device.type == "cuda"

    iterator = tqdm(loader, desc=desc, leave=False) if desc else loader
    for batch in iterator:
        video = batch["video"].to(device, non_blocking=True)
        audio = batch["audio"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out = model(video=video, audio=audio)

        meter.update(preds=out["pred"], targets=target, weights=out.get("weights"))

    return meter.compute()


@torch.no_grad()
def measure_inference_fps(
    model: MultimodalSystem,
    loader: DataLoader,
    device: torch.device,
    warmup_batches: int = 3,
    measure_batches: int = 20,
    amp: bool = True,
) -> float:
    """Measure model inference throughput in 10 Hz video frames per second (FPS)."""
    model.eval()
    use_amp = amp and device.type == "cuda"

    try:
        sample_batch = next(iter(loader))
    except StopIteration:
        return 0.0

    video = sample_batch["video"].to(device)
    audio = sample_batch["audio"].to(device)
    target = sample_batch["target"]
    frames_per_batch = int(target.shape[0] * target.shape[1])  # B * 20

    # Warmup
    for _ in range(max(1, int(warmup_batches))):
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            _ = model(video=video, audio=audio)
    if device.type == "cuda":
        torch.cuda.synchronize()

    n_runs = max(1, int(measure_batches))
    t0 = time.perf_counter()
    for _ in range(n_runs):
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            _ = model(video=video, audio=audio)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-9)

    return float((n_runs * frames_per_batch) / elapsed)


def format_markdown_row(
    exp_id: str,
    exp_name: str,
    scenario_results: Dict[str, Dict[str, float]],
    fps: float,
    config_path: str,
) -> str:
    """Format a ready-to-paste PLAN.md Section 5 Table 1 Markdown row."""

    def _cell(key: str) -> str:
        res = scenario_results.get(key)
        if not res:
            return "-"
        return f"{res['f1'] * 100.0:.1f}% / {res['le_deg']:.1f}°"

    return (
        f"| `{exp_id}` | {exp_name} | {_cell('clean')} | {_cell('low_light')} | "
        f"{_cell('blur_occlusion')} | {_cell('extreme')} | {fps:.1f} | `{config_path}` |"
    )


def evaluate_all_scenarios(
    model: MultimodalSystem,
    cfg: Dict[str, Any],
    device: torch.device,
    dummy_mode: bool = False,
    scenarios: Optional[Sequence[str]] = None,
    run_occlusion_sweep: bool = False,
    config_label: str = "configs/fusion.yaml",
    show_progress: bool = False,
) -> Dict[str, Any]:
    """Run deterministic 4-scenario evaluation + FPS measurement (+ optional occlusion sweep)."""
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if model.video_encoder is not None and hasattr(model.video_encoder, "enable_channels_last"):
            model.video_encoder.enable_channels_last()
        if model.audio_encoder is not None and hasattr(model.audio_encoder, "enable_channels_last"):
            model.audio_encoder.enable_channels_last()

    eval_cfg = cfg.get("evaluation", {})
    scenario_list = list(scenarios or eval_cfg.get("scenarios", VALID_SCENARIOS))
    batch_size = int(eval_cfg.get("batch_size", cfg.get("training", {}).get("batch_size", 8)))
    num_workers = 0 if dummy_mode else int(eval_cfg.get("num_workers", 4))
    det_thresh = float(eval_cfg.get("det_threshold", 0.5))
    ang_thresh = float(eval_cfg.get("ang_threshold_deg", 20.0))
    use_amp = bool(cfg.get("training", {}).get("amp", True))

    model_type = str(cfg.get("model", {}).get("type", "gated_fusion"))
    load_video = model_type != "audio_only"
    load_audio = model_type != "video_only"

    scenario_results: Dict[str, Dict[str, float]] = {}
    fps_loader: Optional[DataLoader] = None

    for mode in scenario_list:
        ds = SyncDataset(
            cfg=cfg,
            split="val",
            degradation_mode=mode,
            dummy_mode=dummy_mode,
            deterministic_degradation=True,
            load_video=load_video,
            load_audio=load_audio,
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        )
        if fps_loader is None:
            fps_loader = loader

        scenario_results[mode] = evaluate_loader(
            model=model,
            loader=loader,
            device=device,
            det_threshold=det_thresh,
            ang_threshold_deg=ang_thresh,
            amp=use_amp,
            desc=f"Eval [{mode}]" if show_progress else None,
        )

    assert fps_loader is not None
    fps = measure_inference_fps(
        model=model,
        loader=fps_loader,
        device=device,
        warmup_batches=int(eval_cfg.get("fps_warmup_batches", 3)),
        measure_batches=int(eval_cfg.get("fps_measure_batches", 20)),
        amp=use_amp,
    )

    occlusion_sweep: Dict[str, Dict[str, float]] = {}
    if run_occlusion_sweep:
        ratios = eval_cfg.get("occlusion_sweep_ratios", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        for ratio in ratios:
            if float(ratio) == 0.0 and "clean" in scenario_results:
                # 0% occlusion is mathematically identical to already-evaluated `clean`
                occlusion_sweep[f"{float(ratio):.1f}"] = copy.deepcopy(scenario_results["clean"])
                continue
            # Pure progressive person occlusion (0% -> 100%) on clean optics without motion-blur jump at 20%
            ds_occ = SyncDataset(
                cfg=cfg,
                split="val",
                degradation_mode="clean",
                occlusion_ratio=float(ratio),
                dummy_mode=dummy_mode,
                deterministic_degradation=True,
                load_video=load_video,
                load_audio=load_audio,
            )
            loader_occ = DataLoader(
                ds_occ,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=False,
            )
            occlusion_sweep[f"{float(ratio):.1f}"] = evaluate_loader(
                model=model,
                loader=loader_occ,
                device=device,
                det_threshold=det_thresh,
                ang_threshold_deg=ang_thresh,
                amp=use_amp,
                desc=f"Sweep [occ={ratio:.1f}]" if show_progress else None,
            )

    exp_id = str(cfg.get("exp_id", "EXP"))
    exp_name = str(cfg.get("exp_name", cfg.get("model", {}).get("type", "model")))
    md_row = format_markdown_row(
        exp_id=exp_id,
        exp_name=exp_name,
        scenario_results=scenario_results,
        fps=fps,
        config_path=config_label,
    )

    return {
        "exp_id": exp_id,
        "exp_name": exp_name,
        "model_type": cfg.get("model", {}).get("type"),
        "seed": int(cfg.get("seed", 42)),
        "dummy_mode": bool(dummy_mode),
        "scenarios": scenario_results,
        "occlusion_sweep": occlusion_sweep,
        "fps": fps,
        "markdown_row": md_row,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Multimodal Nighttime Detection checkpoint.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained .pt checkpoint.")
    parser.add_argument("--dummy", action="store_true", help="Run evaluation on synthetic dummy data.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ResNet18 weight download.")
    parser.add_argument("--occlusion-sweep", action="store_true", help="Also sweep occlusion ratios 0%->100%.")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu (auto-detected if omitted).")
    parser.add_argument("--output-json", type=str, default=None, help="Optional JSON path to save results.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    cfg = copy.deepcopy(load_config(args.config))

    if args.no_pretrained and "video" in cfg.get("model", {}):
        cfg["model"]["video"]["pretrained"] = False

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if "config" in ckpt:
            cfg = copy.deepcopy(ckpt["config"])
            if args.no_pretrained and "video" in cfg.get("model", {}):
                cfg["model"]["video"]["pretrained"] = False
        model = build_model(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = build_model(cfg).to(device)

    with prevent_system_sleep(enabled=not args.dummy):
        results = evaluate_all_scenarios(
            model=model,
            cfg=cfg,
            device=device,
            dummy_mode=args.dummy,
            run_occlusion_sweep=args.occlusion_sweep,
            config_label=args.config,
            show_progress=True,
        )

    out_path = Path(
        args.output_json
        or Path(cfg.get("training", {}).get("results_dir", "results")) / f"{results['exp_id']}_eval.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== Evaluation Results (PLAN.md Table 1 Format) ===")
    print("| Exp ID | Mô hình / Phương pháp | Clean | Low-Light | Blur + Occ | Extreme | FPS | Config |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
    print(results["markdown_row"])
    print(f"\nSaved detailed results to: {out_path}")
    return results


if __name__ == "__main__":
    main()
