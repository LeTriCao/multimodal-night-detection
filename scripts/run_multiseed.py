"""Multi-Seed Experiment Runner & Statistical Significance Aggregator (Phase A2.5).

Executes any YAML configuration across multiple seeds (default: `[42, 123, 2024]`),
saves per-seed checkpoints and JSON evaluations (`results/<exp_id>_s<seed>_eval.json`),
computes `mean ± std` across all 4 adverse scenarios, and performs paired t-test /
Wilcoxon signed-rank significance tests comparing a proposed model against baselines.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.data.sync_loader import load_config
from src.train import run_training
from src.utils.power import prevent_system_sleep

SCENARIOS = ("clean", "low_light", "blur_occlusion", "extreme")


def _paired_ttest_pvalue(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided paired t-test p-value using scipy when installed, with Student-t fallback."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.size < 2:
        return 1.0
    diff = arr_a - arr_b
    if float(np.std(diff, ddof=1)) < 1e-12:
        return 0.0 if float(np.abs(np.mean(diff))) > 1e-12 else 1.0
    try:
        from scipy import stats

        _, p_val = stats.ttest_rel(arr_a, arr_b)
        return float(p_val)
    except Exception:
        # Normal approximation fallback if scipy unavailable
        t_stat = abs(float(np.mean(diff)) / (float(np.std(diff, ddof=1)) / math.sqrt(arr_a.size)))
        return float(math.erfc(t_stat / math.sqrt(2.0)))


def _wilcoxon_pvalue(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value (exact for small n when scipy is available)."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.size < 2:
        return 1.0
    diff = arr_a - arr_b
    if float(np.max(np.abs(diff))) < 1e-12:
        return 1.0
    try:
        from scipy import stats

        _, p_val = stats.wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative="two-sided")
        return float(p_val)
    except Exception:
        return _paired_ttest_pvalue(arr_a, arr_b)


def aggregate_seed_results(eval_dicts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute mean and sample std across seeds for all 4 scenarios, w_video, and optional occlusion sweep."""
    summary: Dict[str, Any] = {
        "num_seeds": len(eval_dicts),
        "seeds": [int(d.get("seed", 0)) for d in eval_dicts],
        "scenarios": {},
        "occlusion_sweep": {},
    }
    for sc in SCENARIOS:
        f1s = [float(d["scenarios"][sc]["f1"]) * 100.0 for d in eval_dicts if sc in d.get("scenarios", {})]
        les = [float(d["scenarios"][sc]["le_deg"]) for d in eval_dicts if sc in d.get("scenarios", {})]
        wvs = [float(d["scenarios"][sc].get("mean_w_video", 0.0)) for d in eval_dicts if sc in d.get("scenarios", {})]
        if not f1s:
            continue
        ddof = 1 if len(f1s) > 1 else 0
        summary["scenarios"][sc] = {
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s, ddof=ddof)),
            "le_mean": float(np.mean(les)),
            "le_std": float(np.std(les, ddof=ddof)),
            "w_v_mean": float(np.mean(wvs)),
            "w_v_std": float(np.std(wvs, ddof=ddof)),
            "f1_per_seed": f1s,
            "le_per_seed": les,
            "w_v_per_seed": wvs,
        }

    # Aggregate occlusion sweep curves when present across seeds
    sweep_keys = sorted(
        {k for d in eval_dicts if isinstance(d.get("occlusion_sweep"), dict) for k in d["occlusion_sweep"].keys()},
        key=lambda x: float(x),
    )
    for k in sweep_keys:
        f1s = [
            float(d["occlusion_sweep"][k]["f1"]) * 100.0
            for d in eval_dicts
            if isinstance(d.get("occlusion_sweep"), dict) and k in d["occlusion_sweep"]
        ]
        les = [
            float(d["occlusion_sweep"][k]["le_deg"])
            for d in eval_dicts
            if isinstance(d.get("occlusion_sweep"), dict) and k in d["occlusion_sweep"]
        ]
        wvs = [
            float(d["occlusion_sweep"][k].get("mean_w_video", 0.0))
            for d in eval_dicts
            if isinstance(d.get("occlusion_sweep"), dict) and k in d["occlusion_sweep"]
        ]
        if f1s:
            ddof = 1 if len(f1s) > 1 else 0
            summary["occlusion_sweep"][k] = {
                "f1_mean": float(np.mean(f1s)),
                "f1_std": float(np.std(f1s, ddof=ddof)),
                "le_mean": float(np.mean(les)),
                "le_std": float(np.std(les, ddof=ddof)),
                "w_v_mean": float(np.mean(wvs)),
                "w_v_std": float(np.std(wvs, ddof=ddof)),
            }

    fps_vals = [float(d["fps"]) for d in eval_dicts if "fps" in d]
    if fps_vals:
        ddof = 1 if len(fps_vals) > 1 else 0
        summary["fps_mean"] = float(np.mean(fps_vals))
        summary["fps_std"] = float(np.std(fps_vals, ddof=ddof))
    return summary


def compare_models_significance(
    proposed_evals: Sequence[Dict[str, Any]],
    baseline_evals: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """Compute per-scenario delta F1/LE and paired t-test + Wilcoxon signed-rank p-values."""
    prop_by_seed = {int(d["seed"]): d for d in proposed_evals}
    base_by_seed = {int(d["seed"]): d for d in baseline_evals}
    common_seeds = sorted(set(prop_by_seed) & set(base_by_seed))

    report: Dict[str, Dict[str, float]] = {}
    for sc in SCENARIOS:
        p_f1 = [float(prop_by_seed[s]["scenarios"][sc]["f1"]) * 100.0 for s in common_seeds]
        b_f1 = [float(base_by_seed[s]["scenarios"][sc]["f1"]) * 100.0 for s in common_seeds]
        p_le = [float(prop_by_seed[s]["scenarios"][sc]["le_deg"]) for s in common_seeds]
        b_le = [float(base_by_seed[s]["scenarios"][sc]["le_deg"]) for s in common_seeds]
        report[sc] = {
            "delta_f1_pp": float(np.mean(np.asarray(p_f1) - np.asarray(b_f1))) if common_seeds else 0.0,
            "p_value": _paired_ttest_pvalue(p_f1, b_f1),
            "wilcoxon_p_value": _wilcoxon_pvalue(p_f1, b_f1),
            "delta_le_deg": float(np.mean(np.asarray(p_le) - np.asarray(b_le))) if common_seeds else 0.0,
            "p_value_le": _paired_ttest_pvalue(p_le, b_le),
            "wilcoxon_p_value_le": _wilcoxon_pvalue(p_le, b_le),
            "n_paired_seeds": len(common_seeds),
        }
    return report


def run_multiseed_experiment(
    config_path: str,
    seeds: Sequence[int] = (42, 123, 2024),
    dummy_mode: bool = False,
    skip_existing: bool = True,
    resume: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run training + 4-scenario evaluation across all `seeds` and save aggregated summary."""
    base_cfg = load_config(config_path)
    base_exp_id = str(base_cfg.get("exp_id", Path(config_path).stem))
    results_dir = Path(base_cfg.get("training", {}).get("results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_seed = int(base_cfg.get("seed", 42))
    per_seed_evals: List[Dict[str, Any]] = []
    for seed in seeds:
        seed_exp_id = f"{base_exp_id}_s{seed}"
        eval_json = results_dir / f"{seed_exp_id}_eval.json"
        base_eval_json = results_dir / f"{base_exp_id}_eval.json"

        if skip_existing and eval_json.exists():
            print(f"[SKIP] {seed_exp_id} already evaluated at {eval_json}")
            with eval_json.open("r", encoding="utf-8") as f:
                per_seed_evals.append(json.load(f))
            continue

        # Reuse already-completed primary seed evaluation (e.g., results/A2_Full_eval.json for seed=42)
        if skip_existing and not dummy_mode and int(seed) == base_seed and base_eval_json.exists():
            with base_eval_json.open("r", encoding="utf-8") as f:
                existing_data = json.load(f)
            if int(existing_data.get("seed", -1)) == int(seed):
                print(f"[REUSE] Reusing existing seed={seed} evaluation from {base_eval_json}")
                per_seed_evals.append(existing_data)
                continue

        cfg = copy.deepcopy(base_cfg)
        cfg["seed"] = int(seed)
        cfg["exp_id"] = seed_exp_id
        cfg.setdefault("training", {})["checkpoint_dir"] = f"checkpoints/{seed_exp_id}"

        # Resolve seed-matched warm-start checkpoints if pattern contains `{seed}`
        warm_cfg = cfg.get("training", {}).get("warm_start") or {}
        for k in ("audio_checkpoint", "video_checkpoint"):
            if isinstance(warm_cfg.get(k), str) and "{seed}" in warm_cfg[k]:
                warm_cfg[k] = warm_cfg[k].format(seed=seed)

        summary = run_training(
            cfg=cfg,
            dummy_mode=dummy_mode,
            device=device,
            eval_after_train=True,
            config_label=config_path,
            show_progress=True,
            resume=resume,
        )
        per_seed_evals.append(summary["evaluation"])

        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

    agg = aggregate_seed_results(per_seed_evals)
    agg["base_exp_id"] = base_exp_id
    agg["config"] = config_path

    if not dummy_mode:
        agg_path = results_dir / f"{base_exp_id}_multiseed_summary.json"
        with agg_path.open("w", encoding="utf-8") as f:
            json.dump(agg, f, indent=2)
        print(f"[MULTISEED] Saved aggregated summary to {agg_path}")

    return agg


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-seed Q2 benchmark and aggregate mean +/- std.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024], help="Random seeds.")
    parser.add_argument("--dummy", action="store_true", help="Run on dummy data.")
    parser.add_argument("--no-skip-existing", action="store_true", help="Re-evaluate existing seed JSONs.")
    parser.add_argument("--no-resume", action="store_true", help="Do not resume from last.pt.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    with prevent_system_sleep(enabled=not args.dummy):
        return run_multiseed_experiment(
            config_path=args.config,
            seeds=args.seeds,
            dummy_mode=args.dummy,
            skip_existing=not args.no_skip_existing,
            resume=not args.no_resume,
        )


if __name__ == "__main__":
    main()
