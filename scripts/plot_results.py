"""Benchmark plotting script (reads JSON outputs from src/evaluate.py).

Generates figures under `outputs/figures/` from actual `results/*_eval.json` files:
    1. `scenario_comparison.png/.pdf`: F1@20° across the 4 scenarios (clean, low_light, blur_occlusion, extreme).
    2. `occlusion_curve.png/.pdf`: Robustness curve of F1@20° vs occlusion ratio (0% -> 100%).
    3. `ablation_study.png/.pdf`: Ablation comparison (A01-A04) on blur_occlusion and extreme.

Never fabricates experimental metrics: only plots real JSON results produced by `src/evaluate.py`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCENARIO_ORDER = ["clean", "low_light", "blur_occlusion", "extreme"]
SCENARIO_LABELS = {
    "clean": "Clean",
    "low_light": "Low-Light",
    "blur_occlusion": "Blur + Occ",
    "extreme": "Extreme",
}


def load_eval_jsons(results_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load all `*_eval.json` files keyed by `exp_id`."""
    loaded: Dict[str, Dict[str, Any]] = {}
    if not results_dir.exists():
        return loaded
    for path in sorted(results_dir.glob("*_eval.json")):
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        exp_id = str(data.get("exp_id", path.stem.replace("_eval", "")))
        loaded[exp_id] = data
    return loaded


def _clean_label(text: str) -> str:
    return text.replace("**", "").replace("`", "")


def plot_scenario_comparison(
    evals: Dict[str, Dict[str, Any]],
    exp_ids: Sequence[str],
    out_dir: Path,
) -> Optional[Path]:
    """Plot grouped bar chart of F1@20° (%) across the 4 evaluation scenarios."""
    available = [eid for eid in exp_ids if eid in evals]
    if not available:
        return None

    x = np.arange(len(SCENARIO_ORDER))
    width = 0.78 / max(1, len(available))

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    for idx, eid in enumerate(available):
        res = evals[eid]
        label = f"{eid}: {_clean_label(str(res.get('exp_name', eid)))}"
        vals = [
            float(res.get("scenarios", {}).get(sc, {}).get("f1", 0.0)) * 100.0
            for sc in SCENARIO_ORDER
        ]
        offset = (idx - (len(available) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=label)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.0,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([SCENARIO_LABELS[sc] for sc in SCENARIO_ORDER], fontsize=10)
    ax.set_ylabel("Detection F1@20° (%)", fontsize=10)
    ax.set_ylim(0, 74)
    ax.set_title("Model Performance Across Adverse Environment Scenarios (STARSS23)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.0, loc="upper right", ncol=2)
    fig.tight_layout()

    png_path = out_dir / "scenario_comparison.png"
    pdf_path = out_dir / "scenario_comparison.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path


def plot_occlusion_curve(
    evals: Dict[str, Dict[str, Any]],
    exp_ids: Sequence[str],
    out_dir: Path,
) -> Optional[Path]:
    """Plot F1@20° (%) degradation curve as occlusion ratio increases from 0% to 100%."""
    available = [
        eid
        for eid in exp_ids
        if eid in evals and isinstance(evals[eid].get("occlusion_sweep"), dict) and evals[eid]["occlusion_sweep"]
    ]
    if not available:
        return None

    markers = ["o", "s", "^", "D", "v", "P"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=200)

    for idx, eid in enumerate(available):
        res = evals[eid]
        sweep = res["occlusion_sweep"]
        pairs = sorted((float(k) * 100.0, float(v.get("f1", 0.0)) * 100.0) for k, v in sweep.items())
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        label = f"{eid}: {_clean_label(str(res.get('exp_name', eid)))}"
        ax.plot(
            xs,
            ys,
            marker=markers[idx % len(markers)],
            linewidth=2.0,
            markersize=6.0,
            label=label,
        )

    ax.set_xlabel("Person Occlusion Ratio (%)", fontsize=10)
    ax.set_ylabel("Detection F1@20° (%)", fontsize=10)
    ax.set_xlim(-3, 103)
    ax.set_ylim(0, 72)
    ax.set_title("Robustness Under Increasing Visual Occlusion (0% → 100%, STARSS23)", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(fontsize=8.5, loc="center right")
    fig.tight_layout()

    png_path = out_dir / "occlusion_curve.png"
    pdf_path = out_dir / "occlusion_curve.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path


def plot_ablation_study(
    evals: Dict[str, Dict[str, Any]],
    ablation_ids: Sequence[str],
    out_dir: Path,
) -> Optional[Path]:
    """Plot Ablation Study (A01-A04) comparing Blur+Occ and Extreme F1@20°."""
    fallback_map = {"A03": "E04", "A04": "E05"}
    resolved_pairs = []
    for eid in ablation_ids:
        src = eid if eid in evals else fallback_map.get(eid, eid)
        if src in evals:
            resolved_pairs.append((eid, evals[src]))
    if not resolved_pairs:
        return None

    x = np.arange(len(resolved_pairs))
    width = 0.34
    labels = [eid for eid, _ in resolved_pairs]
    blur_vals = [float(data.get("scenarios", {}).get("blur_occlusion", {}).get("f1", 0.0)) * 100.0 for _, data in resolved_pairs]
    ext_vals = [float(data.get("scenarios", {}).get("extreme", {}).get("f1", 0.0)) * 100.0 for _, data in resolved_pairs]

    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=200)
    b1 = ax.bar(x - width / 2.0, blur_vals, width=width, label="Blur + Occlusion")
    b2 = ax.bar(x + width / 2.0, ext_vals, width=width, label="Extreme")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            f"{eid}\n({desc})"
            for eid, desc in zip(
                labels,
                ["Concat", "Gated Only", "+Qual Loss", "+ModDrop (Full)"][: len(labels)],
            )
        ],
        fontsize=9.2,
    )
    ax.set_ylabel("Detection F1@20° (%)", fontsize=10)
    ax.set_ylim(0, 70)
    ax.set_title("Ablation Study: Contribution of Gating, Quality Supervision & Modality Dropout", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(fontsize=9.0, loc="upper left")
    fig.tight_layout()

    png_path = out_dir / "ablation_study.png"
    pdf_path = out_dir / "ablation_study.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot benchmark evaluation results from JSON files.")
    parser.add_argument("--results-dir", type=str, default="results", help="Directory containing *_eval.json files.")
    parser.add_argument("--output-dir", type=str, default="outputs/figures", help="Directory to save PNG/PDF figures.")
    parser.add_argument("--main-exps", nargs="+", default=["E01", "E02", "E03", "E04", "E05"], help="Main experiment IDs.")
    parser.add_argument("--ablation-exps", nargs="+", default=["A01", "A02", "A03", "A04"], help="Ablation experiment IDs.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> List[Path]:
    args = parse_args(argv)
    results_dir = Path(args.results_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    evals = load_eval_jsons(results_dir)
    if not evals:
        print(f"No *_eval.json files found in '{results_dir}'. Run src/evaluate.py first.")
        return []

    main_ids = [eid for eid in args.main_exps if eid in evals] or sorted(evals.keys())
    ablation_ids = list(args.ablation_exps)

    saved: List[Path] = []
    for path in (
        plot_scenario_comparison(evals, main_ids, out_dir),
        plot_occlusion_curve(evals, main_ids, out_dir),
        plot_ablation_study(evals, ablation_ids, out_dir),
    ):
        if path is not None:
            saved.append(path)
            print(f"Saved figure: {path}")

    return saved


if __name__ == "__main__":
    main()
