"""Real STARSS23 Metadata Exploratory Analysis & Publication Figure Generator.

Reads real extracted `data/starss23/metadata_dev/` CSV files, computes exact class
and spatial (Azimuth, Elevation) statistics for the consolidated `Person` target
`{0, 1, 2, 4, 6}`, saves a JSON summary, and generates `outputs/figures/starss23_stats.png/.pdf`.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.sync_loader import parse_starss23_metadata

PERSON_CLASS_NAMES = {
    0: "Female speech",
    1: "Male speech",
    2: "Clapping",
    4: "Laughter",
    6: "Walk / footsteps",
}


def analyze_metadata(metadata_root: Path) -> Dict[str, Any]:
    """Analyze real STARSS23 dev-train and dev-test metadata CSVs."""
    summary: Dict[str, Any] = {}
    all_az: List[float] = []
    all_el: List[float] = []

    for split, prefix in (("train", "dev-train"), ("val", "dev-test")):
        csv_files = [
            p
            for p in sorted(metadata_root.rglob("*.csv"))
            if any(part.startswith(prefix) for part in p.parts)
        ]
        if not csv_files:
            raise FileNotFoundError(
                f"No STARSS23 CSV files found for split='{split}' under '{metadata_root}'."
            )

        cls_counts: Counter[int] = Counter()
        parsed_person_frames = 0
        total_est_frames = 0
        split_az: List[float] = []
        split_el: List[float] = []

        for csv_path in csv_files:
            parsed = parse_starss23_metadata(csv_path)
            parsed_person_frames += len(parsed)
            for az, el in parsed.values():
                split_az.append(az)
                split_el.append(el)
                all_az.append(az)
                all_el.append(el)

            max_f = 0
            with csv_path.open("r", encoding="utf-8") as f:
                for row in csv.reader(f):
                    if len(row) < 5:
                        continue
                    try:
                        frame_i = int(float(row[0]))
                        cls_i = int(float(row[1]))
                    except ValueError:
                        continue
                    max_f = max(max_f, frame_i)
                    if cls_i in PERSON_CLASS_NAMES:
                        cls_counts[cls_i] += 1
            total_est_frames += max_f + 1

        summary[split] = {
            "num_recordings": len(csv_files),
            "parsed_person_frames": parsed_person_frames,
            "estimated_total_frames": total_est_frames,
            "person_active_ratio": parsed_person_frames / max(1, total_est_frames),
            "class_row_counts": {str(k): int(cls_counts[k]) for k in PERSON_CLASS_NAMES},
            "az_mean_deg": float(np.mean(split_az)) if split_az else 0.0,
            "el_mean_deg": float(np.mean(split_el)) if split_el else 0.0,
        }

    return {
        "splits": summary,
        "all_az": all_az,
        "all_el": all_el,
    }


def plot_dataset_stats(stats: Dict[str, Any], out_dir: Path) -> Path:
    """Create a 2-panel publication figure: Person subclass counts + 360° DOA spatial density."""
    splits = stats["splits"]
    class_ids = list(PERSON_CLASS_NAMES.keys())
    labels = [PERSON_CLASS_NAMES[k] for k in class_ids]

    train_vals = [splits["train"]["class_row_counts"][str(k)] / 1000.0 for k in class_ids]
    val_vals = [splits["val"]["class_row_counts"][str(k)] / 1000.0 for k in class_ids]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=200)

    # Panel A: Subclass breakdown (Train vs Val)
    x = np.arange(len(class_ids))
    w = 0.36
    b1 = ax1.bar(x - w / 2.0, train_vals, width=w, label=f"dev-train ({splits['train']['num_recordings']} clips)", color="#1f77b4")
    b2 = ax1.bar(x + w / 2.0, val_vals, width=w, label=f"dev-test ({splits['val']['num_recordings']} clips)", color="#ff7f0e")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.6, f"{h:.1f}k", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.8)
    ax1.set_ylabel("Annotated 10 Hz Frame Instances (×1,000)", fontsize=9.5)
    ax1.set_title("(a) STARSS23 Consolidated Person Sub-Classes", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.5)

    # Panel B: 2D Spatial Distribution (Azimuth vs Elevation)
    az_arr = np.asarray(stats["all_az"], dtype=np.float32)
    el_arr = np.asarray(stats["all_el"], dtype=np.float32)
    h2d = ax2.hist2d(
        az_arr,
        el_arr,
        bins=[36, 18],
        range=[[-180.0, 180.0], [-60.0, 60.0]],
        cmap="inferno",
    )
    cbar = fig.colorbar(h2d[3], ax=ax2)
    cbar.set_label("Active 10 Hz Frames", fontsize=8.8)
    ax2.set_xlabel("Azimuth (deg)", fontsize=9.5)
    ax2.set_ylabel("Elevation (deg)", fontsize=9.5)
    ax2.set_title("(b) 360° Spatial DOA Density of Person Events", fontsize=10.5, fontweight="bold")
    ax2.set_xlim(-180, 180)
    ax2.set_ylim(-60, 60)
    ax2.grid(True, linestyle="--", alpha=0.3, color="white")

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "starss23_stats.png"
    pdf_path = out_dir / "starss23_stats.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze real STARSS23 metadata and plot distribution.")
    parser.add_argument("--metadata-dir", type=str, default="data/starss23/metadata_dev", help="Metadata folder.")
    parser.add_argument("--output-dir", type=str, default="outputs/figures", help="Output figures folder.")
    parser.add_argument("--json-out", type=str, default="results/starss23_metadata_stats.json", help="Summary JSON.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Path:
    args = parse_args(argv)
    stats = analyze_metadata(Path(args.metadata_dir))
    png_path = plot_dataset_stats(stats, Path(args.output_dir))

    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(stats["splits"], f, indent=2)

    print(f"Saved STARSS23 metadata figure: {png_path} (+ .pdf)")
    print(f"Saved STARSS23 metadata JSON:   {json_path}")
    return png_path


if __name__ == "__main__":
    main()
