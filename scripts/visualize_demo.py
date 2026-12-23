"""Qualitative visualization of predictions, quality scores, and dynamic gate weights [w_v, w_a].

Renders a side-by-side figure across all 4 adverse scenarios (`clean`, `low_light`,
`blur_occlusion`, `extreme`) showing:
    - Middle equirectangular RGB frame with Ground Truth (green circle) vs Predicted (red cross)
      person locations projected from ACCDOA (x, y, z) -> (u, v)
    - Temporal curve of Quality-Aware Gating weights `[w_video, w_audio]` over 20 frames (2.0s)
    - Optional estimated branch quality scores `[q_video, q_audio]`
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.data.degradation import VALID_SCENARIOS, unnormalize_imagenet
from src.data.sync_loader import SyncDataset, accdoa_to_az_el, az_el_to_pixel_uv, load_config
from src.fusion import build_model


@torch.no_grad()
def visualize_sample(
    cfg: dict,
    checkpoint_path: Optional[str],
    sample_idx: int,
    output_path: Path,
    dummy_mode: bool = False,
    device: Optional[torch.device] = None,
) -> Path:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if "config" in ckpt:
            cfg = copy.deepcopy(ckpt["config"])
        model = build_model(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = build_model(cfg).to(device)
    model.eval()

    ds_cfg = cfg.get("dataset", {})
    mean = tuple(ds_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)))
    std = tuple(ds_cfg.get("imagenet_std", (0.229, 0.224, 0.225)))

    fig, axes = plt.subplots(2, len(VALID_SCENARIOS), figsize=(15.5, 6.8), dpi=180)
    time_axis = [k * 0.1 for k in range(20)]

    for col, mode in enumerate(VALID_SCENARIOS):
        ds = SyncDataset(
            cfg=cfg,
            split="val",
            degradation_mode=mode,
            dummy_mode=dummy_mode,
            deterministic_degradation=True,
        )
        item = ds[min(sample_idx, len(ds) - 1)]
        video = item["video"].unsqueeze(0).to(device)
        audio = item["audio"].unsqueeze(0).to(device)
        target = item["target"]  # [20, 3]
        pixel_uv = item["pixel_uv"]  # [20, 2]

        out = model(video=video, audio=audio)
        pred = out["pred"][0].cpu()  # [20, 3]
        weights = out["weights"][0].cpu()  # [20, 2]

        # Pick an active frame if available, else middle frame
        active_indices = torch.where(torch.linalg.norm(target, dim=-1) >= 0.5)[0]
        frame_idx = int(active_indices[len(active_indices) // 2].item()) if len(active_indices) > 0 else 10

        img_01 = unnormalize_imagenet(item["video"][frame_idx, :3], mean, std).permute(1, 2, 0).numpy()
        h, w, _ = img_01.shape

        ax_img = axes[0, col]
        ax_img.imshow(img_01)
        ax_img.set_title(f"{mode} (t={frame_idx * 0.1:.1f}s)", fontsize=10.5, fontweight="bold")
        ax_img.axis("off")

        gt_u, gt_v = float(pixel_uv[frame_idx, 0].item()), float(pixel_uv[frame_idx, 1].item())
        if gt_u >= 0.0 and gt_v >= 0.0:
            ax_img.scatter(
                [gt_u * (w - 1)],
                [gt_v * (h - 1)],
                s=110,
                facecolors="none",
                edgecolors="lime",
                linewidths=2.2,
                label="GT Person",
            )

        pred_vec = pred[frame_idx]
        if float(torch.linalg.norm(pred_vec).item()) >= 0.5:
            p_az, p_el = accdoa_to_az_el(pred_vec.unsqueeze(0))
            p_u, p_v = az_el_to_pixel_uv(float(p_az.item()), float(p_el.item()))
            ax_img.scatter(
                [p_u * (w - 1)],
                [p_v * (h - 1)],
                s=90,
                c="red",
                marker="x",
                linewidths=2.2,
                label="Pred ACCDOA",
            )
        if col == 0:
            ax_img.legend(loc="lower right", fontsize=7.5, framealpha=0.7)

        ax_w = axes[1, col]
        ax_w.plot(time_axis, weights[:, 0].numpy(), label="w_video", color="#1f77b4", linewidth=2.0)
        ax_w.plot(time_axis, weights[:, 1].numpy(), label="w_audio", color="#ff7f0e", linewidth=2.0)

        v_out = out.get("video_out")
        a_out = out.get("audio_out")
        if v_out is not None:
            ax_w.plot(
                time_axis,
                v_out["quality"][0, :, 0].cpu().numpy(),
                label="q_video",
                color="#1f77b4",
                linestyle="--",
                alpha=0.65,
            )
        if a_out is not None:
            ax_w.plot(
                time_axis,
                a_out["quality"][0, :, 0].cpu().numpy(),
                label="q_audio",
                color="#ff7f0e",
                linestyle="--",
                alpha=0.65,
            )

        ax_w.set_ylim(-0.05, 1.05)
        ax_w.set_xlabel("Time (s)", fontsize=9)
        if col == 0:
            ax_w.set_ylabel("Gate Weight / Quality", fontsize=9)
            ax_w.legend(loc="best", fontsize=7.5)
        ax_w.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(
        f"Qualitative Predictions & Dynamic Gating Weights ({cfg.get('exp_id', 'Model')})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize predictions and fusion gate weights.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint .pt file.")
    parser.add_argument("--sample-idx", type=int, default=0, help="Validation sample index.")
    parser.add_argument("--dummy", action="store_true", help="Use synthetic dummy data.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ResNet18 download.")
    parser.add_argument("--output", type=str, default="outputs/figures/qualitative_demo.png", help="Output image path.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Path:
    args = parse_args(argv)
    cfg = copy.deepcopy(load_config(args.config))
    if args.no_pretrained and "video" in cfg.get("model", {}):
        cfg["model"]["video"]["pretrained"] = False

    saved = visualize_sample(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        sample_idx=args.sample_idx,
        output_path=Path(args.output),
        dummy_mode=args.dummy,
    )
    print(f"Saved qualitative visualization to: {saved}")
    return saved


if __name__ == "__main__":
    main()
