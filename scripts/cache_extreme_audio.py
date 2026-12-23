"""Pre-cache deterministic `extreme` validation 7-channel FOA features on drive D:.

Computes the exact bit-identical `extreme` scenario (0-5 dB AWGN + FOAFeatureExtractor)
tensors for all `dev-test` validation clips under `seed = 42`, storing lightweight
per-recording `.pt` files under:
    data/starss23/_cache/foa_feats_extreme/{multimodal,audio_only}/<clip_id>_s42.pt

Strictly preserves exact RNG sequence parity with live uncached `SyncDataset`:
    - `multimodal`: advances RNG identically through `apply_low_light`, `apply_motion_blur`,
      and `apply_person_occlusion` before drawing audio AWGN SNR & noise.
    - `audio_only`: draws audio AWGN directly from `_make_generator("extreme", idx)`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from tqdm import tqdm

from src.data.audio_features import FOAFeatureExtractor, load_foa_wav
from src.data.sync_loader import SyncDataset, load_config
from src.utils.power import prevent_system_sleep


def build_extreme_audio_cache(
    cfg: dict,
    variants: Sequence[str] = ("multimodal", "audio_only"),
    overwrite: bool = False,
) -> Dict[str, int]:
    """Generate per-recording deterministic extreme audio caches and return file counts."""
    seed = int(cfg.get("seed", 42))
    root_dir = Path(cfg.get("dataset", {}).get("root_dir", "data/starss23"))
    cache_base = root_dir / "_cache" / "foa_feats_extreme"
    extractor = FOAFeatureExtractor.from_config(cfg)

    counts: Dict[str, int] = {}
    for variant in variants:
        if variant not in ("multimodal", "audio_only"):
            raise ValueError(f"Unsupported variant '{variant}'. Expected 'multimodal' or 'audio_only'.")

        load_video = variant == "multimodal"
        out_dir = cache_base / variant
        out_dir.mkdir(parents=True, exist_ok=True)

        ds = SyncDataset(
            cfg=cfg,
            split="val",
            degradation_mode="extreme",
            dummy_mode=False,
            deterministic_degradation=True,
            load_video=load_video,
            load_audio=True,
        )

        # Group dataset indices by clip_id so each recording saves one compact .pt dict
        by_clip: Dict[str, List[int]] = {}
        for idx, entry in enumerate(ds.clips):
            by_clip.setdefault(entry["clip_id"], []).append(idx)

        dummy_shape = (ds.num_frames, 3, ds.image_size, ds.image_size)
        written = 0
        for clip_id, indices in tqdm(sorted(by_clip.items()), desc=f"Cache extreme [{variant}]"):
            out_path = out_dir / f"{clip_id}_s{seed}.pt"
            if out_path.exists() and not overwrite:
                written += 1
                continue

            rec_map: Dict[int, torch.Tensor] = {}
            for idx in indices:
                entry = ds.clips[idx]
                rng = ds.degradation._make_generator(mode="extreme", sample_idx=idx)
                if load_video:
                    # Advance CPU RNG by the exact same draws as apply_low_light + apply_motion_blur + apply_person_occlusion
                    # 1) apply_low_light: gamma, gauss_std, shot_noise [T,3,H,W], read_noise [T,3,H,W]
                    _ = torch.rand(1, generator=rng)
                    _ = torch.rand(1, generator=rng)
                    _ = torch.randn(dummy_shape, dtype=torch.float32, generator=rng)
                    _ = torch.randn(dummy_shape, dtype=torch.float32, generator=rng)
                    # 2) apply_motion_blur: k_idx, angle
                    odd_sizes = [
                        k
                        for k in range(ds.degradation.blur_k_min, ds.degradation.blur_k_max + 1)
                        if k % 2 == 1
                    ]
                    if not odd_sizes:
                        odd_sizes = [max(3, ds.degradation.blur_k_min | 1)]
                    _ = torch.randint(0, len(odd_sizes), (1,), generator=rng)
                    _ = torch.rand(1, generator=rng)
                    # 3) apply_person_occlusion: ratio (occlusion_ratio is None)
                    _ = torch.rand(1, generator=rng)

                waveform = load_foa_wav(
                    wav_path=entry["audio_path"],
                    start_sec=float(entry["start_sec"]),
                    duration_sec=ds.clip_duration_sec,
                    target_sr=ds.sample_rate,
                    n_channels=ds.n_channels,
                )
                noisy_wav, _ = ds.degradation.apply_audio_waveform_noise(waveform, rng)
                rec_map[int(idx)] = extractor(noisy_wav).to(torch.float32).contiguous()

            tmp_path = out_path.with_suffix(".pt.tmp")
            torch.save(rec_map, tmp_path)
            tmp_path.replace(out_path)
            written += 1

        counts[variant] = written
    return counts


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build lossless deterministic extreme audio cache on D:.")
    parser.add_argument("--config", type=str, default="configs/dataset.yaml", help="Dataset YAML config.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["multimodal", "audio_only"],
        choices=["multimodal", "audio_only"],
        help="Cache variants to build.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Rebuild existing cache files.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, int]:
    args = parse_args(argv)
    cfg = load_config(args.config)
    with prevent_system_sleep():
        counts = build_extreme_audio_cache(cfg, variants=args.variants, overwrite=args.overwrite)
    print(f"Extreme audio cache complete: {counts}")
    return counts


if __name__ == "__main__":
    main()
