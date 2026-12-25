r"""Offline YOLOv8n Person Spatial Prior Cache Builder (Phase A2.1).

Runs pretrained COCO `YOLOv8n` (class 0 = person) ONCE offline on RTX 4050 FP16 and stores
compact normalized per-frame person boxes (`[K_t, 5]` float16: `[cx, cy, w, h, conf]`)
strictly inside `D:\Projects\NCKH\data\starss23\_cache\person_prior_boxes\`:

    1. `clean/<clip_id>.pt`:
       Extracted directly from full-resolution STARSS23 `.mp4` videos at 10 FPS (both
       `dev-train` and `dev-test`, 156 recordings -> ~8 MB total on disk).
    2. `{low_light,blur_occlusion,extreme}/<clip_id>_s42.pt`:
       Extracted directly from the **actual degraded** 224x224 `dev-test` RGB clips
       (deterministic `seed=42`) so adverse evaluation has **0% oracle visual leakage**.

All Ultralytics weights & configs are locked inside `D:\Projects\NCKH\.cache\yolo\`
to protect drive `C:`. Includes automatic GPU thermal guard (`>= 82C` cooldown, `>= 85C` stop).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
from tqdm import tqdm

# Lock all Ultralytics/YOLO caches strictly onto D:\Projects\NCKH\.cache\yolo before import
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_YOLO_CACHE_DIR = _PROJECT_ROOT / ".cache" / "yolo"
_YOLO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_YOLO_CACHE_DIR))

from src.data.degradation import unnormalize_imagenet
from src.data.sync_loader import SyncDataset, load_config
from src.utils.power import prevent_system_sleep


def _read_gpu_temp() -> Optional[int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def _thermal_guard() -> None:
    temp = _read_gpu_temp()
    if temp is None:
        return
    if temp >= 85:
        raise RuntimeError(f"GPU thermal safety stop triggered: {temp}C >= 85C.")
    if temp >= 82:
        print(f"[THERMAL] GPU at {temp}C (>= 82C) — cooling down 20s...")
        time.sleep(20)


def _load_yolo_model(weights_name: str = "yolov8n.pt"):
    from ultralytics import YOLO

    weights_path = _YOLO_CACHE_DIR / weights_name
    # Download inside _YOLO_CACHE_DIR so repo root & drive C: remain untouched
    prev_cwd = os.getcwd()
    try:
        os.chdir(str(_YOLO_CACHE_DIR))
        model = YOLO(str(weights_path if weights_path.exists() else weights_name))
    finally:
        os.chdir(prev_cwd)
    return model


def _extract_person_boxes_batch(
    model,
    bgr_frames: List[np.ndarray],
    imgsz: int,
    conf: float,
    device: str,
) -> List[torch.Tensor]:
    """Run batched YOLOv8n FP16 person detection on a list of BGR uint8 frames."""
    if not bgr_frames:
        return []
    use_half = device.startswith("cuda")
    results = model.predict(
        source=bgr_frames,
        imgsz=imgsz,
        conf=conf,
        classes=[0],  # COCO person class only
        device=device,
        half=use_half,
        verbose=False,
    )
    out: List[torch.Tensor] = []
    for r in results:
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            out.append(torch.zeros((0, 5), dtype=torch.float16))
        else:
            xywhn = boxes.xywhn.detach().cpu().to(torch.float16)  # [K, 4]
            confs = boxes.conf.detach().cpu().to(torch.float16).unsqueeze(-1)  # [K, 1]
            out.append(torch.cat([xywhn, confs], dim=-1).contiguous())
    return out


def build_clean_mp4_person_cache(
    cfg: dict,
    model,
    device: str = "cuda:0",
    batch_size: int = 32,
    imgsz: int = 640,
    conf: float = 0.15,
    overwrite: bool = False,
) -> int:
    """Extract 10 FPS YOLOv8n person boxes from all matched STARSS23 `.mp4` recordings."""
    ds_cfg = cfg.get("dataset", {})
    root_dir = Path(ds_cfg.get("root_dir", "data/starss23"))
    video_root = root_dir / ds_cfg.get("video_dir", "video_dev")
    target_fps = int(ds_cfg.get("video_fps", 10))

    out_dir = root_dir / "_cache" / "person_prior_boxes" / "clean"
    out_dir.mkdir(parents=True, exist_ok=True)

    mp4_files = sorted(video_root.rglob("*.mp4"))
    written = 0
    for rec_idx, mp4_path in enumerate(tqdm(mp4_files, desc="YOLOv8n clean MP4s")):
        out_path = out_dir / f"{mp4_path.stem}.pt"
        if out_path.exists() and not overwrite:
            written += 1
            continue

        if rec_idx > 0 and rec_idx % 10 == 0:
            _thermal_guard()

        cap = cv2.VideoCapture(str(mp4_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {mp4_path}")
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 1e-3:
            src_fps = 29.97
        total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_src_frames / float(src_fps)
        n_10fps = max(1, int(round(duration_sec * target_fps)))
        target_indices = [
            max(0, min(total_src_frames - 1, int(round((k / float(target_fps)) * src_fps))))
            for k in range(n_10fps)
        ]

        all_boxes: List[torch.Tensor] = []
        batch_imgs: List[np.ndarray] = []
        cur_idx = 0
        cached_bgr = None

        try:
            for t_idx in target_indices:
                while cur_idx <= t_idx:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    cached_bgr = frame
                    cur_idx += 1
                if cached_bgr is None:
                    batch_imgs.append(np.zeros((320, 640, 3), dtype=np.uint8))
                else:
                    # Downscale 1920x960 -> 640x320 before GPU upload (sharp people, low RAM)
                    small = cv2.resize(cached_bgr, (640, 320), interpolation=cv2.INTER_AREA)
                    batch_imgs.append(small)

                if len(batch_imgs) >= batch_size:
                    all_boxes.extend(
                        _extract_person_boxes_batch(model, batch_imgs, imgsz=imgsz, conf=conf, device=device)
                    )
                    batch_imgs.clear()

            if batch_imgs:
                all_boxes.extend(
                    _extract_person_boxes_batch(model, batch_imgs, imgsz=imgsz, conf=conf, device=device)
                )
                batch_imgs.clear()
        finally:
            cap.release()

        tmp_path = out_path.with_suffix(".pt.tmp")
        torch.save(all_boxes, tmp_path)
        tmp_path.replace(out_path)
        written += 1

    return written


def build_degraded_val_person_cache(
    cfg: dict,
    model,
    scenarios: Sequence[str] = ("low_light", "blur_occlusion", "extreme"),
    device: str = "cuda:0",
    batch_size: int = 40,
    imgsz: int = 256,
    conf: float = 0.15,
    overwrite: bool = False,
) -> Dict[str, int]:
    """Run YOLOv8n directly on deterministic degraded `dev-test` RGB clips (zero oracle leakage)."""
    seed = int(cfg.get("seed", 42))
    ds_cfg = cfg.get("dataset", {})
    root_dir = Path(ds_cfg.get("root_dir", "data/starss23"))
    mean = tuple(ds_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)))
    std = tuple(ds_cfg.get("imagenet_std", (0.229, 0.224, 0.225)))

    counts: Dict[str, int] = {}
    for mode in scenarios:
        out_dir = root_dir / "_cache" / "person_prior_boxes" / mode
        out_dir.mkdir(parents=True, exist_ok=True)

        # Explicitly keep use_person_prior=False while generating the degraded RGB inputs
        cfg_rgb = dict(cfg)
        cfg_rgb["dataset"] = dict(ds_cfg, use_person_prior=False)
        ds = SyncDataset(
            cfg=cfg_rgb,
            split="val",
            degradation_mode=mode,
            dummy_mode=False,
            deterministic_degradation=True,
            load_video=True,
            load_audio=False,
        )

        by_clip: Dict[str, List[int]] = {}
        for idx, entry in enumerate(ds.clips):
            by_clip.setdefault(entry["clip_id"], []).append(idx)

        written = 0
        for rec_idx, (clip_id, indices) in enumerate(
            tqdm(sorted(by_clip.items()), desc=f"YOLOv8n val [{mode}]")
        ):
            out_path = out_dir / f"{clip_id}_s{seed}.pt"
            if out_path.exists() and not overwrite:
                written += 1
                continue

            if rec_idx > 0 and rec_idx % 10 == 0:
                _thermal_guard()

            rec_map: Dict[int, List[torch.Tensor]] = {}
            pending_keys: List[int] = []
            pending_imgs: List[np.ndarray] = []

            for idx in indices:
                item = ds[idx]
                vid_01 = unnormalize_imagenet(item["video"][:, :3], mean, std)  # [20, 3, 224, 224]
                arr = (vid_01.permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255).astype(np.uint8)
                for f_i in range(arr.shape[0]):
                    pending_imgs.append(cv2.cvtColor(arr[f_i], cv2.COLOR_RGB2BGR))
                pending_keys.append(int(idx))

                if len(pending_imgs) >= batch_size:
                    boxes_all = _extract_person_boxes_batch(
                        model, pending_imgs, imgsz=imgsz, conf=conf, device=device
                    )
                    offset = 0
                    for k_idx in pending_keys:
                        rec_map[k_idx] = boxes_all[offset : offset + ds.num_frames]
                        offset += ds.num_frames
                    pending_imgs.clear()
                    pending_keys.clear()

            if pending_imgs:
                boxes_all = _extract_person_boxes_batch(
                    model, pending_imgs, imgsz=imgsz, conf=conf, device=device
                )
                offset = 0
                for k_idx in pending_keys:
                    rec_map[k_idx] = boxes_all[offset : offset + ds.num_frames]
                    offset += ds.num_frames
                pending_imgs.clear()
                pending_keys.clear()

            tmp_path = out_path.with_suffix(".pt.tmp")
            torch.save(rec_map, tmp_path)
            tmp_path.replace(out_path)
            written += 1

        counts[mode] = written
    return counts


def build_occlusion_sweep_val_person_cache(
    cfg: dict,
    model,
    ratios: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0),
    device: str = "cuda:0",
    batch_size: int = 64,
    imgsz: int = 256,
    conf: float = 0.15,
    overwrite: bool = False,
) -> Dict[str, int]:
    """Run YOLOv8n directly on pure occluded `dev-test` 224x224 clips (`occ_020..occ_100`) for zero-leakage sweeps."""
    deg_seed = int(cfg.get("degradation", {}).get("seed", cfg.get("seed", 42)))
    ds_cfg = cfg.get("dataset", {})
    root_dir = Path(ds_cfg.get("root_dir", "data/starss23"))
    mean = tuple(ds_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)))
    std = tuple(ds_cfg.get("imagenet_std", (0.229, 0.224, 0.225)))

    counts: Dict[str, int] = {}
    for ratio in ratios:
        r_f = float(ratio)
        if r_f <= 0.0:
            continue
        subdir = f"occ_{int(round(r_f * 100.0)):03d}"
        out_dir = root_dir / "_cache" / "person_prior_boxes" / subdir
        out_dir.mkdir(parents=True, exist_ok=True)

        cfg_rgb = dict(cfg)
        cfg_rgb["dataset"] = dict(ds_cfg, use_person_prior=False)
        ds = SyncDataset(
            cfg=cfg_rgb,
            split="val",
            degradation_mode="clean",
            occlusion_ratio=r_f,
            dummy_mode=False,
            deterministic_degradation=True,
            load_video=True,
            load_audio=False,
        )

        by_clip: Dict[str, List[int]] = {}
        for idx, entry in enumerate(ds.clips):
            by_clip.setdefault(entry["clip_id"], []).append(idx)

        written = 0
        for rec_idx, (clip_id, indices) in enumerate(
            tqdm(sorted(by_clip.items()), desc=f"YOLOv8n val [{subdir}]")
        ):
            out_path = out_dir / f"{clip_id}_s{deg_seed}.pt"
            if out_path.exists() and not overwrite:
                written += 1
                continue

            if rec_idx > 0 and rec_idx % 10 == 0:
                _thermal_guard()

            rec_map: Dict[int, List[torch.Tensor]] = {}
            pending_keys: List[int] = []
            pending_imgs: List[np.ndarray] = []

            for idx in indices:
                item = ds[idx]
                vid_01 = unnormalize_imagenet(item["video"][:, :3], mean, std)
                arr = (vid_01.permute(0, 2, 3, 1).numpy() * 255.0).clip(0, 255).astype(np.uint8)
                for f_i in range(arr.shape[0]):
                    pending_imgs.append(cv2.cvtColor(arr[f_i], cv2.COLOR_RGB2BGR))
                pending_keys.append(int(idx))

                if len(pending_imgs) >= batch_size:
                    boxes_all = _extract_person_boxes_batch(
                        model, pending_imgs, imgsz=imgsz, conf=conf, device=device
                    )
                    offset = 0
                    for k_idx in pending_keys:
                        rec_map[k_idx] = boxes_all[offset : offset + ds.num_frames]
                        offset += ds.num_frames
                    pending_imgs.clear()
                    pending_keys.clear()

            if pending_imgs:
                boxes_all = _extract_person_boxes_batch(
                    model, pending_imgs, imgsz=imgsz, conf=conf, device=device
                )
                offset = 0
                for k_idx in pending_keys:
                    rec_map[k_idx] = boxes_all[offset : offset + ds.num_frames]
                    offset += ds.num_frames
                pending_imgs.clear()
                pending_keys.clear()

            tmp_path = out_path.with_suffix(".pt.tmp")
            torch.save(rec_map, tmp_path)
            tmp_path.replace(out_path)
            written += 1

        counts[subdir] = written
    return counts


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build offline YOLOv8n Person Spatial Prior caches on D:.")
    parser.add_argument("--config", type=str, default="configs/dataset.yaml", help="Dataset config.")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="Ultralytics weights filename.")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--skip-degraded-val", action="store_true", help="Only build clean MP4 cache.")
    parser.add_argument("--occlusion-sweep", action="store_true", help="Also build pure occlusion sweep caches (occ_020..occ_100).")
    parser.add_argument("--only-occlusion-sweep", action="store_true", help="Only build pure occlusion sweep caches.")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild existing caches.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    with prevent_system_sleep():
        model = _load_yolo_model(args.weights)

        if not args.only_occlusion_sweep:
            n_clean = build_clean_mp4_person_cache(
                cfg=cfg,
                model=model,
                device=args.device,
                batch_size=args.batch_size,
                conf=args.conf,
                overwrite=args.overwrite,
            )
            print(f"[DONE] Clean YOLOv8n person box cache: {n_clean} recordings.")

            if not args.skip_degraded_val:
                deg_counts = build_degraded_val_person_cache(
                    cfg=cfg,
                    model=model,
                    device=args.device,
                    batch_size=max(20, args.batch_size),
                    conf=args.conf,
                    overwrite=args.overwrite,
                )
                print(f"[DONE] Degraded val YOLOv8n person box caches (zero leakage): {deg_counts}")

        if args.occlusion_sweep or args.only_occlusion_sweep:
            occ_counts = build_occlusion_sweep_val_person_cache(
                cfg=cfg,
                model=model,
                device=args.device,
                batch_size=max(40, args.batch_size),
                conf=args.conf,
                overwrite=args.overwrite,
            )
            print(f"[DONE] Pure occlusion-sweep YOLOv8n person box caches (zero leakage): {occ_counts}")


if __name__ == "__main__":
    main()
