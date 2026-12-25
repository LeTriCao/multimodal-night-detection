"""Synchronized STARSS23 Video + FOA Audio + 10Hz ACCDOA Label DataLoader.

Strictly enforces the PLAN.md Section 2 Interface Contract for T_clip = 2.0s (T_label = 20):
    - video:    FloatTensor [20, 3, 224, 224] (batched: [B, 20, 3, 224, 224])
    - audio:    FloatTensor [7, 100, 64]      (batched: [B, 7, 100, 64])
    - target:   FloatTensor [20, 3]           (batched: [B, 20, 3])
    - pixel_uv: FloatTensor [20, 2]           (batched: [B, 20, 2])
    - meta:     dict {clip_id, start_sec, degradation_mode}

Supports both real STARSS23 development files (`video_dev`, `foa_dev`, `metadata_dev`)
and physically-consistent `dummy_mode=True` synthesis for offline verification.
"""

from __future__ import annotations

import copy
import csv
import math
import random
import re
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from src.data.audio_features import (
    FOAFeatureExtractor,
    load_foa_wav,
    synthesize_directional_foa_clip,
)
from src.data.av_acs import apply_av_acs
from src.data.degradation import (
    DegradationTransform,
    normalize_imagenet,
    unnormalize_imagenet,
)
from src.data.person_prior import (
    compute_frame_diff_motion,
    render_person_prior_heatmap,
    synthesize_dummy_person_boxes,
)

try:
    import cv2
except ImportError:  # pragma: no cover - optional when only running dummy tests without cv2
    cv2 = None

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML configuration file and merge `dataset_config` if referenced."""
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    ds_cfg_ref = cfg.get("dataset_config")
    if ds_cfg_ref:
        ds_path = Path(ds_cfg_ref)
        if not ds_path.is_absolute() and not ds_path.exists():
            ds_path = config_path.parent / ds_path.name
        with ds_path.open("r", encoding="utf-8") as f:
            ds_cfg = yaml.safe_load(f) or {}
        cfg = _deep_merge(ds_cfg, cfg)
    return cfg


def az_el_to_accdoa(az_deg: float, el_deg: float) -> Tuple[float, float, float]:
    """Convert STARSS23 azimuth/elevation (degrees) to unit ACCDOA vector (x, y, z)."""
    az = math.radians(float(az_deg))
    el = math.radians(float(el_deg))
    x = math.cos(el) * math.cos(az)
    y = math.cos(el) * math.sin(az)
    z = math.sin(el)
    return (x, y, z)


def az_el_to_pixel_uv(az_deg: float, el_deg: float) -> Tuple[float, float]:
    """Project (azimuth, elevation) in degrees onto equirectangular UV in [0, 1]^2."""
    u = ((180.0 - float(az_deg)) / 360.0) % 1.0
    v = max(0.0, min(1.0, (90.0 - float(el_deg)) / 180.0))
    return (u, v)


def accdoa_to_az_el(vec: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert ACCDOA tensor [..., 3] to (azimuth_deg, elevation_deg)."""
    norm = torch.linalg.norm(vec, dim=-1).clamp(min=eps)
    x = vec[..., 0] / norm
    y = vec[..., 1] / norm
    z = (vec[..., 2] / norm).clamp(-1.0, 1.0)
    az_deg = torch.rad2deg(torch.atan2(y, x))
    el_deg = torch.rad2deg(torch.asin(z))
    return az_deg, el_deg


def parse_starss23_metadata(
    csv_path: Union[str, Path],
    person_class_ids: Sequence[int] = (0, 1, 2, 4, 6),
    class_priority: Sequence[int] = (0, 1, 4, 6, 2),
) -> Dict[int, Tuple[float, float]]:
    """Parse STARSS23 10Hz metadata CSV into `frame_idx -> (az_deg, el_deg)` for class Person.

    Handles both 5-column (DCASE2023) and 6-column (STARSS23 with distance) CSV formats.
    When multiple Person events overlap on the same frame, selects a single deterministic
    primary source by `class_priority` (speech > laughter > footsteps > clapping), then
    smallest `source_idx`, preserving unit ACCDOA length and exact `pixel_uv` targeting.
    """
    person_set = set(int(c) for c in person_class_ids)
    priority_rank = {int(c): i for i, c in enumerate(class_priority)}
    selected: Dict[int, Tuple[int, int, float, float]] = {}

    with Path(csv_path).open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 5:
                continue
            try:
                frame_idx = int(float(row[0].strip()))
                class_idx = int(float(row[1].strip()))
                source_idx = int(float(row[2].strip()))
                az_deg = float(row[3].strip())
                el_deg = float(row[4].strip())
            except ValueError:
                # Gracefully skip header row if present
                continue

            if class_idx not in person_set:
                continue

            rank = priority_rank.get(class_idx, len(priority_rank))
            prev = selected.get(frame_idx)
            if prev is None or (rank, source_idx) < (prev[0], prev[1]):
                selected[frame_idx] = (rank, source_idx, az_deg, el_deg)

    return {frame: (vals[2], vals[3]) for frame, vals in selected.items()}


def _get_wav_duration_sec(wav_path: Path) -> float:
    if sf is not None:
        info = sf.info(str(wav_path))
        return float(info.frames) / float(info.samplerate)
    with wave.open(str(wav_path), "rb") as wf:
        return float(wf.getnframes()) / float(wf.getframerate())


def _extract_video_clip(
    video_path: Path,
    start_sec: float,
    num_frames: int,
    video_fps: int,
    image_size: int,
    cap_cache: Optional["OrderedDict[Path, List[Any]]"] = None,
    max_open_caps: int = 4,
) -> torch.Tensor:
    """Decode `num_frames` RGB frames starting at `start_sec` into FloatTensor [T, 3, H, W] in [0, 1].

    Optionally reuses open `cv2.VideoCapture` handles via an LRU cache per worker to avoid
    re-opening MP4 containers on sequential clips during training/evaluation.
    """
    if cv2 is None:
        raise RuntimeError(
            "opencv-python (cv2) is required to read STARSS23 MP4 videos in non-dummy mode."
        )

    owns_cap = cap_cache is None
    if cap_cache is not None and video_path in cap_cache:
        entry = cap_cache[video_path]
        cap_cache.move_to_end(video_path)
        cap, src_fps, total_frames, cur_idx, cached_frame = entry
    else:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Failed to open video file: {video_path}")
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 1e-3:
            src_fps = 29.97
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cur_idx = 0
        cached_frame = None
        if cap_cache is not None:
            while len(cap_cache) >= max_open_caps:
                _, old_entry = cap_cache.popitem(last=False)
                old_entry[0].release()
            entry = [cap, src_fps, total_frames, cur_idx, cached_frame]
            cap_cache[video_path] = entry

    frames: List[np.ndarray] = []
    last_valid = np.zeros((image_size, image_size, 3), dtype=np.uint8)

    try:
        target_indices = [
            max(0, min(max(0, total_frames - 1), int(round((start_sec + k / float(video_fps)) * src_fps))))
            for k in range(num_frames)
        ]

        start_frame_idx = target_indices[0]
        # Only call cv2 seek when jumping backwards or far forward; otherwise step sequentially
        if start_frame_idx < cur_idx or (start_frame_idx - cur_idx) > 90:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame_idx)
            cur_idx = start_frame_idx
            cached_frame = None

        for target_idx in target_indices:
            if target_idx == cur_idx - 1 and cached_frame is not None:
                pass
            else:
                if target_idx < cur_idx:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                    cur_idx = target_idx
                    cached_frame = None

                while cur_idx <= target_idx:
                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        break
                    cached_frame = frame_bgr
                    cur_idx += 1

            if cached_frame is not None:
                rgb = cv2.cvtColor(cached_frame, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
                last_valid = resized
            frames.append(last_valid.copy())

        if cap_cache is not None and video_path in cap_cache:
            cap_cache[video_path][3] = cur_idx
            cap_cache[video_path][4] = cached_frame
    finally:
        if owns_cap:
            cap.release()

    arr = np.stack(frames, axis=0).astype(np.float32) / 255.0  # [T, H, W, 3]
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()  # [T, 3, H, W]


def _render_dummy_video_01(
    pixel_uv: torch.Tensor,
    image_size: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Render a clean synthetic indoor-like RGB clip [T, 3, H, W] in [0, 1] with a person blob at pixel_uv."""
    t_steps = pixel_uv.shape[0]
    ys = torch.linspace(0.0, 1.0, image_size, dtype=torch.float32).view(1, image_size, 1)
    xs = torch.linspace(0.0, 1.0, image_size, dtype=torch.float32).view(1, 1, image_size)

    # Mild textured background (horizon gradient + room wall tone)
    bg_tint = 0.25 + 0.20 * torch.rand((3, 1, 1), generator=generator)
    grad = 0.12 * (1.0 - ys) + 0.08 * torch.sin(2.0 * math.pi * xs)
    bg = (bg_tint + grad).clamp(0.05, 0.65)  # [3, H, W]

    person_color = torch.tensor([0.92, 0.78, 0.62], dtype=torch.float32).view(3, 1, 1)
    frames = []
    sigma_x = 0.055
    sigma_y = 0.11

    for t in range(t_steps):
        frame = bg.clone()
        u = float(pixel_uv[t, 0].item())
        v = float(pixel_uv[t, 1].item())
        if u >= 0.0 and v >= 0.0:
            # Periodic horizontal distance for 360-degree equirectangular continuity
            dx = torch.abs(xs - u)
            dx = torch.minimum(dx, 1.0 - dx)
            dy = ys - v
            blob = torch.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy / sigma_y) ** 2))  # [1, H, W]
            frame = frame * (1.0 - blob) + person_color * blob
        noise = torch.randn((3, image_size, image_size), generator=generator) * 0.015
        frames.append((frame + noise).clamp(0.0, 1.0))

    return torch.stack(frames, dim=0)  # [T, 3, H, W]


class SyncDataset(Dataset):
    """Synchronized multimodal dataset for STARSS23 (real or physically consistent dummy mode)."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        split: str = "train",
        degradation_mode: str = "clean",
        occlusion_ratio: Optional[float] = None,
        dummy_mode: Optional[bool] = None,
        deterministic_degradation: Optional[bool] = None,
        load_video: bool = True,
        load_audio: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        ds_cfg = cfg.get("dataset", cfg)
        self.split = str(split)
        self.degradation_mode = str(degradation_mode)
        self.occlusion_ratio = occlusion_ratio
        self.seed = int(cfg.get("seed", ds_cfg.get("seed", 42)))
        self.deg_seed = int(cfg.get("degradation", {}).get("seed", self.seed))
        self.load_video = bool(load_video)
        self.load_audio = bool(load_audio)
        self.use_av_acs = bool(ds_cfg.get("use_av_acs", False)) and (self.split == "train")
        self.use_person_prior = bool(ds_cfg.get("use_person_prior", False))
        self.strict_degraded_cache = bool(ds_cfg.get("strict_degraded_cache", True))
        self.internal_val_ratio = float(ds_cfg.get("internal_val_ratio", 0.0))

        self.dummy_mode = (
            bool(dummy_mode)
            if dummy_mode is not None
            else bool(ds_cfg.get("dummy_mode", False))
        )
        self.deterministic_degradation = (
            bool(deterministic_degradation)
            if deterministic_degradation is not None
            else (self.split != "train")
        )

        self.clip_duration_sec = float(ds_cfg.get("clip_duration_sec", 2.0))
        self.clip_hop_sec = float(
            ds_cfg.get("clip_hop_sec", 1.0) if self.split == "train" else self.clip_duration_sec
        )
        self.label_fps = int(ds_cfg.get("label_fps", 10))
        self.video_fps = int(ds_cfg.get("video_fps", 10))
        self.num_frames = int(round(self.clip_duration_sec * self.label_fps))
        self.image_size = int(ds_cfg.get("image_size", 224))
        self.imagenet_mean = tuple(ds_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)))
        self.imagenet_std = tuple(ds_cfg.get("imagenet_std", (0.229, 0.224, 0.225)))

        self.person_class_ids = tuple(int(c) for c in ds_cfg.get("person_class_ids", (0, 1, 2, 4, 6)))
        self.class_priority = tuple(int(c) for c in ds_cfg.get("class_priority", (0, 1, 4, 6, 2)))

        audio_cfg = cfg.get("audio", {})
        self.sample_rate = int(audio_cfg.get("sample_rate", 24000))
        self.n_channels = int(audio_cfg.get("n_channels", 4))

        self.audio_extractor = FOAFeatureExtractor.from_config(cfg)
        self.degradation = DegradationTransform(cfg)

        self.dummy_length = int(
            ds_cfg.get("dummy_num_train", 64)
            if self.split == "train"
            else ds_cfg.get("dummy_num_val", 32)
        )

        self.clips: List[Dict[str, Any]] = []
        self._metadata_cache: Dict[Path, Dict[int, Tuple[float, float]]] = {}
        self._video_cap_cache: "OrderedDict[Path, List[Any]]" = OrderedDict()
        self._foa_feat_cache: "OrderedDict[Path, torch.Tensor]" = OrderedDict()
        self._extreme_audio_cache: "OrderedDict[Path, Dict[int, torch.Tensor]]" = OrderedDict()
        self._person_prior_cache: "OrderedDict[Path, Any]" = OrderedDict()
        self._cache_root = Path(ds_cfg.get("root_dir", "data/starss23")) / "_cache"

        if not self.dummy_mode:
            self._index_starss23_clips(ds_cfg)

    def __getstate__(self) -> Dict[str, Any]:
        # Strip non-picklable OpenCV VideoCapture handles when spawning Windows DataLoader workers
        state = self.__dict__.copy()
        state["_video_cap_cache"] = OrderedDict()
        state["_foa_feat_cache"] = OrderedDict()
        state["_extreme_audio_cache"] = OrderedDict()
        state["_person_prior_cache"] = OrderedDict()
        return state

    def __del__(self) -> None:
        cache = getattr(self, "_video_cap_cache", None)
        if cache:
            for entry in cache.values():
                try:
                    entry[0].release()
                except Exception:
                    pass
            cache.clear()

    def _index_starss23_clips(self, ds_cfg: Dict[str, Any]) -> None:
        root_dir = Path(ds_cfg.get("root_dir", "data/starss23"))
        video_root = root_dir / ds_cfg.get("video_dir", "video_dev")
        audio_root = root_dir / ds_cfg.get("audio_dir", "foa_dev")
        meta_root = root_dir / ds_cfg.get("metadata_dir", "metadata_dev")

        use_internal_split = self.internal_val_ratio > 0.0 and self.split in ("train", "internal_val")
        prefixes = (
            ds_cfg.get("train_split_prefixes", ["dev-train"])
            if (self.split == "train" or use_internal_split)
            else ds_cfg.get("val_split_prefixes", ["dev-test"])
        )

        def _matches_prefix(path: Path) -> bool:
            rel_parts = [p.lower() for p in path.parts]
            return any(any(part.startswith(pref.lower()) for part in rel_parts) for pref in prefixes)

        required_dirs = [meta_root, audio_root]
        if self.load_video:
            required_dirs.append(video_root)
        missing_dirs = [d for d in required_dirs if not d.exists()]
        if missing_dirs:
            raise FileNotFoundError(
                f"Required STARSS23 directories missing under '{root_dir}': {missing_dirs}. "
                f"Run `python -m scripts.download_starss23` or set dummy_mode=True for offline testing."
            )

        video_map = (
            {
                p.stem: p
                for p in sorted(video_root.rglob("*.mp4"))
                if _matches_prefix(p.relative_to(video_root))
            }
            if video_root.exists()
            else {}
        )
        audio_map = {
            p.stem: p for p in sorted(audio_root.rglob("*.wav")) if _matches_prefix(p.relative_to(audio_root))
        }
        meta_map = {
            p.stem: p for p in sorted(meta_root.rglob("*.csv")) if _matches_prefix(p.relative_to(meta_root))
        }

        if self.load_video or video_map:
            common_ids = sorted(set(video_map) & set(audio_map) & set(meta_map))
        else:
            common_ids = sorted(set(audio_map) & set(meta_map))
        if not common_ids:
            raise RuntimeError(
                f"No matched STARSS23 recordings found for split='{self.split}' "
                f"(prefixes={prefixes}) under '{root_dir}'."
            )

        # Optional room-disjoint holdout from dev-train to keep dev-test unseen during model selection
        if use_internal_split:
            room_groups: Dict[str, List[str]] = {}
            for cid in common_ids:
                m = re.search(r"room\d+", cid.lower())
                room_key = m.group(0) if m else cid
                room_groups.setdefault(room_key, []).append(cid)

            sorted_rooms = sorted(room_groups.keys())
            n_val_rooms = max(1, int(round(len(sorted_rooms) * self.internal_val_ratio)))
            if len(sorted_rooms) > 1 and n_val_rooms < len(sorted_rooms):
                rng_split = random.Random(self.seed)
                shuffled_rooms = list(sorted_rooms)
                rng_split.shuffle(shuffled_rooms)
                val_rooms = set(shuffled_rooms[:n_val_rooms])
                if self.split == "internal_val":
                    common_ids = sorted(cid for r in val_rooms for cid in room_groups[r])
                else:
                    common_ids = sorted(cid for r in sorted_rooms if r not in val_rooms for cid in room_groups[r])

        def _resolve_seeded_file(folder: Path, cid: str) -> Optional[Path]:
            for s_try in (self.deg_seed, self.seed):
                cand = folder / f"{cid}_s{s_try}.pt"
                if cand.exists():
                    return cand
            return None

        deg_prior_subdir: Optional[str] = None
        if self.occlusion_ratio is not None and float(self.occlusion_ratio) > 0.0:
            pct = int(round(float(self.occlusion_ratio) * 100.0))
            if self.degradation_mode == "clean":
                deg_prior_subdir = f"occ_{pct:03d}"
            elif self.degradation_mode == "blur_occlusion":
                deg_prior_subdir = f"blur_occ_{pct:03d}"
        elif self.degradation_mode in ("low_light", "blur_occlusion", "extreme"):
            deg_prior_subdir = self.degradation_mode

        requires_strict_deg_prior = (
            self.load_video
            and self.use_person_prior
            and self.split == "val"
            and self.deterministic_degradation
            and deg_prior_subdir is not None
        )

        for clip_id in common_ids:
            wav_path = audio_map[clip_id]
            vid_path = video_map.get(clip_id)
            csv_path = meta_map[clip_id]
            foa_cache_path = self._cache_root / "foa_feats" / f"{clip_id}.pt"
            extreme_variant = "multimodal" if self.load_video else "audio_only"
            extreme_cache_path = _resolve_seeded_file(
                self._cache_root / "foa_feats_extreme" / extreme_variant, clip_id
            )
            jpack_path = self._cache_root / "video_224_10fps" / f"{clip_id}.jpack"
            clean_prior_path = self._cache_root / "person_prior_boxes" / "clean" / f"{clip_id}.pt"
            deg_prior_path = (
                _resolve_seeded_file(self._cache_root / "person_prior_boxes" / deg_prior_subdir, clip_id)
                if deg_prior_subdir is not None
                else None
            )
            if requires_strict_deg_prior and deg_prior_path is None and self.strict_degraded_cache:
                expected_p = (
                    self._cache_root
                    / "person_prior_boxes"
                    / str(deg_prior_subdir)
                    / f"{clip_id}_s{self.deg_seed}.pt"
                )
                raise FileNotFoundError(
                    f"Missing zero-leakage degraded YOLOv8n PersonPrior cache: '{expected_p}'. "
                    f"Run `python -m scripts.build_person_prior_cache --occlusion-sweep` or set "
                    f"`dataset.strict_degraded_cache: false`."
                )
            duration = _get_wav_duration_sec(wav_path)
            max_start = max(0.0, duration - self.clip_duration_sec)
            n_windows = int(math.floor(max_start / self.clip_hop_sec)) + 1
            for w_idx in range(n_windows):
                start_sec = round(w_idx * self.clip_hop_sec, 4)
                if start_sec + self.clip_duration_sec <= duration + 1e-3:
                    self.clips.append(
                        {
                            "clip_id": clip_id,
                            "start_sec": start_sec,
                            "video_path": vid_path,
                            "audio_path": wav_path,
                            "meta_path": csv_path,
                            "foa_cache_path": foa_cache_path if foa_cache_path.exists() else None,
                            "extreme_cache_path": extreme_cache_path,
                            "jpack_path": jpack_path if jpack_path.exists() else None,
                            "clean_prior_path": clean_prior_path if clean_prior_path.exists() else None,
                            "deg_prior_path": deg_prior_path,
                        }
                    )

    def _get_metadata(self, csv_path: Path) -> Dict[int, Tuple[float, float]]:
        if csv_path not in self._metadata_cache:
            self._metadata_cache[csv_path] = parse_starss23_metadata(
                csv_path,
                person_class_ids=self.person_class_ids,
                class_priority=self.class_priority,
            )
        return self._metadata_cache[csv_path]

    def __len__(self) -> int:
        return self.dummy_length if self.dummy_mode else len(self.clips)

    def _get_dummy_item(self, idx: int) -> Dict[str, Any]:
        split_offset = 0 if self.split == "train" else 100000
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed + split_offset + int(idx) * 131)

        target = torch.zeros((self.num_frames, 3), dtype=torch.float32)
        pixel_uv = torch.full((self.num_frames, 2), -1.0, dtype=torch.float32)

        # ~80% of clips contain a person over a contiguous active segment
        has_person = float(torch.rand(1, generator=gen).item()) < 0.80
        if has_person:
            seg_len = int(torch.randint(max(4, self.num_frames // 2), self.num_frames + 1, (1,), generator=gen).item())
            start_f = int(torch.randint(0, self.num_frames - seg_len + 1, (1,), generator=gen).item())
            az0 = float(-160.0 + 320.0 * torch.rand(1, generator=gen).item())
            el0 = float(-30.0 + 60.0 * torch.rand(1, generator=gen).item())
            az_vel = float(-1.5 + 3.0 * torch.rand(1, generator=gen).item())
            el_vel = float(-0.4 + 0.8 * torch.rand(1, generator=gen).item())

            for k in range(start_f, start_f + seg_len):
                step = k - start_f
                az = ((az0 + az_vel * step + 180.0) % 360.0) - 180.0
                el = max(-70.0, min(70.0, el0 + el_vel * step))
                x, y, z = az_el_to_accdoa(az, el)
                u, v = az_el_to_pixel_uv(az, el)
                target[k] = torch.tensor([x, y, z], dtype=torch.float32)
                pixel_uv[k] = torch.tensor([u, v], dtype=torch.float32)

        video_01 = _render_dummy_video_01(pixel_uv, self.image_size, generator=gen)
        video = normalize_imagenet(video_01, self.imagenet_mean, self.imagenet_std)
        if self.use_person_prior:
            dummy_boxes = synthesize_dummy_person_boxes(pixel_uv, generator=gen)
            prior_map = render_person_prior_heatmap(dummy_boxes, image_size=self.image_size)
            motion_map = compute_frame_diff_motion(video_01)
            video = torch.cat([video, prior_map, motion_map], dim=1)

        waveform = synthesize_directional_foa_clip(
            target_accdoa=target,
            sample_rate=self.sample_rate,
            clip_duration_sec=self.clip_duration_sec,
            generator=gen,
        )

        deg_sample_idx = idx if self.deterministic_degradation else None
        video, waveform, _ = self.degradation(
            video=video,
            audio=waveform,
            pixel_uv=pixel_uv,
            mode=self.degradation_mode,
            sample_idx=deg_sample_idx,
            occlusion_ratio=self.occlusion_ratio,
            raw_audio=True,
        )
        audio_feat = self.audio_extractor(waveform)

        if self.use_av_acs:
            video, audio_feat, target, pixel_uv, _ = apply_av_acs(
                video=video,
                audio=audio_feat,
                target=target,
                pixel_uv=pixel_uv,
            )

        return {
            "video": video,
            "audio": audio_feat,
            "target": target,
            "pixel_uv": pixel_uv,
            "meta": {
                "clip_id": f"dummy_{self.split}_{idx:05d}",
                "start_sec": float(idx * self.clip_hop_sec),
                "degradation_mode": self.degradation_mode,
            },
        }

    def _load_cached_foa_slice(self, cache_path: Path, start_sec: float) -> torch.Tensor:
        """Load `[7, target_frames, n_mels]` float32 slice from pre-cached full-recording tensor."""
        if cache_path in self._foa_feat_cache:
            full_feat = self._foa_feat_cache[cache_path]
            self._foa_feat_cache.move_to_end(cache_path)
        else:
            full_feat = torch.load(cache_path, map_location="cpu", weights_only=True)
            while len(self._foa_feat_cache) >= 32:
                self._foa_feat_cache.popitem(last=False)
            self._foa_feat_cache[cache_path] = full_feat

        t_req = self.audio_extractor.target_frames
        start_stft = int(round(start_sec * self.sample_rate / self.audio_extractor.hop_length))
        end_stft = start_stft + t_req
        sliced = full_feat[:, start_stft:end_stft, :].to(torch.float32)
        if sliced.shape[1] < t_req:
            sliced = torch.nn.functional.pad(sliced, (0, 0, 0, t_req - sliced.shape[1]))
        return sliced.contiguous()

    def _load_cached_extreme_audio(self, cache_path: Path, sample_idx: int) -> Optional[torch.Tensor]:
        """Load exact deterministic `extreme` [7, 100, 64] FOA tensor from per-recording cache."""
        if cache_path in self._extreme_audio_cache:
            rec_map = self._extreme_audio_cache[cache_path]
            self._extreme_audio_cache.move_to_end(cache_path)
        else:
            rec_map = torch.load(cache_path, map_location="cpu", weights_only=True)
            while len(self._extreme_audio_cache) >= 16:
                self._extreme_audio_cache.popitem(last=False)
            self._extreme_audio_cache[cache_path] = rec_map
        feat = rec_map.get(int(sample_idx))
        return feat.to(torch.float32).contiguous() if feat is not None else None

    def _load_person_prior_file(self, cache_path: Path) -> Any:
        """Load compact YOLOv8n person boxes file via small LRU cache (~100 KB/file)."""
        if cache_path in self._person_prior_cache:
            obj = self._person_prior_cache[cache_path]
            self._person_prior_cache.move_to_end(cache_path)
            return obj
        obj = torch.load(cache_path, map_location="cpu", weights_only=True)
        while len(self._person_prior_cache) >= 256:
            self._person_prior_cache.popitem(last=False)
        self._person_prior_cache[cache_path] = obj
        return obj

    def _build_clean_prior_map(self, entry: Dict[str, Any], start_frame: int) -> torch.Tensor:
        clean_path = entry.get("clean_prior_path")
        if clean_path is None:
            return torch.zeros((self.num_frames, 1, self.image_size, self.image_size), dtype=torch.float32)
        all_boxes = self._load_person_prior_file(clean_path)
        total = len(all_boxes)
        slice_boxes = [
            all_boxes[min(start_frame + k, total - 1)] if total > 0 else torch.zeros((0, 5), dtype=torch.float16)
            for k in range(self.num_frames)
        ]
        return render_person_prior_heatmap(slice_boxes, image_size=self.image_size)

    def _build_degraded_prior_map(self, entry: Dict[str, Any], sample_idx: int) -> Optional[torch.Tensor]:
        deg_path = entry.get("deg_prior_path")
        if deg_path is None:
            return None
        rec_map = self._load_person_prior_file(deg_path)
        boxes_20 = rec_map.get(int(sample_idx))
        if boxes_20 is None:
            return None
        return render_person_prior_heatmap(boxes_20, image_size=self.image_size)

    def _get_real_item(self, idx: int) -> Dict[str, Any]:
        entry = self.clips[idx]
        start_sec = float(entry["start_sec"])
        start_frame = int(round(start_sec * self.label_fps))

        frame_labels = self._get_metadata(entry["meta_path"])
        target = torch.zeros((self.num_frames, 3), dtype=torch.float32)
        pixel_uv = torch.full((self.num_frames, 2), -1.0, dtype=torch.float32)

        for k in range(self.num_frames):
            f_idx = start_frame + k
            if f_idx in frame_labels:
                az_deg, el_deg = frame_labels[f_idx]
                x, y, z = az_el_to_accdoa(az_deg, el_deg)
                u, v = az_el_to_pixel_uv(az_deg, el_deg)
                target[k] = torch.tensor([x, y, z], dtype=torch.float32)
                pixel_uv[k] = torch.tensor([u, v], dtype=torch.float32)

        deg_sample_idx = idx if self.deterministic_degradation else None
        if self.load_video:
            jpack_path = entry.get("jpack_path")
            if jpack_path is not None:
                from scripts.prepare_fast_cache import read_jpack_clip

                video_01 = read_jpack_clip(
                    jpack_path=jpack_path,
                    start_frame=start_frame,
                    num_frames=self.num_frames,
                    image_size=self.image_size,
                )
            else:
                video_01 = _extract_video_clip(
                    video_path=entry["video_path"],
                    start_sec=start_sec,
                    num_frames=self.num_frames,
                    video_fps=self.video_fps,
                    image_size=self.image_size,
                    cap_cache=self._video_cap_cache,
                )
            is_occ_sweep = (
                self.occlusion_ratio is not None
                and float(self.occlusion_ratio) > 0.0
                and self.degradation_mode in ("clean", "blur_occlusion")
            )
            use_deg_prior_cache = (
                self.use_person_prior
                and self.split == "val"
                and self.deterministic_degradation
                and (
                    (self.occlusion_ratio is None and self.degradation_mode in ("low_light", "blur_occlusion", "extreme"))
                    or is_occ_sweep
                )
                and entry.get("deg_prior_path") is not None
            )
            if self.use_person_prior and not use_deg_prior_cache:
                out_5ch = torch.empty(
                    (self.num_frames, 5, self.image_size, self.image_size), dtype=torch.float32
                )
                out_5ch[:, :3] = normalize_imagenet(video_01, self.imagenet_mean, self.imagenet_std)
                out_5ch[:, 3:4] = self._build_clean_prior_map(entry, start_frame)
                out_5ch[:, 4:5] = compute_frame_diff_motion(video_01)
                video = out_5ch
            else:
                video = normalize_imagenet(video_01, self.imagenet_mean, self.imagenet_std)
        else:
            # Lightweight placeholder avoids copying ~12 MB of unused zeros/clip over IPC for audio_only
            video = torch.zeros((1,), dtype=torch.float32)
            use_deg_prior_cache = False

        use_foa_cache = (
            self.load_audio
            and entry.get("foa_cache_path") is not None
            and self.degradation_mode != "extreme"
        )
        cached_extreme_feat: Optional[torch.Tensor] = None
        if (
            self.load_audio
            and self.degradation_mode == "extreme"
            and self.split == "val"
            and self.deterministic_degradation
            and self.occlusion_ratio is None
            and entry.get("extreme_cache_path") is not None
        ):
            cached_extreme_feat = self._load_cached_extreme_audio(entry["extreme_cache_path"], idx)

        if use_foa_cache:
            audio_feat = self._load_cached_foa_slice(entry["foa_cache_path"], start_sec)
            has_occ = self.occlusion_ratio is not None and float(self.occlusion_ratio) > 0.0
            if self.load_video and (self.degradation_mode != "clean" or has_occ):
                video, audio_feat, _ = self.degradation(
                    video=video,
                    audio=audio_feat,
                    pixel_uv=pixel_uv,
                    mode=self.degradation_mode,
                    sample_idx=deg_sample_idx,
                    occlusion_ratio=self.occlusion_ratio,
                    raw_audio=False,
                )
        elif cached_extreme_feat is not None:
            audio_feat = cached_extreme_feat
            if self.load_video:
                # Audio already pre-cached with exact RNG; run identical deterministic visual degradation
                video, _, _ = self.degradation(
                    video=video,
                    audio=torch.zeros((1,), dtype=torch.float32),
                    pixel_uv=pixel_uv,
                    mode="extreme",
                    sample_idx=deg_sample_idx,
                    occlusion_ratio=self.occlusion_ratio,
                    raw_audio=False,
                )
        else:
            if self.load_audio:
                waveform = load_foa_wav(
                    wav_path=entry["audio_path"],
                    start_sec=start_sec,
                    duration_sec=self.clip_duration_sec,
                    target_sr=self.sample_rate,
                    n_channels=self.n_channels,
                )
            else:
                waveform = torch.zeros(
                    (self.n_channels, int(round(self.clip_duration_sec * self.sample_rate))),
                    dtype=torch.float32,
                )

            if self.load_video or (self.load_audio and self.degradation_mode == "extreme"):
                if self.load_video:
                    video, waveform, _ = self.degradation(
                        video=video,
                        audio=waveform,
                        pixel_uv=pixel_uv,
                        mode=self.degradation_mode,
                        sample_idx=deg_sample_idx,
                        occlusion_ratio=self.occlusion_ratio,
                        raw_audio=True,
                    )
                elif self.load_audio and self.degradation_mode == "extreme":
                    rng = self.degradation._make_generator(mode="extreme", sample_idx=deg_sample_idx)
                    waveform, _ = self.degradation.apply_audio_waveform_noise(waveform, rng)

            if self.load_audio:
                audio_feat = self.audio_extractor(waveform)
            else:
                audio_feat = torch.zeros((1,), dtype=torch.float32)

        if self.load_video and use_deg_prior_cache:
            # Zero-leakage degraded-frame YOLOv8n boxes + motion recomputed from actual degraded RGB
            deg_prior = self._build_degraded_prior_map(entry, idx)
            if deg_prior is None:
                deg_prior = torch.zeros(
                    (self.num_frames, 1, self.image_size, self.image_size), dtype=torch.float32
                )
            deg_rgb_01 = unnormalize_imagenet(video[:, :3], self.imagenet_mean, self.imagenet_std)
            deg_motion = compute_frame_diff_motion(deg_rgb_01)
            video = torch.cat([video[:, :3], deg_prior, deg_motion], dim=1)

        if self.use_av_acs:
            video, audio_feat, target, pixel_uv, _ = apply_av_acs(
                video=video,
                audio=audio_feat,
                target=target,
                pixel_uv=pixel_uv,
            )

        return {
            "video": video,
            "audio": audio_feat,
            "target": target,
            "pixel_uv": pixel_uv,
            "meta": {
                "clip_id": entry["clip_id"],
                "start_sec": start_sec,
                "degradation_mode": self.degradation_mode,
            },
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.dummy_mode:
            return self._get_dummy_item(idx)
        return self._get_real_item(idx)


def _seed_worker(worker_id: int) -> None:
    """Deterministic worker seeding for Windows `spawn` DataLoader reproducibility (incl. AV-ACS)."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def build_dataloaders(
    cfg: Dict[str, Any],
    dummy_mode: Optional[bool] = None,
    train_degradation: Optional[str] = None,
    val_degradation: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader]:
    """Create synchronized train and validation DataLoaders from config."""
    train_cfg = cfg.get("training", {})
    batch_size = int(train_cfg.get("batch_size", 8))
    num_workers = int(train_cfg.get("num_workers", 0))
    use_dummy = dummy_mode if dummy_mode is not None else bool(cfg.get("dataset", {}).get("dummy_mode", False))
    if use_dummy:
        # Keep dummy mode lightweight & Windows-friendly without spawn overhead
        num_workers = 0

    model_type = str(cfg.get("model", {}).get("type", "gated_fusion"))
    load_video = model_type != "audio_only"
    load_audio = model_type != "video_only"

    internal_val_ratio = float(cfg.get("dataset", {}).get("internal_val_ratio", 0.0))
    val_split = "internal_val" if (not use_dummy and internal_val_ratio > 0.0) else "val"

    train_ds = SyncDataset(
        cfg=cfg,
        split="train",
        degradation_mode=train_degradation or str(train_cfg.get("train_degradation", "clean")),
        dummy_mode=use_dummy,
        deterministic_degradation=False,
        load_video=load_video,
        load_audio=load_audio,
    )
    val_ds = SyncDataset(
        cfg=cfg,
        split=val_split,
        degradation_mode=val_degradation or str(train_cfg.get("val_degradation", "clean")),
        dummy_mode=use_dummy,
        deterministic_degradation=True,
        load_video=load_video,
        load_audio=load_audio,
    )

    seed = int(cfg.get("seed", 42))
    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        pin_memory=False,
        persistent_workers=False,
        drop_last=False,
        generator=g,
    )
    eval_workers = 0 if use_dummy else int(cfg.get("evaluation", {}).get("num_workers", 0))
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.get("evaluation", {}).get("batch_size", batch_size)),
        shuffle=False,
        num_workers=eval_workers,
        pin_memory=False,
        persistent_workers=False,
        drop_last=False,
    )
    return train_loader, val_loader
