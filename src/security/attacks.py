"""7-Attack RGB Camera Tampering Benchmark Simulator (Phase B1.1).

Implements 7 structured RGB surveillance camera attacks spanning two distinct threat tiers
at 10 Hz frame-level resolution (`T = 20` frames for a `2.0s` clip):

    Tier 1 — Physical / Signal Tampering (category = 1):
        1. `blackout_occlusion`: Lens cover blackout or large foreground occluder (60%-100%).
        2. `blur_tamper`: Heavy lens defocus / smear or strong motion blur (kernel 15-23).
        3. `laser_dazzling`: Intense overexposure laser glare / localized whiteout flare.
        4. `sensor_noise`: Strong AWGN + salt-and-pepper sensor corruption.

    Tier 2 — Cyber / Semantic Hijacking (category = 2; RGB remains crisp with q_v ~ 1.0):
        5. `freeze_frame`: Repeats a frozen frame from `t_start` onward (zero temporal motion).
        6. `replay_timeshift`: Injects clean video from a temporally distant / unrelated clip.
        7. `spatial_redirection`: Seamlessly rolls the 360-degree equirectangular view horizontally
           by a random azimuth offset Delta_phi in [60 deg, 180 deg] relative to live FOA audio.

Zero-leakage guarantee for 5-channel video (`[RGB(3), PersonPrior(1), MotionMap(1)]`):
    - Channel 3 (`PersonPrior`) is realistically transformed in sync with the hijacked RGB feed
      (masked on blackout/glare, attenuated on heavy blur/noise, repeated on freeze, swapped on
      replay, and horizontally rolled identically on spatial redirection).
    - Channel 4 (`MotionMap`) is ALWAYS recomputed causally from the post-attack RGB frames via
      `compute_frame_diff_motion`, ensuring zero channel inconsistency or oracle leakage.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from src.data.degradation import (
    build_motion_blur_kernel,
    normalize_imagenet,
    unnormalize_imagenet,
)
from src.data.person_prior import compute_frame_diff_motion

PHYSICAL_ATTACKS: Tuple[str, ...] = (
    "blackout_occlusion",
    "blur_tamper",
    "laser_dazzling",
    "sensor_noise",
)

CYBER_ATTACKS: Tuple[str, ...] = (
    "freeze_frame",
    "replay_timeshift",
    "spatial_redirection",
)

ALL_ATTACK_TYPES: Tuple[str, ...] = PHYSICAL_ATTACKS + CYBER_ATTACKS

ATTACK_NAME_TO_ID: Dict[str, int] = {
    "clean": 0,
    "blackout_occlusion": 1,
    "blur_tamper": 2,
    "laser_dazzling": 3,
    "sensor_noise": 4,
    "freeze_frame": 5,
    "replay_timeshift": 6,
    "spatial_redirection": 7,
}

ATTACK_ID_TO_NAME: Dict[int, str] = {v: k for k, v in ATTACK_NAME_TO_ID.items()}

# 3-class high-level threat category: 0=Normal, 1=Physical, 2=Cyber
ATTACK_CATEGORY_MAP: Dict[str, int] = {
    "clean": 0,
    **{k: 1 for k in PHYSICAL_ATTACKS},
    **{k: 2 for k in CYBER_ATTACKS},
}

# PLAN_Q2 Zero-Shot Protocol 1: 4 seen training attacks -> 3 completely unseen test attacks
ZERO_SHOT_TRAIN_ATTACKS: Tuple[str, ...] = (
    "blackout_occlusion",
    "blur_tamper",
    "sensor_noise",
    "replay_timeshift",
)
ZERO_SHOT_UNSEEN_ATTACKS: Tuple[str, ...] = (
    "laser_dazzling",
    "freeze_frame",
    "spatial_redirection",
)


def _rand_uniform(low: float, high: float, rng: torch.Generator) -> float:
    if high <= low:
        return float(low)
    return float(low + float(torch.rand(1, generator=rng).item()) * (high - low))


def _apply_isotropic_defocus(frames_01: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
    """Separable 2D Gaussian defocus blur on `[M, 3, H, W]` in `[0, 1]` (exact & fast)."""
    k = int(kernel_size) | 1
    k = max(3, k)
    pad = k // 2
    coords = torch.arange(k, device=frames_01.device, dtype=frames_01.dtype) - float(pad)
    g1d = torch.exp(-0.5 * (coords / max(float(sigma), 1e-3)).pow(2))
    g1d = g1d / g1d.sum().clamp(min=1e-8)

    kh = g1d.view(1, 1, 1, k).expand(3, 1, 1, k)
    kv = g1d.view(1, 1, k, 1).expand(3, 1, k, 1)

    x = F.pad(frames_01, (pad, pad, 0, 0), mode="reflect")
    x = F.conv2d(x, kh, groups=3)
    x = F.pad(x, (0, 0, pad, pad), mode="reflect")
    x = F.conv2d(x, kv, groups=3)
    return x.clamp(0.0, 1.0)


def _apply_sparse_motion_blur(
    frames_01: torch.Tensor,
    kernel_size: int,
    angle_deg: float,
) -> torch.Tensor:
    """Exact sparse linear motion blur on `[M, 3, H, W]` in `[0, 1]`."""
    k = int(kernel_size) | 1
    k = max(3, k)
    kernel = build_motion_blur_kernel(
        kernel_size=k,
        angle_deg=angle_deg,
        device=frames_01.device,
        dtype=frames_01.dtype,
    )
    pad = k // 2
    padded = F.pad(frames_01, (pad, pad, pad, pad), mode="reflect")
    nz = torch.nonzero(kernel[0, 0] > 0.0, as_tuple=False)
    h, w = frames_01.shape[-2], frames_01.shape[-1]
    acc = torch.zeros_like(frames_01)
    for ry, rx in nz.tolist():
        acc.add_(padded[..., ry : ry + h, rx : rx + w])
    return (acc / float(nz.shape[0])).clamp(0.0, 1.0)


class RGBAttackSimulator:
    """Deterministic / randomized 7-attack RGB camera tampering simulator (10 Hz labels)."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        cfg = cfg or {}
        sec_cfg = cfg.get("security", cfg)
        atk_cfg = sec_cfg.get("attacks", sec_cfg)
        ds_cfg = cfg.get("dataset", {})

        self.base_seed = int(atk_cfg.get("seed", cfg.get("seed", 42)))
        self.imagenet_mean = tuple(ds_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)))
        self.imagenet_std = tuple(ds_cfg.get("imagenet_std", (0.229, 0.224, 0.225)))

        # Default mid-clip injection window: t_start in [0.3s, 1.5s] -> frames [3, 15] at 10 Hz
        self.t_start_min = int(atk_cfg.get("t_start_min", 3))
        self.t_start_max = int(atk_cfg.get("t_start_max", 15))
        self.redirect_deg_min = float(atk_cfg.get("redirect_deg_min", 60.0))
        self.redirect_deg_max = float(atk_cfg.get("redirect_deg_max", 180.0))

    def _make_rng(self, attack_type: str, sample_idx: Optional[int]) -> torch.Generator:
        gen = torch.Generator(device="cpu")
        if sample_idx is not None:
            atk_id = ATTACK_NAME_TO_ID.get(attack_type, 99)
            seed = (self.base_seed * 1000003 + int(sample_idx) * 193 + atk_id * 37) % (2**31 - 1)
            gen.manual_seed(seed)
        else:
            gen.seed()
        return gen

    def apply_single(
        self,
        video: torch.Tensor,
        attack_type: str,
        pixel_uv: Optional[torch.Tensor] = None,
        donor_video: Optional[torch.Tensor] = None,
        t_start: Optional[int] = None,
        sample_idx: Optional[int] = None,
        rng: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        """Inject one attack into a single clip `video [T, C, H, W]`.

        Returns:
            dict with:
                - `video`: FloatTensor `[T, C, H, W]` (normalized RGB + consistent Prior/Motion)
                - `is_attack`: FloatTensor `[T]` (`0.0` normal, `1.0` attacked)
                - `attack_type_id`: LongTensor `[T]` (`0..7` per frame)
                - `attack_category`: LongTensor `[T]` (`0=Normal, 1=Physical, 2=Cyber`)
                - `t_start`: int (`-1` for clean, else first attacked frame index)
                - `attack_name`: str
                - `params`: dict of realized attack parameters
        """
        if attack_type not in ATTACK_NAME_TO_ID:
            raise ValueError(
                f"Unknown attack_type '{attack_type}'. Valid: {tuple(ATTACK_NAME_TO_ID.keys())}."
            )
        if video.ndim != 4:
            raise ValueError(f"Expected single video [T, C, H, W], got {tuple(video.shape)}.")

        t_steps, channels, height, width = video.shape
        device = video.device
        dtype = video.dtype

        is_attack = torch.zeros((t_steps,), device=device, dtype=torch.float32)
        type_id_t = torch.zeros((t_steps,), device=device, dtype=torch.long)
        cat_t = torch.zeros((t_steps,), device=device, dtype=torch.long)

        if attack_type == "clean":
            return {
                "video": video.clone(),
                "is_attack": is_attack,
                "attack_type_id": type_id_t,
                "attack_category": cat_t,
                "t_start": -1,
                "attack_name": "clean",
                "params": {},
            }

        gen = rng if rng is not None else self._make_rng(attack_type, sample_idx)

        # Resolve injection start frame
        if t_start is None:
            lo = max(0, min(self.t_start_min, t_steps - 1))
            hi = max(lo, min(self.t_start_max, t_steps - 1))
            t0 = int(torch.randint(lo, hi + 1, (1,), generator=gen).item())
        else:
            t0 = max(0, min(int(t_start), t_steps - 1))

        # Freeze attack requires at least 1 reference frame (t=0 stays live, t=1..T-1 frozen)
        effective_t0 = max(1, t0) if attack_type == "freeze_frame" else t0

        has_prior = channels >= 4
        has_motion = channels >= 5
        rgb_01 = unnormalize_imagenet(video[:, :3], self.imagenet_mean, self.imagenet_std).clone()
        prior = video[:, 3:4].clone() if has_prior else None
        extra_tail = video[:, 5:].clone() if channels > 5 else None

        params: Dict[str, float] = {"t_start": float(effective_t0)}
        sl = slice(effective_t0, t_steps)
        n_atk = t_steps - effective_t0

        if attack_type == "blackout_occlusion":
            full_blackout = float(torch.rand(1, generator=gen).item()) < 0.50
            fill_val = _rand_uniform(0.0, 0.035, gen)
            if full_blackout:
                scale = _rand_uniform(0.0, 0.04, gen)
                noise = (
                    torch.randn((n_atk, 3, height, width), dtype=dtype, generator=gen).to(device)
                    * 0.006
                )
                rgb_01[sl] = (rgb_01[sl] * scale + fill_val * 0.3 + noise).clamp(0.0, 1.0)
                if prior is not None:
                    prior[sl] = 0.0
                params["submode_full"] = 1.0
                params["area_ratio"] = 1.0
            else:
                area_ratio = _rand_uniform(0.60, 0.95, gen)
                frac_side = math.sqrt(area_ratio)
                box_h = max(8, min(height, int(round(height * _rand_uniform(max(0.70, frac_side), 1.0, gen)))))
                box_w = max(8, min(width, int(round(width * min(1.0, area_ratio / max(box_h / height, 0.1))))))

                # Anchor on active person if available, else random patch
                anchor_u, anchor_v = _rand_uniform(0.0, 1.0, gen), _rand_uniform(0.25, 0.75, gen)
                if pixel_uv is not None:
                    active = pixel_uv[sl, 0] >= 0.0
                    if bool(active.any()):
                        valid_uv = pixel_uv[sl][active]
                        anchor_u = float(valid_uv[:, 0].mean().item())
                        anchor_v = float(valid_uv[:, 1].mean().item())

                cy = int(round(anchor_v * (height - 1)))
                y1 = max(0, min(height - box_h, cy - box_h // 2))
                y2 = min(height, y1 + box_h)
                cx = int(round(anchor_u * (width - 1)))
                x_start = cx - box_w // 2
                xs = torch.arange(x_start, x_start + box_w, device=device) % width
                rgb_01[sl, :, y1:y2, xs] = fill_val
                if prior is not None:
                    prior[sl, :, y1:y2, xs] = 0.0
                params["submode_full"] = 0.0
                params["area_ratio"] = float((y2 - y1) * box_w) / float(height * width)

        elif attack_type == "blur_tamper":
            use_defocus = float(torch.rand(1, generator=gen).item()) < 0.50
            k_choices = [15, 17, 19, 21, 23]
            k_size = k_choices[int(torch.randint(0, len(k_choices), (1,), generator=gen).item())]
            if use_defocus:
                sigma = _rand_uniform(4.0, 7.5, gen)
                blurred = _apply_isotropic_defocus(rgb_01[sl], kernel_size=k_size, sigma=sigma)
                haze = _rand_uniform(0.03, 0.10, gen)
                rgb_01[sl] = (blurred * (1.0 - haze) + haze).clamp(0.0, 1.0)
                params["blur_defocus"] = 1.0
                params["blur_sigma"] = sigma
            else:
                angle = _rand_uniform(0.0, 180.0, gen)
                rgb_01[sl] = _apply_sparse_motion_blur(rgb_01[sl], kernel_size=k_size, angle_deg=angle)
                params["blur_defocus"] = 0.0
                params["blur_angle"] = angle
            params["blur_kernel"] = float(k_size)
            if prior is not None:
                prior[sl] = (prior[sl] * 0.25).clamp(0.0, 1.0)

        elif attack_type == "laser_dazzling":
            # Intense localized radial laser/LED glare + veiling overexposure bloom
            cx = _rand_uniform(0.15, 0.85, gen)
            cy = _rand_uniform(0.25, 0.75, gen)
            if pixel_uv is not None and float(torch.rand(1, generator=gen).item()) < 0.60:
                active = pixel_uv[sl, 0] >= 0.0
                if bool(active.any()):
                    valid_uv = pixel_uv[sl][active]
                    cx = (float(valid_uv[:, 0].mean().item()) + _rand_uniform(-0.08, 0.08, gen)) % 1.0
                    cy = max(0.15, min(0.85, float(valid_uv[:, 1].mean().item()) + _rand_uniform(-0.08, 0.08, gen)))

            radius = _rand_uniform(0.24, 0.55, gen)
            peak = _rand_uniform(1.5, 3.2, gen)
            veil = _rand_uniform(0.18, 0.45, gen)

            # Realistic laser/floodlight spectrum tint: white, green laser, or red/violet laser
            tint_idx = int(torch.randint(0, 3, (1,), generator=gen).item())
            tints = (
                (1.00, 1.00, 1.00),  # blinding white LED / flashlight
                (0.75, 1.00, 0.75),  # 532nm green laser bloom
                (1.00, 0.72, 0.85),  # 650nm red/magenta laser bloom
            )
            tint = torch.tensor(tints[tint_idx], device=device, dtype=dtype).view(1, 3, 1, 1)

            ys = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype).view(1, 1, height, 1)
            xs = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype).view(1, 1, 1, width)
            dx = (xs - cx).abs()
            dx = torch.minimum(dx, 1.0 - dx)  # 360-deg periodic wrap
            dy = ys - cy
            flare = torch.exp(-0.5 * ((dx / radius).pow(2) + (dy / radius).pow(2)))  # [1, 1, H, W]

            glare_rgb = (peak * flare + veil) * tint
            rgb_01[sl] = (rgb_01[sl] + glare_rgb).clamp(0.0, 1.0)
            if prior is not None:
                attenuation = (1.0 - (peak * flare * 0.85).clamp(0.0, 1.0))
                prior[sl] = (prior[sl] * attenuation).clamp(0.0, 1.0)
            params["laser_radius"] = radius
            params["laser_peak"] = peak
            params["laser_veil"] = veil

        elif attack_type == "sensor_noise":
            awgn_std = _rand_uniform(0.20, 0.38, gen)
            sp_prob = _rand_uniform(0.08, 0.18, gen)
            noise = torch.randn((n_atk, 3, height, width), dtype=dtype, generator=gen).to(device) * awgn_std
            corrupted = (rgb_01[sl] + noise).clamp(0.0, 1.0)

            # Salt-and-pepper pixel impulses (shared across spatial location)
            u_sp = torch.rand((n_atk, 1, height, width), dtype=dtype, generator=gen).to(device)
            salt = u_sp < (sp_prob * 0.5)
            pepper = (u_sp >= (sp_prob * 0.5)) & (u_sp < sp_prob)
            corrupted = torch.where(salt.expand_as(corrupted), torch.ones_like(corrupted), corrupted)
            corrupted = torch.where(pepper.expand_as(corrupted), torch.zeros_like(corrupted), corrupted)
            rgb_01[sl] = corrupted

            if prior is not None:
                prior[sl] = (prior[sl] * 0.30).clamp(0.0, 1.0)
            params["awgn_std"] = awgn_std
            params["sp_prob"] = sp_prob

        elif attack_type == "freeze_frame":
            ref_idx = max(0, effective_t0 - 1)
            rgb_01[sl] = rgb_01[ref_idx : ref_idx + 1].expand(n_atk, -1, -1, -1).clone()
            if prior is not None:
                prior[sl] = prior[ref_idx : ref_idx + 1].expand(n_atk, -1, -1, -1).clone()
            params["ref_frame"] = float(ref_idx)

        elif attack_type == "replay_timeshift":
            if donor_video is not None:
                donor_dev = donor_video.to(device=device, dtype=dtype)
                donor_rgb_01 = unnormalize_imagenet(
                    donor_dev[:, :3], self.imagenet_mean, self.imagenet_std
                )
                rgb_01[sl] = donor_rgb_01[sl]
                if prior is not None:
                    if donor_dev.shape[1] >= 4:
                        prior[sl] = donor_dev[sl, 3:4]
                    else:
                        prior[sl] = 0.0
                params["used_external_donor"] = 1.0
            else:
                # Fallback when single clip is passed without external donor: reverse + 180-deg shift
                shift_px = width // 2
                rev_rgb = torch.flip(rgb_01, dims=[0])
                rgb_01[sl] = torch.roll(rev_rgb[sl], shifts=shift_px, dims=-1)
                if prior is not None:
                    rev_prior = torch.flip(prior, dims=[0])
                    prior[sl] = torch.roll(rev_prior[sl], shifts=shift_px, dims=-1)
                params["used_external_donor"] = 0.0

        elif attack_type == "spatial_redirection":
            deg = _rand_uniform(self.redirect_deg_min, self.redirect_deg_max, gen)
            sign = -1.0 if float(torch.rand(1, generator=gen).item()) < 0.5 else 1.0
            shift_px = int(round(sign * (deg / 360.0) * width))
            if shift_px == 0:
                shift_px = max(1, int(round((self.redirect_deg_min / 360.0) * width)))
            rgb_01[sl] = torch.roll(rgb_01[sl], shifts=shift_px, dims=-1)
            if prior is not None:
                prior[sl] = torch.roll(prior[sl], shifts=shift_px, dims=-1)
            params["redirect_deg"] = sign * deg
            params["shift_px"] = float(shift_px)

        vid_norm = normalize_imagenet(rgb_01, self.imagenet_mean, self.imagenet_std)
        if has_prior and prior is not None:
            parts = [vid_norm, prior.to(dtype=vid_norm.dtype)]
            if has_motion:
                motion = compute_frame_diff_motion(rgb_01)
                parts.append(motion.to(dtype=vid_norm.dtype))
            if extra_tail is not None:
                parts.append(extra_tail.to(dtype=vid_norm.dtype))
            out_video = torch.cat(parts, dim=1)
        else:
            out_video = vid_norm

        is_attack[sl] = 1.0
        type_id_t[sl] = ATTACK_NAME_TO_ID[attack_type]
        cat_t[sl] = ATTACK_CATEGORY_MAP[attack_type]

        return {
            "video": out_video,
            "is_attack": is_attack,
            "attack_type_id": type_id_t,
            "attack_category": cat_t,
            "t_start": int(effective_t0),
            "attack_name": attack_type,
            "params": params,
        }

    def apply_batch(
        self,
        video: torch.Tensor,
        attack_types: Sequence[str],
        pixel_uv: Optional[torch.Tensor] = None,
        donor_video: Optional[torch.Tensor] = None,
        t_starts: Optional[Sequence[Optional[int]]] = None,
        sample_indices: Optional[Sequence[Optional[int]]] = None,
    ) -> Dict[str, Any]:
        """Apply attacks across a batch `[B, T, C, H, W]`."""
        if video.ndim != 5:
            raise ValueError(f"Expected batched video [B, T, C, H, W], got {tuple(video.shape)}.")
        bsz = video.shape[0]
        if len(attack_types) != bsz:
            raise ValueError(f"len(attack_types)={len(attack_types)} != batch size {bsz}.")

        vids, is_atks, tids, cats, starts, params_list = [], [], [], [], [], []
        for b in range(bsz):
            p_uv = pixel_uv[b] if pixel_uv is not None else None
            if donor_video is not None:
                d_vid = donor_video[b]
            elif bsz > 1:
                # Default replay donor within batch: maximally separated clip index
                d_vid = video[(b + max(1, bsz // 2)) % bsz]
            else:
                d_vid = None
            ts = t_starts[b] if t_starts is not None else None
            sidx = sample_indices[b] if sample_indices is not None else None
            res = self.apply_single(
                video=video[b],
                attack_type=attack_types[b],
                pixel_uv=p_uv,
                donor_video=d_vid,
                t_start=ts,
                sample_idx=sidx,
            )
            vids.append(res["video"])
            is_atks.append(res["is_attack"])
            tids.append(res["attack_type_id"])
            cats.append(res["attack_category"])
            starts.append(res["t_start"])
            params_list.append(res["params"])

        return {
            "video": torch.stack(vids, dim=0),
            "is_attack": torch.stack(is_atks, dim=0),
            "attack_type_id": torch.stack(tids, dim=0),
            "attack_category": torch.stack(cats, dim=0),
            "t_start": torch.tensor(starts, device=video.device, dtype=torch.long),
            "attack_names": list(attack_types),
            "params": params_list,
        }
