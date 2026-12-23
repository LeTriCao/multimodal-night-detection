"""Controlled adverse-environment degradation simulator (seed=42 reproducible).

Implements the four standardized evaluation scenarios specified in PLAN.md:
    1. `clean`: Unmodified video and audio.
    2. `low_light`: Gamma darkening (gamma in [3.5, 6.0]) + Poisson-Gaussian sensor noise.
    3. `blur_occlusion`: Directional motion blur + person-targeted occlusion box (50%-100%)
       anchored on equirectangular `pixel_uv` coordinates.
    4. `extreme`: Combined `low_light` + `blur_occlusion` + Additive White Gaussian Noise
       on audio (SNR in [0 dB, 5 dB]).

Supports both single-sample tensors ([T, 3, H, W]) and batched tensors ([B, T, 3, H, W]),
as well as raw FOA waveforms ([4, N]) or pre-extracted 7-channel FOA features ([7, 100, 64]).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from src.data.audio_features import add_awgn_snr
from src.data.person_prior import compute_frame_diff_motion

VALID_SCENARIOS = ("clean", "low_light", "blur_occlusion", "extreme")
_MODE_SEED_OFFSET = {
    "clean": 0,
    "low_light": 17,
    "blur_occlusion": 31,
    "extreme": 53,
}


def unnormalize_imagenet(
    video: torch.Tensor,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """Convert ImageNet-normalized video [..., 3, H, W] back to pixel range [0, 1]."""
    shape = [1] * (video.ndim - 3) + [3, 1, 1]
    mean_t = torch.tensor(mean, dtype=video.dtype, device=video.device).view(*shape)
    std_t = torch.tensor(std, dtype=video.dtype, device=video.device).view(*shape)
    return (video * std_t + mean_t).clamp(0.0, 1.0)


def normalize_imagenet(
    video_01: torch.Tensor,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """Normalize [0, 1] RGB video [..., 3, H, W] using ImageNet mean and std."""
    shape = [1] * (video_01.ndim - 3) + [3, 1, 1]
    mean_t = torch.tensor(mean, dtype=video_01.dtype, device=video_01.device).view(*shape)
    std_t = torch.tensor(std, dtype=video_01.dtype, device=video_01.device).view(*shape)
    return (video_01 - mean_t) / std_t


def build_motion_blur_kernel(
    kernel_size: int,
    angle_deg: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a normalized 2D linear motion blur PSF kernel of shape [1, 1, K, K]."""
    k = int(kernel_size)
    if k % 2 == 0:
        k += 1
    k = max(3, k)
    center = k // 2
    angle_rad = math.radians(float(angle_deg))
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)

    kernel = torch.zeros((k, k), device=device, dtype=dtype)
    steps = max(k * 2, 16)
    offsets = torch.linspace(-center, center, steps=steps, device=device, dtype=dtype)
    xs = torch.round(center + offsets * cos_a).long().clamp(0, k - 1)
    ys = torch.round(center + offsets * sin_a).long().clamp(0, k - 1)
    kernel[ys, xs] = 1.0

    kernel_sum = kernel.sum().clamp(min=1.0)
    kernel = kernel / kernel_sum
    return kernel.view(1, 1, k, k)


def _rand_uniform(low: float, high: float, rng: torch.Generator) -> float:
    if high <= low:
        return float(low)
    u = float(torch.rand(1, generator=rng).item())
    return float(low + u * (high - low))


class DegradationTransform:
    """Reproducible visual & acoustic degradation pipeline driven by YAML config."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        cfg = cfg or {}
        deg_cfg = cfg.get("degradation", cfg)
        ds_cfg = cfg.get("dataset", {})

        self.base_seed = int(deg_cfg.get("seed", cfg.get("seed", 42)))
        self.imagenet_mean = tuple(ds_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)))
        self.imagenet_std = tuple(ds_cfg.get("imagenet_std", (0.229, 0.224, 0.225)))

        ll_cfg = deg_cfg.get("low_light", {})
        self.gamma_min = float(ll_cfg.get("gamma_min", 3.5))
        self.gamma_max = float(ll_cfg.get("gamma_max", 6.0))
        self.poisson_scale = float(ll_cfg.get("poisson_scale", 30.0))
        self.gaussian_std_min = float(ll_cfg.get("gaussian_std_min", 0.03))
        self.gaussian_std_max = float(ll_cfg.get("gaussian_std_max", 0.08))

        bo_cfg = deg_cfg.get("blur_occlusion", {})
        self.blur_k_min = int(bo_cfg.get("motion_blur_kernel_min", 11))
        self.blur_k_max = int(bo_cfg.get("motion_blur_kernel_max", 21))
        self.occ_ratio_min = float(bo_cfg.get("occlusion_ratio_min", 0.5))
        self.occ_ratio_max = float(bo_cfg.get("occlusion_ratio_max", 1.0))
        self.person_box_rel_w = float(bo_cfg.get("person_box_rel_w", 0.28))
        self.person_box_rel_h = float(bo_cfg.get("person_box_rel_h", 0.45))
        self.occlusion_fill = float(bo_cfg.get("occlusion_fill", 0.02))

        ex_cfg = deg_cfg.get("extreme", {})
        self.audio_snr_min = float(ex_cfg.get("audio_snr_db_min", 0.0))
        self.audio_snr_max = float(ex_cfg.get("audio_snr_db_max", 5.0))
        self.audio_feat_noise_scale = float(ex_cfg.get("audio_feature_noise_scale", 1.25))
        self.audio_iv_noise_std = float(ex_cfg.get("audio_iv_noise_std", 0.65))

    def _make_generator(self, mode: str, sample_idx: Optional[int]) -> torch.Generator:
        gen = torch.Generator(device="cpu")
        if sample_idx is not None:
            offset = _MODE_SEED_OFFSET.get(mode, 7)
            seed = (self.base_seed * 1000003 + int(sample_idx) * 97 + offset) % (2**31 - 1)
            gen.manual_seed(seed)
        else:
            gen.seed()
        return gen

    def apply_low_light(
        self,
        video_01: torch.Tensor,
        rng: torch.Generator,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Apply gamma darkening (3.5-6.0) + Poisson-Gaussian sensor noise on [T, 3, H, W] in [0, 1]."""
        gamma = _rand_uniform(self.gamma_min, self.gamma_max, rng)
        gauss_std = _rand_uniform(self.gaussian_std_min, self.gaussian_std_max, rng)

        darkened = video_01.clamp(min=1e-6, max=1.0).pow(gamma)

        # Shot noise (Poisson approximation in PyTorch supporting CPU/CUDA + deterministic RNG)
        shot_std = torch.sqrt(darkened.clamp(min=0.0) / max(self.poisson_scale, 1.0))
        shot_noise = torch.randn(darkened.shape, dtype=darkened.dtype, generator=rng).to(
            darkened.device
        ) * shot_std
        read_noise = torch.randn(darkened.shape, dtype=darkened.dtype, generator=rng).to(
            darkened.device
        ) * gauss_std

        degraded = (darkened + shot_noise + read_noise).clamp(0.0, 1.0)
        return degraded, {"gamma": gamma, "gaussian_std": gauss_std}

    def apply_motion_blur(
        self,
        video_01: torch.Tensor,
        rng: torch.Generator,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Apply directional linear motion blur to [T, 3, H, W] in [0, 1]."""
        odd_sizes = [k for k in range(self.blur_k_min, self.blur_k_max + 1) if k % 2 == 1]
        if not odd_sizes:
            odd_sizes = [max(3, self.blur_k_min | 1)]
        idx = int(torch.randint(0, len(odd_sizes), (1,), generator=rng).item())
        k_size = odd_sizes[idx]
        angle = _rand_uniform(0.0, 180.0, rng)

        kernel = build_motion_blur_kernel(
            kernel_size=k_size,
            angle_deg=angle,
            device=video_01.device,
            dtype=video_01.dtype,
        )
        # Sparse exact summation over the M <= k_size non-zero pixels of the 1D line PSF.
        # Mathematically identical to dense F.conv2d(padded, weight, groups=3) (0% drift)
        # while avoiding ~95% zero multiplications (~15x faster on CPU).
        pad = k_size // 2
        padded = F.pad(video_01, (pad, pad, pad, pad), mode="reflect")
        nz = torch.nonzero(kernel[0, 0] > 0.0, as_tuple=False)
        h, w = video_01.shape[-2], video_01.shape[-1]
        acc = torch.zeros_like(video_01)
        for ry, rx in nz.tolist():
            acc.add_(padded[..., ry : ry + h, rx : rx + w])
        blurred = (acc / float(nz.shape[0])).clamp(0.0, 1.0)
        return blurred, {"blur_kernel": float(k_size), "blur_angle": angle}

    def apply_person_occlusion(
        self,
        video_01: torch.Tensor,
        pixel_uv: torch.Tensor,
        rng: torch.Generator,
        occlusion_ratio: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Mask 50%-100% (or explicit ratio in [0, 1]) of the person box centered at `pixel_uv`.

        Handles 360-degree horizontal wrap-around on equirectangular images.
        """
        ratio = (
            float(occlusion_ratio)
            if occlusion_ratio is not None
            else _rand_uniform(self.occ_ratio_min, self.occ_ratio_max, rng)
        )
        ratio = max(0.0, min(1.0, ratio))
        if ratio <= 0.0:
            return video_01, {"occlusion_ratio": 0.0}

        out = video_01.clone()
        t_steps, _, height, width = out.shape
        box_w = max(4, int(round(self.person_box_rel_w * width)))
        box_h = max(4, int(round(self.person_box_rel_h * height)))
        occ_h = max(1, int(round(box_h * ratio)))

        for t in range(t_steps):
            u = float(pixel_uv[t, 0].item())
            v = float(pixel_uv[t, 1].item())
            if u < 0.0 or v < 0.0:
                continue

            cx = int(round(u * (width - 1)))
            cy = int(round(v * (height - 1)))

            # Occlude from the bottom of the person box upward (simulating foreground obstacle)
            y2 = min(height, cy + box_h // 2)
            y1 = max(0, y2 - occ_h)
            if y2 <= y1:
                continue

            x_start = cx - box_w // 2
            x_end = x_start + box_w
            if x_start >= 0 and x_end <= width:
                out[t, :, y1:y2, x_start:x_end] = self.occlusion_fill
            else:
                # Wrap horizontally across equirectangular seam
                xs = torch.arange(x_start, x_end, device=out.device) % width
                out[t, :, y1:y2, xs] = self.occlusion_fill

        return out, {"occlusion_ratio": ratio}

    def apply_audio_waveform_noise(
        self,
        waveform: torch.Tensor,
        rng: torch.Generator,
        snr_db: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Inject physical AWGN into a 4-channel FOA waveform at SNR in [0, 5] dB."""
        snr = float(snr_db) if snr_db is not None else _rand_uniform(self.audio_snr_min, self.audio_snr_max, rng)
        # Generate noise on CPU for deterministic RNG consistency across devices
        cpu_noisy = add_awgn_snr(waveform.detach().cpu(), snr_db=snr, generator=rng)
        return cpu_noisy.to(device=waveform.device, dtype=waveform.dtype), {"audio_snr_db": snr}

    def apply_audio_feature_noise(
        self,
        audio_feat: torch.Tensor,
        rng: torch.Generator,
        snr_db: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Feature-space AWGN approximation for pre-extracted [7, 100, 64] FOA tensors."""
        snr = float(snr_db) if snr_db is not None else _rand_uniform(self.audio_snr_min, self.audio_snr_max, rng)
        # Stronger perturbation at lower SNR (0 dB -> scale 1.0, 5 dB -> scale ~0.56)
        snr_factor = 10.0 ** (-snr / 20.0)

        out = audio_feat.clone()
        lm_noise = (
            torch.randn(out[:4].shape, dtype=out.dtype, generator=rng).to(out.device)
            * (self.audio_feat_noise_scale * snr_factor)
        )
        out[:4] = out[:4] + lm_noise

        iv_noise = (
            torch.randn(out[4:].shape, dtype=out.dtype, generator=rng).to(out.device)
            * (self.audio_iv_noise_std * snr_factor)
        )
        iv_perturbed = out[4:] + iv_noise
        iv_norm = torch.sqrt(iv_perturbed.pow(2).sum(dim=0, keepdim=True) + 1e-6)
        out[4:] = iv_perturbed / iv_norm
        return out, {"audio_snr_db": snr}

    def _apply_single(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        pixel_uv: torch.Tensor,
        mode: str,
        sample_idx: Optional[int],
        occlusion_ratio: Optional[float],
        raw_audio: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        if mode not in VALID_SCENARIOS:
            raise ValueError(f"Unknown degradation mode '{mode}'. Valid: {VALID_SCENARIOS}.")

        info: Dict[str, float] = {}
        if mode == "clean" and (occlusion_ratio is None or occlusion_ratio <= 0.0):
            return video, audio, info

        rng = self._make_generator(mode=mode, sample_idx=sample_idx)
        has_aux = video.shape[1] > 3
        rgb_in = video[:, :3] if has_aux else video
        prior_in = video[:, 3:4].clone() if has_aux else None

        vid_01 = unnormalize_imagenet(rgb_in, self.imagenet_mean, self.imagenet_std)
        aud_out = audio

        if mode == "clean" and occlusion_ratio is not None and occlusion_ratio > 0.0:
            vid_01, occ_info = self.apply_person_occlusion(
                vid_01, pixel_uv, rng, occlusion_ratio=occlusion_ratio
            )
            if prior_in is not None:
                prior_in = self._mask_prior_with_occlusion(
                    prior_in, pixel_uv, float(occ_info["occlusion_ratio"])
                )
            info.update(occ_info)
        elif mode == "low_light":
            vid_01, ll_info = self.apply_low_light(vid_01, rng)
            if prior_in is not None:
                attenuation = (1.0 / max(float(ll_info["gamma"]), 1.0)) ** 1.5
                prior_in = (prior_in * attenuation).clamp(0.0, 1.0)
            info.update(ll_info)
        elif mode == "blur_occlusion":
            vid_01, blur_info = self.apply_motion_blur(vid_01, rng)
            vid_01, occ_info = self.apply_person_occlusion(
                vid_01, pixel_uv, rng, occlusion_ratio=occlusion_ratio
            )
            if prior_in is not None:
                prior_in = self._mask_prior_with_occlusion(
                    prior_in * 0.5, pixel_uv, float(occ_info["occlusion_ratio"])
                )
            info.update(blur_info)
            info.update(occ_info)
        elif mode == "extreme":
            vid_01, ll_info = self.apply_low_light(vid_01, rng)
            vid_01, blur_info = self.apply_motion_blur(vid_01, rng)
            vid_01, occ_info = self.apply_person_occlusion(
                vid_01, pixel_uv, rng, occlusion_ratio=occlusion_ratio
            )
            if prior_in is not None:
                attenuation = (1.0 / max(float(ll_info["gamma"]), 1.0)) ** 1.5 * 0.5
                prior_in = self._mask_prior_with_occlusion(
                    prior_in * attenuation, pixel_uv, float(occ_info["occlusion_ratio"])
                )
            if audio is not None and audio.ndim >= 2:
                if raw_audio:
                    aud_out, aud_info = self.apply_audio_waveform_noise(audio, rng)
                else:
                    aud_out, aud_info = self.apply_audio_feature_noise(audio, rng)
                info.update(aud_info)
            info.update(ll_info)
            info.update(blur_info)
            info.update(occ_info)

        vid_norm = normalize_imagenet(vid_01, self.imagenet_mean, self.imagenet_std)
        if has_aux and prior_in is not None:
            motion_out = compute_frame_diff_motion(vid_01)
            extra = [vid_norm, prior_in.to(dtype=vid_norm.dtype), motion_out.to(dtype=vid_norm.dtype)]
            if video.shape[1] > 5:
                extra.append(video[:, 5:])
            vid_norm = torch.cat(extra, dim=1)
        return vid_norm, aud_out, info

    def _mask_prior_with_occlusion(
        self,
        prior: torch.Tensor,
        pixel_uv: torch.Tensor,
        ratio: float,
    ) -> torch.Tensor:
        """Zero out Person Spatial Prior inside occluded boxes to prevent oracle leakage."""
        if ratio <= 0.0:
            return prior
        out = prior.clone()
        t_steps, _, height, width = out.shape
        box_w = max(4, int(round(self.person_box_rel_w * width)))
        box_h = max(4, int(round(self.person_box_rel_h * height)))
        occ_h = max(1, int(round(box_h * ratio)))

        for t in range(t_steps):
            u = float(pixel_uv[t, 0].item())
            v = float(pixel_uv[t, 1].item())
            if u < 0.0 or v < 0.0:
                continue
            cx = int(round(u * (width - 1)))
            cy = int(round(v * (height - 1)))
            y2 = min(height, cy + box_h // 2)
            y1 = max(0, y2 - occ_h)
            if y2 <= y1:
                continue
            x_start = cx - box_w // 2
            x_end = x_start + box_w
            if x_start >= 0 and x_end <= width:
                out[t, :, y1:y2, x_start:x_end] = 0.0
            else:
                xs = torch.arange(x_start, x_end, device=out.device) % width
                out[t, :, y1:y2, xs] = 0.0
        return out

    def __call__(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        pixel_uv: torch.Tensor,
        mode: str = "clean",
        sample_idx: Optional[int] = None,
        occlusion_ratio: Optional[float] = None,
        raw_audio: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Apply degradation to a single sample or a batch.

        Single sample shapes:
            video: [T, 3, H, W], audio: [7, 100, 64] or [4, N], pixel_uv: [T, 2]
        Batched shapes:
            video: [B, T, 3, H, W], audio: [B, 7, 100, 64] or [B, 4, N], pixel_uv: [B, T, 2]
        """
        if video.ndim == 4:
            return self._apply_single(
                video=video,
                audio=audio,
                pixel_uv=pixel_uv,
                mode=mode,
                sample_idx=sample_idx,
                occlusion_ratio=occlusion_ratio,
                raw_audio=raw_audio,
            )

        if video.ndim == 5:
            bsz = video.shape[0]
            vids, auds, infos = [], [], []
            for b in range(bsz):
                idx = None if sample_idx is None else int(sample_idx) + b
                v_b, a_b, info_b = self._apply_single(
                    video=video[b],
                    audio=audio[b],
                    pixel_uv=pixel_uv[b],
                    mode=mode,
                    sample_idx=idx,
                    occlusion_ratio=occlusion_ratio,
                    raw_audio=raw_audio,
                )
                vids.append(v_b)
                auds.append(a_b)
                infos.append(info_b)
            return torch.stack(vids, dim=0), torch.stack(auds, dim=0), {"per_sample": infos}

        raise ValueError(f"Expected video with 4 or 5 dims, got shape {tuple(video.shape)}.")
