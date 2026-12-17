"""8-Way Synchronized Audio-Visual Channel Swapping & Rotation (AV-ACS).

Applies exact dihedral D_4 horizontal symmetries (4 discrete yaw rotations
k * 90 deg for k in {0, 1, 2, 3} x 2 horizontal mirror flips) directly on
pre-cached 7-channel FOA tensors, 360-degree equirectangular video frames,
3D ACCDOA target vectors, and equirectangular `pixel_uv` coordinates in O(1).

Coordinate & channel conventions (strictly aligned with `audio_features.py` and `sync_loader.py`):
    - ACCDOA (x, y, z): x = cos(el)cos(az), y = cos(el)sin(az), z = sin(el)
    - Equirectangular UV: u = ((180 - az_deg) / 360) % 1.0, v = (90 - el_deg) / 180
    - FOA 4-ch ACN/SN3D waveform: [0: W, 1: Y, 2: Z, 3: X]
    - FOA 7-ch cached features:   [0: LM(W), 1: LM(Y), 2: LM(Z), 3: LM(X),
                                   4: I_x,   5: I_y,   6: I_z]

Transform composition order (guaranteed 8 distinct D_4 elements for id 0..7):
    1. Optional horizontal mirror flip (`az -> -az`, `y -> -y`, `u -> (1 - u) % 1`)
    2. Discrete yaw rotation by `+rot_k * 90 deg` (`az -> az + 90*k`, `u -> (u - 0.25*k) % 1`)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

AV_ACS_NUM_TRANSFORMS = 8


def decode_av_acs_id(transform_id: int) -> Tuple[int, bool]:
    """Decode `transform_id` in 0..7 into `(rot_k, flip)`."""
    tid = int(transform_id)
    if not (0 <= tid < AV_ACS_NUM_TRANSFORMS):
        raise ValueError(f"transform_id must be in [0, 7], got {tid}.")
    rot_k = tid % 4
    flip = bool(tid // 4)
    return rot_k, flip


def sample_av_acs_params(generator: Optional[torch.Generator] = None) -> Tuple[int, bool]:
    """Sample a uniform random symmetry `(rot_k, flip)` from the 8-way D_4 group."""
    tid = int(torch.randint(0, AV_ACS_NUM_TRANSFORMS, (1,), generator=generator).item())
    return decode_av_acs_id(tid)


def apply_foa_waveform_acs(
    waveform: torch.Tensor,
    rot_k: int = 0,
    flip: bool = False,
) -> torch.Tensor:
    """Apply exact 8-way horizontal symmetry to raw 4-ch ACN/SN3D FOA waveform `[..., 4, N]`.

    Primarily used for mathematical equivalence verification against cached 7-ch feature ACS.
    Channel order: 0=W, 1=Y, 2=Z, 3=X.
    """
    rot_k = int(rot_k) % 4
    if not flip and rot_k == 0:
        return waveform

    w = waveform[..., 0, :]
    y = waveform[..., 1, :]
    z = waveform[..., 2, :]
    x = waveform[..., 3, :]

    if flip:
        y = -y

    if rot_k == 1:
        x, y = -y, x
    elif rot_k == 2:
        x, y = -x, -y
    elif rot_k == 3:
        x, y = y, -x

    return torch.stack([w, y, z, x], dim=-2).contiguous()


def apply_audio_feature_acs(
    audio: torch.Tensor,
    rot_k: int = 0,
    flip: bool = False,
) -> torch.Tensor:
    """Apply exact 8-way horizontal symmetry to 7-ch FOA features `[7, T, M]` or `[B, 7, T, M]`.

    Channel order:
        0: Log-Mel(W), 1: Log-Mel(Y), 2: Log-Mel(Z), 3: Log-Mel(X),
        4: I_x,        5: I_y,        6: I_z

    Because Log-Mel joint standardization across channels 0..3 is permutation-invariant and
    Active Intensity normalization `sqrt(I_x^2 + I_y^2 + I_z^2 + eps)` is invariant to signed
    permutations of `(I_x, I_y)`, this O(1) operation is bit-level equivalent to applying
    `apply_foa_waveform_acs` on the raw waveform before STFT.
    """
    rot_k = int(rot_k) % 4
    if audio.ndim < 3 or audio.shape[-3] != 7:
        # Leave lightweight 1D placeholders (when load_audio=False) untouched
        return audio
    if not flip and rot_k == 0:
        return audio

    lm_w = audio[..., 0, :, :]
    lm_y = audio[..., 1, :, :]
    lm_z = audio[..., 2, :, :]
    lm_x = audio[..., 3, :, :]
    ix = audio[..., 4, :, :]
    iy = audio[..., 5, :, :]
    iz = audio[..., 6, :, :]

    if flip:
        iy = -iy

    if rot_k == 1:
        # az' = az + 90 deg => X' = -Y, Y' = +X
        lm_y, lm_x = lm_x, lm_y
        ix, iy = -iy, ix
    elif rot_k == 2:
        # az' = az + 180 deg => X' = -X, Y' = -Y
        ix, iy = -ix, -iy
    elif rot_k == 3:
        # az' = az + 270 deg => X' = +Y, Y' = -X
        lm_y, lm_x = lm_x, lm_y
        ix, iy = iy, -ix

    return torch.stack([lm_w, lm_y, lm_z, lm_x, ix, iy, iz], dim=-3).contiguous()


def apply_video_acs(
    video: torch.Tensor,
    rot_k: int = 0,
    flip: bool = False,
) -> torch.Tensor:
    """Apply exact 8-way equirectangular horizontal symmetry to `[T, C, H, W]` or `[B, T, C, H, W]`.

    Under `u = ((180 - az) / 360) % 1.0`:
        - Horizontal mirror (`az -> -az`): flips along width `dim=-1` (`u -> 1 - u`).
        - Yaw rotation `+k * 90 deg`: decreases `u` by `k / 4`, which rolls pixels LEFT by
          `shifts = -k * (W // 4)` along `dim=-1`.
    """
    rot_k = int(rot_k) % 4
    if video.ndim < 4:
        # Leave lightweight 1D placeholders (when load_video=False) untouched
        return video
    if not flip and rot_k == 0:
        return video

    width = video.shape[-1]
    idx = torch.arange(width, device=video.device)
    if flip:
        idx = torch.flip(idx, dims=[0])
    if rot_k != 0:
        shift = -int(round(rot_k * width / 4.0))
        idx = torch.roll(idx, shifts=shift, dims=0)
    return torch.index_select(video, dim=-1, index=idx)


def apply_target_acs(
    target: torch.Tensor,
    rot_k: int = 0,
    flip: bool = False,
) -> torch.Tensor:
    """Apply exact 8-way horizontal symmetry to ACCDOA target `[..., 3]` `(x, y, z)`."""
    rot_k = int(rot_k) % 4
    if not flip and rot_k == 0:
        return target

    x = target[..., 0]
    y = target[..., 1]
    z = target[..., 2]

    if flip:
        y = -y

    if rot_k == 1:
        x, y = -y, x
    elif rot_k == 2:
        x, y = -x, -y
    elif rot_k == 3:
        x, y = y, -x

    return torch.stack([x, y, z], dim=-1).contiguous()


def apply_pixel_uv_acs(
    pixel_uv: torch.Tensor,
    rot_k: int = 0,
    flip: bool = False,
) -> torch.Tensor:
    """Apply exact 8-way equirectangular horizontal symmetry to `pixel_uv [..., 2]`.

    Inactive frames (`u < 0` or `v < 0`, stored as `[-1, -1]`) are preserved identically.
    """
    rot_k = int(rot_k) % 4
    if not flip and rot_k == 0:
        return pixel_uv

    out = pixel_uv.clone()
    active = (out[..., 0] >= 0.0) & (out[..., 1] >= 0.0)
    if not torch.any(active):
        return out

    u = out[..., 0]
    if flip:
        u = torch.where(active, torch.remainder(1.0 - u, 1.0), u)
    if rot_k != 0:
        u = torch.where(active, torch.remainder(u - 0.25 * float(rot_k), 1.0), u)
    out[..., 0] = u
    return out


def apply_av_acs(
    video: torch.Tensor,
    audio: torch.Tensor,
    target: torch.Tensor,
    pixel_uv: torch.Tensor,
    rot_k: Optional[int] = None,
    flip: Optional[bool] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, bool]]:
    """Apply synchronized 8-way AV-ACS across `(video, audio, target, pixel_uv)`.

    If `rot_k` or `flip` is None, samples uniformly from the 8-way symmetry group.
    Returns `(video_aug, audio_aug, target_aug, pixel_uv_aug, (rot_k, flip))`.
    """
    if rot_k is None or flip is None:
        sampled_k, sampled_flip = sample_av_acs_params(generator=generator)
        rot_k = sampled_k if rot_k is None else int(rot_k) % 4
        flip = sampled_flip if flip is None else bool(flip)
    else:
        rot_k = int(rot_k) % 4
        flip = bool(flip)

    vid_aug = apply_video_acs(video, rot_k=rot_k, flip=flip)
    aud_aug = apply_audio_feature_acs(audio, rot_k=rot_k, flip=flip)
    tgt_aug = apply_target_acs(target, rot_k=rot_k, flip=flip)
    uv_aug = apply_pixel_uv_acs(pixel_uv, rot_k=rot_k, flip=flip)
    return vid_aug, aud_aug, tgt_aug, uv_aug, (rot_k, flip)
