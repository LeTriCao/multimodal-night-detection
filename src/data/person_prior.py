"""Person Spatial Prior Heatmap & Frame-Difference Motion Map utilities (Phase A2.1).

Provides lightweight, pure-PyTorch builders for channels 4 and 5 of the expanded
5-channel video representation `[T, 5, H, W]` = `[RGB(3), PersonPrior(1), MotionMap(1)]`:
    - `render_person_prior_heatmap`: renders compact `[K_t, 5]` YOLOv8n person boxes
      `(cx, cy, w, h, conf)` into a `[T, 1, H, W]` equirectangular Gaussian heatmap in `[0, 1]`
      with exact 360-degree horizontal wrap-around.
    - `compute_frame_diff_motion`: computes per-frame L1 temporal motion map `[T, 1, H, W]`
      in `[0, 1]` directly from `[0, 1]` RGB frames (`t=0` is zero; drops to 0 on freeze attacks).
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch


def render_person_prior_heatmap(
    boxes_per_frame: Sequence[torch.Tensor],
    image_size: int = 224,
    sigma_scale: float = 0.35,
    min_sigma_x: float = 0.02,
    min_sigma_y: float = 0.03,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Vectorized rasterizer of per-frame person boxes `[K_t, 5]` into `[T, 1, H, W]` in `[0, 1]`.

    Each box row is `[cx, cy, w, h, conf]` in normalized `[0, 1]` image coordinates.
    Horizontal distance wraps periodically across the 360-degree equirectangular seam.
    """
    t_steps = len(boxes_per_frame)
    h = w = int(image_size)
    if t_steps == 0:
        return torch.zeros((0, 1, h, w), device=device, dtype=dtype)

    all_b = []
    frame_ids = []
    for t, boxes in enumerate(boxes_per_frame):
        if boxes is None or boxes.numel() == 0:
            continue
        b_t = boxes.to(device=device, dtype=dtype)
        if b_t.ndim == 1:
            b_t = b_t.unsqueeze(0)
        valid = b_t[:, 4] > 1e-4
        if torch.any(valid):
            b_v = b_t[valid]
            all_b.append(b_v)
            frame_ids.append(torch.full((b_v.shape[0],), t, device=device, dtype=torch.long))

    out_hw = torch.zeros((t_steps, h, w), device=device, dtype=dtype)
    if not all_b:
        return out_hw.unsqueeze(1)

    xs = torch.linspace(0.0, 1.0, w, device=device, dtype=dtype)  # [W]
    ys = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype)  # [H]

    b_cat = torch.cat(all_b, dim=0)  # [N, 5]
    f_idx = torch.cat(frame_ids, dim=0)  # [N]

    cx = b_cat[:, 0:1]
    cy = b_cat[:, 1:2]
    sx = (b_cat[:, 2:3] * float(sigma_scale)).clamp(min=float(min_sigma_x))
    sy = (b_cat[:, 3:4] * float(sigma_scale)).clamp(min=float(min_sigma_y))
    conf = b_cat[:, 4:5].clamp(0.0, 1.0)

    dx = (xs.unsqueeze(0) - cx).abs()
    dx = torch.minimum(dx, 1.0 - dx)  # 360-deg periodic wrap
    gx = torch.exp(-0.5 * (dx / sx).pow(2))  # [N, W]
    gy = torch.exp(-0.5 * ((ys.unsqueeze(0) - cy) / sy).pow(2)) * conf  # [N, H]

    # Group contiguous boxes per frame (`f_idx` is monotonically sorted 0..T-1) using stable PyTorch ops
    uniq_t, counts = torch.unique_consecutive(f_idx, return_counts=True)
    cursor = 0
    for t_val, cnt in zip(uniq_t.tolist(), counts.tolist()):
        end = cursor + cnt
        blobs = gy[cursor:end].unsqueeze(2) * gx[cursor:end].unsqueeze(1)  # [cnt, H, W]
        out_hw[t_val] = torch.maximum(out_hw[t_val], blobs.amax(dim=0))
        cursor = end

    return out_hw.unsqueeze(1).clamp(0.0, 1.0)


def compute_frame_diff_motion(
    video_01: torch.Tensor,
    gain: float = 4.0,
) -> torch.Tensor:
    """Compute per-frame temporal L1 motion energy map in `[0, 1]` from `[T, 3, H, W]` or `[B, T, 3, H, W]`.

    Frame `t = 0` is initialized to zeros (causal difference `|I_t - I_{t-1}|`), which
    also guarantees zero motion response under video freeze attacks in Phase B.
    """
    if video_01.ndim == 4:
        # [T, C, H, W]
        rgb = video_01[:, :3]
        motion = torch.zeros(
            (rgb.shape[0], 1, rgb.shape[2], rgb.shape[3]),
            device=rgb.device,
            dtype=rgb.dtype,
        )
        if rgb.shape[0] > 1:
            diff = (rgb[1:] - rgb[:-1]).abs().mean(dim=1, keepdim=True)
            motion[1:] = (diff * float(gain)).clamp(0.0, 1.0)
        return motion

    if video_01.ndim == 5:
        # [B, T, C, H, W]
        rgb = video_01[:, :, :3]
        motion = torch.zeros(
            (rgb.shape[0], rgb.shape[1], 1, rgb.shape[3], rgb.shape[4]),
            device=rgb.device,
            dtype=rgb.dtype,
        )
        if rgb.shape[1] > 1:
            diff = (rgb[:, 1:] - rgb[:, :-1]).abs().mean(dim=2, keepdim=True)
            motion[:, 1:] = (diff * float(gain)).clamp(0.0, 1.0)
        return motion

    raise ValueError(f"Expected 4D [T, C, H, W] or 5D [B, T, C, H, W] tensor, got {tuple(video_01.shape)}.")


def synthesize_dummy_person_boxes(
    pixel_uv: torch.Tensor,
    generator: Optional[torch.Generator] = None,
    add_distractor: bool = True,
) -> list[torch.Tensor]:
    """Generate realistic synthetic person boxes `[K_t, 5]` for dummy-mode testing."""
    t_steps = pixel_uv.shape[0]
    boxes_list = []

    dist_u = float(torch.rand(1, generator=generator).item()) if add_distractor else -1.0
    dist_v = float(0.35 + 0.30 * torch.rand(1, generator=generator).item()) if add_distractor else -1.0

    for t in range(t_steps):
        rows = []
        u = float(pixel_uv[t, 0].item())
        v = float(pixel_uv[t, 1].item())
        if u >= 0.0 and v >= 0.0:
            rows.append([u, v, 0.16, 0.34, 0.90])
        if add_distractor:
            rows.append([dist_u, dist_v, 0.14, 0.30, 0.65])
        if rows:
            boxes_list.append(torch.tensor(rows, dtype=torch.float32))
        else:
            boxes_list.append(torch.zeros((0, 5), dtype=torch.float32))
    return boxes_list
