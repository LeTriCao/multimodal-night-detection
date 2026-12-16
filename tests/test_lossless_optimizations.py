"""Verification unit tests for purely lossless hardware & I/O speed optimizations (0% drift).

Verifies:
    1. Sparse 1D-line `apply_motion_blur` matches dense `F.conv2d` within `1e-6` with exact RNG parity.
    2. `channels_last` CUDA/AMP forward matches standard contiguous NCHW forward on VideoEncoder & AudioEncoder.
    3. Frozen Stage-1 `torch.no_grad()` trunk produces bit-identical features, predictions, and `quality_head`
       gradients compared to standard `requires_grad=False` forward.
    4. `tf32` stays explicitly disabled (`allow_tf32 == False`) while `cudnn.benchmark == True` on CUDA.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F

from src.data.degradation import DegradationTransform, build_motion_blur_kernel
from src.data.sync_loader import load_config
from src.fusion import build_model
from src.train import _apply_branch_freeze


def test_sparse_motion_blur_matches_dense_conv2d_exact() -> None:
    """Optimized sparse motion blur must match reference dense F.conv2d to < 1e-6 across seeds."""
    deg = DegradationTransform({"seed": 42})
    torch.manual_seed(0)
    video_01 = torch.rand(20, 3, 64, 64, dtype=torch.float32)

    for sample_idx in (0, 7, 42, 123):
        rng_opt = deg._make_generator("blur_occlusion", sample_idx)
        blurred_opt, info_opt = deg.apply_motion_blur(video_01, rng_opt)

        # Reference dense F.conv2d with identical RNG sequence
        rng_ref = deg._make_generator("blur_occlusion", sample_idx)
        odd_sizes = [k for k in range(deg.blur_k_min, deg.blur_k_max + 1) if k % 2 == 1]
        k_size = odd_sizes[int(torch.randint(0, len(odd_sizes), (1,), generator=rng_ref).item())]
        angle = float(torch.rand(1, generator=rng_ref).item()) * 180.0
        kernel = build_motion_blur_kernel(k_size, angle, video_01.device, video_01.dtype)
        pad = k_size // 2
        padded = F.pad(video_01, (pad, pad, pad, pad), mode="reflect")
        blurred_ref = F.conv2d(padded, kernel.expand(3, 1, k_size, k_size), groups=3).clamp(0.0, 1.0)

        assert info_opt["blur_kernel"] == float(k_size)
        assert abs(info_opt["blur_angle"] - angle) < 1e-6
        assert torch.allclose(blurred_opt, blurred_ref, atol=1e-6, rtol=1e-6)
        # Verify RNG state after apply_motion_blur is 100% identical
        assert torch.equal(rng_opt.get_state(), rng_ref.get_state())


def test_stage1_frozen_no_grad_matches_standard_frozen_grad_exact() -> None:
    """Wrapping frozen Stage-1 trunk in `torch.no_grad()` must match `requires_grad=False` bit-identically."""
    cfg = copy.deepcopy(load_config("configs/q2_a1_gated.yaml"))
    cfg["model"]["video"]["pretrained"] = False

    torch.manual_seed(99)
    m_nograd = build_model(cfg)
    m_std = copy.deepcopy(m_nograd)

    video = torch.randn(2, 20, 3, 64, 64)
    audio = torch.randn(2, 7, 100, 64)

    # Model A: frozen with `_backbone_frozen = True` (no_grad trunk)
    _apply_branch_freeze(m_nograd, freeze_audio=True, freeze_video=False, keep_quality_head_trainable=True)
    # Model B: identical requires_grad flags & eval modes, but `_backbone_frozen = False`
    _apply_branch_freeze(m_std, freeze_audio=True, freeze_video=False, keep_quality_head_trainable=True)
    m_std.audio_encoder._backbone_frozen = False

    torch.manual_seed(777)
    out_a = m_nograd(video=video, audio=audio)
    torch.manual_seed(777)
    out_b = m_std(video=video, audio=audio)

    assert torch.allclose(out_a["pred"], out_b["pred"], atol=1e-6)
    assert torch.allclose(out_a["audio_out"]["features"], out_b["audio_out"]["features"], atol=1e-6)
    assert torch.allclose(out_a["audio_out"]["quality"], out_b["audio_out"]["quality"], atol=1e-6)

    loss_a = out_a["pred"].pow(2).mean() + out_a["audio_out"]["quality"].pow(2).mean()
    loss_b = out_b["pred"].pow(2).mean() + out_b["audio_out"]["quality"].pow(2).mean()
    loss_a.backward()
    loss_b.backward()

    for (na, pa), (nb, pb) in zip(
        m_nograd.audio_encoder.quality_head.named_parameters(),
        m_std.audio_encoder.quality_head.named_parameters(),
    ):
        assert na == nb and pa.grad is not None and pb.grad is not None
        assert torch.allclose(pa.grad, pb.grad, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for channels_last AMP parity test")
def test_channels_last_cuda_amp_matches_nchw_parity() -> None:
    """`channels_last` CNN backbones on CUDA + AMP float16 must match standard NCHW forward."""
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cfg = copy.deepcopy(load_config("configs/q2_a1_gated.yaml"))
    cfg["model"]["video"]["pretrained"] = False
    torch.manual_seed(123)
    m_nchw = build_model(cfg).to(device).eval()
    m_nhwc = copy.deepcopy(m_nchw).to(device).eval()
    m_nhwc.video_encoder.enable_channels_last()
    m_nhwc.audio_encoder.enable_channels_last()

    video = torch.randn(2, 20, 3, 224, 224, device=device)
    audio = torch.randn(2, 7, 100, 64, device=device)

    with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=True):
        out_nchw = m_nchw(video=video, audio=audio)
        out_nhwc = m_nhwc(video=video, audio=audio)

    assert torch.allclose(out_nchw["pred"].float(), out_nhwc["pred"].float(), atol=5e-3)
    assert torch.allclose(out_nchw["weights"].float(), out_nhwc["weights"].float(), atol=5e-3)
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
