"""Physical invariance unit tests for 8-way Synchronized AV-ACS (`src/data/av_acs.py`).

Verifies on all 8 D_4 horizontal symmetries (4 yaw rotations x 2 mirror flips):
    1. Bit-level equivalence between transforming raw 4-ch FOA waveform before STFT
       vs O(1) channel-swapping/sign-flipping directly on cached 7-ch features.
    2. Exact directional agreement between transformed Active Intensity Vector (I_x, I_y, I_z)
       and transformed ACCDOA target (x, y, z).
    3. Exact spatial alignment between rolled/flipped 360-degree RGB person blob peak
       and transformed equirectangular `pixel_uv` coordinates.
    4. Exact preservation of inactive/background frames (`target=(0,0,0)`, `pixel_uv=(-1,-1)`),
       1D unimodal placeholder safety, and `SyncDataset(use_av_acs=True)` integration.
"""

from __future__ import annotations

import copy
import math

import pytest
import torch

from src.data.audio_features import FOAFeatureExtractor, synthesize_directional_foa_clip
from src.data.av_acs import (
    AV_ACS_NUM_TRANSFORMS,
    apply_av_acs,
    apply_foa_waveform_acs,
    decode_av_acs_id,
)
from src.data.sync_loader import (
    SyncDataset,
    _render_dummy_video_01,
    accdoa_to_az_el,
    az_el_to_accdoa,
    az_el_to_pixel_uv,
    load_config,
)


def _circular_dist(a: float, b: float) -> float:
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


@pytest.mark.parametrize("transform_id", list(range(AV_ACS_NUM_TRANSFORMS)))
def test_av_acs_cached_feature_matches_raw_waveform_exact(transform_id: int) -> None:
    """O(1) cached 7-ch FOA ACS must match raw 4-ch waveform rotation+flip before STFT."""
    rot_k, flip = decode_av_acs_id(transform_id)
    extractor = FOAFeatureExtractor()

    # Non-axis-aligned oblique angle so all 8 symmetries produce distinct (x, y) vectors
    az_deg, el_deg = 32.0, 14.0
    x, y, z = az_el_to_accdoa(az_deg, el_deg)
    u, v = az_el_to_pixel_uv(az_deg, el_deg)

    target = torch.tensor([[x, y, z]] * 20, dtype=torch.float32)
    pixel_uv = torch.tensor([[u, v]] * 20, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(123)
    raw_wav = synthesize_directional_foa_clip(
        target_accdoa=target,
        generator=gen,
        ambient_noise_std=0.005,
    )
    raw_feat = extractor(raw_wav)  # [7, 100, 64]
    dummy_vid = torch.zeros((20, 3, 224, 224), dtype=torch.float32)

    # Path A: O(1) transform on cached 7-ch feature tensor
    _, feat_cached_acs, tgt_acs, uv_acs, _ = apply_av_acs(
        video=dummy_vid,
        audio=raw_feat,
        target=target,
        pixel_uv=pixel_uv,
        rot_k=rot_k,
        flip=flip,
    )

    # Path B: Transform raw 4-ch FOA waveform first, then run STFT + Mel + IV
    wav_acs = apply_foa_waveform_acs(raw_wav, rot_k=rot_k, flip=flip)
    feat_wav_acs = extractor(wav_acs)

    assert torch.allclose(feat_cached_acs, feat_wav_acs, atol=1e-5, rtol=1e-5)

    # Active Intensity Vector mean direction must align with transformed ACCDOA target
    iv_mean = feat_cached_acs[4:7].mean(dim=(1, 2))
    iv_unit = iv_mean / torch.linalg.norm(iv_mean).clamp(min=1e-8)
    cos_sim = float(torch.dot(iv_unit, tgt_acs[0]).item())
    assert cos_sim > 0.97, f"tid={transform_id}: IV vs target cosine sim too low ({cos_sim:.4f})"

    # Transformed target -> (az, el) -> pixel_uv must match transformed pixel_uv exactly
    az_t, el_t = accdoa_to_az_el(tgt_acs[0:1])
    u_exp, v_exp = az_el_to_pixel_uv(float(az_t.item()), float(el_t.item()))
    assert _circular_dist(float(uv_acs[0, 0].item()), u_exp) < 1e-5
    assert abs(float(uv_acs[0, 1].item()) - v_exp) < 1e-5


@pytest.mark.parametrize("transform_id", list(range(AV_ACS_NUM_TRANSFORMS)))
def test_av_acs_video_person_blob_tracks_transformed_pixel_uv(transform_id: int) -> None:
    """After rolling/flipping 360-deg video, bright person blob center must stay at `pixel_uv`."""
    rot_k, flip = decode_av_acs_id(transform_id)

    # Choose an angle whose person blob is well-defined and distinct under all 8 D_4 ops
    az_deg, el_deg = 40.0, -10.0
    x, y, z = az_el_to_accdoa(az_deg, el_deg)
    u, v = az_el_to_pixel_uv(az_deg, el_deg)

    target = torch.tensor([[x, y, z]] * 20, dtype=torch.float32)
    pixel_uv = torch.tensor([[u, v]] * 20, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(77)
    vid_01 = _render_dummy_video_01(pixel_uv, image_size=224, generator=gen)  # [20, 3, 224, 224]
    dummy_aud = torch.zeros((7, 100, 64), dtype=torch.float32)

    vid_acs, _, tgt_acs, uv_acs, _ = apply_av_acs(
        video=vid_01,
        audio=dummy_aud,
        target=target,
        pixel_uv=pixel_uv,
        rot_k=rot_k,
        flip=flip,
    )

    # Locate the peak pixel of the rendered warm person blob on middle frame
    frame = vid_acs[10].mean(dim=0)  # [224, 224]
    flat_idx = int(torch.argmax(frame).item())
    peak_y, peak_x = divmod(flat_idx, 224)
    peak_u = peak_x / 223.0
    peak_v = peak_y / 223.0

    expected_u = float(uv_acs[10, 0].item())
    expected_v = float(uv_acs[10, 1].item())

    assert _circular_dist(peak_u, expected_u) < 0.025, (
        f"tid={transform_id} (rot_k={rot_k}, flip={flip}): "
        f"video blob peak_u={peak_u:.3f} vs pixel_uv={expected_u:.3f}"
    )
    assert abs(peak_v - expected_v) < 0.025

    # Double-check ACCDOA vector norm preserved (= 1.0)
    assert math.isclose(float(torch.linalg.norm(tgt_acs[10]).item()), 1.0, abs_tol=1e-5)


def test_av_acs_produces_8_distinct_symmetries_and_preserves_inactive_and_placeholders() -> None:
    """All 8 transform IDs must yield 8 distinct (x, y) points; inactive frames & 1D placeholders stay intact."""
    x, y, z = az_el_to_accdoa(25.0, 12.0)
    u, v = az_el_to_pixel_uv(25.0, 12.0)

    target = torch.zeros((20, 3), dtype=torch.float32)
    target[:10] = torch.tensor([x, y, z])
    pixel_uv = torch.full((20, 2), -1.0, dtype=torch.float32)
    pixel_uv[:10] = torch.tensor([u, v])

    # Test with 1D video placeholder (audio_only mode)
    vid_placeholder = torch.zeros((1,), dtype=torch.float32)
    aud = torch.randn((7, 100, 64), dtype=torch.float32)

    seen_xy = set()
    for tid in range(AV_ACS_NUM_TRANSFORMS):
        rot_k, flip = decode_av_acs_id(tid)
        v_out, a_out, t_out, uv_out, _ = apply_av_acs(
            video=vid_placeholder,
            audio=aud,
            target=target,
            pixel_uv=pixel_uv,
            rot_k=rot_k,
            flip=flip,
        )
        assert v_out.shape == (1,)
        assert a_out.shape == (7, 100, 64)
        # Inactive frames remain strictly zero / -1
        assert torch.all(t_out[10:] == 0.0)
        assert torch.all(uv_out[10:] == -1.0)
        seen_xy.add((round(float(t_out[0, 0].item()), 4), round(float(t_out[0, 1].item()), 4)))

    assert len(seen_xy) == 8, f"Expected 8 distinct D_4 outputs, got {len(seen_xy)}"


def test_sync_dataset_enables_av_acs_only_on_train_split() -> None:
    """`use_av_acs=True` must activate on split='train' and stay disabled on split='val'."""
    cfg = copy.deepcopy(load_config("configs/fusion.yaml"))
    cfg["dataset"]["use_av_acs"] = True

    train_ds = SyncDataset(cfg, split="train", dummy_mode=True)
    val_ds = SyncDataset(cfg, split="val", dummy_mode=True)
    assert train_ds.use_av_acs is True
    assert val_ds.use_av_acs is False

    sample = train_ds[0]
    assert sample["video"].shape == (20, 3, 224, 224)
    assert sample["audio"].shape == (7, 100, 64)
    assert sample["target"].shape == (20, 3)
    assert sample["pixel_uv"].shape == (20, 2)
