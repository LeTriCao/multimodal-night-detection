"""Unit tests for Luồng 1: FOA audio features, SyncDataset (STARSS23 + dummy), and Degradation."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.data.audio_features import (
    FOAFeatureExtractor,
    add_awgn_snr,
    load_foa_wav,
    synthesize_directional_foa_clip,
)
from src.data.degradation import (
    VALID_SCENARIOS,
    DegradationTransform,
    unnormalize_imagenet,
)
from src.data.sync_loader import (
    SyncDataset,
    accdoa_to_az_el,
    az_el_to_accdoa,
    az_el_to_pixel_uv,
    load_config,
    parse_starss23_metadata,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_config_loading_and_merge() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "fusion.yaml")
    assert cfg["seed"] == 42
    assert cfg["dataset"]["person_class_ids"] == [0, 1, 2, 4, 6]
    assert cfg["audio"]["sample_rate"] == 24000
    assert cfg["audio"]["n_fft"] == 1024
    assert cfg["audio"]["hop_length"] == 480
    assert cfg["audio"]["n_mels"] == 64
    assert cfg["model"]["type"] == "gated_fusion"


def test_foa_feature_extractor_shapes_and_direction() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "dataset.yaml")
    extractor = FOAFeatureExtractor.from_config(cfg)

    # Pure plane-wave source at azimuth=+60 deg, elevation=+15 deg
    az_deg, el_deg = 60.0, 15.0
    x, y, z = az_el_to_accdoa(az_deg, el_deg)
    target = torch.tensor([[x, y, z]], dtype=torch.float32).repeat(20, 1)

    gen = torch.Generator().manual_seed(42)
    wav = synthesize_directional_foa_clip(
        target_accdoa=target,
        sample_rate=24000,
        clip_duration_sec=2.0,
        generator=gen,
        ambient_noise_std=0.001,
    )
    assert wav.shape == (4, 48000)

    feat_single = extractor(wav)
    assert feat_single.shape == (7, 100, 64)
    assert feat_single.dtype == torch.float32
    assert torch.isfinite(feat_single).all()

    # Verify active intensity vector aligns closely with ground-truth (x, y, z)
    iv = feat_single[4:]  # [3, 100, 64]
    iv_norm = torch.linalg.norm(iv, dim=0)
    assert (iv_norm <= 1.0 + 1e-4).all()

    # Check direction in the strongest Mel energy bands
    mel_energy = feat_single[0]  # [100, 64]
    strong_mask = mel_energy > mel_energy.quantile(0.85)
    mean_iv = iv[:, strong_mask].mean(dim=-1)
    mean_iv = mean_iv / torch.linalg.norm(mean_iv).clamp(min=1e-6)
    cos_sim = float((mean_iv * torch.tensor([x, y, z])).sum().item())
    assert cos_sim > 0.90, f"Intensity vector misaligned with source direction (cos_sim={cos_sim:.3f})"

    # Batched forward pass
    batch_wav = wav.unsqueeze(0).repeat(3, 1, 1)
    feat_batch = extractor(batch_wav)
    assert feat_batch.shape == (3, 7, 100, 64)
    assert torch.allclose(feat_batch[0], feat_single, atol=1e-5)


def test_load_foa_wav_random_access_and_padding(tmp_path: Path) -> None:
    wav_path = tmp_path / "test_foa.wav"
    sr = 24000
    n_samples = sr * 3  # 3.0 seconds
    data = np.zeros((n_samples, 4), dtype=np.int16)
    data[:, 0] = 10000
    data[:, 3] = -5000

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(4)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(data.tobytes())

    clip = load_foa_wav(wav_path, start_sec=0.5, duration_sec=2.0, target_sr=24000, n_channels=4)
    assert clip.shape == (4, 48000)
    assert clip[0].mean().item() > 0.25
    assert clip[3].mean().item() < -0.10

    # Tail slice beyond end of file must zero-pad cleanly to exact 48,000 samples
    tail = load_foa_wav(wav_path, start_sec=2.5, duration_sec=2.0, target_sr=24000, n_channels=4)
    assert tail.shape == (4, 48000)
    assert torch.allclose(tail[:, 12000:], torch.zeros_like(tail[:, 12000:]))


def test_geometry_and_metadata_parser(tmp_path: Path) -> None:
    # Coordinate convention sanity checks from PLAN.md Section 2
    assert az_el_to_pixel_uv(0.0, 0.0) == pytest.approx((0.5, 0.5))
    assert az_el_to_pixel_uv(90.0, 0.0) == pytest.approx((0.25, 0.5))
    assert az_el_to_pixel_uv(-90.0, 0.0) == pytest.approx((0.75, 0.5))
    assert az_el_to_pixel_uv(0.0, 45.0) == pytest.approx((0.5, 0.25))

    x, y, z = az_el_to_accdoa(45.0, -30.0)
    assert math.isclose(x * x + y * y + z * z, 1.0, rel_tol=1e-6)
    az_out, el_out = accdoa_to_az_el(torch.tensor([[x, y, z]]))
    assert az_out.item() == pytest.approx(45.0, abs=1e-3)
    assert el_out.item() == pytest.approx(-30.0, abs=1e-3)

    # STARSS23 CSV parsing (mixed 5-col and 6-col rows, non-person classes filtered out)
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "frame,class,source,az,el,dist\n"
        "0,3,0,10,5,120\n"          # class 3 (Telephone) -> ignore
        "0,2,1,20,0,100\n"          # class 2 (Clapping) -> person
        "0,0,2,-45,10,150\n"        # class 0 (Female speech) -> higher priority than clapping
        "1,6,0,90,-15\n"            # 5-column format, class 6 (Footsteps) -> person
        "2,11,0,0,0,80\n",          # class 11 (Water tap) -> ignore
        encoding="utf-8",
    )
    parsed = parse_starss23_metadata(csv_path)
    assert set(parsed.keys()) == {0, 1}
    assert parsed[0] == pytest.approx((-45.0, 10.0))
    assert parsed[1] == pytest.approx((90.0, -15.0))


def test_sync_dataset_dummy_interface_contract() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "dataset.yaml")
    ds = SyncDataset(cfg=cfg, split="val", degradation_mode="clean", dummy_mode=True)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    batch = next(iter(loader))

    assert batch["video"].shape == (4, 20, 3, 224, 224)
    assert batch["audio"].shape == (4, 7, 100, 64)
    assert batch["target"].shape == (4, 20, 3)
    assert batch["pixel_uv"].shape == (4, 20, 2)
    assert batch["video"].dtype == torch.float32
    assert batch["audio"].dtype == torch.float32
    assert batch["target"].dtype == torch.float32
    assert batch["pixel_uv"].dtype == torch.float32

    assert "clip_id" in batch["meta"]
    assert "start_sec" in batch["meta"]
    assert "degradation_mode" in batch["meta"]
    assert all(m == "clean" for m in batch["meta"]["degradation_mode"])

    # Active frames must have unit ACCDOA norm and valid UV in [0, 1]; inactive must be (0,0,0) and (-1,-1)
    norms = torch.linalg.norm(batch["target"], dim=-1)
    active = norms > 0.5
    inactive = ~active
    if active.any():
        assert torch.allclose(norms[active], torch.ones_like(norms[active]), atol=1e-4)
        assert (batch["pixel_uv"][active] >= 0.0).all()
        assert (batch["pixel_uv"][active] <= 1.0).all()
    if inactive.any():
        assert torch.allclose(norms[inactive], torch.zeros_like(norms[inactive]), atol=1e-6)
        assert torch.allclose(batch["pixel_uv"][inactive], torch.full_like(batch["pixel_uv"][inactive], -1.0))


def test_degradation_all_scenarios_reproducible_and_valid() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "dataset.yaml")
    deg = DegradationTransform(cfg)
    ds_clean = SyncDataset(cfg=cfg, split="val", degradation_mode="clean", dummy_mode=True)

    # Find a sample with an active person
    sample = None
    for i in range(len(ds_clean)):
        item = ds_clean[i]
        if (torch.linalg.norm(item["target"], dim=-1) > 0.5).any():
            sample = item
            break
    assert sample is not None

    clean_v = sample["video"]
    clean_a = sample["audio"]
    uv = sample["pixel_uv"]

    # Check all 4 scenarios produce finite outputs of identical shape & deterministic seed=42
    for mode in VALID_SCENARIOS:
        v1, a1, info1 = deg(clean_v, clean_a, uv, mode=mode, sample_idx=7, raw_audio=False)
        v2, a2, info2 = deg(clean_v, clean_a, uv, mode=mode, sample_idx=7, raw_audio=False)
        assert v1.shape == clean_v.shape
        assert a1.shape == clean_a.shape
        assert torch.isfinite(v1).all()
        assert torch.isfinite(a1).all()
        assert torch.allclose(v1, v2)
        assert torch.allclose(a1, a2)
        assert info1 == info2

    # Low-light must substantially reduce mean pixel luminance in [0, 1] space
    v_ll, a_ll, _ = deg(clean_v, clean_a, uv, mode="low_light", sample_idx=7)
    clean_lum = unnormalize_imagenet(clean_v).mean().item()
    ll_lum = unnormalize_imagenet(v_ll).mean().item()
    assert ll_lum < clean_lum * 0.65
    assert torch.allclose(a_ll, clean_a)

    # Occlusion sweep (0.0 vs 0.5 vs 1.0) progressively masks the person region
    v_occ0, _, _ = deg(clean_v, clean_a, uv, mode="clean", sample_idx=7, occlusion_ratio=0.0)
    v_occ50, _, _ = deg(clean_v, clean_a, uv, mode="clean", sample_idx=7, occlusion_ratio=0.5)
    v_occ100, _, _ = deg(clean_v, clean_a, uv, mode="clean", sample_idx=7, occlusion_ratio=1.0)
    assert torch.allclose(v_occ0, clean_v)
    diff50 = (v_occ50 - clean_v).abs().mean().item()
    diff100 = (v_occ100 - clean_v).abs().mean().item()
    assert diff100 > diff50 > 0.0

    # Extreme mode must alter both video and audio
    v_ex, a_ex, info_ex = deg(clean_v, clean_a, uv, mode="extreme", sample_idx=7)
    assert (v_ex - clean_v).abs().mean().item() > 0.1
    assert (a_ex - clean_a).abs().mean().item() > 0.05
    assert 0.0 <= info_ex["audio_snr_db"] <= 5.0

    # Batched degradation support
    v_b = clean_v.unsqueeze(0).repeat(2, 1, 1, 1, 1)
    a_b = clean_a.unsqueeze(0).repeat(2, 1, 1, 1)
    uv_b = uv.unsqueeze(0).repeat(2, 1, 1)
    v_bd, a_bd, _ = deg(v_b, a_b, uv_b, mode="extreme", sample_idx=10)
    assert v_bd.shape == v_b.shape
    assert a_bd.shape == a_b.shape

    # Verify raw waveform AWGN SNR accuracy
    wav = torch.randn(4, 48000)
    noisy = add_awgn_snr(wav, snr_db=3.0, generator=torch.Generator().manual_seed(42))
    sig_p = (wav ** 2).mean().item()
    noise_p = ((noisy - wav) ** 2).mean().item()
    measured_snr = 10.0 * math.log10(sig_p / noise_p)
    assert measured_snr == pytest.approx(3.0, abs=0.2)
