"""Unit tests for Phase B2.2 Causal Streaming Architecture (UniGRU + Causal Conformer) & Benchmark."""

from __future__ import annotations

import copy

import torch

from scripts.benchmark_streaming import run_streaming_benchmark
from src.data.sync_loader import load_config
from src.fusion import build_model
from src.modalities.audio_encoder import AudioEncoder
from src.modalities.conformer_audio import ResNetConformerAudioEncoder
from src.modalities.video_encoder import VideoEncoder


def test_causal_video_and_audio_encoders_have_zero_future_leakage() -> None:
    torch.manual_seed(42)

    # 1. Causal VideoEncoder (UniGRU)
    v_enc = VideoEncoder(
        pretrained=False,
        in_channels=5,
        feature_dim=256,
        gru_hidden=256,
        gru_layers=2,
        bidirectional=False,
        return_spatial_tokens=True,
    )
    v_enc.eval()
    vid_a = torch.randn(2, 20, 5, 224, 224)
    vid_b = vid_a.clone()
    vid_b[:, 10:] += 7.5  # Perturb strictly future frames t >= 10
    with torch.no_grad():
        vo_a = v_enc(vid_a)
        vo_b = v_enc(vid_b)
    assert torch.allclose(vo_a["features"][:, :10], vo_b["features"][:, :10], atol=1e-5)
    assert torch.allclose(vo_a["pred"][:, :10], vo_b["pred"][:, :10], atol=1e-5)
    assert torch.allclose(vo_a["quality"][:, :10], vo_b["quality"][:, :10], atol=1e-5)

    # 2. Causal ResNetConformerAudioEncoder (left-pad Conv2d + causal MHSA + causal DWConv1d)
    a_enc = ResNetConformerAudioEncoder(causal=True)
    a_enc.eval()
    aud_a = torch.randn(2, 7, 100, 64)
    aud_b = aud_a.clone()
    aud_b[:, :, 50:, :] += 6.0  # Perturb strictly future STFT frames (t >= 10 at 10 Hz)
    with torch.no_grad():
        ao_a = a_enc(aud_a)
        ao_b = a_enc(aud_b)
    assert torch.allclose(ao_a["features"][:, :10], ao_b["features"][:, :10], atol=1e-5)
    assert torch.allclose(ao_a["pred"][:, :10], ao_b["pred"][:, :10], atol=1e-5)
    assert torch.allclose(ao_a["quality"][:, :10], ao_b["quality"][:, :10], atol=1e-5)

    # 3. Causal CRNN AudioEncoder (UniGRU)
    crnn = AudioEncoder(gru_hidden=256, bidirectional=False)
    crnn.eval()
    with torch.no_grad():
        co = crnn(aud_a)
    assert co["features"].shape == (2, 20, 256)
    assert co["pred"].shape == (2, 20, 3)


def test_av_qagf_causal_config_strict_end_to_end_causality_and_backward() -> None:
    torch.manual_seed(7)
    cfg = copy.deepcopy(load_config("configs/q2_b2_causal.yaml"))
    cfg["model"]["video"]["pretrained"] = False
    model = build_model(cfg)
    model.eval()

    vid_a = torch.randn(2, 20, 5, 224, 224)
    aud_a = torch.randn(2, 7, 100, 64)
    vid_b = vid_a.clone()
    aud_b = aud_a.clone()
    vid_b[:, 12:] += 5.0
    aud_b[:, :, 60:, :] -= 4.0

    with torch.no_grad():
        out_a = model(video=vid_a, audio=aud_a)
        out_b = model(video=vid_b, audio=aud_b)

    assert torch.allclose(out_a["pred"][:, :12], out_b["pred"][:, :12], atol=1e-5)
    assert torch.allclose(out_a["weights"][:, :12], out_b["weights"][:, :12], atol=1e-5)

    # Verify clean gradient flow in train mode
    model.train()
    out_tr = model(video=vid_a, audio=aud_a)
    loss = out_tr["pred"].pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_streaming_benchmark_dummy_smoke() -> None:
    report = run_streaming_benchmark(
        device=torch.device("cpu"),
        dummy_mode=True,
    )
    assert report["non_causal_av_qagf"]["algorithmic_lookahead_ms"] == 2000.0
    assert report["causal_av_qagf"]["algorithmic_lookahead_ms"] == 0.0
    assert report["causal_av_qagf_plus_dual_cue"]["detector_params"] < 300_000
    assert report["causal_av_qagf"]["batch_1"]["fps"] > 0.0
