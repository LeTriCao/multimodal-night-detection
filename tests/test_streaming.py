"""Unit tests for Phase B2.2 Causal Streaming Architecture (UniGRU + Causal Conformer) & Benchmark."""

from __future__ import annotations

import copy

import torch

from scripts.benchmark_streaming import run_streaming_benchmark
from src.data.audio_features import FOAFeatureExtractor
from src.data.sync_loader import load_config
from src.fusion import build_model
from src.modalities.audio_encoder import AudioEncoder
from src.modalities.conformer_audio import ResNetConformerAudioEncoder
from src.modalities.video_encoder import VideoEncoder
from src.security.attack_detector import SelfHealingMultimodalSystem, build_attack_detector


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


def test_end_to_end_raw_waveform_to_self_healing_zero_future_leakage() -> None:
    """Verify strict 0.0 ms future lookahead from raw 24 kHz FOA waveform through Causal DSP,
    AV-QAGF-Causal, Dual-Cue Detector, and Self-Healing Failover.
    """
    torch.manual_seed(19)
    cfg = copy.deepcopy(load_config("configs/q2_b2_causal.yaml"))
    cfg["model"]["video"]["pretrained"] = False
    cfg.setdefault("audio", {})["causal_dsp"] = True

    dsp = FOAFeatureExtractor.from_config(cfg).eval()
    base_model = build_model(cfg).eval()
    det = build_attack_detector("dual_cue").eval()
    det.fit_clean_reference(torch.randn(6, 20, 21) * 0.2)
    sh_sys = SelfHealingMultimodalSystem(base_model, det, enable_failover=True, failover_soft_threshold=0.55).eval()

    # 2.0s @ 24 kHz = 48,000 samples; first 1.0s = samples 0..23,999 -> STFT frames 0..49 -> 10Hz frames 0..9
    wav_a = torch.randn(2, 4, 48000) * 0.25
    wav_b = wav_a.clone()
    wav_b[:, :, 24000:] += 9.0  # Perturb strictly future waveform samples (t >= 1.0 s)

    vid_a = torch.randn(2, 20, 5, 224, 224)
    vid_b = vid_a.clone()
    vid_b[:, 10:] -= 8.0  # Perturb strictly future video frames (t >= 1.0 s)

    with torch.no_grad():
        feat_a = dsp(wav_a)
        feat_b = dsp(wav_b)
        assert feat_a.shape == (2, 7, 100, 64)
        assert torch.allclose(feat_a[:, :, :50, :], feat_b[:, :, :50, :], atol=1e-6), (
            "Causal FOAFeatureExtractor leaked future raw waveform samples into past STFT/Log-Mel frames!"
        )

        out_a = sh_sys(video=vid_a, audio=feat_a)
        out_b = sh_sys(video=vid_b, audio=feat_b)

    assert torch.allclose(out_a["pred"][:, :10], out_b["pred"][:, :10], atol=1e-5)
    assert torch.allclose(out_a["weights"][:, :10], out_b["weights"][:, :10], atol=1e-5)
    assert torch.allclose(out_a["attack_prob"][:, :10], out_b["attack_prob"][:, :10], atol=1e-6)


def test_streaming_benchmark_dummy_smoke() -> None:
    report = run_streaming_benchmark(
        device=torch.device("cpu"),
        dummy_mode=True,
    )
    assert report["non_causal_av_qagf"]["algorithmic_lookahead_ms"] == 2000.0
    assert report["causal_av_qagf"]["algorithmic_lookahead_ms"] == 0.0
    assert report["causal_av_qagf_plus_dual_cue"]["detector_params"] == 140_050
    assert report["causal_av_qagf"]["batch_1"]["fps"] > 0.0
    assert "unbuffered_100ms_step_rtf" in report["causal_av_qagf"]["batch_1"]
    assert report["causal_av_qagf_plus_dual_cue"]["live_100ms_step_profile"]["frame_hop_budget_ms"] == 100.0
