"""Unit tests for the Interactive FastAPI Web Demo, External Upload Pipeline & H.264 MP4 Renderer."""

from __future__ import annotations

import time
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from scripts.render_demo_video import render_showcase_video, write_h264_mp4
from scripts.run_demo import create_demo_app, parse_args
from src.data.audio_features import FOAFeatureExtractor
from src.data.sync_loader import az_el_to_pixel_uv
from src.demo.engine import (
    MODEL_FAILOVER_THRESHOLD,
    UI_ALERT_SMOOTH_FRAMES,
    UI_ALERT_THRESHOLD,
    DemoEngine,
    causal_smooth_series,
    cleanup_old_uploads,
    extract_sliding_2s_foa_features,
    pixel_uv_to_az_el,
)


@pytest.fixture(scope="module")
def dummy_demo_engine() -> DemoEngine:
    return DemoEngine(
        model_ckpt_path=None,
        detector_ckpt_path=None,
        dummy_mode=True,
        device="cpu",
    )


def _create_synthetic_mp4(path: Path, n_frames: int = 30, fps: float = 10.0) -> Path:
    """Create a synthetic 360-deg MP4 with a bright moving person-like blob."""
    frames = []
    h, w = 160, 320
    for k in range(n_frames):
        img = np.full((h, w, 3), 24, dtype=np.uint8)
        cx = int(60 + k * 6) % w
        cy = h // 2
        cv2.circle(img, (cx, cy), 18, (245, 225, 200), -1)
        frames.append(img)
    write_h264_mp4(frames, output_path=path, fps=fps)
    return path


def _create_synthetic_foa_wav(path: Path, duration_sec: float = 3.0, sr: int = 24000, channels: int = 4) -> Path:
    """Create a synthetic multi-channel PCM16 WAV file."""
    n_samples = int(round(duration_sec * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    data = np.stack([sig * (1.0 - 0.1 * c) for c in range(channels)], axis=-1)  # [N, C]
    pcm16 = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


def _create_synthetic_starss_csv(path: Path, n_frames: int = 30) -> Path:
    rows = [f"{k},0,0,{round(-20.0 + k * 2.0, 1)},5.0,150" for k in range(n_frames)]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_causal_3frame_smoother_has_zero_future_leakage() -> None:
    raw = [0.0, 0.0, 0.0, 0.0, 0.0, 0.90, 0.90, 0.90, 0.0, 0.0]
    sm = causal_smooth_series(raw, window=UI_ALERT_SMOOTH_FRAMES)
    assert len(sm) == len(raw)
    assert all(v == 0.0 for v in sm[:5])
    assert sm[5] == pytest.approx(0.30, abs=1e-6)
    assert sm[6] == pytest.approx(0.60, abs=1e-6)
    assert sm[7] == pytest.approx(0.90, abs=1e-6)
    assert MODEL_FAILOVER_THRESHOLD == pytest.approx(0.55)
    assert UI_ALERT_THRESHOLD == pytest.approx(0.65)


def test_sliding_2s_foa_extractor_normalizes_over_full_2s_window() -> None:
    torch.manual_seed(42)
    extractor = FOAFeatureExtractor(sample_rate=24000, target_frames=100, causal=True)
    ref_2s_extractor = FOAFeatureExtractor(sample_rate=24000, target_frames=100, causal=False)
    stream_wav = torch.randn(4, 72000)
    feat = extract_sliding_2s_foa_features(
        waveform_or_path=stream_wav,
        extractor=extractor,
        window_sec=2.0,
        sample_rate=24000,
        end_sample=60000,
    )
    expected = ref_2s_extractor(stream_wav[:, 12000:60000])
    assert feat.shape == (7, 100, 64)
    assert torch.isfinite(feat).all()
    assert torch.allclose(feat, expected, atol=1e-6)
    lm = feat[:4]
    assert abs(float(lm.mean().item())) < 0.05
    assert float(lm.std().item()) == pytest.approx(1.0, abs=0.05)
    assert extractor.causal is True


def test_pixel_uv_to_az_el_exact_roundtrip_and_upload_cleanup(tmp_path: Path) -> None:
    for az, el in ((0.0, 0.0), (90.0, 25.0), (-135.0, -30.0), (179.0, 60.0)):
        u, v = az_el_to_pixel_uv(az, el)
        az2, el2 = pixel_uv_to_az_el(u, v)
        assert az2 == pytest.approx(az, abs=1e-4)
        assert el2 == pytest.approx(el, abs=1e-4)

    # Create 4 session folders and verify LRU cap keeps newest 2
    for i in range(4):
        d = tmp_path / f"ext_sess_{i}"
        d.mkdir()
        (d / "dummy.txt").write_text("x", encoding="utf-8")
        time.sleep(0.02)
    removed = cleanup_old_uploads(tmp_path, max_age_sec=3600.0, max_sessions=2)
    assert removed == 2
    assert len([p for p in tmp_path.iterdir() if p.is_dir()]) == 2


def test_demo_engine_clip_and_video_render_pipeline(
    dummy_demo_engine: DemoEngine,
    tmp_path: Path,
) -> None:
    res = dummy_demo_engine.run_clip(
        sample_idx=1,
        scenario="blur_occlusion",
        attack_type="spatial_redirection",
        attack_onset_sec=0.6,
        use_sliding_2s_raw_audio=True,
    )
    assert res["audio_pipeline"] == "sliding_2s_raw_foa"
    assert res["t_start"] == 6
    assert len(res["telemetry"]) == 20
    assert len(res["frames_jpeg_b64"]) == 20
    assert res["thresholds"]["tau_failover"] == pytest.approx(0.55)
    assert res["thresholds"]["tau_alert"] == pytest.approx(0.65)

    mp4_path = tmp_path / "test_showcase.mp4"
    kf_dir = tmp_path / "keyframes"
    info = render_showcase_video(
        engine=dummy_demo_engine,
        output_path=mp4_path,
        start_idx=0,
        total_seconds=4.0,
        fps=10.0,
        save_keyframes_dir=kf_dir,
    )
    assert mp4_path.exists()
    assert info["num_frames"] == 40
    assert info["size_bytes"] > 2048
    assert len(list(kf_dir.glob("*.png"))) == 4

    cap = cv2.VideoCapture(str(mp4_path))
    assert cap.isOpened()
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None
    assert frame.shape == (720, 1280, 3)


def test_fastapi_demo_endpoints_and_1click_export(
    dummy_demo_engine: DemoEngine,
    tmp_path: Path,
) -> None:
    cli_args = parse_args(["--no-browser", "--port", "7899", "--dummy"])
    assert cli_args.no_browser is True
    assert cli_args.port == 7899

    rep_dir = tmp_path / "report_mock"
    (rep_dir / "figures").mkdir(parents=True)
    (rep_dir / "summary_report.html").write_text(
        '<html><body><img src="figures/fig1.png"/></body></html>', encoding="utf-8"
    )
    (rep_dir / "figures" / "fig1.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    app = create_demo_app(
        engine=dummy_demo_engine,
        dummy_mode=True,
        output_dir=tmp_path / "out",
        upload_dir=tmp_path / "uploads",
        report_dir=rep_dir,
    )
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Kịch Bản Dẫn Chuyện 1-Click" in r_home.text
    assert "Thuyết Minh AI Theo Thời Gian Thực" in r_home.text
    assert 'id="btnReportLink"' in r_home.text

    r_rep = client.get("/report")
    assert r_rep.status_code == 200
    assert "/report/figures/fig1.png" in r_rep.text
    assert client.get("/report/figures/fig1.png").status_code == 200

    # Also verify graceful auto-hide when no local report exists (clean public clone)
    empty_rep_dir = tmp_path / "empty_reports"
    empty_rep_dir.mkdir()
    app_no_rep = create_demo_app(
        engine=dummy_demo_engine,
        dummy_mode=True,
        output_dir=tmp_path / "out_norep",
        upload_dir=tmp_path / "uploads_norep",
        report_dir=empty_rep_dir,
    )
    client_no_rep = TestClient(app_no_rep)
    assert client_no_rep.get("/api/meta").json()["report_available"] is False
    assert client_no_rep.get("/report").status_code == 404

    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200
    meta = r_meta.json()
    assert meta["tau_failover"] == pytest.approx(0.55)
    assert meta["tau_alert"] == pytest.approx(0.65)
    assert len(meta["scenarios"]) == 4
    assert len(meta["attacks"]) == 8
    assert len(meta["presets"]) >= 4

    r_eval = client.post(
        "/api/evaluate",
        json={
            "sample_idx": 0,
            "scenario": "clean",
            "attack_type": "freeze_frame",
            "attack_onset_sec": 0.5,
            "use_sliding_2s_raw_audio": False,
        },
    )
    assert r_eval.status_code == 200
    assert len(r_eval.json()["telemetry"]) == 20

    r_bad = client.post(
        "/api/evaluate",
        json={"sample_idx": 0, "scenario": "invalid_mode", "attack_type": "clean"},
    )
    assert r_bad.status_code == 400

    r_exp = client.post(
        "/api/export_video",
        json={
            "mode": "clip",
            "sample_idx": 0,
            "scenario": "clean",
            "attack_type": "spatial_redirection",
            "attack_onset_sec": 0.6,
        },
    )
    assert r_exp.status_code == 200
    exp_json = r_exp.json()
    assert exp_json["status"] == "ok"
    assert client.get(exp_json["download_url"]).status_code == 200
    assert client.get("/api/video/nonexistent.mp4").status_code == 404


def test_external_upload_mode1_mp4_foa_wav_csv_and_reeval(
    dummy_demo_engine: DemoEngine,
    tmp_path: Path,
) -> None:
    mp4_file = _create_synthetic_mp4(tmp_path / "ext_room.mp4", n_frames=30, fps=10.0)
    wav_file = _create_synthetic_foa_wav(tmp_path / "ext_room.wav", duration_sec=3.0, channels=4)
    csv_file = _create_synthetic_starss_csv(tmp_path / "ext_room.csv", n_frames=30)

    upload_dir = tmp_path / "demo_uploads"
    app = create_demo_app(
        engine=dummy_demo_engine,
        dummy_mode=True,
        output_dir=tmp_path / "out",
        upload_dir=upload_dir,
    )
    client = TestClient(app)

    with mp4_file.open("rb") as fv, wav_file.open("rb") as fa, csv_file.open("rb") as fc:
        r_up = client.post(
            "/api/upload_external",
            files={
                "video_file": ("ext_room.mp4", fv, "video/mp4"),
                "audio_file": ("ext_room.wav", fa, "audio/wav"),
                "csv_file": ("ext_room.csv", fc, "text/csv"),
            },
            data={
                "start_sec": "0.5",
                "scenario": "clean",
                "attack_type": "spatial_redirection",
                "attack_onset_sec": "0.6",
            },
        )
    assert r_up.status_code == 200
    data = r_up.json()
    assert data["source_type"] == "external"
    assert data["audio_mode"] == "real_foa_4ch"
    assert data["gt_source"] == "csv_ground_truth"
    assert data["has_csv_gt"] is True
    assert data["start_sec"] == pytest.approx(0.5)
    assert len(data["telemetry"]) == 20
    assert len(data["frames_jpeg_b64"]) == 20
    uid = data["upload_id"]
    assert (upload_dir / uid).exists()

    # Re-evaluate same upload session with Blur+Occlusion & Freeze-Frame without re-uploading
    r_re = client.post(
        "/api/evaluate_external",
        json={
            "upload_id": uid,
            "start_sec": 0.2,
            "scenario": "blur_occlusion",
            "attack_type": "freeze_frame",
            "attack_onset_sec": 0.8,
        },
    )
    assert r_re.status_code == 200
    re_data = r_re.json()
    assert re_data["scenario"] == "blur_occlusion"
    assert re_data["attack_type"] == "freeze_frame"
    assert re_data["t_start"] == 8

    # Export external uploaded clip as MP4
    r_exp = client.post(
        "/api/export_video",
        json={
            "mode": "external",
            "upload_id": uid,
            "start_sec": 0.2,
            "scenario": "clean",
            "attack_type": "spatial_redirection",
            "attack_onset_sec": 0.6,
        },
    )
    assert r_exp.status_code == 200
    assert client.get(r_exp.json()["download_url"]).status_code == 200


def test_external_upload_mode2_standalone_mp4_simulated_foa_badge(
    dummy_demo_engine: DemoEngine,
    tmp_path: Path,
) -> None:
    mp4_file = _create_synthetic_mp4(tmp_path / "phone_clip.mp4", n_frames=25, fps=10.0)
    app = create_demo_app(
        engine=dummy_demo_engine,
        dummy_mode=True,
        output_dir=tmp_path / "out",
        upload_dir=tmp_path / "demo_uploads",
    )
    client = TestClient(app)

    with mp4_file.open("rb") as fv:
        r_up = client.post(
            "/api/upload_external",
            files={"video_file": ("phone_clip.mp4", fv, "video/mp4")},
            data={
                "start_sec": "0.0",
                "scenario": "low_light",
                "attack_type": "laser_dazzling",
                "attack_onset_sec": "0.7",
            },
        )
    assert r_up.status_code == 200
    data = r_up.json()
    assert data["source_type"] == "external"
    assert data["audio_mode"] == "simulated_foa_from_yolo"
    assert "FOA mô phỏng từ quỹ đạo người đầu clip" in data["audio_badge_vi"]
    assert data["yolo_detected_frames"] >= 15
    assert data["t_start"] == 7
    assert len(data["telemetry"]) == 20
    assert len(data["frames_jpeg_b64"]) == 20
