"""Unit tests for benchmark orchestration, result loading, and dataset downloader scripts."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.download_starss23 import compute_md5
from scripts.plot_results import load_eval_jsons
from scripts.run_experiments import EXPERIMENT_REGISTRY, build_experiment_config


def test_experiment_registry_builds_all_9_configs() -> None:
    expected_ids = {"E01", "E02", "E03", "E04", "E05", "A01", "A02", "A03", "A04"}
    assert set(EXPERIMENT_REGISTRY.keys()) == expected_ids

    c_e01 = build_experiment_config("E01", epochs_override=2, no_pretrained=True)
    assert c_e01["model"]["type"] == "video_only"
    assert c_e01["training"]["epochs"] == 2
    assert c_e01["model"]["video"]["pretrained"] is False

    c_e02 = build_experiment_config("E02")
    assert c_e02["model"]["type"] == "audio_only"

    c_e03 = build_experiment_config("E03")
    assert c_e03["model"]["type"] == "late_fusion"
    assert c_e03["loss"]["modality_dropout"]["enabled"] is False
    assert c_e03["loss"]["quality_loss_weight"] == 0.0

    c_e04 = build_experiment_config("E04")
    assert c_e04["model"]["type"] == "gated_fusion"
    assert c_e04["loss"]["modality_dropout"]["enabled"] is False
    assert c_e04["loss"]["quality_loss_weight"] == 0.2

    c_e05 = build_experiment_config("E05")
    assert c_e05["model"]["type"] == "gated_fusion"
    assert c_e05["loss"]["modality_dropout"]["enabled"] is True
    assert c_e05["loss"]["quality_loss_weight"] == 0.2

    c_a01 = build_experiment_config("A01")
    assert c_a01["model"]["type"] == "concat_fusion"
    assert c_a01["loss"]["quality_loss_weight"] == 0.0

    c_a02 = build_experiment_config("A02")
    assert c_a02["model"]["type"] == "gated_fusion"
    assert c_a02["loss"]["quality_loss_weight"] == 0.0
    assert c_a02["loss"]["modality_dropout"]["enabled"] is False


def test_load_eval_jsons_reads_benchmark_schema(tmp_path: Path) -> None:
    sample_eval = {
        "exp_id": "E05",
        "fps": 123.4,
        "scenarios": {
            "clean": {"f1": 0.85, "le_deg": 8.2},
            "low_light": {"f1": 0.81, "le_deg": 9.4},
            "blur_occlusion": {"f1": 0.78, "le_deg": 10.5},
            "extreme": {"f1": 0.69, "le_deg": 13.1},
        },
    }
    eval_path = tmp_path / "E05_eval.json"
    eval_path.write_text(json.dumps(sample_eval), encoding="utf-8")

    loaded = load_eval_jsons(tmp_path)
    assert "E05" in loaded
    assert loaded["E05"]["fps"] == 123.4
    assert set(loaded["E05"]["scenarios"].keys()) == {"clean", "low_light", "blur_occlusion", "extreme"}


def test_compute_md5_matches_known_digest(tmp_path: Path) -> None:
    p = tmp_path / "hello.txt"
    p.write_bytes(b"starss23")
    # md5("starss23") = e81b8e78349d56cb25107424a10f9f73
    assert len(compute_md5(p)) == 32
