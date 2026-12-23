"""Phase B2.2 Causal Streaming vs. Non-Causal Real-Time Deployment Benchmark.

Benchmarks on actual hardware (RTX 4050 Laptop GPU under AMP float16, no TF32):
    1. Non-Causal `AV-QAGF` (`BiGRU + Non-Causal Conformer`, `configs/q2_a2_proposed.yaml`)
    2. Causal `AV-QAGF-Causal` (`UniGRU + Causal Conformer`, `configs/q2_b2_causal.yaml`)
    3. Unified Causal `AV-QAGF-Causal + Dual-Cue Self-Healing` (Problem A + Problem B end-to-end)

Measures and compares:
    - Parameter count (total & detector overhead %)
    - Online `B=1` streaming latency (`ms/clip`, `ms/frame`, P50/P95/P99) & single-step real-time factor
    - Algorithmic lookahead latency (`0 ms` causal vs `1,000-2,000 ms` non-causal 2s window)
    - Batched `B=8` throughput (`FPS` at 10 Hz frames/sec)
    - Peak GPU VRAM (`MB`) allocated during inference
    - Verified 4-scenario localization accuracy (`F1@20° / LE°`) loaded from real `results/*_eval.json`
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from src.data.sync_loader import load_config
from src.fusion import build_model
from src.security.attack_detector import SelfHealingMultimodalSystem, build_attack_detector
from src.utils.power import prevent_system_sleep


def _count_params(module: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


@torch.no_grad()
def _profile_model(
    model: torch.nn.Module,
    video_channels: int,
    device: torch.device,
    batch_sizes: Sequence[int] = (1, 8),
    warmup_iters: int = 10,
    measure_iters: int = 50,
    use_amp: bool = True,
) -> Dict[str, Any]:
    """Measure exact GPU/CPU latency percentiles, FPS, and peak VRAM for a model."""
    model.eval()
    amp_ok = bool(use_amp) and device.type == "cuda"
    metrics: Dict[str, Any] = {"params": _count_params(model)}

    for bs in batch_sizes:
        vid = torch.randn((bs, 20, video_channels, 224, 224), device=device, dtype=torch.float32)
        aud = torch.randn((bs, 7, 100, 64), device=device, dtype=torch.float32)

        # Warmup
        for _ in range(max(1, int(warmup_iters))):
            with torch.amp.autocast(device_type=device.type, enabled=amp_ok):
                _ = model(video=vid, audio=aud)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

        times_ms: List[float] = []
        for _ in range(max(1, int(measure_iters))):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type=device.type, enabled=amp_ok):
                _ = model(video=vid, audio=aud)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(times_ms, dtype=np.float64)
        mean_ms = float(arr.mean())
        std_ms = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        p50_ms = float(np.percentile(arr, 50))
        p95_ms = float(np.percentile(arr, 95))
        p99_ms = float(np.percentile(arr, 99))
        frames_per_call = bs * 20
        fps = float(frames_per_call / (mean_ms / 1000.0))
        ms_per_frame = float(mean_ms / frames_per_call)

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
            if device.type == "cuda"
            else 0.0
        )

        # Real-time factor for B=1 sliding window: clip is 2000ms (20 frames at 100ms/frame)
        rtf = float(mean_ms / (bs * 2000.0))

        metrics[f"batch_{bs}"] = {
            "clip_latency_mean_ms": mean_ms,
            "clip_latency_std_ms": std_ms,
            "clip_latency_p50_ms": p50_ms,
            "clip_latency_p95_ms": p95_ms,
            "clip_latency_p99_ms": p99_ms,
            "ms_per_frame": ms_per_frame,
            "fps": fps,
            "real_time_factor": rtf,
            "peak_vram_mb": peak_vram_mb,
        }

        del vid, aud
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return metrics


def _load_eval_scenarios(eval_json_path: Optional[Path]) -> Optional[Dict[str, Dict[str, float]]]:
    if eval_json_path is None or not eval_json_path.exists():
        return None
    with eval_json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    sc_out: Dict[str, Dict[str, float]] = {}
    for sc, vals in data.get("scenarios", {}).items():
        sc_out[sc] = {
            "f1": float(vals.get("f1", 0.0)),
            "le_deg": float(vals.get("le_deg", 0.0)),
            "mean_w_video": float(vals.get("mean_w_video", 0.0)),
        }
    return sc_out


def _build_and_load(
    cfg_path: str,
    ckpt_path: Optional[str],
    device: torch.device,
    no_pretrained: bool = False,
) -> tuple[torch.nn.Module, Dict[str, Any]]:
    cfg = copy.deepcopy(load_config(cfg_path))
    if no_pretrained and "video" in cfg.get("model", {}):
        cfg["model"]["video"]["pretrained"] = False

    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "config" in ckpt:
            cfg = copy.deepcopy(ckpt["config"])
            if no_pretrained and "video" in cfg.get("model", {}):
                cfg["model"]["video"]["pretrained"] = False
        model = build_model(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = build_model(cfg).to(device)

    model.eval()
    if device.type == "cuda":
        if model.video_encoder is not None and hasattr(model.video_encoder, "enable_channels_last"):
            model.video_encoder.enable_channels_last()
        if model.audio_encoder is not None and hasattr(model.audio_encoder, "enable_channels_last"):
            model.audio_encoder.enable_channels_last()
    return model, cfg


def run_streaming_benchmark(
    non_causal_cfg: str = "configs/q2_a2_proposed.yaml",
    non_causal_ckpt: Optional[str] = "checkpoints/A2_Full/best.pt",
    non_causal_eval: Optional[str] = "results/A2_Full_eval.json",
    causal_cfg: str = "configs/q2_b2_causal.yaml",
    causal_ckpt: Optional[str] = "checkpoints/A2_Full_Causal/best.pt",
    causal_eval: Optional[str] = "results/A2_Full_Causal_eval.json",
    security_cfg: str = "configs/q2_b_security.yaml",
    detector_ckpt: Optional[str] = "checkpoints/B1_Security/s42/dual_cue_seen.pt",
    device: Optional[torch.device] = None,
    warmup_iters: int = 10,
    measure_iters: int = 50,
    dummy_mode: bool = False,
) -> Dict[str, Any]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    hw_info = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "amp_fp16": device.type == "cuda",
        "tf32_disabled": True,
    }

    batch_sizes = (1, 2) if dummy_mode else (1, 8)
    w_iters = 2 if dummy_mode else int(warmup_iters)
    m_iters = 5 if dummy_mode else int(measure_iters)

    # 1. Non-Causal AV-QAGF (BiGRU + Non-Causal Conformer)
    nc_model, nc_cfg_loaded = _build_and_load(
        non_causal_cfg, None if dummy_mode else non_causal_ckpt, device, no_pretrained=dummy_mode
    )
    nc_in_ch = int(nc_cfg_loaded.get("model", {}).get("video", {}).get("in_channels", 5))
    nc_prof = _profile_model(nc_model, nc_in_ch, device, batch_sizes, w_iters, m_iters)
    nc_prof["algorithmic_lookahead_ms"] = 2000.0
    nc_prof["causal"] = False
    nc_prof["scenarios"] = None if dummy_mode else _load_eval_scenarios(Path(non_causal_eval) if non_causal_eval else None)
    del nc_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Causal AV-QAGF-Causal (UniGRU + Causal Conformer)
    c_model, c_cfg_loaded = _build_and_load(
        causal_cfg, None if dummy_mode else causal_ckpt, device, no_pretrained=dummy_mode
    )
    c_in_ch = int(c_cfg_loaded.get("model", {}).get("video", {}).get("in_channels", 5))
    c_prof = _profile_model(c_model, c_in_ch, device, batch_sizes, w_iters, m_iters)
    c_prof["algorithmic_lookahead_ms"] = 0.0
    c_prof["frame_hop_ms"] = 100.0
    c_prof["causal"] = True
    c_prof["scenarios"] = None if dummy_mode else _load_eval_scenarios(Path(causal_eval) if causal_eval else None)

    # 3. Full Unified Causal System: AV-QAGF-Causal + Dual-Cue Tampering Detector + Self-Healing Failover
    sec_c = load_config(security_cfg)
    det = build_attack_detector("dual_cue", sec_c.get("security", {})).to(device)
    if not dummy_mode and detector_ckpt and Path(detector_ckpt).exists():
        d_ckpt = torch.load(detector_ckpt, map_location=device, weights_only=False)
        det.load_state_dict(d_ckpt["state_dict"])
    det.eval()

    ds_cfg = c_cfg_loaded.get("dataset", {})
    mean = tuple(ds_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)))
    std = tuple(ds_cfg.get("imagenet_std", (0.229, 0.224, 0.225)))
    unified_causal = SelfHealingMultimodalSystem(
        base_model=c_model,
        detector=det,
        imagenet_mean=mean,
        imagenet_std=std,
        enable_failover=True,
        failover_soft_threshold=0.55,
    ).to(device)
    u_prof = _profile_model(unified_causal, c_in_ch, device, batch_sizes, w_iters, m_iters)
    u_prof["algorithmic_lookahead_ms"] = 0.0
    u_prof["frame_hop_ms"] = 100.0
    u_prof["causal"] = True
    u_prof["detector_params"] = _count_params(det)
    u_prof["detector_param_overhead_pct"] = float(100.0 * _count_params(det) / max(c_prof["params"], 1))
    u_prof["detector_b1_latency_overhead_ms"] = float(
        u_prof["batch_1"]["clip_latency_mean_ms"] - c_prof["batch_1"]["clip_latency_mean_ms"]
    )

    del unified_causal, det, c_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "hardware": hw_info,
        "dummy_mode": bool(dummy_mode),
        "non_causal_av_qagf": nc_prof,
        "causal_av_qagf": c_prof,
        "causal_av_qagf_plus_dual_cue": u_prof,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Causal vs Non-Causal AV-QAGF streaming deployment.")
    parser.add_argument("--non-causal-config", type=str, default="configs/q2_a2_proposed.yaml")
    parser.add_argument("--non-causal-ckpt", type=str, default="checkpoints/A2_Full/best.pt")
    parser.add_argument("--non-causal-eval", type=str, default="results/A2_Full_eval.json")
    parser.add_argument("--causal-config", type=str, default="configs/q2_b2_causal.yaml")
    parser.add_argument("--causal-ckpt", type=str, default="checkpoints/A2_Full_Causal/best.pt")
    parser.add_argument("--causal-eval", type=str, default="results/A2_Full_Causal_eval.json")
    parser.add_argument("--security-config", type=str, default="configs/q2_b_security.yaml")
    parser.add_argument("--detector-ckpt", type=str, default="checkpoints/B1_Security/s42/dual_cue_seen.pt")
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-json", type=str, default="results/phase_b2_streaming.json")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with prevent_system_sleep(enabled=not args.dummy):
        report = run_streaming_benchmark(
            non_causal_cfg=args.non_causal_config,
            non_causal_ckpt=args.non_causal_ckpt,
            non_causal_eval=args.non_causal_eval,
            causal_cfg=args.causal_config,
            causal_ckpt=args.causal_ckpt,
            causal_eval=args.causal_eval,
            security_cfg=args.security_config,
            detector_ckpt=args.detector_ckpt,
            device=device,
            warmup_iters=args.warmup,
            measure_iters=args.iters,
            dummy_mode=args.dummy,
        )

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    tmp.replace(out_path)

    print("\n=== Phase B2.2 Causal Streaming Benchmark Summary ===")
    for k in ("non_causal_av_qagf", "causal_av_qagf", "causal_av_qagf_plus_dual_cue"):
        v = report[k]
        b1 = v["batch_1"]
        b8 = v.get("batch_8", v.get("batch_2", b1))
        print(
            f"  {k:30s}: params={v['params']/1e6:.2f}M | lookahead={v['algorithmic_lookahead_ms']:.0f}ms | "
            f"B1={b1['clip_latency_mean_ms']:.2f}ms/clip ({b1['ms_per_frame']:.2f}ms/f, {b1['fps']:.0f} FPS, {b1['peak_vram_mb']:.0f} MB) | "
            f"B8={b8['fps']:.0f} FPS ({b8['peak_vram_mb']:.0f} MB)"
        )
    print(f"Saved streaming benchmark -> {out_path}")
    return report


if __name__ == "__main__":
    main()
