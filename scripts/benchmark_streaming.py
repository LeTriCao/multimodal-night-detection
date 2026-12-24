"""Phase B2.2 Causal Streaming vs. Non-Causal Real-Time Deployment Benchmark.

Benchmarks on actual hardware (RTX 4050 Laptop GPU under AMP float16, no TF32):
    1. Non-Causal `AV-QAGF` (`BiGRU + Non-Causal Conformer`, `configs/q2_a2_proposed.yaml`)
    2. Causal `AV-QAGF-Causal` (`UniGRU + Causal Conformer`, `configs/q2_b2_causal.yaml`)
    3. Unified Causal `AV-QAGF-Causal + Dual-Cue Self-Healing` (Problem A + Problem B end-to-end)
    4. Live 100 ms Incremental Sliding-Step End-to-End Pipeline (Audit C2):
       - Live `FOAFeatureExtractor(causal=True)` DSP (`0.0 ms` future lookahead)
       - Live `YOLOv8n FP16` single-frame person prior + causal frame-diff motion map (`3.15M` params)
       - Ring-buffer incremental `ResNet18` (1 new frame/step, reusing 19 cached frame spatial tokens)
       - Causal `UniGRU` + `Causal ResNet-Conformer` + `AV-QAGF` + `Dual-Cue` Self-Healing step

Explicitly separates:
    - `amortized_ms_per_frame` (`clip_latency_ms / 20` for non-overlapping 2.0s windows)
    - `unbuffered_100ms_step_rtf` (`clip_latency_ms / 100.0` if recomputing all 20 frames every 100 ms)
    - `incremental_100ms_step_rtf` (`live_step_total_ms / 100.0` with ring-buffer + live YOLOv8n + causal DSP)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from src.data.audio_features import FOAFeatureExtractor
from src.data.person_prior import compute_frame_diff_motion, render_person_prior_heatmap
from src.data.sync_loader import load_config
from src.fusion import MultimodalSystem, build_model
from src.modalities.video_encoder import _compute_visual_quality_cues
from src.security.attack_detector import (
    DEFAULT_FAILOVER_SLOPE,
    SelfHealingMultimodalSystem,
    _BaseCausalTamperingDetector,
    build_attack_detector,
    extract_tampering_cues,
)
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
    """Measure exact GPU/CPU latency percentiles, FPS, and peak VRAM for a 2.0s window model."""
    model.eval()
    amp_ok = bool(use_amp) and device.type == "cuda"
    metrics: Dict[str, Any] = {"params": _count_params(model)}

    for bs in batch_sizes:
        vid = torch.randn((bs, 20, video_channels, 224, 224), device=device, dtype=torch.float32)
        aud = torch.randn((bs, 7, 100, 64), device=device, dtype=torch.float32)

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
        amortized_ms_per_frame = float(mean_ms / frames_per_call)

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
            if device.type == "cuda"
            else 0.0
        )

        # Distinguish non-overlapping 2.0s window RTF vs unbuffered 100 ms sliding-window RTF (Audit C2)
        window_2s_rtf = float(mean_ms / (bs * 2000.0))
        unbuffered_100ms_step_rtf = float(mean_ms / (bs * 100.0))

        metrics[f"batch_{bs}"] = {
            "clip_latency_mean_ms": mean_ms,
            "clip_latency_std_ms": std_ms,
            "clip_latency_p50_ms": p50_ms,
            "clip_latency_p95_ms": p95_ms,
            "clip_latency_p99_ms": p99_ms,
            "ms_per_frame": amortized_ms_per_frame,
            "amortized_ms_per_frame": amortized_ms_per_frame,
            "fps": fps,
            "real_time_factor": window_2s_rtf,
            "window_2s_rtf": window_2s_rtf,
            "unbuffered_100ms_step_rtf": unbuffered_100ms_step_rtf,
            "peak_vram_mb": peak_vram_mb,
        }

        del vid, aud
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return metrics


@torch.no_grad()
def _profile_live_100ms_incremental_step(
    c_model: MultimodalSystem,
    detector: _BaseCausalTamperingDetector,
    cfg: Dict[str, Any],
    device: torch.device,
    warmup_iters: int = 10,
    measure_iters: int = 50,
    dummy_mode: bool = False,
    yolo_weights_path: str = ".cache/yolo/yolov8n.pt",
) -> Dict[str, Any]:
    """Measure true single-step (100 ms hop) online latency with Ring-Buffer + Causal DSP + Live YOLOv8n."""
    assert c_model.video_encoder is not None and c_model.audio_encoder is not None
    assert c_model.fusion_module is not None
    c_model.eval()
    detector.eval()
    amp_ok = device.type == "cuda"

    # 1. Strictly Causal Audio DSP Extractor (`0.0 ms` future lookahead)
    causal_cfg = copy.deepcopy(cfg)
    causal_cfg.setdefault("audio", {})["causal_dsp"] = True
    dsp = FOAFeatureExtractor.from_config(causal_cfg).to(device)
    dsp.eval()

    # 2. Optional Live YOLOv8n FP16 Person Detector (skipped cleanly in dummy_mode or if absent)
    yolo_model = None
    yolo_params = 0
    w_path = Path(yolo_weights_path)
    if not dummy_mode and w_path.exists():
        repo_cache = Path(__file__).resolve().parents[1] / ".cache"
        os.environ.setdefault("YOLO_CONFIG_DIR", str(repo_cache / "ultralytics"))
        os.environ.setdefault("TORCH_HOME", str(repo_cache / "torch"))
        try:
            from ultralytics import YOLO

            yolo_model = YOLO(str(w_path))
            if yolo_model.model is not None:
                yolo_params = _count_params(yolo_model.model)
        except Exception:
            yolo_model = None

    ds_cfg = cfg.get("dataset", {})
    mean = tuple(ds_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)))
    std = tuple(ds_cfg.get("imagenet_std", (0.229, 0.224, 0.225)))

    # Ring-buffer state for 2.0s causal context (19 cached frames + 1 incoming 100ms frame)
    v_enc = c_model.video_encoder
    a_enc = c_model.audio_encoder
    f_mod = c_model.fusion_module

    gru_h_dim = v_enc.gru.hidden_size
    gru_layers = v_enc.gru.num_layers
    ring_v_h = torch.zeros((gru_layers, 1, gru_h_dim), device=device, dtype=torch.float32)
    ring_vid = torch.randn((1, 20, 5, 224, 224), device=device, dtype=torch.float32)
    ring_v_feat = torch.randn((1, 20, v_enc.feature_dim), device=device, dtype=torch.float32)
    ring_v_pred = torch.tanh(torch.randn((1, 20, 3), device=device, dtype=torch.float32))
    ring_v_qual = torch.sigmoid(torch.randn((1, 20, 1), device=device, dtype=torch.float32))
    ring_spatial = torch.randn((1, 20, 49, v_enc.feature_dim), device=device, dtype=torch.float32)

    raw_wav_2s = torch.randn((1, 4, 48000), device=device, dtype=torch.float32)
    prev_rgb_01 = torch.rand((1, 3, 224, 224), device=device, dtype=torch.float32)
    new_rgb_01 = torch.rand((1, 3, 224, 224), device=device, dtype=torch.float32)
    new_bgr_np = (new_rgb_01[0].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)

    def _run_one_100ms_step(include_yolo: bool) -> tuple[float, float, float]:
        # A. Live YOLOv8n + PersonPrior + MotionMap for the single new 100ms RGB frame
        t_y0 = time.perf_counter()
        if include_yolo and yolo_model is not None:
            res = yolo_model.predict(
                source=[new_bgr_np],
                classes=[0],
                conf=0.15,
                imgsz=256,
                half=(device.type == "cuda"),
                device=0 if device.type == "cuda" else "cpu",
                verbose=False,
            )[0]
            if res.boxes is not None and len(res.boxes) > 0:
                xywhn = res.boxes.xywhn.detach()
                confs = res.boxes.conf.detach().unsqueeze(-1)
                boxes = [torch.cat([xywhn, confs], dim=-1)]
            else:
                boxes = [torch.zeros((0, 5), device=device)]
        else:
            boxes = [torch.tensor([[0.5, 0.5, 0.15, 0.35, 0.85]], device=device)]

        prior_1 = render_person_prior_heatmap(boxes, image_size=224, device=device)  # [1, 1, 224, 224]
        motion_1 = compute_frame_diff_motion(torch.stack([prev_rgb_01[0], new_rgb_01[0]], dim=0))[1:2]
        mean_t = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        rgb_norm_1 = (new_rgb_01 - mean_t) / std_t
        frame_5ch = torch.cat([rgb_norm_1, prior_1, motion_1], dim=1)  # [1, 5, 224, 224]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_yolo_ms = (time.perf_counter() - t_y0) * 1000.0

        # B. Strictly Causal FOA DSP (`0.0 ms` future lookahead)
        t_d0 = time.perf_counter()
        aud_feat = dsp(raw_wav_2s)  # [1, 7, 100, 64]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_dsp_ms = (time.perf_counter() - t_d0) * 1000.0

        # C. Ring-Buffer Incremental Visual CNN + Stateful UniGRU (1 new frame!) + Causal Audio/Fusion/Dual-Cue
        t_n0 = time.perf_counter()
        with torch.amp.autocast(device_type=device.type, enabled=amp_ok):
            f_in = (
                frame_5ch.contiguous(memory_format=torch.channels_last)
                if frame_5ch.is_cuda and next(v_enc.backbone.parameters()).is_contiguous(memory_format=torch.channels_last)
                else frame_5ch
            )
            fmap_1 = v_enc.spatial_pool(v_enc.backbone(f_in))  # [1, 512, 7, 7] for ONLY the 1 new frame!
            coord_1 = v_enc.coord_grid.to(device=fmap_1.device, dtype=fmap_1.dtype).expand(1, -1, -1, -1)
            fmap_coord_1 = torch.cat([fmap_1, coord_1], dim=1)  # [1, 515, 7, 7]
            reduced_1 = v_enc.spatial_reducer(fmap_coord_1).contiguous().flatten(1)  # [1, 1568]
            sp_feat_1 = v_enc.proj(reduced_1).view(1, 1, v_enc.feature_dim)  # [1, 1, 256]

            gru_out_1, _ = v_enc.gru(sp_feat_1, ring_v_h.to(dtype=sp_feat_1.dtype))  # O(1) stateful UniGRU step
            v_feat_1 = v_enc.out_proj(gru_out_1)  # [1, 1, 256]
            v_pred_1 = v_enc.pred_head(v_feat_1)  # [1, 1, 3]
            cue_1 = _compute_visual_quality_cues(frame_5ch.unsqueeze(1)).to(dtype=v_feat_1.dtype)  # [1, 1, 3]
            v_qual_1 = v_enc.quality_head(torch.cat([v_feat_1, cue_1], dim=-1))  # [1, 1, 1]

            if v_enc.spatial_token_proj is not None:
                st_1 = v_enc.spatial_token_proj(fmap_coord_1).contiguous().flatten(2).transpose(1, 2).unsqueeze(1)
            else:
                st_1 = ring_spatial[:, -1:]

            cur_vid = torch.cat([ring_vid[:, 1:], frame_5ch.unsqueeze(1)], dim=1)
            v_out: Dict[str, torch.Tensor] = {
                "features": torch.cat([ring_v_feat[:, 1:].to(v_feat_1.dtype), v_feat_1], dim=1),
                "pred": torch.cat([ring_v_pred[:, 1:].to(v_pred_1.dtype), v_pred_1], dim=1),
                "quality": torch.cat([ring_v_qual[:, 1:].to(v_qual_1.dtype), v_qual_1], dim=1),
                "spatial_tokens": torch.cat([ring_spatial[:, 1:].to(st_1.dtype), st_1], dim=1),
            }
            a_out = a_enc(aud_feat)
            base_f = f_mod(v_out, a_out)
            fv_al = f_mod.v_align(v_out["features"]) if hasattr(f_mod, "v_align") else v_out["features"]
            fa_al = f_mod.a_align(a_out["features"]) if hasattr(f_mod, "a_align") else a_out["features"]
            t_cues = extract_tampering_cues(
                video=cur_vid,
                video_out=v_out,
                audio_out=a_out,
                aligned_feat_v=fv_al,
                aligned_feat_a=fa_al,
                spatial_attn_weights=base_f.get("spatial_attn_weights"),
                imagenet_mean=mean,
                imagenet_std=std,
            )
            p_atk = detector(cues=t_cues, feat_v=fv_al, feat_a=fa_al)["attack_prob"]
            atk_sig = torch.sigmoid((p_atk - 0.55) / DEFAULT_FAILOVER_SLOPE)
            _ = f_mod(v_out, a_out, attack_prob=atk_sig)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_net_ms = (time.perf_counter() - t_n0) * 1000.0
        return t_yolo_ms, t_dsp_ms, t_net_ms

    for _ in range(max(1, warmup_iters)):
        _run_one_100ms_step(include_yolo=(yolo_model is not None))

    yolo_times, dsp_times, net_times, total_times = [], [], [], []
    for _ in range(max(1, measure_iters)):
        ty, td, tn = _run_one_100ms_step(include_yolo=(yolo_model is not None))
        yolo_times.append(ty)
        dsp_times.append(td)
        net_times.append(tn)
        total_times.append(ty + td + tn)

    tot_arr = np.asarray(total_times, dtype=np.float64)
    net_dsp_arr = np.asarray(dsp_times, dtype=np.float64) + np.asarray(net_times, dtype=np.float64)
    neural_params = _count_params(c_model) + _count_params(detector)

    return {
        "frame_hop_budget_ms": 100.0,
        "yolo_live_active": yolo_model is not None,
        "yolo_params": int(yolo_params),
        "total_end_to_end_params": int(neural_params + yolo_params),
        "yolo_prior_step_mean_ms": float(np.mean(yolo_times)),
        "causal_dsp_step_mean_ms": float(np.mean(dsp_times)),
        "ring_buffer_neural_step_mean_ms": float(np.mean(net_times)),
        "step_latency_no_yolo_mean_ms": float(net_dsp_arr.mean()),
        "step_latency_end_to_end_mean_ms": float(tot_arr.mean()),
        "step_latency_end_to_end_p95_ms": float(np.percentile(tot_arr, 95)),
        "incremental_100ms_step_rtf_no_yolo": float(net_dsp_arr.mean() / 100.0),
        "incremental_100ms_step_rtf_end_to_end": float(tot_arr.mean() / 100.0),
    }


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


def _load_causal_security_summary(sec_json_path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if sec_json_path is None or not sec_json_path.exists():
        return None
    with sec_json_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    # Handle either single-seed or aggregated JSON structure
    per_seeds = raw.get("per_seed", [raw])
    if not per_seeds:
        return None
    s0 = per_seeds[0]
    dc = s0.get("seen_benchmark", {}).get("dual_cue", {})
    zs = s0.get("zero_shot_4to3", {}).get("results", {}).get("dual_cue", {})
    sh = s0.get("self_healing_localization", {}).get("A2_Full_dual_cue_failover", {})
    sh_no = s0.get("self_healing_localization", {}).get("A2_Full_no_failover", {})
    return {
        "overall_auroc": dc.get("overall_auroc"),
        "physical_auroc": dc.get("physical_auroc"),
        "cyber_auroc": dc.get("cyber_auroc"),
        "zero_shot_4to3_auroc": zs.get("overall_auroc"),
        "clean_fpr": dc.get("clean_fpr"),
        "time_to_detect_ms": dc.get("time_to_detect_ms"),
        "self_healing_dual_cue": sh,
        "no_failover": sh_no,
    }


def _build_and_load(
    cfg_path: str,
    ckpt_path: Optional[str],
    device: torch.device,
    no_pretrained: bool = False,
) -> tuple[MultimodalSystem, Dict[str, Any]]:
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
    detector_ckpt: Optional[str] = "checkpoints/B1_Security_Causal/s42/dual_cue_seen.pt",
    causal_security_eval: Optional[str] = "results/phase_b2_causal_security_s42.json",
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
    c_prof["warm_start_note"] = (
        "Initialized via strict=False cross-architecture warm-start from non-causal A2_A/A2_V "
        "followed by 15 joint fine-tuning epochs (no dedicated causal unimodal pretraining)."
    )
    c_prof["scenarios"] = None if dummy_mode else _load_eval_scenarios(Path(causal_eval) if causal_eval else None)

    # 3. Full Unified Causal System: AV-QAGF-Causal + Causal Dual-Cue Detector + Self-Healing Failover
    sec_c = load_config(security_cfg)
    det = build_attack_detector("dual_cue", sec_c.get("security", {})).to(device)
    resolved_det_ckpt: Optional[str] = None
    if not dummy_mode:
        for cand in (detector_ckpt, "checkpoints/B1_Security/s42/dual_cue_seen.pt"):
            if cand and Path(cand).exists():
                d_ckpt = torch.load(cand, map_location=device, weights_only=False)
                det.load_state_dict(d_ckpt["state_dict"])
                resolved_det_ckpt = str(cand)
                break
    det.eval()

    ds_cfg = c_cfg_loaded.get("dataset", {})
    mean = tuple(ds_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)))
    std = tuple(ds_cfg.get("imagenet_std", (0.229, 0.224, 0.225)))
    ev_sec = sec_c.get("security", {}).get("evaluation", {})
    unified_causal = SelfHealingMultimodalSystem(
        base_model=c_model,
        detector=det,
        imagenet_mean=mean,
        imagenet_std=std,
        enable_failover=True,
        failover_soft_threshold=float(ev_sec.get("failover_soft_threshold", 0.55)),
        failover_slope=float(ev_sec.get("failover_slope", DEFAULT_FAILOVER_SLOPE)),
    ).to(device)
    u_prof = _profile_model(unified_causal, c_in_ch, device, batch_sizes, w_iters, m_iters)
    u_prof["algorithmic_lookahead_ms"] = 0.0
    u_prof["frame_hop_ms"] = 100.0
    u_prof["causal"] = True
    u_prof["detector_checkpoint_loaded"] = resolved_det_ckpt
    u_prof["detector_params"] = _count_params(det)
    u_prof["detector_param_overhead_pct"] = float(100.0 * _count_params(det) / max(c_prof["params"], 1))
    u_prof["detector_b1_latency_overhead_ms"] = float(
        u_prof["batch_1"]["clip_latency_mean_ms"] - c_prof["batch_1"]["clip_latency_mean_ms"]
    )
    u_prof["scenarios"] = c_prof["scenarios"]
    u_prof["causal_security"] = (
        None if dummy_mode else _load_causal_security_summary(Path(causal_security_eval) if causal_security_eval else None)
    )

    # 4. True 100 ms Incremental Sliding-Step End-to-End Profile (Ring-Buffer + Causal DSP + Live YOLOv8n)
    live_step_prof = _profile_live_100ms_incremental_step(
        c_model=c_model,
        detector=det,
        cfg=c_cfg_loaded,
        device=device,
        warmup_iters=w_iters,
        measure_iters=m_iters,
        dummy_mode=dummy_mode,
    )
    u_prof["live_100ms_step_profile"] = live_step_prof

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
    parser.add_argument("--detector-ckpt", type=str, default="checkpoints/B1_Security_Causal/s42/dual_cue_seen.pt")
    parser.add_argument("--causal-security-eval", type=str, default="results/phase_b2_causal_security_s42.json")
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
            causal_security_eval=args.causal_security_eval,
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
            f"B1={b1['clip_latency_mean_ms']:.2f}ms/2s-win ({b1['amortized_ms_per_frame']:.2f}ms/f amort, "
            f"unbuf100ms_RTF={b1['unbuffered_100ms_step_rtf']:.3f}, {b1['peak_vram_mb']:.0f} MB) | "
            f"B8={b8['fps']:.0f} FPS"
        )
    ls = report["causal_av_qagf_plus_dual_cue"]["live_100ms_step_profile"]
    print(
        f"  Live 100ms Step (RingBuf+CausalDSP+YOLOv8n={ls['yolo_live_active']}): "
        f"total_params={ls['total_end_to_end_params']/1e6:.2f}M | "
        f"YOLO={ls['yolo_prior_step_mean_ms']:.2f}ms + DSP={ls['causal_dsp_step_mean_ms']:.2f}ms + "
        f"Net={ls['ring_buffer_neural_step_mean_ms']:.2f}ms = {ls['step_latency_end_to_end_mean_ms']:.2f}ms "
        f"(P95={ls['step_latency_end_to_end_p95_ms']:.2f}ms, RTF_100ms={ls['incremental_100ms_step_rtf_end_to_end']:.3f})"
    )
    print(f"Saved streaming benchmark -> {out_path}")
    return report


if __name__ == "__main__":
    main()
