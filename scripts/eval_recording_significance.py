"""Recording-Level Statistical Significance Evaluator (Phase A2 Audit Fix C1 & M2).

Resolves the statistical power floor of `n = 3` seed-level Wilcoxon ($p_{min} = 0.25$)
and eliminates `n = 12` (4 scenarios x 3 seeds) pseudoreplication by evaluating on the
`N = 78` independent recordings of STARSS23 `dev-test` (7 unseen rooms, 0 overlap with `dev-train`).

VRAM-Safe & Lossless Fast I/O Design (`GEMINI.md` Rule 1.1, 1.3 & 2):
    - Evaluates in small VRAM-safe chunks (`models_per_chunk = 3`, `< 450 MB` CUDA weights+activations)
      so `SyncDataset` `.jpack` decoding is shared 3x while avoiding WDDM shared-RAM paging on 6 GB GPUs.
    - Transfers batch predictions to CPU ONCE per batch (`preds.detach().float().cpu()`) before
      per-recording `ACCDOAMetrics` updates, eliminating 34,000+ per-clip CUDA stream sync stalls
      with 0% numerical drift.
    - For `A2_A` (`audio_only`), evaluates `clean` and `extreme` directly and reuses `clean` for
      `low_light` and `blur_occlusion` (where audio inputs are bit-identical).
    - Atomically checkpoints progress to `.cache/tmp/rec_sig_partial.json` after every chunk.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy import stats
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.degradation import VALID_SCENARIOS
from src.data.sync_loader import SyncDataset, load_config
from src.fusion import MultimodalSystem, build_model
from src.metrics import ACCDOAMetrics
from src.utils.power import prevent_system_sleep

SEEDS: Tuple[int, ...] = (42, 123, 2024)

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "A2_A": {
        "config": "configs/q2_a2_audio.yaml",
        "checkpoints": {
            42: "checkpoints/A2_A/best.pt",
            123: "checkpoints/A2_A_s123/best.pt",
            2024: "checkpoints/A2_A_s2024/best.pt",
        },
        "audio_only": True,
    },
    "A2_V": {
        "config": "configs/q2_a2_video.yaml",
        "checkpoints": {
            42: "checkpoints/A2_V/best.pt",
        },
        "audio_only": False,
        "video_only": True,
    },
    "A2_Full": {
        "config": "configs/q2_a2_proposed.yaml",
        "checkpoints": {
            42: "checkpoints/A2_Full/best.pt",
            123: "checkpoints/A2_Full_s123/best.pt",
            2024: "checkpoints/A2_Full_s2024/best.pt",
        },
        "audio_only": False,
    },
    "A2_S1": {
        "config": "configs/q2_baselines/cross_attn.yaml",
        "checkpoints": {
            42: "checkpoints/A2_S1/best.pt",
            123: "checkpoints/A2_S1_s123/best.pt",
            2024: "checkpoints/A2_S1_s2024/best.pt",
        },
        "audio_only": False,
    },
    "A2_S2": {
        "config": "configs/q2_baselines/film.yaml",
        "checkpoints": {
            42: "checkpoints/A2_S2/best.pt",
            123: "checkpoints/A2_S2_s123/best.pt",
            2024: "checkpoints/A2_S2_s2024/best.pt",
        },
        "audio_only": False,
    },
    "A2_S3": {
        "config": "configs/q2_baselines/evidential.yaml",
        "checkpoints": {
            42: "checkpoints/A2_S3/best.pt",
            123: "checkpoints/A2_S3_s123/best.pt",
            2024: "checkpoints/A2_S3_s2024/best.pt",
        },
        "audio_only": False,
    },
}


def _check_gpu_thermal() -> None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        temp = int(out.splitlines()[0].strip())
    except Exception:
        return
    if temp >= 85:
        raise RuntimeError(f"CRITICAL GPU temperature {temp}C >= 85C — stopping cleanly per GEMINI.md.")
    if temp >= 82:
        print(f"[THERMAL] GPU at {temp}C (>= 82C) — cooling down 20s...")
        time.sleep(20)


def paired_wilcoxon_and_bootstrap(
    x: Sequence[float],
    y: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute paired difference `x - y` statistics, two-sided Wilcoxon & paired bootstrap CI/p-value."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    valid = np.isfinite(xa) & np.isfinite(ya)
    d = xa[valid] - ya[valid]
    n = int(d.size)
    if n < 2:
        return {
            "n_units": float(n),
            "mean_diff": float(np.mean(d)) if n == 1 else float("nan"),
            "median_diff": float(np.median(d)) if n == 1 else float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "wilcoxon_p": 1.0,
            "ttest_p": 1.0,
            "bootstrap_p": 1.0,
        }

    mean_d = float(np.mean(d))
    med_d = float(np.median(d))
    if np.allclose(d, 0.0):
        w_p, t_p, b_p = 1.0, 1.0, 1.0
        ci_lo, ci_hi = 0.0, 0.0
    else:
        try:
            w_p = float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            w_p = 1.0
        t_res = stats.ttest_rel(xa[valid], ya[valid])
        t_p = 1.0 if np.isnan(t_res.pvalue) else float(t_res.pvalue)

        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(int(n_boot), n))
        boot_means = d[idx].mean(axis=1)
        ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
        p_le = float(np.mean(boot_means <= 0.0))
        p_ge = float(np.mean(boot_means >= 0.0))
        b_p = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "n_units": n,
        "mean_x": float(np.mean(xa[valid])),
        "mean_y": float(np.mean(ya[valid])),
        "mean_diff": mean_d,
        "std_diff": float(np.std(d, ddof=1)),
        "median_diff": med_d,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "wilcoxon_p": w_p,
        "ttest_p": t_p,
        "bootstrap_p": b_p,
    }


def _load_single_model(
    cfg_path: str,
    ckpt_str: str,
    device: torch.device,
    dummy_mode: bool = False,
) -> MultimodalSystem:
    cfg_use = copy.deepcopy(load_config(cfg_path))
    if dummy_mode:
        if "video" in cfg_use.get("model", {}):
            cfg_use["model"]["video"]["pretrained"] = False
        mod = build_model(cfg_use).to(device)
    else:
        ckpt_p = Path(ckpt_str)
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_p}")
        # Load checkpoint dict on CPU first so optimizer_state_dict never allocates CUDA VRAM
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        if "config" in ckpt:
            cfg_use = copy.deepcopy(ckpt["config"])
        mod = build_model(cfg_use)
        mod.load_state_dict(ckpt["model_state_dict"])
        del ckpt
        mod = mod.to(device)
    mod.eval()
    for p in mod.parameters():
        p.requires_grad = False
    if device.type == "cuda":
        if mod.video_encoder is not None and hasattr(mod.video_encoder, "enable_channels_last"):
            mod.video_encoder.enable_channels_last()
        if mod.audio_encoder is not None and hasattr(mod.audio_encoder, "enable_channels_last"):
            mod.audio_encoder.enable_channels_last()
    return mod


def _atomic_save_json(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


@torch.no_grad()
def run_recording_significance(
    device: Optional[torch.device] = None,
    batch_size: int = 16,
    models_per_chunk: int = 3,
    dummy_mode: bool = False,
    show_progress: bool = True,
    partial_cache_path: Optional[Path] = Path(".cache/tmp/rec_sig_partial.json"),
) -> Dict[str, Any]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    ds_cfg = copy.deepcopy(load_config("configs/q2_a2_proposed.yaml"))
    ds_cfg["seed"] = 42
    ds_cfg["dataset"]["use_av_acs"] = False
    ds_cfg["dataset"]["use_person_prior"] = True

    audio_ds_cfg = copy.deepcopy(load_config("configs/q2_a2_audio.yaml"))
    audio_ds_cfg["seed"] = 42
    audio_ds_cfg["dataset"]["use_av_acs"] = False
    audio_ds_cfg["dataset"]["use_person_prior"] = False

    use_amp = device.type == "cuda"

    rec_metrics: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {sc: {} for sc in VALID_SCENARIOS}
    global_sanity: Dict[str, Dict[str, Dict[str, float]]] = {sc: {} for sc in VALID_SCENARIOS}
    recording_ids: List[str] = []

    if not dummy_mode and partial_cache_path is not None and partial_cache_path.exists():
        with partial_cache_path.open("r", encoding="utf-8") as f:
            cached_p = json.load(f)
        recording_ids = cached_p.get("recording_ids", [])
        for sc in VALID_SCENARIOS:
            rec_metrics[sc].update(cached_p.get("rec_metrics", {}).get(sc, {}))
            global_sanity[sc].update(cached_p.get("global_sanity", {}).get(sc, {}))

    # Partition remaining work into (A) Audio-Only group and (B) 5-ch Video/Multimodal chunks
    ao_jobs: List[Tuple[str, str, str]] = []
    mm_jobs: List[Tuple[str, str, str, bool]] = []
    for m_id, spec in MODEL_SPECS.items():
        is_ao = bool(spec.get("audio_only", False))
        is_vo = bool(spec.get("video_only", False))
        for s, ckpt_str in spec["checkpoints"].items():
            mk = f"{m_id}_s{s}"
            if all(mk in rec_metrics[sc] and mk in global_sanity[sc] for sc in VALID_SCENARIOS):
                if show_progress and not dummy_mode:
                    print(f"[RESUME] Skipping already-evaluated {mk}")
                continue
            if is_ao:
                ao_jobs.append((mk, spec["config"], ckpt_str))
            else:
                mm_jobs.append((mk, spec["config"], ckpt_str, is_vo))

    # A. Evaluate all remaining Audio-Only models together (only 3.3M params each; clean==low_light==blur_occlusion!)
    if ao_jobs:
        if not dummy_mode:
            _check_gpu_thermal()
        t_a0 = time.perf_counter()
        ao_mods = {mk: _load_single_model(cfg_p, ckpt_p, device, dummy_mode) for mk, cfg_p, ckpt_p in ao_jobs}
        for mode in ("clean", "extreme"):
            ds = SyncDataset(
                cfg=audio_ds_cfg,
                split="val",
                degradation_mode=mode,
                dummy_mode=dummy_mode,
                deterministic_degradation=True,
                load_video=False,
                load_audio=True,
            )
            if not recording_ids:
                if dummy_mode:
                    recording_ids = sorted({f"dummy_rec_{i // 4:02d}" for i in range(len(ds))})
                else:
                    recording_ids = sorted({entry["clip_id"] for entry in ds.clips})

            meters_r = {
                mk: {rid: ACCDOAMetrics(det_threshold=0.5, ang_threshold_deg=20.0) for rid in recording_ids}
                for mk in ao_mods
            }
            meters_g = {mk: ACCDOAMetrics(det_threshold=0.5, ang_threshold_deg=20.0) for mk in ao_mods}

            loader = DataLoader(ds, batch_size=batch_size * 4, shuffle=False, num_workers=0, pin_memory=False)
            it = tqdm(loader, desc=f"RecSig [A2_A {list(ao_mods)} | {mode}]", leave=False) if (show_progress and not dummy_mode) else loader
            clip_cursor = 0
            for batch in it:
                bsz = int(batch["target"].shape[0])
                batch_rids = (
                    [f"dummy_rec_{(clip_cursor + b) // 4:02d}" for b in range(bsz)]
                    if dummy_mode
                    else list(batch["meta"]["clip_id"])
                )
                clip_cursor += bsz
                aud_g = batch["audio"].to(device, non_blocking=False)
                tgt_cpu = batch["target"].float()

                for mk, mod in ao_mods.items():
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        out = mod(audio=aud_g)
                    preds_cpu = out["pred"].detach().float().cpu()
                    w_cpu = out["weights"].detach().float().cpu() if out.get("weights") is not None else None
                    meters_g[mk].update(preds=preds_cpu, targets=tgt_cpu, weights=w_cpu)
                    for b_i, rid in enumerate(batch_rids):
                        wb = w_cpu[b_i : b_i + 1] if w_cpu is not None else None
                        meters_r[mk][rid].update(preds=preds_cpu[b_i : b_i + 1], targets=tgt_cpu[b_i : b_i + 1], weights=wb)

            for mk in ao_mods:
                g_res = meters_g[mk].compute()
                global_sanity[mode][mk] = {
                    "f1_pct": g_res["f1"] * 100.0,
                    "le_deg": g_res["le_deg"],
                    "mean_w_video": g_res["mean_w_video"],
                }
                rec_metrics[mode][mk] = {}
                for rid in recording_ids:
                    r_res = meters_r[mk][rid].compute()
                    rec_metrics[mode][mk][rid] = {
                        "f1_pct": r_res["f1"] * 100.0,
                        "le_deg": r_res["le_deg"] if r_res["matched_active_frames"] > 0 else float("nan"),
                        "matched_active_frames": r_res["matched_active_frames"],
                        "mean_w_video": r_res["mean_w_video"],
                    }
                if mode == "clean":
                    for dup_sc in ("low_light", "blur_occlusion"):
                        global_sanity[dup_sc][mk] = copy.deepcopy(global_sanity["clean"][mk])
                        rec_metrics[dup_sc][mk] = copy.deepcopy(rec_metrics["clean"][mk])
            del ds, loader

        del ao_mods
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if show_progress and not dummy_mode:
            print(f"[DONE] Audio-Only group {[j[0] for j in ao_jobs]} in {time.perf_counter() - t_a0:.1f}s")
        if not dummy_mode and partial_cache_path is not None:
            _atomic_save_json({"recording_ids": recording_ids, "rec_metrics": rec_metrics, "global_sanity": global_sanity}, partial_cache_path)

    # B. Evaluate 5-ch Video/Multimodal models in VRAM-safe chunks (`models_per_chunk` at a time)
    chunk_sz = max(1, int(models_per_chunk))
    for c_start in range(0, len(mm_jobs), chunk_sz):
        chunk = mm_jobs[c_start : c_start + chunk_sz]
        c_names = [j[0] for j in chunk]
        if not dummy_mode:
            _check_gpu_thermal()
        t_c0 = time.perf_counter()
        mods = {mk: (_load_single_model(cfg_p, ckpt_p, device, dummy_mode), is_vo) for mk, cfg_p, ckpt_p, is_vo in chunk}

        for mode in VALID_SCENARIOS:
            if all(mk in rec_metrics[mode] and mk in global_sanity[mode] for mk in c_names):
                if show_progress and not dummy_mode:
                    print(f"[RESUME] Skipping already-saved scenario '{mode}' for {c_names}")
                continue
            if not dummy_mode:
                _check_gpu_thermal()
            ds = SyncDataset(
                cfg=ds_cfg,
                split="val",
                degradation_mode=mode,
                dummy_mode=dummy_mode,
                deterministic_degradation=True,
                load_video=True,
                load_audio=True,
            )
            if not recording_ids:
                if dummy_mode:
                    recording_ids = sorted({f"dummy_rec_{i // 4:02d}" for i in range(len(ds))})
                else:
                    recording_ids = sorted({entry["clip_id"] for entry in ds.clips})

            meters_r = {
                mk: {rid: ACCDOAMetrics(det_threshold=0.5, ang_threshold_deg=20.0) for rid in recording_ids}
                for mk in c_names
            }
            meters_g = {mk: ACCDOAMetrics(det_threshold=0.5, ang_threshold_deg=20.0) for mk in c_names}

            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
            it = tqdm(loader, desc=f"RecSig [{c_names} | {mode}]", leave=False) if (show_progress and not dummy_mode) else loader
            clip_cursor = 0
            for batch in it:
                bsz = int(batch["target"].shape[0])
                batch_rids = (
                    [f"dummy_rec_{(clip_cursor + b) // 4:02d}" for b in range(bsz)]
                    if dummy_mode
                    else list(batch["meta"]["clip_id"])
                )
                clip_cursor += bsz
                vid_g = batch["video"].to(device, non_blocking=False)
                aud_g = batch["audio"].to(device, non_blocking=False)
                tgt_cpu = batch["target"].float()

                for mk, (mod, is_vo) in mods.items():
                    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                        out = mod(video=vid_g) if is_vo else mod(video=vid_g, audio=aud_g)
                    # Single batched GPU->CPU copy eliminates 34,000+ per-clip CUDA stream syncs!
                    preds_cpu = out["pred"].detach().float().cpu()
                    w_cpu = out["weights"].detach().float().cpu() if out.get("weights") is not None else None
                    meters_g[mk].update(preds=preds_cpu, targets=tgt_cpu, weights=w_cpu)
                    for b_i, rid in enumerate(batch_rids):
                        wb = w_cpu[b_i : b_i + 1] if w_cpu is not None else None
                        meters_r[mk][rid].update(preds=preds_cpu[b_i : b_i + 1], targets=tgt_cpu[b_i : b_i + 1], weights=wb)

            for mk in c_names:
                g_res = meters_g[mk].compute()
                global_sanity[mode][mk] = {
                    "f1_pct": g_res["f1"] * 100.0,
                    "le_deg": g_res["le_deg"],
                    "mean_w_video": g_res["mean_w_video"],
                }
                rec_metrics[mode][mk] = {}
                for rid in recording_ids:
                    r_res = meters_r[mk][rid].compute()
                    rec_metrics[mode][mk][rid] = {
                        "f1_pct": r_res["f1"] * 100.0,
                        "le_deg": r_res["le_deg"] if r_res["matched_active_frames"] > 0 else float("nan"),
                        "matched_active_frames": r_res["matched_active_frames"],
                        "mean_w_video": r_res["mean_w_video"],
                    }
            del ds, loader
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if not dummy_mode and partial_cache_path is not None:
                _atomic_save_json(
                    {"recording_ids": recording_ids, "rec_metrics": rec_metrics, "global_sanity": global_sanity},
                    partial_cache_path,
                )

        del mods
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if show_progress and not dummy_mode:
            dt = time.perf_counter() - t_c0
            summary_str = " | ".join(
                f"{mk}: C={global_sanity['clean'][mk]['f1_pct']:.2f}%/E={global_sanity['extreme'][mk]['f1_pct']:.2f}%"
                for mk in c_names
            )
            print(f"[DONE] Chunk {c_names} ({dt:.1f}s): {summary_str}")

        if not dummy_mode and partial_cache_path is not None:
            _atomic_save_json({"recording_ids": recording_ids, "rec_metrics": rec_metrics, "global_sanity": global_sanity}, partial_cache_path)

    def _rec_vec_3seed(m_base: str, scenario: str, field: str) -> List[float]:
        out_v: List[float] = []
        for rid in recording_ids:
            vals = [rec_metrics[scenario][f"{m_base}_s{s}"][rid][field] for s in SEEDS]
            finite = [v for v in vals if np.isfinite(v)]
            out_v.append(float(np.mean(finite)) if finite else float("nan"))
        return out_v

    def _rec_macro_4sc_3seed(m_base: str, field: str) -> List[float]:
        per_sc = [_rec_vec_3seed(m_base, sc, field) for sc in VALID_SCENARIOS]
        out_v: List[float] = []
        for r_i in range(len(recording_ids)):
            vals = [per_sc[s_i][r_i] for s_i in range(len(VALID_SCENARIOS)) if np.isfinite(per_sc[s_i][r_i])]
            out_v.append(float(np.mean(vals)) if vals else float("nan"))
        return out_v

    comparisons_3seed: Dict[str, Any] = {}
    for base_id in ("A2_A", "A2_S1", "A2_S2", "A2_S3"):
        comparisons_3seed[base_id] = {}
        for sc in VALID_SCENARIOS:
            f1_p = _rec_vec_3seed("A2_Full", sc, "f1_pct")
            f1_b = _rec_vec_3seed(base_id, sc, "f1_pct")
            le_p = _rec_vec_3seed("A2_Full", sc, "le_deg")
            le_b = _rec_vec_3seed(base_id, sc, "le_deg")
            comparisons_3seed[base_id][sc] = {
                "f1_pct": paired_wilcoxon_and_bootstrap(f1_p, f1_b, seed=42),
                "le_deg": paired_wilcoxon_and_bootstrap(le_p, le_b, seed=142),
            }
        comparisons_3seed[base_id]["macro_4scenarios_per_recording"] = {
            "f1_pct": paired_wilcoxon_and_bootstrap(
                _rec_macro_4sc_3seed("A2_Full", "f1_pct"),
                _rec_macro_4sc_3seed(base_id, "f1_pct"),
                seed=242,
            ),
            "le_deg": paired_wilcoxon_and_bootstrap(
                _rec_macro_4sc_3seed("A2_Full", "le_deg"),
                _rec_macro_4sc_3seed(base_id, "le_deg"),
                seed=342,
            ),
        }

    same_seed42: Dict[str, Any] = {}
    for base_id in ("A2_A", "A2_V", "A2_S1", "A2_S2", "A2_S3"):
        same_seed42[base_id] = {}
        for sc in VALID_SCENARIOS:
            f1_p = [rec_metrics[sc]["A2_Full_s42"][rid]["f1_pct"] for rid in recording_ids]
            f1_b = [rec_metrics[sc][f"{base_id}_s42"][rid]["f1_pct"] for rid in recording_ids]
            le_p = [rec_metrics[sc]["A2_Full_s42"][rid]["le_deg"] for rid in recording_ids]
            le_b = [rec_metrics[sc][f"{base_id}_s42"][rid]["le_deg"] for rid in recording_ids]
            same_seed42[base_id][sc] = {
                "f1_pct": paired_wilcoxon_and_bootstrap(f1_p, f1_b, seed=442),
                "le_deg": paired_wilcoxon_and_bootstrap(le_p, le_b, seed=542),
            }

    return {
        "protocol": "Recording-level paired non-parametric inference on STARSS23 dev-test",
        "num_independent_recordings": len(recording_ids),
        "seeds_averaged": list(SEEDS),
        "bootstrap_resamples": 10000,
        "warm_start_note": (
            "All 3 fusion seeds (42, 123, 2024) warm-started from shared unimodal checkpoints "
            "A2_A (seed=42) and A2_V (seed=42); both 3-seed averaged comparisons and exact "
            "same-seed (seed=42) paired comparisons across N=78 recordings are reported."
        ),
        "global_sanity_check": global_sanity,
        "comparisons_3seed_recording_level": comparisons_3seed,
        "comparisons_same_seed42_recording_level": same_seed42,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run N=78 recording-level statistical significance tests.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--models-per-chunk", type=int, default=3)
    parser.add_argument("--dummy", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-json", type=str, default="results/phase_a2_recording_significance.json")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    with prevent_system_sleep(enabled=not args.dummy):
        report = run_recording_significance(
            device=device,
            batch_size=args.batch_size,
            models_per_chunk=args.models_per_chunk,
            dummy_mode=args.dummy,
            show_progress=not args.dummy,
        )

    out_path = Path(args.output_json)
    _atomic_save_json(report, out_path)
    print(f"[SAVED] Recording-level significance report (N={report['num_independent_recordings']}) -> {out_path}")
    return report


if __name__ == "__main__":
    main()
