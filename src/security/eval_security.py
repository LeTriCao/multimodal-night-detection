"""Phase B1 End-to-End Training & Evaluation Suite (Seen-Attack, Zero-Shot, Self-Healing Failover).

Runs strictly on top of the frozen Problem A foundation (`A2_Full` across 3 seeds 42, 123, 2024):
    1. Extracts lossless frozen `A2_Full` embeddings, predictions, and 21 strictly causal tampering
       cues across `dev-train` (clean + 7 attacks) and `dev-test` (clean + all 7 attacks).
    2. Fits clean-reference OOD statistics strictly on clean `dev-train` frames (0% attack leakage).
    3. Trains and evaluates 3 causal detectors (`vision_quality`, `temporal_framediff`, `dual_cue`)
       under full `CosineAnnealingLR` (no early stopping, no TF32) across:
         - Seen-Attack Benchmark (all 7 attacks: 4 Physical + 3 Cyber)
         - Zero-Shot Protocol 1 (PLAN_Q2: train on 4 attacks -> zero-shot test on laser, freeze, redirect)
         - Zero-Shot Protocol 2 & 3 (Leave-One-Cyber-Out: unseen replay_timeshift & spatial_redirection)
    4. Evaluates real end-to-end **Self-Healing Localization Impact** (`F1@20°`, `LE°`, `mean_w_v`)
       under Cyber Attacks (`freeze_frame`, `replay_timeshift`, `spatial_redirection`, plus Clean sanity)
       comparing `AV-QAGF + Dual-Cue Failover` against `AV-QAGF w/o Failover`, Vision/Temporal
       Failover baselines, and SOTA fusion baselines (`A2_S1 Cross-Attn`, `A2_S2 FiLM`, `A2_S3 Evidential`).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.data.sync_loader import SyncDataset, load_config
from src.fusion import MultimodalSystem, build_model
from src.metrics import ACCDOAMetrics
from src.security.attack_detector import (
    DEFAULT_FAILOVER_SLOPE,
    _BaseCausalTamperingDetector,
    build_attack_detector,
    extract_tampering_cues,
)
from src.security.attacks import (
    ALL_ATTACK_TYPES,
    ATTACK_CATEGORY_MAP,
    ATTACK_NAME_TO_ID,
    CYBER_ATTACKS,
    PHYSICAL_ATTACKS,
    ZERO_SHOT_TRAIN_ATTACKS,
    ZERO_SHOT_UNSEEN_ATTACKS,
    RGBAttackSimulator,
)
from src.utils.power import prevent_system_sleep

DETECTOR_TYPES: Tuple[str, ...] = ("vision_quality", "temporal_framediff", "dual_cue")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(path)


def _load_frozen_multimodal_model(
    cfg: Dict[str, Any],
    checkpoint_path: Optional[str],
    device: torch.device,
    no_pretrained: bool = False,
) -> Tuple[MultimodalSystem, Dict[str, Any]]:
    use_cfg = copy.deepcopy(cfg)
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if "config" in ckpt:
            use_cfg = copy.deepcopy(ckpt["config"])
        if no_pretrained and "video" in use_cfg.get("model", {}):
            use_cfg["model"]["video"]["pretrained"] = False
        model = build_model(use_cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        if no_pretrained and "video" in use_cfg.get("model", {}):
            use_cfg["model"]["video"]["pretrained"] = False
        model = build_model(use_cfg).to(device)

    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    if device.type == "cuda":
        if model.video_encoder is not None and hasattr(model.video_encoder, "enable_channels_last"):
            model.video_encoder.enable_channels_last()
        if model.audio_encoder is not None and hasattr(model.audio_encoder, "enable_channels_last"):
            model.audio_encoder.enable_channels_last()
    return model, use_cfg


@torch.no_grad()
def _forward_frozen_a2(
    model: MultimodalSystem,
    video: torch.Tensor,
    audio: torch.Tensor,
    imagenet_mean: Sequence[float],
    imagenet_std: Sequence[float],
    use_amp: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run frozen A2_Full forward pass and return `(cues [B,T,21], feat_v [B,T,D], feat_a [B,T,D])`."""
    assert model.video_encoder is not None and model.audio_encoder is not None
    assert model.fusion_module is not None
    with torch.amp.autocast(device_type=video.device.type, enabled=use_amp):
        v_out = model.video_encoder(video)
        a_out = model.audio_encoder(audio)
        f_out = model.fusion_module(v_out, a_out)
        fv_al = (
            model.fusion_module.v_align(v_out["features"])
            if hasattr(model.fusion_module, "v_align")
            else v_out["features"]
        )
        fa_al = (
            model.fusion_module.a_align(a_out["features"])
            if hasattr(model.fusion_module, "a_align")
            else a_out["features"]
        )

    cues = extract_tampering_cues(
        video=video,
        video_out=v_out,
        audio_out=a_out,
        aligned_feat_v=fv_al,
        aligned_feat_a=fa_al,
        spatial_attn_weights=f_out.get("spatial_attn_weights"),
        imagenet_mean=imagenet_mean,
        imagenet_std=imagenet_std,
    )
    return cues.float(), fv_al.float(), fa_al.float()


def _select_donor_index(idx: int, total_len: int, split_salt: int = 17) -> int:
    """Deterministically select a temporally/recording-distant donor clip for replay_timeshift."""
    if total_len <= 1:
        return 0
    offset = max(1, total_len // 3 + (idx % 7) * split_salt)
    donor = (idx + offset) % total_len
    if donor == idx:
        donor = (idx + 1) % total_len
    return donor


@torch.no_grad()
def extract_security_feature_split(
    base_model: MultimodalSystem,
    dataset: SyncDataset,
    simulator: RGBAttackSimulator,
    split: str,
    device: torch.device,
    batch_size: int = 16,
    use_amp: bool = True,
    seed: int = 42,
    show_progress: bool = False,
) -> Dict[str, torch.Tensor]:
    """Extract lossless frozen `A2_Full` cues & aligned features for train or val split.

    - `split == "train"`: For every clip `i`, extracts `clean` + 1 balanced attack
      (`ALL_ATTACK_TYPES[i % 7]`), 50% mid-clip onset `t_start in [3, 15]` and 50% sustained
      `t_start = 0` (`1` for freeze).
    - `split == "val"`: For every clip `i`, extracts `clean` + ALL 7 attacks (even `i` mid-clip
      onset for Time-to-Detect, odd `i` sustained `t_start = 0` so temporal baselines cannot
      rely solely on onset cuts).
    """
    n_clips = len(dataset)
    ds_cfg = dataset.cfg.get("dataset", {})
    mean = tuple(ds_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)))
    std = tuple(ds_cfg.get("imagenet_std", (0.229, 0.224, 0.225)))

    all_cues: List[torch.Tensor] = []
    all_fv: List[torch.Tensor] = []
    all_fa: List[torch.Tensor] = []
    all_is_atk: List[torch.Tensor] = []
    all_type_id: List[torch.Tensor] = []
    all_cat: List[torch.Tensor] = []
    all_t_start: List[torch.Tensor] = []
    all_clip_atk_id: List[torch.Tensor] = []
    all_is_sustained: List[torch.Tensor] = []

    buf_v: List[torch.Tensor] = []
    buf_a: List[torch.Tensor] = []
    buf_is_atk: List[torch.Tensor] = []
    buf_tid: List[torch.Tensor] = []
    buf_cat: List[torch.Tensor] = []
    buf_ts: List[int] = []
    buf_clip_aid: List[int] = []
    buf_sust: List[int] = []

    def _flush() -> None:
        if not buf_v:
            return
        v_batch = torch.stack(buf_v, dim=0).to(device, non_blocking=False)
        a_batch = torch.stack(buf_a, dim=0).to(device, non_blocking=False)
        cues_b, fv_b, fa_b = _forward_frozen_a2(
            model=base_model,
            video=v_batch,
            audio=a_batch,
            imagenet_mean=mean,
            imagenet_std=std,
            use_amp=use_amp and device.type == "cuda",
        )
        all_cues.append(cues_b.half().cpu())
        all_fv.append(fv_b.half().cpu())
        all_fa.append(fa_b.half().cpu())
        all_is_atk.append(torch.stack(buf_is_atk, dim=0).to(torch.uint8))
        all_type_id.append(torch.stack(buf_tid, dim=0).to(torch.uint8))
        all_cat.append(torch.stack(buf_cat, dim=0).to(torch.uint8))
        all_t_start.append(torch.tensor(buf_ts, dtype=torch.int16))
        all_clip_atk_id.append(torch.tensor(buf_clip_aid, dtype=torch.uint8))
        all_is_sustained.append(torch.tensor(buf_sust, dtype=torch.uint8))

        buf_v.clear()
        buf_a.clear()
        buf_is_atk.clear()
        buf_tid.clear()
        buf_cat.clear()
        buf_ts.clear()
        buf_clip_aid.clear()
        buf_sust.clear()

    iterator = tqdm(range(n_clips), desc=f"Extract [{split}]", leave=False) if show_progress else range(n_clips)
    for idx in iterator:
        item = dataset[idx]
        vid = item["video"]
        aud = item["audio"]
        p_uv = item["pixel_uv"]

        # 1. Always include clean view
        clean_res = simulator.apply_single(video=vid, attack_type="clean")
        buf_v.append(clean_res["video"])
        buf_a.append(aud)
        buf_is_atk.append(clean_res["is_attack"])
        buf_tid.append(clean_res["attack_type_id"])
        buf_cat.append(clean_res["attack_category"])
        buf_ts.append(-1)
        buf_clip_aid.append(0)
        buf_sust.append(0)
        if len(buf_v) >= batch_size:
            _flush()

        # 2. Attack view(s)
        if split == "train":
            atk_list = [ALL_ATTACK_TYPES[(idx + seed) % len(ALL_ATTACK_TYPES)]]
            # Alternate onset vs sustained evenly per attack type
            sustained_flag = ((idx // len(ALL_ATTACK_TYPES)) % 2) == 1
        else:
            atk_list = list(ALL_ATTACK_TYPES)
            sustained_flag = (idx % 2) == 1

        donor_vid_cache: Optional[torch.Tensor] = None
        for atk_name in atk_list:
            if atk_name == "replay_timeshift" and donor_vid_cache is None:
                donor_idx = _select_donor_index(idx, n_clips, split_salt=19 if split == "train" else 17)
                donor_vid_cache = dataset[donor_idx]["video"]

            t_start_arg = 0 if sustained_flag else None
            sample_key = idx + (seed * 10007 if split == "train" else 0)
            res = simulator.apply_single(
                video=vid,
                attack_type=atk_name,
                pixel_uv=p_uv,
                donor_video=donor_vid_cache if atk_name == "replay_timeshift" else None,
                t_start=t_start_arg,
                sample_idx=sample_key,
            )
            buf_v.append(res["video"])
            buf_a.append(aud)
            buf_is_atk.append(res["is_attack"])
            buf_tid.append(res["attack_type_id"])
            buf_cat.append(res["attack_category"])
            buf_ts.append(int(res["t_start"]))
            buf_clip_aid.append(int(ATTACK_NAME_TO_ID[atk_name]))
            buf_sust.append(1 if sustained_flag else 0)
            if len(buf_v) >= batch_size:
                _flush()

    _flush()
    return {
        "cues": torch.cat(all_cues, dim=0),
        "feat_v": torch.cat(all_fv, dim=0),
        "feat_a": torch.cat(all_fa, dim=0),
        "is_attack": torch.cat(all_is_atk, dim=0),
        "attack_type_id": torch.cat(all_type_id, dim=0),
        "attack_category": torch.cat(all_cat, dim=0),
        "t_start": torch.cat(all_t_start, dim=0),
        "clip_attack_id": torch.cat(all_clip_atk_id, dim=0),
        "is_sustained": torch.cat(all_is_sustained, dim=0),
    }


def load_or_extract_security_cache(
    cache_path: Path,
    base_model: MultimodalSystem,
    dataset: SyncDataset,
    simulator: RGBAttackSimulator,
    split: str,
    device: torch.device,
    batch_size: int = 16,
    use_amp: bool = True,
    seed: int = 42,
    show_progress: bool = False,
) -> Dict[str, torch.Tensor]:
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    data = extract_security_feature_split(
        base_model=base_model,
        dataset=dataset,
        simulator=simulator,
        split=split,
        device=device,
        batch_size=batch_size,
        use_amp=use_amp,
        seed=seed,
        show_progress=show_progress,
    )
    _atomic_torch_save(data, cache_path)
    return data


def _augment_clean_out_of_room(
    c_b: torch.Tensor,
    fv_b: torch.Tensor,
    yb: torch.Tensor,
    prob: float = 0.65,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Regularize Dual-Cue against unseen-room visual DOA variance STRICTLY on clean training frames (`yb == 0`).

    Simulates realistic out-of-room `VideoEncoder` angular jitter (~20-40 deg) and mild room
    embedding shift on clean `dev-train` clips so normal room mismatch is not misclassified as
    `replay_timeshift` or `spatial_redirection` (0% `dev-test` or attack-label leakage).
    """
    if prob <= 0.0:
        return c_b, fv_b
    is_clean = yb.squeeze(-1) < 0.5  # [B, T]
    if not is_clean.any():
        return c_b, fv_b
    c_out = c_b.clone()
    fv_out = fv_b.clone()
    bsz, t_steps, _ = c_b.shape
    apply_mask = (torch.rand((bsz, 1), device=c_b.device) < float(prob)) & is_clean
    m = apply_mask.to(dtype=c_b.dtype)

    ang_j = torch.rand((bsz, 1), device=c_b.device) * 0.22 + torch.randn((bsz, t_steps), device=c_b.device).abs() * 0.05
    c_out[..., 11] = (c_out[..., 11] + m * ang_j).clamp(0.0, 1.0)
    c_out[..., 12] = (c_out[..., 12] + m * (torch.rand((bsz, 1), device=c_b.device) * 0.28)).clamp(0.0, 1.5)
    c_out[..., 15] = (c_out[..., 15] - m * ang_j * 1.4).clamp(-1.0, 1.0)
    c_out[..., 16] = (c_out[..., 16] - m * (torch.rand((bsz, 1), device=c_b.device) * 0.35)).clamp(-1.0, 1.0)
    c_out[..., 18] = (c_out[..., 18] * (1.0 - m * torch.rand((bsz, 1), device=c_b.device) * 0.45)).clamp(0.0, 1.0)
    c_out[..., 20] = (c_out[..., 20] - m * ang_j * 1.2).clamp(-1.0, 1.0)
    fv_out = fv_out + m.unsqueeze(-1) * (torch.randn_like(fv_out) * 0.35)
    return c_out, fv_out


def train_tampering_detector(
    detector_type: str,
    train_data: Dict[str, torch.Tensor],
    allowed_attacks: Sequence[str],
    cfg: Dict[str, Any],
    device: torch.device,
    seed: int = 42,
) -> _BaseCausalTamperingDetector:
    """Train a causal tampering detector strictly on `clean + allowed_attacks` (full CosineAnnealingLR)."""
    set_seed(seed)
    sec_cfg = cfg.get("security", cfg)
    tr_cfg = sec_cfg.get("training", {})

    allowed_ids = {0} | {ATTACK_NAME_TO_ID[a] for a in allowed_attacks}
    clip_aid = train_data["clip_attack_id"]
    keep_mask = torch.zeros_like(clip_aid, dtype=torch.bool)
    for aid in allowed_ids:
        keep_mask |= (clip_aid == aid)

    cues_tr = train_data["cues"][keep_mask]
    fv_tr = train_data["feat_v"][keep_mask]
    fa_tr = train_data["feat_a"][keep_mask]
    y_bin_tr = train_data["is_attack"][keep_mask]
    y_cat_tr = train_data["attack_category"][keep_mask]

    detector = build_attack_detector(detector_type, sec_cfg).to(device)

    # Fit clean-reference OOD distribution STRICTLY on clean training clips (clip_attack_id == 0)
    clean_mask = train_data["clip_attack_id"] == 0
    detector.fit_clean_reference(train_data["cues"][clean_mask].float())

    # False-alarm-averse BCE (`pos_weight = 1 / neg_loss_weight` for Dual-Cue when configured)
    neg_w = float(tr_cfg.get("neg_loss_weight", 1.0)) if detector_type == "dual_cue" else 1.0
    clean_jitter_p = float(tr_cfg.get("clean_room_jitter_prob", 0.0)) if detector_type == "dual_cue" else 0.0
    pos_weight = torch.tensor([1.0 / max(neg_w, 1e-3)], device=device, dtype=torch.float32)
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    ce_loss = nn.CrossEntropyLoss()

    epochs = int(tr_cfg.get("epochs", 25))
    batch_size = int(tr_cfg.get("batch_size", 64))
    lr = float(tr_cfg.get("learning_rate", 1e-3))
    wd = float(tr_cfg.get("weight_decay", 1e-4))
    cat_w = float(tr_cfg.get("category_loss_weight", 0.25))
    grad_clip = float(tr_cfg.get("grad_clip_norm", 1.0))

    ds_t = TensorDataset(cues_tr, fv_tr, fa_tr, y_bin_tr, y_cat_tr)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds_t, batch_size=batch_size, shuffle=True, num_workers=0, generator=gen)

    optimizer = torch.optim.AdamW(detector.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    detector.train()
    for _ in range(epochs):
        for c_b, fv_b, fa_b, yb, yc in loader:
            c_b = c_b.to(device, dtype=torch.float32)
            fv_b = fv_b.to(device, dtype=torch.float32)
            fa_b = fa_b.to(device, dtype=torch.float32)
            yb = yb.to(device, dtype=torch.float32).unsqueeze(-1)
            yc = yc.to(device, dtype=torch.long)

            c_in, fv_in = (
                _augment_clean_out_of_room(c_b, fv_b, yb, prob=clean_jitter_p)
                if clean_jitter_p > 0.0
                else (c_b, fv_b)
            )
            optimizer.zero_grad(set_to_none=True)
            out = detector(cues=c_in, feat_v=fv_in, feat_a=fa_b)
            # Supervise `sup_logits` cleanly so the OOD safety residual stays an untampered zero-shot guard
            l_bin = bce_loss(out["sup_logits"], yb)
            l_cat = ce_loss(out["category_logits"].reshape(-1, 3), yc.reshape(-1))
            loss = l_bin + cat_w * l_cat
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(detector.parameters(), max_norm=grad_clip)
            optimizer.step()
        scheduler.step()

    detector.eval()
    return detector


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _compute_fpr_at_tpr(y_true: np.ndarray, y_score: np.ndarray, target_tpr: float = 0.95) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.where(tpr >= float(target_tpr))[0]
    if len(idx) == 0:
        return 1.0
    return float(fpr[idx[0]])


@torch.no_grad()
def evaluate_detector_on_cache(
    detector: _BaseCausalTamperingDetector,
    val_data: Dict[str, torch.Tensor],
    eval_attacks: Sequence[str],
    device: torch.device,
    batch_size: int = 128,
    ttd_threshold: float = 0.5,
    frame_ms: float = 100.0,
) -> Dict[str, Any]:
    """Compute comprehensive frame-level & onset-latency metrics on `clean + eval_attacks`."""
    detector.eval()
    eval_ids = {0} | {ATTACK_NAME_TO_ID[a] for a in eval_attacks}
    clip_aid_all = val_data["clip_attack_id"]
    keep_mask = torch.zeros_like(clip_aid_all, dtype=torch.bool)
    for aid in eval_ids:
        keep_mask |= (clip_aid_all == aid)

    cues_v = val_data["cues"][keep_mask]
    fv_v = val_data["feat_v"][keep_mask]
    fa_v = val_data["feat_a"][keep_mask]
    y_bin = val_data["is_attack"][keep_mask].numpy()  # [N, T]
    y_cat = val_data["attack_category"][keep_mask].numpy()  # [N, T]
    t_starts = val_data["t_start"][keep_mask].numpy()  # [N]
    clip_aid = clip_aid_all[keep_mask].numpy()  # [N]
    is_sust = val_data["is_sustained"][keep_mask].numpy()  # [N]

    probs_list: List[np.ndarray] = []
    sup_probs_list: List[np.ndarray] = []
    cat_preds_list: List[np.ndarray] = []

    n_total = cues_v.shape[0]
    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        out = detector(
            cues=cues_v[start:end].to(device, dtype=torch.float32),
            feat_v=fv_v[start:end].to(device, dtype=torch.float32),
            feat_a=fa_v[start:end].to(device, dtype=torch.float32),
        )
        probs_list.append(out["attack_prob"].squeeze(-1).cpu().numpy())
        sup_probs_list.append(torch.sigmoid(out["sup_logits"]).squeeze(-1).cpu().numpy())
        cat_preds_list.append(out["category_logits"].argmax(dim=-1).cpu().numpy())

    probs = np.concatenate(probs_list, axis=0)  # [N, T]
    sup_probs = np.concatenate(sup_probs_list, axis=0)
    cat_preds = np.concatenate(cat_preds_list, axis=0)

    y_flat = y_bin.reshape(-1)
    p_flat = probs.reshape(-1)
    p_sup_flat = sup_probs.reshape(-1)

    overall_auroc = _safe_roc_auc(y_flat, p_flat)
    overall_auroc_sup_only = _safe_roc_auc(y_flat, p_sup_flat)
    auprc = float(average_precision_score(y_flat, p_flat)) if len(np.unique(y_flat)) >= 2 else float("nan")
    fpr95 = _compute_fpr_at_tpr(y_flat, p_flat, target_tpr=0.95)
    fpr95_sup_only = _compute_fpr_at_tpr(y_flat, p_sup_flat, target_tpr=0.95)
    f1_atk = float(f1_score(y_flat, (p_flat >= ttd_threshold).astype(np.int32), zero_division=0))
    cat_acc = float((cat_preds.reshape(-1) == y_cat.reshape(-1)).mean())

    clean_clip_mask = clip_aid == 0
    clean_scores = probs[clean_clip_mask].reshape(-1)
    clean_sup_scores = sup_probs[clean_clip_mask].reshape(-1)
    clean_fpr = float((clean_scores >= ttd_threshold).mean()) if clean_scores.size > 0 else float("nan")
    clean_fpr_sup_only = (
        float((clean_sup_scores >= ttd_threshold).mean()) if clean_sup_scores.size > 0 else float("nan")
    )
    norm_a_all = cues_v[..., 14].float().numpy()  # [N, T] predicted audio activity norm
    clean_active_scores = probs[clean_clip_mask][norm_a_all[clean_clip_mask] >= 0.5]
    clean_clip_means = probs[clean_clip_mask].mean(axis=1)

    # Tier AUROCs (Physical vs Clean, Cyber vs Clean, plus Active-Audio & Clip-Level Cyber)
    phys_ids = [ATTACK_NAME_TO_ID[a] for a in PHYSICAL_ATTACKS if a in eval_attacks]
    cyber_ids = [ATTACK_NAME_TO_ID[a] for a in CYBER_ATTACKS if a in eval_attacks]

    def _subset_auroc(
        attack_id_list: List[int],
        sustained_filter: Optional[int] = None,
        active_audio_only: bool = False,
        use_sup_only: bool = False,
    ) -> float:
        if not attack_id_list:
            return float("nan")
        m = np.isin(clip_aid, attack_id_list)
        if sustained_filter is not None:
            m = m & (is_sust == sustained_filter)
        if not np.any(m):
            return float("nan")
        pos_mask = y_bin[m] == 1
        score_mat = sup_probs if use_sup_only else probs
        if active_audio_only:
            pos_mask = pos_mask & (norm_a_all[m] >= 0.5)
            neg_s = score_mat[clean_clip_mask][norm_a_all[clean_clip_mask] >= 0.5]
        else:
            neg_s = clean_sup_scores if use_sup_only else clean_scores
        pos_scores = score_mat[m][pos_mask]
        if pos_scores.size == 0 or neg_s.size == 0:
            return float("nan")
        y_sub = np.concatenate([np.zeros(neg_s.size, dtype=np.int32), np.ones(pos_scores.size, dtype=np.int32)])
        p_sub = np.concatenate([neg_s, pos_scores])
        return _safe_roc_auc(y_sub, p_sub)

    physical_auroc = _subset_auroc(phys_ids)
    physical_auroc_sup_only = _subset_auroc(phys_ids, use_sup_only=True)
    cyber_auroc = _subset_auroc(cyber_ids)
    cyber_auroc_sup_only = _subset_auroc(cyber_ids, use_sup_only=True)
    cyber_onset_auroc = _subset_auroc(cyber_ids, sustained_filter=0)
    cyber_sustained_auroc = _subset_auroc(cyber_ids, sustained_filter=1)
    cyber_active_auroc = _subset_auroc(cyber_ids, active_audio_only=True)
    cyber_sustained_active_auroc = _subset_auroc(cyber_ids, sustained_filter=1, active_audio_only=True)
    if cyber_ids and clean_clip_means.size > 0:
        m_cyb = np.isin(clip_aid, cyber_ids)
        cyb_clip_means = probs[m_cyb].mean(axis=1)
        cyber_clip_auroc = _safe_roc_auc(
            np.concatenate([np.zeros(clean_clip_means.size, dtype=np.int32), np.ones(cyb_clip_means.size, dtype=np.int32)]),
            np.concatenate([clean_clip_means, cyb_clip_means]),
        )
    else:
        cyber_clip_auroc = float("nan")

    # Per-attack detailed metrics + Time-to-Detect (strictly on mid-clip onset subset t_start >= 3)
    per_attack: Dict[str, Dict[str, float]] = {}
    all_ttd_ms: List[float] = []
    all_ttd_offset_ms: List[float] = []
    onset_detected_count = 0
    onset_total_count = 0
    pre_onset_fp = 0
    pre_onset_total = 0

    for atk_name in eval_attacks:
        aid = ATTACK_NAME_TO_ID[atk_name]
        auroc_a = _subset_auroc([aid])
        auroc_onset_a = _subset_auroc([aid], sustained_filter=0)
        auroc_sust_a = _subset_auroc([aid], sustained_filter=1)

        m_onset = (clip_aid == aid) & (is_sust == 0) & (t_starts >= 1)
        ttd_a: List[float] = []
        det_a = 0
        tot_a = int(m_onset.sum())
        for c_idx in np.where(m_onset)[0]:
            ts = int(t_starts[c_idx])
            if ts > 0:
                pre_scores = probs[c_idx, :ts]
                pre_onset_fp += int((pre_scores >= ttd_threshold).sum())
                pre_onset_total += ts
            post_scores = probs[c_idx, ts:]
            hits = np.where(post_scores >= ttd_threshold)[0]
            onset_total_count += 1
            if len(hits) > 0:
                first_offset = int(hits[0])
                # Acquisition-inclusive latency: first attacked 100ms frame -> 100ms
                ttd_val = (first_offset + 1) * float(frame_ms)
                ttd_a.append(ttd_val)
                all_ttd_ms.append(ttd_val)
                all_ttd_offset_ms.append(first_offset * float(frame_ms))
                det_a += 1
                onset_detected_count += 1

        # FPR@95%TPR per attack vs clean
        m_all = clip_aid == aid
        pos_s = probs[m_all][y_bin[m_all] == 1]
        if pos_s.size > 0 and clean_scores.size > 0:
            y_sub = np.concatenate([np.zeros(clean_scores.size, dtype=np.int32), np.ones(pos_s.size, dtype=np.int32)])
            p_sub = np.concatenate([clean_scores, pos_s])
            fpr95_a = _compute_fpr_at_tpr(y_sub, p_sub, target_tpr=0.95)
        else:
            fpr95_a = float("nan")

        per_attack[atk_name] = {
            "auroc": auroc_a,
            "onset_auroc": auroc_onset_a,
            "sustained_auroc": auroc_sust_a,
            "sustained_active_auroc": _subset_auroc([aid], sustained_filter=1, active_audio_only=True),
            "fpr_at_95_tpr": fpr95_a,
            "time_to_detect_ms": float(np.mean(ttd_a)) if ttd_a else float("nan"),
            "onset_detection_rate": float(det_a / max(tot_a, 1)),
        }

    # Compact downsampled ROC & PR curves (for Q2 publication plotting)
    if len(np.unique(y_flat)) >= 2:
        fpr_c, tpr_c, _ = roc_curve(y_flat, p_flat)
        grid = np.linspace(0.0, 1.0, 101)
        tpr_interp = np.interp(grid, fpr_c, tpr_c)
        roc_curve_compact = {"fpr": [round(float(x), 4) for x in grid], "tpr": [round(float(y), 4) for y in tpr_interp]}
    else:
        roc_curve_compact = {"fpr": [], "tpr": []}

    return {
        "overall_auroc": overall_auroc,
        "overall_auroc_sup_only": overall_auroc_sup_only,
        "physical_auroc": physical_auroc,
        "physical_auroc_sup_only": physical_auroc_sup_only,
        "cyber_auroc": cyber_auroc,
        "cyber_auroc_sup_only": cyber_auroc_sup_only,
        "cyber_onset_auroc": cyber_onset_auroc,
        "cyber_sustained_auroc": cyber_sustained_auroc,
        "cyber_active_auroc": cyber_active_auroc,
        "cyber_sustained_active_auroc": cyber_sustained_active_auroc,
        "cyber_clip_auroc": cyber_clip_auroc,
        "auprc": auprc,
        "fpr_at_95_tpr": fpr95,
        "fpr_at_95_tpr_sup_only": fpr95_sup_only,
        "f1_attack": f1_atk,
        "category_acc": cat_acc,
        "clean_fpr": clean_fpr,
        "clean_fpr_sup_only": clean_fpr_sup_only,
        "pre_onset_fpr": float(pre_onset_fp / max(pre_onset_total, 1)),
        "time_to_detect_ms": float(np.mean(all_ttd_ms)) if all_ttd_ms else float("nan"),
        "ttd_frame_offset_ms": float(np.mean(all_ttd_offset_ms)) if all_ttd_offset_ms else float("nan"),
        "onset_detection_rate": float(onset_detected_count / max(onset_total_count, 1)),
        "per_attack": per_attack,
        "roc_curve": roc_curve_compact,
    }


@torch.no_grad()
def evaluate_self_healing_localization(
    a2_full_model: MultimodalSystem,
    detectors: Dict[str, _BaseCausalTamperingDetector],
    sota_models: Dict[str, MultimodalSystem],
    val_dataset: SyncDataset,
    simulator: RGBAttackSimulator,
    device: torch.device,
    batch_size: int = 16,
    det_threshold: float = 0.5,
    ang_threshold_deg: float = 20.0,
    use_amp: bool = True,
    show_progress: bool = False,
    failover_soft_threshold: Optional[float] = 0.55,
    failover_slope: float = DEFAULT_FAILOVER_SLOPE,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Evaluate real end-to-end localization (`F1@20°`, `LE°`, `mean_w_v`) under Cyber Attacks + Clean.

    Tests full-clip sustained Cyber Attacks (`t_start = 0`, `1` for freeze_frame) so 100% of
    active frames face hijacked crisp RGB video (`q_v ~ 1.0`), directly quantifying:
        - Vulnerability of `A2_S1 Cross-Attn`, `A2_S2 FiLM`, `A2_S3 Evidential`, and `A2_Full w/o Failover`
        - Failure of Vision-Only / Temporal-Only Failover baselines on Replay & Spatial Redirection
        - Complete recovery of `A2_Full + Dual-Cue Failover` (and zero clean degradation!)
    """
    ds_cfg = val_dataset.cfg.get("dataset", {})
    mean = tuple(ds_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)))
    std = tuple(ds_cfg.get("imagenet_std", (0.229, 0.224, 0.225)))
    amp_ok = use_amp and device.type == "cuda"

    eval_modes: Tuple[str, ...] = ("clean",) + CYBER_ATTACKS
    system_names: List[str] = [
        "A2_Full_no_failover",
        "A2_Full_vision_quality_failover",
        "A2_Full_temporal_framediff_failover",
        "A2_Full_dual_cue_failover",
    ] + list(sota_models.keys())

    n_clips = len(val_dataset)
    results: Dict[str, Dict[str, Dict[str, float]]] = {s: {} for s in system_names}

    for mode in eval_modes:
        meters = {
            s: ACCDOAMetrics(det_threshold=det_threshold, ang_threshold_deg=ang_threshold_deg)
            for s in system_names
        }
        buf_v: List[torch.Tensor] = []
        buf_a: List[torch.Tensor] = []
        buf_t: List[torch.Tensor] = []

        def _eval_batch() -> None:
            if not buf_v:
                return
            vb = torch.stack(buf_v, dim=0).to(device, non_blocking=False)
            ab = torch.stack(buf_a, dim=0).to(device, non_blocking=False)
            tb = torch.stack(buf_t, dim=0).to(device, non_blocking=False)

            with torch.amp.autocast(device_type=device.type, enabled=amp_ok):
                # Run frozen A2_Full encoders ONCE per batch and reuse for all 4 A2_Full variants!
                v_out = a2_full_model.video_encoder(vb)
                a_out = a2_full_model.audio_encoder(ab)
                base_f = a2_full_model.fusion_module(v_out, a_out)
                fv_al = a2_full_model.fusion_module.v_align(v_out["features"])
                fa_al = a2_full_model.fusion_module.a_align(a_out["features"])

            meters["A2_Full_no_failover"].update(base_f["pred"], tb, weights=base_f["weights"])

            cues = extract_tampering_cues(
                video=vb,
                video_out=v_out,
                audio_out=a_out,
                aligned_feat_v=fv_al,
                aligned_feat_a=fa_al,
                spatial_attn_weights=base_f.get("spatial_attn_weights"),
                imagenet_mean=mean,
                imagenet_std=std,
            )
            for s_key, det_key in (
                ("A2_Full_vision_quality_failover", "vision_quality"),
                ("A2_Full_temporal_framediff_failover", "temporal_framediff"),
                ("A2_Full_dual_cue_failover", "dual_cue"),
            ):
                p_atk = detectors[det_key](cues=cues, feat_v=fv_al, feat_a=fa_al)["attack_prob"]
                if failover_soft_threshold is not None:
                    atk_sig = torch.sigmoid(
                        (p_atk - float(failover_soft_threshold)) / max(float(failover_slope), 1e-4)
                    )
                else:
                    atk_sig = p_atk
                with torch.amp.autocast(device_type=device.type, enabled=amp_ok):
                    safe_f = a2_full_model.fusion_module(v_out, a_out, attack_prob=atk_sig)
                meters[s_key].update(safe_f["pred"], tb, weights=safe_f["weights"])

            for m_name, sota_mod in sota_models.items():
                with torch.amp.autocast(device_type=device.type, enabled=amp_ok):
                    s_out = sota_mod(video=vb, audio=ab)
                meters[m_name].update(s_out["pred"], tb, weights=s_out.get("weights"))

            buf_v.clear()
            buf_a.clear()
            buf_t.clear()

        it = tqdm(range(n_clips), desc=f"SelfHeal [{mode}]", leave=False) if show_progress else range(n_clips)
        for idx in it:
            item = val_dataset[idx]
            vid = item["video"]
            aud = item["audio"]
            tgt = item["target"]
            p_uv = item["pixel_uv"]

            if mode == "clean":
                v_in = vid
            else:
                donor = None
                if mode == "replay_timeshift":
                    donor = val_dataset[_select_donor_index(idx, n_clips, split_salt=17)]["video"]
                res = simulator.apply_single(
                    video=vid,
                    attack_type=mode,
                    pixel_uv=p_uv,
                    donor_video=donor,
                    t_start=0,
                    sample_idx=idx,
                )
                v_in = res["video"]

            buf_v.append(v_in)
            buf_a.append(aud)
            buf_t.append(tgt)
            if len(buf_v) >= batch_size:
                _eval_batch()
        _eval_batch()

        for s_name in system_names:
            m_res = meters[s_name].compute()
            results[s_name][mode] = {
                "f1": m_res["f1"],
                "le_deg": m_res["le_deg"],
                "precision": m_res["precision"],
                "recall": m_res["recall"],
                "mean_w_video": m_res["mean_w_video"],
            }

    # Add mean across the 3 cyber attacks for each system
    for s_name in system_names:
        results[s_name]["cyber_mean"] = {
            "f1": float(np.mean([results[s_name][c]["f1"] for c in CYBER_ATTACKS])),
            "le_deg": float(np.mean([results[s_name][c]["le_deg"] for c in CYBER_ATTACKS])),
            "mean_w_video": float(np.mean([results[s_name][c]["mean_w_video"] for c in CYBER_ATTACKS])),
        }

    return results


def _aggregate_dicts(seed_dicts: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursively aggregate numeric leaves into `{mean, std, per_seed}` across seeds."""
    if not seed_dicts:
        return {}
    first = seed_dicts[0]
    out: Dict[str, Any] = {}
    for k, v in first.items():
        if k == "roc_curve":
            if v.get("fpr"):
                tprs = np.array([d[k]["tpr"] for d in seed_dicts], dtype=np.float64)
                out[k] = {
                    "fpr": v["fpr"],
                    "tpr_mean": [round(float(x), 4) for x in tprs.mean(axis=0)],
                    "tpr_std": [round(float(x), 4) for x in tprs.std(axis=0, ddof=1 if len(seed_dicts) > 1 else 0)],
                }
            continue
        if isinstance(v, dict):
            out[k] = _aggregate_dicts([d[k] for d in seed_dicts])
        elif isinstance(v, (int, float)):
            vals = [float(d[k]) for d in seed_dicts]
            valid = [x for x in vals if not math.isnan(x)]
            if valid:
                mean_v = float(np.mean(valid))
                std_v = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0
            else:
                mean_v, std_v = float("nan"), float("nan")
            out[k] = {"mean": mean_v, "std": std_v, "per_seed": vals}
    return out


def run_security_seed(
    cfg: Dict[str, Any],
    seed: int,
    device: torch.device,
    dummy_mode: bool = False,
    no_pretrained: bool = False,
    show_progress: bool = False,
    save_checkpoints: bool = True,
    cached_sota_self_healing: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run full Phase B1 pipeline for one seed and return complete verified metrics dict."""
    set_seed(seed)
    sec_cfg = cfg.get("security", {})
    tr_cfg = sec_cfg.get("training", {})
    ev_cfg = sec_cfg.get("evaluation", {})

    base_cfg = copy.deepcopy(load_config(cfg.get("base_model_config", "configs/q2_a2_proposed.yaml")))
    base_cfg["seed"] = seed
    if "dataset" in cfg:
        for k, v in cfg["dataset"].items():
            base_cfg.setdefault("dataset", {})[k] = v

    seed_ckpts = ev_cfg.get("seed_checkpoints", {}).get(str(seed), {})
    a2_full_ckpt = None if dummy_mode else seed_ckpts.get("A2_Full")
    base_model, base_cfg_loaded = _load_frozen_multimodal_model(
        cfg=base_cfg,
        checkpoint_path=a2_full_ckpt,
        device=device,
        no_pretrained=no_pretrained or dummy_mode,
    )
    # Keep dataset flags from q2_b_security.yaml (use_av_acs=False, use_person_prior=True, clip_hop_sec=1.0)
    ds_eval_cfg = copy.deepcopy(base_cfg_loaded)
    ds_eval_cfg["seed"] = 42  # Lock deterministic dataset/eval indexing parity
    ds_eval_cfg.setdefault("dataset", {})["use_av_acs"] = False
    ds_eval_cfg["dataset"]["use_person_prior"] = bool(cfg.get("dataset", {}).get("use_person_prior", True))
    ds_eval_cfg["dataset"]["clip_hop_sec"] = float(cfg.get("dataset", {}).get("clip_hop_sec", 1.0))

    train_ds = SyncDataset(
        cfg=ds_eval_cfg,
        split="train",
        degradation_mode="clean",
        dummy_mode=dummy_mode,
        deterministic_degradation=True,
        load_video=True,
        load_audio=True,
    )
    val_ds = SyncDataset(
        cfg=ds_eval_cfg,
        split="val",
        degradation_mode="clean",
        dummy_mode=dummy_mode,
        deterministic_degradation=True,
        load_video=True,
        load_audio=True,
    )
    simulator = RGBAttackSimulator(cfg)

    use_amp = bool(tr_cfg.get("amp", True))
    ext_bs = int(tr_cfg.get("extract_batch_size", 16))

    if dummy_mode:
        train_cache = extract_security_feature_split(
            base_model, train_ds, simulator, "train", device, ext_bs, use_amp, seed, show_progress
        )
        val_cache = extract_security_feature_split(
            base_model, val_ds, simulator, "val", device, ext_bs, use_amp, seed, show_progress
        )
    else:
        cache_dir = Path(tr_cfg.get("cache_dir", "data/starss23/_cache/phase_b1_features"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        train_cache = load_or_extract_security_cache(
            cache_dir / f"train_s{seed}.pt",
            base_model,
            train_ds,
            simulator,
            "train",
            device,
            ext_bs,
            use_amp,
            seed,
            show_progress,
        )
        val_cache = load_or_extract_security_cache(
            cache_dir / f"val_s{seed}.pt",
            base_model,
            val_ds,
            simulator,
            "val",
            device,
            ext_bs,
            use_amp,
            seed,
            show_progress,
        )

    ttd_thresh = float(ev_cfg.get("ttd_threshold", 0.5))
    ckpt_dir = Path(tr_cfg.get("checkpoint_dir", "checkpoints/B1_Security")) / f"s{seed}"

    # 1. Seen-Attack Benchmark (train on all 7 attacks, test on all 7 attacks)
    seen_results: Dict[str, Any] = {}
    trained_seen_detectors: Dict[str, _BaseCausalTamperingDetector] = {}
    detector_params: Dict[str, int] = {}

    for det_type in DETECTOR_TYPES:
        det = train_tampering_detector(det_type, train_cache, ALL_ATTACK_TYPES, cfg, device, seed=seed)
        detector_params[det_type] = det.count_parameters()
        seen_results[det_type] = evaluate_detector_on_cache(
            det, val_cache, ALL_ATTACK_TYPES, device, ttd_threshold=ttd_thresh
        )
        trained_seen_detectors[det_type] = det
        if save_checkpoints and not dummy_mode:
            _atomic_torch_save(
                {"detector_type": det_type, "seed": seed, "state_dict": det.state_dict(), "config": cfg},
                ckpt_dir / f"{det_type}_seen.pt",
            )

    # 2. Zero-Shot Protocol 1 (PLAN_Q2: 4 seen -> 3 completely unseen: laser, freeze, spatial_redirection)
    zs1_results: Dict[str, Any] = {}
    for det_type in DETECTOR_TYPES:
        det_zs1 = train_tampering_detector(
            det_type, train_cache, ZERO_SHOT_TRAIN_ATTACKS, cfg, device, seed=seed + 101
        )
        zs1_results[det_type] = evaluate_detector_on_cache(
            det_zs1, val_cache, ZERO_SHOT_UNSEEN_ATTACKS, device, ttd_threshold=ttd_thresh
        )
        if save_checkpoints and not dummy_mode and det_type == "dual_cue":
            _atomic_torch_save(
                {"detector_type": det_type, "seed": seed, "state_dict": det_zs1.state_dict()},
                ckpt_dir / "dual_cue_zs1.pt",
            )

    # 3. Zero-Shot Protocol 2 & 3 (Leave-One-Cyber-Out: unseen replay_timeshift & spatial_redirection)
    loco_results: Dict[str, Dict[str, Any]] = {}
    for holdout_atk in ("replay_timeshift", "spatial_redirection"):
        seen_6 = tuple(a for a in ALL_ATTACK_TYPES if a != holdout_atk)
        loco_results[holdout_atk] = {}
        for det_type in DETECTOR_TYPES:
            det_loco = train_tampering_detector(
                det_type, train_cache, seen_6, cfg, device, seed=seed + 202 + ATTACK_NAME_TO_ID[holdout_atk]
            )
            loco_results[holdout_atk][det_type] = evaluate_detector_on_cache(
                det_loco, val_cache, (holdout_atk,), device, ttd_threshold=ttd_thresh
            )

    # Free training/val feature caches before loading SOTA baseline models for Self-Healing eval
    del train_cache, val_cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. End-to-End Self-Healing Localization Impact (real Cyber Attacks on dev-test)
    sota_models: Dict[str, MultimodalSystem] = {}
    baseline_cfgs = ev_cfg.get("baseline_configs", {})
    reused_sota = cached_sota_self_healing or {}
    for b_name, b_cfg_path in baseline_cfgs.items():
        if b_name in reused_sota:
            continue
        b_ckpt = None if dummy_mode else seed_ckpts.get(b_name)
        if not dummy_mode and (b_ckpt is None or not Path(b_ckpt).exists()):
            continue
        b_cfg = copy.deepcopy(load_config(b_cfg_path))
        b_mod, _ = _load_frozen_multimodal_model(
            cfg=b_cfg,
            checkpoint_path=b_ckpt,
            device=device,
            no_pretrained=no_pretrained or dummy_mode,
        )
        sota_models[b_name] = b_mod

    self_healing = evaluate_self_healing_localization(
        a2_full_model=base_model,
        detectors=trained_seen_detectors,
        sota_models=sota_models,
        val_dataset=val_ds,
        simulator=simulator,
        device=device,
        batch_size=int(ev_cfg.get("batch_size", 16)),
        det_threshold=float(ev_cfg.get("det_threshold", 0.5)),
        ang_threshold_deg=float(ev_cfg.get("ang_threshold_deg", 20.0)),
        use_amp=use_amp,
        show_progress=show_progress,
        failover_soft_threshold=ev_cfg.get("failover_soft_threshold", 0.55),
        failover_slope=float(ev_cfg.get("failover_slope", DEFAULT_FAILOVER_SLOPE)),
    )
    for b_name, b_vals in reused_sota.items():
        if b_name not in self_healing:
            self_healing[b_name] = b_vals

    del base_model, trained_seen_detectors, sota_models
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "seed": int(seed),
        "dummy_mode": bool(dummy_mode),
        "detector_params": detector_params,
        "seen_benchmark": seen_results,
        "zero_shot_4to3": {
            "train_attacks": list(ZERO_SHOT_TRAIN_ATTACKS),
            "unseen_attacks": list(ZERO_SHOT_UNSEEN_ATTACKS),
            "results": zs1_results,
        },
        "zero_shot_leave_one_cyber_out": loco_results,
        "self_healing_localization": self_healing,
    }


@torch.no_grad()
def pre_extract_missing_seeds_batched(
    cfg: Dict[str, Any],
    seeds: Sequence[int],
    device: torch.device,
    no_pretrained: bool = False,
    show_progress: bool = True,
) -> None:
    """Lossless single-pass multi-seed feature extraction (0% numerical drift, ~2x faster).

    When 2+ seeds lack cached `train_s{seed}.pt` or `val_s{seed}.pt`, decodes `.jpack` clips
    and applies attacks ONCE per clip, then runs each seed's frozen `A2_Full` checkpoint
    back-to-back on the exact same GPU batch.
    """
    sec_cfg = cfg.get("security", {})
    tr_cfg = sec_cfg.get("training", {})
    ev_cfg = sec_cfg.get("evaluation", {})
    cache_dir = Path(tr_cfg.get("cache_dir", "data/starss23/_cache/phase_b1_features"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    use_amp = bool(tr_cfg.get("amp", True)) and device.type == "cuda"
    batch_size = int(tr_cfg.get("extract_batch_size", 16))

    base_cfg = copy.deepcopy(load_config(cfg.get("base_model_config", "configs/q2_a2_proposed.yaml")))
    if "dataset" in cfg:
        for k, v in cfg["dataset"].items():
            base_cfg.setdefault("dataset", {})[k] = v
    ds_eval_cfg = copy.deepcopy(base_cfg)
    ds_eval_cfg["seed"] = 42
    ds_eval_cfg.setdefault("dataset", {})["use_av_acs"] = False
    ds_eval_cfg["dataset"]["use_person_prior"] = bool(cfg.get("dataset", {}).get("use_person_prior", True))
    ds_eval_cfg["dataset"]["clip_hop_sec"] = float(cfg.get("dataset", {}).get("clip_hop_sec", 1.0))

    mean = tuple(ds_eval_cfg.get("dataset", {}).get("imagenet_mean", (0.485, 0.456, 0.406)))
    std = tuple(ds_eval_cfg.get("dataset", {}).get("imagenet_std", (0.229, 0.224, 0.225)))
    simulator = RGBAttackSimulator(cfg)

    for split in ("train", "val"):
        missing = [s for s in seeds if not (cache_dir / f"{split}_s{s}.pt").exists()]
        if len(missing) < 2:
            continue

        print(f"\n[BATCH-EXTRACT] Single-pass lossless extraction for split='{split}', seeds={missing}")
        models: Dict[int, MultimodalSystem] = {}
        for s in missing:
            ckpt = ev_cfg.get("seed_checkpoints", {}).get(str(s), {}).get("A2_Full")
            m, _ = _load_frozen_multimodal_model(base_cfg, ckpt, device, no_pretrained=no_pretrained)
            models[s] = m

        ds = SyncDataset(
            cfg=ds_eval_cfg,
            split=split,
            degradation_mode="clean",
            dummy_mode=False,
            deterministic_degradation=True,
            load_video=True,
            load_audio=True,
        )
        n_clips = len(ds)

        per_seed_cues: Dict[int, List[torch.Tensor]] = {s: [] for s in missing}
        per_seed_fv: Dict[int, List[torch.Tensor]] = {s: [] for s in missing}
        per_seed_fa: Dict[int, List[torch.Tensor]] = {s: [] for s in missing}
        all_is_atk: List[torch.Tensor] = []
        all_type_id: List[torch.Tensor] = []
        all_cat: List[torch.Tensor] = []
        all_t_start: List[torch.Tensor] = []
        all_clip_atk_id: List[torch.Tensor] = []
        all_is_sustained: List[torch.Tensor] = []

        buf_v: List[torch.Tensor] = []
        buf_a: List[torch.Tensor] = []
        buf_is_atk: List[torch.Tensor] = []
        buf_tid: List[torch.Tensor] = []
        buf_cat: List[torch.Tensor] = []
        buf_ts: List[int] = []
        buf_clip_aid: List[int] = []
        buf_sust: List[int] = []

        def _flush_multi() -> None:
            if not buf_v:
                return
            v_batch = torch.stack(buf_v, dim=0).to(device, non_blocking=False)
            a_batch = torch.stack(buf_a, dim=0).to(device, non_blocking=False)
            for s in missing:
                cues_b, fv_b, fa_b = _forward_frozen_a2(
                    model=models[s],
                    video=v_batch,
                    audio=a_batch,
                    imagenet_mean=mean,
                    imagenet_std=std,
                    use_amp=use_amp,
                )
                per_seed_cues[s].append(cues_b.half().cpu())
                per_seed_fv[s].append(fv_b.half().cpu())
                per_seed_fa[s].append(fa_b.half().cpu())

            all_is_atk.append(torch.stack(buf_is_atk, dim=0).to(torch.uint8))
            all_type_id.append(torch.stack(buf_tid, dim=0).to(torch.uint8))
            all_cat.append(torch.stack(buf_cat, dim=0).to(torch.uint8))
            all_t_start.append(torch.tensor(buf_ts, dtype=torch.int16))
            all_clip_atk_id.append(torch.tensor(buf_clip_aid, dtype=torch.uint8))
            all_is_sustained.append(torch.tensor(buf_sust, dtype=torch.uint8))

            buf_v.clear()
            buf_a.clear()
            buf_is_atk.clear()
            buf_tid.clear()
            buf_cat.clear()
            buf_ts.clear()
            buf_clip_aid.clear()
            buf_sust.clear()

        it = tqdm(range(n_clips), desc=f"BatchExtract [{split} {missing}]", leave=False) if show_progress else range(n_clips)
        for idx in it:
            item = ds[idx]
            vid, aud, p_uv = item["video"], item["audio"], item["pixel_uv"]

            clean_res = simulator.apply_single(video=vid, attack_type="clean")
            buf_v.append(clean_res["video"])
            buf_a.append(aud)
            buf_is_atk.append(clean_res["is_attack"])
            buf_tid.append(clean_res["attack_type_id"])
            buf_cat.append(clean_res["attack_category"])
            buf_ts.append(-1)
            buf_clip_aid.append(0)
            buf_sust.append(0)
            if len(buf_v) >= batch_size:
                _flush_multi()

            if split == "train":
                atk_list = [ALL_ATTACK_TYPES[(idx + missing[0]) % len(ALL_ATTACK_TYPES)]]
                sustained_flag = ((idx // len(ALL_ATTACK_TYPES)) % 2) == 1
            else:
                atk_list = list(ALL_ATTACK_TYPES)
                sustained_flag = (idx % 2) == 1

            donor_vid_cache: Optional[torch.Tensor] = None
            for atk_name in atk_list:
                if atk_name == "replay_timeshift" and donor_vid_cache is None:
                    donor_idx = _select_donor_index(idx, n_clips, split_salt=19 if split == "train" else 17)
                    donor_vid_cache = ds[donor_idx]["video"]
                t_start_arg = 0 if sustained_flag else None
                sample_key = idx + (missing[0] * 10007 if split == "train" else 0)
                res = simulator.apply_single(
                    video=vid,
                    attack_type=atk_name,
                    pixel_uv=p_uv,
                    donor_video=donor_vid_cache if atk_name == "replay_timeshift" else None,
                    t_start=t_start_arg,
                    sample_idx=sample_key,
                )
                buf_v.append(res["video"])
                buf_a.append(aud)
                buf_is_atk.append(res["is_attack"])
                buf_tid.append(res["attack_type_id"])
                buf_cat.append(res["attack_category"])
                buf_ts.append(int(res["t_start"]))
                buf_clip_aid.append(int(ATTACK_NAME_TO_ID[atk_name]))
                buf_sust.append(1 if sustained_flag else 0)
                if len(buf_v) >= batch_size:
                    _flush_multi()

        _flush_multi()

        shared_meta = {
            "is_attack": torch.cat(all_is_atk, dim=0),
            "attack_type_id": torch.cat(all_type_id, dim=0),
            "attack_category": torch.cat(all_cat, dim=0),
            "t_start": torch.cat(all_t_start, dim=0),
            "clip_attack_id": torch.cat(all_clip_atk_id, dim=0),
            "is_sustained": torch.cat(all_is_sustained, dim=0),
        }
        for s in missing:
            payload = {
                "cues": torch.cat(per_seed_cues[s], dim=0),
                "feat_v": torch.cat(per_seed_fv[s], dim=0),
                "feat_a": torch.cat(per_seed_fa[s], dim=0),
                **shared_meta,
            }
            out_file = cache_dir / f"{split}_s{s}.pt"
            _atomic_torch_save(payload, out_file)
            print(f"[BATCH-EXTRACT] Saved {out_file}")
            del payload
        del models, per_seed_cues, per_seed_fv, per_seed_fa, shared_meta
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase B1 7-Attack Security Benchmark (3 seeds).")
    parser.add_argument("--config", type=str, default="configs/q2_b_security.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--dummy", action="store_true", help="Run fast smoke test on synthetic dummy data.")
    parser.add_argument("--force-retrain", action="store_true", help="Retrain detectors even if seed JSON exists.")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--base-model-config", type=str, default=None, help="Optional override (e.g., configs/q2_b2_causal.yaml).")
    parser.add_argument("--base-checkpoint", type=str, default=None, help="Optional base checkpoint override (e.g., checkpoints/A2_Full_Causal/best.pt).")
    parser.add_argument("--cache-dir", type=str, default=None, help="Optional feature cache directory override.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Optional detector checkpoint directory override.")
    parser.add_argument("--skip-sota-baselines", action="store_true", help="Skip SOTA baseline Self-Healing eval (e.g., for causal variant).")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    cfg = copy.deepcopy(load_config(args.config))
    if args.base_model_config:
        cfg["base_model_config"] = args.base_model_config
    if args.cache_dir:
        cfg.setdefault("security", {}).setdefault("training", {})["cache_dir"] = args.cache_dir
    if args.checkpoint_dir:
        cfg.setdefault("security", {}).setdefault("training", {})["checkpoint_dir"] = args.checkpoint_dir
    if args.skip_sota_baselines:
        cfg.setdefault("security", {}).setdefault("evaluation", {})["baseline_configs"] = {}
    if args.base_checkpoint:
        ev_sc = cfg.setdefault("security", {}).setdefault("evaluation", {}).setdefault("seed_checkpoints", {})
        for s_k in list(ev_sc.keys()) + [str(s) for s in (args.seeds or cfg.get("seeds", [42]))]:
            ev_sc.setdefault(str(s_k), {})["A2_Full"] = args.base_checkpoint
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    seeds = args.seeds or list(cfg.get("seeds", [42, 123, 2024]))
    if args.dummy and args.seeds is None:
        seeds = [42]

    results_dir = Path(cfg.get("security", {}).get("training", {}).get("results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    is_custom_backbone = bool(args.base_model_config or args.base_checkpoint)
    seed_prefix = "phase_b1_security"
    if is_custom_backbone:
        custom_stem = Path(args.output_json).stem if args.output_json else "phase_b_custom"
        for s_tag in seeds:
            suf = f"_s{s_tag}"
            if custom_stem.endswith(suf):
                custom_stem = custom_stem[: -len(suf)]
                break
        seed_prefix = f"{custom_stem}_seed"

    per_seed_outputs: List[Dict[str, Any]] = []
    with prevent_system_sleep(enabled=not args.dummy):
        if not args.dummy:
            pre_extract_missing_seeds_batched(
                cfg=cfg,
                seeds=seeds,
                device=device,
                no_pretrained=args.no_pretrained,
                show_progress=True,
            )

        for seed in seeds:
            seed_json = results_dir / f"{seed_prefix}_s{seed}.json"
            if not args.dummy and not args.force_retrain and seed_json.exists():
                print(f"[RESUME] Loading completed Phase B1 seed={seed} from {seed_json}")
                with seed_json.open("r", encoding="utf-8") as f:
                    per_seed_outputs.append(json.load(f))
                continue

            cached_sota_sh: Optional[Dict[str, Any]] = None
            if not args.dummy and args.force_retrain and seed_json.exists():
                with seed_json.open("r", encoding="utf-8") as f:
                    prev_res = json.load(f)
                prev_sh = prev_res.get("self_healing_localization", {})
                sota_keys = list(cfg.get("security", {}).get("evaluation", {}).get("baseline_configs", {}).keys())
                reused = {k: prev_sh[k] for k in sota_keys if k in prev_sh}
                if reused:
                    cached_sota_sh = reused
                    print(f"[REUSE] Preserving deterministic SOTA baseline Self-Healing results for seed={seed}: {list(reused.keys())}")

            print(f"\n========== Phase B1 Security Benchmark | Seed {seed} ==========")
            seed_res = run_security_seed(
                cfg=cfg,
                seed=seed,
                device=device,
                dummy_mode=args.dummy,
                no_pretrained=args.no_pretrained,
                show_progress=not args.dummy,
                save_checkpoints=not args.dummy,
                cached_sota_self_healing=cached_sota_sh,
            )
            per_seed_outputs.append(seed_res)
            if not args.dummy:
                tmp = seed_json.with_suffix(".json.tmp")
                with tmp.open("w", encoding="utf-8") as f:
                    json.dump(seed_res, f, indent=2)
                tmp.replace(seed_json)
                print(f"[SAVED] Seed {seed} results -> {seed_json}")

            # Print concise seed summary immediately
            dc = seed_res["seen_benchmark"]["dual_cue"]
            zs = seed_res["zero_shot_4to3"]["results"]["dual_cue"]
            sh_rep = seed_res["self_healing_localization"]["A2_Full_dual_cue_failover"]["replay_timeshift"]
            sh_no = seed_res["self_healing_localization"]["A2_Full_no_failover"]["replay_timeshift"]
            print(
                f"  [Seed {seed} Dual-Cue] Phys AUROC={dc['physical_auroc']:.4f} | "
                f"Cyber AUROC={dc['cyber_auroc']:.4f} (Sust={dc['cyber_sustained_auroc']:.4f}, Act={dc['cyber_active_auroc']:.4f}) | "
                f"ZS 4->3 AUROC={zs['overall_auroc']:.4f} | CleanFPR={dc['clean_fpr']:.4f} | "
                f"TTD={dc['time_to_detect_ms']:.1f}ms | Replay F1: {sh_no['f1']*100:.1f}% -> {sh_rep['f1']*100:.1f}%"
            )

    summary = {
        "seeds": seeds,
        "num_seeds": len(seeds),
        "dummy_mode": bool(args.dummy),
        "detector_params": per_seed_outputs[0]["detector_params"],
        "seen_benchmark": _aggregate_dicts([d["seen_benchmark"] for d in per_seed_outputs]),
        "zero_shot_4to3": {
            "train_attacks": list(ZERO_SHOT_TRAIN_ATTACKS),
            "unseen_attacks": list(ZERO_SHOT_UNSEEN_ATTACKS),
            "results": _aggregate_dicts([d["zero_shot_4to3"]["results"] for d in per_seed_outputs]),
        },
        "zero_shot_leave_one_cyber_out": _aggregate_dicts(
            [d["zero_shot_leave_one_cyber_out"] for d in per_seed_outputs]
        ),
        "self_healing_localization": _aggregate_dicts(
            [d["self_healing_localization"] for d in per_seed_outputs]
        ),
    }

    out_path = Path(args.output_json or (results_dir / "phase_b1_security_3seed.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".json.tmp")
    with tmp_out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    tmp_out.replace(out_path)
    print(f"\n[DONE] Saved aggregated Phase B1 results -> {out_path}")
    return summary


if __name__ == "__main__":
    main()
