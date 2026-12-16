"""DCASE SELD-aligned ACCDOA evaluation metrics for single-class Person detection & localization.

Computes:
    - Detection F1-score at angular error threshold <= 20 degrees (F1@20°)
    - Precision and Recall (with ACCDOA vector norm threshold >= 0.5)
    - Localization Error (LE°): mean angular error in degrees over jointly active frames
    - Optional mean fusion weights [mean_w_video, mean_w_audio] for interpretability
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch


def angular_error_deg(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute element-wise angular error in degrees between 3D vectors [..., 3]."""
    pred_norm = torch.linalg.norm(pred, dim=-1).clamp(min=eps)
    tgt_norm = torch.linalg.norm(target, dim=-1).clamp(min=eps)
    cos_sim = (pred * target).sum(dim=-1) / (pred_norm * tgt_norm)
    cos_sim = cos_sim.clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(cos_sim))


class ACCDOAMetrics:
    """Stateful batch accumulator for DCASE SELD single-class ACCDOA metrics."""

    def __init__(
        self,
        det_threshold: float = 0.5,
        ang_threshold_deg: float = 20.0,
    ) -> None:
        self.det_threshold = float(det_threshold)
        self.ang_threshold_deg = float(ang_threshold_deg)
        self.reset()

    def reset(self) -> None:
        self.tp: int = 0
        self.fp: int = 0
        self.fn: int = 0
        self.le_sum_deg: float = 0.0
        self.le_count: int = 0
        self.total_frames: int = 0
        self.w_video_sum: float = 0.0
        self.w_audio_sum: float = 0.0
        self.weight_frames: int = 0

    @torch.no_grad()
    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> None:
        """Accumulate metrics for a batch of ACCDOA predictions and targets `[..., 3]`."""
        preds_f = preds.detach().to(torch.float32).reshape(-1, 3)
        targets_f = targets.detach().to(torch.float32).reshape(-1, 3)

        pred_norm = torch.linalg.norm(preds_f, dim=-1)
        gt_norm = torch.linalg.norm(targets_f, dim=-1)

        pred_active = pred_norm >= self.det_threshold
        gt_active = gt_norm >= self.det_threshold
        both_active = pred_active & gt_active

        ang_err = angular_error_deg(preds_f, targets_f)
        within_thresh = ang_err <= self.ang_threshold_deg

        # Standard location-dependent DCASE SELD counts:
        # A prediction active at > 20 deg from active GT counts as both FP and FN.
        tp_mask = both_active & within_thresh
        fp_mask = pred_active & (~gt_active | ~within_thresh)
        fn_mask = gt_active & (~pred_active | ~within_thresh)

        self.tp += int(tp_mask.sum().item())
        self.fp += int(fp_mask.sum().item())
        self.fn += int(fn_mask.sum().item())

        if both_active.any():
            self.le_sum_deg += float(ang_err[both_active].sum().item())
            self.le_count += int(both_active.sum().item())

        self.total_frames += int(preds_f.shape[0])

        if weights is not None:
            w_f = weights.detach().to(torch.float32).reshape(-1, 2)
            self.w_video_sum += float(w_f[:, 0].sum().item())
            self.w_audio_sum += float(w_f[:, 1].sum().item())
            self.weight_frames += int(w_f.shape[0])

    def compute(self) -> Dict[str, float]:
        """Compute final Precision, Recall, F1@20°, and Localization Error (LE°)."""
        denom_p = self.tp + self.fp
        denom_r = self.tp + self.fn
        precision = (self.tp / denom_p) if denom_p > 0 else 0.0
        recall = (self.tp / denom_r) if denom_r > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        le_deg = (self.le_sum_deg / self.le_count) if self.le_count > 0 else 180.0

        result = {
            "f1": float(f1),
            "precision": float(precision),
            "recall": float(recall),
            "le_deg": float(le_deg),
            "tp": float(self.tp),
            "fp": float(self.fp),
            "fn": float(self.fn),
            "matched_active_frames": float(self.le_count),
            "total_frames": float(self.total_frames),
        }
        if self.weight_frames > 0:
            result["mean_w_video"] = float(self.w_video_sum / self.weight_frames)
            result["mean_w_audio"] = float(self.w_audio_sum / self.weight_frames)
        else:
            result["mean_w_video"] = math.nan
            result["mean_w_audio"] = math.nan
        return result


def compute_seld_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    det_threshold: float = 0.5,
    ang_threshold_deg: float = 20.0,
    weights: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Stateless convenience wrapper for computing ACCDOA metrics on a single batch."""
    meter = ACCDOAMetrics(det_threshold=det_threshold, ang_threshold_deg=ang_threshold_deg)
    meter.update(preds=preds, targets=targets, weights=weights)
    return meter.compute()
