"""Training Losses, Quality Auxiliary Supervision, and Modality Dropout (T3.2).

Implements the PLAN.md objective:
    L_total = L_accdoa_fused + 0.3 * (L_accdoa_v + L_accdoa_a) + 0.2 * L_quality

And training-time Modality Dropout:
    - 30% probability: severely degrade or zero out Video stream -> low target quality_v
    - 15% probability: severely noise or zero out Audio stream   -> low target quality_a
    - 55% probability: keep both streams intact                  -> high target quality (1.0)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.degradation import DegradationTransform


class ModalityDropout:
    """Stochastic training-time modality dropout & corruption with paired quality targets."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        cfg = cfg or {}
        loss_cfg = cfg.get("loss", cfg)
        md_cfg = loss_cfg.get("modality_dropout", {})

        self.enabled = bool(md_cfg.get("enabled", True))
        self.p_drop_video = float(md_cfg.get("p_drop_video", 0.30))
        self.p_drop_audio = float(md_cfg.get("p_drop_audio", 0.15))
        if self.p_drop_video + self.p_drop_audio > 1.0 + 1e-6:
            raise ValueError("p_drop_video + p_drop_audio must not exceed 1.0.")

        self.video_drop_low_quality = float(md_cfg.get("video_drop_low_quality", 0.05))
        self.audio_drop_low_quality = float(md_cfg.get("audio_drop_low_quality", 0.05))
        self.video_hard_zero_prob = float(md_cfg.get("video_hard_zero_prob", 0.35))
        self.audio_hard_zero_prob = float(md_cfg.get("audio_hard_zero_prob", 0.35))

        self.degradation = DegradationTransform(cfg)

    def __call__(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        pixel_uv: torch.Tensor,
        training: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply per-sample modality dropout during training and emit quality supervision targets.

        Returns:
            (video_out, audio_out, q_video_target [B, T, 1], q_audio_target [B, T, 1])
        """
        bsz, t_steps = pixel_uv.shape[0], pixel_uv.shape[1]
        device = pixel_uv.device

        q_video_target = torch.ones((bsz, t_steps, 1), dtype=torch.float32, device=device)
        q_audio_target = torch.ones((bsz, t_steps, 1), dtype=torch.float32, device=device)

        if not (self.enabled and training):
            return video, audio, q_video_target, q_audio_target

        vid_out = video.clone()
        aud_out = audio.clone()

        for b in range(bsz):
            u = float(torch.rand(1, generator=generator).item())
            if u < self.p_drop_video:
                # Corrupt or zero Video stream (label-blind: NEVER anchors boxes on ground-truth pixel_uv!)
                hard_zero = float(torch.rand(1, generator=generator).item()) < self.video_hard_zero_prob
                if hard_zero:
                    vid_out[b] = 0.0
                    q_video_target[b] = 0.0
                else:
                    mode = "low_light" if float(torch.rand(1, generator=generator).item()) < 0.5 else "blur_occlusion"
                    # Sample random occlusion coordinates independent of ground-truth person location
                    # to prevent target leakage when evaluating on person-targeted blur_occlusion.
                    rand_uv = torch.rand(pixel_uv[b].shape, generator=generator).to(
                        device=pixel_uv.device, dtype=pixel_uv.dtype
                    )
                    v_deg, _, _ = self.degradation(
                        video=vid_out[b],
                        audio=aud_out[b],
                        pixel_uv=rand_uv,
                        mode=mode,
                        sample_idx=None,
                        raw_audio=False,
                    )
                    vid_out[b] = v_deg
                    q_video_target[b] = self.video_drop_low_quality

            elif u < (self.p_drop_video + self.p_drop_audio):
                # Corrupt or zero Audio stream (microphone outage / heavy AWGN)
                hard_zero = float(torch.rand(1, generator=generator).item()) < self.audio_hard_zero_prob
                if hard_zero:
                    aud_out[b] = 0.0
                    q_audio_target[b] = 0.0
                else:
                    rng = torch.Generator(device="cpu")
                    if generator is not None:
                        rng.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=generator).item()))
                    else:
                        rng.seed()
                    a_deg, _ = self.degradation.apply_audio_feature_noise(aud_out[b], rng=rng)
                    aud_out[b] = a_deg
                    q_audio_target[b] = self.audio_drop_low_quality

        return vid_out, aud_out, q_video_target, q_audio_target


class MultimodalACCDOALoss(nn.Module):
    """Combined ACCDOA MSE Loss + Auxiliary Unimodal Loss + Quality Supervision Loss."""

    def __init__(
        self,
        aux_branch_weight: float = 0.3,
        quality_loss_weight: float = 0.2,
        evidential_loss_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.aux_branch_weight = float(aux_branch_weight)
        self.quality_loss_weight = float(quality_loss_weight)
        self.evidential_loss_weight = float(evidential_loss_weight)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "MultimodalACCDOALoss":
        loss_cfg = cfg.get("loss", cfg)
        return cls(
            aux_branch_weight=float(loss_cfg.get("aux_branch_weight", 0.3)),
            quality_loss_weight=float(loss_cfg.get("quality_loss_weight", 0.2)),
            evidential_loss_weight=float(loss_cfg.get("evidential_loss_weight", 0.0)),
        )

    def forward(
        self,
        outputs: Dict[str, Any],
        target: torch.Tensor,
        q_video_target: Optional[torch.Tensor] = None,
        q_audio_target: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total loss and scalar breakdown dictionary.

        Args:
            outputs: Dict returned by `MultimodalSystem.forward(...)`.
            target: Ground-truth ACCDOA FloatTensor `[B, T, 3]`.
            q_video_target: Target quality `[B, T, 1]` in `[0, 1]` for video branch.
            q_audio_target: Target quality `[B, T, 1]` in `[0, 1]` for audio branch.
        """
        pred_fused = outputs["pred"]
        loss_fused = F.mse_loss(pred_fused, target)

        v_out = outputs.get("video_out")
        a_out = outputs.get("audio_out")
        is_multimodal = (v_out is not None) and (a_out is not None)

        zero = pred_fused.new_zeros(())
        loss_v = F.mse_loss(v_out["pred"], target) if (is_multimodal and v_out is not None) else zero
        loss_a = F.mse_loss(a_out["pred"], target) if (is_multimodal and a_out is not None) else zero

        # AMP-safe MSE quality supervision in [0, 1]
        q_losses = []
        if v_out is not None and q_video_target is not None:
            q_losses.append(F.mse_loss(v_out["quality"], q_video_target.to(v_out["quality"].dtype)))
        if a_out is not None and q_audio_target is not None:
            q_losses.append(F.mse_loss(a_out["quality"], q_audio_target.to(a_out["quality"].dtype)))

        loss_quality = (sum(q_losses) / len(q_losses)) if q_losses else zero

        # Optional Gaussian NLL uncertainty calibration for Evidential / TMC baseline (S3)
        loss_evid = zero
        if (
            self.evidential_loss_weight > 0.0
            and is_multimodal
            and "log_var_v" in outputs
            and "log_var_a" in outputs
        ):
            mse_v_f = (v_out["pred"].float() - target.float()).pow(2).mean(dim=-1, keepdim=True)
            mse_a_f = (a_out["pred"].float() - target.float()).pow(2).mean(dim=-1, keepdim=True)
            lv_v = outputs["log_var_v"].float()
            lv_a = outputs["log_var_a"].float()
            nll_v = 0.5 * (torch.exp(-lv_v) * mse_v_f + lv_v).mean()
            nll_a = 0.5 * (torch.exp(-lv_a) * mse_a_f + lv_a).mean()
            loss_evid = (0.5 * (nll_v + nll_a)).to(pred_fused.dtype)

        if is_multimodal:
            total_loss = (
                loss_fused
                + self.aux_branch_weight * (loss_v + loss_a)
                + self.quality_loss_weight * loss_quality
                + self.evidential_loss_weight * loss_evid
            )
        else:
            total_loss = loss_fused + self.quality_loss_weight * loss_quality

        breakdown = {
            "loss_total": float(total_loss.detach().item()),
            "loss_fused": float(loss_fused.detach().item()),
            "loss_video": float(loss_v.detach().item()),
            "loss_audio": float(loss_a.detach().item()),
            "loss_quality": float(loss_quality.detach().item()),
        }
        return total_loss, breakdown
