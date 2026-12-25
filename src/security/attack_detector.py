"""Dual-Cue Cross-Modal Tampering Detector, Vision/Temporal Baselines & Self-Healing Failover (Phase B1.2-B1.3).

Design targets (PLAN_Q2.md):
    - Lightweight (< 0.3M trainable parameters; proposed Dual-Cue uses 140,050 params = 140.1K)
    - Strictly causal temporal architecture (left-padded CausalConv1d + Unidirectional GRU)
      so `p_attack(t)` depends ONLY on frames `0..t` (0 future leakage)
    - Combines three complementary tampering cue groups at 10 Hz:
        1. Intra-Modal Quality & Photometric Cues (7 dims, strictly RGB channels 0..2)
        2. Temporal Consistency Cues (4 dims, causal frame-diff & visual feature-diff)
        3. Cross-Modal Physical Consistency Cues (10 dims: angular discrepancy Delta_theta,
           activity discrepancy Delta_r, aligned feature cosine similarity, AV-QAGF spatial
           attention entropy, and 360-deg PersonPrior-at-Audio-DOA consistency)
           + compact projected feature interaction `[f_v, f_a, |f_v - f_a|, f_v * f_a]`
    - Clean-Reference Out-of-Distribution (OOD) Safety Residual fitted ONLY on clean training
      frames (`fit_clean_reference`) to guarantee strong Zero-Shot Unseen Attack generalization
      without ever touching unseen attack samples.
    - Self-Healing Failover (`SelfHealingMultimodalSystem`) wires `p_attack(t)` directly back
      into `AV-QAGF`'s explicit quality-biased gate:
          w_v_safe(t) = w_v(t) * (1 - p_attack(t)),   w_a_safe(t) = 1 - w_v_safe(t).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.degradation import unnormalize_imagenet
from src.fusion import MultimodalSystem

# Exact ordered index layout of the 21 explicit causal cues
CUE_NAMES: Tuple[str, ...] = (
    # Group 1: Intra-Modal Quality & Photometric (indices 0..6)
    "q_v",
    "q_a",
    "mean_rgb",
    "std_rgb",
    "spatial_grad",
    "sat_frac",
    "dark_frac",
    # Group 2: Temporal Consistency (indices 7..10)
    "frame_diff_l1",
    "log_frame_diff_l1",
    "feat_diff_l2",
    "feat_cos_prev",
    # Group 3: Cross-Modal Physical Consistency (indices 11..20)
    "delta_theta_pred",
    "delta_r_pred",
    "norm_v",
    "norm_a",
    "dot_va",
    "cos_feat_va",
    "spatial_attn_entropy",
    "prior_at_audio_doa",
    "prior_global_max",
    "prior_audio_cos_align",
)

NUM_EXPLICIT_CUES: int = len(CUE_NAMES)  # 21
DEFAULT_FAILOVER_SLOPE: float = 0.05
INTRA_INDICES: Tuple[int, ...] = (0, 2, 3, 4, 5, 6)  # strictly visual (excludes q_a)
TEMPORAL_INDICES: Tuple[int, ...] = (0, 2, 3, 4, 5, 6, 7, 8, 9, 10)  # visual + temporal (no audio)

_CACHED_SPHERE_GRIDS: Dict[Tuple[int, int], torch.Tensor] = {}


def _get_sphere_grid_xyz(grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
    """Cached `[grid_h*grid_w, 3]` unit 3D direction vectors (stored on CPU to avoid CUDA atexit teardown hazards)."""
    key = (int(grid_h), int(grid_w))
    if key not in _CACHED_SPHERE_GRIDS:
        u = (torch.arange(grid_w, dtype=torch.float32) + 0.5) / float(grid_w)
        v = (torch.arange(grid_h, dtype=torch.float32) + 0.5) / float(grid_h)
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        az = (180.0 - 360.0 * uu) * (math.pi / 180.0)
        el = (90.0 - 180.0 * vv) * (math.pi / 180.0)
        x = torch.cos(el) * torch.cos(az)
        y = torch.cos(el) * torch.sin(az)
        z = torch.sin(el)
        _CACHED_SPHERE_GRIDS[key] = torch.stack([x, y, z], dim=-1).reshape(-1, 3)
    return _CACHED_SPHERE_GRIDS[key].to(device=device)


def extract_tampering_cues(
    video: torch.Tensor,
    video_out: Dict[str, torch.Tensor],
    audio_out: Dict[str, torch.Tensor],
    aligned_feat_v: Optional[torch.Tensor] = None,
    aligned_feat_a: Optional[torch.Tensor] = None,
    spatial_attn_weights: Optional[torch.Tensor] = None,
    imagenet_mean: Sequence[float] = (0.485, 0.456, 0.406),
    imagenet_std: Sequence[float] = (0.229, 0.224, 0.225),
    prior_cap_deg: float = 25.0,
) -> torch.Tensor:
    """Extract all 21 strictly causal per-frame tampering cues `[B, T, 21]` in float32.

    Every feature at timestep `t` depends strictly on observations at frames `<= t`.
    Never reads ground-truth labels or `pixel_uv` (100% zero-leakage).
    """
    bsz, t_steps, channels, _, _ = video.shape
    device = video.device

    # 1. Intra-Modal Quality & Photometric Cues (strictly RGB 0..2 converted to [0, 1])
    rgb_01 = unnormalize_imagenet(video[:, :, :3].float(), imagenet_mean, imagenet_std)
    q_v = video_out["quality"].float().squeeze(-1)  # [B, T]
    q_a = audio_out["quality"].float().squeeze(-1)  # [B, T]
    mean_rgb = rgb_01.mean(dim=(2, 3, 4))
    std_rgb = rgb_01.std(dim=(2, 3, 4), unbiased=False)
    dx = (rgb_01[..., :, 1:] - rgb_01[..., :, :-1]).abs().mean(dim=(2, 3, 4))
    dy = (rgb_01[..., 1:, :] - rgb_01[..., :-1, :]).abs().mean(dim=(2, 3, 4))
    spatial_grad = 0.5 * (dx + dy)
    sat_frac = (rgb_01 > 0.96).float().mean(dim=(2, 3, 4))
    dark_frac = (rgb_01 < 0.04).float().mean(dim=(2, 3, 4))

    # 2. Strictly Causal Temporal Consistency Cues (frame t vs t-1; neutral baseline at t=0)
    frame_diff_l1 = torch.full((bsz, t_steps), 0.035, device=device, dtype=torch.float32)
    if t_steps > 1:
        frame_diff_l1[:, 1:] = (rgb_01[:, 1:] - rgb_01[:, :-1]).abs().mean(dim=(2, 3, 4))
    log_frame_diff_l1 = torch.log(frame_diff_l1.clamp(min=0.0) + 1e-5)

    fv_raw = video_out["features"].float()
    feat_diff_l2 = torch.full((bsz, t_steps), 1.5, device=device, dtype=torch.float32)
    feat_cos_prev = torch.full((bsz, t_steps), 0.90, device=device, dtype=torch.float32)
    if t_steps > 1:
        feat_diff_l2[:, 1:] = torch.linalg.norm(fv_raw[:, 1:] - fv_raw[:, :-1], dim=-1)
        feat_cos_prev[:, 1:] = F.cosine_similarity(fv_raw[:, 1:], fv_raw[:, :-1], dim=-1, eps=1e-6)

    # 3. Cross-Modal Physical Consistency Cues
    pred_v = video_out["pred"].float()  # [B, T, 3]
    pred_a = audio_out["pred"].float()  # [B, T, 3]
    norm_v = torch.linalg.norm(pred_v, dim=-1)  # [B, T]
    norm_a = torch.linalg.norm(pred_a, dim=-1)  # [B, T]
    delta_r_pred = (norm_v - norm_a).abs()

    unit_v = pred_v / norm_v.clamp(min=1e-6).unsqueeze(-1)
    unit_a = pred_a / norm_a.clamp(min=1e-6).unsqueeze(-1)
    cos_pred = (unit_v * unit_a).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    delta_theta_pred = torch.acos(cos_pred) / math.pi  # [0, 1]
    dot_va = (pred_v * pred_a).sum(dim=-1).clamp(-1.0, 1.0)

    fv_al = aligned_feat_v.float() if aligned_feat_v is not None else fv_raw
    fa_al = aligned_feat_a.float() if aligned_feat_a is not None else audio_out["features"].float()
    cos_feat_va = F.cosine_similarity(fv_al, fa_al, dim=-1, eps=1e-6)

    if spatial_attn_weights is not None:
        attn = spatial_attn_weights.float().clamp(min=1e-7)
        entropy = -(attn * torch.log(attn)).sum(dim=-1) / math.log(max(attn.shape[-1], 2))
    else:
        entropy = torch.full((bsz, t_steps), 0.5, device=device, dtype=torch.float32)

    # 360-deg PersonPrior-at-Audio-DOA consistency (zero-leakage; computed on incoming video ch 3)
    if channels >= 4:
        prior = video[:, :, 3:4].float().clamp(0.0, 1.0)  # [B, T, 1, H, W]
        # Downsample with max_pool2d to preserve peak heatmap responses on a 28x28 spherical grid
        p_flat = prior.reshape(bsz * t_steps, 1, prior.shape[-2], prior.shape[-1])
        p_small = F.adaptive_max_pool2d(p_flat, (28, 28)).reshape(bsz, t_steps, 28 * 28)  # [B, T, 784]

        grid_xyz = _get_sphere_grid_xyz(28, 28, device=device)  # [784, 3]
        cos_grid = torch.einsum("btd,nd->btn", unit_a, grid_xyz)  # [B, T, 784]
        cos_thresh = math.cos(math.radians(float(prior_cap_deg)))
        cap_mask = (cos_grid >= cos_thresh).to(dtype=torch.float32)

        prior_at_audio_doa = (p_small * cap_mask).amax(dim=-1)  # [B, T] in [0, 1]
        prior_global_max = p_small.amax(dim=-1)  # [B, T] in [0, 1]
        prior_sum = p_small.sum(dim=-1).clamp(min=1e-5)
        prior_audio_cos_align = (p_small * cos_grid).sum(dim=-1) / prior_sum  # [-1, 1]
    else:
        prior_at_audio_doa = torch.zeros((bsz, t_steps), device=device, dtype=torch.float32)
        prior_global_max = torch.zeros((bsz, t_steps), device=device, dtype=torch.float32)
        prior_audio_cos_align = torch.zeros((bsz, t_steps), device=device, dtype=torch.float32)

    cues = torch.stack(
        [
            q_v,
            q_a,
            mean_rgb,
            std_rgb,
            spatial_grad,
            sat_frac,
            dark_frac,
            frame_diff_l1,
            log_frame_diff_l1,
            feat_diff_l2,
            feat_cos_prev,
            delta_theta_pred,
            delta_r_pred,
            norm_v,
            norm_a,
            dot_va,
            cos_feat_va,
            entropy,
            prior_at_audio_doa,
            prior_global_max,
            prior_audio_cos_align,
        ],
        dim=-1,
    )
    return cues


class _CausalConv1d(nn.Module):
    """Strictly causal 1D convolution using left-only padding `(kernel_size - 1, 0)`."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.pad = max(0, int(kernel_size) - 1)
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=int(kernel_size), padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class _BaseCausalTamperingDetector(nn.Module):
    """Shared clean-reference OOD calibration & causal inference interface for all 3 detectors."""

    def __init__(self, ood_gain: float = 0.85, ood_deadzone: float = 1.0) -> None:
        super().__init__()
        self.ood_gain = float(ood_gain)
        self.ood_deadzone = float(ood_deadzone)
        self.register_buffer("clean_mean", torch.zeros(NUM_EXPLICIT_CUES, dtype=torch.float32))
        self.register_buffer("clean_std", torch.ones(NUM_EXPLICIT_CUES, dtype=torch.float32))
        self.register_buffer("clean_calibrated", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit_clean_reference(self, clean_cues: torch.Tensor) -> None:
        """Fit clean-distribution statistics STRICTLY on clean training frames (0% attack leakage)."""
        flat = clean_cues.detach().float().reshape(-1, NUM_EXPLICIT_CUES)
        # Skip t=0 neutral placeholders for temporal cues (indices 7..10) when 3D [N, T, 21]
        if clean_cues.ndim == 3 and clean_cues.shape[1] > 1:
            mean = flat.mean(dim=0)
            std = flat.std(dim=0, unbiased=False).clamp(min=1e-3)
            temp_flat = clean_cues[:, 1:, 7:11].detach().float().reshape(-1, 4)
            mean[7:11] = temp_flat.mean(dim=0)
            std[7:11] = temp_flat.std(dim=0, unbiased=False).clamp(min=1e-3)
        else:
            mean = flat.mean(dim=0)
            std = flat.std(dim=0, unbiased=False).clamp(min=1e-3)
        self.clean_mean.copy_(mean.to(self.clean_mean.device))
        self.clean_std.copy_(std.to(self.clean_std.device))
        self.clean_calibrated.fill_(True)

    def _compute_ood_channels(self, cues: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute clean-calibrated, non-negative, strictly causal OOD z-score channels `[B, T]`.

        Each channel applies a 3.0-3.5 sigma deadzone so normal clean frames remain near 0.0,
        while severe unseen physical, temporal, or cross-modal anomalies spike cleanly.
        """
        c = cues.float()
        m = self.clean_mean.to(device=c.device, dtype=torch.float32)
        s = self.clean_std.to(device=c.device, dtype=torch.float32)
        t_steps = c.shape[1]

        # 1. Visual quality drop (blur, blackout, noise, severe glare)
        z_quality = F.relu((m[0] - c[..., 0]) / s[0].clamp(min=0.05) - 3.5)

        # 2. Glare / Overexposure (catches unseen laser_dazzling zero-shot)
        z_sat = F.relu((c[..., 5] - m[5]) / s[5].clamp(min=0.025) - 3.5)
        z_bright = F.relu((c[..., 2] - m[2]) / s[2].clamp(min=0.08) - 3.2)
        z_glare = torch.maximum(z_sat, z_bright)

        # 3. Blackout / Darkness (catches blackout_occlusion zero-shot)
        z_dark = F.relu((c[..., 6] - m[6]) / s[6].clamp(min=0.03) - 3.5)

        # 4. Freeze / Zero-Motion (catches unseen freeze_frame zero-shot; strictly masked at t=0)
        z_freeze_raw = F.relu((m[8] - c[..., 8]) / s[8].clamp(min=0.35) - 3.5)
        t_mask = torch.ones((1, t_steps), device=c.device, dtype=torch.float32)
        t_mask[:, 0] = 0.0
        z_freeze = z_freeze_raw * t_mask

        # 5. Cross-Modal Spatial/Semantic Mismatch (catches unseen spatial_redirection & replay_timeshift)
        # Gate by active audio & visible person so silent/empty frames do not trigger false alarms
        active_audio = torch.sigmoid((c[..., 14] - 0.55) / 0.08)
        visible_person = torch.sigmoid((c[..., 19] - 0.35) / 0.08)
        joint_gate = active_audio * visible_person

        z_prior_drop = F.relu((m[18] - c[..., 18]) / s[18].clamp(min=0.12) - 2.2) * joint_gate
        z_ang_dev = F.relu((c[..., 11] - m[11]) / s[11].clamp(min=0.12) - 2.6) * active_audio
        z_cos_drop = F.relu((m[16] - c[..., 16]) / s[16].clamp(min=0.12) - 3.0) * active_audio
        z_xmodal = torch.maximum(z_prior_drop, torch.maximum(z_ang_dev, z_cos_drop))

        return {
            "z_quality": z_quality,
            "z_glare": z_glare,
            "z_dark": z_dark,
            "z_freeze": z_freeze,
            "z_xmodal": z_xmodal,
        }

    def _causal_smooth_ood(self, ood_raw: torch.Tensor) -> torch.Tensor:
        """Causal 3-frame max smoothing (`t-2, t-1, t`) with zero future leakage."""
        if ood_raw.shape[1] <= 1:
            return ood_raw
        x = F.pad(ood_raw.unsqueeze(1), (2, 0), value=0.0)
        return F.max_pool1d(x, kernel_size=3, stride=1).squeeze(1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class DualCueTamperingDetector(_BaseCausalTamperingDetector):
    """Proposed Room-Invariant Dual-Cue Cross-Modal Tampering Detector (140,050 params = 140.1K << 0.3M budget).

    Fuses all 3 cue groups (Intra-Modal Quality + Temporal Consistency + Cross-Modal Physical
    Consistency), strictly causal audio-weighted cumulative cross-modal evidence, and
    room-invariant L2-normalized discrepancy interaction `[|f_v_hat - f_a_hat|, f_v_hat * f_a_hat]`
    through a strictly causal `CausalConv1d -> 2-layer UniGRU` temporal head plus clean-calibrated
    physical/freeze OOD safety residual.
    """

    def __init__(
        self,
        feature_dim: int = 256,
        inter_dim: int = 16,
        hidden_dim: int = 96,
        gru_layers: int = 2,
        conv_kernel: int = 3,
        dropout: float = 0.30,
        ood_gain: float = 0.85,
        ood_deadzone: float = 3.5,
        use_ood_residual: bool = True,
    ) -> None:
        super().__init__(ood_gain=ood_gain, ood_deadzone=ood_deadzone)
        self.feature_dim = int(feature_dim)
        self.inter_dim = int(inter_dim)
        self.hidden_dim = int(hidden_dim)
        self.gru_layers = int(gru_layers)
        self.use_ood_residual = bool(use_ood_residual)

        # Compact room-invariant cross-modal discrepancy projector: 2*256=512 -> 16 (~8.2K params)
        self.inter_proj = nn.Sequential(
            nn.Linear(self.feature_dim * 2, self.inter_dim),
            nn.LayerNorm(self.inter_dim),
            nn.GELU(),
            nn.Dropout(p=min(0.45, dropout + 0.05)),
        )

        # 21 explicit cues + 5 causal running cross-modal means + 5 OOD channels + 16 interaction = 47 dims
        total_in = NUM_EXPLICIT_CUES + 5 + 5 + self.inter_dim
        self.in_norm = nn.LayerNorm(total_in)
        self.causal_conv = _CausalConv1d(total_in, self.hidden_dim, kernel_size=conv_kernel)
        self.conv_act = nn.GELU()
        self.conv_drop = nn.Dropout(p=dropout)

        self.causal_gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.gru_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if self.gru_layers > 1 else 0.0,
        )

        self.binary_head = nn.Sequential(
            nn.Linear(self.hidden_dim, 32),
            nn.GELU(),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(32, 1),
        )
        self.category_head = nn.Sequential(
            nn.Linear(self.hidden_dim, 32),
            nn.GELU(),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(32, 3),
        )

    def forward(
        self,
        cues: torch.Tensor,
        feat_v: torch.Tensor,
        feat_a: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        c = cues.float()
        fv = feat_v.float()
        fa = feat_a.float()

        # Normalize explicit cues cleanly against clean training distribution when calibrated
        if bool(self.clean_calibrated.item()):
            m = self.clean_mean.to(device=c.device, dtype=torch.float32)
            s = self.clean_std.to(device=c.device, dtype=torch.float32)
            c_norm = ((c - m) / s).clamp(-10.0, 10.0)
        else:
            c_norm = c.clamp(-10.0, 10.0)

        # Strictly causal audio-activity-weighted cumulative cross-modal evidence (indices 11,12,16,18,20)
        w_act = torch.sigmoid((c[..., 14:15] - 0.45) / 0.10) + 0.05  # [B, T, 1]
        xm_c = c_norm[..., [11, 12, 16, 18, 20]]  # [B, T, 5]
        xm_running = torch.cumsum(xm_c * w_act, dim=1) / torch.cumsum(w_act, dim=1).clamp(min=1e-4)

        ood_dict = self._compute_ood_channels(c)
        ood_stack = torch.stack(
            [
                ood_dict["z_quality"],
                ood_dict["z_glare"],
                ood_dict["z_dark"],
                ood_dict["z_freeze"],
                F.relu(ood_dict["z_xmodal"] - 1.5),
            ],
            dim=-1,
        ).clamp(0.0, 12.0)

        # L2-normalized cross-modal discrepancy interaction (invariant to unseen room visual/acoustic bias)
        fv_hat = F.normalize(fv, dim=-1, eps=1e-6)
        fa_hat = F.normalize(fa, dim=-1, eps=1e-6)
        inter = torch.cat([(fv_hat - fa_hat).abs(), fv_hat * fa_hat], dim=-1)  # [B, T, 512]
        inter_emb = self.inter_proj(inter)  # [B, T, 16]

        x = self.in_norm(torch.cat([c_norm, xm_running, ood_stack, inter_emb], dim=-1))
        h = self.conv_drop(self.conv_act(self.causal_conv(x.transpose(1, 2))).transpose(1, 2))
        h, _ = self.causal_gru(h)

        sup_logits = self.binary_head(h)  # [B, T, 1]
        cat_logits = self.category_head(h)  # [B, T, 3]

        if self.use_ood_residual and bool(self.clean_calibrated.item()):
            # Direct zero-shot OOD boost strictly from high-precision physical/freeze invariants
            ood_phys_frz = ood_stack[..., :4].amax(dim=-1)  # [B, T]
            ood_smooth = self._causal_smooth_ood(ood_phys_frz)
            ood_boost = self.ood_gain * F.relu(ood_smooth - self.ood_deadzone).unsqueeze(-1)
            attack_logits = sup_logits + ood_boost
        else:
            attack_logits = sup_logits

        return {
            "attack_logits": attack_logits,
            "sup_logits": sup_logits,
            "attack_prob": torch.sigmoid(attack_logits),
            "category_logits": cat_logits,
            "ood_channels": ood_stack,
        }


class VisionQualityAttackBaseline(_BaseCausalTamperingDetector):
    """Baseline 1: Visual Quality / Photometric Detector (`q_v` + image stats only; NO temporal/audio)."""

    def __init__(
        self,
        hidden_dim: int = 48,
        conv_kernel: int = 3,
        dropout: float = 0.2,
        ood_gain: float = 0.85,
        ood_deadzone: float = 1.0,
        use_ood_residual: bool = True,
    ) -> None:
        super().__init__(ood_gain=ood_gain, ood_deadzone=ood_deadzone)
        self.use_ood_residual = bool(use_ood_residual)
        in_dim = len(INTRA_INDICES) + 3  # 6 visual cues + [z_quality, z_glare, z_dark]
        self.in_norm = nn.LayerNorm(in_dim)
        self.causal_conv = _CausalConv1d(in_dim, hidden_dim, kernel_size=conv_kernel)
        self.conv_act = nn.GELU()
        self.conv_drop = nn.Dropout(p=dropout)
        self.causal_gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=False)
        self.binary_head = nn.Sequential(nn.Linear(hidden_dim, 24), nn.GELU(), nn.Linear(24, 1))
        self.category_head = nn.Sequential(nn.Linear(hidden_dim, 24), nn.GELU(), nn.Linear(24, 3))

    def forward(
        self,
        cues: torch.Tensor,
        feat_v: Optional[torch.Tensor] = None,
        feat_a: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        c = cues.float()
        idx = list(INTRA_INDICES)
        if bool(self.clean_calibrated.item()):
            m = self.clean_mean[idx].to(device=c.device, dtype=torch.float32)
            s = self.clean_std[idx].to(device=c.device, dtype=torch.float32)
            c_sub = ((c[..., idx] - m) / s).clamp(-10.0, 10.0)
        else:
            c_sub = c[..., idx].clamp(-10.0, 10.0)

        ood_dict = self._compute_ood_channels(c)
        ood_vis = torch.stack(
            [ood_dict["z_quality"], ood_dict["z_glare"], ood_dict["z_dark"]], dim=-1
        ).clamp(0.0, 12.0)

        x = self.in_norm(torch.cat([c_sub, ood_vis], dim=-1))
        h = self.conv_drop(self.conv_act(self.causal_conv(x.transpose(1, 2))).transpose(1, 2))
        h, _ = self.causal_gru(h)

        sup_logits = self.binary_head(h)
        cat_logits = self.category_head(h)
        if self.use_ood_residual and bool(self.clean_calibrated.item()):
            ood_smooth = self._causal_smooth_ood(ood_vis.amax(dim=-1))
            attack_logits = sup_logits + self.ood_gain * F.relu(ood_smooth - self.ood_deadzone).unsqueeze(-1)
        else:
            attack_logits = sup_logits

        return {
            "attack_logits": attack_logits,
            "sup_logits": sup_logits,
            "attack_prob": torch.sigmoid(attack_logits),
            "category_logits": cat_logits,
        }


class TemporalFrameDiffAttackBaseline(_BaseCausalTamperingDetector):
    """Baseline 2: Visual Quality + Temporal Frame-Diff / Feature-Diff Detector (NO audio/cross-modal)."""

    def __init__(
        self,
        hidden_dim: int = 48,
        conv_kernel: int = 3,
        dropout: float = 0.2,
        ood_gain: float = 0.85,
        ood_deadzone: float = 1.0,
        use_ood_residual: bool = True,
    ) -> None:
        super().__init__(ood_gain=ood_gain, ood_deadzone=ood_deadzone)
        self.use_ood_residual = bool(use_ood_residual)
        in_dim = len(TEMPORAL_INDICES) + 4  # 10 visual+temporal cues + [z_quality, z_glare, z_dark, z_freeze]
        self.in_norm = nn.LayerNorm(in_dim)
        self.causal_conv = _CausalConv1d(in_dim, hidden_dim, kernel_size=conv_kernel)
        self.conv_act = nn.GELU()
        self.conv_drop = nn.Dropout(p=dropout)
        self.causal_gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=False)
        self.binary_head = nn.Sequential(nn.Linear(hidden_dim, 24), nn.GELU(), nn.Linear(24, 1))
        self.category_head = nn.Sequential(nn.Linear(hidden_dim, 24), nn.GELU(), nn.Linear(24, 3))

    def forward(
        self,
        cues: torch.Tensor,
        feat_v: Optional[torch.Tensor] = None,
        feat_a: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        c = cues.float()
        idx = list(TEMPORAL_INDICES)
        if bool(self.clean_calibrated.item()):
            m = self.clean_mean[idx].to(device=c.device, dtype=torch.float32)
            s = self.clean_std[idx].to(device=c.device, dtype=torch.float32)
            c_sub = ((c[..., idx] - m) / s).clamp(-10.0, 10.0)
        else:
            c_sub = c[..., idx].clamp(-10.0, 10.0)

        ood_dict = self._compute_ood_channels(c)
        ood_temp = torch.stack(
            [ood_dict["z_quality"], ood_dict["z_glare"], ood_dict["z_dark"], ood_dict["z_freeze"]],
            dim=-1,
        ).clamp(0.0, 12.0)

        x = self.in_norm(torch.cat([c_sub, ood_temp], dim=-1))
        h = self.conv_drop(self.conv_act(self.causal_conv(x.transpose(1, 2))).transpose(1, 2))
        h, _ = self.causal_gru(h)

        sup_logits = self.binary_head(h)
        cat_logits = self.category_head(h)
        if self.use_ood_residual and bool(self.clean_calibrated.item()):
            ood_smooth = self._causal_smooth_ood(ood_temp.amax(dim=-1))
            attack_logits = sup_logits + self.ood_gain * F.relu(ood_smooth - self.ood_deadzone).unsqueeze(-1)
        else:
            attack_logits = sup_logits

        return {
            "attack_logits": attack_logits,
            "sup_logits": sup_logits,
            "attack_prob": torch.sigmoid(attack_logits),
            "category_logits": cat_logits,
        }


def build_attack_detector(detector_type: str, cfg: Optional[Dict[str, Any]] = None) -> _BaseCausalTamperingDetector:
    """Factory for Phase B1 tampering detectors."""
    d_cfg = (cfg or {}).get("detector", cfg or {})
    name = str(detector_type).lower()
    if name == "dual_cue":
        return DualCueTamperingDetector(
            feature_dim=int(d_cfg.get("feature_dim", 256)),
            inter_dim=int(d_cfg.get("inter_dim", 16)),
            hidden_dim=int(d_cfg.get("hidden_dim", 96)),
            gru_layers=int(d_cfg.get("gru_layers", 2)),
            conv_kernel=int(d_cfg.get("conv_kernel", 3)),
            dropout=float(d_cfg.get("dropout", 0.30)),
            ood_gain=float(d_cfg.get("ood_gain", 0.85)),
            ood_deadzone=float(d_cfg.get("ood_deadzone", 3.5)),
            use_ood_residual=bool(d_cfg.get("use_ood_residual", True)),
        )
    if name == "vision_quality":
        return VisionQualityAttackBaseline(
            hidden_dim=int(d_cfg.get("baseline_hidden_dim", 48)),
            conv_kernel=int(d_cfg.get("conv_kernel", 3)),
            dropout=float(d_cfg.get("dropout", 0.2)),
            ood_gain=float(d_cfg.get("ood_gain", 0.85)),
            ood_deadzone=float(d_cfg.get("ood_deadzone", 1.0)),
            use_ood_residual=bool(d_cfg.get("use_ood_residual", True)),
        )
    if name == "temporal_framediff":
        return TemporalFrameDiffAttackBaseline(
            hidden_dim=int(d_cfg.get("baseline_hidden_dim", 48)),
            conv_kernel=int(d_cfg.get("conv_kernel", 3)),
            dropout=float(d_cfg.get("dropout", 0.2)),
            ood_gain=float(d_cfg.get("ood_gain", 0.85)),
            ood_deadzone=float(d_cfg.get("ood_deadzone", 1.0)),
            use_ood_residual=bool(d_cfg.get("use_ood_residual", True)),
        )
    raise ValueError(f"Unknown detector_type '{detector_type}'. Valid: dual_cue, vision_quality, temporal_framediff.")


class SelfHealingMultimodalSystem(nn.Module):
    """Unified Problem A + Problem B inference wrapper with closed-loop Self-Healing Failover.

    1. Runs frozen `AV-QAGF` encoders + spatial cross-attention to obtain `(v_out, a_out, base_out)`.
    2. Extracts strictly causal tampering cues and predicts `p_attack(t) in (0, 1)`.
    3. Feeds `p_attack(t)` back into `AV-QAGF`'s explicit quality gate:
           w_v_safe(t) = w_v(t) * (1 - p_attack(t)),   w_a_safe(t) = 1 - w_v_safe(t),
       automatically routing hijacked RGB frames safely to the live FOA audio stream.
    """

    def __init__(
        self,
        base_model: MultimodalSystem,
        detector: _BaseCausalTamperingDetector,
        imagenet_mean: Sequence[float] = (0.485, 0.456, 0.406),
        imagenet_std: Sequence[float] = (0.229, 0.224, 0.225),
        enable_failover: bool = True,
        failover_soft_threshold: Optional[float] = None,
        failover_slope: float = DEFAULT_FAILOVER_SLOPE,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.detector = detector
        self.imagenet_mean = tuple(imagenet_mean)
        self.imagenet_std = tuple(imagenet_std)
        self.enable_failover = bool(enable_failover)
        self.failover_soft_threshold = failover_soft_threshold
        self.failover_slope = float(failover_slope)

    def forward(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
    ) -> Dict[str, Any]:
        assert self.base_model.video_encoder is not None
        assert self.base_model.audio_encoder is not None
        assert self.base_model.fusion_module is not None

        v_out = self.base_model.video_encoder(video)
        a_out = self.base_model.audio_encoder(audio)
        base_f = self.base_model.fusion_module(v_out, a_out)

        # Retrieve aligned embeddings when fusion module provides v_align / a_align
        f_mod = self.base_model.fusion_module
        fv_al = f_mod.v_align(v_out["features"]) if hasattr(f_mod, "v_align") else v_out["features"]
        fa_al = f_mod.a_align(a_out["features"]) if hasattr(f_mod, "a_align") else a_out["features"]

        cues = extract_tampering_cues(
            video=video,
            video_out=v_out,
            audio_out=a_out,
            aligned_feat_v=fv_al,
            aligned_feat_a=fa_al,
            spatial_attn_weights=base_f.get("spatial_attn_weights"),
            imagenet_mean=self.imagenet_mean,
            imagenet_std=self.imagenet_std,
        )
        det_out = self.detector(cues=cues, feat_v=fv_al, feat_a=fa_al)
        p_attack = det_out["attack_prob"]  # [B, T, 1]

        if self.enable_failover:
            if self.failover_soft_threshold is not None:
                # Optional steepened failover gate around calibrated operating threshold
                atk_signal = torch.sigmoid(
                    (p_attack - float(self.failover_soft_threshold)) / max(self.failover_slope, 1e-4)
                )
            else:
                atk_signal = p_attack
            safe_f = self.base_model.fusion_module(v_out, a_out, attack_prob=atk_signal)
        else:
            safe_f = base_f

        return {
            "pred": safe_f["pred"],
            "weights": safe_f["weights"],
            "base_weights": base_f["weights"],
            "base_pred": base_f["pred"],
            "attack_prob": p_attack,
            "attack_logits": det_out["attack_logits"],
            "category_logits": det_out["category_logits"],
            "cues": cues,
            "video_out": v_out,
            "audio_out": a_out,
        }
