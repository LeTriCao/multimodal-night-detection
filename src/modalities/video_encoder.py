"""Video Modality Encoder: ResNet18 (ImageNet pretrained) + 360° Spatial CoordConv + BiGRU.

Conforms to PLAN.md Section 2 Interface Contract:
    Input:  video [B, T, 3, 224, 224] (T=20 at 10 FPS)
    Output: dict {
        "features": FloatTensor [B, T, 256],
        "pred":     FloatTensor [B, T, 3]   (ACCDOA via Tanh),
        "quality":  FloatTensor [B, T, 1]   (confidence in (0, 1) via Sigmoid),
    }

Design note for 360° equirectangular DOA localization:
    Standard ResNet18 global average pooling (`AdaptiveAvgPool2d(1, 1)`) destroys
    spatial (azimuth, elevation) location cues. Instead, we preserve the 7x7 `layer4`
    spatial feature grid, append 3 spherical equirectangular coordinate channels
    `(x, y, z) = (cos(el)cos(az), cos(el)sin(az), sin(el))`, compress channels via
    1x1 Conv2d (515 -> 32), and project the flattened 32x7x7 spatial descriptor into
    the 256-dim BiGRU input — preserving exact 360° direction awareness.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def _build_spherical_coord_grid(height: int = 7, width: int = 7) -> torch.Tensor:
    """Build `[1, 3, H, W]` unit 3D direction grid aligned with STARSS23 equirectangular UV."""
    u = (torch.arange(width, dtype=torch.float32) + 0.5) / float(width)
    v = (torch.arange(height, dtype=torch.float32) + 0.5) / float(height)
    vv, uu = torch.meshgrid(v, u, indexing="ij")  # [H, W]

    # Inverse of u = (180 - az) / 360, v = (90 - el) / 180
    az = (180.0 - 360.0 * uu) * (math.pi / 180.0)
    el = (90.0 - 180.0 * vv) * (math.pi / 180.0)

    x = torch.cos(el) * torch.cos(az)
    y = torch.cos(el) * torch.sin(az)
    z = torch.sin(el)
    return torch.stack([x, y, z], dim=0).unsqueeze(0)  # [1, 3, H, W]


def _compute_visual_quality_cues(video: torch.Tensor) -> torch.Tensor:
    """Compute lightweight differentiable per-frame brightness, contrast, and sharpness cues.

    Restricts cue extraction strictly to the first 3 RGB channels (`video[:, :, :3]`) so
    extra auxiliary channels (e.g., Person Prior / Motion maps in Phase A2) never skew
    photometric quality cues.

    Args:
        video: FloatTensor [B, T, C, H, W] with RGB in channels 0..2 (ImageNet-normalized).

    Returns:
        FloatTensor [B, T, 3] containing [mean_intensity, std_intensity, mean_spatial_gradient].
    """
    rgb = video[:, :, :3]
    mean_val = rgb.mean(dim=(2, 3, 4), keepdim=False)  # [B, T]
    std_val = rgb.std(dim=(2, 3, 4), keepdim=False)  # [B, T]
    dx = (rgb[..., :, 1:] - rgb[..., :, :-1]).abs().mean(dim=(2, 3, 4))
    dy = (rgb[..., 1:, :] - rgb[..., :-1, :]).abs().mean(dim=(2, 3, 4))
    grad_energy = 0.5 * (dx + dy)  # [B, T]
    return torch.stack([mean_val, std_val, grad_energy], dim=-1)


class VideoEncoder(nn.Module):
    """Spatial-preserving ResNet18 + 360° CoordConv + BiGRU + ACCDOA & Quality heads."""

    def __init__(
        self,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        feature_dim: int = 256,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.2,
        spatial_grid: int = 7,
        spatial_channels: int = 32,
        in_channels: int = 3,
        return_spatial_tokens: bool = False,
        detach_quality_features: bool = False,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.bidirectional = bool(bidirectional)
        self.spatial_grid = int(spatial_grid)
        self.spatial_channels = int(spatial_channels)
        self.in_channels = int(in_channels)
        self.return_spatial_tokens = bool(return_spatial_tokens)
        self.detach_quality_features = bool(detach_quality_features)
        self._backbone_frozen = False

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        backbone_dim = backbone.fc.in_features  # 512

        # Expand conv1 cleanly when using 5-ch inputs (RGB + Person Prior + Motion)
        # while preserving exact ImageNet initialization on RGB channels 0..2
        if self.in_channels != 3:
            old_conv = backbone.conv1
            new_conv = nn.Conv2d(
                self.in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=(old_conv.bias is not None),
            )
            with torch.no_grad():
                new_conv.weight.zero_()
                copy_ch = min(3, self.in_channels)
                new_conv.weight[:, :copy_ch].copy_(old_conv.weight[:, :copy_ch])
                if old_conv.bias is not None and new_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias)
            backbone.conv1 = new_conv

        # Extract convolutional trunk up to layer4 -> [B*T, 512, 7, 7]
        self.backbone = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.spatial_pool = nn.AdaptiveAvgPool2d((self.spatial_grid, self.spatial_grid))
        self.register_buffer(
            "coord_grid",
            _build_spherical_coord_grid(self.spatial_grid, self.spatial_grid),
        )

        self.spatial_reducer = nn.Sequential(
            nn.Conv2d(backbone_dim + 3, self.spatial_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.spatial_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout * 0.5),
        )

        # Optional 7x7 spatial token projector ([B, T, 49, feature_dim]) for Audio-Guided Cross-Attention
        self.spatial_token_proj = (
            nn.Sequential(
                nn.Conv2d(backbone_dim + 3, self.feature_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.feature_dim),
                nn.ReLU(inplace=True),
            )
            if self.return_spatial_tokens
            else None
        )

        flat_dim = self.spatial_channels * self.spatial_grid * self.spatial_grid  # 32*7*7 = 1568
        self.proj = nn.Sequential(
            nn.Linear(flat_dim, self.feature_dim),
            nn.LayerNorm(self.feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )

        self.gru = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=int(gru_hidden),
            num_layers=int(gru_layers),
            batch_first=True,
            bidirectional=self.bidirectional,
            dropout=dropout if int(gru_layers) > 1 else 0.0,
        )

        gru_out_dim = int(gru_hidden) * (2 if self.bidirectional else 1)
        self.out_proj = (
            nn.Identity()
            if gru_out_dim == self.feature_dim
            else nn.Linear(gru_out_dim, self.feature_dim)
        )

        self.pred_head = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, 3),
            nn.Tanh(),
        )

        # Combines temporal semantic features with low-level visual cues (brightness/contrast/blur)
        self.quality_head = nn.Sequential(
            nn.Linear(self.feature_dim + 3, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "VideoEncoder":
        v_cfg = cfg.get("video", cfg)
        return cls(
            pretrained=bool(v_cfg.get("pretrained", True)),
            freeze_backbone=bool(v_cfg.get("freeze_backbone", False)),
            feature_dim=int(v_cfg.get("feature_dim", 256)),
            gru_hidden=int(v_cfg.get("gru_hidden", 128)),
            gru_layers=int(v_cfg.get("gru_layers", 2)),
            bidirectional=bool(v_cfg.get("bidirectional", True)),
            dropout=float(v_cfg.get("dropout", 0.2)),
            in_channels=int(v_cfg.get("in_channels", 3)),
            return_spatial_tokens=bool(v_cfg.get("return_spatial_tokens", False)),
            detach_quality_features=bool(v_cfg.get("detach_quality_features", False)),
        )

    def enable_channels_last(self) -> None:
        """Convert 4D Conv2D submodules to `channels_last` for lossless CUDA TensorCore throughput.

        Only applies to standard 3-channel inputs: on Ada Lovelace / Ampere GPUs, cuDNN
        falls back to a slow reference kernel (~3.7x slower) for NHWC Conv2d with `in_channels=5`.
        """
        if self.in_channels != 3:
            return
        self.backbone.to(memory_format=torch.channels_last)
        self.spatial_reducer.to(memory_format=torch.channels_last)
        if self.spatial_token_proj is not None:
            self.spatial_token_proj.to(memory_format=torch.channels_last)

    def _forward_trunk(
        self, video: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        bsz, t_steps, channels, height, width = video.shape
        frames_flat = video.reshape(bsz * t_steps, channels, height, width)
        if frames_flat.is_cuda and next(self.backbone.parameters()).is_contiguous(memory_format=torch.channels_last):
            frames_flat = frames_flat.contiguous(memory_format=torch.channels_last)
        fmap = self.backbone(frames_flat)  # [B*T, 512, 7, 7]
        fmap = self.spatial_pool(fmap)

        coords = self.coord_grid.to(device=fmap.device, dtype=fmap.dtype).expand(
            fmap.shape[0], -1, -1, -1
        )
        fmap_coord = torch.cat([fmap, coords], dim=1)  # [B*T, 515, 7, 7]
        if fmap_coord.is_cuda and next(self.spatial_reducer.parameters()).is_contiguous(memory_format=torch.channels_last):
            fmap_coord = fmap_coord.contiguous(memory_format=torch.channels_last)
        reduced = self.spatial_reducer(fmap_coord).contiguous().flatten(1)  # [B*T, 1568]

        spatial_tokens: Optional[torch.Tensor] = None
        if self.spatial_token_proj is not None:
            tok = self.spatial_token_proj(fmap_coord).contiguous()  # [B*T, D, 7, 7]
            tok = tok.flatten(2).transpose(1, 2)  # [B*T, 49, D]
            spatial_tokens = tok.reshape(bsz, t_steps, tok.shape[1], self.feature_dim)

        spatial_feat = self.proj(reduced).reshape(bsz, t_steps, self.feature_dim)

        temporal_feat, _ = self.gru(spatial_feat)  # [B, T, 2*gru_hidden]
        features = self.out_proj(temporal_feat)  # [B, T, 256]
        pred = self.pred_head(features)  # [B, T, 3] in [-1, 1]
        return features, pred, spatial_tokens

    def forward(self, video: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run forward pass on video batch `[B, T, C, H, W]`."""
        if video.ndim != 5 or video.shape[2] != self.in_channels:
            raise ValueError(
                f"Expected video shape [B, T, {self.in_channels}, H, W], got {tuple(video.shape)}."
            )

        visual_cues = _compute_visual_quality_cues(video)  # [B, T, 3] (strictly RGB 0..2)
        if self._backbone_frozen:
            with torch.no_grad():
                features, pred, spatial_tokens = self._forward_trunk(video)
        else:
            features, pred, spatial_tokens = self._forward_trunk(video)

        q_feat = features.detach() if self.detach_quality_features else features
        quality_in = torch.cat([q_feat, visual_cues], dim=-1)  # [B, T, 259]
        quality = self.quality_head(quality_in)  # [B, T, 1] in (0, 1)

        out: Dict[str, torch.Tensor] = {
            "features": features,
            "pred": pred,
            "quality": quality,
        }
        if spatial_tokens is not None:
            out["spatial_tokens"] = spatial_tokens
        return out
