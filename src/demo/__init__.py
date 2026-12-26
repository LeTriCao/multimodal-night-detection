"""Interactive Web Demo & Showcase Video Engine for Multimodal Localization & Self-Healing Defense."""

from src.demo.engine import (
    CURATED_PRESETS,
    DEFAULT_UPLOAD_CACHE_DIR,
    MODEL_FAILOVER_THRESHOLD,
    UI_ALERT_SMOOTH_FRAMES,
    UI_ALERT_THRESHOLD,
    DemoEngine,
    causal_smooth_series,
    cleanup_old_uploads,
    extract_sliding_2s_foa_features,
    pixel_uv_to_az_el,
    probe_video_info,
    probe_wav_channels,
)

__all__ = [
    "CURATED_PRESETS",
    "DEFAULT_UPLOAD_CACHE_DIR",
    "MODEL_FAILOVER_THRESHOLD",
    "UI_ALERT_SMOOTH_FRAMES",
    "UI_ALERT_THRESHOLD",
    "DemoEngine",
    "causal_smooth_series",
    "cleanup_old_uploads",
    "extract_sliding_2s_foa_features",
    "pixel_uv_to_az_el",
    "probe_video_info",
    "probe_wav_channels",
]
