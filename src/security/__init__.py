"""Phase B1 Security Module: 7-Attack RGB Benchmark, Dual-Cue Tampering Detector & Self-Healing Failover."""

from src.security.attack_detector import (
    NUM_EXPLICIT_CUES,
    DualCueTamperingDetector,
    SelfHealingMultimodalSystem,
    TemporalFrameDiffAttackBaseline,
    VisionQualityAttackBaseline,
    build_attack_detector,
    extract_tampering_cues,
)
from src.security.attacks import (
    ALL_ATTACK_TYPES,
    ATTACK_CATEGORY_MAP,
    ATTACK_NAME_TO_ID,
    CYBER_ATTACKS,
    PHYSICAL_ATTACKS,
    RGBAttackSimulator,
)

__all__ = [
    "ALL_ATTACK_TYPES",
    "PHYSICAL_ATTACKS",
    "CYBER_ATTACKS",
    "ATTACK_NAME_TO_ID",
    "ATTACK_CATEGORY_MAP",
    "RGBAttackSimulator",
    "NUM_EXPLICIT_CUES",
    "extract_tampering_cues",
    "DualCueTamperingDetector",
    "VisionQualityAttackBaseline",
    "TemporalFrameDiffAttackBaseline",
    "SelfHealingMultimodalSystem",
    "build_attack_detector",
]
