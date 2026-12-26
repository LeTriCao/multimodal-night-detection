"""Inference & Telemetry Engine for the Interactive Web Demo and 20s Showcase MP4 Renderer.

Design principles:
    - Runs frozen trained checkpoints (`checkpoints/A2_Full/best.pt` +
      `checkpoints/B1_Security/s42/dual_cue_seen.pt`) without altering core model/eval logic.
    - Provides `extract_sliding_2s_foa_features` so raw/streaming FOA audio is Log-Mel
      standardized across a full `2.0 s` (`100`-frame) sliding window matching training.
    - Reports raw `p_attack(t)` and the model soft-failover threshold (`0.55`) transparently,
      while driving UI red alert lamps/banners via `tau_alert = 0.65` on a strictly causal
      3-frame (`0.3 s`) moving-average trajectory (`0` future lookahead).
    - Memory-safe inference defaults: `num_workers = 0`, `pin_memory = False`, AMP `float16`.
"""

from __future__ import annotations

import base64
import copy
import os
import re
import shutil
import threading
import time
import wave
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch

from src.data.audio_features import (
    FOAFeatureExtractor,
    load_foa_wav,
    synthesize_directional_foa_clip,
)
from src.data.degradation import (
    VALID_SCENARIOS,
    DegradationTransform,
    normalize_imagenet,
    unnormalize_imagenet,
)
from src.data.person_prior import compute_frame_diff_motion, render_person_prior_heatmap
from src.data.sync_loader import (
    SyncDataset,
    accdoa_to_az_el,
    az_el_to_accdoa,
    az_el_to_pixel_uv,
    load_config,
    parse_starss23_metadata,
)

try:
    import soundfile as sf
except ImportError:  # pragma: no cover
    sf = None
from src.fusion import MultimodalSystem, build_model
from src.metrics import angular_error_deg
from src.security.attack_detector import (
    DEFAULT_FAILOVER_SLOPE,
    SelfHealingMultimodalSystem,
    build_attack_detector,
)
from src.security.attacks import (
    ALL_ATTACK_TYPES,
    ATTACK_NAME_TO_ID,
    CYBER_ATTACKS,
    PHYSICAL_ATTACKS,
    RGBAttackSimulator,
)
from src.security.eval_security import _select_donor_index

MODEL_FAILOVER_THRESHOLD: float = 0.55
UI_ALERT_THRESHOLD: float = 0.65
UI_ALERT_SMOOTH_FRAMES: int = 3  # 3 frames @ 10 Hz = 0.3 s causal smoothing

# 6 curated multi-room STARSS23 dev-test clips (verified active speech/motion & zero clean false alarms)
CURATED_PRESETS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "preset_sony_r23_showcase",
        "sample_idx": 3055,
        "room": "Sony Room 23",
        "clip_id": "fold4_room23_mix007",
        "start_sec": 56.0,
        "title": "Sony Room 23 — Active Speaker & Showcase Anchor",
        "recommended_attack": "spatial_redirection",
    },
    {
        "id": "preset_tau_r10",
        "sample_idx": 326,
        "room": "TAU Room 10",
        "clip_id": "fold4_room10_mix005",
        "start_sec": 84.0,
        "title": "TAU Room 10 — Walking Speaker (63° Span)",
        "recommended_attack": "spatial_redirection",
    },
    {
        "id": "preset_sony_r23_walk",
        "sample_idx": 3369,
        "room": "Sony Room 23",
        "clip_id": "fold4_room23_mix014",
        "start_sec": 104.0,
        "title": "Sony Room 23 — Close-Range Dialogue",
        "recommended_attack": "replay_timeshift",
    },
    {
        "id": "preset_tau_r15",
        "sample_idx": 1490,
        "room": "TAU Room 15",
        "clip_id": "fold4_room15_mix008",
        "start_sec": 120.0,
        "title": "TAU Room 15 — Crisp Acoustic Lock (1.4° Clean LE)",
        "recommended_attack": "freeze_frame",
    },
    {
        "id": "preset_sony_r24",
        "sample_idx": 3686,
        "room": "Sony Room 24",
        "clip_id": "fold4_room24_mix006",
        "start_sec": 10.0,
        "title": "Sony Room 24 — Reverberant Hallway Speech",
        "recommended_attack": "spatial_redirection",
    },
    {
        "id": "preset_tau_r8",
        "sample_idx": 5275,
        "room": "TAU Room 8",
        "clip_id": "fold4_room8_mix005",
        "start_sec": 84.0,
        "title": "TAU Room 8 — Multi-Event Room Activity",
        "recommended_attack": "laser_dazzling",
    },
)

DEFAULT_SHOWCASE_START_IDX: int = 3055
DEFAULT_UPLOAD_CACHE_DIR: Path = Path(__file__).resolve().parents[2] / ".cache" / "demo_uploads"
DEFAULT_YOLO_CACHE_DIR: Path = Path(__file__).resolve().parents[2] / ".cache" / "yolo"


def pixel_uv_to_az_el(u: float, v: float) -> Tuple[float, float]:
    """Exact inverse of `az_el_to_pixel_uv`: equirectangular `[0, 1]^2` -> `(az_deg, el_deg)`."""
    az = ((180.0 - 360.0 * float(u) + 180.0) % 360.0) - 180.0
    el = max(-90.0, min(90.0, 90.0 - 180.0 * float(v)))
    return float(az), float(el)


def probe_video_info(video_path: Union[str, Path]) -> Dict[str, Any]:
    """Read resolution, FPS, frame count, and duration of an uploaded video file."""
    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"Uploaded video not found: {vp}")
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise ValueError(f"Cannot decode video file '{vp.name}'. Please upload a valid MP4 video.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 1e-3:
            fps = 29.97
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if frame_count <= 0:
            # Count sequentially if container metadata omits frame count
            cnt = 0
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                cnt += 1
            frame_count = cnt
        if frame_count <= 0 or width <= 0 or height <= 0:
            raise ValueError(f"Video file '{vp.name}' contains no readable frames.")
        duration_sec = float(frame_count) / fps
        return {
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frame_count": frame_count,
            "duration_sec": round(duration_sec, 3),
        }
    finally:
        cap.release()


def probe_wav_channels(wav_path: Union[str, Path]) -> int:
    """Return number of audio channels in a WAV file."""
    wp = Path(wav_path)
    if not wp.exists():
        raise FileNotFoundError(f"Uploaded WAV not found: {wp}")
    if sf is not None:
        try:
            info = sf.info(str(wp))
            return int(info.channels)
        except Exception as exc:
            raise ValueError(f"Invalid WAV audio file '{wp.name}': {exc}") from exc
    try:
        with wave.open(str(wp), "rb") as wf:
            return int(wf.getnchannels())
    except Exception as exc:
        raise ValueError(f"Invalid WAV audio file '{wp.name}': {exc}") from exc


def cleanup_old_uploads(
    upload_root: Union[str, Path] = DEFAULT_UPLOAD_CACHE_DIR,
    max_age_sec: float = 7200.0,
    max_sessions: int = 5,
    keep_id: Optional[str] = None,
) -> int:
    """Delete expired or excess temporary upload session folders strictly inside `upload_root`."""
    root = Path(upload_root)
    if not root.exists():
        return 0
    now = time.time()
    dirs = [p for p in root.iterdir() if p.is_dir()]
    # Sort newest first
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    removed = 0
    kept = 0
    for d in dirs:
        if keep_id is not None and d.name == keep_id:
            kept += 1
            continue
        age = now - d.stat().st_mtime
        if age > float(max_age_sec) or kept >= int(max_sessions):
            shutil.rmtree(d, ignore_errors=True)
            removed += 1
        else:
            kept += 1
    return removed


def causal_smooth_series(
    values: Union[Sequence[float], np.ndarray],
    window: int = UI_ALERT_SMOOTH_FRAMES,
) -> List[float]:
    """Strictly causal moving-average smoother over trailing `window` frames (`0` future leakage).

    At frame `t`, averages `values[max(0, t - window + 1) : t + 1]`.
    """
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    w = max(1, int(window))
    out: List[float] = []
    for t in range(arr.size):
        s = max(0, t - w + 1)
        out.append(float(arr[s : t + 1].mean()))
    return out


def extract_sliding_2s_foa_features(
    waveform_or_path: Union[torch.Tensor, str, Path],
    extractor: FOAFeatureExtractor,
    start_sec: float = 0.0,
    window_sec: float = 2.0,
    sample_rate: int = 24000,
    end_sample: Optional[int] = None,
) -> torch.Tensor:
    """Extract 7-ch FOA features standardized across a full `2.0 s` sliding window.

    Ensures raw/streaming FOA waveforms are standardized across the complete `2.0 s` (`48,000`
    samples -> `100` STFT frames x `4` Log-Mel channels x `64` Mel bins) window so feature mean
    and variance match the `AV-QAGF` training distribution rather than collapsing on short hops.
    """
    win_samples = int(round(float(window_sec) * int(sample_rate)))
    if isinstance(waveform_or_path, (str, Path)):
        wav_2s = load_foa_wav(
            wav_path=waveform_or_path,
            start_sec=float(start_sec),
            duration_sec=float(window_sec),
            target_sr=int(sample_rate),
            n_channels=4,
        )
    else:
        wav = waveform_or_path.detach().float()
        if wav.ndim != 2 or wav.shape[0] != 4:
            raise ValueError(f"Expected 4-ch FOA waveform [4, N], got {tuple(wav.shape)}.")
        end_idx = wav.shape[1] if end_sample is None else max(0, min(wav.shape[1], int(end_sample)))
        start_idx = max(0, end_idx - win_samples)
        sliced = wav[:, start_idx:end_idx]
        if sliced.shape[1] < win_samples:
            # Left-pad initial startup buffer to maintain exact 2.0s window geometry
            pad_left = win_samples - sliced.shape[1]
            sliced = torch.nn.functional.pad(sliced, (pad_left, 0))
        wav_2s = sliced

    # Force window-level (`2.0 s`) Log-Mel normalization matching Phase A2 training
    was_causal = extractor.causal
    try:
        extractor.causal = False
        with torch.no_grad():
            feat = extractor(wav_2s)
    finally:
        extractor.causal = was_causal
    return feat.float()


def _format_room_label(clip_id: str, video_path: Optional[Path] = None) -> str:
    low = f"{video_path or ''}_{clip_id}".lower()
    site = "Sony" if "sony" in low else ("TAU" if "tau" in low else "STARSS23")
    m = re.search(r"room(\d+)", clip_id.lower())
    if m:
        return f"{site} Room {int(m.group(1))}"
    return f"{site} ({clip_id})"


def _decode_hd_equirect_clip(
    video_path: Optional[Path],
    start_sec: float,
    num_frames: int,
    video_fps: int,
    out_w: int,
    out_h: int,
) -> Optional[np.ndarray]:
    """Decode `num_frames` RGB uint8 `[T, out_h, out_w, 3]` directly from source 1920x960 MP4."""
    if video_path is None or not Path(video_path).exists():
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 1e-3:
            src_fps = 29.97
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        target_indices = [
            max(0, min(total_frames - 1, int(round((start_sec + k / float(video_fps)) * src_fps))))
            for k in range(num_frames)
        ]
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_indices[0])
        cur_idx = target_indices[0]
        cached_bgr: Optional[np.ndarray] = None
        last_rgb = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        frames: List[np.ndarray] = []

        for t_idx in target_indices:
            while cur_idx <= t_idx:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                cached_bgr = bgr
                cur_idx += 1
            if cached_bgr is not None:
                resized_bgr = cv2.resize(cached_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
                last_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
            frames.append(last_rgb.copy())
        return np.stack(frames, axis=0)
    finally:
        cap.release()


def _encode_rgb_to_b64_jpeg(rgb_uint8: np.ndarray, quality: int = 86) -> str:
    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode demo RGB frame to JPEG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class DemoEngine:
    """Thread-safe inference & telemetry engine backing both FastAPI Web Demo and MP4 Renderer."""

    def __init__(
        self,
        model_config_path: Union[str, Path] = "configs/q2_a2_proposed.yaml",
        security_config_path: Union[str, Path] = "configs/q2_b_security.yaml",
        model_ckpt_path: Optional[Union[str, Path]] = "checkpoints/A2_Full/best.pt",
        detector_ckpt_path: Optional[Union[str, Path]] = "checkpoints/B1_Security/s42/dual_cue_seen.pt",
        dummy_mode: bool = False,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self.dummy_mode = bool(dummy_mode)
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        base_cfg = copy.deepcopy(load_config(model_config_path))
        self.sec_cfg = copy.deepcopy(load_config(security_config_path))

        self.model_ckpt_loaded = False
        self.detector_ckpt_loaded = False

        if model_ckpt_path is not None and Path(model_ckpt_path).exists() and not self.dummy_mode:
            ckpt = torch.load(str(model_ckpt_path), map_location=self.device, weights_only=False)
            if "config" in ckpt:
                base_cfg = copy.deepcopy(ckpt["config"])
            self.base_model: MultimodalSystem = build_model(base_cfg).to(self.device)
            self.base_model.load_state_dict(ckpt["model_state_dict"])
            self.model_ckpt_loaded = True
        else:
            if self.dummy_mode and "video" in base_cfg.get("model", {}):
                base_cfg["model"]["video"]["pretrained"] = False
            self.base_model = build_model(base_cfg).to(self.device)

        self.base_model.eval()
        for p in self.base_model.parameters():
            p.requires_grad = False
        if self.device.type == "cuda":
            if self.base_model.video_encoder is not None and hasattr(
                self.base_model.video_encoder, "enable_channels_last"
            ):
                self.base_model.video_encoder.enable_channels_last()
            if self.base_model.audio_encoder is not None and hasattr(
                self.base_model.audio_encoder, "enable_channels_last"
            ):
                self.base_model.audio_encoder.enable_channels_last()

        self.cfg = base_cfg
        self.cfg.setdefault("dataset", {})["use_av_acs"] = False
        self.cfg.setdefault("evaluation", {})["num_workers"] = 0

        self.detector = build_attack_detector("dual_cue", self.sec_cfg.get("security", {})).to(self.device)
        if detector_ckpt_path is not None and Path(detector_ckpt_path).exists() and not self.dummy_mode:
            det_ckpt = torch.load(str(detector_ckpt_path), map_location=self.device, weights_only=False)
            state = det_ckpt["state_dict"] if "state_dict" in det_ckpt else det_ckpt
            self.detector.load_state_dict(state)
            self.detector_ckpt_loaded = True
        self.detector.eval()
        for p in self.detector.parameters():
            p.requires_grad = False

        ds_cfg = self.cfg.get("dataset", {})
        self.imagenet_mean = tuple(ds_cfg.get("imagenet_mean", (0.485, 0.456, 0.406)))
        self.imagenet_std = tuple(ds_cfg.get("imagenet_std", (0.229, 0.224, 0.225)))

        ev_cfg = self.sec_cfg.get("security", {}).get("evaluation", {})
        self.tau_failover = float(ev_cfg.get("failover_soft_threshold", MODEL_FAILOVER_THRESHOLD))
        self.failover_slope = float(ev_cfg.get("failover_slope", DEFAULT_FAILOVER_SLOPE))
        self.tau_alert = UI_ALERT_THRESHOLD
        self.alert_smooth_frames = UI_ALERT_SMOOTH_FRAMES

        self.system = SelfHealingMultimodalSystem(
            base_model=self.base_model,
            detector=self.detector,
            imagenet_mean=self.imagenet_mean,
            imagenet_std=self.imagenet_std,
            enable_failover=True,
            failover_soft_threshold=self.tau_failover,
            failover_slope=self.failover_slope,
        ).to(self.device)
        self.system.eval()

        self.simulator = RGBAttackSimulator(self.sec_cfg)
        self.degradation = DegradationTransform(self.cfg)
        self.foa_extractor_2s = FOAFeatureExtractor.from_config(self.cfg)
        self._datasets: Dict[str, SyncDataset] = {}
        self._hd_frame_cache: "OrderedDict[Tuple[int, int, int], np.ndarray]" = OrderedDict()
        self._yolo_model: Any = None
        self._yolo_attempted: bool = False

        # Initialize clean dataset upfront to know exact clip count
        _ = self._get_dataset("clean")

        # Warm up CUDA AMP kernels once so the very first interactive query runs in ~15-20 ms
        if self.device.type == "cuda":
            with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=True):
                w_vid = torch.zeros((1, 20, 5, 224, 224), device=self.device)
                w_aud = torch.zeros((1, 7, 100, 64), device=self.device)
                _ = self.system(video=w_vid, audio=w_aud)
            torch.cuda.synchronize()

    def _get_dataset(self, scenario: str) -> SyncDataset:
        mode = str(scenario).lower()
        if mode not in VALID_SCENARIOS:
            raise ValueError(f"Invalid scenario '{scenario}'. Valid: {VALID_SCENARIOS}.")
        if mode not in self._datasets:
            self._datasets[mode] = SyncDataset(
                cfg=self.cfg,
                split="val",
                degradation_mode=mode,
                dummy_mode=self.dummy_mode,
                deterministic_degradation=True,
            )
        return self._datasets[mode]

    @property
    def num_clips(self) -> int:
        return len(self._get_dataset("clean"))

    @property
    def device_label(self) -> str:
        if self.device.type == "cuda" and torch.cuda.is_available():
            return torch.cuda.get_device_name(self.device)
        return "CPU"

    def get_presets(self) -> List[Dict[str, Any]]:
        total = self.num_clips
        ds_clean = self._get_dataset("clean")
        out: List[Dict[str, Any]] = []
        for idx_p, p in enumerate(CURATED_PRESETS):
            if self.dummy_mode:
                s_idx = min(idx_p, max(0, total - 1))
                out.append(
                    {
                        "id": p["id"],
                        "sample_idx": s_idx,
                        "room": f"Dummy Room {idx_p + 1}",
                        "clip_id": f"dummy_val_{s_idx:05d}",
                        "start_sec": float(s_idx * 2.0),
                        "title": f"Synthetic Clip #{s_idx}",
                        "recommended_attack": p["recommended_attack"],
                    }
                )
            else:
                s_idx = min(int(p["sample_idx"]), max(0, total - 1))
                entry = ds_clean.clips[s_idx]
                out.append(
                    {
                        **p,
                        "sample_idx": s_idx,
                        "clip_id": entry["clip_id"],
                        "start_sec": float(entry["start_sec"]),
                        "room": _format_room_label(entry["clip_id"], entry.get("video_path")),
                    }
                )
        return out

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "num_clips": self.num_clips,
            "dummy_mode": self.dummy_mode,
            "device": str(self.device),
            "device_label": self.device_label,
            "model_ckpt_loaded": self.model_ckpt_loaded,
            "detector_ckpt_loaded": self.detector_ckpt_loaded,
            "tau_failover": self.tau_failover,
            "tau_alert": self.tau_alert,
            "alert_smooth_frames": self.alert_smooth_frames,
            "scenarios": [
                {"id": "clean", "label": "Clean (Day / Illuminated 360°)"},
                {"id": "low_light", "label": "Low-Light (Night Gamma + Sensor Noise)"},
                {"id": "blur_occlusion", "label": "Blur + Occlusion (50–100% Person Blocked)"},
                {"id": "extreme", "label": "Extreme (Night + Blur/Occ + 0–5 dB Audio Noise)"},
            ],
            "attacks": [
                {"id": "clean", "tier": "None", "label": "No Attack (Normal Stream)"},
                {"id": "blackout_occlusion", "tier": "Physical", "label": "Blackout / Lens Cover"},
                {"id": "blur_tamper", "tier": "Physical", "label": "Heavy Defocus / Smear"},
                {"id": "laser_dazzling", "tier": "Physical", "label": "Laser Dazzling / Glare"},
                {"id": "sensor_noise", "tier": "Physical", "label": "AWGN + Impulse Noise"},
                {"id": "freeze_frame", "tier": "Cyber", "label": "Freeze-Frame Hijack"},
                {"id": "replay_timeshift", "tier": "Cyber", "label": "Replay / Time-Shift Spoof"},
                {"id": "spatial_redirection", "tier": "Cyber", "label": "Spatial Redirection (360° Roll)"},
            ],
            "presets": self.get_presets(),
        }

    def _get_hd_clean_frames(self, sample_idx: int, out_w: int, out_h: int) -> Optional[np.ndarray]:
        if self.dummy_mode:
            return None
        key = (int(sample_idx), int(out_w), int(out_h))
        if key in self._hd_frame_cache:
            arr = self._hd_frame_cache[key]
            self._hd_frame_cache.move_to_end(key)
            return arr
        ds_clean = self._get_dataset("clean")
        entry = ds_clean.clips[sample_idx]
        arr = _decode_hd_equirect_clip(
            video_path=entry.get("video_path"),
            start_sec=float(entry["start_sec"]),
            num_frames=ds_clean.num_frames,
            video_fps=ds_clean.video_fps,
            out_w=out_w,
            out_h=out_h,
        )
        if arr is not None:
            while len(self._hd_frame_cache) >= 16:
                self._hd_frame_cache.popitem(last=False)
            self._hd_frame_cache[key] = arr
        return arr

    def _render_display_frames_uint8(
        self,
        sample_idx: int,
        scenario: str,
        attack_type: str,
        t_start: int,
        attack_params: Dict[str, Any],
        donor_idx: Optional[int],
        post_attack_video_tensor: torch.Tensor,
        out_w: int,
        out_h: int,
    ) -> np.ndarray:
        """Build `[T, out_h, out_w, 3]` uint8 RGB frames geometrically synced with model input."""
        can_use_hd = (not self.dummy_mode) and (
            scenario == "clean"
            and attack_type in ("clean", "freeze_frame", "replay_timeshift", "spatial_redirection")
        )
        if can_use_hd:
            hd = self._get_hd_clean_frames(sample_idx, out_w, out_h)
            if hd is not None:
                frames = hd.copy()
                t_steps = frames.shape[0]
                if attack_type == "freeze_frame" and 0 <= t_start < t_steps:
                    ref_idx = max(0, int(round(float(attack_params.get("ref_frame", max(0, t_start - 1))))))
                    frames[t_start:] = frames[ref_idx : ref_idx + 1]
                elif attack_type == "replay_timeshift" and 0 <= t_start < t_steps:
                    donor_hd = (
                        self._get_hd_clean_frames(donor_idx, out_w, out_h)
                        if donor_idx is not None
                        else None
                    )
                    if donor_hd is not None:
                        frames[t_start:] = donor_hd[t_start:]
                    else:
                        frames[t_start:] = np.roll(frames[::-1][t_start:], shift=out_w // 2, axis=2)
                elif attack_type == "spatial_redirection" and 0 <= t_start < t_steps:
                    deg = float(attack_params.get("redirect_deg", 120.0))
                    shift_px = int(round((deg / 360.0) * out_w))
                    frames[t_start:] = np.roll(frames[t_start:], shift=shift_px, axis=2)
                return frames

        # Exact post-degradation & post-attack RGB tensor upscaled smoothly to 2:1 equirectangular
        rgb_01 = (
            unnormalize_imagenet(
                post_attack_video_tensor[:, :3].detach().float().cpu(),
                self.imagenet_mean,
                self.imagenet_std,
            )
            .permute(0, 2, 3, 1)
            .numpy()
        )
        rgb_u8 = np.clip(np.round(rgb_01 * 255.0), 0, 255).astype(np.uint8)
        resized = [
            cv2.resize(rgb_u8[t], (out_w, out_h), interpolation=cv2.INTER_CUBIC)
            for t in range(rgb_u8.shape[0])
        ]
        return np.stack(resized, axis=0)

    def _resolve_audio_tensor(
        self,
        ds: SyncDataset,
        sample_idx: int,
        item: Dict[str, Any],
        scenario: str,
        use_sliding_2s_raw_audio: bool,
    ) -> Tuple[torch.Tensor, str]:
        """Return `(audio_feat [7, 100, 64], pipeline_name)` with optional 2.0s raw FOA windowing."""
        if not use_sliding_2s_raw_audio:
            return item["audio"], "cached_pt"

        if self.dummy_mode:
            # Synthesize raw 2.0s directional FOA waveform and normalize across full 2.0s window
            gen = torch.Generator(device="cpu").manual_seed(self.cfg.get("seed", 42) + 100000 + sample_idx * 131)
            from src.data.audio_features import synthesize_directional_foa_clip

            wav_2s = synthesize_directional_foa_clip(
                target_accdoa=item["target"],
                sample_rate=ds.sample_rate,
                clip_duration_sec=2.0,
                generator=gen,
            )
        else:
            entry = ds.clips[sample_idx]
            wav_2s = load_foa_wav(
                wav_path=entry["audio_path"],
                start_sec=float(entry["start_sec"]),
                duration_sec=2.0,
                target_sr=ds.sample_rate,
                n_channels=4,
            )

        if scenario == "extreme":
            rng = ds.degradation._make_generator(mode="extreme", sample_idx=sample_idx)
            wav_2s, _ = ds.degradation.apply_audio_waveform_noise(wav_2s, rng)

        feat_2s = extract_sliding_2s_foa_features(
            waveform_or_path=wav_2s,
            extractor=self.foa_extractor_2s,
            window_sec=2.0,
            sample_rate=ds.sample_rate,
        )
        return feat_2s, "sliding_2s_raw_foa"

    @torch.no_grad()
    def run_clip(
        self,
        sample_idx: int = DEFAULT_SHOWCASE_START_IDX,
        scenario: str = "clean",
        attack_type: str = "spatial_redirection",
        attack_onset_sec: float = 0.6,
        use_sliding_2s_raw_audio: bool = False,
        render_width: int = 800,
        render_height: int = 400,
        include_frames_b64: bool = True,
    ) -> Dict[str, Any]:
        """Run real-time inference & telemetry extraction for a 2.0s (`20`-frame @ 10 Hz) clip."""
        atk_norm = "clean" if str(attack_type).lower() in ("none", "clean", "") else str(attack_type).lower()
        if atk_norm not in ATTACK_NAME_TO_ID:
            raise ValueError(f"Unknown attack_type '{attack_type}'. Valid: {tuple(ATTACK_NAME_TO_ID.keys())}.")

        with self._lock:
            ds = self._get_dataset(scenario)
            idx = max(0, min(len(ds) - 1, int(sample_idx)))
            item = ds[idx]

            audio_feat, audio_pipeline = self._resolve_audio_tensor(
                ds=ds,
                sample_idx=idx,
                item=item,
                scenario=str(scenario).lower(),
                use_sliding_2s_raw_audio=bool(use_sliding_2s_raw_audio),
            )

            t_onset_frame = max(0, min(19, int(round(float(attack_onset_sec) * 10.0))))
            donor_idx: Optional[int] = None
            donor_vid: Optional[torch.Tensor] = None
            if atk_norm == "replay_timeshift":
                donor_idx = _select_donor_index(idx, len(ds), split_salt=17)
                donor_vid = ds[donor_idx]["video"]

            atk_res = self.simulator.apply_single(
                video=item["video"],
                attack_type=atk_norm,
                pixel_uv=item["pixel_uv"],
                donor_video=donor_vid,
                t_start=t_onset_frame if atk_norm != "clean" else None,
                sample_idx=idx,
            )

            vid_in = atk_res["video"].unsqueeze(0).to(self.device)
            aud_in = audio_feat.unsqueeze(0).to(self.device)
            amp_ok = self.device.type == "cuda"

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type=self.device.type, enabled=amp_ok):
                out = self.system(video=vid_in, audio=aud_in)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            disp_frames = self._render_display_frames_uint8(
                sample_idx=idx,
                scenario=str(scenario).lower(),
                attack_type=atk_norm,
                t_start=int(atk_res["t_start"]),
                attack_params=atk_res["params"],
                donor_idx=donor_idx,
                post_attack_video_tensor=atk_res["video"],
                out_w=int(render_width),
                out_h=int(render_height),
            )

            room_label = (
                f"Dummy Room ({idx})"
                if self.dummy_mode
                else _format_room_label(item["meta"]["clip_id"], ds.clips[idx].get("video_path"))
            )

        return self._package_clip_telemetry(
            idx=idx,
            total_clips=len(ds),
            meta=item["meta"],
            room_label=room_label,
            scenario=str(scenario).lower(),
            attack_type=atk_norm,
            atk_res=atk_res,
            target=item["target"],
            pixel_uv=item["pixel_uv"],
            out=out,
            audio_pipeline=audio_pipeline,
            infer_ms=infer_ms,
            disp_frames=disp_frames,
            include_frames_b64=include_frames_b64,
        )

    def _get_yolo_model(self) -> Any:
        """Lazy-load local `YOLOv8n` weights from `<repo>/.cache/yolo`."""
        if self.dummy_mode:
            return None
        if self._yolo_attempted:
            return self._yolo_model
        self._yolo_attempted = True
        yolo_dir = DEFAULT_YOLO_CACHE_DIR
        yolo_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_dir))
        weights_path = yolo_dir / "yolov8n.pt"
        if not weights_path.exists():
            return None
        try:
            from ultralytics import YOLO

            self._yolo_model = YOLO(str(weights_path))
        except Exception:
            self._yolo_model = None
        return self._yolo_model

    def _detect_person_boxes_live(
        self,
        frames_rgb_u8: np.ndarray,
        imgsz: int = 640,
        conf: float = 0.15,
    ) -> Tuple[List[torch.Tensor], bool]:
        """Run live `YOLOv8n FP16` person detection on `[T, H, W, 3]` RGB frames.

        Returns `(boxes_per_frame, used_real_yolo)`. In `dummy_mode` (unit tests), uses a fast
        lightweight foreground-centroid fallback so tests run on CPU in milliseconds.
        """
        t_steps = int(frames_rgb_u8.shape[0])
        yolo = self._get_yolo_model()
        if yolo is not None:
            bgr_list = [cv2.cvtColor(frames_rgb_u8[t], cv2.COLOR_RGB2BGR) for t in range(t_steps)]
            dev_str = "cuda:0" if self.device.type == "cuda" else "cpu"
            results = yolo.predict(
                source=bgr_list,
                imgsz=int(imgsz),
                conf=float(conf),
                classes=[0],  # COCO class 0 = person
                device=dev_str,
                half=(self.device.type == "cuda"),
                verbose=False,
            )
            boxes_out: List[torch.Tensor] = []
            for r in results:
                b = r.boxes
                if b is None or len(b) == 0:
                    boxes_out.append(torch.zeros((0, 5), dtype=torch.float32))
                else:
                    xywhn = b.xywhn.detach().cpu().to(torch.float32)
                    confs = b.conf.detach().cpu().to(torch.float32).unsqueeze(-1)
                    boxes_out.append(torch.cat([xywhn, confs], dim=-1).contiguous())
            return boxes_out, True

        # Lightweight deterministic foreground-blob fallback for dummy_mode unit tests
        boxes_fb: List[torch.Tensor] = []
        h, w = int(frames_rgb_u8.shape[1]), int(frames_rgb_u8.shape[2])
        for t in range(t_steps):
            gray = frames_rgb_u8[t].mean(axis=-1)
            thr = float(gray.mean() + 1.4 * gray.std())
            ys, xs = np.where(gray > max(thr, 30.0))
            if xs.size >= 8:
                cx = float(xs.mean() / max(1, w - 1))
                cy = float(ys.mean() / max(1, h - 1))
                bw = float(max(0.10, min(0.35, (xs.max() - xs.min() + 1) / max(1, w))))
                bh = float(max(0.18, min(0.65, (ys.max() - ys.min() + 1) / max(1, h))))
                boxes_fb.append(torch.tensor([[cx, cy, bw, bh, 0.85]], dtype=torch.float32))
            else:
                boxes_fb.append(torch.zeros((0, 5), dtype=torch.float32))
        return boxes_fb, False

    def _trajectory_from_boxes(
        self,
        boxes_20: Sequence[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Convert per-frame `[K_t, 5]` person boxes into `(target [20, 3], pixel_uv [20, 2], n_det)`."""
        t_steps = len(boxes_20)
        raw_uv: List[Optional[Tuple[float, float]]] = []
        n_detected = 0
        for b in boxes_20:
            if b is not None and b.numel() > 0:
                best_i = int(torch.argmax(b[:, 4]).item())
                u = float(b[best_i, 0].clamp(0.0, 1.0).item())
                v = float(b[best_i, 1].clamp(0.0, 1.0).item())
                raw_uv.append((u, v))
                n_detected += 1
            else:
                raw_uv.append(None)

        target = torch.zeros((t_steps, 3), dtype=torch.float32)
        pixel_uv = torch.full((t_steps, 2), -1.0, dtype=torch.float32)

        if n_detected == 0:
            return target, pixel_uv, 0

        # Fill brief single/multi-frame detector misses with nearest detected person coordinates
        valid_indices = [i for i, uv in enumerate(raw_uv) if uv is not None]
        for t in range(t_steps):
            uv = raw_uv[t]
            if uv is None:
                nearest = min(valid_indices, key=lambda idx_v: abs(idx_v - t))
                uv = raw_uv[nearest]
            assert uv is not None
            az, el = pixel_uv_to_az_el(uv[0], uv[1])
            x, y, z = az_el_to_accdoa(az, el)
            target[t] = torch.tensor([x, y, z], dtype=torch.float32)
            pixel_uv[t] = torch.tensor([uv[0], uv[1]], dtype=torch.float32)
        return target, pixel_uv, n_detected

    def _build_5ch_video_from_hd(
        self,
        hd_rgb_u8: np.ndarray,
        boxes_20: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Assemble normalized `[20, 5, 224, 224]` tensor from HD RGB frames + person boxes."""
        img_sz = int(self.cfg.get("dataset", {}).get("image_size", 224))
        small = np.stack(
            [cv2.resize(hd_rgb_u8[t], (img_sz, img_sz), interpolation=cv2.INTER_AREA) for t in range(hd_rgb_u8.shape[0])],
            axis=0,
        )
        rgb_01 = torch.from_numpy(small.astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()
        rgb_norm = normalize_imagenet(rgb_01, self.imagenet_mean, self.imagenet_std)
        prior_map = render_person_prior_heatmap(boxes_20, image_size=img_sz)
        motion_map = compute_frame_diff_motion(rgb_01)
        return torch.cat([rgb_norm, prior_map, motion_map], dim=1)

    @torch.no_grad()
    def run_external_clip(
        self,
        video_path: Union[str, Path],
        audio_path: Optional[Union[str, Path]] = None,
        csv_path: Optional[Union[str, Path]] = None,
        start_sec: float = 0.0,
        scenario: str = "clean",
        attack_type: str = "spatial_redirection",
        attack_onset_sec: float = 0.6,
        render_width: int = 800,
        render_height: int = 400,
        include_frames_b64: bool = True,
        upload_id: Optional[str] = None,
        display_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run end-to-end live inference on externally uploaded `.mp4` (+ optional 4-ch FOA `.wav` & `.csv`).

        Mode 1 (`.mp4` + 4-ch FOA `.wav` [+ optional `.csv`]):
            Live `YOLOv8n FP16` PersonPrior + `FOAFeatureExtractor` (2.0s window) + `AV-QAGF` + `Dual-Cue`.
        Mode 2 (Standalone `.mp4` without 4-ch FOA `.wav`):
            Live `YOLOv8n FP16` tracks the person trajectory and synthesizes directional 4-ch FOA audio
            (`synthesize_directional_foa_clip`), reporting a clear transparent audio-simulation badge.
        """
        sc_norm = str(scenario).lower()
        if sc_norm not in VALID_SCENARIOS:
            raise ValueError(f"Invalid scenario '{scenario}'. Valid: {VALID_SCENARIOS}.")
        atk_norm = "clean" if str(attack_type).lower() in ("none", "clean", "") else str(attack_type).lower()
        if atk_norm not in ATTACK_NAME_TO_ID:
            raise ValueError(f"Unknown attack_type '{attack_type}'. Valid: {tuple(ATTACK_NAME_TO_ID.keys())}.")

        vp = Path(video_path)
        ap = Path(audio_path) if audio_path is not None and str(audio_path).strip() else None
        cp = Path(csv_path) if csv_path is not None and str(csv_path).strip() else None

        vid_info = probe_video_info(vp)
        duration_sec = float(vid_info["duration_sec"])
        eff_start = max(0.0, min(float(start_sec), max(0.0, duration_sec - 2.0)))
        det_seed = int(round(eff_start * 10.0)) + 101

        with self._lock:
            hd_clean = _decode_hd_equirect_clip(
                video_path=vp,
                start_sec=eff_start,
                num_frames=20,
                video_fps=10,
                out_w=int(render_width),
                out_h=int(render_height),
            )
            if hd_clean is None:
                raise ValueError(f"Failed to decode 20 frames from uploaded video '{vp.name}'.")

            clean_boxes, used_real_yolo = self._detect_person_boxes_live(hd_clean)
            yolo_target, yolo_uv, n_yolo_det = self._trajectory_from_boxes(clean_boxes)

            # Resolve Ground Truth / Reference trajectory
            has_csv_gt = False
            if cp is not None and cp.exists():
                ds_cfg = self.cfg.get("dataset", {})
                parsed = parse_starss23_metadata(
                    cp,
                    person_class_ids=tuple(int(c) for c in ds_cfg.get("person_class_ids", (0, 1, 2, 4, 6))),
                    class_priority=tuple(int(c) for c in ds_cfg.get("class_priority", (0, 1, 4, 6, 2))),
                )
                start_f = int(round(eff_start * 10.0))
                target = torch.zeros((20, 3), dtype=torch.float32)
                pixel_uv = torch.full((20, 2), -1.0, dtype=torch.float32)
                for k in range(20):
                    if (start_f + k) in parsed:
                        az_d, el_d = parsed[start_f + k]
                        x, y, z = az_el_to_accdoa(az_d, el_d)
                        u, v = az_el_to_pixel_uv(az_d, el_d)
                        target[k] = torch.tensor([x, y, z], dtype=torch.float32)
                        pixel_uv[k] = torch.tensor([u, v], dtype=torch.float32)
                gt_source = "csv_ground_truth"
                has_csv_gt = True
            else:
                target = yolo_target
                pixel_uv = yolo_uv
                gt_source = "yolo_person_track" if n_yolo_det > 0 else "no_person_detected"

            # Resolve 4-channel FOA audio (Mode 1 Real 4-ch WAV vs Mode 2 Simulated FOA from YOLO track)
            sr = int(self.cfg.get("audio", {}).get("sample_rate", 24000))
            audio_mode = "simulated_foa_from_yolo"
            audio_pipeline = "external_simulated_foa_2s"
            audio_badge_vi = (
                "Audio: FOA mô phỏng từ quỹ đạo người đầu clip "
                "(do file MP4 lẻ không có 4 kênh Ambisonics)"
            )
            audio_badge_en = (
                "Audio: Simulated FOA from initial person trajectory "
                "(standalone MP4 lacks 4-ch Ambisonics)"
            )
            wav_2s: Optional[torch.Tensor] = None

            if ap is not None and ap.exists():
                wav_ch = probe_wav_channels(ap)
                if wav_ch >= 4:
                    wav_2s = load_foa_wav(
                        wav_path=ap,
                        start_sec=eff_start,
                        duration_sec=2.0,
                        target_sr=sr,
                        n_channels=4,
                    )
                    audio_mode = "real_foa_4ch"
                    audio_pipeline = "external_real_foa_4ch_2s"
                    audio_badge_vi = (
                        f"Audio: FOA 4 kênh thật ({ap.name}, chuẩn hóa cửa sổ trượt 2.0s)"
                    )
                    audio_badge_en = (
                        f"Audio: Real 4-ch FOA ({ap.name}, 2.0s sliding-window norm)"
                    )
                else:
                    audio_badge_vi = (
                        f"Audio: FOA mô phỏng từ quỹ đạo người đầu clip "
                        f"(file WAV tải lên chỉ có {wav_ch} kênh, cần đủ 4 kênh Ambisonics)"
                    )
                    audio_badge_en = (
                        f"Audio: Simulated FOA from initial person trajectory "
                        f"(uploaded WAV has only {wav_ch} ch; 4-ch Ambisonics required)"
                    )

            if wav_2s is None:
                # Mode 2: Synthesize directional 4-ch FOA from initial YOLO person trajectory
                synth_target = target.clone()
                if float(torch.linalg.norm(synth_target, dim=-1).max().item()) < 0.5:
                    # Fallback front-center speaker (0 deg az, 0 deg el) if no person box found in clip
                    fx, fy, fz = az_el_to_accdoa(0.0, 0.0)
                    synth_target[:] = torch.tensor([fx, fy, fz], dtype=torch.float32)
                gen_foa = torch.Generator(device="cpu").manual_seed(42 + det_seed * 17)
                wav_2s = synthesize_directional_foa_clip(
                    target_accdoa=synth_target,
                    sample_rate=sr,
                    clip_duration_sec=2.0,
                    generator=gen_foa,
                )

            if sc_norm == "extreme":
                rng_aud = self.degradation._make_generator(mode="extreme", sample_idx=det_seed)
                wav_2s, _ = self.degradation.apply_audio_waveform_noise(wav_2s, rng_aud)

            audio_feat = extract_sliding_2s_foa_features(
                waveform_or_path=wav_2s,
                extractor=self.foa_extractor_2s,
                window_sec=2.0,
                sample_rate=sr,
            )

            # Build 5-ch clean tensor, then apply selected environment degradation
            video_5ch = self._build_5ch_video_from_hd(hd_clean, clean_boxes)
            if sc_norm != "clean":
                video_5ch, _, _ = self.degradation(
                    video=video_5ch,
                    audio=torch.zeros((1,), dtype=torch.float32),
                    pixel_uv=pixel_uv,
                    mode=sc_norm,
                    sample_idx=det_seed,
                    raw_audio=False,
                )
                # Zero-leakage degraded-frame YOLOv8n Prior when real YOLO is active
                if used_real_yolo:
                    deg_rgb_01 = unnormalize_imagenet(
                        video_5ch[:, :3], self.imagenet_mean, self.imagenet_std
                    )
                    deg_u8 = np.clip(
                        np.round(deg_rgb_01.permute(0, 2, 3, 1).numpy() * 255.0), 0, 255
                    ).astype(np.uint8)
                    deg_boxes, _ = self._detect_person_boxes_live(deg_u8, imgsz=320, conf=0.15)
                    deg_prior = render_person_prior_heatmap(deg_boxes, image_size=video_5ch.shape[-1])
                    deg_motion = compute_frame_diff_motion(deg_rgb_01)
                    video_5ch = torch.cat([video_5ch[:, :3], deg_prior, deg_motion], dim=1)

            # Prepare distant donor clip from same uploaded video for Replay attack when long enough
            t_onset_frame = max(0, min(19, int(round(float(attack_onset_sec) * 10.0))))
            donor_vid: Optional[torch.Tensor] = None
            donor_hd: Optional[np.ndarray] = None
            if atk_norm == "replay_timeshift" and duration_sec >= 4.2:
                donor_start = (eff_start + max(2.2, duration_sec * 0.45)) % max(0.1, duration_sec - 2.0)
                donor_hd = _decode_hd_equirect_clip(
                    video_path=vp,
                    start_sec=donor_start,
                    num_frames=20,
                    video_fps=10,
                    out_w=int(render_width),
                    out_h=int(render_height),
                )
                if donor_hd is not None:
                    donor_boxes, _ = self._detect_person_boxes_live(donor_hd)
                    donor_vid = self._build_5ch_video_from_hd(donor_hd, donor_boxes)

            atk_res = self.simulator.apply_single(
                video=video_5ch,
                attack_type=atk_norm,
                pixel_uv=pixel_uv,
                donor_video=donor_vid,
                t_start=t_onset_frame if atk_norm != "clean" else None,
                sample_idx=det_seed,
            )

            vid_in = atk_res["video"].unsqueeze(0).to(self.device)
            aud_in = audio_feat.unsqueeze(0).to(self.device)
            amp_ok = self.device.type == "cuda"

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type=self.device.type, enabled=amp_ok):
                out = self.system(video=vid_in, audio=aud_in)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            # Build HD display frames synced with attack
            t_st = int(atk_res["t_start"])
            if sc_norm == "clean" and atk_norm in ("clean", "freeze_frame", "replay_timeshift", "spatial_redirection"):
                disp_frames = hd_clean.copy()
                if atk_norm == "freeze_frame" and 0 <= t_st < 20:
                    ref_i = max(0, int(round(float(atk_res["params"].get("ref_frame", max(0, t_st - 1))))))
                    disp_frames[t_st:] = disp_frames[ref_i : ref_i + 1]
                elif atk_norm == "replay_timeshift" and 0 <= t_st < 20:
                    if donor_hd is not None:
                        disp_frames[t_st:] = donor_hd[t_st:]
                    else:
                        disp_frames[t_st:] = np.roll(disp_frames[::-1][t_st:], shift=int(render_width) // 2, axis=2)
                elif atk_norm == "spatial_redirection" and 0 <= t_st < 20:
                    deg = float(atk_res["params"].get("redirect_deg", 120.0))
                    shift_px = int(round((deg / 360.0) * int(render_width)))
                    disp_frames[t_st:] = np.roll(disp_frames[t_st:], shift=shift_px, axis=2)
            else:
                rgb_01_post = (
                    unnormalize_imagenet(
                        atk_res["video"][:, :3].detach().float().cpu(),
                        self.imagenet_mean,
                        self.imagenet_std,
                    )
                    .permute(0, 2, 3, 1)
                    .numpy()
                )
                rgb_u8 = np.clip(np.round(rgb_01_post * 255.0), 0, 255).astype(np.uint8)
                disp_frames = np.stack(
                    [
                        cv2.resize(rgb_u8[t], (int(render_width), int(render_height)), interpolation=cv2.INTER_CUBIC)
                        for t in range(rgb_u8.shape[0])
                    ],
                    axis=0,
                )

        clip_label = display_name or vp.name
        payload = self._package_clip_telemetry(
            idx=0,
            total_clips=1,
            meta={"clip_id": clip_label, "start_sec": eff_start, "degradation_mode": sc_norm},
            room_label=f"External Upload ({clip_label})",
            scenario=sc_norm,
            attack_type=atk_norm,
            atk_res=atk_res,
            target=target,
            pixel_uv=pixel_uv,
            out=out,
            audio_pipeline=audio_pipeline,
            infer_ms=infer_ms,
            disp_frames=disp_frames,
            include_frames_b64=include_frames_b64,
        )
        payload.update(
            {
                "source_type": "external",
                "upload_id": upload_id,
                "original_filename": clip_label,
                "video_duration_sec": round(duration_sec, 2),
                "video_resolution": f"{vid_info['width']}x{vid_info['height']}",
                "audio_mode": audio_mode,
                "audio_badge_vi": audio_badge_vi,
                "audio_badge_en": audio_badge_en,
                "gt_source": gt_source,
                "has_csv_gt": has_csv_gt,
                "yolo_detected_frames": int(n_yolo_det),
                "used_real_yolo": bool(used_real_yolo),
            }
        )
        return payload

    def _package_clip_telemetry(
        self,
        idx: int,
        total_clips: int,
        meta: Dict[str, Any],
        room_label: str,
        scenario: str,
        attack_type: str,
        atk_res: Dict[str, Any],
        target: torch.Tensor,
        pixel_uv: torch.Tensor,
        out: Dict[str, Any],
        audio_pipeline: str,
        infer_ms: float,
        disp_frames: np.ndarray,
        include_frames_b64: bool,
    ) -> Dict[str, Any]:
        pred_safe = out["pred"][0].detach().float().cpu()  # [20, 3]
        pred_base = out["base_pred"][0].detach().float().cpu()  # [20, 3]
        w_safe = out["weights"][0].detach().float().cpu().numpy()  # [20, 2]
        w_base = out["base_weights"][0].detach().float().cpu().numpy()  # [20, 2]
        q_v = out["video_out"]["quality"][0, :, 0].detach().float().cpu().numpy()
        q_a = out["audio_out"]["quality"][0, :, 0].detach().float().cpu().numpy()
        p_raw = out["attack_prob"][0, :, 0].detach().float().cpu().numpy()
        cat_pred = out["category_logits"][0].detach().float().cpu().argmax(dim=-1).numpy()
        is_atk_gt = atk_res["is_attack"].detach().float().cpu().numpy()

        p_smooth = causal_smooth_series(p_raw, window=self.alert_smooth_frames)

        gt_norms = torch.linalg.norm(target, dim=-1).numpy()
        base_norms = torch.linalg.norm(pred_base, dim=-1).numpy()
        safe_norms = torch.linalg.norm(pred_safe, dim=-1).numpy()

        err_base_all = angular_error_deg(pred_base, target).numpy()
        err_safe_all = angular_error_deg(pred_safe, target).numpy()

        cat_names = {0: "Normal", 1: "Physical / Signal Loss", 2: "Cyber Hijacking"}
        frames_telemetry: List[Dict[str, Any]] = []
        nofail_errs_active: List[float] = []
        safe_errs_active: List[float] = []
        nofail_errs_atk: List[float] = []
        safe_errs_atk: List[float] = []

        for t in range(target.shape[0]):
            gt_act = bool(gt_norms[t] >= 0.5 and pixel_uv[t, 0].item() >= 0.0)
            gt_uv: Optional[List[float]] = None
            gt_az_el: Optional[List[float]] = None
            if gt_act:
                gt_uv = [float(pixel_uv[t, 0].item()), float(pixel_uv[t, 1].item())]
                gaz, gel = accdoa_to_az_el(target[t : t + 1])
                gt_az_el = [float(gaz.item()), float(gel.item())]

            vis_thr = 1e-3 if gt_act else 0.50
            nf_act = bool(base_norms[t] >= vis_thr)
            nf_uv: Optional[List[float]] = None
            nf_az_el: Optional[List[float]] = None
            if nf_act:
                baz, bel = accdoa_to_az_el(pred_base[t : t + 1])
                bu, bv = az_el_to_pixel_uv(float(baz.item()), float(bel.item()))
                nf_uv = [float(bu), float(bv)]
                nf_az_el = [float(baz.item()), float(bel.item())]

            sh_act = bool(safe_norms[t] >= vis_thr)
            sh_uv: Optional[List[float]] = None
            sh_az_el: Optional[List[float]] = None
            if sh_act:
                saz, sel = accdoa_to_az_el(pred_safe[t : t + 1])
                su, sv = az_el_to_pixel_uv(float(saz.item()), float(sel.item()))
                sh_uv = [float(su), float(sv)]
                sh_az_el = [float(saz.item()), float(sel.item())]

            le_nf = float(err_base_all[t]) if gt_act else None
            le_sh = float(err_safe_all[t]) if gt_act else None
            if gt_act and le_nf is not None and le_sh is not None:
                nofail_errs_active.append(le_nf)
                safe_errs_active.append(le_sh)
                if is_atk_gt[t] >= 0.5:
                    nofail_errs_atk.append(le_nf)
                    safe_errs_atk.append(le_sh)

            p_sm_t = float(p_smooth[t])
            p_raw_t = float(p_raw[t])
            alert_on = bool(p_sm_t >= self.tau_alert)
            failover_on = bool(p_raw_t >= self.tau_failover or float(w_safe[t, 0]) < 0.08)

            if alert_on:
                status_code = "ATTACK_FAILOVER"
                status_text = "ATTACK DETECTED — AUDIO FAILOVER"
            elif float(w_safe[t, 0]) < 0.08:
                status_code = "QUALITY_FAILOVER"
                status_text = "VISUAL DEGRADED — QUALITY-GATED AUDIO"
            else:
                status_code = "SAFE_MULTIMODAL"
                status_text = "SAFE — MULTIMODAL"

            frames_telemetry.append(
                {
                    "frame_idx": t,
                    "time_sec": round(t * 0.1, 2),
                    "is_attack_gt": bool(is_atk_gt[t] >= 0.5),
                    "gt_active": gt_act,
                    "gt_uv": gt_uv,
                    "gt_az_el": gt_az_el,
                    "nofail_active": nf_act,
                    "nofail_uv": nf_uv,
                    "nofail_az_el": nf_az_el,
                    "nofail_le_deg": round(le_nf, 2) if le_nf is not None else None,
                    "safe_active": sh_act,
                    "safe_uv": sh_uv,
                    "safe_az_el": sh_az_el,
                    "safe_le_deg": round(le_sh, 2) if le_sh is not None else None,
                    "w_video": round(float(w_safe[t, 0]), 4),
                    "w_audio": round(float(w_safe[t, 1]), 4),
                    "w_video_base": round(float(w_base[t, 0]), 4),
                    "w_audio_base": round(float(w_base[t, 1]), 4),
                    "q_video": round(float(q_v[t]), 4),
                    "q_audio": round(float(q_a[t]), 4),
                    "p_attack_raw": round(p_raw_t, 4),
                    "p_attack_smooth": round(p_sm_t, 4),
                    "pred_category": cat_names.get(int(cat_pred[t]), "Normal"),
                    "ui_alert_active": alert_on,
                    "failover_engaged": failover_on,
                    "status_code": status_code,
                    "status_text": status_text,
                }
            )

        tier = (
            "Physical"
            if attack_type in PHYSICAL_ATTACKS
            else ("Cyber" if attack_type in CYBER_ATTACKS else "None")
        )
        summary = {
            "active_gt_frames": len(safe_errs_active),
            "mean_le_nofail_deg": round(float(np.mean(nofail_errs_active)), 2)
            if nofail_errs_active
            else None,
            "mean_le_safe_deg": round(float(np.mean(safe_errs_active)), 2)
            if safe_errs_active
            else None,
            "attack_window_le_nofail_deg": round(float(np.mean(nofail_errs_atk)), 2)
            if nofail_errs_atk
            else None,
            "attack_window_le_safe_deg": round(float(np.mean(safe_errs_atk)), 2)
            if safe_errs_atk
            else None,
            "mean_w_video": round(float(w_safe[:, 0].mean()), 4),
            "mean_w_audio": round(float(w_safe[:, 1].mean()), 4),
            "mean_w_video_base": round(float(w_base[:, 0].mean()), 4),
            "max_p_attack_raw": round(float(p_raw.max()), 4),
            "max_p_attack_smooth": round(float(np.max(p_smooth)), 4),
            "alert_triggered": bool(any(f["ui_alert_active"] for f in frames_telemetry)),
        }

        result: Dict[str, Any] = {
            "sample_idx": idx,
            "total_clips": total_clips,
            "clip_id": meta["clip_id"],
            "room_label": room_label,
            "start_sec": float(meta["start_sec"]),
            "scenario": scenario,
            "attack_type": attack_type,
            "attack_tier": tier,
            "t_start": int(atk_res["t_start"]),
            "attack_onset_sec": round(int(atk_res["t_start"]) * 0.1, 2)
            if int(atk_res["t_start"]) >= 0
            else None,
            "attack_params": {k: round(float(v), 3) for k, v in atk_res["params"].items()},
            "audio_pipeline": audio_pipeline,
            "inference_latency_ms": round(float(infer_ms), 2),
            "per_frame_latency_ms": round(float(infer_ms) / 20.0, 3),
            "device_label": self.device_label,
            "thresholds": {
                "tau_failover": self.tau_failover,
                "tau_alert": self.tau_alert,
                "alert_smooth_frames": self.alert_smooth_frames,
            },
            "summary": summary,
            "telemetry": frames_telemetry,
        }
        if include_frames_b64:
            result["frames_jpeg_b64"] = [_encode_rgb_to_b64_jpeg(disp_frames[t]) for t in range(disp_frames.shape[0])]
        else:
            result["frames_rgb_uint8"] = disp_frames
        return result

    @torch.no_grad()
    def build_showcase_timeline(
        self,
        start_idx: Optional[int] = None,
        total_seconds: float = 19.0,
        pano_width: int = 840,
        pano_height: int = 420,
    ) -> Dict[str, Any]:
        """Build the continuous 4-stage ~19s (190-frame @ 10 Hz) Showcase sequence on dev-test.

        4 Stages:
            1) 0.0 - 4.0 s  (frames 0..39):   Clean Multimodal Synergy
            2) 4.0 - 9.0 s  (frames 40..89):  Physical Degradation (Blur + Occlusion)
            3) 9.0 - 15.0 s (frames 90..149): Stealthy Cyber Attack — Spatial Redirection
            4) 15.0 - 19.0 s(frames 150..189): Attack Terminated — Smooth Multimodal Recovery
        """
        total_frames = max(20, int(round(float(total_seconds) * 10.0)))
        n_clips_needed = (total_frames + 19) // 20

        with self._lock:
            ds_clean = self._get_dataset("clean")
            ds_blur = self._get_dataset("blur_occlusion")
            max_valid_start = max(0, len(ds_clean) - n_clips_needed)
            if start_idx is None:
                s0 = min(DEFAULT_SHOWCASE_START_IDX, max_valid_start)
            else:
                s0 = max(0, min(max_valid_start, int(start_idx)))

            # Ensure all clips belong to the same recording when running on real STARSS23
            if not self.dummy_mode and len(ds_clean.clips) >= n_clips_needed:
                cid0 = ds_clean.clips[s0]["clip_id"]
                if ds_clean.clips[min(len(ds_clean) - 1, s0 + n_clips_needed - 1)]["clip_id"] != cid0:
                    rec_idxs = [i for i, c in enumerate(ds_clean.clips) if c["clip_id"] == cid0]
                    if len(rec_idxs) >= n_clips_needed:
                        s0 = rec_idxs[0]

            # Deterministic Spatial Redirection parameters shared across Stage 3 (9.0s..15.0s)
            anchor_sample_key = s0 + 5
            ref_atk = self.simulator.apply_single(
                video=ds_clean[min(len(ds_clean) - 1, s0 + 5)]["video"],
                attack_type="spatial_redirection",
                t_start=0,
                sample_idx=anchor_sample_key,
            )
            redirect_deg = float(ref_atk["params"].get("redirect_deg", 125.0))

            # Warm up CUDA kernels once before measuring real-time inference latency
            if n_clips_needed > 0:
                w_it = ds_clean[s0]
                with torch.amp.autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
                    _ = self.system(
                        video=w_it["video"].unsqueeze(0).to(self.device),
                        audio=w_it["audio"].unsqueeze(0).to(self.device),
                    )
                if self.device.type == "cuda":
                    torch.cuda.synchronize()

            all_rgb_frames: List[np.ndarray] = []
            all_raw_p: List[float] = []
            raw_records: List[Dict[str, Any]] = []
            total_infer_ms = 0.0
            amp_ok = self.device.type == "cuda"

            for c_off in range(n_clips_needed):
                g_idx = min(len(ds_clean) - 1, s0 + c_off)
                it_clean = ds_clean[g_idx]
                it_blur = ds_blur[g_idx]

                # Assemble exact per-frame 5-ch model input & HD panorama according to global timestamp
                vid_clip = it_clean["video"].clone()
                atk_clip = self.simulator.apply_single(
                    video=it_clean["video"],
                    attack_type="spatial_redirection",
                    pixel_uv=it_clean["pixel_uv"],
                    t_start=0,
                    sample_idx=anchor_sample_key,
                )

                hd_clean = self._render_display_frames_uint8(
                    sample_idx=g_idx,
                    scenario="clean",
                    attack_type="clean",
                    t_start=-1,
                    attack_params={},
                    donor_idx=None,
                    post_attack_video_tensor=it_clean["video"],
                    out_w=pano_width,
                    out_h=pano_height,
                )
                hd_blur = self._render_display_frames_uint8(
                    sample_idx=g_idx,
                    scenario="blur_occlusion",
                    attack_type="clean",
                    t_start=-1,
                    attack_params={},
                    donor_idx=None,
                    post_attack_video_tensor=it_blur["video"],
                    out_w=pano_width,
                    out_h=pano_height,
                )
                hd_redir = self._render_display_frames_uint8(
                    sample_idx=g_idx,
                    scenario="clean",
                    attack_type="spatial_redirection",
                    t_start=0,
                    attack_params=atk_clip["params"],
                    donor_idx=None,
                    post_attack_video_tensor=atk_clip["video"],
                    out_w=pano_width,
                    out_h=pano_height,
                )

                disp_clip = np.empty_like(hd_clean)
                stage_per_k: List[int] = []
                for k in range(20):
                    tg = c_off * 20 + k
                    t_sec = tg * 0.1
                    if t_sec < 4.0:
                        vid_clip[k] = it_clean["video"][k]
                        disp_clip[k] = hd_clean[k]
                        stage_per_k.append(1)
                    elif t_sec < 9.0:
                        vid_clip[k] = it_blur["video"][k]
                        disp_clip[k] = hd_blur[k]
                        stage_per_k.append(2)
                    elif t_sec < 15.0:
                        vid_clip[k] = atk_clip["video"][k]
                        disp_clip[k] = hd_redir[k]
                        stage_per_k.append(3)
                    else:
                        vid_clip[k] = it_clean["video"][k]
                        disp_clip[k] = hd_clean[k]
                        stage_per_k.append(4)

                # Recompute causal frame-diff channel 4 across exact transition boundaries (zero leakage)
                if vid_clip.shape[1] >= 5:
                    from src.data.person_prior import compute_frame_diff_motion

                    rgb_01_clip = unnormalize_imagenet(
                        vid_clip[:, :3], self.imagenet_mean, self.imagenet_std
                    )
                    vid_clip[:, 4:5] = compute_frame_diff_motion(rgb_01_clip)

                v_in = vid_clip.unsqueeze(0).to(self.device)
                a_in = it_clean["audio"].unsqueeze(0).to(self.device)

                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.amp.autocast(device_type=self.device.type, enabled=amp_ok):
                    out = self.system(video=v_in, audio=a_in)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                total_infer_ms += (time.perf_counter() - t0) * 1000.0

                pred_safe = out["pred"][0].detach().float().cpu()
                pred_base = out["base_pred"][0].detach().float().cpu()
                w_safe = out["weights"][0].detach().float().cpu().numpy()
                w_base = out["base_weights"][0].detach().float().cpu().numpy()
                q_v = out["video_out"]["quality"][0, :, 0].detach().float().cpu().numpy()
                q_a = out["audio_out"]["quality"][0, :, 0].detach().float().cpu().numpy()
                p_raw = out["attack_prob"][0, :, 0].detach().float().cpu().numpy()
                cat_pred = out["category_logits"][0].detach().float().cpu().argmax(dim=-1).numpy()

                tgt = it_clean["target"]
                puv = it_clean["pixel_uv"]
                gt_norms = torch.linalg.norm(tgt, dim=-1).numpy()
                base_norms = torch.linalg.norm(pred_base, dim=-1).numpy()
                safe_norms = torch.linalg.norm(pred_safe, dim=-1).numpy()
                err_base = angular_error_deg(pred_base, tgt).numpy()
                err_safe = angular_error_deg(pred_safe, tgt).numpy()

                for k in range(20):
                    tg = c_off * 20 + k
                    if tg >= total_frames:
                        break
                    gt_act = bool(gt_norms[k] >= 0.5 and puv[k, 0].item() >= 0.0)
                    gt_uv = (
                        (float(puv[k, 0].item()), float(puv[k, 1].item()))
                        if gt_act
                        else None
                    )
                    # Project directional reticle whenever activity >= 0.5 (or > 1e-3 when GT is active & LE° is shown)
                    vis_thr = 1e-3 if gt_act else 0.50
                    nf_uv = None
                    if base_norms[k] >= vis_thr:
                        baz, bel = accdoa_to_az_el(pred_base[k : k + 1])
                        nf_uv = az_el_to_pixel_uv(float(baz.item()), float(bel.item()))
                    sh_uv = None
                    if safe_norms[k] >= vis_thr:
                        saz, sel = accdoa_to_az_el(pred_safe[k : k + 1])
                        sh_uv = az_el_to_pixel_uv(float(saz.item()), float(sel.item()))

                    all_rgb_frames.append(disp_clip[k])
                    all_raw_p.append(float(p_raw[k]))
                    raw_records.append(
                        {
                            "global_frame": tg,
                            "time_sec": round(tg * 0.1, 2),
                            "stage": stage_per_k[k],
                            "gt_active": gt_act,
                            "gt_uv": gt_uv,
                            "nofail_uv": nf_uv,
                            "safe_uv": sh_uv,
                            "nofail_le_deg": float(err_base[k]) if gt_act else None,
                            "safe_le_deg": float(err_safe[k]) if gt_act else None,
                            "w_video": float(w_safe[k, 0]),
                            "w_audio": float(w_safe[k, 1]),
                            "w_video_base": float(w_base[k, 0]),
                            "w_audio_base": float(w_base[k, 1]),
                            "q_video": float(q_v[k]),
                            "q_audio": float(q_a[k]),
                            "p_attack_raw": float(p_raw[k]),
                            "pred_category_id": int(cat_pred[k]),
                        }
                    )

            # Causal 3-frame alert smoothing across the full continuous timeline
            p_smooth_all = causal_smooth_series(all_raw_p, window=self.alert_smooth_frames)
            for idx_f, rec in enumerate(raw_records):
                rec["p_attack_smooth"] = float(p_smooth_all[idx_f])
                rec["ui_alert_active"] = bool(rec["p_attack_smooth"] >= self.tau_alert)

            first_meta = ds_clean[s0]["meta"]
            room_lbl = (
                f"Dummy Room ({s0})"
                if self.dummy_mode
                else _format_room_label(first_meta["clip_id"], ds_clean.clips[s0].get("video_path"))
            )

        return {
            "start_idx": s0,
            "clip_id": first_meta["clip_id"],
            "room_label": room_lbl,
            "recording_start_sec": float(first_meta["start_sec"]),
            "total_frames": len(raw_records),
            "duration_sec": round(len(raw_records) * 0.1, 1),
            "fps": 10,
            "redirect_deg": round(redirect_deg, 1),
            "mean_frame_latency_ms": round(total_infer_ms / max(1, len(raw_records)), 3),
            "device_label": self.device_label,
            "thresholds": {
                "tau_failover": self.tau_failover,
                "tau_alert": self.tau_alert,
                "alert_smooth_frames": self.alert_smooth_frames,
            },
            "frames_rgb": all_rgb_frames,
            "records": raw_records,
        }
