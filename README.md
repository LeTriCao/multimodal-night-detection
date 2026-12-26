# Multimodal Nighttime Person Localization & Self-Healing RGB Tampering Defense.

Real-time **360° Equirectangular RGB Video + 4-Channel First-Order Ambisonics (FOA) Audio** persons detection, 3D direction-of-arrival (DOA) localization, and cross-modal camera tampering defense system built on **Audio-Visual Quality-Aware Gated Fusion (`AV-QAGF`)** and **Causal Dual-Cue Self-Healing Failover**.

The system predicts 10 Hz 3D ACCDOA vectors `(x, y, z)` encoding both person presence probability (`||v|| ∈ [0, 1]`) and spherical direction `(azimuth, elevation)`. Under severe nighttime illumination loss, motion blur, localized visual occlusion, or active physical/cyber RGB camera hijacking (`Freeze-Frame`, `Replay/Time-Shift`, `Spatial Redirection`), the architecture dynamically suppresses corrupted visual streams and fails over seamlessly to 3D spatial audio.

---

## 1. System Architecture & Specifications

### Core Modules & Parameter Footprint
| Component | Architecture | Output | Params |
| :--- | :--- | :--- | :---: |
| **5-Ch Video Encoder** (`src/modalities/video_encoder.py`) | Pretrained `ResNet18` (5-ch `RGB + YOLOv8n PersonPrior + MotionMap`, `7×7` spatial tokens + 360° Spherical CoordConv) + `BiGRU`/`UniGRU` + Visual Quality Head | `features [B, 20, 256]`, `spatial_tokens [B, 20, 49, 256]`, `pred [B, 20, 3]`, `quality [B, 20, 1]` | `12.38M` |
| **ResNet-Conformer Audio Encoder** (`src/modalities/conformer_audio.py`) | 2D ResNet Stem + 3-Block Conformer (`d_model=192`, causal/non-causal depthwise conv & MHSA) + Acoustic Quality Head | `features [B, 20, 256]`, `pred [B, 20, 3]`, `quality [B, 20, 1]` | `3.29M` |
| **Proposed `AV-QAGF` Fusion** (`src/fusion/explicit_gated_fusion.py`) | Audio-Guided Spatial Cross-Attention (`Query=Audio`, `Key/Value=7×7 Video`) + Explicit Quality-Biased Temperature-Scaled Gating (`α log q_m / τ`) | `pred [B, 20, 3]`, `weights [B, 20, 2]` | `16.17M` (total) |
| **SOTA Fusion Baselines** (`src/fusion/sota_baselines.py`) | `CrossModalAttn` (`16.23M`), `FiLMFusion` (`16.16M`), `EvidentialFusion / TMC` (`15.87M`) on identical backbones | `pred [B, 20, 3]`, `weights [B, 20, 2]` | `15.87–16.23M` |
| **v1 Foundation Baselines** (`src/modalities/audio_encoder.py`, `src/fusion/gated_fusion.py`) | `FOA CRNN` (`1.61M`), `LateFusion` (`13.84M`), `ConcatFusion` (`14.01M`), `QualityAwareGatedFusion` (`13.95M`) | `pred [B, 20, 3]`, `weights [B, 20, 2]` | `1.61–14.01M` |
| **Dual-Cue Tampering Detector** (`src/security/attack_detector.py`) | 21 Causal Intra-/Temporal/Cross-Modal Cues + L2 Discrepancy Interaction → `CausalConv1d` + 2-Layer `UniGRU` + Clean-Reference OOD Residual + Self-Healing Failover | `attack_prob [B, 20, 1]`, `category_logits [B, 20, 3]`, `weights [B, 20, 2]` | `140.1K` (`+0.86%`) |

### Tensor Interface Contract (`T_clip = 2.0 s`, `10 Hz` output)
| Tensor | Shape | Specification |
| :--- | :--- | :--- |
| `video` | `[B, 20, C_v, 224, 224]` | 20 equirectangular frames @ 10 FPS (`C_v = 3` RGB or `C_v = 5` with `PersonPrior + MotionMap`) |
| `audio` | `[B, 7, 100, 64]` | 4-ch FOA Log-Mel + 3-ch ACN/SN3D Active Intensity Vector (`24 kHz`, `n_fft=1024`, `hop_length=480`, `64` Mel bins; supports strictly causal `center=False` DSP) |
| `target` / `pred` | `[B, 20, 3]` | 3D ACCDOA vector `(cos(el)cos(az), cos(el)sin(az), sin(el))`, `(0, 0, 0)` when inactive |
| `pixel_uv` | `[B, 20, 2]` | Normalized equirectangular coordinates `u=(180-az)/360`, `v=(90-el)/180` (`[-1, -1]` if inactive) |
| `weights` | `[B, 20, 2]` | Dynamic per-frame modality weights `[w_video, w_audio]` summing to `1.0` |

### Dataset & Zero-Leakage Protocol
- **Dataset:** STARSS23 Development Set (`dev-train`: 78 multimodal recordings = `13,685` clips @ `1.0 s` hop across 9 rooms; `dev-test`: 78 recordings = `5,760` non-overlapping `2.0 s` clips = `115,200` frames across **7 strictly room-disjoint test rooms**). Target class `Person` merges STARSS23 classes `{0: Female speech, 1: Male speech, 2: Clapping, 4: Laughter, 6: Walk/footsteps}`.
- **8-Way Synchronized `AV-ACS` (`src/data/av_acs.py`):** Physically exact dihedral $D_4$ augmentation (`4` discrete yaw rotations × `2` horizontal reflections) transforming 360° video, 7-channel ACN/SN3D FOA audio, and 3D ACCDOA targets in $O(1)$ time on pre-extracted caches.

---

## 2. Verified Benchmark Results (`STARSS23 dev-test`)

All raw JSON artifacts are stored in [`results/`](results/). Metrics follow DCASE SELD conventions: **Detection `F1@20°`** (`||v|| ≥ 0.5`, angular error `≤ 20°`) and **Localization Error (`LE°`)**. Multi-seed experiments report `mean ± std` over 3 seeds (`42, 123, 2024`), accompanied by recording-level paired Wilcoxon significance across `N = 78` independent `dev-test` recordings (`results/phase_a2_recording_significance.json`).

### 2.1. Multimodal Localization Across 4 Adverse Scenarios (`F1@20° ↑` / `LE° ↓`)
| ID | Model | Params | Clean | Low-Light | Blur + Occ | Extreme | Mean `w_v` (Blur+Occ) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E01` | v1 Video-Only (`ResNet18 + CoordConv + BiGRU`) | 12.24M | 19.8% / 52.7° | 7.3% / 48.8° | 0.0% / 87.2° | 0.0% / 87.4° | 1.000 |
| `E02` | v1 Audio-Only (`FOA CRNN + BiGRU`) | 1.61M | 58.2% / 21.2° | 58.2% / 21.2° | 58.2% / 21.2° | 42.3% / 26.1° | 0.000 |
| `E05` | v1 Soft Gated Fusion + Modality Dropout | 13.95M | 56.4% / 20.9° | 58.6% / 20.3° | 53.3% / 22.3° | 49.4% / 24.1° | 0.287 |
| `A1_E02` | Audio-Only + 8-Way `AV-ACS` | 1.61M | 63.6% / 19.2° | 63.6% / 19.2° | 63.6% / 19.2° | 50.3% / 21.5° | 0.000 |
| `A1_E05` | Explicit Quality-Biased Gate + `AV-ACS` | 14.08M | 62.8% / 19.5° | 63.2% / 18.9° | 63.5% / 18.9° | 55.5% / 21.8° | 0.00003 |
| `A2_V` | 5-Ch Video-Only (`+YOLOv8n Prior + Motion`) | 12.38M | 28.3% / 40.0° | 0.2% / 103.4° | 1.0% / 86.1° | 0.1% / 95.6° | 1.000 |
| `A2_A` | ResNet-Conformer Audio-Only (3 seeds) | 3.29M | 66.2±0.4% / 19.1±0.3° | 66.2±0.4% / 19.1±0.3° | 66.2±0.4% / 19.1±0.3° | 51.9±4.6% / 25.4±1.7° | 0.000 |
| `A2_S1` | SOTA Baseline: Cross-Modal Attn (3 seeds) | 16.23M | 68.4±0.4% / 17.9±0.2° | 68.0±0.8% / 18.9±0.2° | 66.3±1.1% / 19.1±0.1° | 58.9±0.7% / 23.0±0.4° | 0.500 |
| `A2_S2` | SOTA Baseline: FiLM Fusion (3 seeds) | 16.16M | 68.5±0.7% / 18.1±0.6° | 66.3±1.3% / 19.1±0.7° | 65.3±0.4% / 19.6±0.4° | 52.5±2.4% / 24.5±0.8° | 0.500 |
| `A2_S3` | SOTA Baseline: Evidential / TMC (3 seeds) | 15.87M | 67.8±0.3% / 17.8±0.8° | 66.9±0.8% / 19.0±0.6° | 65.4±0.3% / 19.2±0.5° | 57.9±0.2% / 22.9±0.4° | 0.237±0.050 |
| **`A2_Full`** | **Proposed `AV-QAGF` (3 seeds)** | **16.17M** | **68.3±0.5% / 17.7±0.3°** | **66.3±0.9% / 18.7±0.3°** | **66.3±0.5% / 18.7±0.2°** | **57.9±0.7% / 22.9±0.4°** | **0.013±0.001** |

*Pure Progressive Person Occlusion Sweep (`0% → 100%` on crisp panoramas without motion blur, zero-leakage `YOLOv8n` caches):* `E01`: `19.8% → 13.0% → 1.2% → 0.1% → 0.1% → 0.1%`; `A2_V`: `28.3% → 23.5% → 9.6% → 0.7% → 1.0% → 0.9%`; `E05`: `56.4% → 54.7% → 51.3% → 50.8% → 51.4% → 51.9%`; **`A2_Full` (3 seeds)**: **`68.3±0.5% → 68.3±0.6% → 66.5±1.0% → 65.1±1.1% → 65.2±0.9% → 65.1±1.0%`**.

### 2.2. 7-Attack RGB Camera Tampering Detection & Self-Healing Failover (`3 Seeds`)
Evaluated across 4 Physical attacks (`blackout_occlusion`, `blur_tamper`, `laser_dazzling`, `sensor_noise`) and 3 Cyber Hijacking attacks (`freeze_frame`, `replay_timeshift`, `spatial_redirection`), including Zero-Shot Unseen Attack generalization (`4 seen → 3 unseen`).

| Detector + Failover System | Params | Overall AUROC | Physical AUROC | Cyber AUROC (Onset / Active / Sust.) | Zero-Shot 4→3 AUROC | FPR@95%TPR ↓ | TTD (ms) ↓ | Replay F1 / LE° ↑ | Spatial Redir. F1 / LE° ↑ | Cyber Mean F1 / LE° ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A2_S1` (`Cross-Attn`, No Failover) | — | — | — | — | — | — | — | 62.4±1.9% / 20.6° | 65.0±1.5% / 19.9° | 64.8±1.5% / 19.7° |
| `A2_S2` (`FiLM`, No Failover) | — | — | — | — | — | — | — | 62.0±1.1% / 21.1° | 64.4±0.7% / 20.1° | 64.6±0.6% / 20.0° |
| `AV-QAGF` (No Failover) | — | — | — | — | — | — | — | 63.3±0.7% / 19.8° | 65.6±0.5% / 19.3° | 65.1±0.7% / 19.2° |
| `AV-QAGF` + Vision Quality | `17.9K` | 0.855±0.020 | 0.999±0.001 | 0.603±0.042 (0.733 / 0.601 / 0.530) | 0.711±0.012 | 0.640±0.067 | 176.2±16.0 | 63.6±0.8% / 19.8° | 65.4±0.8% / 19.3° | 64.9±0.6% / 19.2° |
| `AV-QAGF` + Temporal Frame-Diff | `18.7K` | 0.924±0.007 | 1.000±0.000 | 0.781±0.006 (0.997 / 0.776 / 0.660) | 0.893±0.013 | 0.543±0.060 | 101.2±0.2 | 63.3±0.7% / 19.8° | 65.6±0.4% / 19.3° | 65.0±0.3% / 19.3° |
| **`AV-QAGF` + Dual-Cue (Proposed)** | **`140.1K`** | **0.961±0.005** | **1.000±0.000** | **0.884±0.006 (0.997 / 0.907 / 0.821)** | **0.918±0.011** | **0.294±0.033** | **100.2±0.1** | **64.8±0.9% / 19.2°** | **67.0±0.3% / 18.8°** | **66.0±0.8% / 18.9°** |

### 2.3. Real-Time Causal Streaming Profile (`NVIDIA GeForce RTX 4050 Laptop GPU`, `AMP fp16`)
| System Configuration | Params | Lookahead | `B=1` Mean / P95 Latency | `100 ms` Step RTF ↓ | Peak VRAM (`B=1 / B=8`) | Clean F1 / LE° | Cyber Replay / Redir. F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Non-Causal `AV-QAGF` (`BiGRU`, 2s window) | 16.17M | 2,000 ms | 15.02 / 17.47 ms (`0.75 ms/f` amort.) | 0.150 (unbuf.) | 160 / 779 MB | 67.7% / 17.5° | 62.5% / 65.3% (No Failover) |
| Causal `AV-QAGF` (`UniGRU`, 2s window) | 16.36M | **0 ms** | 17.20 / 21.69 ms (`0.86 ms/f` amort.) | 0.172 (unbuf.) | 163 / 783 MB | 62.1% / 19.1° | 48.2% / 51.8% (No Failover) |
| **Causal `AV-QAGF` + Causal `Dual-Cue` (2s window)** | **16.50M** | **0 ms** | **24.57 / 27.92 ms (`1.23 ms/f` amort.)** | **0.246 (unbuf.)** | **165 / 784 MB** | **62.5% / 19.7°** | **57.6% (+9.4pp) / 59.3% (+7.5pp)** |
| **Live `100 ms` Step (`+YOLOv8n FP16 + Causal DSP`)** | **19.66M** | **0 ms** | **34.96 / 42.14 ms** (`8.94` YOLO + `1.12` DSP + `24.89` Net) | **0.350 (live E2E)** | **165 MB** (`B=1`) | **62.5% / 19.7°** | *Causal AUROC `0.946` (`ZS 0.917`)* |

---

## 3. Repository Layout

```text
multimodal-night-detection/
├── configs/                 # Dataset, localization, SOTA baseline, security & causal YAML configs
│   ├── dataset.yaml
│   ├── video_only.yaml, audio_only.yaml, fusion.yaml
│   ├── q2_a1_audio.yaml, q2_a1_gated.yaml
│   ├── q2_a2_video.yaml, q2_a2_audio.yaml, q2_a2_proposed.yaml
│   ├── q2_baselines/        # cross_attn.yaml, film.yaml, evidential.yaml
│   ├── q2_b_security.yaml   # 7-Attack RGB Benchmark & Dual-Cue Detector
│   └── q2_b2_causal.yaml    # Zero-lookahead Causal Streaming AV-QAGF
├── src/
│   ├── data/                # FOA extractor (causal/offline), 8-way AV-ACS, YOLOv8n PersonPrior, SyncDataset
│   ├── modalities/          # 5-ch ResNet18+CoordConv, FOA CRNN, ResNet-Conformer
│   ├── fusion/              # Late/Concat/Soft-Gated, Explicit Gate, AV-QAGF, Cross-Attn/FiLM/Evidential
│   ├── security/            # 7-Attack simulator, Causal Dual-Cue Detector, Self-Healing evaluator
│   ├── demo/                # Real-time Web Demo engine, 2.0s FOA windowing, live YOLOv8n external upload
│   ├── utils/               # Cross-platform system power / anti-idle-sleep guard
│   ├── losses.py            # ACCDOA + Quality Supervision + Label-Blind Modality Dropout
│   ├── metrics.py           # DCASE SELD F1@20°, Precision, Recall, LE°
│   ├── train.py             # Two-Stage Warm-Start AMP float16 trainer with atomic resume
│   └── evaluate.py          # Deterministic 4-scenario & pure zero-leakage occlusion-sweep evaluator
├── results/                 # Verified JSON evaluations, 3-seed summaries, significance & streaming logs
├── scripts/                 # Dataset setup, caches, multiseed, significance, streaming, plots, Web Demo & MP4 renderer
├── tests/                   # 96 dummy-tensor unit tests covering invariants, causality, zero leakage & Web Demo
├── notebooks/               # Cloud GPU runner
└── requirements.txt
```

---

## 4. Quickstart

### Installation (Python 3.10–3.12 + CUDA)
```powershell
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1

uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements.txt
```

### Run Unit Test Suite (96 Tests, No Dataset Needed)
```powershell
pytest -v
```

### Smoke Test on Synthetic Tensors (`--dummy`)
```powershell
python -m src.train --config configs/q2_a2_proposed.yaml --dummy --epochs 2 --batch-size 4 --no-pretrained --eval-after-train
python -m src.security.eval_security --config configs/q2_b_security.yaml --dummy --no-pretrained
```

### Dataset Preparation & Zero-Leakage Feature Caches
```powershell
# Download STARSS23 Development Set (~7 GB: video_dev, foa_dev, metadata_dev)
python -m scripts.download_starss23 --root-dir data/starss23 --delete-zips --verify-loader

# Build O(1) fast binary caches + deterministic extreme FOA cache + YOLOv8n PersonPrior caches
python -m scripts.prepare_fast_cache --config configs/dataset.yaml
python -m scripts.cache_extreme_audio --config configs/q2_a2_proposed.yaml
python -m scripts.build_person_prior_cache --config configs/q2_a2_proposed.yaml
```

### Train, Evaluate & Benchmark
```powershell
# Multi-seed training & evaluation (seeds 42, 123, 2024) + N=78 recording-level Wilcoxon significance
python -m scripts.run_multiseed --config configs/q2_a2_proposed.yaml --seeds 42 123 2024
python -m scripts.eval_recording_significance --output results/phase_a2_recording_significance.json

# 7-Attack RGB Security Benchmark, Zero-Shot Unseen Evaluation & Self-Healing Failover (3 seeds)
python -m src.security.eval_security --config configs/q2_b_security.yaml --seeds 42 123 2024

# Causal Streaming & Live 100 ms Incremental Step Latency Benchmark (+YOLOv8n FP16 + Causal DSP)
python -m scripts.benchmark_streaming --detector-ckpt checkpoints/B1_Security_Causal/s42/dual_cue_seen.pt --causal-security-eval results/phase_b2_causal_security_s42.json --output-json results/phase_b2_streaming.json
```

### Interactive 360° Web Demo & H.264 Video Renderer
Launch the lightweight bilingual (`VI / EN`) FastAPI + Uvicorn telemetry dashboard (`http://127.0.0.1:7860`) featuring curated STARSS23 `dev-test` presets, live side-by-side **No Failover vs. AV-QAGF + Dual-Cue Self-Healing** comparison across all 4 adverse scenarios and 7 RGB attacks, real-time AI explanations, 1-click H.264 MP4 export, and **External Video Upload** (Mode 1: 360° `.mp4` + 4-channel FOA `.wav` [+ optional `.csv`]; Mode 2: standalone `.mp4` via live `YOLOv8n` tracking + transparent simulated FOA):

```powershell
# Launch live interactive Web Demo (auto-opens browser; add --no-browser for headless or --dummy without dataset)
python -m scripts.run_demo --host 127.0.0.1 --port 7860

# Render a standalone 4-stage ~19s H.264/AVC1 showcase video (Clean -> Blur+Occ -> Spatial Redirection -> Recovery)
python -m scripts.render_demo_video --mode showcase --output outputs/demo_showcase_20s.mp4
```
