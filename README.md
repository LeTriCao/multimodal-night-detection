# Multimodal Nighttime Person Detection & Localization

Real-time **360° RGB Video + 4-Channel First-Order Ambisonics (FOA) Audio** person detection and 3D direction-of-arrival (DOA) localization system built on **Quality-Aware Gated Fusion** with **Label-Blind Modality Dropout**.

The model outputs 10 Hz 3D ACCDOA vectors `(x, y, z)` representing both person presence probability (`||v|| ∈ [0, 1]`) and spherical direction `(azimuth, elevation)`, automatically shifting modality weights `[w_video, w_audio]` toward spatial audio under severe low-light, motion blur, or visual occlusion.

---

## 1. System Specifications

### Architecture & Model Parameters
| Component | Architecture | Output | Params |
| :--- | :--- | :--- | :---: |
| **Video Encoder** (`src/modalities/video_encoder.py`) | Pretrained `ResNet18` (`layer4` 7×7 spatial grid + 360° Spherical CoordConv) + `BiGRU` + Visual Quality Head | `features [B, 20, 256]`, `pred [B, 20, 3]`, `quality [B, 20, 1]` | `12.24M` |
| **Audio Encoder** (`src/modalities/audio_encoder.py`) | 4-Block `Conv2D` CRNN + 2-Layer `BiGRU` + Acoustic Quality Head | `features [B, 20, 256]`, `pred [B, 20, 3]`, `quality [B, 20, 1]` | `1.61M` |
| **Quality-Aware Gated Fusion** (`src/fusion/gated_fusion.py`) | Gating MLP (`[feat_v, feat_a, q_v, q_a]` → Softmax `[w_v, w_a]`) + ACCDOA Head | `pred [B, 20, 3]`, `weights [B, 20, 2]` | `13.95M` (total) |
| **Late Fusion** (`src/fusion/late_fusion.py`) | Fixed-weight linear combination (`0.5 / 0.5`) | `pred [B, 20, 3]`, `weights [B, 20, 2]` | `13.84M` (total) |
| **Concat Fusion** (`src/fusion/late_fusion.py`) | Feature concatenation MLP without gating | `pred [B, 20, 3]`, `weights [B, 20, 2]` | `14.01M` (total) |

### Tensor Interface Contract (`T_clip = 2.0s`, `10 Hz` output)
| Tensor | Shape | Specification |
| :--- | :--- | :--- |
| `video` | `[B, 20, 3, 224, 224]` | 20 equirectangular RGB frames @ 10 FPS, ImageNet-normalized |
| `audio` | `[B, 7, 100, 64]` | 4-ch FOA Log-Mel + 3-ch ACN/SN3D Active Intensity Vector (`24 kHz`, `n_fft=1024`, `hop_length=480`, `64` Mel bins) |
| `target` / `pred` | `[B, 20, 3]` | 3D ACCDOA unit vector `(cos(el)cos(az), cos(el)sin(az), sin(el))`, `(0, 0, 0)` for background |
| `pixel_uv` | `[B, 20, 2]` | Equirectangular normalized target coordinates `u=(180-az)/360`, `v=(90-el)/180` (`[-1, -1]` if inactive) |
| `weights` | `[B, 20, 2]` | Per-frame dynamic modality weights `[w_video, w_audio]` summing to `1.0` |

### Training & Runtime Profile
- **Dataset:** STARSS23 Development Set (`dev-train`: 90 audio/CSV, 78 matched videos; `dev-test`: 78 matched recordings = `5,760` non-overlapping 2.0s clips across disjoint rooms). Target `Person` merges STARSS23 classes `{0: Female speech, 1: Male speech, 2: Clapping, 4: Laughter, 6: Walk/footsteps}`.
- **Loss Function (`src/losses.py`):** `L_total = L_accdoa_fused + 0.3 * (L_accdoa_v + L_accdoa_a) + 0.2 * L_quality` with Label-Blind Modality Dropout (`30%` video degradation, `15%` audio noise, `55%` clean).
- **Hardware Verified:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), PyTorch AMP `float16`, deterministic `seed = 42`. Peak training/eval VRAM ≤ `2.26 GB` (`~0.87 GB` eval-only for `E05`).

---

## 2. Benchmark Results (`STARSS23 dev-test`, `seed = 42`)

Raw per-experiment evaluation artifacts are stored in [`results/`](results/). Metrics follow DCASE SELD conventions: **Detection `F1@20°`** (threshold `||v|| ≥ 0.5`, angular error `≤ 20°`) and **Localization Error (`LE°`)**.

### Main Evaluation Across 4 Adverse Scenarios (`F1@20°` / `LE°`)
| ID | Model | Clean | Low-Light | Blur + Occ | Extreme | Throughput (FPS) | Config |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `E01` | Video-Only (`ResNet18 + CoordConv + BiGRU`) | 19.8% / 52.7° | 7.3% / 48.8° | 0.0% / 87.2° | 0.0% / 87.4° | 2181.0 | `configs/video_only.yaml` |
| `E02` | Audio-Only (`FOA CRNN + BiGRU`) | 58.2% / 21.2° | 58.2% / 21.2° | 58.2% / 21.2° | 42.3% / 26.1° | 41164.6 | `configs/audio_only.yaml` |
| `E03` | Late Fusion (`0.5 / 0.5`) | 39.0% / 23.3° | 50.5% / 18.8° | 45.0% / 21.1° | 33.6% / 21.2° | 2147.8 | `configs/fusion.yaml` |
| `E04` | Quality-Aware Gated Fusion | 52.7% / 22.2° | 50.0% / 21.0° | 45.3% / 24.6° | 36.9% / 25.5° | 2112.8 | `configs/fusion.yaml` |
| **`E05`** | **Gated Fusion + Label-Blind Modality Dropout** | **56.4% / 20.9°** | **58.6% / 20.3°** | **53.3% / 22.3°** | **49.4% / 24.1°** | **2117.5** | `configs/fusion.yaml` |

### Ablation Breakdown (`Blur + Occ` & `Extreme` `F1@20°`)
| ID | Gating | Quality Loss | Modality Dropout | Blur + Occ F1 | Extreme F1 | Mean `w_video` (Clean → Extreme) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A01` | No (Concat) | No | No | 44.5% | 35.1% | `0.500 → 0.500` |
| `A02` | Yes | No | No | 33.4% | 24.1% | `0.393 → 0.465` |
| `A03` (`E04`) | Yes | Yes | No | 45.3% | 36.9% | `0.395 → 0.401` |
| **`A04` (`E05`)** | **Yes** | **Yes** | **Yes** | **53.3%** | **49.4%** | **`0.318 → 0.329` (`0.287` under Blur+Occ)** |

### Occlusion Robustness Sweep (`0% → 100%` Person Occlusion, `F1@20°`)
| ID | 0% | 20% | 40% | 60% | 80% | 100% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E01` (Video-Only) | 19.8% | 0.3% | 0.2% | 0.0% | 0.0% | 0.0% |
| `E02` (Audio-Only) | 58.2% | 58.2% | 58.2% | 58.2% | 58.2% | 58.2% |
| `E03` (Late Fusion) | 39.0% | 46.7% | 42.2% | 44.0% | 45.2% | 46.0% |
| **`E05` (Gated + ModDrop)** | **56.4%** | **54.7%** | **52.0%** | **52.7%** | **53.6%** | **54.0%** |

---

## 3. Repository Layout

```text
multimodal-night-detection/
├── configs/                 # Dataset & model YAML specifications
│   ├── dataset.yaml
│   ├── video_only.yaml
│   ├── audio_only.yaml
│   └── fusion.yaml
├── src/
│   ├── data/                # 7-ch FOA features, SyncDataset, 4-scenario degradation
│   ├── modalities/          # ResNet18+CoordConv+BiGRU & FOA CRNN+BiGRU
│   ├── fusion/              # LateFusion, ConcatFusion, QualityAwareGatedFusion
│   ├── losses.py            # ACCDOA + Quality Supervision + Label-Blind Modality Dropout
│   ├── metrics.py           # DCASE SELD F1@20°, Precision, Recall, LE°
│   ├── train.py             # AMP float16 training pipeline with atomic epoch resume
│   └── evaluate.py          # Deterministic 4-scenario & occlusion-sweep evaluator
├── results/                 # Verified benchmark JSON metrics (E01-E05, A01-A02, dataset stats)
├── scripts/                 # Dataset downloader, fast cache builder, benchmark runner, plotting
├── tests/                   # Unit test suite (dummy-tensor runnable, no dataset required)
├── notebooks/               # Google Colab GPU runner
└── requirements.txt
```

---

## 4. Quickstart

### Installation (Python 3.10–3.12 + CUDA)
```powershell
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1

# Install PyTorch CUDA build (example: CUDA 12.6) + dependencies
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
uv pip install -r requirements.txt
```

### Run Unit Tests (No Dataset Needed)
```powershell
pytest -v
```

### Smoke Test on Synthetic Data (`--dummy`)
```powershell
python -m src.train --config configs/fusion.yaml --dummy --epochs 2 --batch-size 4 --no-pretrained --eval-after-train
```

### Download & Prepare STARSS23 Development Set
```powershell
# Resumable multi-threaded download with MD5 verification (~7 GB: video_dev, foa_dev, metadata_dev)
python -m scripts.download_starss23 --root-dir data/starss23 --delete-zips --verify-loader

# Build O(1) fast binary caches for FOA features and 224x224 10 FPS video frames
python -m scripts.prepare_fast_cache --config configs/dataset.yaml
```

### Train, Evaluate & Visualize
```powershell
# Train Quality-Aware Gated Fusion + Modality Dropout (E05)
python -m src.train --config configs/fusion.yaml --eval-after-train

# Run full benchmark suite (skips already-evaluated experiments)
python -m scripts.run_experiments --exps E01 E02 E03 E04 E05 A01 A02 --skip-existing

# Evaluate a checkpoint across all 4 adverse scenarios + 0%-100% occlusion sweep
python -m src.evaluate --config configs/fusion.yaml --checkpoint checkpoints/E05/best.pt --occlusion-sweep

# Generate benchmark plots and qualitative gating demo into outputs/figures/
python -m scripts.plot_results --results-dir results --output-dir outputs/figures
python -m scripts.visualize_demo --config configs/fusion.yaml --checkpoint checkpoints/E05/best.pt --output outputs/figures/qualitative_demo.png
```
