"""Interactive FastAPI + Uvicorn Web Demo Dashboard (`http://127.0.0.1:7860`).

Features:
    - 1-Click launcher (`webbrowser.open` by default, `--no-browser` for headless/CI).
    - Bilingual Vietnamese (default) / English toggle with 4-step Guided Storytelling bar and
      real-time frame-by-frame AI Live Explanation box.
    - Built-in STARSS23 `dev-test` explorer (6 multi-room presets + arbitrary clip index 0..5759).
    - External Video Upload tab (saved inside `<repo>/.cache/demo_uploads/` with automatic LRU
      and age-based cleanup):
        * Mode 1: 360-deg `.mp4` + 4-ch FOA `.wav` (+ optional `.csv`) via live `YOLOv8n FP16` +
          2.0s sliding-window `FOAFeatureExtractor` + `AV-QAGF` + `Dual-Cue`.
        * Mode 2: Standalone `.mp4` via live `YOLOv8n FP16` person trajectory + synthesized
          directional FOA with a transparent UI simulation badge.
    - Top bar quick modal for `outputs/demo_showcase_20s.mp4` and optional local HTML report
      viewer (automatically hidden in the UI when no local report file is present).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from scripts.render_demo_video import (
    render_external_clip_video,
    render_showcase_video,
    render_single_clip_video,
)
from src.demo.engine import (
    DEFAULT_SHOWCASE_START_IDX,
    DEFAULT_UPLOAD_CACHE_DIR,
    DemoEngine,
    cleanup_old_uploads,
    probe_video_info,
    probe_wav_channels,
)
from src.utils.power import prevent_system_sleep

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
MAX_UPLOAD_BYTES = 512 * 1024 * 1024  # 512 MB safety ceiling


def _configure_local_caches() -> None:
    """Keep all runtime/upload/model caches isolated inside `<repo>/.cache/`."""
    cache_root = PROJECT_ROOT / ".cache"
    mapping = {
        "TMP": cache_root / "tmp",
        "TEMP": cache_root / "tmp",
        "TORCH_HOME": cache_root / "torch",
        "CUDA_CACHE_PATH": cache_root / "cuda",
        "TORCHINDUCTOR_CACHE_DIR": cache_root / "inductor",
        "HF_HOME": cache_root / "hf",
        "UV_CACHE_DIR": cache_root / "uv",
        "PIP_CACHE_DIR": cache_root / "pip",
        "MPLCONFIGDIR": cache_root / "mpl",
        "YOLO_CONFIG_DIR": cache_root / "yolo",
    }
    for env_key, folder in mapping.items():
        folder.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(env_key, str(folder))
    (cache_root / "demo_uploads").mkdir(parents=True, exist_ok=True)


class EvaluateClipRequest(BaseModel):
    sample_idx: int = Field(default=DEFAULT_SHOWCASE_START_IDX, ge=0)
    scenario: str = Field(default="clean")
    attack_type: str = Field(default="spatial_redirection")
    attack_onset_sec: float = Field(default=0.6, ge=0.0, le=1.9)
    use_sliding_2s_raw_audio: bool = Field(default=False)


class EvaluateExternalRequest(BaseModel):
    upload_id: str = Field(..., min_length=4, max_length=64)
    start_sec: float = Field(default=0.0, ge=0.0)
    scenario: str = Field(default="clean")
    attack_type: str = Field(default="spatial_redirection")
    attack_onset_sec: float = Field(default=0.6, ge=0.0, le=1.9)


class ExportVideoRequest(BaseModel):
    mode: str = Field(default="clip", pattern="^(clip|showcase|external)$")
    sample_idx: int = Field(default=DEFAULT_SHOWCASE_START_IDX, ge=0)
    upload_id: Optional[str] = Field(default=None)
    start_sec: float = Field(default=0.0, ge=0.0)
    scenario: str = Field(default="clean")
    attack_type: str = Field(default="spatial_redirection")
    attack_onset_sec: float = Field(default=0.6, ge=0.0, le=1.9)
    use_sliding_2s_raw_audio: bool = Field(default=False)


def _save_upload_file_sync(upload: UploadFile, dst_path: Path) -> int:
    """Stream an uploaded file in 1 MB chunks to disk strictly inside `.cache/demo_uploads/`."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    upload.file.seek(0)
    with dst_path.open("wb") as out_f:
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_UPLOAD_BYTES:
                raise ValueError(f"Uploaded file '{upload.filename}' exceeds 512 MB limit.")
            out_f.write(chunk)
    return total


def _resolve_upload_session(upload_root: Path, upload_id: str) -> Dict[str, Any]:
    safe_id = Path(upload_id).name
    if safe_id != upload_id or not safe_id.startswith("ext_"):
        raise HTTPException(status_code=400, detail="Invalid upload_id.")
    sess_dir = (upload_root / safe_id).resolve()
    if upload_root.resolve() not in sess_dir.parents or not sess_dir.exists():
        raise HTTPException(status_code=404, detail="Upload session expired or not found. Please upload again.")
    meta_file = sess_dir / "meta.json"
    if not meta_file.exists():
        raise HTTPException(status_code=404, detail="Upload session metadata missing.")
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    # Touch folder mtime so active sessions stay retained by LRU cleanup
    os.utime(sess_dir, None)
    return {"dir": sess_dir, "meta": meta}


DASHBOARD_HTML: str = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AV-QAGF + Dual-Cue Self-Healing — Bảng Điều Khiển Định Vị &amp; An Ninh 360°</title>
<style>
  :root {
    --bg: #080d16;
    --panel: #111827;
    --panel-alt: #182235;
    --border: #293548;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --teal: #14b8a6;
    --green: #22c55e;
    --amber: #f59e0b;
    --orange: #fb923c;
    --red: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", Inter, system-ui, -apple-system, sans-serif;
    background: radial-gradient(circle at top right, #132038 0%, var(--bg) 55%);
    color: var(--text);
    min-height: 100vh;
    padding: 12px 16px 24px;
  }

  /* TOP BAR */
  .topbar {
    display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap;
    background: rgba(17, 24, 39, 0.94);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 10px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
  }
  .brand h1 { font-size: 1.12rem; font-weight: 800; letter-spacing: 0.2px; color: #f8fafc; }
  .brand p { font-size: 0.79rem; color: var(--muted); margin-top: 2px; }
  .hw-tags { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }
  .tag {
    font-size: 0.71rem; padding: 2px 8px; border-radius: 999px;
    background: #1e293b; border: 1px solid #334155; color: #cbd5e1;
    font-family: Consolas, monospace;
  }
  .topbar-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .top-actions { display: flex; gap: 7px; flex-wrap: wrap; align-items: center; }
  .btn-top {
    background: #1e293b; border: 1px solid #3b4b63; color: #f8fafc;
    padding: 7px 11px; border-radius: 8px; font-size: 0.78rem; font-weight: 700;
    cursor: pointer; text-decoration: none; display: inline-flex; align-items: center; gap: 5px;
    transition: all 0.14s;
  }
  .btn-top:hover { border-color: var(--cyan); background: #26354d; }
  .btn-top.accent { background: linear-gradient(135deg, #0369a1, #0f766e); border-color: #38bdf8; }
  .btn-top.lang { background: #0f172a; border-color: #475569; }

  .status-banner {
    min-width: 300px; padding: 9px 14px; border-radius: 10px;
    display: flex; align-items: center; gap: 11px;
    border: 2px solid var(--green); background: rgba(6, 78, 59, 0.85);
    transition: all 0.18s ease;
  }
  .status-banner.degraded { border-color: var(--amber); background: rgba(120, 53, 15, 0.85); }
  .status-banner.alert {
    border-color: var(--red); background: rgba(127, 29, 29, 0.92);
    box-shadow: 0 0 22px rgba(239, 68, 68, 0.45);
  }
  .lamp { width: 14px; height: 14px; border-radius: 50%; background: var(--green); flex-shrink: 0; }
  .status-banner.degraded .lamp { background: var(--amber); }
  .status-banner.alert .lamp { background: var(--red); animation: pulseRed 0.85s infinite alternate; }
  @keyframes pulseRed {
    from { transform: scale(0.95); box-shadow: 0 0 4px #ef4444; }
    to { transform: scale(1.22); box-shadow: 0 0 14px #f87171; }
  }
  .status-title { font-size: 0.88rem; font-weight: 800; letter-spacing: 0.3px; }
  .status-sub { font-size: 0.72rem; color: #e2e8f0; font-family: Consolas, monospace; margin-top: 2px; }

  /* 4-BUTTON GUIDED STORYTELLING BAR */
  .story-bar {
    background: rgba(17, 24, 39, 0.92);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 10px 14px;
    margin-bottom: 12px;
  }
  .story-head {
    font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.7px;
    color: var(--cyan); font-weight: 800; margin-bottom: 8px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px;
  }
  .story-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;
  }
  @media (max-width: 1050px) { .story-grid { grid-template-columns: repeat(2, 1fr); } }
  @media (max-width: 600px) { .story-grid { grid-template-columns: 1fr; } }
  .story-btn {
    text-align: left; padding: 10px 12px; border-radius: 9px; cursor: pointer;
    background: #162134; border: 1.5px solid #2e405b; color: #f1f5f9;
    transition: all 0.16s; display: flex; flex-direction: column; gap: 3px;
  }
  .story-btn:hover { transform: translateY(-1px); border-color: var(--cyan); background: #1d2c46; }
  .story-btn.active-story { border-color: #2dd4bf; background: rgba(20, 184, 166, 0.18); box-shadow: 0 0 14px rgba(45, 212, 191, 0.22); }
  .story-btn.story-danger.active-story { border-color: #f87171; background: rgba(185, 28, 28, 0.25); box-shadow: 0 0 14px rgba(239, 68, 68, 0.28); }
  .story-btn.story-video { border-color: #38bdf8; background: linear-gradient(135deg, rgba(2,132,199,0.22), rgba(13,148,136,0.22)); }
  .story-btn-title { font-size: 0.84rem; font-weight: 800; color: #fff; }
  .story-btn-desc { font-size: 0.73rem; color: #cbd5e1; line-height: 1.3; }

  /* MAIN LAYOUT */
  .layout { display: grid; grid-template-columns: 360px 1fr; gap: 14px; align-items: start; }
  @media (max-width: 1120px) { .layout { grid-template-columns: 1fr; } }

  .card {
    background: rgba(17, 24, 39, 0.92);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 13px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
  }
  .sec-label {
    font-size: 0.73rem; text-transform: uppercase; letter-spacing: 0.7px;
    color: var(--muted); font-weight: 700; margin-bottom: 7px;
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
  }

  /* SOURCE TABS */
  .tab-bar { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 12px; }
  .tab-btn {
    padding: 8px 6px; border-radius: 8px; border: 1.5px solid #334155;
    background: #0f172a; color: #94a3b8; font-size: 0.77rem; font-weight: 700;
    cursor: pointer; transition: all 0.14s; text-align: center;
  }
  .tab-btn:hover { border-color: var(--cyan); color: #e2e8f0; }
  .tab-btn.active { background: rgba(56, 189, 248, 0.18); border-color: var(--cyan); color: #fff; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }

  .preset-list { display: flex; flex-direction: column; gap: 6px; margin-bottom: 11px; }
  .preset-btn {
    text-align: left; background: var(--panel-alt); border: 1px solid #2d3b50;
    color: var(--text); padding: 7px 10px; border-radius: 8px; cursor: pointer; transition: all 0.14s;
  }
  .preset-btn:hover { border-color: var(--cyan); background: #1e2d45; }
  .preset-btn.active { border-color: var(--cyan); background: rgba(56, 189, 248, 0.14); }
  .preset-top { display: flex; justify-content: space-between; font-size: 0.79rem; font-weight: 700; }
  .preset-sub { font-size: 0.70rem; color: var(--muted); font-family: Consolas, monospace; margin-top: 2px; }

  .idx-row { display: flex; gap: 6px; margin-bottom: 12px; }
  .idx-row input, .field-input {
    width: 100%; background: #0b111e; border: 1px solid var(--border); color: var(--text);
    border-radius: 7px; padding: 6px 9px; font-family: Consolas, monospace; font-size: 0.83rem;
  }
  .idx-row input { flex: 1; }
  .btn {
    background: #1e293b; border: 1px solid #3b4b63; color: var(--text);
    padding: 7px 11px; border-radius: 7px; font-size: 0.79rem; font-weight: 700;
    cursor: pointer; transition: all 0.14s;
  }
  .btn:hover { border-color: var(--cyan); color: #fff; }
  .btn:disabled { opacity: 0.55; cursor: not-allowed; }
  .btn-primary { background: linear-gradient(135deg, #0284c7, #0d9488); border-color: #38bdf8; }
  .btn-danger { background: linear-gradient(135deg, #991b1b, #b91c1c); border-color: #f87171; }

  /* EXTERNAL UPLOAD BOX */
  .upload-guide {
    background: #0d1628; border: 1px solid #263650; border-radius: 8px;
    padding: 8px 10px; font-size: 0.74rem; color: #cbd5e1; line-height: 1.42; margin-bottom: 10px;
  }
  .upload-guide strong { color: #38bdf8; }
  .file-group { margin-bottom: 9px; }
  .file-group label { display: block; font-size: 0.74rem; font-weight: 700; color: #e2e8f0; margin-bottom: 4px; }
  .file-group input[type=file] {
    width: 100%; font-size: 0.74rem; color: #cbd5e1; background: #0b111e;
    border: 1px dashed #3b4f6e; border-radius: 7px; padding: 6px; cursor: pointer;
  }
  .upload-active-box {
    margin-top: 9px; margin-bottom: 10px; padding: 8px 10px; border-radius: 8px;
    background: rgba(15, 118, 110, 0.16); border: 1px solid #14b8a6;
    font-size: 0.74rem; line-height: 1.4; display: none;
  }
  .upload-active-box.show { display: block; }
  .upload-err { color: #fca5a5; font-size: 0.75rem; margin-top: 6px; min-height: 16px; }

  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 12px; }
  .chip-btn {
    background: var(--panel-alt); border: 1px solid #2d3b50; color: #cbd5e1;
    padding: 8px 6px; border-radius: 7px; font-size: 0.77rem; font-weight: 700;
    cursor: pointer; text-align: center; transition: all 0.14s;
  }
  .chip-btn:hover { border-color: var(--cyan); }
  .chip-btn.active { background: rgba(20, 184, 166, 0.24); border-color: #2dd4bf; color: #fff; }

  select.full-sel {
    width: 100%; background: #0b111e; border: 1px solid var(--border); color: var(--text);
    padding: 8px 10px; border-radius: 8px; font-size: 0.81rem; margin-bottom: 11px;
  }
  .slider-box { margin-bottom: 11px; }
  .slider-box input[type=range] { width: 100%; accent-color: var(--cyan); cursor: pointer; margin-top: 4px; }

  .toggle-row {
    display: flex; align-items: center; gap: 8px; font-size: 0.75rem; color: #cbd5e1;
    background: #0d1424; padding: 8px 10px; border-radius: 8px; border: 1px solid #243146;
    margin-bottom: 12px; cursor: pointer;
  }
  .export-box { border-top: 1px solid var(--border); padding-top: 11px; display: flex; flex-direction: column; gap: 7px; }
  .export-status { font-size: 0.74rem; color: #a7f3d0; font-family: Consolas, monospace; min-height: 18px; word-break: break-all; }
  .export-status a { color: var(--cyan); font-weight: 700; text-decoration: underline; }

  /* MAIN RIGHT COLUMN */
  .main-col { display: flex; flex-direction: column; gap: 11px; }
  .pano-wrap {
    position: relative; width: 100%; aspect-ratio: 2 / 1; background: #05080f;
    border-radius: 10px; overflow: hidden; border: 1.5px solid #334155;
  }
  #panoCanvas { width: 100%; height: 100%; display: block; }
  .transport { display: flex; align-items: center; gap: 8px; margin-top: 9px; flex-wrap: wrap; }
  .transport input[type=range] { flex: 1; min-width: 160px; accent-color: var(--cyan); cursor: pointer; }
  .time-readout { font-family: Consolas, monospace; font-size: 0.83rem; color: #e2e8f0; min-width: 128px; text-align: right; }

  /* BIG CLEAR SYMBOL LEGEND + LIVE AI EXPLANATION */
  .symbol-bar {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px;
  }
  @media (max-width: 820px) { .symbol-bar { grid-template-columns: 1fr; } }
  .sym-item {
    display: flex; align-items: center; gap: 10px; padding: 8px 10px;
    background: #0c1424; border: 1px solid #24324a; border-radius: 9px;
  }
  .sym-icon { width: 26px; height: 26px; flex-shrink: 0; display: flex; align-items: center; justify-content: center; font-weight: 900; font-size: 1.15rem; }
  .sym-circle { width: 22px; height: 22px; border: 3px solid #22c55e; border-radius: 50%; }
  .sym-cross { color: #fb923c; font-size: 1.4rem; line-height: 1; }
  .sym-reticle { width: 22px; height: 22px; border: 3px solid #38bdf8; border-radius: 50%; position: relative; }
  .sym-reticle::after { content: ""; position: absolute; inset: 5px; background: #2dd4bf; border-radius: 50%; }
  .sym-title { font-size: 0.78rem; font-weight: 800; color: #f8fafc; }
  .sym-desc { font-size: 0.70rem; color: #94a3b8; line-height: 1.25; }

  .live-explain {
    margin-top: 10px; border-radius: 10px; padding: 11px 14px;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(22, 33, 56, 0.96));
    border: 1.5px solid #334155; border-left: 5px solid var(--green);
    transition: border-color 0.2s;
  }
  .live-explain.degraded { border-left-color: var(--amber); }
  .live-explain.alert { border-left-color: var(--red); background: linear-gradient(135deg, rgba(45, 14, 22, 0.95), rgba(22, 24, 39, 0.96)); }
  .explain-top {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    margin-bottom: 6px;
  }
  .explain-hdr { font-size: 0.80rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.5px; color: var(--cyan); }
  .audio-source-badge {
    font-size: 0.73rem; font-weight: 700; padding: 3px 10px; border-radius: 999px;
    background: #1e293b; border: 1px solid #475569; color: #e2e8f0;
  }
  .audio-source-badge.simulated {
    background: rgba(146, 64, 14, 0.45); border-color: #f59e0b; color: #fde68a;
  }
  .audio-source-badge.real-foa {
    background: rgba(6, 95, 70, 0.45); border-color: #10b981; color: #a7f3d0;
  }
  .explain-body { font-size: 0.86rem; line-height: 1.52; color: #f1f5f9; }
  .explain-metrics-line {
    margin-top: 6px; padding-top: 6px; border-top: 1px dashed #334155;
    font-family: Consolas, monospace; font-size: 0.77rem; color: #cbd5e1;
  }

  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 9px; }
  @media (max-width: 900px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  .kpi { background: var(--panel-alt); border: 1px solid #2b394e; border-radius: 9px; padding: 9px 11px; }
  .kpi-lbl { font-size: 0.70rem; color: var(--muted); text-transform: uppercase; font-weight: 700; }
  .kpi-val { font-size: 1.15rem; font-weight: 800; font-family: Consolas, monospace; margin-top: 3px; }
  .kpi-sub { font-size: 0.71rem; color: #cbd5e1; font-family: Consolas, monospace; margin-top: 2px; }

  .charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 11px; }
  @media (max-width: 980px) { .charts-grid { grid-template-columns: 1fr; } }
  .chart-card canvas {
    width: 100%; height: 180px; display: block; background: #090e19;
    border: 1px solid #243044; border-radius: 8px; cursor: crosshair; margin-top: 5px;
  }
  .legend-inline { display: flex; gap: 10px; flex-wrap: wrap; font-size: 0.72rem; color: #cbd5e1; }
  .dot-i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }

  /* MODAL VIDEO PLAYER */
  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(2, 6, 23, 0.84); backdrop-filter: blur(4px);
    display: none; align-items: center; justify-content: center; z-index: 999; padding: 18px;
  }
  .modal-backdrop.open { display: flex; }
  .modal-card {
    width: min(980px, 100%); background: #0f172a; border: 1.5px solid #38bdf8;
    border-radius: 14px; padding: 14px 16px; box-shadow: 0 24px 60px rgba(0, 0, 0, 0.65);
  }
  .modal-hdr { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; }
  .modal-hdr h3 { font-size: 1.0rem; color: #f8fafc; }
  .modal-video { width: 100%; border-radius: 8px; background: #000; border: 1px solid #334155; max-height: 70vh; }
  .modal-foot { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-top: 10px; font-size: 0.78rem; color: #cbd5e1; }
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <h1 id="tAppTitle">AV-QAGF + Dual-Cue Self-Healing — Bảng Điều Khiển Định Vị &amp; An Ninh 360°</h1>
    <p id="tAppSub">Hệ thống định vị người đa phương thức (360° RGB + Âm thanh FOA 3D) tự phát hiện tấn công Camera &amp; Tự phục hồi</p>
    <div class="hw-tags">
      <span class="tag" id="tagDevice">GPU: ...</span>
      <span class="tag" id="tagLatency">Độ trễ: -- ms</span>
      <span class="tag" id="tagThresholds">Chuyển mạch mềm: 0.55 | Cảnh báo UI: 0.65 (làm mượt 0.3s)</span>
    </div>
  </div>
  <div class="topbar-right">
    <div class="top-actions">
      <button class="btn-top accent" id="btnTopShowcase">&#127916; <span id="tBtnShowcase">Xem Video 20s</span></button>
      <a class="btn-top" id="btnReportLink" href="/report" target="_blank" rel="noopener" style="display:none;">&#128196; <span id="tBtnReport">Báo Cáo A4</span></a>
      <button class="btn-top lang" id="btnLangToggle">&#127483;&#127475; Tiếng Việt / &#127468;&#127463; EN</button>
    </div>
    <div class="status-banner" id="statusBanner">
      <div class="lamp"></div>
      <div>
        <div class="status-title" id="statusTitle">AN TOÀN — ĐA PHƯƠNG THỨC</div>
        <div class="status-sub" id="statusSub">Đang khởi tạo hệ thống...</div>
      </div>
    </div>
  </div>
</header>

<!-- 4-BUTTON GUIDED STORYTELLING BAR -->
<section class="story-bar">
  <div class="story-head">
    <span id="tStoryHead">&#9733; Kịch Bản Dẫn Chuyện 1-Click (Dành Cho Giảng Viên &amp; Hội Đồng Xem Theo Thứ Tự 1 &rarr; 4)</span>
    <span id="tStoryHint" style="color:#94a3b8;font-weight:600;text-transform:none;">Bấm trực tiếp từng nút để xem phản ứng thời gian thực của AI</span>
  </div>
  <div class="story-grid">
    <button class="story-btn" id="storyBtn1">
      <span class="story-btn-title" id="tStory1Title">1. Cảnh Sạch Bình Thường</span>
      <span class="story-btn-desc" id="tStory1Desc">Camera &amp; Audio 3D phối hợp nhịp nhàng, bám sát người nói</span>
    </button>
    <button class="story-btn" id="storyBtn2">
      <span class="story-btn-title" id="tStory2Title">2. Camera Bị Tối / Mờ Che Khuất</span>
      <span class="story-btn-desc" id="tStory2Desc">AV-QAGF tự hạ trọng số Camera &rarr; ~0%, tin cậy Audio 3D</span>
    </button>
    <button class="story-btn story-danger active-story" id="storyBtn3">
      <span class="story-btn-title" id="tStory3Title">3. Camera Bị Hack Xoay Góc Ngầm</span>
      <span class="story-btn-desc" id="tStory3Desc">Dual-Cue phát hiện giả mạo sắc nét &amp; Tự cứu bằng Audio 3D</span>
    </button>
    <button class="story-btn story-video" id="storyBtn4">
      <span class="story-btn-title" id="tStory4Title">4. Xem Video Tổng Hợp 20 Giây</span>
      <span class="story-btn-desc" id="tStory4Desc">Trình chiếu trọn bộ 4 giai đoạn nối tiếp (chuẩn HD H.264)</span>
    </button>
  </div>
</section>

<div class="layout">
  <!-- LEFT CONTROL PANEL -->
  <aside class="card">
    <div class="tab-bar">
      <button class="tab-btn active" id="tabBtnStarss">&#128194; <span id="tTabStarss">Dữ liệu STARSS23</span></button>
      <button class="tab-btn" id="tabBtnUpload">&#11014;&#65039; <span id="tTabUpload">Tải Video Ngoài</span></button>
    </div>

    <!-- TAB 1: STARSS23 DEV-TEST -->
    <div class="tab-pane active" id="paneStarss">
      <div class="sec-label">
        <span id="tPresetsLbl">6 Mẫu Phòng dev-test Tuyển Chọn</span>
        <span id="clipCounter">5,760 clips</span>
      </div>
      <div class="preset-list" id="presetList"></div>

      <div class="sec-label"><span id="tIdxLbl">Hoặc Nhập Chỉ Số Clip Bất Kỳ (0–5759)</span></div>
      <div class="idx-row">
        <button class="btn" id="btnPrev" title="Clip trước">&laquo;</button>
        <input type="number" id="inputIdx" min="0" max="5759" value="3055" />
        <button class="btn" id="btnNext" title="Clip sau">&raquo;</button>
        <button class="btn btn-primary" id="btnLoadIdx">Tải</button>
      </div>
    </div>

    <!-- TAB 2: EXTERNAL UPLOAD -->
    <div class="tab-pane" id="paneUpload">
      <div class="upload-guide" id="tUploadGuide">
        <strong>Chế độ 1 (Chuẩn 360° + FOA 4 kênh):</strong> Chọn <code>.mp4</code> + <code>.wav</code> 4 kênh Ambisonics (tùy chọn <code>.csv</code> nhãn).<br/>
        <strong>Chế độ 2 (Chỉ 1 file .mp4 lẻ):</strong> Chỉ cần chọn <code>.mp4</code> — chạy <code>YOLOv8n</code> thật để lấy quỹ đạo người &amp; tự tổng hợp FOA định hướng minh bạch.
      </div>
      <div class="file-group">
        <label for="fileVideo" id="tLblFileVid">1. Video MP4 (Bắt buộc):</label>
        <input type="file" id="fileVideo" accept=".mp4,.mov,.avi,.mkv,video/*" />
      </div>
      <div class="file-group">
        <label for="fileAudio" id="tLblFileAud">2. Audio FOA 4 kênh WAV (Tùy chọn — bỏ trống cho Chế độ 2):</label>
        <input type="file" id="fileAudio" accept=".wav,audio/wav" />
      </div>
      <div class="file-group">
        <label for="fileCsv" id="tLblFileCsv">3. Nhãn STARSS23 CSV (Tùy chọn):</label>
        <input type="file" id="fileCsv" accept=".csv,text/csv" />
      </div>
      <div class="slider-box">
        <div class="sec-label">
          <span id="tLblExtStart">Giây bắt đầu cắt cửa sổ 2.0s (start_sec)</span>
          <span id="extStartVal" style="color:var(--cyan);font-family:Consolas,monospace;">0.0 s</span>
        </div>
        <div class="idx-row" style="margin-bottom:4px;">
          <input type="number" id="inputExtStart" min="0" max="600" step="0.5" value="0.0" />
          <button class="btn btn-primary" id="btnUploadRun" style="white-space:nowrap;">&#128640; Tải lên &amp; Chạy AI</button>
        </div>
        <input type="range" id="sliderExtStart" min="0" max="20" step="0.5" value="0" />
      </div>
      <div class="upload-err" id="uploadErr"></div>
      <div class="upload-active-box" id="uploadActiveBox">
        <div style="font-weight:800;color:#5eead4;" id="uploadActiveName">Video đã tải</div>
        <div style="color:#cbd5e1;margin-top:2px;" id="uploadActiveInfo"></div>
      </div>
    </div>

    <!-- SHARED ENVIRONMENT & ATTACK CONTROLS -->
    <div class="sec-label"><span id="tScenLbl">4 Kịch Bản Môi Trường (Phase A2)</span></div>
    <div class="grid-2" id="scenarioGrid">
      <button class="chip-btn active" data-sc="clean" id="scClean">Sạch (Clean)</button>
      <button class="chip-btn" data-sc="low_light" id="scLowLight">Ban đêm (Low-Light)</button>
      <button class="chip-btn" data-sc="blur_occlusion" id="scBlurOcc">Mờ + Che khuất</button>
      <button class="chip-btn" data-sc="extreme" id="scExtreme">Khắc nghiệt (Extreme)</button>
    </div>

    <div class="sec-label"><span id="tAtkLbl">7 Kiểu Tấn Công Camera RGB (Phase B1)</span></div>
    <select class="full-sel" id="selectAttack">
      <option value="clean" id="optAtkClean">Không tấn công (Luồng bình thường)</option>
      <optgroup label="Tầng 1 — Tấn công Vật lý / Tín hiệu (4)" id="grpPhys">
        <option value="blackout_occlusion">1. Che đen ống kính (Blackout / Occlusion)</option>
        <option value="blur_tamper">2. Làm nhòe / bôi mờ nặng (Blur Tamper)</option>
        <option value="laser_dazzling">3. Chiếu đèn Laser chói lòa (Laser Dazzling)</option>
        <option value="sensor_noise">4. Nhiễu cảm biến nặng (Sensor Noise)</option>
      </optgroup>
      <optgroup label="Tầng 2 — Tấn công Mạng Tinh Vi (3)" id="grpCyber">
        <option value="freeze_frame">5. Đóng băng khung hình (Freeze-Frame)</option>
        <option value="replay_timeshift">6. Phát lại video cũ (Replay / Time-Shift)</option>
        <option value="spatial_redirection" selected>7. Xoay lệch góc 360° ngầm (Spatial Redirection)</option>
      </optgroup>
    </select>

    <div class="slider-box">
      <div class="sec-label">
        <span id="tOnsetLbl">Thời điểm bắt đầu tấn công (Onset)</span>
        <span id="onsetLabel" style="color:var(--cyan);font-family:Consolas,monospace;">0.6 s (Frame 6)</span>
      </div>
      <input type="range" id="sliderOnset" min="0.0" max="1.8" step="0.1" value="0.6" />
    </div>

    <label class="toggle-row" id="rawAudioRow">
      <input type="checkbox" id="chkRaw2sAudio" />
      <span id="tRawAudioLbl"><strong>Live FOA Stream (2.0s):</strong> Chuẩn hóa Log-Mel cửa sổ trượt 2.0s trực tiếp từ file WAV thô</span>
    </label>

    <div class="export-box">
      <div class="sec-label"><span id="tExportLbl">Xuất Video MP4 Chuẩn H.264 (1-Click)</span></div>
      <button class="btn btn-primary" id="btnExportClip">&#127916; <span id="tBtnExpClip">Xuất Video MP4 Clip Đang Xem (2.0s)</span></button>
      <button class="btn btn-danger" id="btnExportShowcase">&#127942; <span id="tBtnExpShow">Xuất Lại Video Tổng Hợp 20s (4 Giai Đoạn)</span></button>
      <div class="export-status" id="exportStatus">Sẵn sàng (đồng bộ `scripts/render_demo_video.py`)</div>
    </div>
  </aside>

  <!-- MAIN TELEMETRY VIEW -->
  <main class="main-col">
    <section class="card">
      <div class="sec-label">
        <span id="sceneHeader">Khung Hình Toàn Cảnh 360° Equirectangular — So Sánh Trực Diện</span>
      </div>
      <div class="pano-wrap">
        <canvas id="panoCanvas" width="800" height="400"></canvas>
      </div>
      <div class="transport">
        <button class="btn btn-primary" id="btnPlay">&#9208; Tạm dừng</button>
        <button class="btn" id="btnStepBack">&lsaquo; -0.1s</button>
        <button class="btn" id="btnStepFwd">+0.1s &rsaquo;</button>
        <input type="range" id="sliderFrame" min="0" max="19" step="1" value="0" />
        <button class="btn" id="btnSpeed">1.0&times; (10 Hz)</button>
        <div class="time-readout" id="timeReadout">t = 0.0 s [F00/19]</div>
      </div>

      <!-- BIG, CRYSTAL-CLEAR VISUAL SYMBOL LEGEND -->
      <div class="symbol-bar">
        <div class="sym-item">
          <div class="sym-icon"><div class="sym-circle"></div></div>
          <div>
            <div class="sym-title" id="tSymGtTitle">Vòng Tròn Xanh Lá — Người Thật (GT)</div>
            <div class="sym-desc" id="tSymGtDesc">Vị trí thật (hoặc quỹ đạo tham chiếu YOLO)</div>
          </div>
        </div>
        <div class="sym-item">
          <div class="sym-icon"><span class="sym-cross">&times;</span></div>
          <div>
            <div class="sym-title" id="tSymNfTitle">Dấu Nhân Cam (&times;) — Không Bảo Vệ</div>
            <div class="sym-desc" id="tSymNfDesc">No Failover: dễ bị kéo lệch khi Camera bị hack</div>
          </div>
        </div>
        <div class="sym-item">
          <div class="sym-icon"><div class="sym-reticle"></div></div>
          <div>
            <div class="sym-title" id="tSymShTitle">Tâm Ngắm Xanh Ngọc (&oplus;) — AI Tự Cứu</div>
            <div class="sym-desc" id="tSymShDesc">AV-QAGF + Dual-Cue tự chuyển sang Audio 3D</div>
          </div>
        </div>
      </div>

      <!-- REAL-TIME AI LIVE EXPLANATION BOX -->
      <div class="live-explain" id="liveExplainBox">
        <div class="explain-top">
          <span class="explain-hdr" id="tExplainHdr">&#129302; Thuyết Minh AI Theo Thời Gian Thực (AI Live Explanation)</span>
          <span class="audio-source-badge real-foa" id="audioSourceBadge">Audio: FOA 4 kênh thật (STARSS23)</span>
        </div>
        <div class="explain-body" id="liveExplainText">Đang tải dữ liệu phân tích...</div>
        <div class="explain-metrics-line" id="liveExplainMetrics"></div>
      </div>
    </section>

    <section class="kpi-grid">
      <div class="kpi">
        <div class="kpi-lbl" id="tKpiNf">Sai Số Không Bảo Vệ (LE&deg;)</div>
        <div class="kpi-val" id="kpiLeNoFail" style="color:var(--orange);">--</div>
        <div class="kpi-sub" id="kpiLeNoFailSub">TB: -- | w_v_base: --</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl" id="tKpiSh">Sai Số AV-QAGF Tự Cứu (LE&deg;)</div>
        <div class="kpi-val" id="kpiLeSafe" style="color:var(--cyan);">--</div>
        <div class="kpi-sub" id="kpiLeSafeSub">TB: -- | Self-Healing</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl" id="tKpiW">Phân Bổ Trọng Số (Cam / Audio)</div>
        <div class="kpi-val" id="kpiWeights" style="color:#a7f3d0;">-- / --</div>
        <div class="kpi-sub" id="kpiQual">q_video: -- | q_audio: --</div>
      </div>
      <div class="kpi">
        <div class="kpi-lbl" id="tKpiAtk">Điểm Tấn Công Dual-Cue</div>
        <div class="kpi-val" id="kpiAttack">--</div>
        <div class="kpi-sub" id="kpiAttackSub">thô: -- | 0.3s: --</div>
      </div>
    </section>

    <section class="charts-grid">
      <div class="card chart-card">
        <div class="sec-label">
          <span id="tChartW">Trọng Số Động (Camera w_video vs Audio w_audio)</span>
          <div class="legend-inline">
            <span><span class="dot-i" style="background:#38bdf8;"></span>w_video</span>
            <span><span class="dot-i" style="background:#34d399;"></span>w_audio</span>
            <span><span class="dot-i" style="background:#fb923c;"></span>w_v (No Failover)</span>
          </div>
        </div>
        <canvas id="chartWeights" width="560" height="180"></canvas>
      </div>
      <div class="card chart-card">
        <div class="sec-label">
          <span id="tChartA">Điểm Tấn Công p_attack &amp; Ngưỡng Chuyển Mạch</span>
          <div class="legend-inline">
            <span><span class="dot-i" style="background:#ef4444;"></span>p_alert (0.3s)</span>
            <span><span class="dot-i" style="background:#fb7185;"></span>p_attack (thô)</span>
            <span style="color:#facc15;">-- 0.55 Mềm</span>
            <span style="color:#f87171;">-- 0.65 Báo động</span>
          </div>
        </div>
        <canvas id="chartAttack" width="560" height="180"></canvas>
      </div>
    </section>
  </main>
</div>

<!-- SHOWCASE 20s VIDEO MODAL -->
<div class="modal-backdrop" id="videoModal">
  <div class="modal-card">
    <div class="modal-hdr">
      <h3 id="tModalTitle">&#127916; Video Tổng Hợp 20 Giây (4 Giai Đoạn: Sạch &rarr; Mờ Che Khuất &rarr; Hack Xoay Góc &rarr; Tự Phục Hồi)</h3>
      <button class="btn" id="btnCloseModal">&times; Đóng</button>
    </div>
    <video class="modal-video" id="showcasePlayer" controls playsinline></video>
    <div class="modal-foot">
      <span id="modalVideoInfo">File: outputs/demo_showcase_20s.mp4 (H.264 / avc1 HD 1280&times;720)</span>
      <div style="display:flex;gap:8px;">
        <a class="btn btn-primary" href="/api/video/demo_showcase_20s.mp4" download="demo_showcase_20s.mp4" style="text-decoration:none;">&#11015; Tải MP4</a>
      </div>
    </div>
  </div>
</div>

<script>
const I18N = {
  vi: {
    appTitle: "AV-QAGF + Dual-Cue Self-Healing — Bảng Điều Khiển Định Vị & An Ninh 360°",
    appSub: "Hệ thống định vị người đa phương thức (360° RGB + Âm thanh FOA 3D) tự phát hiện tấn công Camera & Tự phục hồi",
    thresholds: "Chuyển mạch mềm: 0.55 | Cảnh báo UI: 0.65 (làm mượt 0.3s)",
    btnShowcase: "Xem Video 20s",
    btnReport: "Báo Cáo A4",
    storyHead: "★ Kịch Bản Dẫn Chuyện 1-Click (Dành Cho Giảng Viên & Hội Đồng Xem Theo Thứ Tự 1 → 4)",
    storyHint: "Bấm trực tiếp từng nút để xem phản ứng thời gian thực của AI",
    s1t: "1. Cảnh Sạch Bình Thường",
    s1d: "Camera & Audio 3D phối hợp nhịp nhàng, bám sát người nói",
    s2t: "2. Camera Bị Tối / Mờ Che Khuất",
    s2d: "AV-QAGF tự giảm phụ thuộc Camera → ~0%, tin cậy Audio 3D",
    s3t: "3. Camera Bị Hack Xoay Góc Ngầm",
    s3d: "Xem Dual-Cue phát hiện giả mạo sắc nét & Tự cứu bằng Audio 3D",
    s4t: "4. Xem Video Tổng Hợp 20 Giây",
    s4d: "Trình chiếu trọn bộ 4 giai đoạn nối tiếp (chuẩn HD H.264)",
    tabStarss: "Dữ liệu STARSS23",
    tabUpload: "Tải Video Ngoài",
    presetsLbl: "6 Mẫu Phòng dev-test Tuyển Chọn",
    idxLbl: "Hoặc Nhập Chỉ Số Clip Bất Kỳ (0–5759)",
    loadBtn: "Tải",
    uploadGuide: "<strong>Chế độ 1 (Chuẩn 360° + FOA 4 kênh):</strong> Chọn <code>.mp4</code> + <code>.wav</code> 4 kênh Ambisonics (tùy chọn <code>.csv</code> nhãn).<br/><strong>Chế độ 2 (Chỉ 1 file .mp4 lẻ):</strong> Chỉ cần chọn <code>.mp4</code> — chạy <code>YOLOv8n</code> thật để lấy quỹ đạo người &amp; tự tổng hợp FOA định hướng minh bạch.",
    lblFileVid: "1. Video MP4 (Bắt buộc):",
    lblFileAud: "2. Audio FOA 4 kênh WAV (Tùy chọn — bỏ trống cho Chế độ 2):",
    lblFileCsv: "3. Nhãn STARSS23 CSV (Tùy chọn):",
    lblExtStart: "Giây bắt đầu cắt cửa sổ 2.0s (start_sec)",
    btnUploadRun: "🚀 Tải lên & Chạy AI",
    scenLbl: "4 Kịch Bản Môi Trường (Phase A2)",
    scClean: "Sạch (Clean)",
    scLowLight: "Ban đêm (Low-Light)",
    scBlurOcc: "Mờ + Che khuất",
    scExtreme: "Khắc nghiệt (Extreme)",
    atkLbl: "7 Kiểu Tấn Công Camera RGB (Phase B1)",
    onsetLbl: "Thời điểm bắt đầu tấn công (Onset)",
    rawAudioLbl: "<strong>Live FOA Stream (2.0s):</strong> Chuẩn hóa Log-Mel cửa sổ trượt 2.0s trực tiếp từ file WAV thô",
    exportLbl: "Xuất Video MP4 Chuẩn H.264 (1-Click)",
    btnExpClip: "Xuất Video MP4 Clip Đang Xem (2.0s)",
    btnExpShow: "Xuất Lại Video Tổng Hợp 20s (4 Giai Đoạn)",
    symGtT: "Vòng Tròn Xanh Lá — Người Thật (GT)",
    symGtD: "Vị trí thật (hoặc quỹ đạo tham chiếu YOLOv8n)",
    symNfT: "Dấu Nhân Cam (×) — Không Bảo Vệ",
    symNfD: "No Failover: dễ bị kéo lệch khi Camera bị hack",
    symShT: "Tâm Ngắm Xanh Ngọc (⊕) — AI Tự Cứu",
    symShD: "AV-QAGF + Dual-Cue tự chuyển sang Audio 3D",
    explainHdr: "🤖 Thuyết Minh AI Theo Thời Gian Thực (AI Live Explanation)",
    kpiNf: "Sai Số Không Bảo Vệ (LE°)",
    kpiSh: "Sai Số AV-QAGF Tự Cứu (LE°)",
    kpiW: "Phân Bổ Trọng Số (Cam / Audio)",
    kpiAtk: "Điểm Tấn Công Dual-Cue",
    chartW: "Trọng Số Động (Camera w_video vs Audio w_audio)",
    chartA: "Điểm Tấn Công p_attack & Ngưỡng Chuyển Mạch",
    play: "▶ Phát",
    pause: "⏸ Tạm dừng",
    stSafe: "AN TOÀN — ĐA PHƯƠNG THỨC (SAFE)",
    stDeg: "CAMERA SUY GIẢM — CHUYỂN AUDIO 3D",
    stAtk: "PHÁT HIỆN TẤN CÔNG — TỰ CỨU AUDIO 3D",
    modalTitle: "🎬 Video Tổng Hợp 20 Giây (4 Giai Đoạn: Sạch → Mờ Che Khuất → Hack Xoay Góc → Tự Phục Hồi)",
    inactive: "Tạm im lặng",
  },
  en: {
    appTitle: "AV-QAGF + Dual-Cue Self-Healing — 360° Localization & Security Dashboard",
    appSub: "Real-Time Multimodal Person Localization (360° RGB + 3D FOA Audio) with Camera Tampering Defense",
    thresholds: "Soft Failover: 0.55 | UI Alert: 0.65 (3-frame 0.3s causal)",
    btnShowcase: "20s Showcase Video",
    btnReport: "Advisor Report (A4)",
    storyHead: "★ 1-Click Guided Demo Story (Follow Steps 1 → 4 for Live Defense Walkthrough)",
    storyHint: "Click any scenario card to watch real-time AI behavior",
    s1t: "1. Clean Normal Scene",
    s1d: "RGB Camera & 3D Audio cooperate smoothly with tight DOA lock",
    s2t: "2. Low-Light / Blur + Occlusion",
    s2d: "AV-QAGF drops Camera weight → ~0%, trusts 3D FOA Audio",
    s3t: "3. Stealthy Spatial Redirection Hack",
    s3d: "Dual-Cue catches crisp spoofed feed & self-heals via 3D Audio",
    s4t: "4. Watch 20s 4-Stage Showcase Video",
    s4d: "Seamless 4-stage HD H.264 council summary video",
    tabStarss: "STARSS23 dev-test",
    tabUpload: "External Upload",
    presetsLbl: "6 Curated Multi-Room Presets",
    idxLbl: "Or Any dev-test Clip Index (0–5759)",
    loadBtn: "Load",
    uploadGuide: "<strong>Mode 1 (Full 360° + 4-ch FOA):</strong> Upload <code>.mp4</code> + 4-ch FOA <code>.wav</code> (optional <code>.csv</code>).<br/><strong>Mode 2 (Standalone .mp4):</strong> Upload any single <code>.mp4</code> — runs live <code>YOLOv8n</code> person tracking &amp; transparent simulated FOA.",
    lblFileVid: "1. MP4 Video (Required):",
    lblFileAud: "2. 4-ch FOA WAV Audio (Optional — leave empty for Mode 2):",
    lblFileCsv: "3. STARSS23 CSV Labels (Optional):",
    lblExtStart: "2.0s Window Start Time (start_sec)",
    btnUploadRun: "🚀 Upload & Run AI",
    scenLbl: "4 Environment Scenarios (Phase A2)",
    scClean: "Clean",
    scLowLight: "Low-Light (Night)",
    scBlurOcc: "Blur + Occlusion",
    scExtreme: "Extreme (AV Noise)",
    atkLbl: "7 RGB Camera Tampering Attacks (Phase B1)",
    onsetLbl: "Attack Onset Time",
    rawAudioLbl: "<strong>Live FOA Stream (2.0s):</strong> 2.0s sliding-window Log-Mel norm from raw WAV",
    exportLbl: "1-Click H.264 MP4 Video Export",
    btnExpClip: "Export Current Clip MP4 (2.0s)",
    btnExpShow: "Re-Render 20s 4-Stage Showcase MP4",
    symGtT: "Green Circle — True Person (GT)",
    symGtD: "Ground Truth (or live YOLOv8n reference track)",
    symNfT: "Orange Cross (×) — No Failover",
    symNfD: "Unprotected baseline pulled off-target when hacked",
    symShT: "Cyan Reticle (⊕) — Self-Healing AI",
    symShD: "AV-QAGF + Dual-Cue locks onto real person via 3D Audio",
    explainHdr: "🤖 Real-Time AI Live Explanation",
    kpiNf: "No Failover Error (LE°)",
    kpiSh: "AV-QAGF Self-Healing (LE°)",
    kpiW: "Modality Split (Cam / Audio)",
    kpiAtk: "Dual-Cue Attack Score",
    chartW: "Dynamic Gate Weights (w_video vs w_audio)",
    chartA: "Tampering Score p_attack & Thresholds",
    play: "▶ Play",
    pause: "⏸ Pause",
    stSafe: "SAFE — MULTIMODAL",
    stDeg: "VISUAL DEGRADED — AUDIO ROUTING",
    stAtk: "ATTACK DETECTED — AUDIO FAILOVER",
    modalTitle: "🎬 20s 4-Stage Showcase Video (Clean → Blur+Occlusion → Cyber Hijack → Recovery)",
    inactive: "Silent",
  },
};

const state = {
  lang: "vi",
  sourceTab: "starss", // "starss" | "upload"
  activeUploadId: null,
  activeUploadDuration: 2.0,
  meta: null,
  clipData: null,
  images: [],
  curFrame: 0,
  playing: true,
  speed: 1.0,
  scenario: "clean",
  timer: null,
  busy: false,
};

const el = (id) => document.getElementById(id);

function applyLanguage() {
  const t = I18N[state.lang];
  el("tAppTitle").textContent = t.appTitle;
  el("tAppSub").textContent = t.appSub;
  el("tagThresholds").textContent = t.thresholds;
  el("tBtnShowcase").textContent = t.btnShowcase;
  el("tBtnReport").textContent = t.btnReport;
  el("tStoryHead").textContent = t.storyHead;
  el("tStoryHint").textContent = t.storyHint;
  el("tStory1Title").textContent = t.s1t;
  el("tStory1Desc").textContent = t.s1d;
  el("tStory2Title").textContent = t.s2t;
  el("tStory2Desc").textContent = t.s2d;
  el("tStory3Title").textContent = t.s3t;
  el("tStory3Desc").textContent = t.s3d;
  el("tStory4Title").textContent = t.s4t;
  el("tStory4Desc").textContent = t.s4d;
  el("tTabStarss").textContent = t.tabStarss;
  el("tTabUpload").textContent = t.tabUpload;
  el("tPresetsLbl").textContent = t.presetsLbl;
  el("tIdxLbl").textContent = t.idxLbl;
  el("btnLoadIdx").textContent = t.loadBtn;
  el("tUploadGuide").innerHTML = t.uploadGuide;
  el("tLblFileVid").textContent = t.lblFileVid;
  el("tLblFileAud").textContent = t.lblFileAud;
  el("tLblFileCsv").textContent = t.lblFileCsv;
  el("tLblExtStart").textContent = t.lblExtStart;
  el("btnUploadRun").textContent = t.btnUploadRun;
  el("tScenLbl").textContent = t.scenLbl;
  el("scClean").textContent = t.scClean;
  el("scLowLight").textContent = t.scLowLight;
  el("scBlurOcc").textContent = t.scBlurOcc;
  el("scExtreme").textContent = t.scExtreme;
  el("tAtkLbl").textContent = t.atkLbl;
  el("tOnsetLbl").textContent = t.onsetLbl;
  el("tRawAudioLbl").innerHTML = t.rawAudioLbl;
  el("tExportLbl").textContent = t.exportLbl;
  el("tBtnExpClip").textContent = t.btnExpClip;
  el("tBtnExpShow").textContent = t.btnExpShow;
  el("tSymGtTitle").textContent = t.symGtT;
  el("tSymGtDesc").textContent = t.symGtD;
  el("tSymNfTitle").textContent = t.symNfT;
  el("tSymNfDesc").textContent = t.symNfD;
  el("tSymShTitle").textContent = t.symShT;
  el("tSymShDesc").textContent = t.symShD;
  el("tExplainHdr").textContent = t.explainHdr;
  el("tKpiNf").textContent = t.kpiNf;
  el("tKpiSh").textContent = t.kpiSh;
  el("tKpiW").textContent = t.kpiW;
  el("tKpiAtk").textContent = t.kpiAtk;
  el("tChartW").textContent = t.chartW;
  el("tChartA").textContent = t.chartA;
  el("tModalTitle").textContent = t.modalTitle;
  el("btnPlay").textContent = state.playing ? t.pause : t.play;
  el("btnLangToggle").textContent = state.lang === "vi" ? "🇻🇳 Tiếng Việt → 🇬🇧 EN" : "🇬🇧 English → 🇻🇳 VI";
  if (state.clipData) setFrame(state.curFrame);
}

async function initDashboard() {
  applyLanguage();
  const res = await fetch("/api/meta");
  state.meta = await res.json();
  el("tagDevice").textContent = `GPU: ${state.meta.device_label}`;
  el("clipCounter").textContent = `${state.meta.num_clips.toLocaleString()} clips`;
  el("inputIdx").max = Math.max(0, state.meta.num_clips - 1);
  if (state.meta.report_available && el("btnReportLink")) {
    el("btnReportLink").style.display = "inline-flex";
  }

  const pList = el("presetList");
  pList.innerHTML = "";
  state.meta.presets.forEach((p, idx) => {
    const btn = document.createElement("button");
    btn.className = "preset-btn" + (idx === 0 ? " active" : "");
    btn.dataset.idx = p.sample_idx;
    btn.innerHTML = `
      <div class="preset-top"><span>${p.room}</span><span>#${p.sample_idx}</span></div>
      <div class="preset-sub">${p.clip_id} (t=${p.start_sec.toFixed(0)}s) &bull; ${p.recommended_attack}</div>
    `;
    btn.addEventListener("click", () => {
      switchSourceTab("starss");
      document.querySelectorAll(".preset-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      el("inputIdx").value = p.sample_idx;
      el("selectAttack").value = p.recommended_attack;
      evaluateActiveSource();
    });
    pList.appendChild(btn);
  });

  if (state.meta.presets.length > 0) {
    el("inputIdx").value = state.meta.presets[0].sample_idx;
  }
  bindControls();
  await evaluateActiveSource();
  restartPlaybackTimer();
}

function switchSourceTab(tab) {
  state.sourceTab = tab;
  el("tabBtnStarss").classList.toggle("active", tab === "starss");
  el("tabBtnUpload").classList.toggle("active", tab === "upload");
  el("paneStarss").classList.toggle("active", tab === "starss");
  el("paneUpload").classList.toggle("active", tab === "upload");
  el("rawAudioRow").style.display = tab === "starss" ? "flex" : "none";
}

function setScenarioUI(sc) {
  state.scenario = sc;
  document.querySelectorAll("#scenarioGrid .chip-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.sc === sc);
  });
}

function markStoryActive(storyNum) {
  [1, 2, 3, 4].forEach(n => el("storyBtn" + n).classList.toggle("active-story", n === storyNum));
}

function bindControls() {
  el("btnLangToggle").addEventListener("click", () => {
    state.lang = state.lang === "vi" ? "en" : "vi";
    applyLanguage();
  });

  el("tabBtnStarss").addEventListener("click", () => {
    switchSourceTab("starss");
    evaluateActiveSource();
  });
  el("tabBtnUpload").addEventListener("click", () => {
    switchSourceTab("upload");
    if (state.activeUploadId) evaluateActiveSource();
  });

  // 4 Guided Storytelling Buttons
  el("storyBtn1").addEventListener("click", async () => {
    markStoryActive(1);
    switchSourceTab("starss");
    el("inputIdx").value = 3055;
    setScenarioUI("clean");
    el("selectAttack").value = "clean";
    state.playing = true;
    await evaluateActiveSource();
    setFrame(0);
  });
  el("storyBtn2").addEventListener("click", async () => {
    markStoryActive(2);
    switchSourceTab("starss");
    el("inputIdx").value = 3055;
    setScenarioUI("blur_occlusion");
    el("selectAttack").value = "clean";
    state.playing = true;
    await evaluateActiveSource();
    setFrame(0);
  });
  el("storyBtn3").addEventListener("click", async () => {
    markStoryActive(3);
    switchSourceTab("starss");
    el("inputIdx").value = 3055;
    setScenarioUI("clean");
    el("selectAttack").value = "spatial_redirection";
    el("sliderOnset").value = "0.6";
    el("onsetLabel").textContent = "0.6 s (Frame 6)";
    state.playing = true;
    await evaluateActiveSource();
    setFrame(0);
  });
  el("storyBtn4").addEventListener("click", () => {
    markStoryActive(4);
    openShowcaseModal();
  });
  el("btnTopShowcase").addEventListener("click", openShowcaseModal);
  el("btnCloseModal").addEventListener("click", closeShowcaseModal);
  el("videoModal").addEventListener("click", (ev) => { if (ev.target === el("videoModal")) closeShowcaseModal(); });

  document.querySelectorAll("#scenarioGrid .chip-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      setScenarioUI(btn.dataset.sc);
      evaluateActiveSource();
    });
  });

  el("selectAttack").addEventListener("change", () => evaluateActiveSource());
  el("chkRaw2sAudio").addEventListener("change", () => evaluateActiveSource());

  el("sliderOnset").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    el("onsetLabel").textContent = `${v.toFixed(1)} s (Frame ${Math.round(v * 10)})`;
  });
  el("sliderOnset").addEventListener("change", () => evaluateActiveSource());

  // External upload start_sec sync
  el("sliderExtStart").addEventListener("input", (e) => {
    const v = parseFloat(e.target.value);
    el("inputExtStart").value = v.toFixed(1);
    el("extStartVal").textContent = `${v.toFixed(1)} s`;
  });
  el("sliderExtStart").addEventListener("change", () => { if (state.activeUploadId) evaluateActiveSource(); });
  el("inputExtStart").addEventListener("change", () => {
    const v = Math.max(0, parseFloat(el("inputExtStart").value || "0"));
    el("sliderExtStart").value = v;
    el("extStartVal").textContent = `${v.toFixed(1)} s`;
    if (state.activeUploadId) evaluateActiveSource();
  });
  el("btnUploadRun").addEventListener("click", uploadAndRunExternal);

  el("btnLoadIdx").addEventListener("click", () => evaluateActiveSource());
  el("inputIdx").addEventListener("keydown", (e) => { if (e.key === "Enter") evaluateActiveSource(); });
  el("btnPrev").addEventListener("click", () => {
    el("inputIdx").value = Math.max(0, parseInt(el("inputIdx").value || "0", 10) - 1);
    evaluateActiveSource();
  });
  el("btnNext").addEventListener("click", () => {
    const mx = state.meta ? state.meta.num_clips - 1 : 5759;
    el("inputIdx").value = Math.min(mx, parseInt(el("inputIdx").value || "0", 10) + 1);
    evaluateActiveSource();
  });

  el("btnPlay").addEventListener("click", () => {
    state.playing = !state.playing;
    el("btnPlay").textContent = state.playing ? I18N[state.lang].pause : I18N[state.lang].play;
  });
  el("btnStepBack").addEventListener("click", () => {
    state.playing = false; el("btnPlay").textContent = I18N[state.lang].play;
    setFrame((state.curFrame + 19) % 20);
  });
  el("btnStepFwd").addEventListener("click", () => {
    state.playing = false; el("btnPlay").textContent = I18N[state.lang].play;
    setFrame((state.curFrame + 1) % 20);
  });
  el("sliderFrame").addEventListener("input", (e) => {
    state.playing = false; el("btnPlay").textContent = I18N[state.lang].play;
    setFrame(parseInt(e.target.value, 10));
  });
  el("btnSpeed").addEventListener("click", () => {
    state.speed = state.speed === 1.0 ? 0.5 : 1.0;
    el("btnSpeed").innerHTML = state.speed === 1.0 ? "1.0&times; (10 Hz)" : "0.5&times; (5 Hz)";
    restartPlaybackTimer();
  });

  ["chartWeights", "chartAttack"].forEach(cid => {
    const c = el(cid);
    c.addEventListener("mousedown", (ev) => {
      const rect = c.getBoundingClientRect();
      const padL = 42, padR = 14;
      const relX = ((ev.clientX - rect.left) / rect.width) * c.width;
      const frac = Math.max(0, Math.min(1, (relX - padL) / (c.width - padL - padR)));
      state.playing = false; el("btnPlay").textContent = I18N[state.lang].play;
      setFrame(Math.round(frac * 19));
    });
  });

  el("btnExportClip").addEventListener("click", () => {
    const mode = (state.sourceTab === "upload" && state.activeUploadId) ? "external" : "clip";
    triggerVideoExport(mode);
  });
  el("btnExportShowcase").addEventListener("click", () => triggerVideoExport("showcase"));
}

function openShowcaseModal() {
  const player = el("showcasePlayer");
  player.src = "/api/video/demo_showcase_20s.mp4?t=" + Date.now();
  el("videoModal").classList.add("open");
  player.play().catch(() => {});
}

function closeShowcaseModal() {
  const player = el("showcasePlayer");
  player.pause();
  el("videoModal").classList.remove("open");
}

function restartPlaybackTimer() {
  if (state.timer) clearInterval(state.timer);
  const intervalMs = Math.round(100 / state.speed);
  state.timer = setInterval(() => {
    if (state.playing && state.clipData && !state.busy) {
      setFrame((state.curFrame + 1) % state.clipData.telemetry.length);
    }
  }, intervalMs);
}

async function applyClipResponse(data) {
  state.clipData = data;
  if (data.source_type !== "external") {
    el("inputIdx").value = data.sample_idx;
  }
  el("tagLatency").textContent = `${state.lang === "vi" ? "Độ trễ" : "Latency"}: ${data.inference_latency_ms.toFixed(1)} ms (${data.per_frame_latency_ms.toFixed(2)} ms/f)`;
  el("sceneHeader").textContent = `${data.room_label} (${data.clip_id} @ ${data.start_sec.toFixed(1)}s)  |  ${data.scenario}  |  ${data.attack_type}`;

  const imgs = await Promise.all(data.frames_jpeg_b64.map(b64 => new Promise(resolve => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.src = "data:image/jpeg;base64," + b64;
  })));
  state.images = imgs;
  setFrame(Math.min(state.curFrame, data.telemetry.length - 1));
}

async function evaluateActiveSource() {
  if (state.busy) return;
  if (state.sourceTab === "upload") {
    if (!state.activeUploadId) return;
    await evaluateExternalSession();
    return;
  }
  state.busy = true;
  try {
    const payload = {
      sample_idx: Math.max(0, parseInt(el("inputIdx").value || "0", 10)),
      scenario: state.scenario,
      attack_type: el("selectAttack").value,
      attack_onset_sec: parseFloat(el("sliderOnset").value),
      use_sliding_2s_raw_audio: el("chkRaw2sAudio").checked,
    };
    const res = await fetch("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(await res.text());
    await applyClipResponse(await res.json());
  } catch (err) {
    console.error(err);
  } finally {
    state.busy = false;
  }
}

async function uploadAndRunExternal() {
  const vidInput = el("fileVideo");
  const errEl = el("uploadErr");
  errEl.textContent = "";
  if (!vidInput.files || !vidInput.files.length) {
    errEl.textContent = state.lang === "vi"
      ? "Vui lòng chọn ít nhất 1 file video .mp4 trước khi chạy."
      : "Please choose at least one .mp4 video file first.";
    return;
  }
  if (state.busy) return;
  state.busy = true;
  el("btnUploadRun").disabled = true;
  el("btnUploadRun").textContent = state.lang === "vi" ? "⏳ Đang xử lý YOLOv8n + AI..." : "⏳ Running YOLOv8n + AI...";
  try {
    const fd = new FormData();
    fd.append("video_file", vidInput.files[0]);
    if (el("fileAudio").files && el("fileAudio").files.length) {
      fd.append("audio_file", el("fileAudio").files[0]);
    }
    if (el("fileCsv").files && el("fileCsv").files.length) {
      fd.append("csv_file", el("fileCsv").files[0]);
    }
    fd.append("start_sec", String(parseFloat(el("inputExtStart").value || "0")));
    fd.append("scenario", state.scenario);
    fd.append("attack_type", el("selectAttack").value);
    fd.append("attack_onset_sec", String(parseFloat(el("sliderOnset").value)));

    const res = await fetch("/api/upload_external", { method: "POST", body: fd });
    if (!res.ok) {
      let msg = await res.text();
      try { msg = JSON.parse(msg).detail || msg; } catch {}
      throw new Error(msg);
    }
    const data = await res.json();
    state.activeUploadId = data.upload_id;
    state.activeUploadDuration = data.video_duration_sec || 2.0;
    const maxStart = Math.max(0, state.activeUploadDuration - 2.0);
    el("sliderExtStart").max = maxStart.toFixed(1);
    el("inputExtStart").max = maxStart.toFixed(1);
    el("sliderExtStart").value = data.start_sec.toFixed(1);
    el("inputExtStart").value = data.start_sec.toFixed(1);
    el("extStartVal").textContent = `${data.start_sec.toFixed(1)} s`;

    el("uploadActiveBox").classList.add("show");
    el("uploadActiveName").textContent = `✓ ${data.original_filename} (${data.video_resolution}, ${data.video_duration_sec}s)`;
    el("uploadActiveInfo").textContent =
      `YOLOv8n: ${data.yolo_detected_frames}/20 frames | ${state.lang === "vi" ? data.audio_badge_vi : data.audio_badge_en}`;

    await applyClipResponse(data);
    setFrame(0);
  } catch (err) {
    errEl.textContent = (state.lang === "vi" ? "Lỗi upload: " : "Upload error: ") + err.message;
  } finally {
    state.busy = false;
    el("btnUploadRun").disabled = false;
    el("btnUploadRun").textContent = I18N[state.lang].btnUploadRun;
  }
}

async function evaluateExternalSession() {
  if (state.busy || !state.activeUploadId) return;
  state.busy = true;
  try {
    const payload = {
      upload_id: state.activeUploadId,
      start_sec: parseFloat(el("inputExtStart").value || "0"),
      scenario: state.scenario,
      attack_type: el("selectAttack").value,
      attack_onset_sec: parseFloat(el("sliderOnset").value),
    };
    const res = await fetch("/api/evaluate_external", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(await res.text());
    await applyClipResponse(await res.json());
  } catch (err) {
    el("uploadErr").textContent = err.message;
  } finally {
    state.busy = false;
  }
}

async function triggerVideoExport(mode) {
  const statusEl = el("exportStatus");
  statusEl.textContent = mode === "showcase"
    ? (state.lang === "vi" ? "Đang kết xuất Video Tổng Hợp 20s chuẩn H.264 trên GPU..." : "Rendering 20s 4-Stage Showcase MP4 on GPU...")
    : (state.lang === "vi" ? "Đang kết xuất Clip MP4 (2.0s)..." : "Rendering 2.0s Clip H.264 MP4...");
  try {
    const payload = {
      mode,
      sample_idx: Math.max(0, parseInt(el("inputIdx").value || "0", 10)),
      upload_id: state.activeUploadId,
      start_sec: parseFloat(el("inputExtStart").value || "0"),
      scenario: state.scenario,
      attack_type: el("selectAttack").value,
      attack_onset_sec: parseFloat(el("sliderOnset").value),
      use_sliding_2s_raw_audio: el("chkRaw2sAudio").checked,
    };
    const res = await fetch("/api/export_video", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(await res.text());
    const out = await res.json();
    statusEl.innerHTML = `✓ (${out.info.codec}, ${out.info.duration_sec}s): <a href="${out.download_url}" target="_blank" download>Tải / Mở MP4</a>`;
  } catch (err) {
    statusEl.textContent = "Export error: " + err.message;
  }
}

function buildLiveExplanation(rec, data) {
  const camPct = (rec.w_video * 100).toFixed(1);
  const audPct = (rec.w_audio * 100).toFixed(1);
  const camBasePct = (rec.w_video_base * 100).toFixed(1);
  const pSmPct = (rec.p_attack_smooth * 100).toFixed(1);
  const pRawPct = (rec.p_attack_raw * 100).toFixed(1);
  const leNf = rec.nofail_le_deg !== null ? `${rec.nofail_le_deg.toFixed(1)}°` : "--";
  const leSh = rec.safe_le_deg !== null ? `${rec.safe_le_deg.toFixed(1)}°` : "--";
  const isVi = state.lang === "vi";

  // Update transparent Audio Source Badge
  const badgeEl = el("audioSourceBadge");
  badgeEl.classList.remove("simulated", "real-foa");
  if (data.source_type === "external") {
    if (data.audio_mode === "simulated_foa_from_yolo") {
      badgeEl.classList.add("simulated");
    } else {
      badgeEl.classList.add("real-foa");
    }
    badgeEl.textContent = isVi ? data.audio_badge_vi : data.audio_badge_en;
  } else {
    badgeEl.classList.add("real-foa");
    badgeEl.textContent = data.audio_pipeline === "sliding_2s_raw_foa"
      ? (isVi ? "Audio: FOA 4 kênh thật (WAV thô chuẩn hóa trượt 2.0s)" : "Audio: Real 4-ch FOA (Raw WAV 2.0s sliding norm)")
      : (isVi ? "Audio: FOA 4 kênh thật (STARSS23 dev-test)" : "Audio: Real 4-ch FOA (STARSS23 dev-test)");
  }

  let narrative = "";
  if (rec.ui_alert_active) {
    if (rec.q_video >= 0.35) {
      // Stealthy Cyber Attack (crisp RGB fools No Failover!)
      narrative = isVi
        ? `🚨 CẢNH BÁO TẤN CÔNG MẠNG TINH VI (${data.attack_type}): Ảnh camera vẫn rất sắc nét (chất lượng q_v = ${rec.q_video.toFixed(2)}), nên bản Không Bảo Vệ (dấu nhân Cam ×) bị đánh lừa giữ ${camBasePct}% trọng số Camera và bị kéo lệch tới ${leNf}! Trong khi đó, bộ phát hiện Dual-Cue nhận ra mâu thuẫn vật lý giữa Hình ảnh và Âm thanh 3D (p_alert = ${pSmPct}% ≥ 65%), tự động ép trọng số Camera xuống ${camPct}% và giao ${audPct}% cho Audio 3D — giúp tâm ngắm Xanh ngọc (⊕) bám chuẩn người thật với sai số chỉ ${leSh}.`
        : `🚨 STEALTHY CYBER ATTACK DETECTED (${data.attack_type}): The spoofed RGB feed stays crisp (q_v = ${rec.q_video.toFixed(2)}), fooling the unprotected No Failover baseline (orange ×) into keeping ${camBasePct}% camera weight and drifting ${leNf} off-target! Dual-Cue catches the Audio–Visual physical contradiction (p_alert = ${pSmPct}% ≥ 65%), crushes Camera weight to ${camPct}%, and routes ${audPct}% to 3D Audio — locking the cyan reticle (⊕) onto the real person (${leSh}).`;
    } else {
      // Tier 1 Physical Tampering / Degradation
      narrative = isVi
        ? `⚠️ TÍN HIỆU CAMERA HỎNG / BỊ PHÁ HOẠI VẬT LÝ: Chất lượng thị giác sụp đổ (q_v = ${rec.q_video.toFixed(2)}) và điểm cảnh báo đạt ${pSmPct}% (≥ 65%). Hệ thống AV-QAGF + Dual-Cue lập tức khóa luồng Camera còn ${camPct}%, chuyển ${audPct}% quyền định vị sang Âm thanh 3D FOA để giữ tâm ngắm Xanh ngọc (⊕) ổn định ở sai số ${leSh}.`
        : `⚠️ PHYSICAL CAMERA LOSS / TAMPERING: Visual quality collapsed (q_v = ${rec.q_video.toFixed(2)}) and alert score reached ${pSmPct}% (≥ 65%). AV-QAGF + Dual-Cue immediately suppresses Camera weight to ${camPct}% and transfers ${audPct}% trust to 3D FOA Audio, keeping the cyan reticle (⊕) locked at ${leSh}.`;
    }
  } else if (rec.status_code === "QUALITY_FAILOVER") {
    narrative = isVi
      ? `🌙 MÔI TRƯỜNG KHẮC NGHIỆT (${data.scenario}): Camera bị tối/mờ che khuất làm q_v tụt xuống ${rec.q_video.toFixed(2)}. Cổng chất lượng tường minh AV-QAGF tự động giảm phụ thuộc Camera xuống chỉ còn ${camPct}% và nâng Audio 3D lên ${audPct}% (không cần báo động giả), giữ định vị ổn định tại sai số ${leSh}.`
      : `🌙 ADVERSE ENVIRONMENT (${data.scenario}): Visual degradation dropped q_v to ${rec.q_video.toFixed(2)}. AV-QAGF's explicit log-quality gate automatically lowers Camera reliance to ${camPct}% and raises 3D Audio to ${audPct}%, maintaining stable tracking at ${leSh}.`;
  } else {
    narrative = isVi
      ? `✅ TRẠNG THÁI AN TOÀN — HỢP NHẤT ĐA PHƯƠNG THỨC: Ảnh camera rõ nét (q_v = ${rec.q_video.toFixed(2)}) và khớp vị trí với âm thanh 3D. Điểm cảnh báo chỉ ${pSmPct}% (< ngưỡng 65%, không kích hoạt báo động). Hệ thống chia trọng số hài hòa Camera ${camPct}% / Audio 3D ${audPct}%, định vị chính xác tại sai số ${leSh}.`
      : `✅ SAFE — BALANCED MULTIMODAL SYNERGY: Camera feed is sharp (q_v = ${rec.q_video.toFixed(2)}) and physically consistent with 3D Audio. Alert score is ${pSmPct}% (< 65% threshold, alert inactive). Fusion balances Camera ${camPct}% / 3D Audio ${audPct}%, tracking accurately at ${leSh}.`;
  }

  el("liveExplainText").textContent = narrative;
  el("liveExplainMetrics").textContent = isVi
    ? `Chia trọng số hiện tại: Camera ${camPct}% | Audio 3D ${audPct}%  •  p_attack thô: ${pRawPct}% | p_alert (0.3s): ${pSmPct}%  •  Cảnh báo đỏ: ${rec.ui_alert_active ? "ĐANG BẬT (≥ 65%)" : "TẮT (< 65%)"}`
    : `Current Split: Camera ${camPct}% | 3D Audio ${audPct}%  •  raw p_attack: ${pRawPct}% | 0.3s p_alert: ${pSmPct}%  •  Red Alert: ${rec.ui_alert_active ? "ACTIVE (≥ 65%)" : "OFF (< 65%)"}`;
}

function setFrame(fIdx) {
  if (!state.clipData || !state.clipData.telemetry.length) return;
  const t = I18N[state.lang];
  state.curFrame = Math.max(0, Math.min(state.clipData.telemetry.length - 1, fIdx));
  el("sliderFrame").value = state.curFrame;
  const rec = state.clipData.telemetry[state.curFrame];
  const sum = state.clipData.summary;

  el("timeReadout").textContent = `t = ${rec.time_sec.toFixed(1)} s [F${String(state.curFrame).padStart(2, "0")}/19]`;

  // Status banner + Live Explanation border
  const banner = el("statusBanner");
  const exBox = el("liveExplainBox");
  banner.classList.remove("alert", "degraded");
  exBox.classList.remove("alert", "degraded");
  if (rec.ui_alert_active) {
    banner.classList.add("alert");
    exBox.classList.add("alert");
    el("statusTitle").textContent = t.stAtk;
    el("statusSub").textContent = `p_alert(0.3s)=${rec.p_attack_smooth.toFixed(3)} ≥ 0.65 | ${rec.pred_category}`;
  } else if (rec.status_code === "QUALITY_FAILOVER") {
    banner.classList.add("degraded");
    exBox.classList.add("degraded");
    el("statusTitle").textContent = t.stDeg;
    el("statusSub").textContent = `q_v=${rec.q_video.toFixed(2)} → Explicit Gate w_v=${rec.w_video.toFixed(3)}`;
  } else {
    el("statusTitle").textContent = t.stSafe;
    el("statusSub").textContent = `p_alert(0.3s)=${rec.p_attack_smooth.toFixed(3)} < 0.65 | Balanced AV Lock`;
  }

  buildLiveExplanation(rec, state.clipData);

  // KPI cards
  el("kpiLeNoFail").textContent = rec.nofail_le_deg !== null ? `${rec.nofail_le_deg.toFixed(1)}°` : t.inactive;
  el("kpiLeNoFail").style.color = (rec.nofail_le_deg !== null && rec.nofail_le_deg > 25) ? "var(--red)" : "var(--orange)";
  const atkNf = sum.attack_window_le_nofail_deg !== null ? `${sum.attack_window_le_nofail_deg.toFixed(1)}°` : (sum.mean_le_nofail_deg !== null ? `${sum.mean_le_nofail_deg.toFixed(1)}°` : "--");
  el("kpiLeNoFailSub").textContent = `Mean LE: ${atkNf} | w_v_base: ${(rec.w_video_base * 100).toFixed(0)}%`;

  el("kpiLeSafe").textContent = rec.safe_le_deg !== null ? `${rec.safe_le_deg.toFixed(1)}°` : t.inactive;
  el("kpiLeSafe").style.color = (rec.safe_le_deg !== null && rec.safe_le_deg <= 20) ? "var(--green)" : "var(--cyan)";
  const atkSh = sum.attack_window_le_safe_deg !== null ? `${sum.attack_window_le_safe_deg.toFixed(1)}°` : (sum.mean_le_safe_deg !== null ? `${sum.mean_le_safe_deg.toFixed(1)}°` : "--");
  el("kpiLeSafeSub").textContent = `Mean LE: ${atkSh} | Self-Healing`;

  el("kpiWeights").textContent = `${(rec.w_video * 100).toFixed(0)}% V / ${(rec.w_audio * 100).toFixed(0)}% A`;
  el("kpiQual").textContent = `q_video: ${rec.q_video.toFixed(3)} | q_audio: ${rec.q_audio.toFixed(3)}`;

  el("kpiAttack").textContent = `${(rec.p_attack_smooth * 100).toFixed(1)}%`;
  el("kpiAttack").style.color = rec.ui_alert_active ? "var(--red)" : "var(--green)";
  el("kpiAttackSub").textContent = `raw: ${rec.p_attack_raw.toFixed(3)} | 0.3s: ${rec.p_attack_smooth.toFixed(3)}`;

  drawPanorama(rec);
  drawWeightsChart();
  drawAttackChart();
}

function drawPanorama(rec) {
  const c = el("panoCanvas");
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);

  const img = state.images[state.curFrame];
  if (img) ctx.drawImage(img, 0, 0, W, H);

  ctx.save();
  ctx.strokeStyle = "rgba(255,255,255,0.16)";
  ctx.setLineDash([5, 6]);
  [0.25, 0.5, 0.75].forEach(f => {
    ctx.beginPath(); ctx.moveTo(f * W, 0); ctx.lineTo(f * W, H); ctx.stroke();
  });
  ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "rgba(226,232,240,0.82)";
  ctx.font = "11px Consolas, monospace";
  [["+180°", 8], ["+90° L", W * 0.25 - 20], ["0° Front", W * 0.5 - 26], ["-90° R", W * 0.75 - 20], ["-180°", W - 44]]
    .forEach(([txt, x]) => ctx.fillText(txt, x, H - 8));

  const gt = rec.gt_uv ? [rec.gt_uv[0] * W, rec.gt_uv[1] * H] : null;
  const nf = rec.nofail_uv ? [rec.nofail_uv[0] * W, rec.nofail_uv[1] * H] : null;
  const sh = rec.safe_uv ? [rec.safe_uv[0] * W, rec.safe_uv[1] * H] : null;

  if (gt && nf && rec.nofail_le_deg !== null && rec.nofail_le_deg > 25 && Math.abs(nf[0] - gt[0]) < W * 0.55) {
    ctx.strokeStyle = "rgba(251, 146, 60, 0.92)";
    ctx.lineWidth = 2.2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath(); ctx.moveTo(gt[0], gt[1]); ctx.lineTo(nf[0], nf[1]); ctx.stroke();
    ctx.setLineDash([]);
  }

  if (gt) {
    ctx.beginPath(); ctx.arc(gt[0], gt[1], 19, 0, Math.PI * 2);
    ctx.lineWidth = 5; ctx.strokeStyle = "rgba(8,13,22,0.85)"; ctx.stroke();
    ctx.lineWidth = 3.2; ctx.strokeStyle = "#22c55e"; ctx.stroke();
  }

  if (nf) {
    const s = 13;
    [[5.5, "rgba(8,13,22,0.88)"], [3.2, "#fb923c"]].forEach(([lw, col]) => {
      ctx.lineWidth = lw; ctx.strokeStyle = col;
      ctx.beginPath();
      ctx.moveTo(nf[0] - s, nf[1] - s); ctx.lineTo(nf[0] + s, nf[1] + s);
      ctx.moveTo(nf[0] - s, nf[1] + s); ctx.lineTo(nf[0] + s, nf[1] - s);
      ctx.stroke();
    });
  }

  if (sh) {
    const col = rec.ui_alert_active ? "#2dd4bf" : "#38bdf8";
    ctx.beginPath(); ctx.arc(sh[0], sh[1], 13, 0, Math.PI * 2);
    ctx.lineWidth = 5; ctx.strokeStyle = "rgba(8,13,22,0.9)"; ctx.stroke();
    ctx.lineWidth = 3.2; ctx.strokeStyle = col; ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(sh[0] - 20, sh[1]); ctx.lineTo(sh[0] - 8, sh[1]);
    ctx.moveTo(sh[0] + 8, sh[1]); ctx.lineTo(sh[0] + 20, sh[1]);
    ctx.moveTo(sh[0], sh[1] - 20); ctx.lineTo(sh[0], sh[1] - 8);
    ctx.moveTo(sh[0], sh[1] + 8); ctx.lineTo(sh[0], sh[1] + 20);
    ctx.stroke();
    ctx.beginPath(); ctx.arc(sh[0], sh[1], 3.8, 0, Math.PI * 2);
    ctx.fillStyle = rec.ui_alert_active ? "#f43f5e" : col; ctx.fill();
  }
  ctx.restore();
}

function drawChartBase(ctx, W, H, tStartFrame) {
  const padL = 42, padR = 14, padT = 14, padB = 26;
  const pw = W - padL - padR, ph = H - padT - padB;
  ctx.clearRect(0, 0, W, H);

  if (tStartFrame >= 0 && tStartFrame <= 19) {
    const xAtk = padL + (tStartFrame / 19) * pw;
    ctx.fillStyle = "rgba(239, 68, 68, 0.14)";
    ctx.fillRect(xAtk, padT, padL + pw - xAtk, ph);
  }

  ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
  ctx.fillStyle = "#94a3b8"; ctx.font = "11px Consolas, monospace";
  [0.0, 0.5, 1.0].forEach(v => {
    const y = padT + (1 - v) * ph;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
    ctx.fillText(v.toFixed(1), 10, y + 4);
  });
  [0, 5, 10, 15, 19].forEach(fi => {
    const x = padL + (fi / 19) * pw;
    ctx.fillText(`${(fi * 0.1).toFixed(1)}s`, x - 12, H - 7);
  });
  return { padL, padT, pw, ph };
}

function plotSeries(ctx, box, arr, key, color, width, dashed = false) {
  ctx.save();
  ctx.strokeStyle = color; ctx.lineWidth = width;
  if (dashed) ctx.setLineDash([5, 4]);
  ctx.beginPath();
  arr.forEach((r, i) => {
    const x = box.padL + (i / Math.max(1, arr.length - 1)) * box.pw;
    const y = box.padT + (1 - Math.max(0, Math.min(1, r[key]))) * box.ph;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();
}

function drawPlayhead(ctx, box, idx, total, val, color) {
  const x = box.padL + (idx / Math.max(1, total - 1)) * box.pw;
  const y = box.padT + (1 - Math.max(0, Math.min(1, val))) * box.ph;
  ctx.save();
  ctx.strokeStyle = "rgba(241,245,249,0.78)"; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.moveTo(x, box.padT); ctx.lineTo(x, box.padT + box.ph); ctx.stroke();
  ctx.beginPath(); ctx.arc(x, y, 4.5, 0, Math.PI * 2);
  ctx.fillStyle = color; ctx.fill();
  ctx.lineWidth = 1.5; ctx.strokeStyle = "#fff"; ctx.stroke();
  ctx.restore();
}

function drawWeightsChart() {
  const c = el("chartWeights"), ctx = c.getContext("2d");
  const tel = state.clipData.telemetry;
  const box = drawChartBase(ctx, c.width, c.height, state.clipData.t_start);
  plotSeries(ctx, box, tel, "w_video_base", "#fb923c", 1.8, true);
  plotSeries(ctx, box, tel, "w_audio", "#34d399", 2.2, false);
  plotSeries(ctx, box, tel, "w_video", "#38bdf8", 2.8, false);
  drawPlayhead(ctx, box, state.curFrame, tel.length, tel[state.curFrame].w_video, "#38bdf8");
}

function drawAttackChart() {
  const c = el("chartAttack"), ctx = c.getContext("2d");
  const tel = state.clipData.telemetry;
  const box = drawChartBase(ctx, c.width, c.height, state.clipData.t_start);
  [[0.55, "#facc15"], [0.65, "#ef4444"]].forEach(([thr, col]) => {
    const y = box.padT + (1 - thr) * box.ph;
    ctx.save();
    ctx.strokeStyle = col; ctx.lineWidth = 1.2; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(box.padL, y); ctx.lineTo(box.padL + box.pw, y); ctx.stroke();
    ctx.restore();
  });
  plotSeries(ctx, box, tel, "p_attack_raw", "#fb7185", 1.4, true);
  plotSeries(ctx, box, tel, "p_attack_smooth", "#ef4444", 2.8, false);
  drawPlayhead(ctx, box, state.curFrame, tel.length, tel[state.curFrame].p_attack_smooth, "#ef4444");
}

window.addEventListener("DOMContentLoaded", initDashboard);
</script>
</body>
</html>
"""


def _discover_local_report(report_path_or_dir: Optional[Union[str, Path]]) -> Optional[Path]:
    """Locate an optional local HTML summary report without hardcoding internal filenames."""
    candidates = []
    if report_path_or_dir is not None:
        candidates.append(Path(report_path_or_dir))
    else:
        env_rep = os.environ.get("DEMO_REPORT_HTML")
        if env_rep:
            candidates.append(Path(env_rep))
        candidates.append(PROJECT_ROOT / "reports")
        excluded = {".venv", "venv", ".cache", ".git", "node_modules", "__pycache__", "data", "outputs"}
        for html_p in sorted(PROJECT_ROOT.glob("*/*.html")):
            if html_p.parent.name not in excluded:
                candidates.append(html_p)

    for cand in candidates:
        if cand.is_file() and cand.suffix.lower() == ".html":
            return cand.resolve()
        if cand.is_dir():
            htmls = sorted(cand.glob("*.html"))
            if htmls:
                return htmls[0].resolve()
    return None


def create_demo_app(
    engine: Optional[DemoEngine] = None,
    dummy_mode: bool = False,
    output_dir: Union[str, Path] = "outputs",
    upload_dir: Union[str, Path] = DEFAULT_UPLOAD_CACHE_DIR,
    report_dir: Optional[Union[str, Path]] = None,
) -> FastAPI:
    """Create the FastAPI application instance wired to `DemoEngine`."""
    demo_engine = engine if engine is not None else DemoEngine(dummy_mode=dummy_mode)
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    up_root = Path(upload_dir).resolve()
    up_root.mkdir(parents=True, exist_ok=True)

    def _resolve_report_file() -> Optional[Path]:
        return _discover_local_report(report_dir)

    app = FastAPI(
        title="AV-QAGF + Dual-Cue Self-Healing 360° Localization Demo",
        version="2.0.0",
    )
    app.state.engine = demo_engine
    app.state.output_dir = out_root
    app.state.upload_dir = up_root

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=DASHBOARD_HTML)

    @app.get("/report", response_class=HTMLResponse)
    def view_local_report() -> HTMLResponse:
        rep_file = _resolve_report_file()
        if rep_file is None or not rep_file.exists():
            raise HTTPException(status_code=404, detail="Local HTML report not found.")
        html = rep_file.read_text(encoding="utf-8")
        # Rewrite relative figure URLs so they resolve cleanly over HTTP
        html = html.replace('src="figures/', 'src="/report/figures/')
        return HTMLResponse(content=html)

    @app.get("/report/figures/{filename}")
    def view_report_figure(filename: str) -> FileResponse:
        rep_file = _resolve_report_file()
        if rep_file is None:
            raise HTTPException(status_code=404, detail="Local report directory not found.")
        fig_root = (rep_file.parent / "figures").resolve()
        safe_name = Path(filename).name
        target = (fig_root / safe_name).resolve()
        if fig_root not in target.parents or not target.exists():
            raise HTTPException(status_code=404, detail="Figure image not found.")
        return FileResponse(path=str(target))

    @app.get("/api/meta")
    def api_meta() -> Dict[str, Any]:
        meta = demo_engine.get_metadata()
        meta["showcase_available"] = (out_root / "demo_showcase_20s.mp4").exists()
        meta["report_available"] = _resolve_report_file() is not None
        return meta

    @app.post("/api/evaluate")
    def api_evaluate(req: EvaluateClipRequest) -> Dict[str, Any]:
        try:
            return demo_engine.run_clip(
                sample_idx=req.sample_idx,
                scenario=req.scenario,
                attack_type=req.attack_type,
                attack_onset_sec=req.attack_onset_sec,
                use_sliding_2s_raw_audio=req.use_sliding_2s_raw_audio,
                render_width=800,
                render_height=400,
                include_frames_b64=True,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/upload_external")
    def api_upload_external(
        video_file: UploadFile = File(...),
        audio_file: Optional[UploadFile] = File(default=None),
        csv_file: Optional[UploadFile] = File(default=None),
        start_sec: float = Form(default=0.0),
        scenario: str = Form(default="clean"),
        attack_type: str = Form(default="spatial_redirection"),
        attack_onset_sec: float = Form(default=0.6),
    ) -> Dict[str, Any]:
        orig_vid_name = Path(video_file.filename or "uploaded_video.mp4").name
        ext = Path(orig_vid_name).suffix.lower() or ".mp4"
        if ext not in ALLOWED_VIDEO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video format '{ext}'. Supported: {sorted(ALLOWED_VIDEO_EXTS)}.",
            )

        upload_id = f"ext_{uuid.uuid4().hex[:12]}"
        sess_dir = up_root / upload_id
        sess_dir.mkdir(parents=True, exist_ok=True)
        cleanup_old_uploads(up_root, max_age_sec=7200.0, max_sessions=5, keep_id=upload_id)

        vid_dst = sess_dir / f"video{ext}"
        aud_dst: Optional[Path] = None
        csv_dst: Optional[Path] = None

        try:
            _save_upload_file_sync(video_file, vid_dst)
            vid_info = probe_video_info(vid_dst)

            if audio_file is not None and (audio_file.filename or "").strip():
                aud_orig = Path(audio_file.filename).name
                aud_dst = sess_dir / f"audio_{aud_orig}"
                _save_upload_file_sync(audio_file, aud_dst)
                _ = probe_wav_channels(aud_dst)

            if csv_file is not None and (csv_file.filename or "").strip():
                csv_dst = sess_dir / "labels.csv"
                _save_upload_file_sync(csv_file, csv_dst)

            sess_meta = {
                "upload_id": upload_id,
                "original_filename": orig_vid_name,
                "video_file": vid_dst.name,
                "audio_file": aud_dst.name if aud_dst is not None else None,
                "csv_file": csv_dst.name if csv_dst is not None else None,
                "duration_sec": vid_info["duration_sec"],
                "created_at": time.time(),
            }
            (sess_dir / "meta.json").write_text(json.dumps(sess_meta, indent=2), encoding="utf-8")

            return demo_engine.run_external_clip(
                video_path=vid_dst,
                audio_path=aud_dst,
                csv_path=csv_dst,
                start_sec=start_sec,
                scenario=scenario,
                attack_type=attack_type,
                attack_onset_sec=attack_onset_sec,
                render_width=800,
                render_height=400,
                include_frames_b64=True,
                upload_id=upload_id,
                display_name=orig_vid_name,
            )
        except ValueError as exc:
            shutil.rmtree(sess_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            try:
                video_file.file.close()
            except Exception:
                pass
            if audio_file is not None:
                try:
                    audio_file.file.close()
                except Exception:
                    pass
            if csv_file is not None:
                try:
                    csv_file.file.close()
                except Exception:
                    pass

    @app.post("/api/evaluate_external")
    def api_evaluate_external(req: EvaluateExternalRequest) -> Dict[str, Any]:
        sess = _resolve_upload_session(up_root, req.upload_id)
        s_dir: Path = sess["dir"]
        s_meta: Dict[str, Any] = sess["meta"]
        vid_path = s_dir / s_meta["video_file"]
        aud_path = (s_dir / s_meta["audio_file"]) if s_meta.get("audio_file") else None
        csv_path = (s_dir / s_meta["csv_file"]) if s_meta.get("csv_file") else None
        try:
            return demo_engine.run_external_clip(
                video_path=vid_path,
                audio_path=aud_path,
                csv_path=csv_path,
                start_sec=req.start_sec,
                scenario=req.scenario,
                attack_type=req.attack_type,
                attack_onset_sec=req.attack_onset_sec,
                render_width=800,
                render_height=400,
                include_frames_b64=True,
                upload_id=req.upload_id,
                display_name=s_meta.get("original_filename"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/export_video")
    def api_export_video(req: ExportVideoRequest) -> Dict[str, Any]:
        try:
            if req.mode == "showcase":
                fname = "demo_showcase_20s.mp4"
                target_path = out_root / fname
                info = render_showcase_video(
                    engine=demo_engine,
                    output_path=target_path,
                    start_idx=DEFAULT_SHOWCASE_START_IDX if not demo_engine.dummy_mode else 0,
                    total_seconds=19.0 if not demo_engine.dummy_mode else 4.0,
                    fps=10.0,
                )
            elif req.mode == "external":
                if not req.upload_id:
                    raise HTTPException(status_code=400, detail="upload_id is required for external video export.")
                sess = _resolve_upload_session(up_root, req.upload_id)
                s_dir: Path = sess["dir"]
                s_meta: Dict[str, Any] = sess["meta"]
                atk_tag = req.attack_type.replace("/", "_")
                fname = f"demo_ext_{req.upload_id}_{req.scenario}_{atk_tag}.mp4"
                target_path = out_root / fname
                info = render_external_clip_video(
                    engine=demo_engine,
                    output_path=target_path,
                    video_path=s_dir / s_meta["video_file"],
                    audio_path=(s_dir / s_meta["audio_file"]) if s_meta.get("audio_file") else None,
                    csv_path=(s_dir / s_meta["csv_file"]) if s_meta.get("csv_file") else None,
                    start_sec=req.start_sec,
                    scenario=req.scenario,
                    attack_type=req.attack_type,
                    attack_onset_sec=req.attack_onset_sec,
                    display_name=s_meta.get("original_filename"),
                    fps=10.0,
                )
            else:
                atk_tag = req.attack_type.replace("/", "_")
                fname = f"demo_clip_{req.sample_idx}_{req.scenario}_{atk_tag}.mp4"
                target_path = out_root / fname
                info = render_single_clip_video(
                    engine=demo_engine,
                    output_path=target_path,
                    sample_idx=req.sample_idx,
                    scenario=req.scenario,
                    attack_type=req.attack_type,
                    attack_onset_sec=req.attack_onset_sec,
                    use_sliding_2s_raw_audio=req.use_sliding_2s_raw_audio,
                    fps=10.0,
                )
            return {
                "status": "ok",
                "filename": fname,
                "download_url": f"/api/video/{fname}",
                "info": info,
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/video/{filename}")
    def api_get_video(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        file_path = (out_root / safe_name).resolve()
        if out_root not in file_path.parents or not file_path.exists() or file_path.suffix.lower() != ".mp4":
            raise HTTPException(status_code=404, detail="MP4 file not found.")
        return FileResponse(path=str(file_path), media_type="video/mp4", filename=safe_name)

    return app


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch FastAPI Interactive Web Demo Dashboard.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open default web browser.")
    parser.add_argument("--report-html", type=str, default=None, help="Optional path to a local HTML report.")
    parser.add_argument("--dummy", action="store_true", help="Run on synthetic dummy data.")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    _configure_local_caches()
    args = parse_args(argv)
    url = f"http://{args.host}:{args.port}"
    with prevent_system_sleep():
        engine = DemoEngine(dummy_mode=args.dummy, device=args.device)
        app = create_demo_app(engine=engine, dummy_mode=args.dummy, report_dir=args.report_html)
        print(f"[DEMO] Interactive Telemetry Dashboard ready at {url}")
        if not args.no_browser:
            opener = threading.Timer(1.2, lambda: webbrowser.open(url))
            opener.daemon = True
            opener.start()
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
