"""Standalone & Web-Callable H.264/AVC1 MP4 Demo Video Renderer (`outputs/demo_showcase_20s.mp4`).

Renders two synchronized telemetry video modes on real STARSS23 `dev-test` data & frozen audited
checkpoints (`checkpoints/A2_Full/best.pt` + `checkpoints/B1_Security/s42/dual_cue_seen.pt`):
    1. `showcase` (default, ~19s @ 10 FPS = 190 frames, 1280x720 HD):
       Seamless 4-stage council presentation sequence:
         - Stage 1 (0-4s):   Clean Multimodal Synergy (`w_v` high, accurate 360-deg tracking)
         - Stage 2 (4-9s):   Physical Degradation / Blur+Occlusion (`AV-QAGF` drops `w_v -> ~0.01`)
         - Stage 3 (9-15s):  Stealthy Cyber Attack — Spatial Redirection (`Dual-Cue` detects
                             Audio-Visual mismatch in ~100 ms, triggers red alert, forces `w_v -> 0`
                             while `No Failover` is pulled far off-target)
         - Stage 4 (15-19s): Clean Recovery (smooth return to balanced multimodal tracking)
    2. `clip` (2.0s @ 10 FPS, slow-motion / 5 FPS optional for single-clip web export):
       Exports any interactive Web Demo clip configuration (`scenario`, `attack_type`, `onset`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.demo.engine import (
    DEFAULT_SHOWCASE_START_IDX,
    DemoEngine,
)
from src.utils.power import prevent_system_sleep

CANVAS_W: int = 1280
CANVAS_H: int = 720


def _load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    candidates: List[str] = []
    if mono:
        candidates.extend(
            [
                "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
                "C:/Windows/Fonts/consola.ttf",
            ]
        )
    if bold:
        candidates.extend(
            [
                "C:/Windows/Fonts/segoeuib.ttf",
                "C:/Windows/Fonts/arialbd.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ]
        )
    else:
        candidates.extend(
            [
                "C:/Windows/Fonts/segoeui.ttf",
                "C:/Windows/Fonts/arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ]
        )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


class _FontPack:
    def __init__(self) -> None:
        self.title = _load_font(19, bold=True)
        self.subtitle = _load_font(13, bold=False)
        self.badge = _load_font(14, bold=True)
        self.badge_sub = _load_font(11, bold=False)
        self.card_hdr = _load_font(13, bold=True)
        self.body = _load_font(13, bold=False)
        self.body_bold = _load_font(13, bold=True)
        self.metric_big = _load_font(17, bold=True, mono=True)
        self.mono = _load_font(12, bold=False, mono=True)
        self.mono_sm = _load_font(11, bold=False, mono=True)
        self.small = _load_font(11, bold=False)
        self.small_bold = _load_font(11, bold=True)


def _stage_metadata(stage: int, redirect_deg: float) -> Tuple[str, str]:
    if stage == 1:
        return (
            "STAGE 1/4 (0–4s): CLEAN MULTIMODAL SYNERGY",
            "360° RGB + 3D FOA Audio fused smoothly (high visual weight w_v, pinpoint DOA lock)",
        )
    if stage == 2:
        return (
            "STAGE 2/4 (4–9s): PHYSICAL DEGRADATION — BLUR + OCCLUSION",
            "Camera blurred/occluded -> AV-QAGF Quality Gate auto-suppresses w_v -> ~0.002 to trust Audio",
        )
    if stage == 3:
        return (
            f"STAGE 3/4 (9–15s): STEALTHY CYBER ATTACK — SPATIAL REDIRECTION ({redirect_deg:+.0f}°)",
            "Crisp spoofed panorama fools visual q_v -> Dual-Cue catches AV mismatch in ~100ms & forces w_v -> 0",
        )
    return (
        "STAGE 4/4 (15–19s): ATTACK TERMINATED — SELF-HEALING RECOVERY",
        "Cross-modal consistency restored -> smooth causal recovery to multimodal tracking",
    )


def _resolve_banner_style(
    rec: Dict[str, Any],
    is_showcase: bool,
) -> Tuple[str, str, Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
    """Determine status pill text & RGB colors strictly from model telemetry outputs."""
    alert_on = bool(rec["ui_alert_active"])
    q_v = float(rec["q_video"])
    w_v_base = float(rec["w_video_base"])
    w_v = float(rec["w_video"])
    stage = int(rec.get("stage", 0))

    # In Stage 2 environmental Blur+Occlusion, q_v collapses (~0.02) and AV-QAGF quality gate
    # itself already drops w_v_base -> ~0.002 before cyber failover.
    if is_showcase and stage == 2 and q_v < 0.15 and w_v_base < 0.08:
        return (
            "DEGRADED — QUALITY-GATED AUDIO",
            f"q_v={q_v:.2f} | AV-QAGF w_v={w_v_base:.3f} (Tier-1 Signal Loss)",
            (69, 26, 3),
            (245, 158, 11),
            (253, 230, 138),
        )

    if alert_on:
        tier_note = (
            f"CYBER AV MISMATCH | p_alert={rec['p_attack_smooth']:.2f} >= 0.65"
            if q_v >= 0.25
            else f"PHYSICAL TAMPER | p_alert={rec['p_attack_smooth']:.2f} >= 0.65"
        )
        return (
            "ATTACK DETECTED — AUDIO FAILOVER",
            tier_note,
            (115, 22, 28),
            (239, 68, 68),
            (254, 202, 202),
        )

    if w_v < 0.08:
        return (
            "VISUAL DEGRADED — AUDIO FAILOVER",
            f"q_v={q_v:.2f} -> Explicit Gate w_v={w_v:.3f}",
            (69, 26, 3),
            (245, 158, 11),
            (253, 230, 138),
        )

    return (
        "SAFE — MULTIMODAL FUSION",
        f"p_alert={rec['p_attack_smooth']:.2f} < 0.65 | Balanced AV Lock",
        (6, 78, 59),
        (16, 185, 129),
        (167, 243, 208),
    )


def _draw_panorama_overlays(
    draw: ImageDraw.ImageDraw,
    fonts: _FontPack,
    px0: int,
    py0: int,
    pw: int,
    ph: int,
    rec: Dict[str, Any],
    cur_sec: float,
    total_sec: float,
) -> None:
    # Subtle 360-deg equirectangular gridlines & azimuth ticks
    for frac, lbl in ((0.0, "+180°"), (0.25, "+90° L"), (0.5, "0° Front"), (0.75, "-90° R"), (1.0, "-180°")):
        gx = int(round(px0 + frac * (pw - 1)))
        if 0.0 < frac < 1.0:
            for yy in range(py0 + 28, py0 + ph - 20, 14):
                draw.line([(gx, yy), (gx, min(py0 + ph - 20, yy + 6))], fill=(255, 255, 255, 55), width=1)
        tx = max(px0 + 6, min(px0 + pw - 52, gx - 18))
        draw.text((tx, py0 + ph - 18), lbl, fill=(203, 213, 225), font=fonts.mono_sm)

    hy = py0 + ph // 2
    for xx in range(px0 + 10, px0 + pw - 10, 16):
        draw.line([(xx, hy), (min(px0 + pw - 10, xx + 7), hy)], fill=(255, 255, 255, 45), width=1)

    gt_xy: Optional[Tuple[int, int]] = None
    nf_xy: Optional[Tuple[int, int]] = None
    sh_xy: Optional[Tuple[int, int]] = None

    if rec.get("gt_uv") is not None:
        gu, gv = rec["gt_uv"]
        gt_xy = (int(round(px0 + gu * (pw - 1))), int(round(py0 + gv * (ph - 1))))
    if rec.get("nofail_uv") is not None:
        nu, nv = rec["nofail_uv"]
        nf_xy = (int(round(px0 + nu * (pw - 1))), int(round(py0 + nv * (ph - 1))))
    if rec.get("safe_uv") is not None:
        su, sv = rec["safe_uv"]
        sh_xy = (int(round(px0 + su * (pw - 1))), int(round(py0 + sv * (ph - 1))))

    # Draw hijack drift vector when No-Failover is pulled away from Ground Truth (> 25 deg)
    nf_err = rec.get("nofail_le_deg")
    if gt_xy is not None and nf_xy is not None and nf_err is not None and nf_err > 25.0:
        dx = nf_xy[0] - gt_xy[0]
        if abs(dx) < int(pw * 0.55):
            draw.line([gt_xy, nf_xy], fill=(249, 115, 22), width=2)

    # 1. Ground Truth: Lime green circle with dark contrast halo
    if gt_xy is not None:
        gx, gy = gt_xy
        r = 18
        draw.ellipse([gx - r - 1, gy - r - 1, gx + r + 1, gy + r + 1], outline=(10, 15, 25), width=5)
        draw.ellipse([gx - r, gy - r, gx + r, gy + r], outline=(34, 197, 94), width=3)

    # 2. No Failover: Orange 'X' cross
    if nf_xy is not None:
        nx, ny = nf_xy
        s = 12
        for w_line, col in ((5, (10, 15, 25)), (3, (249, 115, 22))):
            draw.line([(nx - s, ny - s), (nx + s, ny + s)], fill=col, width=w_line)
            draw.line([(nx - s, ny + s), (nx + s, ny - s)], fill=col, width=w_line)

    # 3. Proposed AV-QAGF + Dual-Cue Self-Healing: Cyan/Red tactical reticle
    if sh_xy is not None:
        sx, sy = sh_xy
        r_in = 12
        ret_col = (56, 189, 248) if not rec["ui_alert_active"] else (6, 249, 214)
        draw.ellipse([sx - r_in, sy - r_in, sx + r_in, sy + r_in], outline=(10, 15, 25), width=5)
        draw.ellipse([sx - r_in, sy - r_in, sx + r_in, sy + r_in], outline=ret_col, width=3)
        for d0, d1 in ((r_in - 3, r_in + 7),):
            draw.line([(sx - d1, sy), (sx - d0, sy)], fill=ret_col, width=3)
            draw.line([(sx + d0, sy), (sx + d1, sy)], fill=ret_col, width=3)
            draw.line([(sx, sy - d1), (sx, sy - d0)], fill=ret_col, width=3)
            draw.line([(sx, sy + d0), (sx, sy + d1)], fill=ret_col, width=3)
        draw.ellipse([sx - 3, sy - 3, sx + 3, sy + 3], fill=(244, 63, 94) if rec["ui_alert_active"] else ret_col)

    # Top-left HUD overlay inside panorama
    draw.rounded_rectangle([px0 + 10, py0 + 10, px0 + 306, py0 + 38], radius=6, fill=(11, 16, 27))
    qv_val = float(rec["q_video"])
    qv_tag = "Crisp RGB" if qv_val >= 0.65 else ("Degraded" if qv_val >= 0.15 else "Collapsed")
    draw.text(
        (px0 + 18, py0 + 16),
        f"t = {cur_sec:4.1f}s / {total_sec:.1f}s  |  q_v = {qv_val:.2f} ({qv_tag})",
        fill=(241, 245, 249),
        font=fonts.mono_sm,
    )

    # Top-right Legend overlay inside panorama
    lx0 = px0 + pw - 392
    draw.rounded_rectangle([lx0, py0 + 10, px0 + pw - 10, py0 + 38], radius=6, fill=(11, 16, 27))
    # GT icon
    draw.ellipse([lx0 + 12, py0 + 18, lx0 + 24, py0 + 30], outline=(34, 197, 94), width=2)
    draw.text((lx0 + 29, py0 + 16), "GT Person", fill=(226, 232, 240), font=fonts.small_bold)
    # No Failover icon
    cx1, cy1 = lx0 + 114, py0 + 24
    draw.line([(cx1 - 5, cy1 - 5), (cx1 + 5, cy1 + 5)], fill=(249, 115, 22), width=2)
    draw.line([(cx1 - 5, cy1 + 5), (cx1 + 5, cy1 - 5)], fill=(249, 115, 22), width=2)
    draw.text((lx0 + 124, py0 + 16), "No Failover", fill=(253, 186, 116), font=fonts.small_bold)
    # Self-Healing icon
    cx2, cy2 = lx0 + 220, py0 + 24
    draw.ellipse([cx2 - 6, cy2 - 6, cx2 + 6, cy2 + 6], outline=(56, 189, 248), width=2)
    draw.ellipse([cx2 - 2, cy2 - 2, cx2 + 2, cy2 + 2], fill=(56, 189, 248))
    draw.text((lx0 + 232, py0 + 16), "AV-QAGF Self-Healing", fill=(125, 211, 252), font=fonts.small_bold)


def _draw_comparison_panel(
    draw: ImageDraw.ImageDraw,
    fonts: _FontPack,
    rx0: int,
    ry0: int,
    rw: int,
    rh: int,
    records: Sequence[Dict[str, Any]],
    cur_idx: int,
    mean_latency_ms: float,
    room_label: str,
    clip_id: str,
    is_showcase: bool,
) -> None:
    rec = records[cur_idx]
    draw.rounded_rectangle(
        [rx0, ry0, rx0 + rw, ry0 + rh],
        radius=10,
        fill=(17, 24, 39),
        outline=(51, 65, 85),
        width=1,
    )

    draw.text((rx0 + 16, ry0 + 12), "LIVE COMPARISON & TELEMETRY", fill=(148, 163, 184), font=fonts.card_hdr)
    draw.text((rx0 + 16, ry0 + 30), f"{room_label}  ({clip_id})", fill=(226, 232, 240), font=fonts.small)

    # Table header
    ty = ry0 + 56
    draw.rounded_rectangle([rx0 + 14, ty, rx0 + rw - 14, ty + 28], radius=5, fill=(30, 41, 59))
    draw.text((rx0 + 22, ty + 6), "Metric (10 Hz)", fill=(203, 213, 225), font=fonts.small_bold)
    draw.text((rx0 + 168, ty + 6), "No Failover", fill=(251, 146, 60), font=fonts.small_bold)
    draw.text((rx0 + 284, ty + 6), "Self-Healing", fill=(56, 189, 248), font=fonts.small_bold)

    # Compute running stage mean LE
    cur_stage = int(rec.get("stage", 1))
    nf_stage_vals = [
        float(r["nofail_le_deg"])
        for r in records[: cur_idx + 1]
        if int(r.get("stage", 1)) == cur_stage and r.get("nofail_le_deg") is not None
    ]
    sh_stage_vals = [
        float(r["safe_le_deg"])
        for r in records[: cur_idx + 1]
        if int(r.get("stage", 1)) == cur_stage and r.get("safe_le_deg") is not None
    ]

    le_nf = rec.get("nofail_le_deg")
    le_sh = rec.get("safe_le_deg")
    le_nf_str = f"{le_nf:5.1f}°" if le_nf is not None else "  --  "
    le_sh_str = f"{le_sh:5.1f}°" if le_sh is not None else "  --  "
    st_nf_str = f"{np.mean(nf_stage_vals):5.1f}°" if nf_stage_vals else "  --  "
    st_sh_str = f"{np.mean(sh_stage_vals):5.1f}°" if sh_stage_vals else "  --  "

    rows = [
        ("Visual Gate w_v", f"{rec['w_video_base']:.3f}", f"{rec['w_video']:.3f}"),
        ("Audio Gate w_a", f"{rec['w_audio_base']:.3f}", f"{rec['w_audio']:.3f}"),
        ("Frame Error LE°", le_nf_str, le_sh_str),
        ("Stage Mean LE°", st_nf_str, st_sh_str),
    ]
    for r_i, (m_lbl, v_nf, v_sh) in enumerate(rows):
        yy = ty + 36 + r_i * 34
        if r_i % 2 == 1:
            draw.rounded_rectangle([rx0 + 14, yy - 3, rx0 + rw - 14, yy + 27], radius=4, fill=(23, 32, 50))
        draw.text((rx0 + 22, yy + 4), m_lbl, fill=(203, 213, 225), font=fonts.body)

        nf_bad = r_i >= 2 and le_nf is not None and le_nf > 25.0
        sh_good = r_i >= 2 and le_sh is not None and le_sh <= 20.0
        nf_col = (248, 113, 113) if nf_bad else (253, 186, 116)
        sh_col = (52, 211, 153) if sh_good else (125, 211, 252)

        draw.text((rx0 + 168, yy + 2), v_nf, fill=nf_col, font=fonts.metric_big if r_i >= 2 else fonts.mono)
        draw.text((rx0 + 284, yy + 2), v_sh, fill=sh_col, font=fonts.metric_big if r_i >= 2 else fonts.mono)

    # Dual-Cue Security & Causal Alert Calibration Box
    by = ty + 180
    draw.rounded_rectangle(
        [rx0 + 14, by, rx0 + rw - 14, by + 104],
        radius=7,
        fill=(11, 16, 27),
        outline=(51, 65, 85),
        width=1,
    )
    draw.text((rx0 + 24, by + 8), "DUAL-CUE SECURITY & CAUSAL ALERT", fill=(148, 163, 184), font=fonts.small_bold)
    draw.text(
        (rx0 + 24, by + 28),
        f"p_attack (raw): {rec['p_attack_raw']:.3f}   |   Soft Failover: 0.55",
        fill=(226, 232, 240),
        font=fonts.mono,
    )
    p_al_col = (248, 113, 113) if rec["ui_alert_active"] else (52, 211, 153)
    draw.text(
        (rx0 + 24, by + 49),
        f"p_alert (0.3s): {rec['p_attack_smooth']:.3f}   |   UI Alert tau : 0.65",
        fill=p_al_col,
        font=fonts.mono,
    )
    draw.text(
        (rx0 + 24, by + 72),
        f"Inference Latency: {mean_latency_ms:.2f} ms/frame  (RTX 4050 FP16)",
        fill=(148, 163, 184),
        font=fonts.mono_sm,
    )

    # 4-Stage Stepper Bar at bottom of right panel
    sy = ry0 + rh - 44
    if is_showcase:
        stages = [(1, "1. Clean"), (2, "2. Blur+Occ"), (3, "3. Cyber Atk"), (4, "4. Recovery")]
        sw = (rw - 40) // 4
        for idx_s, (st_num, st_lbl) in enumerate(stages):
            sx0 = rx0 + 14 + idx_s * (sw + 4)
            active = cur_stage == st_num
            fill_c = (
                (153, 27, 27)
                if (active and st_num == 3)
                else ((146, 64, 14) if (active and st_num == 2) else ((6, 95, 70) if active else (30, 41, 59)))
            )
            bdr_c = (
                (239, 68, 68)
                if (active and st_num == 3)
                else ((245, 158, 11) if (active and st_num == 2) else ((16, 185, 129) if active else (51, 65, 85)))
            )
            draw.rounded_rectangle([sx0, sy, sx0 + sw, sy + 28], radius=5, fill=fill_c, outline=bdr_c, width=1)
            draw.text((sx0 + 8, sy + 7), st_lbl, fill=(248, 250, 252) if active else (148, 163, 184), font=fonts.small_bold)


def _draw_telemetry_charts(
    draw: ImageDraw.ImageDraw,
    fonts: _FontPack,
    bx0: int,
    by0: int,
    bw: int,
    bh: int,
    records: Sequence[Dict[str, Any]],
    cur_idx: int,
    is_showcase: bool,
) -> None:
    draw.rounded_rectangle(
        [bx0, by0, bx0 + bw, by0 + bh],
        radius=10,
        fill=(17, 24, 39),
        outline=(51, 65, 85),
        width=1,
    )

    n_total = max(2, len(records))
    total_sec = (n_total - 1) * 0.1

    # Left Plot: Dynamic Modality Weights [w_v, w_a]
    lp_x0, lp_y0, lp_w, lp_h = bx0 + 54, by0 + 38, 540, bh - 66
    # Right Plot: Attack Probability p_attack (raw vs 0.3s causal smooth) & Thresholds
    rp_x0, rp_y0, rp_w, rp_h = bx0 + 668, by0 + 38, 546, bh - 66

    # Headers & clean external legends above each plot box (zero curve overlap)
    draw.text((lp_x0, by0 + 10), "DYNAMIC MODALITY WEIGHTS (10 Hz)", fill=(226, 232, 240), font=fonts.small_bold)
    draw.line([(lp_x0 + 236, by0 + 17), (lp_x0 + 254, by0 + 17)], fill=(56, 189, 248), width=3)
    draw.text((lp_x0 + 258, by0 + 10), "w_video", fill=(125, 211, 252), font=fonts.small)
    draw.line([(lp_x0 + 318, by0 + 17), (lp_x0 + 336, by0 + 17)], fill=(52, 211, 153), width=3)
    draw.text((lp_x0 + 340, by0 + 10), "w_audio", fill=(110, 231, 183), font=fonts.small)
    draw.line([(lp_x0 + 402, by0 + 17), (lp_x0 + 420, by0 + 17)], fill=(251, 146, 60), width=2)
    draw.text((lp_x0 + 424, by0 + 10), "w_v (No Failover)", fill=(253, 186, 116), font=fonts.small)

    draw.text((rp_x0, by0 + 10), "TAMPERING SCORE p_attack & THRESHOLDS", fill=(226, 232, 240), font=fonts.small_bold)
    draw.line([(rp_x0 + 266, by0 + 17), (rp_x0 + 284, by0 + 17)], fill=(239, 68, 68), width=3)
    draw.text((rp_x0 + 288, by0 + 10), "p_alert (0.3s)", fill=(252, 165, 165), font=fonts.small)
    draw.line([(rp_x0 + 378, by0 + 17), (rp_x0 + 394, by0 + 17)], fill=(251, 113, 133), width=1)
    draw.text((rp_x0 + 398, by0 + 10), "p_raw", fill=(253, 164, 175), font=fonts.small)
    draw.text((rp_x0 + 444, by0 + 10), "0.55 Soft | 0.65 Alert", fill=(250, 204, 21), font=fonts.small)

    for px, py, pw, ph in ((lp_x0, lp_y0, lp_w, lp_h), (rp_x0, rp_y0, rp_w, rp_h)):
        draw.rectangle([px, py, px + pw, py + ph], fill=(11, 16, 27), outline=(51, 65, 85), width=1)
        if is_showcase and total_sec >= 18.0:
            # Stage background bands: 4-9s (Blur+Occ), 9-15s (Cyber Redirection)
            x_4 = px + int(round((4.0 / total_sec) * pw))
            x_9 = px + int(round((9.0 / total_sec) * pw))
            x_15 = px + int(round((15.0 / total_sec) * pw))
            draw.rectangle([x_4, py + 1, x_9, py + ph - 1], fill=(38, 28, 12))
            draw.rectangle([x_9, py + 1, x_15, py + ph - 1], fill=(48, 16, 24))

        for y_val in (0.0, 0.5, 1.0):
            yy = int(round(py + (1.0 - y_val) * ph))
            draw.line([(px, yy), (px + pw, yy)], fill=(30, 41, 59), width=1)
            draw.text((px - 32, yy - 7), f"{y_val:.1f}", fill=(148, 163, 184), font=fonts.mono_sm)

        n_ticks = 5 if total_sec > 5.0 else 4
        for ti in range(n_ticks + 1):
            t_v = (total_sec * ti) / n_ticks
            xx = int(round(px + (ti / n_ticks) * pw))
            draw.line([(xx, py + ph), (xx, py + ph + 4)], fill=(100, 116, 139), width=1)
            draw.text((xx - 12, py + ph + 5), f"{t_v:.0f}s" if total_sec >= 10 else f"{t_v:.1f}s", fill=(148, 163, 184), font=fonts.mono_sm)

    # Threshold dashed lines on right plot (0.55 soft failover & 0.65 UI alert)
    for thr, col in ((0.55, (250, 204, 21)), (0.65, (239, 68, 68))):
        yy = int(round(rp_y0 + (1.0 - thr) * rp_h))
        for xx in range(rp_x0 + 2, rp_x0 + rp_w - 2, 12):
            draw.line([(xx, yy), (min(rp_x0 + rp_w - 2, xx + 6), yy)], fill=col, width=1)

    def _pts(px: int, py: int, pw: int, ph: int, key: str, upto: int) -> List[Tuple[int, int]]:
        pts: List[Tuple[int, int]] = []
        for i in range(upto + 1):
            x_i = int(round(px + (i / (n_total - 1)) * pw))
            val = max(0.0, min(1.0, float(records[i][key])))
            y_i = int(round(py + (1.0 - val) * ph))
            pts.append((x_i, y_i))
        return pts

    if cur_idx >= 1:
        draw.line(_pts(lp_x0, lp_y0, lp_w, lp_h, "w_video_base", cur_idx), fill=(251, 146, 60), width=2)
        draw.line(_pts(lp_x0, lp_y0, lp_w, lp_h, "w_audio", cur_idx), fill=(52, 211, 153), width=2)
        draw.line(_pts(lp_x0, lp_y0, lp_w, lp_h, "w_video", cur_idx), fill=(56, 189, 248), width=3)

        draw.line(_pts(rp_x0, rp_y0, rp_w, rp_h, "p_attack_raw", cur_idx), fill=(251, 113, 133), width=1)
        draw.line(_pts(rp_x0, rp_y0, rp_w, rp_h, "p_attack_smooth", cur_idx), fill=(239, 68, 68), width=3)

    # Playhead cursors & active dots
    for px, py, pw, ph, key, dot_col in (
        (lp_x0, lp_y0, lp_w, lp_h, "w_video", (56, 189, 248)),
        (rp_x0, rp_y0, rp_w, rp_h, "p_attack_smooth", (239, 68, 68)),
    ):
        cx = int(round(px + (cur_idx / (n_total - 1)) * pw))
        cy = int(round(py + (1.0 - max(0.0, min(1.0, float(records[cur_idx][key])))) * ph))
        draw.line([(cx, py), (cx, py + ph)], fill=(226, 232, 240), width=1)
        draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=dot_col, outline=(255, 255, 255), width=1)


def compose_dashboard_frame(
    pano_rgb: np.ndarray,
    records: Sequence[Dict[str, Any]],
    cur_idx: int,
    fonts: _FontPack,
    title_line: str,
    subtitle_line: str,
    room_label: str,
    clip_id: str,
    mean_latency_ms: float,
    is_showcase: bool = True,
) -> np.ndarray:
    """Compose a single `1280x720` RGB uint8 dashboard video frame with zero text overlap."""
    img = Image.new("RGB", (CANVAS_W, CANVAS_H), (11, 16, 27))
    draw = ImageDraw.Draw(img)
    rec = records[cur_idx]

    # 1. Top Header Bar
    draw.rounded_rectangle([18, 12, CANVAS_W - 18, 78], radius=10, fill=(17, 24, 39), outline=(51, 65, 85), width=1)
    draw.text((32, 18), title_line, fill=(248, 250, 252), font=fonts.title)
    draw.text((32, 46), subtitle_line, fill=(148, 163, 184), font=fonts.subtitle)

    # Dynamic Status Alert Pill (top-right)
    b_txt, b_sub, bg_c, bdr_c, fg_c = _resolve_banner_style(rec, is_showcase=is_showcase)
    bx0, by0, bx1, by1 = 846, 18, CANVAS_W - 28, 72
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=bg_c, outline=bdr_c, width=2)
    draw.ellipse([bx0 + 14, by0 + 13, bx0 + 26, by0 + 25], fill=bdr_c)
    draw.text((bx0 + 34, by0 + 8), b_txt, fill=fg_c, font=fonts.badge)
    draw.text((bx0 + 34, by0 + 30), b_sub, fill=(226, 232, 240), font=fonts.badge_sub)

    # 2. Upper-Left 360° Equirectangular Panorama (800 x 400 = exact 2:1)
    px0, py0, pw, ph = 18, 88, 804, 402
    draw.rounded_rectangle(
        [px0 - 2, py0 - 2, px0 + pw + 2, py0 + ph + 2],
        radius=8,
        fill=(17, 24, 39),
        outline=bdr_c if rec["ui_alert_active"] else (51, 65, 85),
        width=2 if rec["ui_alert_active"] else 1,
    )
    if pano_rgb.shape[1] != pw or pano_rgb.shape[0] != ph:
        pano_resized = cv2.resize(pano_rgb, (pw, ph), interpolation=cv2.INTER_AREA)
    else:
        pano_resized = pano_rgb
    img.paste(Image.fromarray(pano_resized), (px0, py0))

    total_sec = max(0.1, (len(records) - 1) * 0.1)
    _draw_panorama_overlays(
        draw=draw,
        fonts=fonts,
        px0=px0,
        py0=py0,
        pw=pw,
        ph=ph,
        rec=rec,
        cur_sec=float(rec["time_sec"]),
        total_sec=total_sec,
    )

    # 3. Upper-Right Comparison & Telemetry Card
    _draw_comparison_panel(
        draw=draw,
        fonts=fonts,
        rx0=834,
        ry0=88,
        rw=CANVAS_W - 834 - 18,
        rh=402,
        records=records,
        cur_idx=cur_idx,
        mean_latency_ms=mean_latency_ms,
        room_label=room_label,
        clip_id=clip_id,
        is_showcase=is_showcase,
    )

    # 4. Bottom Synchronized Telemetry Plots
    _draw_telemetry_charts(
        draw=draw,
        fonts=fonts,
        bx0=18,
        by0=500,
        bw=CANVAS_W - 36,
        bh=208,
        records=records,
        cur_idx=cur_idx,
        is_showcase=is_showcase,
    )

    return np.asarray(img, dtype=np.uint8)


def write_h264_mp4(frames_rgb: Sequence[np.ndarray], output_path: Union[str, Path], fps: float = 10.0) -> Dict[str, Any]:
    """Encode RGB frames into a widely playable H.264 (`avc1`) MP4 container (with `mp4v` fallback)."""
    if not frames_rgb:
        raise ValueError("Cannot write an empty frame list to MP4.")

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(out_p.stem + "_tmp" + out_p.suffix)
    h, w, _ = frames_rgb[0].shape

    # Prefer Windows Media Foundation / native H.264 (`avc1`) for Chrome, Edge, WMP & PowerPoint
    attempts: List[Tuple[str, Optional[int]]] = [
        ("avc1", getattr(cv2, "CAP_MSMF", None)),
        ("avc1", None),
        ("H264", getattr(cv2, "CAP_MSMF", None)),
        ("mp4v", None),
    ]

    chosen_codec = "unknown"
    for fourcc_str, backend in attempts:
        if tmp_p.exists():
            tmp_p.unlink()
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = (
            cv2.VideoWriter(str(tmp_p), int(backend), fourcc, float(fps), (w, h))
            if backend is not None
            else cv2.VideoWriter(str(tmp_p), fourcc, float(fps), (w, h))
        )
        if not writer.isOpened():
            writer.release()
            continue
        for f_rgb in frames_rgb:
            writer.write(cv2.cvtColor(f_rgb, cv2.COLOR_RGB2BGR))
        writer.release()
        if tmp_p.exists() and tmp_p.stat().st_size > 2048:
            chosen_codec = fourcc_str
            break

    if not tmp_p.exists() or tmp_p.stat().st_size <= 1024:
        raise RuntimeError(f"Failed to encode MP4 video at '{out_p}'.")

    tmp_p.replace(out_p)
    file_size = int(out_p.stat().st_size)
    with out_p.open("rb") as f_mp4:
        head_bytes = f_mp4.read(65536)
        if file_size > 131072:
            f_mp4.seek(max(0, file_size - 131072))
            tail_bytes = f_mp4.read(131072)
        else:
            tail_bytes = b""
    is_avc1 = (b"avc1" in head_bytes) or (b"avc1" in tail_bytes)
    return {
        "output_path": str(out_p.resolve()),
        "num_frames": len(frames_rgb),
        "fps": float(fps),
        "duration_sec": round(len(frames_rgb) / float(fps), 2),
        "codec": "avc1" if is_avc1 else chosen_codec,
        "avc1_verified": bool(is_avc1),
        "size_bytes": file_size,
    }


def render_showcase_video(
    engine: DemoEngine,
    output_path: Union[str, Path] = "outputs/demo_showcase_20s.mp4",
    start_idx: Optional[int] = DEFAULT_SHOWCASE_START_IDX,
    total_seconds: float = 19.0,
    fps: float = 10.0,
    save_keyframes_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Render the complete 4-stage ~19-20s Showcase MP4 video."""
    timeline = engine.build_showcase_timeline(
        start_idx=start_idx,
        total_seconds=total_seconds,
        pano_width=804,
        pano_height=402,
    )
    fonts = _FontPack()
    records = timeline["records"]
    pano_list = timeline["frames_rgb"]
    redirect_deg = float(timeline["redirect_deg"])

    composed: List[np.ndarray] = []
    for idx_f, rec in enumerate(records):
        st_title, st_sub = _stage_metadata(int(rec["stage"]), redirect_deg=redirect_deg)
        frame = compose_dashboard_frame(
            pano_rgb=pano_list[idx_f],
            records=records,
            cur_idx=idx_f,
            fonts=fonts,
            title_line=st_title,
            subtitle_line=st_sub,
            room_label=timeline["room_label"],
            clip_id=timeline["clip_id"],
            mean_latency_ms=float(timeline["mean_frame_latency_ms"]),
            is_showcase=True,
        )
        composed.append(frame)

    if save_keyframes_dir is not None and composed:
        kf_dir = Path(save_keyframes_dir)
        kf_dir.mkdir(parents=True, exist_ok=True)
        n = len(composed)
        # Extract representative keyframes from Stages 1, 2, 3, and 4
        sample_points = [
            ("stage1_clean", min(n - 1, 20)),
            ("stage2_blur_occ", min(n - 1, 65)),
            ("stage3_cyber_redir", min(n - 1, 115)),
            ("stage4_recovery", min(n - 1, 175)),
        ]
        for tag, f_i in sample_points:
            Image.fromarray(composed[f_i]).save(kf_dir / f"{tag}_f{f_i:03d}.png")

    info = write_h264_mp4(composed, output_path=output_path, fps=fps)
    info["clip_id"] = timeline["clip_id"]
    info["room_label"] = timeline["room_label"]
    info["start_idx"] = timeline["start_idx"]
    return info


def render_single_clip_video(
    engine: DemoEngine,
    output_path: Union[str, Path],
    sample_idx: int = DEFAULT_SHOWCASE_START_IDX,
    scenario: str = "clean",
    attack_type: str = "spatial_redirection",
    attack_onset_sec: float = 0.6,
    use_sliding_2s_raw_audio: bool = False,
    fps: float = 10.0,
) -> Dict[str, Any]:
    """Render a 2.0s interactive Web Demo clip directly to an H.264 MP4 file."""
    clip_data = engine.run_clip(
        sample_idx=sample_idx,
        scenario=scenario,
        attack_type=attack_type,
        attack_onset_sec=attack_onset_sec,
        use_sliding_2s_raw_audio=use_sliding_2s_raw_audio,
        render_width=804,
        render_height=402,
        include_frames_b64=False,
    )
    fonts = _FontPack()
    pano_arr = clip_data["frames_rgb_uint8"]
    telemetry = clip_data["telemetry"]
    records: List[Dict[str, Any]] = []
    for t_rec in telemetry:
        records.append(
            {
                **t_rec,
                "stage": 0,
            }
        )

    atk_lbl = (
        "No Attack"
        if clip_data["attack_type"] == "clean"
        else f"{clip_data['attack_type']} @ t={clip_data['attack_onset_sec']:.1f}s"
    )
    title_line = f"AV-QAGF + DUAL-CUE TELEMETRY  |  Clip #{clip_data['sample_idx']}"
    sub_line = f"Scenario: {clip_data['scenario']}  |  Attack: {atk_lbl}  |  Audio: {clip_data['audio_pipeline']}"

    composed = [
        compose_dashboard_frame(
            pano_rgb=pano_arr[i],
            records=records,
            cur_idx=i,
            fonts=fonts,
            title_line=title_line,
            subtitle_line=sub_line,
            room_label=clip_data["room_label"],
            clip_id=clip_data["clip_id"],
            mean_latency_ms=float(clip_data["per_frame_latency_ms"]),
            is_showcase=False,
        )
        for i in range(len(records))
    ]
    info = write_h264_mp4(composed, output_path=output_path, fps=fps)
    info["sample_idx"] = clip_data["sample_idx"]
    info["clip_id"] = clip_data["clip_id"]
    return info


def render_external_clip_video(
    engine: DemoEngine,
    output_path: Union[str, Path],
    video_path: Union[str, Path],
    audio_path: Optional[Union[str, Path]] = None,
    csv_path: Optional[Union[str, Path]] = None,
    start_sec: float = 0.0,
    scenario: str = "clean",
    attack_type: str = "spatial_redirection",
    attack_onset_sec: float = 0.6,
    display_name: Optional[str] = None,
    fps: float = 10.0,
) -> Dict[str, Any]:
    """Render an externally uploaded 2.0s clip + telemetry overlay directly to an H.264 MP4 file."""
    clip_data = engine.run_external_clip(
        video_path=video_path,
        audio_path=audio_path,
        csv_path=csv_path,
        start_sec=start_sec,
        scenario=scenario,
        attack_type=attack_type,
        attack_onset_sec=attack_onset_sec,
        render_width=804,
        render_height=402,
        include_frames_b64=False,
        display_name=display_name,
    )
    fonts = _FontPack()
    pano_arr = clip_data["frames_rgb_uint8"]
    records = [{**t_rec, "stage": 0} for t_rec in clip_data["telemetry"]]
    atk_lbl = (
        "No Attack"
        if clip_data["attack_type"] == "clean"
        else f"{clip_data['attack_type']} @ t={clip_data['attack_onset_sec']:.1f}s"
    )
    title_line = f"AV-QAGF + DUAL-CUE EXTERNAL UPLOAD  |  {clip_data['original_filename']}"
    sub_line = f"Scenario: {clip_data['scenario']}  |  Attack: {atk_lbl}  |  {clip_data['audio_badge_en']}"

    composed = [
        compose_dashboard_frame(
            pano_rgb=pano_arr[i],
            records=records,
            cur_idx=i,
            fonts=fonts,
            title_line=title_line,
            subtitle_line=sub_line,
            room_label=clip_data["room_label"],
            clip_id=clip_data["clip_id"],
            mean_latency_ms=float(clip_data["per_frame_latency_ms"]),
            is_showcase=False,
        )
        for i in range(len(records))
    ]
    info = write_h264_mp4(composed, output_path=output_path, fps=fps)
    info["clip_id"] = clip_data["clip_id"]
    return info


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render H.264 MP4 Showcase (~20s 4-stage) or Single-Clip Demo Video."
    )
    parser.add_argument("--mode", choices=["showcase", "clip"], default="showcase")
    parser.add_argument("--output", type=str, default="outputs/demo_showcase_20s.mp4")
    parser.add_argument("--start-idx", type=int, default=DEFAULT_SHOWCASE_START_IDX)
    parser.add_argument("--duration-sec", type=float, default=19.0)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--scenario", type=str, default="clean")
    parser.add_argument("--attack-type", type=str, default="spatial_redirection")
    parser.add_argument("--attack-onset-sec", type=float, default=0.6)
    parser.add_argument("--sliding-2s-audio", action="store_true")
    parser.add_argument("--save-keyframes-dir", type=str, default=None)
    parser.add_argument("--dummy", action="store_true", help="Use synthetic tensors for offline testing.")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    with prevent_system_sleep():
        engine = DemoEngine(dummy_mode=args.dummy, device=args.device)
        if args.mode == "showcase":
            info = render_showcase_video(
                engine=engine,
                output_path=args.output,
                start_idx=args.start_idx,
                total_seconds=args.duration_sec,
                fps=args.fps,
                save_keyframes_dir=args.save_keyframes_dir,
            )
        else:
            info = render_single_clip_video(
                engine=engine,
                output_path=args.output,
                sample_idx=args.start_idx,
                scenario=args.scenario,
                attack_type=args.attack_type,
                attack_onset_sec=args.attack_onset_sec,
                use_sliding_2s_raw_audio=args.sliding_2s_audio,
                fps=args.fps,
            )
    print(
        f"[OK] Rendered {info['num_frames']} frames ({info['duration_sec']}s @ {info['fps']} FPS, "
        f"codec={info['codec']}, avc1={info['avc1_verified']}) -> {info['output_path']}"
    )
    return info


if __name__ == "__main__":
    main()
