"""Blind perception helpers: contact sheets and zoom/diff comparisons from public RGB only.

This module NEVER reads simulator state, seeds, conditions, or ground truth.
It operates exclusively on saved public blind packets (640x360 PNGs + packet.json).
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageDraw

from .interface import CAMERA_ROLES, ObservationPacket


def decode_jpeg_rgb(encoded_b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(encoded_b64))).convert("RGB")


def _draw_grid(draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int, step: int = 80) -> None:
    for x in range(step, w, step):
        draw.line((x0 + x, y0, x0 + x, y0 + 6), fill="yellow")
        draw.text((x0 + x + 2, y0 + 6), str(x), fill="yellow", stroke_width=1, stroke_fill="black")
    for y in range(step, h, step):
        draw.line((x0, y0 + y, x0 + 6, y0 + y), fill="yellow")
        draw.text((x0 + 6, y0 + y + 2), str(y), fill="yellow", stroke_width=1, stroke_fill="black")


def analyze_public_views(packet_dir: Path) -> dict[str, Any]:
    """Compute strictly observation-only image statistics and Start-vs-Goal diff cues."""
    packet = json.loads((packet_dir / "packet.json").read_text())
    stats: dict[str, Any] = {"cameras": {}, "start_vs_goal_diff": {}, "current_vs_start_at_source": {}}
    for role in CAMERA_ROLES:
        cur = np.asarray(Image.open(packet_dir / f"current_{role}.png").convert("RGB"), dtype=np.int16)
        start = np.asarray(Image.open(packet_dir / f"start_{role}.png").convert("RGB"), dtype=np.int16)
        goal = np.asarray(Image.open(packet_dir / f"goal_{role}.png").convert("RGB"), dtype=np.int16)
        std = float(cur.std())
        ptp = int(np.ptp(cur[::8, ::8].mean(axis=2)))
        is_blank = ptp < 8 or std < 2.5
        stats["cameras"][role] = {
            "mean_rgb": [round(float(cur[:, :, c].mean()), 1) for c in range(3)],
            "std": round(std, 2),
            "ptp_luma": ptp,
            "appears_blank_or_obscured": bool(is_blank),
        }
        # Where the scene differs between Start and Goal (strictly public RGB!).
        diff_sg = np.abs(start - goal).mean(axis=2)
        # Positive brighten-at-start (grey PLA part on darker table at start, absent in goal).
        pos_sg = (start.mean(axis=2) - goal.mean(axis=2)) > 20
        neutral_s = np.ptp(start, axis=2) < 55
        # Ignore far top strip (background walls/arm) for tabletop side views.
        source_mask = pos_sg & neutral_s
        if role in ("left", "right"):
            source_mask[:120, :] = False
        ys, xs = np.nonzero(source_mask)
        if len(xs) >= 30:
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            # Compare current vs start and current vs goal on those exact public pixels.
            cur_err_start = np.abs(cur[ys, xs] - start[ys, xs]).mean(axis=1)
            cur_err_goal = np.abs(cur[ys, xs] - goal[ys, xs]).mean(axis=1)
            still_like_start = float(np.mean((cur_err_start < 28) & (cur_err_start + 10 < cur_err_goal)))
            now_like_goal = float(np.mean((cur_err_goal < 28) & (cur_err_goal + 10 < cur_err_start)))
            stats["start_vs_goal_diff"][role] = {
                "pixel_count": int(len(xs)),
                "bbox_xyxy": bbox,
                "mean_abs_diff_frame": round(float(diff_sg.mean()), 2),
            }
            stats["current_vs_start_at_source"][role] = {
                "still_like_start_frac": 0.0 if is_blank else round(still_like_start, 3),
                "now_like_goal_frac": 0.0 if is_blank else round(now_like_goal, 3),
                "camera_blank": bool(is_blank),
            }
        else:
            stats["start_vs_goal_diff"][role] = {
                "pixel_count": int(len(xs)),
                "bbox_xyxy": None,
                "mean_abs_diff_frame": round(float(diff_sg.mean()), 2),
            }
            stats["current_vs_start_at_source"][role] = {
                "still_like_start_frac": None,
                "now_like_goal_frac": None,
                "camera_blank": bool(is_blank),
            }
    stats["proprio_summary"] = {
        "step": packet["step"],
        "checkpoint": packet["checkpoint"],
        "gripper": round(float(packet["proprio"]["gripper"]), 4),
        "ee_pos": [round(float(v), 4) for v in packet["proprio"]["ee_pos"]],
        "palm_rise_m": packet["palm_rise_m"],
        "retry_count": packet["retry_count"],
        "reobserve_count": packet["reobserve_count"],
        "allowed_skills": packet["allowed_skills"],
    }
    return stats


def render_zoom_comparison(packet_dir: Path, out_path: Path | None = None) -> Path:
    """Create zoomed before/after crops around Start-vs-Goal source region + wrist jaw view."""
    stats = analyze_public_views(packet_dir)
    out = out_path or (packet_dir / "zoom_compare.png")
    tile_w, tile_h = 300, 220
    header_h = 40
    # 3 rows: left crop (start/cur/goal), right crop (start/cur/goal), wrist (full cur, jaw zoom, diff)
    canvas = Image.new("RGB", (tile_w * 3 + 24, tile_h * 3 + header_h + 72), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    ps = stats["proprio_summary"]
    draw.text(
        (10, 8),
        f"{packet_dir.name} | {ps['checkpoint']} step={ps['step']} grip={ps['gripper']:.3f} "
        f"rise={ps['palm_rise_m']} retries={ps['retry_count']} reobs={ps['reobserve_count']}",
        fill="white",
    )

    for row_idx, role in enumerate(("left", "right")):
        y0 = header_h + row_idx * (tile_h + 24)
        bbox = stats["start_vs_goal_diff"][role]["bbox_xyxy"]
        c_info = stats["current_vs_start_at_source"][role]
        draw.text(
            (10, y0),
            f"{role.upper()} zoom | blank={c_info['camera_blank']} "
            f"start_match={c_info['still_like_start_frac']} goal_match={c_info['now_like_goal_frac']} bbox={bbox}",
            fill="yellow",
        )
        for col_idx, prefix in enumerate(("start", "current", "goal")):
            im = Image.open(packet_dir / f"{prefix}_{role}.png").convert("RGB")
            if bbox is not None:
                cx = (bbox[0] + bbox[2]) // 2
                cy = (bbox[1] + bbox[3]) // 2
                half_w = max(90, (bbox[2] - bbox[0]) // 2 + 45)
                half_h = max(66, (bbox[3] - bbox[1]) // 2 + 35)
                x1 = max(0, min(im.width - 2 * half_w, cx - half_w))
                y1 = max(0, min(im.height - 2 * half_h, cy - half_h))
                x2 = min(im.width, x1 + 2 * half_w)
                y2 = min(im.height, y1 + 2 * half_h)
                crop = im.crop((x1, y1, x2, y2)).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            else:
                crop = im.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            px = 6 + col_idx * (tile_w + 6)
            py = y0 + 18
            canvas.paste(crop, (px, py))
            draw.text((px + 4, py + 4), f"{prefix}_{role}", fill="cyan", stroke_width=1, stroke_fill="black")

    # Row 2: Wrist full, wrist center/jaw zoom, and absolute Start-vs-Current diff in live side view.
    y0 = header_h + 2 * (tile_h + 24)
    w_info = stats["cameras"]["wrist"]
    draw.text(
        (10, y0),
        f"WRIST inspect | blank={w_info['appears_blank_or_obscured']} std={w_info['std']} | "
        f"L_std={stats['cameras']['left']['std']} R_std={stats['cameras']['right']['std']}",
        fill="yellow",
    )
    w_cur = Image.open(packet_dir / "current_wrist.png").convert("RGB")
    w_start = Image.open(packet_dir / "start_wrist.png").convert("RGB")
    w_goal = Image.open(packet_dir / "goal_wrist.png").convert("RGB")
    # Center + lower jaw region of wrist image (where held part & fingertips appear).
    w_jaw = w_cur.crop((140, 110, 500, 360)).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
    w_full = w_cur.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
    w_goal_full = w_goal.resize((tile_w, tile_h), Image.Resampling.BILINEAR)
    for col_idx, (label, img) in enumerate((
        ("current_wrist_full", w_full),
        ("current_wrist_jaw_zoom", w_jaw),
        ("goal_wrist_full", w_goal_full),
    )):
        px = 6 + col_idx * (tile_w + 6)
        py = y0 + 18
        canvas.paste(img, (px, py))
        draw.text((px + 4, py + 4), label, fill="cyan", stroke_width=1, stroke_fill="black")
    canvas.save(out)
    return out


def save_blind_packet(
    packet_dir: Path,
    packet: ObservationPacket,
    *,
    current_images: Mapping[str, str],
    goal_images: Mapping[str, str],
    start_images: Mapping[str, str],
) -> Path:
    """Persist strictly public RGB images, packet JSON, and a 3x3 visual contact sheet."""
    packet_dir.mkdir(parents=True, exist_ok=True)
    decoded: dict[str, dict[str, Image.Image]] = {"start": {}, "current": {}, "goal": {}}
    for prefix, source in (("start", start_images), ("current", current_images), ("goal", goal_images)):
        for role in CAMERA_ROLES:
            img = decode_jpeg_rgb(source[role])
            decoded[prefix][role] = img
            img.save(packet_dir / f"{prefix}_{role}.png")

    (packet_dir / "packet.json").write_text(
        json.dumps(packet.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )

    # Render compact 3x3 contact sheet: rows = (start, current, goal), cols = (wrist, left, right).
    tw, th = 320, 180
    header = 54
    row_label_h = 18
    sheet = Image.new("RGB", (tw * 3 + 16, header + (th + row_label_h) * 3 + 12), (20, 22, 26))
    draw = ImageDraw.Draw(sheet)
    p = packet.proprio
    draw.text(
        (8, 6),
        f"{packet.case_id} d{packet.decision_index} | {packet.checkpoint} | step={packet.step} | "
        f"allowed={','.join(packet.allowed_skills)}",
        fill="white",
    )
    draw.text(
        (8, 22),
        f"inst: {packet.instruction}",
        fill=(180, 230, 255),
    )
    draw.text(
        (8, 37),
        f"gripper={p['gripper']:.4f} | ee_pos={[round(x, 3) for x in p['ee_pos']]} | "
        f"palm_rise_m={packet.palm_rise_m} | retries={packet.retry_count} reobs={packet.reobserve_count}",
        fill=(255, 230, 150),
    )
    for r_idx, prefix in enumerate(("start", "current", "goal")):
        y0 = header + r_idx * (th + row_label_h)
        for c_idx, role in enumerate(CAMERA_ROLES):
            x0 = 4 + c_idx * (tw + 4)
            draw.text((x0 + 2, y0 + 2), f"{prefix.upper()} - {role}", fill="lightgray")
            thumb = decoded[prefix][role].resize((tw, th), Image.Resampling.BILINEAR)
            sheet.paste(thumb, (x0, y0 + row_label_h))
            _draw_grid(draw, x0, y0 + row_label_h, tw, th, step=80)
    sheet_path = packet_dir / "sheet.png"
    sheet.save(sheet_path)
    render_zoom_comparison(packet_dir)
    return sheet_path
