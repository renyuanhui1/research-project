"""Replay-first Rerun 3D/2D visualization recorder & live UE 5.2 runner for two-stage DINOv2 visual servoing.

Captures a synchronized live flight in UE 5.2 / ProjectAirSim into a self-contained ``.rrd`` file showing:
1. 1st-person ``FrontCamera`` RGB with stage search gate, target lock point, and control status.
2. Live DINOv2 ViT-S/14 spatial similarity heatmap overlaid on the active foreground/window patches.
3. 3rd-person ``Chase`` camera RGB alongside ``FrontCamera`` depth (m) for unambiguous viewpoint comparison.
4. Stage-1 (whole-target) -> Stage-2 (damaged-part) template cards switching cleanly at transition range.
5. World ENU trajectory strips split by stage, Round-1 RGB-D point cloud, and range/similarity/control plots.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from common.paths import RUNS, project_path  # noqa: E402
from common.runtime import configure_client_log  # noqa: E402
from common.sensors import decode_image  # noqa: E402
from coordination.video_recorder import _put_pill  # noqa: E402
from coordination.visual_servo import (  # noqa: E402
    DEFAULT_DINO_WEIGHTS,
    DEFAULT_STATS_EPISODE,
    NativeWindDriver,
    SharedDinoMatcher,
    hold_dob_hover,
    run_dino_visual_servo,
)
from harbor.part_recheck import (  # noqa: E402
    DEFAULT_SELECTOR_MODEL,
    DEFAULT_SSH_HOST,
    DEFAULT_SSH_KEY,
    _await_task,
    _capture_rgbd,
    _fallback_whole_roi_around_part,
    _load_runtime_scene,
    _needs_sim_reset,
    _prepare_selected_template_async,
    _roi_reference_depth,
    _stage_drone_at_start,
    evaluate_capture_geometry,
    infer_scene_name,
    prepare_round1_template,
    ue_to_ned,
)
from perception.inspection_template import pixel_box  # noqa: E402
from visualization.rerun_replay import ned_to_enu, sanitize_depth_m, serve_rrd  # noqa: E402


VIEW_W = 960
VIEW_H = 540
HEATMAP_PANEL_ALPHA = 0.56
DEFAULT_MISSION = RUNS / "flight" / "20261207-gdino-center-priority-closed-loop" / "harbor_mission.json"
DEFAULT_ANTIDRIFT_RUN = RUNS / "flight" / "20261207-servo-antidrift-closed-loop"
DEFAULT_OUT_DIR = RUNS / "demo" / "20261207-rerun-servo-replay"

UE_EDITOR_WIN = r"D:\Program Files\Epic Games\UE_5.2\Engine\Binaries\Win64\UnrealEditor.exe"
UE_PROJECT_WIN = r"D:\Program Files\Epic Games\Project_5.2\project_520\project_520.uproject"


def _find_powershell() -> str:
    found = shutil.which("powershell.exe")
    if found:
        return found
    fallback = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    if Path(fallback).is_file():
        return fallback
    raise FileNotFoundError("powershell.exe not found in PATH or WindowsPowerShell fallback")


def _run_ps(script: str, *, timeout_s: float = 20.0) -> str:
    ps = _find_powershell()
    proc = subprocess.run(
        [ps, "-NonInteractive", "-NoProfile", "-Command", script],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"PowerShell failed ({proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout.strip()


def list_windows_ue_processes() -> list[dict[str, Any]]:
    """Return active Windows UnrealEditor processes via a bounded PowerShell check."""
    out = _run_ps(
        "Get-Process -Name 'UnrealEditor*' -ErrorAction SilentlyContinue | "
        "Select-Object Id, ProcessName, StartTime | ConvertTo-Json -Compress",
        timeout_s=15.0,
    )
    if not out:
        return []
    parsed = json.loads(out)
    return parsed if isinstance(parsed, list) else [parsed]


def launch_windows_ue(
    address: str,
    *,
    map_name: str = "CoastalHarbor",
    startup_timeout_s: float = 150.0,
) -> None:
    """Launch UE 5.2 in a detached Windows session and wait for ProjectAirSim NNG ports."""
    existing = list_windows_ue_processes()
    if existing:
        print(f"Windows UE already running: {[p.get('Id') for p in existing]}", flush=True)
    else:
        map_path = f"/Game/{map_name}/Maps/{map_name}"
        mouse = (
            "-ini:Input:[/Script/Engine.InputSettings]:bCaptureMouseOnLaunch=False,"
            "[/Script/Engine.InputSettings]:DefaultViewportMouseCaptureMode=NoCapture,"
            "[/Script/Engine.InputSettings]:DefaultViewportMouseLockMode=DoNotLock"
        )
        args = f'"{UE_PROJECT_WIN}" {map_path} -game -Windowed -ResX=1280 -ResY=720 {mouse}'
        _run_ps(
            f"Start-Process -FilePath '{UE_EDITOR_WIN}' -ArgumentList '{args}'",
            timeout_s=20.0,
        )
    deadline = time.monotonic() + float(startup_timeout_s)
    while time.monotonic() < deadline:
        ready = True
        for port in (8989, 8990):
            try:
                with socket.create_connection((address, port), timeout=1.5):
                    pass
            except OSError:
                ready = False
                break
        if ready:
            return
        time.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for UE 5.2 ProjectAirSim ports on {address} after {startup_timeout_s}s")


def close_windows_ue() -> int:
    """Force-stop all Windows UnrealEditor processes and verify zero remain."""
    _run_ps(
        "Get-Process -Name 'UnrealEditor*' -ErrorAction SilentlyContinue | Stop-Process -Force",
        timeout_s=20.0,
    )
    time.sleep(1.5)
    remaining = list_windows_ue_processes()
    if remaining:
        raise RuntimeError(f"UnrealEditor still running after Stop-Process: {remaining}")
    return 0


def encode_jpeg(rgb: np.ndarray, *, quality: int = 86) -> bytes:
    """Encode a uint8 RGB array to JPEG bytes."""
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode(.jpg) failed")
    return buf.tobytes()


def norm_roi_to_xyxy(
    roi: list[float] | tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    """Convert normalized [x0, y0, x1, y1] ROI coordinates to pixel coordinates."""
    x0 = float(np.clip(roi[0], 0.0, 1.0)) * width
    y0 = float(np.clip(roi[1], 0.0, 1.0)) * height
    x1 = float(np.clip(roi[2], 0.0, 1.0)) * width
    y1 = float(np.clip(roi[3], 0.0, 1.0)) * height
    return x0, y0, max(x0 + 2.0, x1), max(y0 + 2.0, y1)


def _norm_roi_to_int_box(roi: list[float] | tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = norm_roi_to_xyxy(roi, width, height)
    ix0 = max(0, min(width - 2, int(round(x0))))
    iy0 = max(0, min(height - 2, int(round(y0))))
    ix1 = max(ix0 + 2, min(width, int(round(x1))))
    iy1 = max(iy0 + 2, min(height, int(round(y1))))
    return ix0, iy0, ix1, iy1


def _fit_panel_rgb(rgb: np.ndarray, box_w: int, box_h: int, bg_rgb: tuple[int, int, int] = (20, 24, 30)) -> np.ndarray:
    canvas = np.full((box_h, box_w, 3), bg_rgb, dtype=np.uint8)
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        return canvas
    scale = min(box_w / float(w), box_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
    ox = (box_w - nw) // 2
    oy = (box_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def make_template_card(
    *,
    stage: str,
    title: str,
    subtitle: str,
    round1_rgb: np.ndarray,
    whole_roi: list[float] | tuple[float, float, float, float] | None,
    part_roi: list[float] | tuple[float, float, float, float] | None = None,
    part_crop_rgb: np.ndarray | None = None,
    banner_rgb: tuple[int, int, int] | None = None,
    view_size: tuple[int, int] = (VIEW_W, VIEW_H),
) -> np.ndarray:
    """Render a side-by-side Stage-1 or Stage-2 template card in RGB uint8."""
    w, h = view_size
    card_bgr = np.full((h, w, 3), (22, 26, 32), dtype=np.uint8)
    header_h = 54
    footer_h = 44
    pad = 14
    panel_w = (w - pad * 3) // 2
    panel_h = h - header_h - footer_h - pad * 2

    if banner_rgb is None:
        banner_rgb = (24, 148, 196) if stage == "whole" else (214, 92, 34)
    banner_bgr = (banner_rgb[2], banner_rgb[1], banner_rgb[0])
    cv2.rectangle(card_bgr, (0, 0), (w, header_h), (16, 20, 26), -1)
    cv2.rectangle(card_bgr, (0, header_h - 4), (w, header_h), banner_bgr, -1)

    src_rgb = np.ascontiguousarray(round1_rgb, dtype=np.uint8)
    sh, sw = src_rgb.shape[:2]

    # Left panel: full Round-1 frame annotated with Stage-1 whole & Stage-2 damage boxes
    left_src = src_rgb.copy()
    if whole_roi is not None:
        wx0, wy0, wx1, wy1 = _norm_roi_to_int_box(whole_roi, sw, sh)
        cv2.rectangle(left_src, (wx0, wy0), (wx1, wy1), (0, 225, 255), max(3, sw // 320))
    if part_roi is not None:
        px0, py0, px1, py1 = _norm_roi_to_int_box(part_roi, sw, sh)
        cv2.rectangle(left_src, (px0, py0), (px1, py1), (255, 130, 30), max(3, sw // 320))
    left_panel = _fit_panel_rgb(left_src, panel_w, panel_h)
    card_bgr[header_h + pad : header_h + pad + panel_h, pad : pad + panel_w] = left_panel[:, :, ::-1]

    # Right panel: active zoomed template crop (Stage 1 whole crop vs Stage 2 damage part crop)
    focus_roi = part_roi if (stage != "whole" and part_roi is not None) else whole_roi
    if stage != "whole" and part_crop_rgb is not None:
        right_src = np.ascontiguousarray(part_crop_rgb, dtype=np.uint8)
    elif focus_roi is not None:
        fx0, fy0, fx1, fy1 = _norm_roi_to_int_box(focus_roi, sw, sh)
        right_src = src_rgb[fy0:fy1, fx0:fx1].copy()
    else:
        right_src = src_rgb
    right_panel = _fit_panel_rgb(right_src, panel_w, panel_h)
    rx = pad * 2 + panel_w
    card_bgr[header_h + pad : header_h + pad + panel_h, rx : rx + panel_w] = right_panel[:, :, ::-1]
    cv2.rectangle(card_bgr, (rx, header_h + pad), (rx + panel_w - 1, header_h + pad + panel_h - 1), banner_bgr, 2)

    stage_badge = "STAGE 1 全目标模板" if stage == "whole" else "STAGE 2 损伤部位模板"
    _put_pill(card_bgr, stage_badge, pad, 11, bg_bgr=banner_bgr, fg_bgr=(255, 255, 255), font_size=18)
    _put_pill(card_bgr, title, pad + 205, 11, bg_bgr=(30, 36, 46), fg_bgr=(240, 245, 252), font_size=18)
    _put_pill(card_bgr, "首轮远景全图与ROI标注", pad + 8, header_h + pad + 8, bg_bgr=(20, 26, 34), fg_bgr=(220, 236, 250), font_size=15)
    _put_pill(
        card_bgr,
        "当前激活DINOv2查询模板" if stage != "whole" else "粗定位全目标裁剪模板",
        rx + 8,
        header_h + pad + 8,
        bg_bgr=(20, 26, 34),
        fg_bgr=(255, 232, 196),
        font_size=15,
    )
    _put_pill(card_bgr, subtitle, pad, h - footer_h + 6, bg_bgr=(30, 34, 42), fg_bgr=(205, 215, 228), font_size=15)
    return card_bgr[:, :, ::-1].copy()


def _render_sim_heatmap(
    rgb_view: np.ndarray,
    sim_2d: np.ndarray | None,
    peak: float,
    overlay: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    h_v, w_v = rgb_view.shape[:2]
    if sim_2d is None or sim_2d.size == 0:
        out = (rgb_view.astype(np.float32) * 0.45).astype(np.uint8)
        bgr = out[:, :, ::-1].copy()
        _put_pill(bgr, "等待DINOv2相似度网格", 14, 14, bg_bgr=(38, 42, 50), fg_bgr=(240, 240, 240), font_size=18)
        return bgr[:, :, ::-1].copy(), {"valid_patches": 0, "grid": 0}

    sim = np.asarray(sim_2d, dtype=np.float32)
    valid_grid = sim > -0.99
    vmax = max(0.65, float(peak), float(sim[valid_grid].max()) if np.any(valid_grid) else 0.65)
    norm_grid = np.clip((sim - 0.0) / max(vmax, 1e-4), 0.0, 1.0)
    norm_u8 = np.round(norm_grid * 255.0).astype(np.uint8)
    heat_small_bgr = cv2.applyColorMap(norm_u8, cv2.COLORMAP_TURBO)
    heat_bgr = cv2.resize(heat_small_bgr, (w_v, h_v), interpolation=cv2.INTER_NEAREST)
    heat_rgb = heat_bgr[:, :, ::-1].astype(np.float32)

    valid_full = cv2.resize(valid_grid.astype(np.uint8), (w_v, h_v), interpolation=cv2.INTER_NEAREST) > 0
    base = rgb_view.astype(np.float32)
    blended = base * 0.28  # dim gated-out / background patches so the active search window stands out
    blended[valid_full] = (1.0 - HEATMAP_PANEL_ALPHA) * base[valid_full] + HEATMAP_PANEL_ALPHA * heat_rgb[valid_full]
    bgr = np.clip(blended, 0, 255).astype(np.uint8)[:, :, ::-1].copy()

    stage = str(overlay.get("tracking_stage", "whole"))
    stage_label = "Stage 2 · 部位局部响应" if stage == "part" else "Stage 1 · 全目标空间门控响应"
    badge_bgr = (180, 56, 210) if stage == "part" else (210, 145, 20)
    _put_pill(bgr, stage_label, 12, 12, bg_bgr=badge_bgr, fg_bgr=(255, 255, 255), font_size=17)
    _put_pill(
        bgr,
        f"Peak={peak:.3f} | 有效Patch={int(valid_grid.sum())}/{sim.size}",
        12,
        46,
        bg_bgr=(20, 24, 32),
        fg_bgr=(238, 244, 252),
        font_size=15,
    )
    return bgr[:, :, ::-1].copy(), {"valid_patches": int(valid_grid.sum()), "grid": int(sim.shape[0])}


def composite_template_pip(
    frame_rgb: np.ndarray,
    template_rgb: np.ndarray | None,
    *,
    stage: str,
    subtitle: str = "",
    just_switched: bool = False,
    corner: str = "top_right",
    pip_size: tuple[int, int] = (232, 184),
) -> np.ndarray:
    """Overlay the active Stage-1 or Stage-2 template crop as a Picture-in-Picture inset."""
    if template_rgb is None or template_rgb.size == 0:
        return frame_rgb

    valid_corners = ("top_right", "bottom_right", "top_left", "bottom_left")
    if corner not in valid_corners:
        raise ValueError(f"Unsupported pip corner {corner!r}; expected one of {valid_corners}")

    out_rgb = np.ascontiguousarray(frame_rgb, dtype=np.uint8).copy()
    fh, fw = out_rgb.shape[:2]
    margin = 14
    pw = max(120, min(int(pip_size[0]), fw - margin * 2))
    ph = max(104, min(int(pip_size[1]), fh - margin * 2))

    if corner == "top_right":
        x0, y0 = fw - pw - margin, margin
    elif corner == "bottom_right":
        x0, y0 = fw - pw - margin, fh - ph - margin
    elif corner == "top_left":
        x0, y0 = margin, margin
    else:
        x0, y0 = margin, fh - ph - margin

    if just_switched:
        border_rgb = (255, 215, 0)
        header_txt = "已切换 · 部位模板"
    elif stage == "part":
        border_rgb = (235, 95, 35)
        header_txt = "Stage 2 · 损伤部位模板"
    else:
        border_rgb = (0, 210, 255)
        header_txt = "Stage 1 · 全目标模板"

    header_h = 26
    footer_h = 22 if subtitle else 0
    body_h = max(32, ph - header_h - footer_h)

    card_bgr = np.full((ph, pw, 3), (28, 22, 18), dtype=np.uint8)
    fitted = _fit_panel_rgb(np.ascontiguousarray(template_rgb, dtype=np.uint8), pw - 6, body_h - 4, bg_rgb=(18, 22, 28))
    card_bgr[header_h + 2 : header_h + 2 + fitted.shape[0], 3 : 3 + fitted.shape[1]] = fitted[:, :, ::-1]

    border_bgr = (border_rgb[2], border_rgb[1], border_rgb[0])
    cv2.rectangle(card_bgr, (0, 0), (pw - 1, header_h), border_bgr, -1)
    cv2.rectangle(card_bgr, (0, 0), (pw - 1, ph - 1), border_bgr, 2)
    header_fg = (18, 22, 28) if just_switched else (255, 255, 255)
    _put_pill(card_bgr, header_txt, 6, 3, bg_bgr=border_bgr, fg_bgr=header_fg, font_size=14)
    if subtitle:
        _put_pill(card_bgr, subtitle, 6, ph - footer_h + 1, bg_bgr=(28, 22, 18), fg_bgr=(220, 228, 238), font_size=12)

    out_rgb[y0 : y0 + ph, x0 : x0 + pw] = card_bgr[:, :, ::-1]
    return out_rgb


def render_front_view(
    rgb: np.ndarray,
    overlay: dict[str, Any],
    *,
    view_size: tuple[int, int] = (VIEW_W, VIEW_H),
    active_template_rgb: np.ndarray | None = None,
    template_subtitle: str = "",
    just_switched: bool = False,
    pip_corner: str = "top_right",
) -> np.ndarray:
    """Render 1st-person FrontCamera view with HUD telemetry and active template PiP."""
    w_v, h_v = view_size
    rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
    front_rgb = rgb_u8 if rgb_u8.shape[:2] == (h_v, w_v) else cv2.resize(rgb_u8, (w_v, h_v), interpolation=cv2.INTER_AREA)

    stage = str(overlay.get("tracking_stage", "whole"))
    phase_cn = str(overlay.get("phase_cn", "视觉抵近"))
    step = int(overlay.get("step", 0))
    t_s = float(overlay.get("t_s", 0.0))
    peak = float(overlay.get("peak", 0.0))
    eff_d = overlay.get("eff_depth_m")
    if eff_d is None:
        eff_d = overlay.get("depth_m")
    raw_d = overlay.get("raw_depth_m")
    locked = bool(overlay.get("locked", False))
    hold_fwd = bool(overlay.get("standoff_hold", False))
    f = float(overlay.get("cmd_fwd", 0.0))
    r = float(overlay.get("cmd_right", 0.0))
    d_cmd = float(overlay.get("cmd_down", 0.0))
    yaw = float(overlay.get("cmd_yaw", 0.0))

    front_bgr = front_rgb[:, :, ::-1].copy()
    stage_cn = "STAGE 2 损伤部位" if stage == "part" else "STAGE 1 全目标"
    badge_bgr = (180, 56, 210) if stage == "part" else (210, 145, 20)
    if hold_fwd:
        stage_cn += " · 定距悬停"
    elif not locked:
        stage_cn += " · 失锁重捕"

    d_text = f"{float(eff_d):.1f}m" if eff_d is not None else "--"
    raw_text = f" (pt {float(raw_d):.1f}m)" if raw_d is not None else ""
    _put_pill(front_bgr, f"第1视角 FrontCamera | {stage_cn}", 12, 12, bg_bgr=badge_bgr, fg_bgr=(255, 255, 255), font_size=17)
    _put_pill(
        front_bgr,
        f"Step {step} | t={t_s:.1f}s | D={d_text}{raw_text} | Peak={peak:.3f} | {phase_cn}",
        12,
        46,
        bg_bgr=(18, 22, 28),
        fg_bgr=(240, 246, 252),
        font_size=15,
    )
    _put_pill(
        front_bgr,
        f"v=({f:+.2f}, {r:+.2f}, {d_cmd:+.2f}) m/s | yaw={yaw:+.2f} rad/s",
        12,
        h_v - 38,
        bg_bgr=(18, 22, 28),
        fg_bgr=(195, 228, 255),
        font_size=15,
    )
    front_vis_rgb = front_bgr[:, :, ::-1].copy()
    if active_template_rgb is not None:
        front_vis_rgb = composite_template_pip(
            front_vis_rgb,
            active_template_rgb,
            stage=stage,
            subtitle=template_subtitle,
            just_switched=just_switched,
            corner=pip_corner,
        )
    return front_vis_rgb


def render_dino_views(
    rgb: np.ndarray,
    sim_2d: np.ndarray | None,
    overlay: dict[str, Any],
    *,
    view_size: tuple[int, int] = (VIEW_W, VIEW_H),
    active_template_rgb: np.ndarray | None = None,
    template_subtitle: str = "",
    just_switched: bool = False,
    pip_corner: str = "top_right",
    render_front: bool = True,
) -> dict[str, Any]:
    """Build synchronized 1st-person FrontCamera view, DINO heatmap view, and 2D vector annotations."""
    w_v, h_v = view_size
    rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
    front_rgb = rgb_u8 if rgb_u8.shape[:2] == (h_v, w_v) else cv2.resize(rgb_u8, (w_v, h_v), interpolation=cv2.INTER_AREA)

    front_vis_rgb = (
        render_front_view(
            front_rgb,
            overlay,
            view_size=view_size,
            active_template_rgb=active_template_rgb,
            template_subtitle=template_subtitle,
            just_switched=just_switched,
            pip_corner=pip_corner,
        )
        if render_front
        else None
    )

    peak = float(overlay.get("peak", 0.0))
    heatmap_rgb, heat_meta = _render_sim_heatmap(front_rgb, sim_2d, peak, overlay)

    cx = float(overlay.get("cx", 0.0))
    cy = float(overlay.get("cy", 0.0))
    raw_cx = float(overlay.get("raw_cx", cx))
    raw_cy = float(overlay.get("raw_cy", cy))
    filtered_px = [float((cx + 1.0) * 0.5 * w_v), float((cy + 1.0) * 0.5 * h_v)]
    raw_px = [float((raw_cx + 1.0) * 0.5 * w_v), float((raw_cy + 1.0) * 0.5 * h_v)]

    search_roi = overlay.get("search_roi")
    search_box_xyxy = norm_roi_to_xyxy(search_roi, w_v, h_v) if search_roi is not None else None
    return {
        "front_rgb": front_vis_rgb,
        "heatmap_rgb": heatmap_rgb,
        "filtered_px": filtered_px,
        "raw_px": raw_px,
        "search_box_xyxy": search_box_xyxy,
        "heat_meta": heat_meta,
    }


def render_chase_view(chase_rgb: np.ndarray, overlay: dict[str, Any], *, view_size: tuple[int, int] = (VIEW_W, VIEW_H)) -> np.ndarray:
    """Render 3rd-person Chase Camera frame with compact synchronized telemetry banner."""
    w_v, h_v = view_size
    chase_u8 = np.ascontiguousarray(chase_rgb, dtype=np.uint8)
    resized = chase_u8 if chase_u8.shape[:2] == (h_v, w_v) else cv2.resize(chase_u8, (w_v, h_v), interpolation=cv2.INTER_AREA)
    bgr = resized[:, :, ::-1].copy()
    stage = str(overlay.get("tracking_stage", "whole"))
    step = int(overlay.get("step", 0))
    t_s = float(overlay.get("t_s", 0.0))
    alt_m = overlay.get("alt_m")
    eff_d = overlay.get("eff_depth_m") if overlay.get("eff_depth_m") is not None else overlay.get("depth_m")
    stage_cn = "STAGE 2 部位跟踪" if stage == "part" else "STAGE 1 全目标"
    badge_bgr = (180, 56, 210) if stage == "part" else (28, 128, 198)
    _put_pill(bgr, f"第3视角 Chase | {stage_cn}", 12, 12, bg_bgr=badge_bgr, fg_bgr=(255, 255, 255), font_size=17)
    alt_txt = f"{float(alt_m):.1f}m" if alt_m is not None else "--"
    d_txt = f"{float(eff_d):.1f}m" if eff_d is not None else "--"
    _put_pill(bgr, f"Step {step} | t={t_s:.1f}s | Alt={alt_txt} | D={d_txt}", 12, 46, bg_bgr=(18, 22, 28), fg_bgr=(240, 246, 252), font_size=15)
    return bgr[:, :, ::-1].copy()


def project_front_depth_cloud(
    *,
    rgb: np.ndarray,
    depth_arr: np.ndarray,
    cam_pos_ned: list[float] | np.ndarray,
    cam_rot: np.ndarray,
    fov_deg: float = 90.0,
    stride: int = 4,
    min_range_m: float = 2.0,
    max_range_m: float = 120.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project DepthPerspective + RGB from FrontCamera into ENU 3D points and RGB colors."""
    d = np.asarray(depth_arr, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    dh, dw = d.shape[:2]
    rgb_matched = cv2.resize(np.ascontiguousarray(rgb, dtype=np.uint8), (dw, dh), interpolation=cv2.INTER_AREA)

    s = max(1, int(stride))
    d_sub = d[::s, ::s]
    rgb_sub = rgb_matched[::s, ::s]
    uu = np.arange(0, dw, s, dtype=np.float32)
    vv = np.arange(0, dh, s, dtype=np.float32)
    grid_u, grid_v = np.meshgrid(uu, vv)

    fx = (dw * 0.5) / math.tan(math.radians(fov_deg) * 0.5)
    ray_y = (grid_u + 0.5 - dw * 0.5) / fx
    ray_z = (grid_v + 0.5 - dh * 0.5) / fx
    xc = d_sub / np.sqrt(1.0 + ray_y * ray_y + ray_z * ray_z)

    mask = np.isfinite(d_sub) & (d_sub >= float(min_range_m)) & (d_sub <= float(max_range_m))
    if not np.any(mask):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    pts_cam = np.stack([xc[mask], (ray_y * xc)[mask], (ray_z * xc)[mask]], axis=-1).astype(np.float64)
    cam_p = np.asarray(cam_pos_ned, dtype=np.float64)
    rot = np.asarray(cam_rot, dtype=np.float64)
    pts_ned = pts_cam @ rot.T + cam_p
    pts_enu = np.stack([pts_ned[:, 1], pts_ned[:, 0], -pts_ned[:, 2]], axis=-1).astype(np.float32)
    cols = rgb_sub[mask].astype(np.uint8)
    return pts_enu, cols


def build_servo_replay_blueprint(*, target_label: str = "Building_112") -> rrb.Blueprint:
    """Create a 2-row Rerun blueprint with PiP templates in 1st-person view and non-truncated curves."""
    front_view = rrb.Spatial2DView(
        name="1st-Person FrontCamera + DINOv2 + Template",
        origin="live/front_dino_overlay",
    )
    heat_view = rrb.Spatial2DView(name="DINOv2 Similarity Heatmap", origin="live/dino_heatmap")
    chase_and_depth = rrb.Tabs(
        rrb.Spatial2DView(name="3rd-Person Chase Camera", origin="live/chase_rgb"),
        rrb.Spatial2DView(name="FrontCamera Depth (m)", origin="live/depth_m"),
        rrb.Spatial2DView(name="Final Close-up", origin="templates/final_closeup"),
        active_tab=0,
        name="3rd-Person Chase & Depth",
    )
    top_row = rrb.Horizontal(front_view, heat_view, chase_and_depth, column_shares=[0.38, 0.31, 0.31])

    full_time_ranges = [
        rrb.VisibleTimeRange(
            timeline="time_s",
            start=rrb.TimeRangeBoundary.infinite(),
            end=rrb.TimeRangeBoundary.infinite(),
        ),
        rrb.VisibleTimeRange(
            timeline="step",
            start=rrb.TimeRangeBoundary.infinite(),
            end=rrb.TimeRangeBoundary.infinite(),
        ),
    ]
    world_view = rrb.Spatial3DView(name=f"3D Trajectory & Cloud (ENU) · {target_label}", origin="world")
    depth_plot = rrb.TimeSeriesView(
        name="Range & Altitude (m)",
        origin="metrics/depth",
        time_ranges=full_time_ranges,
        axis_y=rrb.ScalarAxis(range=(0.0, 92.0)),
        plot_legend=rrb.PlotLegend(corner=rrb.Corner2D.RightTop, visible=True),
    )
    dino_and_events = rrb.Tabs(
        rrb.TimeSeriesView(
            name="DINOv2 Peak & Control",
            origin="metrics/dino",
            time_ranges=full_time_ranges,
            axis_y=rrb.ScalarAxis(range=(-0.2, 3.0)),
            plot_legend=rrb.PlotLegend(corner=rrb.Corner2D.RightTop, visible=True),
        ),
        rrb.TextLogView(name="Stage Events", origin="logs/events"),
        active_tab=0,
        name="Peak, Control & Events",
    )
    right_metrics = rrb.Vertical(depth_plot, dino_and_events, row_shares=[0.50, 0.50])
    bottom_row = rrb.Horizontal(world_view, right_metrics, column_shares=[0.42, 0.58])
    return rrb.Blueprint(
        rrb.Vertical(top_row, bottom_row, row_shares=[0.52, 0.48]),
        collapse_panels=True,
    )


class RerunServoRecorder:
    """Duck-typed ProjectAirSim / ServoFrameBuffer recorder saving synchronized Rerun .rrd replays."""

    def __init__(
        self,
        rrd_path: Path | str,
        *,
        application_id: str = "aero_two_stage_servo_replay",
        target_label: str = "Building_112",
        pip_corner: str = "top_right",
        jpeg_quality: int = 80,
        save_to_disk: bool = True,
    ) -> None:
        self.rrd_path = Path(rrd_path)
        self.rrd_path.parent.mkdir(parents=True, exist_ok=True)
        self.target_label = target_label
        self.pip_corner = pip_corner
        self.jpeg_quality = int(jpeg_quality)
        self._blueprint = build_servo_replay_blueprint(target_label=target_label)

        self._lock = threading.Lock()
        self._rr_lock = threading.Lock()
        self._closed = False
        self._subscribed: list[tuple[Any, str]] = []
        self._front_listeners: dict[str, Any] = {}
        self._latest_front_msg: dict[str, Any] | None = None
        self._latest_front_ts: int = -1
        self._latest_front_rx_mono: float = 0.0
        self._latest_chase_msg: dict[str, Any] | None = None
        self._latest_chase_ts: int = -1
        self._latest_chase_rx_mono: float = 0.0
        self._cached_chase_rgb: np.ndarray | None = None
        self._decoded_chase_ts: int = -2
        self._logged_front_ts: int = -2
        self._logged_chase_ts: int = -2
        self._front_rx_count = 0
        self._chase_rx_count = 0
        self._front_frames_logged = 0
        self._chase_frames_logged = 0
        self._steps_logged = 0
        self._stream_active = False
        self._stream_stop_event = threading.Event()
        self._stream_thread: threading.Thread | None = None
        self._stream_t0_mono: float = 0.0
        self._stream_last_front_t_s: float = -1.0
        self._stream_last_chase_t_s: float = -1.0
        self._latest_overlay_meta: dict[str, Any] = {"tracking_stage": "whole", "phase_cn": "初始化等待", "locked": True}
        self._stage1_enu: list[list[float]] = []
        self._stage2_enu: list[list[float]] = []
        self._stage_events: list[dict[str, Any]] = []
        self._stage1_card_rgb: np.ndarray | None = None
        self._stage2_card_rgb: np.ndarray | None = None
        self._whole_pip_rgb: np.ndarray | None = None
        self._part_pip_rgb: np.ndarray | None = None
        self._switch_step: int | None = None
        self._round1_rgb: np.ndarray | None = None
        self._whole_roi: list[float] | None = None
        self._part_roi: list[float] | None = None
        self._part_crop_rgb: np.ndarray | None = None
        self._located_part: str = "damage part"
        self._lora_level: str = ""
        self._stop_dist_m: float = 8.0
        self._switch_depth_m: float = 30.0
        self._last_t_s: float = 0.0
        self._last_step: int = 0
        self._last_depth_log_t_s: float = -1.0

        rr.init(application_id, spawn=False)
        if save_to_disk:
            rr.save(str(self.rrd_path), default_blueprint=self._blueprint)
        self._log_static_series_styles()

    def _log_static_series_styles(self) -> None:
        with self._rr_lock:
            rr.log("metrics/depth/effective_m", rr.SeriesLines(colors=[[0, 225, 255]], widths=[2.2], names=["有效距离 (m)"]), static=True)
            rr.log("metrics/depth/point_m", rr.SeriesLines(colors=[[130, 190, 255]], widths=[1.6], names=["中心点深度 (m)"]), static=True)
            rr.log("metrics/depth/guard_m", rr.SeriesLines(colors=[[255, 165, 60]], widths=[1.8], names=["护栏最小深度 (m)"]), static=True)
            rr.log("metrics/depth/altitude_m", rr.SeriesLines(colors=[[120, 235, 145]], widths=[1.8], names=["高度 Alt (m)"]), static=True)
            rr.log("metrics/depth/switch_thresh_m", rr.SeriesLines(colors=[[255, 220, 40]], widths=[1.2], names=["切换阈值 (m)"]), static=True)
            rr.log("metrics/depth/stop_dist_m", rr.SeriesLines(colors=[[255, 85, 85]], widths=[1.2], names=["停机距离 (m)"]), static=True)

            rr.log("metrics/dino/peak_sim", rr.SeriesLines(colors=[[255, 90, 220]], widths=[2.2], names=["DINOv2 Peak"]), static=True)
            rr.log("metrics/dino/stage_id", rr.SeriesLines(colors=[[255, 220, 40]], widths=[2.0], names=["阶段 (1=Whole, 2=Part)"]), static=True)
            rr.log("metrics/dino/cmd_fwd_mps", rr.SeriesLines(colors=[[70, 210, 255]], widths=[1.6], names=["前向速度 cmd_fwd"]), static=True)
            rr.log("metrics/dino/cbf_intervention", rr.SeriesLines(colors=[[255, 130, 70]], widths=[1.5], names=["CBF 修正量"]), static=True)

    def log_static_context(
        self,
        *,
        round1_rgb: np.ndarray,
        whole_roi: list[float] | None,
        part_roi: list[float] | None,
        part_crop_rgb: np.ndarray | None = None,
        located_part: str = "damage part",
        lora_level: str = "",
        switch_depth_m: float = 30.0,
        stop_dist_m: float = 8.0,
        start_pos_ned: list[float] | np.ndarray | None = None,
        gt_part_center_ue: list[float] | np.ndarray | None = None,
        cloud_pts_enu: np.ndarray | None = None,
        cloud_colors_rgb: np.ndarray | None = None,
        reference_depth_m: float | None = None,
    ) -> None:
        """Log static Stage-1/2 templates, initial active template, Round-1 cloud, and landmarks."""
        with self._lock:
            self._round1_rgb = np.ascontiguousarray(round1_rgb, dtype=np.uint8)
            self._whole_roi = list(whole_roi) if whole_roi is not None else None
            self._part_roi = list(part_roi) if part_roi is not None else None
            self._part_crop_rgb = np.ascontiguousarray(part_crop_rgb, dtype=np.uint8) if part_crop_rgb is not None else None
            self._located_part = located_part
            self._lora_level = lora_level
            self._switch_depth_m = float(switch_depth_m)
            self._stop_dist_m = float(stop_dist_m)
            self._switch_step = None

            sh, sw = self._round1_rgb.shape[:2]
            if self._whole_roi is not None:
                wx0, wy0, wx1, wy1 = _norm_roi_to_int_box(self._whole_roi, sw, sh)
                whole_pip = self._round1_rgb[wy0:wy1, wx0:wx1].copy()
                if self._part_roi is not None and (wx1 > wx0) and (wy1 > wy0):
                    pw_c, ph_c = whole_pip.shape[1], whole_pip.shape[0]
                    px0, py0, px1, py1 = _norm_roi_to_int_box(self._part_roi, sw, sh)
                    rx0 = max(0, min(pw_c - 2, px0 - wx0))
                    ry0 = max(0, min(ph_c - 2, py0 - wy0))
                    rx1 = max(rx0 + 2, min(pw_c - 1, px1 - wx0))
                    ry1 = max(ry0 + 2, min(ph_c - 1, py1 - wy0))
                    cv2.rectangle(whole_pip, (rx0, ry0), (rx1, ry1), (255, 130, 30), max(2, pw_c // 90))
                self._whole_pip_rgb = whole_pip
            else:
                self._whole_pip_rgb = self._round1_rgb.copy()

            if self._part_crop_rgb is not None:
                self._part_pip_rgb = self._part_crop_rgb.copy()
            elif self._part_roi is not None:
                px0, py0, px1, py1 = _norm_roi_to_int_box(self._part_roi, sw, sh)
                self._part_pip_rgb = self._round1_rgb[py0:py1, px0:px1].copy()
            else:
                self._part_pip_rgb = None

            s1_sub = f"{self.target_label} | switch <= {self._switch_depth_m:.1f}m | stop={self._stop_dist_m:.1f}m"
            self._stage1_card_rgb = make_template_card(
                stage="whole",
                title=f"{self.target_label} · 远距离全目标定位",
                subtitle=s1_sub,
                round1_rgb=self._round1_rgb,
                whole_roi=self._whole_roi,
                part_roi=self._part_roi,
            )
            lvl = f" ({lora_level})" if lora_level else ""
            ref_txt = f"ref_d={float(reference_depth_m):.1f}m | " if reference_depth_m is not None else ""
            s2_sub = f"part={located_part}{lvl} | {ref_txt}stop={self._stop_dist_m:.1f}m"
            self._stage2_card_rgb = make_template_card(
                stage="part",
                title=f"{self.target_label} · 近距离损伤部位跟踪",
                subtitle=s2_sub,
                round1_rgb=self._round1_rgb,
                whole_roi=self._whole_roi,
                part_roi=self._part_roi,
                part_crop_rgb=self._part_crop_rgb,
            )
            stage1_jpg = encode_jpeg(self._stage1_card_rgb, quality=self.jpeg_quality)
            stage2_jpg = encode_jpeg(self._stage2_card_rgb, quality=self.jpeg_quality)

        with self._rr_lock:
            rr.log("templates/far_whole", rr.EncodedImage(contents=stage1_jpg, media_type="image/jpeg"), static=True)
            rr.log("templates/near_part", rr.EncodedImage(contents=stage2_jpg, media_type="image/jpeg"), static=True)
            rr.set_time("time_s", duration=0.0)
            rr.set_time("step", sequence=0)
            rr.log("templates/active", rr.EncodedImage(contents=stage1_jpg, media_type="image/jpeg"))
            rr.log(
                "logs/events",
                rr.TextLog(f"[{self.target_label}] 初始化 Stage-1 全目标模板 (switch <= {self._switch_depth_m:.1f}m)"),
            )
            if cloud_pts_enu is not None and len(cloud_pts_enu) > 0:
                rr.log(
                    "world/target_cloud",
                    rr.Points3D(cloud_pts_enu, colors=cloud_colors_rgb, radii=0.14),
                    static=True,
                )
            if start_pos_ned is not None:
                start_enu = ned_to_enu(np.asarray(start_pos_ned, dtype=float))
                rr.log(
                    "world/start_pose",
                    rr.Points3D([start_enu], radii=[0.65], colors=[[0, 225, 255]], labels=["Start Pose"], show_labels=True),
                    static=True,
                )
            if gt_part_center_ue is not None:
                gt_enu = ned_to_enu(ue_to_ned(gt_part_center_ue))
                rr.log(
                    "world/gt_part_center",
                    rr.Points3D(
                        [gt_enu],
                        radii=[0.85],
                        colors=[[255, 80, 70]],
                        labels=[f"GT Damage ({located_part})"],
                        show_labels=True,
                    ),
                    static=True,
                )

    def attach_streams(self, client: Any, drone: Any) -> None:
        """Subscribe FrontCamera and Chase RGB topics without double-subscribing."""
        self.detach_streams()
        if "FrontCamera" in drone.sensors and "scene_camera" in drone.sensors["FrontCamera"]:
            topic_f = drone.sensors["FrontCamera"]["scene_camera"]
            client.subscribe(topic_f, self._on_front)
            self._subscribed.append((client, topic_f))
        if "Chase" in drone.sensors and "scene_camera" in drone.sensors["Chase"]:
            topic_c = drone.sensors["Chase"]["scene_camera"]
            client.subscribe(topic_c, self._on_chase)
            self._subscribed.append((client, topic_c))

    def detach_streams(self) -> None:
        for client, topic in list(self._subscribed):
            try:
                client.unsubscribe(topic)
            except Exception:
                pass
        self._subscribed.clear()

    def set_front_listener(self, target_id: str, callback: Any | None) -> None:
        with self._lock:
            if callback is None:
                self._front_listeners.pop(target_id, None)
            else:
                self._front_listeners[target_id] = callback

    def _on_front(self, _topic: str, msg: dict[str, Any]) -> None:
        rx_mono = time.monotonic()
        ts = int(msg.get("time_stamp", 0))
        with self._lock:
            self._front_rx_count += 1
            self._latest_front_msg = msg
            self._latest_front_ts = ts
            self._latest_front_rx_mono = rx_mono
            listeners = list(self._front_listeners.values())
        for cb in listeners:
            try:
                cb(msg)
            except Exception:
                pass

    def _on_chase(self, _topic: str, msg: dict[str, Any]) -> None:
        rx_mono = time.monotonic()
        ts = int(msg.get("time_stamp", 0))
        with self._lock:
            self._chase_rx_count += 1
            self._latest_chase_msg = msg
            self._latest_chase_ts = ts
            self._latest_chase_rx_mono = rx_mono

    def _resolve_pip_args_locked(self, stage: str, step: int) -> tuple[np.ndarray | None, str, bool, str]:
        active_tpl_rgb = self._part_pip_rgb if stage == "part" else self._whole_pip_rgb
        just_switched = bool(stage == "part" and self._switch_step is not None and 0 <= (step - self._switch_step) <= 8)
        if stage == "part":
            lvl = f" ({self._lora_level})" if self._lora_level else ""
            tpl_sub = f"{self._located_part}{lvl}"
            if len(tpl_sub) > 25:
                tpl_sub = tpl_sub[:23] + ".."
        else:
            tpl_sub = f"D<={self._switch_depth_m:.0f}m 切部位"
        return active_tpl_rgb, tpl_sub, just_switched, self.pip_corner

    def start_stream_recording(self, *, poll_hz: float = 60.0) -> None:
        """Start background stream writer logging FrontCamera and Chase RGB independently of DINO steps."""
        with self._lock:
            if self._closed or self._stream_thread is not None:
                return
            self._stream_t0_mono = time.monotonic()
            self._stream_active = True
            self._stream_last_front_t_s = -1.0
            self._stream_last_chase_t_s = -1.0
            self._stream_stop_event.clear()
            thread = threading.Thread(
                target=self._stream_writer_loop,
                args=(max(1.0, float(poll_hz)),),
                name="rerun-stream-writer",
                daemon=True,
            )
            self._stream_thread = thread
            thread.start()

    def stop_stream_recording(self) -> None:
        """Stop background stream writer thread cleanly."""
        with self._lock:
            self._stream_active = False
            self._stream_stop_event.set()
            thread = self._stream_thread
            self._stream_thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

    def _stream_writer_loop(self, poll_hz: float) -> None:
        period = 1.0 / max(1.0, poll_hz)
        while not self._stream_stop_event.is_set():
            front_job = None
            chase_job = None
            with self._lock:
                if not self._stream_active or self._closed:
                    break
                t0_mono = self._stream_t0_mono
                meta = dict(self._latest_overlay_meta)
                cur_step = self._last_step
                stage = str(meta.get("tracking_stage", "whole"))
                active_tpl_rgb, tpl_sub, just_switched, pip_corner = self._resolve_pip_args_locked(stage, cur_step)
                if self._latest_front_msg is not None and self._latest_front_ts != self._logged_front_ts:
                    front_job = (self._latest_front_msg, self._latest_front_ts, self._latest_front_rx_mono)
                if self._latest_chase_msg is not None and self._latest_chase_ts != self._logged_chase_ts:
                    chase_job = (self._latest_chase_msg, self._latest_chase_ts, self._latest_chase_rx_mono)
                jpeg_q = self.jpeg_quality

            if front_job is not None:
                f_msg, f_ts, f_rx_mono = front_job
                f_rgb = None
                try:
                    f_rgb, _ = decode_image(f_msg)
                except Exception:
                    f_rgb = None
                if f_rgb is not None:
                    with self._lock:
                        ft_s = max(self._stream_last_front_t_s + 0.001, max(0.0, f_rx_mono - t0_mono))
                        self._stream_last_front_t_s = ft_s
                    front_vis = render_front_view(
                        f_rgb,
                        {**meta, "t_s": ft_s},
                        view_size=(VIEW_W, VIEW_H),
                        active_template_rgb=active_tpl_rgb,
                        template_subtitle=tpl_sub,
                        just_switched=just_switched,
                        pip_corner=pip_corner,
                    )
                    front_jpg = encode_jpeg(front_vis, quality=jpeg_q)
                    logged = False
                    with self._rr_lock:
                        if not self._closed:
                            rr.set_time("time_s", duration=ft_s)
                            rr.set_time("step", sequence=cur_step)
                            rr.log("live/front_dino_overlay", rr.EncodedImage(contents=front_jpg, media_type="image/jpeg"))
                            logged = True
                    with self._lock:
                        self._logged_front_ts = f_ts
                        if logged:
                            self._front_frames_logged += 1
                else:
                    with self._lock:
                        self._logged_front_ts = f_ts

            if chase_job is not None:
                c_msg, c_ts, c_rx_mono = chase_job
                c_rgb = None
                try:
                    c_rgb, _ = decode_image(c_msg)
                except Exception:
                    c_rgb = None
                if c_rgb is not None:
                    with self._lock:
                        ct_s = max(self._stream_last_chase_t_s + 0.001, max(0.0, c_rx_mono - t0_mono))
                        self._stream_last_chase_t_s = ct_s
                    chase_vis = render_chase_view(c_rgb, {**meta, "t_s": ct_s}, view_size=(VIEW_W, VIEW_H))
                    chase_jpg = encode_jpeg(chase_vis, quality=jpeg_q)
                    logged = False
                    with self._rr_lock:
                        if not self._closed:
                            rr.set_time("time_s", duration=ct_s)
                            rr.set_time("step", sequence=cur_step)
                            rr.log("live/chase_rgb", rr.EncodedImage(contents=chase_jpg, media_type="image/jpeg"))
                            logged = True
                    with self._lock:
                        self._logged_chase_ts = c_ts
                        if logged:
                            self._chase_frames_logged += 1
                else:
                    with self._lock:
                        self._logged_chase_ts = c_ts

            if front_job is None and chase_job is None:
                self._stream_stop_event.wait(period)

    def set_status(self, target_id: str, status: str) -> None:
        with self._rr_lock:
            if self._closed:
                return
            rr.set_time("time_s", duration=self._last_t_s)
            rr.set_time("step", sequence=self._last_step)
            rr.log("logs/events", rr.TextLog(f"[{target_id}] {status}"))

    def on_stage_switch(self, target_id: str, info: dict[str, Any]) -> None:
        """Log Stage-1 -> Stage-2 switch card, 3D marker, and event timeline annotation."""
        t_s = float(info.get("t_s", self._last_t_s))
        step = int(info.get("step", self._last_step))
        depth_m = info.get("depth_m")
        d_txt = f"{float(depth_m):.2f}m" if depth_m is not None else "--"
        with self._lock:
            self._last_t_s = t_s
            self._last_step = step
            self._switch_step = step
            self._stage_events.append(dict(info))
            card = self._stage2_card_rgb
            if self._round1_rgb is not None:
                part_crop = self._part_crop_rgb
                dmg_path = info.get("damage_template")
                if dmg_path and Path(dmg_path).is_file():
                    bgr = cv2.imread(str(dmg_path))
                    if bgr is not None:
                        part_crop = bgr[:, :, ::-1].copy()
                        self._part_pip_rgb = part_crop.copy()
                elif info.get("part_roi") is not None:
                    sh, sw = self._round1_rgb.shape[:2]
                    px0, py0, px1, py1 = _norm_roi_to_int_box(info["part_roi"], sw, sh)
                    self._part_pip_rgb = self._round1_rgb[py0:py1, px0:px1].copy()
                card = make_template_card(
                    stage="part",
                    title=f"{self.target_label} · 切换到部位模板 @ {d_txt}",
                    subtitle=f"Switch step={step}, t={t_s:.2f}s | D={d_txt} | Active DINOv2 Window",
                    round1_rgb=self._round1_rgb,
                    whole_roi=self._whole_roi,
                    part_roi=info.get("part_roi") or self._part_roi,
                    part_crop_rgb=part_crop,
                    banner_rgb=(255, 165, 25),
                )
            card_jpg = encode_jpeg(card, quality=self.jpeg_quality) if card is not None else None
            switch_enu = None
            pose_ned = info.get("pose_ned")
            if pose_ned is not None:
                switch_enu = ned_to_enu(np.asarray(pose_ned[:3], dtype=float))
                if not self._stage2_enu:
                    self._stage2_enu.append(list(switch_enu))

        with self._rr_lock:
            if self._closed:
                return
            rr.set_time("time_s", duration=t_s)
            rr.set_time("step", sequence=step)
            if card_jpg is not None:
                rr.log("templates/active", rr.EncodedImage(contents=card_jpg, media_type="image/jpeg"))
            rr.log(
                "logs/events",
                rr.TextLog(f"[{target_id}] STAGE SWITCH -> PART (step={step}, t={t_s:.2f}s, D={d_txt})", level="WARN"),
            )
            if switch_enu is not None:
                rr.log(
                    "world/stage_switch_marker",
                    rr.Points3D(
                        [switch_enu],
                        radii=[0.85],
                        colors=[[255, 215, 0]],
                        labels=[f"Switch -> Part ({d_txt})"],
                        show_labels=True,
                    ),
                )

    def set_servo_overlay(self, _target_id: str, overlay: dict[str, Any] | None) -> None:
        """Log synchronized FrontCamera, DINOv2 heatmap, Chase, Depth, 3D pose, and scalars."""
        if overlay is None:
            return
        rgb = overlay.get("rgb")
        if rgb is None:
            return
        depth_arr = overlay.get("depth_arr")
        sim_2d = overlay.get("sim_2d")
        t_s = float(overlay.get("t_s", self._last_t_s))
        step = int(overlay.get("step", self._steps_logged))
        stage = str(overlay.get("tracking_stage", "whole"))
        peak = float(overlay.get("peak", 0.0))
        eff_d = overlay.get("eff_depth_m") if overlay.get("eff_depth_m") is not None else overlay.get("depth_m")
        raw_d = overlay.get("raw_depth_m")
        guard_d = overlay.get("guard_depth_m")
        alt_m = overlay.get("alt_m")
        cmd_fwd = float(overlay.get("cmd_fwd", 0.0))
        cbf_interv = float(overlay.get("cbf_intervention", 0.0))

        overlay_meta = {k: v for k, v in overlay.items() if k not in ("rgb", "depth_arr", "sim_2d")}
        with self._lock:
            self._last_t_s = t_s
            self._last_step = step
            self._steps_logged += 1
            self._latest_overlay_meta = overlay_meta
            stream_active = self._stream_active
            log_depth = depth_arr is not None and (self._last_depth_log_t_s < 0.0 or (t_s - self._last_depth_log_t_s) >= 0.20)
            if log_depth:
                self._last_depth_log_t_s = t_s
            chase_msg_to_decode = None
            chase_msg_ts = self._latest_chase_ts
            chase_rgb = None
            if not stream_active:
                if self._latest_chase_msg is not None and chase_msg_ts != self._decoded_chase_ts:
                    chase_msg_to_decode = self._latest_chase_msg
                else:
                    chase_rgb = self._cached_chase_rgb.copy() if self._cached_chase_rgb is not None else None
            active_tpl_rgb, tpl_sub, just_switched, pip_corner = self._resolve_pip_args_locked(stage, step)
            pose_ned = overlay.get("pose_ned")
            cur_enu = None
            head_enu = None
            if pose_ned is not None:
                pos_arr = np.asarray(pose_ned[:3], dtype=float)
                cur_enu = ned_to_enu(pos_arr)
                yaw_rad = float(pose_ned[3]) if len(pose_ned) >= 4 else 0.0
                head_ned = pos_arr + np.array([math.cos(yaw_rad) * 2.8, math.sin(yaw_rad) * 2.8, 0.0])
                head_enu = ned_to_enu(head_ned)
                if stage == "part":
                    self._stage2_enu.append(list(cur_enu))
                else:
                    self._stage1_enu.append(list(cur_enu))
            s1_copy = list(self._stage1_enu)
            s2_copy = list(self._stage2_enu)

        if not stream_active and chase_msg_to_decode is not None:
            try:
                decoded_chase, _ = decode_image(chase_msg_to_decode)
                chase_rgb = decoded_chase
                with self._lock:
                    self._cached_chase_rgb = decoded_chase
                    self._decoded_chase_ts = chase_msg_ts
            except Exception:
                chase_rgb = None

        rendered = render_dino_views(
            rgb,
            sim_2d,
            overlay,
            view_size=(VIEW_W, VIEW_H),
            active_template_rgb=active_tpl_rgb,
            template_subtitle=tpl_sub,
            just_switched=just_switched,
            pip_corner=pip_corner,
            render_front=not stream_active,
        )
        front_jpg = (
            encode_jpeg(rendered["front_rgb"], quality=self.jpeg_quality)
            if rendered["front_rgb"] is not None
            else None
        )
        heat_jpg = encode_jpeg(rendered["heatmap_rgb"], quality=self.jpeg_quality)

        chase_jpg = (
            encode_jpeg(render_chase_view(chase_rgb, overlay), quality=self.jpeg_quality)
            if (not stream_active and chase_rgb is not None)
            else None
        )
        box_color = [255, 70, 200] if stage == "part" else [0, 225, 255]
        box_label = "Part Search Window" if stage == "part" else "Whole Target Gate"

        d_clean = None
        d_px = None
        if log_depth and depth_arr is not None:
            d_clean = sanitize_depth_m(depth_arr, min_m=0.2, max_m=120.0)
            if d_clean.shape[1] > 320:
                d_clean = cv2.resize(d_clean, (320, 180), interpolation=cv2.INTER_NEAREST)
            dh, dw = d_clean.shape[:2]
            d_px = [
                float((float(overlay.get("cx", 0.0)) + 1.0) * 0.5 * dw),
                float((float(overlay.get("cy", 0.0)) + 1.0) * 0.5 * dh),
            ]

        logged_direct = False
        with self._rr_lock:
            if self._closed:
                return
            rr.set_time("time_s", duration=t_s)
            rr.set_time("step", sequence=step)

            if front_jpg is not None:
                rr.log("live/front_dino_overlay", rr.EncodedImage(contents=front_jpg, media_type="image/jpeg"))
            rr.log("live/dino_heatmap", rr.EncodedImage(contents=heat_jpg, media_type="image/jpeg"))
            if chase_jpg is not None:
                rr.log("live/chase_rgb", rr.EncodedImage(contents=chase_jpg, media_type="image/jpeg"))
            logged_direct = front_jpg is not None or chase_jpg is not None

            if rendered["search_box_xyxy"] is not None:
                x0, y0, x1, y1 = rendered["search_box_xyxy"]
                box_comp = rr.Boxes2D(
                    mins=[[x0, y0]],
                    sizes=[[x1 - x0, y1 - y0]],
                    colors=[box_color],
                    labels=[box_label],
                    radii=[2.0],
                    show_labels=True,
                )
                rr.log("live/front_dino_overlay/search_box", box_comp)
                rr.log("live/dino_heatmap/search_box", box_comp)
            else:
                clear_comp = rr.Clear(recursive=False)
                rr.log("live/front_dino_overlay/search_box", clear_comp)
                rr.log("live/dino_heatmap/search_box", clear_comp)

            pt_comp = rr.Points2D(
                [rendered["filtered_px"]],
                radii=[6.0],
                colors=[[255, 225, 45]],
                labels=[f"Filtered ({stage})"],
                show_labels=True,
            )
            raw_comp = rr.Points2D(
                [rendered["raw_px"]],
                radii=[4.0],
                colors=[[255, 255, 255]],
                labels=["Raw Peak"],
                show_labels=False,
            )
            rr.log("live/front_dino_overlay/target_point", pt_comp)
            rr.log("live/front_dino_overlay/raw_point", raw_comp)
            rr.log("live/dino_heatmap/peak_point", pt_comp)

            if d_clean is not None and d_px is not None:
                rr.log("live/depth_m", rr.DepthImage(d_clean, meter=1.0, colormap="Turbo", depth_range=[2.0, 90.0]))
                rr.log(
                    "live/depth_m/lock_point",
                    rr.Points2D([d_px], radii=[5.0], colors=[[255, 240, 60]], labels=[f"D={eff_d:.1f}m" if eff_d is not None else "D=--"], show_labels=True),
                )

            if len(s1_copy) >= 2:
                rr.log("world/trajectory_stage1", rr.LineStrips3D([s1_copy], colors=[[0, 225, 255]], radii=[0.16]))
            if len(s2_copy) >= 2:
                rr.log("world/trajectory_stage2", rr.LineStrips3D([s2_copy], colors=[[255, 70, 200]], radii=[0.18]))
            if cur_enu is not None:
                rr.log(
                    "world/drone_pose",
                    rr.Points3D(
                        [cur_enu],
                        radii=[0.50],
                        colors=[box_color],
                        labels=[f"UAV ({stage}) D={float(eff_d):.1f}m" if eff_d is not None else f"UAV ({stage})"],
                        show_labels=True,
                    ),
                )
                if head_enu is not None:
                    rr.log(
                        "world/drone_heading",
                        rr.LineStrips3D([[cur_enu, head_enu]], colors=[[255, 235, 90]], radii=[0.12]),
                    )

            if eff_d is not None:
                rr.log("metrics/depth/effective_m", rr.Scalars([float(eff_d)]))
            if raw_d is not None:
                rr.log("metrics/depth/point_m", rr.Scalars([float(raw_d)]))
            if guard_d is not None:
                rr.log("metrics/depth/guard_m", rr.Scalars([float(guard_d)]))
            if alt_m is not None:
                rr.log("metrics/depth/altitude_m", rr.Scalars([float(alt_m)]))
            rr.log("metrics/depth/switch_thresh_m", rr.Scalars([self._switch_depth_m]))
            rr.log("metrics/depth/stop_dist_m", rr.Scalars([float(overlay.get("stop_dist_m", self._stop_dist_m))]))

            rr.log("metrics/dino/peak_sim", rr.Scalars([peak]))
            rr.log("metrics/dino/stage_id", rr.Scalars([2.0 if stage == "part" else 1.0]))
            rr.log("metrics/dino/cmd_fwd_mps", rr.Scalars([cmd_fwd]))
            rr.log("metrics/dino/cbf_intervention", rr.Scalars([cbf_interv]))
        if logged_direct:
            with self._lock:
                if front_jpg is not None:
                    self._front_frames_logged += 1
                if chase_jpg is not None:
                    self._chase_frames_logged += 1

    def log_final_closeup(self, closeup_rgb: np.ndarray, *, label: str) -> None:
        resized = cv2.resize(np.ascontiguousarray(closeup_rgb, dtype=np.uint8), (VIEW_W, VIEW_H), interpolation=cv2.INTER_AREA)
        bgr = resized[:, :, ::-1].copy()
        _put_pill(bgr, f"最终近景取证 | {label}", 12, 12, bg_bgr=(28, 155, 76), fg_bgr=(255, 255, 255), font_size=18)
        jpg = encode_jpeg(bgr[:, :, ::-1].copy(), quality=90)
        with self._rr_lock:
            if self._closed:
                return
            rr.log("templates/final_closeup", rr.EncodedImage(contents=jpg, media_type="image/jpeg"), static=True)
            rr.log("logs/events", rr.TextLog(f"[{self.target_label}] 最终近景取证完成: {label}"))

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            duration_s = float(self._last_t_s)
            fps_front = round(self._front_frames_logged / duration_s, 2) if duration_s > 0.0 else 0.0
            fps_chase = round(self._chase_frames_logged / duration_s, 2) if duration_s > 0.0 else 0.0
            return {
                "steps_logged": self._steps_logged,
                "front_frames_received": self._front_rx_count,
                "chase_frames_received": self._chase_rx_count,
                "front_frames_logged": self._front_frames_logged,
                "chase_frames_logged": self._chase_frames_logged,
                "stream_fps_front": fps_front,
                "stream_fps_chase": fps_chase,
                "stage_switched": len(self._stage_events) > 0,
                "stage_events": list(self._stage_events),
                "last_t_s": self._last_t_s,
                "last_step": self._last_step,
            }

    def close(self) -> None:
        self.stop_stream_recording()
        with self._rr_lock:
            if self._closed:
                return
            self._closed = True
            self.detach_streams()
            try:
                rr.disconnect()
            except Exception:
                pass


def _find_cached_selector_metadata(mission_cfg: dict[str, Any], target_id: str, view_name: str) -> Path | None:
    scene_tag = "harbor" if "harbor" in infer_scene_name(mission_cfg).lower() else "airport"
    candidate = DEFAULT_ANTIDRIFT_RUN / scene_tag / "captures" / target_id / view_name / "selector_round1" / "selector_metadata.json"
    return candidate if candidate.is_file() else None


def _prepare_demo_template(
    *,
    roi_source: str,
    mission_cfg: dict[str, Any],
    tgt: dict[str, Any],
    view_name: str,
    r1_cap: dict[str, Any],
    out_dir: Path,
    selector_metadata_path: Path | None = None,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    tid = tgt["target_id"]
    if roi_source == "cached":
        meta_path = selector_metadata_path or _find_cached_selector_metadata(mission_cfg, tid, view_name)
        if meta_path is None or not meta_path.is_file():
            raise FileNotFoundError(f"Cached selector metadata not found for {tid}/{view_name}: {meta_path}")
        sel = json.loads(meta_path.read_text(encoding="utf-8"))
        template_img = Path(sel["image_path"])
        if not template_img.is_file():
            raise FileNotFoundError(f"Cached template Round-1 image missing: {template_img}")
        raw_whole_roi = list(sel["whole_target_roi_norm"])
        part_roi = list(sel["damage_roi_norm"]) if sel.get("has_suspected_damage") and sel.get("damage_roi_norm") else None
        whole_roi = (
            _fallback_whole_roi_around_part(part_roi)
            if sel.get("crop_source") == "center_fallback" and part_roi is not None
            else raw_whole_roi
        )
        damage_template = sel.get("damage_template_path")
        ref_depth = None
        for trace_path in (
            meta_path.parent / "servo_trace.json",
            meta_path.parent.parent / "servo_trace.json",
            meta_path.parent.parent / "preset_recheck" / "servo_trace.json",
        ):
            if trace_path.is_file():
                ref_depth = (json.loads(trace_path.read_text(encoding="utf-8")).get("part_tracking") or {}).get("reference_depth_m")
                if ref_depth is not None:
                    break
        if ref_depth is None and part_roi is not None:
            ref_depth = _roi_reference_depth(r1_cap.get("depth_arr"), part_roi)

        part_cfg = None
        if part_roi is not None and damage_template:
            part_cfg = {
                "part_roi": part_roi,
                "template_source": sel.get("roi_source", "lora_27b"),
                "damage_template": str(damage_template),
                "reference_depth_m": ref_depth,
            }
        metadata = {
            "source": f"cached:{sel.get('roi_source', 'lora_27b')}",
            "selector_metadata_path": str(meta_path),
            "template_image": str(template_img),
            "whole_roi": whole_roi,
            "part_roi": part_roi,
            "damage_template": damage_template,
            "located_part": sel.get("located_part", tgt.get("focus_part_request", "")),
            "lora_level": sel.get("lora_level", ""),
            "reference_depth_m": ref_depth,
            "two_stage": part_cfg is not None,
        }
        return template_img, {"template_roi": whole_roi, "part_tracking": part_cfg}, metadata

    if roi_source == "lora_27b":
        raise RuntimeError("Use async selector helper for roi_source='lora_27b'")

    legacy_roi = tgt.get("template_roi", mission_cfg["servo_defaults"].get("template_roi"))
    reference = tgt.get("inspection_reference")
    return prepare_round1_template(r1_cap, out_dir / "selector_preset", legacy_roi, reference)


def _verify_demo_start_alignment(
    template_path: Path,
    live_cap: dict[str, Any],
    whole_roi: list[float],
    *,
    locked_cap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check pose and RGB alignment across differing resolutions (e.g., 1080p vs 720p)."""
    if locked_cap is not None and "cam_pos_ned" in locked_cap and "cam_pos_ned" in live_cap:
        pos_delta = math.dist(locked_cap["cam_pos_ned"], live_cap["cam_pos_ned"])
        relative_rot = locked_cap["cam_rot_matrix"].T @ live_cap["cam_rot_matrix"]
        rot_delta = math.degrees(math.acos(np.clip((np.trace(relative_rot) - 1) / 2, -1, 1)))
    else:
        pos_delta = 0.0
        rot_delta = 0.0

    reference = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
    if reference is None:
        raise FileNotFoundError(f"Failed to read template Round-1 grayscale image: {template_path}")
    current = cv2.imread(str(live_cap["jpg_path"]), cv2.IMREAD_GRAYSCALE)
    if current is None:
        raise FileNotFoundError(f"Failed to read live Round-1 grayscale image: {live_cap['jpg_path']}")

    ref_wh = [int(reference.shape[1]), int(reference.shape[0])]
    live_wh = [int(current.shape[1]), int(current.shape[0])]
    if current.shape != reference.shape:
        current = cv2.resize(current, (reference.shape[1], reference.shape[0]), interpolation=cv2.INTER_LINEAR)

    h, w = reference.shape
    x0, y0, x1, y1 = pixel_box(whole_roi, reference.shape)
    sx, sy = max(0, x0 - 36), max(0, y0 - 36)
    search = current[sy : min(h, y1 + 36), sx : min(w, x1 + 36)]
    response = cv2.matchTemplate(search, reference[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
    _, correlation, _, (x, y) = cv2.minMaxLoc(response)
    shift = [int(x + sx - x0), int(y + sy - y0)]
    return {
        "position_delta_m": float(pos_delta),
        "rotation_delta_deg": float(rot_delta),
        "whole_roi_shift_px": shift,
        "whole_roi_correlation": float(correlation),
        "template_mapping": "direct_locked_round1",
        "locked_roi_registration_residual_px": 0.0,
        "reference_wh": ref_wh,
        "live_wh": live_wh,
        "passed": bool(
            pos_delta <= 0.4
            and rot_delta <= 1.5
            and max(map(abs, shift)) <= 28
            and correlation >= 0.7
        ),
    }


def tune_demo_runtime_scene(
    runtime_scene: dict[str, Any],
    *,
    capture_interval_s: float = 0.0667,
    rgb_resolution: tuple[int, int] | None = (1280, 720),
) -> dict[str, Any]:
    """Configure both FrontCamera and Chase RGB streams (default 720p @ 15 Hz) while keeping FrontCamera depth."""
    for actor in runtime_scene.get("actors", []):
        rc = actor.get("robot-config")
        if not isinstance(rc, dict):
            continue
        for sensor in rc.get("sensors", []):
            sid = sensor.get("id")
            if sid in ("FrontCamera", "Chase"):
                sensor["capture-interval"] = float(capture_interval_s)
                for cap in sensor.get("capture-settings", []):
                    if cap.get("image-type") == 0:
                        cap["streaming-enabled"] = True
                        cap["capture-enabled"] = True
                        if rgb_resolution is not None:
                            cap["width"] = int(rgb_resolution[0])
                            cap["height"] = int(rgb_resolution[1])
                    elif sid == "FrontCamera" and cap.get("image-type") == 2:
                        cap["streaming-enabled"] = True
                        cap["capture-enabled"] = True
    return runtime_scene


async def record_live_servo_demo(
    *,
    mission_path: Path,
    target_id: str,
    view_name: str,
    out_dir: Path,
    address: str,
    roi_source: str,
    selector_metadata_path: Path | None,
    controller: str,
    part_switch_depth_m: float,
    max_duration_s: float,
    dino_device: str,
    dino_weights: Path,
    dino_stats_episode: Path,
    launch_ue: bool,
    close_ue: bool,
    capture_interval_s: float = 0.0667,
    rgb_resolution: tuple[int, int] = (1280, 720),
    template_corner: str = "top_right",
) -> dict[str, Any]:
    """Fly one closed-loop target episode in UE 5.2 and write a self-contained .rrd + demo_summary.json."""
    from projectairsim import Drone, ProjectAirSimClient, World

    out_dir.mkdir(parents=True, exist_ok=True)
    configure_client_log(out_dir)
    cfg = json.loads(mission_path.read_text(encoding="utf-8"))
    matches = [t for t in cfg["targets"] if t["target_id"] == target_id]
    if not matches:
        raise ValueError(f"Target {target_id!r} not found in {mission_path}")
    tgt = matches[0]
    if view_name not in tgt["starts"]:
        raise ValueError(f"View {view_name!r} not in {target_id}.starts ({list(tgt['starts'])})")
    scfg = tgt["starts"][view_name]

    scene_path = project_path(cfg["scene_config"])
    runtime_scene = _load_runtime_scene(scene_path, enable_depth_stream=True, record_video=True)
    tune_demo_runtime_scene(runtime_scene, capture_interval_s=capture_interval_s, rgb_resolution=rgb_resolution)
    (out_dir / "runtime-scene.json").write_text(json.dumps(runtime_scene, indent=2), encoding="utf-8")

    print(f"Loading DINOv2 ViT-S/14 matcher (device={dino_device})...", flush=True)
    matcher = SharedDinoMatcher(
        device=None if dino_device == "auto" else dino_device,
        weights_path=dino_weights,
        stats_episode=dino_stats_episode,
    )

    selector = None
    if roi_source == "lora_27b":
        from harbor.damage_template_selector import DamageTemplateSelector, OllamaReferringGrounder, RemoteGDINOLoraWorker

        selector = DamageTemplateSelector(
            RemoteGDINOLoraWorker(DEFAULT_SSH_HOST, DEFAULT_SSH_KEY),
            OllamaReferringGrounder(DEFAULT_SSH_HOST, DEFAULT_SSH_KEY, DEFAULT_SELECTOR_MODEL),
        )

    ue_started_or_managed = bool(launch_ue or close_ue)
    scene_name = infer_scene_name(cfg)
    map_name = "CoastalHarbor" if "harbor" in scene_name.lower() else "Airport"
    if launch_ue:
        print(f"Launching Windows UE 5.2 ({map_name}) and connecting to {address}...", flush=True)
        launch_windows_ue(address, map_name=map_name)

    rrd_path = out_dir / "live_servo.rrd"
    recorder: RerunServoRecorder | None = None
    wind_driver: NativeWindDriver | None = None
    client = None
    summary: dict[str, Any] = {}

    try:
        drone_id = cfg["drone_id"]
        collision_flags: dict[str, int] = {drone_id: 0}

        def _on_col(_t: str, _m: dict[str, Any]) -> None:
            collision_flags[drone_id] += 1

        connect_deadline = time.monotonic() + 45.0
        world = None
        while True:
            try:
                client = ProjectAirSimClient(address)
                client.connect()
                client.socket_services.recv_timeout = 60000
                client.socket_topics.recv_buffer_size = 24
                world = World.__new__(World)
                world.client = client
                world.sim_instance_idx = -1
                world.load_scene(runtime_scene, delay_after_load_sec=2)
                break
            except Exception as exc:
                if client is not None:
                    try:
                        if getattr(client, "socket_topics", None) is not None and getattr(client, "socket_services", None) is not None:
                            client.disconnect()
                    except Exception:
                        pass
                    client = None
                if time.monotonic() >= connect_deadline:
                    raise
                print(f"Transient UE startup connect/load retry: {exc}", flush=True)
                time.sleep(2.0)

        wind_driver = NativeWindDriver(world, base_ned_mps=(0.0, 0.0, 0.0))
        wind_driver.start()
        drone = Drone(client, world, drone_id)
        if "collision_info" in drone.robot_info:
            client.subscribe(drone.robot_info["collision_info"], _on_col)
        drone.enable_api_control()
        drone.arm()
        await _await_task(lambda cb: drone.takeoff_async(timeout_sec=20, callback=cb), timeout_s=28.0)

        precise_start = roi_source in ("cached", "lora_27b")
        await _stage_drone_at_start(
            drone,
            scfg["position_ned"],
            scfg["yaw_deg"],
            scfg["camera_pitch_deg"],
            precise=precise_start,
        )
        r1_cap = _capture_rgbd(drone, cfg["camera_id"], out_dir / "round1_far")
        if _needs_sim_reset(r1_cap, scfg["position_ned"]):
            await _stage_drone_at_start(
                drone,
                scfg["position_ned"],
                scfg["yaw_deg"],
                scfg["camera_pitch_deg"],
                precise=precise_start,
            )
            r1_cap = _capture_rgbd(drone, cfg["camera_id"], out_dir / "round1_far")

        if roi_source == "lora_27b":
            template_path, template_input, template_meta = await _prepare_selected_template_async(
                r1_cap, out_dir / "selector_round1", selector, target_id=target_id,
            )
        else:
            template_path, template_input, template_meta = _prepare_demo_template(
                roi_source=roi_source,
                mission_cfg=cfg,
                tgt=tgt,
                view_name=view_name,
                r1_cap=r1_cap,
                out_dir=out_dir,
                selector_metadata_path=selector_metadata_path,
            )

        round1_bgr = cv2.imread(str(template_path))
        if round1_bgr is None:
            raise FileNotFoundError(f"Failed to read Round-1 RGB image: {template_path}")
        round1_rgb = round1_bgr[:, :, ::-1].copy()

        live_r1_bgr = cv2.imread(str(r1_cap["jpg_path"]))
        live_r1_rgb = live_r1_bgr[:, :, ::-1].copy() if live_r1_bgr is not None else round1_rgb

        alignment = None
        if roi_source == "cached" and template_meta.get("whole_roi") is not None:
            alignment = _verify_demo_start_alignment(
                template_path,
                r1_cap,
                template_meta["whole_roi"],
                locked_cap=r1_cap,
            )

        part_crop_rgb = None
        dmg_path = template_meta.get("damage_template")
        if dmg_path and Path(dmg_path).is_file():
            dmg_bgr = cv2.imread(str(dmg_path))
            if dmg_bgr is not None:
                part_crop_rgb = dmg_bgr[:, :, ::-1].copy()

        cloud_pts_enu, cloud_cols_rgb = project_front_depth_cloud(
            rgb=live_r1_rgb,
            depth_arr=r1_cap["depth_arr"],
            cam_pos_ned=r1_cap["cam_pos_ned"],
            cam_rot=r1_cap["cam_rot_matrix"],
            fov_deg=float(cfg.get("camera_fov_deg", 90.0)),
            stride=4,
        )

        stop_dist = float(tgt.get("stop_dist_m", cfg["budget"]["target_stop_dist_m"]))
        recorder = RerunServoRecorder(rrd_path, target_label=target_id, pip_corner=template_corner)
        recorder.log_static_context(
            round1_rgb=round1_rgb,
            whole_roi=template_meta.get("whole_roi"),
            part_roi=template_meta.get("part_roi"),
            part_crop_rgb=part_crop_rgb,
            located_part=str(template_meta.get("located_part", tgt.get("focus_part_request", ""))),
            lora_level=str(template_meta.get("lora_level", "")),
            switch_depth_m=part_switch_depth_m,
            stop_dist_m=stop_dist,
            start_pos_ned=scfg["position_ned"],
            gt_part_center_ue=tgt["evaluation_gt"].get("part_center_ue_m"),
            cloud_pts_enu=cloud_pts_enu,
            cloud_colors_rgb=cloud_cols_rgb,
            reference_depth_m=template_meta.get("reference_depth_m"),
        )
        recorder.attach_streams(client, drone)
        await asyncio.sleep(0.5)

        col_before = collision_flags.get(drone_id, 0)
        servo_cfg = {
            **cfg["servo_defaults"],
            "camera_pitch_deg": scfg["camera_pitch_deg"],
            "stop_dist_m": stop_dist,
            "min_alt_m": float(tgt["min_alt_m"]),
            "max_alt_m": float(tgt.get("max_alt_m", cfg["servo_defaults"].get("max_alt_m", 60.0))),
            "part_switch_depth_m": float(part_switch_depth_m),
            "max_duration_s": float(max_duration_s),
            "controller": controller,
            "cbf_config": {"enable_fov_cbf": True, "enable_depth_cbf": True, "enable_obstacle_memory": True},
            **template_input,
        }
        recorder.start_stream_recording()
        try:
            servo_res = await run_dino_visual_servo(
                client=client,
                drone=drone,
                drone_id=drone_id,
                target_id=target_id,
                matcher=matcher,
                template_image_path=template_path,
                servo_cfg=servo_cfg,
                collision_flags=collision_flags,
                recorder=recorder,
            )
        finally:
            recorder.stop_stream_recording()

        cbf_sum = servo_res.get("cbf_summary") or {}
        hover = None
        if controller == "cbf_qp" and cbf_sum.get("enable_dob", True) and cbf_sum.get("final_dob_ned_mps") is not None:
            hover = await hold_dob_hover(drone, cbf_sum["final_dob_ned_mps"], duration_s=0.4, leave_active_s=1.2)
        else:
            await asyncio.sleep(0.4)
        close_cap = _capture_rgbd(drone, cfg["camera_id"], out_dir / "round2_close")
        if hover is not None:
            await hover["final_pulse"]
        col_delta = collision_flags.get(drone_id, 0) - col_before

        close_bgr = cv2.imread(str(close_cap["jpg_path"]))
        close_rgb_wh = (
            (int(close_bgr.shape[1]), int(close_bgr.shape[0]))
            if close_bgr is not None
            else (int(rgb_resolution[0]), int(rgb_resolution[1]))
        )
        close_geom = evaluate_capture_geometry(
            cam_pos_ned=close_cap["cam_pos_ned"],
            cam_rot=close_cap["cam_rot_matrix"],
            depth_arr=close_cap["depth_arr"],
            evaluation_gt=tgt["evaluation_gt"],
            scoring_cfg=cfg["scoring"],
            rgb_wh=close_rgb_wh,
            fov_deg=float(cfg.get("camera_fov_deg", 90.0)),
        )
        if close_bgr is not None:
            recorder.log_final_closeup(
                close_bgr[:, :, ::-1].copy(),
                label=f"dist={close_geom.get('dist_to_part_m')}m, clear={close_geom.get('part_clear')}",
            )

        rec_metrics = recorder.metrics()
        summary = {
            "recorded_at": datetime.now().isoformat(),
            "mission_path": str(mission_path),
            "target_id": target_id,
            "neutral_id": tgt.get("neutral_id"),
            "view_name": view_name,
            "roi_source": roi_source,
            "controller": controller,
            "address": str(address),
            "dino_device_resolved": str(matcher.device),
            "part_switch_depth_m": part_switch_depth_m,
            "rgb_resolution": [int(rgb_resolution[0]), int(rgb_resolution[1])],
            "capture_interval_s": float(capture_interval_s),
            "rrd_path": str(rrd_path),
            "start_alignment": alignment,
            "template_metadata": template_meta,
            "collisions": int(col_delta),
            "servo_summary": {k: v for k, v in servo_res.items() if k != "trace"},
            "close_geometry": close_geom,
            "recorder_metrics": rec_metrics,
        }
        (out_dir / "servo_trace.json").write_text(json.dumps(servo_res, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary
    finally:
        if recorder is not None:
            recorder.close()
        if wind_driver is not None:
            try:
                await wind_driver.stop()
            except Exception:
                pass
        if selector is not None and hasattr(selector, "close"):
            try:
                selector.close()
            except Exception:
                pass
        if client is not None:
            try:
                if getattr(client, "socket_topics", None) is not None and getattr(client, "socket_services", None) is not None:
                    client.disconnect()
            except Exception:
                pass
        if ue_started_or_managed:
            print("Shutting down Windows UE 5.2 cleanly...", flush=True)
            close_windows_ue()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live UE 5.2 flight -> self-contained Rerun .rrd replay recorder")
    p.add_argument("--mission", type=Path, default=DEFAULT_MISSION)
    p.add_argument("--target", default="Building_112")
    p.add_argument("--view", default="direct")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--address", default="172.21.192.1")
    p.add_argument("--roi-source", choices=("cached", "lora_27b", "preset"), default="cached")
    p.add_argument("--selector-metadata", type=Path, default=None)
    p.add_argument("--controller", choices=("baseline_p", "cbf_qp"), default="cbf_qp")
    p.add_argument("--part-switch-depth-m", type=float, default=30.0)
    p.add_argument("--max-duration-s", type=float, default=95.0)
    p.add_argument("--dino-device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--dino-weights", type=Path, default=DEFAULT_DINO_WEIGHTS)
    p.add_argument("--dino-stats-episode", type=Path, default=DEFAULT_STATS_EPISODE)
    p.add_argument("--capture-interval-s", type=float, default=0.0667)
    p.add_argument("--rgb-width", type=int, default=1280)
    p.add_argument("--rgb-height", type=int, default=720)
    p.add_argument(
        "--template-corner",
        choices=("top_right", "bottom_right", "top_left", "bottom_left"),
        default="top_right",
        help="Corner of 1st-person FrontCamera view for the active template PiP inset",
    )
    p.add_argument("--launch-ue", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--close-ue", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--serve", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--rrd", type=Path, default=None, help="Serve an existing .rrd directly without flying")
    p.add_argument("--web-port", type=int, default=9090)
    p.add_argument("--grpc-port", type=int, default=9876)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.rrd is not None:
        serve_rrd(args.rrd, web_port=args.web_port, grpc_port=args.grpc_port)
        return

    summary = asyncio.run(
        record_live_servo_demo(
            mission_path=args.mission,
            target_id=args.target,
            view_name=args.view,
            out_dir=args.out_dir,
            address=args.address,
            roi_source=args.roi_source,
            selector_metadata_path=args.selector_metadata,
            controller=args.controller,
            part_switch_depth_m=args.part_switch_depth_m,
            max_duration_s=args.max_duration_s,
            dino_device=args.dino_device,
            dino_weights=args.dino_weights,
            dino_stats_episode=args.dino_stats_episode,
            launch_ue=args.launch_ue,
            close_ue=bool(args.close_ue or args.launch_ue),
            capture_interval_s=args.capture_interval_s,
            rgb_resolution=(args.rgb_width, args.rgb_height),
            template_corner=args.template_corner,
        )
    )
    print(json.dumps(summary["recorder_metrics"], indent=2, ensure_ascii=False), flush=True)
    if args.serve:
        serve_rrd(Path(summary["rrd_path"]), web_port=args.web_port, grpc_port=args.grpc_port)


if __name__ == "__main__":
    main()
