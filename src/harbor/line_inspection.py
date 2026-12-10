"""Task 3: Continuous linear surface inspection and damage localization.

The autonomous scan follows onboard RGB-D and odometry after visual approach.
A reference line and damage intervals are used to score captured frames offline.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from common.paths import CONFIGS, project_path
from common.runtime import configure_client_log
from common.sensors import decode as decode_depth_msg
from coordination.visual_servo import run_dino_visual_servo
from coordination.vlm import OllamaVLMClient, VLMImage, VLMResponse
from harbor.damage_template_selector import (
    DEFAULT_SELECTOR_MODEL,
    DamageTemplateSelector,
    OllamaReferringGrounder,
    RemoteGDINOLoraWorker,
)
from harbor.part_recheck import (
    DEFAULT_SSH_HOST,
    DEFAULT_SSH_KEY,
    _await_task,
    _camera_pose,
    _capture_rgbd,
    _load_harbor_runtime_scene,
    _midrange_reselect_options,
    _prepare_selected_template_async,
    _scene_label,
    _stage_drone_at_start,
    _strip_runtime_arrays,
    infer_scene_name,
    quat_wxyz_to_rot,
    ue_to_ned,
)
from harbor.recorder import HarborVideoRecorder


DEFAULT_LINE_CONFIG = CONFIGS / "missions" / "coastal_harbor_line_inspection.json"

LINE_FRAME_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "roof_visible": {"type": "boolean"},
        "has_roof_damage": {"type": "boolean"},
        "damage_u_start": {"type": "number"},
        "damage_u_end": {"type": "number"},
        "damage_description": {"type": "string"},
    },
    "required": [
        "roof_visible",
        "has_roof_damage",
        "damage_u_start",
        "damage_u_end",
        "damage_description",
    ],
}

LINE_FRAME_SYSTEM_PROMPT = (
    "你是沿海渔港仓库屋檐沿线连续巡检视觉分析员。当前图像是无人机沿仓库斜屋面一侧匀速飞行时拍下的单帧画面。\n"
    "请严格依据当前画面中央屋面坡段回答：\n"
    "1. roof_visible：画面中是否可见仓库斜坡屋面与屋檐。\n"
    "2. has_roof_damage：当前画面里是否能看到明显的屋面板掀翻卷曲、屋面板缺失破洞或暴露的屋架/檩条。\n"
    "   - 如果整个可见屋面都是平整连续的深色/灰色波纹板，没有破洞或掀翻，has_roof_damage 必须为 false。\n"
    "3. damage_u_start 与 damage_u_end（0.0 到 1.0 的图像水平归一化坐标，0.0=画面最左边缘，1.0=画面最右边缘）：\n"
    "   - 若 has_roof_damage 为 true，估计画面中屋面受损区（从最左端掀翻/破口边缘到最右端破口边缘）在图像水平方向所占的起止比例，满足 0.0 <= damage_u_start < damage_u_end <= 1.0；\n"
    "   - 若 has_roof_damage 为 false，两个都填 0.0。\n"
    "4. 严格按指定 JSON Schema 输出简体中文。"
)

_LINE_SURFACES = {
    "eave": "仓库斜屋面",
    "runway": "跑道道面",
    "residential_row": "成排住宅屋顶",
}


def _surface_mode(mode: str) -> str:
    normalized = "runway" if mode == "ground" else mode
    if normalized not in _LINE_SURFACES:
        raise ValueError(f"Unknown line inspection surface_mode: {mode!r}")
    return normalized


def get_line_frame_prompts(surface_mode: str, neutral_id: str, frame_idx: int, image_id: str) -> tuple[str, str]:
    mode = _surface_mode(surface_mode)
    user = f"巡检线编号：{neutral_id}，第 {frame_idx + 1} 帧（图像编号={image_id}）。\n"
    if mode == "eave":
        return LINE_FRAME_SYSTEM_PROMPT, user + "请检测当前帧仓库斜屋面是否存在掀翻、缺失破口或露梁损伤，并给出受损区在画面水平方向 [0.0, 1.0] 的起止比例。"
    defects = (
        "检查弹坑、道面碎裂、表层剥落与异物造成的破损。忽略道面标线与投影阴影。"
        if mode == "runway" else
        "检查瓦片或屋面板掀翻、破洞、屋脊坍塌。忽略屋间空档和外露地面。"
    )
    system = (
        f"你是{_LINE_SURFACES[mode]}沿线巡检分析员。只依据当前帧。{defects}"
        "用 roof_visible 表示巡检面是否可见，用 has_roof_damage 表示是否有损伤。"
        "受损时用 damage_u_start 与 damage_u_end 标出水平归一化范围，完好时均为 0。"
        "按 JSON Schema 输出简体中文。"
    )
    return system, user + f"请检查{_LINE_SURFACES[mode]}，报告可见损伤在画面水平方向 [0.0, 1.0] 的起止比例。"


def _robust_linear_trend(
    x: np.ndarray, values: np.ndarray, *, predict_at: np.ndarray | None = None,
) -> np.ndarray:
    """Theil–Sen slope and median intercept for unevenly visible line samples."""
    i, j = np.triu_indices(len(x), k=1)
    delta = x[j] - x[i]
    valid = np.abs(delta) > 1e-9
    slope = float(np.median((values[j[valid]] - values[i[valid]]) / delta[valid])) if np.any(valid) else 0.0
    return slope * (x if predict_at is None else predict_at) + float(np.median(values - slope * x))


def line_point_ue(line_spec: dict[str, Any], s_m: float) -> np.ndarray:
    o = np.asarray(line_spec["building_origin_ue_m"], dtype=float)
    ex = np.asarray(line_spec["axis_x_ue"], dtype=float)
    ey = np.asarray(line_spec["axis_y_ue"], dtype=float)
    ex = ex / np.linalg.norm(ex)
    ey = ey / np.linalg.norm(ey)
    lx = float(line_spec["local_x_at_s0_m"]) + float(s_m)
    pt = o + lx * ex + float(line_spec["eave_y_offset_m"]) * ey
    pt[2] = float(line_spec["eave_z_ue_m"])
    return pt


def flight_point_ned(line_spec: dict[str, Any], s_m: float) -> tuple[list[float], float]:
    o = np.asarray(line_spec["building_origin_ue_m"], dtype=float)
    ex = np.asarray(line_spec["axis_x_ue"], dtype=float)
    ey = np.asarray(line_spec["axis_y_ue"], dtype=float)
    ex = ex / np.linalg.norm(ex)
    ey = ey / np.linalg.norm(ey)
    lx = float(line_spec["local_x_at_s0_m"]) + float(s_m)
    p_ue = o + lx * ex + float(line_spec["flight_standoff_y_m"]) * ey
    p_ned = [float(p_ue[0]), float(p_ue[1]), -float(line_spec["flight_z_ue_m"])]
    # Look straight toward the roof eave (-ey direction)
    yaw_deg = math.degrees(math.atan2(-float(ey[1]), -float(ey[0])))
    return p_ned, yaw_deg


def project_line_point(
    *,
    pt_ue: np.ndarray,
    cam_pos_ned: list[float] | np.ndarray,
    cam_rot: np.ndarray,
    rgb_wh: tuple[int, int] = (1920, 1080),
    fov_deg: float = 90.0,
) -> dict[str, Any]:
    w, h = int(rgb_wh[0]), int(rgb_wh[1])
    fx = (w / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    pt_ned = np.array([float(pt_ue[0]), float(pt_ue[1]), -float(pt_ue[2])], dtype=float)
    v_cam = cam_rot.T @ (pt_ned - np.asarray(cam_pos_ned, dtype=float))
    z_cam = float(v_cam[0])
    if z_cam <= 0.25:
        return {"in_frame": False, "u_norm": None, "v_norm": None, "depth_m": z_cam, "gsd_cm_px": None}
    u_norm = (fx * (float(v_cam[1]) / z_cam) + w / 2.0) / w
    v_norm = (fx * (float(v_cam[2]) / z_cam) + h / 2.0) / h
    in_frame = (0.04 <= u_norm <= 0.96) and (0.04 <= v_norm <= 0.96)
    gsd_cm_px = (z_cam / fx) * 100.0
    return {
        "in_frame": in_frame,
        "u_norm": float(u_norm),
        "v_norm": float(v_norm),
        "depth_m": z_cam,
        "gsd_cm_px": float(gsd_cm_px),
    }


def evaluate_line_coverage_and_damage(
    *,
    frames: list[dict[str, Any]],
    line_spec: dict[str, Any],
    gt_damage_intervals: list[list[float]],
    rgb_wh: tuple[int, int] = (1920, 1080),
    fov_deg: float = 90.0,
    vote_threshold: float = 0.45,
) -> dict[str, Any]:
    """Compute line coverage ratio, missed segment count, and damage start/end localization error."""
    s_min = float(line_spec["s_min_m"])
    s_max = float(line_spec["s_max_m"])
    bin_m = float(line_spec.get("coverage_bin_m", 0.5))
    max_gsd = float(line_spec.get("max_gsd_cm_per_px", line_spec.get("max_gsd_cm", 3.0)))

    n_bins = int(round((s_max - s_min) / bin_m))
    centers = [s_min + (i + 0.5) * bin_m for i in range(n_bins)]
    bin_pts = [line_point_ue(line_spec, s) for s in centers]

    seen_counts = np.zeros(n_bins, dtype=int)
    dmg_votes = np.zeros(n_bins, dtype=int)

    for fr in frames:
        cam_p = fr["capture"]["cam_pos_ned"]
        cam_rot = quat_wxyz_to_rot(*fr["capture"]["cam_rot_wxyz"])
        vlm_res = fr.get("vlm_result") or {}
        damage_s = vlm_res.get("damage_s_intervals_m")
        damage_u = vlm_res.get("damage_u_spans")
        if damage_u is None and damage_s is None and vlm_res.get("has_roof_damage"):
            u0, u1 = sorted(float(vlm_res.get(key, 0.0)) for key in ("damage_u_start", "damage_u_end"))
            damage_u = [(u0, u1)]

        for idx, pt_ue in enumerate(bin_pts):
            proj = project_line_point(pt_ue=pt_ue, cam_pos_ned=cam_p, cam_rot=cam_rot, rgb_wh=rgb_wh, fov_deg=fov_deg)
            if proj["in_frame"] and proj["gsd_cm_px"] is not None and proj["gsd_cm_px"] <= max_gsd:
                seen_counts[idx] += 1
                if damage_u is not None:
                    if proj["u_norm"] is not None:
                        dmg_votes[idx] += any(a <= proj["u_norm"] <= b for a, b in damage_u)
                elif damage_s is not None:
                    dmg_votes[idx] += any(a <= centers[idx] <= b for a, b in damage_s)

    covered = seen_counts > 0
    coverage_ratio = float(covered.mean()) if n_bins > 0 else 0.0

    # Count contiguous uncovered segments
    missed_segments: list[list[float]] = []
    in_miss = False
    miss_start = 0
    for idx, cov in enumerate(covered):
        if not cov and not in_miss:
            in_miss = True
            miss_start = idx
        elif cov and in_miss:
            in_miss = False
            missed_segments.append([round(s_min + miss_start * bin_m, 2), round(s_min + idx * bin_m, 2)])
    if in_miss:
        missed_segments.append([round(s_min + miss_start * bin_m, 2), round(s_max, 2)])

    # Extract predicted damage intervals by vote fraction
    pred_flags = np.zeros(n_bins, dtype=bool)
    for idx in range(n_bins):
        if seen_counts[idx] > 0 and (dmg_votes[idx] / seen_counts[idx]) >= vote_threshold:
            pred_flags[idx] = True

    pred_intervals: list[list[float]] = []
    in_d = False
    d_start = 0
    for idx, flag in enumerate(pred_flags):
        if flag and not in_d:
            in_d = True
            d_start = idx
        elif not flag and in_d:
            in_d = False
            pred_intervals.append([round(s_min + d_start * bin_m, 2), round(s_min + idx * bin_m, 2)])
    if in_d:
        pred_intervals.append([round(s_min + d_start * bin_m, 2), round(s_max, 2)])

    # Compare against GT damage intervals (primary interval error + bin-level IoU)
    gt_flags = np.zeros(n_bins, dtype=bool)
    for idx, s in enumerate(centers):
        if any(a <= s <= b for a, b in gt_damage_intervals):
            gt_flags[idx] = True

    inter = int(np.logical_and(pred_flags, gt_flags).sum())
    union = int(np.logical_or(pred_flags, gt_flags).sum())
    iou = (inter / union) if union > 0 else 1.0

    start_err_m = None
    end_err_m = None
    length_err_m = None
    if gt_damage_intervals and pred_intervals:
        gt0 = gt_damage_intervals[0]
        # Pick longest predicted interval (or merged span)
        pred_main = max(pred_intervals, key=lambda iv: iv[1] - iv[0])
        start_err_m = round(abs(pred_main[0] - gt0[0]), 2)
        end_err_m = round(abs(pred_main[1] - gt0[1]), 2)
        length_err_m = round(abs((pred_main[1] - pred_main[0]) - (gt0[1] - gt0[0])), 2)

    return {
        "line_length_m": round(s_max - s_min, 2),
        "n_bins": n_bins,
        "bin_size_m": bin_m,
        "effective_coverage_ratio": round(coverage_ratio, 4),
        "missed_segment_count": len(missed_segments),
        "missed_segments_m": missed_segments,
        "mean_views_per_bin": round(float(seen_counts.mean()), 2),
        "gt_damage_intervals_m": gt_damage_intervals,
        "predicted_damage_intervals_m": pred_intervals,
        "damage_start_error_m": start_err_m,
        "damage_end_error_m": end_err_m,
        "damage_length_error_m": length_err_m,
        "damage_interval_iou": round(iou, 4),
        "bin_seen_counts": seen_counts.tolist(),
        "bin_damage_votes": dmg_votes.tolist(),
    }


def analyze_line_frame_rgbd(
    *,
    capture: dict[str, Any],
    line_spec: dict[str, Any],
    rgb_wh: tuple[int, int] = (1920, 1080),
    fov_deg: float = 90.0,
    residual_thresh_m: float | None = None,
    surface_mode: str | None = None,
) -> tuple[dict[str, Any], float]:
    """Standalone onboard roof-damage span detector using RGB-D depth residuals along the reference line.

    Requires zero VLM / zero server / zero GPU memory:
    - Intact roof plane has nearly constant residual `d_meas - dist_3d` along the slope (~+0.18 m).
    - Lifted/folded roof panels protrude toward the camera (negative residual, < baseline - 0.45 m).
    - Missing roof panels expose the building interior floor (large positive residual, > baseline + 0.45 m).
    """
    t0 = time.perf_counter()
    mode = _surface_mode(surface_mode if surface_mode is not None else line_spec.get("surface_mode", "eave"))
    if residual_thresh_m is None:
        thresholds = {"eave": 0.45, "runway": 0.22, "residential_row": 0.45}
        residual_thresh_m = float(line_spec.get("residual_thresh_m", thresholds[mode]))
    with np.load(capture["npz_path"]) as depth_file:
        depth = depth_file["depth_m"].astype(np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    dh, dw = depth.shape[:2]
    cam_p = np.asarray(capture["cam_pos_ned"], dtype=float)
    cam_rot = quat_wxyz_to_rot(*capture["cam_rot_wxyz"])

    s_min = float(line_spec["s_min_m"])
    s_max = float(line_spec["s_max_m"])
    samples: list[tuple[float, float]] = []  # (u_norm, residual_m)
    sample_positions = []
    sample_indices = []
    building_spans = line_spec.get("building_spans_m") if mode == "eave" else None
    inset = float(line_spec.get("depth_sample_inset_m", 0.0))
    outward = np.asarray(line_spec["axis_y_ue"], dtype=float)
    inward = -inset * outward / np.linalg.norm(outward)
    n_samples = max(97, int(math.ceil((s_max - s_min) / 0.35)) + 1)
    for sample_index, s in enumerate(np.linspace(s_min, s_max, n_samples)):
        if building_spans and not any(a <= s <= b for a, b in building_spans):
            continue
        pt_ue = line_point_ue(line_spec, float(s)) + inward
        pr = project_line_point(pt_ue=pt_ue, cam_pos_ned=cam_p, cam_rot=cam_rot, rgb_wh=rgb_wh, fov_deg=fov_deg)
        if not pr["in_frame"] or pr["u_norm"] is None or pr["v_norm"] is None:
            continue
        dist_3d = float(np.linalg.norm(ue_to_ned(pt_ue) - cam_p))
        du = int(np.clip(round(pr["u_norm"] * dw), 2, dw - 3))
        dv = int(np.clip(round(pr["v_norm"] * dh), 3, dh - 4))
        patch = depth[dv - 3 : dv + 4, du - 2 : du + 3]
        valid = patch[np.isfinite(patch) & (patch > 1.0) & (patch < 150.0)]
        if valid.size:
            samples.append((float(pr["u_norm"]), float(np.median(valid)) - dist_3d))
            sample_positions.append(s)
            sample_indices.append(sample_index)

    if len(samples) < 4:
        lat = (time.perf_counter() - t0) * 1000.0
        return (
            {
                "roof_visible": False,
                "has_roof_damage": False,
                "damage_u_start": 0.0,
                "damage_u_end": 0.0,
                "damage_description": "Insufficient roof depth samples." if mode == "eave" else "巡检面有效深度采样不足。",
            },
            lat,
        )

    residuals = np.array([r for _, r in samples], dtype=float)
    positions = np.asarray(sample_positions)
    valid_roof = np.ones(len(samples), dtype=bool)
    if mode == "eave":
        nominal = float(line_spec.get("nominal_depth_residual_m", 0.0))
        normal_like = residuals[np.abs(residuals - nominal) < 0.55]
        baseline = float(np.median(normal_like)) if normal_like.size >= 3 else (
            nominal if building_spans else float(np.median(residuals))
        )
        deviations = residuals - baseline
    elif mode == "runway":
        trend = _robust_linear_trend(positions, residuals)
        baseline = float(np.median(trend))
        deviations = residuals - trend
    else:
        gap_limit = float(line_spec.get("gap_drop_thresh_m", 2.5))
        # Compare against the shallower roof observations. Deep gaps do not belong in segment fits.
        trend = _robust_linear_trend(positions, residuals)
        roof_offset = float(np.percentile(residuals - trend, 25))
        valid_roof = residuals - trend - roof_offset < gap_limit
        deviations = np.zeros(len(samples))
        original = np.asarray(sample_indices)
        roof = np.flatnonzero(valid_roof)
        groups = np.split(roof, np.flatnonzero(np.diff(original[roof]) > 1) + 1)
        for indices in groups:
            if indices.size >= 4:
                values = residuals[indices]
                deviations[indices] = values - _robust_linear_trend(positions[indices], values)
        baseline = float(np.median(trend))
    flags = valid_roof & (np.abs(deviations) > residual_thresh_m)

    # Extract contiguous anomalous runs (min 3 consecutive samples, ignoring 1-sample gable-end drops)
    runs: list[tuple[int, int]] = []
    start_idx: int | None = None
    for i, flg in enumerate(flags):
        if (mode != "eave" or building_spans) and i > 0 and sample_indices[i] != sample_indices[i - 1] + 1 and start_idx is not None:
            if i - start_idx >= 3:
                runs.append((start_idx, i - 1))
            start_idx = None
        if flg and start_idx is None:
            start_idx = i
        elif not flg and start_idx is not None:
            if i - start_idx >= 3:
                runs.append((start_idx, i - 1))
            start_idx = None
    if start_idx is not None and len(flags) - start_idx >= 3:
        runs.append((start_idx, len(flags) - 1))

    if runs:
        # Pick the dominant contiguous damage run visible in this frame
        a, b = max(runs, key=lambda ab: ab[1] - ab[0])
        us_run = [samples[k][0] for k in range(a, b + 1)]
        u0, u1, has_d = min(us_run), max(us_run), True
        desc = f"RGB-D 深度平面异常（基线 {baseline:+.2f}m，连续异常 {b - a + 1} 点）"
        if mode == "runway":
            direction = "凹陷" if float(np.median(deviations[a : b + 1])) > 0.0 else "隆起"
            desc = f"RGB-D 道面{direction}（连续异常 {b - a + 1} 点）"
    else:
        u0, u1, has_d = 0.0, 0.0, False
        surface = "屋面" if mode == "eave" else _LINE_SURFACES[mode]
        desc = f"RGB-D {surface}深度平稳（基线 {baseline:+.2f}m）"

    lat = (time.perf_counter() - t0) * 1000.0
    return (
        {
            "roof_visible": bool(np.count_nonzero(valid_roof) >= 4),
            "has_roof_damage": has_d,
            "damage_u_start": round(float(u0), 3),
            "damage_u_end": round(float(u1), 3),
            "damage_description": desc,
            **({"damage_s_intervals_m": [[float(positions[a]), float(positions[b])] for a, b in runs]} if building_spans else {}),
        },
        lat,
    )


def _filter_small_mask_components(mask_u8: np.ndarray, min_area: int) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8)
    cleaned = np.zeros_like(mask_u8)
    for idx in range(1, num):
        if int(stats[idx, cv2.CC_STAT_AREA]) >= min_area:
            cleaned[labels == idx] = 255
    return cleaned


def _backproject_depth_ned(
    depth: np.ndarray,
    cam_pos_ned: list[float] | np.ndarray,
    cam_rot: np.ndarray,
    *,
    fov_deg: float = 90.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Backproject a perspective distance image into world NED coordinates."""
    h, w = depth.shape[:2]
    focal = 0.5 / math.tan(math.radians(fov_deg) / 2.0)
    aspect = w / h
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    ru = ((u - 0.5) / focal)[None, :]
    rv = ((v - 0.5) / (focal * aspect))[:, None]
    rn = np.sqrt(1.0 + ru * ru + rv * rv)
    valid = _valid_depth(depth)
    d = np.where(valid, depth, 0.0) / rn
    pts_cam = np.stack((d, d * ru, d * rv), axis=-1)
    pts_ned = pts_cam @ cam_rot.T + np.asarray(cam_pos_ned, dtype=np.float32)
    return pts_ned, valid


def _fill_component_with_border_closure(comp_u8: np.ndarray) -> np.ndarray:
    """Fill interior cavities of one component, including openings clipped by image borders."""
    h, w = comp_u8.shape[:2]
    closed = comp_u8.copy()
    top_xs = np.flatnonzero(closed[:2, :].any(axis=0))
    bot_xs = np.flatnonzero(closed[-2:, :].any(axis=0))
    left_ys = np.flatnonzero(closed[:, :2].any(axis=1))
    right_ys = np.flatnonzero(closed[:, -2:].any(axis=1))
    if top_xs.size >= 2:
        closed[0, top_xs[0] : top_xs[-1] + 1] = 255
    if bot_xs.size >= 2:
        closed[h - 1, bot_xs[0] : bot_xs[-1] + 1] = 255
    if left_ys.size >= 2:
        closed[left_ys[0] : left_ys[-1] + 1, 0] = 255
    if right_ys.size >= 2:
        closed[right_ys[0] : right_ys[-1] + 1, w - 1] = 255
    if top_xs.size and left_ys.size:
        closed[0, : top_xs[0] + 1] = 255
        closed[: left_ys[0] + 1, 0] = 255
    if top_xs.size and right_ys.size:
        closed[0, top_xs[-1] :] = 255
        closed[: right_ys[0] + 1, w - 1] = 255
    if bot_xs.size and left_ys.size:
        closed[h - 1, : bot_xs[0] + 1] = 255
        closed[left_ys[-1] :, 0] = 255
    if bot_xs.size and right_ys.size:
        closed[h - 1, bot_xs[-1] :] = 255
        closed[right_ys[-1] :, w - 1] = 255
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp_u8)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled


def _building_breach_mask_3d(
    depth: np.ndarray,
    cam_pos_ned: list[float] | np.ndarray,
    cam_rot: np.ndarray,
    *,
    fov_deg: float = 90.0,
) -> np.ndarray | None:
    """Cut out roof breach openings in 3D world height (enclosed by the intact upper roof/wall shell)."""
    small_d = cv2.resize(depth, (320, 180), interpolation=cv2.INTER_NEAREST)
    pts_ned, valid = _backproject_depth_ned(small_d, cam_pos_ned, cam_rot, fov_deg=fov_deg)
    alt_ue = -pts_ned[..., 2]
    vals = alt_ue[valid]
    if vals.size < 200:
        return None
    ground_z = float(np.percentile(vals, 15))
    elevated = valid & (alt_ue > ground_z + 1.5)
    if np.count_nonzero(elevated) < 200:
        return None
    roof_top_z = float(np.percentile(alt_ue[elevated], 92))
    shell_thresh = max(ground_z + 3.2, ground_z + 0.52 * (roof_top_z - ground_z))
    upper_shell = (valid & (alt_ue >= shell_thresh)).astype(np.uint8) * 255
    upper_closed = cv2.morphologyEx(upper_shell, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    num_u, lbl_u, stats_u, _ = cv2.connectedComponentsWithStats(upper_closed)
    upper_filled = np.zeros_like(upper_shell)
    for idx in range(1, num_u):
        if int(stats_u[idx, cv2.CC_STAT_AREA]) >= 400:
            comp_u8 = (lbl_u == idx).astype(np.uint8) * 255
            upper_filled |= _fill_component_with_border_closure(comp_u8)
    breach = ((upper_filled > 0) & (upper_shell == 0) & valid & (alt_ue < shell_thresh)).astype(np.uint8) * 255
    breach = cv2.morphologyEx(breach, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    breach = cv2.morphologyEx(breach, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    breach = _filter_small_mask_components(breach, min_area=60)
    return (breach > 0) if breach.any() else None


def _runway_crater_mask_3d(
    depth: np.ndarray,
    cam_pos_ned: list[float] | np.ndarray | None = None,
    cam_rot: np.ndarray | None = None,
    *,
    fov_deg: float = 90.0,
) -> np.ndarray | None:
    """Cut out 3D runway crater meshes via tilt-invariant camera-frame RANSAC ground-plane fit."""
    del cam_pos_ned, cam_rot  # Plane fit operates directly in camera 3D space, immune to pitch/roll tilt.
    small_d = cv2.resize(depth, (320, 180), interpolation=cv2.INTER_NEAREST)
    h, w = small_d.shape[:2]
    focal = 0.5 / math.tan(math.radians(fov_deg) / 2.0)
    aspect = w / h
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    v = (np.arange(h, dtype=np.float32) + 0.5) / h
    ru = ((u - 0.5) / focal)[None, :]
    rv = ((v - 0.5) / (focal * aspect))[:, None]
    rn = np.sqrt(1.0 + ru * ru + rv * rv)
    valid = _valid_depth(small_d)
    if np.count_nonzero(valid) < 500:
        return None
    d = np.where(valid, small_d, 0.0) / rn
    pts_cam = np.stack((d, d * ru, d * rv), axis=-1)

    sub_v = valid[::4, ::4]
    sub_pts = pts_cam[::4, ::4][sub_v].astype(np.float64)
    n_sub = len(sub_pts)
    if n_sub < 60:
        return None

    rng = np.random.default_rng(0)
    tri = rng.integers(0, n_sub, size=(48, 3))
    p0 = sub_pts[tri[:, 0]]
    p1 = sub_pts[tri[:, 1]]
    p2 = sub_pts[tri[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    ok = norms[:, 0] > 1e-4
    if not np.any(ok):
        return None
    normals = normals[ok] / norms[ok]
    p0 = p0[ok]
    flip = normals[:, 0] < 0
    normals[flip] *= -1.0
    offsets = np.sum(normals * p0, axis=1)

    signed = normals @ sub_pts.T - offsets[:, None]
    inlier_counts = np.sum(np.abs(signed) < 0.04, axis=1)
    best_k = int(np.argmax(inlier_counts))
    if int(inlier_counts[best_k]) < max(30, int(0.25 * n_sub)):
        return None

    n_vec = normals[best_k]
    d_off = float(offsets[best_k])
    resid = pts_cam[..., 0] * n_vec[0] + pts_cam[..., 1] * n_vec[1] + pts_cam[..., 2] * n_vec[2] - d_off
    for tol in (0.045, 0.032):
        inl_sub = valid[::2, ::2] & (np.abs(resid[::2, ::2]) < tol)
        if np.count_nonzero(inl_sub) < 150:
            break
        pts_in = pts_cam[::2, ::2][inl_sub].astype(np.float64)
        mean_p = pts_in.mean(axis=0)
        _, _, vh = np.linalg.svd(pts_in - mean_p, full_matrices=False)
        n_vec = vh[-1]
        if n_vec[0] < 0:
            n_vec = -n_vec
        d_off = float(n_vec @ mean_p)
        resid = pts_cam[..., 0] * n_vec[0] + pts_cam[..., 1] * n_vec[1] + pts_cam[..., 2] * n_vec[2] - d_off

    crater_raw = (valid & ((resid < -0.045) | (resid > 0.055))).astype(np.uint8) * 255
    crater_raw = cv2.morphologyEx(crater_raw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    crater_raw = cv2.morphologyEx(crater_raw, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(crater_raw)
    out = np.zeros_like(crater_raw)
    for idx in range(1, num):
        if int(stats[idx, cv2.CC_STAT_AREA]) >= 90:
            comp = labels == idx
            if float(np.percentile(np.abs(resid[comp]), 90)) >= 0.12:
                comp_u8 = comp.astype(np.uint8) * 255
                filled = _fill_component_with_border_closure(comp_u8)
                if int(np.count_nonzero(filled)) <= int(0.45 * filled.size):
                    out |= filled
                else:
                    out |= comp_u8
    return (out > 0) if out.any() else None


def _detect_road_damage(rgb, depth, plane, u, v, in_frame, spacing, *, return_boxes: bool = False):
    """Detect crater cores and neighboring cracks on a metric, rectified road grid."""
    spans = []
    bboxes = []
    mask_shape = (180, 320)
    damage_mask = np.zeros(mask_shape, dtype=np.uint8) if return_boxes else None
    dh, dw = depth.shape
    measured = cv2.remap(depth, u * dw - 0.5, v * dh - 0.5, cv2.INTER_LINEAR)
    residual = measured - np.linalg.norm(plane, axis=2)
    ground = in_frame & np.isfinite(residual) & (np.abs(residual) < 1.5)
    if ground.any():
        delta = np.abs(residual - np.median(residual[ground]))
        rgb_h, rgb_w = rgb.shape[:2]
        colors = cv2.remap(rgb, u * rgb_w - 0.5, v * rgb_h - 0.5, cv2.INTER_LINEAR)
        pavement = cv2.cvtColor(colors, cv2.COLOR_BGR2GRAY)
        narrow = cv2.morphologyEx(pavement, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        # Remove bright paint before measuring crater-scale contrast. The gray core and
        # its depth deviation seed the nearby thin cracks, suppressing unrelated joints.
        pavement = cv2.GaussianBlur(pavement, (0, 0), 3)
        pavement = cv2.morphologyEx(pavement, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        broad = cv2.morphologyEx(pavement, cv2.MORPH_BLACKHAT, np.ones((101, 101), np.uint8))
        neutral = np.ptp(colors, axis=2) <= np.maximum(10, 0.12 * pavement)
        seed = ground & neutral & ((broad >= 23) | ((broad >= 12) & (delta >= 0.035)))
        seed = cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(seed)
        cracks = ground & (narrow >= 24)
        hit_grid = np.zeros(u.shape, dtype=bool) if return_boxes else None
        for label, (x, y, width, height, area) in enumerate(stats[1:], start=1):
            if area * spacing**2 < 0.5 or max(width, height) > 3 * min(width, height):
                continue
            component = labels[y:y + height, x:x + width] == label
            if np.percentile(delta[y:y + height, x:x + width][component], 65) < 0.012:
                continue
            a, b = max(0, x - width), min(u.shape[1], x + 2 * width)
            r0, r1 = max(0, y - height), min(u.shape[0], y + 2 * height)
            columns = np.flatnonzero(cracks[r0:r1, a:b].sum(axis=0) >= 2) + a
            left = min(x, int(columns[0])) if columns.size else x
            right = max(x + width - 1, int(columns[-1])) if columns.size else x + width - 1
            spans.append((left, right))
            if return_boxes and hit_grid is not None:
                hit_grid[y:y + height, x:x + width] |= component
                hit_grid[r0:r1, a:b] |= cracks[r0:r1, a:b]
                rows = np.flatnonzero(cracks[r0:r1, a:b].sum(axis=1) >= 2) + r0
                top = min(y, int(rows[0])) if rows.size else y
                bottom = max(y + height - 1, int(rows[-1])) if rows.size else y + height - 1
                corners_u = [float(u[r, c]) for r in (top, bottom) for c in (left, right)]
                corners_v = [float(v[r, c]) for r in (top, bottom) for c in (left, right)]
                u0 = max(0.0, min(corners_u) - 0.01)
                v0 = max(0.0, min(corners_v) - 0.01)
                u1 = min(1.0, max(corners_u) + 0.01)
                v1 = min(1.0, max(corners_v) + 0.01)
                if u1 > u0 and v1 > v0:
                    bboxes.append([round(u0, 3), round(v0, 3), round(u1, 3), round(v1, 3)])
        if return_boxes and hit_grid is not None and hit_grid.any() and damage_mask is not None:
            mh, mw = mask_shape
            us = np.clip(np.rint(u[hit_grid] * (mw - 1)).astype(int), 0, mw - 1)
            vs = np.clip(np.rint(v[hit_grid] * (mh - 1)).astype(int), 0, mh - 1)
            damage_mask[vs, us] = 255
            damage_mask = cv2.morphologyEx(damage_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            damage_mask = cv2.dilate(damage_mask, np.ones((3, 3), np.uint8), iterations=1)
            damage_mask = _filter_small_mask_components(damage_mask, min_area=18)
    if return_boxes:
        return bool(ground.any()), spans, bboxes, (damage_mask > 0 if damage_mask is not None and damage_mask.any() else None)
    return bool(ground.any()), spans


def analyze_line_frame_hybrid(
    *, capture: dict[str, Any], line_spec: dict[str, Any],
    rgb_wh: tuple[int, int] = (1920, 1080), fov_deg: float = 90.0,
) -> tuple[dict[str, Any], float]:
    if _surface_mode(line_spec.get("surface_mode", "eave")) != "runway":
        return analyze_line_frame_rgbd(capture=capture, line_spec=line_spec, rgb_wh=rgb_wh, fov_deg=fov_deg)

    t0 = time.perf_counter()
    rgb = cv2.imread(str(capture["jpg_path"]))
    if rgb is None:
        raise FileNotFoundError(capture["jpg_path"])
    with np.load(capture["npz_path"]) as depth_file:
        depth = depth_file["depth_m"].astype(np.float32).squeeze()

    # Rectify the road onto its reference plane so filters have a fixed size in meters.
    start = float(line_spec["s_min_m"])
    end = float(line_spec["s_max_m"])
    origin = ue_to_ned(line_point_ue(line_spec, start))
    cam_p = np.asarray(capture["cam_pos_ned"], dtype=float)
    cam_rot = quat_wxyz_to_rot(*capture["cam_rot_wxyz"])
    along = ue_to_ned(line_spec["axis_x_ue"])
    side = ue_to_ned(line_spec["axis_y_ue"])
    along /= np.linalg.norm(along)
    side /= np.linalg.norm(side)
    focal = 0.5 / math.tan(math.radians(fov_deg) / 2.0)
    aspect = rgb_wh[0] / rgb_wh[1]
    rays = np.array([[1, u / focal, v / (focal * aspect)] for u in (-0.5, 0.5) for v in (-0.5, 0.5)]) @ cam_rot.T
    floor_rays = rays[rays[:, 2] > 0.1]
    spans = []
    visible = False
    if floor_rays.size:
        corners = cam_p + floor_rays * ((origin[2] - cam_p[2]) / floor_rays[:, 2:3])
        corner_s = start + (corners - origin) @ along
        spacing = 0.045
        samples_s = np.arange(max(start, corner_s.min()), min(end, corner_s.max()), spacing)
        if samples_s.size >= 3:
            half_width = min(10.0, float(line_spec.get("road_width_m", 22.0)) * 0.46)
            offsets = np.arange(-half_width, half_width + spacing, spacing)
            base = (origin - cam_p) @ cam_rot
            plane = (base + (samples_s[None, :, None] - start) * (along @ cam_rot)
                     + offsets[:, None, None] * (side @ cam_rot)).astype(np.float32)
            u = (0.5 + focal * plane[..., 1] / np.maximum(plane[..., 0], 0.1)).astype(np.float32)
            v = (0.5 + focal * aspect * plane[..., 2] / np.maximum(plane[..., 0], 0.1)).astype(np.float32)
            in_frame = (plane[..., 0] > 0.1) & (u > 0.04) & (u < 0.96) & (v > 0.04) & (v < 0.96)
            visible, columns = _detect_road_damage(rgb, depth, plane, u, v, in_frame, spacing)
            spans = [[float(samples_s[left]), float(samples_s[right])] for left, right in columns]

    endpoints = [project_line_point(pt_ue=line_point_ue(line_spec, s), cam_pos_ned=cam_p, cam_rot=cam_rot,
                                    rgb_wh=rgb_wh, fov_deg=fov_deg)["u_norm"] for span in spans for s in span]
    us = [u for u in endpoints if u is not None]
    return {
        "roof_visible": visible, "has_roof_damage": bool(spans), "damage_s_intervals_m": spans,
        "damage_u_start": round(max(0.0, min(us)), 3) if us else 0.0,
        "damage_u_end": round(min(1.0, max(us)), 3) if us else 0.0,
        "damage_description": f"RGB 与深度道面异常（{len(spans)} 段）" if spans else "道面无连续异常",
    }, (time.perf_counter() - t0) * 1000.0


def _depth_image(capture: dict[str, Any]) -> np.ndarray:
    depth = capture.get("depth_arr")
    if depth is None:
        with np.load(capture["npz_path"]) as depth_file:
            depth = depth_file["depth_m"]
    return np.asarray(depth[..., 0] if depth.ndim == 3 else depth, dtype=np.float32)


def _valid_depth(depth: np.ndarray) -> np.ndarray:
    return np.isfinite(depth) & (depth > 0.2) & (depth < 500.0)


def _central_patch(image: np.ndarray, u0: float, u1: float, v0: float, v1: float) -> np.ndarray:
    height, width = image.shape[:2]
    return image[int(v0 * height):math.ceil(v1 * height), int(u0 * width):math.ceil(u1 * width)]


def _nadir_depth(
    depth: np.ndarray, focal: float, aspect: float, cam_rot: np.ndarray | None = None,
) -> tuple[float | None, bool]:
    """Measure nadir vertical ground clearance and check whether the center rays agree on a ground plane."""
    height, width = depth.shape
    ray_u = ((np.arange(width) + 0.5) / width - 0.5) / focal
    ray_v = ((np.arange(height) + 0.5) / height - 0.5) / (focal * aspect)
    center = _central_patch(depth, 0.4, 0.6, 0.4, 0.6)
    valid = _valid_depth(center)
    if np.count_nonzero(valid) < max(4, center.size * 0.6):
        return None, False
    ray_norm = np.sqrt(1.0 + ray_v[:, None] ** 2 + ray_u[None, :] ** 2)
    if cam_rot is not None:
        ru = _central_patch(np.broadcast_to(ray_u[None, :], (height, width)), 0.4, 0.6, 0.4, 0.6)
        rv = _central_patch(np.broadcast_to(ray_v[:, None], (height, width)), 0.4, 0.6, 0.4, 0.6)
        rn = _central_patch(ray_norm, 0.4, 0.6, 0.4, 0.6)
        # World +Z (down) component of each unit camera ray
        down_cos = (cam_rot[2, 0] + cam_rot[2, 1] * ru + cam_rot[2, 2] * rv) / rn
        vertical = center * np.maximum(down_cos, 0.2)
    else:
        vertical = center / _central_patch(ray_norm, 0.4, 0.6, 0.4, 0.6)
    low, high = np.percentile(vertical[valid], [10, 90])
    agl = float(np.median(vertical[valid]))
    # Tolerate shallow runway craters (up to ~0.6 m) and brief braking tilt while still rejecting walls/cliffs.
    return agl, bool(high - low < max(2.0, 0.12 * agl))


def _tarmac_fraction(rgb: np.ndarray) -> float:
    strip = _central_patch(rgb, 0.35, 0.65, 0.4, 0.6)
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    sat = hsv[..., 1]
    val = hsv[..., 2]
    return float(np.mean((sat <= 75) & (val >= 25) & (val <= 240)))


def _damage_span_result(
    visible: bool, spans: list[list[float]], description: str,
    bboxes: list[list[float]] | None = None,
    damage_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "roof_visible": visible,
        "has_roof_damage": bool(spans),
        "damage_u_start": min(a for a, _ in spans) if spans else 0.0,
        "damage_u_end": max(b for _, b in spans) if spans else 0.0,
        "damage_u_spans": spans,
        "damage_description": description,
    }
    if bboxes is not None:
        res["damage_bboxes_norm"] = bboxes
    if damage_mask is not None:
        res["damage_mask"] = damage_mask
    return res


def analyze_line_frame_rgbd_local(
    *, capture: dict[str, Any], surface_mode: str = "eave",
    rgb_wh: tuple[int, int] = (1920, 1080), fov_deg: float = 90.0,
    residual_thresh_m: float | None = None,
) -> tuple[dict[str, Any], float]:
    """Find contiguous depth deviations across the observed surface in image coordinates."""
    t0 = time.perf_counter()
    mode = _surface_mode(surface_mode)
    runway = mode == "runway"
    threshold = (0.22 if runway else 0.45) if residual_thresh_m is None else residual_thresh_m
    depth = _depth_image(capture)
    focal = 0.5 / math.tan(math.radians(fov_deg) / 2.0)
    aspect = rgb_wh[0] / rgb_wh[1]
    height, width = depth.shape
    columns = np.arange(math.ceil(0.06 * width), math.floor(0.94 * width))
    columns = columns[np.linspace(0, len(columns) - 1, 161, dtype=int)] if len(columns) > 161 else columns
    u = (columns + 0.5) / width
    v0, v1 = (0.43, 0.57) if runway else (0.42, 0.58)
    row0, row1 = int(v0 * height), math.ceil(v1 * height)
    band = depth[row0:row1, columns]
    ray_norm_sq = 1.0 + ((u - 0.5) / focal) ** 2
    if runway:
        v = (np.arange(row0, row1) + 0.5) / height
        ray_norm_sq = ray_norm_sq + (((v - 0.5) / (focal * aspect)) ** 2)[:, None]
    valid = _valid_depth(band)
    z = np.ma.median(np.ma.array(band / np.sqrt(ray_norm_sq), mask=~valid), axis=0).filled(np.nan)
    foreground = np.isfinite(z) & (valid.sum(axis=0) >= max(1, band.shape[0] * 0.5))
    trend_all: np.ndarray | None = None
    if not runway and np.count_nonzero(foreground) >= 4:
        # Use shallow intact roof columns to fit the slope, then trim only off-building background
        # outside the leftmost/rightmost roof columns so deep interior roof breaches stay flagged.
        gap_drop_thresh_m = 4.0
        near = foreground & (z <= np.percentile(z[foreground], 25) + gap_drop_thresh_m)
        if np.count_nonzero(near) >= 4:
            trend_all = _robust_linear_trend(u[near], z[near], predict_at=u)
            offset = z - trend_all
            on_roof = foreground & (offset <= np.percentile(offset[near], 25) + gap_drop_thresh_m)
            roof_idx = np.flatnonzero(on_roof)
            if roof_idx.size >= 4:
                foreground[:roof_idx[0]] = False
                foreground[roof_idx[-1] + 1:] = False
            else:
                foreground = on_roof
        else:
            foreground = near
    visible = bool(np.count_nonzero(foreground) >= 4)
    spans = []
    bboxes: list[list[float]] = []
    pixel_mask = np.zeros((height, width), dtype=np.uint8)
    if visible:
        trend = trend_all[foreground] if trend_all is not None else _robust_linear_trend(u[foreground], z[foreground])
        trend_full = np.full(len(u), np.nan, dtype=float)
        trend_full[foreground] = trend
        flags = np.zeros(len(u), dtype=bool)
        flags[foreground] = np.abs(z[foreground] - trend) > threshold
        indices = np.flatnonzero(flags)
        runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1) if indices.size else []
        edges = np.r_[u[0], (u[:-1] + u[1:]) / 2.0, u[-1]]
        vr_min, vr_max = int(0.12 * height), math.ceil(0.88 * height)
        intact_idx = np.flatnonzero(foreground & ~flags)
        row_ref_full: np.ndarray | None = None
        if intact_idx.size >= 4:
            cols_ok = columns[intact_idx]
            rn_ok = np.sqrt(1.0 + ((u[intact_idx] - 0.5) / focal) ** 2)[None, :]
            ok_patch = depth[vr_min:vr_max, cols_ok]
            ok_valid = _valid_depth(ok_patch)
            z_ok = np.where(ok_valid, ok_patch / rn_ok, np.nan)
            row_ref_full = np.nanmedian(z_ok, axis=1)
        for run in runs:
            if len(run) < 3:
                continue
            u0 = round(float(edges[run[0]]), 3)
            u1 = round(float(edges[run[-1] + 1]), 3)
            spans.append([u0, u1])
            cols_run = columns[run]
            rn_run = np.sqrt(1.0 + ((u[run] - 0.5) / focal) ** 2)[None, :]
            patch = depth[vr_min:vr_max, cols_run]
            p_valid = _valid_depth(patch)
            z_patch = np.where(p_valid, patch / rn_run, np.nan)
            if row_ref_full is not None:
                row_dmg = np.nanmedian(z_patch, axis=1)
                row_anom = np.isfinite(row_ref_full) & np.isfinite(row_dmg) & (np.abs(row_dmg - row_ref_full) > threshold)
            else:
                dev_mask = p_valid & (np.abs(z_patch - trend_full[run][None, :]) > threshold)
                row_anom = dev_mask.mean(axis=1) >= 0.30
            band_top = max(0, row0 - vr_min)
            band_bot = min(vr_max - vr_min - 1, row1 - 1 - vr_min)
            band_hits = np.flatnonzero(row_anom[band_top : band_bot + 1])
            if band_hits.size:
                top_r = band_top + int(band_hits[0])
                bot_r = band_top + int(band_hits[-1])
            else:
                top_r, bot_r = band_top, band_bot
            while top_r > 0 and row_anom[top_r - 1]:
                top_r -= 1
            while bot_r + 1 < len(row_anom) and row_anom[bot_r + 1]:
                bot_r += 1
            bv0 = max(0.0, (vr_min + top_r) / height - 0.015)
            bv1 = min(1.0, (vr_min + bot_r + 1) / height + 0.015)
            bboxes.append([u0, round(bv0, 3), u1, round(bv1, 3)])
            # Build exact pixel-level mask inside the contiguous anomaly region.
            c0 = max(0, int(round(u0 * width)))
            c1 = min(width, int(round(u1 * width)))
            r_start = vr_min + top_r
            r_end = vr_min + bot_r + 1
            if c1 > c0 and r_end > r_start:
                sub_cols = np.arange(c0, c1)
                sub_u = (sub_cols + 0.5) / width
                sub_rn = np.sqrt(1.0 + ((sub_u - 0.5) / focal) ** 2)[None, :]
                sub_d = depth[r_start:r_end, c0:c1]
                sub_valid = _valid_depth(sub_d)
                sub_z = np.where(sub_valid, sub_d / sub_rn, np.nan)
                if row_ref_full is not None:
                    ref_slice = row_ref_full[top_r : bot_r + 1, None]
                    diff = sub_z - ref_slice
                    # Exclude distant off-building grass/sky (> +12 m past roof) while keeping roof breaches.
                    sub_hit = sub_valid & np.isfinite(ref_slice) & (np.abs(diff) > threshold) & (diff < 12.0)
                else:
                    ref_val = float(np.nanmedian(trend_full[run]))
                    diff = sub_z - ref_val
                    sub_hit = sub_valid & (np.abs(diff) > threshold) & (diff < 12.0)
                pixel_mask[r_start:r_end, c0:c1] |= sub_hit.astype(np.uint8) * 255
    damage_mask: np.ndarray | None = None
    if not runway and spans and capture.get("cam_pos_ned") is not None and capture.get("cam_rot_wxyz") is not None:
        cam_rot = quat_wxyz_to_rot(*capture["cam_rot_wxyz"])
        damage_mask = _building_breach_mask_3d(depth, capture["cam_pos_ned"], cam_rot, fov_deg=fov_deg)
    if damage_mask is None and pixel_mask.any():
        small = cv2.resize(pixel_mask, (320, 180), interpolation=cv2.INTER_NEAREST)
        small = cv2.morphologyEx(small, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        small = _filter_small_mask_components(small, min_area=36)
        if small.any():
            damage_mask = small > 0
    desc = f"RGB-D 深度异常（{len(spans)} 段）" if spans else "巡检面深度平稳" if visible else "巡检面有效深度采样不足"
    return _damage_span_result(visible, spans, desc, bboxes=bboxes, damage_mask=damage_mask), (time.perf_counter() - t0) * 1000.0


def analyze_line_frame_hybrid_local(
    *, capture: dict[str, Any], rgb_wh: tuple[int, int] = (1920, 1080),
    fov_deg: float = 90.0, road_width_m: float = 20.0,
) -> tuple[dict[str, Any], float]:
    """Rectify nadir RGB-D on a metric horizontal plane in the camera's local axes (zero line_spec)."""
    t0 = time.perf_counter()
    rgb = cv2.imread(str(capture["jpg_path"]))
    if rgb is None:
        raise FileNotFoundError(capture["jpg_path"])
    depth = _depth_image(capture)
    focal = 0.5 / math.tan(math.radians(fov_deg) / 2.0)
    aspect = rgb_wh[0] / rgb_wh[1]
    cam_rot = quat_wxyz_to_rot(*capture["cam_rot_wxyz"]) if capture.get("cam_rot_wxyz") else None
    agl, planar = _nadir_depth(depth, focal, aspect, cam_rot=cam_rot)
    spans = []
    bboxes: list[list[float]] = []
    damage_mask: np.ndarray | None = None
    visible = False
    if agl is not None and planar:
        spacing = 0.045
        half_along = 0.46 * agl / focal
        half_side = min(10.0, 0.46 * road_width_m, 0.46 * agl / (focal * aspect))
        along = np.arange(-half_along, half_along + spacing, spacing, dtype=np.float32)
        side = np.arange(-half_side, half_side + spacing, spacing, dtype=np.float32)
        if len(along) >= 3 and len(side) >= 3:
            if cam_rot is not None:
                # Use camera orientation to rectify onto the true horizontal ground plane even under braking tilt.
                along_w = np.array([cam_rot[0, 1], cam_rot[1, 1], 0.0], dtype=float)
                norm_a = float(np.linalg.norm(along_w))
                along_w = along_w / norm_a if norm_a > 1e-6 else np.array([0.0, 1.0, 0.0])
                side_w = np.array([-along_w[1], along_w[0], 0.0], dtype=float)
                base_cam = (np.array([0.0, 0.0, agl]) @ cam_rot).astype(np.float32)
                a_cam = (along_w @ cam_rot).astype(np.float32)
                s_cam = (side_w @ cam_rot).astype(np.float32)
                plane = base_cam + along[None, :, None] * a_cam + side[:, None, None] * s_cam
                u = (0.5 + focal * plane[..., 1] / np.maximum(plane[..., 0], 0.1)).astype(np.float32)
                v = (0.5 + focal * aspect * plane[..., 2] / np.maximum(plane[..., 0], 0.1)).astype(np.float32)
                in_frame = (plane[..., 0] > 0.1) & (u > 0.04) & (u < 0.96) & (v > 0.04) & (v < 0.96)
                visible, columns, bboxes, damage_mask = _detect_road_damage(
                    rgb, depth, plane, u, v, in_frame, spacing, return_boxes=True,
                )
                mid_r = len(side) // 2
                spans = sorted(
                    [round(float(np.clip(min(u[mid_r, a], u[mid_r, b]), 0.0, 1.0)), 3),
                     round(float(np.clip(max(u[mid_r, a], u[mid_r, b]), 0.0, 1.0)), 3)]
                    for a, b in columns
                )
            else:
                y_cam, minus_z_cam = np.meshgrid(along, side)
                plane = np.stack((np.full_like(y_cam, agl), y_cam, -minus_z_cam), axis=2)
                u = 0.5 + focal * y_cam / agl
                v = 0.5 - focal * aspect * minus_z_cam / agl
                in_frame = (u > 0.04) & (u < 0.96) & (v > 0.04) & (v < 0.96)
                visible, columns, bboxes, damage_mask = _detect_road_damage(
                    rgb, depth, plane, u, v, in_frame, spacing, return_boxes=True,
                )
                spans = sorted([round(float(u[0, a]), 3), round(float(u[0, b]), 3)] for a, b in columns)
    if spans and cam_rot is not None and capture.get("cam_pos_ned") is not None:
        mask_3d = _runway_crater_mask_3d(depth, capture["cam_pos_ned"], cam_rot, fov_deg=fov_deg)
        if mask_3d is not None:
            damage_mask = mask_3d
    result = _damage_span_result(
        visible, spans, f"RGB 与深度道面异常（{len(spans)} 段）" if spans else "道面无连续异常",
        bboxes=bboxes, damage_mask=damage_mask,
    )
    result["tarmac_fraction"] = round(_tarmac_fraction(rgb), 4)
    return result, (time.perf_counter() - t0) * 1000.0


def analyze_line_frame(
    *,
    vlm_client: OllamaVLMClient | None,
    neutral_id: str,
    frame_idx: int,
    image_path: Path,
    surface_mode: str = "eave",
) -> VLMResponse:
    mode = _surface_mode(surface_mode)
    view_type = "沿屋檐连续巡检帧" if mode == "eave" else f"{_LINE_SURFACES[mode]}沿线巡检帧"
    img = VLMImage(image_id=f"{neutral_id}-F{frame_idx:02d}", view_type=view_type, image_path=image_path)
    system_prompt, user_prompt = get_line_frame_prompts(mode, neutral_id, frame_idx, img.image_id)
    if vlm_client is None:
        t0 = time.perf_counter()
        res = {
            "roof_visible": True,
            "has_roof_damage": False,
            "damage_u_start": 0.0,
            "damage_u_end": 0.0,
            "damage_description": "Mock intact roof." if mode == "eave" else f"模拟{_LINE_SURFACES[mode]}完好。",
        }
        return VLMResponse(res, json.dumps(res, ensure_ascii=False), "mock", (time.perf_counter() - t0) * 1000.0)
    parsed, raw_http, latency_ms = vlm_client._call_chat(
        system_prompt, user_prompt, [img], LINE_FRAME_SCHEMA
    )
    has_dmg = bool(parsed.get("has_roof_damage", False))
    u0 = float(np.clip(float(parsed.get("damage_u_start", 0.0)), 0.0, 1.0)) if has_dmg else 0.0
    u1 = float(np.clip(float(parsed.get("damage_u_end", 0.0)), 0.0, 1.0)) if has_dmg else 0.0
    if has_dmg and u1 <= u0 + 0.02:
        u0, u1 = 0.25, 0.75
    cleaned = {
        "roof_visible": bool(parsed.get("roof_visible", True)),
        "has_roof_damage": has_dmg,
        "damage_u_start": round(u0, 3),
        "damage_u_end": round(u1, 3),
        "damage_description": str(parsed.get("damage_description", "")).strip(),
    }
    return VLMResponse(cleaned, raw_http, vlm_client.model_name, latency_ms)


def _draw_strip_summary(frames: list[dict[str, Any]], metrics: dict[str, Any], out_path: Path) -> None:
    tiles = []
    for fr in frames:
        img = cv2.imread(fr["capture"]["jpg_path"])
        if img is None:
            continue
        tile = cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA)
        v = fr.get("vlm_result") or {}
        if v.get("has_roof_damage"):
            if v.get("damage_bboxes_norm"):
                for u0, v0, u1, v1 in v["damage_bboxes_norm"]:
                    x0, x1 = round(u0 * 480), round(u1 * 480)
                    y0, y1 = max(32, round(v0 * 270)), min(268, round(v1 * 270))
                    cv2.rectangle(tile, (x0, y0), (x1, y1), (0, 60, 255), 3)
            else:
                for a, b in v.get("damage_u_spans", [(v["damage_u_start"], v["damage_u_end"])]):
                    x0, x1 = round(a * 480), round(b * 480)
                    cv2.rectangle(tile, (x0, 34), (x1, 266), (0, 60, 255), 3)
        cv2.rectangle(tile, (0, 0), (480, 30), (20, 20, 20), -1)
        lbl = f"s={fr['s_target_m']:.1f}m dmg={v.get('has_roof_damage')} [{v.get('damage_u_start',0):.2f},{v.get('damage_u_end',0):.2f}]"
        cv2.putText(tile, lbl, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return
    cols = 4
    rows = int(math.ceil(len(tiles) / cols))
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((270, 480, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def _load_line_matcher(device: str | None) -> Any:
    from coordination.visual_servo import SharedDinoMatcher

    return SharedDinoMatcher(device=None if device == "auto" else device)


async def _approach_line(
    *, client, drone, cfg, mode, approach_dir, matcher, selector, collision_flags,
    recorder, controller, cbf_overrides, initial_assess_mode,
) -> dict[str, Any]:
    approach = cfg["approach"]
    drone_id, camera_id, neutral_id = cfg["drone_id"], cfg["camera_id"], cfg["neutral_id"]
    col_before = collision_flags[drone_id]
    approach_dir.mkdir(parents=True, exist_ok=True)
    oblique_pitch = float(approach["camera_pitch_deg"])
    result: dict[str, Any] = {"ready": False}
    await _stage_drone_at_start(
        drone, approach["start_ned"], float(approach["yaw_deg"]), oblique_pitch, precise=True,
    )
    if collision_flags[drone_id] != col_before:
        return {**result, "stop_reason": "approach_collision"}
    far = _capture_rgbd(drone, camera_id, approach_dir / "oblique_far")
    result["capture"] = _strip_runtime_arrays(far)
    is_road = mode == "runway"
    defer_assessment = initial_assess_mode == "midrange"
    if recorder is not None:
        recorder.set_status(neutral_id, "远端斜视选框")
    image_path, template, metadata = await _prepare_selected_template_async(
        far, approach_dir / "selector", selector, target_id=cfg["target_id"],
        capture_role="task3_oblique_far", detect_only=defer_assessment, is_road=is_road,
    )
    result["template"] = metadata
    if collision_flags[drone_id] != col_before:
        return {**result, "stop_reason": "approach_collision"}

    servo_defaults = {
        "stop_dist_m": 22.0, "slow_dist_m": 36.0, "close_range_m": 26.0, "close_speed_mps": 1.2,
        "v_forward_mps": 2.2, "v_down_mps": 2.4, "k_vert": 1.25, "allow_climb": True,
        "min_alt_m": 10.0, "max_alt_m": 120.0,
        "min_peak": 0.22, "max_duration_s": 90.0, "enable_span_aware_stop_dist": False,
        "part_switch_depth_m": 30.0, "part_standoff_settle_s": 4.0,
        **(cfg.get("approach_servo_defaults") or {}),
    }
    midrange_options = {}
    if defer_assessment or (metadata.get("selector") or {}).get("selection_status") == "intact_d0":
        midrange_options = _midrange_reselect_options(
            selector, metadata, approach_dir / "selector_midrange", cfg["target_id"],
            float(servo_defaults["part_switch_depth_m"]), stop_on_intact_d0=True, is_road=is_road,
        )
    servo = await run_dino_visual_servo(
        client=client, drone=drone, drone_id=drone_id, target_id=neutral_id, matcher=matcher,
        template_image_path=image_path, collision_flags=collision_flags, recorder=recorder,
        servo_cfg={
            **servo_defaults, **template,
            "camera_pitch_deg": oblique_pitch, "camera_fov_deg": float(cfg["camera_fov_deg"]),
            "controller": controller, "cbf_config": dict(cbf_overrides or {}),
        },
        **midrange_options,
    )
    servo_trace = approach_dir / "approach_servo_trace.json"
    servo_trace.write_text(json.dumps(servo, ensure_ascii=False, indent=2), encoding="utf-8")
    servo_stop = servo["stop_reason"]
    result.update({k: v for k, v in servo.items() if k != "trace"})
    result.update(servo_stop_reason=servo_stop, servo_trace_path=str(servo_trace))
    if collision_flags[drone_id] != col_before or servo_stop == "collision_guard":
        return {**result, "stop_reason": "approach_collision"}

    tracking = servo.get("part_tracking") or {}
    midrange = servo.get("midrange_reselect") or {}
    switched = (
        midrange.get("status") == "triggered_switched"
        and (midrange.get("selector") or {}).get("selection_status") in {"grounded", "override"}
    )
    if defer_assessment:
        confirmed = switched and tracking.get("final_stage") == "part"
    else:
        confirmed = template["part_tracking"] is not None or switched
    if not confirmed or servo_stop == "midrange_intact_d0":
        return {**result, "stop_reason": "no_confirmed_line_damage"}
    if servo_stop not in {"range_confirmed", "standoff_settled"}:
        return result

    final_ned = _drone_position_ned(drone).tolist()
    if collision_flags[drone_id] != col_before:
        return {**result, "stop_reason": "approach_collision"}
    return {
        **result, "ready": True, "stop_reason": "approach_ready", "final_pose_ned": final_ned,
        "horizontal_advance_m": math.dist(far["drone_pos_ned"][:2], final_ned[:2]),
        "descent_m": final_ned[2] - far["drone_pos_ned"][2],
    }


def _drone_position_ned(drone: Any) -> np.ndarray:
    position = drone.get_ground_truth_kinematics()["pose"]["position"]
    return np.array([float(position[axis]) for axis in "xyz"])


def _facade_depth(depth: np.ndarray) -> float | None:
    strip = _central_patch(depth, 0.4, 0.6, 0.3, 0.75)
    valid = _valid_depth(strip)
    if np.count_nonzero(valid) < max(4, strip.size * 0.25):
        return None
    return float(np.percentile(strip[valid], 25))


def _analyze_autonomous_frame(
    *, capture: dict[str, Any], detector: str, mode: str, vlm_client: OllamaVLMClient | None,
    neutral_id: str, frame_index: int, rgb_wh: tuple[int, int], fov_deg: float, road_width_m: float,
) -> tuple[dict[str, Any], float]:
    if detector == "hybrid" and mode == "runway":
        return analyze_line_frame_hybrid_local(capture=capture, rgb_wh=rgb_wh, fov_deg=fov_deg, road_width_m=road_width_m)
    if detector in {"rgbd", "hybrid"}:
        return analyze_line_frame_rgbd_local(capture=capture, surface_mode=mode, rgb_wh=rgb_wh, fov_deg=fov_deg)
    response = analyze_line_frame(
        vlm_client=vlm_client, neutral_id=neutral_id, frame_idx=frame_index,
        image_path=Path(capture["jpg_path"]), surface_mode=mode,
    )
    return response.result, response.latency_ms


class _LiveLineCutoutTracker:
    """Streams live 3D depth-cutout masks synced by simulation timestamp to HarborVideoRecorder."""

    def __init__(
        self,
        *,
        client: Any,
        drone: Any,
        camera_id: str,
        mode: str,
        fov_deg: float,
        recorder: HarborVideoRecorder,
    ) -> None:
        self._client = client
        self._drone = drone
        self._camera_id = camera_id
        self._mode = mode
        self._fov_deg = float(fov_deg)
        self._recorder = recorder
        self._topic: str | None = None
        self._lock = threading.Lock()
        self._latest_msg: dict[str, Any] | None = None
        self._event = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _on_depth(self, _topic: str, msg: dict[str, Any]) -> None:
        with self._lock:
            self._latest_msg = msg
        self._event.set()

    def _compute_and_push(self, msg: dict[str, Any]) -> None:
        depth = np.asarray(decode_depth_msg(msg), dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[..., 0]
        if self._mode == "runway":
            mask = _runway_crater_mask_3d(depth, fov_deg=self._fov_deg)
        else:
            if not all(("rot_" + k) in msg for k in ("w", "x", "y", "z")):
                return
            q = [float(msg["rot_" + k]) for k in ("w", "x", "y", "z")]
            if not all(math.isfinite(v) for v in q) or not (0.9 < math.sqrt(sum(v * v for v in q)) < 1.1):
                return
            cam_rot = quat_wxyz_to_rot(*q)
            cam_pos = [
                float(msg.get("pos_x", 0.0)),
                float(msg.get("pos_y", 0.0)),
                float(msg.get("pos_z", 0.0)),
            ]
            mask = _building_breach_mask_3d(depth, cam_pos, cam_rot, fov_deg=self._fov_deg)
        ts = int(msg.get("time_stamp", 0))
        self._recorder.set_line_overlay({
            "has_roof_damage": bool(mask is not None),
            "damage_mask": mask,
            "time_stamp": ts,
        })

    def _worker(self) -> None:
        last_ts: int | None = None
        while not self._stop.is_set():
            if not self._event.wait(timeout=0.1):
                continue
            self._event.clear()
            with self._lock:
                msg = self._latest_msg
            if msg is None:
                continue
            ts = int(msg.get("time_stamp", 0))
            if ts == last_ts:
                continue
            last_ts = ts
            try:
                self._compute_and_push(msg)
            except Exception:
                pass

    def start(self) -> bool:
        sensors = getattr(self._drone, "sensors", None)
        if not isinstance(sensors, dict):
            return False
        cam_sensors = sensors.get(self._camera_id)
        if not isinstance(cam_sensors, dict) or "depth_camera" not in cam_sensors:
            return False
        self._topic = cam_sensors["depth_camera"]
        self._stop.clear()
        self._event.clear()
        self._client.subscribe(self._topic, self._on_depth)
        self._thread = threading.Thread(target=self._worker, name="line-live-cutout", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()
        self._event.set()
        if self._topic is not None:
            try:
                self._client.unsubscribe(self._topic)
            except Exception:
                pass
            self._topic = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._recorder.set_line_overlay(None)


async def _run_autonomous_line_scan(
    *, drone, drone_id: str, camera_id: str, neutral_id: str, mode: str, approach: dict[str, Any],
    detector: str, vlm_client: OllamaVLMClient | None, frame_dir: Path, rgb_wh: tuple[int, int],
    fov_deg: float, collision_flags: dict[str, int], recorder: HarborVideoRecorder | None, t_fly: float,
    client: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    runway = mode == "runway"
    heading = float(approach["yaw_deg"])
    yaw = math.radians(heading - 90.0 if runway else heading)
    pitch = -90.0 if runway else float(approach.get("scan_camera_pitch_deg", -35.0))
    spacing = float(approach.get("sample_spacing_m", 2.5 if runway else 2.3))
    speed = float(approach.get("cruise_speed_mps", 2.5 if runway else 2.2))
    limit = float(approach.get("max_scan_distance_m", 300.0) if runway else approach.get("max_scan_half_span_m", 45.0))
    target_agl = float(approach.get("target_agl_m", 20.0))
    end_jump = float(approach.get("eave_end_depth_jump_m", 5.0))
    road_width = float(approach.get("road_width_m", 20.0))
    if not all(math.isfinite(value) and value > 0 for value in (spacing, speed, limit, target_agl, end_jump)):
        raise ValueError("Autonomous scan distances, speeds and depth thresholds must be positive and finite")
    focal = 0.5 / math.tan(math.radians(fov_deg) / 2.0)
    aspect = rgb_wh[0] / rgb_wh[1]
    heading_rad = math.radians(heading)
    forward = np.array([math.cos(heading_rad), math.sin(heading_rad)])
    left = np.array([forward[1], -forward[0]])
    col_before = collision_flags[drone_id]
    frames: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {"scan_mode": "autonomous_coordinate_free"}

    live_tracker: _LiveLineCutoutTracker | None = (
        _LiveLineCutoutTracker(
            client=client, drone=drone, camera_id=camera_id, mode=mode, fov_deg=fov_deg, recorder=recorder,
        )
        if (recorder is not None and client is not None and mode in {"eave", "runway"})
        else None
    )
    live_active = False

    def collided() -> bool:
        return collision_flags[drone_id] != col_before

    async def run_motion(command, timeout: float) -> str | None:
        if collided():
            return "scan_collision"
        motion = asyncio.create_task(_await_task(command, timeout_s=timeout))
        try:
            while not motion.done() and not collided():
                await asyncio.wait((motion,), timeout=0.15)
            if collided():
                drone.cancel_last_task()
                return "scan_collision"
            if await motion is False:
                return "scan_motion_failed"
        except asyncio.TimeoutError:
            drone.cancel_last_task()
            return "scan_motion_timeout"
        except asyncio.CancelledError:
            drone.cancel_last_task()
            raise
        finally:
            if not motion.done():
                motion.cancel()
            await asyncio.gather(motion, return_exceptions=True)
        return None

    async def move(target: np.ndarray) -> str | None:
        if recorder is not None and not live_active:
            recorder.set_line_overlay(None)
        timeout = float(np.linalg.norm(target - _drone_position_ned(drone))) / speed + 10.0
        reason = await run_motion(
            lambda cb: drone.move_to_position_async(
                *target.tolist(), speed, timeout_sec=timeout, yaw_is_rate=False, yaw=yaw, callback=cb,
            ),
            timeout + 2.0,
        )
        if reason is None:
            await asyncio.sleep(0.35)
        return "scan_collision" if collided() else reason

    def capture(stem: Path) -> dict[str, Any]:
        # Keep unusable observations so the end-of-surface logic can count them.
        return _capture_rgbd(drone, camera_id, stem, require_usable=False)

    async def observe(s: float, cap: dict[str, Any]) -> dict[str, Any]:
        index = len(frames)
        result, latency = _analyze_autonomous_frame(
            capture=cap, detector=detector, mode=mode, vlm_client=vlm_client, neutral_id=neutral_id,
            frame_index=index, rgb_wh=rgb_wh, fov_deg=fov_deg, road_width_m=road_width,
        )
        stored_result = {k: v for k, v in result.items() if k != "damage_mask"}
        frames.append({
            "frame_index": index, "s_target_m": round(s, 3), "s_along_m": round(s, 3),
            "t_s": round(time.monotonic() - t_fly, 2), "capture": _strip_runtime_arrays(cap),
            "vlm_result": stored_result, "vlm_latency_ms": round(latency, 1),
        })
        if recorder is not None:
            recorder.set_status(neutral_id, "自主沿线扫描 · 发现受损区" if result["has_roof_damage"] else "自主沿线扫描")
            if not live_active:
                recorder.set_line_overlay(result)
                if result["has_roof_damage"]:
                    await asyncio.sleep(0.45)
        return result

    stop = await run_motion(
        lambda cb: drone.rotate_to_yaw_async(yaw, timeout_sec=8.0, callback=cb),
        12.0,
    )
    if stop is not None:
        return frames, {**metadata, "scan_stop_reason": stop}
    if drone.set_camera_pose(camera_id, _camera_pose(pitch)) is False:
        return frames, {**metadata, "scan_stop_reason": "scan_camera_pose_failed"}
    await asyncio.sleep(0.4)
    if collided():
        return frames, {**metadata, "scan_stop_reason": "scan_collision"}

    if runway:
        if recorder is not None:
            recorder.set_status(neutral_id, "切正俯视校高")
        initial = capture(frame_dir / "nadir_agl")
        init_rot = quat_wxyz_to_rot(*initial["cam_rot_wxyz"]) if initial.get("cam_rot_wxyz") else None
        agl, planar = _nadir_depth(_depth_image(initial), focal, aspect, cam_rot=init_rot)
        metadata["initial_measured_agl_m"] = agl
        metadata["target_agl_m"] = target_agl
        scan_z = float(_drone_position_ned(drone)[2])
        if agl is not None and planar and abs(agl - target_agl) > 0.15:
            height_target = _drone_position_ned(drone)
            height_target[2] -= target_agl - agl
            scan_z = float(height_target[2])
            stop = await move(height_target)
            if stop is not None:
                return frames, {**metadata, "scan_stop_reason": stop}

        distance = 0.0
        off_surface = 0
        if live_tracker is not None:
            live_active = live_tracker.start()
        try:
            while True:
                cap = capture(frame_dir / f"frame_{len(frames):03d}")
                result = await observe(distance, cap)
                cap_rot = quat_wxyz_to_rot(*cap["cam_rot_wxyz"]) if cap.get("cam_rot_wxyz") else None
                agl, planar = _nadir_depth(_depth_image(cap), focal, aspect, cam_rot=cap_rot)
                if distance == 0.0:
                    metadata["measured_agl_m"] = agl
                tarmac = result.get("tarmac_fraction")
                if tarmac is None:
                    tarmac = _tarmac_fraction(cv2.imread(str(cap["jpg_path"])))
                on_surface = planar and tarmac >= 0.20
                off_surface = off_surface + 1 if distance > 0 and not on_surface else 0
                if collided():
                    stop = "scan_collision"
                    break
                if off_surface >= 3:
                    stop = "surface_end_reached"
                    break
                if distance >= limit - 1e-3:
                    stop = "max_scan_distance_reached"
                    break
                current = _drone_position_ned(drone)
                target = current.copy()
                target[:2] += min(spacing, limit - distance) * forward
                if on_surface and agl is not None and abs(agl - target_agl) > 1.2:
                    scan_z = float(current[2] + np.clip(0.6 * (agl - target_agl), -1.5, 1.5))
                target[2] = scan_z
                stop = await move(target)
                if stop is not None:
                    break
                advance = float(np.linalg.norm(_drone_position_ned(drone)[:2] - current[:2]))
                if advance < 1e-3:
                    stop = "scan_no_progress"
                    break
                distance += advance
        finally:
            if live_tracker is not None:
                live_tracker.stop()
            elif recorder is not None:
                recorder.set_line_overlay(None)
        return frames, {**metadata, "scan_stop_reason": stop, "scan_distance_m": round(distance, 3)}

    anchor = _drone_position_ned(drone)
    if live_tracker is not None:
        live_active = live_tracker.start()
    try:
        cap = capture(frame_dir / "frame_000")
        anchor_depth = _facade_depth(_depth_image(cap))
        await observe(0.0, cap)
        metadata.update(anchor_depth_m=anchor_depth, left_span_m=0.0, right_span_m=0.0)
        if anchor_depth is None:
            stop = "scan_collision" if collided() else "scan_anchor_depth_invalid"
            return frames, {**metadata, "scan_stop_reason": stop}

        for label, sign in (("left", -1), ("right", 1)):
            direction = -sign * left
            span = 0.0
            gap_steps = 0
            depth = anchor_depth
            for step in range(1, math.ceil(limit / spacing) + 1):
                offset = min(step * spacing, limit)
                current = _drone_position_ned(drone)
                correction = 0.0 if gap_steps or depth is None else float(np.clip(0.6 * (depth - anchor_depth), -1.5, 1.5))
                along_heading = float((current[:2] - anchor[:2]) @ forward) if span else 0.0
                target = anchor.copy()
                target[:2] += offset * direction + (along_heading + correction) * forward
                stop = await move(target)
                if stop is not None:
                    break
                cap = capture(frame_dir / f"frame_{len(frames):03d}")
                span = float((_drone_position_ned(drone)[:2] - anchor[:2]) @ direction)
                await observe(sign * span, cap)
                if collided():
                    stop = "scan_collision"
                    break
                depth = _facade_depth(_depth_image(cap))
                gap_steps = gap_steps + 1 if depth is None or depth > anchor_depth + end_jump else 0
                if gap_steps >= 2:
                    stop = "surface_end_reached"
                    break
            else:
                stop = "max_scan_half_span_reached"
            metadata[f"{label}_span_m"] = round(max(0.0, span), 3)
            metadata[f"{label}_stop_reason"] = stop
            if stop not in {"surface_end_reached", "max_scan_half_span_reached"}:
                break
        if stop in {"surface_end_reached", "max_scan_half_span_reached"}:
            if metadata["left_stop_reason"] != metadata["right_stop_reason"]:
                stop = "sweeps_completed"
        frames.sort(key=lambda frame: frame["s_along_m"])
        return frames, {**metadata, "scan_stop_reason": stop}
    finally:
        if live_tracker is not None:
            live_tracker.stop()
        elif recorder is not None:
            recorder.set_line_overlay(None)


async def run_line_inspection(
    *,
    cfg: dict[str, Any],
    address: str,
    out_dir: Path,
    vlm_client: OllamaVLMClient | None,
    detector: str = "rgbd",
    replay_from: Path | None = None,
    record_video: bool = False,
    selector: DamageTemplateSelector | None = None,
    initial_assess_mode: str = "far",
    controller: str = "baseline_p",
    cbf_overrides: dict[str, Any] | None = None,
    dino_device: str | None = None,
) -> dict[str, Any]:
    if replay_from is None and cfg.get("current_scene_compatible") is False:
        raise ValueError("This historical line profile is retired for the current scene; use the current runway catalog.")
    use_approach = replay_from is None and cfg.get("approach") is not None
    if use_approach:
        # Existing configs may store the surface label with the evaluation line.
        mode = _surface_mode(cfg.get("surface_mode") or cfg["approach"].get("surface_mode")
                             or cfg["line_spec"].get("surface_mode", "eave"))
        if mode not in {"eave", "runway"}:
            raise ValueError(f"Autonomous line scanning does not support surface_mode={mode!r}")
    else:
        spec = dict(cfg["line_spec"])
        mode = _surface_mode(spec.get("surface_mode", cfg.get("surface_mode", "eave")))
        spec["surface_mode"] = mode
        if detector == "hybrid" and mode == "runway" and cfg.get("source_catalog"):
            catalog = json.loads(project_path(cfg["source_catalog"]).read_text(encoding="utf-8"))
            for target in catalog.get("targets", []):
                if target["target_id"] == cfg["target_id"] and "width_m" in target:
                    spec.setdefault("road_width_m", target["width_m"])
                    break
    onboard_detector = {"rgbd": analyze_line_frame_rgbd, "hybrid": analyze_line_frame_hybrid}.get(detector)
    scan_metadata: dict[str, Any] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    video_info: dict[str, Any] | None = None
    approach_result: dict[str, Any] | None = None

    if replay_from is not None:
        prev = json.loads((replay_from / "summary.json").read_text(encoding="utf-8"))
        if prev.get("scan_mode") == "autonomous_coordinate_free":
            scan_metadata = {
                key: prev[key] for key in (
                    "scan_mode", "scan_stop_reason", "scan_distance_m", "initial_measured_agl_m",
                    "measured_agl_m", "target_agl_m", "anchor_depth_m", "left_span_m", "right_span_m",
                    "left_stop_reason", "right_stop_reason",
                ) if key in prev
            }
            mode = _surface_mode(prev.get("surface_mode", mode))
        frames = [
            {
                "frame_index": fr["frame_index"],
                "s_target_m": fr["s_target_m"],
                **({"s_along_m": fr["s_along_m"]} if "s_along_m" in fr else {}),
                "t_s": fr["t_s"],
                "capture": fr["capture"],
            }
            for fr in prev["frames"]
        ]
        for frame in frames:
            for key in ("jpg_path", "npz_path"):
                if key in frame["capture"]:
                    old_path = Path(frame["capture"][key])
                    if not old_path.is_file():
                        frame["capture"][key] = str((replay_from / "frames" / old_path.name).resolve())
        flight_duration_s = float(prev.get("flight_duration_s", 0.0))
        col_delta = int(prev.get("collisions", 0))
    else:
        from projectairsim import Drone, ProjectAirSimClient, World

        configure_client_log(out_dir)
        scene_path = project_path(cfg["scene_config"])
        matcher = None
        if use_approach:
            if selector is None:
                raise ValueError("An online damage selector is required for the oblique approach")
            matcher = _load_line_matcher(dino_device)
            runtime_scene = _load_harbor_runtime_scene(scene_path, enable_depth_stream=True, dino_device=matcher.device)
        else:
            runtime_scene = _load_harbor_runtime_scene(scene_path, enable_depth_stream=False)
        (out_dir / "runtime-scene.json").write_text(json.dumps(runtime_scene, indent=2), encoding="utf-8")

        client = ProjectAirSimClient(address)
        drone_id = cfg["drone_id"]
        collision_flags = {drone_id: 0}
        frames = []

        try:
            client.connect()
            client.socket_services.recv_timeout = 60000
            world = World.__new__(World)
            world.client = client
            world.sim_instance_idx = -1
            world.load_scene(runtime_scene, delay_after_load_sec=2)
            drone = Drone(client, world, drone_id)
            if "collision_info" in drone.robot_info:
                def _on_col(_t: str, _m: dict[str, Any]) -> None:
                    collision_flags[drone_id] += 1
                client.subscribe(drone.robot_info["collision_info"], _on_col)

            drone.enable_api_control()
            drone.arm()
            try:
                await _await_task(lambda cb: drone.takeoff_async(timeout_sec=20, callback=cb), timeout_s=28.0)
            except Exception:
                pass

            if not use_approach:
                s_min = float(spec["s_min_m"])
                s_max = float(spec["s_max_m"])
                spacing = float(spec["sample_spacing_m"])
                n_pts = int(round((s_max - s_min) / spacing)) + 1
                s_samples = [round(s_min + (s_max - s_min) * i / max(n_pts - 1, 1), 2) for i in range(n_pts)]
                pitch_deg = float(spec["camera_pitch_deg"])
                speed_mps = float(spec["cruise_speed_mps"])
                start_ned, yaw_deg = flight_point_ned(spec, s_samples[0])
                await _stage_drone_at_start(drone, start_ned, yaw_deg, pitch_deg)
            col_before = collision_flags[drone_id]
            t_fly = time.monotonic()
            rec: HarborVideoRecorder | None = None
            if record_video:
                surface_title = {"eave": "屋檐沿线", "runway": "跑道沿线", "residential_row": "屋顶沿线"}[mode]
                rec = HarborVideoRecorder(
                    out_dir / "line_inspection.mp4",
                    title=f"{_scene_label(infer_scene_name(cfg))} · {surface_title}巡检",
                    record_frame_times=True,
                )
                rec.set_status(cfg["neutral_id"], "高空斜视抵近" if use_approach else "沿线连续扫描")
                rec.attach_streams(client, drone)
                rec.start()

            try:
                if use_approach:
                    approach_result = await _approach_line(
                        client=client, drone=drone, cfg=cfg, mode=mode, approach_dir=out_dir / "approach",
                        matcher=matcher, selector=selector, collision_flags=collision_flags, recorder=rec,
                        controller=controller, cbf_overrides=cbf_overrides, initial_assess_mode=initial_assess_mode,
                    )
                    if approach_result["ready"]:
                        frames, scan_metadata = await _run_autonomous_line_scan(
                            drone=drone, drone_id=drone_id, camera_id=cfg["camera_id"], neutral_id=cfg["neutral_id"],
                            mode=mode, approach=cfg["approach"], detector=detector, vlm_client=vlm_client,
                            frame_dir=out_dir / "frames", rgb_wh=tuple(cfg["rgb_resolution"]),
                            fov_deg=float(cfg["camera_fov_deg"]), collision_flags=collision_flags,
                            recorder=rec, t_fly=t_fly, client=client,
                        )
                else:
                    for idx, s_val in enumerate(s_samples):
                        pt_ned, pt_yaw_deg = flight_point_ned(spec, s_val)
                        if rec is not None:
                            rec.set_status(cfg["neutral_id"], f"沿线飞往 s={s_val:.1f}m ({idx+1}/{len(s_samples)})")
                        if idx > 0:
                            await _await_task(
                                lambda cb, p=pt_ned: drone.move_to_position_async(
                                    p[0], p[1], p[2], speed_mps, timeout_sec=18.0, callback=cb
                                ),
                                timeout_s=25.0,
                            )
                            try:
                                await _await_task(
                                    lambda cb, y=math.radians(pt_yaw_deg): drone.rotate_to_yaw_async(y, timeout_sec=8.0, callback=cb),
                                    timeout_s=12.0,
                                )
                            except Exception:
                                pass
                            await asyncio.sleep(0.35)

                        cap = _capture_rgbd(drone, cfg["camera_id"], out_dir / "frames" / f"frame_{idx:02d}_s{s_val:.1f}m")
                        cap_clean = _strip_runtime_arrays(cap)
                        fr_item: dict[str, Any] = {
                            "frame_index": idx,
                            "s_target_m": s_val,
                            "t_s": round(time.monotonic() - t_fly, 2),
                            "capture": cap_clean,
                        }
                        if onboard_detector is not None:
                            live_res, live_lat = onboard_detector(
                                capture=cap_clean,
                                line_spec=spec,
                                rgb_wh=tuple(cfg["rgb_resolution"]),
                                fov_deg=float(cfg["camera_fov_deg"]),
                            )
                            fr_item["vlm_latency_ms"] = round(live_lat, 1)
                            fr_item["vlm_result"] = live_res
                            if rec is not None:
                                rec.set_line_overlay(live_res)
                                rec.set_status(
                                    cfg["neutral_id"],
                                    f"s={s_val:.1f}m {'检测到破损' if live_res['has_roof_damage'] else '未见破损'}",
                                )
                        frames.append(fr_item)
                        print(f"[LineInspect] frame {idx+1}/{len(s_samples)} s={s_val:.1f}m pos={cap['drone_pos_ned']}", flush=True)
            finally:
                if rec is not None:
                    video_info = rec.stop()

            flight_duration_s = round(time.monotonic() - t_fly, 2)
            col_delta = collision_flags[drone_id] - col_before
        finally:
            client.disconnect()

    if use_approach:
        spec = {**cfg["line_spec"], "surface_mode": mode}

    # Score live results as captured. Replays rerun the selected detector.
    for fr in frames:
        if "vlm_result" not in fr:
            if scan_metadata:
                res, lat_ms = _analyze_autonomous_frame(
                    capture=fr["capture"], detector=detector, mode=mode, vlm_client=vlm_client,
                    neutral_id=cfg["neutral_id"], frame_index=fr["frame_index"],
                    rgb_wh=tuple(cfg["rgb_resolution"]), fov_deg=float(cfg["camera_fov_deg"]),
                    road_width_m=float((cfg.get("approach") or {}).get("road_width_m", 20.0)),
                )
            elif onboard_detector is not None:
                res, lat_ms = onboard_detector(capture=fr["capture"], line_spec=spec,
                                              rgb_wh=tuple(cfg["rgb_resolution"]), fov_deg=float(cfg["camera_fov_deg"]))
            else:
                resp = analyze_line_frame(
                    vlm_client=vlm_client, neutral_id=cfg["neutral_id"], frame_idx=fr["frame_index"],
                    image_path=Path(fr["capture"]["jpg_path"]), surface_mode=mode,
                )
                res, lat_ms = resp.result, resp.latency_ms
            fr.update(vlm_result={k: v for k, v in res.items() if k != "damage_mask"}, vlm_latency_ms=round(lat_ms, 1))
        res, lat_ms = fr["vlm_result"], fr["vlm_latency_ms"]
        print(
            f"  [{detector.upper()} F{fr['frame_index']:02d} s={fr['s_target_m']:.1f}m] "
            f"dmg={res['has_roof_damage']} span=[{res['damage_u_start']}, {res['damage_u_end']}] ({lat_ms:.1f}ms)",
            flush=True,
        )

    gt_intervals = cfg["evaluation_gt"]["damage_intervals_m"]
    if approach_result is not None and not approach_result["ready"]:
        metrics = {
            "line_length_m": round(float(spec["s_max_m"]) - float(spec["s_min_m"]), 2),
            "effective_coverage_ratio": 0.0,
            "mean_views_per_bin": 0.0,
            "missed_segment_count": 0,
            "missed_segments_m": [],
            "gt_damage_intervals_m": gt_intervals,
            "predicted_damage_intervals_m": [],
            "damage_start_error_m": None,
            "damage_end_error_m": None,
            "damage_interval_iou": 0.0 if gt_intervals else 1.0,
            "skipped_scan_reason": approach_result["stop_reason"],
        }
    else:
        metrics = evaluate_line_coverage_and_damage(
            frames=frames,
            line_spec=spec,
            gt_damage_intervals=gt_intervals,
            rgb_wh=tuple(cfg["rgb_resolution"]),
            fov_deg=float(cfg["camera_fov_deg"]),
        )
        _draw_strip_summary(frames, metrics, out_dir / "line_inspection_grid.jpg")

    report = {
        "finished_at": datetime.now().isoformat(),
        "address": address,
        "target_id": cfg["target_id"],
        "surface_mode": mode,
        "detector": detector,
        "initial_assess_mode": initial_assess_mode,
        "approach": approach_result,
        **scan_metadata,
        "vlm_model": f"none (onboard_{detector})" if onboard_detector else (vlm_client.model_name if vlm_client else "mock"),
        "flight_duration_s": flight_duration_s,
        "total_wall_time_s": round(time.monotonic() - t0, 2),
        "num_frames": len(frames),
        "collisions": int(col_delta),
        "video": video_info,
        "metrics": metrics,
        "frames": frames,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [
        "# 任务 3 沿线连续巡检报告",
        "",
        f"- 巡检对象：`{cfg['target_id']}`（{_LINE_SURFACES[mode]}，0.0 – {metrics['line_length_m']} m）",
        f"- 巡检面模式：`{mode}`",
        f"- 检测方式：`{detector}`（模型：`{report['vlm_model']}`）",
        f"- 飞行耗时：`{flight_duration_s} s`，采集帧数：`{len(frames)}`，空中碰撞：`{col_delta}`",
        f"- **有效覆盖率**：`{metrics['effective_coverage_ratio']*100:.1f}%`（平均每 0.5 m 区段被 `{metrics['mean_views_per_bin']}` 帧覆盖）",
        f"- **漏拍区段数**：`{metrics['missed_segment_count']}`（`{metrics['missed_segments_m']}`）",
        f"- **损伤区间真值**：`{metrics['gt_damage_intervals_m']}` m",
        f"- **损伤区间估计**：`{metrics['predicted_damage_intervals_m']}` m",
        f"- **起点误差 / 终点误差 / IoU**：`{metrics['damage_start_error_m']} m` / `{metrics['damage_end_error_m']} m` / `{metrics['damage_interval_iou']}`",
    ]
    if approach_result is not None:
        md.append(f"- 高空斜视接近（`{initial_assess_mode}`）：`{approach_result['stop_reason']}`")
    if scan_metadata:
        md.append(f"- 扫线模式 `{scan_metadata['scan_mode']}`，停机原因 `{scan_metadata['scan_stop_reason']}`")
        if "anchor_depth_m" in scan_metadata:
            md.append(
                f"- 锚点深度 `{scan_metadata['anchor_depth_m']} m`，"
                f"向左 `{scan_metadata['left_span_m']} m`，向右 `{scan_metadata['right_span_m']} m`"
            )
        if "measured_agl_m" in scan_metadata:
            md.append(
                f"- 校高后实测离地 `{scan_metadata['measured_agl_m']} m`，"
                f"前进 `{scan_metadata['scan_distance_m']} m`"
            )
    md.append("")
    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Task 3: Continuous Linear Surface Inspection")
    p.add_argument("--config", type=Path, default=DEFAULT_LINE_CONFIG)
    p.add_argument("--address", default="172.21.192.1")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--detector",
        choices=("rgbd", "hybrid", "vlm"),
        default="rgbd",
        help="Per-frame detector: 'rgbd' for onboard depth, 'hybrid' for onboard road RGB and depth, or 'vlm'.",
    )
    p.add_argument(
        "--replay-from",
        type=Path,
        default=None,
        help="Optional existing Task-3 run directory to replay offline without connecting to UE.",
    )
    p.add_argument("--vlm", choices=("none", "ollama", "mock"), default="none")
    p.add_argument("--model", default="qwen3.5:9b")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.add_argument("--ssh-host", default=DEFAULT_SSH_HOST)
    p.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)
    p.add_argument("--selector-model", default=DEFAULT_SELECTOR_MODEL)
    p.add_argument("--initial-assess-mode", choices=("far", "midrange"), default="far")
    p.add_argument("--controller", choices=("baseline_p", "cbf_qp"), default="baseline_p")
    p.add_argument("--dino-device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--cbf-depth", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cbf-memory", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--think", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--record-video", action=argparse.BooleanOptionalAction, default=False)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    vlm_client = None
    if args.detector == "vlm" and args.vlm == "ollama":
        vlm_client = OllamaVLMClient(
            model_name=args.model,
            base_url=args.ollama_url,
            ssh_host=args.ssh_host.strip() if args.ssh_host else None,
            ssh_key=args.ssh_key.strip() if args.ssh_host else None,
            think=args.think,
            temperature=0.1,
            timeout_s=110.0,
        )
    selector = None
    if cfg.get("approach") is not None and args.replay_from is None:
        selector = DamageTemplateSelector(
            RemoteGDINOLoraWorker(args.ssh_host, args.ssh_key),
            OllamaReferringGrounder(args.ssh_host, args.ssh_key, args.selector_model),
        )
    try:
        asyncio.run(
            run_line_inspection(
                cfg=cfg,
                address=args.address,
                out_dir=args.out,
                vlm_client=vlm_client,
                detector=args.detector,
                replay_from=args.replay_from,
                record_video=args.record_video,
                selector=selector,
                initial_assess_mode=args.initial_assess_mode,
                controller=args.controller,
                cbf_overrides={
                    "enable_depth_cbf": args.cbf_depth,
                    "enable_obstacle_memory": args.cbf_memory,
                },
                dino_device=args.dino_device,
            )
        )
    finally:
        if selector is not None:
            selector.close()


if __name__ == "__main__":
    main()
