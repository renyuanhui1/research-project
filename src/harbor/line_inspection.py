"""Coastal Harbor Task 3: Continuous Linear Eave Inspection & Damage Boundary Localization.

Flies continuously from s = 0 m to s = 32.2 m along a warehouse roof eave, capturing
synchronized RGB-D frames at fixed along-track spacing, then evaluates:
1. Effective coverage ratio & missed-segment count via independent camera-to-line projection
2. Continuous along-track damage localization (start/end boundary error in meters & interval IoU)
   by fusing VLM per-frame horizontal damage-span detections projected onto the reference line.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from common.paths import CONFIGS, project_path
from common.runtime import configure_client_log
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
    _stage_drone_at_start,
    _strip_runtime_arrays,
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


def _robust_linear_trend(x: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Theil–Sen slope and median intercept for unevenly visible line samples."""
    i, j = np.triu_indices(len(x), k=1)
    delta = x[j] - x[i]
    valid = np.abs(delta) > 1e-9
    slope = float(np.median((values[j[valid]] - values[i[valid]]) / delta[valid])) if np.any(valid) else 0.0
    return slope * x + float(np.median(values - slope * x))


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
        has_dmg = bool(vlm_res.get("has_roof_damage", False))
        damage_s = vlm_res.get("damage_s_intervals_m")
        u0 = float(vlm_res.get("damage_u_start", 0.0))
        u1 = float(vlm_res.get("damage_u_end", 0.0))
        if u1 < u0:
            u0, u1 = u1, u0

        for idx, pt_ue in enumerate(bin_pts):
            proj = project_line_point(pt_ue=pt_ue, cam_pos_ned=cam_p, cam_rot=cam_rot, rgb_wh=rgb_wh, fov_deg=fov_deg)
            if proj["in_frame"] and proj["gsd_cm_px"] is not None and proj["gsd_cm_px"] <= max_gsd:
                seen_counts[idx] += 1
                if damage_s is not None:
                    dmg_votes[idx] += any(a <= centers[idx] <= b for a, b in damage_s)
                elif has_dmg and proj["u_norm"] is not None and (u0 <= proj["u_norm"] <= u1):
                    dmg_votes[idx] += 1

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
            dh, dw = depth.shape
            measured = cv2.remap(depth, u * dw - 0.5, v * dh - 0.5, cv2.INTER_LINEAR)
            residual = measured - np.linalg.norm(plane, axis=2)
            ground = in_frame & np.isfinite(residual) & (np.abs(residual) < 1.5)
            visible = bool(ground.any())
            if visible:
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
                for label, (x, y, width, height, area) in enumerate(stats[1:], start=1):
                    if area * spacing**2 < 0.5 or max(width, height) > 3 * min(width, height):
                        continue
                    component = labels[y:y + height, x:x + width] == label
                    if np.percentile(delta[y:y + height, x:x + width][component], 65) < 0.012:
                        continue
                    a, b = max(0, x - width), min(len(samples_s), x + 2 * width)
                    r0, r1 = max(0, y - height), min(len(offsets), y + 2 * height)
                    columns = np.flatnonzero(cracks[r0:r1, a:b].sum(axis=0) >= 2) + a
                    left = min(x, int(columns[0])) if columns.size else x
                    right = max(x + width - 1, int(columns[-1])) if columns.size else x + width - 1
                    spans.append([float(samples_s[left]), float(samples_s[right])])

    endpoints = [project_line_point(pt_ue=line_point_ue(line_spec, s), cam_pos_ned=cam_p, cam_rot=cam_rot,
                                    rgb_wh=rgb_wh, fov_deg=fov_deg)["u_norm"] for span in spans for s in span]
    us = [u for u in endpoints if u is not None]
    return {
        "roof_visible": visible, "has_roof_damage": bool(spans), "damage_s_intervals_m": spans,
        "damage_u_start": round(max(0.0, min(us)), 3) if us else 0.0,
        "damage_u_end": round(min(1.0, max(us)), 3) if us else 0.0,
        "damage_description": f"RGB 与深度道面异常（{len(spans)} 段）" if spans else "道面无连续异常",
    }, (time.perf_counter() - t0) * 1000.0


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
            x0 = int(round(v["damage_u_start"] * 480))
            x1 = int(round(v["damage_u_end"] * 480))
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
    *, client, drone, cfg, spec, mode, approach_dir, matcher, selector, collision_flags,
    recorder, controller, cbf_overrides, initial_assess_mode, start_ned, yaw_deg, pitch_deg, speed_mps,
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
        "min_alt_m": max(float(spec["flight_z_ue_m"]) - 2.0, 10.0), "max_alt_m": 120.0,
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

    if recorder is not None:
        recorder.set_status(neutral_id, "飞往沿线巡检起点")
    handoff_trace = approach_dir / "line_handoff_trace.json"
    result.update(handoff_target_ned=list(start_ned), handoff_trace_path=str(handoff_trace))
    samples: list[dict[str, Any]] = []
    handoff_start = time.monotonic()

    def sample_pose() -> list[float]:
        position = drone.get_ground_truth_kinematics()["pose"]["position"]
        pose = [float(position[axis]) for axis in "xyz"]
        samples.append({"t_s": round(time.monotonic() - handoff_start, 3), "pose_ned": pose})
        return pose

    handoff_speed = max(2.0, speed_mps)
    timeout = math.dist(sample_pose(), start_ned) / handoff_speed + 15.0
    movement = asyncio.create_task(_await_task(
        lambda cb: drone.move_to_position_async(*start_ned, handoff_speed, timeout_sec=timeout, callback=cb),
        timeout_s=timeout + 2.0,
    ))
    handoff_step = "position"
    try:
        while not movement.done() and collision_flags[drone_id] == col_before:
            await asyncio.wait((movement,), timeout=0.15)
            sample_pose()
        if collision_flags[drone_id] != col_before:
            return {**result, "stop_reason": "approach_collision"}
        if await movement is False:
            return {**result, "stop_reason": "line_handoff_position_failed"}
        handoff_step = "yaw"
        rotated = await _await_task(
            lambda cb: drone.rotate_to_yaw_async(math.radians(yaw_deg), timeout_sec=8.0, callback=cb),
            timeout_s=12.0,
        )
        if collision_flags[drone_id] != col_before:
            return {**result, "stop_reason": "approach_collision"}
        if rotated is False:
            return {**result, "stop_reason": "line_handoff_yaw_failed"}
        handoff_step = "camera_pose"
        if drone.set_camera_pose(camera_id, _camera_pose(pitch_deg)) is False:
            return {**result, "stop_reason": "line_handoff_camera_pose_failed"}
        await asyncio.sleep(0.4)
        final_ned = sample_pose()
    except asyncio.TimeoutError:
        drone.cancel_last_task()
        reason = "approach_collision" if collision_flags[drone_id] != col_before else f"line_handoff_{handoff_step}_timeout"
        return {**result, "stop_reason": reason}
    finally:
        if not movement.done():
            movement.cancel()
            drone.cancel_last_task()
        await asyncio.gather(movement, return_exceptions=True)
        handoff_trace.write_text(json.dumps(samples, indent=2), encoding="utf-8")

    if collision_flags[drone_id] != col_before:
        return {**result, "stop_reason": "approach_collision"}
    return {
        **result, "ready": True, "stop_reason": "line_handoff_ready", "handoff_final_ned": final_ned,
        "horizontal_advance_m": math.dist(far["drone_pos_ned"][:2], final_ned[:2]),
        "descent_m": final_ned[2] - far["drone_pos_ned"][2],
    }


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
    spec = dict(cfg["line_spec"])
    mode = _surface_mode(spec.get("surface_mode", cfg.get("surface_mode", "eave")))
    spec["surface_mode"] = mode
    onboard_detector = {"rgbd": analyze_line_frame_rgbd, "hybrid": analyze_line_frame_hybrid}.get(detector)
    if detector == "hybrid" and mode == "runway" and cfg.get("source_catalog"):
        catalog = json.loads(project_path(cfg["source_catalog"]).read_text(encoding="utf-8"))
        for target in catalog.get("targets", []):
            if target["target_id"] == cfg["target_id"] and "width_m" in target:
                spec.setdefault("road_width_m", target["width_m"])
                break
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    video_info: dict[str, Any] | None = None
    approach_result: dict[str, Any] | None = None

    if replay_from is not None:
        prev = json.loads((replay_from / "summary.json").read_text(encoding="utf-8"))
        frames = [
            {
                "frame_index": fr["frame_index"],
                "s_target_m": fr["s_target_m"],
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
        use_approach = cfg.get("approach") is not None
        matcher = None
        if use_approach:
            if selector is None:
                raise ValueError("An online damage selector is required for the oblique approach")
            matcher = _load_line_matcher(dino_device)
            runtime_scene = _load_harbor_runtime_scene(scene_path, enable_depth_stream=True, dino_device=matcher.device)
        else:
            runtime_scene = _load_harbor_runtime_scene(scene_path, enable_depth_stream=False)
        (out_dir / "runtime-scene.json").write_text(json.dumps(runtime_scene, indent=2), encoding="utf-8")

        s_min = float(spec["s_min_m"])
        s_max = float(spec["s_max_m"])
        spacing = float(spec["sample_spacing_m"])
        n_pts = int(round((s_max - s_min) / spacing)) + 1
        s_samples = [round(s_min + (s_max - s_min) * i / max(n_pts - 1, 1), 2) for i in range(n_pts)]
        pitch_deg = float(spec["camera_pitch_deg"])
        speed_mps = float(spec["cruise_speed_mps"])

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

            start_ned, yaw_deg = flight_point_ned(spec, s_samples[0])
            if not use_approach:
                await _stage_drone_at_start(drone, start_ned, yaw_deg, pitch_deg)
            col_before = collision_flags[drone_id]
            t_fly = time.monotonic()
            rec: HarborVideoRecorder | None = None
            if record_video:
                rec = HarborVideoRecorder(
                    out_dir / "line_inspection.mp4",
                    title=f"任务3｜{cfg['target_id']} {_LINE_SURFACES[mode]}沿线连续巡检({detector})",
                )
                rec.set_badge(f"全长 {float(spec['s_max_m']) - float(spec['s_min_m']):.1f}m")
                rec.set_status(cfg["neutral_id"], "高空斜视接近" if use_approach else "沿线巡检启动 s=0.0m")
                rec.attach_streams(client, drone)
                rec.start()

            try:
                scan_samples = s_samples
                if use_approach:
                    approach_result = await _approach_line(
                        client=client, drone=drone, cfg=cfg, spec=spec, mode=mode, approach_dir=out_dir / "approach",
                        matcher=matcher, selector=selector, collision_flags=collision_flags, recorder=rec,
                        controller=controller, cbf_overrides=cbf_overrides, initial_assess_mode=initial_assess_mode,
                        start_ned=start_ned, yaw_deg=yaw_deg, pitch_deg=pitch_deg, speed_mps=speed_mps,
                    )
                    if not approach_result["ready"]:
                        scan_samples = []
                for idx, s_val in enumerate(scan_samples):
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

    # Run per-frame damage-span detection for replayed frames and VLM mode.
    for fr in frames:
        if onboard_detector is not None:
            if "vlm_result" not in fr:
                res, lat_ms = onboard_detector(capture=fr["capture"], line_spec=spec,
                                              rgb_wh=tuple(cfg["rgb_resolution"]), fov_deg=float(cfg["camera_fov_deg"]))
                fr["vlm_latency_ms"] = round(lat_ms, 1)
                fr["vlm_result"] = res
            res = fr["vlm_result"]
            lat_ms = fr["vlm_latency_ms"]
            label = "RGB-D" if detector == "rgbd" else "HYBRID"
            print(
                f"  [{label} F{fr['frame_index']:02d} s={fr['s_target_m']:.1f}m] "
                f"dmg={res['has_roof_damage']} span=[{res['damage_u_start']}, {res['damage_u_end']}] ({lat_ms:.1f}ms)",
                flush=True,
            )
        else:
            resp = analyze_line_frame(
                vlm_client=vlm_client,
                neutral_id=cfg["neutral_id"],
                frame_idx=fr["frame_index"],
                image_path=Path(fr["capture"]["jpg_path"]),
                surface_mode=mode,
            )
            fr["vlm_latency_ms"] = round(resp.latency_ms, 1)
            fr["vlm_result"] = resp.result
            print(
                f"  [VLM F{fr['frame_index']:02d} s={fr['s_target_m']:.1f}m] "
                f"dmg={resp.result['has_roof_damage']} span=[{resp.result['damage_u_start']}, {resp.result['damage_u_end']}] "
                f"({resp.latency_ms:.0f}ms)",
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
    if "approach" in cfg and args.replay_from is None:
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
