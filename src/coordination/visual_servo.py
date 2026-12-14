"""Multi-UAV Stage-2 real visual servo controllers (DINOv2 RGB-D approach + RGB-D roof-opening entry).

Implements 1A serialized GPU visual servoing for Batch-2 inspection UAVs without reading
target ground-truth coordinates during closed-loop control:
- `dino_oblique`: Builds a target prototype directly from Stage-1 handover imagery using
  the project's frozen DINOv2 ViT-S/14 encoder and runs `servo_closed_loop` body-frame
  velocity control with RGB-D depth range gating and 3-frame stop confirmation.
- `opening_nadir`: Uses `opening_geometry.opening_candidates` on live nadir RGB-D depth to
  horizontally center over a verified hangar roof breach, verify the vertical free shaft,
  and descend smoothly to interior capture altitude.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Sequence

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F

from common.paths import PROJECT_ROOT, project_path
from common.sensors import decode as decode_depth_msg, decode_image
from control import servo_closed_loop as sc
from control.capture_quality import CaptureQualityConfig, evaluate_capture_quality
from control.cbf_qp_servo import (
    ApproachCorridor,
    CBFQPConfig,
    CBFQPVisualServoFilter,
    EffectiveObservationDomain,
    VelocityDisturbanceObserver,
    estimate_vertical_facade_weight,
    evaluate_wind_profile_ned,
    extract_depth_obstacles_body,
    extract_opening_rim_obstacles_body,
    yaw_rotation_z,
)
from control.visual_delay_estimator import VisualDelayCompensator, VisualDelayConfig
from perception.extract_dino_features import IMAGENET_MEAN, IMAGENET_STD, load_model, to_input_tensor
from perception.inspection_template import crop_image, pixel_box
from perception.opening_geometry import opening_candidates
from perception.part_matching import roi_overlap_weights
from perception.rgbd_entry import CV_TO_SIM


DEFAULT_DINO_WEIGHTS = PROJECT_ROOT / "weights" / "dinov2_vits14_pretrain.pth"
DEFAULT_DINO_REPO = PROJECT_ROOT / "third_party" / "dinov2"
DEFAULT_STATS_EPISODE = PROJECT_ROOT / "data" / "templates" / "airport_7890" / "oblique" / "stats-episode.h5"


def _pitch_to_quat(pitch_deg: float) -> dict[str, float]:
    half = math.radians(pitch_deg) / 2.0
    return {"w": math.cos(half), "x": 0.0, "y": math.sin(half), "z": 0.0}


def _camera_pose(pitch_deg: float, x: float = 0.0, y: float = 0.0, z: float = 0.3) -> dict[str, Any]:
    return {
        "translation": {"x": x, "y": y, "z": z},
        "rotation": _pitch_to_quat(pitch_deg),
        "frame_id": "DEFAULT_FRAME",
    }


def _central_guard_depth(
    depth_arr: np.ndarray, *, with_valid_ratio: bool = False,
) -> float | None | tuple[float | None, float]:
    """Return robust foreground clearance and optionally the density of usable depth."""
    d = np.asarray(depth_arr, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    h, w = d.shape[:2]
    crop = d[int(h * 0.3) : int(h * 0.7), int(w * 0.3) : int(w * 0.7)]
    min_valid = 0.0 if with_valid_ratio else 0.2
    valid = crop[np.isfinite(crop) & (crop > min_valid) & (crop < 500.0)]
    clearance = float(np.percentile(valid, 2)) if valid.size >= 20 else None
    ratio = valid.size / max(1, crop.size)
    return (clearance, ratio) if with_valid_ratio else clearance


_CBF_OPTIONAL_CONFIG = (
    "enable_dob", "dob_max_disturbance_mps", "dob_warmup_steps", "dob_warmup_gain_beta",
    "enable_corridor_cbf", "alpha_corridor", "alpha_no_cross", "enable_tangential_escape",
    "tangential_escape_gain", "max_qp_obs_constraints", "enable_inter_agent_cbf",
    "inter_agent_safe_radius_m", "alpha_inter_agent", "inter_agent_reciprocity",
    "inter_agent_symmetry_break_mps",
    "enable_region_fov_cbf", "region_fov_eta", "enable_oblique_foreshortening",
)


def _quat_to_rot(msg: dict[str, Any] | None) -> np.ndarray | None:
    if not msg or not all(("rot_" + k) in msg for k in ("w", "x", "y", "z")):
        return None
    q = np.array([float(msg["rot_" + k]) for k in ("w", "x", "y", "z")], dtype=float)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(q).all() or not (0.9 < norm < 1.1):
        return None
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def compute_nadir_opening_step(
    depth_arr: np.ndarray,
    *,
    fov_deg: float = 90.0,
    min_layer_gap_m: float = 6.0,
    min_clearance_m: float = 1.6,
    gain_xy: float = 0.28,
    max_xy_mps: float = 0.85,
    align_tol_m: float = 0.85,
    cam_rot: np.ndarray | None = None,
    drone_yaw_rad: float = 0.0,
) -> dict[str, Any]:
    """Pure perception + pitch/roll-compensated horizontal alignment step for nadir roof-opening servo.

    When `cam_rot` (world-from-camera rotation matrix from live message quaternion) is supplied,
    the aperture pixel ray is de-tilted into gravity-aligned world horizontal coordinates and
    rotated into the drone's yaw-aligned body frame, preventing quadrotor pitch/roll oscillation.
    """
    d = np.asarray(depth_arr, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    h, w = d.shape[:2]
    # Keep down=None so opening_candidates selects the distance-transform maximum-clearance
    # aperture (away from interior roof beams); pitch/roll tilt is compensated below via cam_rot.
    geom = opening_candidates(d, fov_degrees=fov_deg, min_layer_gap_m=min_layer_gap_m, down=None)
    out: dict[str, Any] = {
        "status": geom.get("status", "unknown"),
        "detected": False,
        "aligned": False,
        "shaft_clear": False,
        "forward_mps": 0.0,
        "right_mps": 0.0,
        "err_forward_m": None,
        "err_right_m": None,
        "err_horiz_m": None,
        "cx": 0.0,
        "cy": 0.0,
        "clearance_m": 0.0,
        "near_layer_depth_m": geom.get("near_layer_depth_m"),
        "far_layer_depth_m": geom.get("far_layer_depth_m"),
        "center_p10_depth_m": None,
        "visible_gap_mask": None,
    }
    cands = geom.get("candidates") or []
    if not cands:
        return out

    # Prefer largest unobstructed clearance radius inside the roof breach
    best = max(cands, key=lambda c: float(c.get("projected_clearance_m", 0.0)))
    clearance = float(best["projected_clearance_m"])
    px, py = best["aperture_point_depth_xy"]
    focal = float(geom["focal_px"])
    near_depth = float(geom["near_layer_depth_m"])

    if cam_rot is not None:
        # De-tilt pixel ray into gravity-aligned world NED, then rotate into body-yaw frame
        ray_sim = np.array([1.0, (float(px) + 0.5 - w * 0.5) / focal, (float(py) + 0.5 - h * 0.5) / focal], dtype=float)
        ray_ned = cam_rot @ ray_sim
        if ray_ned[2] > 0.2:
            delta_ned = ray_ned * (near_depth / float(ray_ned[2]))
            err_n, err_e = float(delta_ned[0]), float(delta_ned[1])
            cyaw, syaw = math.cos(drone_yaw_rad), math.sin(drone_yaw_rad)
            err_forward = cyaw * err_n + syaw * err_e
            err_right = -syaw * err_n + cyaw * err_e
        else:
            err_right = (float(px) + 0.5 - w * 0.5) * near_depth / focal
            err_forward = -(float(py) + 0.5 - h * 0.5) * near_depth / focal
    else:
        # Level nadir (-90 deg pitch) camera: +u -> body +right, -v -> body +forward
        err_right = (float(px) + 0.5 - w * 0.5) * near_depth / focal
        err_forward = -(float(py) + 0.5 - h * 0.5) * near_depth / focal
    err_horiz = math.hypot(err_forward, err_right)

    cx = (float(px) + 0.5) / w * 2.0 - 1.0
    cy = (float(py) + 0.5) / h * 2.0 - 1.0

    vx = gain_xy * err_forward
    vy = gain_xy * err_right
    spd = math.hypot(vx, vy)
    if spd > max_xy_mps and spd > 1e-6:
        vx *= max_xy_mps / spd
        vy *= max_xy_mps / spd

    # Verify vertical free shaft directly under the drone (at true gravity-nadir pixel if tilted)
    if cam_rot is not None:
        nadir_sim = cam_rot.T @ np.array([0.0, 0.0, 1.0], dtype=float)
        if nadir_sim[0] > 0.2:
            nu = int(round(nadir_sim[1] / nadir_sim[0] * focal + w * 0.5 - 0.5))
            nv = int(round(nadir_sim[2] / nadir_sim[0] * focal + h * 0.5 - 0.5))
        else:
            nu, nv = w // 2, h // 2
    else:
        nu, nv = w // 2, h // 2
    nu = max(16, min(w - 17, nu))
    nv = max(16, min(h - 17, nv))
    half_y, half_x = max(12, h // 14), max(12, w // 14)
    center_patch = d[max(0, nv - half_y) : min(h, nv + half_y), max(0, nu - half_x) : min(w, nu + half_x)]
    valid_center = center_patch[np.isfinite(center_patch) & (center_patch > 0.2) & (center_patch < 500.0)]
    center_p10 = float(np.percentile(valid_center, 10)) if valid_center.size >= 20 else None
    shaft_clear = bool(
        center_p10 is not None
        and clearance >= min_clearance_m
        and center_p10 >= near_depth + max(5.0, min_layer_gap_m * 0.8)
    )
    aligned = bool(err_horiz <= align_tol_m and clearance >= min_clearance_m)

    out.update(
        detected=True,
        aligned=aligned,
        shaft_clear=shaft_clear,
        forward_mps=float(vx),
        right_mps=float(vy),
        err_forward_m=round(err_forward, 3),
        err_right_m=round(err_right, 3),
        err_horiz_m=round(err_horiz, 3),
        cx=float(np.clip(cx, -1.0, 1.0)),
        cy=float(np.clip(cy, -1.0, 1.0)),
        clearance_m=round(clearance, 2),
        center_p10_depth_m=round(center_p10, 2) if center_p10 is not None else None,
        visible_gap_mask=best.get("visible_gap_mask"),
    )
    return out


def foreground_patch_mask(depth_arr: np.ndarray, grid: int, max_depth_m: float) -> np.ndarray:
    """Build a (grid, grid) boolean mask keeping patches within `max_depth_m` foreground depth."""
    d = np.asarray(depth_arr, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    clean = np.where(np.isfinite(d) & (d > 0.2) & (d < 500.0), d, 999.0).astype(np.float32)
    # Local min filter preserves thin foreground structures (e.g., tower pillar) under subsampling
    eroded = cv2.erode(clean, np.ones((7, 7), np.uint8))
    sampled = cv2.resize(eroded, (grid, grid), interpolation=cv2.INTER_NEAREST)
    return (sampled > 0.2) & (sampled <= float(max_depth_m))


class SharedDinoMatcher:
    """Single shared DINOv2 ViT-S/14 encoder for 1A serialized multi-UAV visual servoing."""

    def __init__(
        self,
        *,
        weights_path: Path | str = DEFAULT_DINO_WEIGHTS,
        repo_dir: Path | str = DEFAULT_DINO_REPO,
        stats_episode: Path | str = DEFAULT_STATS_EPISODE,
        image_size: int = 448,
        softmax_temp: float = 0.005,
        mass_thresh: float = 0.5,
        mass_sharpness: float = 15.0,
        device: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = int(image_size)
        self.softmax_temp = float(softmax_temp)
        self.mass_thresh = float(mass_thresh)
        self.mass_sharpness = float(mass_sharpness)
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

        torch.set_num_threads(2)
        self.dino = load_model(
            "dinov2_vits14",
            self.device,
            weights=str(project_path(weights_path)),
            repo_dir=str(project_path(repo_dir)),
        )

        stats_path = project_path(stats_episode)
        with h5py.File(stats_path, "r") as f:
            srgb = f["rgb"][:]
        zf = self._encode(srgb, bs=2)
        self.zm = zf.reshape(-1, zf.shape[-1]).mean(0).to(self.device)
        self.zs = zf.reshape(-1, zf.shape[-1]).std(0).clamp_min(1e-6).to(self.device)
        num_patches = int(zf.shape[1])
        self.grid = int(round(num_patches ** 0.5))
        if self.grid * self.grid != num_patches:
            raise RuntimeError(f"Non-square DINO patch grid: {num_patches}")

        xs = torch.linspace(-1.0, 1.0, self.grid, device=self.device)
        yy, xx = torch.meshgrid(xs, xs, indexing="ij")
        self.patch_xy = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
        if self.device == "cuda":
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _encode(self, rgb_batch: np.ndarray, bs: int = 2) -> torch.Tensor:
        outs = []
        for i in range(0, len(rgb_batch), bs):
            x = to_input_tensor(rgb_batch[i : i + bs], self.image_size, self.mean, self.std, self.device)
            outs.append(self.dino.forward_features(x)["x_norm_patchtokens"].float().cpu())
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def build_prototype(
        self,
        template_image_path: Path | str,
        roi: tuple[float, float, float, float] | list[float] | None = None,
    ) -> tuple[torch.Tensor, int]:
        bgr = cv2.imread(str(template_image_path))
        if bgr is None:
            raise FileNotFoundError(f"Template image not found: {template_image_path}")
        return self._prototype_from_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), roi)

    @torch.no_grad()
    def _prototype_from_rgb(self, rgb, roi):
        zt = self._encode(rgb[None], bs=1)[0].to(self.device)
        patches = F.normalize((zt - self.zm) / self.zs, dim=-1)
        if roi is None:
            return F.normalize(patches.mean(0), dim=0), int(patches.shape[0])
        weights, _ = roi_overlap_weights(roi, self.grid, padding=0)
        weights = torch.as_tensor(weights.ravel(), dtype=patches.dtype, device=self.device)
        return F.normalize(weights @ patches, dim=0), int(torch.count_nonzero(weights).item())

    def build_part_prototype(self, image_path, roi, whole_roi):
        """Encode the part inside a high-resolution contextual window."""
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            raise FileNotFoundError(f"Template image not found: {image_path}")
        roi = np.asarray(roi)
        whole = np.asarray(whole_roi)
        part_center = (roi[:2] + roi[2:]) / 2
        # Retain equal fractions of each axis, preserving the camera aspect ratio.
        width = float(np.clip(max(0.25, 2.3 * max(roi[2:] - roi[:2]),
                                  0.8 * max(whole[2:] - whole[:2])), 0.25, 1.0))
        context_box = centered_window(part_center, width)
        pixels = pixel_box(context_box, bgr.shape)
        size = np.array(bgr.shape[1::-1])
        low, high = pixels[:2] / size, pixels[2:] / size
        relative_roi = np.clip((roi - np.tile(low, 2)) / np.tile(high - low, 2), 0.0, 1.0)
        rgb = cv2.cvtColor(crop_image(bgr, context_box), cv2.COLOR_BGR2RGB)
        proto, count = self._prototype_from_rgb(rgb, relative_roi)
        return proto, count, width

    @torch.no_grad()
    def query(
        self,
        rgb: np.ndarray,
        proto: torch.Tensor,
        *,
        depth_arr: np.ndarray | None = None,
        max_depth_m: float | None = None,
        spatial_center: tuple[float, float] | None = None,
        spatial_radius: float | None = None,
    ) -> tuple[float, float, float, float, np.ndarray]:
        """Match the prototype, optionally restricting patches in normalized [-1, 1] coordinates."""
        x = to_input_tensor(rgb[None], self.image_size, self.mean, self.std, self.device)
        z = self.dino.forward_features(x)["x_norm_patchtokens"][0].float()
        z = (z - self.zm) / self.zs
        sim = torch.matmul(F.normalize(z, dim=-1), proto)
        keep = None
        if depth_arr is not None and max_depth_m is not None:
            fg = foreground_patch_mask(depth_arr, self.grid, max_depth_m)
            if int(fg.sum()) >= 3:
                keep = torch.from_numpy(fg.reshape(-1)).to(self.device)
        if spatial_center is not None and spatial_radius is not None:
            offset = self.patch_xy - self.patch_xy.new_tensor(spatial_center)
            nearby = offset.square().sum(dim=-1) <= spatial_radius ** 2
            if keep is not None:
                nearby &= keep
            if torch.count_nonzero(nearby).item() >= 3:
                keep = nearby
        sim_for_ctrl = sim.masked_fill(~keep, -1e4) if keep is not None else sim
        w = torch.softmax(sim_for_ctrl / self.softmax_temp, dim=-1)
        center = torch.matmul(w, self.patch_xy)
        mass = torch.sigmoid((sim_for_ctrl - self.mass_thresh) * self.mass_sharpness).mean()
        peak = sim_for_ctrl.max()
        sim_2d = sim_for_ctrl.clamp_min(-1.0).reshape(self.grid, self.grid).detach().cpu().numpy().astype(np.float32)
        return float(center[0]), float(center[1]), float(mass), float(peak), sim_2d



def centered_window(center, width):
    low = np.clip(np.asarray(center) - width / 2, 0.0, 1.0 - width)
    return np.r_[low, low + width]


def query_part_window(matcher, rgb, depth, proto, center, width, gate_max_d):
    """Match native RGB and co-registered depth crops, then return full-frame coordinates."""
    window = centered_window(center, width)
    pixels = pixel_box(window, rgb.shape)
    size = np.asarray(rgb.shape[1::-1])
    actual = pixels / np.tile(size, 2)
    cx, cy, mass, peak, response = matcher.query(
        crop_image(rgb, window), proto, depth_arr=crop_image(depth, actual), max_depth_m=gate_max_d)
    full_center = actual[:2] + (np.array([cx, cy]) + 1) * 0.5 * (actual[2:] - actual[:2])
    if response is not None:
        x0, y0, x1, y1 = pixel_box(actual, response.shape)
        full_response = np.full_like(response, -1.0)
        full_response[y0:y1, x0:x1] = cv2.resize(response, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        response = full_response
    return (*((full_center * 2) - 1), mass, peak, response, actual.tolist())


def part_roi_geometry(whole_roi: Sequence[float] | np.ndarray, part_roi: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Compute zero-GT normalized geometric ratios of `part_roi` inside `whole_roi`."""
    wx0, wy0, wx1, wy1 = [float(v) for v in whole_roi]
    px0, py0, px1, py1 = [float(v) for v in part_roi]
    ww = max(1e-6, wx1 - wx0)
    wh = max(1e-6, wy1 - wy0)
    pw = max(0.0, px1 - px0)
    ph = max(0.0, py1 - py0)
    wcx = 0.5 * (wx0 + wx1)
    wcy = 0.5 * (wy0 + wy1)
    pcx = 0.5 * (px0 + px1)
    pcy = 0.5 * (py0 + py1)
    return {
        "area_ratio": (pw * ph) / (ww * wh),
        "min_side_ratio": min(pw / ww, ph / wh),
        "eccentricity": math.hypot((pcx - wcx) / (0.5 * ww), (pcy - wcy) / (0.5 * wh)),
        "pw": pw,
        "ph": ph,
    }


def is_suspect_tiny_eccentric_part(
    whole_roi: Sequence[float] | np.ndarray,
    part_roi: Sequence[float] | np.ndarray,
    *,
    max_area_ratio: float = 0.035,
    min_eccentricity: float = 0.45,
    min_side_ratio: float = 0.12,
) -> bool:
    """Flag tiny/edge-pinned Stage-1 part boxes for mandatory midrange re-verification."""
    geom = part_roi_geometry(whole_roi, part_roi)
    return (geom["area_ratio"] < max_area_ratio and geom["eccentricity"] > min_eccentricity) or (
        geom["min_side_ratio"] < min_side_ratio
    )


def stabilize_extreme_part_roi(
    whole_roi: Sequence[float] | np.ndarray,
    part_roi: Sequence[float] | np.ndarray,
    *,
    trigger_area_ratio: float = 0.015,
    trigger_min_side_ratio: float = 0.10,
    min_side_frac: float = 0.22,
) -> tuple[list[float], bool]:
    """Expand an extreme tiny/edge part box inward toward `whole_roi` center to prevent cutoff."""
    geom = part_roi_geometry(whole_roi, part_roi)
    if geom["area_ratio"] >= trigger_area_ratio and geom["min_side_ratio"] >= trigger_min_side_ratio:
        return [float(v) for v in part_roi], False

    x0, y0, x1, y1 = [float(v) for v in part_roi]
    wx0, wy0, wx1, wy1 = [float(v) for v in whole_roi]
    ww, wh = max(1e-6, wx1 - wx0), max(1e-6, wy1 - wy0)
    wcx, wcy = 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1)
    pcx, pcy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    def _expand_axis(a0: float, a1: float, lo_b: float, hi_b: float, ac: float, wc: float, w_span: float) -> tuple[float, float]:
        target = max(a1 - a0, min_side_frac * w_span)
        need = max(0.0, target - (a1 - a0))
        if need <= 0.0:
            return a0, a1
        if ac >= wc:
            na0 = max(lo_b, a0 - 0.85 * need)
            rem = 0.85 * need - (a0 - na0)
            na1 = min(hi_b, a1 + 0.15 * need + rem)
        else:
            na1 = min(hi_b, a1 + 0.85 * need)
            rem = 0.85 * need - (na1 - a1)
            na0 = max(lo_b, a0 - 0.15 * need - rem)
        return round(min(a0, na0), 6), round(max(a1, na1), 6)

    nx0, nx1 = _expand_axis(x0, x1, wx0, wx1, pcx, wcx, ww)
    ny0, ny1 = _expand_axis(y0, y1, wy0, wy1, pcy, wcy, wh)
    return [nx0, ny0, nx1, ny1], True


def compute_span_aware_stop_dist(
    base_stop_dist_m: float,
    part_roi: Sequence[float] | np.ndarray | None,
    reference_depth_m: float | None,
    *,
    overflow_trigger: float = 1.15,
    target_fill: float = 0.80,
    max_stop_dist_m: float = 13.5,
) -> tuple[float, dict[str, Any] | None]:
    """Increase nominal standoff when predicted part angular span would overflow the close-up frame."""
    if part_roi is None or reference_depth_m is None or reference_depth_m <= 0.0 or base_stop_dist_m <= 0.0:
        return float(base_stop_dist_m), None
    pw = max(0.0, float(part_roi[2]) - float(part_roi[0]))
    ph = max(0.0, float(part_roi[3]) - float(part_roi[1]))
    max_span = max(pw, ph)
    proj_max = max_span * (float(reference_depth_m) / float(base_stop_dist_m))
    if proj_max <= overflow_trigger:
        return float(base_stop_dist_m), None
    eff_stop = round(
        max(float(base_stop_dist_m), min(float(max_stop_dist_m), float(reference_depth_m) * max_span / target_fill)),
        2,
    )
    if eff_stop <= base_stop_dist_m:
        return float(base_stop_dist_m), None
    return eff_stop, {
        "nominal_stop_dist_m": round(float(base_stop_dist_m), 2),
        "effective_stop_dist_m": eff_stop,
        "reference_depth_m": round(float(reference_depth_m), 2),
        "max_part_span_norm": round(max_span, 4),
        "projected_frame_fill_at_nominal": round(proj_max, 3),
    }

class ServoFrameBuffer:
    """Thread-safe synchronized RGB + Depth frame subscriber for one active servo UAV.

    When `recorder` is provided, RGB frames are tapped via `recorder.set_front_listener`
    so we never double-subscribe or unsubscribe the recorder's `FrontCamera/scene_camera`.
    """

    def __init__(self, client: Any, drone: Any, target_id: str, recorder: Any | None = None) -> None:
        self._client = client
        self._drone = drone
        self._target_id = target_id
        self._recorder = recorder
        self._lock = threading.Lock()
        self._rgb_cache: dict[int, dict[str, Any]] = {}
        self._depth_cache: dict[int, dict[str, Any]] = {}
        self._topics: list[str] = []

    def _push(self, cache: dict[int, dict[str, Any]], msg: dict[str, Any]) -> None:
        ts = int(msg.get("time_stamp", 0))
        with self._lock:
            cache[ts] = msg
            while len(cache) > 16:
                cache.pop(min(cache))

    def start(self) -> None:
        front = self._drone.sensors["FrontCamera"]
        if self._recorder is not None and hasattr(self._recorder, "set_front_listener"):
            self._recorder.set_front_listener(self._target_id, lambda msg: self._push(self._rgb_cache, msg))
        else:
            rgb_topic = front["scene_camera"]
            self._client.subscribe(rgb_topic, lambda _t, m: self._push(self._rgb_cache, m))
            self._topics.append(rgb_topic)

        depth_topic = front["depth_camera"]
        self._client.subscribe(depth_topic, lambda _t, m: self._push(self._depth_cache, m))
        self._topics.append(depth_topic)

    def stop(self) -> None:
        if self._recorder is not None and hasattr(self._recorder, "set_front_listener"):
            self._recorder.set_front_listener(self._target_id, None)
        for topic in self._topics:
            try:
                self._client.unsubscribe(topic)
            except Exception:
                pass
        self._topics.clear()

    async def next_pair(
        self,
        after_rgb_ts: int,
        timeout_s: float = 3.0,
        max_skew_ns: int = 350_000_000,
    ) -> tuple[int, dict[str, Any], int, dict[str, Any]] | None:
        started = time.monotonic()
        deadline = started + timeout_s
        # RGB and depth are published separately even when captured on the same tick.
        skew_fallback_at = started + min(0.05, timeout_s / 2)
        while time.monotonic() < deadline:
            with self._lock:
                if self._rgb_cache and self._depth_cache:
                    exact = max(self._rgb_cache.keys() & self._depth_cache.keys(), default=-1)
                    if exact > after_rgb_ts:
                        return exact, self._rgb_cache[exact], exact, self._depth_cache[exact]
                    if time.monotonic() >= skew_fallback_at:
                        for rt in sorted((ts for ts in self._rgb_cache if ts > after_rgb_ts), reverse=True):
                            dt = min(self._depth_cache, key=lambda dts: (abs(dts - rt), -dts))
                            if abs(dt - rt) <= max_skew_ns:
                                return rt, self._rgb_cache[rt], dt, self._depth_cache[dt]
            await asyncio.sleep(0.01)
        return None


async def _hover_zero(drone: Any) -> None:
    try:
        task = await drone.move_by_velocity_body_frame_async(0.0, 0.0, 0.0, duration=0.3, yaw=0.0, yaw_is_rate=True)
        await asyncio.wait_for(task, timeout=5.0)
    except Exception:
        pass
    try:
        task = await drone.hover_async()
        await asyncio.wait_for(task, timeout=10.0)
    except Exception:
        pass


def _read_pose_yaw_ned(drone: Any) -> tuple[np.ndarray, float]:
    kin = drone.get_ground_truth_kinematics()
    pos = kin["pose"]["position"]
    ori = kin["pose"]["orientation"]
    p_ned = np.array([float(pos["x"]), float(pos["y"]), float(pos["z"])], dtype=float)
    yaw = math.atan2(
        2.0 * (float(ori["w"]) * float(ori["z"]) + float(ori["x"]) * float(ori["y"])),
        1.0 - 2.0 * (float(ori["y"]) ** 2 + float(ori["z"]) ** 2),
    )
    return p_ned, yaw


class NativeWindDriver:
    """Apply constant or time-varying native aerodynamic wind via ``world.set_wind_velocity``."""

    def __init__(
        self,
        world: Any,
        *,
        base_ned_mps: tuple[float, float, float] = (0.0, 0.0, 0.0),
        profile: str = "constant",
        gust_amp_mps: float = 0.0,
        gust_period_s: float = 10.0,
        update_hz: float = 5.0,
    ) -> None:
        self._world = world
        self.base_ned_mps = tuple(float(v) for v in base_ned_mps)
        self.profile = str(profile or "constant").strip().lower()
        self.gust_amp_mps = float(gust_amp_mps)
        self.gust_period_s = max(float(gust_period_s), 1.0)
        self._period_dt = 1.0 / max(float(update_hz), 1.0)
        self._task: asyncio.Task[Any] | None = None
        self._active = False
        self._t0_mono = 0.0
        self.samples: list[dict[str, Any]] = []

    @property
    def is_enabled(self) -> bool:
        return any(abs(v) > 1e-6 for v in self.base_ned_mps) or (
            self.profile != "constant" and abs(self.gust_amp_mps) > 1e-6
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "base_ned_mps": [round(float(v), 3) for v in self.base_ned_mps],
            "profile": self.profile,
            "gust_amp_mps": round(float(self.gust_amp_mps), 3),
            "gust_period_s": round(float(self.gust_period_s), 3),
        }

    def start(self) -> None:
        if not self.is_enabled:
            return
        self._t0_mono = time.monotonic()
        w0 = evaluate_wind_profile_ned(
            0.0,
            base_ned_mps=self.base_ned_mps,
            profile=self.profile,
            gust_amp_mps=self.gust_amp_mps,
            gust_period_s=self.gust_period_s,
        )
        self._world.set_wind_velocity(w0[0], w0[1], w0[2])
        self.samples.append({"t_s": 0.0, "wall_s": round(time.time(), 3), "wind_ned_mps": [round(x, 3) for x in w0]})
        print(
            f"[Native Wind] profile={self.profile} base={list(self.base_ned_mps)} "
            f"gust_amp={self.gust_amp_mps}m/s period={self.gust_period_s}s init={self._world.get_wind_velocity()}",
            flush=True,
        )
        self._active = True
        if self.profile != "constant" and abs(self.gust_amp_mps) > 1e-6:
            self._task = asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        try:
            while self._active:
                await asyncio.sleep(self._period_dt)
                if not self._active:
                    break
                elapsed = time.monotonic() - self._t0_mono
                wt = evaluate_wind_profile_ned(
                    elapsed,
                    base_ned_mps=self.base_ned_mps,
                    profile=self.profile,
                    gust_amp_mps=self.gust_amp_mps,
                    gust_period_s=self.gust_period_s,
                )
                try:
                    self._world.set_wind_velocity(wt[0], wt[1], wt[2])
                    self.samples.append(
                        {"t_s": round(elapsed, 3), "wall_s": round(time.time(), 3), "wind_ned_mps": [round(x, 3) for x in wt]}
                    )
                except Exception:
                    break
        except asyncio.CancelledError:
            pass

    async def stop(self) -> None:
        self._active = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        if self.is_enabled:
            try:
                self._world.set_wind_velocity(0.0, 0.0, 0.0)
            except Exception:
                pass


async def hold_dob_hover(
    drone: Any,
    dob_ned_mps: tuple[float, float, float] | np.ndarray,
    *,
    duration_s: float = 0.45,
    anchor_ned: np.ndarray | None = None,
    kp_pos: float = 0.55,
    max_corr_mps: float = 0.85,
    leave_active_s: float = 1.4,
) -> dict[str, Any]:
    """Station-keep against steady/gust wind using DOB feedforward + gentle position hold.

    Leaves a counter-wind velocity pulse active for synchronous camera capture. The caller
    can await its returned task before disconnecting.
    """
    pos0, yaw0 = _read_pose_yaw_ned(drone)
    anchor = pos0.copy() if anchor_ned is None else np.asarray(anchor_ned, dtype=float).reshape(3).copy()
    dob = VelocityDisturbanceObserver()
    dob.seed(dob_ned_mps)

    t0 = time.monotonic()
    prev_t = t0
    prev_yaw = yaw0
    prev_cmd_body = yaw_rotation_z(yaw0).T @ (-dob.disturbance_ned)
    max_drift_m = 0.0

    while True:
        now = time.monotonic()
        dt = max(0.04, min(now - prev_t, 0.4))
        pos, yaw = _read_pose_yaw_ned(drone)
        d_body = dob.update(
            drone_pos_ned=pos,
            prev_cmd_body=np.array([prev_cmd_body[0], prev_cmd_body[1], prev_cmd_body[2], 0.0], dtype=float),
            prev_yaw_rad=prev_yaw,
            dt=dt,
            cur_yaw_rad=yaw,
        )
        err_ned = anchor - pos
        max_drift_m = max(max_drift_m, float(np.linalg.norm(err_ned)))
        v_nom_ned = np.clip(float(kp_pos) * err_ned, -float(max_corr_mps), float(max_corr_mps))
        v_cmd_body = yaw_rotation_z(yaw).T @ v_nom_ned - d_body
        v_cmd_body[0:2] = np.clip(v_cmd_body[0:2], -2.2, 2.2)
        v_cmd_body[2] = float(np.clip(v_cmd_body[2], -1.0, 1.0))

        prev_cmd_body = v_cmd_body.copy()
        prev_yaw = yaw
        prev_t = now

        if now - t0 >= float(duration_s):
            final_pulse = await drone.move_by_velocity_body_frame_async(
                float(v_cmd_body[0]),
                float(v_cmd_body[1]),
                float(v_cmd_body[2]),
                duration=max(0.4, float(leave_active_s)),
                yaw=0.0,
                yaw_is_rate=True,
            )
            break

        await drone.move_by_velocity_body_frame_async(
            float(v_cmd_body[0]),
            float(v_cmd_body[1]),
            float(v_cmd_body[2]),
            duration=0.4,
            yaw=0.0,
            yaw_is_rate=True,
        )
        await asyncio.sleep(0.08)

    final_pos, _ = _read_pose_yaw_ned(drone)
    return {
        "anchor_ned": [round(float(x), 3) for x in anchor],
        "final_pos_ned": [round(float(x), 3) for x in final_pos],
        "max_drift_m": round(max_drift_m, 3),
        "final_dob_ned_mps": [round(float(x), 3) for x in dob.disturbance_ned],
        "final_pulse": final_pulse,
    }


async def run_dob_assisted_vertical_exit(
    drone: Any,
    *,
    target_alt_m: float,
    init_dob_ned_mps: tuple[float, float, float] | np.ndarray,
    anchor_xy_ned: tuple[float, float] | None = None,
    ascend_mps: float = 1.4,
    kp_xy: float = 0.7,
    max_xy_corr_mps: float = 1.1,
    max_duration_s: float = 35.0,
    collision_flags: dict[str, int] | None = None,
    drone_id: str | None = None,
    recorder: Any | None = None,
    target_id: str | None = None,
) -> dict[str, Any]:
    """Ascend straight out of an interior roof shaft under wind using seeded online DOB."""
    pos0, yaw0 = _read_pose_yaw_ned(drone)
    ax, ay = (float(pos0[0]), float(pos0[1])) if anchor_xy_ned is None else (float(anchor_xy_ned[0]), float(anchor_xy_ned[1]))
    dob = VelocityDisturbanceObserver()
    dob.seed(init_dob_ned_mps)

    col_base = collision_flags.get(drone_id, 0) if (collision_flags is not None and drone_id is not None) else 0
    t0 = time.monotonic()
    prev_t = t0
    prev_yaw = yaw0
    prev_cmd_body = yaw_rotation_z(yaw0).T @ (-dob.disturbance_ned)
    max_horiz_err_m = 0.0
    trace: list[dict[str, Any]] = []
    stop_reason = "duration_limit"

    while True:
        now = time.monotonic()
        if now - t0 >= float(max_duration_s):
            stop_reason = "duration_limit"
            break
        if collision_flags is not None and drone_id is not None and collision_flags.get(drone_id, 0) > col_base:
            stop_reason = "collision_guard"
            break

        dt = max(0.04, min(now - prev_t, 0.4))
        pos, yaw = _read_pose_yaw_ned(drone)
        alt_m = -float(pos[2])
        d_body = dob.update(
            drone_pos_ned=pos,
            prev_cmd_body=np.array([prev_cmd_body[0], prev_cmd_body[1], prev_cmd_body[2], 0.0], dtype=float),
            prev_yaw_rad=prev_yaw,
            dt=dt,
            cur_yaw_rad=yaw,
        )

        err_n = ax - float(pos[0])
        err_e = ay - float(pos[1])
        horiz_err = math.hypot(err_n, err_e)
        max_horiz_err_m = max(max_horiz_err_m, horiz_err)

        rem_alt = float(target_alt_m) - alt_m
        if rem_alt <= 0.5:
            stop_reason = "exit_alt_reached"
            break

        v_n = float(np.clip(float(kp_xy) * err_n, -float(max_xy_corr_mps), float(max_xy_corr_mps)))
        v_e = float(np.clip(float(kp_xy) * err_e, -float(max_xy_corr_mps), float(max_xy_corr_mps)))
        # Wait briefly on horizontal recentering if blown >0.6m off shaft center before climbing through roof
        climb_scale = 0.35 if horiz_err > 0.65 else 1.0
        v_d = -float(np.clip(rem_alt * 0.7, 0.45, float(ascend_mps))) * climb_scale
        v_cmd_body = yaw_rotation_z(yaw).T @ np.array([v_n, v_e, v_d], dtype=float) - d_body
        v_cmd_body[0:2] = np.clip(v_cmd_body[0:2], -2.2, 2.2)
        v_cmd_body[2] = float(np.clip(v_cmd_body[2], -max(float(ascend_mps) + 0.5, 1.8), 1.0))

        prev_cmd_body = v_cmd_body.copy()
        prev_yaw = yaw
        prev_t = now

        if recorder is not None and target_id is not None:
            recorder.set_status(target_id, "安全垂直退出")

        trace.append(
            {
                "step": len(trace),
                "t_s": round(now - t0, 3),
                "wall_s": round(time.time(), 3),
                "monotonic_s": time.monotonic(),
                "pose_ned": [round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3), round(yaw, 4)],
                "alt_m": round(alt_m, 2),
                "horiz_err_m": round(horiz_err, 3),
                "cmd_body": [round(float(v_cmd_body[0]), 2), round(float(v_cmd_body[1]), 2), round(float(v_cmd_body[2]), 2)],
                "dob_est_ned": [round(float(x), 3) for x in dob.disturbance_ned],
            }
        )

        await drone.move_by_velocity_body_frame_async(
            float(v_cmd_body[0]),
            float(v_cmd_body[1]),
            float(v_cmd_body[2]),
            duration=0.4,
            yaw=0.0,
            yaw_is_rate=True,
        )
        await asyncio.sleep(0.08)

    hover = await hold_dob_hover(drone, dob.disturbance_ned, duration_s=0.35, leave_active_s=0.8)
    await hover["final_pulse"]
    final_pos, _ = _read_pose_yaw_ned(drone)
    final_alt = -float(final_pos[2])
    return {
        "stop_reason": stop_reason,
        "exited": bool(final_alt >= float(target_alt_m) - 1.5),
        "final_alt_m": round(final_alt, 2),
        "max_horiz_err_m": round(max_horiz_err_m, 3),
        "duration_s": round(time.monotonic() - t0, 2),
        "steps": len(trace),
        "final_dob_ned_mps": [round(float(x), 3) for x in dob.disturbance_ned],
        "trace": trace,
    }


async def run_dino_visual_servo(
    *,
    client: Any,
    drone: Any,
    drone_id: str,
    target_id: str,
    matcher: SharedDinoMatcher,
    template_image_path: Path | str,
    servo_cfg: dict[str, Any],
    collision_flags: dict[str, int],
    recorder: Any | None = None,
    midrange_reselect_cb: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    midrange_reselect_depth_m: float | None = None,
    midrange_reselect_retries: int = 1,
    midnear_capture_cb: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    midnear_capture_depth_m: float | None = None,
) -> dict[str, Any]:
    """Run real closed-loop DINOv2 + RGB-D oblique visual servo approach for one UAV."""
    roi = servo_cfg.get("template_roi")
    proto, patch_count = matcher.build_prototype(template_image_path, roi=roi)

    part_cfg = servo_cfg.get("part_tracking")
    part_proto = None
    part_patch_count = None
    part_width = None
    eff_part_roi = None
    roi_bridged = False
    if part_cfg is not None:
        if roi is not None:
            eff_part_roi, roi_bridged = stabilize_extreme_part_roi(roi, part_cfg["part_roi"])
        else:
            eff_part_roi = [float(v) for v in part_cfg["part_roi"]]
        part_cfg = {**part_cfg, "effective_part_roi": eff_part_roi, "roi_inward_bridged": roi_bridged}
        part_proto, part_patch_count, part_width = matcher.build_part_prototype(
            template_image_path, eff_part_roi, roi)
        if roi is not None:
            whole = np.asarray(roi)
            part = np.asarray(eff_part_roi)
            part_offset = (part[:2] + part[2:] - whole[:2] - whole[2:]) / 2
        else:
            part_offset = np.zeros(2, dtype=float)

    pitch_deg = float(servo_cfg.get("camera_pitch_deg", -30.0))
    stop_dist = float(servo_cfg.get("stop_dist_m", 5.8))
    if "min_safe_stop_dist_m" in servo_cfg or "stop_dist_m" not in servo_cfg:
        stop_dist = max(stop_dist, float(servo_cfg.get("min_safe_stop_dist_m", 3.5)))
    base_stop_dist = stop_dist
    enable_span_stop = bool(servo_cfg.get("enable_span_aware_stop_dist", True))
    max_span_stop_dist = float(servo_cfg.get("max_span_stop_dist_m", 13.5))
    span_stop_adj = None
    if part_cfg is not None and enable_span_stop:
        stop_dist, span_stop_adj = compute_span_aware_stop_dist(
            base_stop_dist, eff_part_roi, part_cfg.get("reference_depth_m"), max_stop_dist_m=max_span_stop_dist,
        )
    quality_cfg = CaptureQualityConfig(**(servo_cfg.get("capture_quality_config") or {}))
    capture_quality = None
    depth_arr = None
    slow_dist = float(servo_cfg.get("slow_dist_m", 24.0))
    close_range_m = float(servo_cfg.get("close_range_m", 12.0))
    switch_depth = max(stop_dist + 3.0, float(servo_cfg.get("part_switch_depth_m", close_range_m)))
    midrange_enabled = (
        midrange_reselect_cb is not None and midrange_reselect_depth_m is not None
        and midrange_reselect_depth_m > 0
    )
    midrange_event = None
    midnear_enabled = (
        midnear_capture_cb is not None and midnear_capture_depth_m is not None
        and midnear_capture_depth_m > stop_dist + 1.2
    )
    midnear_work: asyncio.Task | None = None
    midnear_event = None
    midnear_result = {}
    part_stage = "whole" if part_cfg is not None or midrange_enabled else "single"
    stage_events = []
    switch_streak = 0
    near_center = None
    part_peak_ref = None
    part_reacquire = False
    reference_depth = None
    near_source_range = None
    near_center_gate = float(servo_cfg.get("part_center_gate", 0.25))
    part_depth_margin = float(servo_cfg.get("part_standoff_depth_margin_m", 2.5))
    settle_duration = float(servo_cfg.get("part_standoff_settle_s", 6.0))
    settled_since: float | None = None
    close_speed_mps = float(servo_cfg.get("close_speed_mps", 0.75))
    depth_gate_margin_m = float(servo_cfg.get("depth_gate_margin_m", 15.0))
    whole_search_radius = float(servo_cfg.get("whole_search_radius", 0.40))
    whole_center = tuple(np.asarray(roi[:2]) + roi[2:] - 1.0) if roi is not None else None
    v_forward = float(servo_cfg.get("v_forward_mps", 2.2))
    v_down = float(servo_cfg.get("v_down_mps", 0.7))
    max_down = max(1.6, v_down)
    k_yaw = float(servo_cfg.get("k_yaw", 0.85))
    yaw_max = float(servo_cfg.get("yaw_max_rps", 0.45))
    k_vert = float(servo_cfg.get("k_vert", 1.2))
    allow_climb = bool(servo_cfg.get("allow_climb", False))
    approach_slope = math.tan(math.radians(-pitch_deg))
    min_peak = float(servo_cfg.get("min_peak", 0.25))
    min_alt_m = float(servo_cfg.get("min_alt_m", 5.0))
    max_alt_m = float(servo_cfg.get("max_alt_m", 60.0))
    depth_guard_m = float(servo_cfg.get("depth_guard_m", 2.5))
    confirm_target = int(servo_cfg.get("confirm_frames", 3))
    max_duration_s = float(servo_cfg.get("max_duration_s", 55.0))
    ema_alpha_xy = float(servo_cfg.get("ema_alpha_xy", 0.50))
    ema_alpha_d = float(servo_cfg.get("ema_alpha_depth", 0.5))
    controller_mode = str(servo_cfg.get("controller", "baseline_p"))
    cbf_filter: CBFQPVisualServoFilter | None = None
    corridor_spec = servo_cfg.get("approach_corridor")
    corridor = ApproachCorridor(**corridor_spec) if isinstance(corridor_spec, dict) else corridor_spec
    neighbor_source = servo_cfg.get("neighbor_states")
    if controller_mode == "cbf_qp":
        cbf_cfg_raw = dict(servo_cfg.get("cbf_config") or {})
        cbf_cfg = CBFQPConfig(
            enable_fov_cbf=bool(cbf_cfg_raw.get("enable_fov_cbf", True)),
            enable_depth_cbf=bool(cbf_cfg_raw.get("enable_depth_cbf", True)),
            enable_obstacle_memory=bool(cbf_cfg_raw.get("enable_obstacle_memory", True)),
            enable_altitude_cbf=bool(cbf_cfg_raw.get("enable_altitude_cbf", True)),
            fov_x_deg=float(servo_cfg.get("camera_fov_deg", 90.0)),
            fov_max_x=float(cbf_cfg_raw.get("fov_max_x", 0.78)),
            fov_max_y=float(cbf_cfg_raw.get("fov_max_y", 0.78)),
            alpha_fov=float(cbf_cfg_raw.get("alpha_fov", 1.6)),
            obs_safe_radius_m=float(cbf_cfg_raw.get("obs_safe_radius_m", max(2.2, depth_guard_m))),
            alpha_obs=float(cbf_cfg_raw.get("alpha_obs", 1.2)),
            cylindrical_obs=False,
            min_alt_m=min_alt_m,
            max_alt_m=max_alt_m,
            v_min=(-1.5, -1.5, -1.0 if allow_climb else -0.35, -yaw_max),
            v_max=(v_forward, 1.5, max_down, yaw_max),
            max_accel_mps2=float(cbf_cfg_raw.get("max_accel_mps2", 2.0)),
            max_yaw_accel_rps2=float(cbf_cfg_raw.get("max_yaw_accel_rps2", 1.8)),
            **{key: cbf_cfg_raw[key] for key in _CBF_OPTIONAL_CONFIG if key in cbf_cfg_raw},
        )
        cbf_filter = CBFQPVisualServoFilter(cbf_cfg)

    def _build_obs_domain(part_box: Sequence[float] | None, ref_d: float | None) -> EffectiveObservationDomain | None:
        if part_box is None or ref_d is None or float(ref_d) <= 0.3:
            return None
        fov_mx = cbf_filter.cfg.fov_max_x if cbf_filter is not None else 0.78
        fov_my = cbf_filter.cfg.fov_max_y if cbf_filter is not None else 0.78
        eta = cbf_filter.cfg.region_fov_eta if cbf_filter is not None else 1.0
        oblique_fs = cbf_filter.cfg.enable_oblique_foreshortening if cbf_filter is not None else True
        return EffectiveObservationDomain.from_part_roi(
            part_box,
            float(ref_d),
            fov_max_x=fov_mx,
            fov_max_y=fov_my,
            region_eta=eta,
            min_safe_depth_m=base_stop_dist,
            max_stop_dist_m=max_span_stop_dist,
            camera_pitch_deg=pitch_deg,
            fov_x_deg=float(servo_cfg.get("camera_fov_deg", 90.0)),
            enable_oblique_foreshortening=oblique_fs,
        )

    obs_domain: EffectiveObservationDomain | None = (
        _build_obs_domain(eff_part_roi, part_cfg.get("reference_depth_m"))
        if part_cfg is not None else None
    )
    if (
        obs_domain is not None
        and enable_span_stop
        and cbf_filter is not None
        and cbf_filter.cfg.enable_region_fov_cbf
    ):
        domain_stop = obs_domain.recommended_stop_dist_m(base_stop_dist)
        if domain_stop > base_stop_dist:
            stop_dist = domain_stop
            span_stop_adj = {
                "source": "effective_observation_domain",
                "nominal_stop_dist_m": round(base_stop_dist, 2),
                "effective_stop_dist_m": stop_dist,
                "z_min_frame_m": round(obs_domain.framing_min_depth_m(), 3),
                "kappa_xy": [round(obs_domain.kappa_x, 3), round(obs_domain.kappa_y, 3)],
            }
            switch_depth = max(stop_dist + 3.0, float(servo_cfg.get("part_switch_depth_m", close_range_m)))

    delay_comp: VisualDelayCompensator | None = None
    if bool(servo_cfg.get("enable_delay_compensation", False)):
        dc_raw = dict(servo_cfg.get("delay_comp_config") or {})
        dc_cfg = VisualDelayConfig(
            fov_x_deg=float(servo_cfg.get("camera_fov_deg", 90.0)),
            ema_alpha_xy=float(dc_raw.get("ema_alpha_xy", ema_alpha_xy)),
            ema_alpha_depth=float(dc_raw.get("ema_alpha_depth", ema_alpha_d)),
            **{k: v for k, v in dc_raw.items() if k not in ("fov_x_deg", "ema_alpha_xy", "ema_alpha_depth")},
        )
        delay_comp = VisualDelayCompensator(dc_cfg)

    ctrl_args = SimpleNamespace(
        nadir=False,
        mass_stop=0.95,
        v_forward=v_forward,
        v_down=v_down,
        k_vert=k_vert,
        k_yaw=k_yaw,
        yaw_max=yaw_max,
        k_xy=1.0,
        center_gate=0.35,
    )

    drone.set_camera_pose("FrontCamera", _camera_pose(pitch_deg))
    await asyncio.sleep(0.6)

    buf = ServoFrameBuffer(client, drone, target_id=target_id, recorder=recorder)
    buf.start()
    col_baseline = collision_flags.get(drone_id, 0)
    t0 = time.monotonic()
    t0_wall = time.time()
    last_rgb_ts = -1
    last_depth_ts = -1
    xf: float | None = None
    yf: float | None = None
    df: float | None = None
    seed_depth: float | None = None
    confirm_count = 0
    lost_count = 0
    close_latched = False
    prev_cmd = np.zeros(3, dtype=float)
    prev_u4 = np.zeros(4, dtype=float)
    prev_d_hat_body = np.zeros(3, dtype=float)
    prev_tick = time.monotonic()
    steps: list[dict[str, Any]] = []
    stop_reason = "duration_limit"
    cbf_solve_times: list[float] = []
    cbf_interventions: int = 0
    delay_comp_mags: list[float] = []

    try:
        while True:
            now = time.monotonic()
            if now - t0 >= max_duration_s:
                stop_reason = "duration_limit"
                break

            pair = await buf.next_pair(last_rgb_ts, timeout_s=3.0)
            if pair is None:
                stop_reason = "frame_timeout"
                break
            rt, rgb_msg, dt, depth_msg = pair
            last_rgb_ts = rt

            rgb, rgb_info = decode_image(rgb_msg)
            depth_arr = np.asarray(decode_depth_msg(depth_msg), dtype=np.float32)
            if depth_arr.ndim == 3:
                depth_arr = depth_arr[..., 0]

            recovering = lost_count >= 2
            if not steps and whole_center is not None:
                sample = sc.sample_depth_array(depth_arr, *whole_center, half=4)
                if sample is not None and 0.2 < sample < 500:
                    seed_depth = sample
            # A mixed target/background centroid must not widen the initial foreground gate.
            gate_depth = seed_depth
            if df is not None and (seed_depth is None or df < seed_depth):
                gate_depth = df
            gate_max_d = None if gate_depth is None or recovering else gate_depth + depth_gate_margin_m
            search_window = None
            overlay_search_roi = None
            peak_threshold = min_peak
            wide_part_search = part_reacquire
            if part_stage == "part":
                live_range = df if df is not None else near_source_range
                mag = float(np.clip(reference_depth / max(live_range, 0.5), 0.65, 3.0))
                width = 1.0 if wide_part_search else float(np.clip(part_width * mag, 0.25, 0.92))
                cx, cy, mass, peak, sim_2d, search_window = await asyncio.to_thread(
                    query_part_window, matcher, rgb, depth_arr, part_proto, near_center, width, gate_max_d)
                overlay_search_roi = search_window
                if part_peak_ref is not None:
                    peak_threshold = max(min_peak, 0.72 * part_peak_ref)
            else:
                spatial_gate = {}
                if whole_center is not None and whole_search_radius > 0 and not recovering:
                    radius = whole_search_radius * (1.25 if df is None else 1.0)
                    spatial_gate = dict(spatial_center=whole_center, spatial_radius=radius)
                    overlay_search_roi = [
                        round(float(np.clip((whole_center[0] - radius + 1.0) * 0.5, 0.0, 1.0)), 5),
                        round(float(np.clip((whole_center[1] - radius + 1.0) * 0.5, 0.0, 1.0)), 5),
                        round(float(np.clip((whole_center[0] + radius + 1.0) * 0.5, 0.0, 1.0)), 5),
                        round(float(np.clip((whole_center[1] + radius + 1.0) * 0.5, 0.0, 1.0)), 5),
                    ]
                cx, cy, mass, peak, sim_2d = await asyncio.to_thread(
                    matcher.query, rgb, proto, depth_arr=depth_arr, max_depth_m=gate_max_d, **spatial_gate
                )
            locked = peak >= peak_threshold
            if part_stage == "part":
                part_reacquire = not locked

            raw_dist = sc.sample_depth_array(depth_arr, cx, cy, half=4) if locked else None
            if raw_dist is not None and gate_max_d is not None and raw_dist > gate_max_d:
                # Thin foreground can survive DINO's patch mask but miss the point-depth median.
                raw_dist = sc.sample_depth_array(
                    depth_arr, cx, cy, half=12, target_mask=depth_arr <= gate_max_d)
            if part_cfg is not None and (raw_dist is not None and raw_dist >= 500):
                raw_dist = None
            kin = drone.get_ground_truth_kinematics()
            kin_ts = kin.get("time_stamp")
            frame_age_s = (
                (kin_ts - min(rt, dt)) / 1e9
                if isinstance(kin_ts, int) and kin_ts >= max(rt, dt) > 0 else None
            )
            pos = kin["pose"]["position"]
            ori = kin["pose"]["orientation"]
            alt_m = -float(pos["z"])
            drone_pos_ned = np.array([float(pos["x"]), float(pos["y"]), float(pos["z"])], dtype=float)
            drone_yaw = math.atan2(
                2.0 * (float(ori["w"]) * float(ori["z"]) + float(ori["x"]) * float(ori["y"])),
                1.0 - 2.0 * (float(ori["y"]) ** 2 + float(ori["z"]) ** 2),
            )
            cam_rot = _quat_to_rot(depth_msg)

            # The full-frame match reanchors the window. Resume motion on a local depth lock.
            delay_est = None
            cur_dist = None
            if delay_comp is not None:
                step_now = time.monotonic()
                if steps:
                    delay_comp.record_motion(
                        t_start=prev_tick,
                        t_end=step_now,
                        u_cmd_body=prev_u4,
                        d_hat_body=prev_d_hat_body,
                    )
                delay_est = delay_comp.update(
                    now_s=step_now,
                    meas_cx=cx if locked else None,
                    meas_cy=cy if locked else None,
                    meas_depth_m=raw_dist if (raw_dist is not None and not wide_part_search) else None,
                    locked=locked,
                    peak=peak,
                    frame_age_s=frame_age_s,
                    pitch_deg=pitch_deg,
                    reset=recovering or wide_part_search,
                )
                if delay_est.has_state:
                    xf = delay_est.cx
                    yf = delay_est.cy
                    if delay_est.depth_m is not None and not wide_part_search:
                        df = delay_est.depth_m
                        cur_dist = df
                    delay_comp_mags.append(math.hypot(delay_est.comp_dx, delay_est.comp_dy))
            else:
                if raw_dist is not None and not wide_part_search:
                    if recovering:
                        seed_depth = None
                    df = sc.ema_update(None if recovering else df, raw_dist, ema_alpha_d)
                    cur_dist = df
                if locked:
                    reset_center = recovering or wide_part_search
                    xf = sc.ema_update(None if reset_center else xf, cx, ema_alpha_xy)
                    yf = sc.ema_update(None if reset_center else yf, cy, ema_alpha_xy)

            # Separate accepted real visual-depth measurements from short-horizon predicted hold.
            measurement_accepted = bool(
                locked
                and raw_dist is not None
                and not wide_part_search
                and not (delay_est is not None and delay_est.outlier_rejected)
            )
            if part_stage == "part" and locked and not (delay_est is not None and delay_est.outlier_rejected):
                near_center = (np.array([cx, cy]) + 1) / 2
                part_peak_ref = sc.ema_update(part_peak_ref, peak, 0.2)
            if measurement_accepted:
                if recovering:
                    seed_depth = None
                if part_stage != "part":
                    whole_center = (cx, cy)
                    if part_cfg is not None and reference_depth is None:
                        reference_depth = float(part_cfg.get("reference_depth_m") or raw_dist)
                        if obs_domain is None:
                            obs_domain = _build_obs_domain(eff_part_roi, reference_depth)
                            if (
                                obs_domain is not None
                                and enable_span_stop
                                and cbf_filter is not None
                                and cbf_filter.cfg.enable_region_fov_cbf
                            ):
                                domain_stop = obs_domain.recommended_stop_dist_m(base_stop_dist)
                                if domain_stop > base_stop_dist:
                                    stop_dist = domain_stop
                                    span_stop_adj = {
                                        "source": "effective_observation_domain",
                                        "nominal_stop_dist_m": round(base_stop_dist, 2),
                                        "effective_stop_dist_m": stop_dist,
                                        "z_min_frame_m": round(obs_domain.framing_min_depth_m(), 3),
                                        "vertical_facade_weight": obs_domain.vertical_facade_weight,
                                        "kappa_xy": [round(obs_domain.kappa_x, 3), round(obs_domain.kappa_y, 3)],
                                    }
            xf = 0.0 if xf is None else xf
            yf = 0.0 if yf is None else yf
            lost_count = 0 if raw_dist is not None else lost_count + 1
            guard_d, guard_valid_ratio = _central_guard_depth(depth_arr, with_valid_ratio=True)
            eff_dist = cur_dist if guard_d is None else guard_d if cur_dist is None else min(cur_dist, guard_d)
            effective_locked = locked or (delay_est is not None and delay_est.predicted_hold)
            valid_depth_lock = effective_locked and cur_dist is not None and guard_valid_ratio >= quality_cfg.hard_invalid_depth_ratio
            verified_depth_lock = measurement_accepted and cur_dist is not None and guard_valid_ratio >= quality_cfg.hard_invalid_depth_ratio
            at_standoff = bool(valid_depth_lock and eff_dist <= stop_dist)
            hold_forward = part_cfg is not None and at_standoff

            f, r, d_cmd, yaw_rate, _, _ = sc.compute_body_cmd(ctrl_args, xf, yf, 0.0)
            # Attenuate forward speed when target is far off horizontal center
            f *= max(0.0, 1.0 - abs(xf) / 0.55)
            if allow_climb:
                d_cmd = k_vert * yf
            else:
                d_cmd = float(np.clip(d_cmd, 0.0, 1.6))
                if cbf_filter is not None and yf < 0.0:
                    # Stop descending once target rises above image center so wind-slowed approaches never dive into ground/water
                    d_cmd *= max(0.0, 1.0 + float(yf) / 0.15)

            if not valid_depth_lock:
                f = r = d_cmd = yaw_rate = 0.0
            else:
                if eff_dist <= close_range_m:
                    close_latched = True
                scale = sc.depth_speed_scale(eff_dist, slow_dist, stop_dist, 0.22)
                f *= scale
                r *= scale
                if allow_climb:
                    # Follow the look-down ray during translation and correct framing even at standoff.
                    descent = 0.0 if hold_forward else f * approach_slope
                    vert_cap = close_speed_mps if close_latched else max_down
                    d_cmd = float(np.clip(descent + d_cmd, -min(1.0, vert_cap), vert_cap))
                else:
                    d_cmd *= scale
                if cbf_filter is None:
                    if close_latched:
                        spd = math.sqrt(f * f + r * r + d_cmd * d_cmd)
                        if spd > close_speed_mps:
                            f *= close_speed_mps / spd
                            r *= close_speed_mps / spd
                            d_cmd *= close_speed_mps / spd
                    if alt_m <= min_alt_m + 0.8 and d_cmd > 0.0:
                        d_cmd = 0.0

            switch_after_step = standoff_settled = False
            if dt != last_depth_ts:
                if (
                    part_cfg is not None
                    and part_stage == "whole"
                    and not (midrange_enabled and midrange_event is None)
                ):
                    switch_hit = bool(
                        verified_depth_lock
                        and raw_dist is not None
                        and max(raw_dist, cur_dist) <= switch_depth
                    )
                    switch_streak = switch_streak + 1 if switch_hit else 0
                    switch_after_step = switch_streak >= 2
                range_hit = bool(
                    verified_depth_lock
                    and eff_dist is not None
                    and eff_dist <= stop_dist
                )
                if part_cfg is not None and part_stage == "whole":
                    range_hit = False
                elif part_stage == "part":
                    verified_standoff = bool(verified_depth_lock and eff_dist <= stop_dist)
                    range_hit = (verified_standoff and cur_dist <= stop_dist + part_depth_margin
                                 and max(abs(xf), abs(yf)) <= near_center_gate)
                    in_frame_at_standoff = verified_standoff and max(abs(cx), abs(cy), abs(xf), abs(yf)) <= 0.9
                    if in_frame_at_standoff:
                        if settled_since is None:
                            settled_since = time.monotonic()
                        standoff_settled = time.monotonic() - settled_since >= settle_duration
                    else:
                        settled_since = None
                confirm_count = (confirm_count + 1) if range_hit else 0
                last_depth_ts = dt
            if hold_forward:
                # Use yaw and vertical centring at the standoff while avoiding further forward drift.
                f = r = 0.0
                if guard_d is not None and guard_d <= depth_guard_m + 0.5:
                    d_cmd = 0.0

            tick_dt = max(0.04, min(time.monotonic() - prev_tick, 0.4))
            cbf_res = None
            if cbf_filter is not None and effective_locked and cur_dist is not None:
                obs_body = extract_depth_obstacles_body(
                    depth_arr,
                    pitch_deg=pitch_deg,
                    fov_x_deg=float(servo_cfg.get("camera_fov_deg", 90.0)),
                    max_range_m=max(10.0, cbf_filter.cfg.obs_safe_radius_m * 3.5),
                    cam_rot_world=cam_rot,
                    drone_yaw_rad=drone_yaw,
                )
                # Part confirmation keeps vertical centering active at the stationary horizontal reference.
                u_nom_step = (0.0, 0.0, 0.0, yaw_rate) if confirm_count > 0 and not hold_forward else (f, r, d_cmd, yaw_rate)
                active_kappa_xy = (
                    obs_domain.cbf_consistent_kappa(stop_dist, center_tol=0.12)
                    if obs_domain is not None and part_stage in ("part", "single") else None
                )
                active_vert_w = (
                    obs_domain.effective_vertical_weight()
                    if obs_domain is not None and part_stage in ("part", "single") else None
                )
                cbf_res = cbf_filter.filter_command(
                    u_nom=u_nom_step,
                    prev_u=prev_u4,
                    dt=tick_dt,
                    target_cx=xf,
                    target_cy=yf,
                    target_depth_m=cur_dist,
                    target_kappa_xy=active_kappa_xy,
                    target_vertical_weight=active_vert_w,
                    camera_pitch_deg=pitch_deg,
                    obstacles_body=obs_body,
                    drone_pos_ned=drone_pos_ned,
                    drone_yaw_rad=drone_yaw,
                    now_s=time.monotonic(),
                    alt_m=alt_m,
                    speed_cap_mps=close_speed_mps if close_latched else None,
                    hold_forward=hold_forward,
                    approach_corridor=corridor,
                    neighbor_states=neighbor_source() if callable(neighbor_source) else neighbor_source,
                )
                f, r, d_cmd, yaw_rate = (
                    float(cbf_res.u_safe[0]),
                    float(cbf_res.u_safe[1]),
                    float(cbf_res.u_safe[2]),
                    float(cbf_res.u_safe[3]),
                )
                prev_cmd = np.array([f, r, d_cmd], dtype=float)
                prev_u4 = cbf_res.u_safe.copy()
                if cbf_filter.cfg.enable_dob:
                    prev_d_hat_body = yaw_rotation_z(drone_yaw).T @ cbf_filter.dob.disturbance_ned
                cbf_solve_times.append(cbf_res.solve_time_ms)
                if cbf_res.filter_intervention_norm > 0.02:
                    cbf_interventions += 1
            else:
                if not valid_depth_lock or (confirm_count > 0 and not hold_forward):
                    f = r = d_cmd = yaw_rate = 0.0
                    prev_cmd[:] = 0.0
                    prev_u4[:] = 0.0
                else:
                    # Smooth slew-rate limit on body velocity (legacy baseline_p)
                    max_delta = 1.8 * tick_dt
                    cmd_vec = np.clip(np.array([f, r, d_cmd], dtype=float), prev_cmd - max_delta, prev_cmd + max_delta)
                    if hold_forward:
                        cmd_vec[:2] = 0.0
                    f, r, d_cmd = float(cmd_vec[0]), float(cmd_vec[1]), float(cmd_vec[2])
                    prev_cmd = cmd_vec
                    prev_u4 = np.array([f, r, d_cmd, yaw_rate], dtype=float)
            prev_tick = time.monotonic()

            phase_cn = "停机确认" if confirm_count > 0 else ("视觉抵近" if locked else "失锁悬停")
            if recorder is not None:
                recorder.set_status(target_id, f"高空斜视抵近 · {phase_cn}")
                recorder.set_servo_overlay(
                    target_id,
                    {
                        "mode": "dino",
                        "badge": "实时视觉伺服",
                        "phase_cn": phase_cn,
                        "step": len(steps),
                        "t_s": round(time.monotonic() - t0, 3),
                        "tracking_stage": part_stage,
                        "sim_2d": sim_2d,
                        "cx": float(xf),
                        "cy": float(yf),
                        "raw_cx": float(cx),
                        "raw_cy": float(cy),
                        "search_roi": overlay_search_roi,
                        "peak": float(peak),
                        "depth_m": float(cur_dist) if cur_dist is not None else None,
                        "raw_depth_m": float(raw_dist) if raw_dist is not None else None,
                        "guard_depth_m": float(guard_d) if guard_d is not None else None,
                        "eff_depth_m": float(eff_dist) if eff_dist is not None else None,
                        "stop_dist_m": stop_dist,
                        "standoff_hold": bool(hold_forward),
                        "alt_m": round(alt_m, 3),
                        "pose_ned": [
                            round(float(pos["x"]), 3),
                            round(float(pos["y"]), 3),
                            round(float(pos["z"]), 3),
                            round(float(drone_yaw), 4),
                        ],
                        "frame_age_s": round(frame_age_s, 3) if frame_age_s is not None else None,
                        "cbf_active": int(cbf_res.n_active_constraints) if cbf_res is not None else 0,
                        "cbf_intervention": round(float(cbf_res.filter_intervention_norm), 4) if cbf_res is not None else 0.0,
                        "cmd_fwd": f,
                        "cmd_right": r,
                        "cmd_down": d_cmd,
                        "cmd_yaw": yaw_rate,
                        "confirm": confirm_count,
                        "confirm_target": confirm_target,
                        "locked": locked,
                        "rgb": rgb,
                        "depth_arr": depth_arr,
                    },
                )

            step_row = {
                "step": len(steps),
                "t_s": round(time.monotonic() - t0, 3),
                "wall_s": round(time.time(), 3),
                "monotonic_s": time.monotonic(),
                "pose_ned": [
                    round(float(pos["x"]), 3),
                    round(float(pos["y"]), 3),
                    round(float(pos["z"]), 3),
                    round(float(drone_yaw), 4),
                ],
                "alt_m": round(alt_m, 2),
                "cx": round(float(xf), 3),
                "cy": round(float(yf), 3),
                "peak": round(float(peak), 3),
                "frame_age_s": round(frame_age_s, 3) if frame_age_s is not None else None,
                "frame_skew_s": round(abs(rt - dt) / 1e9, 3),
                "depth_m": round(float(cur_dist), 2) if cur_dist is not None else None,
                "guard_depth_m": round(float(guard_d), 2) if guard_d is not None else None,
                "eff_depth_m": round(float(eff_dist), 2) if eff_dist is not None else None,
                "cmd_body": [round(f, 2), round(r, 2), round(d_cmd, 2), round(yaw_rate, 3)],
                "confirm": confirm_count,
                "locked": locked,
            }
            if part_cfg is not None or midrange_enabled:
                step_row.update(tracking_stage=part_stage, part_search_roi=search_window,
                                raw_depth_m=round(float(raw_dist), 3) if raw_dist is not None else None,
                                standoff_hold=hold_forward)
            if cbf_filter is not None:
                step_row["dob_est_ned"] = [round(float(v), 3) for v in cbf_filter.dob.disturbance_ned]
            if cbf_res is not None:
                step_row.update(
                    cbf_solve_ms=cbf_res.solve_time_ms,
                    cbf_intervention=cbf_res.filter_intervention_norm,
                    cbf_min_h_fov=cbf_res.min_h_fov,
                    cbf_min_h_region_fov=cbf_res.min_h_region_fov,
                    cbf_region_fov_active=cbf_res.region_fov_active,
                    cbf_min_h_obs=cbf_res.min_h_obs,
                    cbf_min_obs_dist_m=cbf_res.min_obs_dist_m,
                    cbf_active=cbf_res.n_active_constraints,
                    cbf_slack_fov=round(cbf_res.slack_fov, 4),
                    cbf_slack_obs=round(cbf_res.slack_obs, 4),
                )
            if delay_est is not None:
                step_row.update(delay_est.to_log_dict())
            steps.append(step_row)

            # Safety guards & stop criteria
            if collision_flags.get(drone_id, 0) > col_baseline:
                stop_reason = "collision_guard"
                break
            if guard_d is not None and guard_d < depth_guard_m:
                stop_reason = "depth_guard"
                break
            if alt_m <= min_alt_m:
                stop_reason = "altitude_guard"
                break
            if alt_m > max_alt_m:
                stop_reason = "max_altitude_guard"
                break
            if lost_count >= 15:
                stop_reason = "tracking_lost"
                break
            if (
                midrange_enabled and midrange_event is None and part_stage == "whole"
                and valid_depth_lock and 0 < eff_dist <= midrange_reselect_depth_m
            ):
                midrange_event = {"step": len(steps) - 1, "depth_m": round(eff_dist, 3)}
                step_row["midrange_reselect"] = "frame_unavailable"
                step_row["cmd_body"] = [0.0, 0.0, 0.0, 0.0]
                prev_cmd[:] = 0.0
                prev_u4[:] = 0.0
                confirm_count = 0
                await _hover_zero(drone)
                await asyncio.sleep(0.3)
                settled_pair = await buf.next_pair(last_rgb_ts, timeout_s=0.75)
                if settled_pair is not None:
                    last_rgb_ts, settled_rgb_msg, last_depth_ts, settled_depth_msg = settled_pair
                    settled_rgb, _ = decode_image(settled_rgb_msg)
                    settled_depth = np.asarray(decode_depth_msg(settled_depth_msg), dtype=np.float32)
                    if settled_depth.ndim == 3:
                        settled_depth = settled_depth[..., 0]
                    midrange_event.update(rgb_ts=last_rgb_ts, depth_ts=last_depth_ts)
                    info = {"rgb": settled_rgb, "depth_arr": settled_depth, **midrange_event}
                    if recorder is not None:
                        recorder.set_status(target_id, "中距损伤评估")
                        recorder.set_servo_overlay(target_id, None)
                    try:
                        max_attempts = 1 + max(0, midrange_reselect_retries)
                        for attempt in range(1, max_attempts + 1):
                            midrange_event["attempts"] = attempt
                            work = asyncio.create_task(asyncio.to_thread(midrange_reselect_cb, info))
                            try:
                                result = await asyncio.shield(work) or {}
                                break
                            except asyncio.CancelledError:
                                # The caller closes the selector after the worker returns.
                                await asyncio.gather(work, return_exceptions=True)
                                raise
                            except (OSError, RuntimeError, ValueError):
                                if attempt == max_attempts:
                                    raise
                                await asyncio.sleep(0.2)
                        if "selector" in result:
                            midrange_event["selector"] = result["selector"]
                            midrange_event["depth_path"] = result.get("depth_path")
                        if result.get("midrange_trigger_reason"):
                            midrange_event["trigger_reason"] = result["midrange_trigger_reason"]
                        if result.get("part_roi") is not None and result.get("damage_template"):
                            raw_mid_part_roi = result["part_roi"]
                            mid_whole = result.get("whole_roi", roi)
                            if mid_whole is not None:
                                eff_mid_part_roi, mid_bridged = stabilize_extreme_part_roi(mid_whole, raw_mid_part_roi)
                            else:
                                eff_mid_part_roi, mid_bridged = list(raw_mid_part_roi), False
                            source = result.get("template_image")
                            if source is not None:
                                part_proto, part_patch_count, part_width = matcher.build_part_prototype(
                                    source, eff_mid_part_roi, mid_whole,
                                )
                            else:
                                part_proto, part_patch_count = matcher.build_prototype(result["damage_template"])
                                part_width = float(np.clip(
                                    2.3 * max(eff_mid_part_roi[2] - eff_mid_part_roi[0], eff_mid_part_roi[3] - eff_mid_part_roi[1]), 0.25, 1.0,
                                ))
                            part_cfg = {
                                "part_roi": raw_mid_part_roi,
                                "effective_part_roi": eff_mid_part_roi,
                                "roi_inward_bridged": mid_bridged,
                                "damage_template": result["damage_template"],
                                "template_image": source, "template_source": result.get("template_source", "midrange"),
                                "reference_depth_m": result.get("reference_depth_m"),
                            }
                            reference_depth = float(part_cfg["reference_depth_m"] or cur_dist)
                            obs_domain = _build_obs_domain(eff_mid_part_roi, reference_depth)
                            if obs_domain is not None:
                                mc_xy = (np.asarray(eff_mid_part_roi[:2]) + eff_mid_part_roi[2:]) - 1.0
                                vw = estimate_vertical_facade_weight(
                                    settled_depth,
                                    cx=float(mc_xy[0]), cy=float(mc_xy[1]),
                                    center_depth_m=reference_depth,
                                    half_w_norm=max(0.08, float(eff_mid_part_roi[2] - eff_mid_part_roi[0]) * 0.5),
                                    half_h_norm=max(0.10, float(eff_mid_part_roi[3] - eff_mid_part_roi[1]) * 0.5),
                                    pitch_deg=pitch_deg,
                                )
                                if vw is not None:
                                    obs_domain.vertical_facade_weight = vw
                            if enable_span_stop:
                                if obs_domain is not None and cbf_filter is not None and cbf_filter.cfg.enable_region_fov_cbf:
                                    domain_stop = obs_domain.recommended_stop_dist_m(base_stop_dist)
                                    stop_dist = domain_stop
                                    span_stop_adj = {
                                        "source": "effective_observation_domain",
                                        "nominal_stop_dist_m": round(base_stop_dist, 2),
                                        "effective_stop_dist_m": stop_dist,
                                        "z_min_frame_m": round(obs_domain.framing_min_depth_m(), 3),
                                        "vertical_facade_weight": obs_domain.vertical_facade_weight,
                                        "kappa_xy": [round(obs_domain.kappa_x, 3), round(obs_domain.kappa_y, 3)],
                                    } if domain_stop > base_stop_dist else None
                                else:
                                    stop_dist, span_stop_adj = compute_span_aware_stop_dist(
                                        base_stop_dist, eff_mid_part_roi, reference_depth, max_stop_dist_m=max_span_stop_dist,
                                    )
                            near_source_range = reference_depth
                            near_center = (np.asarray(eff_mid_part_roi[:2]) + eff_mid_part_roi[2:]) / 2
                            df = reference_depth
                            xf = yf = None
                            if delay_comp is not None:
                                delay_comp.reset_state(clear_motion=False)
                            part_stage = "part"
                            step_row["midrange_reselect"] = "triggered_switched"
                            stage_events.append({
                                "step": len(steps), "stage": part_stage, "depth_m": round(eff_dist, 3),
                                "midrange_reselect": "triggered_switched",
                            })
                            if recorder is not None:
                                recorder.set_status(target_id, "锁定受损部位")
                                if hasattr(recorder, "on_stage_switch"):
                                    recorder.on_stage_switch(target_id, {
                                        "step": len(steps),
                                        "t_s": round(time.monotonic() - t0, 3),
                                        "stage": part_stage,
                                        "depth_m": round(eff_dist, 3),
                                        "part_roi": list(eff_mid_part_roi),
                                        "raw_part_roi": list(raw_mid_part_roi),
                                        "roi_inward_bridged": mid_bridged,
                                        "damage_template": str(result["damage_template"]),
                                        "midrange_reselect": "triggered_switched",
                                        "pose_ned": [round(float(pos["x"]), 3), round(float(pos["y"]), 3), round(float(pos["z"]), 3)],
                                    })
                                recorder.set_servo_overlay(target_id, {
                                    "mode": "dino", "phase_cn": "中距离重选", "locked": False,
                                    "cx": float(2 * near_center[0] - 1), "cy": float(2 * near_center[1] - 1),
                                    "depth_m": reference_depth, "stop_dist_m": stop_dist,
                                })
                        elif result.get("stop_servo"):
                            midrange_event["stopped_servo"] = True
                            step_row["midrange_reselect"] = str(result.get("midrange_status") or "triggered_stop")
                            stop_reason = str(result.get("stop_reason") or "midrange_intact_d0")
                            if recorder is not None:
                                recorder.set_status(target_id, "中距确认完好 · 结束巡检")
                        elif result.get("lora_level") == "D0":
                            step_row["midrange_reselect"] = "confirmed_d0"
                        else:
                            step_row["midrange_reselect"] = "no_damage_template"
                    except (OSError, RuntimeError, ValueError) as exc:
                        step_row["midrange_reselect"] = "failed"
                        midrange_event["error"] = str(exc)
                midrange_event.setdefault("attempts", 0)
                midrange_event["status"] = step_row["midrange_reselect"]
                if midrange_event.get("stopped_servo"):
                    break
                continue
            if confirm_count >= confirm_target:
                stop_reason = "range_confirmed"
                break
            if standoff_settled:
                stop_reason = "standoff_settled"
                break

            if (
                midnear_enabled and midnear_work is None
                and (part_stage in ("part", "single") or (part_cfg is None and not midrange_enabled))
                and verified_depth_lock and stop_dist + 1.2 < eff_dist <= midnear_capture_depth_m
            ):
                midnear_event = {"step": step_row["step"], "depth_m": round(eff_dist, 3)}
                midnear_work = asyncio.create_task(asyncio.to_thread(midnear_capture_cb, {
                    "rgb": rgb, "depth_arr": depth_arr, "rgb_msg": rgb_msg,
                    "encoding": (rgb_info or {}).get("encoding"), "kin_pose": kin["pose"],
                    "time_stamp_rgb": rt, "time_stamp_depth": dt,
                }))

            if switch_after_step:
                near_source_range = cur_dist
                mag = float(np.clip(reference_depth / max(cur_dist, 0.5), 0.65, 3.0))
                near_center = np.clip((np.array([cx, cy]) + 1) / 2 + part_offset * mag, 0.0, 1.0)
                part_stage = "part"
                stage_events.append({"step": len(steps), "stage": part_stage, "depth_m": round(cur_dist, 3),
                                     "raw_depth_m": round(raw_dist, 3)})
                if recorder is not None and hasattr(recorder, "on_stage_switch"):
                    recorder.on_stage_switch(target_id, {
                        "step": len(steps),
                        "t_s": round(time.monotonic() - t0, 3),
                        "stage": part_stage,
                        "depth_m": round(cur_dist, 3),
                        "raw_depth_m": round(raw_dist, 3),
                        "pose_ned": [round(float(pos["x"]), 3), round(float(pos["y"]), 3), round(float(pos["z"]), 3)],
                    })
                xf = yf = None
                if delay_comp is not None:
                    delay_comp.reset_state(clear_motion=False)
                if obs_domain is None and eff_part_roi is not None and reference_depth is not None:
                    obs_domain = _build_obs_domain(eff_part_roi, reference_depth)
                if obs_domain is not None and cur_dist is not None:
                    vw = estimate_vertical_facade_weight(
                        depth_arr,
                        cx=float(2.0 * near_center[0] - 1.0),
                        cy=float(2.0 * near_center[1] - 1.0),
                        center_depth_m=float(cur_dist),
                        half_w_norm=float(np.clip(obs_domain.kappa_x / max(float(cur_dist), 1.0), 0.08, 0.25)),
                        half_h_norm=float(np.clip(obs_domain.kappa_y / max(float(cur_dist), 1.0), 0.10, 0.28)),
                        pitch_deg=pitch_deg,
                    )
                    if vw is not None:
                        obs_domain.vertical_facade_weight = vw
                    if enable_span_stop and cbf_filter is not None and cbf_filter.cfg.enable_region_fov_cbf:
                        stop_dist = obs_domain.recommended_stop_dist_m(base_stop_dist)
                        span_stop_adj = {
                            "source": "effective_observation_domain",
                            "nominal_stop_dist_m": round(base_stop_dist, 2),
                            "effective_stop_dist_m": stop_dist,
                            "z_min_frame_m": round(obs_domain.framing_min_depth_m(), 3),
                            "vertical_facade_weight": round(obs_domain.effective_vertical_weight(), 3),
                            "kappa_xy": [round(obs_domain.kappa_x, 3), round(obs_domain.kappa_y, 3)],
                        } if stop_dist > base_stop_dist else None
                confirm_count = 0

            # Fire velocity pulse non-blockingly so next perception tick overrides seamlessly.
            await drone.move_by_velocity_body_frame_async(
                f, r, d_cmd, duration=0.45, yaw=yaw_rate, yaw_is_rate=True
            )

        if cbf_filter is not None and cbf_filter.cfg.enable_dob:
            await hold_dob_hover(drone, cbf_filter.dob.disturbance_ned, duration_s=0.35, leave_active_s=1.4)
        else:
            await _hover_zero(drone)
        if servo_cfg.get("evaluate_capture_quality", True):
            final_pair = await buf.next_pair(last_rgb_ts, timeout_s=0.35)
            if final_pair is not None:
                depth_arr = decode_depth_msg(final_pair[3])
                if depth_arr.ndim == 3:
                    depth_arr = depth_arr[..., 0]
            if depth_arr is not None:
                capture_quality = evaluate_capture_quality(depth_arr, config=quality_cfg).to_dict()
    finally:
        buf.stop()
        if recorder is not None:
            recorder.set_servo_overlay(target_id, None)
        if midnear_work is not None:
            try:
                midnear_result["midnear_capture"] = {**midnear_event, **await midnear_work}
            except (OSError, KeyError, RuntimeError, ValueError, cv2.error) as exc:
                midnear_result["midnear_capture_error"] = {**midnear_event, "error": str(exc)}

    final_pos = drone.get_ground_truth_kinematics()["pose"]["position"]
    cbf_summary = None
    if cbf_filter is not None:
        cbf_summary = {
            "solve_ms_median": round(float(np.median(cbf_solve_times)), 3) if cbf_solve_times else None,
            "solve_ms_p95": round(float(np.percentile(cbf_solve_times, 95)), 3) if cbf_solve_times else None,
            "interventions": cbf_interventions,
            "enable_fov_cbf": cbf_filter.cfg.enable_fov_cbf,
            "enable_region_fov_cbf": cbf_filter.cfg.enable_region_fov_cbf,
            "region_fov_eta": cbf_filter.cfg.region_fov_eta,
            "enable_depth_cbf": cbf_filter.cfg.enable_depth_cbf,
            "enable_obstacle_memory": cbf_filter.cfg.enable_obstacle_memory,
            "enable_dob": cbf_filter.cfg.enable_dob,
            "final_dob_ned_mps": [round(float(v), 3) for v in cbf_filter.dob.disturbance_ned],
        }
    obs_domain_eval = None
    if obs_domain is not None and steps and steps[-1].get("depth_m") is not None:
        obs_domain_eval = obs_domain.evaluate_state(
            steps[-1]["cx"], steps[-1]["cy"], steps[-1]["depth_m"],
        )
    delay_comp_summary = None
    if delay_comp is not None:
        delay_comp_summary = {
            "enabled": True,
            "total_updates": delay_comp.total_updates,
            "outliers_rejected": delay_comp.outliers_rejected,
            "outliers_soft_gated": delay_comp.outliers_soft_gated,
            "predicted_hold_steps": delay_comp.predicted_hold_steps,
            "comp_mag_median_norm": round(float(np.median(delay_comp_mags)), 4) if delay_comp_mags else 0.0,
        }
    return {
        "mode": "dino_oblique",
        "controller": controller_mode,
        "target_id": target_id,
        "drone_id": drone_id,
        "template_image": str(template_image_path),
        "template_roi": roi,
        "template_patches": patch_count,
        "part_tracking": None if part_cfg is None else {
            **part_cfg, "switch_depth_m": switch_depth, "part_patches": part_patch_count,
            "final_stage": part_stage, "stage_events": stage_events,
        },
        **({"midrange_reselect": midrange_event} if midrange_enabled else {}),
        **midnear_result,
        "nominal_stop_dist_m": base_stop_dist,
        "effective_stop_dist_m": stop_dist,
        "span_stop_adjustment": span_stop_adj,
        "effective_observation_domain": obs_domain_eval,
        "delay_compensation": delay_comp_summary,
        "stop_reason": stop_reason,
        "succeeded": (stop_reason in ("range_confirmed", "standoff_settled") or
                      (part_cfg is None and stop_reason in ("depth_guard", "altitude_guard"))),
        "start_wall_s": round(t0_wall, 3),
        "duration_s": round(time.monotonic() - t0, 2),
        "steps": len(steps),
        "final_depth_m": steps[-1]["eff_depth_m"] if steps else None,
        "final_point_depth_m": steps[-1]["depth_m"] if steps else None,
        "final_guard_depth_m": steps[-1]["guard_depth_m"] if steps else None,
        "final_peak": steps[-1]["peak"] if steps else None,
        "final_pose_ned": [round(float(final_pos["x"]), 2), round(float(final_pos["y"]), 2), round(float(final_pos["z"]), 2)],
        "cbf_summary": cbf_summary,
        "capture_quality": capture_quality,
        "trace": steps,
    }


async def run_opening_visual_servo(
    *,
    client: Any,
    drone: Any,
    drone_id: str,
    target_id: str,
    servo_cfg: dict[str, Any],
    collision_flags: dict[str, int],
    recorder: Any | None = None,
) -> dict[str, Any]:
    """Run real closed-loop RGB-D roof-opening alignment and verified vertical descent."""
    min_layer_gap_m = float(servo_cfg.get("min_layer_gap_m", 6.0))
    min_clearance_m = float(servo_cfg.get("min_clearance_m", 1.6))
    align_tol_m = float(servo_cfg.get("align_tol_m", 0.85))
    align_confirm_target = int(servo_cfg.get("align_confirm_frames", 3))
    gain_xy = float(servo_cfg.get("gain_xy", 0.28))
    max_xy_mps = float(servo_cfg.get("max_xy_mps", 0.85))
    descend_mps = float(servo_cfg.get("descend_mps", 2.0))
    target_floor_clearance_m = servo_cfg.get("target_floor_clearance_m")
    estimated_roof_height_m = servo_cfg.get("estimated_roof_height_m")
    target_interior_alt_m = None
    if target_floor_clearance_m is None:
        target_interior_alt_m = float(servo_cfg.get("target_interior_alt_m", 15.0))
    else:
        target_floor_clearance_m = float(target_floor_clearance_m)
    min_floor_guard_m = float(servo_cfg.get("min_floor_guard_m", 5.0))
    max_duration_s = float(servo_cfg.get("max_duration_s", 55.0))
    controller_mode = str(servo_cfg.get("controller", "baseline_p"))
    cbf_filter: CBFQPVisualServoFilter | None = None
    if controller_mode == "cbf_qp":
        cbf_cfg_raw = dict(servo_cfg.get("cbf_config") or {})
        cbf_cfg = CBFQPConfig(
            enable_fov_cbf=False,  # nadir roof breach uses 3D geometric funnel rather than single-point FOV
            enable_depth_cbf=bool(cbf_cfg_raw.get("enable_depth_cbf", True)),
            enable_obstacle_memory=bool(cbf_cfg_raw.get("enable_obstacle_memory", True)),
            enable_altitude_cbf=bool(cbf_cfg_raw.get("enable_altitude_cbf", True)),
            fov_x_deg=float(servo_cfg.get("camera_fov_deg", 90.0)),
            obs_safe_radius_m=float(cbf_cfg_raw.get("obs_safe_radius_m", 1.25)),
            alpha_obs=float(cbf_cfg_raw.get("alpha_obs", 1.35)),
            cylindrical_obs=True,
            cylindrical_z_band_m=float(cbf_cfg_raw.get("cylindrical_z_band_m", 5.0)),
            min_alt_m=min_floor_guard_m if target_interior_alt_m is None else max(1.0, target_interior_alt_m - 0.5),
            max_alt_m=60.0,
            v_min=(-max_xy_mps, -max_xy_mps, -0.8, -0.2),
            v_max=(max_xy_mps, max_xy_mps, descend_mps, 0.2),
            max_accel_mps2=float(cbf_cfg_raw.get("max_accel_mps2", 2.0)),
            **{key: cbf_cfg_raw[key] for key in _CBF_OPTIONAL_CONFIG if key in cbf_cfg_raw},
        )
        cbf_filter = CBFQPVisualServoFilter(cbf_cfg)

    drone.set_camera_pose("FrontCamera", _camera_pose(-90.0))
    await asyncio.sleep(0.8)

    buf = ServoFrameBuffer(client, drone, target_id=target_id, recorder=recorder)
    buf.start()
    col_baseline = collision_flags.get(drone_id, 0)
    t0 = time.monotonic()
    t0_wall = time.time()
    last_rgb_ts = -1
    align_hits = 0
    floor_hits = 0
    lost_count = 0
    align_alt_m = -float(drone.get_ground_truth_kinematics()["pose"]["position"]["z"])
    below_roof_alt_m = (align_alt_m - 6.0 if estimated_roof_height_m is None
                        else float(estimated_roof_height_m) - 2.5)
    phase = "align"  # align -> descend
    prev_u4 = np.zeros(4, dtype=float)
    prev_tick = time.monotonic()
    cbf_solve_times: list[float] = []
    cbf_interventions: int = 0
    steps: list[dict[str, Any]] = []
    stop_reason = "duration_limit"

    try:
        while True:
            if time.monotonic() - t0 >= max_duration_s:
                stop_reason = "duration_limit"
                break

            pair = await buf.next_pair(last_rgb_ts, timeout_s=3.0)
            if pair is None:
                stop_reason = "frame_timeout"
                break
            rt, _rgb_msg, _dt, depth_msg = pair
            last_rgb_ts = rt

            depth_arr = np.asarray(decode_depth_msg(depth_msg), dtype=np.float32)
            if depth_arr.ndim == 3:
                depth_arr = depth_arr[..., 0]

            kin = drone.get_ground_truth_kinematics()
            pos = kin["pose"]["position"]
            ori = kin["pose"]["orientation"]
            alt_m = -float(pos["z"])
            below_roof = alt_m < below_roof_alt_m
            drone_yaw = math.atan2(
                2.0 * (float(ori["w"]) * float(ori["z"]) + float(ori["x"]) * float(ori["y"])),
                1.0 - 2.0 * (float(ori["y"]) ** 2 + float(ori["z"]) ** 2),
            )
            cam_rot = _quat_to_rot(depth_msg)
            guard_d = _central_guard_depth(depth_arr)

            res = compute_nadir_opening_step(
                depth_arr,
                min_layer_gap_m=min_layer_gap_m,
                min_clearance_m=min_clearance_m,
                gain_xy=gain_xy,
                max_xy_mps=max_xy_mps,
                align_tol_m=align_tol_m,
                cam_rot=cam_rot,
                drone_yaw_rad=drone_yaw,
            )

            f = r = d_cmd = 0.0
            if phase == "align":
                # Keep altitude steady during horizontal visual centering
                d_cmd = float(np.clip(0.35 * (alt_m - align_alt_m), -0.5, 0.5))
                if res["detected"]:
                    lost_count = 0
                    f = res["forward_mps"]
                    r = res["right_mps"]
                    if res["aligned"] and res["shaft_clear"]:
                        align_hits += 1
                    else:
                        align_hits = 0
                    if align_hits >= align_confirm_target:
                        phase = "descend"
                        f = r = 0.0
                        d_cmd = descend_mps if target_interior_alt_m is None else descend_mps * 0.6
                else:
                    lost_count += 1
                    align_hits = 0
                phase_cn = f"破口对准 {align_hits}/{align_confirm_target}" if res["detected"] else "搜索屋顶破口"
            else:
                if target_interior_alt_m is None:
                    center_on_opening = not below_roof
                    if not below_roof:
                        d_cmd = descend_mps
                    elif guard_d is not None:
                        rem_floor = max(0.0, guard_d - target_floor_clearance_m)
                        d_cmd = float(np.clip(rem_floor * 0.6, 0.45, descend_mps))
                else:
                    center_on_opening = alt_m > target_interior_alt_m + 10.0
                    rem_alt = max(0.0, alt_m - target_interior_alt_m)
                    d_cmd = float(np.clip(rem_alt * 0.6, 0.55, descend_mps))
                if res["detected"] and center_on_opening:
                    # Keep gentle horizontal centering while roof rim is still in FOV
                    f = float(np.clip(res["forward_mps"] * 0.45, -0.5, 0.5))
                    r = float(np.clip(res["right_mps"] * 0.45, -0.5, 0.5))
                phase_cn = f"垂直穿洞入室({alt_m:.1f}m)"

            tick_dt = max(0.04, min(time.monotonic() - prev_tick, 0.4))
            cbf_res = None
            if cbf_filter is not None:
                # Apply the altitude barrier in floor-relative coordinates once the floor is visible.
                cbf_alt_m = alt_m
                if target_interior_alt_m is None:
                    cbf_alt_m = guard_d if below_roof else None
                drone_pos_ned = np.array([float(pos["x"]), float(pos["y"]), float(pos["z"])], dtype=float)
                rim_obs = extract_opening_rim_obstacles_body(
                    depth_arr,
                    visible_gap_mask=res["visible_gap_mask"],
                    near_layer_depth_m=res["near_layer_depth_m"],
                    fov_x_deg=float(servo_cfg.get("camera_fov_deg", 90.0)),
                    cam_rot_world=cam_rot,
                    drone_yaw_rad=drone_yaw,
                )
                cbf_res = cbf_filter.filter_command(
                    u_nom=(f, r, d_cmd, 0.0),
                    prev_u=prev_u4,
                    dt=tick_dt,
                    obstacles_body=rim_obs,
                    drone_pos_ned=drone_pos_ned,
                    drone_yaw_rad=drone_yaw,
                    now_s=time.monotonic(),
                    alt_m=cbf_alt_m,
                )
                f, r, d_cmd = float(cbf_res.u_safe[0]), float(cbf_res.u_safe[1]), float(cbf_res.u_safe[2])
                prev_u4 = cbf_res.u_safe.copy()
                cbf_solve_times.append(cbf_res.solve_time_ms)
                if cbf_res.filter_intervention_norm > 0.02:
                    cbf_interventions += 1
            else:
                prev_u4 = np.array([f, r, d_cmd, 0.0], dtype=float)
            prev_tick = time.monotonic()

            if recorder is not None:
                recorder.set_status(target_id, f"视觉伺服·{phase_cn}")
                recorder.set_servo_overlay(
                    target_id,
                    {
                        "mode": "opening",
                        "badge": "实时视觉伺服",
                        "phase_cn": phase_cn,
                        "gap_mask": res["visible_gap_mask"],
                        "cx": float(res["cx"]),
                        "cy": float(res["cy"]),
                        "err_horiz_m": res["err_horiz_m"],
                        "clearance_m": res["clearance_m"],
                        "depth_m": res["center_p10_depth_m"] or guard_d,
                        "cmd_fwd": f,
                        "cmd_right": r,
                        "cmd_down": d_cmd,
                        "cmd_yaw": 0.0,
                        "confirm": align_confirm_target if phase == "descend" else align_hits,
                        "confirm_target": align_confirm_target,
                        "locked": bool(res["detected"] or phase == "descend"),
                    },
                )

            step_row = {
                "step": len(steps),
                "t_s": round(time.monotonic() - t0, 3),
                "wall_s": round(time.time(), 3),
                "monotonic_s": time.monotonic(),
                "pose_ned": [
                    round(float(pos["x"]), 3),
                    round(float(pos["y"]), 3),
                    round(float(pos["z"]), 3),
                    round(float(drone_yaw), 4),
                ],
                "phase": phase,
                "alt_m": round(alt_m, 2),
                "detected": res["detected"],
                "err_horiz_m": res["err_horiz_m"],
                "clearance_m": res["clearance_m"],
                "near_layer_depth_m": res["near_layer_depth_m"],
                "center_p10_depth_m": res["center_p10_depth_m"],
                "guard_depth_m": round(float(guard_d), 2) if guard_d is not None else None,
                "cmd_body": [round(f, 2), round(r, 2), round(d_cmd, 2)],
                "align_hits": align_hits,
            }
            if cbf_filter is not None:
                step_row["dob_est_ned"] = [round(float(v), 3) for v in cbf_filter.dob.disturbance_ned]
            if cbf_res is not None:
                step_row.update(
                    cbf_solve_ms=cbf_res.solve_time_ms,
                    cbf_intervention=cbf_res.filter_intervention_norm,
                    cbf_min_h_obs=cbf_res.min_h_obs,
                    cbf_min_obs_dist_m=cbf_res.min_obs_dist_m,
                    cbf_active=cbf_res.n_active_constraints,
                    cbf_slack_obs=round(cbf_res.slack_obs, 4),
                )
            steps.append(step_row)

            if collision_flags.get(drone_id, 0) > col_baseline:
                stop_reason = "collision_guard"
                break
            if phase == "descend":
                if target_interior_alt_m is None:
                    if guard_d is not None and guard_d <= min_floor_guard_m:
                        stop_reason = "floor_depth_guard"
                        break
                    at_floor_clearance = (below_roof and guard_d is not None
                                          and guard_d <= target_floor_clearance_m + 0.5)
                    floor_hits = floor_hits + 1 if at_floor_clearance else 0
                    if floor_hits >= 2:
                        stop_reason = "interior_reached"
                        break
                else:
                    if alt_m <= target_interior_alt_m + 0.6:
                        stop_reason = "interior_reached"
                        break
                    if guard_d is not None and guard_d < min_floor_guard_m:
                        stop_reason = "floor_depth_guard"
                        break
            if phase == "align" and lost_count >= 15:
                stop_reason = "opening_lost"
                break

            await drone.move_by_velocity_body_frame_async(f, r, d_cmd, duration=0.45, yaw=0.0, yaw_is_rate=True)

        if cbf_filter is not None and cbf_filter.cfg.enable_dob:
            await hold_dob_hover(drone, cbf_filter.dob.disturbance_ned, duration_s=0.35, leave_active_s=1.5)
        else:
            await _hover_zero(drone)
    finally:
        buf.stop()
        if recorder is not None:
            recorder.set_servo_overlay(target_id, None)

    final_pos = drone.get_ground_truth_kinematics()["pose"]["position"]
    final_alt_m = -float(final_pos["z"])
    succeeded = stop_reason == "interior_reached"
    entered_interior = succeeded or (phase == "descend" and final_alt_m < below_roof_alt_m)
    if target_interior_alt_m is not None:
        succeeded = succeeded or stop_reason == "floor_depth_guard"
        entered_interior = phase == "descend" and succeeded
    cbf_summary = None
    if cbf_filter is not None:
        cbf_summary = {
            "solve_ms_median": round(float(np.median(cbf_solve_times)), 3) if cbf_solve_times else None,
            "solve_ms_p95": round(float(np.percentile(cbf_solve_times, 95)), 3) if cbf_solve_times else None,
            "interventions": cbf_interventions,
            "enable_depth_cbf": cbf_filter.cfg.enable_depth_cbf,
            "enable_obstacle_memory": cbf_filter.cfg.enable_obstacle_memory,
            "enable_dob": cbf_filter.cfg.enable_dob,
            "final_dob_ned_mps": [round(float(v), 3) for v in cbf_filter.dob.disturbance_ned],
        }
    return {
        "mode": "opening_nadir",
        "controller": controller_mode,
        "target_id": target_id,
        "drone_id": drone_id,
        "stop_reason": stop_reason,
        "succeeded": succeeded,
        "start_wall_s": round(t0_wall, 3),
        "duration_s": round(time.monotonic() - t0, 2),
        "steps": len(steps),
        "entered_interior": entered_interior,
        "final_alt_m": round(final_alt_m, 2),
        "final_pose_ned": [round(float(final_pos["x"]), 2), round(float(final_pos["y"]), 2), round(float(final_pos["z"]), 2)],
        "cbf_summary": cbf_summary,
        "trace": steps,
    }
