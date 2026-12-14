"""Visibility- and Safety-Aware CBF-QP Visual Servoing Controller.

Provides a unified, Jacobian-singularity-free quadratic-programming safety filter
for both oblique RGB-D visual servoing (`dino_oblique`) and nadir roof-breach
indoor entry (`opening_nadir`), without modifying the legacy proportional baseline.

Key components:
1. Camera interaction-matrix FOV Control Barrier Function (FOV-CBF):
   Keeps the tracked visual target within a safe normalized image box without
   inverting the image Jacobian.
2. RGB-D Depth Obstacle CBF (Depth-CBF) with Local Sliding-Window Obstacle Memory:
   Extracts robust percentile-filtered foreground obstacle points from live depth
   (or roof-breach rim points in nadir entry) and preserves recently observed
   nearby points in world NED for a short TTL to overcome limited camera FOV
   blind spots (e.g., when passing through a roof opening).
3. Unified Diagonal-H Dual QP Solver (FISTA with SLSQP fallback):
   Solves the 6-variable (4 body velocities + 2 nonnegative slacks) strictly
   convex QP in <1 ms using only NumPy/SciPy, guaranteeing feasibility under
   arbitrary disturbances and supporting clean ablation switches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Sequence
import warnings

import numpy as np
from scipy.optimize import minimize

# OpenCV optical frame (x=Right, y=Down, z=Forward) -> ProjectAirSim camera frame (x=Forward, y=Right, z=Down)
CV_TO_SIM = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=float,
)


def pitch_rotation_y(pitch_deg: float) -> np.ndarray:
    """Rotation matrix R_body_from_camsim for camera pitch around body +Right (Y) axis.

    In ProjectAirSim NED/FRD, pitch_deg < 0 pitches the optical axis downward (+Down).
    """
    th = math.radians(float(pitch_deg))
    c, s = math.cos(th), math.sin(th)
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=float,
    )


def body_from_cv_rotation(pitch_deg: float) -> np.ndarray:
    """Rotation matrix R_{body <- cam_cv} mapping OpenCV optical frame into UAV body FRD."""
    return pitch_rotation_y(pitch_deg) @ CV_TO_SIM


def yaw_rotation_z(yaw_rad: float) -> np.ndarray:
    """Rotation matrix R_{ned <- body_yaw} around +Down (Z) axis."""
    c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def image_interaction_matrix(x: float, y: float, z_depth: float) -> np.ndarray:
    """Classic pinhole image Jacobian L_s(x, y, Z) in OpenCV normalized camera coordinates.

    Maps camera twist [vx, vy, vz, wx, wy, wz]^T in C_cv to [dx/dt, dy/dt]^T.
    """
    z = max(float(z_depth), 0.3)
    inv_z = 1.0 / z
    return np.array(
        [
            [-inv_z, 0.0, x * inv_z, x * y, -(1.0 + x * x), y],
            [0.0, -inv_z, y * inv_z, 1.0 + y * y, -x * y, -x],
        ],
        dtype=float,
    )


def optical_axis_body(pitch_deg: float) -> np.ndarray:
    """Unit camera optical axis (+Z_cv) expressed in UAV body FRD frame."""
    return body_from_cv_rotation(pitch_deg)[:, 2].copy()


def estimate_vertical_facade_weight(
    depth_arr: np.ndarray | None,
    *,
    cx: float,
    cy: float,
    center_depth_m: float,
    half_w_norm: float = 0.14,
    half_h_norm: float = 0.18,
    pitch_deg: float = -45.0,
    fov_x_deg: float = 90.0,
    aspect_ratio: float = 16.0 / 9.0,
) -> float | None:
    """Estimate distance-invariant vertical-facade weight in [0, 1] from onboard RGB-D depth gradient.

    Under an oblique look-down camera (pitch < 0):
    - Vertical facade / tower: upper pixels are closer than lower pixels by ~ΔZ_wall = 2 * dy * Z * tan(FOV_y/2) * tan(|pitch|).
    - Flat / horizontal target (e.g. aircraft, road, roof): upper pixels are farther (Z_bot - Z_top <= 0).
    Returns None when depth samples are insufficient.
    """
    if depth_arr is None or depth_arr.ndim < 2 or abs(float(pitch_deg)) > 70.0 or float(pitch_deg) >= -5.0:
        return None
    dh, dw = depth_arr.shape[:2]
    if dh < 8 or dw < 8:
        return None
    z_ref = float(center_depth_m)
    if not math.isfinite(z_ref) or z_ref <= 1.0:
        return None

    u_c = (float(cx) + 1.0) * 0.5 * dw
    v_c = (float(cy) + 1.0) * 0.5 * dh
    hw = max(3, int(round(float(np.clip(half_w_norm, 0.05, 0.25)) * 0.5 * dw)))
    hh = max(4, int(round(float(np.clip(half_h_norm, 0.06, 0.30)) * 0.5 * dh)))

    x0 = max(0, int(round(u_c)) - hw)
    x1 = min(dw, int(round(u_c)) + hw + 1)
    y_top0 = max(0, int(round(v_c)) - hh)
    y_top1 = max(y_top0 + 1, int(round(v_c)) - max(1, hh // 4))
    y_bot0 = min(dh - 1, int(round(v_c)) + max(1, hh // 4))
    y_bot1 = min(dh, int(round(v_c)) + hh + 1)
    if x1 <= x0 or y_top1 <= y_top0 or y_bot1 <= y_bot0:
        return None

    # Keep foreground pixels near the target surface to reject sky/far-ground outliers
    z_lo = max(0.5, z_ref * 0.55)
    z_hi = z_ref + max(8.0, 0.35 * z_ref)
    top_patch = depth_arr[y_top0:y_top1, x0:x1]
    bot_patch = depth_arr[y_bot0:y_bot1, x0:x1]
    top_valid = top_patch[np.isfinite(top_patch) & (top_patch >= z_lo) & (top_patch <= z_hi)]
    bot_valid = bot_patch[np.isfinite(bot_patch) & (bot_patch >= z_lo) & (bot_patch <= z_hi)]
    if top_valid.size < 8 or bot_valid.size < 8:
        return None

    z_top = float(np.median(top_valid))
    z_bot = float(np.median(bot_valid))
    dz_vert = z_bot - z_top  # > 0 means upper part is closer => vertical facade
    # Normalize by analytical vertical-wall depth separation between top and bottom patch centers.
    y_top_c = 0.5 * (y_top0 + y_top1 - 1)
    y_bot_c = 0.5 * (y_bot0 + y_bot1 - 1)
    dy_norm_sep = max(1e-3, 2.0 * (y_bot_c - y_top_c) / float(dh))
    tan_x = math.tan(math.radians(float(fov_x_deg)) * 0.5)
    tan_y = tan_x / max(float(aspect_ratio), 1e-3)
    tan_p = min(math.tan(math.radians(abs(float(pitch_deg)))), 1.2)
    dz_wall = max(0.35, dy_norm_sep * z_ref * tan_y * tan_p)
    return float(np.clip((dz_vert - 0.08) / dz_wall, 0.0, 1.0))


def oblique_foreshortening_offset_m(
    kappa_y: float,
    *,
    pitch_deg: float,
    fov_x_deg: float = 90.0,
    aspect_ratio: float = 16.0 / 9.0,
    kappa_x: float | None = None,
    vertical_weight: float | None = None,
) -> float:
    """Near-edge depth shortening ΔZ_y for an oblique camera viewing a vertical facade.

    For pitch in [-70, 0] deg, the upper edge of a vertical region with angular half-height
    constant kappa_y is closer along the optical axis by:
        ΔZ_y = w_vert * kappa_y * tan(FOV_y / 2) * tan(|pitch|).
    Prefers measured depth-based ``vertical_weight`` in [0, 1] when provided; otherwise falls
    back to 2D aspect ratio ``kappa_y / kappa_x`` in [1.25, 1.65].
    Returns 0 for near-nadir views (|pitch| > 70 deg).
    """
    abs_p = abs(float(pitch_deg))
    if kappa_y <= 0.0 or abs_p <= 1e-3 or abs_p > 70.0:
        return 0.0
    if vertical_weight is not None:
        w_vert = float(np.clip(vertical_weight, 0.0, 1.0))
        if w_vert <= 0.0:
            return 0.0
    else:
        w_vert = 1.0
        if kappa_x is not None and float(kappa_x) > 1e-6:
            ratio = float(kappa_y) / float(kappa_x)
            w_vert = float(np.clip((ratio - 1.25) / 0.40, 0.0, 1.0))
            if w_vert <= 0.0:
                return 0.0
    tan_x = math.tan(math.radians(float(fov_x_deg)) * 0.5)
    tan_y = tan_x / max(float(aspect_ratio), 1e-3)
    tan_p = min(math.tan(math.radians(abs_p)), 1.2)
    return float(max(0.0, w_vert * float(kappa_y) * tan_y * tan_p))


@dataclass
class EffectiveObservationDomain:
    """Unified effective observation domain D_obs for a designated target region.

    Couples three physical constraints under oblique pinhole projection:
    1. Region framing (with oblique near-edge perspective foreshortening):
       |cx| + eta * kappa_x / Z <= fov_max_x
       |cy| + eta * kappa_y / (Z - ΔZ_y) <= fov_max_y
    2. Resolution floor: max(kappa_x, kappa_y) / Z >= min_fill_ratio  =>  Z <= Z_max_res
    3. Physical safety: Z >= min_safe_depth_m
    """

    kappa_x: float
    kappa_y: float
    fov_max_x: float = 0.78
    fov_max_y: float = 0.78
    region_eta: float = 1.0
    min_safe_depth_m: float = 3.5
    min_fill_ratio: float = 0.12
    max_stop_dist_m: float | None = 13.5
    camera_pitch_deg: float = -45.0
    fov_x_deg: float = 90.0
    aspect_ratio: float = 16.0 / 9.0
    enable_oblique_foreshortening: bool = True
    vertical_facade_weight: float | None = None
    stop_fill_limit: float = 0.82

    @classmethod
    def from_part_roi(
        cls,
        part_roi: Sequence[float] | np.ndarray,
        reference_depth_m: float,
        *,
        fov_max_x: float = 0.78,
        fov_max_y: float = 0.78,
        region_eta: float = 1.0,
        min_safe_depth_m: float = 3.5,
        min_fill_ratio: float = 0.12,
        max_stop_dist_m: float | None = 13.5,
        camera_pitch_deg: float = -45.0,
        fov_x_deg: float = 90.0,
        aspect_ratio: float = 16.0 / 9.0,
        enable_oblique_foreshortening: bool = True,
        vertical_facade_weight: float | None = None,
        stop_fill_limit: float = 0.82,
    ) -> "EffectiveObservationDomain":
        roi = [float(v) for v in part_roi]
        z0 = max(float(reference_depth_m), 0.3)
        pw = max(0.0, roi[2] - roi[0])
        ph = max(0.0, roi[3] - roi[1])
        # Normalized image coords span [-1, 1] (width 2), so fractional box span pw corresponds to half-width pw.
        return cls(
            kappa_x=pw * z0,
            kappa_y=ph * z0,
            fov_max_x=float(fov_max_x),
            fov_max_y=float(fov_max_y),
            region_eta=float(np.clip(region_eta, 0.0, 1.3)),
            min_safe_depth_m=max(0.5, float(min_safe_depth_m)),
            min_fill_ratio=max(1e-3, float(min_fill_ratio)),
            max_stop_dist_m=float(max_stop_dist_m) if max_stop_dist_m is not None else None,
            camera_pitch_deg=float(camera_pitch_deg),
            fov_x_deg=float(fov_x_deg),
            aspect_ratio=float(aspect_ratio),
            enable_oblique_foreshortening=bool(enable_oblique_foreshortening),
            vertical_facade_weight=float(np.clip(vertical_facade_weight, 0.0, 1.0)) if vertical_facade_weight is not None else None,
            stop_fill_limit=float(np.clip(stop_fill_limit, 0.5, 0.95)),
        )

    def effective_vertical_weight(self) -> float:
        """Resolved vertical facade weight in [0, 1], frozen across compatibility projection."""
        if not self.enable_oblique_foreshortening:
            return 0.0
        if self.vertical_facade_weight is not None:
            return float(np.clip(self.vertical_facade_weight, 0.0, 1.0))
        if self.kappa_x > 1e-6:
            return float(np.clip((self.kappa_y / self.kappa_x - 1.25) / 0.40, 0.0, 1.0))
        return 1.0 if self.kappa_y > 0.0 else 0.0

    def oblique_depth_offset_y_m(self) -> float:
        if not self.enable_oblique_foreshortening:
            return 0.0
        return oblique_foreshortening_offset_m(
            self.kappa_y,
            kappa_x=self.kappa_x,
            pitch_deg=self.camera_pitch_deg,
            fov_x_deg=self.fov_x_deg,
            aspect_ratio=self.aspect_ratio,
            vertical_weight=self.effective_vertical_weight(),
        )

    def cbf_consistent_kappa(self, stop_dist_m: float, *, center_tol: float = 0.08) -> tuple[float, float]:
        """Project (kappa_x, kappa_y) onto the largest feasible region envelope at ``stop_dist_m``.

        Guarantees that the region-aware FOV-CBF safe set is strictly non-empty at the
        commanded standoff ``stop_dist_m`` (even when ``stop_dist_m`` is capped by
        ``max_stop_dist_m`` for very large structures), preventing QP deadlock/push-back.
        """
        z_stop = max(float(stop_dist_m), 0.8)
        eta = max(self.region_eta, 1e-3)
        tol = max(0.0, float(center_tol))
        eff_x = max(self.fov_max_x - tol, 0.2)
        eff_y = max(self.fov_max_y - tol, 0.2)
        kx_cap = eff_x * z_stop / eta
        kx = min(self.kappa_x, kx_cap)

        dz_y = self.oblique_depth_offset_y_m()
        if self.kappa_y > 1e-6 and dz_y > 0.0:
            slope_y = dz_y / self.kappa_y
            ky_cap = (eff_y * z_stop) / (eta + eff_y * slope_y)
        else:
            ky_cap = eff_y * z_stop / eta
        ky = min(self.kappa_y, ky_cap)
        return float(max(0.0, kx)), float(max(0.0, ky))

    def predicted_half_spans(self, depth_m: float) -> tuple[float, float]:
        z = max(float(depth_m), 0.3)
        dz_y = self.oblique_depth_offset_y_m()
        z_eff_y = max(z - dz_y, 0.35 * z, 0.3)
        return float(self.kappa_x / z), float(self.kappa_y / z_eff_y)

    def framing_min_depth_m(self) -> float:
        zx = (self.region_eta * self.kappa_x) / max(self.fov_max_x, 1e-3)
        zy = (self.region_eta * self.kappa_y) / max(self.fov_max_y, 1e-3) + self.oblique_depth_offset_y_m()
        return float(max(0.0, zx, zy))

    def resolution_max_depth_m(self) -> float:
        if max(self.kappa_x, self.kappa_y) <= 0.0:
            return float("inf")
        mfr = max(self.min_fill_ratio, 1e-3)
        zx = self.kappa_x / mfr if self.kappa_x > 0.0 else 0.0
        zy = (self.kappa_y / mfr + self.oblique_depth_offset_y_m()) if self.kappa_y > 0.0 else 0.0
        return float(max(zx, zy))

    def raw_depth_bounds_m(self) -> tuple[float, float]:
        """True (z_min, z_max) depth bounds without hiding empty domains (z_min > z_max)."""
        z_min = max(self.min_safe_depth_m, self.framing_min_depth_m())
        z_max = self.resolution_max_depth_m()
        return float(z_min), float(z_max)

    def depth_bounds_m(self) -> tuple[float, float]:
        z_min, z_max = self.raw_depth_bounds_m()
        return float(z_min), float(max(z_min, z_max))

    def recommended_stop_dist_m(self, nominal_stop_dist_m: float, *, center_tol: float = 0.05) -> float:
        """Compute standoff inside the effective framing limit (~86% frame fill) with centering tolerance."""
        tol = max(0.0, float(center_tol))
        fill_lim = max(self.fov_max_x, self.stop_fill_limit)
        fill_lim_y = max(self.fov_max_y, self.stop_fill_limit)
        eff_x = max(fill_lim - tol, 0.2)
        eff_y = max(fill_lim_y - tol, 0.2)
        zx = (self.region_eta * self.kappa_x) / eff_x
        zy = (self.region_eta * self.kappa_y) / eff_y + self.oblique_depth_offset_y_m()
        z_frame_tight = float(max(0.0, zx, zy))
        z_req = max(float(nominal_stop_dist_m), self.min_safe_depth_m, z_frame_tight)
        if self.max_stop_dist_m is not None:
            z_req = min(z_req, float(self.max_stop_dist_m))
        return round(float(max(float(nominal_stop_dist_m), z_req)), 2)

    def region_margins(self, cx: float, cy: float, depth_m: float) -> tuple[float, float, float, float]:
        rx, ry = self.predicted_half_spans(depth_m)
        ex = self.region_eta * rx
        ey = self.region_eta * ry
        return (
            float(self.fov_max_x - float(cx) - ex),
            float(self.fov_max_x + float(cx) - ex),
            float(self.fov_max_y - float(cy) - ey),
            float(self.fov_max_y + float(cy) - ey),
        )

    def evaluate_state(self, cx: float, cy: float, depth_m: float) -> dict[str, Any]:
        z = float(depth_m)
        rx, ry = self.predicted_half_spans(z)
        h_xp, h_xm, h_yp, h_ym = self.region_margins(cx, cy, z)
        min_region = float(min(h_xp, h_xm, h_yp, h_ym))
        z_min_raw, z_max_raw = self.raw_depth_bounds_m()
        domain_empty = bool(z_min_raw > z_max_raw)
        framing_ok = min_region >= 0.0 and z > self.oblique_depth_offset_y_m()
        res_ok = max(rx, ry) >= self.min_fill_ratio if max(self.kappa_x, self.kappa_y) > 0.0 else True
        safe_ok = z >= self.min_safe_depth_m
        return {
            "in_domain": bool(framing_ok and res_ok and safe_ok and not domain_empty),
            "domain_empty": domain_empty,
            "framing_satisfied": bool(framing_ok),
            "resolution_satisfied": bool(res_ok),
            "safety_satisfied": bool(safe_ok),
            "min_region_margin": round(min_region, 4),
            "projected_fill_x": round(rx, 4),
            "projected_fill_y": round(ry, 4),
            "z_min_frame_m": round(self.framing_min_depth_m(), 3),
            "z_min_eff_m": round(z_min_raw, 3),
            "z_max_eff_m": round(z_max_raw, 3) if math.isfinite(z_max_raw) else None,
        }


def normalized_fov_jacobian(
    cx: float,
    cy: float,
    z_depth: float,
    *,
    pitch_deg: float,
    fov_x_deg: float = 90.0,
    aspect_ratio: float = 16.0 / 9.0,
) -> np.ndarray:
    """Compute Jacobian J_fov (2x4) mapping body velocity [vf, vr, vd, yaw_rate] -> [dcx/dt, dcy/dt].

    Here cx, cy in [-1, 1] are normalized image coordinates where +/-1 correspond to image borders.
    """
    tan_x = math.tan(math.radians(float(fov_x_deg)) * 0.5)
    tan_y = tan_x / max(float(aspect_ratio), 1e-3)
    x = float(cx) * tan_x
    y = float(cy) * tan_y

    r_b_from_c = body_from_cv_rotation(pitch_deg)
    r_c_from_b = r_b_from_c.T

    # Twist map from [vf, vr, vd, wz] in body FRD to [vc_x, vc_y, vc_z, wc_x, wc_y, wc_z] in C_cv
    twist_map = np.zeros((6, 4), dtype=float)
    twist_map[0:3, 0:3] = r_c_from_b
    twist_map[3:6, 3] = r_c_from_b[:, 2]  # body +Down axis is yaw axis

    l_img = image_interaction_matrix(x, y, z_depth)
    scale = np.diag([1.0 / max(tan_x, 1e-6), 1.0 / max(tan_y, 1e-6)])
    return scale @ l_img @ twist_map


def extract_depth_obstacles_body(
    depth_arr: np.ndarray,
    *,
    pitch_deg: float,
    fov_x_deg: float = 90.0,
    max_range_m: float = 12.0,
    min_range_m: float = 0.25,
    grid_cols: int = 8,
    grid_rows: int = 6,
    percentile: float = 5.0,
    min_cell_pixels: int = 12,
    max_points: int = 12,
    cam_rot_world: np.ndarray | None = None,
    drone_yaw_rad: float | None = None,
    cam_offset_body: tuple[float, float, float] = (0.0, 0.0, 0.3),
    depth_band_m: tuple[float, float] | None = None,
    exclude_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Extract robust nearest foreground obstacle points in body FRD frame from a depth image.

    Uses per-cell low-percentile filtering (default 5th percentile) to suppress isolated
    edge depth noise while preserving thin structures (poles, beams, roof rims).
    Returns an (N, 3) float array in UAV body FRD (meters).
    """
    d = np.asarray(depth_arr, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    h, w = d.shape[:2]
    if h < 4 or w < 4:
        return np.zeros((0, 3), dtype=float)

    focal = (w * 0.5) / math.tan(math.radians(float(fov_x_deg)) * 0.5)
    cx0 = (w - 1) * 0.5
    cy0 = (h - 1) * 0.5

    if cam_rot_world is not None and drone_yaw_rad is not None:
        r_body_from_ned = yaw_rotation_z(drone_yaw_rad).T
        r_body_from_cv = r_body_from_ned @ cam_rot_world @ CV_TO_SIM
    else:
        r_body_from_cv = body_from_cv_rotation(pitch_deg)
    t_offset = np.asarray(cam_offset_body, dtype=float)

    mask_excl = None
    if exclude_mask is not None:
        m = np.asarray(exclude_mask, dtype=bool)
        if m.shape == (h, w):
            mask_excl = m

    pts: list[tuple[float, np.ndarray]] = []
    row_edges = np.linspace(0, h, int(grid_rows) + 1, dtype=int)
    col_edges = np.linspace(0, w, int(grid_cols) + 1, dtype=int)

    for ri in range(int(grid_rows)):
        r0, r1 = int(row_edges[ri]), int(row_edges[ri + 1])
        if r1 <= r0:
            continue
        for ci in range(int(grid_cols)):
            c0, c1 = int(col_edges[ci]), int(col_edges[ci + 1])
            if c1 <= c0:
                continue
            cell = d[r0:r1, c0:c1]
            valid = np.isfinite(cell) & (cell >= min_range_m) & (cell <= max_range_m)
            if depth_band_m is not None:
                valid &= (cell >= float(depth_band_m[0])) & (cell <= float(depth_band_m[1]))
            if mask_excl is not None:
                valid &= ~mask_excl[r0:r1, c0:c1]
            if int(valid.sum()) < int(min_cell_pixels):
                continue
            vals = cell[valid]
            d_rep = float(np.percentile(vals, percentile))
            # Pick representative pixel closest to percentile depth in this cell
            ys, xs = np.where(valid)
            idx = int(np.argmin(np.abs(vals - d_rep)))
            u = float(c0 + xs[idx])
            v = float(r0 + ys[idx])

            ray_cv = np.array([(u - cx0) / focal, (v - cy0) / focal, 1.0], dtype=float)
            # ProjectAirSim depth_camera returns planar Z-depth (optical-axis distance)
            p_cv = ray_cv * d_rep
            p_body = r_body_from_cv @ p_cv + t_offset
            dist = float(np.linalg.norm(p_body))
            if dist >= min_range_m:
                pts.append((dist, p_body))

    if not pts:
        return np.zeros((0, 3), dtype=float)
    pts.sort(key=lambda item: item[0])
    chosen = [p for _, p in pts[: int(max_points)]]
    return np.asarray(chosen, dtype=float)


def extract_opening_rim_obstacles_body(
    depth_arr: np.ndarray,
    *,
    visible_gap_mask: np.ndarray | None,
    near_layer_depth_m: float | None,
    fov_x_deg: float = 90.0,
    cam_rot_world: np.ndarray | None = None,
    drone_yaw_rad: float = 0.0,
    pitch_deg: float = -90.0,
    max_points: int = 16,
    cam_offset_body: tuple[float, float, float] = (0.0, 0.0, 0.3),
) -> np.ndarray:
    """Extract roof-breach rim obstacle points around the open gap in body FRD frame.

    Focuses on roof-level pixels (near `near_layer_depth_m`) that border the visible gap,
    forming a dynamic 3D safety funnel around the opening rim and interior steel purlins.
    """
    d = np.asarray(depth_arr, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    h, w = d.shape[:2]
    if visible_gap_mask is None or near_layer_depth_m is None or h < 8 or w < 8:
        return extract_depth_obstacles_body(
            d,
            pitch_deg=pitch_deg,
            fov_x_deg=fov_x_deg,
            max_range_m=10.0,
            grid_cols=8,
            grid_rows=6,
            max_points=max_points,
            cam_rot_world=cam_rot_world,
            drone_yaw_rad=drone_yaw_rad,
            cam_offset_body=cam_offset_body,
        )

    gap = np.asarray(visible_gap_mask, dtype=bool)
    if gap.shape != (h, w) or not bool(gap.any()):
        return np.zeros((0, 3), dtype=float)

    # Morphological dilation band outside the gap gives immediate rim & purlin pixels
    try:
        import cv2

        k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        rim_band = (cv2.dilate(gap.astype(np.uint8), k_outer) > 0) & ~(
            cv2.erode(gap.astype(np.uint8), k_inner) > 0
        ) & (~gap)
    except Exception:
        rim_band = ~gap

    near_d = float(near_layer_depth_m)
    valid = rim_band & np.isfinite(d) & (d >= max(0.3, near_d - 3.0)) & (d <= near_d + 3.5)
    ys, xs = np.where(valid)
    if xs.size < 8:
        return np.zeros((0, 3), dtype=float)

    focal = (w * 0.5) / math.tan(math.radians(float(fov_x_deg)) * 0.5)
    cx0 = (w - 1) * 0.5
    cy0 = (h - 1) * 0.5

    if cam_rot_world is not None:
        r_body_from_ned = yaw_rotation_z(drone_yaw_rad).T
        r_body_from_cv = r_body_from_ned @ cam_rot_world @ CV_TO_SIM
    else:
        r_body_from_cv = body_from_cv_rotation(pitch_deg)
    t_offset = np.asarray(cam_offset_body, dtype=float)

    # Angular binning around the image center (or gap centroid) to keep uniform 360-deg rim points
    gy, gx = np.where(gap)
    gc_x, gc_y = float(gx.mean()), float(gy.mean())
    angles = np.arctan2(ys - gc_y, xs - gc_x)
    n_bins = max(8, int(max_points))
    bin_edges = np.linspace(-math.pi, math.pi, n_bins + 1)

    pts_out: list[np.ndarray] = []
    for bi in range(n_bins):
        in_bin = (angles >= bin_edges[bi]) & (angles < bin_edges[bi + 1])
        if not bool(in_bin.any()):
            continue
        bx = xs[in_bin]
        by = ys[in_bin]
        bd = d[by, bx]
        # Take the point in this angular sector closest to the gap center (tightest bottleneck)
        radial_sq = (bx - gc_x) ** 2 + (by - gc_y) ** 2
        idx = int(np.argmin(radial_sq))
        u = float(bx[idx])
        v = float(by[idx])
        z_val = float(bd[idx])
        p_cv = np.array([(u - cx0) / focal * z_val, (v - cy0) / focal * z_val, z_val], dtype=float)
        p_body = r_body_from_cv @ p_cv + t_offset
        pts_out.append(p_body)

    if not pts_out:
        return np.zeros((0, 3), dtype=float)
    return np.asarray(pts_out, dtype=float)


class LocalObstacleMemory:
    """Short-horizon world-NED voxel obstacle memory to bridge camera FOV blind spots.

    Stores recently observed nearby obstacle points in world NED (using the drone's
    own pose/odometry) with a finite TTL and voxel deduplication, then transforms active
    points back into the current UAV body FRD frame for Depth-CBF constraints.
    """

    def __init__(
        self,
        *,
        ttl_s: float = 6.0,
        voxel_size_m: float = 0.35,
        max_keep_dist_m: float = 14.0,
        max_points: int = 24,
    ) -> None:
        self.ttl_s = float(ttl_s)
        self.voxel_size_m = max(float(voxel_size_m), 0.05)
        self.max_keep_dist_m = float(max_keep_dist_m)
        self.max_points = int(max_points)
        self._voxels: dict[tuple[int, int, int], tuple[np.ndarray, float]] = {}

    def clear(self) -> None:
        self._voxels.clear()

    def update_and_query_body(
        self,
        obs_body: np.ndarray,
        *,
        drone_pos_ned: np.ndarray,
        drone_yaw_rad: float,
        now_s: float,
    ) -> np.ndarray:
        """Merge current body-frame observations into memory and return nearest active body points."""
        pos = np.asarray(drone_pos_ned, dtype=float).reshape(3)
        r_ned_from_body = yaw_rotation_z(drone_yaw_rad)
        r_body_from_ned = r_ned_from_body.T

        if obs_body is not None and len(obs_body) > 0:
            pts_b = np.asarray(obs_body, dtype=float).reshape(-1, 3)
            pts_ned = (pts_b @ r_ned_from_body.T) + pos
            inv_v = 1.0 / self.voxel_size_m
            for p_w in pts_ned:
                if not np.all(np.isfinite(p_w)):
                    continue
                key = (int(round(p_w[0] * inv_v)), int(round(p_w[1] * inv_v)), int(round(p_w[2] * inv_v)))
                self._voxels[key] = (p_w, float(now_s))

        # Prune expired or far points
        cutoff = float(now_s) - self.ttl_s
        max_d2 = self.max_keep_dist_m ** 2
        active: list[tuple[float, np.ndarray]] = []
        to_delete: list[tuple[int, int, int]] = []
        for key, (p_w, ts) in self._voxels.items():
            if ts < cutoff:
                to_delete.append(key)
                continue
            diff = p_w - pos
            d2 = float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])
            if d2 > max_d2:
                to_delete.append(key)
                continue
            active.append((d2, r_body_from_ned @ diff))
        for key in to_delete:
            self._voxels.pop(key, None)

        if not active:
            return np.zeros((0, 3), dtype=float)
        active.sort(key=lambda item: item[0])
        return np.asarray([p for _, p in active[: self.max_points]], dtype=float)

    def __len__(self) -> int:
        return len(self._voxels)


class VelocityDisturbanceObserver:
    """Lightweight first-order inertia-compensated disturbance observer in world NED.

    Estimates unknown external velocity disturbances (e.g., steady crosswind) purely from
    the residual between measured odometry velocity (finite-differenced UAV pose) and the
    lagged velocity response predicted from previously sent body commands.
    """

    def __init__(
        self,
        *,
        tau_plant_s: float = 0.22,
        gain_beta: float = 0.14,
        max_disturbance_mps: float = 1.25,
        warmup_steps: int = 0,
        warmup_gain_beta: float = 0.45,
        gust_adapt_thresh_mps: float = 0.6,
        residual_clip_mps: float | None = None,
    ) -> None:
        self.tau_plant_s = max(float(tau_plant_s), 0.02)
        self.gain_beta = float(np.clip(gain_beta, 0.01, 0.5))
        self.max_disturbance_mps = float(max_disturbance_mps)
        self.warmup_steps = max(0, int(warmup_steps))
        self.warmup_gain_beta = float(np.clip(warmup_gain_beta, self.gain_beta, 0.95))
        self.gust_adapt_thresh_mps = float(gust_adapt_thresh_mps)
        self.residual_clip_mps = (
            max(1.8, self.max_disturbance_mps * 1.4)
            if residual_clip_mps is None and self.max_disturbance_mps > 1.8
            else 1.8 if residual_clip_mps is None else abs(float(residual_clip_mps))
        )
        self._adaptive = (
            self.warmup_steps > 0 or self.max_disturbance_mps > 1.8
            or self.gust_adapt_thresh_mps != 0.6 or residual_clip_mps is not None
        )
        self._prev_pos_ned: np.ndarray | None = None
        self._v_pred_ned = np.zeros(3, dtype=float)
        self._d_hat_ned = np.zeros(3, dtype=float)
        self._steps = 0
        self._prev_innovation = np.zeros(2, dtype=float)

    def reset(self) -> None:
        self._prev_pos_ned = None
        self._v_pred_ned[:] = 0.0
        self._d_hat_ned[:] = 0.0
        self._steps = 0
        self._prev_innovation[:] = 0.0

    def seed(self, d_hat_ned: tuple[float, float, float] | np.ndarray) -> None:
        """Seed disturbance estimate (world NED m/s) for seamless phase handoff (e.g., hover/exit)."""
        vec = np.asarray(d_hat_ned, dtype=float).reshape(3).copy()
        nrm = float(np.linalg.norm(vec))
        if nrm > self.max_disturbance_mps and nrm > 1e-6:
            vec *= self.max_disturbance_mps / nrm
        self._d_hat_ned = vec
        self._prev_pos_ned = None
        self._v_pred_ned[:] = 0.0
        self._steps = self.warmup_steps
        self._prev_innovation[:] = 0.0

    def update(
        self,
        *,
        drone_pos_ned: np.ndarray,
        prev_cmd_body: np.ndarray,
        prev_yaw_rad: float,
        dt: float,
        cur_yaw_rad: float,
    ) -> np.ndarray:
        """Update world-NED disturbance estimate and return disturbance in current body FRD."""
        pos = np.asarray(drone_pos_ned, dtype=float).reshape(3)
        if self._prev_pos_ned is not None and 0.02 <= float(dt) <= 0.6:
            v_meas_ned = (pos - self._prev_pos_ned) / float(dt)
            v_cmd_ned = yaw_rotation_z(prev_yaw_rad) @ np.asarray(prev_cmd_body[0:3], dtype=float)
            a_plant = float(dt) / (self.tau_plant_s + float(dt))
            self._v_pred_ned = (1.0 - a_plant) * self._v_pred_ned + a_plant * v_cmd_ned
            residual = np.clip(v_meas_ned - self._v_pred_ned, -self.residual_clip_mps, self.residual_clip_mps)
            # Focus DOB primarily on horizontal wind; damp vertical estimate to avoid altitude fighting
            residual[2] *= 0.25
            beta = self.gain_beta
            if self._adaptive:
                if self._steps < self.warmup_steps:
                    beta += (self.warmup_gain_beta - beta) * math.exp(
                        -self._steps / max(1.0, self.warmup_steps / 2.0)
                    )
                innovation = residual[:2] - self._d_hat_ned[:2]
                if float(innovation @ self._prev_innovation) > self.gust_adapt_thresh_mps ** 2:
                    beta = max(beta, self.warmup_gain_beta)
                self._prev_innovation = innovation
                self._steps += 1
            self._d_hat_ned = (1.0 - beta) * self._d_hat_ned + beta * residual
            nrm = float(np.linalg.norm(self._d_hat_ned))
            if nrm > self.max_disturbance_mps and nrm > 1e-6:
                self._d_hat_ned *= self.max_disturbance_mps / nrm
        self._prev_pos_ned = pos.copy()
        return yaw_rotation_z(cur_yaw_rad).T @ self._d_hat_ned

    @property
    def disturbance_ned(self) -> np.ndarray:
        return self._d_hat_ned.copy()


def evaluate_wind_profile_ned(
    t_s: float,
    *,
    base_ned_mps: tuple[float, float, float],
    profile: str = "constant",
    gust_amp_mps: float = 0.0,
    gust_period_s: float = 10.0,
) -> tuple[float, float, float]:
    """Evaluate native aerodynamic wind velocity (world NED m/s) at elapsed time t_s.

    Supports:
    - ``constant``: steady ``base_ned_mps``
    - ``sine``: ``base_ned_mps + dir_hat * gust_amp_mps * sin(2*pi*t/T)``
    - ``step``: square-wave step gust alternating between ``base`` and ``base + dir_hat * gust_amp``
    """
    base = np.asarray(base_ned_mps, dtype=float).reshape(3)
    prof = str(profile or "constant").strip().lower()
    amp = float(gust_amp_mps)
    if prof == "constant" or abs(amp) <= 1e-6:
        return (float(base[0]), float(base[1]), float(base[2]))

    horiz_norm = float(math.hypot(float(base[0]), float(base[1])))
    if horiz_norm > 1e-6:
        direction = np.array([float(base[0]) / horiz_norm, float(base[1]) / horiz_norm, 0.0], dtype=float)
    else:
        direction = np.array([0.0, 1.0, 0.0], dtype=float)

    period = max(float(gust_period_s), 1.0)
    t = max(0.0, float(t_s))
    if prof == "sine":
        delta = amp * math.sin(2.0 * math.pi * t / period)
    elif prof == "step":
        half = 0.5 * period
        phase_in_period = t % period
        delta = amp if phase_in_period >= half else 0.0
    else:
        raise ValueError(f"Unsupported wind profile: {profile!r}")

    out = base + direction * delta
    return (float(out[0]), float(out[1]), float(out[2]))


@dataclass
class ApproachCorridor:
    origin_ned: tuple[float, float, float]
    axis_ned: tuple[float, float]
    half_width_m: float = 3.0
    min_half_width_m: float | None = None
    no_cross_normal_ned: tuple[float, float] | None = None
    no_cross_margin_m: float = 0.5
    lateral_damping_gain: float = 0.45


@dataclass
class NeighborState:
    pos_ned: tuple[float, float, float]
    vel_ned: tuple[float, float, float] = (0.0, 0.0, 0.0)
    safe_radius_m: float | None = None
    drone_id: str = ""


@dataclass
class CBFQPConfig:
    """Configuration for the unified Visibility- and Safety-Aware CBF-QP filter."""

    # Ablation switches
    enable_fov_cbf: bool = True
    enable_depth_cbf: bool = True
    enable_obstacle_memory: bool = True
    enable_altitude_cbf: bool = True
    enable_dob: bool = True

    # Camera parameters
    fov_x_deg: float = 90.0
    aspect_ratio: float = 16.0 / 9.0

    # FOV-CBF parameters (normalized image coords in [-1, 1])
    fov_max_x: float = 0.78
    fov_max_y: float = 0.78
    alpha_fov: float = 1.6
    # Pillar 1: Region-aware FOV-CBF (off by default to preserve legacy point-FOV baseline)
    enable_region_fov_cbf: bool = False
    region_fov_eta: float = 1.0
    enable_oblique_foreshortening: bool = True

    # Depth-CBF parameters
    obs_safe_radius_m: float = 2.0
    alpha_obs: float = 1.2
    cylindrical_obs: bool = False  # True for nadir roof-breach descent funnel
    cylindrical_z_band_m: float = 4.5  # vertical half-band around drone where rim points constrain XY

    # Altitude CBF parameters
    min_alt_m: float = 1.5
    max_alt_m: float = 60.0
    alpha_alt: float = 1.2

    # Velocity and slew-rate limits (body FRD + yaw_rate)
    v_min: tuple[float, float, float, float] = (-2.0, -2.0, -1.5, -0.65)
    v_max: tuple[float, float, float, float] = (2.5, 2.0, 2.0, 0.65)
    max_accel_mps2: float = 2.2
    max_yaw_accel_rps2: float = 1.8

    # QP weights: minimize 0.5*(u-u_nom)^T W (u-u_nom) + 0.5*p_fov*s_fov^2 + 0.5*p_obs*s_obs^2
    weights_u: tuple[float, float, float, float] = (1.0, 1.2, 1.0, 2.0)
    slack_penalty_fov: float = 250.0
    slack_penalty_obs: float = 1200.0
    dob_max_disturbance_mps: float = 1.25
    dob_warmup_steps: int = 0
    dob_warmup_gain_beta: float = 0.45
    enable_corridor_cbf: bool = True
    alpha_corridor: float = 1.5
    alpha_no_cross: float = 1.8
    enable_tangential_escape: bool = False
    tangential_escape_gain: float = 0.85
    max_qp_obs_constraints: int = 12
    enable_inter_agent_cbf: bool = True
    inter_agent_safe_radius_m: float = 3.5
    alpha_inter_agent: float = 1.4
    inter_agent_reciprocity: float = 0.5
    inter_agent_symmetry_break_mps: float = 0.35


@dataclass
class CBFQPResult:
    """Structured output of one CBF-QP filter step for control and logging/paper metrics."""

    u_safe: np.ndarray  # [vf, vr, vd, yaw_rate]
    u_nom: np.ndarray
    slack_fov: float
    slack_obs: float
    min_h_fov: float | None
    min_h_obs: float | None
    min_obs_dist_m: float | None
    n_obs_constraints: int
    n_active_constraints: int
    filter_intervention_norm: float
    solve_time_ms: float
    solver_method: str
    feasible: bool
    min_inter_agent_dist_m: float | None = None
    n_inter_agent_constraints: int = 0
    tangential_escape_active: bool = False
    corridor_offset_m: float | None = None
    min_h_region_fov: float | None = None
    region_fov_active: bool = False


def _minimize_slsqp(objective, initial, *, jac, bounds, constraints, options):
    # SciPy clips line-search trials just outside the supplied box before evaluating them.
    # The returned candidate is still checked against the bounds and CBF constraints.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Values in x were outside bounds during a minimize step, clipping to bounds",
            category=RuntimeWarning, module=r"scipy\.optimize\._(?:optimize|slsqp_py)",
        )
        return minimize(objective, initial, jac=jac, method="SLSQP", bounds=bounds, constraints=constraints, options=options)


def solve_diagonal_qp(
    h_diag: np.ndarray,
    z_nom: np.ndarray,
    a_ineq: np.ndarray,
    b_ineq: np.ndarray,
    z_lb: np.ndarray,
    z_ub: np.ndarray,
    *,
    max_iter: int = 250,
    tol: float = 1e-6,
    prefer_slsqp: bool = False,
) -> tuple[np.ndarray, str, bool]:
    """Solve strictly convex diagonal-H QP:

        min_z  0.5 * sum_i h_diag[i] * (z[i] - z_nom[i])^2
        s.t.   a_ineq @ z <= b_ineq
               z_lb <= z <= z_ub

    Transforms to standard least-distance dual QP and solves with FISTA (Nesterov
    accelerated projected gradient on lambda >= 0), with SLSQP fallback if residuals remain.
    """
    n = int(z_nom.shape[0])
    z0 = np.clip(z_nom, z_lb, z_ub)

    # Fast-path: check if box-clipped nominal command already satisfies all linear inequalities
    if a_ineq.shape[0] == 0 or bool(np.all(a_ineq @ z0 <= b_ineq + 1e-7)):
        return z0, "fast_path", True

    if prefer_slsqp:
        # Small primal system. Scale the slack variables to the same objective units as velocity.
        scale = 1.0 / np.sqrt(h_diag)
        initial = (z0 - z_nom) / scale
        a_scaled = a_ineq * scale
        b_scaled = b_ineq - a_ineq @ z_nom
        bounds = list(zip((z_lb - z_nom) / scale, (z_ub - z_nom) / scale))
        result = _minimize_slsqp(
            lambda y: 0.5 * float(y @ y), initial, jac=lambda y: y,
            bounds=bounds,
            constraints={"type": "ineq", "fun": lambda y: b_scaled - a_scaled @ y, "jac": lambda y: -a_scaled},
            options={"ftol": 1e-8, "maxiter": 40},
        )
        candidate = np.clip(z_nom + scale * result.x, z_lb, z_ub)
        if result.success and np.all(a_ineq @ candidate <= b_ineq + 1e-6):
            return candidate, "slsqp_scaled", True

    # Fold finite box constraints into unified A_all @ z <= b_all
    eye = np.eye(n, dtype=float)
    a_list = [a_ineq]
    b_list = [b_ineq]
    for i in range(n):
        if np.isfinite(z_ub[i]):
            a_list.append(eye[i : i + 1])
            b_list.append(np.array([z_ub[i]], dtype=float))
        if np.isfinite(z_lb[i]):
            a_list.append(-eye[i : i + 1])
            b_list.append(np.array([-z_lb[i]], dtype=float))
    a_all = np.vstack(a_list)
    b_all = np.concatenate(b_list)

    # Change of variable: y = H^{1/2} (z - z_nom)  =>  min 0.5 ||y||^2  s.t. At @ y <= bt
    inv_sqrt_h = 1.0 / np.sqrt(np.maximum(h_diag, 1e-9))
    at = a_all * inv_sqrt_h[None, :]
    bt = b_all - a_all @ z_nom

    # Dual: min_{lam >= 0} 0.5 * lam^T G lam + bt^T lam, where G = At @ At^T
    g_mat = at @ at.T
    m = g_mat.shape[0]
    # Exact largest eigenvalue of small symmetric PSD matrix G (m <= ~35) guarantees zero FISTA divergence
    eig_max = float(np.linalg.eigvalsh(g_mat)[-1]) if m > 0 else 0.0
    lip = max(eig_max * 1.05, 1e-9)
    step = 1.0 / lip

    lam = np.zeros(m, dtype=float)
    yk = np.zeros(m, dtype=float)
    tk = 1.0

    for _ in range(int(max_iter)):
        grad = g_mat @ yk + bt
        lam_next = np.maximum(0.0, yk - step * grad)
        if not np.all(np.isfinite(lam_next)):
            break
        # Adaptive restart when momentum opposes gradient
        if float(np.dot(yk - lam_next, lam_next - lam)) > 0.0:
            tk = 1.0
            yk = lam_next.copy()
        else:
            tk_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
            yk = lam_next + ((tk - 1.0) / tk_next) * (lam_next - lam)
            tk = tk_next
        diff = float(np.max(np.abs(lam_next - lam)))
        lam = lam_next
        if diff < tol * 0.1:
            z_cand = z_nom - (at.T @ lam) * inv_sqrt_h
            viol = float(np.max(a_all @ z_cand - b_all)) if m > 0 else 0.0
            if viol <= 1e-4:
                return np.clip(z_cand, z_lb, z_ub), "dual_fista", True

    z_fista = z_nom - (at.T @ lam) * inv_sqrt_h
    viol_fista = float(np.max(a_all @ z_fista - b_all)) if m > 0 else 0.0
    if viol_fista <= 1e-3:
        return np.clip(z_fista, z_lb, z_ub), "dual_fista", True

    # Fallback to SciPy SLSQP for ill-conditioned or tightly conflicting active sets
    def _obj(z: np.ndarray) -> float:
        d = z - z_nom
        return 0.5 * float(np.dot(h_diag, d * d))

    def _jac(z: np.ndarray) -> np.ndarray:
        return h_diag * (z - z_nom)

    bounds = [
        (None if not np.isfinite(z_lb[i]) else float(z_lb[i]), None if not np.isfinite(z_ub[i]) else float(z_ub[i]))
        for i in range(n)
    ]
    cons = [{"type": "ineq", "fun": lambda z, A=a_ineq, b=b_ineq: b - A @ z, "jac": lambda z, A=a_ineq: -A}]
    res = _minimize_slsqp(_obj, z0, jac=_jac, bounds=bounds, constraints=cons, options={"ftol": 1e-7, "maxiter": 80})
    if res.success and np.all(np.isfinite(res.x)):
        return np.clip(res.x, z_lb, z_ub), "slsqp_fallback", True

    # Final safe fallback: return best feasible clipped point
    return np.clip(z_fista, z_lb, z_ub), "dual_fista_relaxed", False


def _select_obstacles(normals: np.ndarray, limits: np.ndarray, capacity: int) -> list[int]:
    """Keep the tightest obstacle in each angular sector before filling remaining slots."""
    ranked = np.argsort(limits, kind="stable").tolist()
    if len(ranked) <= capacity:
        return list(range(len(ranked)))
    azimuth = np.floor((np.arctan2(normals[:, 1], normals[:, 0]) + math.pi) / (math.pi / 4.0))
    elevation = np.sign(normals[:, 2]) * (np.abs(normals[:, 2]) > 0.45)
    first = {}
    for i in ranked:
        first.setdefault((int(azimuth[i]) % 8, int(elevation[i])), i)
    selected = list(first.values())[:capacity]
    return (selected + [i for i in ranked if i not in selected])[:capacity]


class CBFQPVisualServoFilter:
    """Unified Visibility- & Safety-Aware CBF-QP filter for UAV visual servoing."""

    def __init__(self, config: CBFQPConfig | None = None) -> None:
        self.cfg = config or CBFQPConfig()
        self.memory = LocalObstacleMemory(ttl_s=6.0, voxel_size_m=0.35, max_keep_dist_m=14.0, max_points=24)
        self.dob = VelocityDisturbanceObserver(
            max_disturbance_mps=self.cfg.dob_max_disturbance_mps,
            warmup_steps=self.cfg.dob_warmup_steps,
            warmup_gain_beta=self.cfg.dob_warmup_gain_beta,
        )
        self._prev_yaw_rad: float = 0.0
        self._escape_side = 0
        self._prev_pos_ned: np.ndarray | None = None

    def reset(self) -> None:
        self.memory.clear()
        self.dob.reset()
        self._prev_yaw_rad = 0.0
        self._escape_side = 0
        self._prev_pos_ned = None

    def _escape_velocity(self, nominal: np.ndarray, normals: np.ndarray, gaps: np.ndarray) -> np.ndarray:
        speed = float(np.linalg.norm(nominal))
        if speed <= 0.2:
            return np.zeros(2)
        forward = normals[:, :2] @ (nominal / speed) > 0.55
        blocking = np.flatnonzero(forward & (gaps < 1.2))
        if not blocking.size:
            if not np.any(forward & (gaps <= 1.5)):
                self._escape_side = 0
            return np.zeros(2)
        nx, ny = normals[blocking[np.argmin(gaps[blocking])], :2]
        tangent = np.array([-ny, nx]) / math.hypot(nx, ny)
        alignment = normals[:, :2] @ tangent
        # A nearby obstacle in the proposed travel direction reduces available lateral room.
        room = np.maximum(gaps, 0.0)
        left = np.min(room[alignment < -0.35], initial=4.0)
        right = np.min(room[alignment > 0.35], initial=4.0)
        if abs(right - left) > (0.45 if self._escape_side else 0.2):
            self._escape_side = 1 if right > left else -1
        elif not self._escape_side:
            self._escape_side = 1
        return self.cfg.tangential_escape_gain * self._escape_side * tangent

    def filter_command(
        self,
        *,
        u_nom: tuple[float, float, float, float] | np.ndarray,
        prev_u: tuple[float, float, float, float] | np.ndarray | None = None,
        dt: float = 0.1,
        # FOV state (optional, for oblique target tracking)
        target_cx: float | None = None,
        target_cy: float | None = None,
        target_depth_m: float | None = None,
        target_kappa_xy: tuple[float, float] | None = None,
        target_vertical_weight: float | None = None,
        camera_pitch_deg: float = -30.0,
        # Obstacle points in body FRD (N, 3)
        obstacles_body: np.ndarray | None = None,
        # Optional drone pose for sliding-window obstacle memory
        drone_pos_ned: np.ndarray | None = None,
        drone_yaw_rad: float | None = None,
        now_s: float | None = None,
        # Altitude state
        alt_m: float | None = None,
        # Optional dynamic speed cap (e.g., close-range speed latch)
        speed_cap_mps: float | None = None,
        hold_forward: bool = False,
        approach_corridor: ApproachCorridor | None = None,
        neighbor_states: Sequence[NeighborState | dict[str, Any]] | None = None,
    ) -> CBFQPResult:
        """Filter nominal body velocity u_nom = [vf, vr, vd, yaw_rate] through the CBF-QP."""
        t_start = time.perf_counter()
        cfg = self.cfg
        u_nom_arr = np.asarray(u_nom, dtype=float).reshape(4)

        # Estimate unknown external velocity disturbance (body FRD) via DOB when pose is provided
        d_hat_body = np.zeros(3, dtype=float)
        if cfg.enable_dob and drone_pos_ned is not None and drone_yaw_rad is not None and prev_u is not None:
            d_hat_body = self.dob.update(
                drone_pos_ned=drone_pos_ned,
                prev_cmd_body=np.asarray(prev_u, dtype=float).reshape(4),
                prev_yaw_rad=self._prev_yaw_rad,
                dt=dt,
                cur_yaw_rad=float(drone_yaw_rad),
            )
            self._prev_yaw_rad = float(drone_yaw_rad)
        elif drone_yaw_rad is not None:
            self._prev_yaw_rad = float(drone_yaw_rad)

        # Feedforward disturbance rejection on nominal velocity
        u_nom_comp = u_nom_arr.copy()
        u_nom_comp[0:3] -= d_hat_body

        # Merge obstacle memory if enabled and pose is available
        obs_pts = np.zeros((0, 3), dtype=float)
        if cfg.enable_depth_cbf:
            if cfg.enable_obstacle_memory and drone_pos_ned is not None and drone_yaw_rad is not None:
                ts = time.monotonic() if now_s is None else float(now_s)
                obs_pts = self.memory.update_and_query_body(
                    obstacles_body if obstacles_body is not None else np.zeros((0, 3), dtype=float),
                    drone_pos_ned=drone_pos_ned,
                    drone_yaw_rad=drone_yaw_rad,
                    now_s=ts,
                )
            elif obstacles_body is not None and len(obstacles_body) > 0:
                obs_pts = np.asarray(obstacles_body, dtype=float).reshape(-1, 3)

        if cfg.cylindrical_obs:
            obs_pts = obs_pts[np.abs(obs_pts[:, 2]) <= cfg.cylindrical_z_band_m].copy()
            obs_pts[:, 2] = 0.0
            obs_distances = np.array([math.hypot(float(p[0]), float(p[1])) for p in obs_pts])
        else:
            obs_distances = np.array([float(np.linalg.norm(p)) for p in obs_pts])
        usable = np.isfinite(obs_distances) & (obs_distances >= 1e-4)
        obs_distances = obs_distances[usable]
        obs_normals = obs_pts[usable] / obs_distances[:, None]
        obs_gaps = obs_distances - cfg.obs_safe_radius_m
        escape_active = False
        if cfg.enable_tangential_escape:
            escape = self._escape_velocity(u_nom_arr[:2], obs_normals, obs_gaps)
            escape_active = bool(np.any(escape))
            u_nom_comp[:2] += escape

        a_rows: list[np.ndarray] = []
        b_vals: list[float] = []
        corridor_offset = None
        no_cross_h = None
        min_neighbor_dist = None
        n_neighbors = 0
        measured_ground_ned = None
        if drone_pos_ned is not None:
            pos = np.asarray(drone_pos_ned, dtype=float)
            to_body = yaw_rotation_z(float(drone_yaw_rad or 0.0)).T
            if self._prev_pos_ned is not None and dt > 0.0:
                measured_ground_ned = (pos - self._prev_pos_ned) / dt
            if cfg.enable_corridor_cbf and approach_corridor is not None:
                corridor = approach_corridor
                axis = np.asarray(corridor.axis_ned, dtype=float)
                axis_norm = float(np.linalg.norm(axis))
                if axis_norm <= 0.0:
                    raise ValueError("Approach corridor axis must be nonzero")
                offset = pos[:2] - corridor.origin_ned[:2]
                lateral_ned = np.array([-axis[1], axis[0]]) / axis_norm
                lateral_body = to_body[:2, :2] @ lateral_ned
                corridor_offset = float(offset @ lateral_ned)
                width = corridor.half_width_m
                if corridor.min_half_width_m is not None:
                    width = float(np.clip(abs(offset @ axis) / axis_norm, corridor.min_half_width_m, width))
                drift = float(lateral_body @ d_hat_body[:2])
                for sign in (1, -1):
                    a_rows.append(np.array([*(sign * lateral_body), 0.0, 0.0, -1.0, 0.0]))
                    b_vals.append(cfg.alpha_corridor * (width - sign * corridor_offset) - sign * drift)
                if abs(corridor_offset) > 0.25 * width:
                    u_nom_comp[:2] -= corridor.lateral_damping_gain * corridor_offset * lateral_body
                if corridor.no_cross_normal_ned is not None:
                    normal = np.asarray(corridor.no_cross_normal_ned, dtype=float)
                    normal_norm = float(np.linalg.norm(normal))
                    if normal_norm <= 0.0:
                        raise ValueError("No-cross normal must be nonzero")
                    normal = normal / normal_norm
                    normal_body = to_body[:2, :2] @ normal
                    no_cross_h = float(offset @ normal) - corridor.no_cross_margin_m
                    buffered_h = no_cross_h
                    if measured_ground_ned is not None:
                        toward_line = max(0.0, -float(normal @ measured_ground_ned[:2]))
                        buffered_h -= self.dob.tau_plant_s * toward_line
                    a_rows.append(np.array([*-normal_body, 0.0, 0.0, 0.0, -1.0]))
                    b_vals.append(cfg.alpha_no_cross * buffered_h + float(normal_body @ d_hat_body[:2]))

            if cfg.enable_inter_agent_cbf and neighbor_states is not None:
                own_nom = to_body.T @ u_nom_arr[:3]
                own_ref = own_nom if measured_ground_ned is None else measured_ground_ned
                rho = float(np.clip(cfg.inter_agent_reciprocity, 0.0, 1.0))
                for state in neighbor_states:
                    neighbor = NeighborState(**state) if isinstance(state, dict) else state
                    delta = pos - neighbor.pos_ned
                    distance = float(np.linalg.norm(delta))
                    min_neighbor_dist = distance if min_neighbor_dist is None else min(min_neighbor_dist, distance)
                    radius = max(cfg.inter_agent_safe_radius_m, neighbor.safe_radius_m or 0.0)
                    if distance >= max(4.0 * radius, 18.0):
                        continue
                    other = np.asarray(neighbor.vel_ned, dtype=float)
                    delta_v = own_ref - other
                    if distance > 1e-6:
                        normal = delta / distance
                    else:
                        relative_speed = float(np.linalg.norm(delta_v))
                        normal = delta_v / relative_speed if relative_speed > 1e-6 else np.array([1.0, 0.0, 0.0])
                    n_body = to_body @ normal
                    gap = distance - radius
                    closing = max(0.0, -float(normal @ delta_v))
                    buffered_gap = gap - max(0.0, dt) * closing
                    reciprocal = rho * cfg.alpha_inter_agent * buffered_gap - float(normal @ (rho * other + (1.0 - rho) * own_ref))
                    unilateral = cfg.alpha_inter_agent * buffered_gap - float(normal @ other)
                    a_rows.append(np.array([*-n_body, 0.0, 0.0, -1.0]))
                    b_vals.append(min(reciprocal, unilateral) + float(n_body @ d_hat_body))
                    n_neighbors += 1

                    closing_nom = -float(normal @ (own_nom - other))
                    right = np.array([-normal[1], normal[0], 0.0])
                    if float(normal @ own_nom) < -0.1 and closing_nom > 0.2:
                        relative = own_nom - other
                        lateral_ratio = abs(float(right @ relative)) / max(float(np.linalg.norm(relative)), 1e-6)
                        proximity = float(np.clip(1.0 - gap / (2.0 * radius), 0.0, 1.0))
                        bias = proximity * max(0.0, 1.0 - lateral_ratio / 0.55)
                        u_nom_comp[:3] += (cfg.inter_agent_symmetry_break_mps * bias) * (to_body @ right)
            self._prev_pos_ned = pos.copy()

        # Optimization vector z = [vf, vr, vd, yaw_rate, slack_fov, slack_obs]
        z_nom = np.array([u_nom_comp[0], u_nom_comp[1], u_nom_comp[2], u_nom_comp[3], 0.0, 0.0], dtype=float)
        h_diag = np.array(
            [
                cfg.weights_u[0],
                cfg.weights_u[1],
                cfg.weights_u[2],
                cfg.weights_u[3],
                cfg.slack_penalty_fov,
                cfg.slack_penalty_obs,
            ],
            dtype=float,
        )

        # Velocity box + slew-rate (acceleration) bounds (expand horizontal margin slightly for wind counter-thrust)
        u_lb = np.asarray(cfg.v_min, dtype=float).copy()
        u_ub = np.asarray(cfg.v_max, dtype=float).copy()
        if cfg.enable_dob and float(np.linalg.norm(d_hat_body[0:2])) > 0.05:
            pad_limit = cfg.dob_max_disturbance_mps if cfg.dob_max_disturbance_mps > 1.25 else 1.0
            wind_pad = min(float(np.linalg.norm(d_hat_body[0:2])), pad_limit)
            u_lb[0:2] -= wind_pad
            u_ub[0:2] += wind_pad
        if speed_cap_mps is not None and speed_cap_mps > 0.0:
            pad_limit = cfg.dob_max_disturbance_mps if cfg.dob_max_disturbance_mps > 1.25 else 0.8
            cap = float(speed_cap_mps) + (min(float(np.linalg.norm(d_hat_body[0:2])), pad_limit) if cfg.enable_dob else 0.0)
            u_lb[0:3] = np.maximum(u_lb[0:3], -cap)
            u_ub[0:3] = np.minimum(u_ub[0:3], cap)
        if prev_u is not None and dt > 0.0:
            pu = np.asarray(prev_u, dtype=float).reshape(4)
            dt_clamped = max(0.03, min(float(dt), 0.5))
            dv = cfg.max_accel_mps2 * dt_clamped
            dw = cfg.max_yaw_accel_rps2 * dt_clamped
            u_lb = np.maximum(u_lb, np.array([pu[0] - dv, pu[1] - dv, pu[2] - dv, pu[3] - dw]))
            u_ub = np.minimum(u_ub, np.array([pu[0] + dv, pu[1] + dv, pu[2] + dv, pu[3] + dw]))
            # Guarantee non-empty box if limits crossed due to sudden cap change
            mid = 0.5 * (u_lb + u_ub)
            crossed = u_lb > u_ub
            u_lb[crossed] = mid[crossed]
            u_ub[crossed] = mid[crossed]
        if hold_forward:
            # Brake into standoff even if the previous command's slew window was positive.
            u_ub[0] = min(u_ub[0], -d_hat_body[0])
            u_lb[0] = min(u_lb[0], u_ub[0])

        z_lb = np.array([u_lb[0], u_lb[1], u_lb[2], u_lb[3], 0.0, 0.0], dtype=float)
        z_ub = np.array([u_ub[0], u_ub[1], u_ub[2], u_ub[3], 10.0, 10.0], dtype=float)

        # 1. FOV-CBF constraints via exact camera interaction matrix (point or region-aware)
        min_h_fov: float | None = None
        min_h_region_fov: float | None = None
        region_fov_active = False
        if cfg.enable_fov_cbf and target_cx is not None and target_cy is not None and target_depth_m is not None:
            cx_val = float(target_cx)
            cy_val = float(target_cy)
            depth_val = float(target_depth_m)
            j_fov = normalized_fov_jacobian(
                cx_val,
                cy_val,
                depth_val,
                pitch_deg=camera_pitch_deg,
                fov_x_deg=cfg.fov_x_deg,
                aspect_ratio=cfg.aspect_ratio,
            )
            d4 = np.array([d_hat_body[0], d_hat_body[1], d_hat_body[2], 0.0], dtype=float)

            kx = ky = 0.0
            dz_y = 0.0
            if target_kappa_xy is not None:
                kx = max(0.0, float(target_kappa_xy[0]))
                ky = max(0.0, float(target_kappa_xy[1]))
                if cfg.enable_oblique_foreshortening:
                    dz_y = oblique_foreshortening_offset_m(
                        ky, kappa_x=kx, pitch_deg=camera_pitch_deg,
                        fov_x_deg=cfg.fov_x_deg, aspect_ratio=cfg.aspect_ratio,
                        vertical_weight=target_vertical_weight,
                    )
                z_reg = max(depth_val, 0.8)
                z_reg_y = max(z_reg - dz_y, 0.35 * z_reg, 0.8)
                eta = max(0.0, float(cfg.region_fov_eta))
                min_h_region_fov = float(min(
                    cfg.fov_max_x - cx_val - eta * kx / z_reg,
                    cfg.fov_max_x + cx_val - eta * kx / z_reg,
                    cfg.fov_max_y - cy_val - eta * ky / z_reg_y,
                    cfg.fov_max_y + cy_val - eta * ky / z_reg_y,
                ))

            if cfg.enable_region_fov_cbf and target_kappa_xy is not None and (kx > 0.0 or ky > 0.0):
                region_fov_active = True
                z_reg = max(depth_val, 0.8)
                z_reg_y = max(z_reg - dz_y, 0.35 * z_reg, 0.8)
                eta = max(0.0, float(cfg.region_fov_eta))
                rx = eta * kx / z_reg
                ry = eta * ky / z_reg_y
                h_xp = cfg.fov_max_x - cx_val - rx
                h_xm = cfg.fov_max_x + cx_val - rx
                h_yp = cfg.fov_max_y - cy_val - ry
                h_ym = cfg.fov_max_y + cy_val - ry
                min_h_fov = float(min(h_xp, h_xm, h_yp, h_ym))

                # Depth-coupled region boundary gradient:
                # d(-eta*kappa_y / (Z - ΔZ_y))/dt = -(eta*kappa_y / (Z - ΔZ_y)^2) * n_opt^T (v_b + d_b)
                n_opt4 = np.array([*optical_axis_body(camera_pitch_deg), 0.0], dtype=float)
                g_dx = (eta * kx / (z_reg * z_reg)) * n_opt4
                g_dy = (eta * ky / (z_reg_y * z_reg_y)) * n_opt4
                # Decouple yaw rate from vertical region barriers: under oblique pitch,
                # ∂cy/∂ωz = O(cx * sin|θ|) vanishes and changes sign across cx = 0, so letting
                # a tightened vertical barrier drive ωz induces parasitic yaw limit-cycle chatter.
                j_y_trans = np.array([j_fov[1, 0], j_fov[1, 1], j_fov[1, 2], 0.0], dtype=float)

                for row_u, h_val in (
                    (j_fov[0] + g_dx, h_xp),
                    (-j_fov[0] + g_dx, h_xm),
                    (j_y_trans + g_dy, h_yp),
                    (-j_y_trans + g_dy, h_ym),
                ):
                    a_rows.append(np.array([row_u[0], row_u[1], row_u[2], row_u[3], -1.0, 0.0], dtype=float))
                    b_vals.append(cfg.alpha_fov * h_val - float(row_u @ d4))
            else:
                h_xp = cfg.fov_max_x - cx_val
                h_xm = cfg.fov_max_x + cx_val
                h_yp = cfg.fov_max_y - cy_val
                h_ym = cfg.fov_max_y + cy_val
                min_h_fov = float(min(h_xp, h_xm, h_yp, h_ym))

                # Robust point FOV-CBF accounting for estimated velocity disturbance d_hat_body
                fov_drift = j_fov @ d4

                # +j_x @ u - slack_fov <= alpha_fov * h_xp - fov_drift[0]
                a_rows.append(np.array([j_fov[0, 0], j_fov[0, 1], j_fov[0, 2], j_fov[0, 3], -1.0, 0.0], dtype=float))
                b_vals.append(cfg.alpha_fov * h_xp - float(fov_drift[0]))
                # -j_x @ u - slack_fov <= alpha_fov * h_xm + fov_drift[0]
                a_rows.append(np.array([-j_fov[0, 0], -j_fov[0, 1], -j_fov[0, 2], -j_fov[0, 3], -1.0, 0.0], dtype=float))
                b_vals.append(cfg.alpha_fov * h_xm + float(fov_drift[0]))
                # +j_y @ u - slack_fov <= alpha_fov * h_yp - fov_drift[1]
                a_rows.append(np.array([j_fov[1, 0], j_fov[1, 1], j_fov[1, 2], j_fov[1, 3], -1.0, 0.0], dtype=float))
                b_vals.append(cfg.alpha_fov * h_yp - float(fov_drift[1]))
                # -j_y @ u - slack_fov <= alpha_fov * h_ym + fov_drift[1]
                a_rows.append(np.array([-j_fov[1, 0], -j_fov[1, 1], -j_fov[1, 2], -j_fov[1, 3], -1.0, 0.0], dtype=float))
                b_vals.append(cfg.alpha_fov * h_ym + float(fov_drift[1]))

        # 2. RGB-D Obstacle CBF constraints: n_i^T (v_b + d_hat_b) - slack_obs <= alpha_obs * (d_i - r_safe)
        upgraded = (
            cfg.enable_tangential_escape or corridor_offset is not None or n_neighbors > 0
            or cfg.dob_max_disturbance_mps != 1.25 or cfg.dob_warmup_steps > 0
            or cfg.max_qp_obs_constraints != 12
        )
        min_h_obs: float | None = None
        min_obs_dist: float | None = None
        n_obs_cons = 0
        if obs_distances.size:
            min_obs_dist = float(obs_distances.min())
            min_h_obs = min_obs_dist - cfg.obs_safe_radius_m
            effective_gaps = obs_gaps
            if cfg.enable_tangential_escape and measured_ground_ned is not None:
                approaching = np.maximum(0.0, obs_normals @ (to_body @ measured_ground_ned))
                effective_gaps = obs_gaps - min(dt, 0.2) * approaching
            limits = [cfg.alpha_obs * gap - float(np.dot(normal, d_hat_body))
                      for gap, normal in zip(effective_gaps, obs_normals)]
            chosen = list(range(len(limits)))
            if upgraded:
                risk = limits - obs_normals @ u_nom_comp[:3]
                chosen = _select_obstacles(obs_normals, risk, max(0, cfg.max_qp_obs_constraints))
            for i in chosen:
                a_rows.append(np.array([*obs_normals[i], 0.0, 0.0, -1.0]))
                b_vals.append(float(limits[i]))
                n_obs_cons += 1

        # 3. Altitude safety envelope CBF: (vd + d_hat_z) <= alpha_alt * (alt - min_alt)
        if cfg.enable_altitude_cbf and alt_m is not None:
            alt = float(alt_m)
            a_rows.append(np.array([0.0, 0.0, 1.0, 0.0, 0.0, -1.0], dtype=float))
            b_vals.append(cfg.alpha_alt * (alt - cfg.min_alt_m) - float(d_hat_body[2]))
            a_rows.append(np.array([0.0, 0.0, -1.0, 0.0, 0.0, -1.0], dtype=float))
            b_vals.append(cfg.alpha_alt * (cfg.max_alt_m - alt) + float(d_hat_body[2]))

        if a_rows:
            a_ineq = np.vstack(a_rows)
            b_ineq = np.asarray(b_vals, dtype=float)
        else:
            a_ineq = np.zeros((0, 6), dtype=float)
            b_ineq = np.zeros((0,), dtype=float)

        if upgraded:
            z_ub[4:] = np.inf
        z_star, method, feasible = solve_diagonal_qp(
            h_diag, z_nom, a_ineq, b_ineq, z_lb, z_ub, prefer_slsqp=upgraded,
        )
        u_safe = z_star[0:4].copy()

        # Respect spherical close-range speed cap on *ground velocity* (u_safe + d_hat_body)
        # so wind counter-thrust is preserved while actual ground speed stays <= speed_cap_mps.
        z_eval = z_star.copy()
        in_red_zone = any(gap is not None and gap < 0.0 for gap in (min_h_obs, min_h_fov, no_cross_h))
        if speed_cap_mps is not None and speed_cap_mps > 0.0 and not in_red_zone:
            v_ground = u_safe[0:3] + d_hat_body
            spd = float(np.linalg.norm(v_ground))
            if spd > float(speed_cap_mps) and spd > 1e-6:
                v_ground *= float(speed_cap_mps) / spd
                limited = np.clip(v_ground - d_hat_body, u_lb[0:3], u_ub[0:3])
                candidate = z_eval.copy()
                candidate[:3] = limited
                if a_ineq.shape[0] == 0 or np.all(a_ineq @ candidate <= b_ineq + 1e-6):
                    u_safe[:3] = limited
                    z_eval[:3] = limited

        n_active = 0
        if a_ineq.shape[0] > 0:
            margins = b_ineq - a_ineq @ z_eval
            n_active = int(np.sum(margins <= 1e-3))
            feasible = bool(feasible and np.all(margins >= -1e-4))

        solve_ms = (time.perf_counter() - t_start) * 1000.0
        return CBFQPResult(
            u_safe=u_safe,
            u_nom=u_nom_arr,
            slack_fov=float(z_star[4]),
            slack_obs=float(z_star[5]),
            min_h_fov=round(min_h_fov, 4) if min_h_fov is not None else None,
            min_h_obs=round(min_h_obs, 4) if min_h_obs is not None else None,
            min_obs_dist_m=round(min_obs_dist, 3) if min_obs_dist is not None else None,
            n_obs_constraints=n_obs_cons,
            n_active_constraints=n_active,
            filter_intervention_norm=round(float(np.linalg.norm(u_safe - u_nom_arr)), 4),
            solve_time_ms=round(solve_ms, 3),
            solver_method=method,
            feasible=feasible,
            min_inter_agent_dist_m=min_neighbor_dist,
            n_inter_agent_constraints=n_neighbors,
            tangential_escape_active=escape_active,
            corridor_offset_m=corridor_offset,
            min_h_region_fov=round(min_h_region_fov, 4) if min_h_region_fov is not None else None,
            region_fov_active=region_fov_active,
        )
