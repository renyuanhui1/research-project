#!/usr/bin/env python3
"""Deterministic 3D pinhole closed-loop ablation benchmark for Pillar 1 & Pillar 2.

Evaluates:
1. Pillar 1 (Effective Observation Domain D_obs + Region-Aware FOV-CBF):
   Compares Point FOV-CBF vs Point + external B3 stop adjustment vs Unified Region-Aware FOV-CBF
   across 4 representative target geometries (tall vertical, wide horizontal, eccentric medium,
   and compact local damage) using exact 3D corner projection ground truth.
2. Pillar 2 (J_fov Visual Delay Compensator + Innovation Gate):
   Compares pure EMA vs J_fov delay compensation vs J_fov delay compensation + innovation gating
   under crosswind gusts, injected visual matching outliers, brief dropouts, and 4 latency tiers
   (0.10 s, 0.20 s, 0.35 s, 0.50 s).
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from control.cbf_qp_servo import (
    CBFQPConfig,
    CBFQPVisualServoFilter,
    EffectiveObservationDomain,
    body_from_cv_rotation,
    yaw_rotation_z,
)
from control.visual_delay_estimator import VisualDelayCompensator, VisualDelayConfig
from coordination.visual_servo import compute_span_aware_stop_dist


DEFAULT_OUT = ROOT / "runs/offline/20261214-effective-obs-delay-ablation/summary.json"
PITCH_DEG = -45.0
FOV_X_DEG = 90.0
ASPECT = 16.0 / 9.0
PLANT_TAU_S = 0.22


def _project_points_body(
    pts_body: np.ndarray,
    *,
    pitch_deg: float = PITCH_DEG,
    fov_x_deg: float = FOV_X_DEG,
    aspect: float = ASPECT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (N, 3) body-FRD points into normalized [-1, 1] image coords (cx, cy) and depth Z."""
    r_c_from_b = body_from_cv_rotation(pitch_deg).T
    pts_cv = (r_c_from_b @ pts_body.T).T
    z = pts_cv[:, 2]
    tan_x = math.tan(math.radians(fov_x_deg) * 0.5)
    tan_y = tan_x / aspect
    cx = (pts_cv[:, 0] / np.maximum(z, 0.05)) / tan_x
    cy = (pts_cv[:, 1] / np.maximum(z, 0.05)) / tan_y
    return cx, cy, z


def _world_to_body(pts_world: np.ndarray, drone_pos: np.ndarray, yaw_rad: float) -> np.ndarray:
    r_b_from_w = yaw_rotation_z(yaw_rad).T
    return (r_b_from_w @ (pts_world - drone_pos).T).T


def _nominal_ibvs(cx: float, cy: float, depth_m: float, stop_dist: float, *, v_fwd: float = 2.4) -> np.ndarray:
    """Smooth oblique IBVS nominal velocity command [vf, vr, vd, yaw_rate] in body FRD."""
    slow_dist = max(stop_dist + 10.0, 18.0)
    scale = float(np.clip((depth_m - stop_dist) / max(slow_dist - stop_dist, 1e-3), 0.0, 1.0))
    if depth_m <= stop_dist:
        vf = 0.0
    else:
        vf = v_fwd * max(0.18, scale) * max(0.0, 1.0 - abs(cx) / 0.65)
    vr = 0.0
    slope = math.tan(math.radians(-PITCH_DEG))
    vd = float(np.clip(vf * slope + 1.35 * cy, -1.0, 1.8))
    yaw_rate = float(np.clip(1.05 * cx, -0.55, 0.55))
    return np.array([vf, vr, vd, yaw_rate], dtype=float)


@dataclass(frozen=True)
class RegionCase:
    name: str
    width_m: float
    height_m: float
    init_drone_ned: tuple[float, float, float]
    init_yaw_deg: float
    wind_ned: tuple[float, float, float]
    nominal_stop_m: float = 4.5


REGION_CASES = (
    RegionCase("tall_vertical_facade", 3.2, 8.6, (-20.0, -3.5, -20.5), 14.0, (0.0, 0.45, 0.0)),
    RegionCase("wide_horizontal_span", 9.6, 2.8, (-20.0, 4.0, -20.0), -15.0, (0.0, -0.50, 0.0)),
    RegionCase("eccentric_medium_part", 5.8, 4.6, (-18.0, -6.5, -18.5), 24.0, (0.0, 0.65, 0.0)),
    RegionCase("compact_local_damage", 1.6, 1.4, (-18.0, 2.5, -18.0), -8.0, (0.0, 0.35, 0.0)),
)


def _target_surface_points(width_m: float, height_m: float) -> np.ndarray:
    """5 points (center + 4 corners) of a vertical damaged facade patch facing -North at x=0."""
    hw = 0.5 * width_m
    hh = 0.5 * height_m
    zc = -max(3.5, hh + 1.0)
    return np.array(
        [
            [0.0, 0.0, zc],
            [0.0, -hw, zc - hh],
            [0.0, hw, zc - hh],
            [0.0, -hw, zc + hh],
            [0.0, hw, zc + hh],
        ],
        dtype=float,
    )


def run_pillar1_case(case: RegionCase, mode: str) -> dict[str, Any]:
    """Simulate closed-loop approach under Point FOV-CBF, Point+B3, or Region-Aware FOV-CBF."""
    dt = 0.08
    pts_w = _target_surface_points(case.width_m, case.height_m)
    pos = np.array(case.init_drone_ned, dtype=float)
    yaw = math.radians(case.init_yaw_deg)
    vel_w = np.zeros(3, dtype=float)
    prev_u = np.zeros(4, dtype=float)

    # Measure initial ROI at start (zero ground-truth leak: only projected 2D box & initial depth)
    init_b = _world_to_body(pts_w, pos, yaw)
    icx, icy, iz = _project_points_body(init_b)
    z0 = float(iz[0])
    # Convert [-1, 1] corner bounds into [0, 1] normalized ROI
    u01 = np.clip((icx[1:] + 1.0) * 0.5, 0.0, 1.0)
    v01 = np.clip((icy[1:] + 1.0) * 0.5, 0.0, 1.0)
    init_roi = [float(u01.min()), float(v01.min()), float(u01.max()), float(v01.max())]

    domain = EffectiveObservationDomain.from_part_roi(
        init_roi, z0, fov_max_x=0.78, fov_max_y=0.78, region_eta=1.0,
        min_safe_depth_m=case.nominal_stop_m, max_stop_dist_m=13.5,
        camera_pitch_deg=PITCH_DEG, fov_x_deg=FOV_X_DEG, aspect_ratio=ASPECT,
    )

    if mode == "A0_point_fov_cbf":
        stop_dist = case.nominal_stop_m
        enable_region_cbf = False
    elif mode == "A1_point_plus_b3":
        stop_dist, _ = compute_span_aware_stop_dist(case.nominal_stop_m, init_roi, z0, max_stop_dist_m=13.5)
        enable_region_cbf = False
    elif mode == "A2_region_aware_fov_cbf":
        stop_dist = domain.recommended_stop_dist_m(case.nominal_stop_m)
        enable_region_cbf = True
    else:
        raise ValueError(mode)

    cfg = CBFQPConfig(
        enable_fov_cbf=True,
        enable_region_fov_cbf=enable_region_cbf,
        region_fov_eta=1.0,
        enable_oblique_foreshortening=True,
        enable_depth_cbf=False,
        enable_altitude_cbf=True,
        enable_dob=True,
        dob_max_disturbance_mps=2.5,
        dob_warmup_steps=5,
        min_alt_m=2.0,
        max_alt_m=60.0,
        fov_max_x=0.78,
        fov_max_y=0.78,
        alpha_fov=1.6,
        v_min=(-1.5, -1.5, -1.2, -0.55),
        v_max=(2.4, 1.5, 1.8, 0.55),
    )
    filt = CBFQPVisualServoFilter(cfg)

    solve_ms: list[float] = []
    min_true_corner_margin = float("inf")
    min_corner_in_frame = 1.0
    clipped_steps = 0
    wind_base = np.array(case.wind_ned, dtype=float)
    settle_steps = 0

    for step in range(260):
        t = step * dt
        pts_b = _world_to_body(pts_w, pos, yaw)
        cx_all, cy_all, z_all = _project_points_body(pts_b)
        cx_c, cy_c, z_c = float(cx_all[0]), float(cy_all[0]), float(z_all[0])

        # Exact 3D ground-truth corner framing check (in [-1, 1] image frame)
        corner_cx = cx_all[1:]
        corner_cy = cy_all[1:]
        corner_z = z_all[1:]
        in_mask = (corner_z > 0.2) & (np.abs(corner_cx) <= 1.0) & (np.abs(corner_cy) <= 1.0)
        frac_in = float(np.mean(in_mask))
        min_corner_in_frame = min(min_corner_in_frame, frac_in)
        if frac_in < 1.0:
            clipped_steps += 1
        true_margin = float(min(np.min(1.0 - np.abs(corner_cx)), np.min(1.0 - np.abs(corner_cy))))
        min_true_corner_margin = min(min_true_corner_margin, true_margin)

        u_nom = _nominal_ibvs(cx_c, cy_c, z_c, stop_dist)
        res = filt.filter_command(
            u_nom=u_nom,
            prev_u=prev_u,
            dt=dt,
            target_cx=cx_c,
            target_cy=cy_c,
            target_depth_m=z_c,
            target_kappa_xy=(domain.kappa_x, domain.kappa_y),
            camera_pitch_deg=PITCH_DEG,
            drone_pos_ned=pos,
            drone_yaw_rad=yaw,
            now_s=t,
            alt_m=-float(pos[2]),
            hold_forward=(z_c <= stop_dist),
        )
        solve_ms.append(res.solve_time_ms)
        prev_u = res.u_safe.copy()

        # Plant dynamics with first-order lag + gusty crosswind
        wind_now = wind_base * (1.0 + 0.35 * math.sin(0.9 * t))
        v_cmd_w = yaw_rotation_z(yaw) @ prev_u[:3]
        a_p = dt / (PLANT_TAU_S + dt)
        vel_w = (1.0 - a_p) * vel_w + a_p * v_cmd_w
        pos = pos + (vel_w + wind_now) * dt
        yaw += float(prev_u[3]) * dt

        if z_c <= stop_dist + 0.45 and max(abs(cx_c), abs(cy_c)) <= 0.12:
            settle_steps += 1
            if settle_steps >= 8:
                break
        else:
            settle_steps = 0

    pts_b = _world_to_body(pts_w, pos, yaw)
    cx_all, cy_all, z_all = _project_points_body(pts_b)
    cx_f, cy_f, z_f = float(cx_all[0]), float(cy_all[0]), float(z_all[0])
    corner_in_final = (z_all[1:] > 0.2) & (np.abs(cx_all[1:]) <= 1.0) & (np.abs(cy_all[1:]) <= 1.0)
    final_corner_margin = float(min(np.min(1.0 - np.abs(cx_all[1:])), np.min(1.0 - np.abs(cy_all[1:]))))
    dom_eval = domain.evaluate_state(cx_f, cy_f, z_f)

    return {
        "case": case.name,
        "mode": mode,
        "effective_stop_dist_m": round(stop_dist, 2),
        "final_depth_m": round(z_f, 2),
        "final_center_err_norm": round(math.hypot(cx_f, cy_f), 4),
        "final_all_4_corners_in_frame": bool(np.all(corner_in_final)),
        "final_corner_in_frac": round(float(np.mean(corner_in_final)), 3),
        "final_true_corner_margin": round(final_corner_margin, 4),
        "min_process_true_corner_margin": round(min_true_corner_margin, 4),
        "min_process_corner_in_frac": round(min_corner_in_frame, 3),
        "clipped_steps": clipped_steps,
        "final_in_effective_domain": dom_eval["in_domain"],
        "final_domain_margin": dom_eval["min_region_margin"],
        "steps": step + 1,
        "qp_solve_ms_median": round(float(np.median(solve_ms)), 3),
    }


def run_pillar2_trial(delay_s: float, mode: str, *, seed: int = 42) -> dict[str, Any]:
    """Closed-loop delayed visual servoing under crosswind gusts + outliers + brief dropouts."""
    rng = np.random.default_rng(seed)
    dt = 0.05  # 20 Hz control loop; delay buffer injects exact visual latency `delay_s`
    delay_steps = max(0, int(round(delay_s / dt)))

    p_target_w = np.array([0.0, 0.0, -4.0], dtype=float)
    pos = np.array([-22.0, -5.5, -24.0], dtype=float)
    yaw = math.radians(16.0)
    vel_w = np.zeros(3, dtype=float)
    prev_u = np.zeros(4, dtype=float)
    stop_dist = 5.0

    cfg = CBFQPConfig(
        enable_fov_cbf=True,
        enable_depth_cbf=False,
        enable_altitude_cbf=True,
        enable_dob=True,
        dob_max_disturbance_mps=2.5,
        dob_warmup_steps=6,
        min_alt_m=2.0,
        max_alt_m=60.0,
        fov_max_x=0.78,
        fov_max_y=0.78,
        alpha_fov=1.6,
        v_min=(-1.5, -1.5, -1.2, -0.60),
        v_max=(2.5, 1.5, 1.8, 0.60),
    )
    filt = CBFQPVisualServoFilter(cfg)

    if mode == "B0_ema_only":
        comp = None
    elif mode == "B1_delay_comp_only":
        comp = VisualDelayCompensator(VisualDelayConfig(
            ema_alpha_xy=0.55, ema_alpha_depth=0.50, tau_plant_s=PLANT_TAU_S,
            innovation_gate_xy=9.9, innovation_hard_reject_xy=9.9, max_predict_hold_steps=0,
        ))
    elif mode == "B2_delay_comp_plus_gate":
        comp = VisualDelayCompensator(VisualDelayConfig(
            ema_alpha_xy=0.55, ema_alpha_depth=0.50, tau_plant_s=PLANT_TAU_S,
            innovation_gate_xy=0.28, innovation_hard_reject_xy=0.48,
            high_conf_peak_override=0.72, max_consecutive_rejects=2, max_predict_hold_steps=4,
        ))
    else:
        raise ValueError(mode)

    # Pre-schedule deterministic outlier spikes & brief dropouts so all modes face identical hazards
    outlier_steps = {45: (0.72, -0.35), 95: (-0.68, 0.30), 150: (0.65, 0.42)}
    dropout_steps = {70, 71, 125, 126}

    obs_queue: deque[tuple[float, float, float, float]] = deque()
    xf: float | None = None
    yf: float | None = None
    df: float | None = None
    prev_d_hat_b = np.zeros(3, dtype=float)

    true_cx_errs: list[float] = []
    true_xy_errs: list[float] = []
    yaw_cmds: list[float] = []
    yaw_spikes_on_outliers: list[float] = []
    fov_violations = 0
    settle_steps = 0
    arrival_t = None

    for step in range(360):
        t = step * dt
        p_rel_b = _world_to_body(p_target_w[None, :], pos, yaw)[0]
        cx_true, cy_true, z_true = _project_points_body(p_rel_b[None, :])
        cx_t, cy_t, z_t = float(cx_true[0]), float(cy_true[0]), float(z_true[0])

        # Record true noisy visual observation at capture time t
        noisy_cx = cx_t + float(rng.normal(0.0, 0.012))
        noisy_cy = cy_t + float(rng.normal(0.0, 0.012))
        noisy_z = max(0.5, z_t + float(rng.normal(0.0, 0.08)))
        obs_queue.append((t, noisy_cx, noisy_cy, noisy_z))

        if len(obs_queue) > delay_steps:
            cap_t, m_cx, m_cy, m_z = obs_queue.popleft()
        else:
            cap_t, m_cx, m_cy, m_z = obs_queue[0]
        age_s = max(0.0, t - cap_t)

        locked = step not in dropout_steps
        peak = 0.78
        if step in outlier_steps:
            dx_o, dy_o = outlier_steps[step]
            m_cx = float(np.clip(m_cx + dx_o, -0.98, 0.98))
            m_cy = float(np.clip(m_cy + dy_o, -0.98, 0.98))
            peak = 0.36

        if comp is not None:
            if step > 0:
                comp.record_motion(
                    t_start=t - dt, t_end=t, u_cmd_body=prev_u, d_hat_body=prev_d_hat_b,
                )
            est = comp.update(
                now_s=t,
                meas_cx=m_cx if locked else None,
                meas_cy=m_cy if locked else None,
                meas_depth_m=m_z if locked else None,
                locked=locked,
                peak=peak,
                frame_age_s=age_s,
                pitch_deg=PITCH_DEG,
            )
            eff_locked = locked or est.predicted_hold
            if est.has_state:
                cx_use, cy_use, z_use = est.cx, est.cy, est.depth_m
            else:
                cx_use, cy_use, z_use = 0.0, 0.0, None
        else:
            eff_locked = locked
            if locked:
                xf = m_cx if xf is None else 0.45 * xf + 0.55 * m_cx
                yf = m_cy if yf is None else 0.45 * yf + 0.55 * m_cy
                df = m_z if df is None else 0.50 * df + 0.50 * m_z
            cx_use = 0.0 if xf is None else xf
            cy_use = 0.0 if yf is None else yf
            z_use = df

        if eff_locked and z_use is not None:
            u_nom = _nominal_ibvs(cx_use, cy_use, z_use, stop_dist, v_fwd=2.5)
            res = filt.filter_command(
                u_nom=u_nom,
                prev_u=prev_u,
                dt=dt,
                target_cx=cx_use,
                target_cy=cy_use,
                target_depth_m=z_use,
                camera_pitch_deg=PITCH_DEG,
                drone_pos_ned=pos,
                drone_yaw_rad=yaw,
                now_s=t,
                alt_m=-float(pos[2]),
                hold_forward=(z_use <= stop_dist),
            )
            prev_u = res.u_safe.copy()
            prev_d_hat_b = yaw_rotation_z(yaw).T @ filt.dob.disturbance_ned
        else:
            prev_u[:] = 0.0

        # Track ground-truth metrics
        true_cx_errs.append(abs(cx_t))
        true_xy_errs.append(math.hypot(cx_t, cy_t))
        yaw_cmds.append(float(prev_u[3]))
        if step in outlier_steps:
            yaw_spikes_on_outliers.append(abs(float(prev_u[3])))
        if abs(cx_t) > 0.78 or abs(cy_t) > 0.78:
            fov_violations += 1

        # Advance 3D dynamics with strong sinusoidal gust crosswind
        wind_ned = np.array([0.15 * math.cos(0.5 * t), 0.85 + 0.45 * math.sin(1.25 * t), 0.0], dtype=float)
        v_cmd_w = yaw_rotation_z(yaw) @ prev_u[:3]
        a_p = dt / (PLANT_TAU_S + dt)
        vel_w = (1.0 - a_p) * vel_w + a_p * v_cmd_w
        pos = pos + (vel_w + wind_ned) * dt
        yaw += float(prev_u[3]) * dt

        if z_t <= stop_dist + 0.45 and math.hypot(cx_t, cy_t) <= 0.14:
            settle_steps += 1
            if settle_steps >= 10:
                arrival_t = t
                break
        else:
            settle_steps = 0

    yaw_arr = np.asarray(yaw_cmds, dtype=float)
    yaw_swing_deg = float(np.sum(np.abs(yaw_arr)) * dt * 180.0 / math.pi)
    # Count meaningful sign reversals (|omega| > 0.05 rad/s)
    sig = yaw_arr[np.abs(yaw_arr) > 0.05]
    reversals = int(np.sum(sig[1:] * sig[:-1] < 0.0)) if sig.size >= 2 else 0

    return {
        "delay_s": delay_s,
        "mode": mode,
        "converged": arrival_t is not None,
        "arrival_time_s": round(arrival_t, 2) if arrival_t is not None else round(360 * dt, 2),
        "true_cx_err_mean": round(float(np.mean(true_cx_errs)), 4),
        "true_xy_err_rms": round(float(np.sqrt(np.mean(np.square(true_xy_errs)))), 4),
        "yaw_total_swing_deg": round(yaw_swing_deg, 1),
        "yaw_reversals": reversals,
        "fov_violation_steps": fov_violations,
        "max_yaw_cmd_on_outlier_rps": round(max(yaw_spikes_on_outliers), 3) if yaw_spikes_on_outliers else 0.0,
        "outliers_rejected": comp.outliers_rejected if comp is not None else 0,
        "predicted_hold_steps": comp.predicted_hold_steps if comp is not None else 0,
    }


def run_all() -> dict[str, Any]:
    p1_modes = ("A0_point_fov_cbf", "A1_point_plus_b3", "A2_region_aware_fov_cbf")
    p1_rows = [run_pillar1_case(case, mode) for case in REGION_CASES for mode in p1_modes]

    p2_delays = (0.10, 0.20, 0.35, 0.50)
    p2_modes = ("B0_ema_only", "B1_delay_comp_only", "B2_delay_comp_plus_gate")
    p2_rows = [run_pillar2_trial(d, mode) for d in p2_delays for mode in p2_modes]

    # Aggregate summaries
    p1_agg = {}
    for mode in p1_modes:
        sub = [r for r in p1_rows if r["mode"] == mode]
        p1_agg[mode] = {
            "all_4_corners_in_frame_rate": f"{sum(r['final_all_4_corners_in_frame'] for r in sub)}/{len(sub)}",
            "in_effective_domain_rate": f"{sum(r['final_in_effective_domain'] for r in sub)}/{len(sub)}",
            "min_process_corner_margin_worst": round(min(r["min_process_true_corner_margin"] for r in sub), 4),
            "total_clipped_steps": int(sum(r["clipped_steps"] for r in sub)),
            "qp_solve_ms_median": round(float(np.median([r["qp_solve_ms_median"] for r in sub])), 3),
        }

    p2_agg = {}
    for mode in p2_modes:
        sub = [r for r in p2_rows if r["mode"] == mode]
        p2_agg[mode] = {
            "converged_rate": f"{sum(r['converged'] for r in sub)}/{len(sub)}",
            "mean_true_xy_rms": round(float(np.mean([r["true_xy_err_rms"] for r in sub])), 4),
            "mean_yaw_swing_deg": round(float(np.mean([r["yaw_total_swing_deg"] for r in sub])), 1),
            "total_yaw_reversals": int(sum(r["yaw_reversals"] for r in sub)),
            "total_fov_violations": int(sum(r["fov_violation_steps"] for r in sub)),
            "max_outlier_yaw_spike_rps": round(max(r["max_yaw_cmd_on_outlier_rps"] for r in sub), 3),
        }

    return {
        "pillar1_region_fov_cbf": {"rows": p1_rows, "aggregate": p1_agg},
        "pillar2_delay_compensation": {"rows": p2_rows, "aggregate": p2_agg},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pillar 1 & Pillar 2 closed-loop offline ablations.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    payload = run_all()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload["pillar1_region_fov_cbf"]["aggregate"], indent=2, ensure_ascii=False))
    print("---")
    print(json.dumps(payload["pillar2_delay_compensation"]["aggregate"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
