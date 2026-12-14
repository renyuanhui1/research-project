"""Unit tests for Pillar 1 (EffectiveObservationDomain + Region-Aware FOV-CBF)
and Pillar 2 (J_fov Visual Delay Compensator + Innovation Gate).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from control.cbf_qp_servo import (
    CBFQPConfig,
    CBFQPVisualServoFilter,
    EffectiveObservationDomain,
    body_from_cv_rotation,
    estimate_vertical_facade_weight,
    normalized_fov_jacobian,
    optical_axis_body,
)
from control.visual_delay_estimator import VisualDelayCompensator, VisualDelayConfig


def _project_point_to_norm_uv(
    p_target_body: np.ndarray,
    *,
    pitch_deg: float,
    fov_x_deg: float = 90.0,
    aspect_ratio: float = 16.0 / 9.0,
) -> tuple[float, float, float]:
    """Exact pinhole projection of a body-FRD 3D target point into normalized [-1, 1] UV and Z."""
    r_c_from_b = body_from_cv_rotation(pitch_deg).T
    p_cv = r_c_from_b @ p_target_body
    z = float(p_cv[2])
    tan_x = math.tan(math.radians(fov_x_deg) * 0.5)
    tan_y = tan_x / aspect_ratio
    cx = float((p_cv[0] / z) / tan_x)
    cy = float((p_cv[1] / z) / tan_y)
    return cx, cy, z


class Pillar1EffectiveObservationDomainTests(unittest.TestCase):
    def test_domain_framing_bounds_and_stop_dist(self) -> None:
        # Tall structure occupying 29% height at 30m => kappa_y = 8.7m
        domain = EffectiveObservationDomain.from_part_roi(
            [0.44, 0.35, 0.56, 0.64],
            reference_depth_m=30.0,
            fov_max_x=0.78,
            fov_max_y=0.78,
            region_eta=1.0,
            min_safe_depth_m=4.5,
            max_stop_dist_m=18.0,
            camera_pitch_deg=-45.0,
        )
        self.assertAlmostEqual(domain.kappa_x, 0.12 * 30.0, places=5)
        self.assertAlmostEqual(domain.kappa_y, 0.29 * 30.0, places=5)
        dz_y = (0.29 * 30.0) * (1.0 / (16.0 / 9.0)) * 1.0
        self.assertAlmostEqual(domain.oblique_depth_offset_y_m(), dz_y, places=5)
        expected_z_frame = 1.0 * (0.29 * 30.0) / 0.78 + dz_y
        self.assertAlmostEqual(domain.framing_min_depth_m(), expected_z_frame, places=5)
        # Should automatically lift nominal 4.5m stop distance to avoid vertical clipping
        rec_stop = domain.recommended_stop_dist_m(4.5)
        self.assertGreater(rec_stop, 14.0)
        self.assertLessEqual(rec_stop, 18.0)

        # Compatibility projection guarantees non-empty FOV-CBF safe set when stop_dist is capped
        kx_c, ky_c = domain.cbf_consistent_kappa(10.0)
        dom_c = EffectiveObservationDomain(
            kappa_x=kx_c, kappa_y=ky_c, fov_max_x=0.78, fov_max_y=0.78, region_eta=1.0, camera_pitch_deg=-45.0,
        )
        self.assertGreaterEqual(min(dom_c.region_margins(0.0, 0.0, 10.0)), 0.05)

        ev_too_close = domain.evaluate_state(0.0, 0.0, 5.0)
        self.assertFalse(ev_too_close["framing_satisfied"])
        self.assertFalse(ev_too_close["in_domain"])
        self.assertLess(ev_too_close["min_region_margin"], 0.0)

        ev_good = domain.evaluate_state(0.0, 0.0, rec_stop + 0.5)
        self.assertTrue(ev_good["framing_satisfied"])
        self.assertTrue(ev_good["resolution_satisfied"])
        self.assertTrue(ev_good["safety_satisfied"])
        self.assertTrue(ev_good["in_domain"])
        self.assertGreaterEqual(ev_good["min_region_margin"], 0.0)

    def test_depth_vertical_facade_weight_distinguishes_wall_vs_flat_target(self) -> None:
        h, w = 180, 320
        y_grid = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        # Vertical facade under -45 deg look-down: upper pixels (y < 0) are closer than lower pixels (y > 0)
        depth_wall = np.broadcast_to(25.0 + 10.0 * y_grid, (h, w)).copy()
        w_wall = estimate_vertical_facade_weight(depth_wall, cx=0.0, cy=0.0, center_depth_m=25.0, pitch_deg=-45.0)
        self.assertIsNotNone(w_wall)
        self.assertGreater(w_wall, 0.85)

        # Horizontal flat target (aircraft/ground) under -45 deg: upper pixels are farther than lower pixels
        depth_flat = np.broadcast_to(25.0 - 10.0 * y_grid, (h, w)).copy()
        w_flat = estimate_vertical_facade_weight(depth_flat, cx=0.0, cy=0.0, center_depth_m=25.0, pitch_deg=-45.0)
        self.assertIsNotNone(w_flat)
        self.assertEqual(w_flat, 0.0)

        # Applying w_flat=0 disables vertical foreshortening even if 2D box aspect ratio is tall
        dom_tall_flat = EffectiveObservationDomain.from_part_roi(
            [0.40, 0.30, 0.50, 0.65], reference_depth_m=22.0,
            camera_pitch_deg=-45.0, vertical_facade_weight=w_flat,
        )
        self.assertEqual(dom_tall_flat.oblique_depth_offset_y_m(), 0.0)

    def test_region_fov_cbf_reduces_to_point_fov_when_disabled(self) -> None:
        cfg_pt = CBFQPConfig(enable_fov_cbf=True, enable_region_fov_cbf=False, enable_depth_cbf=False, enable_dob=False)
        cfg_reg_off = CBFQPConfig(enable_fov_cbf=True, enable_region_fov_cbf=False, enable_depth_cbf=False, enable_dob=False)
        f_pt = CBFQPVisualServoFilter(cfg_pt)
        f_reg_off = CBFQPVisualServoFilter(cfg_reg_off)

        res_a = f_pt.filter_command(
            u_nom=(1.8, 0.2, 0.5, 0.1), target_cx=0.35, target_cy=0.20, target_depth_m=8.0, camera_pitch_deg=-45.0,
        )
        res_b = f_reg_off.filter_command(
            u_nom=(1.8, 0.2, 0.5, 0.1), target_cx=0.35, target_cy=0.20, target_depth_m=8.0,
            target_kappa_xy=(2.5, 4.0), camera_pitch_deg=-45.0,
        )
        np.testing.assert_allclose(res_a.u_safe, res_b.u_safe, atol=1e-9)
        self.assertFalse(res_b.region_fov_active)
        self.assertIsNotNone(res_b.min_h_region_fov)

    def test_region_fov_cbf_brakes_forward_motion_before_span_overflow(self) -> None:
        # Target centered at (0, 0), Z=8.5m, kappa_y=7.2m, eta=0.85 => rho_y = 0.72 vs fov_max_y=0.78 (margin 0.06)
        # Point FOV-CBF sees margin 0.78 and lets drone charge forward at 2.0 m/s.
        # Region-aware FOV-CBF must brake forward/downward optical-axis approach to prevent vertical clipping.
        cfg_pt = CBFQPConfig(enable_fov_cbf=True, enable_region_fov_cbf=False, enable_depth_cbf=False, enable_dob=False)
        cfg_reg = CBFQPConfig(
            enable_fov_cbf=True, enable_region_fov_cbf=True, region_fov_eta=0.85,
            enable_depth_cbf=False, enable_dob=False,
        )
        f_pt = CBFQPVisualServoFilter(cfg_pt)
        f_reg = CBFQPVisualServoFilter(cfg_reg)

        n_opt = optical_axis_body(-45.0)
        u_charge = (1.5, 0.0, 1.5, 0.0)  # pure along-ray approach at -45 deg

        res_pt = f_pt.filter_command(
            u_nom=u_charge, target_cx=0.0, target_cy=0.0, target_depth_m=8.5,
            target_kappa_xy=(2.0, 7.2), camera_pitch_deg=-45.0,
        )
        res_reg = f_reg.filter_command(
            u_nom=u_charge, target_cx=0.0, target_cy=0.0, target_depth_m=8.5,
            target_kappa_xy=(2.0, 7.2), camera_pitch_deg=-45.0,
        )
        self.assertTrue(res_reg.feasible)
        self.assertTrue(res_reg.region_fov_active)
        closing_pt = float(n_opt @ res_pt.u_safe[:3])
        closing_reg = float(n_opt @ res_reg.u_safe[:3])
        self.assertGreater(closing_pt, 1.8)
        self.assertLess(closing_reg, closing_pt - 0.6)
        self.assertAlmostEqual(res_reg.u_safe[3], 0.0, places=3)  # symmetric centered target => no spurious yaw

    def test_region_fov_cbf_gradient_matches_finite_difference(self) -> None:
        pitch = -45.0
        cx, cy, z = 0.22, -0.18, 9.0
        kx, ky, eta = 3.2, 5.4, 0.85
        u = np.array([1.2, -0.4, 0.8, 0.25], dtype=float)
        dt = 1e-4

        j_fov = normalized_fov_jacobian(cx, cy, z, pitch_deg=pitch)
        n_opt4 = np.array([*optical_axis_body(pitch), 0.0], dtype=float)

        h0 = 0.78 - cx - eta * kx / z
        # Finite-difference along kinematic equations ds = J_fov u dt, dz = -n_opt^T v dt
        ds = j_fov @ u * dt
        dz = -float(n_opt4 @ u) * dt
        h1 = 0.78 - (cx + ds[0]) - eta * kx / (z + dz)
        fd_dh_dt = (h1 - h0) / dt

        row_u = j_fov[0] + (eta * kx / (z * z)) * n_opt4
        analytic_dh_dt = -float(row_u @ u)
        self.assertAlmostEqual(analytic_dh_dt, fd_dh_dt, places=4)


class Pillar2VisualDelayCompensatorTests(unittest.TestCase):
    def test_forward_delay_compensation_tracks_true_pinhole_projection(self) -> None:
        pitch = -45.0
        delay_s = 0.30
        dt = 0.05
        # True 3D static target initially in front-down of drone
        p_world_target = np.array([14.0, 1.8, 0.0], dtype=float)
        drone_pos = np.array([0.0, 0.0, -14.0], dtype=float)
        yaw = 0.0

        comp = VisualDelayCompensator(VisualDelayConfig(
            ema_alpha_xy=1.0, ema_alpha_depth=1.0, tau_plant_s=0.02, min_delay_s=0.01,
            innovation_gate_xy=0.5, innovation_hard_reject_xy=0.9,
        ))

        # Execute constant body velocity + yaw rate over 0.6s while buffering delayed images
        u_body = np.array([1.2, -0.45, 0.6, 0.40], dtype=float)
        history_obs: list[tuple[float, float, float, float]] = []

        t = 0.0
        for _ in range(14):
            # Current true projection at time t
            c, s = math.cos(yaw), math.sin(yaw)
            r_b_from_w = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
            p_rel_b = r_b_from_w @ (p_world_target - drone_pos)
            cx_true, cy_true, z_true = _project_point_to_norm_uv(p_rel_b, pitch_deg=pitch)
            history_obs.append((t, cx_true, cy_true, z_true))

            # Advance drone kinematics over [t, t + dt]
            r_w_from_b = r_b_from_w.T
            drone_pos = drone_pos + (r_w_from_b @ u_body[:3]) * dt
            yaw += u_body[3] * dt
            comp.record_motion(t_start=t, t_end=t + dt, u_cmd_body=u_body, u_actual_body=u_body)
            t += dt

            # Feed image captured `delay_s` ago once available
            delayed_candidates = [obs for obs in history_obs if abs(obs[0] - (t - delay_s)) < 1e-6]
            if delayed_candidates:
                _, m_cx, m_cy, m_z = delayed_candidates[0]
                est = comp.update(
                    now_s=t, meas_cx=m_cx, meas_cy=m_cy, meas_depth_m=m_z,
                    locked=True, peak=0.8, frame_age_s=delay_s, pitch_deg=pitch,
                )

        # Final true projection at time t
        c, s = math.cos(yaw), math.sin(yaw)
        r_b_from_w = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        cx_now, cy_now, z_now = _project_point_to_norm_uv(r_b_from_w @ (p_world_target - drone_pos), pitch_deg=pitch)

        raw_err = math.hypot(est.filtered_cx - cx_now, est.filtered_cy - cy_now)
        comp_err = math.hypot(est.cx - cx_now, est.cy - cy_now)
        self.assertGreater(raw_err, 0.07)
        self.assertLess(comp_err, raw_err * 0.15)
        self.assertLess(abs(est.depth_m - z_now), abs(est.filtered_depth_m - z_now) * 0.25)

    def test_innovation_gate_rejects_single_frame_outlier_and_avoids_deadlock(self) -> None:
        comp = VisualDelayCompensator(VisualDelayConfig(
            ema_alpha_xy=0.6, innovation_gate_xy=0.25, innovation_hard_reject_xy=0.50,
            high_conf_peak_override=0.75, max_consecutive_rejects=2,
        ))
        # Seed clean state near (0.05, 0.02)
        est0 = comp.update(now_s=1.0, meas_cx=0.05, meas_cy=0.02, meas_depth_m=15.0, locked=True, peak=0.6)
        self.assertAlmostEqual(est0.cx, 0.05, places=4)

        # Single-frame background glint outlier jumps to (0.85, -0.40) with low peak -> must reject
        est_bad = comp.update(now_s=1.1, meas_cx=0.85, meas_cy=-0.40, meas_depth_m=15.0, locked=True, peak=0.38)
        self.assertTrue(est_bad.outlier_rejected)
        self.assertLess(abs(est_bad.cx - 0.05), 0.05)

        # If target genuinely stays at the new location for 3 consecutive frames, anti-deadlock accepts it
        # smoothly via Huber soft down-weighting, avoiding both deadlock and sudden control shock.
        est_bad2 = comp.update(now_s=1.2, meas_cx=0.85, meas_cy=-0.40, meas_depth_m=15.0, locked=True, peak=0.40)
        self.assertTrue(est_bad2.outlier_rejected)
        est_accept = comp.update(now_s=1.3, meas_cx=0.85, meas_cy=-0.40, meas_depth_m=15.0, locked=True, peak=0.40)
        self.assertFalse(est_accept.outlier_rejected)
        self.assertGreater(est_accept.cx, 0.15)
        self.assertLess(est_accept.cx, 0.30)
        self.assertGreater(comp.outliers_soft_gated, 0)

    def test_brief_dropout_uses_kinematic_hold_up_to_cap(self) -> None:
        comp = VisualDelayCompensator(VisualDelayConfig(max_predict_hold_steps=2, tau_plant_s=0.02))
        comp.update(now_s=0.0, meas_cx=0.0, meas_cy=0.0, meas_depth_m=12.0, locked=True, peak=0.7, pitch_deg=-45.0)
        u = np.array([0.0, 0.0, 0.0, 0.3], dtype=float)  # pure right yaw shifts target left (cx < 0)

        comp.record_motion(t_start=0.0, t_end=0.1, u_cmd_body=u, u_actual_body=u)
        e1 = comp.update(now_s=0.1, meas_cx=None, meas_cy=None, meas_depth_m=None, locked=False, pitch_deg=-45.0)
        self.assertTrue(e1.predicted_hold)
        self.assertLess(e1.cx, -0.01)

        comp.record_motion(t_start=0.1, t_end=0.2, u_cmd_body=u, u_actual_body=u)
        e2 = comp.update(now_s=0.2, meas_cx=None, meas_cy=None, meas_depth_m=None, locked=False, pitch_deg=-45.0)
        self.assertTrue(e2.predicted_hold)
        self.assertLess(e2.cx, e1.cx)

        # 3rd consecutive dropout exceeds max_predict_hold_steps=2
        comp.record_motion(t_start=0.2, t_end=0.3, u_cmd_body=u, u_actual_body=u)
        e3 = comp.update(now_s=0.3, meas_cx=None, meas_cy=None, meas_depth_m=None, locked=False, pitch_deg=-45.0)
        self.assertFalse(e3.predicted_hold)

    def test_part_recheck_cli_flags_default_off_and_opt_in(self) -> None:
        from harbor import part_recheck as pr
        ns_default = pr.parse_args(["--mode", "run", "--out", "/tmp/x"])
        self.assertFalse(ns_default.cbf_region_fov)
        self.assertFalse(ns_default.delay_comp)
        ns_on = pr.parse_args(["--mode", "run", "--out", "/tmp/x", "--cbf-region-fov", "--delay-comp"])
        self.assertTrue(ns_on.cbf_region_fov)
        self.assertTrue(ns_on.delay_comp)


if __name__ == "__main__":
    unittest.main()
