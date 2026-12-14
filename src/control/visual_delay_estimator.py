"""Interaction-matrix visual delay compensator and innovation gate (Pillar 2).

Propagates delayed visual target measurements ``(cx, cy, Z)`` captured at
``t_img = t_now - tau`` forward to the current control instant ``t_now`` using
the exact same normalized camera interaction matrix ``J_fov`` and optical-axis
depth kinematics as :mod:`control.cbf_qp_servo`.

Pipeline per control tick:
1. Propagate the last filtered state from ``t_base`` to ``t_img`` over executed
   body motion segments so prior and measurement are compared at the exact same
   physical timestamp ``t_img`` (zero delay skew in innovation gating).
2. Perform Huber-style innovation gating (soft down-weighting + hard outlier
   rejection with anti-deadlock cap) to filter occasional visual matching jumps.
3. Propagate the updated state forward from ``t_img`` to ``t_now`` to remove
   visual transport/inference phase lag before feeding the controller & CBF-QP.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from control.cbf_qp_servo import normalized_fov_jacobian, optical_axis_body


@dataclass
class VisualDelayConfig:
    """Parameters for J_fov-based visual delay compensation and outlier gating."""

    fov_x_deg: float = 90.0
    aspect_ratio: float = 16.0 / 9.0
    ema_alpha_xy: float = 0.55
    ema_alpha_depth: float = 0.50
    tau_plant_s: float = 0.22
    min_delay_s: float = 0.015
    max_delay_s: float = 0.65
    history_window_s: float = 2.0
    substep_s: float = 0.04
    # Innovation gating in normalized image coordinates [-1, 1]
    innovation_gate_xy: float = 0.30
    innovation_hard_reject_xy: float = 0.55
    high_conf_peak_override: float = 0.68
    max_consecutive_rejects: int = 2
    # Short-horizon kinematic hold during brief visual drop-outs
    max_predict_hold_steps: int = 4


@dataclass
class VisualDelayEstimate:
    """Output of one delay-compensated visual state estimation step."""

    cx: float
    cy: float
    depth_m: float | None
    filtered_cx: float
    filtered_cy: float
    filtered_depth_m: float | None
    delay_s: float
    comp_dx: float
    comp_dy: float
    comp_dz: float
    innovation_norm: float | None
    used_alpha_xy: float
    outlier_rejected: bool
    predicted_hold: bool
    has_state: bool

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "delay_comp_s": round(self.delay_s, 3),
            "delay_comp_dxy": [round(self.comp_dx, 4), round(self.comp_dy, 4)],
            "delay_comp_dz_m": round(self.comp_dz, 3),
            "delay_innov": round(self.innovation_norm, 4) if self.innovation_norm is not None else None,
            "delay_outlier_rejected": self.outlier_rejected,
            "delay_predicted_hold": self.predicted_hold,
        }


class VisualDelayCompensator:
    """Lightweight J_fov-based visual delay compensator and innovation gate."""

    def __init__(self, config: VisualDelayConfig | None = None) -> None:
        self.cfg = config or VisualDelayConfig()
        self._motion_history: deque[tuple[float, float, np.ndarray]] = deque()
        self._v_plant_body = np.zeros(3, dtype=float)
        self._base_s: np.ndarray | None = None
        self._base_depth: float | None = None
        self._base_t_s: float | None = None
        self._consecutive_rejects = 0
        self._hold_steps = 0
        # Counters for ablation summaries
        self.total_updates = 0
        self.outliers_rejected = 0
        self.outliers_soft_gated = 0
        self.predicted_hold_steps = 0

    def reset_state(self, *, clear_motion: bool = False) -> None:
        """Clear target tracking state (e.g., on whole->part template handoff)."""
        self._base_s = None
        self._base_depth = None
        self._base_t_s = None
        self._consecutive_rejects = 0
        self._hold_steps = 0
        if clear_motion:
            self._motion_history.clear()
            self._v_plant_body[:] = 0.0

    def record_motion(
        self,
        *,
        t_start: float,
        t_end: float,
        u_cmd_body: tuple[float, float, float, float] | np.ndarray,
        d_hat_body: tuple[float, float, float] | np.ndarray | None = None,
        u_actual_body: tuple[float, float, float, float] | np.ndarray | None = None,
    ) -> None:
        """Append an executed body-motion segment ``[t_start, t_end]`` in FRD frame."""
        t0 = float(t_start)
        t1 = float(t_end)
        dt = t1 - t0
        if dt <= 1e-4 or dt > 1.0:
            return
        cmd = np.asarray(u_cmd_body, dtype=float).reshape(4)
        if u_actual_body is not None:
            u_eff = np.asarray(u_actual_body, dtype=float).reshape(4).copy()
            self._v_plant_body = u_eff[:3].copy()
        else:
            a_plant = dt / (max(self.cfg.tau_plant_s, 0.02) + dt)
            self._v_plant_body = (1.0 - a_plant) * self._v_plant_body + a_plant * cmd[:3]
            d_b = np.zeros(3, dtype=float) if d_hat_body is None else np.asarray(d_hat_body, dtype=float).reshape(3)
            u_eff = np.array([*(self._v_plant_body + d_b), cmd[3]], dtype=float)

        self._motion_history.append((t0, t1, u_eff))
        cutoff = t1 - max(self.cfg.history_window_s, self.cfg.max_delay_s + 0.5)
        while self._motion_history and self._motion_history[0][1] < cutoff:
            self._motion_history.popleft()

    def _propagate_segment(
        self,
        s: np.ndarray,
        depth_m: float,
        u_eff: np.ndarray,
        dt: float,
        pitch_deg: float,
    ) -> tuple[np.ndarray, float]:
        """Midpoint (RK2) integration of (s, Z) along a constant body-twist segment."""
        if dt <= 1e-6:
            return s, depth_m
        n_opt = optical_axis_body(pitch_deg)
        n_steps = max(1, int(np.ceil(dt / max(self.cfg.substep_s, 0.01))))
        h = dt / n_steps
        cur_s = s.copy()
        cur_z = max(float(depth_m), 0.5)
        dz_rate = -float(n_opt @ u_eff[:3])
        for _ in range(n_steps):
            j1 = normalized_fov_jacobian(
                float(cur_s[0]),
                float(cur_s[1]),
                cur_z,
                pitch_deg=pitch_deg,
                fov_x_deg=self.cfg.fov_x_deg,
                aspect_ratio=self.cfg.aspect_ratio,
            )
            ds1 = j1 @ u_eff
            mid_s = np.clip(cur_s + 0.5 * h * ds1, -1.5, 1.5)
            mid_z = max(0.5, cur_z + 0.5 * h * dz_rate)
            j2 = normalized_fov_jacobian(
                float(mid_s[0]),
                float(mid_s[1]),
                mid_z,
                pitch_deg=pitch_deg,
                fov_x_deg=self.cfg.fov_x_deg,
                aspect_ratio=self.cfg.aspect_ratio,
            )
            cur_s = np.clip(cur_s + h * (j2 @ u_eff), -1.5, 1.5)
            cur_z = max(0.5, cur_z + h * dz_rate)
        return cur_s, cur_z

    def _propagate_window(
        self,
        s: np.ndarray,
        depth_m: float | None,
        t_start: float,
        t_end: float,
        pitch_deg: float,
    ) -> tuple[np.ndarray, float | None]:
        if depth_m is None or t_end <= t_start + 1e-5 or not self._motion_history:
            return s.copy(), depth_m
        cur_s = s.copy()
        cur_z = float(depth_m)
        for seg_t0, seg_t1, u_eff in self._motion_history:
            lo = max(seg_t0, t_start)
            hi = min(seg_t1, t_end)
            if hi > lo + 1e-6:
                cur_s, cur_z = self._propagate_segment(cur_s, cur_z, u_eff, hi - lo, pitch_deg)
        return cur_s, cur_z

    def update(
        self,
        *,
        now_s: float,
        meas_cx: float | None,
        meas_cy: float | None,
        meas_depth_m: float | None,
        locked: bool,
        peak: float = 0.0,
        frame_age_s: float | None = None,
        pitch_deg: float = -30.0,
        reset: bool = False,
    ) -> VisualDelayEstimate:
        """Fuse a delayed visual measurement and propagate forward to ``now_s``."""
        self.total_updates += 1
        cfg = self.cfg
        now = float(now_s)
        raw_delay = 0.0 if frame_age_s is None or not np.isfinite(frame_age_s) else float(frame_age_s)
        delay_s = float(np.clip(raw_delay, 0.0, cfg.max_delay_s))
        eff_delay_s = delay_s if delay_s >= cfg.min_delay_s else 0.0
        t_img = now - eff_delay_s

        if reset:
            self.reset_state(clear_motion=False)

        innovation_norm: float | None = None
        used_alpha_xy = 0.0
        outlier_rejected = False
        predicted_hold = False

        has_meas_xy = locked and meas_cx is not None and meas_cy is not None
        has_meas_d = meas_depth_m is not None and np.isfinite(meas_depth_m) and float(meas_depth_m) > 0.2
        clamped_meas_d = max(0.5, float(meas_depth_m)) if has_meas_d else None

        if has_meas_xy:
            meas_s = np.array([float(meas_cx), float(meas_cy)], dtype=float)
            self._hold_steps = 0

            if self._base_s is None or self._base_t_s is None:
                self._base_s = meas_s
                if clamped_meas_d is not None:
                    self._base_depth = clamped_meas_d
                self._base_t_s = t_img
                self._consecutive_rejects = 0
                used_alpha_xy = 1.0
            elif t_img < self._base_t_s - 1e-5:
                # Out-of-order stale frame: do not fuse older capture into a newer base state.
                outlier_rejected = True
            else:
                # Step A: propagate previous base state to exact capture timestamp t_img.
                # Only propagate depth if previous base actually had a valid depth (avoid double-propagating first depth).
                if t_img > self._base_t_s + 1e-5:
                    prior_s, prior_z = self._propagate_window(self._base_s, self._base_depth, self._base_t_s, t_img, pitch_deg)
                else:
                    prior_s, prior_z = self._base_s.copy(), self._base_depth

                # Step B: innovation gating at t_img
                innov = meas_s - prior_s
                innovation_norm = float(np.linalg.norm(innov))
                allow_hard_reject = (
                    innovation_norm > cfg.innovation_hard_reject_xy
                    and self._consecutive_rejects < cfg.max_consecutive_rejects
                    and float(peak) < cfg.high_conf_peak_override
                )
                if allow_hard_reject:
                    outlier_rejected = True
                    self.outliers_rejected += 1
                    self._consecutive_rejects += 1
                    self._base_s = prior_s
                    if prior_z is not None:
                        self._base_depth = max(0.5, float(prior_z))
                    if t_img > self._base_t_s:
                        self._base_t_s = t_img
                else:
                    self._consecutive_rejects = 0
                    alpha_xy = cfg.ema_alpha_xy
                    if innovation_norm > cfg.innovation_gate_xy and innovation_norm > 1e-6:
                        alpha_xy = cfg.ema_alpha_xy * (cfg.innovation_gate_xy / innovation_norm)
                        self.outliers_soft_gated += 1
                    used_alpha_xy = float(alpha_xy)
                    self._base_s = prior_s + alpha_xy * innov
                    if clamped_meas_d is not None:
                        if prior_z is None:
                            self._base_depth = clamped_meas_d
                        else:
                            self._base_depth = max(
                                0.5,
                                (1.0 - cfg.ema_alpha_depth) * float(prior_z) + cfg.ema_alpha_depth * clamped_meas_d,
                            )
                    elif prior_z is not None:
                        self._base_depth = max(0.5, float(prior_z))
                    if t_img > self._base_t_s:
                        self._base_t_s = t_img
        else:
            # Brief dropout: allow short-horizon kinematic hold; invalidate state once expired.
            if self._base_s is not None and self._base_t_s is not None and self._hold_steps < cfg.max_predict_hold_steps:
                self._hold_steps += 1
                predicted_hold = True
                self.predicted_hold_steps += 1
            else:
                self._base_s = None
                self._base_depth = None
                self._base_t_s = None

        if self._base_s is None or self._base_t_s is None:
            return VisualDelayEstimate(
                cx=0.0,
                cy=0.0,
                depth_m=clamped_meas_d,
                filtered_cx=0.0,
                filtered_cy=0.0,
                filtered_depth_m=clamped_meas_d,
                delay_s=eff_delay_s,
                comp_dx=0.0,
                comp_dy=0.0,
                comp_dz=0.0,
                innovation_norm=innovation_norm,
                used_alpha_xy=used_alpha_xy,
                outlier_rejected=outlier_rejected,
                predicted_hold=False,
                has_state=False,
            )

        # Step C: forward delay compensation from t_base to current control instant now_s
        pred_s, pred_z = self._propagate_window(self._base_s, self._base_depth, self._base_t_s, now, pitch_deg)
        pred_s = np.clip(pred_s, -1.0, 1.0)
        if pred_z is not None:
            pred_z = max(0.5, float(pred_z))
        comp_dx = float(pred_s[0] - self._base_s[0])
        comp_dy = float(pred_s[1] - self._base_s[1])
        comp_dz = (
            float(pred_z - self._base_depth)
            if pred_z is not None and self._base_depth is not None
            else 0.0
        )
        return VisualDelayEstimate(
            cx=float(pred_s[0]),
            cy=float(pred_s[1]),
            depth_m=float(pred_z) if pred_z is not None else None,
            filtered_cx=float(self._base_s[0]),
            filtered_cy=float(self._base_s[1]),
            filtered_depth_m=float(self._base_depth) if self._base_depth is not None else None,
            delay_s=eff_delay_s,
            comp_dx=comp_dx,
            comp_dy=comp_dy,
            comp_dz=comp_dz,
            innovation_norm=innovation_norm,
            used_alpha_xy=used_alpha_xy,
            outlier_rejected=outlier_rejected,
            predicted_hold=predicted_hold,
            has_state=True,
        )
