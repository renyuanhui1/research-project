"""Deterministic closed-loop dynamics exercises for the survey velocity filter."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import scipy

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from control.cbf_qp_servo import ApproachCorridor, CBFQPConfig, CBFQPVisualServoFilter, NeighborState, yaw_rotation_z


DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "runs/offline/20261202-control-coord-upgrade/control_stress_bench.json"
DT = 0.1
PLANT_TAU_S = 0.22


def _advance(position, velocity, command, wind_drift):
    velocity += DT / (PLANT_TAU_S + DT) * (command - velocity)
    ground_velocity = velocity + wind_drift
    position += DT * ground_velocity
    return ground_velocity


class FilterStats:
    def __init__(self):
        self.times = []
        self.methods = Counter()
        self.infeasible = 0
        self.max_obstacle_constraints = 0
        self.max_obstacle_slack = 0.0

    def collect(self, result):
        self.times.append(result.solve_time_ms)
        self.methods[result.solver_method] += 1
        self.infeasible += not result.feasible
        self.max_obstacle_constraints = max(self.max_obstacle_constraints, result.n_obs_constraints)
        self.max_obstacle_slack = max(self.max_obstacle_slack, result.slack_obs)

    def as_dict(self):
        return {
            "filter_calls": len(self.times),
            "solve_ms_median": float(np.median(self.times)),
            "solve_ms_p95": float(np.percentile(self.times, 95)),
            "solver_methods": dict(self.methods),
            "infeasible_calls": self.infeasible,
            "max_obstacle_constraints": self.max_obstacle_constraints,
            "max_obstacle_slack": self.max_obstacle_slack,
        }


def simulate_crosswind(*, upgraded: bool) -> dict[str, Any]:
    """Compare the same shore-side approach and wind with and without the upgraded controller."""
    cfg = CBFQPConfig(
        enable_fov_cbf=False,
        enable_depth_cbf=False,
        min_alt_m=3.5,
        dob_max_disturbance_mps=3.5 if upgraded else 1.25,
        dob_warmup_steps=6 if upgraded else 0,
        max_accel_mps2=4.0,
    )
    controller = CBFQPVisualServoFilter(cfg)
    corridor = ApproachCorridor(
        (0.0, 0.0, 0.0), (1.0, 0.0), half_width_m=2.0, min_half_width_m=1.0,
        no_cross_normal_ned=(-1.0, 0.0), no_cross_margin_m=0.5,
    )
    pos = np.array([-16.0, 0.0, -6.0])
    target = np.array([-0.82, 0.0, -4.15])
    velocity = np.zeros(3)
    prev = np.zeros(4)
    positions = [pos.copy()]
    wind_speeds = []
    stats = FilterStats()
    for step in range(280):
        t = step * DT
        # Air-moving wind translates into an additive ground-velocity disturbance of 14%.
        step_gust = 2.0 if 6.0 <= t < 11.0 else 0.0
        sine_gust = 1.6 * math.sin(2.0 * math.pi * (t - 11.0) / 5.0) if t >= 11.0 else 0.0
        wind_speed = 18.0 + step_gust + sine_gust
        wind_speeds.append(wind_speed)
        drift = np.array([0.0, 0.14 * wind_speed, 0.0])
        nominal = np.clip((target - pos) * (0.8, 0.52, 0.7), (-1.6, -1.8, -1.1), (2.2, 1.8, 1.1))
        if 182 <= step < 200:
            nominal[0] = 0.75
        result = controller.filter_command(
            u_nom=(*nominal, 0.0), prev_u=prev, dt=DT,
            drone_pos_ned=pos, drone_yaw_rad=0.0, now_s=t, alt_m=-pos[2],
            speed_cap_mps=0.8 if pos[0] > -5.0 else None,
            approach_corridor=corridor if upgraded else None,
        )
        prev = result.u_safe
        stats.collect(result)
        _advance(pos, velocity, prev[:3], drift)
        positions.append(pos.copy())
    trail = np.asarray(positions)
    return {
        "dt_s": DT, "steps": len(positions) - 1, "plant_tau_s": PLANT_TAU_S,
        "base_air_wind_mps": 18.0, "air_wind_min_mps": min(wind_speeds), "air_wind_max_mps": max(wind_speeds),
        "air_wind_to_ground_drift": 0.14, "minimum_altitude_limit_m": cfg.min_alt_m,
        "toward_centerline_command": {"start_s": 18.2, "end_s": 20.0, "north_mps": 0.75},
        "min_altitude_m": float((-trail[:, 2]).min()),
        "min_no_cross_margin_m": float((-trail[:, 0] - corridor.no_cross_margin_m).min()),
        "max_lateral_offset_m": float(np.abs(trail[:, 1]).max()),
        "startup_max_lateral_offset_m": float(np.abs(trail[:21, 1]).max()),
        "settled_max_lateral_offset_m": float(np.abs(trail[-40:, 1]).max()),
        "final_target_error_m": float(np.linalg.norm(trail[-1] - target)),
        "final_position_ned": trail[-1].tolist(),
        "target_position_ned": target.tolist(),
        **stats.as_dict(),
    }


def _channel_depth_points(position: np.ndarray, wall_half_width: float, pillar_center: np.ndarray, pillar_radius: float):
    """Sample wall and pillar sections visible in the forward depth fan."""
    xs = np.arange(0.0, 14.01, 0.32)
    walls = [np.column_stack((xs, np.full_like(xs, side * wall_half_width), np.full_like(xs, position[2]))) for side in (-1, 1)]
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rim = pillar_center + pillar_radius * np.column_stack((np.cos(angles), np.sin(angles)))
    # The ray to the far side of the cylinder passes through its near face.
    rim = rim[np.sum((rim - pillar_center) * (position[:2] - rim), axis=1) >= 0.0]
    pillar = np.column_stack((rim, np.full(len(rim), position[2])))
    points = np.vstack((*walls, pillar)) - position
    vis = (points[:, 0] > 0.18) & (np.abs(points[:, 1]) < 1.10 * points[:, 0])
    vis &= np.linalg.norm(points, axis=1) < 4.0
    seen = points[vis]
    ordered = np.argsort(np.linalg.norm(seen, axis=1))
    return seen[ordered[:12]], bool(np.any(vis[-len(pillar):])) if len(pillar) else False


def simulate_channel(*, escape: bool = True) -> dict[str, Any]:
    cfg = CBFQPConfig(
        enable_fov_cbf=False, enable_tangential_escape=escape,
        obs_safe_radius_m=0.52, alpha_obs=2.1,
        tangential_escape_gain=0.85, min_alt_m=2.5, max_accel_mps2=4.0,
    )
    controller = CBFQPVisualServoFilter(cfg)
    wall_half_width = 1.35
    pillar_center = np.array([5.2, 0.0])
    pillar_radius = 0.24
    drone_radius = 0.18
    pos = np.array([0.0, 0.0, -4.0])
    velocity = np.zeros(3)
    prev = np.zeros(4)
    goal = np.array([12.5, 0.0, -4.8])
    min_wall = min_pillar = float("inf")
    collisions = escape_steps = blind_near_steps = 0
    stats = FilterStats()
    for step in range(405):
        t = step * DT
        observations, pillar_visible = _channel_depth_points(pos, wall_half_width, pillar_center, pillar_radius)
        nominal = np.clip((goal - pos) * (0.8, 0.7, 0.55), (-0.8, -1.0, -0.7), (1.45, 1.0, 0.7))
        result = controller.filter_command(
            u_nom=(*nominal, 0.0), prev_u=prev, dt=DT, obstacles_body=observations,
            drone_pos_ned=pos, drone_yaw_rad=0.0, now_s=t, alt_m=-pos[2],
        )
        stats.collect(result)
        escape_steps += result.tangential_escape_active
        blind_near_steps += not pillar_visible and float(np.linalg.norm(pos[:2] - pillar_center)) < 1.8
        prev = result.u_safe
        _advance(pos, velocity, prev[:3], np.array([0.0, 0.06 + 0.04 * math.sin(0.8 * t), 0.0]))
        wall = wall_half_width - abs(float(pos[1]))
        pillar = float(np.linalg.norm(pos[:2] - pillar_center)) - pillar_radius
        min_wall = min(min_wall, wall)
        min_pillar = min(min_pillar, pillar)
        collisions += min(pillar, wall) < drone_radius
        if pos[0] >= goal[0] - 0.30:
            break
    return {
        "dt_s": DT, "steps": step + 1, "step_budget": 405,
        "wall_spacing_m": 2.0 * wall_half_width, "pillar_radius_m": pillar_radius,
        "drone_collision_radius_m": drone_radius, "cbf_obstacle_radius_m": cfg.obs_safe_radius_m,
        "sidewind_drift_mps": [0.02, 0.10],
        "passed": bool(pos[0] >= goal[0] - 0.30),
        "collision_steps": collisions, "tangential_escape_steps": escape_steps,
        "near_pillar_blind_steps": blind_near_steps,
        "min_wall_clearance_m": min_wall, "min_pillar_clearance_m": min_pillar,
        "final_position_ned": pos.tolist(),
        **stats.as_dict(),
    }


def simulate_neighbors(n_agents: int) -> dict[str, Any]:
    if n_agents not in {2, 4, 6}:
        raise ValueError("Expected 2, 4 or 6 simulated UAVs")
    cfg = CBFQPConfig(
        enable_fov_cbf=False, enable_depth_cbf=False, max_accel_mps2=3.8,
        dob_warmup_steps=6, inter_agent_safe_radius_m=3.5,
    )
    controllers = [CBFQPVisualServoFilter(cfg) for _ in range(n_agents)]
    if n_agents == 2:
        pos = np.array([[-8.0, 0.0, -7.0], [8.0, 0.0, -7.0]])
        targets = -pos * (1.0, 1.0, -1.0)
        headings = [0.0, math.pi]
    else:
        indices = np.arange(n_agents) - (n_agents - 1) / 2
        pos = np.column_stack((-13.0 - 0.7 * (np.arange(n_agents) % 2), 4.3 * indices, np.full(n_agents, -8.0)))
        targets = np.column_stack((np.full(n_agents, 5.0), 3.63 * indices, np.full(n_agents, -6.2)))
        headings = [0.0] * n_agents
    rotations = [yaw_rotation_z(yaw) for yaw in headings]
    velocity = np.zeros_like(pos)
    ground_velocity = np.zeros_like(pos)
    prev = np.zeros((n_agents, 4))
    min_distance = float("inf")
    max_side_offset = 0.0
    collisions = 0
    max_neighbor_constraints = 0
    stats = FilterStats()
    for step in range(380):
        t = step * DT
        for i, controller in enumerate(controllers):
            desired = np.clip((targets[i] - pos[i]) * (0.85, 0.85, 0.65), -1.8, 1.8)
            others = [
                NeighborState(tuple(pos[j]), tuple(ground_velocity[j]), drone_id=f"UAV-{j}")
                for j in range(n_agents) if j != i
            ]
            result = controller.filter_command(
                u_nom=(*(rotations[i].T @ desired), 0.0), prev_u=prev[i], dt=DT,
                drone_pos_ned=pos[i], drone_yaw_rad=headings[i], now_s=t, alt_m=-pos[i, 2],
                neighbor_states=others,
            )
            stats.collect(result)
            max_neighbor_constraints = max(max_neighbor_constraints, result.n_inter_agent_constraints)
            prev[i] = result.u_safe

        previous_positions = pos.copy()
        for i in range(n_agents):
            drift = np.array([0.0, 0.55 + 0.075 * math.sin(0.72 * t + 0.5 * i), 0.0]) if n_agents > 2 else np.zeros(3)
            ground_velocity[i] = _advance(pos[i], velocity[i], rotations[i] @ prev[i, :3], drift)
        max_side_offset = max(max_side_offset, float(np.max(np.abs(pos[:, 1] - targets[:, 1]))))
        for i in range(n_agents):
            initial = previous_positions[i + 1 :] - previous_positions[i]
            relative_step = pos[i + 1 :] - pos[i] - initial
            step_length_squared = np.sum(relative_step ** 2, axis=1)
            fraction = np.clip(
                -np.sum(initial * relative_step, axis=1) / np.maximum(step_length_squared, 1e-12), 0.0, 1.0,
            )
            distances = np.linalg.norm(initial + fraction[:, None] * relative_step, axis=1)
            min_distance = min(min_distance, float(distances.min(initial=np.inf)))
            collisions += int(np.count_nonzero(distances < cfg.inter_agent_safe_radius_m))
        if np.all(np.linalg.norm(pos - targets, axis=1) < 0.25):
            break
    return {
        "dt_s": DT, "steps": step + 1, "n_agents": n_agents,
        "safe_radius_m": cfg.inter_agent_safe_radius_m, "min_inter_agent_distance_m": min_distance,
        "below_safe_radius_pair_steps": collisions, "max_lateral_offset_from_goal_m": max_side_offset,
        "max_neighbor_constraints": max_neighbor_constraints,
        "final_position_ned": pos.tolist(),
        "max_final_target_error_m": float(np.max(np.linalg.norm(pos - targets, axis=1))),
        "reached_all": bool(np.all(np.linalg.norm(pos - targets, axis=1) < 0.25)),
        **stats.as_dict(),
    }


def run_benchmarks() -> dict[str, Any]:
    return {
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "model": "Discrete first-order velocity plant with additive ground drift and a synthetic forward depth fan.",
        "crosswind_vessel_037": {"baseline": simulate_crosswind(upgraded=False), "upgraded": simulate_crosswind(upgraded=True)},
        "narrow_channel": {"without_escape": simulate_channel(escape=False), "upgraded": simulate_channel()},
        "head_on_2": simulate_neighbors(2),
        "parallel_4": simulate_neighbors(4),
        "parallel_6": simulate_neighbors(6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    results = run_benchmarks()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
