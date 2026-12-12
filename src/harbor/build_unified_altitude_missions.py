"""Build unified-altitude (Harbor 60 m / Airport 75 m, -45 deg) mission configs and 104-target collection manifest."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MISSIONS = ROOT / "configs/missions"
FULL104 = MISSIONS / "full104"
CATALOGS = ROOT / "data/metadata/scene_targets"
DEFAULT_OUT = MISSIONS / "unified_60_75"
DEFAULT_CALIBRATION_PATH = ROOT / "data/metadata/task1_unified_calibration.json"
DEFAULT_SURFACE_SAMPLES_DIR = ROOT / "data/metadata/task1_3d_surface_samples"

UNIFIED_ALT_UE_M = {"harbor": 60.0, "airport": 75.0}
UNIFIED_PITCH_DEG = -45.0
DEFAULT_STOP_DIST_M = 4.5
DEFAULT_MIDNEAR_DEPTH_M = 10.0

UNIFIED_BUDGET = {
    "max_duration_s": 200.0,
    "max_captures": 3,
    "target_stop_dist_m": DEFAULT_STOP_DIST_M,
    "orbit_speed_mps": 4.2,
    "orbit_min_alt_m": 13.0,
    "reposition_min_radius_m": 16.0,
    "reposition_max_radius_m": 28.0,
    "depth_center_offset_m": 4.0,
}

UNIFIED_SERVO_DEFAULTS = {
    "camera_pitch_deg": UNIFIED_PITCH_DEG,
    "stop_dist_m": DEFAULT_STOP_DIST_M,
    "enable_span_aware_stop_dist": False,
    "midnear_capture_depth_m": DEFAULT_MIDNEAR_DEPTH_M,
    "slow_dist_m": 22.0,
    "close_range_m": 13.0,
    "close_speed_mps": 0.7,
    "depth_gate_margin_m": 12.0,
    "v_forward_mps": 2.2,
    "v_down_mps": 2.4,
    "k_yaw": 0.85,
    "yaw_max_rps": 0.45,
    "k_vert": 1.2,
    "allow_climb": True,
    "min_peak": 0.22,
    "max_alt_m": 140.0,
    "depth_guard_m": 2.5,
    "confirm_frames": 3,
    "max_duration_s": 150.0,
    "template_roi": [0.34, 0.46, 0.66, 0.72],
    "part_switch_depth_m": 30.0,
    "part_center_gate": 0.25,
    "part_standoff_depth_margin_m": 2.5,
    "part_standoff_settle_s": 6.0,
}

UNIFIED_SCORING = {
    "part_in_frame_margin": 0.04,
    "part_max_view_angle_deg": 75.0,
    "part_depth_occlusion_tol_m": 2.5,
    "part_clear_max_dist_m": 15.0,
    "part_clear_min_span_px": 100.0,
    "closeup_max_dist_m": 5.5,
    "closeup_legacy_max_view_angle_deg": 105.0,
    "closeup_min_in_frame_fraction": 0.50,
    "closeup_min_supported_fraction": 0.32,
    "closeup_min_supported_pixels": 50,
}


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _outward_from_start(start: dict[str, Any], anchor_xy: np.ndarray) -> np.ndarray:
    pos = np.asarray(start["position_ned"][:2], dtype=float)
    delta = pos - anchor_xy
    norm = float(np.linalg.norm(delta))
    if norm > 1e-3:
        return delta / norm
    yaw_rad = math.radians(float(start.get("yaw_deg", 0.0)))
    # Drone faces anchor, so outward vector from anchor toward drone is opposite to forward.
    return np.array([-math.cos(yaw_rad), -math.sin(yaw_rad)], dtype=float)


def _compute_uniform_start(
    *,
    anchor_ue: np.ndarray,
    outward_xy: np.ndarray,
    altitude_ue_m: float,
    pitch_deg: float,
    ground_z_ue_m: float,
    top_z_ue_m: float,
) -> dict[str, Any]:
    dz = float(altitude_ue_m) - float(anchor_ue[2])
    if dz <= 1.0:
        raise ValueError(
            f"Unified altitude {altitude_ue_m} m is not safely above anchor z={anchor_ue[2]:.2f} m"
        )
    tan_pitch = math.tan(math.radians(-float(pitch_deg)))
    horiz = dz / tan_pitch
    xy = anchor_ue[:2] + horiz * outward_xy
    slant = math.hypot(horiz, dz)
    yaw_deg = math.degrees(math.atan2(-outward_xy[1], -outward_xy[0]))
    return {
        "position_ned": [round(float(xy[0]), 3), round(float(xy[1]), 3), -round(float(altitude_ue_m), 3)],
        "yaw_deg": round(float(yaw_deg), 3),
        "camera_pitch_deg": float(pitch_deg),
        "alt_ue_m": round(float(altitude_ue_m), 3),
        "alt_agl_m": round(float(altitude_ue_m) - float(ground_z_ue_m), 3),
        "clearance_above_top_m": round(float(altitude_ue_m) - float(top_z_ue_m), 3),
        "slant_range_m": round(float(slant), 3),
    }


def _strip_start_metadata(start: dict[str, Any]) -> dict[str, Any]:
    return {
        "position_ned": list(start["position_ned"]),
        "yaw_deg": float(start["yaw_deg"]),
        "camera_pitch_deg": float(start["camera_pitch_deg"]),
    }


def build_unified_configs(
    *,
    out_dir: Path = DEFAULT_OUT,
    harbor_alt_m: float = UNIFIED_ALT_UE_M["harbor"],
    airport_alt_m: float = UNIFIED_ALT_UE_M["airport"],
    pitch_deg: float = UNIFIED_PITCH_DEG,
    stop_dist_m: float = DEFAULT_STOP_DIST_M,
    midnear_depth_m: float = DEFAULT_MIDNEAR_DEPTH_M,
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    surface_samples_dir: Path = DEFAULT_SURFACE_SAMPLES_DIR,
) -> dict[str, Any]:
    if not calibration_path.is_file():
        raise FileNotFoundError(
            f"Missing versioned Task 1 calibration file: {calibration_path}"
        )
    samples_index_path = surface_samples_dir / "index.json"
    if not samples_index_path.is_file():
        raise FileNotFoundError(
            f"Missing versioned Task 1 3D surface sample index: {samples_index_path}"
        )
    calibration_targets = _load(calibration_path).get("targets", {})
    surface_sample_index = _load(samples_index_path).get("targets", {})
    for tid, entry in surface_sample_index.items():
        rel_file = entry.get("file")
        if not rel_file or not (ROOT / rel_file).is_file():
            raise FileNotFoundError(
                f"Missing 3D surface sample file for {tid}: {rel_file}"
            )

    alt_by_scene = {"harbor": float(harbor_alt_m), "airport": float(airport_alt_m)}
    scene_labels = {"harbor": "CoastalHarbor", "airport": "Airport"}
    catalog_by_scene = {
        "harbor": {t["target_id"]: t for t in _load(CATALOGS / "coastal_harbor.json")["targets"]},
        "airport": {t["target_id"]: t for t in _load(CATALOGS / "airport.json")["targets"]},
    }
    roads = {t["target_id"]: t for t in _load(CATALOGS / "airport_runways.json")["targets"]}
    routing = _load(FULL104 / "routing_104.json")

    out_dir.mkdir(parents=True, exist_ok=True)
    task1_files = {
        "harbor": (FULL104 / "harbor_task1_all42.json", out_dir / "harbor_task1_60m_all42.json"),
        "airport": (FULL104 / "airport_task1_all38.json", out_dir / "airport_task1_75m_all38.json"),
    }
    manifest_entries: list[dict[str, Any]] = []
    task1_manifest_by_id: dict[str, dict[str, Any]] = {}

    for scene, (src_path, dst_path) in task1_files.items():
        base_cfg = _load(src_path)
        alt_m = alt_by_scene[scene]
        cat_map = catalog_by_scene[scene]
        updated_targets = []

        for orig in base_cfg["targets"]:
            tid = orig["target_id"]
            cat_row = cat_map[tid]
            center = np.asarray(cat_row["center_m"], dtype=float)
            extent = np.asarray(cat_row["bounds_extent_m"], dtype=float)
            ground_z = float(center[2] - extent[2])
            top_z = float(center[2] + extent[2])

            row = copy.deepcopy(orig)
            cal_row = calibration_targets.get(tid)
            if cal_row is not None and cal_row.get("focus_part_request"):
                row["focus_part_request"] = cal_row["focus_part_request"]

            sample_meta = surface_sample_index.get(tid)
            row["evaluation_gt"].pop("part_surface_samples_ue_m", None)
            if sample_meta is not None and cat_row["severity"] != "D0":
                row["evaluation_gt"]["part_surface_samples_file"] = sample_meta["file"]
            else:
                row["evaluation_gt"].pop("part_surface_samples_file", None)

            part_center = np.asarray(
                row["evaluation_gt"].get("part_center_ue_m") or row["evaluation_gt"]["target_center_ue_m"],
                dtype=float,
            )
            src_starts = (cal_row or row)["starts"]
            direct_anchor = part_center
            occluded_anchor = center
            direct_outward = _outward_from_start(src_starts["direct"], direct_anchor[:2])
            occluded_outward = (
                _outward_from_start(src_starts["occluded"], occluded_anchor[:2])
                if "occluded" in src_starts else -direct_outward
            )

            full_starts = {
                "direct": _compute_uniform_start(
                    anchor_ue=direct_anchor,
                    outward_xy=direct_outward,
                    altitude_ue_m=alt_m,
                    pitch_deg=pitch_deg,
                    ground_z_ue_m=ground_z,
                    top_z_ue_m=top_z,
                ),
                "occluded": _compute_uniform_start(
                    anchor_ue=occluded_anchor,
                    outward_xy=occluded_outward,
                    altitude_ue_m=alt_m,
                    pitch_deg=pitch_deg,
                    ground_z_ue_m=ground_z,
                    top_z_ue_m=top_z,
                ),
            }
            row["starts"] = {k: _strip_start_metadata(v) for k, v in full_starts.items()}
            if cat_row["severity"] == "D0":
                row["evaluation_gt"]["part_scoring_available"] = False
            row["stop_dist_m"] = float(stop_dist_m)
            row["enable_span_aware_stop_dist"] = False
            row["min_alt_m"] = round(max(3.0, ground_z + 2.5), 2)
            row["max_alt_m"] = round(max(140.0, alt_m + 20.0), 2)
            updated_targets.append(row)

            task1_manifest_by_id[tid] = {
                "target_id": tid,
                "neutral_id": row["neutral_id"],
                "scene": scene_labels[scene],
                "task": 1,
                "category": cat_row["category"],
                "severity_gt": cat_row["severity"],
                "ground_z_ue_m": round(ground_z, 3),
                "top_z_ue_m": round(top_z, 3),
                "has_3d_surface_samples": bool(
                    row["evaluation_gt"].get("part_surface_samples_ue_m")
                    or row["evaluation_gt"].get("part_surface_samples_file")
                ),
                "mission_config": str(dst_path.relative_to(ROOT)) if dst_path.is_relative_to(ROOT) else str(dst_path),
                "high_alt_views": full_starts,
            }

        mission_cfg = {
            **base_cfg,
            "mission_name": dst_path.stem,
            "scene_name": scene_labels[scene],
            "unified_altitude_protocol": {
                "cruise_alt_ue_m": alt_m,
                "camera_pitch_deg": pitch_deg,
                "stop_dist_m": float(stop_dist_m),
                "midrange_reselect_depth_m": 30.0,
                "midnear_capture_depth_m": float(midnear_depth_m),
            },
            "budget": {**UNIFIED_BUDGET, "target_stop_dist_m": float(stop_dist_m)},
            "servo_defaults": {
                **UNIFIED_SERVO_DEFAULTS,
                "camera_pitch_deg": float(pitch_deg),
                "stop_dist_m": float(stop_dist_m),
                "midnear_capture_depth_m": float(midnear_depth_m),
            },
            "scoring": dict(UNIFIED_SCORING),
            "targets": updated_targets,
        }
        dst_path.write_text(json.dumps(mission_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Assemble complete 104-target collection manifest across Task 1, Task 2, and Task 3.
    for route in routing["targets"]:
        tid = route["target_id"]
        scene = route["scene"]
        task = int(route["task"])
        alt_m = alt_by_scene[scene]
        if task == 1:
            manifest_entries.append(task1_manifest_by_id[tid])
            continue

        if tid in roads:
            road = roads[tid]
            origin = np.asarray(road["origin_ue_m"], dtype=float)
            axis_xy = np.asarray(road["axis_ue_xy"], dtype=float)
            axis_xy = axis_xy / max(float(np.linalg.norm(axis_xy)), 1e-9)
            side_xy = np.asarray(road["side_ue_xy"], dtype=float)
            side_xy = side_xy / max(float(np.linalg.norm(side_xy)), 1e-9)
            focus = np.asarray(road.get("focus_ue_m") or (origin + np.array([*(0.5 * road["length_m"] * axis_xy), 0.0])), dtype=float)
            ground_z = float(origin[2])
            top_z = ground_z
            full_starts = {
                "direct": _compute_uniform_start(
                    anchor_ue=focus, outward_xy=-axis_xy, altitude_ue_m=alt_m,
                    pitch_deg=pitch_deg, ground_z_ue_m=ground_z, top_z_ue_m=top_z,
                ),
                "occluded": _compute_uniform_start(
                    anchor_ue=focus, outward_xy=side_xy, altitude_ue_m=alt_m,
                    pitch_deg=pitch_deg, ground_z_ue_m=ground_z, top_z_ue_m=top_z,
                ),
            }
            manifest_entries.append({
                "target_id": tid,
                "neutral_id": tid,
                "scene": scene_labels[scene],
                "task": task,
                "category": road["category"],
                "severity_gt": road["severity"],
                "ground_z_ue_m": round(ground_z, 3),
                "top_z_ue_m": round(top_z, 3),
                "has_3d_surface_samples": False,
                "mission_config": route["config"],
                "high_alt_views": full_starts,
            })
        else:
            cat_row = catalog_by_scene[scene][tid]
            center = np.asarray(cat_row["center_m"], dtype=float)
            extent = np.asarray(cat_row["bounds_extent_m"], dtype=float)
            ground_z = float(center[2] - extent[2])
            top_z = float(center[2] + extent[2])
            anchor = np.array([center[0], center[1], top_z], dtype=float)
            full_starts = {
                "direct": _compute_uniform_start(
                    anchor_ue=anchor, outward_xy=np.array([1.0, 0.0]), altitude_ue_m=alt_m,
                    pitch_deg=pitch_deg, ground_z_ue_m=ground_z, top_z_ue_m=top_z,
                ),
                "occluded": _compute_uniform_start(
                    anchor_ue=anchor, outward_xy=np.array([-1.0, 0.0]), altitude_ue_m=alt_m,
                    pitch_deg=pitch_deg, ground_z_ue_m=ground_z, top_z_ue_m=top_z,
                ),
            }
            manifest_entries.append({
                "target_id": tid,
                "neutral_id": tid,
                "scene": scene_labels[scene],
                "task": task,
                "category": cat_row["category"],
                "severity_gt": cat_row["severity"],
                "ground_z_ue_m": round(ground_z, 3),
                "top_z_ue_m": round(top_z, 3),
                "has_3d_surface_samples": False,
                "mission_config": route["config"],
                "high_alt_views": full_starts,
            })

    if len(manifest_entries) != 104:
        raise ValueError(f"Expected 104 manifest targets, got {len(manifest_entries)}")

    min_clearance = min(
        v["clearance_above_top_m"] for e in manifest_entries for v in e["high_alt_views"].values()
    )
    manifest = {
        "protocol": {
            "name": "unified_60_75_oblique45_close5m",
            "harbor_alt_ue_m": float(harbor_alt_m),
            "airport_alt_ue_m": float(airport_alt_m),
            "camera_pitch_deg": float(pitch_deg),
            "collection_stages": {
                "far": "Unified scene cruise altitude (Harbor 60 m / Airport 75 m, -45 deg)",
                "midrange": "30.0 m hover triage and damage part localization",
                "midnear": f"{midnear_depth_m:.1f} m in-flight overview capture (non-blocking)",
                "close_5m": f"{stop_dist_m:.1f} m terminal close-up capture (<= 5 m)",
            },
        },
        "summary": {
            "total_targets": len(manifest_entries),
            "by_scene": dict(Counter(e["scene"] for e in manifest_entries)),
            "by_task": dict(Counter(str(e["task"]) for e in manifest_entries)),
            "by_severity": dict(Counter(e["severity_gt"] for e in manifest_entries)),
            "min_clearance_above_target_top_m": round(min_clearance, 3),
            "with_3d_surface_samples": sum(1 for e in manifest_entries if e["has_3d_surface_samples"]),
        },
        "targets": manifest_entries,
    }
    (out_dir / "collection_manifest_104.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--harbor-alt-m", type=float, default=UNIFIED_ALT_UE_M["harbor"])
    p.add_argument("--airport-alt-m", type=float, default=UNIFIED_ALT_UE_M["airport"])
    p.add_argument("--pitch-deg", type=float, default=UNIFIED_PITCH_DEG)
    p.add_argument("--stop-dist-m", type=float, default=DEFAULT_STOP_DIST_M)
    p.add_argument("--midnear-depth-m", type=float, default=DEFAULT_MIDNEAR_DEPTH_M)
    p.add_argument("--calibration-path", type=Path, default=DEFAULT_CALIBRATION_PATH)
    p.add_argument("--surface-samples-dir", type=Path, default=DEFAULT_SURFACE_SAMPLES_DIR)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = build_unified_configs(
        out_dir=args.out,
        harbor_alt_m=args.harbor_alt_m,
        airport_alt_m=args.airport_alt_m,
        pitch_deg=args.pitch_deg,
        stop_dist_m=args.stop_dist_m,
        midnear_depth_m=args.midnear_depth_m,
        calibration_path=args.calibration_path,
        surface_samples_dir=args.surface_samples_dir,
    )
    print(json.dumps(manifest["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
