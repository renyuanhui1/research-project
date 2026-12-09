"""Build the three inspection task rosters from the frozen 104-target catalogs."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MISSIONS = ROOT / "configs/missions"
OUTPUT = MISSIONS / "full104"
CATALOGS = ROOT / "data/metadata/scene_targets"
MANIFEST = ROOT / "runs/captures/20261204-frozen104-airsim/manifest.json"
SCENES = {"harbor": "coastal_harbor", "airport": "airport"}
TASK2_HARBOR = {"Building_098", "Building_095"}
ROADS = {
    "RUNWAY-14L-32R": "airport_road_runway_d2",
    "RUNWAY-14R-32L": "airport_road_runway_d0",
    "RUNWAY-06-24": "airport_road_runway_d1",
    "ROAD-TAXI-01": "airport_road_taxi_d2",
    "ROAD-TAXI-02": "airport_road_taxi_d1",
    "ROAD-TAXI-03": "airport_road_taxi_d0",
}
CLASS_HINTS = {
    "building": "建筑", "vehicle": "车辆", "vessel": "船只", "aircraft": "飞机", "tower": "塔台",
}
FOCUS_PARTS = {
    "building": "近侧外墙", "vehicle": "近侧车身", "vessel": "近侧船舷", "aircraft": "近侧机身", "tower": "近侧塔身",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def part_target(target, captures, roi, neutral_id):
    center = np.asarray(target["center_m"], dtype=float)
    extent = np.asarray(target["bounds_extent_m"], dtype=float)
    selected = captures["r2"]
    part = None
    for view in (captures["r2"], captures["r1"]):
        eye = np.asarray(view["camera_pose_ned"]["position_m"]) * [1, 1, -1]
        ray = eye - center
        hit = ray * (1.0 - view["center_depth_m"] / view["target_range_m"])
        if np.all(np.abs(hit) <= extent + 0.25) and np.linalg.norm(ray[:2]) > 0.1:
            selected = view
            part = center + hit
            break

    eye = np.asarray(selected["camera_pose_ned"]["position_m"])
    direction = eye[:2] - center[:2]
    direction /= np.linalg.norm(direction)
    if part is None:
        side_offset = np.min(extent[:2] / np.maximum(np.abs(direction), 1e-9))
        part = center + [*(direction * side_offset), 0.0]

    size = float(max(extent[:2]))
    pitch = math.radians(30.0)
    distance = max(18.0, 1.45 * size + 8.0)
    altitude = max(part[2] + distance * math.sin(pitch), 10.0, center[2] + extent[2] + 2.5)
    horizontal = (altitude - part[2]) / math.tan(pitch)
    starts = {}
    for name, sign in (("direct", 1), ("occluded", -1)):
        outward = sign * direction
        anchor = part if sign == 1 else center
        xy = anchor[:2] + horizontal * outward
        starts[name] = {
            "position_ned": [*np.round(xy, 3).tolist(), -round(float(altitude), 3)],
            "yaw_deg": round(math.degrees(math.atan2(-outward[1], -outward[0])), 3),
            "camera_pitch_deg": -30.0,
        }

    category = target["category"]
    focus = FOCUS_PARTS[category]
    return {
        "target_id": target["target_id"], "neutral_id": neutral_id, "category": category,
        "target_class_hint": CLASS_HINTS[category], "focus_part_request": f"检查{focus}及相邻可见构件",
        "min_alt_m": round(max(1.2, float(center[2] - extent[2]) + 2.5), 2),
        "stop_dist_m": round(max(5.5, min(12.0, 0.55 * size + 4.5)), 2),
        "template_roi": roi,
        "evaluation_gt": {
            "target_center_ue_m": center.tolist(), "part_center_ue_m": np.round(part, 3).tolist(),
            "part_normal_ue": [*np.round(direction, 6).tolist(), 0.0],
            "part_radius_m": round(max(0.5, 0.5 * min(extent[:2])), 2),
            "part_name_cn": focus, "damage_gt": "intact" if target["severity"] == "D0" else "damaged",
            "severity_gt": target["severity"],
        },
        "starts": starts,
    }


def hangar_target(target):
    cx, cy, cz = target["center_m"]
    ez = target["bounds_extent_m"][2]
    roof_z = cz + ez
    return {
        "target_id": target["target_id"], "neutral_id": target["target_id"],
        "severity": target["severity"], "expected_roof_state": "intact" if target["severity"] == "D0" else "breach",
        "start_hover_ned": [cx, cy, -(roof_z + 22.0)], "start_yaw_deg": 0.0,
        "target_interior_alt_ue_m": round(max(4.0, cz - ez + 5.0), 2), "exit_alt_ue_m": round(roof_z + 18.0, 2),
    }


def intact_road(target, mission_name, template):
    length = target["length_m"]
    return {
        **template, "mission_name": mission_name,
        "target_id": target["target_id"], "neutral_id": target["target_id"],
        "line_spec": {
            **template["line_spec"], "building_origin_ue_m": target["origin_ue_m"],
            "axis_x_ue": [*target["axis_ue_xy"], 0], "axis_y_ue": [*target["side_ue_xy"], 0],
            "s_max_m": length, "description": f"{target['target_id']} {length}m (D0)",
        },
        "evaluation_gt": {
            "segments": [{"state": "intact", "s_start_m": 0.0, "s_end_m": length}], "damage_intervals_m": [],
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--task1-config-dir", type=Path,
                        help="Directory containing Task 1 missions generated by damage_geometry_template.")
    args = parser.parse_args(argv)
    catalogs = {scene: load(CATALOGS / f"{name}.json")["targets"] for scene, name in SCENES.items()}
    roads = load(CATALOGS / "airport_runways.json")["targets"]
    target_ids = [t["target_id"] for t in [*catalogs["harbor"], *catalogs["airport"], *roads]]
    captures = load(args.manifest)
    views = {(row["target_id"], row["round"]): row for row in captures}
    if len(target_ids) != 104 or len(set(target_ids)) != 104 or len(captures) != 208 or set(views) != {
        (target_id, round_id) for target_id in target_ids for round_id in ("r1", "r2")
    }:
        raise ValueError("Expected 104 unique catalog targets with one r1 and one r2 capture each")

    part_pilot = load(MISSIONS / "coastal_harbor_part_recheck.json")
    heldout = load(MISSIONS / "coastal_harbor_part_recheck_heldout.json")
    validated = {t["target_id"]: t for t in [*part_pilot["targets"], *heldout["targets"]]}
    indoor_pilot = load(MISSIONS / "coastal_harbor_indoor_entry.json")
    indoor_harbor = {t["target_id"]: t for t in indoor_pilot["targets"]}
    generated = {}
    routing = []

    def add_route(scene, target, task, config_path):
        routing.append({
            "target_id": target["target_id"], "scene": scene, "category": target["category"],
            "severity": target["severity"], "task": task, "config": str(config_path.relative_to(ROOT)),
        })

    for scene, targets in catalogs.items():
        part_name = {"harbor": "harbor_task1_all42", "airport": "airport_task1_all38"}[scene]
        indoor_name = {"harbor": "harbor_task2_all2", "airport": "airport_task2_all15"}[scene]
        part_rows, indoor_rows = [], []
        for target in targets:
            tid = target["target_id"]
            if scene == "harbor" and tid == "Building_100":
                add_route(scene, target, 3, MISSIONS / "coastal_harbor_line_d2_warehouse_100.json")
            elif tid in TASK2_HARBOR or target["category"] == "hangar":
                indoor_rows.append(indoor_harbor[tid] if scene == "harbor" else hangar_target(target))
                add_route(scene, target, 2, OUTPUT / f"{indoor_name}.json")
            else:
                row = validated.get(tid)
                if row is None:
                    row = part_target(
                        target, {r: views[tid, r] for r in ("r1", "r2")},
                        part_pilot["servo_defaults"]["template_roi"], f"{scene.upper()}-T1-{len(part_rows) + 1:02d}",
                    )
                part_rows.append(row)
                add_route(scene, target, 1, OUTPUT / f"{part_name}.json")

        if args.task1_config_dir is not None:
            prepared = load(args.task1_config_dir / f"{part_name}.json")["targets"]
            prepared_ids = [row["target_id"] for row in prepared]
            if prepared_ids != [row["target_id"] for row in part_rows] or any(
                "inspection_reference" not in row for row in prepared
            ):
                raise ValueError(f"Prepared Task 1 configuration does not match the {scene} roster")
            part_rows = prepared

        scene_config = f"configs/simulation/scene_{SCENES[scene]}.jsonc"
        servo_defaults = dict(part_pilot["servo_defaults"])
        if args.task1_config_dir is not None:
            servo_defaults["part_switch_depth_m"] = 16.0
        highest_start = max(-start["position_ned"][2] for row in part_rows for start in row["starts"].values())
        servo_defaults["max_alt_m"] = max(servo_defaults["max_alt_m"], math.ceil(highest_start + 2.0))
        max_init_dist = max(
            math.dist(
                np.asarray(row["starts"]["direct"]["position_ned"]) * [1, 1, -1],
                row["evaluation_gt"]["part_center_ue_m"] or row["evaluation_gt"]["target_center_ue_m"],
            )
            for row in part_rows
        )
        servo_defaults["max_duration_s"] = max(
            float(servo_defaults["max_duration_s"]), float(math.ceil(max_init_dist / 1.1 + 15.0))
        )
        budget = dict(part_pilot["budget"])
        budget["max_duration_s"] = max(float(budget["max_duration_s"]), servo_defaults["max_duration_s"] + 35.0)
        generated[part_name] = {
            **part_pilot, "mission_name": part_name, "scene_config": scene_config,
            "servo_defaults": servo_defaults, "budget": budget, "targets": part_rows,
        }

        entry_defaults = dict(indoor_pilot["entry_defaults"])
        max_drop = max(
            -float(row["start_hover_ned"][2])
            - float(row.get("target_interior_alt_ue_m", entry_defaults["target_interior_alt_ue_m"]))
            for row in indoor_rows
        )
        entry_defaults["max_duration_s"] = max(
            float(entry_defaults["max_duration_s"]),
            float(math.ceil(max_drop / float(entry_defaults["descend_mps"]) + 35.0)),
        )
        generated[indoor_name] = {
            **indoor_pilot, "mission_name": indoor_name, "scene_config": scene_config,
            "entry_defaults": entry_defaults, "targets": indoor_rows,
        }

    road_template = load(MISSIONS / "airport_road_runway_d1.json")
    for target in roads:
        name = ROADS[target["target_id"]]
        if target["severity"] == "D0":
            generated[name] = intact_road(target, name, road_template)
        add_route("airport", target, 3, (OUTPUT if name in generated else MISSIONS) / f"{name}.json")

    counts = Counter((row["scene"], row["task"]) for row in routing)
    if counts != {("harbor", 1): 42, ("airport", 1): 38, ("harbor", 2): 2, ("airport", 2): 15,
                  ("harbor", 3): 1, ("airport", 3): 6} or Counter(row["target_id"] for row in routing) != Counter(target_ids):
        raise ValueError(f"Unexpected task routing: {counts}")
    generated["routing_104"] = {"task_counts": dict(Counter(row["task"] for row in routing)), "targets": routing}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, config in generated.items():
        (OUTPUT / f"{name}.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Generated 104 routes: Task 1 = 80, Task 2 = 17, Task 3 = 7")


if __name__ == "__main__":
    main()
