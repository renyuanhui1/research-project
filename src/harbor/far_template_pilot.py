"""Freeze live far RGB-D and prepare paired Task 1 damage template missions."""

import argparse
import asyncio
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from common.paths import CONFIGS, project_path
from harbor import part_recheck as recheck


PITCH_DEG = -35.0
ADDRESS = "172.21.192.1"
MISSIONS = {
    "harbor": ("harbor_task1_all42.json", {"Building_112": (78.0, 8.0), "Vessel_037": (50.0, 6.0)}),
    "airport": ("airport_task1_all38.json", {"06-aircraft-b-folded-wing": (78.0, 8.0), "Aircraft_017": (78.0, 8.0)}),
}
ARMS = ("3d_geom", "gpt_blind")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def mission(scene):
    name, targets = MISSIONS[scene]
    cfg = read(CONFIGS / "missions" / "full104" / name)
    rows = {row["target_id"]: row for row in cfg["targets"]}
    cfg["targets"] = [rows[tid] for tid in targets]
    return cfg


def start_pose(row, slant, yaw_offset_deg=0.0):
    aim = recheck.ue_to_ned(row["evaluation_gt"]["part_center_ue_m"])
    yaw = row["starts"]["direct"]["yaw_deg"] + yaw_offset_deg
    pitch = math.radians(-PITCH_DEG)
    direction = np.array([math.cos(pitch) * math.cos(math.radians(yaw)),
                          math.cos(pitch) * math.sin(math.radians(yaw)), math.sin(pitch)])
    drone = aim - slant * direction - [0.0, 0.0, 0.3]
    return {"position_ned": drone.tolist(), "yaw_deg": yaw, "camera_pitch_deg": PITCH_DEG}


def inspection_min_alt_m(row, target_top_z):
    # Tower approaches follow the shaft, so reserve clearance above the apron.
    clearance_alt_m = 5.0 if row["category"] == "tower" else float(target_top_z) + 0.75
    return max(float(row["min_alt_m"]), clearance_alt_m)


def prepare(scene, out, geometry_summary):
    # Keep geometry imports and file reads downstream of the recorded RGB decisions.
    from harbor import damage_geometry_template as geom

    cfg = mission(scene)
    blind = read(out / "blind_box_provenance.json")["targets"]
    catalog = read(geom.CATALOGS / f"{geom.SCENES[scene]}.json")
    catalog = {row["target_id"]: row for row in catalog["targets"]}
    history = {row["target_id"]: row for row in read(geometry_summary)["targets"] if row["scene"] == scene}
    targets = {arm: [] for arm in ARMS}
    with tempfile.TemporaryDirectory() as tmp:
        reader = Path(tmp) / "read_fbx_triangles"
        subprocess.run(["c++", "-O2", "-std=c++17", str(Path(geom.__file__).with_name("read_fbx_triangles.cpp")),
                        "-lassimp", "-o", str(reader)], check=True)
        for row in cfg["targets"]:
            tid = row["target_id"]
            folder = out / scene / "locked_round1" / tid
            frozen = read(folder / "capture.json")
            cap = frozen["capture"]
            labels = blind[tid]
            image_path, depth_path = Path(cap["jpg_path"]), Path(cap["npz_path"])
            if (sha(image_path) != frozen["rgb_sha256"] or sha(depth_path) != frozen["depth_sha256"]
                    or labels["rgb_sha256"] != frozen["rgb_sha256"] or not labels["unobstructed_los_rgb"]):
                raise ValueError(f"{tid}: accepted blind annotation does not match the locked RGB-D")
            if datetime.fromisoformat(labels["locked_at"]) < datetime.fromisoformat(frozen["captured_at"]):
                raise ValueError(f"{tid}: annotation predates capture")
            w, h = cfg["rgb_resolution"]
            camera = geom.Capture("round1_far", image_path, depth_path, np.asarray(cap["cam_pos_ned"]),
                                  recheck.quat_wxyz_to_rot(*cap["cam_rot_wxyz"]), w, h, cfg["camera_fov_deg"])
            old = history[tid]
            alignment = old["alignment"]
            placement = geom.Placement(np.array(alignment["origin_ue_m"]), np.array(alignment["rotation_local_to_ue"]),
                                       np.array(alignment["scale"]), alignment["source"], alignment["bbox_error"])
            intact, current = [geom.read_triangles(reader, filename) for filename in old["fbx"]]
            registration = old.get("intact_registration")
            if registration is not None:
                intact = intact * np.asarray(registration["scale"]) + np.asarray(registration["translation_m"])
            intact_scene, current_scene = geom.ray_scene(intact), geom.ray_scene(current)
            threshold = old["surface_difference"]["threshold_local_m"]
            changed = geom.difference_samples(intact, current, intact_scene, current_scene, threshold)
            points, mesh_region = geom.region_from_difference(changed, placement, geom.bbox(current),
                                                               geom.opening_evidence(catalog[tid]),
                                                               include_visibility_samples=True)
            surface_samples = mesh_region.pop("part_surface_samples_ue_m")
            bounds = geom.catalog_bounds(catalog[tid])
            projection = geom.project_reference(camera, bounds, points)
            roi_3d = projection["part"]
            roi_blind, whole_roi = labels["roi_norm"], labels["whole_target_roi_norm"]
            supported = roi_3d is not None and projection["in_frame_fraction"] >= 0.90 and projection["visible_fraction"] >= 0.32
            record = {
                "target_id": tid, "computed_at": datetime.now().astimezone().isoformat(),
                "blind_locked_at": labels["locked_at"], "blind_provenance": str(out / "blind_box_provenance.json"),
                "rgb_sha256": frozen["rgb_sha256"], "depth_sha256": frozen["depth_sha256"],
                "camera_pos_ned": cap["cam_pos_ned"], "camera_rot_wxyz": cap["cam_rot_wxyz"],
                "projection_succeeded": supported, "projection": projection,
                "whole_target_roi_norm": whole_roi, "gpt_roi_norm": roi_blind,
                "box_overlap": geom.overlap_metrics(roi_blind, roi_3d, w, h) if roi_3d else None,
                "fbx_paths": old["fbx"], "placement_source": str(geometry_summary), "alignment": alignment,
                "intact_registration": registration,
                "mesh_region": mesh_region, "changed_samples": [len(side[0]) for side in changed],
                "scoring_surface_sample_counts": {kind: len(samples) for kind, samples in surface_samples.items()},
                "difference_threshold_local_m": threshold, "top_alt_m": float(bounds[1, 2]),
            }
            write(folder / "projection.json", record)
            if not supported:
                raise RuntimeError(f"{tid}: insufficient live projection coverage; details in {folder / 'projection.json'}")
            for arm, roi in (("3d_geom", roi_3d), ("gpt_blind", roi_blind)):
                targets[arm].append({
                    **row, "starts": {"direct": frozen["start"]}, "stop_dist_m": MISSIONS[scene][1][tid][1],
                    "evaluation_gt": {**row["evaluation_gt"], "part_surface_samples_ue_m": surface_samples},
                    "min_alt_m": inspection_min_alt_m(row, bounds[1, 2]),
                    "inspection_reference": {"image": str(image_path), "view": "locked_round1", "kind": "damage_part",
                                             "part_roi": roi, "whole_roi": whole_roi},
                })
            print(f"{tid}: live projection succeeded, {record['box_overlap']}", flush=True)

    cfg["budget"]["max_duration_s"] = 200.0
    cfg["servo_defaults"].update(camera_pitch_deg=PITCH_DEG, max_alt_m=100.0, max_duration_s=150.0,
                                 allow_climb=True, part_switch_depth_m=30.0, confirm_frames=3,
                                 part_center_gate=0.25, part_standoff_depth_margin_m=2.5, part_standoff_settle_s=6.0)
    for arm in ARMS:
        write(out / scene / f"{arm}_mission.json", {**cfg, "targets": targets[arm]})


async def capture(scene, out, address, selected=None, slant_override=None, yaw_offset_deg=0.0):
    from common.godot_sim import GodotDrone as Drone, GodotSimClient as ProjectAirSimClient, GodotWorld as World

    cfg = mission(scene)
    client = ProjectAirSimClient(address)
    try:
        client.connect()
        client.socket_services.recv_timeout = 60000
        world = World.__new__(World)
        world.client, world.sim_instance_idx = client, -1
        world.load_scene(recheck._load_runtime_scene(project_path(cfg["scene_config"])), delay_after_load_sec=2)
        world.set_wind_velocity(0.0, 0.0, 0.0)
        drone = Drone(client, world, cfg["drone_id"])
        drone.enable_api_control()
        drone.arm()
        await recheck._await_task(lambda cb: drone.takeoff_async(timeout_sec=20, callback=cb), timeout_s=28.0)
        for row in cfg["targets"]:
            tid = row["target_id"]
            if selected and tid != selected:
                continue
            slant = slant_override or MISSIONS[scene][1][tid][0]
            start = start_pose(row, slant, yaw_offset_deg)
            folder = out / scene / "locked_round1" / tid
            if (folder / "capture.json").exists():
                raise FileExistsError(folder / "capture.json")
            staged = await recheck._stage_drone_at_start(
                drone, start["position_ned"], start["yaw_deg"], PITCH_DEG, precise=True)
            cap = recheck._capture_rgbd(drone, cfg["camera_id"], folder / "round1_far")
            if cap["time_stamp_rgb"] != cap["time_stamp_depth"] or recheck._needs_sim_reset(cap, start["position_ned"]):
                raise RuntimeError(f"{tid}: Round-1 RGB-D timestamps or camera pose did not match")
            np.savez_compressed(cap["npz_path"], depth_m=cap["depth_arr"])
            img = cv2.imread(cap["jpg_path"])
            h, w = img.shape[:2]
            x, y = round(0.35 * w), round(0.30 * h)
            x2, y2 = w - x, h - y
            zoom = cv2.resize(img[y:y2, x:x2], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            zoom_path = folder / "rgb_center_zoom.jpg"
            if not cv2.imwrite(str(zoom_path), zoom):
                raise OSError(zoom_path)
            write(folder / "capture.json", {
                "start": start, "staged": staged, "slant_m": slant, "direct_yaw_offset_deg": yaw_offset_deg,
                "capture": recheck._strip_runtime_arrays(cap), "rgb_sha256": sha(Path(cap["jpg_path"])),
                "depth_sha256": sha(Path(cap["npz_path"])), "zoom_path": str(zoom_path),
                "zoom_bounds_xyxy_px": [x, y, x2, y2], "captured_at": datetime.now().astimezone().isoformat(),
            })
            print(f"{tid}: saved synchronized RGB-D and RGB-only center zoom", flush=True)
    finally:
        client.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("capture", "prepare"))
    parser.add_argument("scene", choices=MISSIONS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--address", default=ADDRESS)
    parser.add_argument("--target")
    parser.add_argument("--slant-m", type=float)
    parser.add_argument("--yaw-offset-deg", type=float, default=0.0)
    parser.add_argument("--geometry-summary", type=Path)
    args = parser.parse_args()
    if args.operation == "capture":
        asyncio.run(capture(args.scene, args.out.resolve(), args.address, args.target, args.slant_m, args.yaw_offset_deg))
    elif args.geometry_summary is None:
        parser.error("prepare requires --geometry-summary")
    else:
        prepare(args.scene, args.out.resolve(), args.geometry_summary.resolve())


if __name__ == "__main__":
    main()
