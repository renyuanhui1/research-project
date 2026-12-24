"""Capture the frozen harbor and airport evaluation targets with ProjectAirSim."""

import argparse
from contextlib import contextmanager
from itertools import product
import json
import logging
from pathlib import Path
import socket
import subprocess
import sys
import time

import commentjson
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from common.godot_sim import GodotDrone as Drone, GodotSimClient as ProjectAirSimClient, GodotWorld as World, Pose, Quaternion, Vector3
from capture.collect_part_views import decode_rpc_depth
from common.sensors import decode_image

EDITOR = r"D:\Program Files\Epic Games\UE_5.2\Engine\Binaries\Win64\UnrealEditor.exe"
PROJECT = r"D:\Program Files\Epic Games\Project_5.2\project_520\project_520.uproject"
MOUSE_INPUT_OVERRIDES = (
    "-ini:Input:[/Script/Engine.InputSettings]:bCaptureMouseOnLaunch=False,"
    "[/Script/Engine.InputSettings]:DefaultViewportMouseCaptureMode=NoCapture,"
    "[/Script/Engine.InputSettings]:DefaultViewportMouseLockMode=DoNotLock"
)
SCENES = {
    "harbor": ("CoastalHarbor", "scene_coastal_harbor.jsonc", ("coastal_harbor",)),
    "airport": ("Airport", "scene_airport.jsonc", ("airport", "airport_runways")),
}
VIEWS = {
    "r1": ("overhead_30m", "overhead_45m", "overview", "collect30", "collect45"),
    "r2": ("near", "detail"),
}
SIZE = np.array([1920, 1080])
FOCAL = SIZE[0] / 2  # 90° horizontal field of view
SIGNS = np.array(list(product((-1, 1), repeat=3)))
AXES = "xyz"


class UnusableView(RuntimeError):
    pass


def powershell(command):
    return subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         "$ErrorActionPreference = 'Stop'; " + command], text=True, timeout=55,
    ).strip()


def start_unreal_game(map_name):
    pid = int(powershell(
        "if (Get-Process UnrealEditor,UnrealEditor-Cmd -ErrorAction SilentlyContinue) "
        "{ throw 'An Unreal Editor process is already running' }; "
        f"(Start-Process -FilePath '{EDITOR}' -ArgumentList "
        f"'\"{PROJECT}\" /Game/{map_name}/Maps/{map_name} "
        f"-game -Windowed -ResX=1280 -ResY=720 {MOUSE_INPUT_OVERRIDES}' -PassThru).Id"
    ))
    print(f"Started {map_name} (Windows PID {pid})", flush=True)
    return pid


@contextmanager
def unreal_game(map_name, address):
    pid = start_unreal_game(map_name)
    try:
        deadline = time.monotonic() + 150
        for port in (8989, 8990):
            while True:
                try:
                    with socket.create_connection((address, port), timeout=1):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.5)
        yield
    finally:
        powershell(
            f"$ue = Get-Process -Id {pid} -ErrorAction SilentlyContinue; "
            "if ($ue) { if (!$ue.CloseMainWindow()) { throw 'CloseMainWindow failed' }; "
            "if (!$ue.WaitForExit(45000)) { throw 'Unreal did not exit within 45 seconds' } }; "
            "if (Get-Process UnrealEditor,UnrealEditor-Cmd -ErrorAction SilentlyContinue) "
            "{ throw 'Unreal Editor processes remain' }"
        )
        print(f"Closed {map_name}; no Unreal Editor processes remain", flush=True)


def ned(ue):
    return np.asarray(ue, dtype=float) * [1, 1, -1]


def camera_scene(config):
    config_dir = ROOT / "configs/simulation"
    with (config_dir / config).open(encoding="utf-8") as file:
        cfg = commentjson.load(file)
    actor = cfg["actors"][0]
    with (config_dir / actor["robot-config"]).open(encoding="utf-8") as file:
        robot = commentjson.load(file)
    camera = next(sensor for sensor in robot["sensors"] if sensor["id"] == "FrontCamera")
    camera["origin"] = {"xyz": "0 0 0", "rpy-deg": "0 0 0"}
    camera["capture-interval"] = 0.05
    camera["capture-settings"] = [
        setting for setting in camera["capture-settings"] if setting["image-type"] in (0, 2)
    ]
    for setting in camera["capture-settings"]:
        setting["capture-enabled"] = True
        setting["streaming-enabled"] = False
    actor["robot-config"] = {
        "physics-type": "non-physics",
        "links": [{"name": "Frame", "collision": {"enabled": False}}],
        "sensors": [camera],
    }
    return cfg


def facing(direction):
    """Rotation from camera axes (forward, right, down) to world NED."""
    x, y, z = -direction
    yaw = np.arctan2(y, x)
    pitch = np.arctan2(-z, np.hypot(x, y))
    return Rotation.from_euler("ZY", [yaw, pitch])


def project(camera_points):
    return (SIZE - 1) / 2 + FOCAL * camera_points[:, 1:] / camera_points[:, :1]


def framing_distance(extent, direction, round_id):
    corners = facing(direction).inv().apply(SIGNS * extent)
    fraction = 0.30 if round_id == "r1" else 0.55
    low, high = -corners[:, 0].min(), 8 * np.linalg.norm(extent) + 10
    for _ in range(24):
        distance = (low + high) / 2
        pixels = project(corners + [distance, 0, 0])
        clearance = np.linalg.norm(np.maximum(abs(distance * direction) - extent, 0))
        fits = (np.ptp(pixels[:, 0]) <= fraction * SIZE[0]
                and np.all(abs(pixels[:, 1] - (SIZE[1] - 1) / 2) <= 0.44 * SIZE[1])
                and clearance >= (3.8 if round_id == "r2" else 0))
        if fits:
            high = distance
        else:
            low = distance
    return high


def sightline_clear(position, center, extent, boxes):
    """Reject viewing rays intercepted by another frozen target before this box."""
    ray = position - center
    with np.errstate(divide="ignore", invalid="ignore"):
        target_front = np.min(extent / np.maximum(abs(ray), 1e-12))
        # Keep the slab calculation defined for exactly axis-aligned rays.
        divisor = np.where(abs(ray) < 1e-12, 1e-12, ray)
        slab = (boxes - center) / divisor
    entry = slab.min(axis=1).max(axis=1)
    exit_ = slab.max(axis=1).min(axis=1)
    return not np.any(np.minimum(exit_, 1) > np.maximum(entry, target_front))


def camera_station(target, round_id, center, extent, other_boxes):
    views = target.get("observation_views", {})
    preferred = [ned(views[key]["eye_m"]) - ned(views[key]["aim_m"])
                 for key in VIEWS[round_id] if key in views]
    slope = 3.5 if round_id == "r1" else 1.2
    bearings = np.deg2rad([45, 135, 225, 315, 0, 90, 180, 270])
    directions = preferred + [np.array([np.cos(a), np.sin(a), -slope]) for a in bearings]
    if extent is None:
        scale = 0.65 if round_id == "r1" else 0.45
        axis = scale * np.asarray(target["axis_ue_xy"])
        directions[:0] = [np.array([*axis, -1.0]), np.array([*-axis, -1.0])]
    target_extent = np.zeros(3) if extent is None else extent
    for direction in directions:
        direction = direction / np.linalg.norm(direction)
        if extent is None:
            distance = 125 if round_id == "r1" else (35 if float(target.get("width_m", 0)) >= 20 else 22)
        else:
            distance = framing_distance(extent, direction, round_id)
        position = center + distance * direction
        if sightline_clear(position, center, target_extent, other_boxes):
            yield position, direction


def capture(drone, position, direction, last_stamp, warmup=False):
    target_rot = facing(direction)
    pose = Pose({"translation": Vector3(dict(zip(AXES, position.tolist()))),
                 "rotation": Quaternion(dict(zip("xyzw", target_rot.as_quat().tolist()))),
                 "frame_id": "DEFAULT_ID"})
    if not drone.set_pose(pose, reset_kinematics=True):
        raise RuntimeError(f"SetPose rejected at {position.tolist()}")
    time.sleep(0.2)

    deadline = time.monotonic() + (120 if warmup else 15)
    while True:
        frames = drone.get_images("FrontCamera", [0, 2])
        color, depth = frames[0], frames[2]
        stamp = color["time_stamp"]
        if stamp > last_stamp and stamp == depth["time_stamp"]:
            cam_position = np.array([color[f"pos_{k}"] for k in AXES])
            cam_rot = Rotation.from_quat([color[f"rot_{k}"] for k in "xyzw"])
            if (np.linalg.norm(cam_position - position) < 0.1
                    and (cam_rot.inv() * target_rot).magnitude() < np.deg2rad(1.0)):
                rgb = decode_image(color)[0]
                sample = rgb[::12, ::12]
                if sample.std() > 4 and (np.ptp(sample, axis=2) > 5).mean() > 0.01:
                    depth_m = decode_rpc_depth(depth).astype(np.float32)
                    if rgb.shape != (1080, 1920, 3) or depth_m.shape != (360, 640):
                        raise RuntimeError(f"Unexpected FrontCamera dimensions: {rgb.shape}, {depth_m.shape}")
                    return color, rgb, depth_m
        if time.monotonic() >= deadline:
            raise RuntimeError("FrontCamera did not return a fresh, synchronized non-gray RGB-D pair at the target pose")
        time.sleep(0.05)


def measure(color, depth, center, extent):
    position = np.array([color[f"pos_{key}"] for key in AXES])
    quat = [color[f"rot_{key}"] for key in "xyzw"]
    inverse = Rotation.from_quat(quat).inv()
    ray = inverse.apply(center - position)
    pixel = project(ray[None])[0]
    if ray[0] <= 0 or np.any(abs(pixel - (SIZE - 1) / 2) > SIZE * 0.15):
        raise UnusableView(f"Target center outside image mid-region: {pixel.tolist()}")
    x, y = np.rint((pixel + 0.5) / 3 - 0.5).astype(int)
    patch = depth[y - 4:y + 5, x - 4:x + 5]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if not valid.size:
        raise RuntimeError("No valid depth around the projected target center")
    bbox = None
    if extent is not None:
        corners = inverse.apply(center + SIGNS * extent - position)
        if np.any(corners[:, 0] <= 0):
            raise RuntimeError("Target bounds intersect the camera plane")
        pixels = project(corners)
        bbox = np.r_[pixels.min(axis=0), pixels.max(axis=0)].tolist()
    return dict(camera_pose_ned={"position_m": position.tolist(), "quaternion_xyzw": quat},
                projected_bbox_xyxy=bbox, target_range_m=float(np.linalg.norm(ray)),
                center_depth_m=float(np.median(valid)))


def write_jpg(path, bgr):
    if not cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f"Cannot write {path}")


def contact_sheet(out, scene, round_id, rows):
    columns, width, height = 6, 272, 176
    sheet = np.full((((len(rows) + columns - 1) // columns) * height, columns * width, 3), 24, np.uint8)
    for index, row in enumerate(rows):
        y, x = (index // columns) * height, (index % columns) * width
        image = cv2.imread(str(out / row["image_path"]))
        sheet[y:y + 153, x:x + width] = cv2.resize(image, (width, 153), interpolation=cv2.INTER_AREA)
        label = row["target_id"]
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_width = cv2.getTextSize(label, font, 0.58, 1)[0][0]
        cv2.putText(sheet, label, (x + 6, y + 169), font, 0.58 * min(1, (width - 12) / text_width),
                    (245, 245, 245), 1, cv2.LINE_AA)
    write_jpg(out / f"contact_sheet_{scene}_{round_id}.jpg", sheet)


def collect_scene(drone, out, scene, targets, manifest, selected_ids=None):
    target_order = {row["target_id"]: idx for idx, row in enumerate(targets)}
    centers = np.array([ned(row.get("focus_ue_m", row.get("center_m"))) for row in targets])
    extents = [np.array(row["bounds_extent_m"]) if "bounds_extent_m" in row else None for row in targets]
    boxes = np.array([center + np.array([-extent, extent]) if extent is not None
                      else np.stack([center, center]) for center, extent in zip(centers, extents)])
    last_stamp = -1
    for round_id in VIEWS:
        for index, (target, center, extent) in enumerate(zip(targets, centers, extents)):
            target_id = target["target_id"]
            if selected_ids is not None and target_id not in selected_ids:
                continue
            name = f"{target_id}_{round_id}"
            print(f"{scene} {index + 1}/{len(targets)} {name}", flush=True)
            other_boxes = np.delete(boxes, index, axis=0)
            if extent is None:
                if round_id == "r2" and target.get("craters"):
                    focus_ned = ned(target.get("focus_ue_m", target.get("center_m")))
                    center = min(
                        (ned(c["center_ue_m"]) for c in target["craters"]),
                        key=lambda point: float(np.linalg.norm(point - focus_ned)),
                    )
                offsets = np.array([0, 60, -60, 120, -120, 180, -180])
                axis = np.array([*target["axis_ue_xy"], 0])
                candidates = center + offsets[:, None] * axis
                xy = candidates[:, None, :2]
                gap = np.maximum(other_boxes[:, 0, :2] - xy, xy - other_boxes[:, 1, :2])
                clear = np.all(np.linalg.norm(np.maximum(gap, 0), axis=2) >= 15, axis=1)
                if not clear.any():
                    raise RuntimeError(f"No road focus with 15 m clearance for {target_id}")
                center = candidates[clear][0]
            last_error = None
            for position, direction in camera_station(target, round_id, center, extent, other_boxes):
                try:
                    color, rgb, depth = capture(drone, position, direction, last_stamp, warmup=last_stamp == -1)
                    last_stamp = color["time_stamp"]
                    data = measure(color, depth, center, extent)
                    if data["center_depth_m"] <= 3.0:
                        position = position + 2 * direction
                        color, rgb, depth = capture(drone, position, direction, last_stamp)
                        last_stamp = color["time_stamp"]
                        data = measure(color, depth, center, extent)
                        if data["center_depth_m"] <= 3.0:
                            raise UnusableView(f"{name}: center depth {data['center_depth_m']:.2f} m after backing off")
                except UnusableView as exc:
                    last_error = exc
                    print(f"{scene} {name} at {position.tolist()}: {exc}", flush=True)
                else:
                    break
            else:
                if last_error is not None:
                    raise last_error
                raise RuntimeError(f"No clear {round_id} viewing direction for {target_id}")
            rgb_path = Path("images") / scene / (name + ".jpg")
            depth_path = Path("depth") / scene / (name + ".npz")
            write_jpg(out / rgb_path, rgb[:, :, ::-1])
            np.savez_compressed(out / depth_path, depth_m=depth)
            row = dict(target_id=target_id, scene=scene, category=target["category"], severity=target["severity"],
                       round=round_id, image_path=rgb_path.as_posix(), depth_path=depth_path.as_posix(), **data)
            manifest.append(row)
        scene_round_rows = sorted(
            [row for row in manifest if row["scene"] == scene and row["round"] == round_id],
            key=lambda row: target_order[row["target_id"]],
        )
        contact_sheet(out, scene, round_id, scene_round_rows)


def scene_targets(scene):
    targets = []
    for name in SCENES[scene][2]:
        path = ROOT / "data/metadata/scene_targets" / (name + ".json")
        targets.extend(json.loads(path.read_text(encoding="utf-8"))["targets"])
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", default="172.21.192.1")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/captures/20261204-frozen104-airsim")
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--target-ids", nargs="+", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    out = args.out_dir.resolve()
    selected_scenes = set(args.scenes)
    selected_ids = set(args.target_ids) if args.target_ids else None
    all_targets = {scene: scene_targets(scene) for scene in SCENES}
    if selected_ids is not None:
        available = {row["target_id"] for scene in selected_scenes for row in all_targets[scene]}
        unknown = sorted(selected_ids - available)
        if unknown:
            raise ValueError(f"Unknown --target-ids for {sorted(selected_scenes)}: {unknown}")
    canonical_order = {
        (scene, row["target_id"]): idx
        for scene, rows in all_targets.items()
        for idx, row in enumerate(rows)
    }
    manifest_path = out / "manifest.json"
    manifest = []
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if selected_ids is not None:
            manifest = [
                row for row in existing
                if row["scene"] not in selected_scenes or row["target_id"] not in selected_ids
            ]
        elif len(selected_scenes) < len(SCENES):
            manifest = [row for row in existing if row["scene"] not in selected_scenes]
    try:
        for scene, (map_name, config, _) in SCENES.items():
            if scene not in selected_scenes:
                continue
            targets = all_targets[scene]
            for folder in ("images", "depth"):
                (out / folder / scene).mkdir(parents=True, exist_ok=True)
            with unreal_game(map_name, args.address):
                client = ProjectAirSimClient(args.address, port_topics=8989, port_services=8990)
                client.connect()
                try:
                    client.socket_services.recv_timeout = 45000
                    client.get_topic_info()
                    clocks = [topic for topic in client.topics if topic.endswith("/clock")]
                    if len(clocks) != 1:
                        raise RuntimeError("Expected one active scene")
                    world = World.__new__(World)
                    world.client = client
                    world.parent_topic = clocks[0].rsplit("/clock", 1)[0]
                    cfg = camera_scene(config)
                    cfg["id"] = world.parent_topic.split("/")[-1]
                    world.load_scene(cfg, delay_after_load_sec=1)
                    collect_scene(Drone(client, world, "Drone1"), out, scene, targets, manifest, selected_ids)
                finally:
                    client.disconnect()
    finally:
        manifest.sort(
            key=lambda row: (
                row["scene"] != "harbor",
                row["round"],
                canonical_order[(row["scene"], row["target_id"])],
            )
        )
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Captured {len(manifest)} RGB-D pairs in {out}", flush=True)


if __name__ == "__main__":
    main()
