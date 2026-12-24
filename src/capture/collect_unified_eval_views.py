"""Collect unified-altitude (Harbor 60 m / Airport 75 m, -45 deg) 4-stage RGB-D views for all 104 frozen targets.

Stages collected per target (5 synchronized 1920x1080 RGB + 640x360 float16 Depth pairs):
- far_direct:   Unified cruise altitude (Harbor 60 m / Airport 75 m, -45 deg), direct side
- far_occluded: Unified cruise altitude (Harbor 60 m / Airport 75 m, -45 deg), opposite/occluded side
- midrange_30m: 30.0 m slant range along the direct -45 deg ray
- midnear_10m:  10.0 m slant range along the direct -45 deg ray (surface-depth guarded)
- close_5m:      4.5 m slant range along the direct -45 deg ray (surface-depth guarded, <= 5 m)
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from common.godot_sim import GodotDrone as Drone, GodotSimClient as ProjectAirSimClient, GodotWorld as World

from capture.collect_scene_eval_views import (
    AXES,
    EDITOR,
    FOCAL,
    MOUSE_INPUT_OVERRIDES,
    PROJECT,
    SCENES,
    SIGNS,
    SIZE,
    camera_scene,
    capture,
    ned,
    project,
    write_jpg,
)

MANIFEST_104 = ROOT / "configs/missions/unified_60_75/collection_manifest_104.json"
TASK1_CONFIGS = {
    "harbor": ROOT / "configs/missions/unified_60_75/harbor_task1_60m_all42.json",
    "airport": ROOT / "configs/missions/unified_60_75/airport_task1_75m_all38.json",
}
STAGES = ("far_direct", "far_occluded", "midrange_30m", "midnear_10m", "close_5m")
SCENE_NAME_TO_KEY = {"CoastalHarbor": "harbor", "Airport": "airport"}


def powershell(command: str, timeout_s: int = 55) -> str:
    full = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; $ErrorActionPreference = 'Stop'; " + command
    res = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-InputFormat", "None", "-Command", full],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s,
    )
    if res.returncode != 0:
        raise RuntimeError(f"PowerShell exit {res.returncode}: {res.stderr.strip()}")
    return res.stdout.strip()


def start_unreal_game(map_name: str) -> int:
    pid = int(powershell(
        "if (Get-Process UnrealEditor* -ErrorAction SilentlyContinue) "
        "{ throw 'An Unreal Editor process is already running' }; "
        f"(Start-Process -FilePath '{EDITOR}' -ArgumentList "
        f"'\"{PROJECT}\" /Game/{map_name}/Maps/{map_name} "
        f"-game -Windowed -ResX=1280 -ResY=720 {MOUSE_INPUT_OVERRIDES}' -PassThru).Id"
    ))
    print(f"Started {map_name} (Windows PID {pid})", flush=True)
    return pid


@contextmanager
def unreal_game(map_name: str, address: str):
    pid = start_unreal_game(map_name)
    try:
        deadline = time.monotonic() + 160
        for port in (8989, 8990):
            while True:
                try:
                    with socket.create_connection((address, port), timeout=1):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for {map_name} port {port}")
                    time.sleep(0.5)
        yield
    finally:
        powershell(
            f"$ue = Get-Process -Id {pid} -ErrorAction SilentlyContinue; "
            "if ($ue) { "
            "  if (!($ue.CloseMainWindow() -and $ue.WaitForExit(15000))) { "
            "    Stop-Process -InputObject $ue -Force; "
            "    if (!$ue.WaitForExit(15000)) { throw 'Unreal did not exit' } "
            "  } "
            "}; "
            "if (Get-Process UnrealEditor* -ErrorAction SilentlyContinue) "
            "{ throw 'Unreal Editor processes remain' }"
        )
        print(f"Closed {map_name}; no Unreal Editor processes remain", flush=True)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _direction_from_yaw_pitch(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Return unit outward ray (from anchor toward camera) in NED for a camera facing (yaw_deg, pitch_deg)."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    # Forward camera optical axis in NED: [cos(pitch)*cos(yaw), cos(pitch)*sin(yaw), -sin(pitch)]
    forward = np.array([
        math.cos(pitch) * math.cos(yaw),
        math.cos(pitch) * math.sin(yaw),
        -math.sin(pitch),
    ], dtype=float)
    outward = -forward
    return outward / max(float(np.linalg.norm(outward)), 1e-9)


def _surface_exit_distance(anchor_ned: np.ndarray, direction_ned: np.ndarray,
                           center_ned: np.ndarray, extent: np.ndarray | None) -> float:
    """Distance from anchor along direction_ned to exit the target AABB (0 if already outside)."""
    if extent is None:
        return 0.0
    box_min = center_ned - extent
    box_max = center_ned + extent
    if not np.all((anchor_ned >= box_min - 1e-3) & (anchor_ned <= box_max + 1e-3)):
        return 0.0
    t_exit = float("inf")
    for axis in range(3):
        d = float(direction_ned[axis])
        if abs(d) < 1e-9:
            continue
        bound = float(box_max[axis] if d > 0 else box_min[axis])
        t = (bound - float(anchor_ned[axis])) / d
        if t >= 0.0:
            t_exit = min(t_exit, t)
    return 0.0 if not math.isfinite(t_exit) else max(0.0, t_exit)


def _depth_stats(depth: np.ndarray, anchor_pixel: np.ndarray) -> dict[str, float | None]:
    h, w = depth.shape[:2]
    x = int(np.clip(round((float(anchor_pixel[0]) + 0.5) / 3.0 - 0.5), 4, w - 5))
    y = int(np.clip(round((float(anchor_pixel[1]) + 0.5) / 3.0 - 0.5), 4, h - 5))
    patch = depth[y - 4:y + 5, x - 4:x + 5]
    valid_patch = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 500.0)]

    # Central 40% crop for foreground proximity check
    y0, y1 = int(h * 0.30), int(h * 0.70)
    x0, x1 = int(w * 0.30), int(w * 0.70)
    mid = depth[y0:y1, x0:x1]
    valid_mid = mid[np.isfinite(mid) & (mid > 0.2) & (mid < 500.0)]

    all_valid = depth[np.isfinite(depth) & (depth > 0.2) & (depth < 500.0)]
    return {
        "center_depth_m": round(float(np.median(valid_patch)), 3) if valid_patch.size else None,
        "mid_p10_depth_m": round(float(np.percentile(valid_mid, 10)), 3) if valid_mid.size else None,
        "min_depth_m": round(float(np.min(all_valid)), 3) if all_valid.size else None,
        "p05_depth_m": round(float(np.percentile(all_valid, 5)), 3) if all_valid.size else None,
        "valid_depth_ratio": round(float(all_valid.size / depth.size), 4),
    }


def _measure_view(
    color: dict[str, Any],
    depth: np.ndarray,
    anchor_ned: np.ndarray,
    center_ned: np.ndarray,
    extent: np.ndarray | None,
    ground_z_ue_m: float,
) -> dict[str, Any]:
    position = np.array([float(color[f"pos_{key}"]) for key in AXES], dtype=float)
    quat = [float(color[f"rot_{key}"]) for key in "xyzw"]
    inverse = Rotation.from_quat(quat).inv()
    ray_anchor = inverse.apply(anchor_ned - position)
    if ray_anchor[0] > 0.1:
        anchor_px = project(ray_anchor[None])[0]
    else:
        anchor_px = np.array([(SIZE[0] - 1) / 2.0, (SIZE[1] - 1) / 2.0], dtype=float)

    stats = _depth_stats(depth, anchor_px)
    bbox = None
    if extent is not None:
        corners = inverse.apply(center_ned + SIGNS * extent - position)
        if np.all(corners[:, 0] > 0.2):
            pixels = project(corners)
            bbox = [round(float(v), 1) for v in np.r_[pixels.min(axis=0), pixels.max(axis=0)].tolist()]

    alt_ue_m = -float(position[2])
    return {
        "camera_pose_ned": {
            "position_m": [round(float(v), 3) for v in position.tolist()],
            "quaternion_xyzw": [round(float(v), 6) for v in quat],
        },
        "alt_ue_m": round(alt_ue_m, 3),
        "alt_agl_m": round(alt_ue_m - float(ground_z_ue_m), 3),
        "projected_bbox_xyxy": bbox,
        "anchor_range_m": round(float(np.linalg.norm(anchor_ned - position)), 3),
        "target_range_m": round(float(np.linalg.norm(center_ned - position)), 3),
        **stats,
    }


def _build_contact_sheet(out: Path, scene: str, stage: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    columns, width, height = 6, 300, 192
    n_rows = (len(rows) + columns - 1) // columns
    sheet = np.full((n_rows * height, columns * width, 3), 24, np.uint8)
    for idx, row in enumerate(rows):
        y, x = (idx // columns) * height, (idx % columns) * width
        img = cv2.imread(str(out / row["image_path"]))
        if img is not None:
            sheet[y:y + 168, x:x + width] = cv2.resize(img, (width, 168), interpolation=cv2.INTER_AREA)
        cd = row.get("center_depth_m")
        d_str = f"{cd:.1f}m" if cd is not None else "NA"
        label = f"{row['target_id']} ({row['severity']}) {d_str}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.44
        tw = cv2.getTextSize(label, font, scale, 1)[0][0]
        if tw > width - 10:
            scale *= (width - 10) / tw
        cv2.putText(sheet, label, (x + 5, y + 185), font, scale, (240, 240, 240), 1, cv2.LINE_AA)
    write_jpg(out / f"contact_sheet_{scene}_{stage}.jpg", sheet)


def _target_geometry(entry: dict[str, Any], catalog_row: dict[str, Any],
                     task1_row: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return (anchor_ned, center_ned, extent) for close/mid-range stages."""
    if "bounds_extent_m" in catalog_row:
        center_ue = np.asarray(catalog_row["center_m"], dtype=float)
        extent = np.asarray(catalog_row["bounds_extent_m"], dtype=float)
        if task1_row is not None and task1_row.get("evaluation_gt", {}).get("part_center_ue_m") is not None:
            anchor_ue = np.asarray(task1_row["evaluation_gt"]["part_center_ue_m"], dtype=float)
        else:
            # Task 2/3 buildings & hangars: anchor on roof top center
            anchor_ue = np.array([center_ue[0], center_ue[1], center_ue[2] + extent[2]], dtype=float)
        return ned(anchor_ue), ned(center_ue), extent

    # Road / runway
    craters = catalog_row.get("craters") or []
    if craters:
        focus_ue = np.asarray(craters[0]["center_ue_m"], dtype=float)
    elif catalog_row.get("focus_ue_m") is not None:
        focus_ue = np.asarray(catalog_row["focus_ue_m"], dtype=float)
    else:
        origin = np.asarray(catalog_row["origin_ue_m"], dtype=float)
        axis = np.asarray(catalog_row["axis_ue_xy"], dtype=float)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
        focus_ue = origin + np.array([*(0.5 * float(catalog_row["length_m"]) * axis), 0.0])
    return ned(focus_ue), ned(focus_ue), None


def _stage_pose(
    stage: str,
    entry: dict[str, Any],
    anchor_ned: np.ndarray,
    center_ned: np.ndarray,
    extent: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Return (camera_pos_ned, outward_direction_ned, desired_surface_depth_m)."""
    views = entry["high_alt_views"]
    if stage == "far_direct":
        v = views["direct"]
        return np.asarray(v["position_ned"], dtype=float), _direction_from_yaw_pitch(v["yaw_deg"], v["camera_pitch_deg"]), None
    if stage == "far_occluded":
        v = views["occluded"]
        return np.asarray(v["position_ned"], dtype=float), _direction_from_yaw_pitch(v["yaw_deg"], v["camera_pitch_deg"]), None

    direct = views["direct"]
    outward = _direction_from_yaw_pitch(direct["yaw_deg"], direct["camera_pitch_deg"])
    target_dist = {"midrange_30m": 30.0, "midnear_10m": 10.0, "close_5m": 4.5}[stage]
    exit_dist = _surface_exit_distance(anchor_ned, outward, center_ned, extent)
    # Place camera at desired distance outside the bounding exit along the -45 deg ray
    eff_dist = exit_dist + target_dist if exit_dist > 0.5 else target_dist
    pos = anchor_ned + eff_dist * outward
    # Keep safely above local ground
    min_alt_ue = float(entry["ground_z_ue_m"]) + (2.2 if stage == "close_5m" else 4.0)
    if -pos[2] < min_alt_ue:
        dz_need = min_alt_ue - (-pos[2])
        if outward[2] < -1e-3:
            pos = pos + (dz_need / (-outward[2])) * outward
        else:
            pos[2] = -min_alt_ue
    return pos, outward, target_dist


def _capture_with_depth_guard(
    drone: Drone,
    pos_ned: np.ndarray,
    outward_ned: np.ndarray,
    desired_depth_m: float | None,
    last_stamp: int,
    *,
    warmup: bool,
    stage: str,
    anchor_ned: np.ndarray,
    center_ned: np.ndarray,
    extent: np.ndarray | None,
    ground_z_ue_m: float,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, Any], int]:
    """Capture frame and auto-adjust along the outward ray if real surface depth is too close/far."""
    cur_pos = pos_ned.copy()
    adjustments = 0
    max_adjust = 0 if desired_depth_m is None else 3
    color = rgb = depth = data = None

    for attempt in range(max_adjust + 1):
        color, rgb, depth = capture(drone, cur_pos, outward_ned, last_stamp, warmup=(warmup and attempt == 0))
        last_stamp = int(color["time_stamp"])
        data = _measure_view(color, depth, anchor_ned, center_ned, extent, ground_z_ue_m)
        if desired_depth_m is None:
            break
        measured = data["center_depth_m"]
        mid_p10 = data["mid_p10_depth_m"]
        probe = min(v for v in (measured, mid_p10) if v is not None) if (measured is not None or mid_p10 is not None) else None
        if probe is None:
            break

        if stage == "close_5m":
            min_ok, max_ok = 3.0, 5.2
        elif stage == "midnear_10m":
            min_ok, max_ok = 7.0, 13.0
        else:
            min_ok, max_ok = 22.0, 38.0

        if min_ok <= probe <= max_ok:
            break
        # Step along the ray toward desired_depth_m (back off if clipped/too close; step in if far outside AABB)
        delta = desired_depth_m - probe
        if delta < 0:
            # Never step closer than 2.0 m from current probe, and never pierce below local ground + 2.0 m
            step = max(delta, -(probe - max(3.2, min_ok)))
        else:
            step = min(delta + 0.5, 18.0)
        if abs(step) < 0.4:
            break
        candidate = cur_pos + step * outward_ned
        if -candidate[2] < float(ground_z_ue_m) + 2.0:
            break
        cur_pos = candidate
        adjustments += 1

    assert color is not None and rgb is not None and depth is not None and data is not None
    data["depth_guard_adjustments"] = adjustments
    return color, rgb, depth, data, last_stamp


def collect_scene(
    drone: Drone,
    out: Path,
    scene: str,
    entries: list[dict[str, Any]],
    catalog_map: dict[str, dict[str, Any]],
    task1_map: dict[str, dict[str, Any]],
    stages: tuple[str, ...],
    manifest_rows: list[dict[str, Any]],
) -> None:
    last_stamp = -1
    order_map = {e["target_id"]: idx for idx, e in enumerate(entries)}
    for stage in stages:
        stage_rows: list[dict[str, Any]] = []
        for idx, entry in enumerate(entries, 1):
            tid = entry["target_id"]
            cat_row = catalog_map[tid]
            anchor_ned, center_ned, extent = _target_geometry(entry, cat_row, task1_map.get(tid))
            pos_ned, outward_ned, desired_depth = _stage_pose(stage, entry, anchor_ned, center_ned, extent)
            print(f"[{scene}][{stage}] {idx}/{len(entries)} {tid}", flush=True)
            _, rgb, depth, data, last_stamp = _capture_with_depth_guard(
                drone, pos_ned, outward_ned, desired_depth, last_stamp,
                warmup=(last_stamp == -1), stage=stage,
                anchor_ned=anchor_ned, center_ned=center_ned, extent=extent,
                ground_z_ue_m=float(entry["ground_z_ue_m"]),
            )
            stem = f"{tid}_{stage}"
            rgb_rel = Path("images") / scene / stage / f"{stem}.jpg"
            depth_rel = Path("depth") / scene / stage / f"{stem}.npz"
            (out / rgb_rel).parent.mkdir(parents=True, exist_ok=True)
            (out / depth_rel).parent.mkdir(parents=True, exist_ok=True)
            write_jpg(out / rgb_rel, rgb[:, :, ::-1])
            np.savez_compressed(out / depth_rel, depth_m=depth.astype(np.float16))
            row = {
                "target_id": tid,
                "neutral_id": entry["neutral_id"],
                "scene": scene,
                "task": entry["task"],
                "category": entry["category"],
                "severity": entry["severity_gt"],
                "stage": stage,
                "image_path": rgb_rel.as_posix(),
                "depth_path": depth_rel.as_posix(),
                **data,
            }
            manifest_rows.append(row)
            stage_rows.append(row)
        stage_rows.sort(key=lambda r: order_map[r["target_id"]])
        _build_contact_sheet(out, scene, stage, stage_rows)


def default_output_dir() -> Path:
    return ROOT / "runs/captures" / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-unified-60-75"


def ensure_safe_output_dir(out: Path, *, overwrite: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if not overwrite and any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}. Use --overwrite to reuse it.")


def write_manifest(out: Path, payload: dict[str, Any]) -> None:
    stream = NamedTemporaryFile("w", dir=out, encoding="utf-8", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(tmp, out / "manifest.json")
    finally:
        tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_104)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--address", default="172.21.192.1")
    parser.add_argument("--scenes", nargs="+", choices=("harbor", "airport"), default=["harbor", "airport"])
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--target-ids", nargs="+", default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    out = (args.out_dir or default_output_dir()).resolve()
    ensure_safe_output_dir(out, overwrite=args.overwrite)
    plan = _load_json(args.manifest)
    selected_ids = set(args.target_ids) if args.target_ids else None
    stages = tuple(args.stages)

    # Load raw catalogs and task1 metadata
    catalog_maps: dict[str, dict[str, dict[str, Any]]] = {}
    task1_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for scene, (_, _, cat_names) in SCENES.items():
        cmap: dict[str, dict[str, Any]] = {}
        for cname in cat_names:
            for item in _load_json(ROOT / "data/metadata/scene_targets" / f"{cname}.json")["targets"]:
                cmap[item["target_id"]] = item
        catalog_maps[scene] = cmap
        t1 = _load_json(TASK1_CONFIGS[scene])
        task1_maps[scene] = {row["target_id"]: row for row in t1["targets"]}

    manifest_rows: list[dict[str, Any]] = []
    t_start = time.monotonic()

    for scene in args.scenes:
        map_name, sim_cfg_name, _ = SCENES[scene]
        entries = [
            e for e in plan["targets"]
            if SCENE_NAME_TO_KEY[e["scene"]] == scene
            and (selected_ids is None or e["target_id"] in selected_ids)
        ]
        if not entries:
            continue
        with unreal_game(map_name, args.address):
            client = ProjectAirSimClient(args.address)
            client.connect()
            try:
                world = World.__new__(World)
                world.client = client
                world.sim_instance_idx = -1
                world.load_scene(camera_scene(sim_cfg_name), delay_after_load_sec=2)
                drone = Drone(client, world, "Drone1")
                collect_scene(
                    drone, out, scene, entries,
                    catalog_maps[scene], task1_maps[scene], stages, manifest_rows,
                )
            finally:
                client.disconnect()

    elapsed_s = round(time.monotonic() - t_start, 2)
    payload = {
        "created_at": datetime.now().astimezone().isoformat(),
        "protocol": plan["protocol"],
        "stages": list(stages),
        "elapsed_s": elapsed_s,
        "count": len(manifest_rows),
        "rows": manifest_rows,
    }
    write_manifest(out, payload)
    print(f"Done: {len(manifest_rows)} RGB-D pairs written to {out} in {elapsed_s}s", flush=True)


if __name__ == "__main__":
    main()
