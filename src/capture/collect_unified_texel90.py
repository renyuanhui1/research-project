"""Collect unified-altitude (Harbor 60 m / Airport 75 m, -45 deg) 4-stage RGB-D views for all 90 Texel targets.

Mirrors the exact 20261211 unified 104-target protocol (`unified_60_75_oblique45_close5m`):
- far_direct:   Unified cruise altitude (Harbor 60 m / Airport 75 m AGL, -45 deg pitch)
- midrange_30m: 30.0 m slant range along the -45 deg ray (surface-depth guarded)
- midnear_10m:  10.0 m slant range along the -45 deg ray (surface-depth guarded)
- close_5m:      4.5 m slant range along the -45 deg ray (surface-depth guarded)
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
from itertools import product
import json
import logging
import math
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from common.godot_sim import GodotDrone as Drone, GodotSimClient as ProjectAirSimClient, GodotWorld as World

from capture.collect_scene_eval_views import PROJECT, camera_scene, ned, write_jpg
from capture.collect_unified_eval_views import (
    _build_contact_sheet,
    _capture_with_depth_guard,
    _direction_from_yaw_pitch,
    _surface_exit_distance,
    ensure_safe_output_dir,
    powershell,
    write_manifest,
)

EDITOR_CMD = r"D:\Program Files\Epic Games\UE_5.2\Engine\Binaries\Win64\UnrealEditor-Cmd.exe"
TEXEL_TARGETS_JSON = ROOT / "configs/missions/texel_survey90.json"
STAGES = ("far_direct", "midrange_30m", "midnear_10m", "close_5m")
TEXEL_SCENES = {
    "airport": {
        "map_path": "/Game/SurveyAirport/Maps/TexelAirfield2kmCivil",
        "sim_cfg": "scene_texel_airport.jsonc",
        "prefix": "TXA",
        "far_alt_agl_m": 75.0,
    },
    "harbor": {
        "map_path": "/Game/SurveyHarbor/Maps/Oudeschild2kmCivil",
        "sim_cfg": "scene_texel_harbor.jsonc",
        "prefix": "TXH",
        "far_alt_agl_m": 60.0,
    },
}


def default_wsl_gateway() -> str:
    out = subprocess.check_output(["ip", "-4", "route", "show", "default"], text=True)
    return out.splitlines()[0].split()[2]


def start_unreal_offscreen(scene_key: str, map_path: str) -> int:
    log_path = rf"D:\Program Files\Epic Games\Project_5.2\project_520\Saved\Logs\Unified_{scene_key}.log"
    args_str = (
        f'"{PROJECT}" {map_path} -game -RenderOffscreen -nosound -nop4 -unattended -NoSplash '
        f'-ResX=960 -ResY=540 -windowed -MaxCores=6 '
        f'"-ExecCmds=r.Shadow.Virtual.ResolutionLodBiasDirectional 1.5,r.Shadow.Virtual.ResolutionLodBiasLocal 1" '
        f'-abslog="{log_path}"'
    )
    cmd = (
        "if (Get-Process UnrealEditor,UnrealEditor-Cmd -ErrorAction SilentlyContinue) "
        "{ throw 'An Unreal Editor process is already running' }; "
        "if (Get-NetTCPConnection -LocalPort 8989,8990 -State Listen -ErrorAction SilentlyContinue) "
        "{ throw 'ProjectAirSim ports 8989/8990 already in use' }; "
        f"(Start-Process -FilePath '{EDITOR_CMD}' -ArgumentList '{args_str}' -WindowStyle Hidden -PassThru).Id"
    )
    pid = int(powershell(cmd, timeout_s=55))
    print(f"Started {scene_key} ({map_path}) offscreen (Windows PID {pid})", flush=True)
    return pid


@contextmanager
def unreal_offscreen(scene_key: str, map_path: str, address: str):
    pid = start_unreal_offscreen(scene_key, map_path)
    try:
        deadline = time.monotonic() + 180
        for port in (8989, 8990):
            while True:
                try:
                    with socket.create_connection((address, port), timeout=1):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for {scene_key} port {port}")
                    time.sleep(0.5)
        yield
    finally:
        powershell(
            f"$ue = Get-Process -Id {pid} -ErrorAction SilentlyContinue; "
            "if ($ue) { "
            "  if (!($ue.CloseMainWindow() -and $ue.WaitForExit(10000))) { "
            "    Stop-Process -InputObject $ue -Force; "
            "    if (!$ue.WaitForExit(15000)) { throw 'Unreal did not exit' } "
            "  } "
            "}; "
            "if (Get-Process UnrealEditor,UnrealEditor-Cmd -ErrorAction SilentlyContinue) "
            "{ throw 'Unreal Editor processes remain' }",
            timeout_s=55,
        )
        print(f"Closed {scene_key}; no Unreal Editor processes remain", flush=True)


def _direct_azimuth_deg(row: dict[str, Any]) -> float:
    """Reuse the unobstructed viewing azimuth from texel_survey.py."""
    offset = 33.0
    key = row["target_id"]
    if key in {"TXH_Vehicle_003", "TXH_Vehicle_005", "TXH_Vehicle_007", "TXH_Crane_004", "TXH_Crane_006"}:
        offset = -39.0
    if key == "TXH_Vehicle_005":
        offset = 41.0
    if row["variant"] == "canal-narrowboat":
        offset = 106.0
    if row["variant"] == "sailing-yacht":
        offset = 165.0 if row["severity"] == "D2" else 76.0
    return float(row["yaw_deg"]) + offset


def _target_geometry(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Return (anchor_ned, center_ned, extent_ue, ground_z_ue_m)."""
    x, y, z = [float(v) for v in row["origin_ue_m"]]
    bx, by, bz = row["limits_m"]
    yaw = math.radians(float(row["yaw_deg"]))

    if row["variant"] == "sailing-yacht" and row["severity"] == "D2":
        shift = (float(by[0]) + float(by[1])) * 0.34
        x -= math.sin(yaw) * shift
        y += math.cos(yaw) * shift

    ground_z_ue_m = z + min(0.0, float(bz[0]))
    if row["category"] == "runway":
        focus_ue = np.array([x, y, z + 0.5], dtype=float)
        return ned(focus_ue), ned(focus_ue), None, z

    # Rotate local 8 corners to world UE AABB
    c, s = math.cos(yaw), math.sin(yaw)
    corners = []
    for lx, ly, lz in product(bx, by, bz):
        wx = x + c * float(lx) - s * float(ly)
        wy = y + s * float(lx) + c * float(ly)
        wz = z + float(lz)
        corners.append([wx, wy, wz])
    arr = np.asarray(corners, dtype=float)
    w_min = arr.min(axis=0)
    w_max = arr.max(axis=0)
    center_ue = 0.5 * (w_min + w_max)
    extent = 0.5 * (w_max - w_min)

    cat = row["category"]
    if cat in ("building", "hangar"):
        anchor_ue = np.array([center_ue[0], center_ue[1], w_max[2]], dtype=float)
    elif cat == "tower":
        anchor_ue = np.array([center_ue[0], center_ue[1], z + 0.80 * float(bz[1])], dtype=float)
    else:
        anchor_ue = center_ue.copy()

    return ned(anchor_ue), ned(center_ue), extent, ground_z_ue_m


def _stage_pose(
    stage: str,
    row: dict[str, Any],
    far_alt_agl_m: float,
    anchor_ned: np.ndarray,
    center_ned: np.ndarray,
    extent: np.ndarray | None,
    ground_z_ue_m: float,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    az_deg = _direct_azimuth_deg(row)
    cam_yaw_deg = (az_deg + 180.0) % 360.0
    outward = _direction_from_yaw_pitch(cam_yaw_deg, -45.0)

    if stage == "far_direct":
        target_alt_ue = ground_z_ue_m + far_alt_agl_m
        anchor_alt_ue = -float(anchor_ned[2])
        dz_need = max(12.0, target_alt_ue - anchor_alt_ue)
        t = dz_need / max(-float(outward[2]), 1e-6)
        pos = anchor_ned + t * outward
        return pos, outward, None

    target_dist = {"midrange_30m": 30.0, "midnear_10m": 10.0, "close_5m": 4.5}[stage]
    exit_dist = _surface_exit_distance(anchor_ned, outward, center_ned, extent)
    eff_dist = exit_dist + target_dist if exit_dist > 0.5 else target_dist
    pos = anchor_ned + eff_dist * outward

    min_alt_ue = ground_z_ue_m + (2.2 if stage == "close_5m" else 4.0)
    if -pos[2] < min_alt_ue:
        dz_need = min_alt_ue - (-pos[2])
        pos = pos + (dz_need / max(-float(outward[2]), 1e-6)) * outward
    return pos, outward, target_dist


def collect_scene(
    drone: Drone,
    out: Path,
    scene: str,
    far_alt_agl_m: float,
    entries: list[dict[str, Any]],
    stages: tuple[str, ...],
    manifest_rows: list[dict[str, Any]],
) -> None:
    last_stamp = -1
    order_map = {e["target_id"]: idx for idx, e in enumerate(entries)}
    for stage in stages:
        stage_rows: list[dict[str, Any]] = []
        for idx, entry in enumerate(entries, 1):
            tid = entry["target_id"]
            anchor_ned, center_ned, extent, ground_z_ue_m = _target_geometry(entry)
            pos_ned, outward_ned, desired_depth = _stage_pose(
                stage, entry, far_alt_agl_m, anchor_ned, center_ned, extent, ground_z_ue_m,
            )
            print(f"[{scene}][{stage}] {idx}/{len(entries)} {tid}", flush=True)
            _, rgb, depth, data, last_stamp = _capture_with_depth_guard(
                drone, pos_ned, outward_ned, desired_depth, last_stamp,
                warmup=(last_stamp == -1), stage=stage,
                anchor_ned=anchor_ned, center_ned=center_ned, extent=extent,
                ground_z_ue_m=ground_z_ue_m,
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
                "scene": scene,
                "category": entry["category"],
                "variant": entry["variant"],
                "severity": entry["severity"],
                "stage": stage,
                "image_path": rgb_rel.as_posix(),
                "depth_path": depth_rel.as_posix(),
                **data,
            }
            manifest_rows.append(row)
            stage_rows.append(row)
        stage_rows.sort(key=lambda r: order_map[r["target_id"]])
        _build_contact_sheet(out, scene, stage, stage_rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--address", default=None)
    parser.add_argument("--scenes", nargs="+", choices=("airport", "harbor"), default=["airport", "harbor"])
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--target-ids", nargs="+", default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    address = args.address or default_wsl_gateway()
    out = args.out_dir.resolve()
    ensure_safe_output_dir(out, overwrite=args.overwrite)
    all_targets = json.loads(TEXEL_TARGETS_JSON.read_text(encoding="utf-8"))["targets"]
    selected_ids = set(args.target_ids) if args.target_ids else None
    stages = tuple(args.stages)

    manifest_rows: list[dict[str, Any]] = []
    t_start = time.monotonic()

    for scene in args.scenes:
        cfg = TEXEL_SCENES[scene]
        entries = [
            t for t in all_targets
            if t["target_id"].startswith(cfg["prefix"])
            and (selected_ids is None or t["target_id"] in selected_ids)
        ]
        if not entries:
            continue
        with unreal_offscreen(scene, cfg["map_path"], address):
            client = ProjectAirSimClient(address)
            client.connect()
            client.socket_services.recv_timeout = 45000
            try:
                world = World.__new__(World)
                world.client = client
                world.sim_instance_idx = -1
                world.load_scene(camera_scene(cfg["sim_cfg"]), delay_after_load_sec=3)
                drone = Drone(client, world, "Drone1")
                collect_scene(
                    drone, out, scene, cfg["far_alt_agl_m"], entries, stages, manifest_rows,
                )
            finally:
                client.disconnect()

    elapsed_s = round(time.monotonic() - t_start, 2)
    payload = {
        "created_at": datetime.now().astimezone().isoformat(),
        "protocol": {
            "name": "unified_60_75_oblique45_close5m_texel90",
            "harbor_alt_ue_m": 60.0,
            "airport_alt_ue_m": 75.0,
            "camera_pitch_deg": -45.0,
            "collection_stages": {
                "far_direct": "Unified scene cruise altitude (Harbor 60 m / Airport 75 m AGL, -45 deg)",
                "midrange_30m": "30.0 m hover slant range (surface-depth guarded)",
                "midnear_10m": "10.0 m overview slant range (surface-depth guarded)",
                "close_5m": "4.5 m terminal close-up slant range (<= 5 m, surface-depth guarded)",
            },
        },
        "stages": list(stages),
        "elapsed_s": elapsed_s,
        "count": len(manifest_rows),
        "rows": manifest_rows,
    }
    write_manifest(out, payload)
    print(f"DONE_UNIFIED_TEXEL90: {len(manifest_rows)} RGB-D pairs written to {out} in {elapsed_s}s", flush=True)


if __name__ == "__main__":
    main()
