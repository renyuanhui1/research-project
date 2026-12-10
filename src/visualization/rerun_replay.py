#!/usr/bin/env python3
"""Offline Rerun (.rrd) replay and side-by-side comparison CLI.

Supports:
  - `opening`: replay an opening-alignment or opening-entry control directory
    (3D RGB-D roof point cloud, trajectory, feature/matching view, metric depth,
    raw RGB, interior snapshot, time-series curves, and control logs).
  - `compare-harbor`: side-by-side comparison of two Coastal Harbor Task 2
    indoor-entry runs (synchronized H.264 dual-view videos, 3D breach point cloud
    with wind arrows and start/end comparison, altitude/error/compensation curves,
    and event logs).

Use `--serve` to immediately host the Rerun web viewer over HTTP/gRPC
(recommended under WSL2 so rendering runs natively in the Windows browser).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from perception.depth_map import _quat_to_R  # noqa: E402
from harbor.recorder import _load_font as _load_hud_font  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402


def ned_to_enu(pos: list[float] | tuple[float, float, float] | dict[str, Any]) -> list[float]:
    """Convert NED [N, E, D] (or {'x': N, 'y': E, 'z': D}) to ENU [E, N, -D]."""
    if isinstance(pos, dict):
        if "position" in pos and isinstance(pos["position"], dict):
            pos = pos["position"]
        return [float(pos["y"]), float(pos["x"]), float(-pos["z"])]
    return [float(pos[1]), float(pos[0]), float(-pos[2])]


def encode_jpeg(img_path: Path, max_width: int = 800, quality: int = 82) -> bytes | None:
    """Read an image, downscale if wider than max_width, and return JPEG bytes."""
    if not img_path.exists():
        return None
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    h, w = img.shape[:2]
    if max_width > 0 and w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (max_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else None


def sanitize_depth_m(
    depth: np.ndarray,
    *,
    min_m: float = 0.1,
    max_m: float = 120.0,
    stride: int = 1,
) -> np.ndarray:
    """Return a clean float32 metric depth array (0.0 for invalid pixels)."""
    arr = np.asarray(depth, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if stride > 1:
        arr = arr[::stride, ::stride]
    valid = np.isfinite(arr) & (arr > min_m) & (arr < max_m)
    return np.where(valid, arr, 0.0).astype(np.float32)


def project_nadir_rgbd(
    rgb_path: Path,
    depth_path: Path,
    cam_pos_ned: list[float],
    cam_rot_wxyz: list[float],
    *,
    stride: int = 2,
    min_depth_m: float = 0.5,
    max_depth_m: float = 80.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project a 90-degree horizontal FOV pinhole RGB-D frame into ENU points."""
    raw_npz = np.load(depth_path)
    depth = (raw_npz["depth_m"] if hasattr(raw_npz, "files") and "depth_m" in raw_npz.files else raw_npz).astype(
        np.float32
    )
    if depth.ndim == 3:
        depth = depth[..., 0]

    rgb_bgr = cv2.imread(str(rgb_path))
    if rgb_bgr is None:
        raise FileNotFoundError(f"Unable to read RGB image: {rgb_path}")
    rgb = rgb_bgr[:, :, ::-1]

    h, w = depth.shape
    if rgb.shape[:2] != (h, w):
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)

    yy, xx = np.mgrid[0:h:stride, 0:w:stride]
    vals = depth[::stride, ::stride]
    valid = np.isfinite(vals) & (vals > min_depth_m) & (vals < max_depth_m)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), depth

    u = (xx[valid] + 0.5 - w / 2.0) / (w / 2.0)
    v = (yy[valid] + 0.5 - h / 2.0) / (w / 2.0)
    dirs = np.column_stack([np.ones(u.size, dtype=np.float32), u.astype(np.float32), v.astype(np.float32)])
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    local = dirs * vals[valid, None]

    rot = _quat_to_R(cam_rot_wxyz)
    ned = local @ rot.T + np.asarray(cam_pos_ned, dtype=np.float64)
    enu = np.column_stack([ned[:, 1], ned[:, 0], -ned[:, 2]]).astype(np.float32)
    colors = rgb[yy[valid], xx[valid]].astype(np.uint8)
    return enu, colors, depth


def _load_opening_background_points(flight_dir: Path, rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray] | None:
    """Load prebuilt rviz/rgbd-map.npz if present, else project sparse RGB-D frames."""
    map_path = flight_dir / "rviz" / "rgbd-map.npz"
    if map_path.exists():
        z = np.load(map_path)
        return z["points_enu_m"].astype(np.float32), z["rgb"].astype(np.uint8)

    if not rows:
        return None
    indices = sorted(set(range(0, len(rows), 10)) | {len(rows) - 1})
    all_pts: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []
    for idx in indices:
        row = rows[idx]
        meta = row.get("depth_metadata")
        img_rel = row.get("image")
        dep_rel = row.get("depth")
        if not (meta and img_rel and dep_rel):
            continue
        img_p = flight_dir / img_rel
        dep_p = flight_dir / dep_rel
        if not (img_p.exists() and dep_p.exists()):
            continue
        cam_pos = [meta["pos_x"], meta["pos_y"], meta["pos_z"]]
        cam_rot = [meta["rot_w"], meta["rot_x"], meta["rot_y"], meta["rot_z"]]
        pts, cols, _ = project_nadir_rgbd(img_p, dep_p, cam_pos, cam_rot, stride=4, max_depth_m=150.0)
        if pts.shape[0] > 0:
            all_pts.append(pts)
            all_rgb.append(cols)
    if not all_pts:
        return None
    pts_cat = np.concatenate(all_pts, axis=0)
    rgb_cat = np.concatenate(all_rgb, axis=0)
    _, keep = np.unique(np.floor(pts_cat / 0.35).astype(np.int32), axis=0, return_index=True)
    return pts_cat[keep], rgb_cat[keep]


def _log_video_asset(
    entity_path: str, mp4_path: Path, *, time_offset_s: float = 0.0, start_at_s: float | None = None,
    frame_times_s: list[float] | None = None,
) -> float:
    """Attach an MP4 asset statically and reference every frame on the `time_s` timeline.

    `time_offset_s = video_first_frame_wall_s - trace_start_wall_s`:
    when the video starts earlier than the servo trace (negative offset), a video
    frame at `t_vid` maps to `t_vid + time_offset_s` on the servo timeline so
    video and curves share the exact same t=0 servo start.
    """
    asset = rr.AssetVideo(path=mp4_path)
    rr.log(entity_path, asset, static=True)
    ts_ns = asset.read_frame_timestamps_nanos()
    if frame_times_s is not None and len(frame_times_s) != len(ts_ns):
        raise ValueError(f"Recording has {len(ts_ns)} video frames and {len(frame_times_s)} frame timestamps")
    if len(ts_ns) > 0:
        for index, t_ns in enumerate(ts_ns):
            frame_s = frame_times_s[index] if frame_times_s is not None else float(t_ns) * 1e-9
            if start_at_s is not None and frame_s < start_at_s:
                continue
            rr.set_time("time_s", duration=frame_s + time_offset_s)
            rr.log(entity_path, rr.VideoFrameReference(nanoseconds=int(t_ns)))
        return frame_s + time_offset_s
    return 0.0


def _compute_video_time_offset_s(target_entry: dict[str, Any], trace_obj: dict[str, Any]) -> float:
    """Compute `video_start_wall_s - trace_start_wall_s` when wall clocks are recorded, else 0.0."""
    entry_meta = target_entry.get("entry") or {}
    video_meta = entry_meta.get("video") or {}
    vid_wall = video_meta.get("first_frame_wall_s")
    if vid_wall is None:
        vid_wall = video_meta.get("start_wall_s")
    trace_wall = trace_obj.get("start_wall_s")
    if trace_wall is None:
        rows = trace_obj.get("trace") or []
        if rows and rows[0].get("wall_s") is not None:
            trace_wall = float(rows[0]["wall_s"]) - float(rows[0].get("t_s", 0.0))
    if vid_wall is None or trace_wall is None:
        return 0.0
    return float(vid_wall) - float(trace_wall)


def build_opening_rrd(
    flight_dir: Path,
    out_rrd: Path,
    *,
    max_image_width: int = 800,
    depth_stride: int = 2,
    depth_range: tuple[float, float] = (5.0, 75.0),
) -> dict[str, Any]:
    """Export an opening-alignment or opening-entry control run into a `.rrd` file."""
    flight_dir = Path(flight_dir).resolve()
    out_rrd = Path(out_rrd).resolve()
    out_rrd.parent.mkdir(parents=True, exist_ok=True)

    signals_path = flight_dir / "signals.jsonl"
    if not signals_path.exists():
        raise FileNotFoundError(f"Missing signals.jsonl in {flight_dir}")
    rows = [json.loads(line) for line in signals_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No rows found in {signals_path}")

    manifest_path = flight_dir / "rviz" / "manifest.json"
    items: list[dict[str, Any]] | None = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_items = manifest.get("items") or []
        if len(raw_items) == len(rows):
            items = raw_items

    bg_cloud = _load_opening_background_points(flight_dir, rows)
    full_traj = [ned_to_enu(r["pose"]) for r in rows]
    alts = [p[2] for p in full_traj]
    interior_path = flight_dir / "interior-observation.png"
    has_interior = interior_path.exists()

    tabs_2d: list[Any] = [
        rrb.Spatial2DView(origin="camera/feature_view", name="匹配 / 特征跟踪画面"),
        rrb.Spatial2DView(origin="camera/depth_m", name="深度图 (米制, 悬停读数)"),
        rrb.Spatial2DView(origin="camera/raw_rgb", name="原始机载 RGB"),
    ]
    if has_interior:
        tabs_2d.append(rrb.Spatial2DView(origin="camera/interior_snapshot", name="入室后前向实拍"))

    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                origin="world",
                name=f"3D 机库点云与飞行轨迹 ({alts[0]:.1f}m -> {alts[-1]:.1f}m)",
            ),
            rrb.Vertical(
                rrb.Tabs(*tabs_2d),
                rrb.Vertical(
                    rrb.TimeSeriesView(origin="metrics/altitude", name="高度与距屋面距离 (m)"),
                    rrb.TimeSeriesView(origin="metrics/error_and_speed", name="水平误差 & 速度"),
                    rrb.TextLogView(origin="logs/control", name="控制状态日志"),
                    row_shares=[1.0, 1.0, 0.85],
                ),
                row_shares=[1.2, 1.25],
            ),
            column_shares=[1.35, 1.0],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="expanded"),
    )

    rr.init(f"opening_replay_{flight_dir.parent.name}")
    rr.save(str(out_rrd), default_blueprint=blueprint)

    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    if bg_cloud is not None:
        rr.log("world/hangar_rgbd_map", rr.Points3D(bg_cloud[0], colors=bg_cloud[1], radii=0.16), static=True)
    rr.log(
        "world/full_trajectory_ref",
        rr.LineStrips3D([full_traj], colors=[[150, 150, 165]], radii=0.09),
        static=True,
    )
    rr.log(
        "world/waypoints",
        rr.Points3D(
            [full_traj[0], full_traj[-1]],
            colors=[[80, 225, 120], [255, 80, 160]],
            radii=0.65,
            labels=[f"Start ({alts[0]:.1f}m)", f"End ({alts[-1]:.1f}m)"],
        ),
        static=True,
    )

    if has_interior:
        interior_jpg = encode_jpeg(interior_path, max_width=960, quality=85)
        if interior_jpg is not None:
            rr.log(
                "camera/interior_snapshot",
                rr.EncodedImage(contents=interior_jpg, media_type="image/jpeg"),
                static=True,
            )

    rr.log(
        "metrics/altitude/drone_altitude_m",
        rr.SeriesLines(colors=[80, 180, 255], names="drone_altitude (m)", widths=2.2),
        static=True,
    )
    rr.log(
        "metrics/altitude/roof_remaining_m",
        rr.SeriesLines(colors=[255, 150, 40], names="roof_remaining (m, <0=室内)", widths=2.0),
        static=True,
    )
    rr.log(
        "metrics/altitude/center_floor_range_m",
        rr.SeriesLines(colors=[130, 220, 130], names="center_floor_depth (m)", widths=1.6),
        static=True,
    )
    rr.log(
        "metrics/error_and_speed/horizontal_error_m",
        rr.SeriesLines(colors=[255, 95, 95], names="horizontal_error (m)", widths=2.0),
        static=True,
    )
    rr.log(
        "metrics/error_and_speed/horizontal_speed_mps",
        rr.SeriesLines(colors=[90, 200, 255], names="horizontal_speed (m/s)", widths=1.6),
        static=True,
    )
    rr.log(
        "metrics/error_and_speed/down_speed_mps",
        rr.SeriesLines(colors=[210, 130, 255], names="down_speed (m/s)", widths=1.8),
        static=True,
    )

    t0 = float(rows[0]["time_s"])
    prev_state: str | None = None
    traj_so_far: list[list[float]] = []

    for idx, row in enumerate(rows):
        rel_t = float(row["time_s"]) - t0
        rr.set_time("step", sequence=int(row.get("step", idx)))
        rr.set_time("time_s", duration=rel_t)

        pos = full_traj[idx]
        alt_m = pos[2]
        traj_so_far.append(pos)

        err_ne = row.get("error_ne_m") or [0.0, 0.0]
        err_m = float(math.hypot(err_ne[0], err_ne[1]))
        speed_mps = float(row.get("horizontal_speed_mps") or 0.0)
        down_mps = float(row.get("down_speed_mps") or 0.0)
        state = str(row.get("state", ""))
        entry = row.get("entry") or {}
        roof_rem = entry.get("roof_remaining_m")
        floor_rng = entry.get("minimum_center_floor_range_m")

        rr.log("world/drone/trajectory", rr.LineStrips3D([traj_so_far], colors=[[255, 165, 30]], radii=0.22))
        extra_lbl = f" | roof={roof_rem:+.1f}m" if roof_rem is not None else f" | err={err_m:.2f}m"
        rr.log(
            "world/drone/position",
            rr.Points3D(
                [pos],
                colors=[[40, 145, 255]],
                radii=0.65,
                labels=[f"#{row.get('step', idx)} {state} z={alt_m:.1f}m{extra_lbl}"],
            ),
        )

        item = items[idx] if items is not None else None
        ap = item.get("projected_aperture_enu_m") if item is not None else None
        if ap is not None:
            rr.log("world/aperture/projected_point", rr.Points3D([ap], colors=[[0, 240, 240]], radii=0.65, labels=["Opening"]))
            rr.log("world/aperture/sight_ray", rr.LineStrips3D([[pos, ap]], colors=[[0, 210, 210]], radii=0.08))

        feat_path: Path | None = None
        if item is not None and item.get("image"):
            cand = Path(item["image"])
            if cand.exists():
                feat_path = cand
        if feat_path is None and row.get("diagnostic"):
            cand = flight_dir / row["diagnostic"]
            if cand.exists():
                feat_path = cand
        if feat_path is not None:
            feat_jpg = encode_jpeg(feat_path, max_width=max_image_width, quality=80)
            if feat_jpg is not None:
                rr.log("camera/feature_view", rr.EncodedImage(contents=feat_jpg, media_type="image/jpeg"))

        if row.get("image"):
            raw_jpg = encode_jpeg(flight_dir / row["image"], max_width=min(max_image_width, 640), quality=78)
            if raw_jpg is not None:
                rr.log("camera/raw_rgb", rr.EncodedImage(contents=raw_jpg, media_type="image/jpeg"))

        if row.get("depth"):
            depth_path = flight_dir / row["depth"]
            if depth_path.exists():
                depth_clean = sanitize_depth_m(np.load(depth_path), stride=depth_stride)
                rr.log(
                    "camera/depth_m",
                    rr.DepthImage(depth_clean, meter=1.0, colormap="turbo", depth_range=depth_range),
                )

        rr.log("metrics/altitude/drone_altitude_m", rr.Scalars(alt_m))
        if roof_rem is not None and math.isfinite(float(roof_rem)):
            rr.log("metrics/altitude/roof_remaining_m", rr.Scalars(float(roof_rem)))
        if floor_rng is not None and math.isfinite(float(floor_rng)):
            rr.log("metrics/altitude/center_floor_range_m", rr.Scalars(float(floor_rng)))

        rr.log("metrics/error_and_speed/horizontal_error_m", rr.Scalars(err_m))
        rr.log("metrics/error_and_speed/horizontal_speed_mps", rr.Scalars(speed_mps))
        rr.log("metrics/error_and_speed/down_speed_mps", rr.Scalars(down_mps))

        if state != prev_state or idx % 20 == 0 or idx == len(rows) - 1:
            vp = entry.get("visual_pose") or {}
            inliers = vp.get("inliers")
            extra_log = (
                f" roof_rem={roof_rem:+.1f}m down={down_mps:.2f}m/s inliers={inliers}"
                if roof_rem is not None
                else f" err={err_m:.2f}m speed={speed_mps:.2f}m/s"
            )
            rr.log(
                "logs/control",
                rr.TextLog(f"step={int(row.get('step', idx)):03d} t={rel_t:5.1f}s z={alt_m:5.1f}m [{state}]{extra_log}"),
            )
            prev_state = state

    rr.disconnect()
    return {
        "frames": len(rows),
        "out_rrd": str(out_rrd),
        "size_bytes": out_rrd.stat().st_size,
        "altitude_range_m": [round(min(alts), 2), round(max(alts), 2)],
        "has_map": bg_cloud is not None,
        "has_interior": has_interior,
    }


def _find_target_entry(summary: dict[str, Any], target_id: str | None) -> tuple[str, dict[str, Any]]:
    targets = summary.get("targets") or []
    if not targets:
        raise ValueError("No targets listed in summary.json")
    if target_id is None:
        first = targets[0]
        return str(first["target_id"]), first
    for item in targets:
        if str(item.get("target_id")) == target_id:
            return target_id, item
    raise ValueError(f"Target {target_id!r} not found in summary.json")


def build_harbor_compare_rrd(
    baseline_dir: Path,
    method_dir: Path,
    out_rrd: Path,
    *,
    target_id: str | None = None,
    baseline_label: str = "Baseline-P",
    method_label: str = "DOB-CBF-QP",
    point_stride: int = 2,
    depth_range: tuple[float, float] = (10.0, 40.0),
) -> dict[str, Any]:
    """Export a side-by-side comparison `.rrd` for two Coastal Harbor Task 2 runs."""
    baseline_dir = Path(baseline_dir).resolve()
    method_dir = Path(method_dir).resolve()
    out_rrd = Path(out_rrd).resolve()
    out_rrd.parent.mkdir(parents=True, exist_ok=True)

    base_summary = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))
    meth_summary = json.loads((method_dir / "summary.json").read_text(encoding="utf-8"))

    resolved_target, base_target = _find_target_entry(base_summary, target_id)
    _, meth_target = _find_target_entry(meth_summary, resolved_target)

    base_tdir = baseline_dir / resolved_target
    meth_tdir = method_dir / resolved_target
    base_trace_obj = json.loads((base_tdir / "opening_servo_trace.json").read_text(encoding="utf-8"))
    meth_trace_obj = json.loads((meth_tdir / "opening_servo_trace.json").read_text(encoding="utf-8"))
    base_rows = base_trace_obj.get("trace") or []
    meth_rows = meth_trace_obj.get("trace") or []

    nc = meth_target.get("nadir_capture") or base_target.get("nadir_capture") or {}
    pts_enu: np.ndarray | None = None
    colors_rgb: np.ndarray | None = None
    nadir_depth: np.ndarray | None = None
    nadir_jpg = meth_tdir / "nadir_overview.jpg"
    nadir_npz = meth_tdir / "nadir_overview.npz"
    if not (nadir_jpg.exists() and nadir_npz.exists()):
        nadir_jpg = base_tdir / "nadir_overview.jpg"
        nadir_npz = base_tdir / "nadir_overview.npz"
    if nadir_jpg.exists() and nadir_npz.exists() and nc.get("cam_pos_ned") and nc.get("cam_rot_wxyz"):
        pts_enu, colors_rgb, nadir_depth = project_nadir_rgbd(
            nadir_jpg, nadir_npz, nc["cam_pos_ned"], nc["cam_rot_wxyz"], stride=point_stride
        )

    base_mp4 = base_tdir / "indoor_entry.mp4"
    meth_mp4 = meth_tdir / "indoor_entry.mp4"
    has_videos = base_mp4.exists() or meth_mp4.exists()

    base_stop = base_trace_obj.get("stop_reason", "")
    meth_stop = meth_trace_obj.get("stop_reason", "")
    base_alt_end = float(base_trace_obj.get("final_alt_m") or (base_rows[-1]["alt_m"] if base_rows else 0.0))
    meth_alt_end = float(meth_trace_obj.get("final_alt_m") or (meth_rows[-1]["alt_m"] if meth_rows else 0.0))

    left_tabs: list[Any] = [
        rrb.Spatial3DView(origin="world", name=f"3D {resolved_target} 破口点云 & 起终点对比"),
    ]
    meth_interior = meth_tdir / "interior_forward.jpg"
    base_interior = base_tdir / "interior_forward.jpg"
    if meth_interior.exists():
        left_tabs.append(rrb.Spatial2DView(origin="snapshots/interior_method", name=f"{method_label} 入室后前向实拍"))
    if base_interior.exists():
        left_tabs.append(rrb.Spatial2DView(origin="snapshots/interior_baseline", name=f"{baseline_label} 入室后前向实拍"))
    breach_overlay = meth_tdir / "nadir_breach_overlay.jpg"
    if not breach_overlay.exists():
        breach_overlay = base_tdir / "nadir_breach_overlay.jpg"
    if breach_overlay.exists():
        left_tabs.append(rrb.Spatial2DView(origin="snapshots/nadir_breach", name="俯视破口测量标注"))
    if nadir_depth is not None:
        left_tabs.append(rrb.Spatial2DView(origin="snapshots/nadir_depth", name="俯视米制深度图 (悬停读数)"))

    has_dob_series = any(
        isinstance(r.get("dob_est_ned"), list) and len(r["dob_est_ned"]) >= 3 for r in (*base_rows, *meth_rows)
    )
    has_pose_traj = any(
        isinstance(r.get("pose_ned"), list) and len(r["pose_ned"]) >= 3 for r in (*base_rows, *meth_rows)
    )

    bottom_right_tabs: list[Any] = [
        rrb.TimeSeriesView(origin="metrics/wind_comp", name="侧向抗风指令 & DOB/CBF 补偿强度"),
    ]
    if has_dob_series:
        bottom_right_tabs.append(rrb.TimeSeriesView(origin="metrics/dob_est_mps", name="DOB 实时风扰动估计 (m/s)"))
    bottom_right_tabs.append(rrb.TextLogView(origin="logs/compare", name="实验对照事件日志"))

    bottom_row = rrb.Horizontal(
        rrb.Tabs(*left_tabs),
        rrb.Vertical(
            rrb.TimeSeriesView(
                origin="metrics/altitude_m",
                name=f"高度对比 (m): {baseline_label} {base_alt_end:.1f}m vs {method_label} {meth_alt_end:.1f}m",
            ),
            rrb.TimeSeriesView(origin="metrics/error_m", name="水平对准误差对比 (m)"),
            rrb.Tabs(*bottom_right_tabs),
            row_shares=[1.0, 1.0, 1.0],
        ),
        column_shares=[1.05, 1.25],
    )

    if has_videos:
        top_row = rrb.Horizontal(
            rrb.Spatial2DView(origin="video/baseline", name=f"{baseline_label} ({base_stop})"),
            rrb.Spatial2DView(origin="video/method", name=f"{method_label} ({meth_stop})"),
            column_shares=[1.0, 1.0],
        )
        root_layout: Any = rrb.Vertical(top_row, bottom_row, row_shares=[1.0, 1.25])
    else:
        root_layout = bottom_row

    blueprint = rrb.Blueprint(
        root_layout,
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="expanded"),
    )

    rr.init(f"harbor_compare_{resolved_target}")
    rr.save(str(out_rrd), default_blueprint=blueprint)

    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    if pts_enu is not None and colors_rgb is not None and pts_enu.shape[0] > 0:
        rr.log(f"world/{resolved_target}_roof", rr.Points3D(pts_enu, colors=colors_rgb, radii=0.12), static=True)

    start_ned = nc.get("drone_pos_ned")
    base_end_ned = base_trace_obj.get("final_pose_ned")
    meth_end_ned = meth_trace_obj.get("final_pose_ned")

    start_enu = ned_to_enu(start_ned) if start_ned else None
    if start_enu is not None:
        rr.log(
            "world/endpoints/start",
            rr.Points3D([start_enu], colors=[[100, 200, 255]], radii=0.65, labels=[f"共同起点 ({start_enu[2]:.1f}m)"]),
            static=True,
        )
    if base_end_ned:
        base_end_enu = ned_to_enu(base_end_ned)
        rr.log(
            "world/endpoints/baseline_final",
            rr.Points3D(
                [base_end_enu],
                colors=[[255, 75, 75]],
                radii=0.75,
                labels=[f"{baseline_label} 终态: {base_end_enu[2]:.1f}m ({base_stop})"],
            ),
            static=True,
        )
        if start_enu is not None:
            rr.log(
                "world/endpoints/displacement_baseline",
                rr.LineStrips3D([[start_enu, base_end_enu]], colors=[[255, 80, 80]], radii=0.14),
                static=True,
            )
    if meth_end_ned:
        meth_end_enu = ned_to_enu(meth_end_ned)
        rr.log(
            "world/endpoints/method_final",
            rr.Points3D(
                [meth_end_enu],
                colors=[[60, 235, 120]],
                radii=0.75,
                labels=[f"{method_label} 终态: {meth_end_enu[2]:.1f}m ({meth_stop})"],
            ),
            static=True,
        )
        if start_enu is not None:
            rr.log(
                "world/endpoints/displacement_method",
                rr.LineStrips3D([[start_enu, meth_end_enu]], colors=[[60, 235, 120]], radii=0.16),
                static=True,
            )

    wind_ned = meth_summary.get("wind_ned_mps") or base_summary.get("wind_ned_mps")
    if start_enu is not None and wind_ned and len(wind_ned) == 3:
        wind_enu = np.asarray(ned_to_enu(wind_ned), dtype=np.float64)
        wind_speed = float(np.linalg.norm(wind_enu))
        if wind_speed > 0.1:
            unit = wind_enu / wind_speed
            arrow_vec = (unit * 6.0).tolist()
            perp = np.array([-unit[1], unit[0], 0.0])
            base_origin = np.array([start_enu[0], start_enu[1], max(start_enu[2] - 6.0, 12.0)]) - unit * 12.0
            origins = [(base_origin + perp * offset).tolist() for offset in (-4.0, 0.0, 4.0)]
            rr.log(
                "world/wind_arrows",
                rr.Arrows3D(
                    origins=origins,
                    vectors=[arrow_vec] * 3,
                    colors=[[0, 210, 255]] * 3,
                    radii=0.18,
                    labels=["", f"原生侧风 {wind_speed:.1f} m/s", ""],
                ),
                static=True,
            )

    if meth_interior.exists():
        jpg = encode_jpeg(meth_interior, max_width=960, quality=84)
        if jpg is not None:
            rr.log("snapshots/interior_method", rr.EncodedImage(contents=jpg, media_type="image/jpeg"), static=True)
    if base_interior.exists():
        jpg = encode_jpeg(base_interior, max_width=960, quality=84)
        if jpg is not None:
            rr.log("snapshots/interior_baseline", rr.EncodedImage(contents=jpg, media_type="image/jpeg"), static=True)
    if breach_overlay.exists():
        jpg = encode_jpeg(breach_overlay, max_width=960, quality=84)
        if jpg is not None:
            rr.log("snapshots/nadir_breach", rr.EncodedImage(contents=jpg, media_type="image/jpeg"), static=True)
    if nadir_depth is not None:
        depth_clean = sanitize_depth_m(nadir_depth, max_m=80.0)
        rr.log(
            "snapshots/nadir_depth",
            rr.DepthImage(depth_clean, meter=1.0, colormap="turbo", depth_range=depth_range),
            static=True,
        )

    rr.log(
        "metrics/altitude_m/baseline",
        rr.SeriesLines(colors=[255, 85, 85], names=f"{baseline_label} 高度 (m)", widths=2.2),
        static=True,
    )
    rr.log(
        "metrics/altitude_m/method",
        rr.SeriesLines(colors=[60, 235, 120], names=f"{method_label} 高度 (m)", widths=2.4),
        static=True,
    )
    rr.log(
        "metrics/error_m/baseline",
        rr.SeriesLines(colors=[255, 85, 85], names=f"{baseline_label} 水平误差 (m)", widths=2.2),
        static=True,
    )
    rr.log(
        "metrics/error_m/method",
        rr.SeriesLines(colors=[60, 235, 120], names=f"{method_label} 水平误差 (m)", widths=2.4),
        static=True,
    )
    rr.log(
        "metrics/wind_comp/baseline_cmd_y",
        rr.SeriesLines(colors=[255, 110, 110], names=f"{baseline_label} 侧向指令 cmd_y (m/s)", widths=1.8),
        static=True,
    )
    rr.log(
        "metrics/wind_comp/method_cmd_y",
        rr.SeriesLines(colors=[60, 235, 120], names=f"{method_label} 侧向指令 cmd_y (m/s)", widths=2.0),
        static=True,
    )
    rr.log(
        "metrics/wind_comp/method_intervention",
        rr.SeriesLines(colors=[255, 200, 60], names=f"{method_label} DOB/CBF 补偿幅度 (m/s)", widths=2.0),
        static=True,
    )
    if has_dob_series:
        rr.log("metrics/dob_est_mps/north", rr.SeriesLines(colors=[90, 180, 255], names="DOB 北向 dN (m/s)", widths=1.6), static=True)
        rr.log("metrics/dob_est_mps/east", rr.SeriesLines(colors=[255, 180, 50], names="DOB 东向 dE (m/s)", widths=2.2), static=True)
        rr.log("metrics/dob_est_mps/down", rr.SeriesLines(colors=[180, 130, 255], names="DOB 垂向 dD (m/s)", widths=1.5), static=True)
        rr.log("metrics/dob_est_mps/norm", rr.SeriesLines(colors=[60, 235, 120], names="DOB 总扰动 ||d|| (m/s)", widths=2.0), static=True)

    base_vid_offset = _compute_video_time_offset_s(base_target, base_trace_obj)
    meth_vid_offset = _compute_video_time_offset_s(meth_target, meth_trace_obj)
    if base_mp4.exists():
        _log_video_asset("video/baseline", base_mp4, time_offset_s=base_vid_offset)
    if meth_mp4.exists():
        _log_video_asset("video/method", meth_mp4, time_offset_s=meth_vid_offset)

    for tag, label, rows, stop_reason, succeeded, color_rgb in [
        ("baseline", baseline_label, base_rows, base_stop, bool(base_trace_obj.get("succeeded")), [255, 85, 85]),
        ("method", method_label, meth_rows, meth_stop, bool(meth_trace_obj.get("succeeded")), [60, 235, 120]),
    ]:
        prev_phase: str | None = None
        traj_pts: list[list[float]] = []
        for idx, r in enumerate(rows):
            t_s = float(r["t_s"])
            rr.set_time("time_s", duration=t_s)
            rr.log(f"metrics/altitude_m/{tag}", rr.Scalars(float(r["alt_m"])))
            if r.get("err_horiz_m") is not None:
                rr.log(f"metrics/error_m/{tag}", rr.Scalars(float(r["err_horiz_m"])))
            cmd = r.get("cmd_body") or [0.0, 0.0, 0.0]
            rr.log(f"metrics/wind_comp/{tag}_cmd_y", rr.Scalars(float(cmd[1])))
            if tag == "method" and r.get("cbf_intervention") is not None:
                rr.log("metrics/wind_comp/method_intervention", rr.Scalars(float(r["cbf_intervention"])))

            pose_ned = r.get("pose_ned")
            if isinstance(pose_ned, list) and len(pose_ned) >= 3:
                pt_enu = ned_to_enu(pose_ned[:3])
                traj_pts.append(pt_enu)
                rr.log(f"world/trajectories/{tag}", rr.LineStrips3D([traj_pts], colors=[color_rgb], radii=0.2))
                rr.log(
                    f"world/drones/{tag}",
                    rr.Points3D([pt_enu], colors=[color_rgb], radii=0.55, labels=[f"{label} z={pt_enu[2]:.1f}m"]),
                )

            dob_ned = r.get("dob_est_ned")
            if tag == "method" and isinstance(dob_ned, list) and len(dob_ned) >= 3:
                dn, de, dd = float(dob_ned[0]), float(dob_ned[1]), float(dob_ned[2])
                rr.log("metrics/dob_est_mps/north", rr.Scalars(dn))
                rr.log("metrics/dob_est_mps/east", rr.Scalars(de))
                rr.log("metrics/dob_est_mps/down", rr.Scalars(dd))
                rr.log("metrics/dob_est_mps/norm", rr.Scalars(float(math.sqrt(dn * dn + de * de + dd * dd))))

            phase = str(r.get("phase", ""))
            is_last = idx == len(rows) - 1
            if phase != prev_phase or is_last:
                suffix = f" --> {'SUCCESS' if succeeded else 'STOP'}: {stop_reason}" if is_last else ""
                rr.log(
                    "logs/compare",
                    rr.TextLog(
                        f"[{label}] t={t_s:5.1f}s phase={phase} alt={float(r['alt_m']):.2f}m "
                        f"err={r.get('err_horiz_m')} detected={r.get('detected')}{suffix}",
                        level="WARN" if (is_last and not succeeded) else "INFO",
                    ),
                )
                prev_phase = phase

    rr.disconnect()
    return {
        "target_id": resolved_target,
        "baseline_steps": len(base_rows),
        "method_steps": len(meth_rows),
        "out_rrd": str(out_rrd),
        "size_bytes": out_rrd.stat().st_size,
        "has_videos": has_videos,
        "has_point_cloud": pts_enu is not None and pts_enu.shape[0] > 0,
        "has_pose_traj": has_pose_traj,
        "has_dob_series": has_dob_series,
        "video_time_offsets_s": {"baseline": round(base_vid_offset, 3), "method": round(meth_vid_offset, 3)},
    }


def build_harbor_entry_rrd(run_dir: Path, out_rrd: Path, *, target_id: str | None = None) -> dict[str, Any]:
    """Replay one continuous Task 2 sortie on the recorder's wall-clock timeline."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    target_id, target = _find_target_entry(summary, target_id)
    folder = run_dir / target_id
    video = folder / "indoor_entry.mp4"
    video_meta = target["entry"].get("video") or {}
    start = video_meta.get("first_frame_wall_s")
    if start is None or not video.is_file():
        raise ValueError(f"{target_id} has no timed video. Run with --record-video.")
    video_mono = video_meta.get("frame_monotonic_s") or []
    frame_times_s = [float(ts) - video_mono[0] for ts in video_mono]
    video_wall = np.asarray(video_meta.get("frame_wall_s") or [], dtype=float)
    wall_adjusted = bool(not video_mono and np.any(np.diff(video_wall) < 0.0))
    if not video_mono and not wall_adjusted:
        frame_times_s = (video_wall - start).tolist()
    phases = (
        ("approach_servo_trace.json", "远端斜向抵近"),
        ("roof_handoff_trace.json", "屋顶上方交接"),
        ("opening_servo_trace.json", "俯视对准与入室"),
        ("exit_servo_trace.json", "原路退出"),
    )
    samples: list[tuple[float, str, dict[str, Any]]] = []
    last_frame = 0
    for name, phase in phases:
        path = folder / name
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            rows = data["trace"] if isinstance(data, dict) else data
            if not rows:
                continue
            if video_mono:
                elapsed = [float(row["monotonic_s"]) - video_mono[0] for row in rows]
            elif wall_adjusted:
                # Legacy wall clocks can step backwards mid-flight. Keep native
                # MP4 frame order and anchor each phase with its first frame.
                begin = last_frame + int(np.argmin(np.abs(video_wall[last_frame:] - rows[0]["wall_s"])))
                fps = float(video_meta["fps"])
                if "t_s" in rows[0]:
                    elapsed = [begin / fps + float(row["t_s"]) - float(rows[0]["t_s"]) for row in rows]
                else:
                    end = begin + int(np.argmin(np.abs(video_wall[begin:] - rows[-1]["wall_s"])))
                    elapsed = np.linspace(begin / fps, end / fps, len(rows)).tolist()
                last_frame = min(int(elapsed[-1] * fps), len(video_wall) - 1)
            else:
                elapsed = [float(row["wall_s"]) - start for row in rows]
            samples.extend((time_s, phase, row) for time_s, row in zip(elapsed, rows))
    samples.sort(key=lambda sample: sample[0])
    # Keep the remote hover visible, but skip idle model loading at the start of playback.
    clip_start_s = max(0.0, samples[0][0] - 3.0) if samples else 0.0

    nadir = target.get("nadir_capture") or {}
    has_cloud = all(nadir.get(key) for key in ("cam_pos_ned", "cam_rot_wxyz"))
    images = [
        (stem, name, jpg)
        for stem, name in (("oblique_far", "远端斜视"), ("nadir_breach_overlay", "顶视净空"), ("interior_forward", "室内前视"))
        if (jpg := encode_jpeg(folder / f"{stem}.jpg")) is not None
    ]
    tabs = [rrb.Spatial3DView(origin="world", name="航迹与屋顶点云")]
    tabs.extend(rrb.Spatial2DView(origin=f"snapshots/{stem}", name=name) for stem, name, _ in images)
    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Spatial2DView(origin="video", name=f"{target_id} 全程飞行"),
            rrb.Horizontal(
                rrb.Tabs(*tabs),
                rrb.Vertical(
                    rrb.TimeSeriesView(origin="metrics/altitude_m", name="飞行高度 (m)"),
                    rrb.TextLogView(origin="logs/flight", name="飞行阶段"),
                ),
            ),
            row_shares=[1.35, 1.0],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="expanded", timeline="time_s"),
    )
    out_rrd.parent.mkdir(parents=True, exist_ok=True)
    rr.init(f"harbor_entry_{target_id}")
    rr.save(str(out_rrd), default_blueprint=blueprint)
    try:
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        if has_cloud:
            points, colors, _ = project_nadir_rgbd(
                folder / "nadir_overview.jpg", folder / "nadir_overview.npz",
                nadir["cam_pos_ned"], nadir["cam_rot_wxyz"], stride=2,
            )
            has_cloud = points.shape[0] > 0
            if has_cloud:
                rr.log("world/roof", rr.Points3D(points, colors=colors, radii=0.12), static=True)
        for stem, _, jpg in images:
            rr.log(f"snapshots/{stem}", rr.EncodedImage(contents=jpg, media_type="image/jpeg"), static=True)
        video_end = _log_video_asset(
            "video", video, time_offset_s=-clip_start_s, start_at_s=clip_start_s,
            frame_times_s=frame_times_s or None,
        )
        points = []
        previous_phase = None
        for elapsed, phase, row in samples:
            rr.set_time("time_s", duration=elapsed - clip_start_s)
            phase = {"align": "俯视对准", "descend": "通过净空后穿顶"}.get(row.get("phase"), phase)
            if phase != previous_phase:
                rr.log("logs/flight", rr.TextLog(phase))
                previous_phase = phase
            rr.log("metrics/altitude_m", rr.Scalars(float(row["alt_m"])))
            point = ned_to_enu(row["pose_ned"])
            points.append(point)
            rr.log("world/drone", rr.Points3D([point], colors=[[64, 220, 166]], radii=0.5))
        if len(points) >= 2:
            rr.log("world/route", rr.LineStrips3D([points], colors=[[64, 220, 166]], radii=0.11), static=True)
    finally:
        rr.disconnect()
    return {
        "target_id": target_id, "out_rrd": str(out_rrd), "trace_samples": len(samples),
        "playback_duration_s": round(video_end, 3), "video_clip_start_s": round(clip_start_s, 3),
        "has_point_cloud": has_cloud,
        "timing_source": "monotonic" if video_mono else ("presentation" if wall_adjusted or not frame_times_s else "wall"),
    }


def _encode_labeled_card(
    img_path: Path | None,
    banner: str,
    *,
    canvas_w: int = 800,
    canvas_h: int = 460,
    accent_bgr: tuple[int, int, int] = (139, 116, 100),
    quality: int = 90,
) -> bytes | None:
    """Render any aspect-ratio image inside a fixed landscape card so header font never shrinks."""
    if img_path is None or not img_path.is_file():
        return None
    img = cv2.imread(str(img_path))
    if img is None:
        return None

    bar_h = 54
    body_h = max(60, canvas_h - bar_h)
    pad = 10
    avail_w = max(40, canvas_w - pad * 2)
    avail_h = max(40, body_h - pad * 2)

    h, w = img.shape[:2]
    scale = min(avail_w / float(max(1, w)), avail_h / float(max(1, h)))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=interp)

    body = np.full((body_h, canvas_w, 3), (249, 245, 241), dtype=np.uint8)  # BGR of #F1F5F9
    y0 = (body_h - nh) // 2
    x0 = (canvas_w - nw) // 2
    body[y0 : y0 + nh, x0 : x0 + nw] = resized

    bar = Image.new("RGB", (canvas_w, bar_h), (248, 250, 252))
    draw = ImageDraw.Draw(bar)
    draw.rectangle((0, 0, 6, bar_h - 1), fill=(100, 116, 139))
    font = _load_hud_font(25, bold=True)
    bbox = draw.textbbox((0, 0), banner, font=font)
    ty = (bar_h - (bbox[3] - bbox[1])) // 2 - bbox[1]
    draw.text((18 - bbox[0], ty), banner, font=font, fill=(15, 23, 42))
    draw.line((0, bar_h - 1, canvas_w, bar_h - 1), fill=(226, 232, 240), width=1)
    bar_bgr = np.asarray(bar, dtype=np.uint8)[:, :, ::-1]

    out = np.vstack((bar_bgr, body))
    ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return bytes(buf) if ok else None


def _read_json_if_exists(path: Path | None) -> Any:
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


_CN_VALUE_MAP: dict[str, str] = {
    "direct_approach": "直接抵近观测",
    "reposition_opposite": "绕飞至对侧观测",
    "reposition_left_90": "左侧绕飞换位",
    "reposition_right_90": "右侧绕飞换位",
    "visible_far": "远距可见",
    "visible_clear": "清晰可见",
    "occluded": "存在遮挡",
    "confirmed": "确认受损",
    "intact": "外观完好",
    "severe": "重度毁伤",
    "moderate": "中度受损",
    "mild": "轻度受损",
    "none": "无明显损伤",
    "range_confirmed": "已抵近至近景观测位",
    "standoff_settled": "已稳态悬停于观测位",
    "enter": "允许穿顶入室",
    "abort": "净空不足，取消入室",
    "blocked_abort": "净空不足，取消入室",
    "interior_reached": "已完成室内取证",
    "autonomous_coordinate_free": "自主沿线扫描",
    "roof": "屋顶破损区",
    "central deck breach": "船体中部甲板破口",
    "deck": "甲板区域",
    "cabin": "驾驶舱/上层甲板",
    "wing": "机翼区域",
    "folded wing": "折断机翼",
    "fuselage": "机身区域",
    "tail": "尾翼区域",
    "runway": "跑道道面",
    "crater": "跑道弹坑",
    "eave": "屋檐结构",
    "wall": "墙体区域",
}


def _cn_label(value: Any, default: str = "-") -> str:
    if value is None or value == "":
        return default
    s = str(value).strip()
    if s in _CN_VALUE_MAP:
        return _CN_VALUE_MAP[s]
    low = s.lower()
    if low in _CN_VALUE_MAP:
        return _CN_VALUE_MAP[low]
    return s


def _wrap_pil_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int) -> list[str]:
    """Character/word aware wrapping for Chinese + English text in Pillow."""
    lines: list[str] = []
    for para in str(text).splitlines():
        para = para.strip()
        if not para:
            continue
        cur = ""
        for ch in para:
            cand = cur + ch
            bbox = draw.textbbox((0, 0), cand, font=font)
            if (bbox[2] - bbox[0]) <= max_width or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = ch
        if cur:
            lines.append(cur)
    return lines


def _damage_badge(level: Any, level_zh: Any = None) -> str | None:
    """Return clean Chinese damage label without Dx codes or color styling."""
    lvl = str(level or "").strip().upper()
    zh = str(level_zh or "").strip()
    if not lvl and not zh:
        return None
    if lvl == "D2" or "重度" in zh:
        return "重度毁伤"
    if lvl == "D1" or "轻度" in zh or "中度" in zh:
        return zh or "轻度受损"
    if lvl == "D0" or "完好" in zh:
        return "外观完好"
    return zh or lvl


def _render_decision_card(
    stage_tag: str,
    title: str,
    *,
    source_tag: str = "",
    badge: str | None = None,
    kv_rows: list[tuple[str, str]] | None = None,
    sections: list[tuple[str, str]] | None = None,
    width: int = 840,
    height: int = 440,
    quality: int = 92,
) -> bytes:
    """Render a fixed-size monochrome Chinese info card so font size never jumps across stages."""
    pad_x = 34
    inner_w = width - pad_x * 2
    tag_font = _load_hud_font(15, bold=True)
    src_font = _load_hud_font(15, bold=False)
    title_font = _load_hud_font(26, bold=True)
    badge_font = _load_hud_font(17, bold=True)
    kv_key_font = _load_hud_font(18, bold=True)
    kv_val_font = _load_hud_font(18, bold=False)
    sec_title_font = _load_hud_font(18, bold=True)
    body_font = _load_hud_font(18, bold=False)

    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))

    tb = probe.textbbox((0, 0), title, font=title_font)
    title_h = tb[3] - tb[1]

    raw_keys = [str(k) for k, _ in (kv_rows or [])]
    shared_kw = max(
        (probe.textbbox((0, 0), k, font=kv_key_font)[2] - probe.textbbox((0, 0), k, font=kv_key_font)[0] + 24 for k in raw_keys),
        default=124,
    )
    shared_kw = max(124, shared_kw)
    measured_kv: list[tuple[str, list[str], int]] = []
    for k, v in kv_rows or []:
        k_txt = f"{k}"
        v_lines = _wrap_pil_text(probe, v, kv_val_font, max(180, inner_w - shared_kw - 32)) or ["-"]
        measured_kv.append((k_txt, v_lines, shared_kw))

    measured_sec: list[tuple[str, list[str]]] = []
    for stitle, sbody in sections or []:
        wrapped = _wrap_pil_text(probe, sbody, body_font, inner_w - 36)
        if not wrapped:
            continue
        measured_sec.append((stitle, wrapped))

    # Keep exact fixed canvas dimensions across stages (only expand if rare long text overflows)
    needed_h = 24 + 28 + 14 + title_h + 18
    if measured_kv:
        needed_h += sum(len(vl) * 28 + 16 for _, vl, _ in measured_kv) + 24
    for _, wrapped in measured_sec:
        needed_h += 28 + len(wrapped) * 30 + 38
    canvas_h = max(height, needed_h + 16)

    img = Image.new("RGB", (width, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Neutral monochrome border (zero colors)
    draw.rounded_rectangle((1, 1, width - 2, canvas_h - 2), radius=10, fill=(255, 255, 255), outline=(226, 232, 240), width=1)

    # Top metadata strip: neutral stage tag (left) + source label (right)
    cy = 24
    st_b = draw.textbbox((0, 0), stage_tag, font=tag_font)
    st_w = (st_b[2] - st_b[0]) + 20
    st_h = 26
    draw.rounded_rectangle((pad_x, cy, pad_x + st_w, cy + st_h), radius=6, fill=(241, 245, 249), outline=(203, 213, 225), width=1)
    draw.text(
        (pad_x + 10 - st_b[0], cy + (st_h - (st_b[3] - st_b[1])) // 2 - st_b[1]),
        stage_tag,
        font=tag_font,
        fill=(51, 65, 85),
    )
    if source_tag:
        sb = draw.textbbox((0, 0), source_tag, font=src_font)
        sw = sb[2] - sb[0]
        draw.text(
            (width - pad_x - sw - sb[0], cy + (st_h - (sb[3] - sb[1])) // 2 - sb[1]),
            source_tag,
            font=src_font,
            fill=(100, 116, 139),
        )
    cy += st_h + 14

    # Title + optional neutral monochrome status tag on the right
    draw.text((pad_x - tb[0], cy - tb[1]), title, font=title_font, fill=(15, 23, 42))
    if badge:
        b_text = badge if isinstance(badge, str) else str(badge[0])
        bb = draw.textbbox((0, 0), b_text, font=badge_font)
        bw = (bb[2] - bb[0]) + 22
        bh = 30
        bx = width - pad_x - bw
        by = cy + max(0, (title_h - bh) // 2)
        draw.rounded_rectangle((bx, by, bx + bw, by + bh), radius=6, fill=(241, 245, 249), outline=(148, 163, 184), width=1)
        draw.text(
            (bx + 11 - bb[0], by + (bh - (bb[3] - bb[1])) // 2 - bb[1]),
            b_text,
            font=badge_font,
            fill=(15, 23, 42),
        )
    cy += title_h + 16
    draw.line((pad_x, cy, width - pad_x, cy), fill=(226, 232, 240), width=1)
    cy += 16

    # Structured monochrome key-value rows
    if measured_kv:
        kv_block_h = sum(len(vl) * 28 + 16 for _, vl, _ in measured_kv) + 8
        draw.rounded_rectangle(
            (pad_x, cy, width - pad_x, cy + kv_block_h),
            radius=8,
            fill=(248, 250, 252),
            outline=(226, 232, 240),
            width=1,
        )
        ry = cy + 12
        for idx_r, (k_txt, v_lines, kw) in enumerate(measured_kv):
            if idx_r > 0:
                draw.line((pad_x + 16, ry - 8, width - pad_x - 16, ry - 8), fill=(226, 232, 240), width=1)
            kb = draw.textbbox((0, 0), k_txt, font=kv_key_font)
            draw.text((pad_x + 18 - kb[0], ry - kb[1]), k_txt, font=kv_key_font, fill=(100, 116, 139))
            for idx_l, line in enumerate(v_lines):
                vb = draw.textbbox((0, 0), line, font=kv_val_font)
                draw.text((pad_x + 18 + kw - vb[0], ry + idx_l * 28 - vb[1]), line, font=kv_val_font, fill=(15, 23, 42))
            ry += len(v_lines) * 28 + 16
        cy += kv_block_h + 16

    # Clean monochrome narrative block
    for stitle, wrapped in measured_sec:
        sb = draw.textbbox((0, 0), stitle, font=sec_title_font)
        draw.text((pad_x - sb[0], cy - sb[1]), stitle, font=sec_title_font, fill=(51, 65, 85))
        cy += 28
        box_h = len(wrapped) * 30 + 22
        draw.rounded_rectangle(
            (pad_x, cy, width - pad_x, cy + box_h),
            radius=8,
            fill=(248, 250, 252),
            outline=(226, 232, 240),
            width=1,
        )
        draw.rectangle((pad_x + 1, cy + 10, pad_x + 4, cy + box_h - 10), fill=(148, 163, 184))
        ty = cy + 12
        for line in wrapped:
            lb = draw.textbbox((0, 0), line, font=body_font)
            draw.text((pad_x + 18 - lb[0], ty - lb[1]), line, font=body_font, fill=(30, 41, 59))
            ty += 30
        cy += box_h + 14

    bgr = np.asarray(img, dtype=np.uint8)[:, :, ::-1]
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return bytes(buf) if ok else b""


def _render_selector_card(
    stage_tag: str,
    title: str,
    sel: dict[str, Any] | None,
    *,
    source_tag: str = "来源：视觉语言模型",
    kv_extra: list[tuple[str, str]] | None = None,
    sections_extra: list[tuple[str, str]] | None = None,
) -> bytes:
    kv: list[tuple[str, str]] = list(kv_extra or [])
    sections: list[tuple[str, str]] = []
    badge: str | None = None
    if sel:
        badge = _damage_badge(sel.get("lora_level"), sel.get("lora_damage_level_zh"))
        if sel.get("located_part"):
            kv.append(("定位部位", _cn_label(sel["located_part"])))
        basis = sel.get("lora_basis") or sel.get("reasoning")
        if basis:
            sections.append(("视觉语言模型判定依据", str(basis)))
    if sections_extra:
        sections.extend(sections_extra)
    return _render_decision_card(
        stage_tag,
        title,
        source_tag=source_tag,
        badge=badge,
        kv_rows=kv,
        sections=sections,
    )


def _extract_yaw_deg(row: dict[str, Any]) -> float | None:
    pose = row.get("pose_ned")
    if isinstance(pose, (list, tuple)) and len(pose) >= 4 and pose[3] is not None:
        val = float(pose[3])
        if math.isfinite(val):
            return math.degrees(val)
    return None


def _compute_legacy_video_frame_times(
    video_path: Path,
    video_meta: dict[str, Any],
    total_timeline_s: float,
    servo_start_s: float,
) -> tuple[list[float] | None, str]:
    """Return per-frame timestamps for AssetVideo alignment."""
    video_mono = video_meta.get("frame_monotonic_s") or []
    if video_mono:
        m0 = float(video_mono[0])
        return [float(t) - m0 for t in video_mono], "monotonic"
    if video_meta.get("live_duration_s") is not None:
        return None, "presentation_1x"
    fps = float(video_meta.get("fps") or 20.0)
    n_frames = int(video_meta.get("frames") or 0)
    if n_frames <= 0:
        cap = cv2.VideoCapture(str(video_path))
        try:
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            cap.release()
    if n_frames <= 1 or total_timeline_s <= 0.5:
        return None, "presentation"
    native_dur = (n_frames - 1) / max(1.0, fps)
    if abs(native_dur - total_timeline_s) / max(1.0, total_timeline_s) <= 0.10:
        return None, "presentation"
    # Legacy videos without monotonic logs may have clock-jump speedup during servo;
    # keep pre-servo hover 1:1 when feasible and stretch remaining frames onto the real timeline.
    pre_frames = min(max(0, int(round(servo_start_s * fps))), n_frames - 2)
    if pre_frames > 0 and servo_start_s < total_timeline_s * 0.65:
        pre_t = [i / fps for i in range(pre_frames)]
        rem_t = np.linspace(servo_start_s, total_timeline_s, n_frames - pre_frames).tolist()
        return pre_t + rem_t, "rescaled_legacy"
    return np.linspace(0.0, total_timeline_s, n_frames).tolist(), "rescaled_legacy"


def build_mission_showcase_rrd(
    run_dir: Path,
    out_rrd: Path,
    *,
    target_id: str | None = None,
    view: str | None = None,
) -> dict[str, Any]:
    """Build a unified multi-window Rerun showcase .rrd for Task 1, Task 2, or Task 3 runs.

    Displays synchronized dual-view flight MP4, stage-switching detection/selection overlay,
    Stage-1 -> Stage-2 tracking template card, live Markdown VLM/LoRA damage assessment panel,
    stage-colored 3D ENU trajectory (+ roof point cloud when available), and range/altitude/matching curves.
    """
    summary_path = run_dir / "summary.json"
    summary: dict[str, Any]
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if "trials" in summary:
            task_kind = "task1"
        elif "targets" in summary:
            task_kind = "task2"
        elif any(k in summary for k in ("scan_mode", "surface_mode", "frames")):
            task_kind = "task3"
        else:
            raise ValueError(f"Unrecognized summary.json schema in {run_dir}")
    else:
        # Support Task 1 runs whose flight & recording completed before summary.json was written
        ep_candidates = sorted((run_dir / "captures").glob("*/*/flight.mp4"))
        if not ep_candidates:
            raise FileNotFoundError(f"Neither summary.json nor captures/*/*/flight.mp4 found in {run_dir}")
        picked_mp4 = ep_candidates[0]
        for cand in ep_candidates:
            cand_tid, cand_view = cand.parent.parent.name, cand.parent.name
            if target_id and cand_tid != target_id:
                continue
            if view and cand_view != view:
                continue
            picked_mp4 = cand
            break
        ep_dir_fb = picked_mp4.parent
        tr_fb = _read_json_if_exists(ep_dir_fb / "servo_trace.json") or {}
        cap_fb = cv2.VideoCapture(str(picked_mp4))
        try:
            fps_fb = float(cap_fb.get(cv2.CAP_PROP_FPS) or 20.0)
            n_fb = int(cap_fb.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            cap_fb.release()
        dur_fb = (n_fb / fps_fb) if (fps_fb > 0 and n_fb > 0) else 0.0
        summary = {
            "trials": [
                {
                    "target_id": ep_dir_fb.parent.name,
                    "view_regime": ep_dir_fb.name,
                    "final_depth_m": tr_fb.get("final_depth_m"),
                    "collisions": None,
                    "verdict": None,
                    "vlm_plan_log": [],
                    "vlm_assessment": {},
                    "video": {
                        "path": str(picked_mp4),
                        "duration_s": round(dur_fb, 2),
                        "has_baked_reticle": True,
                    },
                    "_partial_no_summary": True,
                }
            ]
        }
        task_kind = "task1"

    # Collect unified artifacts across Task 1 / Task 2 / Task 3
    video_path: Path
    video_meta: dict[str, Any]
    display_name: str
    task_label: str
    trace_segments: list[tuple[str, list[int], list[dict[str, Any]], dict[str, Any] | None]] = []
    # Events: (t_s, selection_card_bytes | None, template_card_bytes | None, decision_card_bytes | None)
    visual_events: list[tuple[float, bytes | None, bytes | None, bytes | None]] = []
    static_snapshots: list[tuple[str, str, bytes]] = []
    roof_cloud: tuple[np.ndarray, np.ndarray] | None = None
    midrange_event_info: dict[str, Any] = {}
    servo_start_hint_s = 0.0
    total_timeline_s = 0.0
    mono_origin: float | None = None

    STAGE_COLORS: dict[str, list[int]] = {
        "whole": [70, 175, 250],
        "part": [255, 115, 70],
        "handoff": [110, 225, 235],
        "opening": [64, 220, 155],
        "exit": [185, 130, 255],
        "scan": [64, 220, 155],
    }

    if task_kind == "task1":
        trials = summary.get("trials") or []
        chosen = None
        for tr in trials:
            if target_id and tr.get("target_id") != target_id:
                continue
            if view and tr.get("view_regime") != view and tr.get("condition") != view:
                continue
            chosen = tr
            break
        if chosen is None:
            if not trials:
                raise ValueError(f"No trials found in {run_dir / 'summary.json'}")
            chosen = trials[0]
        tid = str(chosen.get("target_id") or "target")
        display_name = tid
        task_label = "部件抵近巡检"
        video_meta = chosen.get("video") or {}
        video_path = Path(video_meta["path"]) if video_meta.get("path") else (run_dir / "captures" / tid / "direct" / "flight.mp4")
        ep_dir = video_path.parent
        trace_obj = _read_json_if_exists(ep_dir / "servo_trace.json") or {}
        rows = trace_obj.get("trace") or []
        mr = trace_obj.get("midrange_reselect") or {}

        # Determine timeline origin
        video_mono = video_meta.get("frame_monotonic_s") or []
        plan_log = chosen.get("vlm_plan_log") or []
        plan_ms = sum(float(p.get("latency_ms", 0.0)) for p in plan_log if isinstance(p, dict))
        first_frame_wall = video_meta.get("first_frame_wall_s")
        if video_mono:
            mono_origin = float(video_mono[0])
            servo_start_hint_s = (float(rows[0]["monotonic_s"]) - mono_origin) if rows else 0.0
        else:
            wall_delta = (
                float(rows[0]["wall_s"]) - float(first_frame_wall)
                if (rows and first_frame_wall is not None and rows[0].get("wall_s") is not None)
                else 0.0
            )
            if chosen.get("_partial_no_summary") and rows and rows[0].get("monotonic_s") is not None:
                trace_span_s = float(rows[-1]["monotonic_s"]) - float(rows[0]["monotonic_s"])
                vid_dur_s = float(video_meta.get("duration_s") or 0.0)
                servo_start_hint_s = max(0.0, vid_dur_s - trace_span_s - 2.0)
            else:
                expected_pre = (plan_ms / 1000.0 + 1.0) if plan_ms > 0 else 2.0
                if 0.0 <= wall_delta <= 35.0 and abs(wall_delta - expected_pre) <= 4.5:
                    servo_start_hint_s = wall_delta
                else:
                    servo_start_hint_s = expected_pre
            if rows and rows[0].get("monotonic_s") is not None:
                mono_origin = float(rows[0]["monotonic_s"]) - servo_start_hint_s

        if rows and mono_origin is not None:
            # Split into whole vs part segments
            mr_step = mr.get("step")
            if isinstance(mr_step, int) and 0 < mr_step < len(rows) - 1:
                trace_segments.append(("whole", STAGE_COLORS["whole"], rows[: mr_step + 1], None))
                trace_segments.append(("part", STAGE_COLORS["part"], rows[mr_step + 1 :], mr))
            else:
                trace_segments.append(("whole", STAGE_COLORS["whole"], rows, None))
            total_timeline_s = float(rows[-1]["monotonic_s"]) - mono_origin + 1.5
        else:
            total_timeline_s = float(video_meta.get("duration_s") or 0.0)

        # Build Task 1 cards & Markdown events
        r1_sel_meta = _read_json_if_exists(ep_dir / "selector_round1" / "selector_metadata.json")
        mid_sel_meta = _read_json_if_exists(ep_dir / "selector_midrange" / "selector_metadata.json") or (mr.get("selector") if isinstance(mr, dict) else None)

        r1_overlay = _encode_labeled_card(
            ep_dir / "selector_round1" / "selector_overlay.jpg"
            if (ep_dir / "selector_round1" / "selector_overlay.jpg").is_file()
            else ep_dir / "round1_far.jpg",
            "远端整目标检测框",
            accent_bgr=(235, 99, 37),
        )
        r1_tmpl = _encode_labeled_card(
            ep_dir / "selector_round1" / "whole_crop.jpg",
            "整目标跟踪模板",
            accent_bgr=(235, 99, 37),
        )
        plan_kv: list[tuple[str, str]] = [
            ("巡检任务", task_label),
        ]
        plan_secs: list[tuple[str, str]] = []
        if plan_log and isinstance(plan_log[0], dict):
            pres = plan_log[0].get("result") or {}
            plan_kv.append(("规划动作", _cn_label(pres.get("recommended_maneuver"))))
            plan_kv.append(("目标识别", f"{pres.get('target_type', '-')} · {_cn_label(pres.get('part_visibility'))}"))
            reason = pres.get("reasoning") or pres.get("observed_side_description")
            if reason:
                plan_secs.append(("视觉语言模型规划依据", str(reason)))
        else:
            plan_kv.append(("当前动作", "远端锁定整目标，启动视觉伺服抵近"))
        card_start = _render_selector_card(
            "阶段 1",
            "远端目标锁定与视角规划",
            r1_sel_meta,
            source_tag="来源：视觉语言模型 + 目标检测",
            kv_extra=plan_kv,
            sections_extra=plan_secs,
        )
        visual_events.append((0.0, r1_overlay, r1_tmpl, card_start))

        mr_step = mr.get("step") if isinstance(mr, dict) else None
        if isinstance(mr_step, int) and rows and mono_origin is not None and mr_step < len(rows) - 1:
            t_mid_start = float(rows[mr_step]["monotonic_s"]) - mono_origin
            t_mid_end = float(rows[mr_step + 1]["monotonic_s"]) - mono_origin
            midrange_event_info = {
                "t_start_s": round(t_mid_start, 2),
                "t_end_s": round(t_mid_end, 2),
                "depth_m": mr.get("depth_m"),
                "status": mr.get("status"),
            }
            card_wait = _render_decision_card(
                "中距评估",
                "悬停开展中距损伤研判",
                source_tag="来源：视觉语言模型",
                badge="正在分析中",
                kv_rows=[
                    ("当前状态", "已悬停稳态，等待视觉语言模型返回局部定位"),
                ],
                sections=[(
                    "分析内容",
                    "依据中距清晰画面评估目标毁伤程度，并精定位受损部位以切换近距跟踪模板。",
                )],
            )
            visual_events.append((t_mid_start, None, None, card_wait))
            mid_overlay = _encode_labeled_card(
                ep_dir / "selector_midrange" / "selector_overlay.jpg",
                "受损部位定位框",
            )
            mid_tmpl = _encode_labeled_card(
                ep_dir / "selector_midrange" / "damage_template.jpg",
                "受损部位跟踪模板",
            )
            card_mid = _render_selector_card(
                "阶段 2",
                "中距损伤研判与模板切换",
                mid_sel_meta,
                source_tag="来源：视觉语言模型",
                kv_extra=[
                    ("模板切换", "整目标模板 → 受损部位模板"),
                ],
            )
            visual_events.append((t_mid_end, mid_overlay, mid_tmpl, card_mid))

        # Final close-up assessment
        close_jpg = ep_dir / "round2_close.jpg"
        vlm_ass = (chosen.get("vlm_assessment") or {}).get("result") or {}
        final_lvl = chosen.get("final_lora_level") or vlm_ass.get("lora_level")
        final_zh = vlm_ass.get("lora_damage_level_zh")
        final_d = chosen.get("final_depth_m")
        if chosen.get("_partial_no_summary") and not vlm_ass:
            final_kv = [
                ("近景观测距离", f"{float(final_d):.1f} m" if isinstance(final_d, (int, float)) else "-"),
                ("取证状态", "已完成近景高清取证"),
            ]
            final_secs = [("说明", "飞行与近景拍照已完整完成；最后一步远端视觉语言模型复核因服务器断连中断。")]
            final_badge = "近景取证完成"
        else:
            final_kv = [
                ("近景观测距离", f"{float(final_d):.1f} m" if isinstance(final_d, (int, float)) else "-"),
                ("最终核查结论", f"{_cn_label(chosen.get('verdict'))}（全程零碰撞）" if chosen.get("collisions", 0) == 0 else _cn_label(chosen.get("verdict"))),
            ]
            ev_text = vlm_ass.get("observed_evidence") or vlm_ass.get("lora_basis") or vlm_ass.get("reasoning")
            final_secs = [("视觉语言模型近景复核依据", str(ev_text))] if ev_text else []
            final_badge = _damage_badge(final_lvl, final_zh)
        card_final = _render_decision_card(
            "阶段 3",
            "近景高清取证与最终定损",
            source_tag="来源：视觉语言模型",
            badge=final_badge,
            kv_rows=final_kv,
            sections=final_secs,
        )
        close_card = _encode_labeled_card(close_jpg, "近景高清取证画面", accent_bgr=(105, 150, 5))
        t_final = max(0.0, total_timeline_s - 1.2)
        visual_events.append((t_final, close_card, None, card_final))

        for stem, label, p in (
            ("round1_far", "远景原图", ep_dir / "round1_far.jpg"),
            ("midrange_rgb", "中距选框原图", ep_dir / "selector_midrange" / "selector_overlay.jpg"),
            ("round2_close", "近景特写", close_jpg),
        ):
            jpg = encode_jpeg(p, max_width=1024)
            if jpg is not None:
                static_snapshots.append((stem, label, jpg))

    elif task_kind == "task2":
        tid, target = _find_target_entry(summary, target_id)
        display_name = tid
        task_label = "穿顶入室巡检"
        ep_dir = run_dir / tid
        video_meta = (target.get("entry") or {}).get("video") or {}
        video_path = Path(video_meta["path"]) if video_meta.get("path") else (ep_dir / "indoor_entry.mp4")
        video_mono = video_meta.get("frame_monotonic_s") or []

        ap_obj = _read_json_if_exists(ep_dir / "approach_servo_trace.json") or {}
        ap_rows = ap_obj.get("trace") or []
        ho_rows = _read_json_if_exists(ep_dir / "roof_handoff_trace.json") or []
        op_obj = _read_json_if_exists(ep_dir / "opening_servo_trace.json") or {}
        op_rows = op_obj.get("trace") or []
        ex_obj = _read_json_if_exists(ep_dir / "exit_servo_trace.json") or {}
        ex_rows = ex_obj.get("trace") or []
        mr = ap_obj.get("midrange_reselect") or {}

        if video_mono:
            mono_origin = float(video_mono[0])
            servo_start_hint_s = (float(ap_rows[0]["monotonic_s"]) - mono_origin) if ap_rows else 0.0
            total_timeline_s = float(video_mono[-1]) - mono_origin
        else:
            all_first = ap_rows or op_rows
            if all_first and all_first[0].get("monotonic_s") is not None:
                mono_origin = float(all_first[0]["monotonic_s"]) - 3.0
                servo_start_hint_s = 3.0
            all_last = ex_rows or op_rows or ho_rows or ap_rows
            total_timeline_s = (
                (float(all_last[-1]["monotonic_s"]) - mono_origin + 1.0)
                if (all_last and mono_origin is not None)
                else float(video_meta.get("duration_s") or 0.0)
            )

        mr_step = mr.get("step") if isinstance(mr, dict) else None
        if ap_rows:
            if isinstance(mr_step, int) and 0 < mr_step < len(ap_rows) - 1:
                trace_segments.append(("whole", STAGE_COLORS["whole"], ap_rows[: mr_step + 1], None))
                trace_segments.append(("part", STAGE_COLORS["part"], ap_rows[mr_step + 1 :], mr))
            else:
                trace_segments.append(("whole", STAGE_COLORS["whole"], ap_rows, None))
        if isinstance(ho_rows, list) and ho_rows:
            trace_segments.append(("handoff", STAGE_COLORS["handoff"], ho_rows, None))
        if op_rows:
            trace_segments.append(("opening", STAGE_COLORS["opening"], op_rows, None))
        if ex_rows:
            trace_segments.append(("exit", STAGE_COLORS["exit"], ex_rows, None))

        # Roof 3D point cloud
        nadir = target.get("nadir_capture") or {}
        if all(nadir.get(k) for k in ("cam_pos_ned", "cam_rot_wxyz")):
            pts, cols, _ = project_nadir_rgbd(
                ep_dir / "nadir_overview.jpg",
                ep_dir / "nadir_overview.npz",
                nadir["cam_pos_ned"],
                nadir["cam_rot_wxyz"],
                stride=2,
            )
            if pts.shape[0] > 0:
                roof_cloud = (pts, cols)

        # Build Task 2 cards & Markdown events
        r1_sel = _read_json_if_exists(ep_dir / "selector" / "selector_metadata.json")
        mid_sel = _read_json_if_exists(ep_dir / "selector_midrange" / "selector_metadata.json") or (mr.get("selector") if isinstance(mr, dict) else None)

        r1_overlay = _encode_labeled_card(
            ep_dir / "selector" / "selector_overlay.jpg"
            if (ep_dir / "selector" / "selector_overlay.jpg").is_file()
            else ep_dir / "oblique_far.jpg",
            "远端建筑整目标检测框",
            accent_bgr=(235, 99, 37),
        )
        r1_tmpl = _encode_labeled_card(
            ep_dir / "selector" / "whole_crop.jpg",
            "整建筑跟踪模板",
            accent_bgr=(235, 99, 37),
        )
        card_start = _render_selector_card(
            "阶段 1",
            "远端建筑锁定与抵近",
            r1_sel,
            source_tag="来源：机载目标检测",
            kv_extra=[
                ("巡检任务", task_label),
                ("当前动作", "远端锁定建筑整目标，抵近排查屋顶破损"),
            ],
        )
        visual_events.append((0.0, r1_overlay, r1_tmpl, card_start))

        if isinstance(mr_step, int) and ap_rows and mono_origin is not None and mr_step < len(ap_rows) - 1:
            t_mid_start = float(ap_rows[mr_step]["monotonic_s"]) - mono_origin
            t_mid_end = float(ap_rows[mr_step + 1]["monotonic_s"]) - mono_origin
            midrange_event_info = {
                "t_start_s": round(t_mid_start, 2),
                "t_end_s": round(t_mid_end, 2),
                "depth_m": mr.get("depth_m"),
                "status": mr.get("status"),
            }
            visual_events.append((
                t_mid_start,
                None,
                None,
                _render_decision_card(
                    "中距评估",
                    "悬停定位屋顶破口",
                    source_tag="来源：视觉语言模型",
                    badge="正在分析中",
                    kv_rows=[
                        ("当前状态", "已悬停稳态，等待视觉语言模型定位屋顶破口"),
                    ],
                ),
            ))
            mid_overlay = _encode_labeled_card(
                ep_dir / "selector_midrange" / "selector_overlay.jpg",
                "屋顶破口定位框",
            )
            mid_tmpl = _encode_labeled_card(
                ep_dir / "selector_midrange" / "damage_template.jpg",
                "屋顶破口跟踪模板",
            )
            card_mid = _render_selector_card(
                "阶段 2",
                "中距破口定位与模板切换",
                mid_sel,
                source_tag="来源：视觉语言模型",
                kv_extra=[
                    ("模板切换", "整建筑模板 → 屋顶破口模板"),
                ],
            )
            visual_events.append((t_mid_end, mid_overlay, mid_tmpl, card_mid))

        # Nadir measurement + entry
        meas = target.get("measurement") or {}
        if op_rows and mono_origin is not None:
            t_nadir = max(0.0, float(op_rows[0]["monotonic_s"]) - mono_origin - 0.5)
            nadir_card = _encode_labeled_card(
                ep_dir / "nadir_breach_overlay.jpg",
                "顶视破口净空检测",
                accent_bgr=(148, 136, 13),
            )
            passable = bool(meas.get("passable"))
            w_m = meas.get("measured_width_m")
            l_m = meas.get("measured_length_m")
            a_m2 = meas.get("measured_area_m2")
            clr_m = meas.get("max_clearance_radius_m")
            size_txt = (
                f"{float(w_m):.1f} m × {float(l_m):.1f} m（面积约 {float(a_m2):.1f} m²）"
                if isinstance(w_m, (int, float)) and isinstance(l_m, (int, float)) and isinstance(a_m2, (int, float))
                else "-"
            )
            clr_txt = f"{float(clr_m):.2f} m" if isinstance(clr_m, (int, float)) else "-"
            card_nadir = _render_decision_card(
                "阶段 3",
                "顶视破口净空评估与穿顶入室",
                source_tag="来源：机载深度视觉几何测量",
                badge="净空充足 · 允许入室" if passable else "净空不足 · 取消入室",
                kv_rows=[
                    ("破口尺寸", size_txt),
                    ("最大净空半径", clr_txt),
                    ("通行决策", _cn_label(meas.get("decision"))),
                ],
                sections=[("当前动作", "机载深度相机测得破口满足安全净空，对准破口中心垂直穿顶进入室内。")],
            )
            visual_events.append((t_nadir, nadir_card, None, card_nadir))

        ent = target.get("entry") or {}
        if ex_rows and mono_origin is not None:
            t_int = max(0.0, float(ex_rows[0]["monotonic_s"]) - mono_origin - 1.0)
            int_card = _encode_labeled_card(
                ep_dir / "interior_forward.jpg",
                "室内悬停前视取证",
                accent_bgr=(105, 150, 5),
            )
            ex_sum = ent.get("exit_summary") or {}
            in_alt = ent.get("final_interior_alt_m")
            ex_alt = ex_sum.get("final_alt_m")
            card_int = _render_decision_card(
                "阶段 4",
                "室内取证与垂直安全退出",
                source_tag="来源：机载自主控制",
                badge="已完成入室取证",
                kv_rows=[
                    ("室内取证高度", f"{float(in_alt):.1f} m" if isinstance(in_alt, (int, float)) else "-"),
                    ("垂直退出高度", f"{float(ex_alt):.1f} m" if isinstance(ex_alt, (int, float)) else "-"),
                    ("飞行安全", "全程零碰撞" if ent.get("collisions", 0) == 0 else f"碰撞 {ent.get('collisions')} 次"),
                ],
            )
            visual_events.append((t_int, int_card, None, card_int))

        for stem, label, p in (
            ("oblique_far", "远端斜视", ep_dir / "oblique_far.jpg"),
            ("midrange_sel", "中距选框", ep_dir / "selector_midrange" / "selector_overlay.jpg"),
            ("nadir_breach_overlay", "顶视净空", ep_dir / "nadir_breach_overlay.jpg"),
            ("interior_forward", "室内前视", ep_dir / "interior_forward.jpg"),
        ):
            jpg = encode_jpeg(p, max_width=1024)
            if jpg is not None:
                static_snapshots.append((stem, label, jpg))

    else:  # task3
        tid = str(summary.get("target_id") or "line_target")
        display_name = tid
        surface_mode = str(summary.get("surface_mode") or "line")
        task_label = f"{'屋檐' if surface_mode == 'eave' else '跑道'}沿线巡检"
        video_meta = summary.get("video") or {}
        video_path = Path(video_meta["path"]) if video_meta.get("path") else (run_dir / "line_inspection.mp4")
        ap_dir = run_dir / "approach"
        ap_obj = _read_json_if_exists(ap_dir / "approach_servo_trace.json") or {}
        ap_rows = ap_obj.get("trace") or []
        mr = ap_obj.get("midrange_reselect") or {}

        video_mono = video_meta.get("frame_monotonic_s") or []
        first_frame_wall = video_meta.get("first_frame_wall_s")
        if video_mono:
            mono_origin = float(video_mono[0])
            servo_start_hint_s = (float(ap_rows[0]["monotonic_s"]) - mono_origin) if ap_rows else 0.0
            total_timeline_s = float(video_mono[-1]) - mono_origin
        else:
            wall_delta = (
                float(ap_rows[0]["wall_s"]) - float(first_frame_wall)
                if (ap_rows and first_frame_wall is not None and ap_rows[0].get("wall_s") is not None)
                else 8.0
            )
            servo_start_hint_s = float(np.clip(wall_delta, 0.0, 25.0))
            if ap_rows and ap_rows[0].get("monotonic_s") is not None:
                mono_origin = float(ap_rows[0]["monotonic_s"]) - servo_start_hint_s
            total_timeline_s = float(summary.get("flight_duration_s") or video_meta.get("duration_s") or 0.0)

        mr_step = mr.get("step") if isinstance(mr, dict) else None
        if ap_rows:
            if isinstance(mr_step, int) and 0 < mr_step < len(ap_rows) - 1:
                trace_segments.append(("whole", STAGE_COLORS["whole"], ap_rows[: mr_step + 1], None))
                trace_segments.append(("part", STAGE_COLORS["part"], ap_rows[mr_step + 1 :], mr))
            else:
                trace_segments.append(("whole", STAGE_COLORS["whole"], ap_rows, None))

        # Add scan frames as trajectory points in scan segment
        scan_frames = summary.get("frames") or []
        scan_rows: list[dict[str, Any]] = []
        for fr in scan_frames:
            cap_info = fr.get("capture") or {}
            pos = cap_info.get("drone_pos_ned")
            t_s = fr.get("t_s")
            if pos is not None and t_s is not None and mono_origin is not None:
                scan_rows.append({
                    "monotonic_s": mono_origin + float(t_s),
                    "pose_ned": list(pos),
                    "alt_m": -float(pos[2]),
                    "depth_m": None,
                })
        if scan_rows:
            trace_segments.append(("scan", STAGE_COLORS["scan"], scan_rows, None))

        r1_sel = _read_json_if_exists(ap_dir / "selector" / "selector_metadata.json")
        mid_sel = _read_json_if_exists(ap_dir / "selector_midrange" / "selector_metadata.json") or (mr.get("selector") if isinstance(mr, dict) else None)
        r1_overlay = _encode_labeled_card(
            ap_dir / "selector" / "selector_overlay.jpg"
            if (ap_dir / "selector" / "selector_overlay.jpg").is_file()
            else ap_dir / "oblique_far.jpg",
            "远端整目标检测框",
            accent_bgr=(235, 99, 37),
        )
        r1_tmpl = _encode_labeled_card(
            ap_dir / "selector" / "whole_crop.jpg",
            "整目标跟踪模板",
            accent_bgr=(235, 99, 37),
        )
        visual_events.append((
            0.0,
            r1_overlay,
            r1_tmpl,
            _render_selector_card(
                "阶段 1",
                "远端目标锁定与抵近",
                r1_sel,
                source_tag="来源：机载目标检测",
                kv_extra=[
                    ("巡检任务", task_label),
                    ("当前动作", "锁定线状目标，抵近准备沿线扫描"),
                ],
            ),
        ))

        if isinstance(mr_step, int) and ap_rows and mono_origin is not None and mr_step < len(ap_rows) - 1:
            t_mid_start = float(ap_rows[mr_step]["monotonic_s"]) - mono_origin
            t_mid_end = float(ap_rows[mr_step + 1]["monotonic_s"]) - mono_origin
            midrange_event_info = {
                "t_start_s": round(t_mid_start, 2),
                "t_end_s": round(t_mid_end, 2),
                "depth_m": mr.get("depth_m"),
                "status": mr.get("status"),
            }
            visual_events.append((
                t_mid_start,
                None,
                None,
                _render_decision_card(
                    "中距评估",
                    "悬停确认受损区段",
                    source_tag="来源：视觉语言模型",
                    badge="正在分析中",
                    kv_rows=[
                        ("当前状态", "已悬停稳态，等待视觉语言模型定位受损区段"),
                    ],
                ),
            ))
            mid_overlay = _encode_labeled_card(
                ap_dir / "selector_midrange" / "selector_overlay.jpg",
                "受损区段定位框",
            )
            mid_tmpl = _encode_labeled_card(
                ap_dir / "selector_midrange" / "damage_template.jpg",
                "受损区段跟踪模板",
            )
            visual_events.append((
                t_mid_end,
                mid_overlay,
                mid_tmpl,
                _render_selector_card(
                    "阶段 2",
                    "中距损伤研判与模板切换",
                    mid_sel,
                    source_tag="来源：视觉语言模型",
                    kv_extra=[
                        ("模板切换", "整目标模板 → 受损区段模板"),
                    ],
                ),
            ))

        metrics = summary.get("metrics") or {}
        t_scan_start = (
            float(ap_rows[-1]["monotonic_s"]) - mono_origin
            if (ap_rows and mono_origin is not None)
            else max(0.0, total_timeline_s * 0.4)
        )
        grid_card = _encode_labeled_card(
            run_dir / "line_inspection_grid.jpg",
            "沿线损毁扫描总览",
            accent_bgr=(105, 150, 5),
        )
        cov_pct = float(metrics.get("effective_coverage_ratio", 0.0)) * 100.0
        card_scan = _render_decision_card(
            "阶段 3",
            "自主沿线扫描与损毁统计",
            source_tag="来源：机载深度视觉检测",
            badge=f"有效覆盖率 {cov_pct:.1f}%",
            kv_rows=[
                ("扫描方式", f"{_cn_label(summary.get('scan_mode'))}（采样 {summary.get('num_frames', len(scan_frames))} 帧）"),
                ("漏拍段数", f"{metrics.get('missed_segment_count', 0)} 段"),
                ("损毁区段 (m)", f"{metrics.get('predicted_damage_intervals_m', [])}"),
                ("飞行安全", "全程零碰撞" if summary.get("collisions", 0) == 0 else f"碰撞 {summary.get('collisions')} 次"),
            ],
        )
        visual_events.append((t_scan_start, grid_card, None, card_scan))

        for stem, label, p in (
            ("oblique_far", "远端斜视", ap_dir / "oblique_far.jpg"),
            ("midrange_sel", "中距选框", ap_dir / "selector_midrange" / "selector_overlay.jpg"),
            ("line_grid", "沿线总览图", run_dir / "line_inspection_grid.jpg"),
        ):
            jpg = encode_jpeg(p, max_width=1024)
            if jpg is not None:
                static_snapshots.append((stem, label, jpg))

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found for showcase: {video_path}")

    frame_times_s, timing_source = _compute_legacy_video_frame_times(
        video_path, video_meta, total_timeline_s, servo_start_hint_s,
    )

    spatial_tabs: list[Any] = [rrb.Spatial3DView(origin="world", name="3D 航迹与态势")]
    for stem, label, _ in static_snapshots:
        spatial_tabs.append(rrb.Spatial2DView(origin=f"snapshots/{stem}", name=label))

    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial2DView(origin="video/flight", name=f"{task_label} · 全程双视角"),
                rrb.Vertical(
                    rrb.Spatial2DView(origin="perception/selection", name="目标选框与定位切换"),
                    rrb.Spatial2DView(origin="perception/template", name="当前跟踪模板卡片"),
                    row_shares=[1.0, 1.0],
                ),
                column_shares=[1.85, 1.0],
            ),
            rrb.Horizontal(
                rrb.Tabs(*spatial_tabs),
                rrb.Vertical(
                    rrb.TimeSeriesView(origin="metrics/range_alt", name="目标距离与飞行高度 (m)"),
                    rrb.TimeSeriesView(origin="metrics/servo", name="机身偏航响应 (°)"),
                    row_shares=[1.0, 1.0],
                ),
                rrb.Spatial2DView(origin="decision/report", name="自主感知与决策信息"),
                column_shares=[1.05, 0.95, 1.35],
            ),
            row_shares=[1.30, 1.05],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="expanded", timeline="time_s"),
    )

    out_rrd.parent.mkdir(parents=True, exist_ok=True)
    rr.init(out_rrd.stem)
    rr.save(str(out_rrd), default_blueprint=blueprint)
    try:
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        # Series styling (separated by stage so hover pauses never draw misleading diagonal ramps)
        rr.log("metrics/range_alt/altitude_m", rr.SeriesLines(colors=[[45, 185, 145]], names=["飞行高度 (m)"], widths=[2.0]), static=True)
        rr.log("metrics/range_alt/stage1_dist_m", rr.SeriesLines(colors=[[59, 130, 246]], names=["阶段1 · 整目标距离 (m)"], widths=[2.0]), static=True)
        rr.log("metrics/range_alt/stage2_dist_m", rr.SeriesLines(colors=[[234, 88, 12]], names=["阶段2 · 受损部位距离 (m)"], widths=[2.0]), static=True)
        rr.log("metrics/servo/yaw_delta_deg", rr.SeriesLines(colors=[[124, 58, 237]], names=["机身偏航角变化 (°)"], widths=[2.0]), static=True)

        if roof_cloud is not None:
            pts, cols = roof_cloud
            rr.log("world/roof_cloud", rr.Points3D(pts, colors=cols, radii=0.12), static=True)
        for stem, _, jpg in static_snapshots:
            rr.log(f"snapshots/{stem}", rr.EncodedImage(contents=jpg, media_type="image/jpeg"), static=True)

        video_end_s = _log_video_asset("video/flight", video_path, frame_times_s=frame_times_s)

        # Only overlay vector reticle + error arrow when video has exact monotonic frame timestamps
        # AND does not already have the subtle reticle/arrow baked into FrontCamera frames.
        draw_vector_reticle = (
            timing_source in {"monotonic", "presentation_1x"}
            and not bool(video_meta.get("has_baked_reticle"))
        )
        cap_dim = cv2.VideoCapture(str(video_path))
        try:
            vid_w = float(cap_dim.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280.0)
            vid_h = float(cap_dim.get(cv2.CAP_PROP_FRAME_HEIGHT) or 400.0)
        finally:
            cap_dim.release()
        tile_w = vid_w * 0.5
        tile_h = min(360.0, vid_h)
        front_x0 = tile_w
        front_y0 = max(0.0, vid_h - tile_h)
        reticle_cx = front_x0 + tile_w * 0.5
        reticle_cy = front_y0 + tile_h * 0.5
        if draw_vector_reticle:
            rr.log(
                "video/flight/reticle",
                rr.LineStrips2D(
                    [
                        [[reticle_cx - 8.0, reticle_cy], [reticle_cx + 8.0, reticle_cy]],
                        [[reticle_cx, reticle_cy - 8.0], [reticle_cx, reticle_cy + 8.0]],
                    ],
                    colors=[[225, 232, 240, 165], [225, 232, 240, 165]],
                    radii=[0.5, 0.5],
                    draw_order=10.0,
                ),
                static=True,
            )

        # Log dynamic perception cards & crisp rendered decision cards
        visual_events.sort(key=lambda item: item[0])
        for t_ev, sel_jpg, tmpl_jpg, report_jpg in visual_events:
            rr.set_time("time_s", duration=max(0.0, float(t_ev)))
            if sel_jpg is not None:
                rr.log("perception/selection", rr.EncodedImage(contents=sel_jpg, media_type="image/jpeg"))
            if tmpl_jpg is not None:
                rr.log("perception/template", rr.EncodedImage(contents=tmpl_jpg, media_type="image/jpeg"))
            if report_jpg:
                rr.log("decision/report", rr.EncodedImage(contents=report_jpg, media_type="image/jpeg"))

        # Log 3D stage routes + dynamic drone + curves + FrontCamera error arrow
        total_trace_samples = 0
        yaw0_deg: float | None = None
        milestone_pts: list[list[float]] = []
        milestone_colors: list[list[int]] = []
        milestone_labels: list[str] = []
        arrow_active = False

        for seg_idx, (seg_name, seg_color, seg_rows, _seg_meta) in enumerate(trace_segments):
            seg_pts: list[list[float]] = []
            last_alt_val: float | None = None
            last_yaw_val: float | None = None
            for row in seg_rows:
                if row.get("pose_ned") is None:
                    continue
                if mono_origin is not None and row.get("monotonic_s") is not None:
                    t_s = float(row["monotonic_s"]) - mono_origin
                else:
                    t_s = servo_start_hint_s + float(row.get("t_s", 0.0))
                pt = ned_to_enu(row["pose_ned"])
                seg_pts.append(pt)
                rr.set_time("time_s", duration=max(0.0, t_s))
                rr.log("world/drone", rr.Points3D([pt], colors=[seg_color], radii=0.65))
                cx_val, cy_val = row.get("cx"), row.get("cy")
                if (
                    draw_vector_reticle
                    and cx_val is not None
                    and cy_val is not None
                    and math.isfinite(float(cx_val))
                    and math.isfinite(float(cy_val))
                ):
                    u_px = front_x0 + (float(np.clip(float(cx_val), -1.0, 1.0)) + 1.0) * 0.5 * (tile_w - 1.0)
                    v_px = front_y0 + (float(np.clip(float(cy_val), -1.0, 1.0)) + 1.0) * 0.5 * (tile_h - 1.0)
                    dx_px = u_px - reticle_cx
                    dy_px = v_px - reticle_cy
                    dist_px = math.hypot(dx_px, dy_px)
                    if dist_px >= 12.0:
                        scale = max(0.0, (dist_px - 11.0) / dist_px)
                        rr.log(
                            "video/flight/servo_arrow",
                            rr.Arrows2D(
                                origins=[[reticle_cx, reticle_cy]],
                                vectors=[[dx_px * scale, dy_px * scale]],
                                colors=[[250, 238, 125, 185]],
                                radii=[0.55],
                                draw_order=12.0,
                            ),
                        )
                        arrow_active = True
                    elif arrow_active:
                        rr.log("video/flight/servo_arrow", rr.Clear(recursive=False))
                        arrow_active = False
                elif arrow_active:
                    rr.log("video/flight/servo_arrow", rr.Clear(recursive=False))
                    arrow_active = False
                if row.get("alt_m") is not None and math.isfinite(float(row["alt_m"])):
                    last_alt_val = float(row["alt_m"])
                    rr.log("metrics/range_alt/altitude_m", rr.Scalars(last_alt_val))
                # Prefer smoothed effective control depth to avoid raw through-hole depth spikes;
                # log into stage-specific series so stage-1 and stage-2 never interpolate across hover.
                raw_eff = row.get("eff_depth_m")
                dist_val = (
                    float(raw_eff)
                    if (raw_eff is not None and math.isfinite(float(raw_eff)) and float(raw_eff) > 0.0)
                    else (
                        float(row["depth_m"])
                        if (row.get("depth_m") is not None and math.isfinite(float(row["depth_m"])) and float(row["depth_m"]) > 0.0)
                        else None
                    )
                )
                if dist_val is not None:
                    if seg_name == "whole":
                        rr.log("metrics/range_alt/stage1_dist_m", rr.Scalars(dist_val))
                    elif seg_name == "part":
                        rr.log("metrics/range_alt/stage2_dist_m", rr.Scalars(dist_val))
                yaw_d = _extract_yaw_deg(row)
                if yaw_d is not None:
                    if yaw0_deg is None:
                        yaw0_deg = yaw_d
                    last_yaw_val = ((yaw_d - yaw0_deg + 180.0) % 360.0) - 180.0
                    rr.log("metrics/servo/yaw_delta_deg", rr.Scalars(last_yaw_val))
                total_trace_samples += 1

            # Hold altitude/yaw flat across midrange hover and clear arrow cleanly
            if seg_name == "whole" and midrange_event_info.get("t_start_s") is not None:
                t_ms = float(midrange_event_info["t_start_s"])
                t_me = float(midrange_event_info.get("t_end_s") or t_ms)
                if arrow_active:
                    rr.set_time("time_s", duration=max(0.0, t_ms + 0.05))
                    rr.log("video/flight/servo_arrow", rr.Clear(recursive=False))
                    arrow_active = False
                if t_me - t_ms > 0.2:
                    rr.set_time("time_s", duration=max(0.0, t_me - 0.05))
                    if last_alt_val is not None:
                        rr.log("metrics/range_alt/altitude_m", rr.Scalars(last_alt_val))
                    if last_yaw_val is not None:
                        rr.log("metrics/servo/yaw_delta_deg", rr.Scalars(last_yaw_val))

            if len(seg_pts) >= 2:
                rr.log(
                    f"world/route/{seg_idx:02d}_{seg_name}",
                    rr.LineStrips3D([seg_pts], colors=[seg_color], radii=0.14),
                    static=True,
                )
            if seg_pts:
                if seg_idx == 0:
                    milestone_pts.append(seg_pts[0])
                    milestone_colors.append([70, 175, 250])
                    milestone_labels.append("起点")
                if seg_name == "part":
                    milestone_pts.append(seg_pts[0])
                    milestone_colors.append([255, 115, 70])
                    milestone_labels.append("中距切换")
                if seg_idx == len(trace_segments) - 1:
                    milestone_pts.append(seg_pts[-1])
                    milestone_colors.append([140, 220, 70])
                    milestone_labels.append("终点")

        if milestone_pts:
            rr.log(
                "world/milestones",
                rr.Points3D(milestone_pts, colors=milestone_colors, labels=milestone_labels, radii=0.8),
                static=True,
            )
    finally:
        rr.disconnect()

    return {
        "task_kind": task_kind,
        "target_id": display_name,
        "out_rrd": str(out_rrd),
        "size_bytes": out_rrd.stat().st_size,
        "trace_samples": total_trace_samples,
        "visual_events": len(visual_events),
        "has_point_cloud": roof_cloud is not None,
        "playback_duration_s": round(video_end_s, 3),
        "timing_source": timing_source,
        "midrange_event": midrange_event_info,
    }


def _find_rerun_cli() -> str:
    sibling = Path(sys.executable).resolve().parent / "rerun"
    if sibling.exists():
        return str(sibling)
    found = shutil.which("rerun")
    if found:
        return found
    raise FileNotFoundError("Could not locate `rerun` CLI binary. Install `rerun-sdk` in the active environment.")


def serve_rrd(rrd_path: Path, *, web_port: int = 9090, grpc_port: int = 9876) -> int:
    """Host an `.rrd` recording via Rerun's HTTP web viewer + gRPC server."""
    rerun_bin = _find_rerun_cli()
    url = f"http://127.0.0.1:{web_port}/?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A{grpc_port}%2Fproxy"
    print(f"Serving {rrd_path} in browser at: {url}", flush=True)
    proc = subprocess.run(
        [
            rerun_bin,
            "--serve-web",
            "--web-viewer-port",
            str(web_port),
            "--port",
            str(grpc_port),
            str(rrd_path),
        ],
        check=False,
    )
    return int(proc.returncode)


def _add_serve_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--serve", action="store_true", help="导出后立即启动 Rerun 网页查看器（适合 WSL/远程浏览器）")
    parser.add_argument("--web-port", type=int, default=9090, help="网页查看器 HTTP 端口，默认 9090")
    parser.add_argument("--grpc-port", type=int, default=9876, help="Rerun gRPC 数据流端口，默认 9876")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rerun 离线多模态回放与实验对照工具")
    sub = parser.add_subparsers(dest="command", required=True)

    p_open = sub.add_parser("opening", help="回放洞口对准或穿洞入室控制目录（含 signals.jsonl 与 RGB-D）")
    p_open.add_argument("--flight-dir", type=Path, required=True, help="控制记录目录（包含 signals.jsonl）")
    p_open.add_argument("--out", type=Path, default=None, help="输出 .rrd 路径，默认写入 <flight-dir>/rerun/replay.rrd")
    p_open.add_argument("--max-image-width", type=int, default=800, help="2D 画面 JPEG 最大宽度像素，默认 800")
    p_open.add_argument("--depth-stride", type=int, default=2, help="深度图降采样步长，默认 2")
    p_open.add_argument("--depth-range", type=float, nargs=2, default=(5.0, 75.0), metavar=("MIN_M", "MAX_M"), help="深度图着色范围（米）")
    _add_serve_args(p_open)

    p_entry = sub.add_parser("harbor-entry", help="回放单机任务 2 远端抵近、穿顶入室与退出")
    p_entry.add_argument("--run-dir", type=Path, required=True)
    p_entry.add_argument("--target", default=None)
    p_entry.add_argument("--out", type=Path, required=True)
    _add_serve_args(p_entry)

    p_show = sub.add_parser("mission-showcase", help="统一多窗口 Rerun 回放（自动适配任务 1/2/3：视频+选框+模板切换+大模型定损+3D航迹+曲线）")
    p_show.add_argument("--run-dir", type=Path, required=True, help="包含 summary.json 的任务输出目录")
    p_show.add_argument("--target", default=None, help="目标 ID（默认取首项）")
    p_show.add_argument("--view", default=None, help="任务 1 视角名（如 direct / occluded）")
    p_show.add_argument("--out", type=Path, required=True, help="输出 .rrd 路径")
    _add_serve_args(p_show)

    p_cmp = sub.add_parser("compare-harbor", help="同屏对比两组渔港 Task2 破口入室实验（如 Baseline vs DOB-CBF）")
    p_cmp.add_argument("--baseline-dir", type=Path, required=True, help="基线实验目录（包含 summary.json）")
    p_cmp.add_argument("--method-dir", type=Path, required=True, help="对比方法实验目录（包含 summary.json）")
    p_cmp.add_argument("--target", type=str, default=None, help="目标建筑 ID（默认自动取 summary.json 首项，如 Building_098）")
    p_cmp.add_argument("--baseline-label", type=str, default="Baseline-P", help="基线显示名称")
    p_cmp.add_argument("--method-label", type=str, default="DOB-CBF-QP", help="对比方法显示名称")
    p_cmp.add_argument("--out", type=Path, required=True, help="输出 .rrd 路径")
    p_cmp.add_argument("--point-stride", type=int, default=2, help="俯视屋顶点云投影降采样步长，默认 2")
    p_cmp.add_argument("--depth-range", type=float, nargs=2, default=(10.0, 40.0), metavar=("MIN_M", "MAX_M"), help="俯视深度图着色范围（米）")
    _add_serve_args(p_cmp)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "opening":
        out_path = args.out or (args.flight_dir / "rerun" / "replay.rrd")
        summary = build_opening_rrd(
            args.flight_dir,
            out_path,
            max_image_width=args.max_image_width,
            depth_stride=args.depth_stride,
            depth_range=(float(args.depth_range[0]), float(args.depth_range[1])),
        )
    elif args.command == "harbor-entry":
        summary = build_harbor_entry_rrd(args.run_dir, args.out, target_id=args.target)
    elif args.command == "mission-showcase":
        summary = build_mission_showcase_rrd(args.run_dir, args.out, target_id=args.target, view=args.view)
    elif args.command == "compare-harbor":
        out_path = args.out
        summary = build_harbor_compare_rrd(
            args.baseline_dir,
            args.method_dir,
            out_path,
            target_id=args.target,
            baseline_label=args.baseline_label,
            method_label=args.method_label,
            point_stride=args.point_stride,
            depth_range=(float(args.depth_range[0]), float(args.depth_range[1])),
        )
    else:
        raise ValueError(f"Unsupported command: {args.command}")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.serve:
        return serve_rrd(Path(summary["out_rrd"]), web_port=args.web_port, grpc_port=args.grpc_port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
