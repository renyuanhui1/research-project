"""Offline FBX differencing and historical RGB-D inspection reference preparation."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

from common.view_geometry import projected_box
from harbor.build_full104_missions import CATALOGS, OUTPUT, ROOT, SCENES, load
from perception.inspection_template import crop_image, write_inspection_template


MAIN = Path("/home/hui/research-project")
MODEL_ROOT = Path("/mnt/d/模型文件")
STAGING = Path("/mnt/d/research-staging")
OLD_FIXED_ROI = [0.34, 0.46, 0.66, 0.72]
FOCUS = ("Building_112", "Aircraft_017", "Building_071", "18-tower-7889",
         "06-aircraft-b-folded-wing", "02-aircraft-a-wing-curl", "Vessel_037")
NED_SIGN = np.array([1, 1, -1], dtype=float)
SIGNS = np.array(list(product((0, 1), repeat=3)))


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unexpected JSON value: {type(value).__name__}")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=json_value) + "\n", encoding="utf-8")


@lru_cache(maxsize=3)
def read_triangles(reader, filename):
    result = subprocess.run([str(reader), str(filename)], check=True, capture_output=True)
    header, raw = result.stdout.split(b"\n", 1)
    up, up_sign, front, front_sign, side, side_sign, units = map(float, header.split())
    if (up, up_sign, front, front_sign, side, side_sign) != (2, 1, 1, -1, 0, 1) or units <= 0:
        raise ValueError(f"Unsupported FBX axes or unit settings: {header.decode()}")
    # Archived FBX files use Blender's Z-up/-Y-forward export. UE mirrors Y.
    triangles = np.frombuffer(raw, dtype="<f4").reshape(-1, 3, 3).copy()
    triangles = triangles[:, [0, 2, 1], :]
    triangles *= [units / 100, -units / 100, units / 100]
    if not len(triangles) or not np.isfinite(triangles).all():
        raise ValueError("Empty or nonfinite FBX geometry")
    return triangles


@dataclass
class Placement:
    origin: np.ndarray
    rotation: np.ndarray
    scale: np.ndarray
    source: str
    bbox_error: float = 0.0

    def world(self, points):
        return (points * self.scale) @ self.rotation.T + self.origin


def actor_rotation(roll_pitch_yaw):
    roll, pitch, yaw = roll_pitch_yaw
    return Rotation.from_euler("ZYX", [yaw, -pitch, -roll], degrees=True).as_matrix()


def bbox(points):
    flat = points.reshape(-1, 3)
    return np.array([flat.min(0), flat.max(0)])


def corners(bounds):
    return bounds[0] + SIGNS * (bounds[1] - bounds[0])


def catalog_bounds(target):
    center, extent = np.array([target["center_m"], target["bounds_extent_m"]])
    return np.array([center - extent, center + extent])


def placement_error(placement, local_bounds, world_bounds):
    error = bbox(placement.world(corners(local_bounds))) - world_bounds
    return float(np.sqrt(np.mean((error / np.maximum(np.ptp(world_bounds, axis=0), 0.4)) ** 2)))


def load_placements(staging):
    records = {}
    airport = staging / "airport-outliner-20261205/expected.json"
    if airport.is_file():
        for actor, row in load(airport).items():
            if len(row) == 8 and len(row[2]) == len(row[3]) == len(row[4]) == 3:
                records[("airport", actor)] = (row[2], row[3], row[4], str(airport))
    for revision in ("overhead-polish-20261203", "d0-to-d1-balance-20261203"):
        for scene in SCENES:
            path = staging / revision / "results" / f"{scene}-expected.json"
            if path.is_file():
                for actor, row in load(path)["targets"].items():
                    records[(scene, actor)] = (row["location"], row["rotation"], row["scale"], str(path))
    return records


@dataclass
class Capture:
    name: str
    image: Path
    depth: Path
    eye_ned: np.ndarray
    camera_to_ned: np.ndarray
    width: int = 1920
    height: int = 1080
    fov: float = 90

    @property
    def eye_ue(self):
        return self.eye_ned * NED_SIGN

    @property
    def focal(self):
        return self.width / (2 * math.tan(math.radians(self.fov) / 2))

    def pixels_and_range(self, points):
        vec = (points - self.eye_ue) * NED_SIGN
        camera = vec @ self.camera_to_ned
        with np.errstate(divide="ignore", invalid="ignore"):
            pixels = (camera[:, 1:] / camera[:, :1] * self.focal + [self.width / 2, self.height / 2])
        return pixels, np.linalg.norm(camera, axis=1), camera[:, 0] > 0.25

    def project(self, points, padding_px=0):
        pixels, _, forward = self.pixels_and_range(points)
        if not np.all(forward):
            return None, 0.0
        size = [self.width, self.height]
        uv = pixels / size
        bounds = np.r_[np.clip((pixels.min(0) - padding_px) / size, 0, 1),
                       np.clip((pixels.max(0) + padding_px) / size, 0, 1)]
        coverage = float(np.mean(np.all((uv >= 0) & (uv <= 1), axis=1)))
        return (bounds.tolist() if np.all(bounds[2:] > bounds[:2]) else None), coverage

    def load_depth(self):
        with np.load(self.depth) as data:
            return data["depth_m"].astype(np.float32)

    def visible_samples(self, points, tol, max_recess_m=None):
        uv, ranges, forward = self.pixels_and_range(points)
        depth = self.load_depth()
        uv = uv / [self.width, self.height]
        inside = forward & np.all((uv >= 0) & (uv < 1), axis=1)
        measured = np.full(len(uv), np.nan)
        ij = (uv[inside] * depth.shape[::-1]).astype(int)
        measured[inside] = depth[ij[:, 1], ij[:, 0]]
        # A missing surface in front of a deeper return is the expected signature of an opening.
        valid = np.isfinite(measured) & (measured > 0.2) & (measured < 500)
        if max_recess_m is not None:
            valid &= measured <= ranges + max_recess_m
        return valid & (ranges <= measured + tol)


def capture_index(main_root, manifest):
    rows = {}
    for row in load(manifest):
        pose = row["camera_pose_ned"]
        rows.setdefault(row["target_id"], {})[row["round"]] = Capture(
            "frozen_" + row["round"], manifest.parent / row["image_path"], manifest.parent / row["depth_path"],
            np.asarray(pose["position_m"]), Rotation.from_quat(pose["quaternion_xyzw"]).as_matrix())
    for scene, total in (("harbor", 42), ("airport", 38)):
        batch = main_root / "runs/flight/20261204-full104-control" / f"{scene}_task1_all{total}_cbf_calm/summary.json"
        for trial in load(batch)["trials"]:
            if trial["view_regime"] != "direct":
                continue
            cap = next(row["capture"] for row in trial["captures"] if row["role"] == "round1_far")
            h, w = cap["rgb_shape"][:2]
            q = np.array(cap["cam_rot_wxyz"])
            rows[trial["target_id"]]["flight"] = Capture(
                "round1_far", main_root / cap["jpg_path"], main_root / cap["npz_path"],
                np.asarray(cap["cam_pos_ned"]), Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix(), w, h)
    return rows


def ray_scene(triangles):
    # Static-mesh extraction and distance queries are CPU-only.
    import open3d as o3d

    vertices = np.ascontiguousarray(triangles.reshape(-1, 3), dtype=np.float32)
    indices = np.arange(len(vertices), dtype=np.uint32).reshape(-1, 3)
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.core.Tensor(vertices), o3d.core.Tensor(indices))
    return scene


def sample_surface(triangles, count=18000):
    edges = triangles[:, 1:] - triangles[:, :1]
    cross = np.cross(edges[:, 0], edges[:, 1])
    area2 = np.linalg.norm(cross, axis=1)
    cdf = np.cumsum(area2, dtype=np.float64)
    if cdf[-1] <= 0:
        raise ValueError("Mesh has no surface area")
    rng = np.random.default_rng(504)
    faces = np.searchsorted(cdf, (np.arange(count) + 0.5) * cdf[-1] / count)
    uv = rng.random((count, 2))
    folded = uv.sum(axis=1) > 1
    uv[folded] = 1 - uv[folded]
    points = triangles[faces, 0] + np.sum(edges[faces] * uv[:, :, None], axis=1)
    return points, cross[faces] / area2[faces, None], cdf[-1] / (2 * count)


def mesh_distance(scene, points):
    import open3d as o3d

    return scene.compute_distance(o3d.core.Tensor(points.astype(np.float32)), nthreads=2).numpy()


def depth_agreement(scene, placement, world_bounds, captures):
    import open3d as o3d

    hits, matches, residuals = 0, 0, []
    for cap in captures:
        depth = cap.load_depth()
        dh, dw = depth.shape
        rect = projected_box(np.sort(world_bounds * NED_SIGN, axis=0),
                             cap.eye_ned, cap.camera_to_ned, cap.fov, cap.width, cap.height)
        if rect is None:
            continue
        x0, y0, x1, y1 = np.asarray(rect) * np.tile([dw / cap.width, dh / cap.height], 2)
        stride = max(2, int(np.sqrt((x1 - x0) * (y1 - y0) / 1800)))
        y, x = np.mgrid[int(y0):int(y1):stride, int(x0):int(x1):stride]
        ij = np.column_stack((x.ravel(), y.ravel()))
        if not len(ij):
            continue
        pixels = (ij + 0.5) * [cap.width / dw, cap.height / dh]
        dirs = np.c_[np.ones(len(ij)), (pixels - [cap.width / 2, cap.height / 2]) / cap.focal]
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        ray_dir = ((dirs @ cap.camera_to_ned.T * NED_SIGN) @ placement.rotation) / placement.scale
        origin = ((cap.eye_ue - placement.origin) @ placement.rotation) / placement.scale
        rays = np.c_[np.broadcast_to(origin, ray_dir.shape), ray_dir]
        predicted = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)), nthreads=2)["t_hit"].numpy()
        observed = depth[ij[:, 1], ij[:, 0]]
        valid = np.isfinite(predicted) & np.isfinite(observed) & (observed > 0.2) & (observed < 500)
        residual = np.abs(predicted[valid] - observed[valid])
        hits += int(np.count_nonzero(valid))
        matches += int(np.count_nonzero(residual <= np.maximum(0.35, 0.018 * predicted[valid])))
        residuals.extend(np.minimum(residual, 20))
    return {"rays": hits, "agreement": matches / hits if hits else 0.0,
            "median_error_m": float(np.median(residuals)) if hits else None}


def find_placement(target, archived, local_bounds, current_scene, captures):
    world_bounds = catalog_bounds(target)
    origin = np.array(target["xyz_m"])
    if archived is not None:
        location, angles, scale, source = archived
        placement = Placement(np.asarray(location) / 100, actor_rotation(angles), np.asarray(scale), source)
        placement.bbox_error = placement_error(placement, local_bounds, world_bounds)
        check = depth_agreement(current_scene, placement, world_bounds, captures)
        return placement, check

    angles = target.get("rotation_pitch_roll_yaw")
    if angles is not None:
        pitch, roll, yaw = angles
        candidate_yaws = [(yaw, pitch, roll)]
    elif "heading_deg" in target:
        candidate_yaws = [(target["heading_deg"], 0, 0)]
    else:
        candidate_yaws = [(yaw, 0, 0) for yaw in range(-180, 180, 5)]

    def fit(yaw, pitch, roll):
        rot = actor_rotation((roll, pitch, yaw))
        model_bounds = bbox(corners(local_bounds) @ rot.T)
        weights = np.maximum(np.ptp(world_bounds, axis=0), 0.4)
        unit = model_bounds / weights
        observed = (world_bounds - origin) / weights
        scale = np.sum(unit * observed) / np.sum(unit ** 2)
        placed = Placement(origin, rot, np.repeat(scale, 3),
                           "catalog_rotation_and_bounds" if len(candidate_yaws) == 1 else "catalog_bounds_and_rgbd")
        placed.bbox_error = placement_error(placed, local_bounds, world_bounds)
        return placed

    if len(candidate_yaws) == 1:
        yaw, pitch, roll = candidate_yaws[0]
        placed = fit(yaw, pitch, roll)
        check = depth_agreement(current_scene, placed, world_bounds, captures)
        if placed.bbox_error > 0.025:
            # Recover archived nonuniform actor scale only when both independent checks improve.
            system = np.abs(placed.rotation) * np.ptp(local_bounds, axis=0)
            if np.linalg.cond(system) < 20:
                scale = np.linalg.solve(system, np.ptp(world_bounds, axis=0))
                if np.all(scale > 0):
                    candidate = Placement(origin, placed.rotation, scale, "catalog_rotation_nonuniform_scale_and_rgbd")
                    candidate.bbox_error = placement_error(candidate, local_bounds, world_bounds)
                    better = depth_agreement(current_scene, candidate, world_bounds, captures)
                    if candidate.bbox_error < placed.bbox_error and better["agreement"] >= check["agreement"] + 0.10:
                        return candidate, better
        return placed, check

    coarse = [fit(yaw, 0, 0) for yaw, _, _ in candidate_yaws]
    minima = [i for i, c in enumerate(coarse) if c.bbox_error <= min(coarse[i - 1].bbox_error,
                                                                    coarse[(i + 1) % len(coarse)].bbox_error)]
    best_error = min(c.bbox_error for c in coarse)
    candidates = []
    for i in minima:
        if coarse[i].bbox_error > best_error + 0.045:
            continue
        yaw = candidate_yaws[i][0]
        fit_yaw = minimize_scalar(lambda a: fit(a, 0, 0).bbox_error, bounds=(yaw - 5, yaw + 5), method="bounded").x
        placed = fit(fit_yaw, 0, 0)
        check = depth_agreement(current_scene, placed, world_bounds, captures)
        candidates.append((placed, check, fit_yaw))
    candidates.sort(key=lambda item: item[1]["agreement"] - item[0].bbox_error, reverse=True)
    placed, check, yaw = candidates[0]
    competitors = [c for c in candidates[1:] if abs((c[2] - yaw + 180) % 360 - 180) > 12]
    check["yaw_deg"] = float(yaw)
    check["yaw_agreement_margin"] = (check["agreement"] - competitors[0][1]["agreement"]
                                     if competitors else None)
    return placed, check


def difference_samples(intact, current, intact_scene, current_scene, threshold):
    """Measure removed and added surfaces independently, by area and exact triangle distance."""
    result = []
    for triangles, other in ((intact, current_scene), (current, intact_scene)):
        points, normals, sample_area = sample_surface(triangles)
        delta = mesh_distance(other, points)
        changed = delta > threshold
        result.append((points[changed], normals[changed], sample_area, float(np.mean(changed))))
    return result


def region_from_difference(sides, placement, current_bounds, evidence=None, *, include_visibility_samples=False):
    removed, added = sides
    if max(removed[3], added[3]) > 0.48:
        raise ValueError("too much unmatched surface for an aligned intact pair")
    points = np.vstack([side[0] for side in sides])
    removed_mask = np.arange(len(points)) < len(removed[0])
    if len(points) < 18:
        raise ValueError("insufficient changed surface samples")
    fit = "bidirectional_mesh_difference"
    if evidence is not None:
        anchor, half, lower = evidence
        # Use the generation envelope only to isolate the relevant measured component.
        mask = np.all(np.abs(points[:, :2] - anchor) <= half * 1.28, axis=1) & (points[:, 2] >= lower)
        if np.count_nonzero(mask) >= 18:
            points = points[mask]
            removed_mask = removed_mask[mask]
            fit = "mesh_difference_with_documented_opening"
    world = placement.world(points)
    low, high = np.quantile(world, [0.015, 0.985], axis=0)
    keep = np.all((world >= low) & (world <= high), axis=1)
    world = world[keep]
    if len(world) < 12:
        raise ValueError("changed surface samples have no coherent support")
    low, high = bbox(world)
    actor_mid = bbox(placement.world(corners(current_bounds))).mean(0)
    # Aim at the centre of the damaged feature, including open space where skin is missing.
    center = (low + high) / 2
    src_points, src_normals, _, _ = removed
    in_region = np.all(np.abs(placement.world(src_points) - center) <= (high - low) / 2 + 0.03, axis=1)
    normals = (src_normals[in_region] / placement.scale) @ placement.rotation.T
    outward = center - actor_mid
    if len(normals) and np.linalg.norm(outward) > 0.01:
        radial = outward / np.linalg.norm(outward)
        aligned = normals @ radial
        # Select the intact outward shell, ignoring internal/opposed surface normals.
        surface = normals[aligned > 0.22]
        normal = surface.mean(0) if len(surface) else radial
    else:
        normal = outward
    if np.linalg.norm(normal) < 0.01:
        raise ValueError("could not derive a stable outward region normal")
    normal /= np.linalg.norm(normal)
    half_spans = np.sort((high - low) / 2)
    radius = float(np.sqrt(np.prod(np.maximum(half_spans[-2:], 0.05))))
    region = {"part_bounds_ue_m": [low.tolist(), high.tolist()], "part_center_ue_m": center.tolist(),
              "part_normal_ue": normal.tolist(), "part_radius_m": radius, "evaluation_source": fit}
    if include_visibility_samples:
        is_removed = removed_mask[keep]
        region["part_surface_samples_ue_m"] = {
            "removed": world[is_removed].round(4).tolist(),
            "added": world[~is_removed].round(4).tolist(),
        }
    return world, region


def opening_evidence(target):
    records = target.get("geometry_evidence")
    if not isinstance(records, list):
        return None
    record = next((row for row in records if {"opening_center", "opening_half_size", "minimum_affected_z"} <= row.keys()), None)
    if record is None:
        return None
    return (np.array(record["opening_center"]) * [1, -1], np.array(record["opening_half_size"]),
            float(record["minimum_affected_z"]))


def project_reference(cap, world_bounds, points):
    whole_box = projected_box(np.sort(world_bounds * NED_SIGN, axis=0), cap.eye_ned, cap.camera_to_ned,
                              cap.fov, cap.width, cap.height)
    whole = (np.asarray(whole_box) / [cap.width, cap.height, cap.width, cap.height]).tolist() if whole_box else None
    if points is None:
        return {"whole": whole, "part": None, "in_frame_fraction": None, "visible_fraction": None}
    geometric_part, in_frame = cap.project(points, padding_px=5)
    max_recess = float(np.clip(0.45 * np.linalg.norm(np.ptp(points, axis=0)), 1.2, 6.0))
    visible = cap.visible_samples(points, tol=0.8, max_recess_m=max_recess)
    part = cap.project(points[visible], padding_px=5)[0] if np.count_nonzero(visible) >= 12 else None
    return {"whole": whole, "part": part, "geometric_part": geometric_part, "in_frame_fraction": in_frame,
            "visible_fraction": float(np.mean(visible))}


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def part_gt_from_documentation(target, placement, current):
    evidence = opening_evidence(target)
    point = target.get("inspection_point_m")
    if evidence is not None and placement is not None and current is not None:
        anchor, half, lower = evidence
        samples, normals, _ = sample_surface(current)
        mask = np.all(np.abs(samples[:, :2] - anchor) <= half, axis=1) & (samples[:, 2] >= lower)
        if np.count_nonzero(mask) >= 18:
            selected = samples[mask]
            side = (selected, normals[mask], 0.0, 0.0)
            empty = (np.empty((0, 3)), np.empty((0, 3)), 0.0, 0.0)
            try:
                points, gt = region_from_difference([side, empty], placement, bbox(current))
            except ValueError:
                pass
            else:
                return points, {**gt, "evaluation_source": "documented_opening_on_current_mesh"}
    # The published point alone has no supported extent or surface normal.
    unavailable = {"part_center_ue_m": None, "part_normal_ue": None,
                   "part_radius_m": None, "part_scoring_available": False}
    if point is not None and np.linalg.norm(np.asarray(point) - np.asarray(target["center_m"])) > 0.25:
        return None, {**unavailable, "evaluation_source": "documented_point_only",
                      "reported_inspection_point_ue_m": point}
    return None, {**unavailable, "evaluation_source": "unverified_damage_region"}


def overlap_metrics(a, b, width, height):
    a, b = np.asarray(a), np.asarray(b)
    intersection = np.prod(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])))
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection
    offset = ((b[:2] + b[2:]) - (a[:2] + a[2:])) / 2
    return {"iou": float(intersection / union), "center_offset_xy_norm": offset.tolist(),
            "center_offset_px": float(np.linalg.norm(offset * [width, height]))}


def safe_start_reference(row, gt):
    """Keep the staged XYZ and offline aim its camera at the verified part."""
    start = row["starts"]["direct"]
    view = np.asarray(gt["part_center_ue_m"]) * NED_SIGN - np.asarray(start["position_ned"])
    horizontal = float(np.linalg.norm(view[:2]))
    # A nearly vertical or upward sightline is unsuitable for this oblique controller.
    pitch = -math.degrees(math.atan2(view[2], horizontal))
    if horizontal > 5 and -60 <= pitch <= 8:
        start["yaw_deg"] = round(math.degrees(math.atan2(view[1], view[0])), 3)
        start["camera_pitch_deg"] = round(pitch, 3)


def analyze_target(scene, target, baseline, files, reader, placements, captures, out_dir):
    tid = target["target_id"]
    flags = []
    world_bounds = catalog_bounds(target)
    points = None
    gt = None
    alignment = None
    path_intact, path_current = files
    pair_available = path_intact.is_file() and path_current.is_file()
    compared = None
    current = placement = None
    if target["severity"] != "D0":
        try:
            if not path_current.is_file():
                raise ValueError("current FBX missing")
            current = read_triangles(reader, path_current)
            current_scene = ray_scene(current)
            placement, alignment = find_placement(
                target, placements.get((scene, target["actor"])), bbox(current), current_scene,
                [captures["r1"], captures["r2"], captures["flight"]])
            alignment.update(source=placement.source, bbox_error=placement.bbox_error,
                             origin_ue_m=placement.origin.tolist(), scale=placement.scale.tolist(),
                             rotation_local_to_ue=placement.rotation.tolist())
            if (placement.bbox_error > 0.065 or alignment["rays"] < 35 or alignment["agreement"] < 0.38
                    or (alignment.get("yaw_agreement_margin") is not None and alignment["yaw_agreement_margin"] < 0.055)):
                placement = None
                raise ValueError("FBX placement failed bounds or RGB-D agreement")
            if not pair_available:
                raise ValueError("intact FBX missing")
            intact = read_triangles(reader, path_intact)
            threshold = max(0.045, min(0.28, 0.009 * np.linalg.norm(np.ptp(bbox(current), axis=0))))
            differences = difference_samples(intact, current, ray_scene(intact), current_scene, threshold)
            compared = {"threshold_local_m": threshold, "removed_fraction": differences[0][3],
                        "added_fraction": differences[1][3],
                        "removed_area_local_m2": len(differences[0][0]) * differences[0][2],
                        "added_area_local_m2": len(differences[1][0]) * differences[1][2]}
            points, gt = region_from_difference(differences, placement, bbox(current), opening_evidence(target))
        except (OSError, subprocess.CalledProcessError, ValueError, RuntimeError) as exc:
            flags.append(str(exc))
            points, gt = part_gt_from_documentation(target, placement, current)
    else:
        gt = {"evaluation_source": "intact_subject_review"}
        identical = pair_available and file_sha256(path_intact) == file_sha256(path_current)
        compared = {"identical_fbx_bytes": identical}
        if not identical:
            flags.append("intact FBX pair unavailable or byte-different; using catalog subject bounds")

    evaluations = {key: project_reference(cap, world_bounds, points)
                   for key, cap in captures.items() if cap.image.is_file() and cap.depth.is_file()}
    primary = evaluations.get("flight")
    if primary is None or primary["whole"] is None:
        raise ValueError(f"Missing usable historical flight RGB-D for {tid}")
    selected_key = "flight"
    if points is not None and (primary["part"] is None or primary["in_frame_fraction"] < 0.90
                               or primary["visible_fraction"] < 0.32):
        flags.append("damage not sufficiently visible in historical first flight view")
        alternatives = [key for key in ("r1", "r2") if key in evaluations and evaluations[key]["part"] is not None
                        and evaluations[key]["whole"] is not None and evaluations[key]["in_frame_fraction"] >= 0.90]
        if alternatives:
            selected_key = max(alternatives, key=lambda key: evaluations[key]["visible_fraction"])
    selected = evaluations[selected_key]
    use_part = bool(points is not None and selected["part"] is not None
                    and selected["in_frame_fraction"] >= 0.90 and selected["visible_fraction"] >= 0.32)
    capture = captures[selected_key]
    if points is not None and not use_part:
        flags.append("no historical view met damage template visibility threshold")
    roi = selected["part"] if use_part else selected["whole"]
    image = cv2.imread(str(capture.image))
    if image is None:
        raise ValueError(f"Cannot decode reference image: {capture.image}")
    folder = out_dir / scene / tid
    products = write_inspection_template(folder, image, roi, selected["whole"], OLD_FIXED_ROI)
    ref_depth = crop_image(capture.load_depth(), roi)
    valid_ref = ref_depth[np.isfinite(ref_depth) & (ref_depth > 0.2) & (ref_depth < 500)]
    reference_depth = round(float(np.quantile(valid_ref, 0.35)), 3) if valid_ref.size else None
    if selected_key != "flight":
        first = captures["flight"]
        first_image = cv2.imread(str(first.image))
        first_roi = primary["part"] or primary["whole"]
        first_products = write_inspection_template(folder / "historical_first_flight", first_image, first_roi,
                                                   primary["whole"], OLD_FIXED_ROI)
    else:
        first_products = products

    reference_kind = ("intact_subject" if target["severity"] == "D0" else
                      "damage_part" if use_part else "whole_target_review")
    comparison_roi = primary.get("geometric_part")
    metrics = (overlap_metrics(OLD_FIXED_ROI, comparison_roi, captures["flight"].width, captures["flight"].height)
               if comparison_roi else None)
    record = {
        "target_id": tid, "scene": scene, "severity": target["severity"], "pair_available": pair_available,
        "fbx": [str(p) for p in files], "alignment": alignment, "surface_difference": compared,
        "evaluation_gt": gt, "damage_roi_norm": roi if use_part else None, "whole_target_roi_norm": selected["whole"],
        "historical_first_view": primary, "projection_by_view": evaluations,
        "source_view": capture.name, "reference_image": str(capture.image), "reference_kind": reference_kind,
        "reference_depth_m": reference_depth,
        "old_fixed_roi_comparison": metrics, "files": products, "first_flight_files": first_products, "flags": flags,
    }
    row = {**baseline, "starts": {key: dict(start) for key, start in baseline["starts"].items()}}
    row["template_roi"] = roi
    row["evaluation_gt"] = {**row["evaluation_gt"], **gt, "target_center_ue_m": target["center_m"],
                            "evidence_gt": target["evidence"]}
    row["inspection_reference"] = {"image": str(capture.image), "view": capture.name, "kind": reference_kind,
                                   "part_roi": roi, "whole_roi": selected["whole"],
                                   "reference_depth_m": reference_depth}
    if points is not None:
        part_name = "、".join(target.get("damaged_parts") or [row["evaluation_gt"]["part_name_cn"]])
        row["evaluation_gt"]["part_name_cn"] = part_name
        row["focus_part_request"] = f"检查{part_name}及相邻可见构件"
        safe_start_reference(row, row["evaluation_gt"])
    elif reference_kind == "intact_subject":
        row["focus_part_request"] = "复核主体及可见构件是否完好"
    else:
        row["focus_part_request"] = "复核主体及相邻可见构件"
    return record, row


def _thumbnail(path, width, height):
    image = cv2.imread(path)
    scale = min(width / image.shape[1], height / image.shape[0])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def contact_sheet(records, path, *, tile_width=560, tile_height=205, columns=2):
    canvas = np.full((36 + math.ceil(len(records) / columns) * tile_height, columns * tile_width, 3), 24, np.uint8)
    cv2.putText(canvas, "Cyan: whole target   Magenta: old fixed ROI   Green: projected part / review box",
                (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
    for i, record in enumerate(records):
        y, x = 36 + (i // columns) * tile_height, (i % columns) * tile_width
        label = f"{record['target_id']}  {record['severity']}  {record['source_view']}  {record['reference_kind']}"
        label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
        font_scale = 0.45 * min(1.0, (tile_width - 18) / label_width)
        cv2.putText(canvas, label, (x + 8, y + 18), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (235, 235, 235), 1, cv2.LINE_AA)
        for left, width, key in ((8, int(tile_width * .61), "round1_roi_overlay"),
                                 (int(tile_width * .63), int(tile_width * .35), "damage_template")):
            image = _thumbnail(record["files"][key], width, tile_height - 28)
            h, w = image.shape[:2]
            canvas[y + 24:y + 24 + h, x + left:x + left + w] = image
    if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f"Cannot write {path}")


def summarize(records):
    damaged = [row for row in records if row["severity"] != "D0"]
    reliable = [row for row in damaged if row["evaluation_gt"]["evaluation_source"].startswith(
        ("bidirectional_mesh", "mesh_difference_"))]
    compare = [row["old_fixed_roi_comparison"] for row in reliable if row["old_fixed_roi_comparison"]]
    def stats(key):
        vals = np.asarray([row[key] for row in compare])
        return {"median": float(np.median(vals)), "p90": float(np.quantile(vals, .90)),
                "mean": float(np.mean(vals))} if len(vals) else None
    return {
        "total": len(records), "damaged": len(damaged), "intact": len(records) - len(damaged),
        "paired_fbx_total": sum(row["pair_available"] for row in records),
        "paired_fbx_damaged": sum(row["pair_available"] for row in damaged),
        "intact_byte_identical_pairs": sum(row["surface_difference"].get("identical_fbx_bytes", False)
                                           for row in records if row["severity"] == "D0"),
        "reliable_mesh_difference_damaged": len(reliable),
        "historical_first_view_at_least_90pct_in_frame": sum(
            (row["historical_first_view"]["in_frame_fraction"] or 0) >= 0.90 for row in reliable),
        "historical_first_view_in_frame_and_visible": sum(
            (row["historical_first_view"]["in_frame_fraction"] or 0) >= 0.90
            and (row["historical_first_view"]["visible_fraction"] or 0) >= 0.32 for row in reliable),
        "damage_templates": sum(row["reference_kind"] == "damage_part" for row in damaged),
        "comparison_count": len(compare), "old_fixed_roi_iou": stats("iou"),
        "old_fixed_roi_center_offset_px": stats("center_offset_px"),
        "fallbacks": [{"target_id": row["target_id"], "reference_kind": row["reference_kind"],
                       "source_view": row["source_view"], "flags": row["flags"]}
                      for row in records if row["flags"]],
    }


def prepare(*, main_root, model_root, staging, manifest, out_dir, config_dir):
    out_dir = out_dir.resolve()
    if not out_dir.is_relative_to(ROOT) or (config_dir and not config_dir.resolve().is_relative_to(ROOT)):
        raise ValueError("Output must be inside the current worktree")
    out_dir.mkdir(parents=True, exist_ok=True)
    routes = load(OUTPUT / "routing_104.json")["targets"]
    routes = [row for row in routes if row["task"] == 1]
    if len(routes) != 80 or len({row["target_id"] for row in routes}) != 80:
        raise ValueError("Expected exactly 80 unique Task 1 targets")
    with (model_root / "模型清单.csv").open(encoding="utf-8-sig", newline="") as f:
        archive = {row["目标ID"]: row for row in csv.DictReader(f)}
    catalogs = {scene: {row["target_id"]: row for row in load(CATALOGS / f"{name}.json")["targets"]}
                for scene, name in SCENES.items()}
    configs = {route["config"]: load(ROOT / route["config"]) for route in routes}
    # Keep the generated aim/geometry independent of a previous run's outputs.
    from harbor.build_full104_missions import MISSIONS, part_target

    pilot = load(MISSIONS / "coastal_harbor_part_recheck.json")
    heldout = load(MISSIONS / "coastal_harbor_part_recheck_heldout.json")
    baseline = {row["target_id"]: row for row in [*pilot["targets"], *heldout["targets"]]}
    frozen = {(row["target_id"], row["round"]): row for row in load(manifest)}
    for name, cfg in configs.items():
        for i, row in enumerate(cfg["targets"], start=1):
            tid = row["target_id"]
            scene = Path(name).name.split("_", 1)[0]
            if tid not in baseline:
                baseline[tid] = part_target(catalogs[scene][tid], {r: frozen[tid, r] for r in ("r1", "r2")},
                                            pilot["servo_defaults"]["template_roi"], f"{scene.upper()}-T1-{i:02d}")
    placement_index = load_placements(staging)
    captures = capture_index(main_root, manifest)
    records, updated = [], {}
    with tempfile.TemporaryDirectory(dir=out_dir, prefix="fbx-reader-") as temp:
        reader = Path(temp) / "read_fbx_triangles"
        subprocess.run(["c++", "-O2", "-std=c++17", str(Path(__file__).with_name("read_fbx_triangles.cpp")),
                        "-lassimp", "-o", str(reader)], check=True)
        for route in routes:
            scene, tid = route["scene"], route["target_id"]
            target = catalogs[scene][tid]
            model = archive.get(tid, {})
            if model and model["损伤等级"] != target["severity"]:
                raise ValueError(f"Catalog and archive disagree about severity for {tid}")
            files = [model_root / model.get(key, "").replace("\\", "/")
                     for key in ("损伤前完好FBX", "当前实装FBX")]
            record, updated[tid] = analyze_target(scene, target, baseline[tid], files, reader,
                                                  placement_index, captures[tid], out_dir)
            print(f"{tid}: {record['reference_kind']} / {record['source_view']} {record['flags']}", flush=True)
            records.append(record)
    read_triangles.cache_clear()

    config_dir = config_dir or out_dir / "missions"
    config_dir.mkdir(parents=True, exist_ok=True)
    for path, cfg in configs.items():
        cfg["targets"] = [updated[row["target_id"]] for row in cfg["targets"]]
        cfg["servo_defaults"]["part_switch_depth_m"] = 16.0
        write_json(config_dir / Path(path).name, cfg)
    summary = summarize(records)
    write_json(out_dir / "summary.json", {"metrics": summary, "targets": records})
    for scene in SCENES:
        collection = [row for row in records if row["scene"] == scene]
        contact_sheet(collection, out_dir / f"{scene}_contact.jpg", tile_width=485, tile_height=168, columns=3)
    contact_sheet([next(row for row in records if row["target_id"] == tid) for tid in FOCUS], out_dir / "focus_contact.jpg")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-root", type=Path, default=MAIN)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--staging", type=Path, default=STAGING)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path)
    args = parser.parse_args(argv)
    prepare(main_root=args.main_root, model_root=args.model_root, staging=args.staging,
            manifest=args.manifest or args.main_root / "runs/captures/20261204-frozen104-airsim/manifest.json",
            out_dir=args.out, config_dir=args.config_dir)


if __name__ == "__main__":
    main()
