"""Export versioned Task 1 3D damage surface samples (.npz) and unified start calibration."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import numpy as np

from harbor import damage_geometry_template as dgt

ROOT = Path(__file__).resolve().parents[2]
UNIFIED_DIR = ROOT / "configs/missions/unified_60_75"
FULL104_DIR = ROOT / "configs/missions/full104"
DEFAULT_SAMPLES_DIR = ROOT / "data/metadata/task1_3d_surface_samples"
DEFAULT_CALIBRATION_PATH = ROOT / "data/metadata/task1_unified_calibration.json"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_npz(path: Path, samples: dict[str, Any]) -> dict[str, int]:
    removed = np.asarray(samples.get("removed", []), dtype=np.float32).reshape(-1, 3)
    added = np.asarray(samples.get("added", []), dtype=np.float32).reshape(-1, 3)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, removed=removed, added=added)
    return {"removed": int(len(removed)), "added": int(len(added))}


def export_calibration_from_unified(
    *,
    unified_dir: Path = UNIFIED_DIR,
    full104_dir: Path = FULL104_DIR,
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
) -> tuple[dict[str, Any], dict[str, dict[str, int]]]:
    """Persist existing calibrated start azimuths and inline 3D samples from unified configs."""
    calibration_targets: dict[str, Any] = {}
    seeded_counts: dict[str, dict[str, int]] = {}
    pairs = (
        ("harbor", unified_dir / "harbor_task1_60m_all42.json", full104_dir / "harbor_task1_all42.json"),
        ("airport", unified_dir / "airport_task1_75m_all38.json", full104_dir / "airport_task1_all38.json"),
    )
    for scene, uni_path, base_path in pairs:
        uni_rows = {row["target_id"]: row for row in _load_json(uni_path)["targets"]}
        base_rows = {row["target_id"]: row for row in _load_json(base_path)["targets"]}
        for tid, row in uni_rows.items():
            base = base_rows[tid]
            gt = row["evaluation_gt"]
            inline_samples = gt.get("part_surface_samples_ue_m")
            if inline_samples is not None:
                seeded_counts[tid] = _save_npz(samples_dir / f"{tid}.npz", inline_samples)
            # Record exact unified start poses for targets whose azimuths were calibrated beyond full104.
            part_center = np.asarray(
                gt.get("part_center_ue_m") or gt["target_center_ue_m"], dtype=float
            )
            center = np.asarray(gt["target_center_ue_m"], dtype=float)
            diff_start = False
            for view_name, anchor in (("direct", part_center), ("occluded", center)):
                u_pos = np.asarray(row["starts"][view_name]["position_ned"][:2], dtype=float)
                b_pos = np.asarray(base["starts"][view_name]["position_ned"][:2], dtype=float)
                u_vec = u_pos - anchor[:2]
                b_vec = b_pos - anchor[:2]
                u_norm = float(np.linalg.norm(u_vec))
                b_norm = float(np.linalg.norm(b_vec))
                if u_norm > 1e-3 and b_norm > 1e-3:
                    cos_sim = float(np.dot(u_vec / u_norm, b_vec / b_norm))
                    if cos_sim < 0.9999:
                        diff_start = True
            if diff_start or inline_samples is not None:
                calibration_targets[tid] = {
                    "scene": scene,
                    "starts": {
                        k: {
                            "position_ned": list(v["position_ned"]),
                            "yaw_deg": float(v["yaw_deg"]),
                            "camera_pitch_deg": float(v["camera_pitch_deg"]),
                        }
                        for k, v in row["starts"].items()
                    },
                    "focus_part_request": row.get("focus_part_request"),
                }

    if calibration_path.is_file():
        return _load_json(calibration_path), seeded_counts

    payload = {
        "schema_version": 1,
        "description": "Versioned start-azimuth calibration migrated from 2026-12-08 verified pilot/midrange configs.",
        "count": len(calibration_targets),
        "targets": calibration_targets,
    }
    calibration_path.parent.mkdir(parents=True, exist_ok=True)
    calibration_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload, seeded_counts


def export_all_task1_surface_samples(
    *,
    main_root: Path = dgt.MAIN,
    model_root: Path = dgt.MODEL_ROOT,
    staging: Path = dgt.STAGING,
    manifest: Path | None = None,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    skip_fbx_export: bool = False,
) -> dict[str, Any]:
    """Export 3D damage surface samples for all verifiable Task 1 damaged targets."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    _, seeded = export_calibration_from_unified(
        calibration_path=calibration_path, samples_dir=samples_dir
    )

    index_targets: dict[str, dict[str, Any]] = {}
    for tid, counts in sorted(seeded.items()):
        index_targets[tid] = {
            "file": f"data/metadata/task1_3d_surface_samples/{tid}.npz",
            "source": "calibrated_pilot_seed",
            **counts,
        }

    skipped: dict[str, str] = {}
    if not skip_fbx_export:
        manifest_path = manifest or (main_root / "runs/captures/20261204-frozen104-airsim/manifest.json")
        routes = [r for r in _load_json(FULL104_DIR / "routing_104.json")["targets"] if r["task"] == 1]
        with (model_root / "模型清单.csv").open(encoding="utf-8-sig", newline="") as fh:
            archive = {row["目标ID"]: row for row in csv.DictReader(fh)}
        catalogs = {
            scene: {row["target_id"]: row for row in _load_json(dgt.CATALOGS / f"{name}.json")["targets"]}
            for scene, name in dgt.SCENES.items()
        }
        placement_index = dgt.load_placements(staging)
        captures = dgt.capture_index(main_root, manifest_path)

        with tempfile.TemporaryDirectory(prefix="fbx-reader-export-") as temp:
            reader = Path(temp) / "read_fbx_triangles"
            subprocess.run(
                [
                    "c++", "-O2", "-std=c++17",
                    str(Path(dgt.__file__).with_name("read_fbx_triangles.cpp")),
                    "-lassimp", "-o", str(reader),
                ],
                check=True,
            )
            for route in routes:
                scene, tid = route["scene"], route["target_id"]
                target = catalogs[scene][tid]
                if target["severity"] == "D0":
                    continue
                if tid in index_targets:
                    continue
                model = archive.get(tid, {})
                path_intact = model_root / model.get("损伤前完好FBX", "").replace("\\", "/")
                path_current = model_root / model.get("当前实装FBX", "").replace("\\", "/")
                try:
                    if not path_current.is_file():
                        raise ValueError("current FBX missing")
                    if not path_intact.is_file():
                        raise ValueError("intact FBX missing")
                    current = dgt.read_triangles(reader, path_current)
                    current_scene = dgt.ray_scene(current)
                    placement, alignment = dgt.find_placement(
                        target,
                        placement_index.get((scene, target["actor"])),
                        dgt.bbox(current),
                        current_scene,
                        [captures[tid]["r1"], captures[tid]["r2"], captures[tid]["flight"]],
                    )
                    if (
                        placement.bbox_error > 0.065
                        or alignment["rays"] < 35
                        or alignment["agreement"] < 0.38
                        or (
                            alignment.get("yaw_agreement_margin") is not None
                            and alignment["yaw_agreement_margin"] < 0.055
                        )
                    ):
                        raise ValueError("FBX placement failed bounds or RGB-D agreement")
                    intact = dgt.read_triangles(reader, path_intact)
                    threshold = max(0.045, min(0.28, 0.009 * np.linalg.norm(np.ptp(dgt.bbox(current), axis=0))))
                    differences = dgt.difference_samples(intact, current, dgt.ray_scene(intact), current_scene, threshold)
                    _, region = dgt.region_from_difference(
                        differences,
                        placement,
                        dgt.bbox(current),
                        dgt.opening_evidence(target),
                        include_visibility_samples=True,
                    )
                    counts = _save_npz(samples_dir / f"{tid}.npz", region["part_surface_samples_ue_m"])
                    index_targets[tid] = {
                        "file": f"data/metadata/task1_3d_surface_samples/{tid}.npz",
                        "source": region["evaluation_source"],
                        **counts,
                    }
                    print(f"[OK] {tid}: removed={counts['removed']} added={counts['added']}", flush=True)
                except (OSError, subprocess.CalledProcessError, ValueError, RuntimeError) as exc:
                    skipped[tid] = str(exc)
                    print(f"[SKIP] {tid}: {exc}", flush=True)
        dgt.read_triangles.cache_clear()

    index_payload = {
        "schema_version": 1,
        "count": len(index_targets),
        "skipped": skipped,
        "targets": dict(sorted(index_targets.items())),
    }
    (samples_dir / "index.json").write_text(
        json.dumps(index_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return index_payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, default=DEFAULT_SAMPLES_DIR)
    parser.add_argument("--calibration-path", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--skip-fbx-export", action="store_true")
    args = parser.parse_args(argv)
    summary = export_all_task1_surface_samples(
        samples_dir=args.samples_dir,
        calibration_path=args.calibration_path,
        skip_fbx_export=args.skip_fbx_export,
    )
    print(f"Exported {summary['count']} Task 1 3D surface sample files; skipped={len(summary['skipped'])}")


if __name__ == "__main__":
    main()
