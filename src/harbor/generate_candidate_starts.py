"""Generate geometry-only candidate starts for pending simulator inspection targets."""

import argparse
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_RUN_DIR = Path(__file__).resolve().parents[2] / "runs/offline/20261202-control-coord-upgrade"
DEFAULT_SOURCE = DEFAULT_RUN_DIR / "snapshots/scene_targets"
SCENES = ("coastal_harbor", "airport")


def candidate_start(target: dict[str, Any], *, scene: str) -> dict[str, Any]:
    x, y, z = map(float, target["center_m"])
    ex, ey, ez = map(float, target["bounds_extent_m"])
    horizontal = max(ex, ey)
    roof_ue_z = z + ez
    stop = max(3.5, min(12.0, 3.5 + 0.15 * horizontal))
    standoff = max(stop + 5.0, 1.2 * horizontal + 4.0, ez + 3.0)
    min_alt = max(3.5, roof_ue_z + 1.5)
    altitude = max(min_alt + 2.0, roof_ue_z + 0.30 * standoff)
    # Observe the long side from either side of the shorter horizontal axis.
    # Extents provide a clearance estimate, but do not identify the true front.
    dx, dy = ((0.0, 1.0) if ex >= ey else (1.0, 0.0))
    clearance = (ey if ex >= ey else ex) + standoff
    pitch = -math.degrees(math.atan2(altitude - z, clearance))
    starts = {}
    for label, sign in (("direct", 1.0), ("occluded", -1.0)):
        start_x = x + sign * dx * clearance
        start_y = y + sign * dy * clearance
        starts[label] = {
            "position_ned": [round(start_x, 3), round(start_y, 3), round(-altitude, 3)],
            "yaw_deg": round(math.degrees(math.atan2(y - start_y, x - start_x)), 3),
            "camera_pitch_deg": round(pitch, 3),
        }
    task = target["task"]
    severity = target["severity"]
    control = scene == "airport" and target["category"] == "hangar" and severity == "D0"
    breach_positive = task == "indoor_entry" and severity != "D0"
    result = {
        "target_id": target["target_id"],
        "category": target["category"],
        "severity": severity,
        "task": task,
        "center_ue_m": [x, y, z],
        "bounds_extent_m": [ex, ey, ez],
        "stop_dist_m": round(stop, 3),
        "min_alt_m": round(min_alt, 3),
        "standoff_m": round(standoff, 3),
        "draft_status": "pending_ue_start_verification",
        "starts": starts,
        "include_as_breach_positive": breach_positive,
    }
    if control:
        result["sample_role"] = "external_intact_control_no_breach_reject_probe"
        result["expected_entry_decision"] = "reject_no_opening"
    return result


def generate_candidate_starts(source_dir: Path = DEFAULT_SOURCE) -> tuple[dict[str, Any], dict[str, Any]]:
    outputs = {}
    counts = {}
    controls = []
    positives = []
    for scene in SCENES:
        catalog = json.loads((source_dir / f"{scene}.json").read_text(encoding="utf-8"))
        rows = [candidate_start(row, scene=scene) for row in catalog["targets"] if row.get("task_setup") == "pending"]
        outputs[scene] = {
            "scene_name": catalog["scene"],
            "source_file": f"{scene}.json",
            "method": "AABB-based opposite viewpoints. Direct and occluded are candidate labels pending UE verification.",
            "targets": rows,
        }
        counts[scene] = len(rows)
        controls.extend(row["target_id"] for row in rows if row.get("expected_entry_decision") == "reject_no_opening")
        positives.extend(row["target_id"] for row in rows if row["include_as_breach_positive"])
    return outputs, {
        "total_pending": sum(counts.values()),
        "pending_by_scene": counts,
        "external_intact_control_hangars": controls,
        "breach_positive_targets": positives,
        "validation": "Offline coordinates only. UE visibility, orientation and clearance are pending.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-targets", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RUN_DIR / "candidate_starts")
    args = parser.parse_args()
    src, out = args.scene_targets.resolve(), args.out_dir.resolve()
    if src == out or src in out.parents:
        parser.error("--out-dir must be outside the source catalog directory")
    outputs, summary = generate_candidate_starts(src)
    out.mkdir(parents=True, exist_ok=True)
    files = {f"{scene}_pending_starts.json": outputs[scene] for scene in SCENES}
    for filename, payload in {**files, "summary.json": summary}.items():
        path = out / filename
        if src in path.resolve().parents:
            parser.error(f"Output resolves into the catalog directory: {path}")
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
