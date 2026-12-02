"""Replay frozen VLM responses through SurveyCenter without network or simulator access."""

import argparse
from base64 import b64decode
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from coordination.center import SurveyCenter, classify_round1_evidence, compute_dispatch_metrics, fuse_round1_round2
from coordination.vlm import BaseVLMClient, VLMResponse


DEFAULT_RUN_DIR = Path(__file__).resolve().parents[2] / "runs/offline/20261202-control-coord-upgrade"
DEFAULT_SNAPSHOT = DEFAULT_RUN_DIR / "snapshots/20261130-r1r2-fusion-probe"
POLICIES = ("only_flagged", "always_confirm", "evidence_gated")
QUALITY_FIXTURES = {
    "OBJ-E": {"min_depth_m": 1.2},
    "Building_112": {"clipped_hint": True},
    "Vessel_035": {"clipped_hint": True},
}
_PLACEHOLDER_PNG = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+j2ZkAAAAASUVORK5CYII="
)
_LEVEL = {"D0": "intact", "D1": "minor", "D2": "severe"}


class FrozenVLM(BaseVLMClient):
    backend_name = "offline_replay"
    model_name = "frozen-vlm-probabilities"

    def __init__(self, rounds: dict[str, dict[str, Any]]) -> None:
        self.rounds = rounds

    def _response(self, target_id: str, stage: str) -> VLMResponse:
        observed = self.rounds[target_id][stage]
        probability = observed["p_dmg"]
        level = _LEVEL.get(observed["level"], "uncertain")
        result = {"p_dmg": probability, "observed_evidence": observed["basis"]}
        if stage == "r1":
            result.update(initial_damage_level=level, needs_recheck=probability >= 0.5)
        else:
            result.update(damage_severity=level, verdict="confirmed" if probability >= 0.5 else "ruled_out")
        return VLMResponse(result, json.dumps(observed, ensure_ascii=False), self.model_name, observed["latency_ms"])

    def assess_round1(self, target_id, images):
        return self._response(target_id, "r1")

    def assess_round2(self, target_id, question, round1_images, round2_images):
        return self._response(target_id, "r2")


def _prior(row: dict[str, Any]) -> dict[str, Any]:
    # Airport category labels contain damage descriptions, so reduce them to object classes.
    category = str(row["category"]).lower()
    family = next((name for name in ("tower", "hangar", "vessel", "building", "vehicle") if name in category), "aircraft")
    fields = ("distance_m", "target_span_px", "view_angle_deg", "occluded", "r1_evidence_sufficient", "r1_quality_decision")
    return {"scene": row["suite"], "object_class": family, **{key: row[key] for key in fields if key in row}}


def _run_policy(manifest, rounds, workdir: Path, policy: str, quality_fixtures) -> dict[str, Any]:
    placeholder = workdir / "placeholder.png"
    placeholder.write_bytes(_PLACEHOLDER_PNG)
    records = []
    center = SurveyCenter(policy, workdir / policy, FrozenVLM(rounds), dispatch_policy=policy)
    try:
        for row in manifest:
            target = row["target_id"]
            prior = _prior(row)
            center.register_target(target, "Scout", metadata=prior)
            center.submit_upload(target, 1, "Scout", placeholder, f"{target}-R1")
            first = center.run_initial_assessment(target)
            r1 = first["assessment"]["result"]
            evidence = first.get("evidence_state") or classify_round1_evidence(r1, prior)["state"]
            dispatched = first["recheck_task"] is not None
            quality = None
            r2 = None
            fused = None
            if dispatched:
                center.dispatch_recheck(target, "Inspector")
                center.submit_upload(target, 2, "Inspector", placeholder, f"{target}-R2", metadata=quality_fixtures.get(target))
                second = center.run_final_assessment(target)
                quality = second.get("quality_gate")
                r2 = second["assessment"]["result"]
                fused = second.get("fused_decision")
            if fused is None:
                fused = fuse_round1_round2(r1, r2, dispatch_state=evidence)
            before = fuse_round1_round2(r1, r2, dispatch_state=evidence)
            verdict = fused["verdict"]
            records.append({
                "target_id": target,
                "prior": prior,
                "ground_truth_damaged": row["damage_gt"] == "damaged",
                "predicted_damaged": {"confirmed": True, "ruled_out": False}.get(verdict),
                "r2_dispatched": dispatched,
                "evidence_state": evidence,
                "evidence_reasons": first.get("evidence_reasons"),
                "r1_p_dmg": r1["p_dmg"],
                "r2_p_dmg": r2["p_dmg"] if r2 else None,
                "before_quality_gate": before["verdict"],
                "final_verdict": verdict,
                "quality_gate": quality,
                "fusion_action": fused["fusion_action"],
                "r1_time_s": rounds[target]["r1"]["latency_ms"] / 1000.0,
                "r2_time_s": rounds[target]["r2"]["latency_ms"] / 1000.0 if dispatched else 0.0,
                "part_hit": None,
            })
    finally:
        center.close()
    return {
        "metrics_by_n_uavs": {n: compute_dispatch_metrics(records, n_parallel_uavs=n) for n in (1, 4, 6)},
        "records": records,
    }


def replay(snapshot_dir: Path = DEFAULT_SNAPSHOT, *, work_root: Path = DEFAULT_RUN_DIR) -> dict[str, Any]:
    snapshot_dir, work_root = snapshot_dir.resolve(), work_root.resolve()
    if snapshot_dir == work_root or snapshot_dir in work_root.parents:
        raise ValueError("Replay work directory must be outside the frozen snapshot")
    manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))
    responses = json.loads((snapshot_dir / "vlm_probs.json").read_text(encoding="utf-8"))
    reference = json.loads((snapshot_dir / "summary.json").read_text(encoding="utf-8"))
    rounds = {row["target_id"]: {stage: row[stage] for stage in ("r1", "r2")} for row in responses}
    if len(rounds) != len(manifest) or set(rounds) != {row["target_id"] for row in manifest}:
        raise ValueError("Frozen response and manifest target IDs differ")
    work_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dispatch-replay-", dir=work_root) as directory:
        work = Path(directory)
        raw = {p: _run_policy(manifest, rounds, work, p, {}) for p in POLICIES}
        gated_work = work / "gated"
        gated_work.mkdir()
        gated = {p: _run_policy(manifest, rounds, gated_work, p, QUALITY_FIXTURES) for p in POLICIES}
    return {
        "total_targets": len(manifest),
        "snapshot_inputs": ["manifest.json", "vlm_probs.json", "summary.json"],
        "raw_geometry_available": "The frozen manifest has scene and class but no observed distance, pixel span, or view angle.",
        "time_model": "Frozen VLM latencies only, scheduled separately per round. No flight durations are available.",
        "part_hit_availability": "The frozen responses contain free-text observations and no structured part matches, so the denominator is zero.",
        "quality_fixture_source": "Scenario inputs supplied in the task for three known R2 anomalies. OBJ-E depth is a synthetic hard-clip input, not a measured frame depth.",
        "quality_fixture_inputs": QUALITY_FIXTURES,
        "snapshot_reference_r1_only": reference.get("A_VLM_R1_only", {}).get("all"),
        "policy_comparison_raw": raw,
        "policy_comparison_with_quality_gate": gated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN_DIR / "dispatch_replay.json")
    args = parser.parse_args()
    snapshot = args.snapshot.resolve()
    out = args.out.resolve()
    if snapshot == out or snapshot in out.parents:
        parser.error("--out must be outside the snapshot directory")
    result = replay(snapshot, work_root=out.parent)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
