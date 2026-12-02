"""Evidence rules, quality-gated fusion, and replay metrics."""

import math
from typing import Any

from control.capture_quality import CAPTURE_QUALITY_FIELDS, CaptureQualityResult, evaluate_capture_quality


DAMAGE_LEVELS = {"minor", "moderate", "severe"}


def classify_round1_evidence(
    r1_result: dict[str, Any],
    r1_metadata: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta = r1_metadata or {}
    cfg = config or {}
    level = r1_result.get("initial_damage_level")
    prob = r1_result.get("p_dmg")
    if not isinstance(prob, (int, float)) or not 0.0 <= prob <= 1.0:
        prob = None
    high = float(cfg.get("damage_prob_threshold", 0.5))
    low = float(cfg.get("rule_out_prob_max", 0.05))
    reasons = []
    if r1_result.get("needs_recheck") is True and (level in DAMAGE_LEVELS or r1_result.get("suspected_damaged_parts")):
        reasons.append("round1_flagged_damage")
    if prob is not None and prob >= high:
        reasons.append("damage_probability_high")
    if reasons:
        return {"state": "confirmed_damaged", "should_dispatch": True, "reasons": reasons}

    sufficient = meta.get("r1_evidence_sufficient") is True or r1_result.get("r1_evidence_sufficient") is True
    if level in {"suspected", "uncertain"}:
        reasons.append("round1_damage_uncertain")
    distance = meta.get("distance_m")
    span = meta.get("target_span_px")
    angle = meta.get("view_angle_deg")
    if distance is not None and distance > float(cfg.get("max_rule_out_dist_m", 15.0)):
        reasons.append("target_too_far")
    if span is not None and span < float(cfg.get("min_rule_out_span_px", 100.0)):
        reasons.append("target_span_too_small")
    if angle is not None and abs(angle) > float(cfg.get("max_rule_out_view_angle_deg", 65.0)):
        reasons.append("view_angle_too_large")
    if meta.get("occluded") is True:
        reasons.append("target_occluded")
    if meta.get("r1_quality_decision", "accept") != "accept":
        reasons.append("round1_quality_failed")
    if prob is not None and low < prob < high:
        reasons.append("damage_probability_gray_zone")
    if r1_result.get("uncertainties") and not sufficient:
        reasons.append("round1_uncertainties")
    if not sufficient and any(value is None or not math.isfinite(value) for value in (distance, span, angle)):
        reasons.append("missing_geometry_evidence")
    if level not in {"intact", "none"} or prob is None or not prob <= low:
        reasons.append("damage_not_ruled_out")
    return {
        "state": "insufficient_evidence" if reasons else "ruled_out",
        "should_dispatch": bool(reasons),
        "reasons": reasons or ["clear_intact_evidence"],
    }


def fuse_round1_round2(
    r1_result: dict[str, Any],
    r2_result: dict[str, Any] | None,
    *,
    dispatch_state: str,
    r2_quality: CaptureQualityResult | dict[str, Any] | None = None,
) -> dict[str, Any]:
    quality = r2_quality.to_dict() if isinstance(r2_quality, CaptureQualityResult) else r2_quality or {}
    if not quality and r2_result:
        quality = r2_result.get("capture_quality") or r2_result.get("quality_gate") or {}
        if not quality:
            fields = {key: r2_result[key] for key in CAPTURE_QUALITY_FIELDS if key in r2_result}
            if fields:
                quality = evaluate_capture_quality(**fields).to_dict()
    gate = quality.get("decision", "accept") if quality else None
    reasons = list(quality.get("reasons", ()))
    recapture = gate in {"reject", "recapture_backstep"}
    r1_level = r1_result.get("initial_damage_level", "uncertain")
    r1_parts = r1_result.get("suspected_damaged_parts") or []
    has_r1_damage = dispatch_state == "confirmed_damaged" or r1_level in DAMAGE_LEVELS
    if r2_result is not None and not recapture:
        result = dict(r2_result)
        result.setdefault("confirmed_damaged_parts", list(r2_result.get("damaged_parts") or ()))
        action = "accept_r2"
    else:
        r1_intact = r1_level in {"intact", "none"} and not has_r1_damage
        fallback_level = "intact" if r1_intact else r1_level
        if has_r1_damage and r1_level not in DAMAGE_LEVELS:
            fallback_level = "suspected"
        result = {
            "target_type": r1_result.get("target_type"),
            "damage_severity": fallback_level,
            "confirmed_damaged_parts": list(r1_parts) if has_r1_damage else [],
            "verdict": "confirmed" if has_r1_damage else "ruled_out" if r1_intact else "still_uncertain",
            "p_dmg": r1_result.get("p_dmg"),
        }
        if gate == "reject" or "too_close_clip_risk" in reasons:
            action = "fallback_to_r1_reject_r2_clip"
        elif recapture:
            border = {"target_border_clipped", "part_out_of_frame"}.intersection(reasons)
            action = "recapture_preserve_r1_damage" if border and has_r1_damage else "recapture_required"
            if not has_r1_damage:
                result["verdict"] = "still_uncertain"
                result["damage_severity"] = "uncertain"
        else:
            action = "round1_only"
    return {
        **result,
        "dispatch_state": dispatch_state,
        "quality_gate_decision": gate,
        "quality_reasons": reasons,
        "recapture_recommended": recapture,
        "fusion_action": action,
    }


def compute_dispatch_metrics(
    records: list[dict[str, Any]], *, n_parallel_uavs: int = 6
) -> dict[str, Any]:
    """Score labeled targets and simulate each flight round as a separate parallel batch."""
    if n_parallel_uavs < 1:
        raise ValueError("n_parallel_uavs must be positive")

    tp = fp = tn = fn = part_hits = part_count = dispatched = abstentions = 0
    stage_times: dict[int, list[float]] = {1: [], 2: []}
    for row in records:
        truth = row["ground_truth_damaged"]
        predicted = row["predicted_damaged"]
        abstentions += predicted is None
        # Abstentions count as incorrect within the appropriate truth class.
        tp += truth and predicted is True
        fn += truth and predicted is not True
        tn += not truth and predicted is False
        fp += not truth and predicted is not False
        if truth and row.get("part_hit") is not None:
            part_count += 1
            part_hits += bool(row["part_hit"])
        stage_times[1].append(float(row.get("r1_time_s", 0.0)))
        if row.get("r2_dispatched"):
            dispatched += 1
            stage_times[2].append(float(row.get("r2_time_s", 0.0)))

    serial = sum(sum(durations) for durations in stage_times.values())
    parallel = 0.0
    for durations in stage_times.values():
        loads = [0.0] * n_parallel_uavs
        for duration in durations:
            i = min(range(n_parallel_uavs), key=loads.__getitem__)
            loads[i] += duration
        parallel += max(loads)
    n = len(records)
    tpr = tp / (tp + fn) if tp + fn else None
    tnr = tn / (tn + fp) if tn + fp else None
    return {
        "total_targets": n,
        "accuracy": (tp + tn) / n if n else None,
        "balanced_accuracy": 0.5 * (tpr + tnr) if tpr is not None and tnr is not None else None,
        "tpr": tpr,
        "tnr": tnr,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "abstentions": abstentions,
        "part_hit_rate": part_hits / part_count if part_count else None,
        "part_hit_count": part_hits,
        "part_hit_denominator": part_count,
        "part_hit_denominator_definition": "Ground-truth damaged targets with an available part-level match outcome.",
        "avg_dispatches_per_target": (n + dispatched) / n if n else None,
        "r2_dispatch_rate": dispatched / n if n else None,
        "serial_time_s": serial,
        "parallel_time_s": parallel,
        "parallel_speedup": serial / parallel if parallel else None,
        "n_parallel_uavs": n_parallel_uavs,
    }
