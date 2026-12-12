#!/usr/bin/env python3
"""Offline 104-target multi-scale damage evaluation on unified-altitude captures via 12.1 LoRA."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from harbor.damage_template_selector import DEFAULT_SSH_HOST, DEFAULT_SSH_KEY, RemoteGDINOLoraWorker

DEFAULT_CAPTURE_DIR = ROOT / "runs/captures/20261211-unified-60-75-104"
LEVELS = ("D0", "D1", "D2")
ORD = {"D0": 0, "D1": 1, "D2": 2}
INV = {0: "D0", 1: "D1", 2: "D2"}


def median_vote(levels: list[str | None]) -> str | None:
    vals = sorted(ORD[lv] for lv in levels if lv in ORD)
    if not vals:
        return None
    return INV[vals[len(vals) // 2]]


def accuracy_3class(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    n = len(records)
    hit = sum(1 for r in records if r.get(key) == r["severity"])
    return {
        "n": n,
        "correct": hit,
        "accuracy": round(hit / n, 4) if n else None,
        "label": f"{hit}/{n} ({hit / n * 100:.1f}%)" if n else "—",
    }


def stage_metrics(records: list[dict[str, Any]], stage_key: str) -> dict[str, Any]:
    n = len(records)
    correct_3 = 0
    mae_vals = []
    cm = {gt: {pr: 0 for pr in (*LEVELS, "OTHER")} for gt in LEVELS}
    crop_sources: Counter[str] = Counter()
    lat_ms: list[float] = []

    for r in records:
        gt = r["severity"]
        pred_obj = r[stage_key]
        pr = pred_obj["lora_level"]
        cm[gt][pr if pr in LEVELS else "OTHER"] += 1
        crop_sources[pred_obj["crop_source"]] += 1
        lat_ms.append(float(pred_obj["gdino_ms"]) + float(pred_obj["lora_ms"]))
        if pr == gt:
            correct_3 += 1
        if pr in ORD:
            mae_vals.append(abs(ORD[pr] - ORD[gt]))

    return {
        "n": n,
        "acc_3class_count": correct_3,
        "acc_3class": round(correct_3 / n, 4) if n else None,
        "label": f"{correct_3}/{n} ({correct_3 / n * 100:.1f}%)" if n else "—",
        "mae": round(sum(mae_vals) / len(mae_vals), 4) if mae_vals else None,
        "median_latency_ms": round(sorted(lat_ms)[len(lat_ms) // 2], 1) if lat_ms else None,
        "crop_sources": dict(crop_sources),
        "confusion_matrix": cm,
    }


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_capture_index(capture_dir: Path) -> tuple[list[str], dict[str, dict[str, dict[str, Any]]]]:
    manifest = json.loads((capture_dir / "manifest.json").read_text(encoding="utf-8"))
    by_target: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    order: list[str] = []
    for row in manifest["rows"]:
        tid = row["target_id"]
        if tid not in by_target:
            order.append(tid)
        by_target[tid][row["stage"]] = row
    return order, by_target


def run_far_vs_midrange(
    *,
    capture_dir: Path,
    out_dir: Path,
    ssh_host: str,
    ssh_key: str,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    order, by_target = _load_capture_index(capture_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "results_104.jsonl"
    results: list[dict[str, Any]] = []
    t0 = time.monotonic()

    with RemoteGDINOLoraWorker(host=ssh_host, key=ssh_key, timeout_s=timeout_s) as worker:
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for idx, tid in enumerate(order, 1):
                far_row = by_target[tid]["far_direct"]
                mid_row = by_target[tid]["midrange_30m"]
                is_road = far_row["category"] == "paved_road"

                far_res = worker.assess(capture_dir / far_row["image_path"], is_road=is_road)
                mid_res = worker.assess(capture_dir / mid_row["image_path"], is_road=is_road)

                rec = {
                    "target_id": tid,
                    "scene": far_row["scene"],
                    "task": far_row["task"],
                    "category": far_row["category"],
                    "severity": far_row["severity"],
                    "far_direct": {
                        "image_path": far_row["image_path"],
                        "alt_ue_m": far_row["alt_ue_m"],
                        "center_depth_m": far_row["center_depth_m"],
                        "crop_source": far_res.crop_source,
                        "det_class": far_res.det_class,
                        "det_confidence": round(float(far_res.det_confidence), 4) if far_res.det_confidence is not None else None,
                        "lora_level": far_res.lora_level,
                        "lora_basis": far_res.lora_basis,
                        "gdino_ms": round(float(far_res.gdino_ms), 1),
                        "lora_ms": round(float(far_res.lora_ms), 1),
                    },
                    "midrange_30m": {
                        "image_path": mid_row["image_path"],
                        "alt_ue_m": mid_row["alt_ue_m"],
                        "center_depth_m": mid_row["center_depth_m"],
                        "crop_source": mid_res.crop_source,
                        "det_class": mid_res.det_class,
                        "det_confidence": round(float(mid_res.det_confidence), 4) if mid_res.det_confidence is not None else None,
                        "lora_level": mid_res.lora_level,
                        "lora_basis": mid_res.lora_basis,
                        "gdino_ms": round(float(mid_res.gdino_ms), 1),
                        "lora_ms": round(float(mid_res.lora_ms), 1),
                    },
                }
                results.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                if idx % 10 == 0 or idx == len(order):
                    print(
                        f"[{idx:3d}/{len(order)}] {tid:26s} gt={far_row['severity']} "
                        f"far={far_res.lora_level}({far_res.crop_source}) "
                        f"mid30={mid_res.lora_level}({mid_res.crop_source})",
                        flush=True,
                    )

    elapsed_s = round(time.monotonic() - t0, 2)
    summary = {
        "created_at": datetime.now().astimezone().isoformat(),
        "capture_dir": str(capture_dir.relative_to(ROOT)) if capture_dir.is_relative_to(ROOT) else str(capture_dir),
        "model": "GDINO + Qwen3.5-9B + 12.1 LoRA (RemoteGDINOLoraWorker.assess)",
        "elapsed_s": elapsed_s,
        "overall": {
            "far_direct": stage_metrics(results, "far_direct"),
            "midrange_30m": stage_metrics(results, "midrange_30m"),
        },
    }
    _atomic_write_json(out_dir / "summary_104.json", summary)
    return summary


def run_multiscale_full(
    *,
    capture_dir: Path,
    out_dir: Path,
    ssh_host: str,
    ssh_key: str,
    prev_far_jsonl: Path | None = None,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    order, by_target = _load_capture_index(capture_dir)
    prev_far: dict[str, str | None] = {}
    if prev_far_jsonl is not None and prev_far_jsonl.is_file():
        for line in prev_far_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                prev_far[obj["target_id"]] = obj["far_direct"]["lora_level"]

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "results_104.jsonl"
    records: list[dict[str, Any]] = []
    t0 = time.monotonic()

    with RemoteGDINOLoraWorker(host=ssh_host, key=ssh_key, timeout_s=timeout_s) as worker:
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for idx, tid in enumerate(order, 1):
                r30 = by_target[tid]["midrange_30m"]
                r10 = by_target[tid]["midnear_10m"]
                r5 = by_target[tid]["close_5m"]

                p30 = capture_dir / r30["image_path"]
                p10 = capture_dir / r10["image_path"]
                p5 = capture_dir / r5["image_path"]

                res30 = worker.assess_images([p30])
                res10 = worker.assess_images([p10])
                res10_5 = worker.assess_images([p10, p5])

                vote_far_30_10 = median_vote([prev_far.get(tid), res30.lora_level, res10.lora_level])
                vote_30_10_pair = median_vote([res30.lora_level, res10.lora_level, res10_5.lora_level])

                rec = {
                    "target_id": tid,
                    "scene": r30["scene"],
                    "category": r30["category"],
                    "severity": r30["severity"],
                    "far_direct_crop": prev_far.get(tid),
                    "midrange_30m_full": res30.lora_level,
                    "midnear_10m_full": res10.lora_level,
                    "midnear10_close5_full": res10_5.lora_level,
                    "vote_far_30_10": vote_far_30_10,
                    "vote_30_10_pair": vote_30_10_pair,
                    "ms": {
                        "midrange_30m_full": round(float(res30.lora_ms), 1),
                        "midnear_10m_full": round(float(res10.lora_ms), 1),
                        "midnear10_close5_full": round(float(res10_5.lora_ms), 1),
                    },
                    "basis": {
                        "midrange_30m_full": res30.lora_basis,
                        "midnear_10m_full": res10.lora_basis,
                        "midnear10_close5_full": res10_5.lora_basis,
                    },
                }
                records.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                if idx % 10 == 0 or idx == len(order):
                    print(
                        f"[{idx:3d}/{len(order)}] {tid:26s} gt={r30['severity']} "
                        f"30f={res30.lora_level} 10f={res10.lora_level} "
                        f"10+5f={res10_5.lora_level} vote={vote_30_10_pair}",
                        flush=True,
                    )

    elapsed_s = round(time.monotonic() - t0, 2)
    keys = (
        "midrange_30m_full",
        "midnear_10m_full",
        "midnear10_close5_full",
        "vote_far_30_10",
        "vote_30_10_pair",
    )
    summary = {
        "created_at": datetime.now().astimezone().isoformat(),
        "capture_dir": str(capture_dir.relative_to(ROOT)) if capture_dir.is_relative_to(ROOT) else str(capture_dir),
        "model": "Qwen3.5-9B + 12.1 LoRA (uncropped full images)",
        "elapsed_s": elapsed_s,
        "overall_3class": {k: accuracy_3class(records, k) for k in keys},
    }
    _atomic_write_json(out_dir / "summary_104.json", summary)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("far_vs_midrange", "multiscale_full"), required=True)
    parser.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--prev-far-jsonl", type=Path, default=None)
    parser.add_argument("--ssh-host", default=DEFAULT_SSH_HOST)
    parser.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = (
        args.out_dir.resolve()
        if args.out_dir is not None
        else (ROOT / "runs/evaluation" / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-unified-{args.mode}")
    )
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is non-empty (pass --overwrite to replace): {out_dir}")
    if args.mode == "far_vs_midrange":
        summary = run_far_vs_midrange(
            capture_dir=args.capture_dir.resolve(),
            out_dir=out_dir,
            ssh_host=args.ssh_host,
            ssh_key=args.ssh_key,
            timeout_s=args.timeout_s,
        )
    else:
        summary = run_multiscale_full(
            capture_dir=args.capture_dir.resolve(),
            out_dir=out_dir,
            ssh_host=args.ssh_host,
            ssh_key=args.ssh_key,
            prev_far_jsonl=args.prev_far_jsonl.resolve() if args.prev_far_jsonl else None,
            timeout_s=args.timeout_s,
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
