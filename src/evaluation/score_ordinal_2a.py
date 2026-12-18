#!/usr/bin/env python3
"""Score one or two basis-LoRA UE 104 latent JSONLs under nominal and scale-aware ordinal 2A."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_dual_channel_2a import fuse_linear  # noqa: E402
from eval_latent_sliding_window import (  # noqa: E402
    INV,
    SCALE_W,
    VIEWS_4,
    adaptive_2a_weights,
    hard_votes,
    summarize_3class,
)
from eval_level_ordinal_2a import (  # noqa: E402
    M_ORDINAL_SCALE,
    M_ORDINAL_SYM,
    bayes_fuse_ordinal,
    nominal_confusion_matrix,
)


def load_jsonl_map(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            out[obj["target_id"]] = obj
    return out


def eval_per_view_probs(
    index: list[dict[str, Any]],
    probs_map: dict[str, dict[str, list[float]]],
    eps: float = 0.10,
) -> dict[str, Any]:
    m_nom = nominal_confusion_matrix(eps)
    recs: list[dict[str, Any]] = []
    for item in index:
        tid = item["target_id"]
        pv = probs_map[tid]
        rec: dict[str, Any] = {"target_id": tid, "severity": item["severity"], "per_view": {}}
        for v in VIEWS_4:
            p = pv[v]
            lv = INV[max(range(3), key=lambda c: p[c])]
            rec["per_view"][v] = {"level": lv, "probs": p}
            rec[v] = lv
        rec.update(hard_votes(rec["per_view"]))
        c30 = item["views"]["30m_crop"]
        w2a, _ = adaptive_2a_weights(c30.get("crop_bbox_xyxy"), crop_source=c30.get("crop_source"))
        p4 = [pv[v] for v in VIEWS_4]
        ws_fix = [SCALE_W[v] for v in VIEWS_4]
        ws_2a = [w2a[v] for v in VIEWS_4]
        rec["nom_fix_4v"], _, _ = bayes_fuse_ordinal(p4, ws_fix, [m_nom] * 4)
        rec["nom_2A_4v"], _, _ = bayes_fuse_ordinal(p4, ws_2a, [m_nom] * 4)
        rec["ord_sym_2A_4v"], _, _ = bayes_fuse_ordinal(p4, ws_2a, [M_ORDINAL_SYM] * 4)
        rec["ord_scale_fix_4v"], _, _ = bayes_fuse_ordinal(p4, ws_fix, [M_ORDINAL_SCALE[v] for v in VIEWS_4])
        rec["ord_scale_2A_4v"], _, _ = bayes_fuse_ordinal(p4, ws_2a, [M_ORDINAL_SCALE[v] for v in VIEWS_4])
        recs.append(rec)
    keys = list(VIEWS_4) + [
        "hard_all4",
        "nom_fix_4v",
        "nom_2A_4v",
        "ord_sym_2A_4v",
        "ord_scale_fix_4v",
        "ord_scale_2A_4v",
    ]
    return {k: summarize_3class(recs, k) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ue-cache", type=Path, required=True)
    ap.add_argument("--new-jsonl", type=Path, required=True)
    ap.add_argument("--base-jsonl", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--eps", type=float, default=0.10)
    args = ap.parse_args()

    index = json.loads((args.ue_cache / "unified_104_index.json").read_text(encoding="utf-8"))
    new_m = load_jsonl_map(args.new_jsonl)
    base_m = load_jsonl_map(args.base_jsonl)

    probs_base = {tid: {v: base_m[tid]["per_view"][v]["probs"] for v in VIEWS_4} for tid in base_m}
    probs_new = {tid: {v: new_m[tid]["per_view"][v]["probs"] for v in VIEWS_4} for tid in new_m}
    probs_ens_lin = {
        tid: {v: fuse_linear([probs_base[tid][v], probs_new[tid][v]]) for v in VIEWS_4}
        for tid in new_m
    }
    m_nom = nominal_confusion_matrix(args.eps)
    probs_ens_bay = {
        tid: {
            v: bayes_fuse_ordinal([probs_base[tid][v], probs_new[tid][v]], [1.0, 1.0], [m_nom, m_nom])[1]
            for v in VIEWS_4
        }
        for tid in new_m
    }

    summary = {
        "vfinal_base": eval_per_view_probs(index, probs_base, args.eps),
        "vfinal_plus_closeup": eval_per_view_probs(index, probs_new, args.eps),
        "ensemble_linear": eval_per_view_probs(index, probs_ens_lin, args.eps),
        "ensemble_bayes": eval_per_view_probs(index, probs_ens_bay, args.eps),
    }
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== SCORE_ORDINAL_2A SUMMARY (UE 104 overall 3-class D0/D1/D2) ===", flush=True)
    for name, m in summary.items():
        print(
            f"  {name:22s} | 30m={m['30m_crop']['label']:14s} | 10m={m['10m_full']['label']:14s} "
            f"| 5m={m['5m_full']['label']:14s} | nom2A={m['nom_2A_4v']['label']:14s} "
            f"| ordScale2A={m['ord_scale_2A_4v']['label']:14s}",
            flush=True,
        )


if __name__ == "__main__":
    main()
