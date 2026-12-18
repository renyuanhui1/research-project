#!/usr/bin/env python3
"""Evaluate direct-level LoRA + basis LoRA dual ensemble under nominal & ordinal scale-aware 2A.

Zero UE leakage:
  - Both adapters are trained solely on pure-external synthetic data (SHA-256 verified).
  - Single-view model/ensemble selection is pre-locked on V1 val before evaluating UE 104.
  - Ordinal and scale-aware Bayesian sensor confusion matrices are physics-prior constants
    (generalizing Plan A eps=0.10 without fitting any parameter on UE 104 labels).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

from PIL import Image, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
TRAIN_DIR = SCRIPT_DIR.parent / "training"
for p in (SCRIPT_DIR, TRAIN_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from build_level_dataset import LEVEL_ANSWER_PREFIX, PROMPT_LEVEL_ZH  # noqa: E402
from eval_dual_channel_2a import (  # noqa: E402
    DEFAULT_ADAPTER as DEFAULT_BASIS_ADAPTER,
    DEFAULT_ORIG_CACHE,
    DEFAULT_UE_CACHE,
    DEFAULT_V1_TRAIN,
    DEFAULT_V1_VAL,
    build_class_token_groups,
    fuse_linear,
    infer_lora_single,
    load_ue_view_image,
    load_v1_jsonl,
    verify_zero_overlap,
)
from eval_latent_sliding_window import (  # noqa: E402
    INV,
    ORD,
    PROMPT_JSONL,
    SCALE_W,
    VIEWS_4,
    VLM_BASE,
    adaptive_2a_weights,
    bayes_fuse,
    hard_votes,
    shannon_entropy,
    summarize_3class,
)

VIEWS_5 = ("far_crop", "30m_crop", "10m_crop", "10m_full", "5m_full")

# Principled physics-prior 3x3 row-stochastic sensor confusion matrices M[y_true, y_obs].
# Symmetric ordinal channel (only 2 parameters: adjacent alpha=0.18, 2-step beta=0.02).
M_ORDINAL_SYM: list[list[float]] = [
    [0.80, 0.18, 0.02],
    [0.18, 0.64, 0.18],
    [0.02, 0.18, 0.80],
]

# Scale-aware ordinal sensor model:
#   far/30m: subtle D1 often under-observed as D0;
#   10m    : balanced ordinal confusion;
#   5m     : close-up hole fills frame, so local D1 often over-observed as D2.
M_ORDINAL_SCALE: dict[str, list[list[float]]] = {
    "far_crop": [
        [0.86, 0.12, 0.02],
        [0.30, 0.62, 0.08],
        [0.06, 0.20, 0.74],
    ],
    "30m_crop": [
        [0.86, 0.12, 0.02],
        [0.30, 0.62, 0.08],
        [0.06, 0.20, 0.74],
    ],
    "10m_crop": [
        [0.88, 0.10, 0.02],
        [0.16, 0.66, 0.18],
        [0.02, 0.14, 0.84],
    ],
    "10m_full": [
        [0.88, 0.10, 0.02],
        [0.16, 0.66, 0.18],
        [0.02, 0.14, 0.84],
    ],
    "5m_full": [
        [0.86, 0.11, 0.03],
        [0.12, 0.56, 0.32],
        [0.03, 0.17, 0.80],
    ],
}

MODEL_SCHEMES: dict[str, tuple[str, ...]] = {
    "basis": ("basis",),
    "level": ("level",),
    "level_tta": ("level_tta",),
    "basis_level": ("basis", "level"),
    "basis_level_tta": ("basis", "level_tta"),
}


def nominal_confusion_matrix(eps: float = 0.10) -> list[list[float]]:
    """Exact matrix form of Plan A symmetric noise floor (1-eps)*I + (eps/3)*1."""
    diag = 1.0 - eps + eps / 3.0
    off = eps / 3.0
    return [[diag if i == j else off for j in range(3)] for i in range(3)]


def bayes_fuse_ordinal(
    prob_list: list[list[float]],
    weights: list[float],
    channel_matrices: list[list[list[float]]],
    temp: float = 1.0,
) -> tuple[str, list[float], float]:
    """Bayesian latent-state update using per-view observation confusion matrices M_s[y_true, y_obs].

    Reduces identically to eval_latent_sliding_window.bayes_fuse(..., eps=eps) when
    every M_s equals nominal_confusion_matrix(eps).
    """
    if not (len(prob_list) == len(weights) == len(channel_matrices)):
        raise ValueError("prob_list, weights, and channel_matrices must have equal length")
    w_sum = sum(weights) if sum(weights) > 0 else 1.0
    log_b = [0.0, 0.0, 0.0]
    for probs, w, mat in zip(prob_list, weights, channel_matrices):
        wn = w / w_sum
        for y_true in range(3):
            likelihood = sum(float(probs[k]) * float(mat[y_true][k]) for k in range(3))
            log_b[y_true] += wn * math.log(max(likelihood, 1e-6)) / temp
    m = max(log_b)
    exps = [math.exp(x - m) for x in log_b]
    z = sum(exps)
    post = [x / z for x in exps]
    pred_idx = max(range(3), key=lambda c: post[c])
    return INV[pred_idx], [round(x, 4) for x in post], round(shannon_entropy(post), 4)


def weights_5view_from_2a(w_2a_4: dict[str, float]) -> dict[str, float]:
    """Split 10m weight evenly across 10m_crop and 10m_full so 10m total weight stays balanced."""
    half_10m = round(w_2a_4["10m_full"] * 0.5, 4)
    return {
        "far_crop": w_2a_4["far_crop"],
        "30m_crop": w_2a_4["30m_crop"],
        "10m_crop": half_10m,
        "10m_full": half_10m,
        "5m_full": w_2a_4["5m_full"],
    }


def fuse_channels(
    ch_probs: dict[str, list[float]],
    channels: tuple[str, ...],
    mode: str = "linear",
    eps: float = 0.10,
) -> list[float]:
    plist = [ch_probs[c] for c in channels]
    if len(plist) == 1:
        return [round(float(x), 5) for x in plist[0]]
    if mode == "linear":
        return fuse_linear(plist)
    if mode == "bayes":
        _, post, _ = bayes_fuse(plist, [1.0] * len(plist), eps=eps)
        return [round(float(x), 5) for x in post]
    raise ValueError(f"Unknown mode: {mode}")


def _score(probs: list[list[float]], grades: list[int]) -> tuple[int, float]:
    hit = 0
    nll = 0.0
    for p, g in zip(probs, grades):
        if max(range(3), key=lambda c: p[c]) == g:
            hit += 1
        nll -= math.log(max(float(p[g]), 1e-8))
    return hit, -nll / max(len(grades), 1)


def select_locked_model_scheme(
    val_ch_probs: list[dict[str, list[float]]],
    val_grades: list[int],
    eps: float = 0.10,
) -> dict[str, Any]:
    """Pre-lock single-image model/ensemble scheme strictly on V1 validation set."""
    cands: dict[str, dict[str, Any]] = {}
    best_name = ""
    best_key = (-1, -1e9)
    n = len(val_grades)
    for mode in ("linear", "bayes"):
        for sname, chs in MODEL_SCHEMES.items():
            if len(chs) == 1 and mode == "bayes":
                continue
            full_name = sname if len(chs) == 1 else f"{sname}_{mode}"
            fused = [fuse_channels(r, chs, mode=mode, eps=eps) for r in val_ch_probs]
            hit, neg_nll = _score(fused, val_grades)
            cands[full_name] = {
                "channels": list(chs),
                "mode": mode,
                "correct": hit,
                "total": n,
                "accuracy_pct": round(hit / max(n, 1) * 100.0, 1),
                "label": f"{hit}/{n} ({hit / max(n, 1) * 100.0:.1f}%)",
                "nll": round(-neg_nll, 4),
            }
            if (hit, neg_nll) > best_key:
                best_key = (hit, neg_nll)
                best_name = full_name
    return {
        "locked_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "locked_scheme": best_name,
        "locked_channels": cands[best_name]["channels"],
        "locked_mode": cands[best_name]["mode"],
        "val_summary": cands[best_name],
        "all_val_candidates": cands,
    }


def infer_level_probs(
    model: Any,
    processor: Any,
    class_token_groups: dict[str, list[int]],
    pil_img: Image.Image,
    prompt_text: str = PROMPT_LEVEL_ZH,
) -> dict[str, Any]:
    """Single teacher-forced forward pass at prefix '{\"damage_level\":\"' for direct-level LoRA."""
    import torch
    import torch.nn.functional as F

    tokenizer = processor.tokenizer
    t0 = time.perf_counter()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(model.device)
    pref_ids = tokenizer.encode(LEVEL_ANSWER_PREFIX, add_special_tokens=False, return_tensors="pt").to(model.device)
    cat_ids = torch.cat([inputs["input_ids"], pref_ids], dim=1)
    fwd_inputs = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "mm_token_type_ids")}
    fwd_inputs["input_ids"] = cat_ids
    fwd_inputs["attention_mask"] = torch.ones_like(cat_ids)
    if "mm_token_type_ids" in inputs:
        fwd_inputs["mm_token_type_ids"] = torch.cat(
            [inputs["mm_token_type_ids"], torch.zeros_like(pref_ids, dtype=inputs["mm_token_type_ids"].dtype)],
            dim=1,
        )
    with torch.inference_mode():
        logits = model(**fwd_inputs, logits_to_keep=1, use_cache=False).logits[0, -1]
    c_scores = []
    for cls in ("D0", "D1", "D2"):
        vals = torch.tensor([float(logits[t]) for t in class_token_groups[cls]], dtype=torch.float32)
        c_scores.append(float(torch.logsumexp(vals, dim=0)))
    probs = [round(x, 5) for x in F.softmax(torch.tensor(c_scores, dtype=torch.float32), dim=0).tolist()]
    pred = INV[max(range(3), key=lambda c: probs[c])]
    return {
        "level": pred,
        "prob_pred": pred,
        "probs": probs,
        "entropy": round(shannon_entropy(probs), 4),
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def evaluate_all_schemes_ue104(
    index: list[dict[str, Any]],
    per_target_views: dict[str, dict[str, dict[str, list[float]]]],
    lock_info: dict[str, Any],
    eps: float = 0.10,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate all single-view, 4-view, and 5-view nominal / ordinal / scale-aware 2A schemes."""
    m_nom = nominal_confusion_matrix(eps)
    specs: dict[str, tuple[tuple[str, ...], str]] = {}
    for sname, chs in MODEL_SCHEMES.items():
        specs[sname if len(chs) == 1 else f"{sname}_linear"] = (chs, "linear")
        if len(chs) > 1:
            specs[f"{sname}_bayes"] = (chs, "bayes")

    results: dict[str, dict[str, Any]] = {}
    locked_name = lock_info["locked_scheme"]
    locked_recs: list[dict[str, Any]] = []

    for sname, (chs, mode) in specs.items():
        recs: list[dict[str, Any]] = []
        for item in index:
            tid = item["target_id"]
            vmap = per_target_views[tid]
            rec: dict[str, Any] = {
                "target_id": tid,
                "scene": item["scene"],
                "category": item["category"],
                "severity": item["severity"],
                "per_view": {},
            }
            for vkey in VIEWS_5:
                p = fuse_channels(vmap[vkey], chs, mode=mode, eps=eps)
                lv = INV[max(range(3), key=lambda c: p[c])]
                rec["per_view"][vkey] = {"level": lv, "probs": p, "entropy": round(shannon_entropy(p), 4)}
                rec[vkey] = lv

            rec.update(hard_votes({k: rec["per_view"][k] for k in VIEWS_4}))
            crop_30m = item["views"]["30m_crop"]
            w4_2a, a30 = adaptive_2a_weights(
                crop_30m.get("crop_bbox_xyxy"), crop_source=crop_30m.get("crop_source")
            )
            w5_2a = weights_5view_from_2a(w4_2a)
            w5_fix = weights_5view_from_2a(SCALE_W)
            rec["area_ratio_30m"] = a30

            p4 = [rec["per_view"][k]["probs"] for k in VIEWS_4]
            p5 = [rec["per_view"][k]["probs"] for k in VIEWS_5]
            ws4_fix = [SCALE_W[k] for k in VIEWS_4]
            ws4_2a = [w4_2a[k] for k in VIEWS_4]
            ws5_fix = [w5_fix[k] for k in VIEWS_5]
            ws5_2a = [w5_2a[k] for k in VIEWS_5]

            rec["nom_fix_4v"], _, _ = bayes_fuse_ordinal(p4, ws4_fix, [m_nom] * 4)
            rec["nom_2A_4v"], _, _ = bayes_fuse_ordinal(p4, ws4_2a, [m_nom] * 4)
            rec["ord_sym_2A_4v"], _, _ = bayes_fuse_ordinal(p4, ws4_2a, [M_ORDINAL_SYM] * 4)
            rec["ord_scale_fix_4v"], _, _ = bayes_fuse_ordinal(p4, ws4_fix, [M_ORDINAL_SCALE[k] for k in VIEWS_4])
            rec["ord_scale_2A_4v"], post_4, ent_4 = bayes_fuse_ordinal(
                p4, ws4_2a, [M_ORDINAL_SCALE[k] for k in VIEWS_4]
            )

            rec["nom_2A_5v"], _, _ = bayes_fuse_ordinal(p5, ws5_2a, [m_nom] * 5)
            rec["ord_sym_2A_5v"], _, _ = bayes_fuse_ordinal(p5, ws5_2a, [M_ORDINAL_SYM] * 5)
            rec["ord_scale_fix_5v"], _, _ = bayes_fuse_ordinal(p5, ws5_fix, [M_ORDINAL_SCALE[k] for k in VIEWS_5])
            rec["ord_scale_2A_5v"], post_5, ent_5 = bayes_fuse_ordinal(
                p5, ws5_2a, [M_ORDINAL_SCALE[k] for k in VIEWS_5]
            )
            rec["post_ord_scale_2A_4v"] = post_4
            rec["entropy_ord_scale_2A_4v"] = ent_4
            rec["post_ord_scale_2A_5v"] = post_5
            rec["entropy_ord_scale_2A_5v"] = ent_5
            recs.append(rec)

        metric_keys = list(VIEWS_5) + [
            "hard_all4",
            "nom_fix_4v",
            "nom_2A_4v",
            "ord_sym_2A_4v",
            "ord_scale_fix_4v",
            "ord_scale_2A_4v",
            "nom_2A_5v",
            "ord_sym_2A_5v",
            "ord_scale_fix_5v",
            "ord_scale_2A_5v",
        ]
        results[sname] = {k: summarize_3class(recs, k) for k in metric_keys}
        if sname == locked_name:
            locked_recs = recs

    return {"locked_scheme": locked_name, "locked_ue104": results[locked_name], "all_schemes": results}, locked_recs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--level-adapter", type=Path, required=True)
    ap.add_argument("--basis-adapter", type=Path, default=DEFAULT_BASIS_ADAPTER)
    ap.add_argument("--v1-train", type=Path, default=DEFAULT_V1_TRAIN)
    ap.add_argument("--v1-val", type=Path, default=DEFAULT_V1_VAL)
    ap.add_argument("--ue-cache", type=Path, default=DEFAULT_UE_CACHE)
    ap.add_argument("--orig-ue-jsonl", type=Path, default=DEFAULT_ORIG_CACHE)
    ap.add_argument("--val-basis-cache", type=Path, default=None, help="Optional v1_val90_lora.jsonl to reuse basis val probs")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--eps", type=float, default=0.10)
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_v1_jsonl(args.v1_train, deduplicate=True)
    val_rows = load_v1_jsonl(args.v1_val, deduplicate=True)
    ue_index = json.loads((args.ue_cache / "unified_104_index.json").read_text(encoding="utf-8"))
    ue_raw_paths = sorted(
        {(args.ue_cache / item["views"][v]["image_path"]).resolve() for item in ue_index for v in VIEWS_5}
    )
    leak_report = verify_zero_overlap(
        [Path(r["image_path"]) for r in train_rows],
        [Path(r["image_path"]) for r in val_rows],
        ue_raw_paths,
    )
    print(f"INIT train={len(train_rows)} val={len(val_rows)} ue={len(ue_index)} leak={leak_report}", flush=True)

    with PROMPT_JSONL.open(encoding="utf-8") as fh:
        basis_prompt = json.loads(fh.readline())["messages"][0]["content"][1]["text"]

    processor = AutoProcessor.from_pretrained(VLM_BASE, local_files_only=True)
    class_token_groups = build_class_token_groups(processor.tokenizer)
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        VLM_BASE, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    ).eval()

    # Load both adapters onto the shared frozen base model
    model = PeftModel.from_pretrained(base_model, args.level_adapter, adapter_name="level").eval()
    model.load_adapter(args.basis_adapter, adapter_name="basis")

    # 1. V1 Val 90: reuse basis if provided, run level + mirror TTA fresh
    val_basis_map: dict[str, dict[str, Any]] = {}
    if args.val_basis_cache and args.val_basis_cache.exists():
        for line in args.val_basis_cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                val_basis_map[str(obj["sample_id"])] = obj["orig"]
        print(f"Reusing {len(val_basis_map)} V1 val basis probs from {args.val_basis_cache}", flush=True)

    val_ch_probs: list[dict[str, list[float]]] = []
    t_val = time.time()
    for i, row in enumerate(val_rows):
        sid = row["sample_id"]
        im = Image.open(row["image_path"]).convert("RGB")
        im_mir = ImageOps.mirror(im)

        model.set_adapter("level")
        res_lv = infer_level_probs(model, processor, class_token_groups, im)
        res_lv_m = infer_level_probs(model, processor, class_token_groups, im_mir)
        p_lv_tta = fuse_linear([res_lv["probs"], res_lv_m["probs"]])

        if sid in val_basis_map:
            p_basis = val_basis_map[sid]["probs"]
        else:
            model.set_adapter("basis")
            p_basis = infer_lora_single(model, processor, class_token_groups, im, basis_prompt)["probs"]

        val_ch_probs.append({"basis": p_basis, "level": res_lv["probs"], "level_tta": p_lv_tta})
        if (i + 1) % 30 == 0 or (i + 1) == len(val_rows):
            print(f"  [v1_val] {i + 1}/{len(val_rows)} elapsed={time.time() - t_val:.1f}s", flush=True)

    lock_info = select_locked_model_scheme(val_ch_probs, [r["grade"] for r in val_rows], eps=args.eps)
    (args.out_dir / "lock_level.json").write_text(json.dumps(lock_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"LOCKED_ON_V1_VAL scheme={lock_info['locked_scheme']} val={lock_info['val_summary']['label']}", flush=True)

    # 2. UE 104 5-view inference: reuse 4 cached basis views, compute missing basis 10m_crop + all 5 level views (+mirror)
    orig_ue_map: dict[str, dict[str, Any]] = {}
    if args.orig_ue_jsonl.exists():
        for line in args.orig_ue_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                orig_ue_map[r["target_id"]] = r["per_view"]
        print(f"Reusing cached 4-view basis probs for {len(orig_ue_map)} UE targets", flush=True)

    ue_raw_jsonl = args.out_dir / "ue104_5view_level_basis.jsonl"
    cached_ue: dict[str, dict[str, Any]] = {}
    if ue_raw_jsonl.exists():
        for line in ue_raw_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cached_ue[obj["target_id"]] = obj

    per_target_views: dict[str, dict[str, dict[str, list[float]]]] = {}
    t_ue = time.time()
    with ue_raw_jsonl.open("a", encoding="utf-8") as fout:
        for idx_i, item in enumerate(ue_index, 1):
            tid = item["target_id"]
            if tid in cached_ue:
                rec = cached_ue[tid]
            else:
                rec = {
                    "target_id": tid,
                    "scene": item["scene"],
                    "category": item["category"],
                    "severity": item["severity"],
                    "views": {},
                }
                for vkey in VIEWS_5:
                    im = load_ue_view_image(args.ue_cache, item["views"][vkey])
                    im_mir = ImageOps.mirror(im)

                    model.set_adapter("level")
                    r_lv = infer_level_probs(model, processor, class_token_groups, im)
                    r_lv_m = infer_level_probs(model, processor, class_token_groups, im_mir)
                    p_tta = fuse_linear([r_lv["probs"], r_lv_m["probs"]])

                    if tid in orig_ue_map and vkey in orig_ue_map[tid]:
                        r_bs = orig_ue_map[tid][vkey]
                    else:
                        model.set_adapter("basis")
                        r_bs = infer_lora_single(model, processor, class_token_groups, im, basis_prompt)

                    rec["views"][vkey] = {
                        "basis": r_bs,
                        "level": r_lv,
                        "level_mirror": r_lv_m,
                        "level_tta_probs": p_tta,
                    }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

            per_target_views[tid] = {
                vkey: {
                    "basis": rec["views"][vkey]["basis"]["probs"],
                    "level": rec["views"][vkey]["level"]["probs"],
                    "level_tta": rec["views"][vkey]["level_tta_probs"],
                }
                for vkey in VIEWS_5
            }
            if idx_i % 20 == 0 or idx_i == len(ue_index):
                print(f"  [ue104] {idx_i}/{len(ue_index)} elapsed={time.time() - t_ue:.1f}s", flush=True)

    ue_res, locked_recs = evaluate_all_schemes_ue104(ue_index, per_target_views, lock_info, eps=args.eps)
    summary = {
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t_start, 1),
        "level_adapter": str(args.level_adapter),
        "basis_adapter": str(args.basis_adapter),
        "leak_check": leak_report,
        "lock": lock_info,
        "ue104": ue_res,
    }
    (args.out_dir / "summary_level_ordinal_2a.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (args.out_dir / "locked_predictions_104.jsonl").open("w", encoding="utf-8") as fout:
        for r in locked_recs:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== SUMMARY (UE 104 overall 3-class D0/D1/D2) ===", flush=True)
    for sname, m in ue_res["all_schemes"].items():
        print(
            f"  {sname:24s} | 30m={m['30m_crop']['label']:14s} | 10mF={m['10m_full']['label']:14s} "
            f"| 10mC={m['10m_crop']['label']:14s} | nom4={m['nom_2A_4v']['label']:14s} "
            f"| sym4={m['ord_sym_2A_4v']['label']:14s} | scl4={m['ord_scale_2A_4v']['label']:14s} "
            f"| scl5={m['ord_scale_2A_5v']['label']:14s}",
            flush=True,
        )
    print("LEVEL_ORDINAL_2A_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
