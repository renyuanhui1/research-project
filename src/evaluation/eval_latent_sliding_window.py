#!/usr/bin/env python3
"""Plan A: Zero-retrain Latent-State Sliding-Window Probability Filtering on 104 unified targets.

Extracts exact conditional class probabilities P(D0/D1/D2 | image, generated_basis)
at the damage_level value token position via teacher-forced forward logits (no extra
sampling noise), then performs scale-aware Bayesian belief updates in latent state
space y in {D0, D1, D2} across sliding-window sequences (far -> 30m -> 10m -> 5m),
reporting both 3-class accuracy and posterior Shannon entropy reduction.
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime
import json
import math
from pathlib import Path
import re
import time
from typing import Any


VLM_BASE = Path("/data/ryh2025/local/models/Qwen3.5-9B-hf")
PROMPT_JSONL = Path("/data/ryh2025/research-project/datasets/20261216_qwen_img21_vfinal/audit_1050_divbg/vlm_clean_bal/lora_val_a_basis.jsonl")
ORD = {"D0": 0, "D1": 1, "D2": 2}
INV = {0: "D0", 1: "D1", 2: "D2"}
VIEWS_4 = ("far_crop", "30m_crop", "10m_full", "5m_full")
VIEWS_3 = VIEWS_4[1:]
# Fixed scale weights favor the context/detail balance at 10m.
SCALE_W = {"far_crop": 0.35, "30m_crop": 1.00, "10m_full": 1.35, "5m_full": 0.65}

# Physics-prior 3x3 row-stochastic sensor confusion matrices M_s[y_true, y_obs]:
# far/30m under-observe subtle D1 as D0; 10m is balanced; 5m magnifies local D1 as D2.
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


def normalize_level(value: Any) -> str | None:
    if not value:
        return None
    text = str(value).strip()
    if re.fullmatch(r"D[0-2]", text):
        return text
    if any(k in text for k in ("无毁伤", "无损", "未毁伤", "完好")):
        return "D0"
    if any(k in text for k in ("严重", "重度")):
        return "D2"
    if any(k in text for k in ("轻度", "轻微")):
        return "D1"
    return None


def fallback_level(text: str) -> str | None:
    tail = text[-600:]
    for marker in ("damage_level", "毁伤等级", "结论", "定级", "最终判定", "等级为"):
        pos = tail.find(marker)
        if pos != -1:
            lv = normalize_level(tail[pos : pos + 80])
            if lv:
                return lv
    hits = re.findall(r"无毁伤|轻度毁伤|重度毁伤|轻度|重度|严重", text)
    return normalize_level(hits[-1]) if hits else None


def parse_json_loose(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if m:
        cleaned = m.group(1).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        s, e = cleaned.find("{"), cleaned.rfind("}")
        if s != -1 and e > s:
            try:
                obj = json.loads(cleaned[s : e + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                pass
    return None


def shannon_entropy(probs: list[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log(p)
    return h


def bayes_fuse(
    prob_list: list[list[float]],
    weights: list[float],
    temp: float = 1.0,
    entropy_weight: bool = False,
    eps: float = 0.0,
) -> tuple[str, list[float], float]:
    log_b = [0.0, 0.0, 0.0]
    max_h = math.log(3.0)
    eff_w = []
    for probs, w in zip(prob_list, weights):
        if entropy_weight:
            conf = max(0.05, 1.0 - shannon_entropy(probs) / max_h)
            eff_w.append(w * conf)
        else:
            eff_w.append(w)
    w_sum = sum(eff_w) if sum(eff_w) > 0 else 1.0
    for probs, w in zip(prob_list, eff_w):
        wn = w / w_sum
        for c in range(3):
            p_eff = (1.0 - eps) * probs[c] + eps / 3.0 if eps > 0.0 else max(probs[c], 1e-6)
            log_b[c] += wn * math.log(max(p_eff, 1e-6)) / temp
    m = max(log_b)
    exps = [math.exp(x - m) for x in log_b]
    z = sum(exps)
    post = [x / z for x in exps]
    pred_idx = max(range(3), key=lambda c: post[c])
    return INV[pred_idx], [round(x, 4) for x in post], round(shannon_entropy(post), 4)


def nominal_confusion_matrix(eps: float = 0.10) -> list[list[float]]:
    """Matrix form of Plan A symmetric noise floor (1 - eps) * I + (eps / 3) * 1."""
    diag = 1.0 - eps + eps / 3.0
    off = eps / 3.0
    return [[diag if i == j else off for j in range(3)] for i in range(3)]


def bayes_fuse_ordinal(
    prob_list: list[list[float]],
    weights: list[float],
    channel_matrices: list[list[list[float]]],
    temp: float = 1.0,
) -> tuple[str, list[float], float]:
    """Scale-aware ordinal Bayesian latent-state update using per-view M_s[y_true, y_obs]."""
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


def adaptive_2a_weights(
    crop_bbox_xyxy: list[int] | tuple[int, int, int, int] | None,
    image_size: tuple[int, int] = (1920, 1080),
    crop_source: str | None = None,
) -> tuple[dict[str, float], float]:
    """Use the 30m GDINO crop area, retaining bbox-only behavior for older indices."""
    # Fixed center crops carry no target size information. Use the neutral ratio.
    use_bbox = crop_source is None or crop_source.startswith("gdino")
    if use_bbox and crop_bbox_xyxy and len(crop_bbox_xyxy) == 4:
        x1, y1, x2, y2 = crop_bbox_xyxy
        area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / float(image_size[0] * image_size[1])
    else:
        area_ratio = 0.15
    if area_ratio < 0.08:
        weights = {"far_crop": 0.20, "30m_crop": 0.75, "10m_full": 1.35, "5m_full": 1.05}
    elif area_ratio > 0.22:
        weights = {"far_crop": 0.40, "30m_crop": 1.25, "10m_full": 1.35, "5m_full": 0.45}
    else:
        weights = SCALE_W.copy()
    return weights, round(area_ratio, 5)


def median_vote(levels: list[str | None]) -> str | None:
    """Take the upper median for an even number of valid levels."""
    vals = sorted(ORD[lv] for lv in levels if lv in ORD)
    return INV[vals[len(vals) // 2]] if vals else None


def hard_votes(per_view: dict[str, dict[str, Any]]) -> dict[str, str | None]:
    return {
        "hard_F1_30c_10f_5f": median_vote([per_view[k]["level"] for k in VIEWS_3]),
        "hard_all4": median_vote([per_view[k]["level"] for k in VIEWS_4]),
    }


def summarize_3class(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    n = len(records)
    hit = sum(1 for r in records if r.get(key) == r["severity"])
    cm = Counter((r["severity"], r.get(key) or "NONE") for r in records)
    return {
        "correct": hit,
        "total": n,
        "accuracy_pct": round(hit / n * 100.0, 1) if n else 0.0,
        "label": f"{hit}/{n} ({hit / n * 100.0:.1f}%)" if n else "—",
        "confusion": {f"{g}->{p}": cm[(g, p)] for g in ("D0", "D1", "D2") for p in ("D0", "D1", "D2", "NONE") if cm[(g, p)] > 0},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--adapters", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--views", nargs="+", default=list(VIEWS_4))
    ap.add_argument("--reuse-dir", type=Path, default=None, help="Optional dir with existing *_latent_104.jsonl to reuse generated basis for fast forward-only prob scoring")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((args.cache_dir / "unified_104_index.json").read_text(encoding="utf-8"))
    with PROMPT_JSONL.open(encoding="utf-8") as fh:
        basis_prompt = json.loads(fh.readline())["messages"][0]["content"][1]["text"]

    processor = AutoProcessor.from_pretrained(VLM_BASE, local_files_only=True)
    tokenizer = processor.tokenizer
    # Exact first-token ID groups for Qwen3.5 Chinese BPE ("无毁伤"->"无", "轻度毁伤"->"轻度", "重度毁伤"->"重度")
    def _tok_group(words: list[str]) -> list[int]:
        ids: list[int] = []
        for w in words:
            tid = tokenizer.encode(w, add_special_tokens=False)[0]
            if tid not in ids:
                ids.append(tid)
        return ids

    class_token_groups = {
        "D0": _tok_group(["无毁伤", "无"]),
        "D1": _tok_group(["轻度毁伤", "轻"]),
        "D2": _tok_group(["重度毁伤", "重"]),
    }
    print(f"PLAN_A_INIT targets={len(index)} class_token_groups={class_token_groups}", flush=True)

    def logits_to_probs(step_logits: torch.Tensor) -> list[float]:
        # Log-sum-exp over valid starting tokens of each damage label string
        c_scores = []
        for cls in ("D0", "D1", "D2"):
            tids = class_token_groups[cls]
            vals = torch.tensor([float(step_logits[t]) for t in tids], dtype=torch.float32)
            c_scores.append(float(torch.logsumexp(vals, dim=0)))
        c_tensor = torch.tensor(c_scores, dtype=torch.float32)
        p = F.softmax(c_tensor, dim=0).tolist()
        return [round(x, 5) for x in p]

    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        VLM_BASE, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    )

    def infer_with_probs(model, pil_img: Image.Image, cached: dict[str, Any] | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": basis_prompt},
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
        prompt_len = inputs["input_ids"].shape[1]

        if cached is not None and cached.get("basis"):
            basis = str(cached["basis"])
            lv = cached.get("level")
            safe_basis = json.dumps(basis, ensure_ascii=False)
            prefix_str = f'{{"判断依据": {safe_basis}, "damage_level": "'
            pref_ids = tokenizer.encode(prefix_str, add_special_tokens=False, return_tensors="pt").to(model.device)
            cat_ids = torch.cat([inputs["input_ids"], pref_ids], dim=1)
            cat_mask = torch.ones_like(cat_ids)
            fwd_inputs = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "mm_token_type_ids")}
            fwd_inputs["input_ids"] = cat_ids
            fwd_inputs["attention_mask"] = cat_mask
            if "mm_token_type_ids" in inputs:
                fwd_inputs["mm_token_type_ids"] = torch.cat(
                    [inputs["mm_token_type_ids"], torch.zeros_like(pref_ids, dtype=inputs["mm_token_type_ids"].dtype)],
                    dim=1,
                )
            with torch.no_grad():
                logits = model(**fwd_inputs).logits[0, -1]
            probs = logits_to_probs(logits)
            prob_pred = INV[max(range(3), key=lambda c: probs[c])]
            return {
                "level": lv or prob_pred,
                "prob_pred": prob_pred,
                "probs": probs,
                "entropy": round(shannon_entropy(probs), 4),
                "basis": basis,
                "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        with torch.no_grad():
            gen = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=320,
                repetition_penalty=1.05,
                return_dict_in_generate=True,
                output_scores=True,
            )

        new_ids = gen.sequences[0, prompt_len:]
        raw = tokenizer.decode(new_ids, skip_special_tokens=True)
        parsed = parse_json_loose(raw) or {}
        lv = normalize_level(parsed.get("damage_level")) or fallback_level(raw)
        basis = str(parsed.get("判断依据") or raw)

        # Locate exact token step where the damage_level value begins ("无"/"轻度"/"重度")
        probs = None
        decoded_prefix = ""
        target_tok_set = {tid for tids in class_token_groups.values() for tid in tids}
        for step_idx, tok_id in enumerate(new_ids.tolist()):
            tok_str = tokenizer.decode([tok_id], skip_special_tokens=True)
            if '"damage_level"' in decoded_prefix and (tok_id in target_tok_set or any(ch in tok_str for ch in ("无", "轻", "重"))):
                probs = logits_to_probs(gen.scores[step_idx][0])
                break
            decoded_prefix += tok_str

        # Fallback: single teacher-forced forward up to `"damage_level": "` if key order differed
        if probs is None:
            safe_basis = json.dumps(basis[:180], ensure_ascii=False)
            prefix_str = f'{{"判断依据": {safe_basis}, "damage_level": "'
            pref_ids = tokenizer.encode(prefix_str, add_special_tokens=False, return_tensors="pt").to(model.device)
            cat_ids = torch.cat([inputs["input_ids"], pref_ids], dim=1)
            cat_mask = torch.ones_like(cat_ids)
            fwd_inputs = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "mm_token_type_ids")}
            fwd_inputs["input_ids"] = cat_ids
            fwd_inputs["attention_mask"] = cat_mask
            if "mm_token_type_ids" in inputs:
                fwd_inputs["mm_token_type_ids"] = torch.cat(
                    [inputs["mm_token_type_ids"], torch.zeros_like(pref_ids, dtype=inputs["mm_token_type_ids"].dtype)],
                    dim=1,
                )
            with torch.no_grad():
                logits = model(**fwd_inputs).logits[0, -1]
            probs = logits_to_probs(logits)

        prob_pred = INV[max(range(3), key=lambda c: probs[c])]
        return {
            "level": lv or prob_pred,
            "prob_pred": prob_pred,
            "probs": probs,
            "entropy": round(shannon_entropy(probs), 4),
            "basis": basis,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    all_summary: dict[str, Any] = {
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "targets": len(index),
        "views": args.views,
        "adapters": {},
    }

    peft_model = None
    for spec in args.adapters:
        name, path_str = spec.split("=", 1)
        is_base_only = path_str.upper() in ("BASE", "NONE", "ZERO_SHOT")
        adapter_path = Path(path_str)
        print(f"\n=== PLAN A MODEL {name}: {'BASE (zero-shot)' if is_base_only else adapter_path} ===", flush=True)
        if is_base_only:
            if peft_model is not None:
                peft_model.disable_adapter_layers()
                active_model = peft_model.eval()
            else:
                active_model = base.eval()
        else:
            if peft_model is None:
                peft_model = PeftModel.from_pretrained(base, adapter_path, adapter_name=name).eval()
            else:
                peft_model.enable_adapter_layers()
                peft_model.load_adapter(adapter_path, adapter_name=name)
                peft_model.set_adapter(name)
                peft_model.eval()
            active_model = peft_model

        t_ad = time.time()
        cached_map: dict[str, dict[str, Any]] = {}
        if args.reuse_dir is not None:
            reuse_p = args.reuse_dir / f"{name}_latent_104.jsonl"
            if reuse_p.exists():
                for line in reuse_p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        cached_map[row["target_id"]] = row.get("per_view", {})
                print(f"  [{name}] Reusing cached basis for {len(cached_map)} targets from {reuse_p}", flush=True)

        jsonl_p = args.out_dir / f"{name}_latent_104.jsonl"
        records: list[dict[str, Any]] = []
        agree_cnt = 0
        total_views = 0
        with jsonl_p.open("w", encoding="utf-8") as fout:
            for idx, item in enumerate(index, 1):
                rec: dict[str, Any] = {
                    "target_id": item["target_id"],
                    "scene": item["scene"],
                    "category": item["category"],
                    "severity": item["severity"],
                    "per_view": {},
                }
                c_views = cached_map.get(item["target_id"], {})
                for vkey in args.views:
                    vinfo = item["views"][vkey]
                    im = Image.open(args.cache_dir / vinfo["image_path"]).convert("RGB")
                    if vinfo.get("crop_bbox_xyxy"):
                        im = im.crop(vinfo["crop_bbox_xyxy"])
                    res = infer_with_probs(active_model, im, cached=c_views.get(vkey))
                    rec["per_view"][vkey] = res
                    rec[vkey] = res["level"]
                    total_views += 1
                    if res["prob_pred"] == res["level"]:
                        agree_cnt += 1

                pv = rec["per_view"]
                rec.update(hard_votes(pv))

                # Latent-state sliding-window Bayesian filtering across windows
                crop_30m = item["views"]["30m_crop"]
                w_2a, a30 = adaptive_2a_weights(
                    crop_30m.get("crop_bbox_xyxy"), crop_source=crop_30m.get("crop_source")
                )
                rec["area_ratio_30m"] = a30
                windows = {
                    "latent_eq_30c_10f": (["30m_crop", "10m_full"], [1.0, 1.0], False, 0.0),
                    "latent_wt_30c_10f": (["30m_crop", "10m_full"], [SCALE_W["30m_crop"], SCALE_W["10m_full"]], False, 0.0),
                    "latent_eq_30c_10f_5f": (["30m_crop", "10m_full", "5m_full"], [1.0, 1.0, 1.0], False, 0.0),
                    "latent_wt_30c_10f_5f": (["30m_crop", "10m_full", "5m_full"], [SCALE_W["30m_crop"], SCALE_W["10m_full"], SCALE_W["5m_full"]], False, 0.0),
                    "latent_conf_30c_10f_5f": (["30m_crop", "10m_full", "5m_full"], [SCALE_W["30m_crop"], SCALE_W["10m_full"], SCALE_W["5m_full"]], True, 0.0),
                    "latent_wt_far_30c_10f": (["far_crop", "30m_crop", "10m_full"], [SCALE_W["far_crop"], SCALE_W["30m_crop"], SCALE_W["10m_full"]], False, 0.0),
                    "latent_wt_all4": (VIEWS_4, [SCALE_W[k] for k in VIEWS_4], False, 0.0),
                    "latent_conf_all4": (VIEWS_4, [SCALE_W[k] for k in VIEWS_4], True, 0.0),
                    "latent_robust_30c_10f_5f": (VIEWS_3, [SCALE_W[k] for k in VIEWS_3], False, 0.10),
                    "latent_robust_all4": (VIEWS_4, [SCALE_W[k] for k in VIEWS_4], False, 0.10),
                    "latent_adapt2A_all4": (VIEWS_4, [w_2a[k] for k in VIEWS_4], False, 0.10),
                }
                rec["latent_details"] = {}
                for wname, (vkeys, ws, ent_w, eps_val) in windows.items():
                    pred, post, ent = bayes_fuse([pv[k]["probs"] for k in vkeys], ws, entropy_weight=ent_w, eps=eps_val)
                    rec[wname] = pred
                    rec["latent_details"][wname] = {"post": post, "entropy": ent}

                mats_4 = [M_ORDINAL_SCALE[k] for k in VIEWS_4]
                for wname, ws in (
                    ("latent_ordScale_fixed_all4", [SCALE_W[k] for k in VIEWS_4]),
                    ("latent_ordScale_2A_all4", [w_2a[k] for k in VIEWS_4]),
                ):
                    pred, post, ent = bayes_fuse_ordinal([pv[k]["probs"] for k in VIEWS_4], ws, mats_4)
                    rec[wname] = pred
                    rec["latent_details"][wname] = {"post": post, "entropy": ent}

                records.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if idx % 20 == 0 or idx == len(index):
                    ok_h = sum(1 for r in records if r["hard_F1_30c_10f_5f"] == r["severity"])
                    ok_l = sum(1 for r in records if r["latent_wt_30c_10f_5f"] == r["severity"])
                    ok_l2 = sum(1 for r in records if r["latent_wt_30c_10f"] == r["severity"])
                    print(
                        f"  [{name}] {idx:3d}/{len(index)} agree={agree_cnt}/{total_views} hard_F1={ok_h}/{idx} latent_30_10_5={ok_l}/{idx} latent_30_10={ok_l2}/{idx} elapsed={time.time()-t_ad:.1f}s",
                        flush=True,
                    )

        metrics = {}
        keys = list(args.views) + [
            "hard_F1_30c_10f_5f",
            "hard_all4",
            "latent_eq_30c_10f",
            "latent_wt_30c_10f",
            "latent_eq_30c_10f_5f",
            "latent_wt_30c_10f_5f",
            "latent_conf_30c_10f_5f",
            "latent_wt_far_30c_10f",
            "latent_wt_all4",
            "latent_conf_all4",
            "latent_robust_30c_10f_5f",
            "latent_robust_all4",
            "latent_adapt2A_all4",
            "latent_ordScale_fixed_all4",
            "latent_ordScale_2A_all4",
        ]
        for k in keys:
            metrics[k] = summarize_3class(records, k)

        # Entropy progression statistics (far -> 30m -> 10m -> latent_wt_30c_10f_5f)
        mean_ent = {
            "far_crop": round(sum(r["per_view"]["far_crop"]["entropy"] for r in records) / len(records), 4),
            "30m_crop": round(sum(r["per_view"]["30m_crop"]["entropy"] for r in records) / len(records), 4),
            "10m_full": round(sum(r["per_view"]["10m_full"]["entropy"] for r in records) / len(records), 4),
            "5m_full": round(sum(r["per_view"]["5m_full"]["entropy"] for r in records) / len(records), 4),
            "latent_wt_30c_10f_5f": round(sum(r["latent_details"]["latent_wt_30c_10f_5f"]["entropy"] for r in records) / len(records), 4),
            "latent_wt_all4": round(sum(r["latent_details"]["latent_wt_all4"]["entropy"] for r in records) / len(records), 4),
            "latent_adapt2A_all4": round(sum(r["latent_details"]["latent_adapt2A_all4"]["entropy"] for r in records) / len(records), 4),
            "latent_ordScale_2A_all4": round(sum(r["latent_details"]["latent_ordScale_2A_all4"]["entropy"] for r in records) / len(records), 4),
        }

        all_summary["adapters"][name] = {
            "adapter_path": str(adapter_path),
            "elapsed_s": round(time.time() - t_ad, 1),
            "prob_level_agreement": f"{agree_cnt}/{total_views} ({agree_cnt / max(total_views, 1) * 100:.1f}%)",
            "mean_entropy": mean_ent,
            "metrics": metrics,
        }
        (args.out_dir / "summary_planA_104.json").write_text(json.dumps(all_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"PLAN_A_DONE {name}: " + " | ".join(f"{k}={metrics[k]['label']}" for k in ("30m_crop", "10m_full", "hard_F1_30c_10f_5f", "latent_adapt2A_all4", "latent_ordScale_2A_all4")), flush=True)

    print("PLAN_A_ALL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
