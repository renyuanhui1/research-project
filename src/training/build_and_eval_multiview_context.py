#!/usr/bin/env python3
"""Plan B: Multi-Image Sliding-Window Context LoRA dataset builder & 104-target evaluator.

Strictly pure-new external data (zero UE images, zero legacy 08+14).
1. `--stage build`:
   - Reads cleaned `vlm_pure_new_1260_balanced` (1,000 train / 108 val), scrubs any
     residual audit phrases ("无生成伪影" etc.) from basis texts;
   - Generates physics-consistent center close-up crops (0.50x window) from the
     1344x768 external images to synthesize `[global_view, closeup_view]` 2-frame
     sliding-window context sequences (teaching the model to anchor closeup local
     breaches against global proportions so D1 does not inflate to D2);
   - Mixes 1,000 2-frame context samples + 500 single-image samples (total 1,500,
     trained for exactly 1 epoch ~188 steps to stay in the cross-domain sweet spot).
2. `--stage eval`:
   - Evaluates the single best adapter (`adapter_best_a`) on 104 unified targets:
     - `single_30m_crop`
     - `ctx_2frame_30c_10f` (`[30m_crop, 10m_full]`)
     - `ctx_3frame_30c_10f_5f` (`[30m_crop, 10m_full, 5m_full]`)
     and extracts exact class probabilities for optional A+B fusion.
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any


VLM_BASE = Path("/data/ryh2025/local/models/Qwen3.5-9B-hf")
ORD = {"D0": 0, "D1": 1, "D2": 2}
INV = {0: "D0", 1: "D1", 2: "D2"}

BASE_RULES = (
    "无毁伤：可见结构完整，无明确破损或变形。\n"
    "轻度毁伤：局部穿孔、撕裂、凹折、边缘破损或有限缺件，主体及关键连接仍连续。\n"
    "重度毁伤：大面积或主体/关键结构明显断裂、缺失、塌陷或整体失稳。\n"
    "不要根据外观推断功能损失；正常门窗、舱口、格栅、阴影和做旧不算损伤。\n"
    "看不清的部位不得编造。\n"
    "先写可见依据再定级，仅输出 JSON：{\"判断依据\":\"可见依据\",\"damage_level\":\"无毁伤/轻度毁伤/重度毁伤\"}。"
)

SINGLE_PROMPT = "请依据无人机图像中直接可见的结构，评估最清晰、最主要目标的外观损伤。\n" + BASE_RULES

CTX2_PROMPT = (
    "以下为无人机抵近同一目标的2帧滑动窗口观测序列："
    "图1为较远距离全局视图（用于判断目标整体轮廓以及受损面积占整目标的真实比例），"
    "图2为抵近后的近景视图（用于核实局部物理破损细节）。\n"
    "严禁把图2近景放大后破口占画面的比例误当成整目标大面积坍塌；请综合图1全局轮廓与图2近景细节统一判定该目标的外观损伤。\n"
    + BASE_RULES
)

CTX3_PROMPT = (
    "以下为无人机由远到近抵近同一目标的3帧滑动窗口观测序列："
    "图1为中距全局视图，图2为中近全景视图，图3为近距局部特写视图。\n"
    "严禁把近景特写中局部破口占画面的比例误当成整目标大面积坍塌，也不要因特写丢失整体上下文而漏判整体坍塌；"
    "请综合滑动窗口内3帧的全局轮廓与局部细节统一判定该目标的外观损伤。\n"
    + BASE_RULES
)


def scrub_audit_jargon(assistant_content: str) -> str:
    try:
        obj = json.loads(assistant_content)
    except Exception:
        return assistant_content
    b = str(obj.get("判断依据", "")).strip()
    # Remove entire clauses containing synthetic-audit jargon so model never learns "clean/no artifact -> D0"
    clauses = re.split(r"([，,。；;])", b)
    bad_kw = ("伪影", "穿帮", "合成痕迹", "渲染异常", "AI生成", "生成痕迹", "画面清晰自然", "画面清晰无")
    kept: list[str] = []
    i = 0
    while i < len(clauses):
        seg = clauses[i]
        sep = clauses[i + 1] if i + 1 < len(clauses) else ""
        if any(k in seg for k in bad_kw):
            # Preserve clean leading sub-phrase before "且/并/，" if it has physical content
            cleaned = re.sub(r"(?:且|并)?(?:未见|无)?(?:任何|明显|异常)?(?:生成)?(?:伪影|穿帮|合成痕迹|渲染异常)[^，,。；;]*", "", seg)
            cleaned = re.sub(r"画面清晰(?:自然|且|无)?$", "", cleaned).strip(" ，,。；;且并")
            if len(cleaned) >= 8 and not any(k in cleaned for k in bad_kw):
                kept.append(cleaned + (sep or "。"))
        else:
            if seg.strip():
                kept.append(seg + sep)
        i += 2
    b2 = "".join(kept)
    b2 = re.sub(r"[，,]{2,}", "，", b2)
    b2 = re.sub(r"[，,]([。；;])", r"\1", b2).strip(" ，,。；;")
    if not b2:
        b2 = "主体及可见结构形态正常，未见明确物理破损或结构塌陷。"
    elif not b2.endswith("。"):
        b2 += "。"
    obj["判断依据"] = b2
    return json.dumps(obj, ensure_ascii=False)


def make_center_closeup(src_img: Path, dst_img: Path, frac: float = 0.50) -> Path:
    from PIL import Image

    if dst_img.is_file():
        return dst_img
    dst_img.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_img) as im:
        im = im.convert("RGB")
        w, h = im.size
        cw, ch = max(256, int(w * frac)), max(192, int(h * frac))
        x0 = (w - cw) // 2
        y0 = (h - ch) // 2
        crop = im.crop((x0, y0, x0 + cw, y0 + ch))
        crop.save(dst_img, quality=92)
    return dst_img


def stage_build(args: argparse.Namespace) -> None:
    src_vlm = Path(args.src_vlm_dir)
    out_dir = Path(args.out_dir)
    crop_dir = out_dir / "closeup_crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)

    def load_jsonl(p: Path) -> list[dict[str, Any]]:
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    raw_train = load_jsonl(src_vlm / "lora_train_basis.jsonl")
    raw_val = load_jsonl(src_vlm / "lora_val_a_basis.jsonl")

    def build_split(rows: list[dict[str, Any]], include_single_ratio: float) -> list[dict[str, Any]]:
        out_rows: list[dict[str, Any]] = []
        for idx, r in enumerate(rows):
            img_abs = Path(r["messages"][0]["content"][0]["image"])
            clean_ans = scrub_audit_jargon(r["messages"][1]["content"])
            meta = dict(r["meta"])
            # Crop zoom factor: tighter for high_far (0.45), moderate for 30m/20m (0.55), gentler for 10m (0.62)
            scale = meta.get("scale", "")
            frac = 0.45 if scale == "high_far" else (0.62 if "10m" in scale else 0.55)
            sid = meta["sample_id"].replace("/", "_")
            crop_p = make_center_closeup(img_abs, crop_dir / f"{sid}_close.jpg", frac=frac)

            # 1) Always add 2-frame sliding-window context sample: [global, closeup]
            m_ctx = dict(meta)
            m_ctx["sample_id"] = meta["sample_id"] + "::ctx2"
            m_ctx["input_mode"] = "ctx2_global_closeup"
            out_rows.append(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": str(img_abs)},
                                {"type": "image", "image": str(crop_p.resolve())},
                                {"type": "text", "text": CTX2_PROMPT},
                            ],
                        },
                        {"role": "assistant", "content": clean_ans},
                    ],
                    "meta": m_ctx,
                }
            )

            # 2) Optionally keep single-image sample to retain strong single-view 30m accuracy
            if include_single_ratio >= 1.0 or rng.random() < include_single_ratio:
                m_s = dict(meta)
                m_s["sample_id"] = meta["sample_id"] + "::single"
                m_s["input_mode"] = "single_global"
                out_rows.append(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "image": str(img_abs)},
                                    {"type": "text", "text": SINGLE_PROMPT},
                                ],
                            },
                            {"role": "assistant", "content": clean_ans},
                        ],
                        "meta": m_s,
                    }
                )
        return out_rows

    train_out = build_split(raw_train, include_single_ratio=args.single_ratio)
    val_out = build_split(raw_val, include_single_ratio=0.5)
    rng.shuffle(train_out)

    def write_jsonl(p: Path, data: list[dict[str, Any]]) -> None:
        with p.open("w", encoding="utf-8") as f:
            for obj in data:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "lora_train_basis.jsonl", train_out)
    write_jsonl(out_dir / "lora_val_a_basis.jsonl", val_out)

    residual_bad = sum(
        1 for r in train_out if any(k in r["messages"][1]["content"] for k in ("伪影", "穿帮", "合成痕迹"))
    )
    summary = {
        "built_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "src_vlm_dir": str(src_vlm),
        "train_total": len(train_out),
        "val_total": len(val_out),
        "residual_audit_jargon_cnt": residual_bad,
        "train_modes": dict(Counter(r["meta"]["input_mode"] for r in train_out)),
        "train_grades": dict(Counter(r["meta"]["ground_truth_v2"] for r in train_out)),
        "val_modes": dict(Counter(r["meta"]["input_mode"] for r in val_out)),
        "val_grades": dict(Counter(r["meta"]["ground_truth_v2"] for r in val_out)),
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PLAN_B_BUILD_DONE", json.dumps(summary, ensure_ascii=False), flush=True)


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


def stage_eval(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((cache_dir / "unified_104_index.json").read_text(encoding="utf-8"))

    processor = AutoProcessor.from_pretrained(VLM_BASE, local_files_only=True)
    tokenizer = processor.tokenizer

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

    def logits_to_probs(step_logits: torch.Tensor) -> list[float]:
        c_scores = []
        for cls in ("D0", "D1", "D2"):
            tids = class_token_groups[cls]
            vals = torch.tensor([float(step_logits[t]) for t in tids], dtype=torch.float32)
            c_scores.append(float(torch.logsumexp(vals, dim=0)))
        return [round(x, 5) for x in F.softmax(torch.tensor(c_scores, dtype=torch.float32), dim=0).tolist()]

    def bayes_fuse(prob_list: list[list[float] | None], weights: list[float]) -> tuple[str | None, list[float] | None]:
        valid = [(p, w) for p, w in zip(prob_list, weights) if p is not None]
        if not valid:
            return None, None
        w_sum = sum(w for _, w in valid) or 1.0
        log_b = [0.0, 0.0, 0.0]
        for p, w in valid:
            wn = w / w_sum
            for c in range(3):
                log_b[c] += wn * math.log(max(p[c], 1e-6))
        m = max(log_b)
        exps = [math.exp(x - m) for x in log_b]
        z = sum(exps)
        post = [round(x / z, 5) for x in exps]
        return INV[max(range(3), key=lambda c: post[c])], post

    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        VLM_BASE, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    )
    model = PeftModel.from_pretrained(base, Path(args.adapter)).eval()

    def load_view(item: dict[str, Any], vkey: str) -> Image.Image:
        vinfo = item["views"][vkey]
        im = Image.open(cache_dir / vinfo["image_path"]).convert("RGB")
        if vinfo.get("crop_bbox_xyxy"):
            im = im.crop(vinfo["crop_bbox_xyxy"])
        return im

    def infer_imgs(images: list[Image.Image], prompt: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        messages = [
            {
                "role": "user",
                "content": [
                    *({"type": "image", "image": im} for im in images),
                    {"type": "text", "text": prompt},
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

        probs = None
        decoded_prefix = ""
        target_tok_set = {tid for tids in class_token_groups.values() for tid in tids}
        for step_idx, tok_id in enumerate(new_ids.tolist()):
            tok_str = tokenizer.decode([tok_id], skip_special_tokens=True)
            if '"damage_level"' in decoded_prefix and (tok_id in target_tok_set or any(ch in tok_str for ch in ("无", "轻", "重"))):
                probs = logits_to_probs(gen.scores[step_idx][0])
                break
            decoded_prefix += tok_str
        prob_pred = INV[max(range(3), key=lambda c: probs[c])] if probs is not None else lv
        return {
            "level": lv or prob_pred,
            "prob_pred": prob_pred,
            "probs": probs,
            "basis": basis,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    t_start = time.time()
    records: list[dict[str, Any]] = []
    jsonl_p = out_dir / "planB_context_104.jsonl"
    with jsonl_p.open("w", encoding="utf-8") as fout:
        for idx, item in enumerate(index, 1):
            im30 = load_view(item, "30m_crop")
            im10 = load_view(item, "10m_full")
            im5 = load_view(item, "5m_full")

            r_s30 = infer_imgs([im30], SINGLE_PROMPT)
            r_c2 = infer_imgs([im30, im10], CTX2_PROMPT)
            r_c3 = infer_imgs([im30, im10, im5], CTX3_PROMPT)
            ab2_pred, ab2_post = bayes_fuse([r_s30["probs"], r_c2["probs"]], [0.7, 1.3])
            ab3_pred, ab3_post = bayes_fuse([r_s30["probs"], r_c2["probs"], r_c3["probs"]], [0.7, 1.3, 0.5])

            rec = {
                "target_id": item["target_id"],
                "scene": item["scene"],
                "category": item["category"],
                "severity": item["severity"],
                "single_30m_crop": r_s30["level"],
                "ctx2_30c_10f": r_c2["level"],
                "ctx3_30c_10f_5f": r_c3["level"],
                "ab_fuse_s30_ctx2": ab2_pred or r_c2["level"],
                "ab_fuse_s30_ctx2_ctx3": ab3_pred or r_c2["level"],
                "details": {
                    "single_30m_crop": r_s30,
                    "ctx2_30c_10f": r_c2,
                    "ctx3_30c_10f_5f": r_c3,
                    "ab_fuse_s30_ctx2_post": ab2_post,
                    "ab_fuse_s30_ctx2_ctx3_post": ab3_post,
                },
            }
            records.append(rec)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if idx % 20 == 0 or idx == len(index):
                o1 = sum(1 for r in records if r["single_30m_crop"] == r["severity"])
                o2 = sum(1 for r in records if r["ctx2_30c_10f"] == r["severity"])
                o3 = sum(1 for r in records if r["ctx3_30c_10f_5f"] == r["severity"])
                oab = sum(1 for r in records if r["ab_fuse_s30_ctx2"] == r["severity"])
                print(
                    f"  [PlanB] {idx:3d}/{len(index)} s30={o1}/{idx} ctx2={o2}/{idx} ctx3={o3}/{idx} ab2={oab}/{idx} elapsed={time.time()-t_start:.1f}s",
                    flush=True,
                )

    metrics = {
        k: summarize_3class(records, k)
        for k in ("single_30m_crop", "ctx2_30c_10f", "ctx3_30c_10f_5f", "ab_fuse_s30_ctx2", "ab_fuse_s30_ctx2_ctx3")
    }
    summary = {
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "adapter": str(args.adapter),
        "elapsed_s": round(time.time() - t_start, 1),
        "metrics": metrics,
    }
    (out_dir / "summary_planB_104.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PLAN_B_EVAL_DONE " + " | ".join(f"{k}={v['label']}" for k, v in metrics.items()), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["build", "eval"], required=True)
    ap.add_argument("--src-vlm-dir", type=str, default="/data/ryh2025/research-project/datasets/20261215_qwen_img21_multiscale/vlm_pure_new_1260_balanced")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--cache-dir", type=str, default="/data/ryh2025/research-project/eval/20261211_unified_104_cache")
    ap.add_argument("--adapter", type=str, default="")
    ap.add_argument("--single-ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()
    if args.stage == "build":
        stage_build(args)
    else:
        stage_eval(args)


if __name__ == "__main__":
    main()
