#!/usr/bin/env python3
"""Zero-shot evaluation of one or more Qwen3.5-9B LoRA adapters on 20261211 unified 104 targets.

Reuses the exact blind GDINO crop_bbox_xyxy from the frozen 20261211/20261212
evaluations and the exact inference logic from damage_template_worker.py so results
are 100% apples-to-apples comparable against 12.1 LoRA.
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime
import json
from pathlib import Path
import re
import time
from typing import Any


VLM_BASE = Path("/data/ryh2025/local/models/Qwen3.5-9B-hf")
PROMPT_JSONL = Path("/data/ryh2025/research-project/datasets/20261216_qwen_img21_vfinal/audit_1050_divbg/vlm_clean_bal/lora_val_a_basis.jsonl")
ORD = {"D0": 0, "D1": 1, "D2": 2}
INV = {0: "D0", 1: "D1", 2: "D2"}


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


def median_vote(levels: list[str | None]) -> str | None:
    vals = sorted(ORD[lv] for lv in levels if lv in ORD)
    if not vals:
        return None
    return INV[vals[len(vals) // 2]]


def summarize_3class(records: list[dict[str, Any]], pred_key: str) -> dict[str, Any]:
    n = len(records)
    hit = sum(1 for r in records if r.get(pred_key) == r["severity"])
    cm = Counter((r["severity"], r.get(pred_key) or "NONE") for r in records)
    return {
        "correct": hit,
        "total": n,
        "accuracy_pct": round(hit / n * 100.0, 1) if n else 0.0,
        "label": f"{hit}/{n} ({hit / n * 100.0:.1f}%)" if n else "—",
        "confusion": {f"{g}->{p}": cm[(g, p)] for g in ("D0", "D1", "D2") for p in ("D0", "D1", "D2", "NONE") if cm[(g, p)] > 0},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True, help="Directory holding unified_104_index.json & images/")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--adapters", nargs="+", required=True, help="List of name=path pairs")
    ap.add_argument("--views", nargs="+", default=["far_crop", "30m_crop", "10m_crop", "10m_full", "5m_full"])
    args = ap.parse_args()

    import torch
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index = json.loads((args.cache_dir / "unified_104_index.json").read_text(encoding="utf-8"))
    with PROMPT_JSONL.open(encoding="utf-8") as fh:
        basis_prompt = json.loads(fh.readline())["messages"][0]["content"][1]["text"]

    print(f"EVAL_INIT targets={len(index)} adapters={len(args.adapters)} views={args.views}", flush=True)
    processor = AutoProcessor.from_pretrained(VLM_BASE, local_files_only=True)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        VLM_BASE, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    )

    def run_single_image(model, pil_img: Image.Image) -> tuple[str | None, str, float]:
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
        with torch.no_grad():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=384, repetition_penalty=1.05)
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        raw = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        parsed = parse_json_loose(raw) or {}
        lv = normalize_level(parsed.get("damage_level")) or fallback_level(raw)
        basis = str(parsed.get("判断依据") or raw)
        return lv, basis, round((time.perf_counter() - t0) * 1000.0, 1)

    all_summary: dict[str, Any] = {
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "targets": len(index),
        "views": args.views,
        "adapters": {},
    }

    peft_model = None
    for spec in args.adapters:
        name, path_str = spec.split("=", 1)
        adapter_path = Path(path_str)
        print(f"\n=== ADAPTER {name}: {adapter_path} ===", flush=True)
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(base, adapter_path, adapter_name=name).eval()
        else:
            peft_model.load_adapter(adapter_path, adapter_name=name)
            peft_model.set_adapter(name)
            peft_model.eval()

        t_ad = time.time()
        jsonl_p = args.out_dir / f"{name}_104.jsonl"
        records: list[dict[str, Any]] = []
        with jsonl_p.open("w", encoding="utf-8") as fout:
            for idx, item in enumerate(index, 1):
                rec: dict[str, Any] = {
                    "target_id": item["target_id"],
                    "scene": item["scene"],
                    "category": item["category"],
                    "severity": item["severity"],
                    "basis": {},
                    "ms": {},
                }
                for vkey in args.views:
                    vinfo = item["views"][vkey]
                    im = Image.open(args.cache_dir / vinfo["image_path"]).convert("RGB")
                    bbox = vinfo.get("crop_bbox_xyxy")
                    if bbox:
                        im = im.crop(bbox)
                    lv, basis, ms = run_single_image(peft_model, im)
                    rec[vkey] = lv
                    rec["basis"][vkey] = basis
                    rec["ms"][vkey] = ms

                if all(k in rec for k in ("30m_crop", "10m_full", "5m_full")):
                    rec["F1_30c_10f_5f"] = median_vote([rec["30m_crop"], rec["10m_full"], rec["5m_full"]])
                if all(k in rec for k in ("30m_crop", "10m_crop", "10m_full")):
                    rec["F2_30c_10c_10f"] = median_vote([rec["30m_crop"], rec["10m_crop"], rec["10m_full"]])
                if all(k in rec for k in ("far_crop", "30m_crop", "10m_full")):
                    rec["F0_far_30c_10f"] = median_vote([rec["far_crop"], rec["30m_crop"], rec["10m_full"]])

                records.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if idx % 20 == 0 or idx == len(index):
                    cur_10f = sum(1 for r in records if r.get("10m_full") == r["severity"])
                    cur_f1 = sum(1 for r in records if r.get("F1_30c_10f_5f") == r["severity"])
                    print(
                        f"  [{name}] {idx:3d}/{len(index)} 10f={cur_10f}/{idx} F1={cur_f1}/{idx} elapsed_s={time.time()-t_ad:.1f}",
                        flush=True,
                    )

        ad_metrics = {}
        for k in list(args.views) + ["F0_far_30c_10f", "F1_30c_10f_5f", "F2_30c_10c_10f"]:
            if any(k in r for r in records):
                ad_metrics[k] = summarize_3class(records, k)
        all_summary["adapters"][name] = {
            "adapter_path": str(adapter_path),
            "elapsed_s": round(time.time() - t_ad, 1),
            "metrics": ad_metrics,
        }
        (args.out_dir / "summary_104.json").write_text(json.dumps(all_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"ADAPTER_DONE {name}: " + " | ".join(f"{k}={v['label']}" for k, v in ad_metrics.items()), flush=True)

    print("ALL_EVAL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
