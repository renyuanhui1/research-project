#!/usr/bin/env python3
"""Evaluate zero-shot Qwen3.5-9B vs V1 external-synthetic LoRA on RescueNet official test instances.

Strictly uses the identical prompt and decoding settings as the 104-target UE evaluation
(zero RescueNet training, zero RescueNet prompt tuning, zero 12.01 LoRA).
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
PROMPT_JSONL = Path("/data/ryh2025/research-project/datasets/20261201_scene_subset/vlm/lora_val_a_basis.jsonl")
DEFAULT_PROMPT = (
    "请依据无人机图像中直接可见的结构，评估最清晰、最主要目标的外观损伤。\n"
    "无毁伤：可见结构完整，无明确破损或变形。\n"
    "轻度毁伤：局部穿孔、撕裂、凹折、边缘破损或有限缺件，主体及关键连接仍连续。\n"
    "重度毁伤：大面积或主体/关键结构明显断裂、缺失、塌陷或整体失稳。\n"
    "不要根据外观推断功能损失；正常门窗、舱口、格栅、阴影和做旧不算损伤。\n"
    "看不清的部位不得编造。\n"
    '先写可见依据再定级，仅输出 JSON：{"判断依据":"可见依据","damage_level":"无毁伤/轻度毁伤/重度毁伤"}。'
)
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


def shannon_entropy(probs: list[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log(p)
    return h


def summarize_3class(records: list[dict[str, Any]], key: str = "level") -> dict[str, Any]:
    n = len(records)
    hit = sum(1 for r in records if r.get(key) == r["severity"])
    cm = Counter((r["severity"], r.get(key) or "NONE") for r in records)
    return {
        "correct": hit,
        "total": n,
        "accuracy_pct": round(hit / n * 100.0, 1) if n else 0.0,
        "label": f"{hit}/{n} ({hit / n * 100.0:.1f}%)" if n else "—",
        "confusion": {
            f"{g}->{p}": cm[(g, p)]
            for g in ("D0", "D1", "D2")
            for p in ("D0", "D1", "D2", "NONE")
            if cm[(g, p)] > 0
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True, help="Dir containing rescuenet_eval_manifest.json and crops/")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--adapters", nargs="+", required=True, help="name=path pairs (use BASE for zero-shot)")
    ap.add_argument("--base-model", type=Path, default=VLM_BASE)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.data_dir / "rescuenet_eval_manifest.json").read_text(encoding="utf-8"))
    instances = manifest["instances"]

    if PROMPT_JSONL.is_file():
        with PROMPT_JSONL.open(encoding="utf-8") as fh:
            basis_prompt = json.loads(fh.readline())["messages"][0]["content"][1]["text"]
    else:
        basis_prompt = DEFAULT_PROMPT

    processor = AutoProcessor.from_pretrained(args.base_model, local_files_only=True)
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
        p = F.softmax(torch.tensor(c_scores, dtype=torch.float32), dim=0).tolist()
        return [round(x, 5) for x in p]

    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base_model, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    )

    def infer_one(model, pil_img: Image.Image) -> dict[str, Any]:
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
            if '"damage_level"' in decoded_prefix and (
                tok_id in target_tok_set or any(ch in tok_str for ch in ("无", "轻", "重"))
            ):
                probs = logits_to_probs(gen.scores[step_idx][0])
                break
            decoded_prefix += tok_str

        if probs is None:
            safe_basis = json.dumps(basis[:180], ensure_ascii=False)
            prefix_str = f'{{"判断依据": {safe_basis}, "damage_level": "'
            pref_ids = tokenizer.encode(prefix_str, add_special_tokens=False, return_tensors="pt").to(model.device)
            cat_ids = torch.cat([inputs["input_ids"], pref_ids], dim=1)
            fwd_inputs = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "mm_token_type_ids")}
            fwd_inputs["input_ids"] = cat_ids
            fwd_inputs["attention_mask"] = torch.ones_like(cat_ids)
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

    summary: dict[str, Any] = {
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "dataset": manifest["dataset"],
        "total_instances": len(instances),
        "selected_counts": manifest["selected_counts"],
        "prompt_source": str(PROMPT_JSONL) if PROMPT_JSONL.is_file() else "default_inline",
        "models": {},
    }

    peft_model = None
    for spec in args.adapters:
        name, path_str = spec.split("=", 1)
        is_base = path_str.upper() in ("BASE", "NONE", "ZERO_SHOT")
        print(f"\n=== RESCUENET EVAL MODEL: {name} ({path_str}) ===", flush=True)
        if is_base:
            if peft_model is not None:
                peft_model.disable_adapter_layers()
                active_model = peft_model.eval()
            else:
                active_model = base.eval()
        else:
            if peft_model is None:
                peft_model = PeftModel.from_pretrained(base, Path(path_str), adapter_name=name).eval()
            else:
                peft_model.enable_adapter_layers()
                peft_model.load_adapter(Path(path_str), adapter_name=name)
                peft_model.set_adapter(name)
                peft_model.eval()
            active_model = peft_model

        t0 = time.time()
        records: list[dict[str, Any]] = []
        agree = 0
        jsonl_p = args.out_dir / f"{name}_rescuenet.jsonl"
        with jsonl_p.open("w", encoding="utf-8") as fout:
            for idx, inst in enumerate(instances, 1):
                im = Image.open(args.data_dir / inst["crop_rel_path"]).convert("RGB")
                res = infer_one(active_model, im)
                rec = {
                    "instance_id": inst["instance_id"],
                    "image_id": inst["image_id"],
                    "severity": inst["severity"],
                    "d2_subtype": inst.get("d2_subtype"),
                    **res,
                }
                if rec["prob_pred"] == rec["level"]:
                    agree += 1
                records.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                if idx % 20 == 0 or idx == len(instances):
                    ok = sum(1 for r in records if r["level"] == r["severity"])
                    print(
                        f"  [{name}] {idx:3d}/{len(instances)} acc={ok}/{idx} ({ok/idx*100:.1f}%) "
                        f"agree={agree}/{idx} elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )

        m_gen = summarize_3class(records, "level")
        m_prob = summarize_3class(records, "prob_pred")
        summary["models"][name] = {
            "adapter_path": path_str,
            "elapsed_s": round(time.time() - t0, 1),
            "prob_level_agreement": f"{agree}/{len(records)} ({agree / max(len(records), 1) * 100:.1f}%)",
            "mean_entropy": round(sum(r["entropy"] for r in records) / max(len(records), 1), 4),
            "metrics_generated": m_gen,
            "metrics_prob_argmax": m_prob,
        }
        (args.out_dir / "summary_rescuenet.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"RESCUENET_DONE {name}: {m_gen['label']} | mean_entropy={summary['models'][name]['mean_entropy']}", flush=True)

    print("RESCUENET_ALL_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
