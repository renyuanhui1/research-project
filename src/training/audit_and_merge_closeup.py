#!/usr/bin/env python3
"""Blind-audit pure-external close-up boundary images with native PyTorch 27B VLM and merge into vFinal-1050.

Zero Ollama, zero UE leakage:
  - Uses local HF Qwen3.8-27B-AWQ-INT4 (Qwen3_5ForConditionalGeneration) with exact Chinese basis prompt.
  - Keeps only images where 27B blind grade matches intended grade and basis text is jargon-free.
  - Merges clean close-up samples into vFinal-1050 training split with exact 1:1:1 class balancing,
    preserving vFinal-1050's validation split (90 rows) completely untouched.
"""

from __future__ import annotations

import argparse
from collections import Counter
import datetime
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL_DIR = SCRIPT_DIR.parent / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from eval_latent_sliding_window import (  # noqa: E402
    PROMPT_JSONL,
    fallback_level,
    normalize_level,
    parse_json_loose,
)

DEFAULT_AUDIT_MODEL = Path("/data/ryh2025/local/models/Qwen3.8-27B-AWQ-INT4")
DEFAULT_BASE_VLM_DIR = Path(
    "/data/ryh2025/research-project/datasets/20261216_qwen_img21_vfinal/audit_1050_divbg/vlm_clean_bal"
)
LEVEL_TO_ZH = {"D0": "无毁伤", "D1": "轻度毁伤", "D2": "重度毁伤"}
JARGON_RE = re.compile(r"(?<![A-Za-z0-9])D[0-2](?![A-Za-z0-9])|刻度|参考图|合成图|样本")


def clean_basis_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    cleaned = JARGON_RE.sub("", cleaned).strip(" ，。;；:")
    return cleaned


def build_basis_record(
    rec: dict[str, Any],
    img_abs_path: Path,
    basis_prompt: str,
    basis_text: str,
) -> dict[str, Any]:
    grade = str(rec["grade"])
    grade_zh = LEVEL_TO_ZH[grade]
    ans = json.dumps({"判断依据": basis_text, "damage_level": grade_zh}, ensure_ascii=False)
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(img_abs_path)},
                    {"type": "text", "text": basis_prompt},
                ],
            },
            {"role": "assistant", "content": ans},
        ],
        "meta": {
            "sample_id": f"20261218_closeup/{rec['id']}",
            "group_id": rec["group_id"],
            "split": "train",
            "category": rec["category"],
            "pitch": rec["pitch"],
            "scale": rec["scale"],
            "ground_truth_v2": grade,
            "damage_level": grade_zh,
            "image_path": str(img_abs_path),
            "source_ue_images": False,
        },
    }


def merge_and_balance_train(
    base_train_rows: list[dict[str, Any]],
    new_closeup_rows: list[dict[str, Any]],
    seed: int = 202612189,
    closeup_repeat: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge unique base rows + new close-up rows, then 1:1:1 balance across D0/D1/D2."""
    # Deduplicate base rows by image_path first so upsampling is applied cleanly once
    unique_base: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for row in base_train_rows:
        p = str((row.get("meta") or {}).get("image_path") or row["messages"][0]["content"][0]["image"])
        if p in seen_paths:
            continue
        seen_paths.add(p)
        unique_base.append(row)

    merged = list(unique_base)
    added_new = 0
    for row in new_closeup_rows:
        p = str(row["meta"]["image_path"])
        if p in seen_paths:
            continue
        seen_paths.add(p)
        for _ in range(max(1, closeup_repeat)):
            merged.append(row)
        added_new += 1

    by_grade: dict[str, list[dict[str, Any]]] = {"D0": [], "D1": [], "D2": []}
    for row in merged:
        g = str(row["meta"]["ground_truth_v2"])
        by_grade[g].append(row)

    rng = random.Random(seed)
    target_n = max(len(v) for v in by_grade.values())
    balanced: list[dict[str, Any]] = []
    for g in ("D0", "D1", "D2"):
        bucket = list(by_grade[g])
        if not bucket:
            raise ValueError(f"Empty grade bucket: {g}")
        extra = target_n - len(bucket)
        if extra > 0:
            bucket.extend(rng.choices(bucket, k=extra))
        balanced.extend(bucket)
    rng.shuffle(balanced)

    stats = {
        "base_unique": len(unique_base),
        "closeup_unique_added": added_new,
        "closeup_repeat": closeup_repeat,
        "pre_balance_counts": {g: len(by_grade[g]) for g in ("D0", "D1", "D2")},
        "post_balance_total": len(balanced),
        "post_balance_counts": dict(Counter(r["meta"]["ground_truth_v2"] for r in balanced)),
    }
    return balanced, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--base-vlm-dir", type=Path, default=DEFAULT_BASE_VLM_DIR)
    ap.add_argument("--out-vlm-dir", type=Path, required=True)
    ap.add_argument("--audit-model", type=Path, default=DEFAULT_AUDIT_MODEL)
    ap.add_argument("--closeup-repeat", type=int, default=1)
    ap.add_argument("--seed", type=int, default=202612189)
    args = ap.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    args.out_vlm_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.raw_dir / "manifest.json").read_text(encoding="utf-8"))
    records = [r for r in manifest["records"] if r.get("status") == "complete"]
    with PROMPT_JSONL.open(encoding="utf-8") as fh:
        basis_prompt = json.loads(fh.readline())["messages"][0]["content"][1]["text"]

    audit_jsonl = args.out_vlm_dir / "closeup_audit_27b.jsonl"
    done_map: dict[str, dict[str, Any]] = {}
    if audit_jsonl.exists():
        for line in audit_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_map[obj["id"]] = obj

    todo = [r for r in records if r["id"] not in done_map]
    print(f"AUDIT_27B_INIT total={len(records)} cached={len(done_map)} todo={len(todo)}", flush=True)

    if todo:
        t0 = time.time()
        processor = AutoProcessor.from_pretrained(args.audit_model, local_files_only=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.audit_model, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
        ).eval()
        print(
            f"AUDIT_27B_LOADED load_s={time.time() - t0:.1f} mem_gb={torch.cuda.memory_allocated() / 1e9:.2f}",
            flush=True,
        )
        t_run = time.time()
        with audit_jsonl.open("a", encoding="utf-8") as fout:
            for idx, rec in enumerate(todo, 1):
                img_p = (args.raw_dir / rec["file"]).resolve()
                im = Image.open(img_p).convert("RGB")
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": im},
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
                with torch.inference_mode():
                    gen = model.generate(**inputs, do_sample=False, max_new_tokens=256, repetition_penalty=1.05)
                raw = processor.tokenizer.decode(gen[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
                parsed = parse_json_loose(raw) or {}
                pred = normalize_level(parsed.get("damage_level")) or fallback_level(raw)
                basis = clean_basis_text(str(parsed.get("判断依据") or raw))
                agree = (pred == rec["grade"]) and len(basis) >= 12
                row = {
                    "id": rec["id"],
                    "category": rec["category"],
                    "scale": rec["scale"],
                    "intended": rec["grade"],
                    "pred_27b": pred,
                    "agree": agree,
                    "basis": basis,
                    "image_path": str(img_p),
                }
                done_map[rec["id"]] = row
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                if idx % 20 == 0 or idx == len(todo):
                    ok_cnt = sum(1 for v in done_map.values() if v["agree"])
                    print(
                        f"  [audit_27b] {len(done_map)}/{len(records)} agree={ok_cnt}/{len(done_map)} elapsed={time.time() - t_run:.1f}s",
                        flush=True,
                    )

    # Build clean close-up basis records
    new_rows: list[dict[str, Any]] = []
    pass_by_grade: Counter[str] = Counter()
    pass_by_scale: Counter[str] = Counter()
    for rec in records:
        aud = done_map.get(rec["id"])
        if not aud or not aud["agree"]:
            continue
        img_p = (args.raw_dir / rec["file"]).resolve()
        new_rows.append(build_basis_record(rec, img_p, basis_prompt, aud["basis"]))
        pass_by_grade[rec["grade"]] += 1
        pass_by_scale[rec["scale"]] += 1

    base_train = [
        json.loads(l)
        for l in (args.base_vlm_dir / "lora_train_basis.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    base_val_text = (args.base_vlm_dir / "lora_val_a_basis.jsonl").read_text(encoding="utf-8")

    merged_train, merge_stats = merge_and_balance_train(
        base_train, new_rows, seed=args.seed, closeup_repeat=args.closeup_repeat
    )
    with (args.out_vlm_dir / "lora_train_basis.jsonl").open("w", encoding="utf-8") as fout:
        for row in merged_train:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out_vlm_dir / "lora_val_a_basis.jsonl").write_text(base_val_text, encoding="utf-8")

    summary = {
        "audited_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "raw_total": len(records),
        "audit_passed": len(new_rows),
        "audit_pass_rate_pct": round(len(new_rows) / max(len(records), 1) * 100.0, 1),
        "pass_by_grade": dict(pass_by_grade),
        "pass_by_scale": dict(pass_by_scale),
        "merge": merge_stats,
    }
    (args.out_vlm_dir / "closeup_merge_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("AUDIT_MERGE_DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
