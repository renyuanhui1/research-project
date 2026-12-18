#!/usr/bin/env python3
"""Convert basis-format damage JSONL splits into direct-level JSONL splits.

Keeps identical images, splits, labels, and damage rubric definitions, removing the
free-text basis so 100% of LoRA gradient focuses on the 3-class damage decision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

LEVEL_TO_ZH: dict[str, str] = {
    "D0": "无毁伤",
    "D1": "轻度毁伤",
    "D2": "重度毁伤",
}

PROMPT_LEVEL_ZH = (
    "请依据无人机图像中直接可见的结构，评估最清晰、最主要目标的外观损伤。\n"
    "无毁伤：可见结构完整，无明确破损或变形。\n"
    "轻度毁伤：局部穿孔、撕裂、凹折、边缘破损或有限缺件，主体及关键连接仍连续。\n"
    "重度毁伤：大面积或主体/关键结构明显断裂、缺失、塌陷或整体失稳。\n"
    "不要根据外观推断功能损失；正常门窗、舱口、格栅、阴影和做旧不算损伤。\n"
    "看不清的部位不得编造。\n"
    '仅输出 JSON：{"damage_level":"无毁伤/轻度毁伤/重度毁伤"}。'
)

LEVEL_ANSWER_PREFIX = '{"damage_level":"'


def _extract_grade_code(meta: dict[str, Any], assistant_text: str) -> str:
    raw = str(meta.get("ground_truth_v2") or meta.get("damage_level") or assistant_text).strip()
    if raw in LEVEL_TO_ZH:
        return raw
    for code, zh in LEVEL_TO_ZH.items():
        if zh in raw:
            return code
    raise ValueError(f"Cannot resolve grade from meta={meta}")


def convert_record_to_level(record: dict[str, Any]) -> dict[str, Any]:
    meta = dict(record.get("meta") or {})
    if meta.get("source_ue_images") is True:
        raise ValueError(f"Forbidden UE image in training split: {meta}")
    user_content = record["messages"][0]["content"]
    img_path = str(meta.get("image_path") or user_content[0]["image"])
    grade_code = _extract_grade_code(meta, str(record["messages"][1]["content"]))
    grade_zh = LEVEL_TO_ZH[grade_code]
    meta["ground_truth_v2"] = grade_code
    meta["damage_level"] = grade_zh
    meta["answer_format"] = "level"
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img_path},
                    {"type": "text", "text": PROMPT_LEVEL_ZH},
                ],
            },
            {
                "role": "assistant",
                "content": f'{{"damage_level":"{grade_zh}"}}',
            },
        ],
        "meta": meta,
    }


def convert_jsonl(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = convert_record_to_level(json.loads(line))
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", type=Path, required=True)
    ap.add_argument("--dst-dir", type=Path, required=True)
    ap.add_argument("--train-src", default="lora_train_basis.jsonl")
    ap.add_argument("--val-src", default="lora_val_a_basis.jsonl")
    ap.add_argument("--train-dst", default="lora_train_level.jsonl")
    ap.add_argument("--val-dst", default="lora_val_a_level.jsonl")
    args = ap.parse_args()

    n_tr = convert_jsonl(args.src_dir / args.train_src, args.dst_dir / args.train_dst)
    n_va = convert_jsonl(args.src_dir / args.val_src, args.dst_dir / args.val_dst)
    print(f"CONVERTED train={n_tr} val={n_va} -> {args.dst_dir}", flush=True)


if __name__ == "__main__":
    main()
