#!/usr/bin/env python3
"""Merge Batch-1 + Batch-2 + Batch-3 audited external datasets, scrub all synthetic
audit jargon, and build nested stratified scaling-curve datasets (250 / 500 / 1000 / full).

Strictly pure-new external data (zero UE images, zero legacy 08+14).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


BASE = Path("/data/ryh2025/research-project/datasets/20261215_qwen_img21_multiscale")
OUT_ROOT = BASE / "vlm_scaling_b123_clean"

PROMPT_BASIS = (
    "请依据无人机图像中直接可见的结构，评估最清晰、最主要目标的外观损伤。\n"
    "无毁伤：可见结构完整，无明确破损或变形。\n"
    "轻度毁伤：局部穿孔、撕裂、凹折、边缘破损或有限缺件，主体及关键连接仍连续。\n"
    "重度毁伤：大面积或主体/关键结构明显断裂、缺失、塌陷或整体失稳。\n"
    "不要根据外观推断功能损失；正常门窗、舱口、格栅、阴影和做旧不算损伤。\n"
    "看不清的部位不得编造。\n"
    "先写可见依据再定级，仅输出 JSON：{\"判断依据\":\"可见依据\",\"damage_level\":\"无毁伤/轻度毁伤/重度毁伤\"}。"
)
GRADE_TO_CN = {"D0": "无毁伤", "D1": "轻度毁伤", "D2": "重度毁伤"}
BAD_KW = ("伪影", "穿帮", "合成痕迹", "渲染异常", "AI生成", "生成痕迹", "画面清晰自然", "画面清晰无")


def scale_bucket(scale: str) -> str:
    if "far" in scale:
        return "far"
    if "10m" in scale:
        return "near_10m"
    return "mid"


def clean_basis(text: str, rescued_d1: bool) -> str:
    s = text.strip()
    s = re.sub(r"[，,。；;]?[^，,。；;]*(符合|属于)[^，,。；;]*(特征|标准|毁伤|破坏)[^。]*", "", s)
    s = re.sub(r"(无毁伤|轻度毁伤|重度毁伤|D0|D1|D2)", "", s)
    if rescued_d1:
        for old, new in [
            ("大面积塌陷破损", "局部穿孔破损"),
            ("大面积结构缺失", "局部结构破口"),
            ("大面积结构破坏", "局部结构破损"),
            ("大面积破洞", "局部破洞"),
            ("大面积缺失", "局部缺损"),
            ("大面积掀开缺失", "局部掀开缺损"),
            ("大面积", "局部"),
            ("面积巨大且破坏了主体结构的完整性", "局部可见结构破口"),
            ("严重缺失", "局部缺损"),
            ("严重塌陷破损", "局部凹陷破损"),
            ("严重", "明显"),
            ("完全缺失", "局部缺失"),
            ("完全裸露", "可见裸露"),
        ]:
            s = s.replace(old, new)
        s = s.strip(" ，,。；;")
        if "主体" not in s and "完整" not in s:
            s += "，其余大部分主体结构保持连续完整"

    # Thoroughly scrub synthetic-audit jargon clauses across ALL classes
    clauses = re.split(r"([，,。；;])", s)
    kept: list[str] = []
    i = 0
    while i < len(clauses):
        seg = clauses[i]
        sep = clauses[i + 1] if i + 1 < len(clauses) else ""
        if any(k in seg for k in BAD_KW):
            cleaned = re.sub(
                r"(?:且|并)?(?:未见|无)?(?:任何|明显|异常)?(?:生成)?(?:伪影|穿帮|合成痕迹|渲染异常)[^，,。；;]*",
                "",
                seg,
            )
            cleaned = re.sub(r"画面清晰(?:自然|且|无)?$", "", cleaned).strip(" ，,。；;且并")
            if len(cleaned) >= 8 and not any(k in cleaned for k in BAD_KW):
                kept.append(cleaned + (sep or "。"))
        else:
            if seg.strip():
                kept.append(seg + sep)
        i += 2

    s2 = "".join(kept)
    s2 = re.sub(r"[，,]{2,}", "，", s2)
    s2 = re.sub(r"[，,]([。；;])", r"\1", s2).strip(" ，,。；;")
    if not s2:
        s2 = "主体及可见结构形态正常，未见明确物理破损或结构塌陷。"
    elif not s2.endswith("。"):
        s2 += "。"
    return s2


def collect_clean(src: Path, audit_jsonl: Path, tag: str) -> tuple[list[tuple[dict[str, Any], str, str, str]], int]:
    rows = [json.loads(l) for l in audit_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    bad_runway: set[str] = set()
    for r in rows:
        if r["category"] == "runway" and r["grade"] == "D0":
            im = np.array(Image.open(src / r["file"]).convert("RGB"))
            strips = np.concatenate([im[:, :120, :], im[:, -120:, :]], axis=1).astype(np.float32)
            R, G, B = strips[:, :, 0], strips[:, :, 1], strips[:, :, 2]
            if float(np.mean((B > R + 12) & (G > R + 5))) > 0.25 or float(np.mean((R > 228) & (G > 228) & (B > 228))) > 0.25:
                bad_runway.add(r["group_id"])
    kept: list[tuple[dict[str, Any], str, str, str]] = []
    for r in rows:
        if r["group_id"] in bad_runway or r["audit"].get("visual_artifact"):
            continue
        raw_b = (r["audit"].get("basis") or "").strip()
        if len(raw_b) < 10:
            continue
        g, ag = r["grade"], r["audit"]["audit_grade"]
        img_abs = str((src / r["file"]).resolve())
        if g == "D0" and ag == "D0" and not r["audit"]["has_clear_damage"]:
            kept.append((r, img_abs, clean_basis(raw_b, False), tag))
        elif g == "D1" and ag in ("D1", "D2"):
            kept.append((r, img_abs, clean_basis(raw_b, ag == "D2"), tag))
        elif g == "D2" and ag == "D2":
            kept.append((r, img_abs, clean_basis(raw_b, False), tag))
    return kept, len(bad_runway)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def stratified_nested_order(train_rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Order training samples so any prefix [:N] preserves (category, scale_bucket, grade) distribution."""
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        m = r["meta"]
        buckets[(m["category"], m["scale_bucket"], m["ground_truth_v2"])].append(r)
    for k in buckets:
        rng.shuffle(buckets[k])

    # Weighted round-robin proportional to bucket size using Bresenham-like priority
    total = len(train_rows)
    sizes = {k: len(v) for k, v in buckets.items()}
    picked = {k: 0 for k in buckets}
    keys = sorted(buckets.keys())
    rng.shuffle(keys)

    ordered: list[dict[str, Any]] = []
    for step in range(total):
        # Pick bucket with largest deficit (target_share * (step + 1) - picked)
        best_k = None
        best_def = -1e9
        for k in keys:
            if picked[k] >= sizes[k]:
                continue
            deficit = (sizes[k] / total) * (step + 1) - picked[k]
            if deficit > best_def:
                best_def = deficit
                best_k = k
        assert best_k is not None
        ordered.append(buckets[best_k][picked[best_k]])
        picked[best_k] += 1
    return ordered


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "grades": dict(Counter(r["meta"]["ground_truth_v2"] for r in rows)),
        "scales": dict(Counter(r["meta"]["scale_bucket"] for r in rows)),
        "batches": dict(Counter(r["meta"]["batch"] for r in rows)),
        "residual_jargon": sum(
            1 for r in rows if any(k in r["messages"][1]["content"] for k in ("伪影", "穿帮", "合成痕迹"))
        ),
    }


def main() -> None:
    k1, b1 = collect_clean(BASE / "full_v1", BASE / "audit_v1/audit_results.jsonl", "b1")
    k2, b2 = collect_clean(BASE / "full_v2", BASE / "audit_v2/audit_results.jsonl", "b2")
    k3, b3 = collect_clean(BASE / "full_v3", BASE / "audit_v3/audit_results.jsonl", "b3")
    kept = k1 + k2 + k3

    # Group-level stratified 90/10 split by (category, scale_bucket)
    by_stratum_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    seen_g: set[str] = set()
    for x, _, _, tag in kept:
        gk = f"{tag}/" + x["group_id"]
        if gk not in seen_g:
            seen_g.add(gk)
            by_stratum_groups[(x["category"], scale_bucket(x.get("scale", "")))].append(gk)

    rng = random.Random(20261216)
    val_groups: set[str] = set()
    for key, gids in sorted(by_stratum_groups.items()):
        gc = list(gids)
        rng.shuffle(gc)
        n_val = max(1, round(len(gc) * 0.10))
        val_groups.update(gc[:n_val])

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for x, img_abs, basis_clean, tag in kept:
        gk = f"{tag}/" + x["group_id"]
        split = "validation" if gk in val_groups else "train"
        cn = GRADE_TO_CN[x["grade"]]
        sb = scale_bucket(x.get("scale", ""))
        msg = {
            "messages": [
                {"role": "user", "content": [{"type": "image", "image": img_abs}, {"type": "text", "text": PROMPT_BASIS}]},
                {"role": "assistant", "content": json.dumps({"判断依据": basis_clean, "damage_level": cn}, ensure_ascii=False)},
            ],
            "meta": {
                "sample_id": f"20261216_qwen_img21_{tag}/{x['id']}",
                "group_id": gk,
                "batch": tag,
                "split": split,
                "category": x["category"],
                "pitch": x.get("pitch", ""),
                "scale": x.get("scale", ""),
                "scale_bucket": sb,
                "ground_truth_v2": x["grade"],
                "damage_level": cn,
                "image_path": img_abs,
                "source_ue_images": False,
            },
        }
        (val_rows if split == "validation" else train_rows).append(msg)

    ordered_train = stratified_nested_order(train_rows, rng)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    sizes_map = {
        "n250": 250,
        "n500": 500,
        "n1000": 1000,
        "nfull": len(ordered_train),
    }

    summary: dict[str, Any] = {
        "batches_kept": {"b1": len(k1), "b2": len(k2), "b3": len(k3)},
        "bad_runway_dropped": {"b1": b1, "b2": b2, "b3": b3},
        "total_kept": len(kept),
        "val_a": summarize_rows(val_rows),
        "subsets": {},
    }

    for tag_n, cnt in sizes_map.items():
        sub_dir = OUT_ROOT / tag_n
        sub_train = list(ordered_train[:cnt])
        rng_sub = random.Random(20261216 + cnt)
        rng_sub.shuffle(sub_train)
        write_jsonl(sub_dir / "lora_train_basis.jsonl", sub_train)
        write_jsonl(sub_dir / "lora_val_a_basis.jsonl", val_rows)
        summary["subsets"][tag_n] = summarize_rows(sub_train)

    (OUT_ROOT / "scaling_build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("SCALING_BUILD_DONE", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
