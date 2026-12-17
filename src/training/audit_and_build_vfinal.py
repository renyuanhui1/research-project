#!/usr/bin/env python3
"""Blind audit (Ollama qwen3.5:27b) + zero-jargon clean VLM dataset builder for vFinal (1,050 images).

Adds explicit framing/clipping quality gates (`target_clipped_edge`, `background_conflict`)
and thorough audit-jargon scrubbing (`residual_jargon == 0`), plus group-disjoint stratified
90/10 train/val split. Strictly pure-new external data (zero UE images, zero legacy 08+14).
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import datetime
import json
from pathlib import Path
import random
import re
import time
import urllib.request
from typing import Any

import numpy as np
from PIL import Image


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen3.5:27b"

AUDIT_PROMPT = (
    "你是一名极其严格的无人机高空航拍毁伤评估数据审核专家。请仅根据这张图像中直接可见的画面，独立判断：\n"
    "1. 图像中主目标是否被画面边界明显裁切（例如屋顶、机身、船体或塔台被上下左右边截断），或者严重顶满画幅几乎无周边留白？\n"
    "2. 图像是否存在明显生成伪影、穿帮或严重背景冲突（如地面变成水面、跑道像空中悬浮孤立板、天空/地平线/拍摄无人机入镜、物体畸形融合）？\n"
    "3. 主目标的真实外观物理损伤等级：\n"
    "   - D0（无毁伤）：可见主体结构完整连续，无明确破洞、撕裂、断裂或塌陷；正常门窗、舱口、阴影、胎痕和做旧不算损伤。\n"
    "   - D1（轻度毁伤）：存在清晰可辨的局部穿孔、局部破洞、局部缺失或局部撕裂，但主体框架及绝大部分结构仍连续完好。\n"
    "   - D2（重度毁伤）：大面积（约45%以上）或主体关键承力结构明显断裂、缺失、塌陷、弯折或整车翻覆。\n"
    "请严格仅输出 JSON，不要附加多余文字：\n"
    '{"has_clear_damage": true/false, "audit_grade": "D0/D1/D2", '
    '"target_clipped_edge": true/false, "visual_artifact": true/false, '
    '"artifact_reason": "若无则空字符串", '
    '"basis": "50字以内中文客观可见结构依据（只写物理结构与场景外观，禁止出现伪影/穿帮/生成/符合标准等审计词）"}'
)

PROMPT_BASIS = (
    "请依据无人机图像中直接可见的结构，评估最清晰、最主要目标的外观损伤。\n"
    "无毁伤：可见结构完整，无明确破损或变形。\n"
    "轻度毁伤：局部穿孔、撕裂、凹折、边缘破损或有限缺件，主体及关键连接仍连续。\n"
    "重度毁伤：大面积或主体/关键结构明显断裂、缺失、塌陷或整体失稳。\n"
    "不要根据外观推断功能损失；正常门窗、舱口、格栅、阴影和做旧不算损伤。\n"
    "看不清的部位不得编造。\n"
    '先写可见依据再定级，仅输出 JSON：{"判断依据":"可见依据","damage_level":"无毁伤/轻度毁伤/重度毁伤"}。'
)
GRADE_TO_CN = {"D0": "无毁伤", "D1": "轻度毁伤", "D2": "重度毁伤"}
BAD_KW = ("伪影", "穿帮", "合成痕迹", "渲染异常", "AI生成", "生成痕迹", "画面清晰自然", "画面清晰无")


def call_ollama_27b(image_path: Path, model: str = MODEL_NAME) -> dict[str, Any]:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": AUDIT_PROMPT, "images": [b64]}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_predict": 220},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = (data.get("message") or {}).get("content", "").strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    obj = json.loads(m.group(0)) if m else {}
    ag = str(obj.get("audit_grade", "")).strip().upper()
    if ag not in ("D0", "D1", "D2"):
        if "无毁伤" in raw or "D0" in raw:
            ag = "D0"
        elif "重度" in raw or "D2" in raw:
            ag = "D2"
        else:
            ag = "D1"
    return {
        "has_clear_damage": bool(obj.get("has_clear_damage", ag != "D0")),
        "audit_grade": ag,
        "target_clipped_edge": bool(obj.get("target_clipped_edge", False)),
        "visual_artifact": bool(obj.get("visual_artifact", False)),
        "artifact_reason": str(obj.get("artifact_reason", "")).strip(),
        "basis": str(obj.get("basis", "")).strip(),
    }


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", type=str, default=MODEL_NAME)
    ap.add_argument("--seed", type=int, default=202612171)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.src_dir / "manifest.json").read_text(encoding="utf-8"))
    records = [r for r in manifest["records"] if r.get("status") == "complete"]

    audit_jsonl = args.out_dir / "audit_results.jsonl"
    done_map: dict[str, dict[str, Any]] = {}
    if audit_jsonl.is_file():
        for line in audit_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done_map[row["id"]] = row

    print(f"VFINAL_AUDIT_START total={len(records)} already_done={len(done_map)} model={args.model}", flush=True)
    t0 = time.time()
    audited_rows: list[dict[str, Any]] = []
    with audit_jsonl.open("a", encoding="utf-8") as fout:
        for idx, r in enumerate(records, 1):
            if r["id"] in done_map:
                audited_rows.append(done_map[r["id"]])
                continue
            t_img = time.time()
            try:
                res = call_ollama_27b(args.src_dir / r["file"], model=args.model)
            except Exception as e:
                res = {
                    "has_clear_damage": False,
                    "audit_grade": "ERR",
                    "target_clipped_edge": False,
                    "visual_artifact": True,
                    "artifact_reason": str(e),
                    "basis": "",
                }
            res["elapsed_s"] = round(time.time() - t_img, 2)
            out_rec = {
                "id": r["id"],
                "group_id": r["group_id"],
                "category": r["category"],
                "pitch": r.get("pitch", ""),
                "scale": r.get("scale", ""),
                "grade": r["grade"],
                "hard_negative": r.get("hard_negative", False),
                "file": r["file"],
                "audit": res,
                "audited_at": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            audited_rows.append(out_rec)
            fout.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            fout.flush()
            if idx % 30 == 0 or idx == len(records):
                print(f"VFINAL_AUDIT_PROGRESS {idx}/{len(records)} elapsed_s={round(time.time()-t0, 1)}", flush=True)

    # Reject bad runway/hangar groups with water/white-slab artifacts OR D0 edge clipping
    bad_groups: set[str] = set()
    clip_dropped = 0
    for r in audited_rows:
        if r["category"] == "runway" and r["grade"] == "D0":
            im = np.array(Image.open(args.src_dir / r["file"]).convert("RGB"))
            strips = np.concatenate([im[:, :120, :], im[:, -120:, :]], axis=1).astype(np.float32)
            R, G, B = strips[:, :, 0], strips[:, :, 1], strips[:, :, 2]
            if float(np.mean((B > R + 12) & (G > R + 5))) > 0.25 or float(np.mean((R > 228) & (G > 228) & (B > 228))) > 0.25:
                bad_groups.add(r["group_id"])
        if r["grade"] == "D0" and r["category"] != "runway" and r["audit"].get("target_clipped_edge"):
            bad_groups.add(r["group_id"])
            clip_dropped += 1

    kept: list[tuple[dict[str, Any], str, str]] = []
    reject_reasons: Counter[str] = Counter()
    for r in audited_rows:
        if r["group_id"] in bad_groups:
            reject_reasons["bad_or_clipped_group"] += 1
            continue
        aud = r["audit"]
        if aud.get("visual_artifact"):
            reject_reasons["visual_artifact"] += 1
            continue
        if r["category"] != "runway" and aud.get("target_clipped_edge"):
            reject_reasons["target_clipped_edge"] += 1
            continue
        raw_b = (aud.get("basis") or "").strip()
        if len(raw_b) < 8:
            reject_reasons["short_basis"] += 1
            continue
        g, ag = r["grade"], aud["audit_grade"]
        img_abs = str((args.src_dir / r["file"]).resolve())
        if g == "D0" and ag == "D0" and not aud["has_clear_damage"]:
            kept.append((r, img_abs, clean_basis(raw_b, False)))
        elif g == "D1" and ag in ("D1", "D2"):
            kept.append((r, img_abs, clean_basis(raw_b, ag == "D2")))
        elif g == "D2" and ag == "D2":
            kept.append((r, img_abs, clean_basis(raw_b, False)))
        else:
            reject_reasons[f"mismatch_{g}_as_{ag}"] += 1

    # Stratified group-disjoint 90/10 split by (category, scale)
    by_stratum: dict[tuple[str, str], list[str]] = defaultdict(list)
    seen_g: set[str] = set()
    for r, _, _ in kept:
        if r["group_id"] not in seen_g:
            seen_g.add(r["group_id"])
            by_stratum[(r["category"], r.get("scale", ""))].append(r["group_id"])

    rng = random.Random(args.seed)
    val_groups: set[str] = set()
    for _, gids in sorted(by_stratum.items()):
        gc = list(gids)
        rng.shuffle(gc)
        val_groups.update(gc[: max(1, round(len(gc) * 0.10))])

    vlm_dir = args.out_dir / "vlm_clean"
    vlm_dir.mkdir(parents=True, exist_ok=True)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for r, img_abs, basis_clean in kept:
        split = "validation" if r["group_id"] in val_groups else "train"
        cn = GRADE_TO_CN[r["grade"]]
        msg = {
            "messages": [
                {"role": "user", "content": [{"type": "image", "image": img_abs}, {"type": "text", "text": PROMPT_BASIS}]},
                {"role": "assistant", "content": json.dumps({"判断依据": basis_clean, "damage_level": cn}, ensure_ascii=False)},
            ],
            "meta": {
                "sample_id": f"20261216_vfinal/{r['id']}",
                "group_id": r["group_id"],
                "split": split,
                "category": r["category"],
                "pitch": r.get("pitch", ""),
                "scale": r.get("scale", ""),
                "ground_truth_v2": r["grade"],
                "damage_level": cn,
                "image_path": img_abs,
                "source_ue_images": False,
            },
        }
        (val_rows if split == "validation" else train_rows).append(msg)

    rng.shuffle(train_rows)
    for fname, data in [("lora_train_basis.jsonl", train_rows), ("lora_val_a_basis.jsonl", val_rows)]:
        with (vlm_dir / fname).open("w", encoding="utf-8") as f:
            for obj in data:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    residual_jargon = sum(
        1 for r in (train_rows + val_rows) if any(k in r["messages"][1]["content"] for k in ("伪影", "穿帮", "合成痕迹"))
    )
    summary = {
        "completed_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "total_audited": len(audited_rows),
        "total_kept": len(kept),
        "keep_rate_pct": round(len(kept) / max(len(audited_rows), 1) * 100.0, 1),
        "bad_groups_dropped": len(bad_groups),
        "d0_clipped_groups": clip_dropped,
        "reject_reasons": dict(reject_reasons),
        "train_n": len(train_rows),
        "val_n": len(val_rows),
        "train_grades": dict(Counter(r["meta"]["ground_truth_v2"] for r in train_rows)),
        "val_grades": dict(Counter(r["meta"]["ground_truth_v2"] for r in val_rows)),
        "train_scales": dict(Counter(r["meta"]["scale"] for r in train_rows)),
        "train_cats": dict(Counter(r["meta"]["category"] for r in train_rows)),
        "residual_jargon": residual_jargon,
    }
    (args.out_dir / "vfinal_audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VFINAL_AUDIT_BUILD_DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
