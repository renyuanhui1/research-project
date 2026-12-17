#!/usr/bin/env python3
"""Blind visual quality audit + objective basis generation + LoRA JSONL builder.

Runs strictly blind (never reveals requested D0/D1/D2 labels to the auditor VLM)
using local Ollama `qwen3.5:27b` on the generated Qwen-Image-2.1 dataset, filters
out malformed/drifted generations, builds visual audit contact sheets (rejected &
accepted), and exports train_lora.py-compatible JSONL datasets (new-only and
merged with existing 08+14 external dataset).
"""

from __future__ import annotations

import argparse
import base64
import datetime
import io
import json
import random
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any


OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "qwen3.5:27b"

# Exact training prompt used by 20261201_scene_subset/vlm/lora_train_basis.jsonl
TRAIN_PROMPT_BASIS = (
    "请依据无人机图像中直接可见的结构，评估最清晰、最主要目标的外观损伤。\n"
    "无毁伤：可见结构完整，无明确破损或变形。\n"
    "轻度毁伤：局部穿孔、撕裂、凹折、边缘破损或有限缺件，主体及关键连接仍连续。\n"
    "重度毁伤：大面积或主体/关键结构明显断裂、缺失、塌陷或整体失稳。\n"
    "不要根据外观推断功能损失；正常门窗、舱口、格栅、阴影和做旧不算损伤。\n"
    "看不清的部位不得编造。\n"
    "先写可见依据再定级，仅输出 JSON：{\"判断依据\":\"可见依据\",\"damage_level\":\"无毁伤/轻度毁伤/重度毁伤\"}。"
)

TRAIN_PROMPT_LEVEL = (
    "请依据无人机图像中直接可见的结构，评估最清晰、最主要目标的外观损伤。\n"
    "无毁伤：可见结构完整，无明确破损或变形。\n"
    "轻度毁伤：局部穿孔、撕裂、凹折、边缘破损或有限缺件，主体及关键连接仍连续。\n"
    "重度毁伤：大面积或主体/关键结构明显断裂、缺失、塌陷或整体失稳。\n"
    "不要根据外观推断功能损失；正常门窗、舱口、格栅、阴影和做旧不算损伤。\n"
    "看不清的部位不得编造。\n"
    "仅输出 JSON：{\"damage_level\":\"无毁伤/轻度毁伤/重度毁伤\"}。"
)

BLIND_AUDIT_PROMPT = """你是一名严格的航拍目标外观损伤盲审质检员。你不知道这张图原本想生成什么等级，请仅凭图像中直接可见的物理结构做出客观判断。

【外观结构损伤分级标准】
- none（无毁伤）：目标主体及外表面完整连续，无明确破洞、撕裂、断裂、塌陷、弹坑或翻覆。注意：正常门窗、舱口盖、甲板绳索吊臂、屋顶采光带/通风口、表面阴影、胎痕和轻微做旧均不算损伤。
- localized（轻度局部毁伤）：存在肉眼清晰可见但局限于局部的物理破损（如屋顶/机库/甲板/车顶/机翼单处破洞、一角缺损、局部机头或尾翼破损、跑道中小型局部浅坑），但目标绝大部分（约70%以上）主体框架与轮廓依然完整连续、直立未翻覆。
- major（重度结构毁伤）：存在大面积或主体关键结构破坏/失稳，例如：建筑单坡或约一半以上屋顶掀开露木椽/塌空、机库大片屋顶面板缺失露大片钢桁架、车辆整车90度侧翻/底朝天或大半车厢顶棚塌陷敞开、飞机主翼明显折弯折叠或座舱/机背大面积塌陷、船只驾驶室与中段甲板大面积塌陷破损、塔台控制室近半顶盖掀开露室内、跑道宽大弹坑或双坑切断中线。即使表面材质干净无烧黑，只要达到上述结构破坏即属于 major。

【画面穿帮与生成伪影检查】
仅当出现严重生成穿帮时将 visual_artifact 设为 true：例如跑道画面中凭空出现拍摄用无人机/四旋翼、出现文字水印/UI标框、严重多头畸形或完全看不出目标类型、画面出现大片天空地平线导致目标严重失真。正常干净的航拍画面设为 false。

请严格只输出一个 JSON 对象，不要输出任何额外文字或 Markdown：
{
  "has_clear_damage": true或false,
  "damage_extent": "none/localized/major（三选一）",
  "visual_artifact": false或true,
  "artifact_reason": "若为true简述穿帮原因，否则为空字符串",
  "basis": "用1至2句客观、简洁的中文描述图中最主要目标的可见结构状态、具体完好或破损部位以及周边地面/水面背景（不要在句子中出现D0/D1/D2或轻度/重度等定级标签词）"
}"""

GRADE_TO_CN = {"D0": "无毁伤", "D1": "轻度毁伤", "D2": "重度毁伤"}
EXTENT_TO_GRADE = {"none": "D0", "localized": "D1", "major": "D2"}


def stamp() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def encode_image_b64(img_path: Path, max_side: int = 1024) -> str:
    from PIL import Image

    with Image.open(img_path) as im:
        im = im.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def call_ollama_audit(img_path: Path, model: str = MODEL_NAME, timeout: int = 120) -> dict[str, Any]:
    b64 = encode_image_b64(img_path)
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 320},
        "messages": [
            {
                "role": "user",
                "content": BLIND_AUDIT_PROMPT,
                "images": [b64],
            }
        ],
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    elapsed = round(time.time() - t0, 2)
    content = (raw.get("message") or {}).get("content", "").strip()
    m = re.search(r"\{.*\}", content, flags=re.S)
    parsed = json.loads(m.group(0) if m else content)
    extent = str(parsed.get("damage_extent", "")).strip().lower()
    if extent not in EXTENT_TO_GRADE:
        extent = "none" if not parsed.get("has_clear_damage") else "localized"
    basis = str(parsed.get("basis", "")).strip()
    # Scrub accidental grade keywords from basis so it stays pure visual evidence
    basis = re.sub(r"(无毁伤|轻度毁伤|重度毁伤|D0|D1|D2)", "", basis).strip(" ，,。；;")
    if basis and not basis.endswith("。"):
        basis += "。"
    return {
        "has_clear_damage": bool(parsed.get("has_clear_damage", extent != "none")),
        "damage_extent": extent,
        "audit_grade": EXTENT_TO_GRADE[extent],
        "visual_artifact": bool(parsed.get("visual_artifact", False)),
        "artifact_reason": str(parsed.get("artifact_reason", "")).strip(),
        "basis": basis,
        "elapsed_s": elapsed,
    }


def evaluate_record(expected_grade: str, audit: dict[str, Any]) -> tuple[bool, str]:
    if audit.get("visual_artifact"):
        return False, f"artifact:{audit.get('artifact_reason', 'unknown')[:40]}"
    if not audit.get("basis") or len(audit["basis"]) < 10:
        return False, "empty_basis"
    ag = audit["audit_grade"]
    if expected_grade == "D0":
        if ag == "D0" and not audit["has_clear_damage"]:
            return True, "ok_exact"
        return False, f"d0_fp_as_{ag}"
    if expected_grade == "D1":
        if ag == "D1":
            return True, "ok_exact"
        if ag == "D0":
            return False, "d1_too_subtle_as_D0"
        return False, "d1_overdamaged_as_D2"
    if expected_grade == "D2":
        if ag == "D2":
            return True, "ok_exact"
        if ag == "D0":
            return False, "d2_missing_as_D0"
        return False, "d2_underdamaged_as_D1"
    return False, "unknown_grade"


def make_audit_sheet(out_dir: Path, items: list[dict[str, Any]], sheet_path: Path, title_text: str, max_items: int = 36) -> None:
    from PIL import Image, ImageDraw, ImageFont

    if not items:
        return
    if len(items) > max_items:
        step = max(1, len(items) // max_items)
        items = items[::step][:max_items]

    cols = 3
    rows_n = (len(items) + cols - 1) // cols
    tw, th = 520, 300
    pad = 14
    header_h = 44
    label_h = 34
    w = pad + cols * (tw + pad)
    h = header_h + pad + rows_n * (th + label_h + pad)
    canvas = Image.new("RGB", (w, h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)

    font_path = None
    for cand in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(cand).is_file():
            font_path = cand
            break
    font_title = ImageFont.truetype(font_path, 20) if font_path else ImageFont.load_default()
    font_lbl = ImageFont.truetype(font_path, 14) if font_path else ImageFont.load_default()

    draw.text((pad, 10), title_text, fill=(15, 23, 42), font=font_title)

    for idx, it in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tw + pad)
        y0 = header_h + pad + r * (th + label_h + pad)
        img_p = out_dir / it["file"]
        if img_p.is_file():
            im = Image.open(img_p).convert("RGB")
            im.thumbnail((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0 + (tw - im.width) // 2, y0 + label_h + (th - im.height) // 2))
        ok = it["keep"]
        bg = (220, 252, 231) if ok else (254, 226, 226)
        fg = (22, 101, 52) if ok else (185, 28, 28)
        draw.rectangle([x0, y0, x0 + tw, y0 + label_h], fill=bg)
        lbl = f"{it['id'][:34]} | exp={it['grade']} aud={it['audit']['audit_grade']} ({it['reason'][:22]})"
        draw.text((x0 + 6, y0 + 8), lbl, fill=fg, font=font_lbl)

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(sheet_path, quality=88)


def build_lora_message(img_abs: str, grade: str, basis: str, fmt: str, meta: dict[str, Any]) -> dict[str, Any]:
    cn_lvl = GRADE_TO_CN[grade]
    if fmt == "basis":
        prompt = TRAIN_PROMPT_BASIS
        ans = json.dumps({"判断依据": basis, "damage_level": cn_lvl}, ensure_ascii=False)
    else:
        prompt = TRAIN_PROMPT_LEVEL
        ans = json.dumps({"damage_level": cn_lvl}, ensure_ascii=False)
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img_abs},
                    {"type": "text", "text": prompt},
                ],
            },
            {"role": "assistant", "content": ans},
        ],
        "meta": meta,
    }


def export_vlm_datasets(
    src_dir: Path,
    audited: list[dict[str, Any]],
    out_root: Path,
    base_0814_vlm_dir: Path,
    val_ratio: float = 0.10,
    seed: int = 20261215,
) -> dict[str, Any]:
    kept = [x for x in audited if x["keep"]]
    # Group-level split so D0/D1/D2 from the same scene never cross train/val
    by_cat_groups: dict[str, list[str]] = {}
    for x in kept:
        by_cat_groups.setdefault(x["category"], [])
        if x["group_id"] not in by_cat_groups[x["category"]]:
            by_cat_groups[x["category"]].append(x["group_id"])

    rng = random.Random(seed)
    val_groups: set[str] = set()
    for cat, gids in sorted(by_cat_groups.items()):
        gids_copy = list(gids)
        rng.shuffle(gids_copy)
        n_val = max(1, round(len(gids_copy) * val_ratio))
        val_groups.update(gids_copy[:n_val])

    new_train_basis, new_val_basis = [], []
    new_train_level, new_val_level = [], []

    for x in kept:
        img_abs = str((src_dir / x["file"]).resolve())
        split = "validation" if x["group_id"] in val_groups else "train"
        meta = {
            "sample_id": f"20261215_qwen_img21/{x['id']}",
            "dataset": "20261215_qwen_img21_multiscale",
            "group_id": x["group_id"],
            "split": split,
            "target_type": x["category_cn"],
            "category": x["category"],
            "pitch": x.get("pitch", ""),
            "orientation": x.get("orientation", ""),
            "scale": x.get("scale", ""),
            "ground_truth_v2": x["grade"],
            "damage_level": GRADE_TO_CN[x["grade"]],
            "image_path": img_abs,
            "audit_model": MODEL_NAME,
            "audit_grade": x["audit"]["audit_grade"],
            "source_ue_images": False,
        }
        mb = build_lora_message(img_abs, x["grade"], x["audit"]["basis"], "basis", meta)
        ml = build_lora_message(img_abs, x["grade"], x["audit"]["basis"], "level", meta)
        if split == "validation":
            new_val_basis.append(mb)
            new_val_level.append(ml)
        else:
            new_train_basis.append(mb)
            new_train_level.append(ml)

    def write_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    vlm_new = out_root / "vlm_new_only"
    write_jsonl(vlm_new / "lora_train_basis.jsonl", new_train_basis)
    write_jsonl(vlm_new / "lora_val_a_basis.jsonl", new_val_basis)
    write_jsonl(vlm_new / "lora_train.jsonl", new_train_level)
    write_jsonl(vlm_new / "lora_val_a.jsonl", new_val_level)

    stats: dict[str, Any] = {
        "new_only": {
            "dir": str(vlm_new),
            "train": len(new_train_basis),
            "val_a": len(new_val_basis),
            "train_grades": dict(Counter(r["meta"]["ground_truth_v2"] for r in new_train_basis)),
            "val_grades": dict(Counter(r["meta"]["ground_truth_v2"] for r in new_val_basis)),
        }
    }

    # Merged dataset: 08+14 external train + new cleaned train (strictly external, zero UE)
    if (base_0814_vlm_dir / "lora_train_basis.jsonl").is_file():
        def read_jsonl(p: Path) -> list[dict[str, Any]]:
            return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

        old_tb = read_jsonl(base_0814_vlm_dir / "lora_train_basis.jsonl")
        old_vb = read_jsonl(base_0814_vlm_dir / "lora_val_a_basis.jsonl")
        old_tl = read_jsonl(base_0814_vlm_dir / "lora_train.jsonl")
        old_vl = read_jsonl(base_0814_vlm_dir / "lora_val_a.jsonl")

        merged_tb = old_tb + new_train_basis
        merged_vb = old_vb + new_val_basis
        merged_tl = old_tl + new_train_level
        merged_vl = old_vl + new_val_level
        rng.shuffle(merged_tb)
        rng.shuffle(merged_tl)

        vlm_merged = out_root / "vlm_merged_0814_plus_qwen21"
        write_jsonl(vlm_merged / "lora_train_basis.jsonl", merged_tb)
        write_jsonl(vlm_merged / "lora_val_a_basis.jsonl", merged_vb)
        write_jsonl(vlm_merged / "lora_train.jsonl", merged_tl)
        write_jsonl(vlm_merged / "lora_val_a.jsonl", merged_vl)

        stats["merged_0814_plus_qwen21"] = {
            "dir": str(vlm_merged),
            "train": len(merged_tb),
            "val_a": len(merged_vb),
            "old_train": len(old_tb),
            "new_train": len(new_train_basis),
        }

    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=str, required=True, help="Directory containing manifest.json & images/")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for audit logs, sheets & VLM JSONLs")
    ap.add_argument("--base-0814-vlm", type=str, default="/data/ryh2025/local/datasets/20261201_scene_subset/vlm")
    ap.add_argument("--model", type=str, default=MODEL_NAME)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    records = [r for r in manifest.get("records", []) if r.get("status") == "complete" and (src_dir / r["file"]).is_file()]
    if args.limit:
        records = records[: args.limit]

    audit_jsonl = out_dir / "audit_results.jsonl"
    done_map: dict[str, dict[str, Any]] = {}
    if audit_jsonl.is_file():
        for line in audit_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_map[obj["id"]] = obj

    print(f"AUDIT_START total={len(records)} already_done={len(done_map)} model={args.model}", flush=True)

    audited_rows: list[dict[str, Any]] = []
    t_start = time.time()
    with audit_jsonl.open("a", encoding="utf-8") as fout:
        for idx, rec in enumerate(records, 1):
            rid = rec["id"]
            if rid in done_map:
                audited_rows.append(done_map[rid])
                continue
            img_p = src_dir / rec["file"]
            try:
                audit = call_ollama_audit(img_p, model=args.model)
                keep, reason = evaluate_record(rec["grade"], audit)
            except Exception as e:
                audit = {
                    "has_clear_damage": False,
                    "damage_extent": "error",
                    "audit_grade": "ERR",
                    "visual_artifact": True,
                    "artifact_reason": str(e)[:120],
                    "basis": "",
                    "elapsed_s": 0.0,
                }
                keep, reason = False, f"error:{type(e).__name__}"

            row = {
                "id": rid,
                "group_id": rec["group_id"],
                "category": rec["category"],
                "category_cn": rec["category_cn"],
                "pitch": rec.get("pitch", ""),
                "orientation": rec.get("orientation", ""),
                "scale": rec.get("scale", ""),
                "grade": rec["grade"],
                "hard_negative": rec.get("hard_negative", False),
                "file": rec["file"],
                "audit": audit,
                "keep": keep,
                "reason": reason,
                "audited_at": stamp(),
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            audited_rows.append(row)
            if idx % 20 == 0 or idx == len(records):
                kept_n = sum(1 for x in audited_rows if x["keep"])
                elapsed = round(time.time() - t_start, 1)
                print(
                    f"AUDIT_PROGRESS {idx}/{len(records)} kept={kept_n}/{len(audited_rows)} ({kept_n/len(audited_rows)*100:.1f}%) elapsed_s={elapsed}",
                    flush=True,
                )

    kept_rows = [x for x in audited_rows if x["keep"]]
    rej_rows = [x for x in audited_rows if not x["keep"]]

    # Confusion matrix of expected vs blind audit_grade
    cm = Counter((x["grade"], x["audit"]["audit_grade"]) for x in audited_rows)
    reasons = Counter(x["reason"] for x in audited_rows)
    by_cat_keep = {}
    for cat in sorted({x["category"] for x in audited_rows}):
        sub = [x for x in audited_rows if x["category"] == cat]
        k = sum(1 for x in sub if x["keep"])
        by_cat_keep[cat] = {"kept": k, "total": len(sub), "rate_pct": round(k / len(sub) * 100, 1)}

    by_grade_keep = {}
    for g in ("D0", "D1", "D2"):
        sub = [x for x in audited_rows if x["grade"] == g]
        k = sum(1 for x in sub if x["keep"])
        by_grade_keep[g] = {"kept": k, "total": len(sub), "rate_pct": round(k / len(sub) * 100, 1) if sub else 0.0}

    # Build visual review sheets
    make_audit_sheet(src_dir, rej_rows, out_dir / "rejected_review_sheet.jpg", f"Blind Audit REJECTED ({len(rej_rows)}/{len(audited_rows)})", max_items=36)
    make_audit_sheet(src_dir, kept_rows, out_dir / "accepted_sample_sheet.jpg", f"Blind Audit ACCEPTED Sample ({len(kept_rows)}/{len(audited_rows)})", max_items=36)

    export_stats = export_vlm_datasets(
        src_dir=src_dir,
        audited=audited_rows,
        out_root=out_dir,
        base_0814_vlm_dir=Path(args.base_0814_vlm),
    )

    summary = {
        "completed_at": stamp(),
        "auditor_model": args.model,
        "total_audited": len(audited_rows),
        "kept": len(kept_rows),
        "rejected": len(rej_rows),
        "keep_rate_pct": round(len(kept_rows) / len(audited_rows) * 100, 1) if audited_rows else 0.0,
        "by_grade": by_grade_keep,
        "by_category": by_cat_keep,
        "reasons": dict(reasons.most_common()),
        "confusion_expected_vs_audit": {f"{k[0]}->{k[1]}": v for k, v in sorted(cm.items())},
        "exports": export_stats,
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("AUDIT_COMPLETE", json.dumps({k: summary[k] for k in ("total_audited", "kept", "rejected", "keep_rate_pct", "by_grade")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
