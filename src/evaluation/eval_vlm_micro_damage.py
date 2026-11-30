"""Offline VLM micro-damage re-assessment benchmark on real-flight close-up imagery.

Evaluates 12 distinct real-flight `part_clear=True` targets (4 pilot + 8 held-out:
8 damaged + 4 intact across Buildings, Vessels, and Vehicles) across 4 controlled
conditions with zero UE dependency:
  A. `9b_single`:        qwen3.5:9b  single full-frame close-up
  B. `27b_single`:       qwen3.5:27b single full-frame close-up
  C. `27b_zoom`:         qwen3.5:27b full-frame close-up + GT-free center crop
  D. `27b_ref_contrast`: qwen3.5:27b intact same-category reference + query close-up & center crop

Reports accuracy, damaged recall, intact specificity, false positives, F1, and mean latency.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from common.paths import RUNS
from coordination.vlm import OllamaVLMClient, VLMImage
from harbor.part_recheck import (
    DEFAULT_SSH_HOST,
    DEFAULT_SSH_KEY,
    FINAL_ASSESS_SCHEMA,
    FINAL_ASSESS_SYSTEM_PROMPT,
    _make_center_crop,
    score_verdict_correct,
)

CONTRASTIVE_ASSESS_SYSTEM_PROMPT = (
    "你是沿海渔港灾后无人机细粒度视觉定损员。你将收到：\n"
    "- 【图1（完好参照样板）】：同类别完好目标的实拍近景图，展示正常平整的结构形态；\n"
    "- 【图2（待检目标近景全图）】与【图3（待检目标中心放大图）】：本次待核查目标的无人机近景实拍。\n"
    "请严格按“先客观观察描述、再列受损部位、最后下定级和结论”的顺序对比分析，严禁臆测不存在的损伤：\n"
    "1. 先确认 part_clearly_visible：待检近景图中是否清晰拍到目标及其指定核查部位。\n"
    "2. 接着先写 observed_evidence，将【待检目标】与【完好参照样板】逐项比对并用清晰中文描述实际观察结果：\n"
    "   - 建筑/商铺/办公楼：检查雨棚是否整排平直连续（有无一端脱落、倾斜下垂或撕裂），检查屋顶檐口与转角是否平直齐整（有无局部掀翻、翘起或变形）；\n"
    "   - 船只：检查船舷外侧弧线与护栏是否平滑顺直、桅杆是否竖直（有无局部向内凹陷、栏杆弯折或桅杆折弯；注意搁浅整体侧倾本身不等于船壳凹陷）；\n"
    "   - 车辆：检查车身是否正常直立，车顶、货厢或引擎盖轮廓是否平整（有无侧翻倒地、车顶下陷压扁或局部扭曲）。\n"
    "3. 再基于观察依次给出 damaged_parts、reasoning，最后定级 damage_severity 与 verdict：\n"
    "   - intact（完好）+ ruled_out：与正常结构无异常差异，damaged_parts=[]；\n"
    "   - minor（轻损）+ confirmed：局部外观或边缘非主体构件受损（如雨棚脱落倾斜、屋角微翘、船舷局部凹陷/弯栏、车顶局部压凹）；\n"
    "   - severe（重损）+ confirmed：大面积或主体结构破坏或整体失稳（如屋顶成片掀翻破洞、车辆整车侧翻）；\n"
    "   - uncertain（待定）+ still_uncertain：看不清或被遮挡，damaged_parts=[]。\n"
    "4. 严格按指定 JSON Schema 字段顺序输出简体中文。"
)


def build_dataset() -> list[dict[str, Any]]:
    """Assemble the 12 clear real-flight close-ups with strictly distinct same-category intact references."""
    p_pilot = RUNS / "harbor" / "20261125-task1-v2-qwen27b" / "captures"
    p_held = RUNS / "harbor" / "20261130-heldout-task1-9targets-qwen27b-cbf" / "captures"

    ref_skiff = p_pilot / "Vessel_040" / "direct" / "preset_recheck" / "round2_preset_close.jpg"
    ref_speed = p_held / "Vessel_033" / "direct" / "preset_recheck" / "round2_preset_close.jpg"
    ref_shop = p_pilot / "Building_078" / "direct" / "preset_recheck" / "round2_preset_close.jpg"
    ref_office = p_held / "Building_116" / "direct" / "preset_recheck" / "round2_preset_close.jpg"
    # Vehicle_075 occluded closeup (8.25 m, intact pickup) serves strictly as the intact vehicle reference
    ref_vehicle = p_held / "Vehicle_075" / "occluded" / "preset_recheck" / "round2_preset_close.jpg"

    items = [
        # --- Pilot (4 targets: 2 damaged, 2 intact) ---
        {
            "target_id": "Vessel_037",
            "split": "pilot",
            "category": "Vessel",
            "damage_gt": "damaged",
            "hint": "搁浅小渔船",
            "focus": "船体左侧船舷及船舷栏杆（检查船壳外侧与栏杆有无局部凹陷或弯折）",
            "query_img": p_pilot / "Vessel_037" / "direct" / "preset_recheck" / "round2_preset_close.jpg",
            "ref_img": ref_skiff,
            "ref_id": "Vessel_040",
            "same_mesh_ref": True,
        },
        {
            "target_id": "Vessel_040",
            "split": "pilot",
            "category": "Vessel",
            "damage_gt": "intact",
            "hint": "搁浅小渔船",
            "focus": "船体左侧船舷及船舷栏杆（检查船壳外侧与栏杆有无局部凹陷或弯折）",
            "query_img": ref_skiff,
            "ref_img": ref_speed,
            "ref_id": "Vessel_033",
            "same_mesh_ref": False,
        },
        {
            "target_id": "Building_071",
            "split": "pilot",
            "category": "Building",
            "damage_gt": "damaged",
            "hint": "临街鱼市商铺",
            "focus": "临街正立面的招牌与条纹遮阳雨棚（检查整排雨棚是否平直完整、有无脱落倾斜下垂）",
            "query_img": p_pilot / "Building_071" / "direct" / "preset_recheck" / "round2_preset_close.jpg",
            "ref_img": ref_shop,
            "ref_id": "Building_078",
            "same_mesh_ref": False,
        },
        {
            "target_id": "Building_078",
            "split": "pilot",
            "category": "Building",
            "damage_gt": "intact",
            "hint": "临街商铺",
            "focus": "临街正立面的橱窗与遮阳雨棚（检查雨棚与外立面是否平直完好）",
            "query_img": ref_shop,
            "ref_img": ref_office,
            "ref_id": "Building_116",
            "same_mesh_ref": False,
        },
        # --- Held-Out (8 clear targets: 6 damaged, 2 intact) ---
        {
            "target_id": "Building_112",
            "split": "heldout",
            "category": "Building",
            "damage_gt": "damaged",
            "hint": "港务办公楼",
            "focus": "办公楼上层檐口及屋顶边缘转角（检查屋顶边缘与转角是否平直、有无局部掀起翘起）",
            "query_img": p_held / "Building_112" / "direct" / "preset_recheck" / "round2_preset_close.jpg",
            "ref_img": ref_office,
            "ref_id": "Building_116",
            "same_mesh_ref": True,
        },
        {
            "target_id": "Building_085",
            "split": "heldout",
            "category": "Building",
            "damage_gt": "damaged",
            "hint": "临街鱼市商铺",
            "focus": "临街正立面的招牌与条纹遮阳雨棚（检查整排雨棚是否平直完整、有无一端脱落倾斜下垂）",
            "query_img": p_held / "Building_085" / "direct" / "preset_recheck" / "round2_preset_close.jpg",
            "ref_img": ref_shop,
            "ref_id": "Building_078",
            "same_mesh_ref": False,
        },
        {
            "target_id": "Building_116",
            "split": "heldout",
            "category": "Building",
            "damage_gt": "intact",
            "hint": "港务办公楼",
            "focus": "办公楼上层檐口及屋顶边缘转角（检查屋顶边缘与转角是否平直完好）",
            "query_img": ref_office,
            "ref_img": ref_shop,
            "ref_id": "Building_078",
            "same_mesh_ref": False,
        },
        {
            "target_id": "Vessel_035",
            "split": "heldout",
            "category": "Vessel",
            "damage_gt": "damaged",
            "hint": "搁浅港作拖船",
            "focus": "船体船舷、护栏及驾驶室上方桅杆（检查船壳有无凹陷变形、上方桅杆有无折弯倒伏）",
            "query_img": p_held / "Vessel_035" / "direct" / "preset_recheck" / "round2_preset_close.jpg",
            "ref_img": ref_skiff,
            "ref_id": "Vessel_040",
            "same_mesh_ref": False,
        },
        {
            "target_id": "Vessel_026",
            "split": "heldout",
            "category": "Vessel",
            "damage_gt": "damaged",
            "hint": "水上快艇",
            "focus": "快艇船舷外壳与护栏（检查船舷轮廓与护栏是否平滑顺直、有无局部凹陷变形）",
            "query_img": p_held / "Vessel_026" / "direct" / "preset_recheck" / "round2_preset_close.jpg",
            "ref_img": ref_speed,
            "ref_id": "Vessel_033",
            "same_mesh_ref": True,
        },
        {
            "target_id": "Vessel_033",
            "split": "heldout",
            "category": "Vessel",
            "damage_gt": "intact",
            "hint": "搁浅快艇",
            "focus": "快艇船舷外壳与护栏（检查船舷轮廓与护栏是否平滑完好）",
            "query_img": ref_speed,
            "ref_img": ref_skiff,
            "ref_id": "Vessel_040",
            "same_mesh_ref": False,
        },
        {
            "target_id": "Vehicle_092",
            "split": "heldout",
            "category": "Vehicle",
            "damage_gt": "damaged",
            "hint": "自卸货车",
            "focus": "自卸货车整车姿态、驾驶室顶棚与货厢侧壁（检查是否侧翻或车身变形）",
            "query_img": p_held / "Vehicle_092" / "direct" / "preset_recheck" / "round2_preset_close.jpg",
            "ref_img": ref_vehicle,
            "ref_id": "Vehicle_075",
            "same_mesh_ref": False,
        },
        {
            "target_id": "Vehicle_084",
            "split": "heldout",
            "category": "Vehicle",
            "damage_gt": "damaged",
            "hint": "厢式送货车",
            "focus": "厢式货车顶部前段与车身上沿（检查车顶与上车身轮廓是否平整、有无局部压塌凹陷）",
            "query_img": p_held / "Vehicle_084" / "direct" / "preset_recheck" / "round2_preset_close.jpg",
            "ref_img": ref_vehicle,
            "ref_id": "Vehicle_075",
            "same_mesh_ref": False,
        },
    ]
    for it in items:
        assert it["query_img"].exists(), f"Missing query image: {it['query_img']}"
        assert it["ref_img"].exists(), f"Missing ref image: {it['ref_img']}"
        assert it["query_img"].resolve() != it["ref_img"].resolve(), f"Self-reference forbidden: {it['target_id']}"
    return items


def summarize_condition(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    n_ok = sum(1 for r in rows if r["verdict_correct"])
    dmg_rows = [r for r in rows if r["damage_gt"] == "damaged"]
    int_rows = [r for r in rows if r["damage_gt"] == "intact"]
    tp = sum(1 for r in dmg_rows if r["verdict"] == "confirmed")
    fn = sum(1 for r in dmg_rows if r["verdict"] != "confirmed")
    tn = sum(1 for r in int_rows if r["verdict"] == "ruled_out")
    fp = sum(1 for r in int_rows if r["verdict"] == "confirmed")
    unc = sum(1 for r in rows if r["verdict"] == "still_uncertain")
    recall = tp / len(dmg_rows) if dmg_rows else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    spec = tn / len(int_rows) if int_rows else 0.0
    mean_ms = sum(r["latency_ms"] for r in rows) / n if n else 0.0
    return {
        "n": n,
        "accuracy": round(n_ok / n, 4) if n else 0.0,
        "correct": n_ok,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "uncertain": unc,
        "damaged_recall": round(recall, 4),
        "damaged_precision": round(precision, 4),
        "damaged_f1": round(f1, 4),
        "intact_specificity": round(spec, 4),
        "mean_latency_ms": round(mean_ms, 1),
    }


def run_eval(out_dir: Path, ssh_host: str, ssh_key: str, ollama_url: str) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    items = build_dataset()

    clients = {
        "qwen3.5:4b": OllamaVLMClient(
            model_name="qwen3.5:4b",
            base_url=ollama_url,
            ssh_host=ssh_host or None,
            ssh_key=ssh_key if ssh_host else None,
            think=False,
            temperature=0.1,
            timeout_s=120.0,
        ),
        "qwen3.5:9b": OllamaVLMClient(
            model_name="qwen3.5:9b",
            base_url=ollama_url,
            ssh_host=ssh_host or None,
            ssh_key=ssh_key if ssh_host else None,
            think=False,
            temperature=0.1,
            timeout_s=120.0,
        ),
        "qwen3.5:27b": OllamaVLMClient(
            model_name="qwen3.5:27b",
            base_url=ollama_url,
            ssh_host=ssh_host or None,
            ssh_key=ssh_key if ssh_host else None,
            think=False,
            temperature=0.1,
            timeout_s=120.0,
        ),
    }

    conditions = [
        ("A0_4b_single", "qwen3.5:4b", "single"),
        ("A_9b_single", "qwen3.5:9b", "single"),
        ("B_27b_single", "qwen3.5:27b", "single"),
        ("C_27b_zoom", "qwen3.5:27b", "zoom"),
        ("D_27b_ref_contrast", "qwen3.5:27b", "ref_contrast"),
    ]

    all_rows: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, dict[str, Any]] = {}

    for cname, model_name, mode in conditions:
        print(f"\n=== Running {cname} (model={model_name}, mode={mode}) ===", flush=True)
        cli = clients[model_name]
        rows: list[dict[str, Any]] = []
        for idx, it in enumerate(items, start=1):
            q_path: Path = it["query_img"]
            r_path: Path = it["ref_img"]
            nid = f"EVAL-OBJ-{idx}"
            if mode == "single":
                imgs = [VLMImage(f"{nid}-CLOSE", "近景全图", q_path)]
                sys_prompt = FINAL_ASSESS_SYSTEM_PROMPT
                user_prompt = (
                    f"目标编号：{nid}\n目标类别提示：{it['hint']}\n指定核查部位：{it['focus']}\n"
                    f"共提供 1 张无人机实拍近景全图。请判断指定部位是否清晰可见，并给出最终定损结论。"
                )
            elif mode == "zoom":
                crop_p = _make_center_crop(q_path)
                imgs = [
                    VLMImage(f"{nid}-CLOSE", "近景全图", q_path),
                    VLMImage(f"{nid}-CROP", "画幅中心放大细节图", crop_p),
                ]
                sys_prompt = FINAL_ASSESS_SYSTEM_PROMPT
                user_prompt = (
                    f"目标编号：{nid}\n目标类别提示：{it['hint']}\n指定核查部位：{it['focus']}\n"
                    f"共提供 2 张图：图1为近景全图，图2为画幅中心放大细节图（请重点观察局部轮廓、雨棚、檐口、船舷与车身细节），"
                    "给出最终定损结论。"
                )
            else:
                crop_p = _make_center_crop(q_path)
                imgs = [
                    VLMImage(f"{nid}-REF", "同类完好参照样板近景图", r_path),
                    VLMImage(f"{nid}-CLOSE", "待检目标近景全图", q_path),
                    VLMImage(f"{nid}-CROP", "待检目标中心放大图", crop_p),
                ]
                sys_prompt = CONTRASTIVE_ASSESS_SYSTEM_PROMPT
                user_prompt = (
                    f"目标编号：{nid}\n目标类别提示：{it['hint']}\n指定核查部位：{it['focus']}\n"
                    f"图1为同类完好目标的正常参照图，图2与图3为本次待检目标的实拍近景全图与中心放大图。\n"
                    "请严格对照图1的正常平整结构，检查图2和图3中的待检目标是否存在明确局部或结构损伤，并给出最终定损结论。"
                )

            parsed, _raw, lat_ms = cli._call_chat(sys_prompt, user_prompt, imgs, FINAL_ASSESS_SCHEMA)
            verdict = str(parsed.get("verdict", "still_uncertain")).strip()
            if verdict not in {"confirmed", "ruled_out", "still_uncertain"}:
                verdict = "still_uncertain"
            sev = str(parsed.get("damage_severity", "uncertain")).strip()
            if sev == "moderate":
                sev = "minor"
            if sev not in {"intact", "minor", "severe", "uncertain"}:
                sev = "uncertain"
            if verdict == "ruled_out":
                sev = "intact"
            elif verdict == "still_uncertain":
                sev = "uncertain"
            elif verdict == "confirmed" and sev not in {"minor", "severe"}:
                sev = "minor"
            raw_parts = parsed.get("damaged_parts") or []
            parts = [str(x).strip() for x in raw_parts if str(x).strip()] if isinstance(raw_parts, list) else []
            if verdict != "confirmed":
                parts = []
            ok = score_verdict_correct(verdict, it["damage_gt"])
            row = {
                "target_id": it["target_id"],
                "split": it["split"],
                "category": it["category"],
                "damage_gt": it["damage_gt"],
                "same_mesh_ref": it["same_mesh_ref"],
                "ref_id": it["ref_id"],
                "verdict": verdict,
                "verdict_correct": ok,
                "part_clearly_visible": bool(parsed.get("part_clearly_visible", False)),
                "damage_severity": sev,
                "damaged_parts": parts,
                "observed_evidence": str(parsed.get("observed_evidence", "")).strip(),
                "latency_ms": round(float(lat_ms), 1),
            }
            rows.append(row)
            mark = "OK" if ok else "MISS"
            print(
                f"  [{mark:4s}] {it['target_id']:12s} ({it['damage_gt']:7s}) -> {verdict:10s} [{sev:9s}] "
                f"parts={parts} ({lat_ms:.0f}ms) | {row['observed_evidence'][:52]}",
                flush=True,
            )
        all_rows[cname] = rows
        summaries[cname] = summarize_condition(rows)
        s = summaries[cname]
        print(
            f"  => SUMMARY {cname}: acc={s['correct']}/{s['n']} ({s['accuracy']*100:.1f}%) "
            f"recall={s['tp']}/{s['tp']+s['fn']} ({s['damaged_recall']*100:.1f}%) "
            f"spec={s['tn']}/{s['tn']+s['fp']} fp={s['fp']} f1={s['damaged_f1']:.3f} lat={s['mean_latency_ms']:.0f}ms",
            flush=True,
        )

    payload = {
        "finished_at": datetime.now().isoformat(),
        "num_targets": len(items),
        "summaries": summaries,
        "conditions": all_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write clean markdown report
    md = [
        "# 离线微损细粒度 VLM 定损多条件对照报告（先观察后定级）",
        "",
        f"- 生成时间：{payload['finished_at']}",
        f"- 评测集：12 个实飞 `part_clear=True` 独立目标（试点 4 + 留出 8；8 受损 + 4 完好；覆盖建筑/船只/车辆）",
        "- 严禁自参照：条件 D 全部使用同大类**不同目标**的实飞完好近景作为参照样板。",
        "",
        "## 一、多条件汇总对比",
        "",
        "| 条件 | 模型 | 输入方式 | 总体准确率 | 受损召回(TP/8) | 完好特异性(TN/4) | 误报(FP) | 存疑 | 受损 F1 | 平均耗时(ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "A0_4b_single": ("qwen3.5:4b", "单近景全图"),
        "A_9b_single": ("qwen3.5:9b", "单近景全图"),
        "B_27b_single": ("qwen3.5:27b", "单近景全图"),
        "C_27b_zoom": ("qwen3.5:27b", "近景全图 + 中心放大"),
        "D_27b_ref_contrast": ("qwen3.5:27b", "同类完好参照 + 待检全图/放大"),
    }
    cond_order = ("A0_4b_single", "A_9b_single", "B_27b_single", "C_27b_zoom", "D_27b_ref_contrast")
    for cname in cond_order:
        s = summaries[cname]
        m, desc = labels[cname]
        md.append(
            f"| `{cname}` | `{m}` | {desc} | {s['correct']}/{s['n']} ({s['accuracy']*100:.1f}%) | "
            f"{s['tp']}/{s['tp']+s['fn']} ({s['damaged_recall']*100:.1f}%) | "
            f"{s['tn']}/{s['tn']+s['fp']} ({s['intact_specificity']*100:.1f}%) | "
            f"{s['fp']} | {s['uncertain']} | {s['damaged_f1']:.3f} | {s['mean_latency_ms']:.0f} |"
        )
    sev_cn = {"intact": "完好", "minor": "轻损", "severe": "重损", "uncertain": "待定"}
    md.extend(["", "## 二、逐目标判别明细（三档分级 + 关键部位）", "", "| 目标 | 分组 | 真值 | 同网格参照 | A0(4B单图) | A(9B单图) | B(27B单图) | C(27B放大) | D(27B双图参照) |", "|---|---|---|---|---|---|---|---|---|"])
    for i, it in enumerate(items):
        vals = []
        for cname in cond_order:
            r = all_rows[cname][i]
            sym = "✓" if r["verdict_correct"] else "✗"
            scn = sev_cn.get(r["damage_severity"], r["damage_severity"])
            pstr = ("：" + "、".join(r["damaged_parts"][:2])) if r.get("damaged_parts") else ""
            vals.append(f"`{scn}`{pstr} {sym}")
        md.append(
            f"| {it['target_id']} | {it['split']} | {it['damage_gt']} | {'是' if it['same_mesh_ref'] else '否'} | "
            + " | ".join(vals)
            + " |"
        )
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline 4-condition VLM micro-damage re-assessment benchmark")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.add_argument("--ssh-host", default=DEFAULT_SSH_HOST)
    p.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_eval(args.out, args.ssh_host.strip(), args.ssh_key.strip(), args.ollama_url)


if __name__ == "__main__":
    main()
