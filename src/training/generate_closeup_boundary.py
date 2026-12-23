#!/usr/bin/env python3
"""Pure-external Close-Up (10m / 5m) D0/D1/D2 Boundary Contrast Generator (Qwen-Image-2.1).

Addresses the exact scale gap found in vFinal-1050 (which only covered 12%-34% target width):
generates pixel-locked D0 -> D1 -> D2 close-up triplets where the target fills 55%-100% of
the frame across all 7 categories, strictly external (zero UE source images, seed 202612189).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from generate_qwen_image21_vfinal import (  # noqa: E402
    CATEGORY_SPECS,
    COMMON_STYLE,
    DEFAULT_MODEL_DIR,
    LIGHTING_VARIANTS,
    atomic_write_json,
    stamp,
)

DEFAULT_OUT_DIR = Path("/data/ryh2025/research-project/datasets/20261218_qwen_img21_closeup_boundary/raw_168")

CLOSEUP_SCALES: dict[str, dict[str, str]] = {
    "closeup_10m": {
        "label": "抵近10m全目标",
        "camera_desc": (
            "无人机在约10至14米低空抵近拍摄，目标清晰放大居中，主体占画面宽度的约58%至78%、高度的约50%至76%，"
            "既完整呈现目标主框架结构与四周少量地面或水面环境，又清晰可见表面蒙皮、瓦片、舱盖、接缝与细节纹理。"
        ),
    },
    "closeup_5m": {
        "label": "抵近5m近景特写",
        "camera_desc": (
            "无人机在约5至8米超低空抵近特写拍摄，目标主体紧密充盈画面约80%至98%的区域（边缘可自然延伸至画面外），"
            "高清晰度近距离呈现目标顶面、机身、船体甲板或建筑屋面/墙体的细节材质与局部结构连接。"
        ),
    },
}

CLOSEUP_PITCHES: dict[str, dict[str, str]] = {
    "oblique_45": {
        "label": "抵近斜俯(45°)",
        "desc": "采用约42度至55度抵近斜俯角拍摄，同时清楚展现目标顶面与一侧立面结构，空间立体感强。",
    },
    "high_oblique": {
        "label": "抵近高斜俯(68°)",
        "desc": "采用约62度至75度高俯角抵近俯拍，以目标顶面结构为主、兼顾清晰边沿与局部立面。",
    },
}

# Close-up specific D1 & D2 edits emphasizing unmistakable proportional contrast even at 5m/10m!
CLOSEUP_D1_EDITS: dict[str, list[str]] = {
    "building": [
        "在近景屋顶局部偏一侧开出一处清晰不规则结构破洞（仅占可见屋面约12%至22%），瓦片或彩钢板撕裂翻卷并露出局部木椽/檩条与暗腔；其余约80%屋面、主屋脊与四面承重墙体清晰连续完整未塌陷。",
        "在近景屋顶一角檐口向内破开一处明显局部缺口（占可见屋面约14%至22%），露出局部断椽与碎瓦；其余绝大部分屋面与承重外墙平直连续、整体结构稳固。",
    ],
    "vessel": [
        "在近景船体甲板局部一侧破开一处清晰的钢板穿孔凹陷（仅占可见甲板面积约12%至22%），边缘卷曲露出内部局部肋骨与暗腔；其余约80%甲板、船舷主梁与白色驾驶室保持平整连续完好。",
        "在近景白色驾驶室顶棚或舷侧一角破开一处清晰局部撕裂缺口（占局部构件约20%至30%，占整船不足18%）；其余船壳、主甲板与护栏连续完整未断裂。",
    ],
    "vehicle": [
        "在近景车顶局部或前引擎盖一侧做出一处清晰局部穿孔凹陷（占车身面积约14%至24%），金属板撕裂露出局部内部空腔；其余四分之三车身、A/B/C柱与整车轮廓连续端正未塌扁。",
        "在近景车厢尾部顶棚一角破开一处清晰局部缺口（占车顶约18%至26%）；其余车身骨架、车门与底盘保持平直连续完整。",
    ],
    "aircraft": [
        "在近景一侧机翼外段或水平尾翼局部做出清晰局部撕裂/弯折破口（占该翼面约20%至30%，占可见机身整体不足18%）；主机身、驾驶舱与另一侧机翼及翼根连接完全连续完好。",
        "在近景机背蒙皮中段偏一侧破开一处清晰不规则局部穿孔（占可见机身面积约12%至20%），露出局部内部框肋；机身纵梁、机翼主结构与尾翼保持连续完整。",
    ],
    "hangar": [
        "在近景机库拱形屋面局部偏一侧破开一处清晰不规则屋面板破洞（仅占可见拱顶面积约14%至22%），露出几根完整连续的内部钢桁架；其余约80%拱顶与承重墙体连续稳固无塌陷。",
        "在近景机库拱顶边缘向内撕裂掀翻一块局部铁皮缺口（占可见屋面约15%至23%）；主体拱形钢结构连续不断裂、未失稳。",
    ],
    "tower": [
        "在近景塔台顶层塔室一侧玻璃幕墙与檐口做出一处清晰局部破损缺口（占塔室立面约18%至28%）；塔室屋顶主梁与下方混凝土塔身主体笔直连续完整无倾覆。",
        "在近景塔台顶盖一角破开一处清晰局部塌缺口（占塔顶面积约15%至24%）；塔室主框架与竖向塔身承重结构完整稳固。",
    ],
    "runway": [
        "在近景跑道道面中央偏一侧做出一处清晰局部弹坑/破损凹坑（仅占可见道面面积约10%至18%），混凝土碎裂翘边露基层碎石；周围超过82%跑道道面平整连续、标线清晰。",
        "在近景跑道道面局部做出一条清晰局部断裂破损带与小坑洞（占可见道面约12%至20%）；其余绝大部分道面平整完好无大面积塌陷。",
    ],
}

CLOSEUP_D2_EDITS: dict[str, list[str]] = {
    "building": [
        "将近景建筑屋顶超过55%至72%的区域彻底塌陷掀空，承重主梁折断、大面积暴露内部楼板与隔墙残骸，墙体顶部多处断裂缺失，呈现明显主体结构重度毁伤。",
    ],
    "vessel": [
        "将近景船体中段与驾驶室超过55%的主体结构严重断裂塌陷，甲板大面积撕裂掀开、舱室内部大范围裸露、上层建筑严重损毁失稳，呈现明显重度毁伤。",
    ],
    "vehicle": [
        "将近景车辆车顶、支柱及车厢主体超过60%严重塌陷压扁或撕裂缺失，内部座椅与底盘大面积裸露、整车框架断裂变形，呈现明显重度毁伤。",
    ],
    "aircraft": [
        "将近景飞机机身主段或翼根主承力结构明显折断解体，座舱或机背超过50%大面积撕裂塌空、内部结构大范围裸露，整机结构失稳，呈现明显重度毁伤。",
    ],
    "hangar": [
        "将近景机库拱形屋顶超过55%至75%大面积塌陷缺失，多根主钢桁架明显断裂弯折坠落，内部地面大面积暴露，主体结构严重失稳。",
    ],
    "tower": [
        "将近景塔台顶层控制室大面积坍塌破碎（超过60%屋顶与立面结构缺失断裂），顶层主承力梁折断失稳，呈现明显重度毁伤。",
    ],
    "runway": [
        "在近景跑道道面中央贯通整条跑道宽度做出大型严重爆破塌陷断口与密集碎裂带（占可见道面45%以上且彻底阻断跑道连续性），混凝土板块大面积掀翻断裂。",
    ],
}


def build_closeup_requests(
    groups_per_cat: int = 8,
    seed: int = 202612189,
    categories: list[str] | None = None,
    width: int = 1344,
    height: int = 768,
    output_resolution: int = 1024,
    steps: int = 40,
    model_name: str = "Qwen-Image-2.1",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    cats = categories or list(CATEGORY_SPECS.keys())
    scale_keys = list(CLOSEUP_SCALES.keys())
    pitch_keys = list(CLOSEUP_PITCHES.keys())
    params_sig = f"{model_name}|{width}x{height}|out{output_resolution}|s{steps}|closeup_v1"

    rows: list[dict[str, Any]] = []
    cov: dict[str, Any] = {}

    for cat in cats:
        spec = CATEGORY_SPECS[cat]
        variants = spec["variants"]
        bgs = spec["backgrounds"]
        d1_edits = CLOSEUP_D1_EDITS[cat]
        d2_edits = CLOSEUP_D2_EDITS[cat]
        scale_cnt: Counter[str] = Counter()
        pitch_cnt: Counter[str] = Counter()

        for g_idx in range(groups_per_cat):
            var = variants[g_idx % len(variants)]
            bg = bgs[(g_idx * 2 + rng.randint(0, 1)) % len(bgs)]
            light = LIGHTING_VARIANTS[g_idx % len(LIGHTING_VARIANTS)]
            scale_k = scale_keys[g_idx % len(scale_keys)]
            pitch_k = pitch_keys[(g_idx // 2) % len(pitch_keys)]
            hard_neg = (g_idx % 2 == 1)
            scale_cnt[scale_k] += 1
            pitch_cnt[pitch_k] += 1

            gid = f"cb1_{cat}_g{g_idx + 1:02d}_{scale_k}_{pitch_k}"
            d0_id = f"{gid}_D0"
            d0_desc = spec["D0_hard_neg"] if hard_neg else spec["D0_clean"]
            d0_prompt = (
                f"{COMMON_STYLE}"
                f"{CLOSEUP_SCALES[scale_k]['camera_desc']}"
                f"{CLOSEUP_PITCHES[pitch_k]['desc']}"
                f"主体目标：{var}。周边环境：{bg}。光照条件：{light}"
                f"{d0_desc}"
            )
            d0_sha1 = hashlib.sha1(d0_prompt.encode("utf-8")).hexdigest()[:12]
            base_seed = rng.randint(10_000_000, 999_999_999)

            rows.append(
                {
                    "id": d0_id,
                    "group_id": gid,
                    "category": cat,
                    "grade": "D0",
                    "scale": scale_k,
                    "pitch": pitch_k,
                    "hard_neg": hard_neg,
                    "mode": "text_to_image",
                    "reference_id": None,
                    "file": f"images/{cat}/{d0_id}.png",
                    "prompt": d0_prompt,
                    "prompt_sha1": d0_sha1,
                    "ref_prompt_sha1": None,
                    "params_sig": params_sig,
                    "seed": base_seed,
                    "status": "pending",
                }
            )

            lock_prefix = (
                "严格保持参考图的相机机位、俯角、目标比例、背景环境、涂装颜色和光照阴影完全不变，不做缩放、旋转或裁剪；"
                "画面自然真实、无烟雾火焰、无文字标记。"
            )
            for grade, edits in (("D1", d1_edits), ("D2", d2_edits)):
                edit_desc = edits[g_idx % len(edits)]
                edit_prompt = f"{lock_prefix}{edit_desc}"
                rec_id = f"{gid}_{grade}"
                rows.append(
                    {
                        "id": rec_id,
                        "group_id": gid,
                        "category": cat,
                        "grade": grade,
                        "scale": scale_k,
                        "pitch": pitch_k,
                        "hard_neg": hard_neg,
                        "mode": "reference_edit",
                        "reference_id": d0_id,
                        "file": f"images/{cat}/{rec_id}.png",
                        "prompt": edit_prompt,
                        "prompt_sha1": hashlib.sha1(edit_prompt.encode("utf-8")).hexdigest()[:12],
                        "ref_prompt_sha1": d0_sha1,
                        "params_sig": params_sig,
                        "seed": base_seed + (101 if grade == "D1" else 202),
                        "status": "pending",
                    }
                )
        cov[cat] = {"groups": groups_per_cat, "scales": dict(scale_cnt), "pitches": dict(pitch_cnt)}
    return rows, cov


def run_generation(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    rows, cov = build_closeup_requests(
        groups_per_cat=args.groups_per_cat,
        seed=args.seed,
        categories=cats,
        width=args.width,
        height=args.height,
        output_resolution=args.output_resolution,
        steps=args.steps,
        model_name=Path(args.model_dir).name,
    )
    for cat in (cats or list(CATEGORY_SPECS.keys())):
        (out_dir / "images" / cat).mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.json"
    atomic_write_json(out_dir / "generation_requests.json", rows)
    atomic_write_json(out_dir / "coverage_stats.json", cov)
    print("CLOSEUP_COVERAGE", json.dumps(cov, ensure_ascii=False), flush=True)
    if args.dry_run:
        return

    existing: dict[str, dict[str, Any]] = {}
    if manifest_path.is_file() and not args.overwrite:
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing = {r["id"]: r for r in prev.get("records", [])}

    valid_d0: set[str] = set()
    for r in rows:
        if r["grade"] == "D0":
            old = existing.get(r["id"])
            if (
                old
                and (out_dir / r["file"]).is_file()
                and old.get("status") == "complete"
                and old.get("prompt_sha1") == r["prompt_sha1"]
                and old.get("params_sig") == r["params_sig"]
            ):
                r.update(old)
                valid_d0.add(r["group_id"])
    for r in rows:
        if r["grade"] != "D0" and r["group_id"] in valid_d0:
            old = existing.get(r["id"])
            if (
                old
                and (out_dir / r["file"]).is_file()
                and old.get("status") == "complete"
                and old.get("prompt_sha1") == r["prompt_sha1"]
                and old.get("ref_prompt_sha1") == r["ref_prompt_sha1"]
            ):
                r.update(old)

    total = len(rows)
    done_init = sum(1 for r in rows if r["status"] == "complete")
    print(f"CLOSEUP_PLAN total={total} already_complete={done_init}", flush=True)

    if done_init < total:
        import torch
        from PIL import Image
        from diffusers import QwenImage21Pipeline
        from transformers import Qwen3VLForConditionalGeneration

        t_load = time.time()
        model_dir = Path(args.model_dir)
        encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir / "text_encoder",
            dtype=torch.bfloat16,
            local_files_only=True,
            use_kernels=False,
            attn_implementation="sdpa",
        )
        pipe = QwenImage21Pipeline.from_pretrained(
            model_dir, text_encoder=encoder, dtype=torch.bfloat16, local_files_only=True
        )
        if args.cpu_offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        pipe.vae.enable_tiling()
        pipe.set_progress_bar_config(disable=True)
        print(
            f"QWEN_IMAGE21_READY load_s={round(time.time() - t_load, 2)} "
            f"mem_gb={round(torch.cuda.memory_allocated() / 1e9, 2)} offload={args.cpu_offload}",
            flush=True,
        )

        for cur in rows:
            if cur["status"] == "complete":
                continue
            t0 = time.time()
            kwargs: dict[str, Any] = {
                "prompt": cur["prompt"],
                "width": args.width,
                "height": args.height,
                "output_resolution": args.output_resolution,
                "num_inference_steps": args.steps,
                "true_cfg_scale": 1,
                "generator": torch.Generator("cpu").manual_seed(int(cur["seed"])),
            }
            if cur["reference_id"]:
                ref = next(r for r in rows if r["id"] == cur["reference_id"])
                kwargs["image"] = Image.open(out_dir / ref["file"]).convert("RGBA")

            img = pipe(**kwargs).images[0]
            img.save(out_dir / cur["file"])
            elapsed = round(time.time() - t0, 2)
            cur.update(status="complete", elapsed_s=elapsed, size=list(img.size), completed_at=stamp())
            done_now = sum(1 for r in rows if r["status"] == "complete")
            atomic_write_json(
                manifest_path,
                {
                    "status": "complete" if done_now == total else "in_progress",
                    "batch": "closeup_boundary_v1",
                    "completed": done_now,
                    "total": total,
                    "source_ue_images": False,
                    "records": rows,
                    "updated_at": stamp(),
                },
            )
            if done_now % 12 == 0 or done_now == total:
                print(f"CLOSEUP_PROGRESS {done_now}/{total} last={cur['id']} elapsed_s={elapsed}", flush=True)

    print(f"CLOSEUP_DONE {sum(1 for r in rows if r['status'] == 'complete')}/{total}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--groups-per-cat", type=int, default=8)
    ap.add_argument("--categories", type=str, default="")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--output-resolution", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=202612189)
    ap.add_argument("--cpu-offload", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    try:
        run_generation(args)
    except Exception as exc:
        atomic_write_json(
            args.out_dir / "generation_error.json",
            {"status": "failed", "error": str(exc), "traceback": traceback.format_exc(), "updated_at": stamp()},
        )
        raise


if __name__ == "__main__":
    main()
