"""Evaluate three Qwen variants on four inputs from the frozen 104-target capture."""

from __future__ import annotations

import csv
import gc
import json
from math import ceil
from shutil import copyfile
from time import perf_counter

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

import eval_frozen_scene_baseline as baseline
from eval_rgb_detect_crop_vlm import CENTER_CROP, OUTPUT as CROP_SOURCE, crop_tile

OUTPUT = baseline.OUTPUT.parent / "20261204-vlm-3models-4inputs"
FOLD_SOURCE = baseline.OUTPUT.parent / "20261204-vlm-5fold-lora"
FOLD_ADAPTERS = baseline.DATA / "train/runs/20261204_frozen104_5fold"
OOF = "qwen35_9b_lora_5fold"
ROAD = "paved_road"
MODES = ("r1_full", "r2_full", "both_full", "both_crop")
FIELDS = (
    "model", "fold", "target_id", "scene", "category", "severity", "input_mode",
    "image_paths", "json_level", "level", "output_tokens", "elapsed_ms", "raw_output",
)
MULTI_PROMPT = (
    "以下两张图为同一目标的两次拍摄：图1为首次巡检采集图，图2为二次抵近采集图。"
    "请综合两张图中的可见毁伤证据统一判定该目标的毁伤等级，按相同 JSON 格式输出。\n"
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_capture():
    targets = {}
    for name, scene, count, road in (
        ("coastal_harbor", "harbor", 45, False),
        ("airport", "airport", 53, False),
        ("airport_runways", "airport", 6, True),
    ):
        file = baseline.ROOT / "data/metadata/scene_targets" / f"{name}.json"
        group = read_json(file)["targets"]
        if len(group) != count or any((t["category"] == ROAD) != road for t in group):
            raise ValueError(f"Unexpected target count or category in {file}")
        for target in group:
            target_id = target["target_id"]
            if target_id in targets:
                raise ValueError(f"Duplicate target {target_id}")
            targets[target_id] = {
                "target_id": target_id, "scene": scene,
                "category": target["category"], "severity": target["severity"],
            }

    manifest = read_json(baseline.CAPTURE / "manifest.json")
    full = {(row["target_id"], row["round"]): baseline.CAPTURE / row["image_path"]
            for row in manifest}
    expected = {(target_id, view) for target_id in targets for view in baseline.ROUNDS}
    if len(manifest) != 208 or full.keys() != expected:
        raise ValueError("Expected 208 distinct capture entries for the 104 targets")
    return targets, full


def prepare_crops(targets, full):
    (OUTPUT / "crops").mkdir(parents=True, exist_ok=True)
    for name in ("crop_plan.csv", "crop_sheet_harbor_r1.jpg", "crop_sheet_harbor_r2.jpg",
                 "gdino_6class_single_t025_fb010.csv"):
        copyfile(CROP_SOURCE / name, OUTPUT / name)
    copyfile(FOLD_SOURCE / "folds.json", OUTPUT / "folds.json")
    plan = {(row["target_id"], row["round"]): row for row in read_csv(OUTPUT / "crop_plan.csv")}
    tiles = {view: [] for view in baseline.ROUNDS}
    crops = {}
    for (target_id, view), image_path in full.items():
        key = (target_id, view)
        target = targets[target_id]
        row = plan[key]
        crop_path = OUTPUT / "crops" / f"{target_id}_{view}.jpg"
        crops[key] = crop_path
        if target["category"] == ROAD:
            with Image.open(image_path) as image:
                crop = image.convert("RGB").crop(CENTER_CROP)
                crop.save(crop_path, quality=95)
        else:
            copyfile(CROP_SOURCE / row["crop_path"], crop_path)
        if target["scene"] == "airport":
            with Image.open(crop_path) as crop:
                tiles[view].append(crop_tile(crop, row))

    for view, group in tiles.items():
        sheet = Image.new("RGB", (8 * 320, ceil(len(group) / 8) * 240))
        for index, tile in enumerate(group):
            sheet.paste(tile, (index % 8 * 320, index // 8 * 240))
        sheet.save(OUTPUT / f"crop_sheet_airport_{view}.jpg", quality=95)
    print(f"Prepared {len(crops)} crops and copied evaluation inputs", flush=True)
    return crops


def read_folds(targets):
    folds = read_json(OUTPUT / "folds.json")["folds"]
    if [fold["fold"] for fold in folds] != list(range(5)):
        raise ValueError("Expected folds 0 through 4")
    by_target = {}
    for fold in folds:
        held_out = fold["held_out_targets"]
        ids = set(held_out)
        if (len(ids) != len(held_out) or not by_target.keys().isdisjoint(ids)
                or set(fold["train_targets"]) != targets.keys() - ids):
            raise ValueError(f"Invalid held-out partition for fold {fold['fold']}")
        by_target.update(dict.fromkeys(held_out, fold["fold"]))
    if by_target.keys() != targets.keys():
        raise ValueError("Held-out folds must cover every target once")
    return folds, by_target


def read_reused(name, targets, full, folds):
    body = {target_id for target_id, target in targets.items() if target["category"] != ROAD}
    if name == OOF:
        rows = read_csv(FOLD_SOURCE / "oof_predictions.csv")
        selected = [(row, "r2") for row in rows
                    if row["view"] == "full_r2" and row["target_id"] in body]
        views = ("r2",)
    else:
        rows = read_csv(baseline.OUTPUT / f"vlm_{name}.csv")
        selected = [(row, row["round"]) for row in rows if row["target_id"] in body]
        views = baseline.ROUNDS

    reused = {}
    for row, view in selected:
        target_id = row["target_id"]
        key = (target_id, view)
        if (key in reused or baseline.CAPTURE / row["image_path"] != full[key]
                or (name == OOF and int(row["fold"]) != folds[target_id])):
            raise ValueError(f"Mismatched reused prediction for {name} {key}")
        reused[key] = row
    if reused.keys() != {(target_id, view) for target_id in body for view in views}:
        raise ValueError(f"Missing reused predictions for {name}")
    return {(target_id, f"{view}_full"): row for (target_id, view), row in reused.items()}


@torch.inference_mode()
def predict(model, processor, paths, prompt):
    messages = [{"role": "user", "content": [
        *({"type": "image", "image": str(path)} for path in paths),
        {"type": "text", "text": prompt},
    ]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True,
        return_tensors="pt", enable_thinking=False,
    ).to(model.device)
    output = model.generate(
        **inputs, do_sample=False, max_new_tokens=384, repetition_penalty=1.05,
    )
    tokens = output[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(tokens, skip_special_tokens=True)[0], tokens.shape[1]


def evaluate(name, targets, full, crops, folds, by_target, processor, prompt):
    reused = read_reused(name, targets, full, by_target)
    if name == OOF:
        groups = [(FOLD_ADAPTERS / f"fold_{fold['fold']}/adapter_epoch_2", fold["held_out_targets"])
                  for fold in folds]
    else:
        groups = [(baseline.HF_MODELS[name], targets)]

    rows = {mode: [] for mode in MODES}
    with (OUTPUT / f"vlm_{name}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for adapter, target_ids in groups:
            print(f"{name}: loading {adapter or baseline.VLM_BASE}", flush=True)
            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                baseline.VLM_BASE, dtype=torch.bfloat16, device_map="cuda",
            )
            if adapter is not None:
                model = PeftModel.from_pretrained(model, adapter, autocast_adapter_dtype=False)
            model.eval()
            for index, target_id in enumerate(target_ids, 1):
                r1, r2 = (full[target_id, view] for view in baseline.ROUNDS)
                crop_pair = tuple(crops[target_id, view] for view in baseline.ROUNDS)
                for mode, paths in zip(MODES, ((r1,), (r2,), (r1, r2), crop_pair)):
                    previous = reused.get((target_id, mode))
                    if previous is not None:
                        raw = previous["raw_output"]
                        tokens = int(previous["output_tokens"])
                        elapsed_ms = float(previous["elapsed_ms"])
                        json_level = previous["json_level"]
                    else:
                        start = perf_counter()
                        text = MULTI_PROMPT + prompt if len(paths) == 2 else prompt
                        raw, tokens = predict(model, processor, paths, text)
                        elapsed_ms = round((perf_counter() - start) * 1000, 2)
                        parsed = baseline.parse_json_loose(raw)
                        json_level = baseline.normalize_level(parsed.get("damage_level")) if isinstance(parsed, dict) else None
                    row = {
                        "model": name, "fold": by_target[target_id], **targets[target_id],
                        "input_mode": mode,
                        "image_paths": ";".join(str(path.relative_to(baseline.ROOT)) for path in paths),
                        "json_level": json_level or "", "level": json_level or baseline.fallback_level(raw) or "",
                        "output_tokens": tokens, "elapsed_ms": elapsed_ms, "raw_output": raw,
                    }
                    writer.writerow(row)
                    rows[mode].append(row)
                if index % 10 == 0 or index == len(target_ids):
                    file.flush()
                    print(f"{name}: {index}/{len(target_ids)} targets in current group", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    return rows


def summarize(name, rows):
    metrics = baseline.vlm_metrics
    body = [row for row in rows if row["category"] != ROAD]
    return {
        "evaluation_protocol": "internal_5fold_oof_pre_road_remodel" if name == OOF else "external",
        "all_104": metrics(rows),
        "body_98": metrics(body),
        "by_scene": {
            "harbor": metrics([row for row in rows if row["scene"] == "harbor"]),
            "airport_body": metrics([row for row in body if row["scene"] == "airport"]),
            "airport_roads": metrics([row for row in rows if row["category"] == ROAD]),
        },
        "by_category": {category: metrics([row for row in rows if row["category"] == category])
                        for category in (*baseline.CLASSES, ROAD)},
    }


def main():
    targets, full = read_capture()
    crops = prepare_crops(targets, full)
    folds, by_target = read_folds(targets)
    processor = AutoProcessor.from_pretrained(baseline.VLM_BASE)
    prompt = baseline.basis_prompt()
    models = {}
    for name in (*baseline.HF_MODELS, OOF):
        rows = evaluate(name, targets, full, crops, folds, by_target, processor, prompt)
        models[name] = {mode: summarize(name, group) for mode, group in rows.items()}
    path = OUTPUT / "summary.json"
    path.write_text(json.dumps({"models": models}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
