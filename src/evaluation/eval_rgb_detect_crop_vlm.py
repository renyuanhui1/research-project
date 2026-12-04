"""Evaluate fixed RGB crops selected with single-phrase GroundingDINO detections."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from math import ceil, floor
from time import perf_counter

import eval_frozen_scene_baseline as baseline

OUTPUT = baseline.ROOT / "runs/evaluation/20261204-rgb-crop-step1"
WIDTH, HEIGHT = 1920, 1080
CENTER_CROP = (432, 144, 1488, 936)
DETECTION_NAMES = ("gdino_6class_single_t025", "gdino_6class_single_t025_fb010")
VLM_NAME = "qwen35_9b_lora_1201"
VLM_CROP_NAME = f"{VLM_NAME}_crop"


def write_csv(name, rows):
    with (OUTPUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(name):
    with (OUTPUT / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def phrase_spans(tokenizer, input_ids):
    dot_id = tokenizer.convert_tokens_to_ids(".")
    start = 1  # Skip the leading CLS token.
    spans = []
    for index, token in enumerate(input_ids):
        if token == dot_id:
            spans.append((start, index))
            start = index + 1
    labels = [tokenizer.decode(input_ids[start:end]) for start, end in spans]
    assert labels == ["airplane", "ship", "building", "hangar", "control tower", "vehicle"], labels
    return labels, spans


def detect_image(model, processor, image):
    import torch

    inputs = processor(images=image, text=baseline.DINO_PROMPT, return_tensors="pt")
    labels, spans = phrase_spans(processor.tokenizer, inputs["input_ids"][0].tolist())
    with torch.no_grad():
        outputs = model(**inputs.to("cuda"))
        probs = outputs.logits[0].sigmoid()
        phrase_scores = torch.stack([probs[:, start:end].amax(dim=1) for start, end in spans], dim=1)
        scores, labels_idx = phrase_scores.max(dim=1)
    detections = []
    for score, label_idx, (cx, cy, w, h) in zip(
        scores.tolist(), labels_idx.tolist(), outputs.pred_boxes[0].tolist(),
    ):
        if score >= 0.10:
            box = baseline.clip_box([
                (cx - w / 2) * WIDTH, (cy - h / 2) * HEIGHT,
                (cx + w / 2) * WIDTH, (cy + h / 2) * HEIGHT,
            ], WIDTH, HEIGHT)
            detections.append((labels[label_idx], score, box))
    return detections


def detection_row(sample, detections):
    projected = baseline.clip_box(sample["projected_bbox_xyxy"], WIDTH, HEIGHT)
    truth = baseline.CLASSES[sample["category"]]
    scored = [(label, score, box, baseline.box_iou(box, projected)) for label, score, box in detections]
    row = {**baseline.image_fields(sample), "gt_class": truth, "projected_bbox_xyxy": json.dumps(projected),
           "num_detections": len(scored)}
    selections = {
        "top1": max(scored, key=lambda det: det[1], default=None),
        "target_matched": max(scored, key=lambda det: (det[3], det[1]), default=None),
    }
    for field, detection in selections.items():
        label, score, box, iou = detection or (None, None, None, 0.0)
        row.update({
            f"{field}_class": label,
            f"{field}_confidence": score,
            f"{field}_bbox_xyxy": json.dumps(box) if box is not None else "",
            f"{field}_iou": iou,
            f"{field}_class_hit": int(label == truth),
            f"{field}_iou_ge_0_5": int(iou >= 0.5),
        })
    return row


def in_crop_region(box):
    x1, y1, x2, y2 = box
    return (
        abs((x1 + x2) / 2 - 960.0) <= 360.0
        and abs((y1 + y2) / 2 - 540.0) <= 260.0
        and 35000.0 <= baseline.box_area(box) <= 0.70 * WIDTH * HEIGHT
    )


def choose_crop(detections, is_road):
    if is_road:
        return "road_center", (None, None, None), CENTER_CROP
    candidates = [det for det in detections if in_crop_region(det[2])]
    best = max(candidates, key=lambda det: det[1], default=None)
    if best is None:
        return "center_fallback", (None, None, None), CENTER_CROP

    _, score, (x1, y1, x2, y2) = best
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half_width = max(192.0, 0.65 * (x2 - x1))
    half_height = max(192.0, 0.65 * (y2 - y1))
    left, top, right, bottom = baseline.clip_box(
        [cx - half_width, cy - half_height, cx + half_width, cy + half_height], WIDTH, HEIGHT,
    )
    source = "gdino_t025" if score >= 0.25 else "gdino_t010"
    return source, best, (floor(left), floor(top), ceil(right), ceil(bottom))


def crop_tile(crop, row):
    from PIL import Image, ImageDraw, ImageOps

    tile = ImageOps.pad(crop, (320, 240), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(tile)
    draw.text((4, 4), row["target_id"], fill="white", stroke_width=2, stroke_fill="black")
    caption = f"{row['crop_source']}  {row['crop_w']} x {row['crop_h']}"
    draw.text((4, 221), caption, fill="white", stroke_width=2, stroke_fill="black")
    return tile


def detect_crop(samples):
    from PIL import Image
    from transformers import AutoProcessor, GroundingDinoForObjectDetection

    processor = AutoProcessor.from_pretrained(baseline.GDINO_MODELS["gdino_base"])
    model = GroundingDinoForObjectDetection.from_pretrained(
        baseline.GDINO_MODELS["gdino_6class_best"],
    ).to("cuda").eval()
    (OUTPUT / "crops").mkdir(exist_ok=True)
    strict_rows, fallback_rows, crop_rows = [], [], []
    tiles = {(scene, round_id): [] for scene in baseline.SCENES for round_id in baseline.ROUNDS}
    for index, sample in enumerate(samples, 1):
        with Image.open(baseline.CAPTURE / sample["image_path"]) as file:
            image = file.convert("RGB")
        is_road = sample["category"] == "paved_road"
        detections = [] if is_road else detect_image(model, processor, image)
        source, (label, score, box), crop_box = choose_crop(detections, is_road)
        crop = image.crop(crop_box)
        crop_path = f"crops/{sample['target_id']}_{sample['round']}.jpg"
        crop.save(OUTPUT / crop_path, quality=95)
        row = {
            **baseline.image_fields(sample), "crop_path": crop_path, "crop_source": source,
            "det_class": label, "det_confidence": score,
            "det_bbox_xyxy": json.dumps(box) if box is not None else "",
            "crop_bbox_xyxy": json.dumps(crop_box), "crop_w": crop.width, "crop_h": crop.height,
        }
        crop_rows.append(row)
        tiles[sample["scene"], sample["round"]].append(crop_tile(crop, row))
        if not is_road:
            strict = [det for det in detections if det[1] >= 0.25]
            strict_row = detection_row(sample, strict)
            strict_rows.append(strict_row)
            fallback_rows.append(strict_row if strict else detection_row(sample, detections))
        if index % 25 == 0 or index == len(samples):
            print(f"detect_crop: {index}/{len(samples)}", flush=True)

    write_csv(DETECTION_NAMES[0], strict_rows)
    write_csv(DETECTION_NAMES[1], fallback_rows)
    write_csv("crop_plan", crop_rows)
    for (scene, round_id), group in tiles.items():
        sheet = Image.new("RGB", (8 * 320, ceil(len(group) / 8) * 240))
        for index, tile in enumerate(group):
            sheet.paste(tile, (index % 8 * 320, index // 8 * 240))
        sheet.save(OUTPUT / f"crop_sheet_{scene}_{round_id}.jpg", quality=95)


def vlm_crop(samples):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(baseline.VLM_BASE)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        baseline.VLM_BASE, dtype=torch.bfloat16, device_map="cuda",
    )
    model = PeftModel.from_pretrained(model, baseline.HF_MODELS[VLM_NAME]).eval()
    prompt = baseline.basis_prompt()
    rows = []
    parsed_count = 0
    for index, sample in enumerate(samples, 1):
        start = perf_counter()
        raw, tokens = baseline.hf_generate(model, processor, OUTPUT / sample["crop_path"], prompt)
        elapsed_ms = (perf_counter() - start) * 1000
        parsed = baseline.parse_json_loose(raw)
        json_level = baseline.normalize_level(parsed.get("damage_level")) if isinstance(parsed, dict) else None
        level = json_level or baseline.fallback_level(raw)
        parsed_count += bool(level)
        rows.append({
            **baseline.image_fields(sample), "json_level": json_level, "level": level,
            "output_tokens": tokens, "elapsed_ms": round(elapsed_ms, 2), "raw_output": raw,
            "crop_source": sample["crop_source"], "crop_bbox_xyxy": sample["crop_bbox_xyxy"],
        })
        if index % 10 == 0 or index == len(samples):
            print(f"vlm_crop: {index}/{len(samples)}, parsed {parsed_count}", flush=True)
    write_csv(f"vlm_{VLM_CROP_NAME}", rows)


def crop_stats(rows):
    def by_source(group):
        stats = {}
        for source in ("gdino_t025", "gdino_t010", "center_fallback", "road_center"):
            matching = [row for row in group if row["crop_source"] == source]
            stats[source] = {
                "n": len(matching),
                "mean_crop_w": baseline.mean(int(row["crop_w"]) for row in matching),
                "mean_crop_h": baseline.mean(int(row["crop_h"]) for row in matching),
            }
        return stats

    by_scene = {}
    for scene in baseline.SCENES:
        group = [row for row in rows if row["scene"] == scene]
        by_scene[scene] = {
            "by_source": by_source(group),
            "by_round": {round_id: by_source([row for row in group if row["round"] == round_id])
                         for round_id in baseline.ROUNDS},
        }
    return {
        "by_source": by_source(rows),
        "by_scene": by_scene,
        "by_round": {round_id: by_source([row for row in rows if row["round"] == round_id])
                     for round_id in baseline.ROUNDS},
    }


def mode_crop_r2_tie(levels):
    counts = Counter(levels).most_common(2)
    if len(counts) == 2 and counts[0][1] == counts[1][1]:
        return levels[-1]
    return counts[0][0]


def multiscale_metrics(full_rows, crop_rows, targets):
    by_view = [
        {(row["scene"], row["target_id"], row["round"]): row for row in rows}
        for rows in (full_rows, crop_rows)
    ]
    rules = {
        "full_crop_r2_min": ((1, 3), min),
        "full_crop_r2_max": ((1, 3), max),
        "four_view_median_low": ((0, 1, 2, 3), lambda levels: sorted(levels)[1]),
        "four_view_median_high": ((0, 1, 2, 3), lambda levels: sorted(levels)[2]),
        "four_view_mode_crop_r2_tie": ((0, 1, 2, 3), mode_crop_r2_tie),
    }
    results = {}
    for name, (indices, fuse) in rules.items():
        fused = []
        for target in targets:
            key = (target["scene"], target["target_id"])
            views = [rows[(*key, round_id)] for rows in by_view for round_id in baseline.ROUNDS]
            used = [views[index] for index in indices]
            row = {**target, "elapsed_ms": sum(float(view["elapsed_ms"]) for view in used)}
            for field in ("level", "json_level"):
                levels = [view[field] for view in used]
                row[field] = fuse(levels) if all(levels) else ""
            fused.append(row)
        results[name] = {
            "body_98": baseline.vlm_metrics([row for row in fused if row["category"] in baseline.CLASSES]),
            "all_104": baseline.vlm_metrics(fused),
        }
    return results


def summarize(samples):
    targets = [sample for sample in samples if sample["round"] == "r1"]
    crop_rows = read_csv(f"vlm_{VLM_CROP_NAME}")
    summary = {
        "detection": {name: baseline.detection_breakdown(read_csv(name), baseline.dino_metrics)
                      for name in DETECTION_NAMES},
        "crop_stats": crop_stats(read_csv("crop_plan")),
        "vlm_crop": {VLM_CROP_NAME: baseline.vlm_breakdown(crop_rows, targets)},
        "vlm_rgb_multiscale": multiscale_metrics(baseline.read_csv(f"vlm_{VLM_NAME}"), crop_rows, targets),
    }
    path = OUTPUT / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}", flush=True)


def main():
    stages = {stage.__name__: stage for stage in (detect_crop, vlm_crop, summarize)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=stages)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "vlm_crop":
        samples = read_csv("crop_plan")
    else:
        samples = json.loads((baseline.CAPTURE / "manifest.json").read_text(encoding="utf-8"))
    stages[args.stage](samples)


if __name__ == "__main__":
    main()
