"""Evaluate the two-view frozen scene capture with GroundingDINO, SAM3 and VLMs."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import sys
from collections import Counter
from functools import partial
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
CAPTURE = ROOT / "runs/captures/20261204-frozen104-airsim"
OUTPUT = ROOT / "runs/evaluation/20261204-frozen104-baseline"
DATA = Path("/data/ryh2025/local")
GDINO_MODELS = {
    "gdino_base": Path("/data/ryh2025/project/detection_seg_weights/grounding-dino-tiny"),
    "gdino_6class_best": DATA / "detection/runs/scene_subset_6class_20261202/best",
}
SAM_ROOT = DATA / "third_party/Grounding-Dino-Sam"
CLASSES = {
    "aircraft": "airplane",
    "vessel": "ship",
    "building": "building",
    "hangar": "hangar",
    "tower": "control tower",
    "vehicle": "vehicle",
}
DINO_PROMPT = "airplane . ship . building . hangar . control tower . vehicle ."
SCENES = ("harbor", "airport")
ROUNDS = ("r1", "r2")
IMAGE_FIELDS = ("target_id", "scene", "category", "severity", "round", "image_path")
LEVELS = ("D0", "D1", "D2")
VLM_BASE = DATA / "models/Qwen3.5-9B-hf"
HF_MODELS = {
    "qwen35_9b_base": None,
    "qwen35_9b_lora_1201": DATA / "train/runs/20261201_scene_subset_basis_e1/adapter_best_a",
}
OLLAMA_NAME = "qwen35_27b_ollama"
FUSIONS = ("R1_only", "R2_only", "R1_R2_max", "R1_R2_r2_priority", "R1_R2_min")


def image_fields(sample):
    return {field: sample[field] for field in IMAGE_FIELDS}


def write_csv(name, rows):
    with (OUTPUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def clip_box(box, width, height):
    return [min(max(value, 0.0), limit)
            for value, limit in zip(box, (width, height, width, height))]


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_iou(a, b):
    intersection = box_area([max(a[0], b[0]), max(a[1], b[1]),
                             min(a[2], b[2]), min(a[3], b[3])])
    union = box_area(a) + box_area(b) - intersection
    return intersection / union if union else 0.0


def normalize_label(text):
    text = re.sub(r"\s*-\s*", "-", text.strip().lower())
    return re.sub(r"\s+", " ", text)


def detect(samples):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, GroundingDinoForObjectDetection

    processor = AutoProcessor.from_pretrained(GDINO_MODELS["gdino_base"])
    for name, weights in GDINO_MODELS.items():
        print(f"Loading {name}: {weights}", flush=True)
        model = GroundingDinoForObjectDetection.from_pretrained(weights).to("cuda").eval()
        rows = []
        for index, sample in enumerate(samples, 1):
            with Image.open(CAPTURE / sample["image_path"]) as file:
                image = file.convert("RGB")
            projected = clip_box(sample["projected_bbox_xyxy"], 1920, 1080)
            inputs = processor(images=image, text=DINO_PROMPT, return_tensors="pt").to("cuda")
            with torch.no_grad():
                outputs = model(**inputs)
            result = processor.post_process_grounded_object_detection(
                outputs, inputs["input_ids"], threshold=0.25, text_threshold=0.20,
                target_sizes=[image.size[::-1]],
            )[0]
            detections = [
                (normalize_label(label), score, box, box_iou(box, projected))
                for label, score, box in zip(result["text_labels"], result["scores"].tolist(),
                                             result["boxes"].tolist())
            ]
            truth = CLASSES[sample["category"]]
            row = {**image_fields(sample), "gt_class": truth, "projected_bbox_xyxy": json.dumps(projected),
                   "num_detections": len(detections)}
            selections = {
                "top1": max(detections, key=lambda det: det[1], default=None),
                "target_matched": max(detections, key=lambda det: (det[3], det[1]), default=None),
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
            rows.append(row)
            if index % 25 == 0 or index == len(samples):
                print(f"{name}: {index}/{len(samples)}", flush=True)
        write_csv(name, rows)
        del model, inputs, outputs, result
        torch.cuda.empty_cache()
    return rows


def segment(detections):
    import numpy as np
    from PIL import Image, ImageDraw
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    checkpoint = SAM_ROOT / "checkpoints/sam3.pt"
    print(f"Loading SAM3: {checkpoint}", flush=True)
    model = build_sam3_image_model(
        device="cuda", eval_mode=True, checkpoint_path=str(checkpoint),
        enable_segmentation=True, enable_inst_interactivity=False,
    )
    sam = Sam3Processor(model, device="cuda")
    tiles = {(scene, round_id): [] for scene in SCENES for round_id in ROUNDS}
    rows = []
    for index, detection in enumerate(detections, 1):
        with Image.open(CAPTURE / detection["image_path"]) as file:
            image = file.convert("RGB")
        width, height = image.size
        projected = json.loads(detection["projected_bbox_xyxy"])
        source = "target_matched" if detection["target_matched_bbox_xyxy"] else "top1"
        box_json = detection[f"{source}_bbox_xyxy"]
        box = clip_box(json.loads(box_json), width, height) if box_json else None
        label = detection[f"{source}_class"]
        score = detection[f"{source}_confidence"]
        mask = None
        row = {**image_fields(detection), "prompt_bbox_xyxy": json.dumps(box) if box else "",
               "prompt_class": label, "prompt_confidence": score, "mask_valid": 0, "mask_pixels": 0,
               "mask_box_area_ratio": None, "mask_bbox_iou": None, "mask_proj_iou": None}
        if box is not None and box_area(box) > 0:
            x1, y1, x2, y2 = box
            normal = [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                      (x2 - x1) / width, (y2 - y1) / height]
            state = sam.add_geometric_prompt(normal, True, sam.set_image(image))
            if len(state["masks"]):
                sam_boxes = state["boxes"].tolist()
                pick = max(range(len(sam_boxes)), key=lambda i: box_iou(box, sam_boxes[i]))
                mask = state["masks"][pick, 0].cpu().numpy()
                pixels = int(mask.sum())
                if pixels:
                    row.update(
                        mask_valid=1, mask_pixels=pixels, mask_box_area_ratio=pixels / box_area(box),
                        mask_bbox_iou=mask_rectangle_iou(mask, box, pixels),
                        mask_proj_iou=mask_rectangle_iou(mask, projected, pixels),
                    )
            del state
        rows.append(row)

        if row["mask_valid"]:
            array = np.array(image)
            array[mask] = 0.55 * array[mask] + 0.45 * np.array([255, 64, 64])
            image = Image.fromarray(array)
        tile = image.resize((320, 180), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(tile)
        draw.rectangle([v * scale for v, scale in zip(projected, (320/width, 180/height)*2)],
                       outline="#388bff", width=2)
        if box is not None:
            scaled = [v * scale for v, scale in zip(box, (320/width, 180/height)*2)]
            draw.rectangle(scaled, outline="#22ee55", width=2)
            draw.text((scaled[0], max(14, scaled[1] - 12)), f"{label} {score:.2f}",
                      fill="#22ee55", stroke_width=1, stroke_fill="black")
        draw.text((4, 2), detection["target_id"], fill="white", stroke_width=1, stroke_fill="black")
        tiles[(detection["scene"], detection["round"])].append(tile)
        if index % 25 == 0 or index == len(detections):
            print(f"SAM3: {index}/{len(detections)}", flush=True)

    write_csv("sam3_6class", rows)
    for (scene, round_id), group in tiles.items():
        sheet = Image.new("RGB", (8 * 320, ((len(group) + 7) // 8) * 180))
        for index, tile in enumerate(group):
            sheet.paste(tile, ((index % 8) * 320, (index // 8) * 180))
        sheet.save(OUTPUT / f"sam3_overlay_{scene}_{round_id}.jpg", quality=92)


def mask_rectangle_iou(mask, box, pixels):
    x1, y1, x2, y2 = map(round, clip_box(box, mask.shape[1], mask.shape[0]))
    intersection = int(mask[y1:y2, x1:x2].sum())
    union = pixels + (x2 - x1) * (y2 - y1) - intersection
    return intersection / union


def gdino_sam3(samples):
    body = [sample for sample in samples if sample["category"] in CLASSES]
    results = detect(body)
    sys.path.insert(0, str(SAM_ROOT / "models/sam3"))
    segment(results)


def basis_prompt():
    path = DATA / "datasets/20261201_scene_subset/vlm/lora_val_a_basis.jsonl"
    with path.open(encoding="utf-8") as file:
        sample = json.loads(file.readline())
    return sample["messages"][0]["content"][1]["text"]


def normalize_level(value):
    if not value:
        return None
    text = str(value).strip()
    if re.match(r"^D[0-2]$", text):
        return text
    if "无毁伤" in text or "无损" in text or "未毁伤" in text or "完好" in text:
        return "D0"
    if "严重" in text or "重度" in text:
        return "D2"
    if "轻度" in text or "轻微" in text:
        return "D1"
    return None


def fallback_level(text):
    if not text:
        return None
    tail = text[-600:]
    for marker in ("damage_level", "毁伤等级", "结论", "定级", "最终判定", "等级为"):
        position = tail.find(marker)
        if position != -1:
            level = normalize_level(tail[position : position + 80])
            if level:
                return level
    hits = re.findall(r"无毁伤|轻度毁伤|重度毁伤|轻度|重度|严重", text)
    return normalize_level(hits[-1]) if hits else None


def parse_json_loose(text):
    if not text:
        return None
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None


def evaluate_vlm(name, samples, generate):
    prompt = basis_prompt()
    rows = []
    parsed_count = 0
    for index, sample in enumerate(samples, 1):
        start = perf_counter()
        raw, tokens = generate(CAPTURE / sample["image_path"], prompt)
        elapsed_ms = (perf_counter() - start) * 1000
        parsed = parse_json_loose(raw)
        json_level = normalize_level(parsed.get("damage_level")) if isinstance(parsed, dict) else None
        level = json_level or fallback_level(raw)
        parsed_count += bool(level)
        rows.append({
            **image_fields(sample), "json_level": json_level, "level": level,
            "output_tokens": tokens, "elapsed_ms": round(elapsed_ms, 2), "raw_output": raw,
        })
        if index >= 10 and parsed_count * 2 < index:
            failed = next(row for row in reversed(rows) if not row["level"])
            raise ValueError(f"{name}: parsed {parsed_count}/{index}; "
                             f"{failed['image_path']} model output: {failed['raw_output']!r}")
        if index % 10 == 0 or index == len(samples):
            print(f"{name}: {index}/{len(samples)}, parsed {parsed_count}", flush=True)
    write_csv(f"vlm_{name}", rows)


def hf_generate(model, processor, path, prompt):
    import torch

    messages = [{"role": "user", "content": [
        {"type": "image", "image": str(path)},
        {"type": "text", "text": prompt},
    ]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True,
        return_tensors="pt", enable_thinking=False,
    ).to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs, do_sample=False, max_new_tokens=384, repetition_penalty=1.05,
        )
    new_tokens = output[:, inputs["input_ids"].shape[1] :]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0], new_tokens.shape[1]


def vlm_hf(samples):
    import gc

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(VLM_BASE)
    for name, adapter in HF_MODELS.items():
        print(f"Loading {name}: {adapter or VLM_BASE}", flush=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            VLM_BASE, dtype=torch.bfloat16, device_map="cuda",
        )
        if adapter is not None:
            model = PeftModel.from_pretrained(model, adapter)
        model.eval()
        evaluate_vlm(name, samples, partial(hf_generate, model, processor))
        del model
        gc.collect()
        torch.cuda.empty_cache()


def ollama_generate(path, prompt):
    image = base64.b64encode(path.read_bytes()).decode("ascii")
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps({
            "model": "qwen3.5:27b", "stream": False, "think": False,
            "options": {"temperature": 0.0, "num_predict": 384},
            "messages": [{"role": "user", "content": prompt, "images": [image]}],
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=300) as response:
        result = json.load(response)
    return result["message"]["content"], result.get("eval_count")


def vlm_ollama(samples):
    evaluate_vlm(OLLAMA_NAME, samples, ollama_generate)


def ratio(a, b):
    return a / b if b else None


def mean(values):
    values = list(values)
    return ratio(sum(values), len(values))


def dino_metrics(rows):
    metrics = {"n": len(rows)}
    similar = ("building", "hangar", "control tower")
    for field in ("top1", "target_matched"):
        counts = Counter((row["gt_class"], row[f"{field}_class"]) for row in rows)
        metrics[field] = {
            "class_hit_rate": mean(int(row[f"{field}_class_hit"]) for row in rows),
            "misses": sum(not row[f"{field}_class"] for row in rows),
            "mean_iou": mean(float(row[f"{field}_iou"]) for row in rows),
            "iou_ge_0_5_rate": mean(int(row[f"{field}_iou_ge_0_5"]) for row in rows),
            "similar_class_confusion": {
                truth: {
                    **{pred: counts[truth, pred] for pred in similar},
                    "other": sum(n for (gt, pred), n in counts.items()
                                 if gt == truth and pred and pred not in similar),
                    "miss": counts[truth, ""],
                }
                for truth in similar
            },
        }
    return metrics


def sam_metrics(rows):
    valid = [row for row in rows if row["mask_valid"] == "1"]
    return {
        "n": len(rows),
        "valid_mask_rate": ratio(len(valid), len(rows)),
        "mean_mask_bbox_iou": mean(float(row["mask_bbox_iou"]) for row in valid),
        "mean_mask_box_area_ratio": mean(float(row["mask_box_area_ratio"]) for row in valid),
        "mean_mask_proj_iou": mean(float(row["mask_proj_iou"]) for row in valid),
    }


def detection_breakdown(rows, metrics):
    def breakdown(group):
        return {
            **metrics(group),
            "by_scene": {
                scene: metrics([row for row in group if row["scene"] == scene])
                for scene in SCENES
            },
            "by_category": {
                category: metrics([row for row in group if row["category"] == category])
                for category in CLASSES
            },
        }

    return {
        "all": breakdown(rows),
        **{round_id: breakdown([row for row in rows if row["round"] == round_id])
           for round_id in ROUNDS},
    }


def fused_level(mode, r1, r2):
    if mode == "R1_only":
        return r1
    if mode == "R2_only":
        return r2
    if mode == "R1_R2_r2_priority":
        return r2 or r1
    available = [level for level in (r1, r2) if level]
    select = max if mode == "R1_R2_max" else min
    return select(available, default="")


def vlm_metrics(rows):
    n = len(rows)
    counts = Counter((row["severity"], row["level"]) for row in rows)
    matrix = {gt: {pred: counts[gt, pred] for pred in LEVELS} for gt in LEVELS}
    support = Counter(row["severity"] for row in rows)
    pred_counts = Counter(row["level"] for row in rows)
    damaged = LEVELS[1:]
    tp = sum(matrix[gt][pred] for gt in damaged for pred in damaged)
    tn = matrix["D0"]["D0"]
    fp = sum(matrix["D0"][pred] for pred in damaged)
    fn = sum(support[gt] for gt in damaged) - tp
    return {
        "n": n,
        "accuracy": ratio(sum(matrix[level][level] for level in LEVELS), n),
        "macro_f1": mean(
            ratio(2 * matrix[level][level], support[level] + pred_counts[level]) or 0.0
            for level in LEVELS
        ) if n else None,
        "confusion_matrix": matrix,
        "invalid_by_truth": {gt: counts[gt, ""] for gt in LEVELS},
        "binary_damaged": {
            "accuracy": ratio(tp + tn, n),
            "tpr": ratio(tp, tp + fn),
            "tnr": ratio(tn, support["D0"]),
            "fp": fp,
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
        },
        "parse_rate": ratio(n - pred_counts[""], n),
        "json_parse_rate": mean(bool(row["json_level"]) for row in rows),
        "mean_latency_ms": mean(row["elapsed_ms"] for row in rows),
    }


def vlm_breakdown(rows, targets):
    by_image = {(row["scene"], row["target_id"], row["round"]): row for row in rows}
    results = {}
    for mode in FUSIONS:
        fused = []
        for target in targets:
            key = (target["scene"], target["target_id"])
            r1, r2 = (by_image[(*key, round_id)] for round_id in ROUNDS)
            used = [r1] if mode == "R1_only" else [r2] if mode == "R2_only" else [r1, r2]
            fused.append({
                **target,
                "level": fused_level(mode, r1["level"], r2["level"]),
                "json_level": fused_level(mode, r1["json_level"], r2["json_level"]),
                "elapsed_ms": sum(float(row["elapsed_ms"]) for row in used),
            })
        body = [row for row in fused if row["category"] in CLASSES]
        results[mode] = {
            "body_98": vlm_metrics(body),
            "all_104": vlm_metrics(fused),
            "by_scene": {
                "harbor": vlm_metrics([row for row in fused if row["scene"] == "harbor"]),
                "airport_body": vlm_metrics([row for row in body if row["scene"] == "airport"]),
                "airport_roads": vlm_metrics([row for row in fused if row["category"] == "paved_road"]),
            },
            "by_category": {
                category: vlm_metrics([row for row in fused if row["category"] == category])
                for category in (*CLASSES, "paved_road")
            },
        }
    return results


def read_csv(name):
    with (OUTPUT / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def summarize(samples):
    targets = [sample for sample in samples if sample["round"] == "r1"]
    roads = [sample for sample in samples if sample["category"] == "paved_road"]
    summary = {
        "detection": {
            **{name: detection_breakdown(read_csv(name), dino_metrics) for name in GDINO_MODELS},
            "paved_road_separate": {"targets": len(roads) // 2, "images": len(roads)},
        },
        "sam3": detection_breakdown(read_csv("sam3_6class"), sam_metrics),
        "vlm": {
            name: vlm_breakdown(read_csv(f"vlm_{name}"), targets)
            for name in (*HF_MODELS, OLLAMA_NAME)
        },
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Wrote {OUTPUT / 'summary.json'}", flush=True)


def main():
    stages = {stage.__name__: stage for stage in (gdino_sam3, vlm_hf, vlm_ollama, summarize)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=stages)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stages[args.stage](json.loads((CAPTURE / "manifest.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
