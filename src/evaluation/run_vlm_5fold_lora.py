"""Fine-tune and evaluate Qwen3.5-9B on five RGB-only target folds."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import eval_frozen_scene_baseline as baseline


SEED = 20261204
FOLD_COUNT = 5
REPLAY_COUNT = 150
ROOT = baseline.ROOT
METADATA = ROOT / "data/metadata/scene_targets"
CROP = ROOT / "runs/evaluation/20261204-rgb-crop-step1"
OUTPUT = ROOT / "runs/evaluation/20261204-vlm-5fold-lora"
TRAINER = baseline.DATA / "train/scripts/train_lora.py"
TRAIN_RUN = baseline.DATA / "train/runs/20261204_frozen104_5fold"
REPLAY = baseline.DATA / "datasets/20261201_scene_subset/vlm/lora_train_basis.jsonl"
INIT_ADAPTER = baseline.HF_MODELS["qwen35_9b_lora_1201"]
VIEWS = ("crop_r1", "crop_r2", "full_r2")
ANSWER_LEVELS = dict(zip(baseline.LEVELS, ("无毁伤", "轻度毁伤", "重度毁伤")))
CATEGORY_ZH = {
    "aircraft": "飞机", "vessel": "船只", "building": "建筑", "hangar": "机库",
    "tower": "塔台", "vehicle": "车辆", "paved_road": "道面",
}
MODES = {
    "crop_R1_only": ("crop_r1",),
    "crop_R2_only": ("crop_r2",),
    "full_R2_only": ("full_r2",),
    "crop_R1_R2_min": VIEWS[:2],
    "crop_R1_R2_max": VIEWS[:2],
    "three_view_mode_crop_r2_tie": VIEWS,
}


def read_targets():
    targets = {}
    for filename, scene in (
        ("coastal_harbor", "harbor"), ("airport", "airport"), ("airport_runways", "airport"),
    ):
        metadata = json.loads((METADATA / f"{filename}.json").read_text(encoding="utf-8"))
        for target in metadata["targets"]:
            target_id = target["target_id"]
            assert target_id not in targets, target_id
            targets[target_id] = {**target, "scene": scene}
    assert len(targets) == 104
    assert {f"Aircraft_{number:03d}" for number in range(9, 33)} <= targets.keys()
    return targets


def split_targets(targets):
    strata = defaultdict(list)
    for target_id, target in sorted(targets.items()):
        strata[target["scene"], target["category"], target["severity"]].append(target_id)
    rng = random.Random(SEED)
    holdouts = [[] for _ in range(FOLD_COUNT)]
    index = 0
    for key in sorted(strata):
        group = strata[key]
        rng.shuffle(group)
        for target_id in group:
            holdouts[index % FOLD_COUNT].append(target_id)
            index += 1
    return [
        {"fold": fold, "train_targets": sorted(targets.keys() - holdout),
         "held_out_targets": sorted(holdout)}
        for fold, holdout in enumerate(map(set, holdouts))
    ]


def assert_partitions(folds, targets):
    assert [fold["fold"] for fold in folds] == list(range(FOLD_COUNT))
    held_out = set()
    for fold in folds:
        ids = set(fold["held_out_targets"])
        assert len(ids) == len(fold["held_out_targets"]) and len(ids) in (20, 21), fold["fold"]
        assert held_out.isdisjoint(ids), fold["fold"]
        assert set(fold["train_targets"]) == targets.keys() - ids, fold["fold"]
        held_out.update(ids)
    assert held_out == targets.keys()


def view_path(target, view):
    source, round_id = view.split("_")
    filename = f"{target['target_id']}_{round_id}.jpg"
    if source == "crop":
        return CROP / "crops" / filename
    return baseline.CAPTURE / "images" / target["scene"] / filename


def clean_basis(text):
    text = re.sub(r"^D[0-2]\s*[:：]\s*", "", text.strip())
    text = text.split("原受损几何保持", 1)[0].strip()
    if re.search(r"[A-Za-z]|制作流程|贴图|资产替换|人工建模|网格修改|面片删除", text):
        return ""
    return text if re.search(r"[\u4e00-\u9fff]", text) else ""


def fallback_basis(target):
    severity = target["severity"]
    category = target["category"]
    name = CATEGORY_ZH[category]
    if severity == "D0":
        if category == "paved_road":
            return "道面连续完整，未见明显坑洞、断裂或塌陷。"
        return f"{name}主体与外部结构轮廓连续完整，未见明确破孔、撕裂、塌陷或构件缺失。"
    evidence = clean_basis(target.get("evidence", ""))
    if evidence:
        return evidence
    if category == "paved_road":
        if severity == "D1":
            return "道面局部可见凹坑和邻近裂纹，其余道面连续。"
        return "道面多处可见明显凹坑及向外延伸的裂纹，破损分布较广。"
    parts = "、".join(target["damaged_parts"])
    if severity == "D1":
        return f"{parts}可见局部破损，{name}主体仍连续。"
    return f"{parts}可见明显破损，受损部位的结构轮廓连续性明显受影响。"


def crop_observations(train_ids):
    observations = {}
    with (CROP / "vlm_qwen35_9b_lora_1201_crop.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["target_id"] not in train_ids or not row["json_level"]:
                continue
            answer = baseline.parse_json_loose(row["raw_output"])
            if isinstance(answer, dict):
                level = baseline.normalize_level(answer.get("damage_level"))
                text = clean_basis(answer.get("判断依据") or "")
                if level and text:
                    observations[row["target_id"], row["round"]] = level, text
    return observations


def training_sample(target, view, prompt, observations):
    target_id = target["target_id"]
    round_id = view.split("_")[1]
    predicted, evidence = observations.get((target_id, round_id), ("", ""))
    severity = target["severity"]
    if not predicted or (severity == "D0") != (predicted == "D0"):
        evidence = fallback_basis(target)
    image = str(view_path(target, view))
    answer = {"判断依据": evidence, "damage_level": ANSWER_LEVELS[severity]}
    return {
        "messages": [
            {"role": "user", "content": [{"type": "image", "image": image},
                                         {"type": "text", "text": prompt}]},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
        ],
        "meta": {"sample_id": f"{target_id}/{view}", "target_id": target_id,
                 "target_type": target["category"], "ground_truth_v2": severity, "view": view},
    }


def sample_replay(groups, fold):
    rng = random.Random(SEED + fold)
    ordered = sorted(groups)
    quotas = {key: REPLAY_COUNT * len(groups[key]) // 1259 for key in ordered}
    remainders = sorted(ordered, key=lambda key: -(REPLAY_COUNT * len(groups[key]) % 1259))
    for key in remainders[:REPLAY_COUNT - sum(quotas.values())]:
        quotas[key] += 1
    return [row for key in ordered for row in rng.sample(groups[key], quotas[key])]


def data_dir(fold):
    return TRAIN_RUN / f"data/fold_{fold}"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(targets, folds):
    prompt = baseline.basis_prompt()
    groups = defaultdict(list)
    with REPLAY.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            meta = row["meta"]
            row["messages"][0]["content"][1]["text"] = prompt
            groups[meta["target_type"], meta["ground_truth_v2"]].append(row)
    assert sum(map(len, groups.values())) == 1259
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        number = fold["fold"]
        train_ids = set(fold["train_targets"])
        observations = crop_observations(train_ids)
        samples = [training_sample(targets[target_id], view, prompt, observations)
                   for target_id in fold["train_targets"] for view in VIEWS]
        samples.extend(sample_replay(groups, number))
        folder = data_dir(number)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "lora_train_basis.jsonl").open("w", encoding="utf-8") as handle:
            for sample in samples:
                handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
        print(f"fold {number}: {len(train_ids)} train targets, "
              f"{len(fold['held_out_targets'])} held out, {len(samples)} train rows", flush=True)
    write_json(OUTPUT / "folds.json", {"seed": SEED, "folds": folds})


def train(folds):
    for fold in folds:
        number = fold["fold"]
        folder = data_dir(number)
        held_out = set(fold["held_out_targets"])
        assert all(not (folder / f"lora_val_{name}_basis.jsonl").exists() for name in ("a", "b"))
        with (folder / "lora_train_basis.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                sample = json.loads(line)
                image = Path(sample["messages"][0]["content"][0]["image"])
                assert image.stem.rsplit("_", 1)[0] not in held_out, image
                assert sample["meta"].get("target_id") not in held_out, sample["meta"]
        subprocess.run([
            sys.executable, "-u", str(TRAINER), "--run-name", f"fold_{number}",
            "--runs-dir", str(TRAIN_RUN), "--data-dir", str(folder),
            "--model-dir", str(baseline.VLM_BASE), "--init-adapter", str(INIT_ADAPTER),
            "--answer-format", "basis", "--epochs", "2", "--lr", "3e-5",
            "--lora-r", "8", "--lora-alpha", "16", "--lora-dropout", "0.05",
            "--batch-size", "1", "--grad-accum", "8", "--seed", str(SEED + number),
        ], check=True)
        print(f"fold {number}: training exited 0", flush=True)


def evaluate(targets, folds):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    prompt = baseline.basis_prompt()
    processor = AutoProcessor.from_pretrained(baseline.VLM_BASE)
    rows = []
    for fold in folds:
        number = fold["fold"]
        adapter = TRAIN_RUN / f"fold_{number}/adapter_epoch_2"
        print(f"fold {number}: loading {adapter}", flush=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            baseline.VLM_BASE, dtype=torch.bfloat16, device_map="cuda",
        )
        model = PeftModel.from_pretrained(model, adapter).eval()
        for target_id in fold["held_out_targets"]:
            target = targets[target_id]
            for view in VIEWS:
                image = view_path(target, view)
                start = perf_counter()
                raw, tokens = baseline.hf_generate(model, processor, image, prompt)
                elapsed_ms = round((perf_counter() - start) * 1000, 2)
                answer = baseline.parse_json_loose(raw)
                json_level = baseline.normalize_level(answer.get("damage_level")) if isinstance(answer, dict) else None
                rows.append({
                    "fold": number, "target_id": target_id, "scene": target["scene"],
                    "category": target["category"], "severity": target["severity"], "view": view,
                    "image_path": str(image), "json_level": json_level,
                    "level": json_level or baseline.fallback_level(raw),
                    "output_tokens": tokens, "elapsed_ms": elapsed_ms, "raw_output": raw,
                })
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"fold {number}: inference completed ({len(fold['held_out_targets']) * len(VIEWS)} rows)", flush=True)
    with (OUTPUT / "oof_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fuse(mode, levels):
    if len(levels) == 1:
        return levels[0]
    available = [level for level in levels if level]
    if mode.endswith("_min"):
        return min(available, default="")
    if mode.endswith("_max"):
        return max(available, default="")
    counts = Counter(available).most_common(2)
    if not counts or (len(counts) == 2 and counts[0][1] == counts[1][1]):
        return levels[1]
    return counts[0][0]


def summarize(targets, folds):
    with (OUTPUT / "oof_predictions.csv").open(encoding="utf-8", newline="") as handle:
        predictions = list(csv.DictReader(handle))
    expected = {(str(fold["fold"]), target_id, view)
                for fold in folds for target_id in fold["held_out_targets"] for view in VIEWS}
    by_view = {(row["fold"], row["target_id"], row["view"]): row for row in predictions}
    assert len(predictions) == len(expected) and by_view.keys() == expected
    summary = {}
    metrics = baseline.vlm_metrics
    for mode, views in MODES.items():
        fused = []
        for fold in folds:
            number = str(fold["fold"])
            for target_id in fold["held_out_targets"]:
                used = [by_view[number, target_id, view] for view in views]
                row = {key: used[0][key] for key in ("fold", "scene", "category", "severity")}
                for field in ("level", "json_level"):
                    row[field] = fuse(mode, [view[field] for view in used])
                row["elapsed_ms"] = sum(float(view["elapsed_ms"]) for view in used)
                fused.append(row)
        body = [row for row in fused if row["category"] in baseline.CLASSES]
        assert len(body) == 98 and len(fused) == len(targets)
        summary[mode] = {
            "body_98": metrics(body),
            "all_104": metrics(fused),
            "by_fold": {
                str(fold): {
                    "body_98": metrics([row for row in body if row["fold"] == str(fold)]),
                    "all_104": metrics([row for row in fused if row["fold"] == str(fold)]),
                }
                for fold in range(FOLD_COUNT)
            },
            "by_scene": {scene: metrics([row for row in fused if row["scene"] == scene])
                         for scene in baseline.SCENES},
            "by_category": {category: metrics([row for row in fused if row["category"] == category])
                            for category in CATEGORY_ZH},
        }
    write_json(OUTPUT / "summary.json", summary)
    print(f"Wrote {OUTPUT / 'summary.json'} ({len(predictions)} OOF rows)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "prepare", "train", "eval", "summarize"), default="all")
    stage = parser.parse_args().stage
    targets = read_targets()
    if stage in ("all", "prepare"):
        folds = split_targets(targets)
    else:
        folds = json.loads((OUTPUT / "folds.json").read_text(encoding="utf-8"))["folds"]
    assert_partitions(folds, targets)
    if stage in ("all", "prepare"):
        prepare(targets, folds)
    if stage in ("all", "train"):
        train(folds)
    if stage in ("all", "eval"):
        evaluate(targets, folds)
    if stage in ("all", "summarize"):
        summarize(targets, folds)


if __name__ == "__main__":
    main()
