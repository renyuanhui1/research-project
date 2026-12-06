"""Remote CUDA worker for same-view GroundingDINO and 12.1 LoRA assessment."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import re
import sys
from time import perf_counter


DATA = Path("/data/ryh2025/local")
VLM_BASE = DATA / "models/Qwen3.5-9B-hf"
ADAPTER = DATA / "train/runs/20261201_scene_subset_basis_e1/adapter_best_a"
PROMPT_JSONL = DATA / "datasets/20261201_scene_subset/vlm/lora_val_a_basis.jsonl"


def normalize_level(value):
    if not value:
        return None
    text = str(value).strip()
    if re.fullmatch(r"D[0-2]", text):
        return text
    if any(k in text for k in ("无毁伤", "无损", "未毁伤", "完好")):
        return "D0"
    if any(k in text for k in ("严重", "重度")):
        return "D2"
    if any(k in text for k in ("轻度", "轻微")):
        return "D1"
    return None


def fallback_level(text):
    tail = text[-600:]
    for marker in ("damage_level", "毁伤等级", "结论", "定级", "最终判定", "等级为"):
        pos = tail.find(marker)
        if pos != -1:
            level = normalize_level(tail[pos:pos + 80])
            if level:
                return level
    hits = re.findall(r"无毁伤|轻度毁伤|重度毁伤|轻度|重度|严重", text)
    return normalize_level(hits[-1]) if hits else None


def parse_json_loose(text):
    cleaned = text.strip()
    match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                pass
    return None


def load_lora_assessor():
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    with PROMPT_JSONL.open(encoding="utf-8") as file:
        basis_prompt = json.loads(file.readline())["messages"][0]["content"][1]["text"]
    processor = AutoProcessor.from_pretrained(VLM_BASE, local_files_only=True)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        VLM_BASE, dtype=torch.bfloat16, device_map="cuda", local_files_only=True,
    )
    model = PeftModel.from_pretrained(base, ADAPTER).eval()

    def infer(crop):
        start = perf_counter()
        messages = [{"role": "user", "content": [
            {"type": "image", "image": crop},
            {"type": "text", "text": basis_prompt},
        ]}]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", enable_thinking=False,
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=384, repetition_penalty=1.05)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        raw = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        parsed = parse_json_loose(raw)
        fields = parsed if isinstance(parsed, dict) else {}
        level_zh = fields.get("damage_level") or ""
        return {
            "lora_level": normalize_level(level_zh) or fallback_level(raw),
            "lora_damage_level_zh": level_zh,
            "lora_basis": str(fields.get("判断依据") or raw),
            "lora_raw_output": raw,
            "lora_ms": (perf_counter() - start) * 1000,
        }

    return infer


def run_worker(dino, *, serve_jsonl):
    with redirect_stdout(sys.stderr):
        detector = dino.load_detector(dino.DEFAULT_CHECKPOINT, dino.DEFAULT_PROCESSOR)
        infer = load_lora_assessor()

    def assess(image, is_road=False):
        crop = dino.assess_image(detector, image, is_road)
        return {**crop, **infer(image.crop(crop["crop_bbox_xyxy"]))}

    if serve_jsonl:
        print('{"ready":true}', flush=True)
        dino.serve_jsonl(assess)
    else:
        image = dino.decode_rgb(sys.stdin.buffer.read())
        with redirect_stdout(sys.stderr):
            result = assess(image)
        print(json.dumps({"ok": True, **result}, ensure_ascii=False))


if __name__ == "__main__":
    import argparse
    from perception import groundingdino_crop

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve-jsonl", action="store_true")
    run_worker(groundingdino_crop, serve_jsonl=parser.parse_args().serve_jsonl)
