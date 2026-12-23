"""Remote CUDA worker for GroundingDINO screening and vFinal-1050 r16+MLP LoRA assessment."""

import base64
from contextlib import redirect_stdout
from functools import cache
import json
from pathlib import Path
import re
import sys
from time import perf_counter


DATA = Path("/data/ryh2025/research-project")
SHARED = Path("/data/ryh2025/local")
VLM_BASE = SHARED / "models/Qwen3.5-9B-hf"
ADAPTER = DATA / "train/runs/20261216_vfinal_1050_bal_mlp_r16_e2/adapter_best_a"
PROMPT_JSONL = DATA / "datasets/20261216_qwen_img21_vfinal/audit_1050_divbg/vlm_clean_bal/lora_val_a_basis.jsonl"
# Keep the two-view wording used in eval_vlm_3models_4inputs.py.
MULTI_PROMPT = (
    "以下两张图为同一目标的两次拍摄：图1为首次巡检采集图，图2为二次抵近采集图。"
    "请综合两张图中的可见毁伤证据统一判定该目标的毁伤等级，按相同 JSON 格式输出。\n"
)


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

    def infer(images):
        start = perf_counter()
        count = len(images)
        prompt = basis_prompt
        if count == 2:
            prompt = MULTI_PROMPT + basis_prompt
        elif count > 2:
            intermediate = "、".join(f"图{i}" for i in range(2, count))
            prompt = (
                f"以下{count}张图按拍摄顺序展示同一目标：图1为首次巡检采集图，"
                f"{intermediate}为中途采集图，图{count}为最终抵近巡检图。"
                "请综合所有图中的可见毁伤证据统一判定该目标的毁伤等级，按相同 JSON 格式输出。\n"
                + basis_prompt
            )
        messages = [{"role": "user", "content": [
            *({"type": "image", "image": image} for image in images),
            {"type": "text", "text": prompt},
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


def _serve_jsonl(dino, assess, infer, *, detector=None):
    def decode(encoded):
        return dino.decode_rgb(base64.b64decode(encoded, validate=True))

    for line in sys.stdin:
        try:
            request = json.loads(line)
            with redirect_stdout(sys.stderr):
                if request.get("mode") == "reassess":
                    encoded_images = request["images_b64"]
                    if not isinstance(encoded_images, list) or not encoded_images:
                        raise ValueError("images_b64 must be a nonempty list")
                    result = infer([decode(encoded) for encoded in encoded_images])
                elif request.get("mode") == "detect_only":
                    result = dino.assess_image(
                        detector, decode(request["image_b64"]), is_road=request.get("is_road", False),
                    )
                else:
                    result = assess(decode(request["image_b64"]), is_road=request.get("is_road", False))
            reply = json.dumps({"ok": True, **result}, ensure_ascii=False, allow_nan=False)
        except Exception as exc:
            reply = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                               ensure_ascii=False, allow_nan=False)
        print(reply, flush=True)


def run_worker(dino, *, serve_jsonl):
    with redirect_stdout(sys.stderr):
        detector = dino.load_detector(dino.DEFAULT_CHECKPOINT, dino.DEFAULT_PROCESSOR)

    get_lora_assessor = cache(load_lora_assessor)

    def infer(images):
        return get_lora_assessor()(images)

    def assess(image, is_road=False):
        crop = dino.assess_image(detector, image, is_road)
        return {**crop, **infer([image.crop(crop["crop_bbox_xyxy"])])}

    if serve_jsonl:
        print('{"ready":true}', flush=True)
        _serve_jsonl(dino, assess, infer, detector=detector)
    else:
        image = dino.decode_rgb(sys.stdin.buffer.read())
        with redirect_stdout(sys.stderr):
            result = assess(image)
        print(json.dumps({"ok": True, **result}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    import argparse
    from perception import groundingdino_crop

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve-jsonl", action="store_true")
    run_worker(groundingdino_crop, serve_jsonl=parser.parse_args().serve_jsonl)
