"""Single-phrase GroundingDINO inference and centered whole-target crop selection."""

import argparse
import base64
from contextlib import redirect_stdout
from io import BytesIO
import json
from math import ceil, exp, floor, hypot
import sys
from time import perf_counter


DINO_PROMPT = "airplane . ship . building . hangar . control tower . vehicle ."
DEFAULT_PROCESSOR = "/data/ryh2025/local/third_party/Grounding-Dino-Sam/checkpoints/grounding-dino-tiny"
DEFAULT_CHECKPOINT = "/data/ryh2025/research-project/detection/runs/scene_subset_6class_20261202/best"
LARGE_TARGET_MIN_AREA_FRAC = 0.05
LARGE_TARGET_MIN_SCORE = 0.35
LARGE_TARGET_MAX_DX = 0.24
LARGE_TARGET_MAX_DY = 0.30
LARGE_TARGET_MAX_EDGE_DIST = 0.14
STANDARD_MIN_AREA_FRAC = 35000 / (1920 * 1080)
SMALL_TARGET_MIN_AREA_FRAC = 5000 / (1920 * 1080)
MAX_AREA_FRAC = 0.70
MAX_CENTER_DX = 0.1875
MAX_CENTER_DY = 26 / 108
SMALL_TARGET_MAX_DX = 0.125
SMALL_TARGET_MAX_DY = 0.15
EDGE_SIGMA = 0.06
CENTER_SIGMA = 0.14
CENTER_SIGMA_DIAG_SCALE = 0.55
MIN_RANK_SCORE = 0.08
MIN_CROP_HALF_W_FRAC = 112 / 1920
MIN_CROP_HALF_H_FRAC = 112 / 1080


def clip_box(box, width, height):
    return [min(max(value, 0), limit) for value, limit in zip(box, (width, height, width, height))]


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

    inputs = processor(images=image, text=DINO_PROMPT, return_tensors="pt")
    labels, spans = phrase_spans(processor.tokenizer, inputs["input_ids"][0].tolist())
    with torch.no_grad():
        outputs = model(**inputs.to("cuda"))
        probs = outputs.logits[0].sigmoid()
        phrase_scores = torch.stack([probs[:, start:end].amax(dim=1) for start, end in spans], dim=1)
        scores, labels_idx = phrase_scores.max(dim=1)
    width, height = image.size
    detections = []
    for score, label_idx, (cx, cy, w, h) in zip(
        scores.tolist(), labels_idx.tolist(), outputs.pred_boxes[0].tolist(),
    ):
        if score >= 0.10:
            box = clip_box([
                (cx - w / 2) * width, (cy - h / 2) * height,
                (cx + w / 2) * width, (cy + h / 2) * height,
            ], width, height)
            detections.append((labels[label_idx], score, box))
    return detections


def center_crop(size):
    width, height = size
    return (floor(.225 * width), floor(2 * height / 15), ceil(.775 * width), ceil(13 * height / 15))


def _edge_distance_to_center(box, size):
    x1, y1, x2, y2 = box
    width, height = size
    return hypot(
        max(x1 - width / 2, 0.0, width / 2 - x2) / width,
        max(y1 - height / 2, 0.0, height / 2 - y2) / height,
    )


def in_crop_region(box, size, score=None):
    """Return True if detection box passes the centered region and three-tier area gate."""
    width, height = size
    x1, y1, x2, y2 = box
    dx = abs((x1 + x2) / 2 - width / 2) / width
    dy = abs((y1 + y2) / 2 - height / 2) / height
    area_frac = (x2 - x1) * (y2 - y1) / (width * height)
    if area_frac > MAX_AREA_FRAC:
        return False
    if area_frac >= STANDARD_MIN_AREA_FRAC:
        if dx <= MAX_CENTER_DX and dy <= MAX_CENTER_DY:
            return True
        return (
            area_frac >= LARGE_TARGET_MIN_AREA_FRAC
            and score is not None
            and score >= LARGE_TARGET_MIN_SCORE
            and dx <= LARGE_TARGET_MAX_DX
            and dy <= LARGE_TARGET_MAX_DY
            and _edge_distance_to_center(box, size) <= LARGE_TARGET_MAX_EDGE_DIST
        )
    if score is None:
        return False
    return (
        score >= 0.25
        and area_frac >= SMALL_TARGET_MIN_AREA_FRAC
        and dx <= SMALL_TARGET_MAX_DX
        and dy <= SMALL_TARGET_MAX_DY
    )


def crop_candidate_score(detection, size):
    """Rank candidate detections by confidence penalized for size-relative offset from center."""
    _, score, (x1, y1, x2, y2) = detection
    width, height = size
    center_dist = hypot(((x1 + x2) / 2 - width / 2) / width, ((y1 + y2) / 2 - height / 2) / height)
    edge_dist = _edge_distance_to_center((x1, y1, x2, y2), size)
    box_diag = hypot((x2 - x1) / width, (y2 - y1) / height)
    center_sigma = max(CENTER_SIGMA, CENTER_SIGMA_DIAG_SCALE * box_diag)
    return score * exp(-0.5 * (edge_dist / EDGE_SIGMA) ** 2) * exp(-0.5 * (center_dist / center_sigma) ** 2)


def choose_crop(detections, is_road=False, size=(1920, 1080)):
    """Select the primary centered target crop or fall back to center crop."""
    if is_road:
        return "road_center", (None, None, None), center_crop(size)
    candidates = [det for det in detections if in_crop_region(det[2], size, det[1])]
    best_rank, best = max(
        ((crop_candidate_score(det, size), det) for det in candidates),
        key=lambda pair: (pair[0], pair[1][1]),
        default=(0.0, None),
    )
    if best is None or best_rank < MIN_RANK_SCORE:
        return "center_fallback", (None, None, None), center_crop(size)

    _, score, (x1, y1, x2, y2) = best
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    width, height = size
    half_width = max(MIN_CROP_HALF_W_FRAC * width, 0.65 * (x2 - x1))
    half_height = max(MIN_CROP_HALF_H_FRAC * height, 0.65 * (y2 - y1))
    left, top, right, bottom = clip_box(
        [cx - half_width, cy - half_height, cx + half_width, cy + half_height], width, height,
    )
    source = "gdino_t025" if score >= .25 else "gdino_t010"
    return source, best, (floor(left), floor(top), ceil(right), ceil(bottom))


def load_detector(checkpoint, processor_path):
    from transformers import AutoProcessor, GroundingDinoForObjectDetection

    processor = AutoProcessor.from_pretrained(processor_path, local_files_only=True)
    model = GroundingDinoForObjectDetection.from_pretrained(
        checkpoint, local_files_only=True,
    ).to("cuda").eval()
    return model, processor


def assess_image(detector, image, is_road=False):
    start = perf_counter()
    detections = [] if is_road else detect_image(*detector, image)
    source, (label, confidence, box), crop = choose_crop(
        detections, is_road=is_road, size=image.size,
    )
    return {
        "crop_source": source, "det_class": label, "det_confidence": confidence,
        "det_bbox_xyxy": box, "crop_bbox_xyxy": crop, "gdino_ms": (perf_counter() - start) * 1000,
    }


def decode_rgb(data):
    from PIL import Image

    with Image.open(BytesIO(data)) as file:
        image = file.convert("RGB")
    return image


def serve_jsonl(assess, *, stdin=None, stdout=None):
    """Serve image requests until stdin reaches EOF, reserving stdout for JSON."""
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    for line in stdin:
        try:
            request = json.loads(line)
            image = decode_rgb(base64.b64decode(request["image_b64"], validate=True))
            with redirect_stdout(sys.stderr):
                result = assess(image, is_road=request.get("is_road", False))
            reply = {"ok": True, **result}
        except Exception as exc:
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(reply, ensure_ascii=False, allow_nan=False), file=stdout, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default=DEFAULT_CHECKPOINT)
    parser.add_argument("processor", nargs="?", default=DEFAULT_PROCESSOR)
    parser.add_argument("--serve-jsonl", action="store_true")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        detector = load_detector(args.checkpoint, args.processor)
    if args.serve_jsonl:
        serve_jsonl(lambda image, is_road: assess_image(detector, image, is_road))
    else:
        image = decode_rgb(sys.stdin.buffer.read())
        print(json.dumps(choose_crop(detect_image(*detector, image), size=image.size)))


if __name__ == "__main__":
    main()
