"""Select an image-only reinspection template with GDINO and HF/PEFT LoRA."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from io import BytesIO
import json
from math import isfinite
import os
from pathlib import Path
import select
import shlex
import subprocess
import time
from typing import NamedTuple, Protocol

from PIL import Image, ImageDraw

from harbor import damage_template_worker
from perception import groundingdino_crop
from perception.inspection_template import pixel_box


DEFAULT_SSH_HOST = "ryh2025@192.168.31.237"
DEFAULT_SSH_KEY = "/home/hui/.ssh/id_ed25519_501"
DEFAULT_REMOTE_PYTHON = "/home/ryh2025/miniconda3/envs/ryh-lora/bin/python"
PixelBox = tuple[int, int, int, int]
NormBox = tuple[float, float, float, float]

GROUNDING_SCHEMA = {
    "type": "object",
    "properties": {
        "visual_verification_notes": {"type": "string"},
        "located_part": {"type": "string"},
        "bbox_1000": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0, "maximum": 1000},
            "minItems": 4, "maxItems": 4,
        },
    },
    "required": ["visual_verification_notes", "located_part", "bbox_1000"],
    "additionalProperties": False,
}
GROUNDING_SYS = (
    "You are a UAV visual grounding assistant. Inspect visible pixels on the central prominent object "
    "in image 1. The upstream Chinese description is a starting clue. If its left/right or front/rear "
    "wording conflicts with the actual visible defect or with the visible symmetry of an aircraft or "
    "vessel, trust the actual defect. When the side is ambiguous, inspect both wings or both hull sides "
    "for bending, folding, tearing, or a dark jagged breach. Separate physical damage from window glass, "
    "paint, glare, regular seams, and shadows. Report the visible evidence in visual_verification_notes "
    "and name the part in located_part. Return bbox_1000=[x1,y1,x2,y2] in [0,1000] crop coordinates "
    "(0=left/top, 1000=right/bottom). Ensure bbox_1000 x-coordinates match the image side of the "
    "visible defect (image left has x < 500, image right has x > 500), even when the object's own "
    "left/right part name is opposite. Enclose only the minimal physical damaged core. Use the whole "
    "aircraft or truck only if the damage spans the whole object. Always return a valid tight box with "
    "both sides greater than 5 coordinate units. If damage is visually uncertain, give the best-supported "
    "tight box for the local part and explain the uncertainty in the notes. Respond strictly in JSON."
)


class CropDetection(NamedTuple):
    crop_source: str
    det_class: str | None
    det_confidence: float | None
    det_bbox_xyxy: tuple[float, float, float, float] | None
    crop_bbox_xyxy: PixelBox
    gdino_ms: float


class CropAssessment(NamedTuple):
    crop_source: str
    det_class: str | None
    det_confidence: float | None
    det_bbox_xyxy: tuple[float, float, float, float] | None
    crop_bbox_xyxy: PixelBox
    lora_level: str | None
    lora_damage_level_zh: str
    lora_basis: str
    lora_raw_output: str
    gdino_ms: float
    lora_ms: float


class LoraAssessment(NamedTuple):
    lora_level: str | None
    lora_damage_level_zh: str
    lora_basis: str
    lora_raw_output: str
    lora_ms: float


class GroundingResult(NamedTuple):
    located_part: str
    bbox_1000: list[int] | None
    visual_verification_notes: str
    confidence_percent: float | None
    vlm_latency_ms: float | None


class CropAndLoraAssessor(Protocol):
    def assess(self, image: Path | Image.Image) -> CropAssessment: ...


class ReferringBoxGrounder(Protocol):
    def locate(self, crop: Image.Image, lora_level: str, lora_basis: str) -> GroundingResult: ...


@dataclass(frozen=True)
class DamageTemplateSpec:
    roi_source: str
    role: str
    image_path: str
    whole_target_bbox_xyxy: PixelBox
    whole_target_roi_norm: NormBox
    whole_crop_path: str | None
    damage_bbox_xyxy: PixelBox | None
    damage_roi_norm: NormBox | None
    damage_template_path: str | None
    overlay_path: str
    metadata_path: str
    has_suspected_damage: bool
    selection_status: str
    crop_source: str
    det_class: str | None
    det_confidence: float | None
    det_bbox_xyxy: tuple[float, float, float, float] | None
    lora_level: str | None
    lora_damage_level_zh: str
    lora_basis: str
    lora_raw_output: str
    located_part: str
    bbox_1000: list[int] | None
    visual_verification_notes: str
    confidence_percent: float | None
    gdino_ms: float
    lora_ms: float
    vlm_latency_ms: float | None
    latency_ms: float


def validate_roi(values) -> NormBox:
    if (
        not isinstance(values, (list, tuple)) or len(values) != 4
        or any(type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 1 for v in values)
        or values[0] >= values[2] or values[1] >= values[3]
    ):
        raise ValueError("Expected four normalized xyxy coordinates with positive width and height")
    return tuple(map(float, values))


def load_overrides(path: Path | None) -> dict[str, NormBox]:
    if path is None:
        return {}
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, dict):
        raise ValueError("Override file must map target IDs to {damage_roi_norm: [...]}")
    overrides = {}
    for target_id, entry in entries.items():
        if not isinstance(entry, dict) or set(entry) != {"damage_roi_norm"}:
            raise ValueError(f"Invalid override for {target_id}: expected damage_roi_norm")
        overrides[target_id] = validate_roi(entry["damage_roi_norm"])
    return overrides


def _valid_box_1000(box):
    return (
        isinstance(box, (list, tuple)) and len(box) == 4
        and all(type(v) is int and 0 <= v <= 1000 for v in box)
        and box[2] > box[0] + 5 and box[3] > box[1] + 5
    )


def _to_full_roi(box, crop, size, margin=0.06) -> NormBox:
    bx0, by0, bx1, by1 = box
    dx, dy = margin * (bx1 - bx0), margin * (by1 - by0)
    x0, y0, x1, y1 = crop
    w, h = size
    return (
        (x0 + max(0, bx0 - dx) * (x1 - x0) / 1000) / w,
        (y0 + max(0, by0 - dy) * (y1 - y0) / 1000) / h,
        (x0 + min(1000, bx1 + dx) * (x1 - x0) / 1000) / w,
        (y0 + min(1000, by1 + dy) * (y1 - y0) / 1000) / h,
    )


def _jpeg_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def _encode_image(image: Path | Image.Image) -> str:
    data = _jpeg_bytes(image.convert("RGB")) if isinstance(image, Image.Image) else Path(image).read_bytes()
    return base64.b64encode(data).decode("ascii")


def _ssh_args(host, key, *options):
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
               "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", *options]
    if key:
        command.extend(["-i", str(key), "-o", "IdentitiesOnly=yes"])
    return [*command, host]


def _stop_process(proc, *, eof=False):
    try:
        if eof and proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=8)
                return
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    finally:
        if proc.stdout is not None:
            proc.stdout.close()


class RemoteGDINOLoraWorker:
    """Serve images over SSH, loading LoRA on the first assessment request."""

    def __init__(self, host=DEFAULT_SSH_HOST, key=DEFAULT_SSH_KEY, python=DEFAULT_REMOTE_PYTHON,
                 timeout_s=180.0):
        self.host, self.key, self.python = host, key, python
        self.timeout_s = timeout_s
        self._proc = None
        self._pending = b""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._proc is not None:
            proc, self._proc = self._proc, None
            self._pending = b""
            _stop_process(proc, eof=True)

    def _read_reply(self):
        deadline = time.monotonic() + self.timeout_s
        stdout = self._proc.stdout
        while b"\n" not in self._pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([stdout], [], [], remaining)[0]:
                raise TimeoutError("Remote GDINO/LoRA worker did not reply")
            chunk = os.read(stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError("Remote GDINO/LoRA worker exited; see SSH stderr")
            self._pending += chunk
        line, self._pending = self._pending.split(b"\n", 1)
        return json.loads(line)

    def _ensure_worker(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        self.close()
        dino_source = Path(groundingdino_crop.__file__).read_text(encoding="utf-8")
        worker_source = Path(damage_template_worker.__file__).read_text(encoding="utf-8")
        script = (
            "from types import ModuleType\n"
            "dino = ModuleType('groundingdino_crop')\n"
            f"exec(compile({dino_source!r}, 'groundingdino_crop.py', 'exec'), dino.__dict__)\n"
            "worker = ModuleType('damage_template_worker')\n"
            f"exec(compile({worker_source!r}, 'damage_template_worker.py', 'exec'), worker.__dict__)\n"
            "worker.run_worker(dino, serve_jsonl=True)\n"
        )
        # The command contains code and model paths only. Each request carries image bytes over stdin.
        remote_cmd = "exec " + shlex.join([str(self.python), "-u", "-c", script])
        self._proc = subprocess.Popen(
            [*_ssh_args(self.host, self.key, "-T"), remote_cmd],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        if self._read_reply() != {"ready": True}:
            raise RuntimeError("Remote GDINO/LoRA worker failed to initialize")

    def assess(self, image, *, is_road: bool = False) -> CropAssessment:
        return self._request({"image_b64": _encode_image(image), "is_road": bool(is_road)}, CropAssessment)

    def detect_crop(self, image: Path | Image.Image, *, is_road: bool = False) -> CropDetection:
        return self._request({"mode": "detect_only", "image_b64": _encode_image(image), "is_road": bool(is_road)},
                             CropDetection)

    def assess_images(self, images: Sequence[Path | Image.Image]) -> LoraAssessment:
        if not images:
            raise ValueError("LoRA reassessment requires at least one image")
        return self._request({"mode": "reassess", "images_b64": [_encode_image(image) for image in images]},
                             LoraAssessment)

    def _request(self, request, response_type):
        try:
            self._ensure_worker()
            self._proc.stdin.write(json.dumps(request).encode("utf-8") + b"\n")
            self._proc.stdin.flush()
            result = self._read_reply()
            if not result.get("ok"):
                raise RuntimeError(f"Remote GDINO/LoRA assessment failed: {result.get('error')}")
            return response_type(*(result[field] for field in response_type._fields))
        except Exception:
            self.close()
            raise


class GroundingError(RuntimeError):
    """Grounding failed after the retry budget."""


class DamageTemplateSelector:
    def __init__(self, assessor: CropAndLoraAssessor, grounder: ReferringBoxGrounder | None = None, *,
                 overrides: dict[str, NormBox] | None = None):
        self.assessor, self.grounder = assessor, grounder
        self.overrides = overrides or {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        try:
            close = getattr(self.grounder, "close", None)
            if close is not None:
                close()
        finally:
            close = getattr(self.assessor, "close", None)
            if close is not None:
                close()

    def select(self, image_path, out_dir, *, target_id=None, role="round1_far", save_crops=True,
               is_road: bool = False):
        return self._select(image_path, out_dir, target_id=target_id, role=role, save_crops=save_crops,
                            detect_only=False, is_road=is_road)

    def detect_whole(self, image_path, out_dir, *, target_id=None, role="round1_far",
                     save_crops=True, is_road: bool = False) -> DamageTemplateSpec:
        return self._select(image_path, out_dir, target_id=target_id, role=role, save_crops=save_crops,
                            detect_only=True, is_road=is_road)

    def _select(self, image_path, out_dir, *, target_id, role, save_crops, detect_only, is_road: bool = False):
        start = time.perf_counter()
        image_path, out_dir = Path(image_path), Path(out_dir)
        with Image.open(image_path) as original:
            image = original.convert("RGB")
        crop_options = {"is_road": True} if is_road else {}
        if detect_only:
            if hasattr(self.assessor, "detect_crop"):
                detection = CropDetection(*self.assessor.detect_crop(image_path, **crop_options))
            else:
                full = CropAssessment(*self.assessor.assess(image_path, **crop_options))
                detection = CropDetection(*(getattr(full, field) for field in CropDetection._fields))
            assessment = CropAssessment(
                **detection._asdict(), lora_level=None, lora_damage_level_zh="", lora_basis="",
                lora_raw_output="", lora_ms=0.0,
            )
        else:
            assessment = CropAssessment(*self.assessor.assess(image_path, **crop_options))
        crop_box = tuple(assessment.crop_bbox_xyxy)
        x0, y0, x1, y1 = crop_box
        w, h = image.size
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(f"Invalid GDINO crop {crop_box} for image size {image.size}")
        whole_roi = (x0 / w, y0 / h, x1 / w, y1 / h)
        crop = image.crop(crop_box)

        damage_roi = None if detect_only else self.overrides.get(target_id)
        level = assessment.lora_level
        grounding = GroundingResult("", None, "", None, None)
        if detect_only:
            status = "deferred_midrange"
        elif damage_roi is not None:
            damage_roi = validate_roi(damage_roi)
            status = "override"
        elif level == "D0":
            status = "intact_d0"
        elif level in ("D1", "D2"):
            if self.grounder is not None:
                grounding_start = time.perf_counter()
                try:
                    grounding = GroundingResult(*self.grounder.locate(crop, level, assessment.lora_basis))
                except GroundingError as exc:
                    elapsed_ms = (time.perf_counter() - grounding_start) * 1000
                    grounding = GroundingResult("", None, str(exc), None, elapsed_ms)
            if _valid_box_1000(grounding.bbox_1000):
                damage_roi = _to_full_roi(grounding.bbox_1000, crop_box, image.size)
                status = "grounded"
            else:
                damage_roi = _to_full_roi((250, 250, 750, 750), crop_box, image.size, margin=0)
                status = "fallback_whole"
        else:
            status = "lora_level_unknown"

        out_dir.mkdir(parents=True, exist_ok=True)
        crop_path = out_dir / "whole_crop.jpg"
        if save_crops:
            crop.save(crop_path, quality=95)
        else:
            crop_path.unlink(missing_ok=True)
        template_path = out_dir / "damage_template.jpg"
        damage_box = None
        if damage_roi is not None:
            damage_box = tuple(map(int, pixel_box(damage_roi, (h, w))))
            image.crop(damage_box).save(template_path, quality=95)
        else:
            template_path.unlink(missing_ok=True)

        overlay = image.copy()
        draw = ImageDraw.Draw(overlay)
        line_width = max(2, h // 220)
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="#178dff", width=line_width)
        if damage_box is not None:
            left, top, right, bottom = damage_box
            color = "#ff463d" if status == "fallback_whole" else "#5eff61"
            draw.rectangle((left, top, right - 1, bottom - 1), outline=color, width=line_width)
        caption = " | ".join(filter(None, (
            "GDINO-only" if detect_only else level or "Unknown",
            grounding.located_part or (status if status != "intact_d0" else ""),
        )))
        draw.text((12, 12), caption, fill="white", stroke_width=2, stroke_fill="black")
        overlay_path = out_dir / "selector_overlay.jpg"
        overlay.save(overlay_path, quality=95)
        metadata_path = out_dir / "selector_metadata.json"

        fields = assessment._asdict()
        del fields["crop_bbox_xyxy"]
        roi_source = "override" if status == "override" else "lora_27b"
        spec = DamageTemplateSpec(
            roi_source="gdino_only" if detect_only else roi_source, role=role,
            image_path=str(image_path), whole_target_bbox_xyxy=crop_box, whole_target_roi_norm=whole_roi,
            whole_crop_path=str(crop_path) if save_crops else None, damage_bbox_xyxy=damage_box,
            damage_roi_norm=damage_roi, damage_template_path=str(template_path) if damage_box else None,
            overlay_path=str(overlay_path), metadata_path=str(metadata_path), has_suspected_damage=damage_roi is not None,
            selection_status=status, **fields, **grounding._asdict(),
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        metadata_path.write_text(json.dumps(asdict(spec), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return spec
