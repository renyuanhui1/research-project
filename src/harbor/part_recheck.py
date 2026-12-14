"""Task 1: Targeted Part Re-Inspection.

Stage each start, optionally plan a depth-guided orbit, then approach by RGB-D
visual servo and assess the collected views. Evaluation ground truth is used
only to score captures and verdicts.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import commentjson
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from common.paths import CONFIGS, RUNS, SIMULATION_DIR, project_path
from common.runtime import configure_client_log
from common.sensors import decode_image
from common.start_state import start_state_check
from coordination.visual_servo import (
    DEFAULT_DINO_WEIGHTS, DEFAULT_STATS_EPISODE, NativeWindDriver, SharedDinoMatcher,
    hold_dob_hover, is_suspect_tiny_eccentric_part, run_dino_visual_servo,
)
from control.capture_quality import evaluate_capture_quality
from coordination.vlm import OllamaVLMClient, VLMImage, VLMResponse
from harbor.damage_template_selector import (
    DEFAULT_SELECTOR_MODEL, DamageTemplateSelector, OllamaReferringGrounder,
    RemoteGDINOLoraWorker, load_overrides,
)
from harbor.recorder import HarborVideoRecorder
from perception.inspection_template import crop_image, register_reference_rois, write_inspection_template


DEFAULT_CONFIG = CONFIGS / "missions" / "coastal_harbor_part_recheck.json"
DEFAULT_SSH_HOST = "ryh2025@192.168.31.237"
DEFAULT_SSH_KEY = "/home/hui/.ssh/id_ed25519_501"
LORA_INPUT_MODES = ("both", "both_crop", "close_only", "multiscale_vote")
_LORA_ORDINAL = {"D0": 0, "D1": 1, "D2": 2}
_LORA_ORDINAL_INV = {0: "D0", 1: "D1", 2: "D2"}
_LORA_ZH = {"D0": "无毁伤", "D1": "轻度毁伤", "D2": "重度毁伤"}
MIDNEAR_VIEW_TYPE = "中近全景图"
LORA_VERDICTS = {
    "D0": ("ruled_out", "intact"),
    "D1": ("confirmed", "minor"),
    "D2": ("confirmed", "severe"),
}


# ---------------------------------------------------------------------------
# VLM schemas & prompts (strictly neutral — no ground-truth damage/coord hints)
# ---------------------------------------------------------------------------

VIEWPOINT_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "target_type": {"type": "string"},
        "key_landmarks": {"type": "string"},
        "observed_side_description": {"type": "string"},
        "part_visibility": {
            "type": "string",
            "enum": ["visible_clear", "visible_far", "occluded_or_backside"],
        },
        "recommended_maneuver": {
            "type": "string",
            "enum": ["direct_approach", "reposition_opposite", "reposition_left_90", "reposition_right_90"],
        },
        "reasoning": {"type": "string"},
    },
    "required": [
        "target_type",
        "key_landmarks",
        "observed_side_description",
        "part_visibility",
        "recommended_maneuver",
        "reasoning",
    ],
}

FINAL_ASSESS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "target_type": {"type": "string"},
        "part_clearly_visible": {"type": "boolean"},
        "observed_evidence": {"type": "string"},
        "damaged_parts": {
            "type": "array",
            "items": {"type": "string"},
        },
        "reasoning": {"type": "string"},
        "damage_severity": {
            "type": "string",
            "enum": ["intact", "minor", "severe", "uncertain"],
        },
        "verdict": {
            "type": "string",
            "enum": ["confirmed", "ruled_out", "still_uncertain"],
        },
    },
    "required": [
        "target_type",
        "part_clearly_visible",
        "observed_evidence",
        "damaged_parts",
        "reasoning",
        "damage_severity",
        "verdict",
    ],
}

VIEWPOINT_SYSTEM_PROMPT = (
    "你是沿海渔港灾后无人机巡检的视角规划员。你会看到目标的远景整图和画幅中心自动放大裁剪图，\n"
    "任务要求复核目标的【指定部位】是否存在外观或结构损伤。\n"
    "请严格按步骤依据当前画面判断，严禁猜测被挡住的一面：\n"
    "1. key_landmarks（先找客观视觉地标）：\n"
    "   - 对于商铺/建筑：明确指出画面中是否看到了门面大门、大面积橱窗、招牌或遮阳雨棚。\n"
    "   - 对于渔船：先在中心放大图里找到挂在平船尾外侧的深蓝色/黑色舷外马达是在船体【左端】还是【右端】，尖形船头指向画面【左侧】还是【右侧】。\n"
    "2. observed_side_description（根据地标推导出当前面对哪一面）：\n"
    "   - 商铺：带门面大门、橱窗、招牌或雨棚的是正立面；只有普通墙面和普通窗户的是背面。\n"
    "   - 渔船几何铁律：船头朝左 + 尾马达在右 => 镜头正对着【左舷】；船头朝右 + 尾马达在左 => 镜头正对着【右舷】（此时左舷外船壳被船体和驾驶室遮挡）。\n"
    "3. part_visibility：\n"
    "   - visible_clear：指定部位正对镜头、无遮挡且已经非常近、细节清晰；\n"
    "   - visible_far：指定部位位于当前面对的这一侧且没有被主体挡住，但距离还较远，需要直接抵近拍清；\n"
    "   - occluded_or_backside：当前位于目标背面或另一侧（例如商铺背面，或任务要求左舷但当前镜头面对右舷），必须绕飞换位才能看到。\n"
    "4. recommended_maneuver：\n"
    "   - 若 part_visibility 为 visible_clear 或 visible_far，选 direct_approach；\n"
    "   - 若当前在建筑背面或船只对侧（180° 相反一侧），选 reposition_opposite；\n"
    "   - 若需向左/右绕飞 90° 才能转到指定侧面，分别选 reposition_left_90 或 reposition_right_90。\n"
    "5. 严格按指定 JSON Schema 输出简体中文。"
)

FINAL_ASSESS_SYSTEM_PROMPT = (
    "你是沿海渔港灾后无人机视觉定损员。你将收到围绕同一目标拍摄的 1 至 3 张图像，\n"
    "以及本次任务需要重点核查的【指定部位】说明。\n"
    "必须严格遵守“先客观观察描述、再列受损部位、最后下定级和结论”的顺序：\n"
    "1. 只依据给定图像作答，严禁臆测画面里看不清或被遮挡的部位。\n"
    "2. 首先判断 part_clearly_visible：全部给定图像中，是否至少有一张从正面/斜正面近距离清晰拍到了指定部位的细节。\n"
    "   - 如果所有图像都距离太远看不清细节，或者所有图像都在目标背面/对侧、被主体挡住了指定部位，part_clearly_visible 必须为 false，且后续 damage_severity 必须为 uncertain、verdict 必须为 still_uncertain、damaged_parts 为 []，不得凭背面或远景强行下结论！\n"
    "3. 接着必须先写 observed_evidence（先客观描述你实际看到的画面，不要急着下结论）：\n"
    "   - 建筑/商铺/办公楼：先描述墙面、招牌、遮阳雨棚是否平直连续（有无一端脱落、倾斜下垂或撕裂），屋顶檐口/转角是否平整（有无局部翘起或大面积掀翻破洞）；\n"
    "   - 船只：先描述船体姿态与船舷外壳、护栏、桅杆形态（有无局部凹陷、栏杆弯折或桅杆折弯；注意搁浅导致的整体侧倾本身不等于船壳凹陷）；\n"
    "   - 车辆：先描述车身是否正常直立、是否侧翻倒地，车顶、货厢与引擎盖轮廓是否平整（有无车顶压塌凹陷或局部变形）。\n"
    "4. 再根据 observed_evidence 依次填写 damaged_parts、reasoning，最后再定级：\n"
    "   - damaged_parts：列出确认受损的关键部位名称（如 [\"正立面右侧遮阳雨棚\"]、[\"车顶前段\"]；完好或待定时必须为 []）；\n"
    "   - reasoning：简述从观察到的视觉证据推导到最终定级的依据；\n"
    "   - damage_severity 与 verdict：\n"
    "     * intact（完好）+ ruled_out：关键部位与主体姿态正常完好（damaged_parts=[]）；\n"
    "     * minor（轻损）+ confirmed：局部外观或边缘非主体构件受损（如雨棚局部脱落倾斜、屋角微翘、船舷局部凹陷/弯栏、车顶局部压凹），主体未解体；\n"
    "     * severe（重损）+ confirmed：大面积或主体结构破坏或整体失稳（如屋顶成片掀翻/穿洞露梁、车辆整车侧翻、船体或主体严重解体变形）；\n"
    "     * uncertain（待定）+ still_uncertain：未拍清或被遮挡（damaged_parts=[]）。\n"
    "5. 严格按指定 JSON Schema 字段顺序输出简体中文。"
)

AIRPORT_VIEWPOINT_SYSTEM_PROMPT = (
    "你是机场灾后无人机巡检的视角规划员。请用整图与中心放大图辨认飞机机翼、垂尾、起落架，"
    "或机库屋顶和大门、塔台柱体。从可辨认的地标说明观察侧，判断指定部位清晰、过远或被遮挡。"
    "可见时选 direct_approach，对侧遮挡选 reposition_opposite，侧向遮挡选相应的 90 度换位。"
    "只依据可见证据，按 JSON Schema 输出简体中文。"
)

AIRPORT_FINAL_ASSESS_SYSTEM_PROMPT = (
    "你是机场灾后无人机视觉定损员。按先描述证据、后列部位、最后定级的顺序复核指定部位。"
    "检查飞机机翼、垂尾、起落架的结构连续性，机库屋顶和大门是否掀落变形，以及塔台柱体是否剥落。"
    "确认目标完好无损时，damage_severity 为 intact、verdict 为 ruled_out、damaged_parts 为空；"
    "确认局部或主体存在损伤时，verdict 为 confirmed、damage_severity 为 minor 或 severe；"
    "如果没有清晰近景，part_clearly_visible 为 false，verdict 为 still_uncertain，damage_severity 为 uncertain，"
    "damaged_parts 为空。只依据眼前可见的损伤证据，按 JSON Schema 输出简体中文。"
)


def infer_scene_name(cfg: dict[str, Any]) -> str:
    if cfg.get("scene_name"):
        return str(cfg["scene_name"])
    for key in ("scene_config", "mission_name"):
        name = str(cfg.get(key, "")).lower()
        if "airport" in name:
            return "Airport"
        if "harbor" in name:
            return "CoastalHarbor"
    return "CoastalHarbor"


def _scene_label(scene_name: str) -> str:
    return {"airport": "机场", "coastalharbor": "海港"}.get(scene_name.lower(), scene_name)


def _make_center_crop(image_path: Path) -> Path:
    """Create a ground-truth-free center crop (middle 44%x53%) so VLMs can inspect fine details."""
    crop_path = image_path.with_name(image_path.stem + "_centercrop.jpg")
    if crop_path.exists():
        return crop_path
    img = cv2.imread(str(image_path))
    if img is None:
        return image_path
    h, w = img.shape[:2]
    crop = img[int(h * 0.25) : int(h * 0.78), int(w * 0.28) : int(w * 0.72)]
    cv2.imwrite(str(crop_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return crop_path


class TemplateViewpointPlanner:
    """Onboard standalone viewpoint planner using frozen DINOv2 spatial correlation (zero VLM/server).

    Compares a given part reference template kernel against the live center-cropped image in both
    original and horizontally-flipped orientations:
    - Low absolute spatial correlation (`orig < min_spatial_score`) indicates a different face
      (e.g. building backside without awning/signage).
    - Vanishing orientation advantage (`orig - flip < min_flip_margin`) indicates a mirrored
      opposite flank (e.g. starboard vs port side of a symmetric vessel).
    Note: Default thresholds (0.58 / 0.012) were calibrated on the 4-target harbor pilot set and
    should be verified before deploying to unseen target categories.
    """

    def __init__(
        self,
        matcher: SharedDinoMatcher,
        *,
        min_spatial_score: float = 0.57,
        min_flip_margin: float = 0.0,
        scales: tuple[float, ...] = (0.35, 0.45, 0.55, 0.70, 0.85),
    ) -> None:
        self.matcher = matcher
        self.min_spatial_score = float(min_spatial_score)
        self.min_flip_margin = float(min_flip_margin)
        self.scales = scales
        self._kernel_cache: dict[tuple[str, tuple[float, ...]], tuple[Any, Any]] = {}

    def _encode_grid(self, rgb: np.ndarray) -> Any:
        import torch.nn.functional as F

        z = self.matcher._encode(np.ascontiguousarray(rgb)[None], bs=1)[0].to(self.matcher.device)
        z = F.normalize((z - self.matcher.zm) / self.matcher.zs, dim=-1)
        g = self.matcher.grid
        return z.reshape(g, g, -1).permute(2, 0, 1).unsqueeze(0)

    def _get_kernels(self, template_path: Path, roi: list[float]) -> tuple[Any, Any]:
        import torch

        key = (str(template_path), tuple(float(v) for v in roi))
        if key not in self._kernel_cache:
            bgr = cv2.imread(str(template_path))
            if bgr is None:
                raise FileNotFoundError(f"Standalone reference template not found: {template_path}")
            rgb = np.ascontiguousarray(bgr[:, :, ::-1])
            zt = self._encode_grid(rgb)
            g = self.matcher.grid
            x0, y0, x1, y1 = [int(round(float(v) * g)) for v in roi]
            x0, x1 = max(0, min(g - 2, x0)), max(x0 + 2, min(g, x1))
            y0, y1 = max(0, min(g - 2, y0)), max(y0 + 2, min(g, y1))
            k_orig = zt[:, :, y0:y1, x0:x1]
            k_flip = torch.flip(k_orig, dims=[3])
            self._kernel_cache[key] = (k_orig, k_flip)
        return self._kernel_cache[key]

    def _max_corr(self, kernel: Any, zs: Any) -> float:
        import torch.nn.functional as F

        best = -1.0
        for scale in self.scales:
            kh = max(2, int(round(kernel.shape[2] * scale)))
            kw = max(2, int(round(kernel.shape[3] * scale)))
            if kh > zs.shape[2] or kw > zs.shape[3]:
                continue
            k_s = F.normalize(F.interpolate(kernel, size=(kh, kw), mode="bilinear", align_corners=False), dim=1)
            sc = float((F.conv2d(zs, k_s) / (kh * kw)).max().item())
            if sc > best:
                best = sc
        return best

    def plan_viewpoint(
        self,
        *,
        template_path: Path,
        template_roi: list[float],
        image_path: Path,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        k_orig, k_flip = self._get_kernels(template_path, template_roi)
        crop_path = _make_center_crop(image_path)
        bgr = cv2.imread(str(crop_path))
        if bgr is None:
            raise FileNotFoundError(f"Query image not found: {crop_path}")
        zs = self._encode_grid(np.ascontiguousarray(bgr[:, :, ::-1]))
        sc_orig = self._max_corr(k_orig, zs)
        sc_flip = self._max_corr(k_flip, zs)
        margin = sc_orig - sc_flip
        occluded = bool((sc_orig < self.min_spatial_score) or (margin < self.min_flip_margin))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "latency_ms": round(latency_ms, 1),
            "result": {
                "planner": "template_spatial_dino",
                "spatial_score_orig": round(sc_orig, 4),
                "spatial_score_flip": round(sc_flip, 4),
                "orientation_margin": round(margin, 4),
                "part_visibility": "occluded_or_backside" if occluded else "visible_far",
                "recommended_maneuver": "reposition_opposite" if occluded else "direct_approach",
                "reasoning": (
                    f"orig={sc_orig:.4f}, flip={sc_flip:.4f}, margin={margin:+.4f} "
                    f"(thresholds: orig>={self.min_spatial_score}, margin>={self.min_flip_margin})"
                ),
            },
        }


class HarborPartVLM:
    """Thin VLM wrapper for Task 1 viewpoint planning and final damage assessment."""

    def __init__(
        self,
        *,
        backend: str = "ollama",
        model_name: str = "qwen3.5:9b",
        ollama_url: str = "http://127.0.0.1:11434",
        ssh_host: str | None = DEFAULT_SSH_HOST,
        ssh_key: str | None = DEFAULT_SSH_KEY,
        think: bool = False,
        temperature: float = 0.1,
        scene_name: str = "CoastalHarbor",
        lora_worker: Any | None = None,
        input_mode: str = "both",
    ) -> None:
        self.backend = backend
        self.scene_name = scene_name
        self.model_name = {"none": "none", "mock": "mock", "lora": "Qwen3.5-9B + 12.1 LoRA"}.get(backend, model_name)
        if input_mode not in LORA_INPUT_MODES:
            raise ValueError(f"Unknown LoRA input mode: {input_mode}")
        self.input_mode = input_mode
        self._lora_worker = lora_worker
        self._owns_lora_worker = False
        self._ssh_host, self._ssh_key = ssh_host, ssh_key
        self._client: OllamaVLMClient | None = None
        if backend in ("ollama", "lora"):
            # Active viewpoint planning still uses the Ollama planning prompt.
            self._client = OllamaVLMClient(
                model_name=model_name,
                base_url=ollama_url,
                ssh_host=ssh_host or None,
                ssh_key=ssh_key if ssh_host else None,
                think=think,
                temperature=temperature,
                timeout_s=110.0,
            )

    def _borrow_lora_worker(self, lora_worker: Any) -> None:
        if self._owns_lora_worker and self._lora_worker is not lora_worker:
            self.close()
        self._lora_worker = lora_worker
        self._owns_lora_worker = False

    def close(self) -> None:
        worker, self._lora_worker = self._lora_worker, None
        owned, self._owns_lora_worker = self._owns_lora_worker, False
        if owned and worker is not None:
            worker.close()

    def _assess_lora(
        self, images: list[VLMImage], round1_crop: Path | None, target_class_hint: str,
    ) -> VLMResponse:
        if not images:
            raise ValueError("LoRA assessment requires at least one observation")
        paths = [image.image_path for image in images]
        if self.input_mode == "close_only":
            paths = paths[-1:]
        elif self.input_mode in ("both_crop", "multiscale_vote"):
            r1 = round1_crop if round1_crop is not None and round1_crop.is_file() else paths[0]
            overviews = [image.image_path for image in images[1:-1] if image.view_type == MIDNEAR_VIEW_TYPE]
            paths = [r1, *overviews, paths[-1]] if len(paths) > 1 else [r1]
        if self._lora_worker is None:
            self._lora_worker = RemoteGDINOLoraWorker(self._ssh_host or DEFAULT_SSH_HOST, self._ssh_key)
            self._owns_lora_worker = True
        if self.input_mode == "multiscale_vote":
            unique_paths: list[Path] = []
            seen_str: set[str] = set()
            for p in paths:
                key = str(p.resolve())
                if key not in seen_str:
                    seen_str.add(key)
                    unique_paths.append(p)
            votes: list[dict[str, Any]] = []
            total_ms = 0.0
            for p in unique_paths:
                item = self._lora_worker.assess_images([p])
                total_ms += float(item.lora_ms)
                votes.append({
                    "image_path": str(p),
                    "lora_level": item.lora_level,
                    "lora_damage_level_zh": item.lora_damage_level_zh,
                    "lora_basis": item.lora_basis,
                    "lora_raw_output": item.lora_raw_output,
                    "lora_ms": round(float(item.lora_ms), 1),
                })
            valid_ords = sorted(_LORA_ORDINAL[v["lora_level"]] for v in votes if v["lora_level"] in _LORA_ORDINAL)
            voted_level = _LORA_ORDINAL_INV[valid_ords[len(valid_ords) // 2]] if valid_ords else None
            rep = next((v for v in reversed(votes) if v["lora_level"] == voted_level), votes[-1])
            verdict, severity = LORA_VERDICTS.get(voted_level, ("still_uncertain", "uncertain"))
            vote_summary = " | ".join(f"{Path(v['image_path']).name}:{v['lora_level']}" for v in votes)
            result = {
                "target_type": target_class_hint,
                "part_clearly_visible": voted_level in LORA_VERDICTS,
                "verdict": verdict,
                "damage_severity": severity,
                "damaged_parts": [],
                "observed_evidence": rep["lora_basis"],
                "reasoning": f"[multiscale_vote {vote_summary} -> {voted_level}] {rep['lora_basis']}",
                "lora_level": voted_level,
                "lora_damage_level_zh": _LORA_ZH.get(voted_level, rep["lora_damage_level_zh"]),
                "lora_basis": rep["lora_basis"],
                "lora_raw_output": rep["lora_raw_output"],
                "input_mode": self.input_mode,
                "image_paths": [str(path) for path in unique_paths],
                "multiscale_votes": votes,
            }
            return VLMResponse(result, json.dumps(votes, ensure_ascii=False), self.model_name, total_ms)
        assessment = self._lora_worker.assess_images(paths)
        verdict, severity = LORA_VERDICTS.get(assessment.lora_level, ("still_uncertain", "uncertain"))
        result = {
            "target_type": target_class_hint,
            "part_clearly_visible": assessment.lora_level in LORA_VERDICTS,
            "verdict": verdict,
            "damage_severity": severity,
            "damaged_parts": [],  # The LoRA basis prompt returns evidence in free text.
            "observed_evidence": assessment.lora_basis,
            "reasoning": assessment.lora_basis,
            "lora_level": assessment.lora_level,
            "lora_damage_level_zh": assessment.lora_damage_level_zh,
            "lora_basis": assessment.lora_basis,
            "lora_raw_output": assessment.lora_raw_output,
            "input_mode": self.input_mode,
            "image_paths": [str(path) for path in paths],
        }
        return VLMResponse(result, assessment.lora_raw_output, self.model_name, assessment.lora_ms)

    def plan_viewpoint(
        self,
        *,
        neutral_id: str,
        target_class_hint: str,
        focus_part_request: str,
        image: VLMImage,
        attempt_index: int = 1,
    ) -> VLMResponse:
        user_prompt = (
            f"目标编号：{neutral_id}\n"
            f"目标类别提示：{target_class_hint}\n"
            f"指定核查部位：{focus_part_request}\n"
            f"当前为第 {attempt_index} 次视角观察（图像编号={image.image_id}，视角={image.view_type}）。\n"
            "请判断指定核查部位在当前画面中是否可见、是否被目标自身遮挡，并决定是直接抵近还是绕飞换位。"
        )
        if self.backend == "none":
            t0 = time.perf_counter()
            res = {
                "target_type": target_class_hint,
                "key_landmarks": "none",
                "observed_side_description": "Standalone mode without VLM planner.",
                "part_visibility": "visible_far",
                "recommended_maneuver": "direct_approach",
                "reasoning": "Skipped remote VLM planning (--vlm none).",
            }
            return VLMResponse(res, json.dumps(res, ensure_ascii=False), "none", (time.perf_counter() - t0) * 1000.0)
        if self._client is None:
            t0 = time.perf_counter()
            res = {
                "target_type": target_class_hint,
                "key_landmarks": "Mock landmarks",
                "observed_side_description": f"Mock 观测 {image.image_id}",
                "part_visibility": "occluded_or_backside" if "occluded" in image.view_type else "visible_far",
                "recommended_maneuver": "reposition_opposite" if "occluded" in image.view_type else "direct_approach",
                "reasoning": "Mock VLM deterministic decision.",
            }
            return VLMResponse(res, json.dumps(res, ensure_ascii=False), "mock", (time.perf_counter() - t0) * 1000.0)
        crop_img = VLMImage(
            image_id=f"{image.image_id}-CROP",
            view_type="画幅中心自动放大图",
            image_path=_make_center_crop(image.image_path),
        )
        parsed, raw_http, latency_ms = self._client._call_chat(
            AIRPORT_VIEWPOINT_SYSTEM_PROMPT if self.scene_name.lower() == "airport" else VIEWPOINT_SYSTEM_PROMPT,
            user_prompt + "\n（已附上整图与画幅中心自动放大图两张图，请重点看中心放大图分辨地标。）",
            [image, crop_img],
            VIEWPOINT_PLAN_SCHEMA,
        )
        vis = str(parsed.get("part_visibility", "visible_far")).strip()
        if vis not in {"visible_clear", "visible_far", "occluded_or_backside"}:
            vis = "visible_far"
        maneuver = str(parsed.get("recommended_maneuver", "direct_approach")).strip()
        if maneuver not in {"direct_approach", "reposition_opposite", "reposition_left_90", "reposition_right_90"}:
            maneuver = "reposition_opposite" if vis == "occluded_or_backside" else "direct_approach"
        if vis in {"visible_clear", "visible_far"} and maneuver != "direct_approach":
            maneuver = "direct_approach"
        cleaned = {
            "target_type": str(parsed.get("target_type", target_class_hint)).strip() or target_class_hint,
            "key_landmarks": str(parsed.get("key_landmarks", "")).strip(),
            "observed_side_description": str(parsed.get("observed_side_description", "")).strip(),
            "part_visibility": vis,
            "recommended_maneuver": maneuver,
            "reasoning": str(parsed.get("reasoning", "")).strip(),
        }
        return VLMResponse(cleaned, raw_http, self._client.model_name, latency_ms)

    def assess_damage(
        self,
        *,
        neutral_id: str,
        target_class_hint: str,
        focus_part_request: str,
        images: list[VLMImage],
        condition_label: str,
        round1_crop: Path | None = None,
    ) -> VLMResponse:
        if self.backend == "lora":
            return self._assess_lora(images, round1_crop, target_class_hint)
        lines = [
            f"目标编号：{neutral_id}",
            f"目标类别提示：{target_class_hint}",
            f"指定核查部位：{focus_part_request}",
            f"共提供 {len(images)} 张图像（按采集先后顺序）：",
        ]
        for idx, img in enumerate(images, start=1):
            lines.append(f"- 图{idx}：图像编号={img.image_id}，阶段={img.view_type}")
        lines.append("请先判断是否已清晰拍到指定核查部位，再给出最终定损结论。")
        user_prompt = "\n".join(lines)
        if self.backend == "none":
            t0 = time.perf_counter()
            res = {
                "target_type": target_class_hint,
                "part_clearly_visible": len(images) > 1,
                "verdict": "skipped_standalone",
                "damage_severity": "uncertain",
                "damaged_parts": [],
                "observed_evidence": "Standalone onboard execution mode (no remote VLM assessment).",
                "reasoning": "Skipped remote VLM assessment (--vlm none).",
            }
            return VLMResponse(res, json.dumps(res, ensure_ascii=False), "none", (time.perf_counter() - t0) * 1000.0)
        if self._client is None:
            t0 = time.perf_counter()
            res = {
                "target_type": target_class_hint,
                "part_clearly_visible": len(images) > 1,
                "verdict": "still_uncertain" if len(images) == 1 else "confirmed",
                "damage_severity": "uncertain" if len(images) == 1 else "minor",
                "damaged_parts": [] if len(images) == 1 else [focus_part_request[:24]],
                "observed_evidence": f"Mock assessment for {condition_label}",
                "reasoning": "Mock VLM deterministic assessment.",
            }
            return VLMResponse(res, json.dumps(res, ensure_ascii=False), "mock", (time.perf_counter() - t0) * 1000.0)
        # Attach a ground-truth-free center crop of the final (closest) image fairly for all conditions
        last_img = images[-1]
        crop_img = VLMImage(
            image_id=f"{last_img.image_id}-CROP",
            view_type="末帧画幅中心自动放大图",
            image_path=_make_center_crop(last_img.image_path),
        )
        send_imgs = [*images, crop_img]
        user_prompt += f"\n- 图{len(send_imgs)}：图像编号={crop_img.image_id}，阶段={crop_img.view_type}"
        parsed, raw_http, latency_ms = self._client._call_chat(
            AIRPORT_FINAL_ASSESS_SYSTEM_PROMPT if self.scene_name.lower() == "airport" else FINAL_ASSESS_SYSTEM_PROMPT,
            user_prompt, send_imgs, FINAL_ASSESS_SCHEMA,
        )
        clearly_visible = bool(parsed.get("part_clearly_visible", False))
        verdict = str(parsed.get("verdict", "still_uncertain")).strip()
        if verdict not in {"confirmed", "ruled_out", "still_uncertain"}:
            verdict = "still_uncertain"
        if not clearly_visible:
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
        cleaned = {
            "target_type": str(parsed.get("target_type", target_class_hint)).strip() or target_class_hint,
            "part_clearly_visible": clearly_visible,
            "verdict": verdict,
            "damage_severity": sev,
            "damaged_parts": parts,
            "observed_evidence": str(parsed.get("observed_evidence", "")).strip(),
            "reasoning": str(parsed.get("reasoning", "")).strip(),
        }
        return VLMResponse(cleaned, raw_http, self.model_name, latency_ms)


# ---------------------------------------------------------------------------
# Pure geometry helpers (independent scoring + ground-truth-free orbit planner)
# ---------------------------------------------------------------------------

def quat_wxyz_to_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    q = np.array([w, x, y, z], dtype=float)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def camera_rot_from_yaw_pitch(yaw_rad: float, pitch_deg: float) -> np.ndarray:
    """Build world-NED-from-camera-SIM rotation matrix for level drone at yaw + camera pitch."""
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    p = math.radians(pitch_deg)
    cp, sp = math.cos(p), math.sin(p)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    return rz @ ry


def ue_to_ned(pt_ue: list[float] | np.ndarray) -> np.ndarray:
    return np.array([float(pt_ue[0]), float(pt_ue[1]), -float(pt_ue[2])], dtype=float)


@lru_cache(maxsize=128)
def _read_surface_samples(path: Path) -> dict[str, Any]:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in ("removed", "added") if key in archive}
    opener = gzip.open if path.name.endswith(".json.gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _damage_surface_support(samples, cam_pos, cam_rot, depth, rgb_wh, focal):
    removed = np.asarray(samples.get("removed", []), dtype=float).reshape(-1, 3)
    added = np.asarray(samples.get("added", []), dtype=float).reshape(-1, 3)
    points = np.concatenate((removed, added))
    if len(points) < 12 or not np.isfinite(points).all():
        return None

    camera = (points * [1, 1, -1] - cam_pos) @ cam_rot
    forward = camera[:, 0] > 0.25
    size = np.asarray(rgb_wh)
    uv = camera[forward, 1:] / camera[forward, :1] * focal / size + 0.5
    in_frame = np.all((uv >= 0.0) & (uv < 1.0), axis=1)
    projected = np.flatnonzero(forward)[in_frame]
    support = {"in_frame_fraction": len(projected) / len(points), "supported_fraction": 0.0,
               "supported_depth_pixels": 0}
    if depth is None:
        return support

    x, y = (uv[in_frame] * depth.shape[::-1]).astype(int).T
    measured = depth[y, x]
    gap = measured - np.linalg.norm(camera[projected], axis=1)
    # Added skin must match the measured surface. Removed skin can open onto a
    # local recess, but a foreground return still occludes either kind of sample.
    recess_m = float(np.clip(0.45 * np.linalg.norm(np.ptp(points, axis=0)), 1.2, 6.0))
    max_gap = np.where(projected < len(removed), recess_m, 0.8)
    matched = np.isfinite(measured) & (measured > 0.2) & (measured < 500.0) & (gap >= -0.8) & (gap <= max_gap)
    support["supported_fraction"] = np.count_nonzero(matched) / len(points)
    support["supported_depth_pixels"] = int(np.unique(y[matched] * depth.shape[1] + x[matched]).size)
    return support


def evaluate_capture_geometry(
    *,
    cam_pos_ned: list[float] | np.ndarray,
    cam_rot: np.ndarray,
    depth_arr: np.ndarray | None,
    evaluation_gt: dict[str, Any],
    scoring_cfg: dict[str, Any],
    rgb_wh: tuple[int, int] = (1920, 1080),
    fov_deg: float = 90.0,
) -> dict[str, Any]:
    """Independent post-hoc geometric evaluation of whether a capture clearly sees the designated part.

    Reports the legacy center/normal check and the calibrated result. When an
    FBX difference supplies surface samples, calibrated visibility uses their
    projected depth support. Both scores use the same center framing, distance
    and nominal resolution limits.
    """
    center_depth_m = None
    d = None
    if depth_arr is not None:
        d = np.asarray(depth_arr, dtype=np.float32)
        if d.ndim == 3:
            d = d[..., 0]
        dh, dw = d.shape[:2]
        patch = d[max(0, dh // 2 - 12):dh // 2 + 12, max(0, dw // 2 - 12):dw // 2 + 12]
        valid = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 500.0)]
        if valid.size:
            center_depth_m = float(np.median(valid))
    if not evaluation_gt.get("part_scoring_available", True):
        return {
            "in_front": None, "in_frame": None, "front_facing": None, "depth_occluded": None,
            "part_visible": False, "part_clear": False, "part_scoring_available": False,
            "closeup_part_clear": False,
            "legacy_part_visible": False, "legacy_part_clear": False,
            "part_visibility_method": None, "damage_surface_support": None,
            "dist_to_part_m": None, "planar_depth_to_part_m": None, "measured_part_depth_m": None,
            "depth_occlusion_gap_m": None, "center_depth_m": center_depth_m, "view_angle_deg": None,
            "part_pixel_uv": None, "part_span_px": None,
        }

    w, h = int(rgb_wh[0]), int(rgb_wh[1])
    fx = (w / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    fy = fx
    cx0, cy0 = w / 2.0, h / 2.0

    cam_p = np.asarray(cam_pos_ned, dtype=float)
    part_p = ue_to_ned(evaluation_gt["part_center_ue_m"])
    n_ue = np.asarray(evaluation_gt["part_normal_ue"], dtype=float)
    part_n_ned = np.array([n_ue[0], n_ue[1], -n_ue[2]], dtype=float)
    part_n_ned /= max(float(np.linalg.norm(part_n_ned)), 1e-9)
    part_radius_m = float(evaluation_gt["part_radius_m"])

    v_ned = part_p - cam_p
    dist_3d = float(np.linalg.norm(v_ned))
    v_cam = cam_rot.T @ v_ned  # SIM camera frame: +X forward, +Y right, +Z down
    planar_depth = float(v_cam[0])

    # Angle between vector from part toward camera and outward part normal
    part_to_cam = (-v_ned) / max(dist_3d, 1e-9)
    cos_ang = float(np.clip(np.dot(part_to_cam, part_n_ned), -1.0, 1.0))
    view_angle_deg = math.degrees(math.acos(cos_ang))

    margin = float(scoring_cfg.get("part_in_frame_margin", 0.04))
    max_ang = float(scoring_cfg.get("part_max_view_angle_deg", 75.0))
    occ_tol = float(scoring_cfg.get("part_depth_occlusion_tol_m", 2.5))
    clear_max_d = float(scoring_cfg.get("part_clear_max_dist_m", 15.0))
    clear_min_px = float(scoring_cfg.get("part_clear_min_span_px", 100.0))

    in_front = planar_depth > 0.25
    if in_front:
        u = fx * (float(v_cam[1]) / planar_depth) + cx0
        v = fy * (float(v_cam[2]) / planar_depth) + cy0
        u_norm = u / w
        v_norm = v / h
        in_frame = (margin <= u_norm <= 1.0 - margin) and (margin <= v_norm <= 1.0 - margin)
        span_px = 2.0 * part_radius_m * fx / planar_depth
    else:
        u = v = u_norm = v_norm = None
        in_frame = False
        span_px = 0.0

    measured_part_depth = None
    depth_occlusion_gap = None
    depth_occluded = False
    if depth_arr is not None:
        if in_frame and u_norm is not None and v_norm is not None:
            du = int(np.clip(round(u_norm * dw), 2, dw - 3))
            dv = int(np.clip(round(v_norm * dh), 2, dh - 3))
            patch = d[dv - 2 : dv + 3, du - 2 : du + 3]
            valid = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 500.0)]
            if valid.size:
                measured_part_depth = float(np.median(valid))
                depth_occlusion_gap = dist_3d - measured_part_depth
                depth_occluded = bool(depth_occlusion_gap > occ_tol)

    front_facing = view_angle_deg <= max_ang
    legacy_part_visible = bool(in_frame and front_facing and not depth_occluded)
    clear_range_and_span = dist_3d <= clear_max_d and span_px >= clear_min_px
    samples = evaluation_gt.get("part_surface_samples_ue_m")
    if samples is None and evaluation_gt.get("part_surface_samples_file"):
        samples = _read_surface_samples(project_path(evaluation_gt["part_surface_samples_file"]))
    support = _damage_surface_support(samples, cam_p, cam_rot, d, (w, h), fx) if samples is not None else None
    part_visible = legacy_part_visible
    method = "legacy_center_normal"
    closeup_in_range = in_front and in_frame and min(dist_3d, planar_depth) <= float(scoring_cfg.get("closeup_max_dist_m", 5.5))
    if support is not None:
        method = "projected_damage_surfaces"
        part_visible = bool(in_frame and support["in_frame_fraction"] >= 0.90
                            and support["supported_fraction"] >= 0.32 and support["supported_depth_pixels"] >= 12)
        closeup_part_clear = bool(
            closeup_in_range
            and support["in_frame_fraction"] >= float(scoring_cfg.get("closeup_min_in_frame_fraction", 0.50))
            and support["supported_fraction"] >= float(scoring_cfg.get("closeup_min_supported_fraction", 0.32))
            and support["supported_depth_pixels"] >= int(scoring_cfg.get("closeup_min_supported_pixels", 50))
        )
    else:
        closeup_part_clear = bool(
            closeup_in_range and not depth_occluded and span_px >= clear_min_px
            and view_angle_deg <= float(scoring_cfg.get("closeup_legacy_max_view_angle_deg", 105.0))
        )

    return {
        "in_front": in_front,
        "in_frame": in_frame,
        "front_facing": front_facing,
        "depth_occluded": depth_occluded,
        "part_visible": part_visible,
        "part_clear": bool(part_visible and clear_range_and_span),
        "closeup_part_clear": closeup_part_clear,
        "legacy_part_visible": legacy_part_visible,
        "legacy_part_clear": bool(legacy_part_visible and clear_range_and_span),
        "part_visibility_method": method,
        "damage_surface_support": support,
        "part_scoring_available": True,
        "dist_to_part_m": round(dist_3d, 3),
        "planar_depth_to_part_m": round(planar_depth, 3),
        "measured_part_depth_m": round(measured_part_depth, 3) if measured_part_depth is not None else None,
        "depth_occlusion_gap_m": round(depth_occlusion_gap, 3) if depth_occlusion_gap is not None else None,
        "center_depth_m": round(center_depth_m, 3) if center_depth_m is not None else None,
        "view_angle_deg": round(view_angle_deg, 2),
        "part_pixel_uv": [round(float(u), 1), round(float(v), 1)] if u is not None and v is not None else None,
        "part_span_px": round(float(span_px), 1),
    }


def estimate_target_center_from_depth(
    *,
    drone_pos_ned: list[float] | np.ndarray,
    drone_yaw_rad: float,
    camera_pitch_deg: float,
    depth_arr: np.ndarray,
    min_radius_m: float = 15.0,
    max_radius_m: float = 28.0,
    depth_center_offset_m: float = 0.0,
    roi: list[float] | tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, float]:
    """Estimate target horizontal center purely from drone pose + foreground depth patch (no GT!)."""
    d = np.asarray(depth_arr, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    dh, dw = d.shape[:2]
    if roi is not None and len(roi) == 4:
        x0 = max(0, min(dw - 2, int(round(float(roi[0]) * dw))))
        y0 = max(0, min(dh - 2, int(round(float(roi[1]) * dh))))
        x1 = max(x0 + 2, min(dw, int(round(float(roi[2]) * dw))))
        y1 = max(y0 + 2, min(dh, int(round(float(roi[3]) * dh))))
        patch = d[y0:y1, x0:x1]
    else:
        # Sample central 24% patch where the target sits in Round-1 framing
        patch = d[int(dh * 0.38) : int(dh * 0.62), int(dw * 0.38) : int(dw * 0.62)]
    valid = patch[np.isfinite(patch) & (patch > 2.0) & (patch < 120.0)]
    if valid.size >= 10:
        # Use 25th percentile to lock onto foreground structure rather than distant ground behind it
        slant_d = float(np.percentile(valid, 25))
    else:
        slant_d = 22.0
    horiz_r = slant_d * math.cos(math.radians(abs(camera_pitch_deg))) + float(depth_center_offset_m)
    horiz_r = float(np.clip(horiz_r, min_radius_m, max_radius_m))
    pos = np.asarray(drone_pos_ned, dtype=float)
    center_ne = np.array(
        [pos[0] + horiz_r * math.cos(drone_yaw_rad), pos[1] + horiz_r * math.sin(drone_yaw_rad)],
        dtype=float,
    )
    return center_ne, horiz_r


def plan_orbit_waypoints(
    *,
    drone_pos_ned: list[float] | np.ndarray,
    center_ne: np.ndarray,
    radius_m: float,
    delta_angle_deg: float,
    orbit_alt_m: float,
    final_alt_m: float,
    num_arc_steps: int = 3,
) -> list[dict[str, Any]]:
    """Generate smooth collision-safe arc waypoints around an estimated target center."""
    pos = np.asarray(drone_pos_ned, dtype=float)
    start_angle = math.atan2(pos[1] - float(center_ne[1]), pos[0] - float(center_ne[0]))
    orbit_z = -float(orbit_alt_m)
    final_z = -float(final_alt_m)
    waypoints: list[dict[str, Any]] = []
    # Step 1: climb to safe orbit altitude if currently lower
    if pos[2] > orbit_z + 0.5:
        yaw_in = math.atan2(float(center_ne[1]) - pos[1], float(center_ne[0]) - pos[0])
        waypoints.append({"position_ned": [float(pos[0]), float(pos[1]), orbit_z], "yaw_rad": yaw_in})
    # Step 2: arc around center_ne
    for i in range(1, num_arc_steps + 1):
        ang = start_angle + math.radians(delta_angle_deg) * (i / num_arc_steps)
        wn = float(center_ne[0]) + radius_m * math.cos(ang)
        we = float(center_ne[1]) + radius_m * math.sin(ang)
        wz = final_z if i == num_arc_steps else orbit_z
        yaw_in = math.atan2(float(center_ne[1]) - we, float(center_ne[0]) - wn)
        waypoints.append({"position_ned": [wn, we, wz], "yaw_rad": yaw_in})
    return waypoints


def _binary_damage_gt(damage_gt: str) -> str:
    return {"D0": "intact", "D1": "damaged", "D2": "damaged"}.get(damage_gt, damage_gt)


_SEVERITY_ORD = {"D0": 0, "D1": 1, "D2": 2}
_SCENE_CATALOG_FILES = {
    "CoastalHarbor": "data/metadata/scene_targets/coastal_harbor.json",
    "Airport": "data/metadata/scene_targets/airport.json",
}


def _load_scene_severity_map(scene_name: str) -> dict[str, str]:
    rel = _SCENE_CATALOG_FILES.get(scene_name)
    if not rel:
        return {}
    path = project_path(rel)
    if not path.is_file():
        return {}
    try:
        rows = json.loads(path.read_text(encoding="utf-8")).get("targets", [])
    except (OSError, ValueError):
        return {}
    out: dict[str, str] = {}
    for row in rows:
        tid = row.get("target_id")
        sev = row.get("severity")
        if tid and sev in _SEVERITY_ORD:
            out[str(tid)] = str(sev)
    return out


def _normalize_severity_level(value: Any) -> str | None:
    if value in _SEVERITY_ORD:
        return str(value)
    return {"intact": "D0", "minor": "D1", "severe": "D2"}.get(str(value or "").strip())


def _severity_ground_truth(target: dict[str, Any], catalog_severity: dict[str, str] | None = None) -> str | None:
    gt = target["evaluation_gt"]
    damage_gt = gt["damage_gt"]
    if _binary_damage_gt(damage_gt) == "intact":
        return "D0"
    for value in (damage_gt, gt.get("severity_gt"), gt.get("severity"), target.get("severity_gt"), target.get("severity")):
        if value in ("D1", "D2"):
            return value
        if value in ("minor", "severe"):
            return "D1" if value == "minor" else "D2"
    if catalog_severity:
        cat_sev = catalog_severity.get(str(target.get("target_id", "")))
        if cat_sev in _SEVERITY_ORD:
            return cat_sev
    return None


def score_verdict_correct(verdict: str, damage_gt: str) -> bool:
    binary_gt = _binary_damage_gt(damage_gt)
    if binary_gt == "damaged":
        return verdict == "confirmed"
    if binary_gt == "intact":
        return verdict == "ruled_out"
    return False


# ---------------------------------------------------------------------------
# ProjectAirSim execution helpers
# ---------------------------------------------------------------------------

DEFAULT_CUDA_CAPTURE_INTERVAL_S = 0.0667  # 15 Hz for GPU DINOv2 over WSL gateway
DEFAULT_CPU_CAPTURE_INTERVAL_S = 0.2      # 5 Hz throttle only when DINOv2 runs on CPU


def _load_runtime_scene(
    scene_path: Path,
    enable_depth_stream: bool = True,
    *,
    record_video: bool = False,
    dino_device: str = "cuda",
    capture_interval_s: float | None = None,
) -> dict[str, Any]:
    scene = commentjson.loads(scene_path.read_text(encoding="utf-8"))
    min_interval = (
        DEFAULT_CPU_CAPTURE_INTERVAL_S
        if str(dino_device).lower().startswith("cpu")
        else DEFAULT_CUDA_CAPTURE_INTERVAL_S
    )
    for actor in scene.get("actors", []):
        rc = actor.get("robot-config")
        if isinstance(rc, str):
            rc_path = scene_path.parent / rc
            if not rc_path.is_file():
                rc_path = SIMULATION_DIR / rc
            rc = commentjson.loads(rc_path.read_text(encoding="utf-8"))
            actor["robot-config"] = rc
        if isinstance(rc, dict) and enable_depth_stream:
            for sensor in rc.get("sensors", []):
                if sensor.get("id") == "FrontCamera":
                    if capture_interval_s is not None:
                        sensor["capture-interval"] = float(capture_interval_s)
                    elif not record_video:
                        sensor["capture-interval"] = max(
                            min_interval, sensor.get("capture-interval", min_interval)
                        )
                    for cap in sensor.get("capture-settings", []):
                        if cap.get("image-type") == 2:
                            cap["streaming-enabled"] = True
    return scene


_load_harbor_runtime_scene = _load_runtime_scene


def _pitch_to_quat(pitch_deg: float) -> dict[str, float]:
    half = math.radians(pitch_deg) / 2.0
    return {"w": math.cos(half), "x": 0.0, "y": math.sin(half), "z": 0.0}


def _camera_pose(pitch_deg: float, x: float = 0.0, y: float = 0.0, z: float = 0.3) -> dict[str, Any]:
    return {
        "translation": {"x": x, "y": y, "z": z},
        "rotation": _pitch_to_quat(pitch_deg),
        "frame_id": "DEFAULT_FRAME",
    }


async def _await_task(task_coro: Any, timeout_s: float = 45.0) -> Any:
    res: list[Any] = []
    task = await task_coro(lambda v: res.append(v))
    await asyncio.wait_for(task, timeout=timeout_s)
    return res[0] if res else None


async def _stage_drone_at_start(
    drone: Any,
    position_ned: list[float],
    yaw_deg: float,
    camera_pitch_deg: float,
    transit_alt_m: float = 80.0,
    *,
    precise: bool = False,
) -> dict[str, Any]:
    """Safely move drone to an episode start pose via elevated transit, then stabilize hover."""
    from projectairsim.types import Pose, Quaternion, Vector3

    if hasattr(drone, "cancel_last_task"):
        try:
            drone.cancel_last_task()
        except Exception:
            pass
    try:
        await _await_task(lambda cb: drone.hover_async(callback=cb), timeout_s=5.0)
    except Exception:
        pass

    yaw_rad = math.radians(yaw_deg)
    rot = Quaternion({"w": math.cos(yaw_rad / 2.0), "x": 0.0, "y": 0.0, "z": math.sin(yaw_rad / 2.0)})
    cur = drone.get_ground_truth_kinematics()["pose"]["position"]

    for xy in ((float(cur["x"]), float(cur["y"])), (float(position_ned[0]), float(position_ned[1]))):
        elev = Pose(
            {
                "translation": Vector3({"x": xy[0], "y": xy[1], "z": -float(transit_alt_m)}),
                "rotation": rot,
                "frame_id": "DEFAULT_ID",
            }
        )
        if not drone.set_pose(elev, reset_kinematics=True):
            raise RuntimeError(f"Elevated transit pose rejected at {xy}")
        await asyncio.sleep(0.8)

    start_pose = Pose(
        {
            "translation": Vector3(
                {"x": float(position_ned[0]), "y": float(position_ned[1]), "z": float(position_ned[2])}
            ),
            "rotation": rot,
            "frame_id": "DEFAULT_ID",
        }
    )
    if not drone.set_pose(start_pose, reset_kinematics=True):
        raise RuntimeError(f"Start pose rejected at {position_ned}")
    await asyncio.sleep(0.6)

    # Stabilize SimpleFlight controller at the exact start position & yaw
    drone.enable_api_control()
    drone.arm()
    try:
        await _await_task(
            lambda cb: drone.move_to_position_async(
                float(position_ned[0]), float(position_ned[1]), float(position_ned[2]), 2.5, timeout_sec=12.0, callback=cb
            ),
            timeout_s=18.0,
        )
    except Exception:
        pass
    try:
        await _await_task(lambda cb: drone.rotate_to_yaw_async(yaw_rad, timeout_sec=10.0, callback=cb), timeout_s=15.0)
    except Exception:
        pass
    try:
        await _await_task(lambda cb: drone.hover_async(callback=cb), timeout_s=10.0)
    except Exception:
        pass
    drone.set_camera_pose("FrontCamera", _camera_pose(camera_pitch_deg))
    await asyncio.sleep(0.9)
    if precise:
        expected = {"position_ned_m": position_ned, "yaw_deg": yaw_deg, "position_tolerance_m": 0.25,
                    "yaw_tolerance_deg": 0.6, "speed_tolerance_mps": 0.12, "tilt_tolerance_deg": 0.8}
        deadline = time.monotonic() + 36.0
        stable = 0
        while time.monotonic() < deadline:
            check = start_state_check(drone.get_ground_truth_kinematics(), expected)
            stable = stable + 1 if check["passed"] else 0
            if stable >= 4:
                return {"position_ned": check["position_ned_m"], "yaw_deg": check["yaw_deg"], "start_state": check}
            velocity = np.clip(0.6 * (np.asarray(position_ned) - check["position_ned_m"]), -0.6, 0.6)
            task = await drone.move_by_velocity_async(*velocity.tolist(), duration=0.22, yaw=yaw_rad, yaw_is_rate=False)
            await asyncio.wait_for(task, timeout=4.0)
        raise RuntimeError(f"Start pose did not settle: {check}")
    kin = drone.get_ground_truth_kinematics()
    return {
        "position_ned": [
            round(float(kin["pose"]["position"]["x"]), 3),
            round(float(kin["pose"]["position"]["y"]), 3),
            round(float(kin["pose"]["position"]["z"]), 3),
        ],
        "yaw_deg": round(yaw_deg, 2),
    }


def _capture_rgbd(
    drone: Any,
    camera_id: str,
    save_stem: Path,
    timeout_s: float = 25.0,
    *,
    require_usable: bool = True,
) -> dict[str, Any]:
    """Capture one synchronized RGB + Depth frame via RPC, saving JPG + NPZ and exact camera extrinsics."""
    from capture.collect_part_views import decode_rpc_depth

    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            frames = drone.get_images(camera_id, [0, 2])
        except RuntimeError as exc:
            last_err = exc
            time.sleep(0.3)
            continue
        rgb, info = decode_image(frames[0])
        depth = decode_rpc_depth(frames[2]).astype(np.float32)
        if depth.ndim == 3:
            depth = depth[..., 0]
        if require_usable:
            valid = np.isfinite(depth) & (depth > 0.2) & (depth < 500.0)
            if rgb.std() < 2.0 or valid.mean() < 0.2:
                time.sleep(0.3)
                continue

        return _save_rgbd_capture(
            save_stem, rgb=rgb, depth_arr=depth, rgb_msg=frames[0],
            kin_pose=drone.get_ground_truth_kinematics()["pose"], encoding=info.get("encoding"),
            time_stamp_rgb=int(frames[0].get("time_stamp", 0)), time_stamp_depth=int(frames[2].get("time_stamp", 0)),
        )
    raise RuntimeError(f"Failed to capture RGB-D within {timeout_s}s: {last_err}")


def _save_rgbd_capture(
    save_stem: Path, *, rgb: np.ndarray, depth_arr: np.ndarray, rgb_msg: dict[str, Any],
    kin_pose: dict[str, Any], encoding: str | None, time_stamp_rgb: int, time_stamp_depth: int,
) -> dict[str, Any]:
    # The frame's world-frame extrinsics include the camera mount and drone attitude at exposure.
    cam_pos = [float(rgb_msg["pos_" + k]) for k in ("x", "y", "z")]
    cam_q = [float(rgb_msg["rot_" + k]) for k in ("w", "x", "y", "z")]
    dpos = kin_pose["position"]
    dori = kin_pose["orientation"]
    drone_yaw = math.atan2(
        2.0 * (float(dori["w"]) * float(dori["z"]) + float(dori["x"]) * float(dori["y"])),
        1.0 - 2.0 * (float(dori["y"]) ** 2 + float(dori["z"]) ** 2),
    )

    save_stem.parent.mkdir(parents=True, exist_ok=True)
    jpg_path = save_stem.with_suffix(".jpg")
    npz_path = save_stem.with_suffix(".npz")
    if not cv2.imwrite(str(jpg_path), rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
        raise OSError(f"Failed to write {jpg_path}")
    np.savez_compressed(npz_path, depth_m=depth_arr.astype(np.float16))
    return {
        "jpg_path": str(jpg_path),
        "npz_path": str(npz_path),
        "rgb_shape": list(rgb.shape),
        "depth_shape": list(depth_arr.shape),
        "time_stamp_rgb": time_stamp_rgb,
        "time_stamp_depth": time_stamp_depth,
        "cam_pos_ned": [round(x, 3) for x in cam_pos],
        "cam_rot_wxyz": [round(x, 5) for x in cam_q],
        "cam_rot_matrix": quat_wxyz_to_rot(*cam_q),
        "drone_pos_ned": [round(float(dpos[k]), 3) for k in ("x", "y", "z")],
        "drone_yaw_rad": drone_yaw,
        "depth_arr": depth_arr,
        "capture_quality": evaluate_capture_quality(depth_arr).to_dict(),
        "encoding": encoding,
    }


def _needs_sim_reset(
    cap: dict[str, Any],
    expected_pos_ned: list[float],
    *,
    max_cam_gap_m: float = 2.5,
    max_target_gap_m: float = 4.0,
    min_depth_m: float = 2.0,
) -> bool:
    depth = cap["capture_quality"]["metrics"].get("min_depth_m")
    return (
        math.dist(cap["drone_pos_ned"], cap["cam_pos_ned"]) > max_cam_gap_m
        or math.dist(cap["cam_pos_ned"], expected_pos_ned) > max_target_gap_m
        or (depth is not None and depth < min_depth_m)
    )


def _strip_runtime_arrays(cap: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cap.items() if k not in ("depth_arr", "cam_rot_matrix")}


def _load_frozen_round1(folder: Path) -> dict[str, Any]:
    cap = json.loads((folder / "capture.json").read_text(encoding="utf-8"))["capture"]
    return _load_capture_arrays(cap)


def _load_capture_arrays(cap: dict[str, Any]) -> dict[str, Any]:
    with np.load(cap["npz_path"], allow_pickle=False) as data:
        depth = data["depth_m"].astype(np.float32)
    return {**cap, "depth_arr": depth, "cam_rot_matrix": quat_wxyz_to_rot(*cap["cam_rot_wxyz"])}


def _verify_frozen_start(locked, live, whole_roi):
    """Check pose and RGB alignment before using a locked Round-1 frame directly."""
    from perception.inspection_template import pixel_box

    pos_delta = math.dist(locked["cam_pos_ned"], live["cam_pos_ned"])
    relative_rot = locked["cam_rot_matrix"].T @ live["cam_rot_matrix"]
    rot_delta = math.degrees(math.acos(np.clip((np.trace(relative_rot) - 1) / 2, -1, 1)))
    reference = cv2.imread(locked["jpg_path"], cv2.IMREAD_GRAYSCALE)
    current = cv2.imread(live["jpg_path"], cv2.IMREAD_GRAYSCALE)
    h, w = reference.shape
    x0, y0, x1, y1 = pixel_box(whole_roi, reference.shape)
    sx, sy = max(0, x0 - 36), max(0, y0 - 36)
    search = current[sy:min(h, y1 + 36), sx:min(w, x1 + 36)]
    response = cv2.matchTemplate(search, reference[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
    _, correlation, _, (x, y) = cv2.minMaxLoc(response)
    shift = [int(x + sx - x0), int(y + sy - y0)]
    return {"position_delta_m": pos_delta, "rotation_delta_deg": rot_delta, "whole_roi_shift_px": shift,
            "whole_roi_correlation": correlation, "template_mapping": "direct_locked_round1",
            "locked_roi_registration_residual_px": 0.0,
            "passed": pos_delta <= 0.4 and rot_delta <= 1.5 and max(map(abs, shift)) <= 28 and correlation >= 0.7}


def _roi_reference_depth(depth_arr, part_roi):
    if depth_arr is None:
        return None
    depth = crop_image(depth_arr, part_roi)
    valid = depth[np.isfinite(depth) & (depth > 0.2) & (depth < 500)]
    return round(float(np.quantile(valid, 0.35)), 3) if valid.size else None


def prepare_round1_template(cap, out_dir, legacy_roi, reference=None, *, capture_role="round1_far"):
    """Prepare an image-only servo input, persisting the selected part and provenance."""
    image_path = Path(cap["jpg_path"])
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"First capture image not found: {image_path}")
    reference_path = None
    selected_path = image_path
    source = "live_legacy_roi"
    registration = None
    part_roi, whole_roi = legacy_roi, None
    use_part_stage = False
    if reference is not None:
        reference_path = project_path(reference["image"])
        part_roi, whole_roi = reference["part_roi"], reference["whole_roi"]
        if reference.get("view") == "locked_round1" and reference_path == image_path.resolve():
            source = "live_locked_round1"
            registration = {"identity": True, "residual_px": 0.0}
        else:
            ref_rgb = cv2.imread(str(reference_path))
            if ref_rgb is None:
                raise FileNotFoundError(f"Inspection reference image not found: {reference_path}")
            registration_result = register_reference_rois(ref_rgb, image, part_roi, whole_roi)
            if registration_result is not None:
                part_roi, whole_roi, registration = registration_result
                source = "live_registered_reference"
            else:
                source = "historical_reference_registration_failed"
                selected_path = reference_path
        use_part_stage = reference["kind"] == "damage_part"

    if selected_path == image_path:
        files = write_inspection_template(out_dir, image, part_roi, whole_roi)
    else:
        files = write_inspection_template(out_dir, ref_rgb, part_roi, whole_roi)
        historical_overlay = out_dir / "reference_roi_overlay.jpg"
        Path(files["round1_roi_overlay"]).replace(historical_overlay)
        cv2.putText(image, "Reference could not be registered", (20, 38), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (40, 220, 255), 2, cv2.LINE_AA)
        overlay = out_dir / "round1_roi_overlay.jpg"
        if not cv2.imwrite(str(overlay), image):
            raise OSError(f"Failed to write {overlay}")
        files.update(round1_roi_overlay=str(overlay), reference_roi_overlay=str(historical_overlay))

    metadata = {
        **files, "source": source, "capture_role": capture_role, "live_image": str(image_path),
        "reference_image": str(reference_path) if reference_path else None,
        "reference_view": reference.get("view") if reference else None,
        "reference_kind": reference.get("kind") if reference else None,
        "template_image": str(selected_path), "part_roi": part_roi, "whole_roi": whole_roi,
        "registration": registration, "two_stage": use_part_stage,
    }
    servo_input = {"template_roi": whole_roi if whole_roi is not None else part_roi}
    if use_part_stage:
        ref_depth = reference.get("reference_depth_m")
        if selected_path == image_path:
            live_depth = _roi_reference_depth(cap.get("depth_arr"), part_roi)
            if live_depth is not None:
                ref_depth = live_depth
        metadata["reference_depth_m"] = ref_depth
        servo_input["part_tracking"] = {
            "part_roi": part_roi, "template_source": source, "damage_template": files["damage_template"],
            "reference_depth_m": ref_depth,
        }
    (out_dir / "template_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return selected_path, servo_input, metadata


def _fallback_whole_roi_around_part(part_roi: list[float]) -> list[float]:
    px0, py0, px1, py1 = part_roi
    cx, cy = (px0 + px1) * 0.5, (py0 + py1) * 0.5
    half_w = min(0.45, max(0.20, (px1 - px0) * 2.5)) * 0.5
    half_h = min(0.45, max(0.20, (py1 - py0) * 2.5)) * 0.5
    return [
        round(max(0.0, cx - half_w), 6),
        round(max(0.0, cy - half_h), 6),
        round(min(1.0, cx + half_w), 6),
        round(min(1.0, cy + half_h), 6),
    ]


def prepare_selected_template(cap, out_dir, selector, *, target_id, capture_role="round1_far",
                              detect_only: bool = False, is_road: bool = False):
    """Build servo inputs from the selected live RGB and its measured depth."""
    image_path = Path(cap["jpg_path"])
    select = selector.detect_whole if detect_only else selector.select
    crop_options = {"is_road": True} if is_road else {}
    spec = select(image_path, out_dir, target_id=target_id, role=capture_role, **crop_options)
    raw_whole_roi = list(spec.whole_target_roi_norm)
    part_roi = None
    if not detect_only and spec.has_suspected_damage and spec.damage_roi_norm:
        part_roi = list(spec.damage_roi_norm)
    if spec.crop_source == "center_fallback" and part_roi is not None:
        whole_roi = _fallback_whole_roi_around_part(part_roi)
        whole_roi_source = "refined_around_part_from_center_fallback"
    else:
        whole_roi = raw_whole_roi
        whole_roi_source = spec.crop_source
    part_cfg = None
    if part_roi is not None:
        part_cfg = {
            "part_roi": part_roi, "template_source": spec.roi_source,
            "damage_template": spec.damage_template_path,
            "reference_depth_m": _roi_reference_depth(cap.get("depth_arr"), part_roi),
        }
    metadata = {
        "source": spec.roi_source, "capture_role": capture_role, "live_image": str(image_path),
        "initial_assess_mode": "midrange" if detect_only else "far",
        "template_image": str(image_path), "whole_roi": whole_roi, "raw_whole_roi": raw_whole_roi,
        "whole_roi_source": whole_roi_source, "part_roi": part_roi,
        "two_stage": part_cfg is not None, "selector": asdict(spec),
        "damage_template": spec.damage_template_path, "round1_roi_overlay": spec.overlay_path,
        "reference_depth_m": part_cfg["reference_depth_m"] if part_cfg else None,
    }
    return image_path, {"template_roi": whole_roi, "part_tracking": part_cfg}, metadata


async def _prepare_selected_template_async(*args, **kwargs):
    work = asyncio.create_task(asyncio.to_thread(prepare_selected_template, *args, **kwargs))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        await asyncio.gather(work, return_exceptions=True)
        raise


def _midrange_reselect_options(selector, metadata, out_dir, target_id, depth_m, *,
                              stop_on_intact_d0: bool = False, is_road: bool = False):
    selected = metadata.get("selector", {})
    if selector is None or depth_m <= 0:
        return {}
    whole_roi = metadata.get("whole_roi")
    part_roi = metadata.get("part_roi")
    selection_status = selected.get("selection_status")
    suspect_tiny_ecc = bool(
        selection_status == "grounded"
        and whole_roi is not None
        and part_roi is not None
        and is_suspect_tiny_eccentric_part(whole_roi, part_roi)
    )
    if selection_status in ("intact_d0", "deferred_midrange"):
        trigger_reason = selection_status
    elif suspect_tiny_ecc:
        trigger_reason = "suspect_tiny_eccentric"
    else:
        return {}

    crop_options = {"is_road": True} if is_road else {}

    def reselect(info):
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = out_dir / "midrange_rgb.jpg"
        depth_path = out_dir / "midrange_depth.npy"
        if not cv2.imwrite(str(image_path), cv2.cvtColor(info["rgb"], cv2.COLOR_RGB2BGR)):
            raise OSError(f"Failed to write {image_path}")
        np.save(depth_path, info["depth_arr"])
        _, servo_input, provenance = prepare_selected_template(
            {"jpg_path": image_path, "depth_arr": info["depth_arr"]}, out_dir, selector,
            target_id=target_id, capture_role="midrange", **crop_options,
        )
        result = {
            **(servo_input["part_tracking"] or {}),
            "template_image": str(image_path), "whole_roi": servo_input["template_roi"],
            "lora_level": provenance["selector"]["lora_level"],
            "midrange_trigger_reason": trigger_reason,
            "selector": provenance["selector"], "depth_path": str(depth_path),
        }
        if stop_on_intact_d0 and provenance["selector"]["selection_status"] == "intact_d0":
            result.update(stop_servo=True, stop_reason="midrange_intact_d0", midrange_status="triggered_intact_stop")
        return result

    return {"midrange_reselect_cb": reselect, "midrange_reselect_depth_m": depth_m}


def _midnear_capture_options(save_stem: Path, stop_dist_m: float, depth_m: float) -> dict[str, Any]:
    if not depth_m > max(0.0, stop_dist_m + 1.2):
        return {}

    def capture(info: dict[str, Any]) -> dict[str, Any]:
        return _strip_runtime_arrays(_save_rgbd_capture(save_stem, **info))

    return {"midnear_capture_cb": capture, "midnear_capture_depth_m": depth_m}


def _part_capture_record(cap: dict[str, Any], geometry: dict[str, Any]) -> dict[str, Any]:
    record = _strip_runtime_arrays(cap)
    h, w = cap["rgb_shape"][:2]
    pixel = geometry["part_pixel_uv"]
    part_uv = (pixel[0] / w, pixel[1] / h) if pixel is not None else (
        (-1.0, -1.0) if geometry.get("part_scoring_available", True) else None
    )
    record["capture_quality"] = evaluate_capture_quality(
        cap["depth_arr"], part_uv_norm=part_uv,
        target_span_px=geometry["part_span_px"], view_angle_deg=geometry["view_angle_deg"],
    ).to_dict()
    return record


async def _fly_orbit_waypoints(
    drone: Any,
    waypoints: list[dict[str, Any]],
    speed_mps: float,
    camera_pitch_deg: float,
    deadline_mono: float,
) -> bool:
    for wp in waypoints:
        rem = deadline_mono - time.monotonic()
        if rem <= 5.0:
            return False
        wn, we, wz = wp["position_ned"]
        yaw_rad = float(wp["yaw_rad"])
        try:
            await _await_task(
                lambda cb, n=wn, e=we, z=wz, t=min(25.0, rem): drone.move_to_position_async(
                    n, e, z, float(speed_mps), timeout_sec=t, callback=cb
                ),
                timeout_s=min(30.0, rem + 3.0),
            )
        except Exception:
            pass
        rem = deadline_mono - time.monotonic()
        if rem <= 3.0:
            return False
        try:
            await _await_task(
                lambda cb, y=yaw_rad, t=min(12.0, rem): drone.rotate_to_yaw_async(y, timeout_sec=t, callback=cb),
                timeout_s=min(15.0, rem + 2.0),
            )
        except Exception:
            pass
    try:
        await _await_task(lambda cb: drone.hover_async(callback=cb), timeout_s=10.0)
    except Exception:
        pass
    drone.set_camera_pose("FrontCamera", _camera_pose(camera_pitch_deg))
    await asyncio.sleep(0.8)
    return True


def _build_starts_collage(items: list[tuple[str, Path]], out_path: Path) -> None:
    tiles = []
    for label, p in items:
        img = cv2.imread(str(p))
        if img is None:
            continue
        tile = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (640, 36), (20, 20, 20), -1)
        cv2.putText(tile, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return
    cols = 2
    rows = int(math.ceil(len(tiles) / cols))
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((360, 640, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)])
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ---------------------------------------------------------------------------
# Summary aggregation & Markdown report generation
# ---------------------------------------------------------------------------

def summarize_trials(trials: list[dict[str, Any]], target_stop_dist_m: float = 6.0) -> dict[str, Any]:
    """Aggregate metrics split by viewpoint regime (`direct`, `occluded`, `all`) and condition."""
    summary: dict[str, Any] = {}
    conditions = sorted({t["condition"] for t in trials}, key=lambda c: (c != "inspect", c))
    for regime in ("direct", "occluded", "all"):
        summary[regime] = {}
        for cond in conditions:
            sub = [
                t
                for t in trials
                if t["condition"] == cond and (regime == "all" or t["view_regime"] == regime)
            ]
            n = len(sub)
            if n == 0:
                continue
            scored = [t for t in sub if t.get("part_scoring_available", True)]
            by_method = {}
            def _trial_method(trial_row: dict[str, Any]) -> str | None:
                m = trial_row.get("part_visibility_method")
                if m:
                    return str(m)
                for cap in reversed(trial_row.get("captures") or ()):
                    cm = (cap.get("geometry") or {}).get("part_visibility_method")
                    if cm:
                        return str(cm)
                return None

            for method in ("projected_damage_surfaces", "legacy_center_normal"):
                group = [t for t in scored if _trial_method(t) == method]
                if not group:
                    continue
                clear = sum(bool(t["best_part_clear"]) for t in group)
                closeup = sum(bool(t.get("best_closeup_part_clear")) for t in group)
                by_method[method] = {
                    "count": len(group),
                    "part_clear_count": clear,
                    "part_clear_rate": round(clear / len(group), 4),
                    "closeup_part_clear_count": closeup,
                    "closeup_part_clear_rate": round(closeup / len(group), 4),
                }
            clear_cnt = sum(1 for t in scored if t["best_part_clear"])
            closeup_clear_cnt = sum(1 for t in scored if t.get("best_closeup_part_clear", False))
            completed_cnt = sum(1 for t in sub if t.get("approach_completed", False))
            vis_cnt = sum(1 for t in scored if t["best_part_visible"])
            legacy_clear_cnt = sum(t.get("best_legacy_part_clear", t["best_part_clear"]) for t in scored)
            legacy_vis_cnt = sum(t.get("best_legacy_part_visible", t["best_part_visible"]) for t in scored)
            corr_cnt = sum(1 for t in sub if t["verdict_correct"])
            fp_cnt = sum(1 for t in sub if _binary_damage_gt(t["damage_gt"]) == "intact" and t["verdict"] == "confirmed")
            fn_cnt = sum(1 for t in sub if _binary_damage_gt(t["damage_gt"]) == "damaged" and t["verdict"] == "ruled_out")
            unc_cnt = sum(1 for t in sub if t["verdict"] == "still_uncertain")
            col_cnt = sum(int(t.get("collisions", 0)) for t in sub)
            stop_errs = [
                float(t["stop_dist_err_m"])
                if t.get("stop_dist_err_m") is not None
                else abs(float(t["final_depth_m"]) - target_stop_dist_m)
                for t in sub
                if t.get("servo_stop_reason") != "midrange_intact_d0"
                and (t.get("stop_dist_err_m") is not None or t.get("final_depth_m") is not None)
            ]
            part_dists = [float(t["best_dist_to_part_m"]) for t in sub if t.get("best_dist_to_part_m") is not None]
            final_dists = [float(t["final_dist_to_part_m"]) for t in sub if t.get("final_dist_to_part_m") is not None]
            summary[regime][cond] = {
                "n_trials": n,
                "n_unique_targets": len({t["target_id"] for t in sub}),
                "part_clear_count": clear_cnt,
                "part_scoring_denominator": len(scored),
                "part_scoring_by_method": by_method,
                "midrange_early_stop_count": sum(t.get("servo_stop_reason") == "midrange_intact_d0" for t in sub),
                "close_stop_count": len(stop_errs),
                "midrange_reselect_failed_count": sum(bool(t.get("midrange_reselect_failed")) for t in sub),
                "part_clear_rate": round(clear_cnt / len(scored), 4) if scored else None,
                "closeup_part_clear_count": closeup_clear_cnt,
                "closeup_part_clear_rate": round(closeup_clear_cnt / len(scored), 4) if scored else None,
                "approach_completed_count": completed_cnt,
                "approach_completed_rate": round(completed_cnt / n, 4),
                "part_visible_count": vis_cnt,
                "part_visible_rate": round(vis_cnt / len(scored), 4) if scored else None,
                "legacy_part_clear_count": legacy_clear_cnt,
                "legacy_part_clear_rate": round(legacy_clear_cnt / len(scored), 4) if scored else None,
                "legacy_part_visible_count": legacy_vis_cnt,
                "legacy_part_visible_rate": round(legacy_vis_cnt / len(scored), 4) if scored else None,
                "verdict_correct_count": corr_cnt,
                "verdict_accuracy": round(corr_cnt / n, 4),
                "false_positive_count": fp_cnt,
                "false_negative_count": fn_cnt,
                "uncertain_count": unc_cnt,
                "mean_stop_dist_err_m": round(float(np.mean(stop_errs)), 3) if stop_errs else None,
                "mean_best_dist_to_part_m": round(float(np.mean(part_dists)), 2) if part_dists else None,
                "mean_final_dist_to_part_m": round(float(np.mean(final_dists)), 2) if final_dists else None,
                "mean_flight_time_s": round(float(np.mean([t["flight_time_s"] for t in sub])), 2),
                "mean_captures": round(float(np.mean([t["num_captures"] for t in sub])), 2),
                "total_collisions": col_cnt,
            }
            severity_scores = [t["severity_correct"] for t in sub if t.get("severity_correct") is not None]
            if severity_scores:
                severity_correct = sum(severity_scores)
                abs_errs = []
                for t in sub:
                    if t.get("severity_correct") is None:
                        continue
                    if t.get("severity_mae") is not None:
                        abs_errs.append(float(t["severity_mae"]))
                        continue
                    gt_lvl = _normalize_severity_level(t.get("severity_gt"))
                    pred_lvl = _normalize_severity_level(
                        t.get("final_lora_level") if "final_lora_level" in t else t.get("damage_severity")
                    )
                    if gt_lvl is not None and pred_lvl is not None:
                        abs_errs.append(abs(_SEVERITY_ORD[pred_lvl] - _SEVERITY_ORD[gt_lvl]))
                summary[regime][cond].update(
                    severity_denominator=len(severity_scores),
                    severity_correct_count=severity_correct,
                    severity_accuracy=round(severity_correct / len(severity_scores), 4),
                    severity_mae=round(float(np.mean(abs_errs)), 4) if abs_errs else None,
                )
    return summary


def render_report_md(
    *,
    meta: dict[str, Any],
    summary: dict[str, Any],
    trials: list[dict[str, Any]],
) -> str:
    lines = [
        f"# {_scene_label(infer_scene_name(meta))}任务 1：指定部位抵近巡检与定损报告",
        "",
        f"- 生成时间：{meta['finished_at']}",
        f"- 仿真地址：`{meta['address']}` · VLM 模型：`{meta['vlm_model']}`（think={meta['think']}）",
        f"- 统一预算：时间上限 `{meta['budget']['max_duration_s']} s`，取图上限 `{meta['budget']['max_captures']} 张`，目标停距 `{meta['budget']['target_stop_dist_m']} m`",
        f"- 旧规则要求中心入画、法向夹角 ≤ {meta['scoring']['part_max_view_angle_deg']}°，且中心前景深度差 ≤ {meta['scoring']['part_depth_occlusion_tol_m']} m。"
        "校准规则有网格差样点时检查入画比例和逐点深度支持，缺少样点时沿用旧规则。"
        f"两项评分共用中心入画、距离 ≤ {meta['scoring']['part_clear_max_dist_m']} m 和等效跨度 ≥ {meta['scoring']['part_clear_min_span_px']} px。",
        "",
        "## 一、分工况巡检结果",
        "",
        "| 工况 | 条件 | 试验数(独立目标) | 旧规则拍清率 | 校准拍清率 | 二分类正确率 | D0/D1/D2 正确率 | 等级 MAE | 误报/漏报/存疑 | 平均停距误差(m) | 平均部位距(m) | 平均飞行耗时(s) | 平均取图(张) | 碰撞 | 特写拍清率 | 抵近完成率 | 平均末帧部位距(m) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    regime_cn = {"direct": "无遮挡(direct)", "occluded": "有遮挡(occluded)", "all": "全部合计(all)"}
    for regime, label in regime_cn.items():
        for cond, s in summary.get(regime, {}).items():
            se = f"{s['mean_stop_dist_err_m']:.2f}" if s["mean_stop_dist_err_m"] is not None else "—"
            clear_rate = f"{s['part_clear_rate']:.1%}" if s["part_clear_rate"] is not None else "—"
            legacy_rate = s.get("legacy_part_clear_rate", s["part_clear_rate"])
            legacy_rate_text = f"{legacy_rate:.1%}" if legacy_rate is not None else "—"
            scored_n = s.get("part_scoring_denominator", s["n_trials"])
            pd = f"{s['mean_best_dist_to_part_m']:.2f}" if s["mean_best_dist_to_part_m"] is not None else "—"
            final_dist = s.get("mean_final_dist_to_part_m")
            final_dist_text = f"{final_dist:.2f}" if final_dist is not None else "—"
            closeup_rate = s.get("closeup_part_clear_rate")
            closeup_text = f"{s['closeup_part_clear_count']}/{scored_n} ({closeup_rate:.1%})" if closeup_rate is not None else "—"
            completed_rate = s.get("approach_completed_rate")
            completed_text = (
                f"{s['approach_completed_count']}/{s['n_trials']} ({completed_rate:.1%})"
                if completed_rate is not None else "—"
            )
            severity_rate = (
                f"{s['severity_correct_count']}/{s['severity_denominator']} ({s['severity_accuracy']:.1%})"
                if s.get("severity_denominator") else "—"
            )
            mae = f"{s['severity_mae']:.3f}" if s.get("severity_mae") is not None else "—"
            lines.append(
                f"| {label} | {cond} | {s['n_trials']} ({s['n_unique_targets']}) "
                f"| {s.get('legacy_part_clear_count', s['part_clear_count'])}/{scored_n} ({legacy_rate_text}) "
                f"| {s['part_clear_count']}/{scored_n} ({clear_rate}) "
                f"| {s['verdict_correct_count']}/{s['n_trials']} ({s['verdict_accuracy']*100:.1f}%) "
                f"| {severity_rate} | {mae} "
                f"| {s['false_positive_count']}/{s['false_negative_count']}/{s['uncertain_count']} "
                f"| {se} | {pd} | {s['mean_flight_time_s']:.1f} | {s['mean_captures']:.2f} | {s['total_collisions']} |"
                f" {closeup_text} | {completed_text} | {final_dist_text} |"
            )
    has_severity = any(t.get("severity_gt") is not None for t in trials)
    lines.extend(
        [
            "",
            "## 二、逐次试验明细",
            "",
            "| 目标 | 真值 | 工况 | 条件 | 换位动作 | 伺服停机 | 旧规则拍清 | 校准拍清 | 最佳部位距(m) | 末帧深度(m) | VLM 终评 | 定损分级 | 受损关键部位 | 正确 | 耗时(s) | 张数 | 碰撞 |"
            + (" 等级真值 | 预测等级 | 等级正确 |" if has_severity else "")
            + " 特写拍清 | 抵近完成 | 末帧部位距(m) |",
            "|---|---|---|---|---|---|---|---:|---:|---|---|---|---|---:|---:|---:|---|"
            + ("---|---|---|" if has_severity else "") + "---|---|---:|",
        ]
    )
    sev_cn = {"intact": "完好", "minor": "轻损", "severe": "重损", "uncertain": "待定", "moderate": "轻损(旧)"}
    bool_cn = {True: "是", False: "否"}
    for t in trials:
        fd = f"{t['final_depth_m']:.2f}" if t.get("final_depth_m") is not None else "—"
        bd = f"{t['best_dist_to_part_m']:.2f}" if t.get("best_dist_to_part_m") is not None else "—"
        final_dist = t.get("final_dist_to_part_m")
        final_dist_text = f"{final_dist:.2f}" if final_dist is not None else "—"
        sev = sev_cn.get(str(t.get("damage_severity", "uncertain")), str(t.get("damage_severity", "—")))
        parts_list = t.get("damaged_parts") or (t.get("vlm_assessment", {}).get("result", {}).get("damaged_parts") or [])
        parts_str = "、".join(parts_list) if parts_list else "—"
        severity_columns = ""
        if has_severity:
            correct = {True: "✓", False: "✗"}.get(t.get("severity_correct"), "—")
            predicted = _normalize_severity_level(t.get("final_lora_level", t.get("damage_severity"))) or "—"
            severity_columns = f" {t.get('severity_gt') or '—'} | {predicted} | {correct} |"
        lines.append(
            f"| {t['target_id']} | {t['damage_gt']} | {t['view_regime']} | {t['condition']} "
            f"| {t.get('maneuver_taken', '—')} | {t.get('servo_stop_reason', '—')} "
            f"| {'是' if t.get('best_legacy_part_clear', t['best_part_clear']) else '否'} "
            f"| {'是' if t['best_part_clear'] else '否'} | {bd} | {fd} "
            f"| `{t['verdict']}` | {sev} | {parts_str} | {'✓' if t['verdict_correct'] else '✗'} "
            f"| {t['flight_time_s']:.1f} | {t['num_captures']} | {t['collisions']} |{severity_columns}"
            f" {bool_cn.get(t.get('best_closeup_part_clear'), '—')} | {bool_cn.get(t.get('approach_completed'), '—')} | {final_dist_text} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main async workflow
# ---------------------------------------------------------------------------

async def run_verify_starts(
    *,
    cfg: dict[str, Any],
    address: str,
    out_dir: Path,
    selected_targets: set[str] | None = None,
    selected_views: set[str] | None = None,
) -> dict[str, Any]:
    from projectairsim import Drone, ProjectAirSimClient, World

    out_dir.mkdir(parents=True, exist_ok=True)
    configure_client_log(out_dir)
    scene_path = project_path(cfg["scene_config"])
    runtime_scene = _load_runtime_scene(scene_path, enable_depth_stream=False)
    (out_dir / "runtime-scene.json").write_text(json.dumps(runtime_scene, indent=2), encoding="utf-8")

    client = ProjectAirSimClient(address)
    results: list[dict[str, Any]] = []
    collage_items: list[tuple[str, Path]] = []
    try:
        client.connect()
        client.socket_services.recv_timeout = 60000
        world = World.__new__(World)
        world.client = client
        world.sim_instance_idx = -1
        world.load_scene(runtime_scene, delay_after_load_sec=2)
        drone = Drone(client, world, cfg["drone_id"])
        drone.enable_api_control()
        drone.arm()
        try:
            await _await_task(lambda cb: drone.takeoff_async(timeout_sec=20, callback=cb), timeout_s=28.0)
        except Exception:
            pass

        for tgt in cfg["targets"]:
            tid = tgt["target_id"]
            if selected_targets and tid not in selected_targets:
                continue
            for vname, scfg in tgt["starts"].items():
                if selected_views and vname not in selected_views:
                    continue
                print(f"[verify-starts] Staging {tid} / {vname} ...", flush=True)
                staged = await _stage_drone_at_start(
                    drone, scfg["position_ned"], scfg["yaw_deg"], scfg["camera_pitch_deg"]
                )
                cap = _capture_rgbd(drone, cfg["camera_id"], out_dir / "starts" / f"{tid}_{vname}")
                geom = evaluate_capture_geometry(
                    cam_pos_ned=cap["cam_pos_ned"],
                    cam_rot=cap["cam_rot_matrix"],
                    depth_arr=cap["depth_arr"],
                    evaluation_gt=tgt["evaluation_gt"],
                    scoring_cfg=cfg["scoring"],
                    rgb_wh=tuple(cfg["rgb_resolution"]),
                    fov_deg=float(cfg["camera_fov_deg"]),
                )
                row = {
                    "target_id": tid,
                    "view_regime": vname,
                    "damage_gt": tgt["evaluation_gt"]["damage_gt"],
                    "staged": staged,
                    "capture": _part_capture_record(cap, geom),
                    "geometry": geom,
                }
                results.append(row)
                tag = f"{tid} [{vname}] vis={geom['part_visible']} ang={geom['view_angle_deg']}d d={geom['dist_to_part_m']}m"
                collage_items.append((tag, Path(cap["jpg_path"])))
                print(f"  -> {tag} occ={geom['depth_occluded']} uv={geom['part_pixel_uv']}", flush=True)
    finally:
        client.disconnect()

    _build_starts_collage(collage_items, out_dir / "starts_grid.jpg")
    report = {"checked_at": datetime.now().isoformat(), "address": address, "starts": results}
    (out_dir / "starts_check.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


async def run_benchmark(
    *,
    cfg: dict[str, Any],
    address: str,
    out_dir: Path,
    vlm: HarborPartVLM,
    think: bool,
    planner_mode: str = "vlm",
    template_dir: Path | None = None,
    selected_targets: set[str] | None = None,
    selected_views: set[str] | None = None,
    reuse_starts_dir: Path | None = None,
    record_video: bool = False,
    controller: str = "baseline_p",
    cbf_overrides: dict[str, Any] | None = None,
    wind_ned_mps: tuple[float, float, float] = (0.0, 0.0, 0.0),
    wind_profile: str = "constant",
    wind_gust_amp_mps: float = 0.0,
    wind_gust_period_s: float = 10.0,
    dino_device: str = "auto",
    dino_weights: Path = DEFAULT_DINO_WEIGHTS,
    dino_stats_episode: Path = DEFAULT_STATS_EPISODE,
    frozen_round1_dir: Path | None = None,
    roi_source: str = "preset",
    template_overrides: Path | None = None,
    selector_ssh_host: str = DEFAULT_SSH_HOST,
    selector_ssh_key: str = DEFAULT_SSH_KEY,
    selector_model: str = DEFAULT_SELECTOR_MODEL,
    midrange_reselect_depth_m: float = 30.0,
    initial_assess_mode: str = "far",
    stop_dist_m: float | None = None,
    span_aware_stop: bool | None = None,
    min_alt_m: float | None = None,
    enable_delay_compensation: bool = False,
) -> dict[str, Any]:
    if initial_assess_mode == "midrange" and not midrange_reselect_depth_m > 0:
        raise ValueError("--initial-assess-mode midrange requires --midrange-reselect-depth-m > 0")
    if stop_dist_m is not None and (not math.isfinite(stop_dist_m) or stop_dist_m <= 0):
        raise ValueError("--stop-dist-m must be finite and positive")
    if min_alt_m is not None and (not math.isfinite(min_alt_m) or min_alt_m < 0):
        raise ValueError("--min-alt-m must be finite and non-negative")
    from projectairsim import Drone, ProjectAirSimClient, World

    out_dir.mkdir(parents=True, exist_ok=True)
    configure_client_log(out_dir)
    scene_path = project_path(cfg["scene_config"])
    scene_name = infer_scene_name(cfg)
    vlm.scene_name = scene_name

    detect_round1_only = roi_source == "lora_27b" and initial_assess_mode == "midrange"
    budget = cfg["budget"]
    scoring = cfg["scoring"]
    servo_defaults = cfg["servo_defaults"]
    max_duration_s = float(budget["max_duration_s"])
    max_captures = int(budget["max_captures"])
    budget_stop_dist_m = float(budget["target_stop_dist_m"])

    print(f"Loading shared DINOv2 ViT-S/14 matcher (device={dino_device})...", flush=True)
    matcher = SharedDinoMatcher(device=None if dino_device == "auto" else dino_device,
                                weights_path=dino_weights, stats_episode=dino_stats_episode)
    print(f"DINOv2 ready on device={matcher.device}", flush=True)
    tmpl_planner = TemplateViewpointPlanner(matcher) if planner_mode == "template" else None

    runtime_scene = _load_runtime_scene(
        scene_path,
        enable_depth_stream=True,
        record_video=record_video,
        dino_device=str(matcher.device),
    )
    (out_dir / "runtime-scene.json").write_text(json.dumps(runtime_scene, indent=2), encoding="utf-8")

    client = ProjectAirSimClient(address)
    drone_id = cfg["drone_id"]
    collision_flags: dict[str, int] = {drone_id: 0}
    trials: list[dict[str, Any]] = []
    servo_overrides: dict[str, dict[str, Any]] = {}
    collage_items: list[tuple[str, Path]] = []
    wind_driver: NativeWindDriver | None = None
    wind_samples: list[dict[str, Any]] = []
    pending_reset = False
    sim_reset_count = 0

    def _on_col(_t: str, _m: dict[str, Any]) -> None:
        collision_flags[drone_id] += 1

    async def _reset_drone_session() -> Drone:
        nonlocal wind_driver, pending_reset, sim_reset_count
        if wind_driver is not None:
            await wind_driver.stop()
            wind_samples.extend(wind_driver.samples)
            sim_reset_count += 1
            print(f"  [Sim reset {sim_reset_count}] Reloading scene", flush=True)
        world.load_scene(runtime_scene, delay_after_load_sec=2)
        wind_driver = NativeWindDriver(
            world,
            base_ned_mps=wind_ned_mps,
            profile=wind_profile,
            gust_amp_mps=wind_gust_amp_mps,
            gust_period_s=wind_gust_period_s,
        )
        wind_driver.start()

        new_drone = Drone(client, world, drone_id)
        if "collision_info" in new_drone.robot_info:
            client.subscribe(new_drone.robot_info["collision_info"], _on_col)
        new_drone.enable_api_control()
        new_drone.arm()
        await _await_task(lambda cb: new_drone.takeoff_async(timeout_sec=20, callback=cb), timeout_s=28.0)
        pending_reset = False
        return new_drone

    selector = None
    if roi_source == "lora_27b":
        selector = DamageTemplateSelector(
            RemoteGDINOLoraWorker(selector_ssh_host, selector_ssh_key),
            OllamaReferringGrounder(selector_ssh_host, selector_ssh_key, selector_model),
            overrides=load_overrides(template_overrides),
        )
    try:
        if vlm.backend == "lora" and selector is not None:
            vlm._borrow_lora_worker(selector.assessor)
        client.connect()
        client.socket_services.recv_timeout = 60000
        client.socket_topics.recv_buffer_size = 24
        world = World.__new__(World)
        world.client = client
        world.sim_instance_idx = -1
        drone = await _reset_drone_session()

        scene_severity_map = _load_scene_severity_map(scene_name)
        for tgt in cfg["targets"]:
            tid = tgt["target_id"]
            if selected_targets and tid not in selected_targets:
                continue
            eval_gt = tgt["evaluation_gt"]
            severity_gt = _severity_ground_truth(tgt, scene_severity_map)
            tgt_stop_dist = float(tgt.get("stop_dist_m", budget_stop_dist_m) if stop_dist_m is None else stop_dist_m)
            enable_span_stop = span_aware_stop
            if enable_span_stop is None:
                enable_span_stop = (
                    tgt_stop_dist > 5.0 or tgt.get("enable_span_aware_stop_dist") is True
                    or servo_defaults.get("enable_span_aware_stop_dist") is True
                )
            midnear_depth_m = float(tgt.get("midnear_capture_depth_m", servo_defaults.get(
                "midnear_capture_depth_m", 10.0 if tgt_stop_dist <= 5.5 else 0.0,
            )))
            for vname, scfg in tgt["starts"].items():
                if selected_views and vname not in selected_views:
                    continue

                ep_start = time.monotonic()
                ep_dir = out_dir / "captures" / tid / vname
                ep_dir.mkdir(parents=True, exist_ok=True)
                use_precise_start = frozen_round1_dir is not None or selector is not None
                print(f"\n================ {tid} / {vname} ================", flush=True)
                if pending_reset:
                    drone = await _reset_drone_session()
                try:
                    staged = await _stage_drone_at_start(
                        drone, scfg["position_ned"], scfg["yaw_deg"], scfg["camera_pitch_deg"],
                        precise=use_precise_start,
                    )
                except RuntimeError:
                    if not use_precise_start:
                        raise
                    drone = await _reset_drone_session()
                    staged = await _stage_drone_at_start(
                        drone, scfg["position_ned"], scfg["yaw_deg"], scfg["camera_pitch_deg"],
                        precise=use_precise_start,
                    )

                if frozen_round1_dir is not None:
                    frozen_view = frozen_round1_dir / tid / vname
                    r1_cap = _load_frozen_round1(frozen_view if frozen_view.is_dir() else frozen_view.parent)
                else:
                    r1_stem = ep_dir / "round1_far"
                    try:
                        r1_cap = _capture_rgbd(drone, cfg["camera_id"], r1_stem)
                    except RuntimeError:
                        if not use_precise_start:
                            raise
                        r1_cap = None
                    if r1_cap is None or _needs_sim_reset(r1_cap, scfg["position_ned"]):
                        drone = await _reset_drone_session()
                        staged = await _stage_drone_at_start(
                            drone, scfg["position_ned"], scfg["yaw_deg"], scfg["camera_pitch_deg"],
                            precise=use_precise_start,
                        )
                        r1_cap = _capture_rgbd(drone, cfg["camera_id"], r1_stem)
                r1_geom = evaluate_capture_geometry(
                    cam_pos_ned=r1_cap["cam_pos_ned"],
                    cam_rot=r1_cap["cam_rot_matrix"],
                    depth_arr=r1_cap["depth_arr"],
                    evaluation_gt=eval_gt,
                    scoring_cfg=scoring,
                    rgb_wh=tuple(cfg["rgb_resolution"]),
                    fov_deg=float(cfg["camera_fov_deg"]),
                )
                r1_img = VLMImage(image_id=f"{tgt['neutral_id']}-R1", view_type="首轮远景斜俯视", image_path=Path(r1_cap["jpg_path"]))
                print(
                    f"[Round-1] vis={r1_geom['part_visible']} clear={r1_geom['part_clear']} "
                    f"dist={r1_geom['dist_to_part_m']}m ang={r1_geom['view_angle_deg']}deg occ={r1_geom['depth_occluded']}",
                    flush=True,
                )

                legacy_roi = None
                reference = tgt.get("inspection_reference")
                if selector is None:
                    legacy_roi = tgt.get("template_roi", servo_defaults["template_roi"])
                    template_path, template_input, template_metadata = prepare_round1_template(
                        r1_cap, ep_dir, legacy_roi, reference)
                    if frozen_round1_dir is not None and template_metadata["source"] != "live_locked_round1":
                        raise ValueError(f"{tid}: frozen start requires a template on the exact locked Round-1 image")
                else:
                    template_path, template_input, template_metadata = await _prepare_selected_template_async(
                        r1_cap, ep_dir / "selector_round1", selector,
                        target_id=tid, detect_only=detect_round1_only,
                    )

                if frozen_round1_dir is not None:
                    live_start = _capture_rgbd(drone, cfg["camera_id"], ep_dir / "start_pose_check")
                    alignment = _verify_frozen_start(r1_cap, live_start, template_metadata["whole_roi"])
                    (ep_dir / "start_alignment.json").write_text(json.dumps({
                        **alignment, "staged": staged, "capture": _strip_runtime_arrays(live_start),
                    }, indent=2), encoding="utf-8")
                    if not alignment["passed"]:
                        raise RuntimeError(f"{tid}: start does not match frozen frame: {alignment}")

                cond = "inspect"
                servo_template_path = template_path
                servo_template_input = template_input
                servo_template_metadata = template_metadata
                ep_captures = [
                    {"role": "round1_far", "capture": _part_capture_record(r1_cap, r1_geom), "geometry": r1_geom}
                ]
                vlm_imgs = [r1_img]
                maneuver_taken = "direct_approach"
                servo_summary: dict[str, Any] | None = None
                vlm_plan_log: list[dict[str, Any]] = []
                video_info: dict[str, Any] | None = None
                col_before = collision_flags.get(drone_id, 0)
                t_fly = time.monotonic()
                deadline = t_fly + max_duration_s
                rec = None
                if record_video:
                    rec = HarborVideoRecorder(
                        ep_dir / "flight.mp4",
                        title=f"{_scene_label(scene_name)} · 部件抵近巡检",
                        record_frame_times=True,
                    )
                    rec.set_status(tgt["neutral_id"], "高空远景感知")
                    rec.attach_streams(client, drone)
                    rec.start()

                try:
                    if planner_mode != "none":
                        ref_path = None
                        ref_roi = None
                        if tmpl_planner is not None:
                            if template_dir is not None:
                                for cand in (template_dir / f"{tid}.jpg", template_dir / f"{tid}.png"):
                                    if cand.exists():
                                        ref_path = cand
                                        break
                            if ref_path is None and reference is not None:
                                ref_path = project_path(reference["image"])
                                ref_roi = reference["part_roi"]
                            if ref_path is None and tgt.get("reference_template"):
                                ref_path = project_path(tgt["reference_template"])
                            if ref_path is None:
                                raise FileNotFoundError(
                                    f"--planner template requires a reference template for {tid} via --template-dir or target.reference_template"
                                )
                            ref_roi = ref_roi or tgt.get(
                                "reference_template_roi",
                                [0.22, 0.35, 0.78, 0.75] if tgt.get("category") == "Vessel" else [0.15, 0.35, 0.85, 0.78],
                            )
                            plan_out = tmpl_planner.plan_viewpoint(
                                template_path=ref_path,
                                template_roi=ref_roi,
                                image_path=Path(r1_cap["jpg_path"]),
                            )
                            vlm_plan_log.append({"attempt": 1, **plan_out})
                            plan_res = plan_out["result"]
                            plan_lat_ms = float(plan_out["latency_ms"])
                        else:
                            plan1 = vlm.plan_viewpoint(
                                neutral_id=tgt["neutral_id"],
                                target_class_hint=tgt["target_class_hint"],
                                focus_part_request=tgt["focus_part_request"],
                                image=r1_img,
                                attempt_index=1,
                            )
                            vlm_plan_log.append(
                                {"attempt": 1, "latency_ms": round(plan1.latency_ms, 1), "result": plan1.result}
                            )
                            plan_res = plan1.result
                            plan_lat_ms = float(plan1.latency_ms)

                        maneuver = plan_res["recommended_maneuver"]
                        print(f"  [{planner_mode} plan] vis={plan_res['part_visibility']} "
                              f"maneuver={maneuver} ({plan_lat_ms:.0f}ms)", flush=True)
                        # Active repositioning if planner judges target part is occluded / on opposite side
                        angle_map = {
                            "reposition_opposite": 180.0,
                            "reposition_left_90": -90.0,
                            "reposition_right_90": 90.0,
                        }
                        if maneuver in angle_map and len(vlm_imgs) + 1 < max_captures:
                            maneuver_taken = maneuver
                            if rec is not None:
                                rec.set_status(tgt["neutral_id"], f"绕飞换位 {int(angle_map[maneuver])}°")
                            depth_off = float(
                                tgt.get("depth_center_offset_m", budget.get("depth_center_offset_m", 4.0))
                            )
                            est_center_ne, est_r = estimate_target_center_from_depth(
                                drone_pos_ned=r1_cap["drone_pos_ned"],
                                drone_yaw_rad=r1_cap["drone_yaw_rad"],
                                camera_pitch_deg=scfg["camera_pitch_deg"],
                                depth_arr=r1_cap["depth_arr"],
                                min_radius_m=float(budget["reposition_min_radius_m"]),
                                max_radius_m=float(budget["reposition_max_radius_m"]),
                                depth_center_offset_m=depth_off,
                                roi=(template_input["template_roi"] if selector is not None else
                                     tgt.get("template_roi") if reference is None else
                                     template_input["template_roi"]
                                     if template_metadata["source"] == "live_registered_reference" else None),
                            )
                            start_alt = -float(r1_cap["drone_pos_ned"][2])
                            orbit_alt = max(start_alt, float(budget["orbit_min_alt_m"]))
                            max_standoff = float(tgt.get("max_orbit_standoff_m", budget["reposition_max_radius_m"]))
                            orbit_r = min(max_standoff, est_r)
                            pitch_aligned_alt = orbit_r * math.tan(math.radians(abs(float(scfg["camera_pitch_deg"]))))
                            final_alt = max(
                                float(tgt["min_alt_m"]) + 6.0,
                                start_alt - 1.5,
                                min(start_alt + 1.5, pitch_aligned_alt),
                            )
                            wps = plan_orbit_waypoints(
                                drone_pos_ned=r1_cap["drone_pos_ned"],
                                center_ne=est_center_ne,
                                radius_m=orbit_r,
                                delta_angle_deg=angle_map[maneuver],
                                orbit_alt_m=orbit_alt,
                                final_alt_m=final_alt,
                                num_arc_steps=3,
                            )
                            print(
                                f"  [Active orbit] est_center_ne={np.round(est_center_ne,2).tolist()} "
                                f"est_r={est_r:.1f}m orbit_r={orbit_r:.1f}m final_alt={final_alt:.1f}m delta={angle_map[maneuver]}deg",
                                flush=True,
                            )
                            await _fly_orbit_waypoints(
                                drone,
                                wps,
                                speed_mps=float(budget["orbit_speed_mps"]),
                                camera_pitch_deg=scfg["camera_pitch_deg"],
                                deadline_mono=deadline,
                            )
                            if rec is not None:
                                rec.set_status(tgt["neutral_id"], "中继视角确认")
                            relay_cap = _capture_rgbd(drone, cfg["camera_id"], ep_dir / "round2_relay")
                            relay_geom = evaluate_capture_geometry(
                                cam_pos_ned=relay_cap["cam_pos_ned"],
                                cam_rot=relay_cap["cam_rot_matrix"],
                                depth_arr=relay_cap["depth_arr"],
                                evaluation_gt=eval_gt,
                                scoring_cfg=scoring,
                                rgb_wh=tuple(cfg["rgb_resolution"]),
                                fov_deg=float(cfg["camera_fov_deg"]),
                            )
                            ep_captures.append(
                                {"role": "round2_relay", "capture": _part_capture_record(relay_cap, relay_geom), "geometry": relay_geom}
                            )
                            relay_img = VLMImage(
                                image_id=f"{tgt['neutral_id']}-R2-RELAY",
                                view_type="主动换位中继视角",
                                image_path=Path(relay_cap["jpg_path"]),
                            )
                            vlm_imgs.append(relay_img)
                            if selector is None:
                                relay_template = prepare_round1_template(
                                    relay_cap, ep_dir / "relay_template", legacy_roi, reference,
                                    capture_role="round2_relay",
                                )
                            else:
                                relay_template = await _prepare_selected_template_async(
                                    relay_cap, ep_dir / "selector_relay", selector,
                                    target_id=tid, capture_role="round2_relay", detect_only=detect_round1_only,
                                )
                            servo_template_path, servo_template_input, servo_template_metadata = relay_template
                            print(
                                f"  [Relay captured] vis={relay_geom['part_visible']} ang={relay_geom['view_angle_deg']}deg "
                                f"dist={relay_geom['dist_to_part_m']}m uv={relay_geom['part_pixel_uv']}",
                                flush=True,
                            )

                    rem_s = deadline - time.monotonic()
                    if len(vlm_imgs) < max_captures and rem_s > 8.0:
                        servo_cfg = {
                            **servo_defaults,
                            "camera_pitch_deg": scfg["camera_pitch_deg"],
                            "stop_dist_m": tgt_stop_dist,
                            "enable_span_aware_stop_dist": enable_span_stop,
                            "max_span_stop_dist_m": min(13.5, round(0.90 * float(scoring.get("part_clear_max_dist_m", 15.0)), 2)),
                            "min_alt_m": float(tgt["min_alt_m"] if min_alt_m is None else min_alt_m),
                            "max_alt_m": float(tgt.get("max_alt_m", servo_defaults.get("max_alt_m", 60.0))),
                            **servo_template_input,
                            "max_duration_s": min(float(servo_defaults["max_duration_s"]), max(8.0, rem_s - 4.0)),
                            "controller": controller,
                            "cbf_config": dict(cbf_overrides or {}),
                            "enable_delay_compensation": bool(enable_delay_compensation),
                            "wind_disturbance_ned": list(wind_ned_mps),
                        }
                        if (stop_dist_m is not None or span_aware_stop is not None or min_alt_m is not None
                                or enable_span_stop != servo_defaults.get("enable_span_aware_stop_dist", True)):
                            servo_overrides[tid] = {
                                key: servo_cfg[key] for key in ("stop_dist_m", "enable_span_aware_stop_dist", "min_alt_m")
                            }
                        servo_res = await run_dino_visual_servo(
                            client=client,
                            drone=drone,
                            drone_id=drone_id,
                            target_id=tgt["neutral_id"],
                            matcher=matcher,
                            template_image_path=servo_template_path,
                            servo_cfg=servo_cfg,
                            collision_flags=collision_flags,
                            recorder=rec,
                            **_midnear_capture_options(ep_dir / "midnear_overview", tgt_stop_dist, midnear_depth_m),
                            **_midrange_reselect_options(
                                selector, servo_template_metadata, ep_dir / "selector_midrange",
                                tid, midrange_reselect_depth_m, stop_on_intact_d0=initial_assess_mode == "midrange",
                            ),
                        )
                        if rec is not None:
                            status = "悬停中距取证" if servo_res.get("stop_reason") == "midrange_intact_d0" else "悬停近景取证"
                            rec.set_status(tgt["neutral_id"], status)
                        cbf_sum = servo_res.get("cbf_summary") or {}
                        hover = None
                        if (
                            controller == "cbf_qp"
                            and cbf_sum.get("enable_dob", True)
                            and cbf_sum.get("final_dob_ned_mps") is not None
                        ):
                            hover = await hold_dob_hover(
                                drone, cbf_sum["final_dob_ned_mps"], duration_s=0.4, leave_active_s=1.2
                            )
                        else:
                            await asyncio.sleep(0.5)
                        try:
                            close_cap = _capture_rgbd(drone, cfg["camera_id"], ep_dir / "round2_close")
                        finally:
                            if hover is not None:
                                await hover["final_pulse"]
                        midnear_event = servo_res.get("midnear_capture")
                        if midnear_event is not None:
                            midnear_cap = _load_capture_arrays(midnear_event)
                            midnear_geom = evaluate_capture_geometry(
                                cam_pos_ned=midnear_cap["cam_pos_ned"],
                                cam_rot=midnear_cap["cam_rot_matrix"],
                                depth_arr=midnear_cap["depth_arr"],
                                evaluation_gt=eval_gt,
                                scoring_cfg=scoring,
                                rgb_wh=tuple(midnear_cap["rgb_shape"][1::-1]),
                                fov_deg=float(cfg["camera_fov_deg"]),
                            )
                            ep_captures.append({"role": "midnear_overview", "geometry": midnear_geom,
                                                "capture": _part_capture_record(midnear_cap, midnear_geom)})
                            vlm_imgs.append(VLMImage(
                                image_id=f"{tgt['neutral_id']}-MIDNEAR", view_type=MIDNEAR_VIEW_TYPE,
                                image_path=Path(midnear_cap["jpg_path"]),
                            ))
                        close_geom = evaluate_capture_geometry(
                            cam_pos_ned=close_cap["cam_pos_ned"],
                            cam_rot=close_cap["cam_rot_matrix"],
                            depth_arr=close_cap["depth_arr"],
                            evaluation_gt=eval_gt,
                            scoring_cfg=scoring,
                            rgb_wh=tuple(cfg["rgb_resolution"]),
                            fov_deg=float(cfg["camera_fov_deg"]),
                        )
                        ep_captures.append(
                            {"role": "round2_close", "capture": _part_capture_record(close_cap, close_geom), "geometry": close_geom}
                        )
                        vlm_imgs.append(
                            VLMImage(
                                image_id=f"{tgt['neutral_id']}-R2-CLOSE",
                                view_type="抵近取证",
                                image_path=Path(close_cap["jpg_path"]),
                            )
                        )
                        servo_summary = {k: v for k, v in servo_res.items() if k != "trace"}
                        (ep_dir / "servo_trace.json").write_text(
                            json.dumps(servo_res, indent=2, ensure_ascii=False), encoding="utf-8"
                        )
                        collage_items.append((f"{tid}[{vname}] clear={close_geom['part_clear']}", Path(close_cap["jpg_path"])))
                finally:
                    if rec is not None:
                        video_info = rec.stop()
                flight_time_s = round(time.monotonic() - t_fly, 2)
                col_delta = collision_flags.get(drone_id, 0) - col_before

                if col_delta > 0 or (
                    servo_summary is not None
                    and servo_summary["stop_reason"] == "duration_limit"
                    and math.dist(staged["position_ned"], servo_summary["final_pose_ned"]) < 0.2
                ):
                    pending_reset = True

                # Final VLM assessment on collected images for the episode
                assessment_images = vlm_imgs
                assess_options = {}
                servo_result = servo_summary or {}
                midrange = servo_result.get("midrange_reselect") or {}
                midrange_reselect_failed = midrange.get("status") in ("failed", "frame_unavailable")
                if vlm.backend == "lora":
                    final_views_start = -2 if len(vlm_imgs) > 1 and vlm_imgs[-2].view_type == MIDNEAR_VIEW_TYPE else -1
                    crop_path = template_metadata.get("selector", {}).get("whole_crop_path")
                    assess_options["round1_crop"] = Path(crop_path) if crop_path else None
                    midrange_selector = midrange.get("selector") or {}
                    midrange_path = midrange_selector.get("image_path")
                    if initial_assess_mode == "midrange":
                        midrange_crop = midrange_selector.get("whole_crop_path")
                        midrange_reference = next((
                            Path(path) for path in (midrange_crop, midrange_path) if path and Path(path).is_file()
                        ), None)
                        midrange_img = None
                        if midrange_reference is not None or (detect_round1_only and len(vlm_imgs) > 1):
                            assess_options["round1_crop"] = midrange_reference
                            assessment_images = vlm_imgs[1:]
                        if midrange_reference is not None:
                            midrange_img = VLMImage(
                                image_id=f"{tgt['neutral_id']}-M3", view_type="中距复查图",
                                image_path=midrange_reference,
                            )
                            assessment_images = [*assessment_images[:final_views_start], midrange_img,
                                                 *assessment_images[final_views_start:]]
                        if servo_result.get("stop_reason") == "midrange_intact_d0":
                            assess_options["round1_crop"] = midrange_reference
                            single_view = midrange_img if vlm.input_mode in ("both_crop", "multiscale_vote") else None
                            assessment_images = [single_view or vlm_imgs[-1]]
                    elif vlm.input_mode == "both" and servo_summary:
                        if midrange_path and Path(midrange_path).is_file():
                            assessment_images = [*vlm_imgs[:final_views_start], VLMImage(
                                image_id=f"{tgt['neutral_id']}-M3", view_type="中距复查图",
                                image_path=Path(midrange_path),
                            ), *vlm_imgs[final_views_start:]]
                assess = vlm.assess_damage(
                    neutral_id=tgt["neutral_id"],
                    target_class_hint=tgt["target_class_hint"],
                    focus_part_request=tgt["focus_part_request"],
                    images=assessment_images,
                    condition_label=cond,
                    **assess_options,
                )
                verdict = assess.result["verdict"]
                verdict_correct = score_verdict_correct(verdict, eval_gt["damage_gt"])

                best_clear = any(c["geometry"]["part_clear"] for c in ep_captures)
                best_closeup_clear = any(c["geometry"].get("closeup_part_clear", False) for c in ep_captures)
                best_vis = any(c["geometry"]["part_visible"] for c in ep_captures)
                vis_dists = [c["geometry"]["dist_to_part_m"] for c in ep_captures if c["geometry"]["part_visible"]]
                all_dists = [c["geometry"]["dist_to_part_m"] for c in ep_captures
                             if c["geometry"]["dist_to_part_m"] is not None]
                best_dist = min(vis_dists or all_dists, default=None)
                final_depth_m = servo_summary.get("final_depth_m") if servo_summary else None
                if final_depth_m is None and len(ep_captures) > 1:
                    final_depth_m = ep_captures[-1]["geometry"].get("center_depth_m")

                effective_stop_dist = (
                    float(servo_summary.get("effective_stop_dist_m", tgt_stop_dist))
                    if servo_summary is not None else tgt_stop_dist
                )
                servo_stop_reason = servo_summary.get("stop_reason") if servo_summary else None
                part_scoring_available = bool(eval_gt.get("part_scoring_available", True))
                visibility_method = ep_captures[-1]["geometry"].get("part_visibility_method") or next(
                    (c["geometry"]["part_visibility_method"] for c in ep_captures
                     if c["geometry"].get("part_visibility_method")), None
                )
                approach_completed = col_delta == 0 and not midrange_reselect_failed and (
                    servo_stop_reason == "midrange_intact_d0"
                    or (
                        servo_stop_reason in ("range_confirmed", "standoff_settled")
                        and final_depth_m is not None and final_depth_m <= effective_stop_dist + 0.5
                        and (not part_scoring_available or best_closeup_clear or best_clear)
                    )
                )
                trial = {
                    "target_id": tid,
                    "neutral_id": tgt["neutral_id"],
                    "damage_gt": eval_gt["damage_gt"],
                    "severity_gt": severity_gt,
                    "view_regime": vname,
                    "condition": cond,
                    "maneuver_taken": maneuver_taken,
                    "servo_stop_reason": servo_stop_reason,
                    "final_depth_m": final_depth_m,
                    "nominal_stop_dist_m": tgt_stop_dist,
                    "target_stop_dist_m": effective_stop_dist,
                    "stop_dist_err_m": (
                        round(abs(float(final_depth_m) - effective_stop_dist), 3)
                        if final_depth_m is not None and servo_stop_reason != "midrange_intact_d0" else None
                    ),
                    "midrange_reselect_failed": midrange_reselect_failed,
                    "part_visibility_method": visibility_method,
                    "best_part_visible": best_vis,
                    "best_part_clear": best_clear,
                    "best_closeup_part_clear": best_closeup_clear,
                    "approach_completed": approach_completed,
                    "best_legacy_part_visible": any(c["geometry"]["legacy_part_visible"] for c in ep_captures),
                    "best_legacy_part_clear": any(c["geometry"]["legacy_part_clear"] for c in ep_captures),
                    "best_dist_to_part_m": round(best_dist, 3) if best_dist is not None else None,
                    "final_dist_to_part_m": ep_captures[-1]["geometry"].get("dist_to_part_m"),
                    "part_scoring_available": part_scoring_available,
                    "verdict": verdict,
                    "damage_severity": assess.result["damage_severity"],
                    "damaged_parts": assess.result.get("damaged_parts", []),
                    "vlm_part_clearly_visible": assess.result["part_clearly_visible"],
                    "verdict_correct": verdict_correct,
                    "flight_time_s": flight_time_s,
                    "total_wall_time_s": round(time.monotonic() - ep_start, 2),
                    "num_captures": len(vlm_imgs),
                    "collisions": int(col_delta),
                    "vlm_plan_log": vlm_plan_log,
                    "vlm_assessment": {
                        "latency_ms": round(assess.latency_ms, 1),
                        "result": assess.result,
                    },
                    "servo_summary": servo_summary,
                    "round1_template": template_metadata,
                    "servo_template": servo_template_metadata if servo_summary is not None else None,
                    "video": video_info,
                    "captures": ep_captures,
                }
                if "lora_level" in assess.result:
                    trial["final_lora_level"] = assess.result["lora_level"]
                pred_lvl = _normalize_severity_level(assess.result.get("lora_level", assess.result["damage_severity"]))
                trial["severity_correct"] = pred_lvl == severity_gt if severity_gt else None
                trial["severity_mae"] = abs(_SEVERITY_ORD[pred_lvl] - _SEVERITY_ORD[severity_gt]) if severity_gt and pred_lvl else None
                if selector is not None:
                    trial["selector_relay"] = (
                        servo_template_metadata["selector"]
                        if servo_template_metadata["capture_role"] == "round2_relay" else None
                    )
                trials.append(trial)
                distance_label = f"{best_dist:.2f}m" if best_dist is not None else "—"
                sev_note = (
                    f" sev={trial.get('final_lora_level') or _normalize_severity_level(trial.get('damage_severity'))}"
                    f"(gt={severity_gt}, ok={trial.get('severity_correct')})"
                    if severity_gt is not None else ""
                )
                print(
                    f"  [{cond}] clear={best_clear} dist={distance_label} stop_d={final_depth_m} "
                    f"verdict={verdict} (gt={eval_gt['damage_gt']}, ok={verdict_correct}){sev_note} "
                    f"t={flight_time_s}s caps={len(vlm_imgs)} col={col_delta}",
                    flush=True,
                )
                # Checkpoint incrementally so partial progress is never lost
                (out_dir / "trials_partial.json").write_text(
                    json.dumps(trials, indent=2, ensure_ascii=False), encoding="utf-8"
                )
    finally:
        try:
            vlm.close()
        finally:
            try:
                if selector is not None:
                    selector.close()
            finally:
                try:
                    if wind_driver is not None:
                        await wind_driver.stop()
                        wind_samples.extend(wind_driver.samples)
                finally:
                    client.disconnect()

    if len(wind_samples) > 1:
        (out_dir / "wind_history.json").write_text(
            json.dumps(wind_samples, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    summary = summarize_trials(trials, target_stop_dist_m=budget_stop_dist_m)
    meta = {
        "scene_name": scene_name,
        "finished_at": datetime.now().isoformat(),
        "address": address,
        "controller": controller,
        "sim_reset_count": sim_reset_count,
        "cbf_overrides": dict(cbf_overrides or {}),
        "wind_ned_mps": list(wind_ned_mps),
        "wind_config": wind_driver.metadata() if wind_driver is not None else None,
        "planner_mode": planner_mode,
        "roi_source": roi_source,
        "initial_assess_mode": initial_assess_mode,
        **({"servo_overrides": servo_overrides} if servo_overrides else {}),
        **({"selector_model": selector_model, "midrange_reselect_depth_m": midrange_reselect_depth_m}
           if selector is not None else {}),
        "vlm_backend": vlm.backend,
        "vlm_model": vlm.model_name,
        **({"vlm_input_mode": vlm.input_mode} if vlm.backend == "lora" else {}),
        "think": think,
        "budget": budget,
        "scoring": scoring,
    }
    full = {"meta": meta, "summary": summary, "trials": trials}
    (out_dir / "summary.json").write_text(json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report_md(meta=meta, summary=summary, trials=trials), encoding="utf-8")
    _build_starts_collage(collage_items, out_dir / "final_closeups_grid.jpg")
    partial = out_dir / "trials_partial.json"
    if partial.exists():
        partial.unlink()
    return full


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Task 1: Targeted Part Re-Inspection benchmark")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--address", default="172.21.192.1")
    p.add_argument("--mode", choices=("verify-starts", "run"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frozen-round1-dir", type=Path, help="Shared live captures indexed by target ID")
    p.add_argument("--roi-source", choices=("preset", "lora_27b"), default="preset")
    p.add_argument("--initial-assess-mode", choices=("far", "midrange"), default="far",
                   help="For lora_27b, defer assessment to midrange and use the far frame for detection only")
    p.add_argument("--template-overrides", type=Path, help="JSON mapping target IDs to damage_roi_norm")
    p.add_argument("--selector-ssh-host", default=DEFAULT_SSH_HOST)
    p.add_argument("--selector-ssh-key", default=DEFAULT_SSH_KEY)
    p.add_argument("--selector-model", default=DEFAULT_SELECTOR_MODEL)
    p.add_argument("--midrange-reselect-depth-m", type=float, default=30.0,
                   help="Recheck D0 at this range in meters; values <= 0 disable re-selection")
    p.add_argument("--stop-dist-m", type=float, default=None, help="Override the target stop distance in meters")
    p.add_argument("--span-aware-stop", action=argparse.BooleanOptionalAction, default=None,
                   help="Enable or disable span-aware standoff; defaults to automatic selection")
    p.add_argument("--min-alt-m", type=float, default=None, help="Override the minimum approach altitude in meters")
    p.add_argument("--targets", nargs="*", default=None, help="Filter target IDs (default: all 4)")
    p.add_argument("--views", nargs="*", choices=("direct", "occluded"), default=None)
    p.add_argument("--vlm", choices=("ollama", "mock", "none", "lora"), default="ollama")
    p.add_argument("--vlm-input-mode", choices=LORA_INPUT_MODES, default="both",
                   help="LoRA views: both (all collected views), both_crop (reference crop, available overview and last view), "
                        "close_only (last view), or multiscale_vote (independent single-image LoRA per scale + ordinal upper-median)")
    p.add_argument(
        "--planner",
        choices=("vlm", "template", "none"),
        default="vlm",
        help="Viewpoint planner: VLM, onboard DINO reference matching, or direct approach.",
    )
    p.add_argument(
        "--template-dir",
        type=Path,
        default=None,
        help="Directory containing <target_id>.jpg reference templates for standalone --planner template mode.",
    )
    p.add_argument("--model", default="qwen3.5:9b")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.add_argument("--ssh-host", default=DEFAULT_SSH_HOST)
    p.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)
    p.add_argument("--think", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--record-video", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--controller", choices=("baseline_p", "cbf_qp"), default="baseline_p")
    p.add_argument("--dino-device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--dino-weights", type=Path, default=DEFAULT_DINO_WEIGHTS)
    p.add_argument("--dino-stats-episode", type=Path, default=DEFAULT_STATS_EPISODE)
    p.add_argument("--cbf-fov", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cbf-region-fov", action=argparse.BooleanOptionalAction, default=False,
                   help="Enable Pillar 1 oblique-corrected region-aware FOV-CBF")
    p.add_argument("--cbf-depth", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cbf-memory", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--delay-comp", action=argparse.BooleanOptionalAction, default=False,
                   help="Enable Pillar 2 J_fov visual delay compensator and innovation gate")
    p.add_argument("--wind-north-mps", type=float, default=0.0)
    p.add_argument("--wind-east-mps", type=float, default=0.0)
    p.add_argument("--wind-profile", choices=("constant", "sine", "step"), default="constant")
    p.add_argument("--wind-gust-amp-mps", type=float, default=0.0)
    p.add_argument("--wind-gust-period-s", type=float, default=10.0)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    sel_t = set(args.targets) if args.targets else None
    sel_v = set(args.views) if args.views else None

    if args.mode == "verify-starts":
        asyncio.run(
            run_verify_starts(
                cfg=cfg,
                address=args.address,
                out_dir=args.out,
                selected_targets=sel_t,
                selected_views=sel_v,
            )
        )
    else:
        vlm = HarborPartVLM(
            backend=args.vlm,
            model_name=args.model,
            ollama_url=args.ollama_url,
            ssh_host=args.ssh_host.strip() if args.ssh_host else None,
            ssh_key=args.ssh_key.strip() if args.ssh_key else None,
            think=args.think,
            scene_name=infer_scene_name(cfg),
            input_mode=args.vlm_input_mode,
        )
        cbf_overrides = {
            "enable_fov_cbf": bool(args.cbf_fov),
            "enable_region_fov_cbf": bool(args.cbf_region_fov),
            "enable_depth_cbf": bool(args.cbf_depth),
            "enable_obstacle_memory": bool(args.cbf_memory),
        }
        asyncio.run(
            run_benchmark(
                cfg=cfg,
                address=args.address,
                out_dir=args.out,
                vlm=vlm,
                think=args.think,
                planner_mode=args.planner,
                template_dir=args.template_dir,
                selected_targets=sel_t,
                selected_views=sel_v,
                record_video=args.record_video,
                controller=args.controller,
                cbf_overrides=cbf_overrides,
                wind_ned_mps=(float(args.wind_north_mps), float(args.wind_east_mps), 0.0),
                wind_profile=str(args.wind_profile),
                wind_gust_amp_mps=float(args.wind_gust_amp_mps),
                wind_gust_period_s=float(args.wind_gust_period_s),
                dino_device=args.dino_device,
                dino_weights=args.dino_weights,
                dino_stats_episode=args.dino_stats_episode,
                frozen_round1_dir=args.frozen_round1_dir,
                roi_source=args.roi_source,
                template_overrides=args.template_overrides,
                selector_ssh_host=args.selector_ssh_host,
                selector_ssh_key=args.selector_ssh_key,
                selector_model=args.selector_model,
                midrange_reselect_depth_m=args.midrange_reselect_depth_m,
                initial_assess_mode=args.initial_assess_mode,
                stop_dist_m=args.stop_dist_m,
                span_aware_stop=args.span_aware_stop,
                min_alt_m=args.min_alt_m,
                enable_delay_compensation=bool(args.delay_comp),
            )
        )


if __name__ == "__main__":
    main()
