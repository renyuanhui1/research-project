#!/usr/bin/env python3
"""Zero-finetune, zero-leakage offline 104-target evaluation on unified 60m/75m captures.

Implements the pre-registered H1/H2/H3 experiment matrix without fine-tuning on UE targets:
- S1: 12.1 LoRA single-image on midnear_10m (GDINO blind crop)
- S2: 12.1 LoRA single-image on close_5m (full frame)
- F1: median(30m_crop, 10m_full, 5m_full)
- F2: median(30m_crop, 10m_crop, 10m_full)
- V1: pretrained qwen3.5:27b cross-scale verification on (10m_full, 5m_full) + blind RGB-D scale
- V2: serial module pipeline (V1 + grade-stripped visual observations from 30m_crop & 10m_full LoRA)
- G0-G4: zero-extra-inference offline replay of gating & fusion policies
"""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from datetime import datetime
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from harbor.damage_template_selector import (
    DEFAULT_SELECTOR_MODEL,
    DEFAULT_SSH_HOST,
    DEFAULT_SSH_KEY,
    RemoteGDINOLoraWorker,
)

DEFAULT_CAPTURE_DIR = ROOT / "runs/captures/20261211-unified-60-75-104"
DEFAULT_FAR_MID_JSONL = ROOT / "runs/evaluation/20261211-unified-far-vs-midrange-104/results_104.jsonl"
DEFAULT_MULTISCALE_JSONL = ROOT / "runs/evaluation/20261211-unified-multiscale-full-104/results_104.jsonl"
DEFAULT_OUT_DIR = ROOT / "runs/evaluation/20261212-unified-zero-finetune-104"

ORD = {"D0": 0, "D1": 1, "D2": 2}
INV = {0: "D0", 1: "D1", 2: "D2"}
LEVEL_TO_CODE = {"无毁伤": "D0", "轻度毁伤": "D1", "重度毁伤": "D2"}

ASSESS_SCHEMA = {
    "type": "object",
    "properties": {
        "visible_evidence": {"type": "string"},
        "has_real_structural_damage": {"type": "boolean"},
        "damage_extent": {
            "type": "string",
            "enum": ["none", "localized_minor", "major_or_structural"],
        },
        "damage_level": {
            "type": "string",
            "enum": ["无毁伤", "轻度毁伤", "重度毁伤"],
        },
    },
    "required": [
        "visible_evidence",
        "has_real_structural_damage",
        "damage_extent",
        "damage_level",
    ],
    "additionalProperties": False,
}

SYS_PROMPT_V1 = (
    "你是无人机灾损多视角视觉复核专家。你将看到同一巡查目标在两个物理距离拍摄的完整画面："
    "图1为约 10 m 中近距全景图（用于判断目标整体轮廓、对称性以及破损占整目标的真实比例），"
    "图2为约 5 m 内近距特写图（用于核实局部物理破损细节）。\n"
    "严禁把图2特写中损伤占画面的比例直接当成目标整体受损比例；必须结合图1整体轮廓与机载测距物理尺度，"
    "严格区分“局部可见损伤”与“整体结构重度破坏”，按以下三级标准客观定级：\n"
    "1. 无毁伤：主体外壳、翼面、屋面、船体、车体或路面轮廓连续完整、对称正常；"
    "正常门窗、座舱玻璃、发动机喷管、格栅、阴影、反光、标线和材质接缝均不算损伤。\n"
    "2. 轻度毁伤：存在明确但局部的物理破损（如机头局部压扁/焦黑、单侧尾翼或翼尖局部缺口、机身/船壳局部小破口或蒙皮撕裂、"
    "屋面局部小破洞、路面少量浅坑或局部裂缝），但目标主体承重结构及大部分外观仍保持完整。\n"
    "3. 重度毁伤：存在大面积或关键承重结构严重破坏（如整段主翼明显向上/向下折断卷曲、机身/船体断裂或大面积塌陷、"
    "大片屋顶/甲板坍塌破穿露出大空腔、整车倾覆解体、跑道多处大弹坑贯穿）。\n"
    "请先在 visible_evidence 中客观描述你在图1和图2像素中实际看到的完好或破损证据，再判断整体受损范围并严格按 JSON 输出。"
)

SYS_PROMPT_V2 = (
    SYS_PROMPT_V1
    + "\n此外，下面附带前置单图视觉模块的观察线索（已隐去其分级结论，且可能存在错看或夸大，仅作巡查关注点提示）。"
    "请以你在图1与图2像素中直接看到的物理事实为准，核实上述关注点是否确有真实破损，并独立给出最终三级结论。"
)

_GRADE_PATTERN = re.compile(
    r"(?:评定为|判定为|定级为|属于|达到|表现为|可判为|应判为|应定为|综合判断为|结论为|等级为)?"
    r"(?:无毁伤|无损|未毁伤|轻度毁伤|轻微毁伤|重度毁伤|严重毁伤|D0|D1|D2)",
    re.IGNORECASE,
)


def strip_grade_terms(text: str, max_len: int = 240) -> str:
    """Remove explicit severity labels from upstream LoRA basis to reduce anchoring."""
    cleaned = _GRADE_PATTERN.sub("[已隐去等级]", str(text or "")).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip() + "..."
    return cleaned or "无可用视觉线索"


def median_vote(levels: list[str | None]) -> str | None:
    vals = sorted(ORD[lv] for lv in levels if lv in ORD)
    if not vals:
        return None
    return INV[vals[len(vals) // 2]]


def accuracy_3class(pairs: list[tuple[str, str | None]]) -> dict[str, Any]:
    n = len(pairs)
    hit = sum(1 for gt, pr in pairs if pr == gt)
    return {
        "n": n,
        "correct": hit,
        "accuracy": round(hit / n, 4) if n else None,
        "label": f"{hit}/{n} ({hit / n * 100:.1f}%)" if n else "—",
    }


def compute_blind_scale(
    depth_path: Path,
    det_bbox_xyxy: list[float] | tuple[float, float, float, float] | None = None,
    *,
    fov_deg: float = 90.0,
) -> dict[str, Any]:
    """Compute zero-leakage physical distance & span purely from onboard depth + blind bbox."""
    with np.load(depth_path) as archive:
        depth = np.asarray(archive["depth_m"], dtype=np.float32)
    dh, dw = depth.shape[:2]
    if det_bbox_xyxy is not None and len(det_bbox_xyxy) == 4:
        x1, y1, x2, y2 = [float(v) for v in det_bbox_xyxy]
        box_source = "gdino"
    else:
        x1, y1, x2, y2 = 0.25 * 1920.0, 0.25 * 1080.0, 0.75 * 1920.0, 0.75 * 1080.0
        box_source = "center_patch"

    sx, sy = dw / 1920.0, dh / 1080.0
    dx1 = max(0, min(dw - 1, int(round(x1 * sx))))
    dy1 = max(0, min(dh - 1, int(round(y1 * sy))))
    dx2 = max(dx1 + 1, min(dw, int(round(x2 * sx))))
    dy2 = max(dy1 + 1, min(dh, int(round(y2 * sy))))

    mx = int(round((dx2 - dx1) * 0.15))
    my = int(round((dy2 - dy1) * 0.15))
    ix1, ix2 = dx1 + mx, max(dx1 + mx + 1, dx2 - mx)
    iy1, iy2 = dy1 + my, max(dy1 + my + 1, dy2 - my)
    patch = depth[iy1:iy2, ix1:ix2]
    valid = patch[np.isfinite(patch) & (patch > 0.3) & (patch < 450.0)]
    if valid.size < 10:
        patch = depth[dy1:dy2, dx1:dx2]
        valid = patch[np.isfinite(patch) & (patch > 0.3) & (patch < 450.0)]
    if valid.size == 0:
        return {"box_source": box_source, "depth_p50_m": None}

    p10, p25, p50, p90 = [float(np.percentile(valid, q)) for q in (10, 25, 50, 90)]
    fx = dw / (2.0 * math.tan(math.radians(fov_deg) * 0.5))
    bw_px = max(1.0, (x2 - x1) * sx)
    bh_px = max(1.0, (y2 - y1) * sy)
    return {
        "box_source": box_source,
        "depth_p25_m": round(p25, 1),
        "depth_p50_m": round(p50, 1),
        "depth_relief_m": round(max(0.0, p90 - p10), 1),
        "span_w_m": round(bw_px * p50 / fx, 1),
        "span_h_m": round(bh_px * p50 / fx, 1),
        "frame_area_pct": round((bw_px * bh_px) / float(dw * dh) * 100.0, 1),
    }


def format_scale_hint(label: str, sc: dict[str, Any]) -> str:
    if sc.get("depth_p50_m") is None:
        return f"{label}：深度不可用"
    if sc.get("box_source") == "gdino":
        return (
            f"{label}：机载测距约 {sc['depth_p50_m']} m（近端 {sc['depth_p25_m']} m），"
            f"盲检框跨度约 {sc['span_w_m']} m × {sc['span_h_m']} m，占画面约 {sc['frame_area_pct']}%"
        )
    return (
        f"{label}：中心区机载测距约 {sc['depth_p50_m']} m（近端 {sc['depth_p25_m']} m，深浅起伏 {sc['depth_relief_m']} m）"
    )


def encode_image_b64(path: Path, *, max_side: int = 1024, quality: int = 90) -> str:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        side = max(w, h)
        if side > max_side:
            scale = max_side / float(side)
            rgb = rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class OllamaSSHTunnel:
    def __init__(self, host: str = DEFAULT_SSH_HOST, key: str = DEFAULT_SSH_KEY):
        self.host = host
        self.key = key
        self._proc: subprocess.Popen | None = None
        self.port: int | None = None

    def __enter__(self) -> "OllamaSSHTunnel":
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        cmd = [
            "ssh", "-N", "-T", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
            "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
        ]
        if self.key:
            cmd.extend(["-i", str(self.key), "-o", "IdentitiesOnly=yes"])
        cmd.extend(["-L", f"127.0.0.1:{self.port}:127.0.0.1:11434", self.host])
        self._proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                err = (self._proc.stderr.read() or b"").decode(errors="replace")
                raise RuntimeError(f"Ollama SSH tunnel exited: {err}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/tags", timeout=2):
                    return self
            except OSError:
                time.sleep(0.25)
        self.close()
        raise TimeoutError("Timed out waiting for Ollama SSH tunnel")

    def close(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            self._proc = None

    def __exit__(self, *_: Any) -> None:
        self.close()

    def chat_json(
        self,
        *,
        model: str,
        sys_prompt: str,
        user_prompt: str,
        images_b64: list[str],
        timeout_s: float = 180.0,
    ) -> tuple[dict[str, Any], float]:
        payload = json.dumps({
            "model": model,
            "stream": False,
            "think": False,
            "format": ASSESS_SCHEMA,
            "options": {"temperature": 0.0, "num_predict": 384},
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt, "images": images_b64},
            ],
        }).encode("utf-8")
        t0 = time.perf_counter()
        last_err: Exception | None = None
        for _ in range(3):
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{self.port}/api/chat",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                parsed = json.loads(body["message"]["content"])
                return parsed, (time.perf_counter() - t0) * 1000.0
            except Exception as exc:
                last_err = exc
                time.sleep(1.0)
        raise RuntimeError(f"Ollama call failed after 3 attempts: {last_err}")


def replay_policies(
    *,
    order: list[str],
    gt_by_tid: dict[str, str],
    far_crop: dict[str, str | None],
    mid30_crop: dict[str, str | None],
    mid10_full: dict[str, str | None],
    s1_10m_crop: dict[str, str | None],
    s2_5m_full: dict[str, str | None],
    v1_27b: dict[str, str | None],
    v2_27b: dict[str, str | None],
) -> dict[str, Any]:
    """Compute overall 3-class D0/D1/D2 accuracy and call budgets for all pre-registered policies."""
    def _eval(preds: dict[str, str | None], *, calls_27b: int) -> dict[str, Any]:
        res = accuracy_3class([(gt_by_tid[tid], preds.get(tid)) for tid in order])
        res["calls_27b"] = calls_27b
        return res

    f1 = {tid: median_vote([mid30_crop.get(tid), mid10_full.get(tid), s2_5m_full.get(tid)]) for tid in order}
    f2 = {tid: median_vote([mid30_crop.get(tid), s1_10m_crop.get(tid), mid10_full.get(tid)]) for tid in order}
    f_crop_3 = {tid: median_vote([mid30_crop.get(tid), s1_10m_crop.get(tid), s2_5m_full.get(tid)]) for tid in order}

    g1_disagree: dict[str, str | None] = {}
    g1_calls = 0
    g2_d0_stop_all: dict[str, str | None] = {}
    g2_calls = 0
    g3_d0_stop_disagree: dict[str, str | None] = {}
    g3_calls = 0
    g4_vote_v2: dict[str, str | None] = {}
    g5_disagree_v1: dict[str, str | None] = {}
    g5_calls = 0

    for tid in order:
        p30 = mid30_crop.get(tid)
        p10 = mid10_full.get(tid)
        pv1 = v1_27b.get(tid) or p10
        pv2 = v2_27b.get(tid) or p10

        if p30 == p10 and p30 is not None:
            g1_disagree[tid] = p30
            g5_disagree_v1[tid] = p30
        else:
            g1_disagree[tid] = pv2
            g1_calls += 1
            g5_disagree_v1[tid] = pv1
            g5_calls += 1

        if p30 == "D0":
            g2_d0_stop_all[tid] = "D0"
            g3_d0_stop_disagree[tid] = "D0"
        else:
            g2_d0_stop_all[tid] = pv2
            g2_calls += 1
            if p30 == p10 and p30 is not None:
                g3_d0_stop_disagree[tid] = p30
            else:
                g3_d0_stop_disagree[tid] = pv2
                g3_calls += 1

        g4_vote_v2[tid] = median_vote([p30, p10, pv2])

    return {
        "baselines_existing": {
            "far_direct_crop": _eval(far_crop, calls_27b=0),
            "midrange_30m_crop": _eval(mid30_crop, calls_27b=0),
            "midnear_10m_full": _eval(mid10_full, calls_27b=0),
        },
        "H1_single_image_lora": {
            "S1_midnear_10m_crop": _eval(s1_10m_crop, calls_27b=0),
            "S2_close_5m_full": _eval(s2_5m_full, calls_27b=0),
        },
        "H2_ordered_median_fusion": {
            "F1_median_30c_10f_5f": _eval(f1, calls_27b=0),
            "F2_median_30c_10c_10f": _eval(f2, calls_27b=0),
            "F3_median_30c_10c_5f": _eval(f_crop_3, calls_27b=0),
        },
        "H3_cross_scale_27b_and_serial": {
            "V1_27b_10f_5f_scale": _eval(v1_27b, calls_27b=len(order)),
            "V2_serial_lora_clues_27b": _eval(v2_27b, calls_27b=len(order)),
        },
        "gating_replay": {
            "G0_full_V2": _eval(v2_27b, calls_27b=len(order)),
            "G1_disagree_only_V2": _eval(g1_disagree, calls_27b=g1_calls),
            "G1b_disagree_only_V1": _eval(g5_disagree_v1, calls_27b=g5_calls),
            "G2_d0_early_stop_else_V2": _eval(g2_d0_stop_all, calls_27b=g2_calls),
            "G3_d0_early_stop_else_disagree_V2": _eval(g3_d0_stop_disagree, calls_27b=g3_calls),
            "G4_median_30c_10f_V2": _eval(g4_vote_v2, calls_27b=len(order)),
        },
    }


def _load_jsonl_by_tid(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            out[obj["target_id"]] = obj
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE_DIR)
    parser.add_argument("--far-mid-jsonl", type=Path, default=DEFAULT_FAR_MID_JSONL)
    parser.add_argument("--multiscale-jsonl", type=Path, default=DEFAULT_MULTISCALE_JSONL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ssh-host", default=DEFAULT_SSH_HOST)
    parser.add_argument("--ssh-key", default=DEFAULT_SSH_KEY)
    parser.add_argument("--vlm-model", default=DEFAULT_SELECTOR_MODEL)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not (args.resume or args.overwrite):
        raise FileExistsError(f"Output directory is non-empty (use --resume or --overwrite): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    capture_dir = args.capture_dir.resolve()
    manifest = json.loads((capture_dir / "manifest.json").read_text(encoding="utf-8"))
    by_tid: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    order: list[str] = []
    for row in manifest["rows"]:
        tid = row["target_id"]
        if tid not in by_tid:
            order.append(tid)
        by_tid[tid][row["stage"]] = row

    prev_far_mid = _load_jsonl_by_tid(args.far_mid_jsonl.resolve())
    prev_multi = _load_jsonl_by_tid(args.multiscale_jsonl.resolve())
    if len(prev_far_mid) != len(order) or len(prev_multi) != len(order):
        raise ValueError("Existing Dec 11 baseline JSONLs do not match manifest target count")

    stage1_path = out_dir / "stage1_lora_104.jsonl"
    stage2_path = out_dir / "stage2_27b_104.jsonl"
    stage1_done = _load_jsonl_by_tid(stage1_path) if args.resume else {}
    stage2_done = _load_jsonl_by_tid(stage2_path) if args.resume else {}

    t_all = time.monotonic()

    # Stage 1: S1 (10m GDINO crop + 12.1 LoRA) & S2 (5m full + 12.1 LoRA)
    todo_s1 = [tid for tid in order if tid not in stage1_done]
    if todo_s1:
        print(f"=== Stage 1: Running 12.1 LoRA S1/S2 for {len(todo_s1)}/{len(order)} targets ===", flush=True)
        mode = "a" if args.resume and stage1_path.is_file() else "w"
        with RemoteGDINOLoraWorker(host=args.ssh_host, key=args.ssh_key, timeout_s=180.0) as worker:
            with stage1_path.open(mode, encoding="utf-8") as fh:
                for idx, tid in enumerate(todo_s1, 1):
                    r10 = by_tid[tid]["midnear_10m"]
                    r5 = by_tid[tid]["close_5m"]
                    is_road = r10["category"] == "paved_road"
                    s1 = worker.assess(capture_dir / r10["image_path"], is_road=is_road)
                    s2 = worker.assess_images([capture_dir / r5["image_path"]])
                    rec = {
                        "target_id": tid,
                        "scene": r10["scene"],
                        "severity": r10["severity"],
                        "S1_10m_crop": {
                            "crop_source": s1.crop_source,
                            "det_class": s1.det_class,
                            "det_confidence": round(float(s1.det_confidence), 4) if s1.det_confidence is not None else None,
                            "det_bbox_xyxy": [round(float(v), 1) for v in s1.det_bbox_xyxy] if s1.det_bbox_xyxy else None,
                            "crop_bbox_xyxy": list(s1.crop_bbox_xyxy),
                            "lora_level": s1.lora_level,
                            "lora_basis": s1.lora_basis,
                            "gdino_ms": round(float(s1.gdino_ms), 1),
                            "lora_ms": round(float(s1.lora_ms), 1),
                        },
                        "S2_5m_full": {
                            "lora_level": s2.lora_level,
                            "lora_basis": s2.lora_basis,
                            "lora_ms": round(float(s2.lora_ms), 1),
                        },
                    }
                    stage1_done[tid] = rec
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    if idx % 10 == 0 or idx == len(todo_s1):
                        print(
                            f"[S1/S2 {idx:3d}/{len(todo_s1)}] {tid:26s} gt={r10['severity']} "
                            f"10c={s1.lora_level}({s1.crop_source}) 5f={s2.lora_level}",
                            flush=True,
                        )
    print("Stage 1 complete; RemoteGDINOLoraWorker closed.", flush=True)

    # Stage 2: V1 (pure 27B 10m+5m+blind scale) & V2 (V1 + grade-stripped 30m_crop & 10m_full LoRA clues)
    todo_s2 = [tid for tid in order if tid not in stage2_done]
    if todo_s2:
        print(f"=== Stage 2: Running {args.vlm_model} V1/V2 for {len(todo_s2)}/{len(order)} targets ===", flush=True)
        mode = "a" if args.resume and stage2_path.is_file() else "w"
        with OllamaSSHTunnel(host=args.ssh_host, key=args.ssh_key) as tunnel:
            with stage2_path.open(mode, encoding="utf-8") as fh:
                for idx, tid in enumerate(todo_s2, 1):
                    r10 = by_tid[tid]["midnear_10m"]
                    r5 = by_tid[tid]["close_5m"]
                    s1_rec = stage1_done[tid]["S1_10m_crop"]
                    sc10 = compute_blind_scale(capture_dir / r10["depth_path"], s1_rec.get("det_bbox_xyxy"))
                    sc5 = compute_blind_scale(capture_dir / r5["depth_path"], None)

                    img10_b64 = encode_image_b64(capture_dir / r10["image_path"])
                    img5_b64 = encode_image_b64(capture_dir / r5["image_path"])
                    scale_block = (
                        f"{format_scale_hint('图1（约10m全景）', sc10)}\n"
                        f"{format_scale_hint('图2（约5m近景）', sc5)}"
                    )
                    user_v1 = (
                        f"请综合图1（约10m全景）与图2（约5m近景）以及机载盲测深度尺度，独立判定该目标的整体毁伤等级。\n"
                        f"{scale_block}"
                    )
                    clue_30 = strip_grade_terms(prev_far_mid[tid]["midrange_30m"]["lora_basis"])
                    clue_10 = strip_grade_terms(prev_multi[tid]["basis"]["midnear_10m_full"])
                    user_v2 = (
                        f"{user_v1}\n\n"
                        f"前置单图模块观察线索（已隐去分级结论，仅作核查提示）：\n"
                        f"- 30m 视觉线索：{clue_30}\n"
                        f"- 10m 视觉线索：{clue_10}"
                    )

                    v1_parsed, v1_ms = tunnel.chat_json(
                        model=args.vlm_model,
                        sys_prompt=SYS_PROMPT_V1,
                        user_prompt=user_v1,
                        images_b64=[img10_b64, img5_b64],
                    )
                    v2_parsed, v2_ms = tunnel.chat_json(
                        model=args.vlm_model,
                        sys_prompt=SYS_PROMPT_V2,
                        user_prompt=user_v2,
                        images_b64=[img10_b64, img5_b64],
                    )
                    rec2 = {
                        "target_id": tid,
                        "scene": r10["scene"],
                        "severity": r10["severity"],
                        "blind_scale_10m": sc10,
                        "blind_scale_5m": sc5,
                        "clue_30m_stripped": clue_30,
                        "clue_10m_stripped": clue_10,
                        "V1": {
                            "level": LEVEL_TO_CODE.get(v1_parsed.get("damage_level", "")),
                            "parsed": v1_parsed,
                            "ms": round(float(v1_ms), 1),
                        },
                        "V2": {
                            "level": LEVEL_TO_CODE.get(v2_parsed.get("damage_level", "")),
                            "parsed": v2_parsed,
                            "ms": round(float(v2_ms), 1),
                        },
                    }
                    stage2_done[tid] = rec2
                    fh.write(json.dumps(rec2, ensure_ascii=False) + "\n")
                    fh.flush()
                    if idx % 10 == 0 or idx == len(todo_s2):
                        print(
                            f"[V1/V2 {idx:3d}/{len(todo_s2)}] {tid:26s} gt={r10['severity']} "
                            f"V1={rec2['V1']['level']}({v1_ms/1000:.1f}s) "
                            f"V2={rec2['V2']['level']}({v2_ms/1000:.1f}s)",
                            flush=True,
                        )

    gt_by_tid = {tid: by_tid[tid]["midnear_10m"]["severity"] for tid in order}
    results_summary = replay_policies(
        order=order,
        gt_by_tid=gt_by_tid,
        far_crop={tid: prev_far_mid[tid]["far_direct"]["lora_level"] for tid in order},
        mid30_crop={tid: prev_far_mid[tid]["midrange_30m"]["lora_level"] for tid in order},
        mid10_full={tid: prev_multi[tid]["midnear_10m_full"] for tid in order},
        s1_10m_crop={tid: stage1_done[tid]["S1_10m_crop"]["lora_level"] for tid in order},
        s2_5m_full={tid: stage1_done[tid]["S2_5m_full"]["lora_level"] for tid in order},
        v1_27b={tid: stage2_done[tid]["V1"]["level"] for tid in order},
        v2_27b={tid: stage2_done[tid]["V2"]["level"] for tid in order},
    )

    lat_s1 = [stage1_done[tid]["S1_10m_crop"]["gdino_ms"] + stage1_done[tid]["S1_10m_crop"]["lora_ms"] for tid in order]
    lat_s2 = [stage1_done[tid]["S2_5m_full"]["lora_ms"] for tid in order]
    lat_v1 = [stage2_done[tid]["V1"]["ms"] for tid in order]
    lat_v2 = [stage2_done[tid]["V2"]["ms"] for tid in order]

    summary = {
        "created_at": datetime.now().astimezone().isoformat(),
        "capture_dir": str(capture_dir.relative_to(ROOT)) if capture_dir.is_relative_to(ROOT) else str(capture_dir),
        "lora_model": "GDINO + Qwen3.5-9B + 12.1 LoRA (external single-image only, zero UE fine-tuning)",
        "verifier_model": args.vlm_model,
        "zero_leakage_protocol": "No target_id, severity, category GT, projected_bbox_xyxy, or target_range_m passed to VLM.",
        "elapsed_s": round(time.monotonic() - t_all, 2),
        "median_latency_ms": {
            "S1_10m_crop": round(float(np.median(lat_s1)), 1),
            "S2_5m_full": round(float(np.median(lat_s2)), 1),
            "V1_27b": round(float(np.median(lat_v1)), 1),
            "V2_27b": round(float(np.median(lat_v2)), 1),
        },
        "overall_3class": results_summary,
    }
    _atomic_write_json(out_dir / "summary_104.json", summary)
    print(f"\nDONE in {summary['elapsed_s']}s", flush=True)
    print(json.dumps(summary["overall_3class"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
