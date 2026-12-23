#!/usr/bin/env python3
"""Dual-channel (frozen visual pyramid heads + zero-retrain LoRA) x 2A Bayesian evaluation.

Trains lightweight visual probe heads (ridge, MLP, ordinal, augmented ridge, spatial pyramid,
category-routed experts + blind 7-class category classifier) strictly on pure-synthetic V1
training data (zero UE images), pre-locks the single-view fusion scheme on V1 validation
before evaluating the frozen UE 104 4-view dual-scene benchmark under both single-view and
Plan A / 2A latent-state Bayesian sliding-window fusion.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_latent_sliding_window import (  # noqa: E402
    INV,
    ORD,
    PROMPT_JSONL,
    SCALE_W,
    VIEWS_3,
    VIEWS_4,
    VLM_BASE,
    adaptive_2a_weights,
    bayes_fuse,
    fallback_level,
    hard_votes,
    normalize_level,
    parse_json_loose,
    shannon_entropy,
    summarize_3class,
)

DEFAULT_V1_TRAIN = Path(
    "/data/ryh2025/research-project/datasets/20261216_qwen_img21_vfinal/audit_1050_divbg/vlm_clean_bal/lora_train_basis.jsonl"
)
DEFAULT_V1_VAL = Path(
    "/data/ryh2025/research-project/datasets/20261216_qwen_img21_vfinal/audit_1050_divbg/vlm_clean_bal/lora_val_a_basis.jsonl"
)
DEFAULT_ADAPTER = Path(
    "/data/ryh2025/research-project/train/runs/20261216_vfinal_1050_bal_mlp_r16_e2/adapter_best_a"
)
DEFAULT_UE_CACHE = Path("/data/ryh2025/research-project/eval/20261211_unified_104_cache")
DEFAULT_ORIG_CACHE = Path(
    "/data/ryh2025/research-project/eval/20261216_vfinal_1050_bal_mlp_r16_planA/vfinal_1050_bal_mlp_r16_latent_104.jsonl"
)

VIS_SIZE = (1024, 768)
HIGH_RES_SIZE = (1152, 864)

LANCZOS = getattr(Image, "Resampling", Image).LANCZOS
ROTATE_180 = getattr(Image, "Transpose", Image).ROTATE_180

# Chinese blind category focus instructions matching our 7 V1/UE categories.
CATEGORY_FOCUS_ZH: dict[str, str] = {
    "aircraft": "画面中心固定翼飞机机身、机翼与尾翼（忽略周围停机坪、车辆和建筑）",
    "building": "画面中心建筑物屋顶与墙体主体（忽略周边建筑、地面杂物和车辆）",
    "hangar": "画面中心机库拱顶与墙体主体（忽略周边跑道、停放车辆和阴影）",
    "runway": "画面中心跑道道面本身（忽略跑道外草地、周边设施和正常标线）",
    "tower": "画面中心机场塔台主体与顶层塔室（忽略周边建筑和地面设施）",
    "vehicle": "画面中心车辆车身与车顶主体（忽略周边其他车辆、路面标线和杂物）",
    "vessel": "画面中心船体船壳、甲板与上层建筑（忽略周边码头、水面反光和邻近船只）",
}

SINGLE_SCHEMES: dict[str, tuple[str, ...]] = {
    "orig": ("orig",),
    "visual": ("visual",),
    "typed": ("typed",),
    "soft": ("soft",),
    "orig_visual": ("orig", "visual"),
    "typed_soft": ("typed", "soft"),
    "visual_typed": ("visual", "typed"),
    "visual_soft": ("visual", "soft"),
    "visual_orig_typed": ("visual", "orig", "typed"),
    "visual_typed_soft": ("visual", "typed", "soft"),
    "visual_orig_typed_soft": ("visual", "orig", "typed", "soft"),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_zero_overlap(train_paths: list[Path], val_paths: list[Path], test_paths: list[Path]) -> dict[str, int]:
    """Assert strictly zero SHA-256 overlap across train, val, and test image files."""
    tr_sha = {sha256_file(p) for p in train_paths}
    va_sha = {sha256_file(p) for p in val_paths}
    te_sha = {sha256_file(p) for p in test_paths}
    overlap_tr_va = tr_sha & va_sha
    overlap_tr_te = tr_sha & te_sha
    overlap_va_te = va_sha & te_sha
    if overlap_tr_va:
        raise ValueError(f"Data leakage: {len(overlap_tr_va)} overlapping images between train and val")
    if overlap_tr_te:
        raise ValueError(f"Data leakage: {len(overlap_tr_te)} overlapping images between train and test")
    if overlap_va_te:
        raise ValueError(f"Data leakage: {len(overlap_va_te)} overlapping images between val and test")
    return {
        "train_unique_sha": len(tr_sha),
        "val_unique_sha": len(va_sha),
        "test_unique_sha": len(te_sha),
        "overlap_train_val": 0,
        "overlap_train_test": 0,
        "overlap_val_test": 0,
    }


def load_v1_jsonl(path: Path, deduplicate: bool = True) -> list[dict[str, Any]]:
    """Load V1 basis JSONL records, optionally deduplicating by image_path."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        meta = obj.get("meta") or {}
        img_path = str(meta.get("image_path") or obj["messages"][0]["content"][0]["image"])
        if deduplicate and img_path in seen:
            continue
        seen.add(img_path)
        grade_str = normalize_level(meta.get("ground_truth_v2") or meta.get("damage_level"))
        if grade_str not in ORD:
            raise ValueError(f"Invalid grade for {img_path}: {meta}")
        if meta.get("source_ue_images") is True:
            raise ValueError(f"Forbidden UE source image in V1 split: {img_path}")
        category = str(meta.get("category") or "").strip().lower()
        if not category:
            raise ValueError(f"Missing category for {img_path}")
        rows.append(
            {
                "sample_id": str(meta.get("sample_id") or Path(img_path).stem),
                "image_path": img_path,
                "category": category,
                "severity": grade_str,
                "grade": ORD[grade_str],
            }
        )
    return rows


def apply_soft_edge_mask(im: Image.Image) -> Image.Image:
    """Elliptical radial Gaussian edge blur preserving sharp central target."""
    w, h = im.size
    y, x = np.mgrid[-1:1 : h * 1j, -1:1 : w * 1j]
    alpha = np.clip((1.1 - np.sqrt(x * x + 1.8 * y * y)) / 0.5, 0.0, 1.0)
    mask = Image.fromarray((alpha * 255.0).astype("uint8"))
    blurred = im.filter(ImageFilter.GaussianBlur(radius=w * 0.018))
    return Image.composite(im, blurred, mask)


def augment_image(im: Image.Image, seed: int, size: tuple[int, int] = VIS_SIZE) -> Image.Image:
    """Deterministic photometric/geometric/shadow augmentation for visual probe robustness."""
    rng = random.Random(745109 + seed)
    img = ImageOps.mirror(im) if rng.random() < 0.5 else ImageOps.flip(im)
    if rng.random() < 0.5:
        img = img.transpose(ROTATE_180)
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.5, 1.55))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.4))
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]
    y, x = np.mgrid[-1:1 : h * 1j, -1:1 : w * 1j]
    if rng.random() < 0.65:
        shadow = x * rng.uniform(-1.0, 1.0) + y * rng.uniform(-1.0, 1.0) > rng.uniform(-0.8, 0.8)
        arr *= 1.0 - rng.uniform(0.18, 0.45) * shadow[:, :, None]
    arr += np.random.default_rng(51216 + seed).normal(0.0, rng.uniform(1.0, 7.0), (h, w, 1))
    return Image.fromarray(arr.clip(0, 255).astype("uint8")).resize(size, LANCZOS)


def build_focus_prompt(base_prompt: str, predicted_category: str) -> str:
    """Build blind category-guided anti-shadow focus prompt."""
    desc = CATEGORY_FOCUS_ZH.get(predicted_category, "画面中心主要目标本体（忽略周边背景与杂物）")
    prefix = (
        f"请仅聚焦于{desc}，只判断该中心目标自身的物理结构损伤；"
        "阴影、污渍、反光和周边散落物本身不代表损伤。\n"
    )
    return prefix + base_prompt


def pool_spatial_pyramid_and_compact(z: Any) -> tuple[Any, Any]:
    """Pool [B, C, 24, 32] ViT feature map into 11-block pyramid and 6-block compact features."""
    import torch
    import torch.nn.functional as F

    def _stats(t: torch.Tensor) -> list[torch.Tensor]:
        flat = t.flatten(2)
        return [flat.mean(2), flat.std(2), flat.amax(2)]

    full_s = _stats(z)
    mid_s = _stats(z[:, :, 5:19, 3:29])
    core_s = _stats(z[:, :, 8:16, 8:24])
    pool2 = F.avg_pool2d(z, 2).flatten(2).amax(2)
    pool4 = F.avg_pool2d(z, 4).flatten(2).amax(2)
    pyr = torch.stack(full_s + mid_s + core_s + [pool2, pool4], dim=1)

    sub_s = _stats(z[:, :, 4:20, 5:27])
    compact = torch.stack(full_s + sub_s, dim=1)
    return pyr, compact


def _make_probe_mlp(in_dim: int, ordinal: bool) -> Any:
    from torch import nn

    return nn.Sequential(
        nn.Linear(in_dim, 128),
        nn.GELU(),
        nn.Dropout(0.3),
        nn.Linear(128, 2 if ordinal else 3),
    )


def _probe_logits_to_probs(logits: Any, ordinal: bool) -> Any:
    import torch

    if not ordinal:
        return logits.softmax(dim=1)
    a, b = logits.sigmoid().sort(dim=1, descending=True).values.T
    return torch.stack([1.0 - a, a - b, b], dim=1).clamp_min(1e-8)


def _dual_ridge_fit(x: Any, y: Any, reg: float) -> tuple[Any, Any]:
    """Solve dual kernel ridge regression W = X^T (X X^T + reg I)^-1 (Y - b)."""
    import torch

    b = y.mean(dim=0)
    gram = x @ x.T + reg * torch.eye(x.shape[0], device=x.device, dtype=x.dtype)
    w = x.T @ torch.linalg.solve(gram, y - b)
    return w, b


def _score_probs(probs: list[list[float]], grades: list[int]) -> tuple[int, float]:
    """Return (correct_count, negative_nll) for deterministic tie-breaking."""
    correct = 0
    nll = 0.0
    for p, g in zip(probs, grades):
        pred = max(range(3), key=lambda c: p[c])
        if pred == g:
            correct += 1
        nll -= math.log(max(float(p[g]), 1e-8))
    return correct, -nll / max(len(grades), 1)


def fit_visual_heads(
    train_pyr: Any,
    train_compact: Any,
    train_aug_compact: Any,
    train_grades: list[int],
    train_cats: list[int],
    val_pyr: Any,
    val_compact: Any,
    val_grades: list[int],
    val_cats: list[int],
    cat_names: list[str],
    device: str = "cpu",
) -> tuple[dict[str, Any], dict[str, list[list[float]]], dict[str, Any]]:
    """Train all frozen-backbone visual probe heads strictly on V1 train; tune on V1 val."""
    import torch
    import torch.nn.functional as F

    dev = torch.device(device)
    n_cats = len(cat_names)
    tr_y = torch.tensor(train_grades, dtype=torch.long, device=dev)
    va_y = torch.tensor(val_grades, dtype=torch.long, device=dev)
    tr_c = torch.tensor(train_cats, dtype=torch.long, device=dev)
    tr_y_oh = F.one_hot(tr_y, 3).float()
    tr_c_oh = F.one_hot(tr_c, n_cats).float()

    # 1. Pyramid spatial heads (pc, pyramid, by_type)
    tr_pyr_d = train_pyr.float().to(dev)
    va_pyr_d = val_pyr.float().to(dev)
    pyr_mu = tr_pyr_d.mean(dim=0)
    x_pyr = F.normalize(tr_pyr_d - pyr_mu, dim=2)
    z_pyr = F.normalize(va_pyr_d - pyr_mu, dim=2)

    cls_w, cls_b = _dual_ridge_fit(x_pyr[:, 3:9].flatten(1), tr_c_oh, reg=1.0)
    va_pc = ((z_pyr[:, 3:9].flatten(1) @ cls_w + cls_b) / 0.08).softmax(dim=1)

    pyr_regs = (0.01, 0.1, 0.5)
    pyr_w_sum = None
    pyr_b_sum = None
    for reg in pyr_regs:
        w, b = _dual_ridge_fit(x_pyr.flatten(1), tr_y_oh, reg=reg * x_pyr.shape[1])
        pyr_w_sum = w if pyr_w_sum is None else pyr_w_sum + w
        pyr_b_sum = b if pyr_b_sum is None else pyr_b_sum + b
    pyr_w = pyr_w_sum / len(pyr_regs)
    pyr_b = pyr_b_sum / len(pyr_regs)
    va_pyramid = ((z_pyr.flatten(1) @ pyr_w + pyr_b) / 0.15).softmax(dim=1)

    experts: list[tuple[torch.Tensor, torch.Tensor]] = []
    va_expert_scores = []
    for k in range(n_cats):
        mask = tr_c == k
        if int(mask.sum()) == 0:
            w_k = torch.zeros((x_pyr[:, :9].flatten(1).shape[1], 3), device=dev)
            b_k = tr_y_oh.mean(dim=0)
        else:
            w_k, b_k = _dual_ridge_fit(x_pyr[mask, :9].flatten(1), tr_y_oh[mask], reg=0.9)
        experts.append((w_k.cpu(), b_k.cpu()))
        va_expert_scores.append(z_pyr[:, :9].flatten(1) @ w_k + b_k)
    va_by_type = (((torch.stack(va_expert_scores, dim=1) * va_pc[:, :, None]).sum(dim=1)) / 0.15).softmax(dim=1)

    # 2. Compact 6-block heads (ridge, mlp, ordinal)
    tr_cmp_d = train_compact.float().to(dev)
    va_cmp_d = val_compact.float().to(dev)
    cmp_mu = tr_cmp_d.mean(dim=0)
    x_cmp = F.normalize(tr_cmp_d - cmp_mu, dim=2).flatten(1)
    z_cmp = F.normalize(va_cmp_d - cmp_mu, dim=2).flatten(1)

    best_ridge: dict[str, Any] = {}
    best_ridge_key = (-1, -1e9)
    va_ridge = None
    for reg in (0.005, 0.05, 0.5, 2.0):
        w, b = _dual_ridge_fit(x_cmp, tr_y_oh, reg=6.0 * reg)
        p = ((z_cmp @ w + b) / 0.15).softmax(dim=1)
        key = _score_probs(p.cpu().tolist(), val_grades)
        if key > best_ridge_key:
            best_ridge_key = key
            best_ridge = {"w": w.cpu(), "b": b.cpu(), "reg": reg}
            va_ridge = p

    mlp_states: dict[str, dict[str, Any]] = {}
    va_nn: dict[str, torch.Tensor] = {}
    for name, is_ord in (("mlp", False), ("ordinal", True)):
        torch.manual_seed(12182026)
        net = _make_probe_mlp(x_cmp.shape[1], is_ord).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        best_key = (-1, -1e9)
        for epoch in range(1, 41):
            net.train()
            perm = torch.randperm(x_cmp.shape[0], device=dev)
            for ids in perm.split(64):
                logits = net(x_cmp[ids] * 10.0)
                if is_ord:
                    target = (tr_y[ids, None] > torch.arange(2, device=dev)).float()
                    loss = F.binary_cross_entropy_with_logits(logits, target)
                else:
                    loss = F.cross_entropy(logits, tr_y[ids])
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch in (5, 10, 20, 30, 40):
                net.eval()
                with torch.no_grad():
                    p = _probe_logits_to_probs(net(z_cmp * 10.0), is_ord)
                key = _score_probs(p.cpu().tolist(), val_grades)
                if key > best_key:
                    best_key = key
                    mlp_states[name] = {
                        "state_dict": {k: v.cpu().clone() for k, v in net.state_dict().items()},
                        "epoch": epoch,
                        "in_dim": x_cmp.shape[1],
                        "ordinal": is_ord,
                    }
                    va_nn[name] = p

    # 3. Augmented compact ridge head (aug_head)
    tr_aug_d = torch.cat([tr_cmp_d, train_aug_compact.float().to(dev)], dim=0)
    aug_y_oh = tr_y_oh.repeat(2, 1)
    aug_mu = tr_aug_d.mean(dim=0)
    x_aug = F.normalize(tr_aug_d - aug_mu, dim=2).flatten(1)
    z_aug = F.normalize(va_cmp_d - aug_mu, dim=2).flatten(1)

    best_aug: dict[str, Any] = {}
    best_aug_key = (-1, -1e9)
    va_aug = None
    for reg in (0.01, 0.05, 0.2, 0.5):
        w, b = _dual_ridge_fit(x_aug, aug_y_oh, reg=6.0 * reg)
        p = ((z_aug @ w + b) / 0.15).softmax(dim=1)
        key = _score_probs(p.cpu().tolist(), val_grades)
        if key > best_aug_key:
            best_aug_key = key
            best_aug = {"w": w.cpu(), "b": b.cpu(), "mu": aug_mu.cpu(), "reg": reg}
            va_aug = p

    assert va_ridge is not None and va_aug is not None
    va_visual = ((va_ridge + va_nn["mlp"] + va_nn["ordinal"]) / 3.0 + va_aug + va_pyramid + va_by_type) / 4.0

    bundle = {
        "cat_names": cat_names,
        "pyr_mu": pyr_mu.cpu(),
        "cls_w": cls_w.cpu(),
        "cls_b": cls_b.cpu(),
        "pyr_w": pyr_w.cpu(),
        "pyr_b": pyr_b.cpu(),
        "experts": experts,
        "cmp_mu": cmp_mu.cpu(),
        "ridge": best_ridge,
        "mlp": mlp_states["mlp"],
        "ordinal": mlp_states["ordinal"],
        "aug_head": best_aug,
    }
    val_probs = {
        "pc": va_pc.cpu().tolist(),
        "ridge": va_ridge.cpu().tolist(),
        "mlp": va_nn["mlp"].cpu().tolist(),
        "ordinal": va_nn["ordinal"].cpu().tolist(),
        "aug_head": va_aug.cpu().tolist(),
        "pyramid": va_pyramid.cpu().tolist(),
        "by_type": va_by_type.cpu().tolist(),
        "visual": va_visual.cpu().tolist(),
    }
    cat_hit = sum(
        1 for p, c in zip(val_probs["pc"], val_cats) if max(range(n_cats), key=lambda idx: p[idx]) == c
    )
    meta = {
        "val_category_acc": f"{cat_hit}/{len(val_cats)} ({cat_hit / max(len(val_cats), 1) * 100.0:.1f}%)",
        "ridge_reg": best_ridge["reg"],
        "mlp_epoch": mlp_states["mlp"]["epoch"],
        "ordinal_epoch": mlp_states["ordinal"]["epoch"],
        "aug_reg": best_aug["reg"],
        "val_head_acc": {
            k: _score_probs(val_probs[k], val_grades)[0]
            for k in ("ridge", "mlp", "ordinal", "aug_head", "pyramid", "by_type", "visual")
        },
    }
    return bundle, val_probs, meta


def predict_visual_heads(bundle: dict[str, Any], pyr_feat: Any, compact_feat: Any) -> dict[str, list[list[float]]]:
    """Run fitted visual probe bundle on CPU/GPU features."""
    import torch
    import torch.nn.functional as F

    pyr_t = pyr_feat.float().cpu()
    cmp_t = compact_feat.float().cpu()

    z_pyr = F.normalize(pyr_t - bundle["pyr_mu"], dim=2)
    pc = ((z_pyr[:, 3:9].flatten(1) @ bundle["cls_w"] + bundle["cls_b"]) / 0.08).softmax(dim=1)
    pyramid = ((z_pyr.flatten(1) @ bundle["pyr_w"] + bundle["pyr_b"]) / 0.15).softmax(dim=1)
    exp_scores = [z_pyr[:, :9].flatten(1) @ w_k + b_k for w_k, b_k in bundle["experts"]]
    by_type = (((torch.stack(exp_scores, dim=1) * pc[:, :, None]).sum(dim=1)) / 0.15).softmax(dim=1)

    z_cmp = F.normalize(cmp_t - bundle["cmp_mu"], dim=2).flatten(1)
    ridge = ((z_cmp @ bundle["ridge"]["w"] + bundle["ridge"]["b"]) / 0.15).softmax(dim=1)

    nn_probs: dict[str, torch.Tensor] = {}
    for name in ("mlp", "ordinal"):
        info = bundle[name]
        net = _make_probe_mlp(info["in_dim"], info["ordinal"])
        net.load_state_dict(info["state_dict"])
        net.eval()
        with torch.no_grad():
            nn_probs[name] = _probe_logits_to_probs(net(z_cmp * 10.0), info["ordinal"])

    aug_info = bundle["aug_head"]
    z_aug = F.normalize(cmp_t - aug_info["mu"], dim=2).flatten(1)
    aug_head = ((z_aug @ aug_info["w"] + aug_info["b"]) / 0.15).softmax(dim=1)

    visual = ((ridge + nn_probs["mlp"] + nn_probs["ordinal"]) / 3.0 + aug_head + pyramid + by_type) / 4.0
    return {
        "pc": pc.tolist(),
        "ridge": ridge.tolist(),
        "mlp": nn_probs["mlp"].tolist(),
        "ordinal": nn_probs["ordinal"].tolist(),
        "aug_head": aug_head.tolist(),
        "pyramid": pyramid.tolist(),
        "by_type": by_type.tolist(),
        "visual": visual.tolist(),
    }


def fuse_linear(prob_list: list[list[float]]) -> list[float]:
    """Average probability vectors linearly."""
    n = max(len(prob_list), 1)
    out = [sum(float(p[c]) for p in prob_list) / n for c in range(3)]
    s = sum(out)
    return [round(x / s, 5) for x in out] if s > 0 else [0.33333, 0.33333, 0.33334]


def fuse_scheme_probs(
    channel_probs: dict[str, list[float]],
    channels: tuple[str, ...],
    mode: str = "linear",
    eps: float = 0.10,
) -> list[float]:
    """Fuse selected single-image channel probabilities in linear or log-Bayesian space."""
    plist = [channel_probs[ch] for ch in channels]
    if len(plist) == 1:
        return [round(float(x), 5) for x in plist[0]]
    if mode == "linear":
        return fuse_linear(plist)
    if mode == "bayes":
        _, post, _ = bayes_fuse(plist, [1.0] * len(plist), eps=eps)
        return [round(float(x), 5) for x in post]
    raise ValueError(f"Unknown fusion mode: {mode}")


def select_locked_scheme(
    val_channel_probs: list[dict[str, list[float]]],
    val_grades: list[int],
    eps: float = 0.10,
) -> dict[str, Any]:
    """Evaluate all predefined single-image schemes strictly on V1 val and lock the winner."""
    table: dict[str, dict[str, Any]] = {}
    best_name = ""
    best_key = (-1, -1e9)
    for mode in ("linear", "bayes"):
        for sname, channels in SINGLE_SCHEMES.items():
            if len(channels) == 1 and mode == "bayes":
                continue
            full_name = sname if len(channels) == 1 else f"{sname}_{mode}"
            fused = [fuse_scheme_probs(row, channels, mode=mode, eps=eps) for row in val_channel_probs]
            correct, neg_nll = _score_probs(fused, val_grades)
            n = len(val_grades)
            table[full_name] = {
                "channels": list(channels),
                "mode": mode,
                "correct": correct,
                "total": n,
                "accuracy_pct": round(correct / max(n, 1) * 100.0, 1),
                "label": f"{correct}/{n} ({correct / max(n, 1) * 100.0:.1f}%)",
                "nll": round(-neg_nll, 4),
            }
            if (correct, neg_nll) > best_key:
                best_key = (correct, neg_nll)
                best_name = full_name
    return {
        "locked_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "locked_scheme": best_name,
        "locked_channels": table[best_name]["channels"],
        "locked_mode": table[best_name]["mode"],
        "val_summary": table[best_name],
        "all_val_candidates": table,
    }


def load_ue_view_image(cache_dir: Path, vinfo: dict[str, Any]) -> Image.Image:
    im = Image.open(cache_dir / vinfo["image_path"]).convert("RGB")
    if vinfo.get("crop_bbox_xyxy"):
        im = im.crop(vinfo["crop_bbox_xyxy"])
    return im


def extract_vision_features_batch(
    visual_model: Any,
    image_processor: Any,
    pil_images: list[Image.Image],
    batch_size: int = 4,
    label: str = "vision",
) -> tuple[Any, Any]:
    """Extract 11-block pyramid and 6-block compact features from frozen Qwen3.5 ViT."""
    import torch

    pyr_list = []
    cmp_list = []
    t0 = time.time()
    for start in range(0, len(pil_images), batch_size):
        chunk = [im.resize(VIS_SIZE, LANCZOS) for im in pil_images[start : start + batch_size]]
        inp = image_processor(images=chunk, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = visual_model(inp.pixel_values.bfloat16(), grid_thw=inp.image_grid_thw).pooler_output.float()
            gh = int(inp.image_grid_thw[0, 1].item()) // 2
            gw = int(inp.image_grid_thw[0, 2].item()) // 2
            if (gh, gw) != (24, 32):
                raise RuntimeError(f"Expected merged ViT grid (24, 32) at {VIS_SIZE}, got {(gh, gw)}")
            z = out.reshape(len(chunk), gh, gw, -1).permute(0, 3, 1, 2)
            pyr, cmp_f = pool_spatial_pyramid_and_compact(z)
            pyr_list.append(pyr.cpu())
            cmp_list.append(cmp_f.cpu())
        if start == 0 or (start + batch_size) % 160 < batch_size or start + batch_size >= len(pil_images):
            print(
                f"  [vision:{label}] {min(start + batch_size, len(pil_images))}/{len(pil_images)} elapsed={time.time() - t0:.1f}s",
                flush=True,
            )
    return torch.cat(pyr_list, dim=0), torch.cat(cmp_list, dim=0)


def build_class_token_groups(tokenizer: Any) -> dict[str, list[int]]:
    def _tok_group(words: list[str]) -> list[int]:
        ids: list[int] = []
        for w in words:
            tid = tokenizer.encode(w, add_special_tokens=False)[0]
            if tid not in ids:
                ids.append(tid)
        return ids

    return {
        "D0": _tok_group(["无毁伤", "无"]),
        "D1": _tok_group(["轻度毁伤", "轻"]),
        "D2": _tok_group(["重度毁伤", "重"]),
    }


def infer_lora_single(
    model: Any,
    processor: Any,
    class_token_groups: dict[str, list[int]],
    pil_img: Image.Image,
    prompt_text: str,
) -> dict[str, Any]:
    """Deterministic batch_size=1 LoRA basis generation + exact damage_level token probs."""
    import torch
    import torch.nn.functional as F

    tokenizer = processor.tokenizer

    def _logits_to_probs(step_logits: torch.Tensor) -> list[float]:
        c_scores = []
        for cls in ("D0", "D1", "D2"):
            tids = class_token_groups[cls]
            vals = torch.tensor([float(step_logits[t]) for t in tids], dtype=torch.float32)
            c_scores.append(float(torch.logsumexp(vals, dim=0)))
        p = F.softmax(torch.tensor(c_scores, dtype=torch.float32), dim=0).tolist()
        return [round(x, 5) for x in p]

    t0 = time.perf_counter()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": prompt_text},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(model.device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        gen = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=320,
            repetition_penalty=1.05,
            return_dict_in_generate=True,
            output_scores=True,
        )

    new_ids = gen.sequences[0, prompt_len:]
    raw = tokenizer.decode(new_ids, skip_special_tokens=True)
    parsed = parse_json_loose(raw) or {}
    lv = normalize_level(parsed.get("damage_level")) or fallback_level(raw)
    basis = str(parsed.get("判断依据") or raw)

    probs = None
    decoded_prefix = ""
    target_tok_set = {tid for tids in class_token_groups.values() for tid in tids}
    for step_idx, tok_id in enumerate(new_ids.tolist()):
        tok_str = tokenizer.decode([tok_id], skip_special_tokens=True)
        if '"damage_level"' in decoded_prefix and (
            tok_id in target_tok_set or any(ch in tok_str for ch in ("无", "轻", "重"))
        ):
            probs = _logits_to_probs(gen.scores[step_idx][0])
            break
        decoded_prefix += tok_str

    if probs is None:
        safe_basis = json.dumps(basis[:180], ensure_ascii=False)
        prefix_str = f'{{"判断依据": {safe_basis}, "damage_level": "'
        pref_ids = tokenizer.encode(prefix_str, add_special_tokens=False, return_tensors="pt").to(model.device)
        cat_ids = torch.cat([inputs["input_ids"], pref_ids], dim=1)
        fwd_inputs = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "mm_token_type_ids")}
        fwd_inputs["input_ids"] = cat_ids
        fwd_inputs["attention_mask"] = torch.ones_like(cat_ids)
        if "mm_token_type_ids" in inputs:
            fwd_inputs["mm_token_type_ids"] = torch.cat(
                [inputs["mm_token_type_ids"], torch.zeros_like(pref_ids, dtype=inputs["mm_token_type_ids"].dtype)],
                dim=1,
            )
        with torch.inference_mode():
            logits = model(**fwd_inputs).logits[0, -1]
        probs = _logits_to_probs(logits)

    prob_pred = INV[max(range(3), key=lambda c: probs[c])]
    return {
        "level": lv or prob_pred,
        "prob_pred": prob_pred,
        "probs": probs,
        "entropy": round(shannon_entropy(probs), 4),
        "basis": basis,
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def evaluate_ue104_combinations(
    index: list[dict[str, Any]],
    per_target_views: dict[str, dict[str, dict[str, list[float]]]],
    lock_info: dict[str, Any],
    eps: float = 0.10,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate all single-view and multi-view Plan A / 2A ablations on UE 104."""
    scheme_specs: dict[str, tuple[tuple[str, ...], str]] = {}
    for sname, channels in SINGLE_SCHEMES.items():
        scheme_specs[sname if len(channels) == 1 else f"{sname}_linear"] = (channels, "linear")
        if len(channels) > 1:
            scheme_specs[f"{sname}_bayes"] = (channels, "bayes")

    # Add individual visual sub-heads for diagnostic ablation
    for sub in ("ridge", "mlp", "ordinal", "aug_head", "pyramid", "by_type"):
        scheme_specs[f"vis_{sub}"] = ((f"vis_{sub}",), "linear")

    all_metrics: dict[str, dict[str, Any]] = {}
    locked_name = lock_info["locked_scheme"]
    locked_records: list[dict[str, Any]] = []

    for sname, (channels, mode) in scheme_specs.items():
        recs: list[dict[str, Any]] = []
        for item in index:
            tid = item["target_id"]
            views_ch = per_target_views[tid]
            rec: dict[str, Any] = {
                "target_id": tid,
                "scene": item["scene"],
                "category": item["category"],
                "severity": item["severity"],
                "per_view": {},
            }
            for vkey in VIEWS_4:
                p = fuse_scheme_probs(views_ch[vkey], channels, mode=mode, eps=eps)
                lv = INV[max(range(3), key=lambda c: p[c])]
                rec["per_view"][vkey] = {"level": lv, "probs": p, "entropy": round(shannon_entropy(p), 4)}
                rec[vkey] = lv

            rec.update(hard_votes(rec["per_view"]))
            crop_30m = item["views"]["30m_crop"]
            w_2a, a30 = adaptive_2a_weights(
                crop_30m.get("crop_bbox_xyxy"), crop_source=crop_30m.get("crop_source")
            )
            rec["area_ratio_30m"] = a30
            p4 = [rec["per_view"][k]["probs"] for k in VIEWS_4]
            p3 = [rec["per_view"][k]["probs"] for k in VIEWS_3]

            rec["planA_fixed_3v"], _, _ = bayes_fuse(p3, [SCALE_W[k] for k in VIEWS_3], eps=eps)
            rec["planA_fixed_4v"], _, _ = bayes_fuse(p4, [SCALE_W[k] for k in VIEWS_4], eps=eps)
            rec["planA_2A_4v"], post_2a, ent_2a = bayes_fuse(p4, [w_2a[k] for k in VIEWS_4], eps=eps)
            rec["post_2A_4v"] = post_2a
            rec["entropy_2A_4v"] = ent_2a
            recs.append(rec)

        metric_keys = list(VIEWS_4) + [
            "hard_F1_30c_10f_5f",
            "hard_all4",
            "planA_fixed_3v",
            "planA_fixed_4v",
            "planA_2A_4v",
        ]
        all_metrics[sname] = {k: summarize_3class(recs, k) for k in metric_keys}
        if sname == locked_name:
            locked_records = recs

    # Decoupled cross-scale 2A channel fusion: treat each (view, channel) observation directly
    # inside a single 2A weighted Bayesian update (visual_weight vs llm_weight swept neutrally 1:1).
    decoupled_specs = {
        "decoupled_2A_visual_orig": (("visual", "orig"), (1.0, 1.0)),
        "decoupled_2A_visual_typed_soft": (("visual", "typed", "soft"), (1.0, 1.0, 1.0)),
        "decoupled_2A_visual_orig_typed_soft": (("visual", "orig", "typed", "soft"), (1.0, 1.0, 1.0, 1.0)),
    }
    decoupled_metrics: dict[str, Any] = {}
    for dname, (chs, ch_ws) in decoupled_specs.items():
        recs = []
        for item in index:
            tid = item["target_id"]
            views_ch = per_target_views[tid]
            crop_30m = item["views"]["30m_crop"]
            w_2a, _ = adaptive_2a_weights(
                crop_30m.get("crop_bbox_xyxy"), crop_source=crop_30m.get("crop_source")
            )
            obs_probs: list[list[float]] = []
            obs_weights_fixed: list[float] = []
            obs_weights_2a: list[float] = []
            for vkey in VIEWS_4:
                for ch, cw in zip(chs, ch_ws):
                    obs_probs.append(views_ch[vkey][ch])
                    obs_weights_fixed.append(SCALE_W[vkey] * cw)
                    obs_weights_2a.append(w_2a[vkey] * cw)
            pred_fixed, _, _ = bayes_fuse(obs_probs, obs_weights_fixed, eps=eps)
            pred_2a, _, _ = bayes_fuse(obs_probs, obs_weights_2a, eps=eps)
            recs.append(
                {
                    "target_id": tid,
                    "severity": item["severity"],
                    "planA_fixed_4v": pred_fixed,
                    "planA_2A_4v": pred_2a,
                }
            )
        decoupled_metrics[dname] = {
            "planA_fixed_4v": summarize_3class(recs, "planA_fixed_4v"),
            "planA_2A_4v": summarize_3class(recs, "planA_2A_4v"),
        }

    return {
        "locked_scheme": locked_name,
        "locked_ue104": all_metrics[locked_name],
        "all_schemes": all_metrics,
        "decoupled_2A": decoupled_metrics,
    }, locked_records


def _load_jsonl_cache(path: Path, key_field: str) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            cache[str(obj[key_field])] = obj
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-train", type=Path, default=DEFAULT_V1_TRAIN)
    ap.add_argument("--v1-val", type=Path, default=DEFAULT_V1_VAL)
    ap.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    ap.add_argument("--ue-cache", type=Path, default=DEFAULT_UE_CACHE)
    ap.add_argument("--orig-ue-jsonl", type=Path, default=DEFAULT_ORIG_CACHE)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--vision-batch-size", type=int, default=4)
    ap.add_argument("--eps", type=float, default=0.10)
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load manifests and verify strictly zero SHA-256 overlap
    train_rows = load_v1_jsonl(args.v1_train, deduplicate=True)
    val_rows = load_v1_jsonl(args.v1_val, deduplicate=True)
    ue_index = json.loads((args.ue_cache / "unified_104_index.json").read_text(encoding="utf-8"))
    cat_names = sorted({r["category"] for r in train_rows})
    cat_to_idx = {c: i for i, c in enumerate(cat_names)}

    ue_raw_paths = sorted(
        {(args.ue_cache / item["views"][v]["image_path"]).resolve() for item in ue_index for v in VIEWS_4}
    )
    leak_report = verify_zero_overlap(
        [Path(r["image_path"]) for r in train_rows],
        [Path(r["image_path"]) for r in val_rows],
        ue_raw_paths,
    )
    print(
        f"INIT train_unique={len(train_rows)} val_unique={len(val_rows)} ue_targets={len(ue_index)} "
        f"cats={cat_names} leak_check={leak_report}",
        flush=True,
    )

    with PROMPT_JSONL.open(encoding="utf-8") as fh:
        basis_prompt = json.loads(fh.readline())["messages"][0]["content"][1]["text"]

    # 2. Load frozen Qwen3.5-9B base model once (vision tower + LLM)
    processor = AutoProcessor.from_pretrained(VLM_BASE, local_files_only=True)
    class_token_groups = build_class_token_groups(processor.tokenizer)
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        VLM_BASE, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    ).eval()
    visual_model = base_model.model.visual

    # 3. Extract frozen visual features (cached to disk for reproducibility/resume)
    feat_cache = args.out_dir / "vision_features.pt"
    if feat_cache.exists():
        print(f"Loading cached vision features from {feat_cache}", flush=True)
        feats = torch.load(feat_cache, map_location="cpu")
        tr_pyr, tr_cmp, tr_aug_cmp = feats["tr_pyr"], feats["tr_cmp"], feats["tr_aug_cmp"]
        va_pyr, va_cmp = feats["va_pyr"], feats["va_cmp"]
        ue_pyr, ue_cmp = feats["ue_pyr"], feats["ue_cmp"]
    else:
        tr_imgs = [Image.open(r["image_path"]).convert("RGB") for r in train_rows]
        tr_pyr, tr_cmp = extract_vision_features_batch(
            visual_model, processor.image_processor, tr_imgs, args.vision_batch_size, "v1_train"
        )
        tr_aug_imgs = [augment_image(im, idx, VIS_SIZE) for idx, im in enumerate(tr_imgs)]
        _, tr_aug_cmp = extract_vision_features_batch(
            visual_model, processor.image_processor, tr_aug_imgs, args.vision_batch_size, "v1_train_aug"
        )
        del tr_imgs, tr_aug_imgs

        va_imgs = [Image.open(r["image_path"]).convert("RGB") for r in val_rows]
        va_pyr, va_cmp = extract_vision_features_batch(
            visual_model, processor.image_processor, va_imgs, args.vision_batch_size, "v1_val"
        )
        del va_imgs

        ue_imgs = [load_ue_view_image(args.ue_cache, item["views"][v]) for item in ue_index for v in VIEWS_4]
        ue_pyr, ue_cmp = extract_vision_features_batch(
            visual_model, processor.image_processor, ue_imgs, args.vision_batch_size, "ue104_416"
        )
        del ue_imgs

        torch.save(
            {
                "tr_pyr": tr_pyr,
                "tr_cmp": tr_cmp,
                "tr_aug_cmp": tr_aug_cmp,
                "va_pyr": va_pyr,
                "va_cmp": va_cmp,
                "ue_pyr": ue_pyr,
                "ue_cmp": ue_cmp,
            },
            feat_cache,
        )
        torch.cuda.empty_cache()

    # 4. Fit visual probe heads strictly on V1 train, tune hyperparams on V1 val
    head_bundle, val_vis_probs, head_meta = fit_visual_heads(
        tr_pyr,
        tr_cmp,
        tr_aug_cmp,
        [r["grade"] for r in train_rows],
        [cat_to_idx[r["category"]] for r in train_rows],
        va_pyr,
        va_cmp,
        [r["grade"] for r in val_rows],
        [cat_to_idx[r["category"]] for r in val_rows],
        cat_names,
        device="cuda",
    )
    torch.save(head_bundle, args.out_dir / "visual_heads.pt")
    print(f"VISUAL_HEADS_FITTED {json.dumps(head_meta, ensure_ascii=False)}", flush=True)

    # Predict visual probes on UE 104 (blind: no UE labels used)
    ue_vis_probs = predict_visual_heads(head_bundle, ue_pyr, ue_cmp)
    torch.cuda.empty_cache()

    # 5. Attach locked LoRA adapter for single-image deterministic (batch_size=1) inference
    lora_model = PeftModel.from_pretrained(base_model, args.adapter).eval()

    # 5a. V1 val 90 LoRA inference (orig, typed, soft) -> pre-lock scheme strictly on V1 val!
    val_lora_jsonl = args.out_dir / "v1_val90_lora.jsonl"
    val_lora_cache = _load_jsonl_cache(val_lora_jsonl, "sample_id")
    val_channel_probs: list[dict[str, list[float]]] = []
    t_val = time.time()
    with val_lora_jsonl.open("a", encoding="utf-8") as fout:
        for i, row in enumerate(val_rows):
            sid = row["sample_id"]
            pred_cat = cat_names[max(range(len(cat_names)), key=lambda c: val_vis_probs["pc"][i][c])]
            if sid in val_lora_cache:
                rec = val_lora_cache[sid]
            else:
                im_raw = Image.open(row["image_path"]).convert("RGB")
                im_hi = im_raw.resize(HIGH_RES_SIZE, LANCZOS)
                im_soft = apply_soft_edge_mask(im_hi)
                focus_prompt = build_focus_prompt(basis_prompt, pred_cat)
                res_orig = infer_lora_single(lora_model, processor, class_token_groups, im_raw, basis_prompt)
                res_typed = infer_lora_single(lora_model, processor, class_token_groups, im_hi, focus_prompt)
                res_soft = infer_lora_single(lora_model, processor, class_token_groups, im_soft, focus_prompt)
                rec = {
                    "sample_id": sid,
                    "severity": row["severity"],
                    "category": row["category"],
                    "pred_category": pred_cat,
                    "orig": res_orig,
                    "typed": res_typed,
                    "soft": res_soft,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
            val_channel_probs.append(
                {
                    "orig": rec["orig"]["probs"],
                    "typed": rec["typed"]["probs"],
                    "soft": rec["soft"]["probs"],
                    "visual": val_vis_probs["visual"][i],
                }
            )
            if (i + 1) % 15 == 0 or (i + 1) == len(val_rows):
                print(f"  [v1_val_lora] {i + 1}/{len(val_rows)} elapsed={time.time() - t_val:.1f}s", flush=True)

    lock_info = select_locked_scheme(val_channel_probs, [r["grade"] for r in val_rows], eps=args.eps)
    (args.out_dir / "lock.json").write_text(json.dumps(lock_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"LOCKED_ON_V1_VAL scheme={lock_info['locked_scheme']} val={lock_info['val_summary']['label']}",
        flush=True,
    )

    # 5b. UE 104 4-view LoRA inference (reuse orig from frozen baseline JSONL; run typed & soft fresh)
    orig_ue_map: dict[str, dict[str, Any]] = {}
    if args.orig_ue_jsonl.exists():
        for line in args.orig_ue_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                orig_ue_map[r["target_id"]] = r["per_view"]
        print(f"Reusing cached UE 104 orig probs for {len(orig_ue_map)} targets from {args.orig_ue_jsonl}", flush=True)

    ue_lora_jsonl = args.out_dir / "ue104_typed_soft_lora.jsonl"
    ue_lora_cache = _load_jsonl_cache(ue_lora_jsonl, "target_id")
    per_target_views: dict[str, dict[str, dict[str, list[float]]]] = {}
    t_ue = time.time()

    with ue_lora_jsonl.open("a", encoding="utf-8") as fout:
        for t_idx, item in enumerate(ue_index):
            tid = item["target_id"]
            if tid in ue_lora_cache:
                ue_rec = ue_lora_cache[tid]
            else:
                ue_rec = {
                    "target_id": tid,
                    "scene": item["scene"],
                    "category": item["category"],
                    "severity": item["severity"],
                    "views": {},
                }
                for v_i, vkey in enumerate(VIEWS_4):
                    flat_idx = t_idx * len(VIEWS_4) + v_i
                    pred_cat = cat_names[
                        max(range(len(cat_names)), key=lambda c: ue_vis_probs["pc"][flat_idx][c])
                    ]
                    im_raw = load_ue_view_image(args.ue_cache, item["views"][vkey])
                    im_hi = im_raw.resize(HIGH_RES_SIZE, LANCZOS)
                    im_soft = apply_soft_edge_mask(im_hi)
                    focus_prompt = build_focus_prompt(basis_prompt, pred_cat)

                    if tid in orig_ue_map and vkey in orig_ue_map[tid]:
                        res_orig = orig_ue_map[tid][vkey]
                    else:
                        res_orig = infer_lora_single(lora_model, processor, class_token_groups, im_raw, basis_prompt)
                    res_typed = infer_lora_single(lora_model, processor, class_token_groups, im_hi, focus_prompt)
                    res_soft = infer_lora_single(lora_model, processor, class_token_groups, im_soft, focus_prompt)
                    ue_rec["views"][vkey] = {
                        "pred_category": pred_cat,
                        "orig": res_orig,
                        "typed": res_typed,
                        "soft": res_soft,
                    }
                fout.write(json.dumps(ue_rec, ensure_ascii=False) + "\n")
                fout.flush()

            per_target_views[tid] = {}
            for v_i, vkey in enumerate(VIEWS_4):
                flat_idx = t_idx * len(VIEWS_4) + v_i
                vrec = ue_rec["views"][vkey]
                per_target_views[tid][vkey] = {
                    "orig": vrec["orig"]["probs"],
                    "typed": vrec["typed"]["probs"],
                    "soft": vrec["soft"]["probs"],
                    "visual": ue_vis_probs["visual"][flat_idx],
                    "vis_ridge": ue_vis_probs["ridge"][flat_idx],
                    "vis_mlp": ue_vis_probs["mlp"][flat_idx],
                    "vis_ordinal": ue_vis_probs["ordinal"][flat_idx],
                    "vis_aug_head": ue_vis_probs["aug_head"][flat_idx],
                    "vis_pyramid": ue_vis_probs["pyramid"][flat_idx],
                    "vis_by_type": ue_vis_probs["by_type"][flat_idx],
                }

            if (t_idx + 1) % 10 == 0 or (t_idx + 1) == len(ue_index):
                print(f"  [ue104_lora] {t_idx + 1}/{len(ue_index)} elapsed={time.time() - t_ue:.1f}s", flush=True)

    # 6. Evaluate UE 104 across all ablations and locked scheme (strictly after lock.json written!)
    ue_results, locked_records = evaluate_ue104_combinations(ue_index, per_target_views, lock_info, eps=args.eps)

    # Blind category prediction accuracy on UE 104 views (diagnostic only)
    ue_cat_hits = {v: 0 for v in VIEWS_4}
    for t_idx, item in enumerate(ue_index):
        gt_c = cat_to_idx.get(item["category"], -1)
        for v_i, vkey in enumerate(VIEWS_4):
            flat_idx = t_idx * len(VIEWS_4) + v_i
            pred_c = max(range(len(cat_names)), key=lambda c: ue_vis_probs["pc"][flat_idx][c])
            if pred_c == gt_c:
                ue_cat_hits[vkey] += 1

    summary = {
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t_start, 1),
        "v1_train": str(args.v1_train),
        "v1_val": str(args.v1_val),
        "adapter": str(args.adapter),
        "ue_cache": str(args.ue_cache),
        "eps": args.eps,
        "leak_check": leak_report,
        "visual_heads": head_meta,
        "ue104_blind_category_acc": {
            v: f"{ue_cat_hits[v]}/{len(ue_index)} ({ue_cat_hits[v] / len(ue_index) * 100.0:.1f}%)"
            for v in VIEWS_4
        },
        "lock": lock_info,
        "ue104": ue_results,
    }
    (args.out_dir / "summary_dual_channel_2a.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (args.out_dir / "locked_predictions_104.jsonl").open("w", encoding="utf-8") as fout:
        for rec in locked_records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("\n=== SUMMARY (UE 104 overall 3-class D0/D1/D2) ===", flush=True)
    for name in (
        "orig",
        "visual",
        "typed",
        "soft",
        "orig_visual_linear",
        "visual_typed_soft_linear",
        "visual_orig_typed_soft_linear",
        lock_info["locked_scheme"],
    ):
        if name in ue_results["all_schemes"]:
            m = ue_results["all_schemes"][name]
            print(
                f"  {name:30s} | 30m={m['30m_crop']['label']} | 10m={m['10m_full']['label']} "
                f"| fixed4v={m['planA_fixed_4v']['label']} | 2A_4v={m['planA_2A_4v']['label']}",
                flush=True,
            )
    for dname, dm in ue_results["decoupled_2A"].items():
        print(
            f"  {dname:30s} | fixed4v={dm['planA_fixed_4v']['label']} | 2A_4v={dm['planA_2A_4v']['label']}",
            flush=True,
        )
    print("DUAL_CHANNEL_2A_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
