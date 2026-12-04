"""Quality checks shared by live and replayed damage inspection captures."""

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CaptureQualityConfig:
    min_safe_depth_m: float = 3.0
    hard_clip_depth_m: float = 1.6
    min_valid_depth_ratio: float = 0.55
    hard_invalid_depth_ratio: float = 0.25
    near_clip_pixel_ratio_max: float = 0.12
    hard_near_clip_pixel_ratio: float = 0.25
    border_margin_norm: float = 0.04
    min_target_span_px: float = 90.0
    max_view_angle_deg: float = 75.0
    backstep_margin_m: float = 1.5


@dataclass
class CaptureQualityResult:
    decision: str
    reasons: list[str]
    backstep_m: float
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CAPTURE_QUALITY_FIELDS = (
    "min_depth_m", "valid_depth_ratio", "near_clip_ratio", "target_bbox_norm",
    "part_uv_norm", "target_span_px", "view_angle_deg", "clipped_hint", "clip_risk_hint",
)


def evaluate_capture_quality(
    depth_arr: np.ndarray | None = None,
    *,
    min_depth_m: float | None = None,
    valid_depth_ratio: float | None = None,
    near_clip_ratio: float | None = None,
    target_bbox_norm: tuple[float, float, float, float] | None = None,
    part_uv_norm: tuple[float, float] | None = None,
    target_span_px: float | None = None,
    view_angle_deg: float | None = None,
    clipped_hint: bool = False,
    clip_risk_hint: bool = False,
    config: CaptureQualityConfig | None = None,
) -> CaptureQualityResult:
    """Score supplied evidence. Use robust foreground depth for image thresholds."""
    cfg = config or CaptureQualityConfig()
    p05 = None
    measured_min = min_depth_m
    if depth_arr is not None:
        depth = np.asarray(depth_arr)
        if depth.dtype == np.float16:
            # NumPy's percentile rank can overflow on a full float16 depth frame.
            depth = depth.astype(np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        valid = np.isfinite(depth) & (depth > 0.0) & (depth < 500.0)
        depths = depth[valid]
        if valid_depth_ratio is None:
            valid_depth_ratio = depths.size / max(1, depth.size)
        if near_clip_ratio is None:
            near_clip_ratio = np.count_nonzero(depths < cfg.min_safe_depth_m) / max(1, depth.size)
        if depths.size:
            if measured_min is None:
                measured_min = float(depths.min())
            p05 = float(np.percentile(depths, 5))
            if depth.ndim == 2:
                h, w = depth.shape
                middle = np.s_[h // 4 : h - h // 4, w // 4 : w - w // 4]
                center = depth[middle][valid[middle]]
                if center.size:
                    p05 = min(p05, float(np.percentile(center, 5)))

    guard = min_depth_m if min_depth_m is not None else p05
    hard, soft = [], []
    if guard is not None and guard < cfg.hard_clip_depth_m:
        hard.append("hard_clip_too_close")
    elif clip_risk_hint or (guard is not None and guard < cfg.min_safe_depth_m):
        soft.append("too_close_clip_risk")
    if valid_depth_ratio is not None:
        if valid_depth_ratio < cfg.hard_invalid_depth_ratio:
            hard.append("hard_low_valid_depth")
        elif valid_depth_ratio < cfg.min_valid_depth_ratio:
            soft.append("low_valid_depth_ratio")
    if near_clip_ratio is not None:
        if near_clip_ratio > cfg.hard_near_clip_pixel_ratio:
            hard.append("hard_near_clip_pixel_ratio")
        elif near_clip_ratio > cfg.near_clip_pixel_ratio_max and "too_close_clip_risk" not in soft:
            soft.append("too_close_clip_risk")

    clearances = []
    bbox_clipped = clipped_hint
    if target_bbox_norm is not None:
        u0, v0, u1, v1 = target_bbox_norm
        margin = min(u0, v0, 1.0 - u1, 1.0 - v1)
        clearances.append(margin)
        if u1 <= 0.0 or v1 <= 0.0 or u0 >= 1.0 or v0 >= 1.0:
            hard.append("target_out_of_frame")
        elif margin < cfg.border_margin_norm:
            bbox_clipped = True
    if bbox_clipped:
        soft.append("target_border_clipped")
    if part_uv_norm is not None:
        u, v = part_uv_norm
        margin = min(u, v, 1.0 - u, 1.0 - v)
        clearances.append(margin)
        if margin < cfg.border_margin_norm:
            soft.append("part_out_of_frame")
    if target_span_px is not None and target_span_px < cfg.min_target_span_px:
        soft.append("target_span_too_small")
    if view_angle_deg is not None and abs(view_angle_deg) > cfg.max_view_angle_deg:
        soft.append("extreme_view_angle")

    metrics = {
        "min_depth_m": measured_min,
        "p05_depth_m": p05,
        "valid_depth_ratio": valid_depth_ratio,
        "near_clip_ratio": near_clip_ratio,
        "border_clearance_norm": min(clearances) if clearances else None,
        "target_span_px": target_span_px,
        "view_angle_deg": view_angle_deg,
    }
    metrics = {
        key: float(value) if value is not None and math.isfinite(value) else None
        for key, value in metrics.items()
    }
    backstep = cfg.backstep_margin_m
    if guard is not None:
        backstep += max(0.0, cfg.min_safe_depth_m - guard)
    return CaptureQualityResult(
        "reject" if hard else "recapture_backstep" if soft else "accept",
        hard + soft,
        max(0.01, backstep) if soft and not hard else 0.0,
        metrics,
    )
