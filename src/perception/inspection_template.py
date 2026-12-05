"""Image-only reference crops and first-view registration for part inspection."""

from pathlib import Path

import cv2
import numpy as np


def pixel_box(roi, shape):
    """Convert a normalized box to an enclosing, half-open image rectangle."""
    roi = np.asarray(roi, dtype=float)
    if (roi.shape != (4,) or not np.isfinite(roi).all() or np.any(roi < 0)
            or np.any(roi > 1) or np.any(roi[:2] >= roi[2:])):
        raise ValueError(f"Invalid normalized ROI: {roi}")
    h, w = shape[:2]
    return np.r_[np.floor(roi[:2] * [w, h]), np.ceil(roi[2:] * [w, h])].astype(int)


def crop_image(image, roi):
    x0, y0, x1, y1 = pixel_box(roi, image.shape)
    return image[y0:y1, x0:x1]


def write_inspection_template(out_dir, image, part_roi, whole_roi=None, old_roi=None):
    """Save the unscaled part crop and full-size RGB overlay."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay = image.copy()
    for roi, color in ((whole_roi, (245, 205, 56)), (old_roi, (190, 75, 235)), (part_roi, (45, 245, 75))):
        if roi is not None:
            x0, y0, x1, y1 = pixel_box(roi, image.shape)
            cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), color, 3, cv2.LINE_AA)
    paths = {"damage_template": out_dir / "damage_template.jpg",
             "round1_roi_overlay": out_dir / "round1_roi_overlay.jpg"}
    images = (crop_image(image, part_roi), overlay)
    for path, output in zip(paths.values(), images):
        if not cv2.imwrite(str(path), output, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"Failed to write {path}")
    return {key: str(path) for key, path in paths.items()}


def register_reference_rois(reference, current, part_roi, whole_roi):
    """Transfer reference boxes using an image-only similarity fit with inlier checks."""
    if np.array_equal(reference, current):
        return list(part_roi), list(whole_roi), {"inliers": None, "identity": True}

    sift = cv2.SIFT_create(nfeatures=1800)
    source_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    dest_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    mask = np.zeros(source_gray.shape, np.uint8)
    whole = np.asarray(whole_roi)
    support = np.clip(whole + np.r_[-0.12 * (whole[2:] - whole[:2]), 0.12 * (whole[2:] - whole[:2])], 0, 1)
    x0, y0, x1, y1 = pixel_box(support, mask.shape)
    mask[y0:y1, x0:x1] = 255
    source, src_desc = sift.detectAndCompute(source_gray, mask)
    dest, dst_desc = sift.detectAndCompute(dest_gray, None)
    if src_desc is None or dst_desc is None or len(dst_desc) < 2:
        return None
    matcher = cv2.BFMatcher()
    forward = matcher.knnMatch(src_desc, dst_desc, k=2)
    reverse = {match.queryIdx: match.trainIdx for match in matcher.match(dst_desc, src_desc)}
    good = [a for pair in forward if len(pair) == 2 for a, b in [pair]
            if a.distance < 0.75 * b.distance and reverse.get(a.trainIdx) == a.queryIdx]
    if len(good) < 8:
        return None
    src = np.array([source[m.queryIdx].pt for m in good])
    dst = np.array([dest[m.trainIdx].pt for m in good])
    transform, mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=4.0)
    if mask is None:
        return None
    inliers = mask.ravel().astype(bool)
    scale = float(np.linalg.norm(transform[:, 0]))
    if inliers.sum() < max(8, 0.5 * len(good)) or not 0.4 <= scale <= 2.5:
        return None
    if np.any(np.ptp(src[inliers], axis=0) < 0.24 * np.array([x1 - x0, y1 - y0])):
        return None

    def transfer(roi):
        l, t, r, b = roi
        corners = np.array([[l, t], [r, t], [r, b], [l, b]]) * reference.shape[1::-1]
        uv = (corners @ transform[:, :2].T + transform[:, 2]) / current.shape[1::-1]
        return np.r_[uv.min(axis=0), uv.max(axis=0)]

    part = transfer(part_roi)
    if np.any(part < -0.01) or np.any(part > 1.01):
        return None
    return np.clip(part, 0, 1).tolist(), np.clip(transfer(whole_roi), 0, 1).tolist(), {
        "inliers": int(inliers.sum()), "matches": len(good), "scale": round(scale, 4),
    }
