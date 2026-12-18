#!/usr/bin/env python3
"""Prepare official RescueNet train & validation building-crop splits (strictly disjoint from test).

Uses the exact same geometric extraction criteria as `prepare_rescuenet_eval.py` (which built
the frozen 202-crop official test benchmark), pulling ONLY from `ml:split == 'train'` (3,595 frames)
and `ml:split == 'validation'` (449 frames).

Zero leakage guarantees:
  - Asserts zero image_id overlap between train, validation, and the frozen test manifest.
  - Fetches masks in deterministic shuffled batches per split until balanced per-class quotas
    (`train_per_class`, `val_per_class`) are met, minimizing unnecessary network transfer while
    remaining 100% objective (zero RGB cherry-picking).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import time
from typing import Any

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from scipy import ndimage


BASE_URL = "https://hf-mirror.com/datasets/isp-uv-es/rescuenet-taco/resolve/main"
META_FILES = ("COLLECTION.json", "sample.parquet", "children.parquet")


def fetch_range(url: str, offset: int, size: int, retries: int = 4) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            return subprocess.check_output(
                ["curl", "-fsSL", "--max-time", "45", "-r", f"{offset}-{offset + size - 1}", url],
                stderr=subprocess.PIPE,
            )
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {url} [{offset}..{offset + size - 1}]: {last_err}")


def ensure_metadata(meta_dir: Path) -> tuple[Any, Any]:
    meta_dir.mkdir(parents=True, exist_ok=True)
    for fname in META_FILES:
        dst = meta_dir / fname
        if not dst.is_file() or dst.stat().st_size == 0:
            subprocess.check_call(
                ["curl", "-fsSL", "--retry", "4", "--retry-delay", "2", f"{BASE_URL}/.tacocat/{fname}", "-o", str(dst)]
            )
    return pq.read_table(meta_dir / "sample.parquet"), pq.read_table(meta_dir / "children.parquet")


def load_split_records(sample_tbl: Any, child_tbl: Any, split_name: str) -> list[dict[str, Any]]:
    splits = sample_tbl["ml:split"].to_pylist()
    curr_ids = sample_tbl["internal:current_id"].to_pylist()
    src_files = sample_tbl["internal:source_file"].to_pylist()
    img_ids = sample_tbl["ml:image_id"].to_pylist()
    dmg_lvs = sample_tbl["ml:damage_level"].to_pylist()
    class_fracs = sample_tbl["ml:class_frac"].to_pylist()

    rec_map: dict[tuple[str, int], dict[str, Any]] = {}
    for i, sp in enumerate(splits):
        if sp != split_name:
            continue
        fracs = class_fracs[i]
        # Skip frames with zero building pixels upfront (saves network & time)
        if fracs[2] + fracs[3] + fracs[4] + fracs[5] <= 0.0:
            continue
        key = (str(src_files[i]), int(curr_ids[i]))
        rec_map[key] = {
            "parent_id": key[1],
            "source_file": key[0],
            "image_id": str(img_ids[i]),
            "split": split_name,
            "frame_damage_level": int(dmg_lvs[i]),
            "class_frac": fracs,
        }

    p_ids = child_tbl["internal:parent_id"].to_pylist()
    rels = child_tbl["internal:relative_path"].to_pylist()
    offs = child_tbl["internal:offset"].to_pylist()
    szs = child_tbl["internal:size"].to_pylist()
    srcs = child_tbl["internal:source_file"].to_pylist()

    for i, pid in enumerate(p_ids):
        key = (str(srcs[i]), int(pid))
        if key not in rec_map:
            continue
        rel = str(rels[i])
        slot = "image" if rel.endswith("image.jpg") else ("label" if rel.endswith("label.tif") else None)
        if slot:
            rec_map[key][slot] = {
                "relative_path": rel,
                "source_file": str(srcs[i]),
                "offset": int(offs[i]),
                "size": int(szs[i]),
            }

    records = sorted(rec_map.values(), key=lambda x: x["image_id"])
    assert all("image" in r and "label" in r for r in records), f"Missing image/label slot in {split_name}"
    return records


def extract_instances_from_mask(
    rec: dict[str, Any],
    mask: np.ndarray,
    *,
    min_side_px: int = 120,
    min_area_px: int = 15000,
    border_margin_px: int = 20,
    crop_scale: float = 1.8,
    max_conflict_ratio: float = 0.15,
    max_other_same_ratio: float = 0.35,
) -> list[dict[str, Any]]:
    structure = np.ones((3, 3), dtype=np.int8)
    grade_defs = [("D0", (2,)), ("D1", (3,)), ("D2", (4, 5))]
    h, w = mask.shape[:2]
    found: list[dict[str, Any]] = []

    for grade, cls_ids in grade_defs:
        fg = np.isin(mask, cls_ids)
        if not fg.any():
            continue
        labeled, _ = ndimage.label(fg, structure=structure)
        slices = ndimage.find_objects(labeled)
        best_for_grade: dict[str, Any] | None = None
        for comp_idx, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            ys, xs = slc
            y1, y2, x1, x2 = int(ys.start), int(ys.stop), int(xs.start), int(xs.stop)
            bw, bh = x2 - x1, y2 - y1
            if bw < min_side_px or bh < min_side_px:
                continue
            if x1 < border_margin_px or y1 < border_margin_px or (w - x2) < border_margin_px or (h - y2) < border_margin_px:
                continue
            comp_mask = labeled[ys, xs] == comp_idx
            area = int(comp_mask.sum())
            if area < min_area_px:
                continue

            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            side = min(int(round(max(bw, bh) * crop_scale)), w, h)
            half = side / 2.0
            cx1 = int(round(max(0.0, min(w - side, cx - half))))
            cy1 = int(round(max(0.0, min(h - side, cy - half))))
            cx2, cy2 = cx1 + side, cy1 + side

            crop_m = mask[cy1:cy2, cx1:cx2]
            other_cls = tuple(c for c in (2, 3, 4, 5) if c not in cls_ids)
            conflict_px = int(np.isin(crop_m, other_cls).sum())
            if conflict_px > max_conflict_ratio * area:
                continue
            same_cls_px = int(np.isin(crop_m, cls_ids).sum())
            other_same_px = max(0, same_cls_px - area)
            if other_same_px > max_other_same_ratio * area:
                continue

            major_px = int((mask[ys, xs][comp_mask] == 4).sum()) if grade == "D2" else 0
            total_px = int((mask[ys, xs][comp_mask] == 5).sum()) if grade == "D2" else 0
            cand = {
                "instance_id": f"RN_{rec['split'][:2].upper()}_{rec['image_id']}_{grade}_{comp_idx:02d}",
                "image_id": rec["image_id"],
                "split": rec["split"],
                "severity": grade,
                "bbox_xyxy": [x1, y1, x2, y2],
                "crop_xyxy": [cx1, cy1, cx2, cy2],
                "mask_area_px": area,
                "conflict_ratio": round(conflict_px / float(area), 4),
                "other_same_ratio": round(other_same_px / float(area), 4),
                "d2_subtype": ("total_destruction" if total_px > major_px else "major_damage") if grade == "D2" else None,
                "image_source": rec["image"],
            }
            if best_for_grade is None or cand["mask_area_px"] > best_for_grade["mask_area_px"]:
                best_for_grade = cand
        if best_for_grade is not None:
            found.append(best_for_grade)
    return found


def collect_balanced_split(
    records: list[dict[str, Any]],
    per_class: int,
    seed: int,
    workers: int = 8,
    batch_size: int = 120,
) -> list[dict[str, Any]]:
    """Fetch masks in shuffled batches until each grade reaches `per_class` clean instances."""
    rng = random.Random(seed)
    # Prioritize frames containing rarer classes smoothly by keeping pure deterministic shuffle per grade pool
    order = list(records)
    rng.shuffle(order)

    # Also organize specialized pools for fast completion if one grade lags behind
    buckets: dict[str, list[dict[str, Any]]] = {"D0": [], "D1": [], "D2": []}
    seen_img_ids: set[str] = set()
    cursor = 0

    def _fetch_mask_and_extract(rec: dict[str, Any]) -> list[dict[str, Any]]:
        info = rec["label"]
        raw = fetch_range(f"{BASE_URL}/{info['source_file']}", info["offset"], info["size"])
        mask = np.asarray(Image.open(io.BytesIO(raw)), dtype=np.uint8)
        return extract_instances_from_mask(rec, mask)

    while any(len(buckets[g]) < per_class for g in ("D0", "D1", "D2")) and cursor < len(order):
        # Determine which classes still need samples and filter candidate frames accordingly
        needed_cls = set()
        if len(buckets["D0"]) < per_class:
            needed_cls.add(2)
        if len(buckets["D1"]) < per_class:
            needed_cls.add(3)
        if len(buckets["D2"]) < per_class:
            needed_cls.update((4, 5))

        batch: list[dict[str, Any]] = []
        while cursor < len(order) and len(batch) < batch_size:
            rec = order[cursor]
            cursor += 1
            if rec["image_id"] in seen_img_ids:
                continue
            if any(rec["class_frac"][c] > 0.0 for c in needed_cls):
                seen_img_ids.add(rec["image_id"])
                batch.append(rec)

        if not batch:
            break

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch_mask_and_extract, r) for r in batch]
            for fut in as_completed(futs):
                for inst in fut.result():
                    g = inst["severity"]
                    if len(buckets[g]) < per_class:
                        buckets[g].append(inst)

        print(
            f"  [{records[0]['split']}] scanned={len(seen_img_ids)}/{len(order)} "
            f"collected={{D0:{len(buckets['D0'])}, D1:{len(buckets['D1'])}, D2:{len(buckets['D2'])}}}/{per_class}",
            flush=True,
        )

    selected: list[dict[str, Any]] = []
    for g in ("D0", "D1", "D2"):
        if len(buckets[g]) < per_class:
            raise RuntimeError(
                f"Split {records[0]['split']} only found {len(buckets[g])} clean {g} instances (< {per_class})"
            )
        selected.extend(buckets[g][:per_class])
    return sorted(selected, key=lambda x: x["instance_id"])


def download_and_crop(selected: list[dict[str, Any]], crops_dir: Path, max_crop_side: int = 1024, workers: int = 6) -> None:
    crops_dir.mkdir(parents=True, exist_ok=True)
    by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for inst in selected:
        inst["crop_rel_path"] = f"{crops_dir.name}/{inst['instance_id']}.jpg"
        if not (crops_dir / f"{inst['instance_id']}.jpg").is_file():
            by_img[inst["image_id"]].append(inst)
    if not by_img:
        print(f"  All {len(selected)} crops already present in {crops_dir}", flush=True)
        return

    print(f"  Downloading {len(by_img)} RGB frames for {sum(len(v) for v in by_img.values())} crops into {crops_dir.name}...", flush=True)

    def _job(img_id: str, insts: list[dict[str, Any]]) -> str:
        info = insts[0]["image_source"]
        raw = fetch_range(f"{BASE_URL}/{info['source_file']}", info["offset"], info["size"])
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        for inst in insts:
            crop = im.crop(inst["crop_xyxy"])
            if max(crop.size) > max_crop_side:
                crop.thumbnail((max_crop_side, max_crop_side), Image.Resampling.LANCZOS)
            crop.save(crops_dir / f"{inst['instance_id']}.jpg", quality=92)
        return img_id

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_job, img_id, insts) for img_id, insts in by_img.items()]
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 30 == 0 or done == len(by_img):
                print(f"    {crops_dir.name}: {done}/{len(by_img)} frames", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--test-manifest", type=Path, required=True, help="Frozen test manifest to enforce zero image_id overlap")
    ap.add_argument("--meta-dir", type=Path, default=Path("/home/hui/research-project/runs/evaluation/20261217-rescuenet-trainval/meta"))
    ap.add_argument("--train-per-class", type=int, default=200, help="Balanced clean instances per class from official train split")
    ap.add_argument("--val-per-class", type=int, default=30, help="Balanced clean instances per class from official validation split")
    ap.add_argument("--seed", type=int, default=202612177)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    test_manifest = json.loads(args.test_manifest.read_text(encoding="utf-8"))
    test_img_ids = {x["image_id"] for x in test_manifest["instances"]}

    sample_tbl, child_tbl = ensure_metadata(args.meta_dir)
    train_recs = load_split_records(sample_tbl, child_tbl, "train")
    val_recs = load_split_records(sample_tbl, child_tbl, "validation")
    print(f"Candidate building frames: train={len(train_recs)}, validation={len(val_recs)}, frozen_test_imgs={len(test_img_ids)}", flush=True)

    train_sel = collect_balanced_split(train_recs, per_class=args.train_per_class, seed=args.seed)
    val_sel = collect_balanced_split(val_recs, per_class=args.val_per_class, seed=args.seed + 1)

    train_imgs = {x["image_id"] for x in train_sel}
    val_imgs = {x["image_id"] for x in val_sel}
    assert train_imgs.isdisjoint(test_img_ids), "LEAKAGE: train overlaps frozen test!"
    assert val_imgs.isdisjoint(test_img_ids), "LEAKAGE: validation overlaps frozen test!"
    assert train_imgs.isdisjoint(val_imgs), "LEAKAGE: train overlaps validation!"

    download_and_crop(train_sel, args.out_dir / "crops_train")
    download_and_crop(val_sel, args.out_dir / "crops_val")

    # Byte-level SHA-256 cross-split deduplication audit (hard anti-leakage barrier)
    def _sha256_set(directory: Path) -> set[str]:
        return {hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob("*.jpg")}

    test_crops_dir = args.test_manifest.parent / "crops"
    h_train = _sha256_set(args.out_dir / "crops_train")
    h_val = _sha256_set(args.out_dir / "crops_val")
    h_test = _sha256_set(test_crops_dir)
    assert h_train.isdisjoint(h_test), f"BYTE LEAKAGE: {len(h_train & h_test)} train crops match test crops!"
    assert h_val.isdisjoint(h_test), f"BYTE LEAKAGE: {len(h_val & h_test)} val crops match test crops!"
    assert h_train.isdisjoint(h_val), f"BYTE LEAKAGE: {len(h_train & h_val)} train crops match val crops!"

    payload = {
        "dataset": "RescueNet Official Train & Validation Splits (strictly disjoint from Test)",
        "source_repo": "isp-uv-es/rescuenet-taco (Figshare 6647354)",
        "seed": args.seed,
        "train_counts": dict(Counter(x["severity"] for x in train_sel)),
        "val_counts": dict(Counter(x["severity"] for x in val_sel)),
        "unique_frames": {"train": len(train_imgs), "validation": len(val_imgs), "frozen_test": len(test_img_ids)},
        "zero_overlap_verified": True,
        "sha256_zero_overlap_verified": True,
        "train": [{k: v for k, v in x.items() if k != "image_source"} for x in train_sel],
        "validation": [{k: v for k, v in x.items() if k != "image_source"} for x in val_sel],
    }
    (args.out_dir / "rescuenet_trainval_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"RESCUENET_TRAINVAL_READY train={len(train_sel)} val={len(val_sel)} zero_overlap=True", flush=True)


if __name__ == "__main__":
    main()
