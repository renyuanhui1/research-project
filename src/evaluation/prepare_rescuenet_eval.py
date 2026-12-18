#!/usr/bin/env python3
"""Prepare a strictly objective, zero-cherry-picking RescueNet official test-set benchmark.

Source: Official RescueNet (Rahnemoonfar et al., Scientific Data 2023, Figshare 6647354)
repackaged losslessly as `isp-uv-es/rescuenet-taco` (official test split = 450 frames).

Label mapping (RescueNet official 11-class segmentation legend):
  - Class 2 (Building_No_Damage)         -> D0
  - Class 3 (Building_Minor_Damage)      -> D1
  - Class 4 (Building_Major_Damage) +
    Class 5 (Building_Total_Destruction) -> D2

Protocol (100% mask-geometry driven, zero RGB cherry-picking):
  1. Download all 450 official test-split pixel masks (`label.tif`) via exact TACO byte ranges.
  2. Extract 8-connected building instances per damage group (D0: {2}, D1: {3}, D2: {4,5}).
  3. Apply fixed geometric cleanliness criteria:
     - Bounding box width & height >= min_side_px (default 120 px)
     - Mask area >= min_area_px (default 15,000 px^2)
     - Edge margin >= border_margin_px (default 20 px) on all 4 image borders
     - Square context crop (side = crop_scale * max(bw, bh), clamped to image) has
       conflicting-grade building pixels <= max_conflict_ratio * target_area (default 0.15)
       and same-grade non-target building pixels <= max_other_same_ratio * target_area (default 0.35).
  4. Select either all clean instances or a deterministic stratified balanced subset (fixed seed),
     fetch only the corresponding official test RGB frames via byte ranges, and export cropped
     instance JPEG images + manifest JSON ready for zero-shot / LoRA evaluation.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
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
                [
                    "curl",
                    "-fsSL",
                    "--max-time",
                    "45",
                    "-r",
                    f"{offset}-{offset + size - 1}",
                    url,
                ],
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


def load_test_records(sample_tbl: Any, child_tbl: Any) -> list[dict[str, Any]]:
    splits = sample_tbl["ml:split"].to_pylist()
    curr_ids = sample_tbl["internal:current_id"].to_pylist()
    src_files = sample_tbl["internal:source_file"].to_pylist()
    img_ids = sample_tbl["ml:image_id"].to_pylist()
    dmg_lvs = sample_tbl["ml:damage_level"].to_pylist()
    heights = sample_tbl["ml:height"].to_pylist()
    widths = sample_tbl["ml:width"].to_pylist()
    class_fracs = sample_tbl["ml:class_frac"].to_pylist()

    test_map: dict[tuple[str, int], dict[str, Any]] = {}
    for i, sp in enumerate(splits):
        if sp == "test":
            key = (str(src_files[i]), int(curr_ids[i]))
            test_map[key] = {
                "parent_id": key[1],
                "source_file": key[0],
                "image_id": str(img_ids[i]),
                "frame_damage_level": int(dmg_lvs[i]),
                "height": int(heights[i]),
                "width": int(widths[i]),
                "class_frac": class_fracs[i],
            }

    p_ids = child_tbl["internal:parent_id"].to_pylist()
    rels = child_tbl["internal:relative_path"].to_pylist()
    offs = child_tbl["internal:offset"].to_pylist()
    szs = child_tbl["internal:size"].to_pylist()
    srcs = child_tbl["internal:source_file"].to_pylist()

    for i, pid in enumerate(p_ids):
        key = (str(srcs[i]), int(pid))
        if key not in test_map:
            continue
        rel = str(rels[i])
        slot = "image" if rel.endswith("image.jpg") else ("label" if rel.endswith("label.tif") else None)
        if slot:
            test_map[key][slot] = {
                "relative_path": rel,
                "source_file": str(srcs[i]),
                "offset": int(offs[i]),
                "size": int(szs[i]),
            }

    records = sorted(test_map.values(), key=lambda x: x["image_id"])
    assert len(records) == 450, f"Expected 450 official test frames, got {len(records)}"
    assert all("image" in r and "label" in r for r in records), "Missing image/label slot in test records"
    return records


def download_test_masks(records: list[dict[str, Any]], mask_dir: Path, workers: int = 8) -> None:
    mask_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in records if not (mask_dir / f"{r['image_id']}.tif").is_file()]
    if not todo:
        print(f"All {len(records)} official test masks already cached in {mask_dir}")
        return

    print(f"Downloading {len(todo)}/{len(records)} official test masks (workers={workers})...", flush=True)

    def _job(rec: dict[str, Any]) -> str:
        info = rec["label"]
        raw = fetch_range(f"{BASE_URL}/{info['source_file']}", info["offset"], info["size"])
        out_p = mask_dir / f"{rec['image_id']}.tif"
        out_p.write_bytes(raw)
        return rec["image_id"]

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_job, r) for r in todo]
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 100 == 0 or done == len(todo):
                print(f"  masks {done}/{len(todo)}", flush=True)


def extract_clean_instances(
    records: list[dict[str, Any]],
    mask_dir: Path,
    *,
    min_side_px: int = 120,
    min_area_px: int = 15000,
    border_margin_px: int = 20,
    crop_scale: float = 1.8,
    max_conflict_ratio: float = 0.15,
    max_other_same_ratio: float = 0.35,
) -> list[dict[str, Any]]:
    structure = np.ones((3, 3), dtype=np.int8)
    grade_defs = [
        ("D0", (2,)),
        ("D1", (3,)),
        ("D2", (4, 5)),
    ]
    instances: list[dict[str, Any]] = []

    for rec in records:
        fracs = rec["class_frac"]
        if fracs[2] + fracs[3] + fracs[4] + fracs[5] <= 0.0:
            continue
        mask_p = mask_dir / f"{rec['image_id']}.tif"
        mask = np.asarray(Image.open(mask_p), dtype=np.uint8)
        h, w = mask.shape[:2]

        for grade, cls_ids in grade_defs:
            fg = np.isin(mask, cls_ids)
            if not fg.any():
                continue
            labeled, n_comp = ndimage.label(fg, structure=structure)
            slices = ndimage.find_objects(labeled)
            for comp_idx, slc in enumerate(slices, start=1):
                if slc is None:
                    continue
                ys, xs = slc
                y1, y2 = int(ys.start), int(ys.stop)
                x1, x2 = int(xs.start), int(xs.stop)
                bw, bh = x2 - x1, y2 - y1
                if bw < min_side_px or bh < min_side_px:
                    continue
                if x1 < border_margin_px or y1 < border_margin_px or (w - x2) < border_margin_px or (h - y2) < border_margin_px:
                    continue
                comp_mask = labeled[ys, xs] == comp_idx
                area = int(comp_mask.sum())
                if area < min_area_px:
                    continue

                # Construct square context crop centered on target instance
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                side = int(round(max(bw, bh) * crop_scale))
                side = min(side, w, h)
                half = side / 2.0
                cx1 = int(round(max(0.0, min(w - side, cx - half))))
                cy1 = int(round(max(0.0, min(h - side, cy - half))))
                cx2 = cx1 + side
                cy2 = cy1 + side

                crop_m = mask[cy1:cy2, cx1:cx2]
                other_building_cls = tuple(c for c in (2, 3, 4, 5) if c not in cls_ids)
                conflict_px = int(np.isin(crop_m, other_building_cls).sum())
                if conflict_px > max_conflict_ratio * area:
                    continue

                same_cls_px = int(np.isin(crop_m, cls_ids).sum())
                other_same_px = max(0, same_cls_px - area)
                if other_same_px > max_other_same_ratio * area:
                    continue

                major_px = int((mask[ys, xs][comp_mask] == 4).sum()) if grade == "D2" else 0
                total_px = int((mask[ys, xs][comp_mask] == 5).sum()) if grade == "D2" else 0

                instances.append({
                    "instance_id": f"RN_{rec['image_id']}_{grade}_{comp_idx:02d}",
                    "image_id": rec["image_id"],
                    "severity": grade,
                    "frame_damage_level": rec["frame_damage_level"],
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "crop_xyxy": [cx1, cy1, cx2, cy2],
                    "mask_area_px": area,
                    "crop_fill_ratio": round(area / float(side * side), 4),
                    "conflict_ratio": round(conflict_px / float(area), 4),
                    "other_same_ratio": round(other_same_px / float(area), 4),
                    "d2_subtype": ("total_destruction" if total_px > major_px else "major_damage") if grade == "D2" else None,
                    "image_source": rec["image"],
                })

    return instances


def select_eval_subset(
    instances: list[dict[str, Any]],
    *,
    per_class: int | None,
    max_per_image: int = 1,
    seed: int = 20261217,
) -> list[dict[str, Any]]:
    """Deterministically deduplicate per image (largest clean instance per grade/image) and optionally stratify."""
    rng = random.Random(seed)
    by_img_grade: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for inst in instances:
        by_img_grade[(inst["image_id"], inst["severity"])].append(inst)

    deduped: list[dict[str, Any]] = []
    for key in sorted(by_img_grade):
        group = sorted(by_img_grade[key], key=lambda x: (-x["mask_area_px"], x["instance_id"]))
        deduped.extend(group[:max_per_image])

    if per_class is None:
        return sorted(deduped, key=lambda x: x["instance_id"])

    pools = {grade: [x for x in deduped if x["severity"] == grade] for grade in ("D0", "D1", "D2")}
    min_avail = min(len(v) for v in pools.values())
    if per_class > min_avail:
        raise ValueError(
            f"Requested per_class={per_class} exceeds available pool sizes "
            f"{ {k: len(v) for k, v in pools.items()} }; set --per-class <= {min_avail} or 0 for all."
        )
    selected: list[dict[str, Any]] = []
    for grade in ("D0", "D1", "D2"):
        pool = pools[grade]
        rng.shuffle(pool)
        selected.extend(pool[:per_class])
    return sorted(selected, key=lambda x: x["instance_id"])


def download_and_crop_instances(
    selected: list[dict[str, Any]],
    crops_dir: Path,
    *,
    max_crop_side: int = 1024,
    workers: int = 6,
) -> None:
    crops_dir.mkdir(parents=True, exist_ok=True)
    by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for inst in selected:
        crop_p = crops_dir / f"{inst['instance_id']}.jpg"
        inst["crop_rel_path"] = f"crops/{inst['instance_id']}.jpg"
        if not crop_p.is_file():
            by_img[inst["image_id"]].append(inst)

    if not by_img:
        print(f"All {len(selected)} instance crops already present in {crops_dir}")
        return

    print(f"Fetching {len(by_img)} unique official test RGB frames for {sum(len(v) for v in by_img.values())} crops...", flush=True)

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
            if done % 20 == 0 or done == len(by_img):
                print(f"  rgb frames {done}/{len(by_img)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--meta-dir", type=Path, default=Path("/home/hui/research-project/runs/smoke/rescuenet_meta"))
    ap.add_argument("--per-class", type=int, default=60, help="Stratified balanced instances per class (0 = all)")
    ap.add_argument("--max-per-image", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--scan-only", action="store_true", help="Only download masks and report instance counts")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sample_tbl, child_tbl = ensure_metadata(args.meta_dir)
    records = load_test_records(sample_tbl, child_tbl)
    mask_dir = args.out_dir / "masks"
    download_test_masks(records, mask_dir)

    all_inst = extract_clean_instances(records, mask_dir)
    all_cnt = Counter(x["severity"] for x in all_inst)
    d2_sub = Counter(x["d2_subtype"] for x in all_inst if x["severity"] == "D2")
    print(f"Total clean building instances across 450 test frames: {len(all_inst)} | {dict(sorted(all_cnt.items()))} | D2 subtypes: {dict(d2_sub)}")

    dedup_all = select_eval_subset(all_inst, per_class=None, max_per_image=args.max_per_image, seed=args.seed)
    dedup_cnt = Counter(x["severity"] for x in dedup_all)
    print(f"After max_per_image={args.max_per_image} dedup: {len(dedup_all)} | {dict(sorted(dedup_cnt.items()))}")

    per_cls = None if args.per_class <= 0 else args.per_class
    selected = select_eval_subset(all_inst, per_class=per_cls, max_per_image=args.max_per_image, seed=args.seed)
    sel_cnt = Counter(x["severity"] for x in selected)
    uniq_imgs = len({x["image_id"] for x in selected})
    print(f"Selected benchmark subset: {len(selected)} instances ({dict(sorted(sel_cnt.items()))}) from {uniq_imgs} unique test frames")

    if not args.scan_only:
        download_and_crop_instances(selected, args.out_dir / "crops")
        # Strip byte-offset dict from public manifest for cleanliness
        manifest = {
            "dataset": "RescueNet (Official Test Split, Rahnemoonfar et al., Scientific Data 2023)",
            "source_repo": "isp-uv-es/rescuenet-taco (Figshare 6647354 lossless TACO repackage)",
            "label_mapping": {
                "D0": "Class 2 (Building_No_Damage)",
                "D1": "Class 3 (Building_Minor_Damage)",
                "D2": "Class 4 (Building_Major_Damage) + Class 5 (Building_Total_Destruction)",
            },
            "protocol": {
                "min_side_px": 120,
                "min_area_px": 15000,
                "border_margin_px": 20,
                "crop_scale": 1.8,
                "max_conflict_ratio": 0.15,
                "max_other_same_ratio": 0.35,
                "max_per_image": args.max_per_image,
                "per_class": per_cls,
                "seed": args.seed,
            },
            "pool_counts": {"all_clean": dict(sorted(all_cnt.items())), "deduped": dict(sorted(dedup_cnt.items()))},
            "selected_counts": dict(sorted(sel_cnt.items())),
            "total_selected": len(selected),
            "unique_test_frames": uniq_imgs,
            "instances": [{k: v for k, v in inst.items() if k != "image_source"} for inst in selected],
        }
        (args.out_dir / "rescuenet_eval_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Wrote manifest to {args.out_dir / 'rescuenet_eval_manifest.json'}")


if __name__ == "__main__":
    main()
