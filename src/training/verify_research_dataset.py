#!/usr/bin/env python3
"""Independently verify manifests, source fingerprints, images and VLM exports.

Pillow is optional unless --decode-images is requested. No files are changed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def verify(directory, decode_images=False):
    rows = read_rows(directory / "manifest.jsonl")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    require(len(rows) == summary["samples"], "Manifest count mismatch")
    require(len({r["uid"] for r in rows}) == len(rows), "Repeated manifest UID")
    require(dict(Counter(r["split"] for r in rows)) == summary["by_split"], "Split count mismatch")
    for source in summary["source_snapshots"]:
        require(sha256(Path(source["path"])) == source["sha256"], f"Source modified: {source['path']}")
    fields = ("scene_group", "split_group", "image_sha256")
    partitions = {field: {} for field in fields}
    image_splits = {r["image_sha256"]: r["split"] for r in rows}
    for row in rows:
        require(row["source_batch"] in ("20261008", "20261014"), "Unexpected batch")
        require(row["source_batch"] != "20261014" or row["split"] == "train", "14 outside training")
        require(not any("20261007" in p for p in row["references"]), "Known 07 reference in manifest")
        for field in fields:
            require(partitions[field].get(row[field], row["split"]) == row["split"], f"Cross-split {field}")
            partitions[field][row[field]] = row["split"]
        for h in row["reference_hashes"]:
            require(image_splits.get(h, row["split"]) == row["split"], "Cross-split image reference")
        image = Path(row["image_path"])
        require(sha256(image) == row["image_sha256"], f"Image changed: {image}")
        if decode_images:
            from PIL import Image
            with Image.open(image) as im:
                im.verify()
            with Image.open(image) as im:
                im.load()
                require(im.size == (row["width"], row["height"]), f"Dimension mismatch: {image}")
    quarantine = read_rows(directory / "audit/quarantine_07_lineage.jsonl")
    require(len(quarantine) == summary["quarantined_07_lineage"], "Quarantine count mismatch")
    require(not ({r["uid"] for r in rows} & {r["uid"] for r in quarantine}), "Quarantine included")
    exported = 0
    for split, suffix in (("train", "train"), ("validation", "val_a"), ("test", "test_a")):
        expected = [r for r in rows if r["split"] == split]
        require(read_rows(directory / "splits" / f"{split}.jsonl") == expected, f"Split file mismatch: {split}")
        for fmt in ("level", "basis"):
            path = directory / "vlm" / f"lora_{suffix}{'_basis' if fmt == 'basis' else ''}.jsonl"
            messages = read_rows(path)
            require(len(messages) == len(expected), f"Export count mismatch: {path}")
            for sample, row in zip(messages, expected):
                require(sample["meta"]["sample_id"] == row["uid"], "Export UID mismatch")
                user, assistant = sample["messages"]
                require(user["role"] == "user" and assistant["role"] == "assistant", "Role mismatch")
                require(user["content"][0]["image"] == row["image_path"], "Image path mismatch")
                answer = json.loads(assistant["content"])
                require(answer["damage_level"] == row["damage_level"], "Answer grade mismatch")
                require(set(answer) == ({"damage_level", "判断依据"} if fmt == "basis" else {"damage_level"}), "Answer keys mismatch")
                if fmt == "basis":
                    require(answer["判断依据"] == row["visible_evidence"], "Evidence mismatch")
            exported += len(messages)
    require(not list((directory / "vlm").glob("*val_b*")), "Unexpected external validation export")
    return {"status": "passed", "manifest_images": len(rows), "source_fingerprints_unchanged": True,
            "image_hashes_rechecked": len(rows), "images_decoded": len(rows) if decode_images else 0,
            "vlm_files": 6, "vlm_records_checked": exported,
            "quarantined_07_lineage": len(quarantine), "group_hash_reference_separation": "passed",
            "semantic_label_review": "not_done", "UE_reference_identity": "unresolved"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--decode-images", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.dataset_dir, args.decode_images), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
