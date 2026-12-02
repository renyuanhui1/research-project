"""Offline tests for the read-only 08+14 subset builder."""
import csv
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from training.build_research_dataset import (
    BATCHES, CATEGORIES, build, digest, excluded_lineage,
    make_sample, validate_splits,
)
from training.verify_research_dataset import verify


class ResearchDatasetTests(unittest.TestCase):
    def fixture(self, root):
        meta = []
        for batch in BATCHES:
            directory = root / batch
            directory.mkdir()
            with (directory / "样本索引_五列.csv").open("w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["编号", "类别", "等级", "描述", "相对路径"])
                for category in CATEGORIES:
                    for i in range(1, 13):
                        for grade in ("D0", "D1", "D2"):
                            sid = f"{category}_{grade}_{i:03}"
                            relative = f"images/{sid}.png"
                            image = directory / relative
                            image.parent.mkdir(exist_ok=True)
                            # Tests exercise header validation, not image decoding.
                            image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 16, 16) + f"{batch}/{sid}".encode())
                            writer.writerow([sid, category, grade, "可见依据", relative])
                            if batch == "20261014":
                                refs = ["D:/source/20261007/images/test.png"] if i == 1 else ["C:/reference/UE.png"]
                                meta.append({"sample_id": sid, "category": category, "observed_grade": grade,
                                             "image_path": relative, "image_sha256": digest(image), "width": 16, "height": 16,
                                             "generation_input_images": refs, "generation_input_sha256": [],
                                             "damaged_parts": [] if grade == "D0" else ["侧板"], "observed_view": "oblique"})
            if batch == "20261014":
                (directory / "标注.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in meta))

    def test_build_counts_reproducibility_and_no_07_access(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "sources"
            root.mkdir()
            self.fixture(root)
            self.assertFalse((root / "20261007").exists())
            before = {str(p): digest(p) for p in root.rglob("*") if p.is_file()}
            result = build(root, base / "out")
            self.assertEqual(result["samples"], 414)
            self.assertEqual(result["quarantined_07_lineage"], 18)
            self.assertEqual(result["by_split"], {"train": 234, "validation": 90, "test": 90})
            self.assertEqual(before, {str(p): digest(p) for p in root.rglob("*") if p.is_file()})
            build(root, base / "out2")
            self.assertEqual((base / "out/manifest.jsonl").read_bytes(), (base / "out2/manifest.jsonl").read_bytes())
            self.assertFalse(any((base / "out/vlm").glob("*val_b*")))
            self.assertEqual(verify(base / "out")["status"], "passed")
            image = next((root / "20261008/images").glob("*.png"))
            image.write_bytes(image.read_bytes() + b"changed")
            with self.assertRaises(ValueError):
                verify(base / "out")
            with self.assertRaises(FileExistsError):
                build(root, base / "out")

    def test_lineage_transitive_across_categories(self):
        records = {
            "a": {"image_sha256": "a", "generation_input_images": ["D:\\20261007\\a.png"]},
            "b": {"image_sha256": "b", "generation_input_sha256": ["a"]},
            "c": {"image_sha256": "c", "generation_input_sha256": ["b"]},
            "safe": {"image_sha256": "d"},
        }
        excluded, direct, _ = excluded_lineage(records)
        self.assertEqual(excluded, {"a", "b", "c"})
        self.assertEqual(direct, {"a"})

    def test_path_lineage(self):
        records = {
            "a": {"image_sha256": "a", "generation_input_images": ["D:/20261007/a.png"],
                  "source_generated_image_original": "D:\\temp\\source.png"},
            "b": {"image_sha256": "b", "generation_input_images": ["d:/TEMP/source.png"]},
        }
        self.assertEqual(excluded_lineage(records)[0], {"a", "b"})

    def test_leakage_assertion(self):
        rows = [{"uid": "a", "scene_group": "same", "split_group": "a", "image_sha256": "a", "split": "train"},
                {"uid": "b", "scene_group": "same", "split_group": "b", "image_sha256": "b", "split": "test"}]
        with self.assertRaises(ValueError):
            validate_splits(rows)

    def test_answer_no_invented_parts(self):
        row = {"damage_level": "轻度毁伤", "visible_evidence": "局部凹折", "image_path": "/source/a.png",
               "uid": "08/a", "source_batch": "20261008", "split": "train", "category": "船只",
               "source_grade": "D1", "view": "unknown", "label_status": "unverified"}
        sample = make_sample(row, "basis")
        answer = json.loads(sample["messages"][1]["content"])
        self.assertEqual(answer, {"判断依据": "局部凹折", "damage_level": "轻度毁伤"})
        self.assertNotIn("功能丧失", sample["messages"][0]["content"][1]["text"])


if __name__ == "__main__":
    unittest.main()
