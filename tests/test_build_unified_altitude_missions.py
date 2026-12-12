"""Unit tests for versioned unified-altitude mission config generation and multiscale eval helpers."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evaluation.eval_unified_multiscale_vlm import accuracy_3class, median_vote
from harbor import build_unified_altitude_missions as gen


class UnifiedAltitudeMissionBuilderTests(unittest.TestCase):
    def test_build_is_deterministic_and_uses_versioned_3d_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            manifest = gen.build_unified_configs(out_dir=out)
            self.assertEqual(manifest["summary"]["total_targets"], 104)
            self.assertGreaterEqual(manifest["summary"]["with_3d_surface_samples"], 60)

            committed = json.loads((gen.DEFAULT_OUT / "collection_manifest_104.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["summary"], committed["summary"])
            for new_row, old_row in zip(manifest["targets"], committed["targets"]):
                self.assertEqual(new_row["target_id"], old_row["target_id"])
                self.assertEqual(new_row["high_alt_views"], old_row["high_alt_views"])
                self.assertEqual(new_row["has_3d_surface_samples"], old_row["has_3d_surface_samples"])

            for fname in ("harbor_task1_60m_all42.json", "airport_task1_75m_all38.json"):
                cfg = json.loads((out / fname).read_text(encoding="utf-8"))
                self.assertEqual(cfg["scoring"]["closeup_legacy_max_view_angle_deg"], 105.0)
                for row in cfg["targets"]:
                    gt = row["evaluation_gt"]
                    self.assertNotIn("part_surface_samples_ue_m", gt)
                    if "part_surface_samples_file" in gt:
                        self.assertTrue((ROOT / gt["part_surface_samples_file"]).is_file())

    def test_missing_calibration_or_sample_index_raises_explicit_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                gen.build_unified_configs(out_dir=out, calibration_path=out / "missing_cal.json")
            with self.assertRaises(FileNotFoundError):
                gen.build_unified_configs(out_dir=out, surface_samples_dir=out / "missing_samples")

    def test_eval_multiscale_helpers(self) -> None:
        self.assertEqual(median_vote(["D0", "D2", "D1"]), "D1")
        self.assertEqual(median_vote(["D2", "D2", "D0"]), "D2")
        self.assertIsNone(median_vote([None, "INVALID"]))
        stats = accuracy_3class(
            [
                {"severity": "D0", "pred": "D0"},
                {"severity": "D1", "pred": "D2"},
                {"severity": "D2", "pred": "D2"},
            ],
            "pred",
        )
        self.assertEqual(stats["correct"], 2)
        self.assertEqual(stats["n"], 3)
        self.assertEqual(stats["label"], "2/3 (66.7%)")


if __name__ == "__main__":
    unittest.main()
