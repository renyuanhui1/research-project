"""Unit tests for zero-finetune multi-scale & serial-module evaluation helpers."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evaluation.eval_unified_zero_finetune import (
    compute_blind_scale,
    replay_policies,
    strip_grade_terms,
)


class ZeroFinetuneEvalHelperTests(unittest.TestCase):
    def test_strip_grade_terms_removes_explicit_labels(self) -> None:
        raw = "屋顶右角塌陷，综合判断为重度毁伤（D2），但承重墙未见无毁伤特征。"
        cleaned = strip_grade_terms(raw)
        for token in ("重度毁伤", "无毁伤", "D2", "D1", "D0"):
            self.assertNotIn(token, cleaned)
        self.assertIn("屋顶右角塌陷", cleaned)

    def test_compute_blind_scale_from_npz(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "d.npz"
            np.savez_compressed(p, depth_m=np.full((360, 640), 10.0, dtype=np.float16))
            sc_gdino = compute_blind_scale(p, [480, 270, 1440, 810])
            self.assertEqual(sc_gdino["box_source"], "gdino")
            self.assertAlmostEqual(sc_gdino["depth_p50_m"], 10.0)
            self.assertAlmostEqual(sc_gdino["span_w_m"], 10.0, places=1)
            self.assertAlmostEqual(sc_gdino["frame_area_pct"], 25.0, places=1)

            sc_center = compute_blind_scale(p, None)
            self.assertEqual(sc_center["box_source"], "center_patch")
            self.assertAlmostEqual(sc_center["depth_p50_m"], 10.0)

    def test_replay_policies_counts_27b_calls_and_accuracy(self) -> None:
        order = ["A", "B", "C", "D"]
        gt = {"A": "D0", "B": "D1", "C": "D2", "D": "D1"}
        res = replay_policies(
            order=order,
            gt_by_tid=gt,
            far_crop={"A": "D0", "B": "D0", "C": "D1", "D": "D1"},
            mid30_crop={"A": "D0", "B": "D0", "C": "D2", "D": "D1"},
            mid10_full={"A": "D0", "B": "D2", "C": "D2", "D": "D2"},
            s1_10m_crop={"A": "D0", "B": "D1", "C": "D2", "D": "D1"},
            s2_5m_full={"A": "D0", "B": "D1", "C": "D2", "D": "D1"},
            v1_27b={"A": "D0", "B": "D1", "C": "D2", "D": "D1"},
            v2_27b={"A": "D0", "B": "D1", "C": "D2", "D": "D1"},
        )
        # Disagreements between mid30_crop and mid10_full: B (D0 vs D2) and D (D1 vs D2) -> 2 calls
        self.assertEqual(res["gating_replay"]["G1_disagree_only_V2"]["calls_27b"], 2)
        self.assertEqual(res["gating_replay"]["G1_disagree_only_V2"]["correct"], 4)
        # Early stop on D0 stops A & B -> B stays wrong D0; C agrees (0 calls); D disagrees -> 1 call
        self.assertEqual(res["gating_replay"]["G3_d0_early_stop_else_disagree_V2"]["calls_27b"], 1)
        self.assertEqual(res["gating_replay"]["G3_d0_early_stop_else_disagree_V2"]["correct"], 3)


if __name__ == "__main__":
    unittest.main()
