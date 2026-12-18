from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src" / "training", ROOT / "src" / "evaluation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import audit_and_merge_closeup as amc  # noqa: E402
import generate_closeup_boundary as gcb  # noqa: E402


class TestCloseupBoundaryPipeline(unittest.TestCase):
    def test_build_closeup_requests_counts_and_scales(self) -> None:
        rows, cov = gcb.build_closeup_requests(groups_per_cat=8, seed=202612189)
        self.assertEqual(len(rows), 7 * 8 * 3)
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        for cat, cinfo in cov.items():
            self.assertEqual(cinfo["groups"], 8)
            self.assertEqual(cinfo["scales"]["closeup_10m"], 4)
            self.assertEqual(cinfo["scales"]["closeup_5m"], 4)
        # Every D1/D2 must reference its triplet's D0
        d0_ids = {r["id"] for r in rows if r["grade"] == "D0"}
        for r in rows:
            if r["grade"] in ("D1", "D2"):
                self.assertIn(r["reference_id"], d0_ids)

    def test_clean_basis_and_merge_balance(self) -> None:
        self.assertNotIn("D1", amc.clean_basis_text("根据D1刻度，参考图屋顶局部破洞。"))

        def _row(path: str, grade: str) -> dict:
            return {
                "messages": [
                    {"role": "user", "content": [{"type": "image", "image": path}, {"type": "text", "text": "p"}]},
                    {"role": "assistant", "content": '{"判断依据":"ok","damage_level":"无毁伤"}'},
                ],
                "meta": {"image_path": path, "ground_truth_v2": grade, "source_ue_images": False},
            }

        base = [_row("/a/1.png", "D0"), _row("/a/1.png", "D0"), _row("/a/2.png", "D1"), _row("/a/3.png", "D2")]
        new = [_row("/b/1.png", "D1"), _row("/b/2.png", "D1"), _row("/b/3.png", "D2")]
        merged, stats = amc.merge_and_balance_train(base, new, seed=42, closeup_repeat=1)
        self.assertEqual(stats["base_unique"], 3)
        self.assertEqual(stats["closeup_unique_added"], 3)
        self.assertEqual(stats["post_balance_counts"], {"D0": 3, "D1": 3, "D2": 3})
        self.assertEqual(len(merged), 9)


if __name__ == "__main__":
    unittest.main()
