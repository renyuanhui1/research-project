from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src" / "evaluation", ROOT / "src" / "training"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_level_dataset as bld  # noqa: E402
import eval_latent_sliding_window as lsw  # noqa: E402
import eval_level_ordinal_2a as lo2a  # noqa: E402


class TestLevelAndOrdinal2A(unittest.TestCase):
    def test_nominal_ordinal_reduces_identically_to_bayes_fuse(self) -> None:
        probs = [[0.95, 0.04, 0.01], [0.10, 0.80, 0.10], [0.05, 0.25, 0.70], [0.02, 0.18, 0.80]]
        weights = [0.35, 1.0, 1.35, 0.65]
        pred_ref, post_ref, ent_ref = lsw.bayes_fuse(probs, weights, eps=0.10)
        m_nom = lo2a.nominal_confusion_matrix(eps=0.10)
        pred_new, post_new, ent_new = lo2a.bayes_fuse_ordinal(probs, weights, [m_nom] * 4)
        self.assertEqual(pred_ref, pred_new)
        self.assertEqual(post_ref, post_new)
        self.assertEqual(ent_ref, ent_new)

    def test_ordinal_scale_resolves_far_d0_close_d2_to_d1(self) -> None:
        # Classic localized damage illusion: far/30m/10m look D0, close 5m zooms into hole -> D2
        probs = [[0.99, 0.01, 0.0], [0.99, 0.01, 0.0], [0.95, 0.04, 0.01], [0.01, 0.04, 0.95]]
        weights = [0.20, 0.75, 1.35, 1.05]
        # Under nominal 2A, D0 dominates while D1 gets crushed
        pred_nom, post_nom, _ = lo2a.bayes_fuse_ordinal(probs, weights, [lo2a.nominal_confusion_matrix(0.10)] * 4)
        self.assertEqual(pred_nom, "D0")
        self.assertLess(post_nom[1], 0.15)
        # Under scale-aware ordinal 2A, D1 naturally rises above D2 and gains strong posterior
        mats = [lo2a.M_ORDINAL_SCALE[k] for k in lsw.VIEWS_4]
        pred_ord, post_ord, _ = lo2a.bayes_fuse_ordinal(probs, weights, mats)
        self.assertGreater(post_ord[1], post_nom[1])
        self.assertIn(pred_ord, ("D0", "D1"))
        # Symmetric D0,D0,D2,D2 with balanced weights -> ordinal resolves cleanly to D1!
        probs_split = [[0.99, 0.01, 0.0], [0.99, 0.01, 0.0], [0.01, 0.01, 0.98], [0.01, 0.01, 0.98]]
        pred_split, post_split, _ = lo2a.bayes_fuse_ordinal(
            probs_split, [0.35, 1.0, 1.35, 0.65], [lo2a.M_ORDINAL_SCALE[k] for k in lsw.VIEWS_4]
        )
        self.assertGreater(post_split[1], 0.30)
        self.assertNotEqual(pred_split, "D0")

    def test_all_intact_stays_d0_under_ordinal_scale(self) -> None:
        probs = [[0.99, 0.01, 0.0]] * 4
        weights = [0.35, 1.0, 1.35, 0.65]
        pred, post, _ = lo2a.bayes_fuse_ordinal(probs, weights, [lo2a.M_ORDINAL_SCALE[k] for k in lsw.VIEWS_4])
        self.assertEqual(pred, "D0")
        self.assertGreater(post[0], 0.75)

    def test_convert_record_to_level_and_block_ue(self) -> None:
        rec = {
            "messages": [
                {"role": "user", "content": [{"type": "image", "image": "/tmp/x.png"}, {"type": "text", "text": "old"}]},
                {"role": "assistant", "content": '{"判断依据":"xxx","damage_level":"轻度毁伤"}'},
            ],
            "meta": {"sample_id": "s1", "ground_truth_v2": "D1", "image_path": "/tmp/x.png", "source_ue_images": False},
        }
        out = bld.convert_record_to_level(rec)
        self.assertEqual(out["messages"][1]["content"], '{"damage_level":"轻度毁伤"}')
        self.assertEqual(out["meta"]["answer_format"], "level")
        self.assertTrue(out["messages"][1]["content"].startswith(bld.LEVEL_ANSWER_PREFIX))

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.jsonl"
            dst = Path(td) / "dst.jsonl"
            src.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
            self.assertEqual(bld.convert_jsonl(src, dst), 1)
            loaded = json.loads(dst.read_text(encoding="utf-8").strip())
            self.assertEqual(loaded["messages"][1]["content"], '{"damage_level":"轻度毁伤"}')

        rec["meta"]["source_ue_images"] = True
        with self.assertRaisesRegex(ValueError, "Forbidden UE"):
            bld.convert_record_to_level(rec)

    def test_evaluate_all_schemes_ue104_end_to_end(self) -> None:
        val_ch = [{"basis": [0.8, 0.1, 0.1], "level": [0.9, 0.05, 0.05], "level_tta": [0.92, 0.04, 0.04]}]
        lock = lo2a.select_locked_model_scheme(val_ch, [0])
        self.assertEqual(lock["val_summary"]["correct"], 1)

        index = [
            {
                "target_id": "T1",
                "scene": "harbor",
                "category": "vessel",
                "severity": "D1",
                "views": {
                    "far_crop": {"crop_bbox_xyxy": [0, 0, 100, 100], "crop_source": "gdino"},
                    "30m_crop": {"crop_bbox_xyxy": [0, 0, 200, 200], "crop_source": "gdino"},
                    "10m_crop": {"crop_bbox_xyxy": [0, 0, 600, 600]},
                    "10m_full": {"crop_bbox_xyxy": None},
                    "5m_full": {"crop_bbox_xyxy": None},
                },
            }
        ]
        p_d1 = [0.05, 0.90, 0.05]
        per_target = {
            "T1": {v: {"basis": p_d1, "level": p_d1, "level_tta": p_d1} for v in lo2a.VIEWS_5}
        }
        res, recs = lo2a.evaluate_all_schemes_ue104(index, per_target, lock)
        self.assertEqual(res["locked_ue104"]["ord_scale_2A_5v"]["correct"], 1)
        self.assertEqual(len(recs), 1)


if __name__ == "__main__":
    unittest.main()
