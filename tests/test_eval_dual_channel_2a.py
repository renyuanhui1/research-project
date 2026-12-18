from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src" / "evaluation") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "evaluation"))

import eval_dual_channel_2a as dc  # noqa: E402


def _make_img(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (128, 96)) -> Path:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    arr[20:70, 30:90] = (255 - color[0], color[1], (color[2] + 80) % 255)
    Image.fromarray(arr).save(path)
    return path


class TestEvalDualChannel2A(unittest.TestCase):
    def test_soft_edge_mask_preserves_center_and_blurs_border(self) -> None:
        arr = np.zeros((160, 200, 3), dtype=np.uint8)
        arr[::2, ::2] = 255
        arr[1::2, 1::2] = 255
        im = Image.fromarray(arr)
        out = dc.apply_soft_edge_mask(im)
        self.assertEqual(out.size, im.size)
        out_arr = np.array(out, dtype=np.float32)
        in_arr = arr.astype(np.float32)
        center_diff = np.abs(out_arr[70:90, 90:110] - in_arr[70:90, 90:110]).mean()
        corner_diff = np.abs(out_arr[:15, :15] - in_arr[:15, :15]).mean()
        self.assertLess(center_diff, 1.0)
        self.assertGreater(corner_diff, 20.0)

    def test_augment_image_is_deterministic_and_resized(self) -> None:
        im = Image.fromarray(np.full((80, 100, 3), 120, dtype=np.uint8))
        a = dc.augment_image(im, seed=7, size=(64, 48))
        b = dc.augment_image(im, seed=7, size=(64, 48))
        self.assertEqual(a.size, (64, 48))
        self.assertTrue(np.array_equal(np.array(a), np.array(b)))

    def test_verify_zero_overlap_detects_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            p1 = _make_img(tmp_path / "tr.png", (10, 20, 30))
            p2 = _make_img(tmp_path / "va.png", (40, 50, 60))
            p3 = _make_img(tmp_path / "te.png", (70, 80, 90))
            rep = dc.verify_zero_overlap([p1], [p2], [p3])
            self.assertEqual(rep["overlap_train_test"], 0)
            self.assertEqual(rep["overlap_val_test"], 0)

            dup = tmp_path / "dup.png"
            dup.write_bytes(p1.read_bytes())
            with self.assertRaisesRegex(ValueError, "Data leakage"):
                dc.verify_zero_overlap([p1], [p2], [dup])

    def test_load_v1_jsonl_deduplicates_and_blocks_ue_source(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            p1 = _make_img(tmp_path / "a.png", (10, 10, 10))
            p2 = _make_img(tmp_path / "b.png", (20, 20, 20))
            rec1 = {
                "messages": [
                    {"role": "user", "content": [{"type": "image", "image": str(p1)}, {"type": "text", "text": "x"}]}
                ],
                "meta": {
                    "sample_id": "s1",
                    "category": "vessel",
                    "ground_truth_v2": "D1",
                    "image_path": str(p1),
                    "source_ue_images": False,
                },
            }
            rec2 = {
                "messages": [
                    {"role": "user", "content": [{"type": "image", "image": str(p2)}, {"type": "text", "text": "x"}]}
                ],
                "meta": {
                    "sample_id": "s2",
                    "category": "building",
                    "ground_truth_v2": "D2",
                    "image_path": str(p2),
                    "source_ue_images": False,
                },
            }
            jp = tmp_path / "train.jsonl"
            jp.write_text("\n".join([json.dumps(rec1), json.dumps(rec1), json.dumps(rec2)]), encoding="utf-8")
            rows = dc.load_v1_jsonl(jp, deduplicate=True)
            self.assertEqual(len(rows), 2)
            self.assertEqual([r["grade"] for r in rows], [1, 2])

            rec_bad = json.loads(json.dumps(rec1))
            rec_bad["meta"]["source_ue_images"] = True
            bad_p = tmp_path / "bad.jsonl"
            bad_p.write_text(json.dumps(rec_bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Forbidden UE"):
                dc.load_v1_jsonl(bad_p)

    def test_pool_and_fit_predict_visual_heads_consistency(self) -> None:
        torch.manual_seed(42)
        n_tr, n_va, c_dim = 45, 15, 16
        cat_names = ["aircraft", "building", "vessel"]
        tr_grades = [i % 3 for i in range(n_tr)]
        tr_cats = [(i // 3) % 3 for i in range(n_tr)]
        va_grades = [i % 3 for i in range(n_va)]
        va_cats = [(i // 3) % 3 for i in range(n_va)]

        def _make_maps(grades: list[int], cats: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
            z = torch.randn(len(grades), c_dim, 24, 32) * 0.15
            for i, (g, c) in enumerate(zip(grades, cats)):
                z[i, g * 3 : g * 3 + 3, 6:18, 8:24] += 2.5
                z[i, 9 + c * 2 : 11 + c * 2, 8:16, 10:22] += 2.5
            return dc.pool_spatial_pyramid_and_compact(z)

        tr_pyr, tr_cmp = _make_maps(tr_grades, tr_cats)
        tr_aug_cmp = tr_cmp + torch.randn_like(tr_cmp) * 0.05
        va_pyr, va_cmp = _make_maps(va_grades, va_cats)
        self.assertEqual(tuple(tr_pyr.shape), (n_tr, 11, c_dim))
        self.assertEqual(tuple(tr_cmp.shape), (n_tr, 6, c_dim))

        bundle, val_probs, meta = dc.fit_visual_heads(
            tr_pyr,
            tr_cmp,
            tr_aug_cmp,
            tr_grades,
            tr_cats,
            va_pyr,
            va_cmp,
            va_grades,
            va_cats,
            cat_names,
            device="cpu",
        )
        pred_again = dc.predict_visual_heads(bundle, va_pyr, va_cmp)

        for key in ("pc", "ridge", "mlp", "ordinal", "aug_head", "pyramid", "by_type", "visual"):
            a = np.array(val_probs[key])
            b = np.array(pred_again[key])
            self.assertTrue(np.allclose(a, b, atol=1e-4), f"Mismatch for {key}")

        self.assertEqual(meta["val_head_acc"]["visual"], n_va)

    def test_select_locked_scheme_and_evaluate_ue104_combinations(self) -> None:
        val_grades = [0, 1, 2, 0, 1, 2]
        val_ch = []
        for g in val_grades:
            good = [0.05, 0.05, 0.05]
            good[g] = 0.90
            noisy = [0.34, 0.33, 0.33]
            val_ch.append({"orig": noisy, "visual": good, "typed": good, "soft": good})

        lock = dc.select_locked_scheme(val_ch, val_grades, eps=0.10)
        self.assertEqual(lock["val_summary"]["correct"], len(val_grades))
        self.assertIn(lock["locked_scheme"], lock["all_val_candidates"])

        index = [
            {
                "target_id": "T1",
                "scene": "harbor",
                "category": "vessel",
                "severity": "D1",
                "views": {
                    "far_crop": {"crop_bbox_xyxy": [0, 0, 100, 100], "crop_source": "gdino"},
                    "30m_crop": {"crop_bbox_xyxy": [0, 0, 200, 200], "crop_source": "gdino"},
                    "10m_full": {"crop_bbox_xyxy": None},
                    "5m_full": {"crop_bbox_xyxy": None},
                },
            }
        ]
        p_d1 = [0.05, 0.90, 0.05]
        p_d0 = [0.80, 0.15, 0.05]
        keys = (
            "orig",
            "typed",
            "soft",
            "visual",
            "vis_ridge",
            "vis_mlp",
            "vis_ordinal",
            "vis_aug_head",
            "vis_pyramid",
            "vis_by_type",
        )
        per_target = {
            "T1": {
                "far_crop": {k: p_d0 for k in keys},
                "30m_crop": {k: p_d1 for k in keys},
                "10m_full": {k: p_d1 for k in keys},
                "5m_full": {k: p_d1 for k in keys},
            }
        }
        res, locked_recs = dc.evaluate_ue104_combinations(index, per_target, lock, eps=0.10)
        self.assertEqual(res["locked_ue104"]["planA_2A_4v"]["correct"], 1)
        self.assertEqual(res["decoupled_2A"]["decoupled_2A_visual_typed_soft"]["planA_2A_4v"]["correct"], 1)
        self.assertEqual(len(locked_recs), 1)


if __name__ == "__main__":
    unittest.main()
