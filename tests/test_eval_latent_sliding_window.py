import json
from pathlib import Path

import pytest

from src.evaluation.eval_latent_sliding_window import (
    M_ORDINAL_SCALE,
    adaptive_2a_weights,
    bayes_fuse,
    bayes_fuse_ordinal,
    hard_votes,
    nominal_confusion_matrix,
)


def test_bayes_fuse_noise_floor_prevents_log_veto():
    # Two strong views favor D2; one noisy close view vetoes D2 with p=0.0.
    probs = [
        [0.05, 0.15, 0.80],
        [0.02, 0.13, 0.85],
        [0.10, 0.90, 0.00],
    ]
    weights = [1.00, 1.35, 0.65]
    pred_raw, _, _ = bayes_fuse(probs, weights, eps=0.0)
    pred_robust, post_robust, _ = bayes_fuse(probs, weights, eps=0.10)
    assert pred_raw == "D1"
    assert pred_robust == "D2"
    assert abs(sum(post_robust) - 1.0) < 1e-3


def test_adaptive_2a_weights_regimes():
    w_small, a_small = adaptive_2a_weights([0, 0, 200, 200])
    assert a_small < 0.08
    assert w_small == {"far_crop": 0.20, "30m_crop": 0.75, "10m_full": 1.35, "5m_full": 1.05}

    w_mid, a_mid = adaptive_2a_weights([0, 0, 600, 500])
    assert 0.08 <= a_mid <= 0.22
    assert w_mid == {"far_crop": 0.35, "30m_crop": 1.00, "10m_full": 1.35, "5m_full": 0.65}

    w_large, a_large = adaptive_2a_weights([0, 0, 1200, 800])
    assert a_large > 0.22
    assert w_large == {"far_crop": 0.40, "30m_crop": 1.25, "10m_full": 1.35, "5m_full": 0.45}

    w_none, a_none = adaptive_2a_weights(None)
    assert a_none == 0.15
    assert w_none == {"far_crop": 0.35, "30m_crop": 1.00, "10m_full": 1.35, "5m_full": 0.65}


@pytest.mark.parametrize("source", ["center_fallback", "road_center", "manual", ""])
def test_non_gdino_crop_uses_neutral_area(source):
    bbox = [432, 144, 1488, 936]
    weights, area = adaptive_2a_weights(bbox, crop_source=source)
    assert area == 0.15
    assert weights == {"far_crop": 0.35, "30m_crop": 1.00, "10m_full": 1.35, "5m_full": 0.65}


@pytest.mark.parametrize("source", ["gdino_t010", "gdino_t025"])
def test_gdino_crop_keeps_bbox_behavior(source):
    bbox = [432, 144, 1488, 936]
    legacy = adaptive_2a_weights(bbox, (1920, 1080))
    assert legacy[1] == 0.40333
    assert adaptive_2a_weights(bbox, crop_source=source) == legacy


def test_hard_all4_includes_far_and_takes_upper_median():
    pv = {
        "far_crop": {"level": "D2"},
        "30m_crop": {"level": "D0"},
        "10m_full": {"level": "D2"},
        "5m_full": {"level": "D0"},
    }
    assert hard_votes(pv) == {"hard_F1_30c_10f_5f": "D0", "hard_all4": "D2"}


@pytest.mark.parametrize(
    "directory, model, expected, changed",
    [
        ("20261216-planA-baselines-104", "qwen35_9b_zeroshot", [51, 49, 50, 50, 51], ["Vehicle_039"]),
        ("20261216-vfinal-1050-bal-mlp-r16-104", "vfinal_1050_bal_mlp_r16", [71, 62, 71, 73, 73], []),
    ],
)
def test_replay_archived_104_aligned_four_views(directory, model, expected, changed):
    root = Path(__file__).resolve().parents[1] / "runs" / "evaluation"
    idx_path = root / "20261216-vfinal-1050-divbg-bal-104" / "unified_104_index.json"
    jsonl_path = root / directory / f"{model}_latent_104.jsonl"
    if not (idx_path.is_file() and jsonl_path.is_file()):
        pytest.skip("Archived 104-target evaluation files unavailable")

    idx = {x["target_id"]: x for x in json.loads(idx_path.read_text(encoding="utf-8"))}
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == len(idx) == 104
    assert {r["target_id"] for r in rows} == set(idx)

    views = ["far_crop", "30m_crop", "10m_full", "5m_full"]
    hits = [0] * 5
    changed_weights = []
    changed_preds = []
    for r in rows:
        target = r["target_id"]
        assert idx[target]["severity"] == r["severity"]
        pv = r["per_view"]
        votes = hard_votes(pv)
        assert votes["hard_F1_30c_10f_5f"] == r["hard_F1_30c_10f_5f"]
        assert votes["hard_all4"] == sorted(r[k] for k in views)[2]

        crop = idx[target]["views"]["30m_crop"]
        old, _ = adaptive_2a_weights(crop["crop_bbox_xyxy"])
        clean, _ = adaptive_2a_weights(crop["crop_bbox_xyxy"], crop_source=crop["crop_source"])
        if old != clean:
            changed_weights.append(target)
            assert crop["crop_source"] in {"center_fallback", "road_center"}

        probs = [pv[k]["probs"] for k in views]
        equal_pred = bayes_fuse(probs, [1.0] * 4, eps=0.10)[0]
        fixed_pred = bayes_fuse(probs, [0.35, 1.00, 1.35, 0.65], eps=0.10)[0]
        old_pred = bayes_fuse(probs, [old[k] for k in views], eps=0.10)[0]
        clean_pred = bayes_fuse(probs, [clean[k] for k in views], eps=0.10)[0]
        if old_pred != clean_pred:
            changed_preds.append(target)
        for i, pred in enumerate([votes["hard_all4"], equal_pred, fixed_pred, old_pred, clean_pred]):
            hits[i] += pred == r["severity"]

    assert len(changed_weights) == 26
    assert changed_preds == changed
    assert hits == expected


def test_bayes_fuse_ordinal_reduces_to_nominal_and_replays_vfinal_76():
    probs = [[0.95, 0.04, 0.01], [0.10, 0.80, 0.10], [0.05, 0.25, 0.70], [0.02, 0.18, 0.80]]
    weights = [0.35, 1.0, 1.35, 0.65]
    assert bayes_fuse_ordinal(probs, weights, [nominal_confusion_matrix(0.10)] * 4) == bayes_fuse(
        probs, weights, eps=0.10
    )

    root = Path(__file__).resolve().parents[1] / "runs" / "evaluation"
    idx_path = root / "20261216-vfinal-1050-divbg-bal-104" / "unified_104_index.json"
    jsonl_path = root / "20261216-vfinal-1050-bal-mlp-r16-104" / "vfinal_1050_bal_mlp_r16_latent_104.jsonl"
    if not (idx_path.is_file() and jsonl_path.is_file()):
        pytest.skip("Archived 104-target evaluation files unavailable")

    idx = {x["target_id"]: x for x in json.loads(idx_path.read_text(encoding="utf-8"))}
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    views = ["far_crop", "30m_crop", "10m_full", "5m_full"]
    mats = [M_ORDINAL_SCALE[k] for k in views]
    hit_fix, hit_2a = 0, 0
    for r in rows:
        pv = r["per_view"]
        p4 = [pv[k]["probs"] for k in views]
        crop = idx[r["target_id"]]["views"]["30m_crop"]
        w2a, _ = adaptive_2a_weights(crop["crop_bbox_xyxy"], crop_source=crop["crop_source"])
        hit_fix += bayes_fuse_ordinal(p4, [0.35, 1.00, 1.35, 0.65], mats)[0] == r["severity"]
        hit_2a += bayes_fuse_ordinal(p4, [w2a[k] for k in views], mats)[0] == r["severity"]
    assert hit_fix == 74
    assert hit_2a == 76
