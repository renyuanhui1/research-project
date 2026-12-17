import json
from pathlib import Path

from src.evaluation.eval_latent_sliding_window import adaptive_2a_weights, bayes_fuse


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


def test_replay_r16_archived_104_exact_reproduction():
    root = Path(__file__).resolve().parents[1] / "runs" / "evaluation"
    idx_path = root / "20261216-vfinal-1050-divbg-bal-104" / "unified_104_index.json"
    jsonl_path = root / "20261216-vfinal-1050-bal-mlp-r16-104" / "vfinal_1050_bal_mlp_r16_latent_104.jsonl"
    if not (idx_path.is_file() and jsonl_path.is_file()):
        return

    idx = {x["target_id"]: x for x in json.loads(idx_path.read_text(encoding="utf-8"))}
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 104

    views = ["far_crop", "30m_crop", "10m_full", "5m_full"]
    hits_fixed = 0
    hits_2a = 0
    for r in rows:
        probs = [r["per_view"][k]["probs"] for k in views]
        pred_fixed, _, _ = bayes_fuse(probs, [0.35, 1.00, 1.35, 0.65], eps=0.10)
        w_2a, _ = adaptive_2a_weights(idx[r["target_id"]]["views"]["30m_crop"].get("crop_bbox_xyxy"))
        pred_2a, _, _ = bayes_fuse(probs, [w_2a[k] for k in views], eps=0.10)
        hits_fixed += pred_fixed == r["severity"]
        hits_2a += pred_2a == r["severity"]

    assert hits_fixed == 71
    assert hits_2a == 73
