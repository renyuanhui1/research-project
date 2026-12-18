"""CPU-only checks for V2 LoRA training."""

import json

from PIL import Image
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from src.training import train_lora_v2 as train


class BytePieces:
    """Byte-level BPE decoding, including tokens ending mid-codepoint."""

    def __init__(self, *pieces):
        self.pieces = [p.encode() if isinstance(p, str) else p for p in pieces]

    def decode(self, ids, skip_special_tokens=True):
        return b"".join(self.pieces[i] for i in ids).decode(errors="replace")


@pytest.mark.parametrize("pieces, expected", [
    (['{"damage_level', '": "', '轻度', '毁伤', '"}'], (2, 4)),
    (['{"damage_level": ', '"轻度', '毁伤"}'], (1, 3)),
    (['{"damage_level', '":"轻度毁伤"}'], (1, 2)),
    (['{"damage_level":"', b"\xe8", b"\xbd\xbb", '度毁', b"\xe4\xbc", b'\xa4', '"}'], (1, 6)),
    (['{"依据":"', b"\xe5", b"\xb1\x8b", '顶","damage_level":"', '轻度毁伤', '"}'], (4, 5)),
    (['\n\n', '{"damage_level": "', '轻度毁伤', '"}', '\n'], (2, 3)),
])
def test_grade_span_covers_only_overlapping_tokens(pieces, expected):
    tok = BytePieces(*pieces)
    ids = torch.tensor([99, 98, *range(len(pieces))])
    text = tok.decode(ids[2:]).strip()
    assert train.locate_grade_value_span(ids, 2, text, tok) == tuple(i + 2 for i in expected)


def test_grade_span_rejects_missing_or_misaligned_value():
    tok = BytePieces('{"damage_level":"', '无毁伤', '"}')
    for text in ('{}', '{"damage_level":"重度毁伤"}'):
        assert train.locate_grade_value_span(torch.arange(3), 0, text, tok) is None


@pytest.mark.parametrize("weights", [None, "ones", "masked"])
@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_standard_loss_and_gradient_are_bit_exact(weights, smoothing):
    rng = torch.Generator().manual_seed(4)
    logits = torch.randn(3, 8, 13, generator=rng, requires_grad=True)
    labels = torch.randint(13, (3, 8), generator=rng)
    labels[:, :3] = -100
    w = None if weights is None else torch.ones_like(labels, dtype=torch.float32)
    if weights == "masked":
        w[labels == -100] = 0
    actual = train.compute_weighted_causal_loss(logits, labels, w, smoothing)
    expected = F.cross_entropy(logits[:, :-1].reshape(-1, 13), labels[:, 1:].reshape(-1),
                               label_smoothing=smoothing)
    assert torch.equal(actual, expected)
    actual.backward()
    assert torch.equal(logits.grad, torch.autograd.grad(expected, logits)[0])


def test_weighted_loss_uses_next_label_and_its_weight():
    logits = torch.randn(2, 5, 4, dtype=torch.double, requires_grad=True)
    labels = torch.tensor([[-100, -100, 2, 1, -100], [-100, 0, 3, -100, -100]])
    weights = torch.tensor([[99, 99, 4, 1, 99], [99, 2, 3, 99, 99]])
    loss = train.compute_weighted_causal_loss(logits, labels, weights, label_smoothing=0.1)
    selected = logits[[0, 0, 1, 1], [1, 2, 0, 1]]
    ce = F.cross_entropy(selected, torch.tensor([2, 1, 0, 3]), reduction="none", label_smoothing=0.1)
    expected = (4 * ce[0] + ce[1] + 2 * ce[2] + 3 * ce[3]) / 10
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.autograd.grad(expected, logits)[0])


@pytest.mark.parametrize("ignored", [True, False])
def test_no_effective_targets_have_differentiable_zero_loss(ignored):
    logits = torch.randn(1, 4, 3, requires_grad=True)
    labels = torch.full((1, 4), -100 if ignored else 1)
    loss = train.compute_weighted_causal_loss(logits, labels, torch.zeros_like(labels))
    loss.backward()
    assert loss.item() == 0 and torch.count_nonzero(logits.grad) == 0


def test_target_modules_exclude_visual_backbone():
    root = nn.Module()
    root.model = nn.Module()
    root.model.language_model = nn.Module()
    root.model.language_model.layers = nn.ModuleList([
        nn.ModuleDict({key: nn.Linear(2, 2) for key in ("q_proj", "in_proj_qkv", "up_proj")})
    ])
    root.model.visual = nn.Module()
    root.model.visual.blocks = nn.ModuleList([nn.ModuleDict({"q_proj": nn.Linear(2, 2)})])
    root.model.visual.merger = nn.ModuleDict({
        "linear_fc1": nn.Linear(2, 2), "linear_fc2": nn.Linear(2, 2), "norm": nn.LayerNorm(2),
    })
    root.model.visual.merger_extra = nn.Linear(2, 2)
    default = ["model.language_model.layers.0.in_proj_qkv", "model.language_model.layers.0.q_proj"]
    assert train.find_target_modules(root) == default
    assert train.find_target_modules(root, include_mlp=True, include_vision_merger=True) == default + [
        "model.language_model.layers.0.up_proj", "model.visual.merger.linear_fc1", "model.visual.merger.linear_fc2",
    ]


def test_dataset_to_collate_preserves_image_axes_and_pads_sequences(tmp_path):
    image = tmp_path / "input.png"
    Image.new("RGB", (16, 16)).save(image)
    data = tmp_path / "input.jsonl"
    tok = BytePieces("", '{"damage_level":"', "轻度", "毁伤", '"}', "无毁伤")
    ids = [[0, 0, 1, 2, 3, 4], [0, 0, 1, 5, 4]]
    rows = [{"messages": [{"content": [{"image": str(image)}]}, {"content": tok.decode(seq)}],
             "meta": {"sample_id": str(i)}} for i, seq in enumerate(ids)]
    data.write_text("\n".join(map(json.dumps, rows)))

    class Processor:
        tokenizer = tok

        def apply_chat_template(self, messages, add_generation_prompt, **kwargs):
            seq = [0, 0] if add_generation_prompt else next(
                s for s in ids if tok.decode(s) == messages[-1]["content"])
            n = len(seq)
            return {"input_ids": torch.tensor([seq]), "attention_mask": torch.ones(1, n, dtype=torch.long),
                    "mm_token_type_ids": torch.tensor([[1] + [0] * (n - 1)]),
                    "token_type_ids": torch.zeros(1, n, dtype=torch.long),
                    "pixel_values": torch.ones(n - 4 if n > 4 else 1, 8),
                    "image_grid_thw": torch.tensor([[1, 1, max(1, n - 4)]])}

    ds = train.DamageDatasetV2(data, Processor(), grade_loss_weight=4)
    items = [ds[0], ds[1]]
    assert [item["grade_span"] for item in items] == [(3, 5), (3, 4)]
    batch = train.collate(items)
    assert batch["sample_ids"] == ["0", "1"]
    assert batch["labels"].tolist() == [[-100, -100, 1, 2, 3, 4], [-100, -100, 1, 5, 4, -100]]
    assert batch["token_weights"].tolist() == [[0, 0, 1, 4, 4, 1], [0, 0, 1, 4, 1, 0]]
    assert batch["mm_token_type_ids"].tolist() == [[1, 0, 0, 0, 0, 0]] * 2
    for key in ("input_ids", "attention_mask", "token_type_ids"):
        assert batch[key].shape == (2, 6) and batch[key][1, -1] == 0
    assert batch["pixel_values"].shape == (3, 8)
    assert batch["image_grid_thw"].tolist() == [[1, 1, 2], [1, 1, 1]]


def test_collate_rejects_truncated_modality_ids():
    with pytest.raises(ValueError, match="mm_token_type_ids"):
        train.collate([{"sample_id": "x", "input_ids": torch.arange(5), "mm_token_type_ids": torch.ones(4)}])


def test_loss_rejects_broadcasting_and_normalizes_small_positive_weights():
    logits = torch.randn(2, 4, 3)
    labels = torch.tensor([[-100, 0, 1, 2], [-100, 2, 1, 0]])
    with pytest.raises(ValueError, match="token dimensions"):
        train.compute_weighted_causal_loss(logits, labels, torch.ones(1, 4))
    baseline = train.compute_weighted_causal_loss(logits, labels)
    loss = train.compute_weighted_causal_loss(logits, labels, torch.full((2, 4), 1e-9))
    torch.testing.assert_close(loss, baseline)
