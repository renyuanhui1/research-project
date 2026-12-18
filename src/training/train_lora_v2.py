#!/usr/bin/env python3
"""Enhanced Qwen3.5-9B LoRA trainer (V2): grade-token weighted loss + optional vision merger LoRA.

Fully compatible with existing `train_lora.py` dataset format (`lora_train_basis.jsonl`,
`lora_val_a_basis.jsonl`) and checkpoint layout (`adapter_best_a`, `adapter_epoch_N`,
`train_log.json`, `metrics.csv`, `val_metrics.csv`).

New ablation switches (all default to exact V1 behavior):
  - `--grade-loss-weight` (float, default 1.0): multiplies per-token CE loss on the
    `damage_level` value tokens (e.g., "无毁伤"/"轻度毁伤"/"重度毁伤") by λ.
  - `--include-vision-merger` (bool, default False): adds `model.visual.merger.linear_fc1`
    and `model.visual.merger.linear_fc2` to LoRA targets while keeping ViT blocks frozen.
  - `--label-smoothing` (float, default 0.0): label smoothing for training CE loss only.
  Validation loss is always computed with standard unweighted CE (λ=1.0, smoothing=0.0)
  for apples-to-apples comparison across ablations.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
import csv
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


STANDARD_ATTN_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
LINEAR_ATTN_PROJECTIONS = ("in_proj_qkv", "in_proj_z", "out_proj")
MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
LANGUAGE_PREFIX = "model.language_model.layers."
VISION_MERGER_PREFIX = "model.visual.merger."
SEQUENCE_KEYS = {"input_ids", "labels", "attention_mask", "token_weights", "mm_token_type_ids", "token_type_ids"}
DEFAULT_MODEL_DIR = Path("/data/ryh2025/local/models/Qwen3.5-9B-hf")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_target_modules(
    model: torch.nn.Module,
    *,
    include_mlp: bool = False,
    include_vision_merger: bool = False,
) -> list[str]:
    suffixes = STANDARD_ATTN_PROJECTIONS + LINEAR_ATTN_PROJECTIONS
    if include_mlp:
        suffixes += MLP_PROJECTIONS
    names: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if name.startswith(LANGUAGE_PREFIX) and name.rsplit(".", 1)[-1] in suffixes:
            names.append(name)
        elif include_vision_merger and name.startswith(VISION_MERGER_PREFIX):
            names.append(name)
    return sorted(names)


def describe_targets(names: list[str]) -> dict[str, int]:
    groups: Counter[str] = Counter()
    for name in names:
        if name.startswith(VISION_MERGER_PREFIX):
            groups["视觉投影层"] += 1
            continue
        suffix = name.rsplit(".", 1)[-1]
        if suffix in STANDARD_ATTN_PROJECTIONS:
            groups["标准注意力"] += 1
        elif suffix in LINEAR_ATTN_PROJECTIONS:
            groups["线性注意力"] += 1
        else:
            groups["MLP"] += 1
    return dict(groups)


def locate_grade_value_span(
    input_ids: torch.Tensor,
    prompt_len: int,
    assistant_text: str,
    tokenizer: Any,
) -> tuple[int, int] | None:
    """Locate the exact [start, end) token indices of the `damage_level` value inside `input_ids`."""
    assistant_text = assistant_text.strip()
    m = re.search(r'"damage_level"\s*:\s*"([^"]+)"', assistant_text)
    if not m:
        return None
    resp_ids = input_ids[prompt_len:].tolist()

    def decode(ids: list[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=True)

    response = decode(resp_ids)
    offset = response.find(assistant_text)
    if offset < 0:
        return None
    # Single-token decoding can replace partial UTF-8 bytes with U+FFFD.
    # Find the shortest suffix/prefix containing the entire value from each
    # side. This includes merged quote+value tokens but excludes bare quotes.
    suffix = response[offset + m.start(1):]
    prefix = response[:offset + m.end(1)]
    n = len(resp_ids)
    start = n - bisect_left(range(n + 1), True, key=lambda k: decode(resp_ids[n - k:]).endswith(suffix))
    end = bisect_left(range(n + 1), True, key=lambda k: decode(resp_ids[:k]).startswith(prefix))
    return prompt_len + start, prompt_len + end


def compute_weighted_causal_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    token_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Shift targets and weights together, computing half-precision logits' CE in float32."""
    if logits.shape[:-1] != labels.shape or (token_weights is not None and token_weights.shape != labels.shape):
        raise ValueError("logits, labels and token_weights must share the same token dimensions")
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    valid_mask = shift_labels != -100
    if not valid_mask.any():
        return shift_logits.sum() * 0.0

    flat_logits = shift_logits.view(-1, shift_logits.size(-1))
    if flat_logits.dtype in (torch.float16, torch.bfloat16):
        flat_logits = flat_logits.float()
    flat_labels = shift_labels.view(-1)
    shift_w = None if token_weights is None else token_weights[..., 1:]
    # Use PyTorch's mean reduction directly for exact baseline loss and gradients.
    if shift_w is None or torch.all((shift_w == 1) | ~valid_mask):
        return F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, label_smoothing=label_smoothing)

    per_tok = F.cross_entropy(
        flat_logits, flat_labels, ignore_index=-100, reduction="none", label_smoothing=label_smoothing,
    ).view_as(shift_labels)
    shift_w = shift_w.to(per_tok.dtype)
    eff_w = torch.where(valid_mask, shift_w, torch.zeros_like(shift_w))
    denom = eff_w.sum()
    return (per_tok * eff_w).sum() / torch.where(denom == 0, 1, denom)


class DamageDatasetV2(Dataset):
    def __init__(self, path: Path, processor: Any, grade_loss_weight: float = 1.0):
        self.samples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.processor = processor
        self.grade_loss_weight = float(grade_loss_weight)

    def __len__(self) -> int:
        return len(self.samples)

    def _encode(self, messages: list[dict[str, Any]], add_generation_prompt: bool) -> dict[str, Any]:
        return self.processor.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        user_turn, assistant_turn = sample["messages"][0], sample["messages"][1]
        img_str = user_turn["content"][0]["image"]
        if not Path(img_str).is_file():
            raise FileNotFoundError(f"图像不存在: {img_str}")
        prompt_messages = [{"role": "user", "content": [dict(block) for block in user_turn["content"]]}]
        full_messages = prompt_messages + [{"role": "assistant", "content": assistant_turn["content"]}]

        prompt = self._encode(prompt_messages, add_generation_prompt=True)
        full = self._encode(full_messages, add_generation_prompt=False)
        prompt_len = int(prompt["input_ids"].shape[1])
        full_len = int(full["input_ids"].shape[1])
        if prompt_len >= full_len:
            raise ValueError(f"{sample['meta']['sample_id']}: prompt_len ({prompt_len}) >= full_len ({full_len})")

        labels = full["input_ids"].clone()
        labels[:, :prompt_len] = -100

        weights = torch.ones_like(labels, dtype=torch.float32)
        weights[:, :prompt_len] = 0.0
        grade_span = None
        if self.grade_loss_weight != 1.0:
            span = locate_grade_value_span(
                full["input_ids"].squeeze(0), prompt_len, str(assistant_turn["content"]), self.processor.tokenizer
            )
            if span is None:
                raise ValueError(f"{sample['meta']['sample_id']}: 无法定位 damage_level，无法启用等级加权")
            s, e = span
            weights[:, s:e] = self.grade_loss_weight
            grade_span = span

        item: dict[str, Any] = {}
        for key, value in full.items():
            if not isinstance(value, torch.Tensor):
                continue
            item[key] = value.squeeze(0) if key in SEQUENCE_KEYS and value.ndim == 2 else value
        item["labels"] = labels.squeeze(0)
        item["token_weights"] = weights.squeeze(0)
        item["sample_id"] = sample["meta"]["sample_id"]
        item["grade_span"] = grade_span
        return item


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    max_len = max(item["input_ids"].shape[0] for item in batch)
    keys = set(batch[0]) - {"sample_id", "grade_span"}
    for item in batch:
        if set(item) - {"sample_id", "grade_span"} != keys:
            raise ValueError(f"{item['sample_id']}: inconsistent batch fields")
    for key in keys:
        tensors = [item[key] for item in batch]
        if key in SEQUENCE_KEYS:
            pad_val = -100 if key == "labels" else 0
            padded = tensors[0].new_full((len(batch), max_len), pad_val)
            for row, tensor in enumerate(tensors):
                if tensor.ndim != 1 or tensor.shape != batch[row]["input_ids"].shape:
                    raise ValueError(f"{batch[row]['sample_id']}: {key} must have one value per input token")
                padded[row, : tensor.shape[0]] = tensor
            out[key] = padded
        else:
            out[key] = torch.cat(tensors, dim=0)
    out["sample_ids"] = [item["sample_id"] for item in batch]
    return out


def evaluate_loss(model: torch.nn.Module, dataset: Dataset, batch_size: int) -> float | None:
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    total_loss = 0.0
    total_tokens = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(model.device) for k, v in batch.items() if k not in ("sample_ids", "token_weights")}
            supervised = int((inputs["labels"] != -100).sum().item())
            outputs = model(**inputs)
            total_loss += float(outputs.loss.item()) * supervised
            total_tokens += supervised
    model.train()
    return total_loss / total_tokens if total_tokens else None


def main() -> None:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, get_cosine_schedule_with_warmup

    ap = argparse.ArgumentParser(description="Qwen3.5-9B LoRA V2 Trainer")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.10)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--include-mlp", action="store_true")
    ap.add_argument("--include-vision-merger", action="store_true")
    ap.add_argument("--grade-loss-weight", type=float, default=1.0)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=202612179)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--train-file", default="lora_train_basis.jsonl")
    ap.add_argument("--val-file", default="lora_val_a_basis.jsonl")
    args = ap.parse_args()
    if not math.isfinite(args.grade_loss_weight) or args.grade_loss_weight < 0:
        ap.error("--grade-loss-weight must be finite and nonnegative")
    if not 0 <= args.label_smoothing <= 1:
        ap.error("--label-smoothing must be between 0 and 1")

    set_seed(args.seed)
    train_path = args.data_dir / args.train_file
    val_path = args.data_dir / args.val_file
    if not train_path.is_file():
        raise SystemExit(f"缺少训练数据: {train_path}")

    run_dir = args.runs_dir / args.run_name
    if run_dir.exists():
        raise SystemExit(f"产出目录已存在: {run_dir}")
    run_dir.mkdir(parents=True)

    print("=== 加载模型 ===", flush=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    )
    print(f"  基座加载 {time.time() - t0:.1f}s，显存 {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    targets = find_target_modules(
        model, include_mlp=args.include_mlp, include_vision_merger=args.include_vision_merger
    )
    print(f"=== LoRA 目标层 {len(targets)} 个 | {describe_targets(targets)} ===", flush=True)
    bad_vis = [n for n in targets if ".visual.blocks." in n]
    if bad_vis:
        raise SystemExit(f"视觉主干块被误纳入 LoRA: {bad_vis[:3]}")

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  可训练 {trainable / 1e6:.2f}M / 总 {total / 1e6:.1f}M ({100 * trainable / total:.3f}%)", flush=True)

    dataset = DamageDatasetV2(train_path, processor, grade_loss_weight=args.grade_loss_weight)
    val_ds = DamageDatasetV2(val_path, processor, grade_loss_weight=1.0) if val_path.is_file() else None
    print(f"  训练样本 {len(dataset)} 条 | 验证集 {len(val_ds) if val_ds else 0} 条", flush=True)

    # Probe mask and grade-token span alignment
    probe = dataset[0]
    keep = probe["labels"] != -100
    print(f"  掩码自检 [{probe['sample_id']}]: 监督 {int(keep.sum())} tokens | {processor.tokenizer.decode(probe['labels'][keep])[:120]!r}", flush=True)
    if args.grade_loss_weight != 1.0:
        span = probe["grade_span"]
        grade_str = processor.tokenizer.decode(probe["input_ids"][span[0] : span[1]])
        print(f"  等级加权自检: λ={args.grade_loss_weight} span={span} decoded={grade_str!r}", flush=True)

    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = min(steps_per_epoch * args.epochs, args.max_steps) if args.max_steps else steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(
        f"=== 开始训练 === epochs={args.epochs} total_steps={total_steps} lr={args.lr} "
        f"grade_w={args.grade_loss_weight} smooth={args.label_smoothing} vision_merger={args.include_vision_merger}",
        flush=True,
    )

    history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    best_val_loss: float | None = None
    best_epoch: int | None = None
    global_step = 0
    running = 0.0
    running_count = 0
    t_start = time.time()
    stop = False
    use_custom_loss = args.grade_loss_weight != 1.0 or args.label_smoothing > 0.0

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        batches_in_epoch = len(loader)
        remainder = batches_in_epoch % args.grad_accum
        for micro, batch in enumerate(loader, start=1):
            token_w = batch["token_weights"].to(model.device)
            labels = batch["labels"].to(model.device)
            inputs = {k: v.to(model.device) for k, v in batch.items() if k not in ("sample_ids", "token_weights")}
            if use_custom_loss:
                fwd_inputs = {k: v for k, v in inputs.items() if k != "labels"}
                outputs = model(**fwd_inputs)
                raw_loss = compute_weighted_causal_loss(
                    outputs.logits, labels, token_weights=token_w, label_smoothing=args.label_smoothing
                )
            else:
                outputs = model(**inputs)
                raw_loss = outputs.loss

            in_partial = bool(remainder) and micro > batches_in_epoch - remainder
            accum = remainder if in_partial else args.grad_accum
            (raw_loss / accum).backward()
            running += float(raw_loss.item())
            running_count += 1

            if micro % args.grad_accum == 0 or micro == batches_in_epoch:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                mean_loss = running / running_count
                history.append({
                    "step": global_step,
                    "epoch": epoch + 1,
                    "loss": round(mean_loss, 6),
                    "lr": f"{scheduler.get_last_lr()[0]:.3e}",
                    "elapsed_seconds": round(time.time() - t_start, 2),
                })
                if global_step % 15 == 0 or global_step <= 3 or global_step == total_steps:
                    print(
                        f"  step {global_step:4d}/{total_steps} epoch {epoch + 1} loss {mean_loss:.4f} "
                        f"lr {scheduler.get_last_lr()[0]:.2e} {time.time() - t_start:.0f}s",
                        flush=True,
                    )
                running = 0.0
                running_count = 0
                if args.max_steps and global_step >= args.max_steps:
                    stop = True
                    break
        if stop and micro < batches_in_epoch:
            model.save_pretrained(run_dir / f"adapter_step_{global_step}")
            break
        model.save_pretrained(run_dir / f"adapter_epoch_{epoch + 1}")
        if val_ds:
            vloss = evaluate_loss(model, val_ds, args.batch_size)
            print(f"  epoch {epoch + 1} val_a_loss {vloss:.6f}", flush=True)
            val_history.append({"epoch": epoch + 1, "val_a_loss": round(vloss, 6)})
            if best_val_loss is None or vloss < best_val_loss:
                best_val_loss = vloss
                best_epoch = epoch + 1
                model.save_pretrained(run_dir / "adapter_best_a")
        if stop:
            break

    train_s = time.time() - t_start
    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["step", "epoch", "loss", "lr", "elapsed_seconds"])
        w.writeheader()
        w.writerows(history)
    with (run_dir / "val_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "val_a_loss"])
        w.writeheader()
        w.writerows(val_history)
    (run_dir / "train_log.json").write_text(
        json.dumps(
            {
                "run_name": args.run_name,
                "train_data": str(train_path),
                "train_samples": len(dataset),
                "epochs": args.epochs,
                "completed_steps": global_step,
                "lr": args.lr,
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_alpha,
                "lora_dropout": args.lora_dropout,
                "include_mlp": args.include_mlp,
                "include_vision_merger": args.include_vision_merger,
                "grade_loss_weight": args.grade_loss_weight,
                "label_smoothing": args.label_smoothing,
                "target_module_count": len(targets),
                "target_groups": describe_targets(targets),
                "trainable_params": trainable,
                "best_epoch_a": best_epoch,
                "best_val_a_loss": best_val_loss,
                "final_loss": history[-1]["loss"] if history else None,
                "train_seconds": round(train_s, 1),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"TRAIN_V2_DONE {args.run_name} elapsed_min={train_s / 60:.1f} best_epoch={best_epoch} best_val_a={best_val_loss}", flush=True)


if __name__ == "__main__":
    main()
