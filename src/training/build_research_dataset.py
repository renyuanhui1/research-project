#!/usr/bin/env python3
"""Build a read-only-source 08+14 research subset; standard library only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import struct
from collections import Counter, defaultdict
from pathlib import Path

CATEGORIES = ("船只", "建筑物", "车辆", "飞机", "机库", "塔台")
LEVELS = {"D0": "无毁伤", "D1": "轻度毁伤", "D2": "重度毁伤"}
SEVERITY = {"D0": "intact", "D1": "minor", "D2": "severe"}
BATCHES = ("20261008", "20261014")
PROMPT = """请依据无人机图像中直接可见的结构，评估最清晰、最主要目标的外观损伤。
无毁伤：可见结构完整，无明确破损或变形。
轻度毁伤：局部穿孔、撕裂、凹折、边缘破损或有限缺件，主体及关键连接仍连续。
重度毁伤：大面积或主体/关键结构明显断裂、缺失、塌陷或整体失稳。
不要根据外观推断功能损失；正常门窗、舱口、格栅、阴影和做旧不算损伤。
看不清的部位不得编造。"""


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(path):
    return str(path).replace("\\", "/").casefold()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class UnionFind:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}

    def find(self, key):
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def metadata14(root):
    """Read all published 14 records for lineage, including unselected categories."""
    rows = [json.loads(line) for line in (root / "20261014/标注.jsonl").open(encoding="utf-8") if line.strip()]
    result = {r["sample_id"]: r for r in rows}
    if len(rows) != len(result):
        raise ValueError("Duplicate 14 metadata IDs")
    return result


def excluded_lineage(meta):
    """Propagate known 07 ancestry by reference hashes and original paths, never read 07."""
    hashes = {r["image_sha256"]: sid for sid, r in meta.items()}
    paths = {}
    for sid, r in meta.items():
        for key in ("source_generated_image", "source_generated_image_original"):
            if r.get(key):
                paths[norm(r[key])] = sid
    edges = {}
    for sid, r in meta.items():
        parents = {hashes[h] for h in r.get("generation_input_sha256", []) if h in hashes}
        parents.update(paths[norm(p)] for p in r.get("generation_input_images", []) if norm(p) in paths)
        edges[sid] = parents
    direct = {sid for sid, r in meta.items() if any("20261007" in norm(p) for p in r.get("generation_input_images", []))}
    excluded = set(direct)
    while True:
        more = {sid for sid, parents in edges.items() if parents & excluded}
        if more <= excluded:
            break
        excluded.update(more)
    return excluded, direct, edges


def load_rows(root):
    meta = metadata14(root)
    excluded, direct, edges = excluded_lineage(meta)
    rows, quarantine, snapshots = [], [], []
    for batch in BATCHES:
        index = root / batch / "样本索引_五列.csv"
        snapshots.append({"path": str(index), "sha256": digest(index)})
        with index.open(encoding="utf-8-sig", newline="") as fh:
            raw = list(csv.DictReader(fh))
        for x in raw:
            category, grade, sid = x["类别"].strip(), x["等级"].strip(), x["编号"].strip()
            if category not in CATEGORIES:
                continue
            if grade not in LEVELS or not x["描述"].strip():
                raise ValueError(f"Bad grade/evidence: {batch}/{sid}")
            image = (root / batch / x["相对路径"]).resolve()
            if not image.is_relative_to((root / batch).resolve()) or not image.is_file():
                raise ValueError(f"Invalid/missing image: {image}")
            sha = digest(image)
            with image.open("rb") as fh:
                header = fh.read(24)
            if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
                raise ValueError(f"Invalid PNG header: {image}")
            width, height = struct.unpack(">II", header[16:24])
            r = meta.get(sid) if batch == "20261014" else None
            if batch == "20261014":
                if r is None or r["image_sha256"] != sha or r["observed_grade"] != grade or r["category"] != category:
                    raise ValueError(f"14 metadata mismatch: {sid}")
                if (root / batch / r["image_path"]).resolve() != image:
                    raise ValueError(f"14 metadata path mismatch: {sid}")
                if (r["width"], r["height"]) != (width, height):
                    raise ValueError(f"14 metadata dimensions mismatch: {sid}")
            record = {
                "uid": f"{batch}/{sid}", "source_batch": batch, "sample_id": sid,
                "category": category, "source_grade": grade, "damage_level": LEVELS[grade],
                "provisional_severity": SEVERITY[grade], "visible_evidence": x["描述"].strip(),
                "image_path": str(image), "image_sha256": sha, "width": width, "height": height,
                "view": r.get("observed_view", "unknown") if r else "unknown",
                "damaged_parts": r.get("damaged_parts") if r else None,
                "parts_label_available": r is not None,
                "references": r.get("generation_input_images", []) if r else [],
                "reference_hashes": r.get("generation_input_sha256", []) if r else [],
                "label_status": "legacy_AI_observation_not_reverified",
                "current_rule_verified": False, "groundtruth_verified": False,
                "provenance_status": "UE_reference_identity_unresolved" if r else "reference_metadata_unavailable",
                "scene_group": f"{batch}/{category}/{sid.rsplit('_', 1)[-1]}" if not r else f"{batch}/{sid}",
            }
            if r and sid in excluded:
                record["exclusion_reason"] = "direct_07_reference" if sid in direct else "derived_07_reference"
                quarantine.append(record)
            else:
                rows.append(record)
    # Include metadata fingerprint; no access to any 07 file.
    p = root / "20261014/标注.jsonl"
    snapshots.append({"path": str(p), "sha256": digest(p)})
    if len({r["uid"] for r in rows + quarantine}) != len(rows) + len(quarantine):
        raise ValueError("Duplicate qualified sample IDs")
    return rows, quarantine, snapshots, meta, edges


def assign_splits(rows, seed=20261201, holdout_groups=5):
    """14 is training-only; 08 grouped holdouts, hash/reference links never cross."""
    uf = UnionFind(r["uid"] for r in rows)
    seen = {}
    for r in rows:
        for tag in ("scene:" + r["scene_group"], "sha:" + r["image_sha256"]):
            if tag in seen:
                uf.union(r["uid"], seen[tag])
            else:
                seen[tag] = r["uid"]
    hashes = {r["image_sha256"]: r["uid"] for r in rows}
    for r in rows:
        for h in r["reference_hashes"]:
            if h in hashes:
                uf.union(r["uid"], hashes[h])
    groups = defaultdict(list)
    for r in rows:
        groups[uf.find(r["uid"])].append(r)
    assigned = {}
    for category in CATEGORIES:
        eligible = sorted(k for k, group in groups.items()
                          if {r["source_batch"] for r in group} == {"20261008"}
                          and {r["category"] for r in group} == {category})
        random.Random(f"{seed}:{category}").shuffle(eligible)
        if len(eligible) < 2 * holdout_groups + 1:
            raise ValueError(f"Insufficient independent 08 groups for {category}")
        for k in eligible[:holdout_groups]:
            assigned[k] = "validation"
        for k in eligible[holdout_groups:2 * holdout_groups]:
            assigned[k] = "test"
    for r in rows:
        r["split_group"] = uf.find(r["uid"])
        r["split"] = assigned.get(r["split_group"], "train")
    validate_splits(rows)


def validate_splits(rows):
    for field in ("uid", "scene_group", "split_group", "image_sha256"):
        seen = {}
        for r in rows:
            value = r[field]
            if value in seen and seen[value] != r["split"]:
                raise ValueError(f"Cross-split {field}: {value}")
            seen[value] = r["split"]
    image_splits = {r["image_sha256"]: r["split"] for r in rows}
    for r in rows:
        for sha in r["reference_hashes"]:
            if sha in image_splits and image_splits[sha] != r["split"]:
                raise ValueError(f"Cross-split image reference: {r['uid']}")
    if any(r["source_batch"] == "20261014" and r["split"] != "train" for r in rows):
        raise ValueError("14 must be training-only")


def make_sample(row, fmt):
    answer = {"damage_level": row["damage_level"]}
    requirement = '仅输出 JSON：{"damage_level":"无毁伤/轻度毁伤/重度毁伤"}。'
    if fmt == "basis":
        answer = {"判断依据": row["visible_evidence"], **answer}
        requirement = '先写可见依据再定级，仅输出 JSON：{"判断依据":"可见依据","damage_level":"无毁伤/轻度毁伤/重度毁伤"}。'
    return {"messages": [
        {"role": "user", "content": [{"type": "image", "image": row["image_path"]}, {"type": "text", "text": PROMPT + "\n" + requirement}]},
        {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}],
        "meta": {"sample_id": row["uid"], "dataset": row["source_batch"], "split": row["split"],
                 "target_type": row["category"], "ground_truth_v2": row["source_grade"],
                 "damage_level": row["damage_level"], "view": row["view"], "is_official": False,
                 "image_path": row["image_path"], "label_status": row["label_status"]}}


def build(root, out, seed=20261201):
    if out.exists():
        raise FileExistsError(f"Refuse overwrite: {out}")
    rows, quarantine, snapshots, meta, edges = load_rows(root)
    rows.sort(key=lambda r: r["uid"])
    assign_splits(rows, seed)
    out.mkdir(parents=True)
    (out / "splits").mkdir()
    (out / "vlm").mkdir()
    (out / "audit").mkdir()
    jsonl(out / "manifest.jsonl", rows)
    jsonl(out / "audit/quarantine_07_lineage.jsonl", quarantine)
    # Keep selected 14 source annotations, including their original prompts, intact.
    jsonl(out / "audit/source14_records.jsonl", [meta[r["sample_id"]] for r in rows + quarantine if r["source_batch"] == "20261014"])
    for split, suffix in (("train", "train"), ("validation", "val_a"), ("test", "test_a")):
        subset = [r for r in rows if r["split"] == split]
        jsonl(out / "splits" / f"{split}.jsonl", subset)
        for fmt in ("level", "basis"):
            name = f"lora_{suffix}{'_basis' if fmt == 'basis' else ''}.jsonl"
            jsonl(out / "vlm" / name, [make_sample(r, fmt) for r in subset])
    counts = Counter((r["split"], r["source_batch"], r["category"], r["source_grade"], r["view"]) for r in rows)
    with (out / "counts.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["split", "source_batch", "category", "grade", "view", "count"])
        writer.writerows([*k, n] for k, n in sorted(counts.items()))
    summary = {
        "dataset": out.name, "seed": seed, "batches": list(BATCHES), "categories": list(CATEGORIES),
        "samples": len(rows), "quarantined_07_lineage": len(quarantine),
        "by_split": dict(Counter(r["split"] for r in rows)),
        "by_batch": dict(Counter(r["source_batch"] for r in rows)),
        "by_category": dict(Counter(r["category"] for r in rows)),
        "by_grade": dict(Counter(r["source_grade"] for r in rows)),
        "by_view": dict(Counter(r["view"] for r in rows)),
        "split_groups": len({r["split_group"] for r in rows}),
        "unique_image_hashes": len({r["image_sha256"] for r in rows}),
        "source_snapshots": snapshots,
        "checks": {"image_exists_and_png_header": "passed", "14_hash_dimensions_grade_agree": "passed",
                   "qualified_ids_unique": "passed", "known_07_lineage_excluded": "passed",
                   "groups_and_image_hashes_disjoint": "passed", "known_image_reference_edges_disjoint": "passed",
                   "source_relabeling": "not_done", "full_image_visual_review": "not_done",
                   "UE_test_reference_identity": "unresolved", "near_duplicate_visual_search": "not_done"},
        "limitations": ["Legacy AI labels are provisional, not expert ground truth; current severe boundaries need review.",
                        "08 reference metadata unavailable; no claim of exhaustive 07 ancestry exclusion.",
                        "14 uses historical UE references; identity overlap with UE evaluation targets unresolved.",
                        "14 only in training; synthetic holdouts are 08-only, not a mixed-domain or UE generalization test.",
                        "No 07 data opened, included or used for checkpoint selection.",
                        "No detection boxes or masks generated; unavailable 08 damaged_parts are null, not empty labels."],
    }
    dump(out / "summary.json", summary)
    refs = defaultdict(list)
    for r in rows:
        for p in r["references"]:
            refs[norm(p)].append(r["uid"])
    dump(out / "audit/reference_sources.json", {"status": "identity_unresolved_not_leakage_clearance", "references": dict(sorted(refs.items()))})
    dump(out / "config.json", {"source_root": str(root), "batches": list(BATCHES), "categories": list(CATEGORIES),
                               "seed": seed, "08_groups_per_category": {"validation": 5, "test": 5},
                               "14_policy": "train_only_exclude_known_07_ancestry", "copy_images": False,
                               "prompt": PROMPT, "grade_mapping": SEVERITY})
    (out / "README.md").write_text(f"""# 当前课题合成图像数据集

## 是什么
从 08、14 批筛选船只、建筑物、车辆、飞机、机库、塔台。正式索引 {len(rows)} 张；已知 07 参考衍生样本 {len(quarantine)} 张只列入隔离清单，不进训练/验证/测试。不是新生图，也没有启动训练。

## 怎么用
- `manifest.jsonl`：统一索引，绝对图像路径指向只读使用的原数据，不复制原图。移动源目录后需重新建集。
- `splits/`：train / validation / test；划分见 `summary.json`。
- `vlm/lora_train_basis.jsonl`：依据+等级训练集；`lora_val_a_basis.jsonl`：选点验证；`lora_test_a_basis.jsonl`：最终合成图测试。无后缀版本只输出等级。
- 兼容服务器 `train/scripts/train_lora.py` 的消息结构和绝对图像路径；`--data-dir` 指向本目录 `vlm/`。尚未跑模型加载或训练验证。不提供 val_b，也不使用 07。
- `audit/source14_records.jsonl` 保留 14 原始提示词/依据/部位与来源；`quarantine_07_lineage.jsonl` 只记被排除的 14 记录，不包含 07 图片或标注。
- `counts.csv` 提供按批次/类别/等级/视角/切分的数量统计。

## 标签与范围
三档源标签保持不变，D0/D1/D2 暂对应 intact/minor/severe；并未逐图重标。旧训练提示词包含功能判断，当前改为只依据可见结构；不能声称这一步已完成标签语义校准。basis 使用原有可见依据，不编造新解释。14 部位标注保留；08 没有独立部位标注，用 null 表示未知，不能当作“无损伤部位”。这版不产出带部位监督的完整训练答案。AI 观察标签未经专家核验。

不把吊装车等同叉车/自卸车；本版不加入吊装车。类别相同不保证细分目标外观相同。

## 切分与限制
08 同类别同场景编号的三档样本整体分组，每类 5 组验证、5 组测试，其余训练，种子 {seed}。14 全部仅用于训练，避免其大量共用生成参考图跨训练/测试；已知原图哈希重复/参考边不会跨切分。07 从未作为数据源打开。14 中可记录的 07 参考链已排除，但 08 缺少参考元数据，不能声称穷尽所有未知祖先。

当前验证/测试只代表 08 合成图的留出场景，不能证明近景、UE 或跨场景泛化。可以用此验证集作域内选点，但不能保证跨域最佳。14 的 UE 参考图与 UE 测试目标的身份尚未确认，UE 结果只能先作为开发诊断，不能宣称独立泛化结论。视觉近重复、语义标签与图像质量尚未逐图复核。

## 运行原理
`build_research_dataset.py` 读取两个源索引与 14 元数据 → 筛六类 → 哈希/PNG头校验 → 传播已知 07 来源并隔离 → 08 场景与哈希分组 → 固定种子切分、14训练专用 → 输出索引/消息/审计。只使用标准库，不改原数据、不增依赖。

复现：`python3 -I build_research_dataset.py --source-root {root} --out-dir <不存在的新目录>`。脚本拒绝覆盖已有输出，源文件指纹见 `summary.json`，实际建集日志另存 `build.log`。
""", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    build(args.source_root.resolve(), args.out_dir.resolve(), args.seed)


if __name__ == "__main__":
    main()
