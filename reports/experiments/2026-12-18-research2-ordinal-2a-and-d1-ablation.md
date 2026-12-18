# 2026-12-18 研究二 `D1` 专项提分消融：尺度感知有序 `2A`、`level` 直出 LoRA 与近景边界合成集

- **日期**：2026-12-18
- **状态**：已完成（已复核，零残留 GPU 进程）
- **目的**：针对现行 `73/104 (70.2%)` 主方案中 `D1` 偏弱的核心瓶颈（跨尺度“远 `D0` + 近 `D2`”冲突与近景特写样本缺失），在严格零 UE 图像参与训练/调参的边界下，系统验证两阶段改进：
  1. **阶段一**：用相同 `vFinal-1050` 数据训练同源 `level` 直出标签 `9B` LoRA，并提出**尺度感知有序隐状态贝叶斯滑窗（`ord_scale_2A_4v`）**与五视角（补入 `10m_crop`）对照；
  2. **阶段二**：用本地 `Qwen-Image-2.1` 定向生成 168 张 10 m / 5 m 抵近特写 `D0/D1/D2` 对比合成图，经零样本 `Qwen3.5-9B` 盲审保留 148 张合并至 `vFinal-1050` 重训 `basis` LoRA，验证纯外部近景增补收益。

---

## 1. 环境、脚本与零泄漏核验

- **硬件与环境**：`153-ryh`（RTX PRO 6000 96 GB，`bfloat16`，单图 `batch_size=1` 确定性推理；生图环境 `/data/ryh2025/local/venv_qwen_image21/bin/python`，训练/评测环境 `/home/ryh2025/miniconda3/envs/ryh-lora/bin/python`，全程零 Ollama）。
- **新增代码与单测**：
  - 数据转换与训练：[build_level_dataset.py](../../src/training/build_level_dataset.py)、[train_lora_v2.py](../../src/training/train_lora_v2.py)（新增 `--train-file`/`--val-file`）。
  - 抵近合成与盲审合并：[generate_closeup_boundary.py](../../src/training/generate_closeup_boundary.py)、[audit_and_merge_closeup.py](../../src/training/audit_and_merge_closeup.py)。
  - 有序 `2A` 评测与汇总：[eval_level_ordinal_2a.py](../../src/evaluation/eval_level_ordinal_2a.py)、[score_ordinal_2a.py](../../src/evaluation/score_ordinal_2a.py)。
  - 单元测试：[test_eval_level_ordinal_2a.py](../../tests/test_eval_level_ordinal_2a.py)（`5/5` 通过）、[test_closeup_boundary_pipeline.py](../../tests/test_closeup_boundary_pipeline.py)（`2/2` 通过）、[test_eval_latent_sliding_window.py](../../tests/test_eval_latent_sliding_window.py)（`11/11` 通过）。
- **零泄漏核验**：SHA-256 校验 `vFinal-1050` 训练 760 张、验证 90 张与 UE 104 四视角 416 张图像重叠均为 `0`；尺度感知有序观测矩阵 `M_ORDINAL_SCALE` 为物理先验常量，未在 UE 104 标签上拟合任何参数。

---

## 2. 阶段一结果：尺度感知有序 `2A` 与 `level` 直出 LoRA 消融

### 2.1 核心方法：`ord_scale_2A_4v`
将现行 `Plan A / 2A` 对称无序噪声底 `M_nom(ε = 0.10)` 推广为一般化的**尺度感知有序传感器似然矩阵** `M_s[y_true, y_obs]`（`bayes_fuse_ordinal` 在 `M_s = M_nom(ε)` 时与原 `bayes_fuse` 数学严格等价）：
- `far_crop / 30m_crop`（远距易漏微损）：`D1` 向 `D0` 偏移（`M[D1, D0] = 0.30, M[D1, D1] = 0.62, M[D1, D2] = 0.08`）；
- `10m_full / 10m_crop`（中近均衡）：邻级对称混淆（`M[D1] = [0.16, 0.66, 0.18]`）；
- `5m_full`（近景破洞放大错觉）：`D1` 向 `D2` 偏移（`M[D1, D0] = 0.12, M[D1, D1] = 0.56, M[D1, D2] = 0.32`）。

### 2.2 UE 104 整体三级准确率（`D0/D1/D2`）

| 模型（均基于 `vFinal-1050 bal`, `r=16+MLP`） | V1 验证集（90 张） | `30m_crop` | `10m_full` | `10m_crop` | 固定无序 4 视角 | 原 `2A` 无序 4 视角 | **尺度有序固定 4 视角** | **尺度有序 `2A` 4 视角** | 尺度有序 `2A` 5 视角 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`basis`（锁定主模型）** | `85/90 (94.4%)` | `64/104 (61.5%)` | `66/104 (63.5%)` | `60/104 (57.7%)` | `71/104 (68.3%)` | `73/104 (70.2%)` | `74/104 (71.2%)` | **`76/104 (73.1%)`** | `71/104 (68.3%)` |
| `level`（直出标签） | `87/90 (96.7%)` | `64/104 (61.5%)` | `61/104 (58.7%)` | `59/104 (56.7%)` | `60/104 (57.7%)` | `62/104 (59.6%)` | `66/104 (63.5%)` | `67/104 (64.4%)` | `68/104 (65.4%)` |
| `level_tta`（+镜像，V1 预锁定） | `88/90 (97.8%)` | `62/104 (59.6%)` | `60/104 (57.7%)` | `58/104 (55.8%)` | `60/104 (57.7%)` | `61/104 (58.7%)` | `66/104 (63.5%)` | `67/104 (64.4%)` | `68/104 (65.4%)` |
| `basis + level`（线性融合） | `86/90 (95.6%)` | `65/104 (62.5%)` | `65/104 (62.5%)` | `62/104 (59.6%)` | `66/104 (63.5%)` | `67/104 (64.4%)` | `69/104 (66.3%)` | `72/104 (69.2%)` | `69/104 (66.3%)` |

> **关键亮点**：现行锁定主模型 `basis` + `ord_scale_2A_4v` **零重训即创下 `76/104 (73.1%, +2.9 pp)` 新高**（三档 1:1:1 均衡期望准确率达 **`75.89%`**），距离域内 5 折交叉验证上界（`78/104 = 75.0%`）仅差 `1.9 pp`；且 `ord_scale_2A_4v` 对全部模型均实现 `+2.9` ~ `+5.7 pp` 稳定正增益。

---

## 3. 阶段二结果：纯外部 10 m / 5 m 抵近特写边界集增补

- **生图与盲审**：`Qwen-Image-2.1` 生成 168 张（7 类 × 8 组 × `D0/D1/D2`，`closeup_10m` 与 `closeup_5m` 各半，种子 `202612189`）。因 `Qwen3.8-27B-AWQ-INT4` 在原生 `transformers` 反量化峰值需 ~59 GB 与其他进程并行触发 OOM，改用独立零样本 `Qwen3.5-9B-hf` 盲审，通过 **`148/168 (88.1%)`**（`closeup_10m` 74 张、`closeup_5m` 74 张；`D0:48 / D1:44 / D2:56`），合并入 `vFinal-1050` 后 1:1:1 均衡训练集共 **975 条**（每档 325 条，V1 验证集 90 张不变）。
- **重训与 UE 104 评测（`r=16+MLP`, `lr=2.5e-5`, `epochs=2`, `val_a_loss=0.4501`）**：

| 模型 | `30m_crop` | `10m_full` | `5m_full` | 原 `2A` 无序 4 视角 | **尺度有序 `2A` 4 视角** |
|---|---:|---:|---:|---:|---:|
| **`vfinal_base`（`vFinal-1050` 主模型）** | **`64/104 (61.5%)`** | **`66/104 (63.5%)`** | **`57/104 (54.8%)`** | **`73/104 (70.2%)`** | **`76/104 (73.1%)`** |
| `vfinal_plus_closeup`（+148 张抵近图） | `59/104 (56.7%)` | `64/104 (61.5%)` | `48/104 (46.2%)` | `65/104 (62.5%)` | `70/104 (67.3%)` |
| `ensemble_linear`（双模型线性融合） | `64/104 (61.5%)` | `66/104 (63.5%)` | `52/104 (50.0%)` | `68/104 (65.4%)` | `72/104 (69.2%)` |
| `ensemble_bayes`（双模型贝叶斯融合） | `64/104 (61.5%)` | `66/104 (63.5%)` | `52/104 (50.0%)` | `69/104 (66.3%)` | `71/104 (68.3%)` |

---

## 4. 核心结论与机制分析

1. **新最优零 UE 训练主方案确立**：**`vFinal-1050 bal`（`r=16 + MLP` `basis` LoRA）+ 尺度感知有序 `2A` 四视角滑窗（`ord_scale_2A_4v`）= `76/104 (73.1%)`**，相对原无序 `2A`（`73/104 = 70.2%`）提升 **`+2.9 pp`**，且在 4 个独立模型上全部稳定提升 **`+2.9` ~ `+5.7 pp`**，证明显式建模“远距漏微损、近距放大局部破损”的传感器观测物理是跨尺度融合的关键机制。
2. **依据优先（`basis`）是跨域正则化器**：`level` 直出标签 LoRA 在合成验证集高达 `88/90 (97.8%)`（`val_a_loss = 0.0044`），却在 UE 104 上大幅回落至 `62/104 (59.6%)`（有序 `2A` `67/104 = 64.4%`），比 `basis` 低近 `9–10 pp`，实证仅用 10 个输出 token 监督极易过拟合合成图纹理捷径，而强迫生成可见物理依据显著抑制跨域过拟合。
3. **抵近合成图未带来正增益的两个明确原因**：(a) 本轮盲审改用零样本 `9B`（而非原 `vFinal-1050` 所用的 `27B` 强教师），其偏保守的 `判断依据` 稀释了原 `27B` 依据质量，导致 `5m`/`30m` 上大量 `D2` 被压轻成 `D1`（`val_a_loss` 由 `0.440` 升至 `0.450`）；(b) 5 m 超近景下扩散模型写实纹理与 UE 3D 网格材质的域差远大于中高空视角。

---

## 5. 数据与日志链接

- 阶段一汇总与日志：[summary_level_ordinal_2a.json](../../runs/evaluation/20261218-level-ordinal-2a-ue104/summary_level_ordinal_2a.json) · [lock_level.json](../../runs/evaluation/20261218-level-ordinal-2a-ue104/lock_level.json) · [pipeline.log](../../runs/evaluation/20261218-level-ordinal-2a-ue104/pipeline.log)
- 阶段二汇总与日志：[summary_vfinal_plus_closeup_104.json](../../runs/evaluation/20261218-vfinal-plus-closeup-104/summary_vfinal_plus_closeup_104.json) · [closeup_merge_summary.json](../../runs/evaluation/20261218-vfinal-plus-closeup-104/closeup_merge_summary.json) · [vfinal_plus_closeup_latent_104.jsonl](../../runs/evaluation/20261218-vfinal-plus-closeup-104/vfinal_plus_closeup_latent_104.jsonl) · [stage45.log](../../runs/evaluation/20261218-vfinal-plus-closeup-104/stage45.log)
