# 2026-12-15 至 12-17｜研究内容二：纯外部多样化背景合成数据集（vFinal-1050）、LoRA 容量消融与隐状态自适应滑窗（Plan A + 2A）

- **时间范围**：2026-12-15 至 2026-12-17
- **实验状态**：已完成并归档主模型与全套消融（训练/推理均正常收尾，GPU 进程归零）
- **核心结论**：在严格零 UE 场景图参与训练的前提下，使用本地 `Qwen-Image-2.1` 构造统一 42 种多样化背景纯外部合成集 `vFinal-1050 Diverse-BG`（经 `27B` 盲审去伪影并 1:1:1 类均衡为 `831` 训练样本），配合 **`Qwen3.5-9B` `r=16 + MLP` LoRA** 与 **Plan A 隐状态贝叶斯滑窗（观测噪声底 $\varepsilon=0.10$ + 2A 盲测 30 m 目标面积占比自适应权重）**，在 104 个冻结真实 UE 目标上的整体三级准确率（`D0/D1/D2`）由零样本基线 **`42/104 (40.4%)`**（30 m 单图）/ **`50/104 (48.1%)`**（10 m 单图）提升至 **`73/104 (70.2%)`**，超越旧版 `12.1 LoRA` 单图（`62/104 = 59.6%`）与旧版加 2A 滑窗（`69/104 = 66.3%`）。

---

## 1. 目的与评测口径

1. **目的**：解决研究内容二中“外部合成域与 UE 真实巡检域分布差异大、单帧远/近景尺度失配、旧版多图直喂掉点”三大问题，建立从**纯外部可控数据合成 → 盲审过滤 → LoRA 容量标定 → 隐状态跨尺度自适应融合**的完整实验证据链。
2. **环境与资产**：
   - 训练/合成/评测服务器：`153-ryh`（NVIDIA RTX PRO 6000 Blackwell 96 GB，环境 `ryh-lora`）
   - 基座模型：`/data/ryh2025/project/base_models/Qwen3.5-9B-hf`
   - 统一评测集：双场景 104 个冻结真实 UE 目标（[unified_104_index.json](../../runs/evaluation/20261216-vfinal-1050-divbg-bal-104/unified_104_index.json)，机场 + 海港，4 个固定距离观测视角 `far_crop / 30m_crop / 10m_full / 5m_full`），全程零真值类别/ID 泄露。
3. **指标口径**：统一报告全量 104 目标的**整体三级准确率（`D0/D1/D2`，正确数/总数及百分比）**。

---

## 2. 方法与关键工程改进

### 2.1 纯外部合成集 `vFinal-1050 Diverse-BG` 与双轮联合审核

- **生成与盲审脚本**：
  - [generate_qwen_image21_vfinal.py](../../src/training/generate_qwen_image21_vfinal.py)
  - [audit_and_build_vfinal.py](../../src/training/audit_and_build_vfinal.py)
- **两轮小批次试跑与 Codex `gpt-6.3-astra (high)` 联合审核修订**：
  - **R1（42 图，[runs/smoke/20261216-vfinal-pilot-r1/](../../runs/smoke/20261216-vfinal-pilot-r1/)）**：暴露采样组合固定绑定、画幅过满、同源编辑相机漂移、部分机库临水孤岛与跑道悬浮侧壁等问题。
  - **R2（63 图，[runs/smoke/20261216-vfinal-pilot-r2/](../../runs/smoke/20261216-vfinal-pilot-r2/)）+ R3 抽检**：修复纵横画幅留白与边缘裁切保护、引入 42 种解耦真实背景（每类 6 种背景 × 6 种光照，350 组三元组组合唯一率 100%）、像素锁定同源编辑提示词、消除跑道“空白/留白”白边触发词，并增加 D0→D1/D2 级联续跑失效与 `target_clipped_edge` 边缘裁切盲审过滤。
- **全量产出**：服务器 `/data/ryh2025/local/datasets/20261216_qwen_img21_vfinal/full_1050_divbg` 共生成 **1,050/1,050** 张纯外部图像（零 UE 原图）；经 `Qwen3.5-27B` 盲审清洗保留 **886/1,050（84.4%）**（796 训练 / 90 验证），随后对训练集中占比偏低的 `D2` 做 1:1:1 类别均衡得到 `vlm_clean_bal`（`831` 训练样本，每级 `277` 条；验证集 `val_a` 固定 `90` 条）。

### 2.2 隐状态贝叶斯滑窗（Plan A）与盲测面积占比自适应权重（2A）

- **实现脚本与单测**：
  - [eval_latent_sliding_window.py](../../src/evaluation/eval_latent_sliding_window.py)
  - [test_eval_latent_sliding_window.py](../../tests/test_eval_latent_sliding_window.py)
- **三项关键修正**：
  1. **中文 BPE 首 token 对齐**：修复 `Qwen3.5` 分词中 `"轻度毁伤"` 首 token 为 `"轻度"`（`119578`）、`"重度毁伤"` 首 token 为 `"重度"`（`119458`）、`"无毁伤"` 为 `"无"`（`95979`）导致的概率错配，改用 `class_token_groups` 上 `logsumexp`，使概率预测与生成等级一致率达 `99.5%–100.0%`。
  2. **HMM 观测噪声底（$\varepsilon=0.10$）**：在 `bayes_fuse` 中用 $p_{\text{eff}}=(1-\varepsilon)p+\varepsilon/3$ 替代裸 `max(p, 1e-6)`，消除单帧极端自信误判触发 `-13.8` 对数否决权的问题。
  3. **2A 盲测目标面积占比自适应权重**：仅依据 `30m_crop` 的在线 GDINO 框面积占全画幅比例 $a_{30}$（不依赖目标类别或任何真值），动态调整远/近景权重：
     - 小目标（$a_{30} < 0.08$）：`far=0.20, 30m=0.75, 10m=1.35, 5m=1.05`（提高近景特写权重）；
     - 大目标（$a_{30} > 0.22$）：`far=0.40, 30m=1.25, 10m=1.35, 5m=0.45`（抑制 5 m 过近贴脸失真）；
     - 常规目标（$0.08 \le a_{30} \le 0.22$）：`far=0.35, 30m=1.00, 10m=1.35, 5m=0.65`。

---

## 3. 核心实验结果（104 冻结 UE 目标整体三级准确率 `D0/D1/D2`）

### 3.1 基线、数据演进与 LoRA 容量主表

| 模型 / 实验配置 | 训练数据与参数 | `30m_crop` | `10m_full` | 硬投票 `hard_F1` | 固定 Plan A (`3v, ε=0.10`) | 固定 Plan A (`all4, ε=0.10`) | 2A 自适应滑窗 (`all4, ε=0.10`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen35_9b_zeroshot` | 零微调基座 | `42/104 (40.4%)` | `50/104 (48.1%)` | `50/104 (48.1%)` | `47/104 (45.2%)` | `50/104 (48.1%)` | `50/104 (48.1%)` |
| `legacy_1201_lora` | 历史 08+14 混合集 | `60/104 (57.7%)` | `62/104 (59.6%)` | `65/104 (62.5%)` | `65/104 (62.5%)` | `67/104 (64.4%)` | `69/104 (66.3%)` |
| 早期分批混合最优 (`n1238_lr3e5_e2`) | Batch-1+2+3 (`1,238`, `r=8`) | `59/104 (56.7%)` | `62/104 (59.6%)` | `66/104 (63.5%)` | `65/104 (62.5%)` | `66/104 (63.5%)` | `67/104 (64.4%)` |
| `vFinal-1050` 未均衡 (`r=8`) | `796` 样本, `r=8`, 仅注意力 | `64/104 (61.5%)` | `63/104 (60.6%)` | `64/104 (61.5%)` | `66/104 (63.5%)` | `65/104 (62.5%)` | `64/104 (61.5%)` |
| `vFinal-1050 bal` (`r=8`) | `831` 均衡, `7.47M`, `lr=4e-5` | `57/104 (54.8%)` | `65/104 (62.5%)` | `66/104 (63.5%)` | `66/104 (63.5%)` | `67/104 (64.4%)` | `67/104 (64.4%)` |
| **`vFinal-1050 bal` (`r=16 + MLP`, 主模型)** | **`831` 均衡, `40.11M`, `lr=2.5e-5, drop=0.10, e2`** | **`63/104 (60.6%)`** | **`67/104 (64.4%)`** | **`68/104 (65.4%)`** | **`71/104 (68.3%)`** | **`71/104 (68.3%)`** | **`73/104 (70.2%)`** |
| `vFinal-1050 bal` (`r=32 + MLP`) | `831` 均衡, `80.22M`, `lr=2e-5, drop=0.10, e2` | `62/104 (59.6%)` | `64/104 (61.5%)` | `64/104 (61.5%)` | `68/104 (65.4%)` | `65/104 (62.5%)` | `65/104 (62.5%)` |

> **参考上界（域内 UE 5 折交叉验证，含 80% 真实 UE 目标参与训练）**：历史归档 [20261204-vlm-5fold-lora/summary.json](../../runs/evaluation/20261204-vlm-5fold-lora/summary.json) 中单视图 `69/104 (66.3%)`–`75/104 (72.1%)`、三视图融合 `78/104 (75.0%)`。纯外部零 UE 微调主模型 `73/104 (70.2%)` 已逼近域内 5 折上界（差距 `4.8 pp`）。

### 3.2 LoRA 容量倒 U 型曲线验证（`vFinal-1050 bal`, 同数据同种子 `2026121699`）

| 容量档位 | 挂载层数 | 可训练参数（占比） | 训练 `final_loss` | 合成验证 `val_a_loss` | 2A 整体三级准确率 | 诊断 |
|---|---:|---:|---:|---:|---:|---|
| `r=8, alpha=16`（无 MLP） | `104` | `7.47M` (`0.079%`) | `0.506` | `0.498` | `67/104 (64.4%)` | 欠拟合，难以充分吸收 42 背景视觉语义 |
| **`r=16, alpha=32` + MLP** | **`200`** | **`40.11M` (`0.424%`)** | **`0.375`** | **`0.440`** | **`73/104 (70.2%)`** | **跨域泛化最优拐点** |
| `r=32, alpha=64` + MLP | `200` | `80.22M` (`0.845%`) | `0.280` | `0.424` | `65/104 (62.5%)` | 合成域过拟合（合成 loss 更低但 UE 全视角掉点） |

### 3.3 对比实验：显式多图上下文微调（Plan B）与早期分批数据规模曲线

- **Plan B（显式多图 LoRA，[build_and_eval_multiview_context.py](../../src/training/build_and_eval_multiview_context.py)）**：在 2D 中心裁剪合成多图对上分别验证从零微调（`ctx2=63/104 (60.6%)`、`ctx3=61/104 (58.7%)`）与基于单图 LoRA 续训（`ctx2=60/104 (57.7%)`、`ctx3=63/104 (60.6%)`），均明显低于 Plan A 隐状态融合，原因在于外部合成 2D 裁剪与无人机真实 3D 接近视角存在结构失配。
- **早期分批数据规模消融（[build_scaling_b123_clean.py](../../src/training/build_scaling_b123_clean.py)）**：`n250 → n500 → n1000 → n1238` 在 2A 滑窗下分别为 `64/104 (61.5%) → 65/104 (62.5%) → 64/104 (61.5%) → 65/104 (62.5%)`（匹配低学习率 `n1238_lr3e5_e2` 达 `67/104 (64.4%)`），表明混拼不同口径批次提升有限，而统一口径 + 多样化背景 + 类均衡 + 合适 LoRA 容量才是突破 `70%` 的主因。

### 3.4 2026-12-17 增补验证：31 错例复盘、2A 固定框修复与同 4 图干净消融、跨域 2×2 方法消融及 RescueNet 真实公开集验证

1. **2A 固定中心框 bug 修复与同 4 图干净消融**（[eval_latent_sliding_window.py](../../src/evaluation/eval_latent_sliding_window.py)、[test_eval_latent_sliding_window.py](../../tests/test_eval_latent_sliding_window.py) `11/11` / 全量 `429/429` 通过，数据见 [clean_ablation_4v.json](../../runs/evaluation/20261217-r16-error-audit/clean_ablation_4v.json)）：
   - 修复 `adaptive_2a_weights` 将 26 个非 GDINO 裁剪目标（`center_fallback` 20 + `road_center` 6，固定面积比 `0.403`）误判为大目标的缺陷，回退默认权重；
   - 在严格相同 4 图输入（`far_crop / 30m_crop / 10m_full / 5m_full`）下，零样本 `Qwen3.5-9B` 由等权概率 `49/104 (47.1%)` → 修复后 2A **`51/104 (49.0%)`**；V1 主模型由等权概率 `62/104 (59.6%)` → 固定权 `71/104 (68.3%)` / 同 4 图硬投票 `71/104 (68.3%)` → 修复后 2A **`73/104 (70.2%)`**。
   - 另行验证了三套零参数搜参的距离相关物理非对称观测矩阵（[runs/smoke/20261217-asym-fusion-probe/summary.json](../../runs/smoke/20261217-asym-fusion-probe/summary.json)），在零样本（`48–49/104`）与 V1 主模型（`72–73/104`）上均未超过修复后对称 2A，故保留对称 2A（$\varepsilon=0.10$）。
2. **31 个错例的 4 视角原图逐张归因**（[error_audit_31_classified.json](../../runs/evaluation/20261217-r16-error-audit/error_audit_31_classified.json)、8 张核查拼图 [sheets/](../../runs/evaluation/20261217-r16-error-audit/sheets/)）：
   - `D1/D2` 结构边界口径漂移 `8/31 (25.8%)`、近景贴脸局部 `D1` 高估 `7/31 (22.6%)`、融合压死已有正确视角 `6/31 (19.4%)`、远距高置信 `D0` 压死 5 m 检出 `4/31 (12.9%)`、采集俯角遮挡/偏框/极微小损伤硬盲区 `6/31 (19.4%)`。
3. **纯外部 V2 增补数据与训练方法 2×2 消融**（[generate_qwen_image21_v2_supp.py](../../src/training/generate_qwen_image21_v2_supp.py)、[audit_and_build_v2.py](../../src/training/audit_and_build_v2.py)、[train_lora_v2.py](../../src/training/train_lora_v2.py)、单测 [test_train_lora_v2.py](../../tests/test_train_lora_v2.py) `30/30` 通过）：
   - 新增 336 张写实航拍靶向增补图（严格 `g==ag` 保留 `331/336 = 98.5%`，与严格重洗 V1 `846` 张合并均衡为 `1,233` 条训练 / `123` 条验证，见 [v2_audit_summary.json](../../runs/evaluation/20261217-v2-ablation/v2_audit_summary.json)）；
   - UE 104 整体三级准确率（修复后 2A）：`V1 (831) + 标准方法` **`73/104 (70.2%)`** > `V1+V2 (1,233) + 新方法(λ=2.5 + vision_merger + smooth=0.03)` `66/104 (63.5%)` > `V1 (831) + 新方法(λ=2.0 + vision_merger + smooth=0.03)` `64/104 (61.5%)` = `V1+V2 (1,233) + 标准方法` `64/104 (61.5%)`（详数见 [20261217-v2-ablation/ue104/summary_planA_104.json](../../runs/evaluation/20261217-v2-ablation/ue104/summary_planA_104.json) 与 [20261217-v1-v2method-ue104/summary_planA_104.json](../../runs/evaluation/20261217-v1-v2method-ue104/summary_planA_104.json)）。实证**纯外部合成→UE 跨域迁移时应保持视觉塔及视觉投影层冻结、等权依据正则监督与干净三维建模质感**。
4. **真实公开无人机航拍基准 RescueNet 官方 `train → test` 零泄漏验证**（*Scientific Data* 2023，Figshare 6647354 无损 TACO 源，[prepare_rescuenet_eval.py](../../src/evaluation/prepare_rescuenet_eval.py)、[prepare_rescuenet_trainval.py](../../src/evaluation/prepare_rescuenet_trainval.py)、[build_rescuenet_basis_jsonl.py](../../src/training/build_rescuenet_basis_jsonl.py)、[eval_rescuenet_vlm.py](../../src/evaluation/eval_rescuenet_vlm.py)）：
   - **协议与防泄漏审计**：按纯掩码几何规则从官方 `test` 450 帧派生冻结评测集 **202 个建筑连通域裁剪样本**（来自 177 帧，`D0=66, D1=55, D2=81`，标签映射 `2→D0, 3→D1, 4+5→D2`，真值掩码定位）；从官方 `train` 抽取均衡 **600 条**（`200×3`）、从官方 `validation` 抽取均衡 **90 条**（`30×3`），经 Codex 独立审计确认 `train / val / test` 严格归属官方 `ml:split` 且 `image_id` 与文件 **SHA-256 两两交集均为 0**；使用本地 `27B` 纯视觉生成无真值提示的客观结构依据。
   - **整体三级准确率（202 个冻结官方测试集派生建筑裁剪样本）**：
     - 零样本 `Qwen3.5-9B`：**`135/202 (66.8%)`**（[20261217-rescuenet-eval/summary_rescuenet.json](../../runs/evaluation/20261217-rescuenet-eval/summary_rescuenet.json)）；
     - 跨合成域零样本迁移对照：`V1` 合成微调 `130/202 (64.4%)`、`V2-A1` 含抗杂乱背景 `135/202 (66.8%)`（表明合成画风无法在真实民宅照片上超越基座自身真实预训练先验）；
     - **官方 `train (600)` 域内微调（完全同一套微调路线）**：标准 `r=16 + MLP` 依据前置定级提升至 **`147/202 (72.8%, +6.0 pp)`**（概率 argmax `149/202 = 73.8%`）；叠加 `λ=2.0 + vision_merger + smooth=0.03` 进一步提升至 **`150/202 (74.3%, +7.5 pp)`**（[20261217-rescuenet-finetune-test202/summary_rescuenet.json](../../runs/evaluation/20261217-rescuenet-finetune-test202/summary_rescuenet.json)）。
   - **双基准联合结论**：① 在有真实训练集的公开无人机航拍基准上，本微调路线仅用 600 条均衡样本即带来 **`+6.0 ~ +7.5 pp`** 显著提升，且同域真实数据下放开视觉投影层 + 等级加权具有明确正收益；② 在真实灾损训练图极度稀缺的特种多类目标域（UE 104，零样本仅 `40.4%–48.1%`），纯外部可控合成 + 冻结视觉侧 `r=16 + MLP` + 2A 隐状态滑窗实现 **`+22 ~ +30 pp`** 跨越式提升（`73/104 = 70.2%`），两者共同构成研究内容二的完整方法与泛化证据链。

---

## 4. 结论、边界与复核资产

1. **主模型锁定**：`20261216_vfinal_1050_bal_mlp_r16_e2/adapter_best_a`（`Qwen3.5-9B`, `r=16, alpha=32, dropout=0.10, include_mlp=True, lr=2.5e-5, epochs=2, seed=2026121699`）+ `eval_latent_sliding_window.py` 中 `latent_adapt2A_all4`（$\varepsilon=0.10$），整体三级准确率 **`73/104 (70.2%)`**，单测 [test_eval_latent_sliding_window.py](../../tests/test_eval_latent_sliding_window.py) 已离线复算精确复现 `71/104`（固定 Plan A）与 `73/104`（2A 自适应）。
2. **已知边界与论文声明**：
   - 104 个冻结 UE 目标在本次迭代中被多次用于对比不同数据配方、LoRA 容量与滑窗权重，最终论文应明确说明其属于“零 UE 训练参与的跨域验证集”，而非单次未触碰盲测集。
   - 2A 权重规则虽零依赖目标类别/真值，但当前仅在离线统一四视角采集集上验证，尚未接入在线实飞闭环重跑。
3. **归档数据与日志**：
   - 零样本与旧版基线：[runs/evaluation/20261216-planA-baselines-104/summary_planA_104.json](../../runs/evaluation/20261216-planA-baselines-104/summary_planA_104.json)
   - Plan B 消融：[runs/evaluation/20261216-planB-b1-clean-104/summary_planB_104.json](../../runs/evaluation/20261216-planB-b1-clean-104/summary_planB_104.json) · [runs/evaluation/20261216-planB-from-qwen21e2-104/summary_planB_104.json](../../runs/evaluation/20261216-planB-from-qwen21e2-104/summary_planB_104.json)
   - 早期分批规模曲线：[runs/evaluation/20261216-scaling-b123-clean-104/summary_planA_104.json](../../runs/evaluation/20261216-scaling-b123-clean-104/summary_planA_104.json) · [runs/evaluation/20261216-k1000-matched-lr-104/summary_planA_104.json](../../runs/evaluation/20261216-k1000-matched-lr-104/summary_planA_104.json) · [runs/evaluation/20261216-b13-clean-104/summary_planA_104.json](../../runs/evaluation/20261216-b13-clean-104/summary_planA_104.json)
   - `vFinal-1050` 系列（未均衡 / 均衡 `r=8` / 均衡 `r=16+MLP` 主模型 / 均衡 `r=32+MLP`）：
     - [runs/evaluation/20261216-vfinal-1050-divbg-104/summary_planA_104.json](../../runs/evaluation/20261216-vfinal-1050-divbg-104/summary_planA_104.json)
     - [runs/evaluation/20261216-vfinal-1050-divbg-bal-104/summary_planA_104.json](../../runs/evaluation/20261216-vfinal-1050-divbg-bal-104/summary_planA_104.json)
     - [runs/evaluation/20261216-vfinal-1050-bal-mlp-r16-104/summary_planA_104.json](../../runs/evaluation/20261216-vfinal-1050-bal-mlp-r16-104/summary_planA_104.json)
     - [runs/evaluation/20261217-vfinal-1050-bal-mlp-r32-104/summary_planA_104.json](../../runs/evaluation/20261217-vfinal-1050-bal-mlp-r32-104/summary_planA_104.json) · [train_log.json](../../runs/evaluation/20261217-vfinal-1050-bal-mlp-r32-104/train_log.json) · [pipeline.log](../../runs/evaluation/20261217-vfinal-1050-bal-mlp-r32-104/pipeline.log)
   - 服务器模型权重：`153-ryh:/data/ryh2025/local/train/runs/20261216_vfinal_1050_bal_mlp_r16_e2/adapter_best_a`（主模型）与 `20261217_vfinal_1050_bal_mlp_r32_e2/adapter_best_a`（过拟合对照）。
