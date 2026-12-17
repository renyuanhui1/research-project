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
