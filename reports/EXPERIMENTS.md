# 机场与海港灾损巡查实验记录

本文只保留**通用口径、数据索引与里程碑摘要**（按日期倒序），完整流水与逐条记录均按阶段归档于 `reports/experiments/`。运行方式见 [使用手册](../docs/USAGE.md)，架构说明见 [架构文档](../docs/ARCHITECTURE.md)，建模规范见 [模型损伤构建与迭代指南](../docs/模型损伤构建与迭代指南.md)，规划见 [研究方案](PLAN.md)。

---

## 通用口径

- **视觉控制**：冻结 DINOv2 ViT-S/14（448 输入、32×32 特征格、softmax 温度 0.005），不训练；速度由图像匹配中心与深度生成。
- **坐标使用边界**：目标坐标仅用于模板准备、起点布置、标签生成与事后评价，不进入在线感知与控制；现有记录不代表无先验坐标下的自主搜索。
- **指标口径**：停车深度 / 参考点距离 / 表面距离分别报告；定位并列报告 3 px 容差与面积归一化距离；独立帧率以 `report.json` / `*-frames.csv` 为准（MP4 30 FPS 含重复帧）。
- **成功与限制**：部位抵近以 `arrival_confirmed=true`、入室以 `entered=true` 计成功；失败、中断及未验证边界随每条里程碑保留。

## 常用数据位置

| 内容 | 位置 |
|---|---|
| 场景真值清单（104 目标） | [海港 45](../data/metadata/scene_targets/coastal_harbor.json) · [机场主体 53](../data/metadata/scene_targets/airport.json) · [机场道路 6](../data/metadata/scene_targets/airport_runways.json) |
| 离线控制/协同与模板选型 | [runs/offline/](../runs/offline/) · [runs/demo/](../runs/demo/) |
| 部位抵近 / 入室 / 沿线 / 实飞复核 | [runs/approach/](../runs/approach/) · [runs/opening-entry/](../runs/opening-entry/) · [runs/harbor/](../runs/harbor/) · [runs/flight/](../runs/flight/) |
| 多机协同 / 训练 / 离线评测 | [runs/coordination/](../runs/coordination/) · [runs/training/](../runs/training/) · [runs/evaluation/](../runs/evaluation/) |
| 归档模型资产与阶段对照图 | Windows `D:\模型文件\`（104 目标 FBX + 预览图 + `模型清单.csv` + `演进参考\`） |

## 分阶段详报归档索引

| 归档详报 | 时间与范围 | 核心内容 |
|---|---|---|
| [2026-12-18-research2-ordinal-2a-and-d1-ablation.md](experiments/2026-12-18-research2-ordinal-2a-and-d1-ablation.md) | 2026-12-18 · V1 合成集 + UE 104 双场景 | **尺度感知有序 `2A`（`ord_scale_2A_4v`）零重训推至新纪录 `76/104 (73.1%, +2.9 pp)`**；对照证实 `basis` 跨域远胜 `level` 直出（`73.1% vs 64.4%`），及 168 张近景合成集盲审增补消融 |
| [2026-12-18-research2-dual-channel-2a.md](experiments/2026-12-18-research2-dual-channel-2a.md) | 2026-12-18 · V1 合成集 + UE 104 双场景 | 零 UE 泄漏双通道视觉探针（`visual`）与零重训提示/边缘虚化（`typed`/`soft`）× 2A 滑窗消融：单图 `10m` `orig+visual` 升至 `69/104 (66.3%)`，四视角 2A 仍以纯 `orig` LoRA `73/104 (70.2%)` 最优 |
| [2026-12-17-research2-vfinal-lora-planA.md](experiments/2026-12-17-research2-vfinal-lora-planA.md) | 2026-12-15 至 12-17 · 双场景 104 目标 | 研究二纯外部多样化背景合成集 `vFinal-1050`、Plan A/B 与数据规模消融、`r=8/16/32` 容量曲线及 2A 自适应滑窗（`73/104 = 70.2%`） |
| [2026-12-09-unified-zero-prior-6tasks.md](experiments/2026-12-09-unified-zero-prior-6tasks.md) | 2026-12-09 · 双场景 6 任务 | 任务 1 精简单一主流程 + 任务 2 零高度先验 + 任务 3 零坐标自主扫线 + `1280×400` 精简 HUD 6 条视频实飞验收 |
| [2026-12-09-task3-high-alt-approach.md](experiments/2026-12-09-task3-high-alt-approach.md) | 2026-12-09 · 海港 `Building_100` + 机场 `RUNWAY-14L-32R` | 任务 3 高空 `-45°` 斜向抵近 + `30 m` 首评确认 + 完整沿线扫描（含 `is_road=True` 在线 `hybrid`）首轮验证 |
| [2026-12-08-midrange-first-assess.md](experiments/2026-12-08-midrange-first-assess.md) | 2026-12-08 · 双场景 15 目标 | 双模式开关 `--initial-assess-mode midrange` + 高空 `-45°`（12 任务 1 + 3 任务 2 含机场机库与受阻对照）UE 扩大验证 |
| [2026-12-08-high-alt-pitch45-verify.md](experiments/2026-12-08-high-alt-pitch45-verify.md) | 2026-12-08 · 机场 2 飞机 + 海港 `Building_098` | 做法 A（`-45°` 俯角 + `70–75 m` 高空起步 + `30 m` 切换）双场景 UE 实飞验证与单机 Rerun |
| [2026-12-08-task2-harbor-oblique.md](experiments/2026-12-08-task2-harbor-oblique.md) | 2026-12-08 · 海港 `Building_098` | 远端斜向抵近、俯视净空门控、穿顶进出及单机 Rerun |
| [2026-12-08-stageB-alignment-e2e.md](experiments/2026-12-08-stageB-alignment-e2e.md) | 2026-12-08 | 阶段 B 防偏心部位防护（B1a/B1b）与高跨度停距对齐（B3）12 目标 UE 实飞对照验证 |
| [2026-12-08-stageA-alignment-audit.md](experiments/2026-12-08-stageA-alignment-audit.md) | 2026-12-08 | 阶段 A 匹配对齐向量拆解（控制 vs 匹配占比）与阶段 B 离线消融（B1/B2/B3） |
| [2026-12-08-qwen4-offline-eval.md](experiments/2026-12-08-qwen4-offline-eval.md) | 2026-12-08 | `Qwen4-35B-A3B-FP8` 纯 GPU 测速与 40 目标选型 + Attempt 4 定损离线横评 |
| [2026-12-08-task1-e2e-cuda-wind-occluded.md](experiments/2026-12-08-task1-e2e-cuda-wind-occluded.md) | 2026-12-08 | 任务 1 全在线 26 趟端到端闭环（CUDA 15 Hz + `lora_27b` + `--vlm lora` + 强阵风 + 无预设遮挡绕飞） |
| [2026-12-07-lora27b-template-closed-loop.md](experiments/2026-12-07-lora27b-template-closed-loop.md) | 2026-12-07 | 选模板闭环 Attempt 1–4 实飞逐目标明细，以及 Option 1 近景 VLM 6 组复评对比 |
| [2026-12-07-servo-anti-drift-offline.md](experiments/2026-12-07-servo-anti-drift-offline.md) | 2026-12-07 | Option 2 视觉伺服降频配对、全量程门控与部位失锁重捕获离线回放 |
| [2026-12-04-06-control-vlm.md](experiments/2026-12-04-06-control-vlm.md) | 2026-12-04 至 12-06 | 104 目标实采、3×4 VLM 评测、全量控制与阵风/换位消融、双臂试飞、40 目标模板选型 |
| [2026-12-route1-damage-templates.md](experiments/2026-12-route1-damage-templates.md) | 2026-12-05 | 80 个任务 1 目标 FBX 双向网格差部位模板离线核验与拼图复核 |
| [2026-12-scene-build.md](experiments/2026-12-scene-build.md) | 2026-12-01 至 12-03 | 双场景 104 目标建模与冻结、08+14 合成数据集、盲审及 LoRA/GDINO/离线压测 |
| [2026-11-harbor-vlm.md](experiments/2026-11-harbor-vlm.md) | 2026-11-23 至 11-30 | 海港关卡构建、三类任务首轮闭环、原生气动风场实飞对照、留出集与 VLM 横评 |
| [2026-11-airport.md](experiments/2026-11-airport.md) | 2026-11-10 至 11-21 | 跨机相机链路、机库对准与入室、飞机 19 目标验收、多目标匹配与 6 机协同实飞 |

---

## 当前有效里程碑摘要

### 2026-12-18 研究二新纪录：尺度感知有序 `2A` 隐状态滑窗推至 `76/104 (73.1%)` 及 `D1` 专项消融

- **核心突破（UE 104 冻结双场景整体三级准确率 `D0/D1/D2`，零 UE 训练与调参）**：
  - 将现行 `2A` 对称无序噪声底推广为物理先验的**尺度感知有序观测似然矩阵 `M_ORDINAL_SCALE`**（建模“远距易把 `D1` 看成 `D0`、5 m 近景易把 `D1` 放大成 `D2`”，[eval_level_ordinal_2a.py](../src/evaluation/eval_level_ordinal_2a.py)），在**不重训任何权重**的条件下，锁定主模型 `vFinal-1050 bal`（`r=16 + MLP` `basis` LoRA）由 `73/104 (70.2%)` 跃升至 **`76/104 (73.1%, +2.9 pp)`**（三档 1:1:1 均衡准确率 **`75.89%`**），距域内 5 折交叉验证上界（`78/104 = 75.0%`）仅差 `1.9 pp`。
  - 该有序 `2A` 机制在全部 4 个独立模型上均取得 `+2.9` ~ `+5.7 pp` 稳定正增益（固定权重与 `2A` 权重同步提升）。
- **两项关键反面对照（已完整归档）**：
  - 同源 `level` 直出标签 LoRA（[build_level_dataset.py](../src/training/build_level_dataset.py)）在合成验证集高达 `88/90 (97.8%)`，但跨域 UE 104 仅 `62/104 (59.6%)`（有序 `2A` `67/104 = 64.4%`），实证 `basis` 中文依据监督是抑制合成域捷径过拟合的核心正则化器。
  - 纯外部 10 m / 5 m 抵近特写合成集（168 张生成，零样本 `9B` 盲审留 148 张合并至 975 条，[generate_closeup_boundary.py](../src/training/generate_closeup_boundary.py)）重训后 UE 104 为 `65/104 (62.5%)`（有序 `2A` `70/104 = 67.3%`），主因零样本 `9B` 偏保守依据稀释了原 `27B` 强教师质量且 5 m 近景扩散纹理域差过大。
- **数据与详报**：[2026-12-18-research2-ordinal-2a-and-d1-ablation.md](experiments/2026-12-18-research2-ordinal-2a-and-d1-ablation.md) · [summary_level_ordinal_2a.json](../runs/evaluation/20261218-level-ordinal-2a-ue104/summary_level_ordinal_2a.json) · [summary_vfinal_plus_closeup_104.json](../runs/evaluation/20261218-vfinal-plus-closeup-104/summary_vfinal_plus_closeup_104.json)。

### 2026-12-18 研究二双通道视觉探针与零重训提示增强 × 2A 滑窗消融验证

- **目的与边界**：在零 UE 训练泄漏（SHA-256 校验 `train 760 / val 90 / ue104 416` 重叠为 `0`）下，基于冻结 `Qwen3.5-9B` 视觉塔在纯合成 V1 训练集拟合 6 套轻量视觉探针（`visual`）与盲测类别头，在 V1 验证集预锁定后再于 UE 104 四视角验证 `visual`、`typed`、`soft` 与 `orig` 主 LoRA（`r=16 + MLP`）的组合效果（脚本 [eval_dual_channel_2a.py](../src/evaluation/eval_dual_channel_2a.py)，单测 `6/6` 通过）。
- **核心结果（UE 104 整体三级准确率 `D0/D1/D2`）**：
  - V1 验证集预锁定方案为 `visual`（V1 验证集 `87/90 = 96.7%`），在 UE 104 上四视角 `2A` 为 **`68/104 (65.4%)`**，低于现行主基线 `orig` LoRA + `2A`（**`73/104 (70.2%)`**）。
  - 单图层面，`orig + visual`（贝叶斯融合 `orig_visual_bayes`）表现出真实互补性：`10m_full` 从 `66/104 (63.5%)` 升至 **`69/104 (66.3%, +2.8 pp)`**、`30m_crop` 从 `64/104 (61.5%)` 升至 **`65/104 (62.5%)`**，四视角硬投票 `hard_all4` 从 `71/104 (68.3%)` 升至 **`73/104 (70.2%)`**；但在四视角 `2A` 连乘中，纯合成探针的 `D1` 概率校准偏移会抵消单图增益（`70/104 = 67.3%`）。
  - 直接套用 `typed` / `soft` 在本基准上回落至 `58/104 (55.8%)` / `57/104 (54.8%)`（主因：中文依据提示词分布偏移、`1920×1080 → 1152×864` 宽高比畸变及边缘虚化削弱全图破损）。
- **结论与归档**：四视角主线维持现行 `orig`（`r=16 + MLP`）+ `2A`（`73/104 = 70.2%`），不盲目合入 `typed`/`soft`；`orig + visual` 留作单图近景增补候选。详报：[2026-12-18-research2-dual-channel-2a.md](experiments/2026-12-18-research2-dual-channel-2a.md) · 汇总 [summary_dual_channel_2a.json](../runs/evaluation/20261218-dual-channel-2a-ue104/summary_dual_channel_2a.json)。

### 2026-12-17 研究二阶段收口：纯外部多样化背景合成集 `vFinal-1050`、`r=16 + MLP` LoRA 与 2A 自适应隐状态滑窗

- **目的与环境**：在严格零 UE 场景图参与训练的边界下，使用本地 `Qwen-Image-2.1` 构建 42 种多样化背景纯外部合成数据集 `vFinal-1050 Diverse-BG`（[generate_qwen_image21_vfinal.py](../src/training/generate_qwen_image21_vfinal.py)、[audit_and_build_vfinal.py](../src/training/audit_and_build_vfinal.py)，经 R1/R2 小批次与 Codex `gpt-6.3-astra (high)` 联合审核并 `27B` 盲审清洗，保留 `886/1,050`、1:1:1 类均衡训练样本 `831` 条），在 `153-ryh`（RTX PRO 6000）上微调 `Qwen3.5-9B` LoRA，并固化 Plan A 隐状态贝叶斯滑窗（中文 BPE 首 token 对齐 + 观测噪声底 $\varepsilon=0.10$ + 2A 盲测 30 m 目标面积占比自适应权重，见 [eval_latent_sliding_window.py](../src/evaluation/eval_latent_sliding_window.py) 与单测 [test_eval_latent_sliding_window.py](../tests/test_eval_latent_sliding_window.py)）。
- **核心结果（双场景 104 冻结 UE 目标整体三级准确率 `D0/D1/D2`）**：
  - **完整提升阶梯**：零微调 `Qwen3.5-9B`（30 m 单图 **`42/104 (40.4%)`** / 10 m 单图 **`50/104 (48.1%)`** / 2A 滑窗 **`50/104 (48.1%)`**）→ 旧版 `12.1 LoRA`（10 m **`62/104 (59.6%)`** / 硬投票 `F1` **`65/104 (62.5%)`** / 2A 滑窗 **`69/104 (66.3%)`**）→ **`vFinal-1050 bal` + `r=16 + MLP` 主模型**（30 m **`63/104 (60.6%)`** / 10 m **`67/104 (64.4%)`** / 硬投票 `F1` **`68/104 (65.4%)`** / 固定 Plan A $\varepsilon=0.10$ **`71/104 (68.3%)`** / **2A 自适应滑窗 `73/104 (70.2%)`**），逼近域内 5 折交叉验证上界（`78/104 = 75.0%`）。
  - **LoRA 容量倒 U 型消融（同数据同种子 `2026121699`）**：`r=8` 仅注意力（`7.47M`, `val_a_loss=0.498`）**`67/104 (64.4%)`** → **`r=16 + MLP`（`40.11M`, `val_a_loss=0.440`）`73/104 (70.2%)`** → `r=32 + MLP`（`80.22M`, `lr=2e-5`, `final_loss=0.280`, `val_a_loss=0.424`）回落至 **`65/104 (62.5%)`**，实证 `r=32` 出现合成域过拟合、`r=16 + MLP` 为当前数据量下的最优容量拐点。
  - **Plan B 与早期分批规模对照**：显式多图上下文 LoRA（Plan B，[build_and_eval_multiview_context.py](../src/training/build_and_eval_multiview_context.py)）最高 `63/104 (60.6%)`，弱于 Plan A 隐状态融合；早期分批混拼（`n250`–`n1238`）2A 滑窗位于 `61.5%–64.4%`。
  - **2A 固定中心框 bug 修复、跨域 2×2 消融与 RescueNet 真实公开集验证（2026-12-17 下午增补）**：修复 26 个非 GDINO 中心裁剪框误判为大目标的问题（单测 `429/429` 通过，同 4 图干净消融中 V1 主模型 2A 保持 **`73/104 (70.2%)`**、零样本升至 `51/104 (49.0%)`）；证实纯外部合成→UE 跨域时冻结视觉投影层与等权依据监督优于放开视觉投影层+等级加权（`70.2% vs 61.5%`）；在 **RescueNet 官方测试集派生 202 个真实无人机建筑裁剪样本**（`train 600 / val 90 / test 202` 经 SHA-256 校验零泄漏）上，零样本 `Qwen3.5-9B` 为 **`135/202 (66.8%)`**，采用完全同一套微调路线在官方 `train (600)` 上微调后，`r=16 + MLP` 标准版升至 **`147/202 (72.8%, +6.0 pp)`**，叠加等级加权（`λ=2.0`）+ 视觉投影层 + 轻平滑（`0.03`）进一步升至 **`150/202 (74.3%, +7.5 pp)`**（[summary_rescuenet.json](../runs/evaluation/20261217-rescuenet-finetune-test202/summary_rescuenet.json)）。
- **边界与数据日志**：104 个 UE 目标经多轮方案/超参对比，论文中需注明其为“零 UE 训练参与的跨域验证集”；2A 自适应滑窗目前完成离线四视角验证与单测精确复现，尚未接入线上实飞闭环。详报：[2026-12-17-research2-vfinal-lora-planA.md](experiments/2026-12-17-research2-vfinal-lora-planA.md) · 主模型评测 [summary_planA_104.json](../runs/evaluation/20261216-vfinal-1050-bal-mlp-r16-104/summary_planA_104.json) · `r=32` 对照 [summary_planA_104.json](../runs/evaluation/20261217-vfinal-1050-bal-mlp-r32-104/summary_planA_104.json)。

### 2026-12-14 研究三控制体系收口：斜视透视修正区域感知 `FOV-CBF` 与基于 $J_{\text{fov}}$ 的视觉延迟补偿

- **目的与方法**：围绕 [RESEARCH_FRAMEWORK.md](RESEARCH_FRAMEWORK.md) 建立“跨尺度有效观测约束”统一控制骨架，在零破坏既有基线（默认开关关闭）前提下完成两项核心控制升级：① **支柱 1**（[cbf_qp_servo.py](../src/control/cbf_qp_servo.py)）：新增 `EffectiveObservationDomain` 与区域感知 `FOV-CBF`（计入斜视俯角近端透视缩短 $\Delta Z_y = \kappa_y\tan(\text{FOV}_y/2)\tan|\theta_{\text{cam}}|$ 及稳态居中容差停距，对控制输入 $\mathbf{u}$ 保持严格线性）；② **支柱 2**（[visual_delay_estimator.py](../src/control/visual_delay_estimator.py)）：新增复用同一相机交互矩阵 $J_{\text{fov}}$ 的 `VisualDelayCompensator`（同时间戳新息检验 + Huber/防死锁野值门控 + RK2 前向延迟补偿 + 短时失锁运动学维持）；并按可开关方式接入 [visual_servo.py](../src/coordination/visual_servo.py)。
- **验证结果（单测 + 3D 针孔离线消融 + UE 5.2 强阵风实飞对照）**：
  - **全套单测**：新增 [test_effective_obs_and_delay_comp.py](../tests/test_effective_obs_and_delay_comp.py) 连同 4 组既有控制/伺服/协调/复核单测共 **113/113** 全部通过（含 Codex `gpt-6.3-astra (high)` 审查反例回归测试，零回归）。
  - **支柱 1 离线消融（4 类目标 3D 四角点精确投影，[ablation_effective_obs_bench.py](../src/control/ablation_effective_obs_bench.py)）**：`A0 点 FOV-CBF` 4 角点完整入画 **1/4**、全程裁边 **188 步**、最差真实角点余量 `-2.7706`；`A1 点 FOV-CBF + 外挂 B3` 完整入画 **1/4**、裁边 **155 步**、最差余量 `-0.6004`；`A2 区域感知 FOV-CBF` 完整入画 **4/4（100%）**、全程裁边 **0 步（-100%）**、最差余量 **`+0.1113`**，紧凑局部破损实停 `4.56 m`（零过度保守退远），QP 中位耗时 **`0.092 ms`**。
  - **支柱 2 离线消融（`0.10 / 0.20 / 0.35 / 0.50 s` 4 档延迟 + 正弦强阵风 + 3 次野值 + 2 次短暂丢帧）**：`B0 纯 EMA` 偏航反转 **16 次**、累计摆动 `18.5°`、野值最大偏航冲击 `0.091 rad/s`；`B1 仅延迟补偿` 将真实 `XY RMS` 误差从 `0.0596` 压至 **`0.0535`（-10.2%；`0.50 s` 高延迟下 `-15.6%`）**；`B2 延迟补偿 + 新息门控` 实现偏航反转 **0 次（-100%）**、累计摆动 **`12.7°`（-31.4%）**、野值冲击 **`0.021 rad/s`（-76.9%）**，注入野值 **12/12** 全部拦截且收敛稳定在 `13.75 s`。
  - **UE 5.2 强阵风实飞对照（机场 3 类典型目标，`5.0 ± 2.5 m/s` 原生正弦阵风 + CUDA DINOv2，`0` 碰撞，收尾 Windows UE 进程 `0`）**：
    - 首轮实飞（`upgraded_pillar12` v1）暴露真实大目标集合相容性冲突：`19-tower-7892` 理论不裁边距 `45.9 m > 13.5 m` 停距上限，导致未截断的区域 `FOV-CBF` 持续 `slack_fov` 暴走（1768 步）并倒推至 `48.46 m` 超时死锁。
    - 合入 **`cbf_consistent_kappa(stop_dist)` 相容性投影**与竖直立面斜视判据后复飞（`upgraded_pillar12_v2` vs `baseline_point_ema` + `baseline_06_retry`），**3/3 全部 `range_confirmed` 零冲突完飞**：
      - `19-tower-7892`（高耸塔台）：`slack_fov` 冲突 **`1768 → 0 步`**，实停 **`13.41 m`（停距误差 `0.76 → 0.09 m`，-88.2%）**，部位阶段 `|cx|` 中位数 **`0.0680 → 0.0325`（-52.2%）**，偏航累计摆动 **`77.9° → 30.0°`（-61.5%）**，偏航反转 **`6 → 1 次`（-83.3%）**，耗时 **`32.0 → 24.8 s`**，QP 中位 **`0.272 ms`**；
      - `06-aircraft-b-folded-wing`（折翼，首轮基线遇第 1 帧深度噪点夭折后独立复测对照）：部位 `|cx|` 中位数 **`0.0220 → 0.0170`（-22.7%）**，偏航摆动 **`50.9° → 36.2°`（-28.9%）**，偏航反转 **`6 → 0 次`（-100%）**，校准拍清 `True`（实停 `5.86 m` 略高于 `≤5 m` 特写口径）；
      - `08-aircraft-b-tail-back`（机身尾部）：v2 因历史 2D 框高宽比 `1.85` 误触发竖直立面因子停在 `12.01 m`（部位距 `16.73 m` 判 `False`）；随后升级为**机载深度上下差 `estimate_vertical_facade_weight` 自动判别竖墙 vs 平躺目标 + 收紧画幅留白（`stop_fill_limit=0.82`）** 复飞（`upgraded_pillar12_v3`），实测准确识别平躺飞机（`w_vert=0.0`），`08-机尾` 停距收紧至 `10.40 m`（部位距 `14.57 m`、`|cx|=0.021`、`slack_fov=0`）**翻盘达成 `clear=True`**，`06-折翼` 实停 `5.27 m`（误差 `0.07 m`、`clear=True`），`19-塔台` 维持 `|cx|=0.0315`（`-53.7%`）、偏航摆动 `27.7°`（`-64.4%`）、`24.3 s` 完飞。
  - **UE 5.2 强阵风实飞对照（海港 3 类跨尺度目标：建筑/船只/车辆，同强阵风 `5.0 ± 2.5 m/s` + CUDA DINOv2，`5m 23s`，`0` 碰撞，收尾 Windows UE 进程 `0`）**：`baseline_point_ema` vs `upgraded_pillar12_v3` 全部 `3/3` `range_confirmed` 完飞，实拍对照验证跨类自适应停距与防裁边效果：
    - `Building_013`（屋顶大面积坍塌建筑）：基线停 `8.20 m`（设定 `9.18 m`，误差 `0.98 m`）致破洞左下与底边裁出画面；v3 精准停在 **`9.85 m`（设定 `9.90 m`，误差 `0.05 m`，-94.9%）**，整片屋顶破洞与外墙完整入画、`|cx|` 中位数 `0.099 → 0.090（-9.1%）`，实测斜屋顶 `w_vert=0.087`；已知边界：因 `16.5 s` 短程快速抵近期间纵向初偏贴近区域边界，v3 出现 `slack_fov=61` 步且偏航摆动偏高（`88.1° → 115.8°`）。
    - `Vessel_027`（船体大破洞船只）：基线停 `4.39 m` 贴脸切掉半个破洞；v3 仅微调至 **`4.96 m`（`w_vert=0.0`、`slack_fov=0`）**即实现整片破洞与破损上层建筑完整入画，飞行耗时 **`55.88 → 47.45 s`（-15.1%）**，偏航摆动 **`83.5° → 67.6°`（-19.0%）**，偏航反转 **`12 → 8 次`（-33.3%）**，QP 中位 `0.314 ms`。
    - `Vehicle_092`（侧翻卡车）：小目标零过度退远（v3 保持 `eff_stop=4.5 m`，实停 **`4.37 m`** vs 基线 `4.02 m`），全车完整居中不裁边，`|cx|` 中位数 **`0.021 → 0.017`（-19.0%）**，偏航摆动 **`25.3° → 19.5°`（-22.9%）**，偏航反转 **`1 → 0 次`（-100%）**，`slack_fov=0`，QP 中位 `0.284 ms`。
  - **轴解耦区域 `FOV-CBF` + 线上跨尺度投票（`--vlm-input-mode multiscale_vote`）+ 双场景 12 目标全在线强阵风 A/B 实飞**（海港 6 + 机场 6，均启用 `--initial-assess-mode midrange --roi-source lora_27b --vlm lora --span-aware-stop` + `5.0 ± 2.5 m/s` 正弦阵风 + CUDA DINOv2；旧版 `both_crop` vs 新版轴解耦区域 `FOV-CBF` + $J_{\text{fov}}$ 延迟补偿 + `multiscale_vote`；全程 **`0` 碰撞**，收尾 Windows UE 与 237 worker 均为 `0`；注：首轮海港新版组因 237 SSH 瞬断中断后独立复飞完成）：
    - **12 目标整体闭环对比**：端到端整体三级定损准确率（`D0/D1/D2`）**`7/12 (58.3%) → 8/12 (66.7%, +8.4 pp)`**（机场 `06-折翼` 由基线 `4.23 m` 贴脸漏拍 `clear=False / D1` 翻盘为 **`6.96 m / clear=True / D2`**）；10 个抵近目标严格 `range_confirmed` 完飞率 **`7/10 → 9/10`**，几何 `clear` 率 **`5/10 → 6/10`**，停距误差中位/均值 **`0.23/0.44 m → 0.12/0.19 m`（-47.8% / -56.8%）**，部位阶段偏航摆动均值 **`48.9° → 42.2°`（-13.7%）**；
    - **`Building_013` 轴解耦专项验证**：移除斜视竖直约束对偏航轴的过零变号耦合 $J_{\text{fov},24}$ 后，停距误差 **`0.87 → 0.12 m`（-86.2%）**，偏航摆动由 v3 的 `115.8°` 骤降至 **`40.2°`**（优于基线 `45.8°`），偏航反转 **`12 → 3 次`（-75.0%）**；
    - **已知边界**：两套方案在 `Aircraft_009`（背面受遮挡）均于 30 m 中距被 12.1 LoRA 判 `D0` 早停；`08-aircraft-b-tail-back` 在本轮全在线 `lora_27b` 选框中偏至机头（`D1`）；`Building_008` 完好建筑仍受 12.1 LoRA 固有误报影响。
  - **论文理论成稿、高清图与 Codex `gpt-6.3-astra (high)` 独立复核**：完成研究三数学证明文档 [RESEARCH3_CONTROL_THEORY.md](RESEARCH3_CONTROL_THEORY.md) 与 4 组 300 DPI PNG/PDF 论文图（[plot_research3_figures.py](../src/evaluation/plot_research3_figures.py)）；随后委托 Codex `gpt-6.3-astra (high)` 只读审查代码与公式，已逐项修复其检出的 5 类高优代码隐患（失锁 `raw_dist=None` 切换防崩溃、失锁/野值不计入停距确认与锚点更新、QP 球形后限速无条件复检 CBF 约束、距离无关归一化立面权重与空域显式上报、延迟补偿乱序拒收/首次深度无重复传播/0.5 m 下界统一）及全部数学推导细节（修正 $J_{\text{fov},24}$ 符号与 $\dot{Z}$ 偏航深度项、$\dot{\tilde{\mathbf{d}}} = \dot{\mathbf{d}} - \beta_c\tilde{\mathbf{d}}$、精确积分比较下界与局部 `ISpS` 边界），并补齐 5 组反例回归单测（`113/113` 全过）。
- **数据与日志**：离线消融 [summary.json](../runs/offline/20261214-effective-obs-delay-ablation/summary.json) · 机场/海港 6 目标实飞 [airport/run_v3.log](../runs/flight/20261214-pillar12-control-ab/run_v3.log) · [harbor/run.log](../runs/flight/20261214-pillar12-harbor-ab/run.log) · 12 目标全在线 A/B [run.log](../runs/flight/20261214-research3-12target-e2e-ab/run.log) · [run_harbor_upgraded_retry.log](../runs/flight/20261214-research3-12target-e2e-ab/run_harbor_upgraded_retry.log) · 论文高清图 [20261214-research3-paper-figs/](../runs/evaluation/20261214-research3-paper-figs/)。

### 2026-12-12 零 UE 微调多尺度单图推理与独立模块串行挂载 104 目标离线对照

- **目的与环境**：在不进行第三层 UE 场景微调的前提下，验证“外部数据一次微调（`GDINO + 12.1 LoRA`）+ 内部 UE 104 目标统一航高集（[20261211-unified-60-75-104](../runs/captures/20261211-unified-60-75-104/)）零样本评估”及“预训练 `qwen3.5:27b` 独立模块串行复核”的最优线上推理方案。环境：237 RTX PRO 6000（纯 GPU），执行脚本 [eval_unified_zero_finetune.py](../src/evaluation/eval_unified_zero_finetune.py)（单测 `3/3` 通过），严格零真值泄露（不向 VLM 输入目标 ID、真值类别、投影框或真值距离；V2 正则隐去 LoRA 等级词防锚定），全量 416 次推理耗时 `1010.6 s`、`0` 失败，收尾 237 worker 进程 `0`。
- **结果（全量 104 目标整体三级准确率 `D0/D1/D2`）**：
  - **单图 LoRA 补齐（H1）**：`midnear_10m` GDINO 裁剪单图（`S1`，中位 `1.19 s`）**62/104（59.6%）**；`close_5m` 完整原图单图（`S2`，中位 `1.23 s`）**53/104（51.0%）**；对照既有基线 `far_direct` 裁剪 **48/104（46.2%）**、`midrange_30m` 裁剪 **60/104（57.7%）**、`midnear_10m` 全图 **62/104（59.6%）**、`10m + 5m` 双图裸喂 **52/104（50.0%）**。
  - **跨尺度单图有序中位数投票（H2，0 次 27B）**：三物理距离投票 `F1 = median(30m_crop, 10m_full, 5m_full)` **65/104（62.5%）**（叠加 `30m D0` 早停 **62/104 = 59.6%**）；裁剪消融 `F2 = median(30m_crop, 10m_crop, 10m_full)` **66/104（63.5%）**（叠加 `30m D0` 早停 **61/104 = 58.7%**）；`F3 = median(30m_crop, 10m_crop, 5m_full)` **62/104（59.6%）**。
  - **预训练 27B 跨尺度复核与门控回放（H3）**：纯 `27B(10m+5m+盲测尺度)`（`V1`，中位 `2.93 s`）**49/104（47.1%）**；串联隐去等级词的 LoRA 视觉线索后（`V2`，中位 `3.20 s`）提升至 **62/104（59.6%，+12.5 pp）**；分歧门控回放 `G1`（42 次 27B）**62/104（59.6%）**，叠加 `30m D0` 早停门控 `G2/G3`（74 / 30 次 27B）**57/104（54.8%）**。
- **结论与边界**：在不做 UE 二次微调条件下，将线上终评从“多图裸喂给单图 LoRA（`50.0%`）”改为“**跨尺度单图独立推理 + 有序中位数投票（`F1: 62.5%` / `F2: 63.5%`）**”是精度最高、延迟最低、架构最干净的零训练方案（较远景 `46.2%` 提升 `+16.3~17.3 pp`）；`27B` 串联 LoRA 视觉线索增益显著（`+12.5 pp`），但终评仍未超过单图投票，故 `27B` 保持专职中距部位定位与遮挡规划即可。当前为离线标准采集视图评估，线上 `part_recheck.py` 改造与 UE 实飞待下一阶段确认执行。数据与日志：[summary_104.json](../runs/evaluation/20261212-unified-zero-finetune-104/summary_104.json) · [stage1_lora_104.jsonl](../runs/evaluation/20261212-unified-zero-finetune-104/stage1_lora_104.jsonl) · [stage2_27b_104.jsonl](../runs/evaluation/20261212-unified-zero-finetune-104/stage2_27b_104.jsonl) · [run.log](../runs/evaluation/20261212-unified-zero-finetune-104/run.log)。

### 2026-12-11 单机 `≤ 5 m` 闭环升级、统一 60 m / 75 m 航高配置与全量 104 目标四档批量采集

- **单机 `≤ 5 m` 闭环代码收口（已提交 `ef4a6e0`）**：[visual_servo.py](../src/coordination/visual_servo.py) 新增途经 `~10 m` 不停车后台异步抓拍 `midnear_overview.jpg/.npz`；[part_recheck.py](../src/harbor/part_recheck.py) 新增 `--stop-dist-m` / `--span-aware-stop` / `--min-alt-m` 覆盖参数（`≤ 5 m` 默认关闭占空比退远）、中近全景自动拼入 LoRA `both`/`both_crop` 终评，并保留旧 `part_clear` 同时新增 `closeup_part_clear`、`approach_completed`、`final_dist_to_part_m`；6 组单测 **146/146** 通过。
- **双场景统一航高任务配置与冒烟实飞验收**：[build_unified_altitude_missions.py](../src/harbor/build_unified_altitude_missions.py) 生成海港统一 `60 m` / 机场统一 `75 m`（`-45°` 俯角、`stop_dist_m=4.5`、`midnear_capture_depth_m=10.0`）任务配置与 104 目标采集清单（[unified_60_75/](../configs/missions/unified_60_75/)，相对最高目标顶面最小净空 `15.32 m`）。UE 5.2 冒烟实飞 3 目标（`runs/smoke/`，验毕按约定整目录清理，总耗时 `5m 35s`，`0` 碰撞，收尾 UE/237 进程均为 `0`）：海港 `Vessel_027` 实停 `4.41 m`（`9.98 m` 中近全景已抓拍、`approach_completed=True`、LoRA `D2` 准确）；机场 `06-aircraft-b-folded-wing` 实停 `4.43 m`（`9.98 m` 中近全景使 `part_clear=True`、`closeup_part_clear=True`、`approach_completed=True`、`final_dist=4.82 m`，`12.1 LoRA` 仍判 `D1` 属模型折翼口径问题）；机场 `05-aircraft-b-intact` 于 `29.94 m` 触发 `midrange_intact_d0` 早停未误触中近全景、`approach_completed=True`、LoRA `D0` 准确。
- **全量 104 目标四档统一航高批量采集（`520` 组 RGB-D，`9m 31s`，收尾 UE 进程 `0`）**：[collect_unified_eval_views.py](../src/capture/collect_unified_eval_views.py) 按海港 `60 m` / 机场 `75 m`（`-45°`）先跑 7 类极端目标冒烟目检并清理 `runs/smoke/`，随后完成全量 104 目标 × 5 视角（`far_direct`、`far_occluded`、`midrange_30m`、`midnear_10m`、`close_5m`）共 **520 组**同步 `1920×1080` RGB + `640×360` float16 Depth 采集及 10 张缩略拼图（[20261211-unified-60-75-104](../runs/captures/20261211-unified-60-75-104/)）。全量审计：`0` 缺文件、`0` 穿模（`mid_p10 < 2.2 m` 为 `0`）、`far_direct` `0` 前景遮挡；已知边界与轻微瑕疵：仅 `harbor/far_occluded/Vehicle_053` 对侧视角受邻楼遮挡（`44.5 m vs 81.7 m`）、`airport/far_occluded/12-hangar-3955` 天空占比使 `valid_depth_ratio=0.882`、`airport/close_5m/04-aircraft-a-horizontal-tail` 锚点偏水平尾翼边缘。
- **新口径 104 目标离线评估对照（237 `12.1 LoRA`，零微调，收尾 worker `0`）**：全量 104 目标整体三级准确率（`D0/D1/D2`）：`far_direct` 裁剪 **46.2%（48/104）**、`midrange_30m` 裁剪 **57.7%（60/104）**、`midrange_30m` 不裁剪 **49.0%（51/104）**、`midnear_10m` 不裁剪 **59.6%（62/104）**、`midnear_10m + close_5m` 不裁剪双图 **50.0%（52/104）**、三尺度投票 **56.7%–57.7%（59–60/104）**。结论：在统一真实距离口径下，未微调的 `12.1 LoRA` 天花板约 **59.6%**（且直接喂入 `≤ 5 m` 超近特写易因贴脸纹理误报拉低精度），稳定突破 `65%–75%+` 需基于本批新口径多尺度样本做目标级防泄露微调。详数见 [20261211-unified-far-vs-midrange-104/summary_104.json](../runs/evaluation/20261211-unified-far-vs-midrange-104/summary_104.json) · [20261211-unified-multiscale-full-104/summary_104.json](../runs/evaluation/20261211-unified-multiscale-full-104/summary_104.json)。

### 2026-12-10 录像时钟卡顿修复、Rerun 多窗口可视化与中距选框门槛重构

- **根因定位与录像修复**：定位昨日第二批视频起飞与中段“卡顿后突然冲刺”根因为 WSL 墙钟 `CLOCK_REALTIME` 受宿主机与 `systemd-timesyncd` 拉锯每 5 s 回跳 ~7–8 s，而 Python `Event.wait()` 走 `FUTEX_CLOCK_REALTIME` 导致录影线程冻结 4.85 s。[recorder.py](../src/harbor/recorder.py) 改为 `time.sleep` 单调时钟节拍并补齐 `live_duration_s` / `max_frame_gap_s` / `has_baked_reticle` 与原生 1 px 淡白十字准星/淡黄误差箭头；[part_recheck.py](../src/harbor/part_recheck.py) 与 [line_inspection.py](../src/harbor/line_inspection.py) 同步开启 `record_frame_times=True`。
- **Rerun 多窗口展示**（[rerun_replay.py](../src/visualization/rerun_replay.py) `mission-showcase`）：统一支持任务 1/2/3 多窗口同步回放（双视角飞行视频、1:1 对称固定画布 `800×460` 选框与模板切换卡、固定 `840×440` 纯素色微软雅黑决策卡、3D 航迹与分阶段有效距离/偏航曲线）。
- **中距选框门槛与定位修复**：针对中距大目标仅偏下数像素（如 `dy=0.2434` vs `0.2407`）触发 `center_fallback` 及左右镜像坐标翻转问题，[groundingdino_crop.py](../src/perception/groundingdino_crop.py) 重构为单次三档尺寸门限 + 目标对角线自适应中心尺度（`max(0.14, 0.55×box_diag)`），5/5 历史退化中距实图与 2/2 远景对照全部单次精准 `gdino_t025` 命中；[damage_template_selector.py](../src/harbor/damage_template_selector.py) 明确按画面坐标核对左右。
- **实飞验证与中断记录**：机场任务 1 `06-aircraft-b-folded-wing` 经 `153-ryh` 完整实飞验收（`81.35 s` 对 `81.31 s` 严格 `1.000×` 原速、9 次系统墙钟跳变下 **0 次卡顿**、中距 `29.86 m` 仅 `8.40 s` 精准锁定黑色折断机翼、终距 **`4.73 m`**、`0` 碰撞、`confirmed`），数据见 [summary.json](../runs/demo/20261210-recorder-fix-verify/airport_task1/summary.json) 与 [04_airport_task1_06_aircraft_folded_wing_fixed_1x.rrd](../runs/demo/20261210-rerun-showcase-samples/04_airport_task1_06_aircraft_folded_wing_fixed_1x.rrd)。中间失败/中断：上午海港 `Building_098` 复测因远端他任务占卡导致冷启动耗时 `50.8 s` 抵近超时（已清理废弃产物）；中午机场首测因 `192.168.31.237` 断连中断于最后一步近景复核，改走 `153-ryh` 后完整闭环。
- **全量 104 目标损伤评估离线 A/B 对比**（基于冻结集 [20261204-frozen104-airsim](../runs/captures/20261204-frozen104-airsim/)，零泄露盲测，仅报三级准确率）：线上 `12.1 LoRA (both_crop)` **58.7%（61/104）**、不裁剪 `12.1 LoRA (r2_full)` **65.4%（68/104）**、纯 `qwen3.5:27b`（双尺度+3D深度）**51.9%（54/104）**、`9B LoRA` 线索 + `27B` 核查 **63.5%（66/104）**、三路中位数融合 **66.3%（69/104）**；对照历史 `5-fold LoRA` 三视角投票最高 **75.0%（78/104）**。结论：免训练融合天花板约 `66%–69%`，突破需针对 UE 场景多尺度样本与 `D1/D2` 标定口径微调。详数见 [summary_104.json](../runs/evaluation/20261210-damage-assess-104targets-ab/summary_104.json) · [results_104.jsonl](../runs/evaluation/20261210-damage-assess-104targets-ab/results_104.jsonl)。

### 2026-12-09 双场景三类任务统一零先验架构与 6 条对外展示视频验收

- **架构收口**：任务 1 移除旧三条件消融分支（`far_only` / `preset_recheck`），统一为单一 `inspect` 主流程（`--planner {vlm,template,none}`）；任务 2 移除全部绝对高度配置，由机载深度动态推算屋顶高度、交接悬停、室内对地停车与退出高度；任务 3 在线飞行与逐帧检测彻底脱离 `line_spec` 坐标（屋檐左右深度扫端、跑道垂直校高与姿态补偿局部 `hybrid`），录像期间挂接实时深度流 `_LiveLineCutoutTracker` 按时间戳精确同步渲染 3D 深度受损抠图红膜（屋檐上壳封孔抠破口、跑道相机系抗倾斜 3D RANSAC 抠弹坑，零漂移），`line_spec` 仅作飞后离线投影评分；录像器统一为 `1280×400` 精简对外 HUD（任务类型 + 当前阶段 + 实时高度 + `外部跟随`/`机载视角`，零目标编号与内部代号）。7 组核心单测 **135/135** 通过。
- **双场景 6 任务实飞（全程 `0` 碰撞，收尾 Windows/237 进程均为 `0`）**：任务 1 海港 `Building_112` 与机场 `Aircraft_017` 均由 VLM 规划直进、拍清并实现 **2/2 三级定级准确（`D2`, MAE=0）**；任务 2 零高度先验分别自动测得海港 `Building_098`（`13.89 m` 屋顶 → `35.89 m` 交接 → `5.94 m` 入室 → `29.89 m` 退出）与机场 `14-hangar-7894`（`23.33 m` 屋顶 → `45.33 m` 交接 → `5.63 m` 入室 → `39.33 m` 退出）；任务 3 零坐标自主扫线（配时间戳同步实时 3D 抠图红膜）在海港 `Building_100`（`100%` 覆盖、`0` 漏拍、自动扫端停机 **`IoU = 0.7941`**）与机场 `RUNWAY-14L-32R`（`300 m`、`100%` 覆盖、`0` 漏拍、**`IoU = 0.5778`**）全部跑通并产出 6 条 H.264 视频。
- **新目标 + 更近终点追加批次（保留原 6 视频，独立产出 6 条新视频，全程 `0` 碰撞）**：海港任务 1 `Vessel_027`（终距 **`4.43 m`**、`D2` 准确）、机场任务 1 `06-aircraft-b-folded-wing`（终距 **`4.68 m`**，`D2` 准确且纠正了 `7.9 m` 远距轻损偏差）、海港任务 2 `Building_098` 深潜版（入室 **`3.76 m`**、退室 `23.75 m`）、机场任务 2 新机库 `09-hangar-910`（入室 **`3.43 m`**、退室 `33.25 m`）、海港任务 3 `Building_101`（25 帧 `100%` 覆盖、`IoU = 0.4706`）、机场任务 3 副跑道 `RUNWAY-06-24`（**`12.8–13.4 m`** 低空扫 `190.7 m`、双弹坑精准命中 `IoU = 0.4793`）。详报：[2026-12-09 统一零先验 6 任务验收](experiments/2026-12-09-unified-zero-prior-6tasks.md)。

### 2026-12-08 双模式开关（`--initial-assess-mode midrange`）高空 `-45°` 15 目标扩大验证

- **架构与兼容**：保留原有默认 `far` 流程与全部单测不变，新增 `--initial-assess-mode midrange`（起点仅纯 GDINO `detect_only` ~73 ms 框整目标并延迟加载 9B LoRA，飞近至 `30 m` 首次评估与分流，正面完好目标 `midrange_intact_d0` 悬停提前结案）；全套单测 **352/352** 通过。
- **双场景 15 目标 UE 5.2 实飞（`21m 55s`，总碰撞 `0`，收尾 Windows/237 进程均为 `0`）**：**Task 1（12 目标，海港 6 + 机场 6，航高 `62–99 m`）三级定级（`D0/D1/D2`）`8/12 (66.7%, MAE=0.333)`**（海港 `5/6`、机场 `3/6`，4 处误差均为 `D1↔D2` 相邻档偏差）、**二分类有损/无损检测 `12/12 (100%)`**，完好对照 `Building_008`（`29.92 m`, `28.3 s`）与 `05-aircraft-b-intact`（`29.82 m`, `29.0 s`）均在中距判 `D0` 提前结案并消除近景误报，`06-aircraft-b-folded-wing` 与 `Aircraft_009` 达成严格几何 `clear=True`；**Task 2（3 目标）`3/3 (100%)` 精准分流**：海港可通 `Building_098`（`3.759 m`）成功进出、海港受阻对照 `Building_095`（`1.625 m < 1.85 m`）安全拒飞 `blocked_abort`、机场高机库 `14-hangar-7894` 首次跑通 **`89.5 m / -45°`** 远端斜向入室（净空 `2.915 m`、入室 `5.57 m`、退出 `42.04 m` 横偏 `3 mm`）。详报：[2026-12-08 15 目标验证](experiments/2026-12-08-midrange-first-assess.md)。

### 2026-12-08 阶段 B 实飞验证（B1a/B1b 防偏心防护 + B3 高跨度停距，UE 5.2 12 目标对照）

- **12 目标闭环实飞（`15m 08s`，`0` 碰撞、`0` 中断、收尾 Windows/237 进程均为 `0`）**：与 `12/08 Block 1` 完全同起点、同 CLI 参数（CUDA 15 Hz + `lora_27b` + `--vlm lora both_crop`）实飞对照，原过检 `7/7` 目标 **`0` 回退**，部位切入率 **`9/10 → 10/10 (100%)`**，校准拍清 **`7/10 → 8/10`**（海港 **`5/5`**），Legacy 拍清 **`4/10 → 5/10`**，均值总偏心误差 $|\vec{OG}|$ 从 **`306.2 → 211.2 px`（`-31.0%`）**（中位 `214.6 → 176.2 px`）、均值入画率由 **`0.891 → 0.991`**。
- **专项机制与诚实边界**：**B3** 仅对 `19-tower-7892` 触发（`1/12`、`0` 误触发），将停距放宽至 `13.5 m`（实停 `13.37 m`，误差 `0.13 m`），样点入画率 **`0.636 → 0.939`**（跨过 `0.90` 线）、支持像素 **`898 → 1714`**，但因高塔三维中心距 `dist_to_part_m = 29.67 m > 15.0 m` 与 `supported_fraction = 0.229 < 0.32` 仍记 `part_clear=False`；`Vessel_037` 本轮首帧直接命中驾驶室顶（`OG 1020.4 → 148.9 px`、`in_frame 0.34 → 1.00`、`clear N → Y`），`Aircraft_009` 中距切换将 `OG` 压低 **`-75.8%`（`564.4 → 136.8 px`）**（受 `direct 138.1°` 背面法向限制仍记 `False`）。**B1a/B1b** 实飞证实正常选框 **`0` 误触发**，其极端误框救回路径当前仍以 `344/344` 单测与 `12/08` 离线重放为证；机场 `ruled_out` 提示词仅用于 `--vlm ollama`（本轮 `--vlm lora` 下 `05-aircraft-b-intact` 误报 `D1`，VLM `10/12`）。详报：[阶段 B 实飞详报](experiments/2026-12-08-stageB-alignment-e2e.md) · [统一汇总 JSON](../runs/flight/20261208-stageB-alignment-e2e/summary.json)。

### 2026-12-08 阶段 A 对齐误差拆解与阶段 B 离线验证（B1/B2/B3）

- **阶段 A 向量拆解**：在 `12/08` CUDA 15 Hz（`10` 受损）上，`|\vec{OM}|`（控制中心到匹配点的残差）中位数仅 **`55.1 px`**，而总偏差 `214.6 px` 中 **`83.1%`（`241.6 px`，切部位 `9` 目标 `200.9 px / 85.5%`）来自 `|\vec{MG}|`**；即便是 3D 真值模板 `12/05 3d_geom`，`|\vec{MG}|` 也占 `77.3%`（`227.5 px`）。7/7 正常选框目标已全部拍清（`in_frame >= 0.97`），唯三失败源自 `Vessel_037` 极小偏心框（`0.45%, ecc=0.638`）、`19-tower-7892` 竖向溢出（`2.48×` 帧高）和 `Aircraft_009` D0 漏切。
- **阶段 B 离线消融裁决**：**B2** 解耦消融证实原版 `uniform + temp=0.005` 仍最优（`161.4 / 222.2 px`，`15.7 ms`），维持不改；**B1**（极小偏心框触发 30 m 中距重选 + 极端微框 `<1.5%` 向整框中心内扩锚定）精准单独命中 `Vessel_037`；**B3**（预估占空比 `pmax > 1.15` 放宽停距至上限 `13.5 m`）精准单独命中 `19-tower-7892`。详报与代码改动待确认方案见：[阶段 A/B 详报](experiments/2026-12-08-stageA-alignment-audit.md) · [离线脚本与数据](../runs/offline/20261208-stageA-alignment-audit/)。

### 2026-12-08 `Qwen4-35B-A3B-FP8` 纯 GPU 零泄露离线横评（不替换线上 `27B`）

- **结论与速度**：在 237 RTX PRO 6000 上完成零 CPU 卸载纯 GPU 推理（加载 `52.01 s`，占显存 `55.18–56.62 GiB`，`115/115` 全通过、`1` 次 JSON 重试），热态 `~20.1–22.1 tok/s`。单图选框中位 `6.28–8.47 s` 快于 `27B`，但 1080p 多图定损 `9.07–9.46 s` 慢于 `27B`（未装 `causal_conv1d`）。
- **40 目标选型对比 `qwen3.5:27b`**：`M1` 召回/F1 打平（`24/30 = 80.0%`、`85.7%`）、平均 IoU 微升（`0.3513 → 0.3600`），但**中心命中率下降**（`M1` `70.0% → 63.3%`、`M1+M3` 任一命中 `80.0% → 70.0%`、`tower` `100% → 50%`）；在 `Vessel_037` Block 1A 原图上，Qwen4 仍受 LoRA“后部”词条牵引框在船尾马达（`[825, 545, 875, 635]`），未解决偏心选框问题。
- **Attempt 4 12 目标定损**：`qwen4_r1_r2` 三档精确度由 `7/12 → 9/12`、Macro-F1 由 `0.556 → 0.625`、MAE 由 `0.500 → 0.333`，但出现侧翻卡车 `Vehicle_092` 机械按局部完好降回 `D0`（二分类召回 `9/10`）；同时发现冻结代码 [part_recheck.py](../src/harbor/part_recheck.py#L180-L185) 机场提示词遗漏 `ruled_out` 规则，导致 Qwen4 实际判对 `05-aircraft-b-intact` 完好却被兜底规则转成 `D1`（并顺带使漏检的 `Aircraft_009` 记为 `D1`）。
- **决策与数据**：保持线上 `qwen3.5:27b` + `12.1 LoRA` 不变，转入阶段 B 集中攻关防偏心与近距对齐。详报：[2026-12-08 Qwen4 离线评测](experiments/2026-12-08-qwen4-offline-eval.md) · [40 目标汇总](../runs/offline/20261208-qwen4-template-40targets/results.json) · [Attempt 4 汇总](../runs/evaluation/20261208-qwen4-attempt4-vlm/results.json)

### 2026-12-08 任务 1 全在线端到端闭环（CUDA 15 Hz + `lora_27b` + 在线 VLM + 阵风与纯在线遮挡绕飞）

- **全在线 26 趟实飞（总碰撞 `0`，Windows UE / 237 进程收尾均为 `0`）**：在冻结代码 `13fd44d` 下首次打通“在线选框 → CUDA 15 Hz 两阶段伺服 → 在线 `--vlm lora` 复评”全链，并补齐强阵风与无预设模板背面绕飞验证；`airport_gust_e2e` 第 3 目标遇一次 UE 退出（`pynng.Timeout`）保留 `trials_partial.json` 后经冷重启独立补飞完结。
- **匹配对齐与低误差抵近提升（Block 1 12 目标静风 vs Attempt 4 CPU 5 Hz）**：伺服频率 `2.11 → 12.06 Hz`、中位帧龄 `0.685 → 0.109 s（-84.1%）`，直接驱动部位阶段横向匹配误差 `|cx|` 中位数降 **`-64.0%`（`0.0965 → 0.0348`）**、偏航摆动降 **`-74.1%`（`189.8° → 49.2°`）**、偏航反转降 **`-90.9%`（`11.0 → 1.0` 次）**、停距误差中位/均值降 **`-76.4% / -83.3%`（`0.615/1.336 m → 0.145/0.223 m`）**（机场 6 目标全在 `0.03–0.20 m`），部位中心像素偏移降 `-23.2%`（`279.6 → 214.6 px`）；在线 `--vlm lora (both_crop)` 二分类 **`11/12 (91.7%, F1=0.952)`**、三档 **`9/12 (75.0%, MAE=0.333)`**（`05-aircraft-b-intact` 纠回 `D0`），中位延迟 `1.42 s`。
- **强阵风与纯在线遮挡绕飞**：Block 2（6 目标 `5.0+2.5 m/s` 正弦阵风）`6/6` 零碰撞、停距误差中位数 `0.410 m`、校准拍清 `5/6`、`06-folded-wing` 稳定复现 `29.88 m` M3 切换、在线 VLM 二分类 `6/6`；Block 3（4 遮挡目标无预设参考）纯在线 `qwen3.5:27b` `4/4` 识别背面并触发 `reposition_opposite`，绕飞后中继 `lora_27b` 选框将 Legacy 拍清率从 **`0/4 (0%)` 提至 `4/4 (100%)`**、`Vessel_040` 从 `D1` 纠回 `D0`。
- **根因与边界**：Block 1A `Vessel_037`（`clear=False`）实图与轨迹交叉核验确认系 `27B` 将部位框选到船尾蓝马达边缘（占宽 `0.56%`），伺服精准居中马达（`last_cx=-0.002`）致驾驶室破口出左画幅；`Building_008`、`Building_078` 完好建筑仍在在线 LoRA 下误报。详报：[2026-12-08 详报](experiments/2026-12-08-task1-e2e-cuda-wind-occluded.md) · [统一汇总 JSON](../runs/flight/20261208-task1-e2e-cuda-wind-occluded/summary.json)

### 2026-12-07 Rerun 双视角 720p 回放与 WSL 网关 + CUDA 联调

- **联调配置**：Windows UE 5.2（CoastalHarbor，`Building_112` `direct`，`cbf_qp`）改回 WSL 宿主机网关 `172.21.192.1`；[rerun_servo_demo.py](../src/visualization/rerun_servo_demo.py) 启用双视角 `1280×720 @ 15 Hz` + 异步写流（`60 Hz` 轮询）+ 本机 RTX 4060 Ti `cuda` 跑 DINOv2（`329`→`339/339` 单测通过、`git diff --check` 零报错）。
- **实飞与回放结果**：`46.8 s` 全程 **0 碰撞**、无队列积压，前视与第三视角均实写 **`13.73 FPS`**（各 `642` 帧，`.rrd` **`129 MB`**）；CUDA 伺服 **`13.05 Hz`**（`605` 步），`frame_age_s` 中位数 **`0.109 s`**（P95 `0.131 s`、结尾 `0.110–0.118 s`、`frame_skew_s = 0.000 s`）；第 `280` 步（`depth = 29.67 m`）切 Stage 2，以 `standoff_settled` 稳停在 `dist_to_part_m = 10.84 m`，校准与 Legacy 拍清双通过，收尾 UE 进程 `0`。
- **边界与数据**：仅验证单目标静风 `Building_112`，`15 Hz + CUDA` 全目标/阵风复测待后续按需开展。[汇总 JSON](../runs/demo/20261207-rerun-servo-replay/demo_summary.json) · [轨迹 JSON](../runs/demo/20261207-rerun-servo-replay/servo_trace.json)

### 2026-12-07 端到端两阶段闭环（Attempt 2 → 4）与近景 VLM 复评（Option 1）

- **闭环实飞演进（Harbor + Airport 12 目标 · `cbf_qp` · `--vlm none`）**：Attempt 3 修复 GDINO 偏心邻屋截胡与小目标滤除；Attempt 4 限流前视至 `5 Hz` 并加全量程深度/位置门控与失锁重搜，全部 `0` 碰撞收官。

| 指标 | Attempt 2 | Attempt 3 | Attempt 4 |
|---|---:|---:|---:|
| GDINO 居中真目标命中 / 邻屋截胡 | 5/12 · 2 | 12/12 · 0 | **12/12 · 0** |
| 受损终帧校准可见 / 拍清（/10） | 6 / 5 | 7 / 7 | **8 / 8** |
| 受损终帧 Legacy 拍清 / 目检 clear（/10） | 3 · 6 | 4 · 7 | **5 · 8** |
| 实飞抵近真目标（/12） | 9 | 11（`Aircraft_009` 飘向 F-15） | **12/12（0 截胡、0 转圈）** |
| 典型瓶颈目标 / 中位 `frame_age_s` | `Vessel_027` 252° | `Vessel_027` 1771.5° / 17.2 m | **`Vessel_027` 155.8° / 5.0 m · `0.66–0.71 s`** |

- **近景 VLM 复评对照（Option 1 · 237 GPU 基于 Attempt 4 实拍 12 目标 6 组/72 次推理）**：

| 模型与输入模式 | 二分类准确率 | 受损召回 / 完好特异 | 二分类 F1 / 存疑 | 三档 Acc / Macro-F1 / MAE | 中位延迟 |
|---|---:|---|---:|---|---:|
| `qwen3.5:27b` 仅远景（`far_only`） | 4/12 | 4/10 · 0/2 | 0.571 / 8 | 2/12 · 0.207 · 0.500 (4) | 5.48 s |
| `qwen3.5:27b` 远景+近景（`r1_r2`） | **11/12 (91.7%)** | **10/10** · 1/2 | **0.952 / 0** | 7/12 · **0.556** · 0.500 | 5.79 s |
| `12.1 LoRA` 单远裁剪 / 单近全图（`r1_crop` / `r2_full`） | 9/12 → 10/12 | 8/10→9/10 · 1/2 | 0.842 → 0.900 / 0 | **8/12**→7/12 · 0.408→0.433 · 0.500→0.417 | 1.15–1.24 s |
| `12.1 LoRA` 双图带裁剪（`both_crop_r2`） | 10/12 | **10/10** · 0/2 | 0.909 / 0 | **8/12** · 0.403 · **0.333** | **1.26 s** |

- **失败与未验证边界**：`05-aircraft-b-intact` 7.6 m 近景暴露尾部 UE 做旧熏黑致 4 组近景全员误报；`Building_071` 近景易高估 D2；`19-tower-7892` 悬挑顶面仅入画 `57.7%`；Attempt 4 尚未在原生阵风与遮挡换位下实飞，[part_recheck.py](../src/harbor/part_recheck.py) 的 `--vlm lora` 流程已过单测（`329/329`，Attempt 4 为 `323/323`）尚未伴随新 UE 会话触发。
- **数据与详报**：[Attempt 1–4 + Option 1 整合详报](experiments/2026-12-07-lora27b-template-closed-loop.md) · [抗漂移离线详报](experiments/2026-12-07-servo-anti-drift-offline.md) · [Attempt 4 汇总](../runs/flight/20261207-servo-antidrift-closed-loop/summary.json) · [Option 1 汇总](../runs/evaluation/20261207-attempt4-closed-loop-vlm/results.json)

### 2026-12-06 无重训 40 目标三方案离线模板定位（M0 / M1 / M2 / M3）

- **结论**：在不重训且保持 80/104 UE 目标零泄露前提下，对比 27B 盲测（`M0`：Recall `14/30=46.7%`, Mean IoU `0.1758`）、`12.1 LoRA` 引导 + 27B 紧框（**`M1`**：Recall **`24/30=80.0%`**, F1 **`85.7%`**, Mean IoU **`0.3513`**）与加入外部 DINOv2 提示的 `M2`（IoU 反降 `-0.0321` 放弃）。
- **选型**：远距 `M1` + 中距 `M3` 联合召回 **`26/30 (86.7%)`**、中心命中 **`24/30 (80.0%)`**，确立在线 `M1+M3` 选模板架构。
- **数据与详报**：[离线报告](../runs/offline/20261206-template-3methods-40targets/experiment_20261206.md) · [汇总 JSON](../runs/offline/20261206-template-3methods-40targets/results.json) · [归档节](experiments/2026-12-04-06-control-vlm.md#2026-12-06-无新增-vlm-训练的-40-目标三方案离线模板定位评测)

### 2026-12-05 高远斜俯视 8 目标双臂试飞与 3D 可见性校准

- **实飞对比（16 趟全切部位、`0` 碰撞）**：同一锁定起点与整目标框下对比 FBX 3D 模板与 GPT 盲框，校准可见/目检拍清均达 **3D `7/8`、GPT `6/8`**（旧 75° 规则各 `4/8`），首帧中位 IoU `0.413`。
- **塔台与模板覆盖**：`19-tower-7892` 启用 5.0 m 道面净空沿柱侧重飞后以 `standoff_settled` 停在 `7.88 / 7.58 m`；80 目标 FBX 双向网格差核验通过 `60/65` 受损目标（产出 `58` 部位裁图 + `15` 完好复核图）。
- **边界与详报**：高远起点、爬升与停车调整尚未做单因素消融。见 [12/04–06 详报](experiments/2026-12-04-06-control-vlm.md#2026-12-05-高远斜俯视八目标双臂试飞与-3d-可见性校准) · [80 目标离线模板记录](experiments/2026-12-route1-damage-templates.md)。

### 2026-12-04 双场景全量 104 目标控制闭环、多工况消融与 3 模型×4 输入 VLM 评测

- **全量 104 控制闭环（`270/270` 单测，总碰撞 `0`）**：任务 1 全量 `80` 目标 **`78/80 (97.5%)`** `range_confirmed`（收敛停距均值/中位误差 **`0.387 / 0.370 m`**，可见率 `100%`）；任务 2 机场 `6/7` 可通入室并安全退出、`3` 受阻拒飞、`5/5` D0 零误报；任务 3 道路重建为 `260–300 m` 巡检段后，完好道路 `IoU = 1.0000`，6 条道路 `hybrid` 均值 IoU **`0.7891`**。
- **多工况消融（全 `0` 碰撞）**：`5 m/s + 2.5 m/s` 阵风下 `cbf_qp` 较 `baseline_p` 降停距误差 **`-20.8%`（海港）/ `-16.0%`（机场）**；海港背面遮挡主动绕飞将清拍率从 **`0/6 (0%)` 提至 `5/6 (83.3%)`**；T2 阵风入室 `DOB+CBF` 降横偏 **`-32.7%`**（退出水平偏差 `0.048 / 0.054 m`）。
- **3 模型 × 4 输入纯 RGB 评测（104 目标 208 组实采）**：单图 SFT 的 `LoRA 1201`（external）峰值 `r2_full` **`65.38%`**（Macro-F1 `61.53%`，道路 `6/6`）、`LoRA 5-fold`（internal OOF）峰值 `r2_full` **`69.23%`**（Macro-F1 `67.04%`）；Base 从 `r2_full 43.27%` 经 `both_crop` 升至 **`54.81% (+11.54 pp)`**，而未训双图负样本的 LoRA 一看双图即致 D0 误报上升（`FP 4/5 → 14–16`）。
- **失败与未验证边界**：重飞后 `Vehicle_075`、`Aircraft_028`、`10-hangar-209` 出现 3 例无碰撞超时；4 条受损道路 `hybrid` 为同日实飞帧离线重放，`AIRPORT-EAVE-GAP` 漏检两条 `< 0.5 m` 窄缝；全量控制使用 `--vlm none`。详报：[12/04–06 详报](experiments/2026-12-04-06-control-vlm.md#2026-12-04-双场景全量-104-目标三类控制闭环实飞与多工况消融)，数据：[全量 104 汇总](../runs/flight/20261204-full104-control/full104_summary.json) · [VLM 汇总](../runs/evaluation/20261204-vlm-3models-4inputs/summary.json) · [实采清单](../runs/captures/20261204-frozen104-airsim/manifest.json)。

### 2026-12-01 至 12-03 双场景 104 目标冻结、数据集与基线微调

- **场景冻结**：海港 `45`（`8 D0 / 16 D1 / 21 D2`）+ 机场主体 `53`（`12 / 18 / 23`）+ 机场道路 `6`（`2 / 2 / 2`）合计 **104 目标**（`22 D0 / 36 D1 / 46 D2`），冷重开核验、`263/263` 单测通过并归档至 `D:\模型文件\`。
- **数据集与检测/VLM 基线**：237 构建零泄露 `08+14` 六类子集 `1,439` 张（`1,259 / 90 / 90`），324 盲审一致率 `94.8%`；`Qwen3.5-9B LoRA` 90 张合成验证集 **`86/90 (95.6%)`**（基座 `71/90`），六类 `grounding-dino-tiny` 90 张测试集 **`90/90 (mIoU 0.9834)`**，SAM3 `6/6` 通过。
- **离线控制与边界**：18 m/s 横风漂移 `25.038 → 1.348 m`、窄通道 154 步 0 碰撞、2/4/6 机避碰全通过，生成 `61` 组候选起点；此阶段均为合成/离线或静态外观验证，真实表现由 12/04–07 实飞与评测承接。详报：[12/01–03 详报](experiments/2026-12-scene-build.md)。
