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
| [2026-12-07-lora27b-template-closed-loop.md](experiments/2026-12-07-lora27b-template-closed-loop.md) | 2026-12-07 | 选模板闭环 Attempt 1–4 实飞逐目标明细，以及 Option 1 近景 VLM 6 组复评对比 |
| [2026-12-07-servo-anti-drift-offline.md](experiments/2026-12-07-servo-anti-drift-offline.md) | 2026-12-07 | Option 2 视觉伺服降频配对、全量程门控与部位失锁重捕获离线回放 |
| [2026-12-04-06-control-vlm.md](experiments/2026-12-04-06-control-vlm.md) | 2026-12-04 至 12-06 | 104 目标实采、3×4 VLM 评测、全量控制与阵风/换位消融、双臂试飞、40 目标模板选型 |
| [2026-12-route1-damage-templates.md](experiments/2026-12-route1-damage-templates.md) | 2026-12-05 | 80 个任务 1 目标 FBX 双向网格差部位模板离线核验与拼图复核 |
| [2026-12-scene-build.md](experiments/2026-12-scene-build.md) | 2026-12-01 至 12-03 | 双场景 104 目标建模与冻结、08+14 合成数据集、盲审及 LoRA/GDINO/离线压测 |
| [2026-11-harbor-vlm.md](experiments/2026-11-harbor-vlm.md) | 2026-11-23 至 11-30 | 海港关卡构建、三类任务首轮闭环、原生气动风场实飞对照、留出集与 VLM 横评 |
| [2026-11-airport.md](experiments/2026-11-airport.md) | 2026-11-10 至 11-21 | 跨机相机链路、机库对准与入室、飞机 19 目标验收、多目标匹配与 6 机协同实飞 |

---

## 当前有效里程碑摘要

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
