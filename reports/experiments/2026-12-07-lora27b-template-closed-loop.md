# 2026-12-07 无新增训练选模板算法（M1+M3）接入与双场景 12 目标闭环实飞

## 1. 实验目的与零泄露口径

- **实验目的**：在不重新训练任何 VLM / 检测模型、不更换骨干模型的前提下，将 40 目标离线评测胜出的纯图像选模板方案 **M1 + M3**（六类单短语 GroundingDINO 整目标裁图 → 外部 `12.1 LoRA (Qwen3.5-9B)` 同视角定级与中文描述 → 本地 `qwen3.5:27b` 像素核对与毁伤核心紧框，叠加 30 m 内 `M3` 中距补救重选）正式接入主分支 `part_recheck.py` 与 `visual_servo.py` 闭环管线，并在 Windows UE 5.2 `CoastalHarbor` + `Airport` 冻结双场景 12 目标上完成端到端实飞验证。
- **零泄露口径**：`evaluation_gt`、FBX 网格样点、目标名称与类别标签仅用于起点布置与事后评估，不进入在线 GDINO 选框、`12.1 LoRA` 定级、`27B` 定位或 `DOB-CBF-QP` 视觉伺服控制。

## 2. 前导 40 目标离线选型结论摘要（2026-12-06）

在 40 个分层任务 1 目标（30 个受损目标覆盖建筑/船舶/车辆/飞机/塔台 + 10 个 D0 完好对照）上使用无真值 GDINO 裁图完成 7 组对比，142 次 `qwen3.5:27b` 调用全部成功（[完整报告](../../runs/offline/20261206-template-3methods-40targets/experiment_20261206.md) · [汇总 JSON](../../runs/offline/20261206-template-3methods-40targets/results.json)）：

| 方案组别 | TP/FN/TN/FP | Recall / F1 | 有损平均 IoU | 已检出平均 IoU | 中心命中 | IoU ≥ 0.50 |
|---|---|---:|---:|---:|---:|---:|
| `M0_r1_blind`（纯 27B 盲框） | 14/16/10/0 | 46.7% / 63.6% | 0.1758 | 0.3767 | 12/30 (40.0%) | 2/30 |
| **`M1_r1_lora_27b`（主用）** | **24/6/8/2** | **80.0% / 85.7%** | **0.3513** | **0.4392** | **21/30 (70.0%)** | **12/30** |
| `M2_r1_lora_dino_27b`（外部 DINO 融合） | 24/6/8/2 | 80.0% / 85.7% | 0.3193 | 0.3991 | 19/30 (63.3%) | 8/30 |
| `M2_r1_lora_dino_only`（纯 DINO 候选框） | 24/6/8/2 | 80.0% / 85.7% | 0.2871 | 0.3589 | 18/30 (60.0%) | 9/30 |
| **`M3_r2_lora_27b`（中距补救）** | 23/7/8/2 | 76.7% / 83.6% | 0.3328 | 0.4341 | 20/30 (66.7%) | 9/30 |
| `M3b_r2_lora_dino_27b` | 23/7/8/2 | 76.7% / 83.6% | 0.3330 | 0.4343 | 19/30 (63.3%) | 10/30 |
| `M3_r2_lora_dino_only` | 23/7/8/2 | 76.7% / 83.6% | 0.2135 | 0.2784 | 12/30 (40.0%) | 5/30 |

- **`M1` 选型依据**：相对直接盲测 `M0`，`M1` 将有损平均 IoU 翻倍（`0.1758 → 0.3513`），高精度框（`IoU ≥ 0.50`）提升 6 倍（`2/30 → 12/30`），类别均值为建筑 `0.5161 (8/8)`、塔台 `0.5613 (2/2)`、车辆 `0.3648 (5/6)`、船舶 `0.2542 (3/6)`、飞机 `0.1968 (3/8)`。
- **放弃 `M2` 外部 DINOv2 融合**：跨实例参考块匹配噪声将 `r1` 平均 IoU 拉低 `-0.0321`、中心命中少 2 例，因此实飞主链不引入外部 DINOv2 提示框。
- **`M1 + M3` 互补机制**：当首帧因远距失检判 `D0` 时，联合 `M3` 中距重选可把受损目标离线检出率与中心命中率分别提升至 `26/30 (86.7%)` 与 `24/30 (80.0%)`（车辆中距可达 `0.4863, 6/6`）。

## 3. 代码接入与实飞环境参数

### 3.1 模块接入架构
- [groundingdino_crop.py](../../src/perception/groundingdino_crop.py)：六类单短语 GroundingDINO 解码（`t=0.25` 优先、`0.10` 降阈，区域筛选后生成整目标裁图，无命中回退 `center_fallback`）。
- [damage_template_worker.py](../../src/harbor/damage_template_worker.py)：237 服务器持久 SSH JSONL worker，进程内常驻加载 GroundingDINO 与 `Qwen3.5-9B-hf + 12.1 LoRA`。
- [damage_template_selector.py](../../src/harbor/damage_template_selector.py)：`DamageTemplateSelector`、`RemoteGDINOLoraWorker` 与 `OllamaReferringGrounder`，完成首帧整目标裁剪、LoRA 语义推理、D1/D2 的 `qwen3.5:27b` 视觉核对紧框与 `--template-overrides` 本地覆盖。
- [part_recheck.py](../../src/harbor/part_recheck.py) 与 [visual_servo.py](../../src/coordination/visual_servo.py)：增加 `--roi-source {preset,lora_27b}`、`prepare_selected_template`、`_fallback_whole_roi_around_part` 整目标回退框收紧、`precise=True` 稳态起飞等待以及 `run_dino_visual_servo` 可选 `midrange_reselect_cb`（默认 `30 m` 触发一次悬停同步 RGB-D 重选）。

### 3.2 实飞环境与参数
- **仿真与计算端**：Windows UE 5.2（`192.168.31.178:8989/8990`，按 `CoastalHarbor` → 关闭 → `Airport` → 关闭串行运行）+ WSL `airsim` CPU DINOv2 ViT-S/14 + `cbf_qp`；远程 `192.168.31.237` 提供 GDINO、`12.1 LoRA` 与 `qwen3.5:27b`。
- **飞行参数**：`direct` 直视视角、平静风、`--vlm none`（独立终帧 VLM 关闭）、相机俯角 `-35°`、阶段切换/M3 重选深度 `30 m`；建筑/飞机/塔台起飞斜距 `78 m`、停距 `8 m`，船/车起飞斜距 `50 m`、停距 `6 m`；伺服时限 `150 s`、任务总预算 `200 s`。
- **选框延迟（237 在线实测）**：单次选框端到端耗时 `2.50–3.72 s`（D0 快速路径）至 `10.32–27.35 s`（含 GDINO + LoRA + 27B 定位）。

## 4. Attempt 1 缺陷定位与 Attempt 2 修复对照

首轮实飞（Attempt 1，已完整归档至 [attempt1_pre_settle_fix](../../runs/flight/20261207-lora27b-closed-loop-validation/attempt1_pre_settle_fix/report.md)）虽完成 12/12 目标且 0 碰撞，但暴露了离线测试中不可见的两类在线闭环缺陷：
1. **首帧未等稳态（`precise=False`）**：瞬时位姿切换后立即抓拍 R1，导致机体系存在最高 `16.88°` 滚转与 `4.01 m` 位置偏移，相机实际俯仰在 `-50.82°` 至 `-17.71°` 之间剧烈波动（最大误差 `17.29°`），例如 `Building_112` 在 `-17.71°` 下飞入 `altitude_guard`（停距误差 `18.11 m`）。修复为在 `lora_27b` 模式下启用 `precise=True` 稳态等待与一次复位重试。
2. **`center_fallback` 大回退框拉偏远段伺服**：当 GDINO 未检出任何候选框而退回占画面 `55% × 73%` 的居中大框时，即使 LoRA + 27B 已在框内准确定位损伤部位（如 `Vessel_037`），远段整目标 DINOv2 原型仍因包含过多背景水/草坪而在进入 30 m 切换前偏离（Attempt 1 `Vessel_037` 超时 150.65 s）。修复为在 `prepare_selected_template` 中调用 `_fallback_whole_roi_around_part`，围绕已定位部位框收紧 Stage-1 整目标 ROI。

| 首帧姿态与总体指标 | Attempt 1（修复前） | Attempt 2（修复后） |
|---|---:|---:|
| R1 相机实际俯仰范围 | -50.82° 至 -17.71° | **-35.41° 至 -34.61°** |
| R1 俯仰角最大绝对误差 | 17.29° | **0.41°** |
| 最大绝对滚转 / 偏航误差 | 16.88° / 10.29° | **0.60° / 0.34°** |
| 飞行器起点位置最大偏差 | 4.01 m | **0.11 m** |
| 完成数 / 碰撞数 / 重试数 | 12/12 / 0 / — | **12/12 / 0 / 0** |
| 校准 3D 可见 / 拍清（10 受损） | 4/10 / 4/10 | **6/10 / 5/10** |
| Legacy 75° 可见 / 拍清 | 2/10 / 2/10 | **3/10 / 3/10** |
| 回退框收紧 3 目标表现 | 仅 2/3 校准拍清（`Vessel_037` 超时 `150.65 s`） | **3/3 校准拍清且目检拍清**（`37.27–63.25 s`） |

## 5. Attempt 2 十二目标逐目标实飞与原图目检明细

| 场景 / 目标 | GT | GDINO 来源（类别@置信度） | LoRA | R1 IoU / Cov / 中心 | M3 | 部位切换 | 停止原因（误差 m） | 校准 / Legacy | 原图目检 | 伺服 s |
|---|---|---|---|---|---|---|---|---|---|---:|
| `harbor / Building_112` | D2 | `gdino_t025` (ship@0.725) | D2 | 0.510 / 0.867 / yes | not_trig | yes | `standoff_settled` (0.03) | 可见+拍清 / 是 | **clear** | 68.30 |
| `harbor / Building_071` | D1 | `gdino_t025` (building@0.254) | D0 | 0.000 / 0.000 / no | not_trig | no | `duration_limit` (37.00) | 否 / 否 | **not_clear** | 150.48 |
| `harbor / Vessel_037` | D2 | `center_fallback` → **收紧** | D1 | 0.315 / 0.338 / yes | not_trig | yes | `range_confirmed` (0.63) | 可见+拍清 / 是 | **clear** | 37.27 |
| `harbor / Vehicle_092` | D2 | `gdino_t025` (building@0.538) | D0 | 0.000 / 0.000 / no | conf_d0 | no | `range_confirmed` (0.52) | 否 / 否 | **not_clear** | 33.23 |
| `harbor / Vessel_027` | D2 | `gdino_t025` (ship@0.942) | D2 | 0.402 / 0.900 / yes | not_trig | yes | `range_confirmed` (1.76) | 可见+拍清 / 否 | **clear** | 63.58 |
| `harbor / Building_008` | D0 | `gdino_t025` (building@0.636) | D1 | NA | not_trig | no | `altitude_guard` (4.77) | NA（D0 对照） | **intact_fp** | 40.50 |
| `airport / Aircraft_017` | D2 | `center_fallback` → **收紧** | D2 | 0.067 / 1.000 / yes | not_trig | yes | `range_confirmed` (0.68) | 可见+拍清 / 是 | **clear** | 63.25 |
| `airport / 06-aircraft-b-folded-wing` | D2 | `gdino_t025` (airplane@0.650) | D0 | 0.000 / 0.000 / no | conf_d0 | no | `range_confirmed` (0.46) | 仅可见 / 否 | **clear** | 48.93 |
| `airport / Aircraft_009` | D1 | `center_fallback` | D0 | 0.000 / 0.000 / no | conf_d0 | no | `range_confirmed` (0.04) | 否 / 否 | **not_clear** | 148.79 |
| `airport / 08-aircraft-b-tail-back` | D2 | `center_fallback` → **收紧** | D2 | 0.489 / 0.832 / yes | not_trig | yes | `range_confirmed` (0.46) | 可见+拍清 / 否 | **clear** | 53.30 |
| `airport / 19-tower-7892` | D2 | `gdino_t025` (control tower@0.918) | D2 | 0.478 / 0.566 / yes | not_trig | yes | `range_confirmed` (0.93) | 否 / 否 | **partial** | 88.37 |
| `airport / 05-aircraft-b-intact` | D0 | `center_fallback` | D0 | NA | conf_d0 | no | `tracking_lost` (3.66) | NA（D0 对照） | **intact_d0** | 72.96 |

- **总体结论**：12 趟全部 0 碰撞完飞；10 个受损目标中原图目检 **6/10 拍清（`clear`）+ 1/10 部分可辨（`partial`）+ 3/10 未拍清（`not_clear`）**。
- **控制与感知解耦验证**：在 `Building_112`、`Vessel_037`、`Vessel_027`、`Aircraft_017`、`08-aircraft-b-tail-back`、`19-tower-7892` 这 **6/6** 首帧正确定框出毁伤部位的目标上，两级视觉伺服 **6/6（100%）** 成功切换到部位跟踪并安全收敛（停距误差 `0.03–1.76 m`），取得 **5/6 原图拍清 + 1/6 部分可辨**。
- **`06-aircraft-b-folded-wing` 的口径区别**：首帧 GDINO 准确框住整架飞机（0.650），LoRA 与 M3 均判 D0，飞机按整机框收敛至 `0.46 m` 误差；终帧中上翻折叠右翼完整清晰入画（原图目检 `clear`、`calibrated_visible=True`），仅因停距以整机尺度衡量稍远而未达校准 `part_clear` 阈值。

## 6. 与 12/05 高远双臂试飞的重叠目标三方对照

与 [2026-12-05 八目标双臂试飞](../../runs/flight/20261205-full8-far-2way-comparison/report.md) 共用 6 个受损目标，对比“离线 FBX 差分 `3d_geom`”、“离线首帧盲标 `gpt_blind`”与“本轮纯图像在线 `lora_27b`”：

| 重叠目标 | GT | `3d_geom` (IoU / 误差 / 校准 / 目检) | `gpt_blind` (IoU / 误差 / 校准 / 目检) | `lora_27b` Attempt 2 (IoU / 误差 / 校准 / 目检) |
|---|---|---|---|---|
| `Building_112` | D2 | 0.679 / 0.39 m / 通过 / clear | 0.679 / 0.09 m / 通过 / clear | 0.510 / **0.03 m** / 通过 / **clear** |
| `Building_071` | D1 | 0.817 / 0.42 m / 通过 / clear | 0.817 / 0.95 m / 通过 / clear | 0.000 / 37.00 m / 否 / not_clear（GDINO 选邻屋） |
| `Vessel_037` | D2 | 0.592 / 0.66 m / 通过 / clear | 0.592 / 0.43 m / 通过 / clear | 0.315 / 0.63 m / 通过 / **clear** |
| `Vehicle_092` | D2 | 0.311 / 0.38 m / 通过 / clear | 0.311 / 0.46 m / 通过 / clear | 0.000 / 0.52 m / 否 / not_clear（GDINO 选住宅） |
| `Aircraft_017` | D2 | 0.515 / 0.02 m / 通过 / clear | 0.515 / 0.42 m / 通过 / clear | 0.067 / 0.68 m / 通过 / **clear** |
| `06-aircraft-b-folded-wing` | D2 | 0.229 / 0.41 m / 通过 / clear | 0.229 / 0.84 m / 否 / partial | 0.000 / 0.46 m / 仅可见 / **clear** |

在线无真值 `lora_27b` 在 4/6 目标上达到原图目检 `clear`（其中 `06-aircraft-b-folded-wing` 完整拍出折叠翼，优于 12/05 `gpt_blind` 的 `partial`）；全部 2/6 失手（`Building_071`、`Vehicle_092`）均发生在 `CoastalHarbor` 密集建筑区，根源不是控制或 27B 定位，而是首帧 GDINO 选中了背景邻近房屋。

## 7. 失败归因、未验证边界与下一步建议

1. **海港密集区 GDINO 邻近干扰（导致 3/4 海港失误：Building_071、Vehicle_092、Building_008）**：`choose_crop()` 当前在 `in_crop_region` 允许窗口内简单按最高置信度 `max(candidates, key=lambda det: det[1])` 取框，未结合画面中心距离加权。在建筑密集的海港背景下，高置信度完好邻屋（如 `Vehicle_092` 后方 0.538 的棕色住宅、`Building_071` 旁红屋、`Building_008` 旁黄屋）会取代画幅正中的目标主体。**下一步优化**：给候选框引入中心距离惩罚权重或局部区域非极大抑制，优先锁定画面中心正对的目标（与 `evaluation_gt` 仍完全隔离）。
2. **D0 且 `center_fallback` 的大框背景飘移（Aircraft_009、05-aircraft-b-intact）**：当 GDINO 漏检又被 LoRA/M3 判为 D0 时，无人机只能跟踪含大面积停机坪地面的 `55% × 73%` 回退框，容易在终段滞留机坪（`Aircraft_009`）或触发 `tracking_lost`（`05-aircraft-b-intact`）。
3. **塔台近距构图边界（19-tower-7892）**：8 m 停距下控制室屋顶破口清晰居中，但塔柱中下段出画，导致 `damage_surface_support` 入画率仅 `47.4%`（深度支持 `8.8%`），未满足校准 `≥ 90%` 入画要求。
4. **M3 中距重选实飞触发特点**：本轮 4 次触发（`Vehicle_092`、`06-aircraft-b-folded-wing`、`Aircraft_009`、`05-aircraft-b-intact`）均返回 `confirmed_d0`（对 `05-aircraft-b-intact` 正确确认完好，`Vehicle_092` 因早先错框建筑正确判建筑无损，另外两架飞机轻/折翼受损未能从 M3 挽回）。
5. **未验证边界**：本轮仅验证 12 目标的静风 `direct` 视角闭环，未测试时变阵风（`4–5 m/s + 阵风`）叠加遮挡背面主动绕飞时 `lora_27b` 在线选框的稳定性；此外整条管线依赖 237 局域网 GPU 服务提供 GDINO + 12.1 LoRA + `qwen3.5:27b` 推理。

## 8. 复核与产物索引

- **代码单元测试**：全量 311 项单元测试全部通过（含 [test_damage_template_selector.py](../../tests/test_damage_template_selector.py) 与 [test_two_stage_visual_servo.py](../../tests/test_two_stage_visual_servo.py)），`git diff --check` 零告警。
- **环境清理核查**：最终 Windows `UnrealEditor` / `UnrealEditor-Cmd` 进程数为 **0**；GPU 服务器 `237` 残留 worker 进程数为 **0**。
- **数据与拼图索引**：
  - [Attempt 2 机器汇总 (summary.json)](../../runs/flight/20261207-lora27b-closed-loop-validation/summary.json) · [Attempt 2 实验快报](../../runs/flight/20261207-lora27b-closed-loop-validation/report.md) · [交互汇总页](../../runs/flight/20261207-lora27b-closed-loop-validation/closed_loop_summary.html)
  - [原图逐张目检记录 (manual_closeup_review.json)](../../runs/flight/20261207-lora27b-closed-loop-validation/manual_closeup_review.json) · [Harbor 实飞拼图](../../runs/flight/20261207-lora27b-closed-loop-validation/harbor_closed_loop.jpg) · [Airport 实飞拼图](../../runs/flight/20261207-lora27b-closed-loop-validation/airport_closed_loop.jpg)
  - [UE 与 237 进程启停核验](../../runs/flight/20261207-lora27b-closed-loop-validation/ue_process_check.json) · [运行日志](../../runs/flight/20261207-lora27b-closed-loop-validation/lifecycle.log) · [FBX 溯源](../../runs/flight/20261207-lora27b-closed-loop-validation/geometry_provenance.json)
  - [Attempt 1 修复前归档报告](../../runs/flight/20261207-lora27b-closed-loop-validation/attempt1_pre_settle_fix/report.md) · [Attempt 1 汇总](../../runs/flight/20261207-lora27b-closed-loop-validation/attempt1_pre_settle_fix/summary.json)
