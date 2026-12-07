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

1. **海港密集区 GDINO 邻近干扰（导致 `Building_071`、`Vehicle_092` 两次彻底失误）**：原 `in_crop_region` 固定 `35,000 px²` 面积下限在 50–78 m 实飞视角下滤掉了居中真目标，且 `choose_crop()` 仅按最高置信度 `max(candidates, key=lambda det: det[1])` 取框、未加中心距约束，导致完好邻屋（`Building_071` 旁红屋、`Vehicle_092` 后方棕色住宅）取代画幅正中目标。（**事后事实更正**：复核 `Building_008` 首帧 overlay 与原始坐标 `off=(-0.007, +0.021)`、`conf=0.636` 确认 GDINO 实际正中框住了 `Building_008` 本体，并非邻屋截胡；其 `D0 → D1` 误报属于 `12.1 LoRA` 对完好山墙木条结构的误读。）**后续优化**（已于下文第 9 节 Attempt 3 落地验证）：引入双档近中心小目标门控、中心距加权排序 `crop_candidate_score` 及收紧小目标裁框半边。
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

## 9. Attempt 3：GDINO 双档面积门控与中心优先排序优化及实飞复核

### 9.1 根因与零泄露改动
离线复查 302 张 UE 实图（`FROZEN_196` + `FULL104` 86 首帧 + `FAR1205_8` + Attempt 2 12 首帧）定位出三项耦合缺陷，并在 [groundingdino_crop.py](../../src/perception/groundingdino_crop.py) 做最小修复（不改 VLM/检测器权重、不改历史脚本 `eval_rgb_detect_crop_vlm.py`、不引入 GT 先验）：
1. **双档面积门控**（`in_crop_region`）：保留常规门槛 `≥ 35,000 / (1920×1080)`；对画面中心紧邻区（`|dx| ≤ 0.125, |dy| ≤ 0.15`）且置信度 `≥ 0.25` 的远距小目标放宽至 `≥ 5,000 / (1920×1080)`，避免 50–78 m 下的小船、车辆和低矮建筑被误滤。
2. **中心加权排序与偏心拒选**（`crop_candidate_score`）：以 `score * exp(-0.5*(edge_dist/0.06)^2) * exp(-0.5*(center_dist/0.14)^2)` 排序并设最低分 `MIN_RANK_SCORE = 0.08`，确保居中目标稳定压过偏心邻屋；当画面中央目标漏检时拒绝把偏心背景建筑当主目标。
3. **小目标最小裁框半边收紧**：将按分辨率缩放的最小裁框半边由 `192 px` 收紧为 `112 px`（保留 `0.65×` 正常外扩），防止 `Vehicle_092`（`165×77 px`）裁框外扩 5 倍把相邻破屋顶带入 `12.1 LoRA`。

离线零退化校验：`FROZEN_196` 检出 `181/196`（`mIoU 0.4153`，0 误选，原 182 个被接受检测的最低 `rank_score` 为 `0.0958 ≥ 0.08`）；`FAR1205_8` 达到 `8/8 (100%)` 居中命中；新增 4 项回归单测后全库 `315/315` 通过。

### 9.2 Attempt 2 → Attempt 3 双场景 12 目标实飞对照

按相同 12 目标配置串行重飞 Harbor → Airport（[Attempt 3 完整快报](../../runs/flight/20261207-gdino-center-priority-closed-loop/report.md) · [汇总 JSON](../../runs/flight/20261207-gdino-center-priority-closed-loop/summary.json) · [目检记录](../../runs/flight/20261207-gdino-center-priority-closed-loop/manual_closeup_review.json) · [Harbor 拼图](../../runs/flight/20261207-gdino-center-priority-closed-loop/harbor_closed_loop.jpg) · [Airport 拼图](../../runs/flight/20261207-gdino-center-priority-closed-loop/airport_closed_loop.jpg)）：

| 总体指标（Attempt 2 → Attempt 3） | Attempt 2 | Attempt 3 | 变化说明 |
|---|---:|---:|---|
| 完飞 / 碰撞 | 12/12 / 0 | **12/12 / 0** | 零碰撞（Harbor 在 `Vessel_027` 遇 SIGTERM 后重启续跑） |
| 首帧 GDINO 居中命中本目标 | 5/12 | **12/12** | 邻屋截胡 `2 → 0`，首帧 `center_fallback` `5 → 0` |
| 10 受损目标 R1 平均 IoU | 0.226 | **0.345** | **+52.7%**（`Building_071` 0→0.682，`Vehicle_092` 0→0.381） |
| 受损目标 R1 / R1+M3 检出 | 6/10 / 6/10 | **8/10 / 9/10** | `06-aircraft-b-folded-wing` 首例实飞 M3 30 m 切换 |
| 终帧校准可见 / 校准拍清（10 受损） | 6/10 / 5/10 | **7/10 / 7/10** | `Building_071`、`Vehicle_092`、`06` 升为通过；`Vessel_027` 回退 |
| 终帧 Legacy 75° 拍清（10 受损） | 3/10 | **4/10** | `Building_071`、`Vehicle_092` 通过；`Building_112` 75.41° 擦边 |
| 终帧原图目检（10 受损） | 6 clear / 1 partial / 3 not_clear | **7 clear / 1 partial / 2 not_clear** | `05` 完好对照由 `tracking_lost` (3.66 m) 改善为 `range_confirmed` (0.22 m) |

- **当前剩余主要短板（已与 GDINO 邻屋截胡解耦）**：
  1. **海面反光下的 Stage-2 DINOv2 漂移（`Vessel_027` 回退）**：R1 定位更好（IoU `0.402 → 0.465`），但切入部位后海面波光导致匹配横向振荡，131.4 s 触发 `altitude_guard`（`17.21 m`、仅见船底红壳）。
  2. **D0 整机 Stage-1 DINOv2 移情邻机（`Aircraft_009`）**：首帧 GDINO 已准确命中本机，但 LoRA 远距判 D0 后 Stage-1 整机跟踪漂向 29 m 外停机坪邻机，使 M3 失去目标落回 `center_fallback`。
  3. **`12.1 LoRA` 单目标假阳性（`Building_008` D0）与塔台近距视角（`19-tower-7892`）**：均不属于 GDINO 选框问题，后续需分别从 D0 复核/控制护栏与长柱体停距构图层面处理。

---

## 五、Attempt 4：Option-2 视觉伺服抗延迟与抗邻机漂移优化与 12 目标实飞复核

### 5.1 问题根因与精简改动（保持 GDINO / LoRA / 27B 冻结）

对 Attempt 2/3 全部 12 目标伺服轨迹做去 EMA 互相关与协议排查后，确认两大伺服底层根因：
1. **30 FPS 无压缩 RGB-D 推流导致 TCP/pynng 队列积压**：`runtime-scene.json` 中 `FrontCamera` 默认 `capture-interval = 0.0333333`（30 FPS × 1920×1080 RGB + 640×360 Depth ≈ `214 MB/s`），而 CPU DINOv2 每步约 `0.5 s` 且占用 GIL。实测普通目标存在 `1.0–1.5 s` 真实延迟，`Vessel_027` 在开放海域高渲染帧率下更是线性恶化为 `2.44 s → 4.01 s → 5.70 s → 7.55 s`（`r = 0.94–0.97`），导致无人机对着 7 秒前旧画面原地转圈 `1771.5°` 直至触发 `altitude_guard`；同时部位搜索窗 `near_center` 跟随滞后 `xf`，船出窗后海面反光仍有 `0.45–0.51` 峰值（大于 `min_peak=0.22`）形成假锁。
2. **远距（`>= 45 m`）深度门控关闭且一阶段无空间连续窗**：`visual_servo.py` 原把深度门与跳变剔除写死在 `df < 45.0`，使 `Aircraft_009` 在 `64 m` 处被后方深灰 F-15 截胡（离线验证首帧 F-22 `0.916` vs F-15 `0.860`，开启全量程深度门后 F-15 被屏蔽至 `-1.000`）。

改动仅限于 [src/harbor/part_recheck.py](../../src/harbor/part_recheck.py)（无录像时 `FrontCamera` 限频 `0.2 s / 5 Hz`，估算流量降至 `35.7 MB/s`）与 [src/coordination/visual_servo.py](../../src/coordination/visual_servo.py)（优先配对同时间戳最新 RGB-D、工作线程推理并记录 `frame_age_s`/`frame_skew_s`、`ema_alpha_xy=0.50`；全量程模板深度封顶深度门 + `whole_search_radius=0.40`/首帧 `0.50` 位置门 + 细结构门内补采 + 连续两次失锁放宽；部位窗跟随当前匹配点且峰值低于 `max(min_peak, 0.72 * part_peak_ref)` 时悬停并在下帧全图重搜）。离线 12 目标回放与 323 项单测全部通过（详见 [2026-12-07-servo-anti-drift-offline.md](2026-12-07-servo-anti-drift-offline.md)）。

### 5.2 Attempt 2 → Attempt 3 → Attempt 4 实飞指标对比

沿用同一 Harbor/Airport 12 目标任务配置、相同参数（`--views direct --conditions preset_recheck --vlm none --controller cbf_qp --dino-device cpu --roi-source lora_27b --midrange-reselect-depth-m 30.0`）串行实飞，两场 `FrontCamera` 实测间隔均为 `0.200 s`，结束核验 Windows UE = `0`、237 worker = `0`。

| 指标 | Attempt 2 | Attempt 3 | Attempt 4 |
|---|---:|---:|---:|
| 完成目标 / 碰撞 | 12/12 · 0 | 12/12 · 0 | **12/12 · 0** |
| 损伤终帧校准可见 / 拍清（/10） | 6 / 5 | 7 / 7 | **8 / 8** |
| 损伤终帧 Legacy 可见 / 拍清（/10） | 3 / 3 | 4 / 4 | **5 / 5** |
| 受损目标原图目检（clear / partial / not_clear） | 6 / 1 / 3 | 7 / 1 / 2 | **8 / 2 / 0** |
| 实飞抵近真目标（/12） | 9 | 11（`Aircraft_009` 飘向邻机） | **12/12（0 邻机截胡）** |
| `Vessel_027` 停止原因 / GT 距 / 偏航总量 | `range_confirmed` / 5.59 m / 252.0° | `altitude_guard` / 17.21 m / 1771.5° | **`standoff_settled` / 5.02 m / 155.8°** |
| `Aircraft_009` GT 距 / 偏航总量 / 实际目标 | 28.59 m / 457.1° / 机坪 | 29.39 m / 302.3° / 邻机 F-15 | **16.44 m / 48.1° / 真目标 F-22** |
| 12 目标中位 `frame_age_s` | 未记录 | 未记录（互相关 `1.0–6.63 s`） | **`0.659–0.708 s`（零队列积压）** |

### 5.3 结论与如实保留的剩余边界

1. **视觉伺服跟踪与延迟短板已收敛**：12/12 目标全部准确飞抵真目标且零碰撞；`Vessel_027` 终帧正对锯齿状甲板破口（深度支持 `4.7% → 56.7%`），`Aircraft_009` 稳停在浅灰 F-22（`FF 015`）尾部 `7.60 m` 处（邻机 F-15 远离在左上角背景），`Building_112` 新增通过 Legacy 拍清，其余 9 个目标均无校准拍清回退。
2. **局部波动与未验证项**：`Building_071`（`291.1° → 594.7°`，停距误差 `0.08 → 1.68 m`，仍双口径拍清且深度支持 `88.7%`）、`Vessel_037`、`Building_008` 与塔台的偏航总量有所上升，`08-aircraft-b-tail-back` 深度支持 `53.2% → 38.3%`（仍拍清）；本轮部位阶段未触发真实失锁重捕获；Option-2 改动尚未在原生阵风与遮挡换位工况下实飞复测。
3. **剩余 2 例未达校准拍清的非伺服边界**：`Aircraft_009`（D1 小尾翼被直飞左侧视角垂尾部分遮挡，且冻结 LoRA/M3 判 D0 未切部位）与 `19-tower-7892`（悬挑控制室顶面在 8 m 侧下方视角入画率 `57.7%`、深度支持 `10.8%`），均属于感知定级或单视点几何边界，不再属于视觉伺服漂移问题。至此控制与模板定位链路可冻结，转入接入终帧近景 VLM 复评完成端到端闭环。

- 数据与产物：[Attempt 4 报告](../../runs/flight/20261207-servo-antidrift-closed-loop/report.md) · [汇总 JSON](../../runs/flight/20261207-servo-antidrift-closed-loop/summary.json) · [目检记录](../../runs/flight/20261207-servo-antidrift-closed-loop/manual_closeup_review.json) · [Harbor 拼图](../../runs/flight/20261207-servo-antidrift-closed-loop/harbor_closed_loop.jpg) · [Airport 拼图](../../runs/flight/20261207-servo-antidrift-closed-loop/airport_closed_loop.jpg) · [进程核验](../../runs/flight/20261207-servo-antidrift-closed-loop/ue_process_check.json)

---

## 六、Option 1：终帧近景 VLM 复评接线与 Attempt 4 端到端闭环对照评测

### 6.1 接线改动（零额外显存复用）

在冻结感知与视觉伺服的基础上，打通任务 1 闭环的最后一环（近景终判）：
1. **[damage_template_worker.py](../../src/harbor/damage_template_worker.py)**：保持单图 `image_b64` GDINO+LoRA 协议完全向后兼容，新增 `mode="reassess"` 多图/直接 LoRA 复评分支，直接复用已在显存常驻的 `Qwen3.5-9B + 12.1 LoRA`（两图沿用 [eval_vlm_3models_4inputs.py](../../src/evaluation/eval_vlm_3models_4inputs.py) 的 `MULTI_PROMPT`，3+ 图按顺序标注中途与最终抵近帧，跳过近景重跑 GDINO）。
2. **[damage_template_selector.py](../../src/harbor/damage_template_selector.py)**：为 `RemoteGDINOLoraWorker` 新增 `assess_images(images) -> LoraAssessment` 接口，复用同一条 SSH JSONL 进程。
3. **[part_recheck.py](../../src/harbor/part_recheck.py)**：为 `--vlm` 新增 `lora` 后端及 `--vlm-input-mode both|both_crop|close_only`；在线使用 `--roi-source lora_27b` 时由 `HarborPartVLM` 直接借用 `selector.assessor`（预设 ROI 时由 `HarborPartVLM` 自管创建并在结束时关闭），并将 `D0/D1/D2` 映射为标准二分类 verdict 与 `intact/minor/severe` 等级，同步在 `trial` 中记录 `final_lora_level` 与 `severity_correct`。

### 6.2 六组对照指标（237 RTX PRO 6000 · Attempt 4 实拍 12 目标）

基于 Attempt 4 实飞采回的 12 个目标（2 D0 / 2 D1 / 8 D2），先在单个持久 worker 上完成 4 组 `12.1 LoRA`（48 次推理），退出并核验 237 为 0 个残留 worker 后再运行 2 组 `qwen3.5:27b`（`think=False, temp=0.1`，24 次推理，由 `HarborPartVLM` 自动附加末图中心裁剪）。

| 条件 | 二分类正确 | 受损召回 | 完好特异度 | 二分类 F1 | 存疑 | 三档精确 | Macro-F1 | D0 / D1 / D2 召回 | 有序 MAE（n） | 中位延迟 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `lora_r1_crop` | 9/12 | 8/10 | 1/2 | 0.842 | 0 | **8/12** | 0.408 | 1/2 · 0/2 · 7/8 | 0.500 (12) | 1149 |
| `lora_r2_full` | 10/12 | 9/10 | 1/2 | 0.900 | 0 | 7/12 | 0.433 | 1/2 · 0/2 · 6/8 | 0.417 (12) | 1239 |
| `lora_both_crop_r2` | 10/12 | **10/10** | 0/2 | 0.909 | 0 | **8/12** | 0.403 | 0/2 · 1/2 · 7/8 | **0.333 (12)** | 1263 |
| `lora_both_full_r2` | 10/12 | **10/10** | 0/2 | 0.909 | 0 | **8/12** | 0.408 | 0/2 · 1/2 · 7/8 | 0.417 (12) | 1476 |
| `qwen27b_far_only` | 4/12 | 4/10 | 0/2 | 0.571 | 8 | 2/12 | 0.207 | 0/2 · 1/2 · 1/8 | 0.500 (4) | 5482 |
| `qwen27b_r1_r2` | **11/12** | **10/10** | 1/2 | **0.952** | **0** | 7/12 | **0.556** | 1/2 · 1/2 · 5/8 | 0.500 (12) | 5785 |

### 6.3 关键目标翻转与误差机理

- **抵近后成功挽回漏检 / 消解存疑**：`qwen3.5:27b` 加入近景后将全部 8 个远景存疑（含 `Vessel_027`、`Aircraft_017`、`06-folded-wing`、`08-tail-back` 等）消解为 0，`Building_008`（GT D0）精准纠回 `D0`，整体二分类准确率从 `4/12` 升至 `11/12`；`12.1 LoRA` 在双图模式（`both_crop_r2` / `both_full_r2`）下同样实现 `10/10` 受损全召回，将首轮漏检的 `06-折翼`（`D0→D2`）与 `Aircraft_009`（`D0→D1`）全部追回，且中位延迟仅 `1.26–1.48 s`（比 27B 快约 4.5 倍），其中 `lora_both_crop_r2` 取得了全场最低有序 MAE（`0.333`）。
- **完好对比组两例特殊现象（如实保留）**：
  1. **`05-aircraft-b-intact`（GT D0）**：远景（78 m）LoRA 判对 `D0`，但抵近至 7.6 m 近景后（见 [close-up JPG](../../runs/flight/20261207-servo-antidrift-closed-loop/airport/captures/05-aircraft-b-intact/direct/preset_recheck/round2_preset_close.jpg)），机尾双发动机喷口周边自带的 UE 做旧熏黑与翼身锯齿状蓝灰条纹贴图被大幅放大，诱导 4 组含近景模型全部误报（LoRA 判 `D1`，27B 判 `D2`），属于高分辨率下资产表面做旧纹理导致的分布外误读。
  2. **`Building_008`（GT D0）**：`lora_r2_full` 与 `qwen27b_r1_r2` 仅看近景/融合近景均已正确改判 `D0`，但 LoRA 双图受首帧误判先验牵引仍报 `D1/D2`；此外 `Building_071`（GT D1）近景破口纹理在近景复评中易高估为 `D2`。

### 6.4 核验与未验证边界

- 全量单元测试 **`329/329` 通过**（新增 6 项协议与端到端替身测试），`git diff --check` 零问题；两阶段交接及评测结束后核验 237 均无任何 `damage_template_worker` / `ryh-lora` 残留进程。
- **未验证项**：本节评测在 Attempt 4 实飞采回的冻结图像与 237 真实模型上执行，[part_recheck.py](../../src/harbor/part_recheck.py) 的 `--vlm lora` 飞行流程尚未伴随新一轮 UE 5.2 在线飞行实跑。

- 数据与产物：[对照报告](../../runs/evaluation/20261207-attempt4-closed-loop-vlm/report.md) · [汇总与逐条 JSON](../../runs/evaluation/20261207-attempt4-closed-loop-vlm/results.json) · [运行日志](../../runs/evaluation/20261207-attempt4-closed-loop-vlm/benchmark.log) · [单测日志](../../runs/evaluation/20261207-attempt4-closed-loop-vlm/unit_tests.log) · [237 进程核验](../../runs/evaluation/20261207-attempt4-closed-loop-vlm/remote_worker_check.log)
