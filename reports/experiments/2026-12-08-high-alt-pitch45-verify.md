# 2026-12-08 做法 A（-45° 高空远端起步 + 30 m 切换）双场景实飞验证

## 目的与改动

针对机场飞机及海港入室任务起始航高偏低、以及此前 `Building_098` 入室在 `52 m` 提前切换未走到标准 `30 m` 切换线的问题，按 **做法 A（开局俯角加大至 `-45°` + 起始斜距拉至 `~93–95 m`）** 在双场景做实飞验证：

1. **[src/coordination/visual_servo.py](../../src/coordination/visual_servo.py)**：将俯冲阶段向下速度上限从写死的 `1.6 m/s` 改为 `max(1.6, v_down)`（向后兼容原 `v_down <= 1.6` 配置），使 `-45°` 俯角（斜率 `1.0`）下前向与垂直跟踪不脱节。
2. **[configs/missions/coastal_harbor_indoor_approach.json](../../configs/missions/coastal_harbor_indoor_approach.json)**：将海港 `Building_098` 远端起点抬高拉远至 `[-846, -92, -75] m`（航高 `75.0 m`，相机俯角 `-45°`，斜距 `~91–98 m`），恢复 `part_switch_depth_m = 30.0 m`、`stop_dist_m = 24.0 m`、`v_forward_mps = 2.4`、`v_down_mps = 2.6`，俯视测洞交接高 `34.0 m`。
3. **[runs/flight/20261208-high-alt-pitch45/airport_high_alt_mission.json](../../runs/flight/20261208-high-alt-pitch45/airport_high_alt_mission.json)**：为机场 2 架代表飞机（`Aircraft_017`、`06-aircraft-b-folded-wing`）按 `-45°`、`95 m` 斜距重新布置起点（航高 `70.3 m` 与 `71.6 m`），保持 `part_switch_depth_m = 30.0 m` 与 `midrange_reselect_depth_m = 30.0 m`。

## 环境与验证方法

- Windows UE 5.2（`Airport` 与 `CoastalHarbor` 依次单进程启停）+ WSL 本地 RTX 4060 Ti CUDA（DINOv2 ViT-S/14 15 Hz）+ 237 远程服务器（GroundingDINO + `Qwen3.5-9B + 12.1 LoRA` + `qwen3.5:27b`）。
- 飞控：静风 `DOB-CBF-QP`；单测 `unittest discover -s tests` 345/345 通过，`git diff --check` 无告警；收尾 Windows `UnrealEditor*` 与 237 `damage_template_worker` 进程均为 `0`。

## 实飞结果

### 1. 机场 2 架高空飞机（Task 1，`-45°`，`95 m` 斜距）

| 目标 | 原实飞起点航高 | 新实飞起点航高 | 30 m 切换实测深度 | 终停深度（目标 `8.0 m`） | 部位清晰 / 定级 | 碰撞 |
|---|---:|---:|---:|---:|---|---:|
| `Aircraft_017` | `47.7 m` | **`70.3 m`** | `29.80 m`（中距重选切换） | **`7.86 m`**（误差 `0.14 m`） | `part_clear=True` · `D2`（真值 `D2`，三级对） | `0` |
| `06-aircraft-b-folded-wing` | `49.0 m` | **`71.5 m`** | `29.94 m`（中距重选切换） | **`7.90 m`**（误差 `0.10 m`） | `part_clear=False` · `D1`（真值 `D2`，三级偏轻 1 档 / 二分类对） | `0` |

- `06-aircraft-b-folded-wing` 俯冲与停机稳定，但在 `29.94 m` 中距重选时 27B 将部位框选偏至机尾喷口（`damage_bbox_xyxy` 靠机身中后部），致折起的右机翼落到近景画面最右边缘（`in_frame_fraction=0.176`），LoRA 仅见折翼边缘而给出 `D1`（真值 `D2`，二分类判损正确但三级偏轻 1 档）。

### 2. 海港 `Building_098` 高空入室（Task 2，`-45°`，`75.0 m` 航高）

- **首次试飞（交接高 `28.0 m` — 失败拒飞，已记录）**：从 `75.04 m` 航高、`98.19 m` 斜距出发，精准在 `28.72 m` 切换、停稳于 `23.91 m` / `33.97 m` 航高并完成交接（`0` 碰撞），但下降至 `28.5 m` 切俯视时视场变窄，破口下缘触底边，测洞算法按闭合屋顶门控返回 `max_clearance_radius = 0.0 m` 安全中止入室。
- **调回 `34.0 m` 俯视交接高后复飞（成功闭环）**：
  - 起点：`[-846.00, -92.00, -75.04] m`（**航高 `75.04 m`**，起始实测斜距 **`90.69 m`**）；
  - 视觉伺服：精准在 **`28.38 m`（`30 m` 阈值）** 切到破口部位，停稳于 **`23.73 m`** / **`33.92 m`** 航高（耗时 `55.22 s`）；
  - 屋顶交接与测洞：平飞至 `34.07 m`（水平推进 **`67.08 m`**、下降 **`40.97 m`**），俯视测得最大净空半径 **`3.932 m`**（`>= 1.85 m`，`passable=True`）；
  - 穿顶入室与退出：穿顶降至室内 **`6.03 m`** 拍摄前视图，沿原通道垂直退出至 **`27.51 m`**，最大退出横偏 **`0.005 m`**，全程 **`0` 碰撞**。
  - Rerun 同步回放：导出单机 `.rrd`（`11 MB`，`1,027` 条采样，`122.28 s`，`monotonic` 时钟对齐，含三维屋顶点云与双视角视频）。

## 结论与未验证边界

- **结论**：做法 A（`-45°` 俯角 + `~93–95 m` 斜距）实测可行，能把低矮飞机起点抬高至 `70–72 m`、海港仓库入室抬高至 `75 m`，同时完整跑通标准 `30 m` 阶段切换与穿顶入室闭环，全部 `0` 碰撞。
- **未验证范围**：本次仅验证静风下 2 架机场飞机与 1 栋海港可通仓库；其余低矮目标（全量 32 架飞机、海港船/车、受阻对照 `Building_095`、机场机库及强阵风场景）尚未按做法 A 批量重测。

## 数据与日志索引

- 调度脚本与生命周期日志：[run_high_alt_verify.py](../../runs/flight/20261208-high-alt-pitch45/run_high_alt_verify.py) · [lifecycle.log](../../runs/flight/20261208-high-alt-pitch45/lifecycle.log)
- 机场数据：[airport_high_alt_mission.json](../../runs/flight/20261208-high-alt-pitch45/airport_high_alt_mission.json) · [summary.json](../../runs/flight/20261208-high-alt-pitch45/airport/summary.json) · [近景拼图](../../runs/flight/20261208-high-alt-pitch45/airport/final_closeups_grid.jpg)
- 海港数据：[summary.json](../../runs/flight/20261208-high-alt-pitch45/harbor/summary.json) · [录像 MP4](../../runs/flight/20261208-high-alt-pitch45/harbor/Building_098/indoor_entry.mp4) · [室内照片](../../runs/flight/20261208-high-alt-pitch45/harbor/Building_098/interior_forward.jpg) · [单机 Rerun](../../runs/flight/20261208-high-alt-pitch45/Building_098_high_alt.rrd)
