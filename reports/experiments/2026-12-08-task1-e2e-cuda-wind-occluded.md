# 2026-12-08 任务 1 全在线端到端实飞验证（CUDA 15 Hz + lora_27b + 在线 VLM + 阵风/遮挡）

## 1. 实验目的与零泄露口径

- **实验目的**：在不修改 `src/` 控制/感知源码与 `configs/` 任务配置（代码基线 `13fd44d`）的前提下，于 Windows UE 5.2 冻结双场景中完成首轮“**全在线选框（`M1+M3`）+ 本机 CUDA 15 Hz DINOv2 匹配 + `DOB-CBF-QP` 控制 + 在线近景 `--vlm lora` 复评**”端到端闭环实飞，并在同等配置下补齐**时变强阵风**与**无预设模板纯在线背面遮挡绕飞**两组此前未验证工况；重点从**控制阶段视觉匹配对齐精度、时空延迟与指定部位低误差抵近**视角剖析系统真实瓶颈。
- **零泄露口径**：`evaluation_gt`、三维样点与目标真值仅用于起点布置与事后评分；在线选框、中距重选、视觉规划、绕飞估算与两阶段伺服均不读取任何目标或风速真值。

## 2. 环境配置、飞行工况与中断续飞记录

| 配置项 | 本轮参数与来源 |
|---|---|
| **UE 仿真与通信** | Windows UE 5.2（`CoastalHarbor` → 关闭 → `Airport` → 关闭 → `Airport` 补飞单目标 → 关闭），通过 WSL 网关 `172.21.192.1:8989/8990` |
| **本地视觉伺服** | 本机 RTX 4060 Ti `--dino-device cuda`，`part_recheck.py` 设备自适应 `FrontCamera` 间隔 **`0.0667 s`（15 Hz）**，`--controller cbf_qp` |
| **在线选框与规划** | 远程 `192.168.31.237`：`--roi-source lora_27b --selector-model qwen3.5:27b --midrange-reselect-depth-m 30.0`；Block 3 启用 `--planner vlm --model qwen3.5:27b`（与选框共用单模型无显存换出） |
| **在线近景复评** | `--vlm lora`（Block 1/2 用 `both_crop`，Block 3 含中继视图用 `both`） |
| **三组试验范围** | **Block 1（12 趟）**：与 Attempt 4 完全同配置/同起点的静风 `direct`（海港 6 + 机场 6）；<br>**Block 2（6 趟）**：6 个受损代表目标叠加 `5.0 m/s` 东风 + `2.5 m/s` 10 s 周期正弦阵风；<br>**Block 3（8 趟）**：4 个遮挡目标（`Vessel_037`、`Vessel_040`、`Building_071`、`Building_078`）×（`preset_recheck` vs `active_viewpoint`），在运行目录 `occluded_mission.json` 将预算调为 `150 s`/伺服 `80 s`/`part_switch_depth_m=18.0`/`allow_climb=true`，起点与 GT 不变 |

- **中断与干净续飞记录**：`airport_gust_e2e` 在无碰撞完成前 2 目标（`Aircraft_017`、`06-aircraft-b-folded-wing`）后，第 3 目标 `19-tower-7892` 刚进入伺服时 Windows UE 退出导致 `pynng.Timeout`。原目录及 [airport_gust_e2e/trials_partial.json](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/airport_gust_e2e/trials_partial.json) 完整保留；核验进程归零后冷重开 `Airport` 将 `19-tower-7892` 单独补飞至 [airport_gust_e2e_tower](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/airport_gust_e2e_tower/summary.json)（`range_confirmed`、误差 `0.44 m`、`0` 碰撞）。
- **总计完飞与进程卫生**：三组实飞合计 **`26/26` 趟完飞、总碰撞 `0`**；每次切场与收尾核验 Windows `UnrealEditor*` = **`0`**、237 远程 `damage_template_worker` = **`0`**（详见 [lifecycle.log](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/lifecycle.log)）。

---

## 3. 核心定量对比与匹配对齐分析

### 3.1 Block 1（12 目标静风 CUDA 15 Hz + 在线 LoRA）vs Attempt 4（CPU 5 Hz）

在控制算法、任务配置与模型权重完全不变的情况下，仅将本地匹配从 CPU 5 Hz 切至 CUDA 15 Hz（经 WSL 网关直连），时空对齐与抵近误差全面收敛：

| 对比指标（中位数 / 汇总） | Attempt 4（CPU 5 Hz + 离线 VLM） | 12/08 Block 1（CUDA 15 Hz + 在线 VLM） | 变化幅度 |
|---|---:|---:|---:|
| 实飞完飞 / 总碰撞 | 12/12 · 0 | **12/12 · 0** | 持平 |
| 实测伺服频率（`servo_hz` 中位数） | 2.11 Hz | **12.06 Hz** | **5.7× 提速** |
| 帧龄中位数（`frame_age_s`） | 0.685 s | **0.109 s** | **-84.1%** |
| 部位阶段横向对齐误差均值 `\|cx\|`（中位数） | 0.0965 | **0.0348** | **-64.0%** |
| 全程偏航摆动总量（`yaw_total_deg` 中位数） | 189.8° | **49.2°** | **-74.1%** |
| 有效偏航反转次数（`>0.25°` 中位数） | 11.0 次 | **1.0 次** | **-90.9%** |
| 停距误差（中位数 / 均值） | 0.615 m / 1.336 m | **0.145 m / 0.223 m** | **-76.4% / -83.3%** |
| 机场 6 目标停距误差范围 | 0.11 – 1.32 m | **0.03 – 0.20 m** | 全部压缩至 20 cm 内 |
| 终帧损坏部位中心像素偏移（距画面正中） | 279.6 px | **214.6 px** | **-23.2%** |
| 受损目标校准拍清 / Legacy 拍清（/10） | **8/10** · 5/10 | 7/10 · 4/10 | 少 1 例（`Vessel_037` 选框偏位，见第 4 节） |
| VLM `both_crop` 二分类（Acc / F1 / 受损 / 完好） | 10/12 (83.3%) · 0.909 · 10/10 · 0/2 | **11/12 (91.7%) · 0.952 · 10/10 · 1/2** | `05-aircraft-b-intact` 纠回 `D0` |
| VLM `both_crop` 三档（Acc / MAE / 延迟） | 8/12 (66.7%) · 0.333 · 1.26 s | **9/12 (75.0%) · 0.333 · 1.42 s** | 三档率 +8.3 pp |

> **关键发现**：`DOB-CBF-QP` 参数完全未动，仅把视觉匹配与深度同步延迟从 `0.685 s` 压到 `0.109 s`，控制阶段部位横向匹配误差 `|cx|` 就自动下降了 **64%**、停距误差均值降了 **83.3%**。这直接说明**抵近阶段低误差的主要瓶颈在视觉感知与伺服匹配链路，而非 CBF 滤波器**。

### 3.2 Block 1 逐目标明细（Attempt 4 → 12/08 Block 1）

| 场景 / 目标 | GT | 伺服 Hz (`A4→B1`) | 帧龄 s (`A4→B1`) | 偏航 ° / 反转 (`A4→B1`) | 部位 `\|cx\|` | 停距误差 m | 中心偏移 px | 校准拍清 | 在线 LoRA (`both_crop`) |
|---|---|---|---|---|---:|---:|---:|---|---|
| `harbor / Building_112` | D2 | 2.14 → 12.62 | 0.692 → 0.107 | 223.6(13) → 60.1(3) | 0.115 → 0.045 | 0.73 → 0.30 | 305 → 260 | yes → yes | **D2** ✓ |
| `harbor / Building_071` | D1 | 2.10 → 11.06 | 0.708 → 0.125 | 594.7(16) → 56.3(1) | 0.188 → 0.032 | 1.68 → 0.25 | 141 → **31** | yes → yes | D2（高估一档，二分类 ✓） |
| `harbor / Vessel_037` | D2 | 2.15 → 10.72 | 0.674 → 0.134 | 211.5(8) → 34.5(1) | 0.129 → 0.029 | 0.50 → 0.49 | 183 → **1020** | yes → **no** | **D2** ✓ |
| `harbor / Vehicle_092` | D2 | 2.12 → 12.44 | 0.682 → 0.116 | 124.7(8) → 17.2(0) | 0.088 → 0.021 | 0.47 → 0.12 | 199 → 183 | yes → yes | **D2** ✓ |
| `harbor / Vessel_027` | D2 | 2.10 → 12.77 | 0.683 → 0.099 | 155.8(10) → 45.8(1) | 0.069 → 0.054 | 0.85 → 0.66 | 554 → 246 | yes → yes | **D2** ✓ |
| `harbor / Building_008` | D0 | 2.19 → 11.83 | 0.659 → 0.109 | 222.7(11) → 72.2(3) | 0.095 → 0.059 | 8.38 → **0.16** | NA | NA | D2（完好误报 ✗） |
| `airport / Aircraft_017` | D2 | 2.11 → 12.38 | 0.697 → 0.109 | 114.6(10) → 24.7(0) | 0.060 → 0.024 | 0.43 → **0.10** | 170 → 116 | yes → yes | **D2** ✓ |
| `airport / 06-aircraft-b-folded-wing` | D2 | 1.93 → 10.72 | 0.687 → 0.119 | 168.2(11) → 48.3(1) | 0.080 → 0.037 | 0.11 → 0.13 | 254 → 163 | yes → yes（M3救回） | **D2** ✓ |
| `airport / Aircraft_009` | D1 | 2.01 → 11.90 | 0.675 → 0.106 | 48.1(8) → 50.2(3) | NA（未切部位） | 0.40 → **0.03** | 618 → 564 | no → no | **D1** ✓ |
| `airport / 08-aircraft-b-tail-back` | D2 | 2.14 → 12.03 | 0.688 → 0.117 | 216.0(14) → 42.9(0) | 0.137 → 0.031 | 1.32 → **0.11** | 331 → 124 | yes → yes | D1（低估一档，二分类 ✓） |
| `airport / 19-tower-7892` | D2 | 2.11 → 12.60 | 0.687 → 0.106 | 221.8(12) → 68.9(3) | 0.098 → 0.082 | 0.77 → **0.20** | 393 → 354 | no → no | **D2** ✓ |
| `airport / 05-aircraft-b-intact` | D0 | 2.05 → 12.10 | 0.682 → 0.106 | 155.8(14) → 91.3(5) | NA（D0 整机） | 0.39 → **0.12** | NA | NA | **D0** ✓（纠回正确） |

### 3.3 Block 2（6 目标强阵风 `5.0+2.5 m/s`）vs Block 1 同 6 目标静风

| 对比维度 | Block 1 同 6 目标（静风） | Block 2（`5.0 m/s` + `2.5 m/s` 正弦阵风） | 阵风下稳定性 |
|---|---:|---:|---|
| 完成数 / 碰撞数 | 6/6 · 0 | **6/6 · 0** | 零碰撞 |
| M3 中距救回（`06-folded-wing`） | 29.91 m 切换并拍清 | **29.88 m 切换并拍清** | 阵风下重选与切换完全复现 |
| 停距误差（中位数 / 均值） | 0.165 m / 0.243 m | **0.410 m / 0.407 m** | 全数 `≤ 0.52 m` |
| 偏航总量（中位数） | 47.0° | **56.2°** | 仅增加 `9.2°` |
| 部位中心像素偏移（中位数） | 173.2 px | **221.2 px** | 均未脱出画幅中心区 |
| 校准拍清数 | **5/6** | **5/6** | 仅 `19-tower-7892` 仍受全塔柱入画率约束 |
| 在线 LoRA（二分类 / 三档 / MAE） | 6/6 (100%) · 5/6 · 0.167 | **6/6 (100%) · 5/6 · 0.167** | **与静风完全一致** |

### 3.4 Block 3（4 目标背面遮挡，无预设参考模板，纯在线规划 + 绕飞中继 `lora_27b` + `--vlm lora both`）

| 目标（GT） | 条件 | 27B 视角规划 | 绕飞动作 | 部位切换深度 | 停距误差 m | 部位视角 ° | Legacy 拍清 | 在线 LoRA（`both`） |
|---|---|---|---|---:|---:|---:|---|---|
| `Vessel_037`（D2） | `preset` | — | `direct` | 未切换（M3 判 D0） | 0.07 | 142.37° | 否 | D2 ✓ |
| `Vessel_037`（D2） | **`active`** | `occluded` (6.1 s) | **`reposition_opposite`** | **16.96 m** | **0.11** | **42.54°** | **是** | **D2** ✓ |
| `Vessel_040`（D0） | `preset` | — | `direct` | 未切换 | 0.37 | 152.55° | 否 | D1（误报 ✗） |
| `Vessel_040`（D0） | **`active`** | `occluded` (6.1 s) | **`reposition_opposite`** | 未切换（D0） | **0.18** | **57.38°** | **是** | **D0** ✓（纠回） |
| `Building_071`（D1） | `preset` | — | `direct` | 17.87 m | 0.12 | 145.90° | 否 | D1 ✓ |
| `Building_071`（D1） | **`active`** | `occluded` (5.7 s) | **`reposition_opposite`** | **17.30 m** | **0.04** | **54.91°** | **是** | D2（二分类 ✓） |
| `Building_078`（D0） | `preset` | — | `direct` | 未切换 | 0.12 | 155.04° | 否 | D1（误报 ✗） |
| `Building_078`（D0） | **`active`** | `occluded` (5.7 s) | **`reposition_opposite`** | 17.44 m（误触发） | **0.06** | **45.88°** | **是** | D2（误报 ✗） |
| **汇总（Preset → Active）** | — | **4/4 识别遮挡** | **4/4 触发 180° 绕飞** | — | `0.12 → 0.085 m` | `149° → 50°` | **`0/4 (0%) → 4/4 (100%)`** | 二分类 `50% → 75%` |

---

## 4. 视觉目检与匹配对齐核心根因定位

逐张审阅 [harbor_calm_e2e 拼图](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/harbor_calm_e2e/final_closeups_grid.jpg)、[airport_calm_e2e 拼图](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/airport_calm_e2e/final_closeups_grid.jpg)、[harbor_gust_e2e 拼图](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/harbor_gust_e2e/final_closeups_grid.jpg)、[airport_gust_e2e_tower 拼图](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/airport_gust_e2e_tower/final_closeups_grid.jpg) 与 [harbor_occluded_e2e 拼图](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/harbor_occluded_e2e/final_closeups_grid.jpg)，定位出三类直接决定**匹配对齐与抵近成效**的机理：

1. **`Vessel_037`（Block 1A 唯一未拍清）：控制没偏，是上游部位模板框偏移了真部位**
   - 核对 [selector_overlay.jpg](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/harbor_calm_e2e/captures/Vessel_037/direct/selector_round1/selector_overlay.jpg) 与 [round2_preset_close.jpg](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/harbor_calm_e2e/captures/Vessel_037/direct/preset_recheck/round2_preset_close.jpg)：`12.1 LoRA` 首帧输出 `'stern starboard hull'`，随后 `qwen3.5:27b` 将紧框画到了船尾最右侧的蓝色舷外马达（`bbox_1000=[786, 543, 829, 626]`，仅占整图宽 `0.56%`），而不是驾驶室顶/舱壁塌陷区（Attempt 4 同目标选到了 `'Rear deck roof'` `[562, 439, 827, 597]`）。
   - Stage-2 DINOv2 极其忠实地把蓝马达盯在中心（末帧 `last_cx=-0.002`、停距 `5.51 m` 误差 `0.49 m`），反而把真正受损的驾驶室顶棚挤出画面左侧（`part_pixel_uv=[-54.2, 427.3]`、`in_frame_fraction=0.336`）。而在 Block 3 中继视角的较近帧（23.5 m）下，`27B` 准确锁定了驾驶室顶破口，终帧以 `0.11 m` 误差正面拍清。
2. **`05-aircraft-b-intact` 纠回 `D0` 的直观机制**
   - 对比 [12/08 近景原图](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/airport_calm_e2e/captures/05-aircraft-b-intact/direct/preset_recheck/round2_preset_close.jpg) 与 12/07 Attempt 4 原图：本轮保持了对称完整机身与双垂尾入画（而非仅放大喷口熏黑区），在线 `12.1 LoRA` 明确指出 `"机身上规则条状纹理为正常结构细节"` 并正确判 `D0`。
3. **`Building_008` 与 `Building_078`（D0 完好误报）与 `19-tower-7892` 构图边界**
   - 视觉上 `Building_008` 山墙木条、`Building_078` 正立面百叶/雨棚阴影仍持续触发 `12.1 LoRA` 误判 `D1/D2`，属模型外观先验误读；
   - `19-tower-7892` 在静风与强阵风下控制室破顶与天线均已居中清晰（`stop_err 0.20 / 0.44 m`），`cal_clear=False` 源自 8 m 俯拍无法同时覆盖下段塔柱样点（入画率 `0.636 / 0.774 < 0.90`）。

---

## 5. 失败边界与未验证项

- **未验证/局限项**：
  1. Block 2 与 Block 3 仅在 `6` 个和 `4` 个代表目标上验证，尚未扩至全量 80 目标任务 1；
  2. `airport_gust_e2e` 发生 1 次 UE 通信退出，通过独立目录干净补飞完成，不隐瞒该次异常退出事件；
  3. 完好建筑（`Building_008`、`Building_078`）在在线 `12.1 LoRA` 下的误报尚未消除（与是否遮挡/风扰无关）；
  4. 本次使用既有 `qwen3.5:27b` 选框，尚未验证已部署在 237 的 `Qwen4-35B-A3B-FP8` 是否能减少 `Vessel_037` 这类极小偏心误框。

- **数据与产物索引**：
  - [统一汇总 JSON](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/summary.json) · [实验快报](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/report.md) · [生命周期核验](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/lifecycle.log)
  - 分组目录：[harbor_calm_e2e](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/harbor_calm_e2e/) · [airport_calm_e2e](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/airport_calm_e2e/) · [harbor_gust_e2e](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/harbor_gust_e2e/) · [airport_gust_e2e (partial)](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/airport_gust_e2e/) · [airport_gust_e2e_tower](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/airport_gust_e2e_tower/) · [harbor_occluded_e2e](../../runs/flight/20261208-task1-e2e-cuda-wind-occluded/harbor_occluded_e2e/)
