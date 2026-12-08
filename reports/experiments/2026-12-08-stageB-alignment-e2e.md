# 2026-12-08 阶段 B 实飞验证：防偏心部位防护与高跨度停距对齐（UE 5.2 12 目标对照）

## 1. 实验目的与零泄露边界

- **实验目的**：针对 [阶段 A 向量拆解](2026-12-08-stageA-alignment-audit.md) 收敛的视觉对齐瓶颈，将已完成离线验证与单测（`344/344`）的阶段 B 精简防护改动（`B1a` 可疑微框 `30 m` 强制中距校验、`B1b` 极端偏心微框向整框中心内扩桥接、`B3` 高跨度部位停距自适应放宽，以及 [part_recheck.py](../../src/harbor/part_recheck.py#L180-L187) 机场终评 `ruled_out` 规则补全）合入真机闭环，在与 [12/08 Block 1](2026-12-08-task1-e2e-cuda-wind-occluded.md) **完全一致的场景、起点与 CLI 参数** 下开展 12 目标（海港 6 + 机场 6）UE 5.2 实飞对照。
- **零泄露与控制不变边界**：`evaluation_gt`、三维表面样点与目标真值坐标仅用于起飞布置与事后几何评价，不进入任何在线选框、中距重选、原型桥接、停距计算或伺服控制；`DOB-CBF-QP` 与 `SharedDinoMatcher` 核心池化/温度（`uniform + temp=0.005`）保持原样未动。

---

## 2. 实验环境、配置与进程生命周期

| 配置项 | 本轮参数与实际运行状态 |
|---|---|
| **代码改动范围** | [visual_servo.py](../../src/coordination/visual_servo.py)（B1b `stabilize_extreme_part_roi`、B3 `compute_span_aware_stop_dist`、中距等待门控）+ [part_recheck.py](../../src/harbor/part_recheck.py)（B1a `is_suspect_tiny_eccentric_part`、`max_span_stop_dist_m`、机场终评 `ruled_out` 规则） |
| **仿真与通信** | Windows UE 5.2（`CoastalHarbor` 6 目标 → 关窗清理 → `Airport` 6 目标 → 关窗清理），WSL 宿主机网关 `172.21.192.1:8989/8990` |
| **本地伺服设备** | 本机 RTX 4060 Ti，`--controller cbf_qp --dino-device cuda`（`FrontCamera` 间隔 `0.0667 s` / 15 Hz），静风 |
| **远端选框与复评** | 237 RTX PRO 6000（空闲显存 `97,121 MiB`）：`--roi-source lora_27b --selector-model qwen3.5:27b --midrange-reselect-depth-m 30.0 --vlm lora --vlm-input-mode both_crop` |
| **运行耗时与卫生** | `14:31:16–14:45:40`（总耗时 **`15m 08s`**），两场均一次 `code=0` 完飞、**零中断/零重开**；切场与结束核验 Windows `UnrealEditor*` = **`0`**、237 `damage_template_worker` = **`0`**（见 [lifecycle.log](../../runs/flight/20261208-stageB-alignment-e2e/lifecycle.log)） |

---

## 3. 核心定量对照：`12/08 Block 1` vs `Stage B E2E`

### 3.1 10 个受损目标汇总与 12 目标在线 VLM 总览

| 对比组 | 完飞 / 碰撞 | 切部位 (`/10`) | 校准拍清 (`/10`) | Legacy 拍清 (`/10`) | 伺服频率 (med) | 帧龄 `frame_age` | 部位 `\|cx\|` 均值 (med) | `\|\vec{OG}\|` med / mean (px) | `\|\vec{OM}\|` med (px) | `\|\vec{MG}\|` med (px) | 停距误差 med / mean (m) | 入画率 `in_frame` med / mean | 在线 `--vlm lora` (二分类 / 三档 / MAE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `12/08 Block 1` 静风 | 12/12 · 0 | 9/10 | 7/10 | 4/10 | 12.21 Hz | 0.113 s | 0.032 | 214.6 / 306.2 | **55.1** | 241.6 | **0.165 / 0.239** | 1.00 / 0.891 | **11/12 / 9/12 / 0.333** |
| **Stage B 实飞闭环** | **12/12 · 0** | **10/10** | **8/10** | **5/10** | **12.34 Hz** | **0.113 s** | 0.040 | **176.2 / 211.2** | 81.5 | **236.0** | 0.280 / 0.301 | **1.00 / 0.991** | 10/12 / 7/12 / 0.500 |

### 3.2 12 目标逐目标明细与向量拆解（`12/08 Block 1 → Stage B`）

| 场景 / 目标 | GT | 校准拍清 | Legacy | 入画率 `inFrm` | `\|\vec{OG}\|` (px) | `\|\vec{OM}\|` (px) | `\|\vec{MG}\|` (px) | 停距 `nom→eff / 实停 (err)` | 触发门控 / 动作 | `--vlm lora` |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `harbor / Building_112` | D2 | Y → Y | Y → Y | 0.97 → 0.97 | 259.7 → 299.8 | 48.7 → 95.8 | 304.7 → 386.2 | `8.0 → 8.0 / 7.33 (0.67 m)` | — | D2 → D2 |
| `harbor / Building_071` | D1 | Y → Y | Y → Y | 1.00 → 1.00 | 31.0 → 87.8 | 64.7 → 56.8 | 45.8 → 106.3 | `8.0 → 8.0 / 7.60 (0.40 m)` | — | D2 → D2 |
| **`harbor / Vessel_037`** | D2 | **N → Y** | **N → Y** | **0.34 → 1.00** | **1020.4 → 148.9** | 81.0 → **48.9** | **1030.6 → 183.2** | `6.0 → 6.0 / 5.92 (0.08 m)` | R1 直中船舱顶 (`area=4.53%, ecc=0.15`) | D2 → D2 |
| `harbor / Vehicle_092` | D2 | Y → Y | Y → Y | 1.00 → 1.00 | 183.4 → 71.9 | 53.0 → 101.9 | 155.1 → 151.8 | `6.0 → 6.0 / 5.90 (0.10 m)` | — | D2 → D2 |
| `harbor / Vessel_027` | D2 | Y → Y | N → N | 0.97 → 1.00 | 245.8 → 269.8 | 39.1 → 101.1 | 282.2 → 370.1 | `6.0 → 6.0 / 5.57 (0.43 m)` | — | D2 → D2 |
| `harbor / Building_008` | D0 | — | — | — | — | 23.1 → 127.3 | — | `8.0 → 8.0 / 8.47 (0.47 m)` | — | D2 → D2 |
| `airport / Aircraft_017` | D2 | Y → Y | Y → Y | 1.00 → 1.00 | 115.5 → 138.0 | 22.7 → **7.2** | 133.7 → 131.0 | `8.0 → 8.0 / 7.93 (0.07 m)` | — | D2 → D2 |
| `airport / 06-aircraft-b-folded-wing` | D2 | Y → Y | N → N | 1.00 → 1.00 | 163.1 → 251.1 | 48.0 → 80.0 | 200.9 → 326.7 | `8.0 → 8.0 / 7.69 (0.31 m)` | M3 重选切换 (`29.92 m`) | D2 → D2 |
| **`airport / Aircraft_009`** | D1 | N → N | N → N | 1.00 → 1.00 | **564.4 → 136.8** | 130.9 → **70.5** | **433.5 → 196.4** | `8.0 → 8.0 / 7.43 (0.57 m)` | **M3 重选切换 (`29.88 m`, 后机身/左垂尾)** | D1 → D2 |
| `airport / 08-aircraft-b-tail-back` | D2 | Y → Y | N → N | 1.00 → 1.00 | 124.3 → 203.4 | 90.1 → 83.0 | 146.2 → 275.6 | `8.0 → 8.0 / 7.75 (0.25 m)` | — | D1 → D1 |
| **`airport / 19-tower-7892`** | D2 | N → N | N → N | **0.64 → 0.94** | 354.4 → 504.3 | 57.2 → 87.0 | 411.5 → 587.9 | **`8.0 → 13.5 / 13.37 (0.13 m)`** | **B3 触发 (`1.46× → 13.5 m`)** | D2 → D2 |
| `airport / 05-aircraft-b-intact` | D0 | — | — | — | — | 57.9 → 64.7 | — | `8.0 → 8.0 / 7.85 (0.15 m)` | M3 重选确认 `D0` | D0 → D1 |

---

## 4. 关键机制核验与视觉目检结论

逐张核对 [海港终帧拼图](../../runs/flight/20261208-stageB-alignment-e2e/harbor/final_closeups_grid.jpg)、[机场终帧拼图](../../runs/flight/20261208-stageB-alignment-e2e/airport/final_closeups_grid.jpg)、[Stage B 向量分解图](../../runs/flight/20261208-stageB-alignment-e2e/alignment_vector_sheet_stageB.jpg) 及核心目标选框叠加图：

1. **既有优胜目标 100% 零回退 + 整体对齐收敛**：`12/08 Block 1` 中已通过校准拍清的 `7/7` 目标在本轮 **全部维持 `part_clear=True`**（`0` 回退）；10 个受损目标的均值总偏心 $|\vec{OG}|$ 从 **`306.2 px` 降至 `211.2 px`（`-31.0%`）**、中位数从 **`214.6 → 176.2 px`（`-17.9%`）**、均值入画率由 **`0.891 → 0.991`**。
2. **`B3` 在 `19-tower-7892` 的实飞精准触发与三维几何瓶颈揭示**：
   - 全场 `12` 个目标中 **`B3` 仅命中 `19-tower-7892`（1/12，0 误触发）**：因预估占空比 `1.462× > 1.15`，系统自动将停距由 `8.0 m` 放宽至上限 `13.5 m`，最终稳停在 `13.37 m`（误差仅 **`0.13 m`**、`0` 碰撞）。
   - **构图收益**：[19-tower-7892 终帧](../../runs/flight/20261208-stageB-alignment-e2e/airport/final_closeups_grid.jpg)（下排左）不再裁切塔顶与控制室，样点入画率 **`0.636 → 0.939`**（跨过 `≥ 0.90` 门槛），有效深度支持像素数翻倍（**`898 → 1714`**，`supported_fraction 0.118 → 0.229`）。
   - **为何校准 `part_clear` 仍为 `False`**：`19-tower-7892` 整塔高且损坏三维样点中心延伸至下段塔身/内腔，即便在 `12/08 Block 1` 前视深度 `7.8 m` 时其三维中心距 `dist_to_part_m` 已达 `20.49 m > 15.0 m`；本轮退至 `13.37 m` 后 `dist_to_part_m = 29.67 m`（超 `part_clear_max_dist_m=15.0 m`），且 `supported_fraction=0.229 < 0.32`。此外在 [Stage B 向量图](../../runs/flight/20261208-stageB-alignment-e2e/alignment_vector_sheet_stageB.jpg) 中可见，首帧选框覆盖塔顶屋盖与上段塔柱，DINOv2 将塔顶破损屋面盯正，而 3D 样点中心处于下方控制室位置，退远至 `13.37 m` 时该几何中心偏离与 `|\vec{OG}|` (`354 → 504 px`) 亦随之放大。
3. **`Vessel_037` 与 `Aircraft_009` 实际表现**：
   - **`Vessel_037`**：本轮首帧 [selector_overlay.jpg](../../runs/flight/20261208-stageB-alignment-e2e/harbor/captures/Vessel_037/direct/selector_round1/selector_overlay.jpg) 上游 `12.1 LoRA + 27B` 即直接精准选中 `'Midship cabin roof'`（`area_ratio=0.0453`, `min_side=0.1366`, `ecc=0.1455`），无需 B1a/B1b 补救即正中破损舱顶（`|\vec{OG}|: 1020.4 → 148.9 px`、`in_frame: 0.34 → 1.00`、`stop_err: 0.08 m`，**校准与 Legacy 拍清双双 `False → True`**）。
   - **`Aircraft_009`**：远景未检出后，`30 m` M3 中距重选 [midrange overlay](../../runs/flight/20261208-stageB-alignment-e2e/airport/captures/Aircraft_009/direct/preset_recheck/selector_midrange/selector_overlay.jpg) 检出后机身与左垂尾断裂处（`D2`），成功切入 Stage 2（全场 **`10/10` 切部位**）并将像素中心偏移大幅压低 **`-75.8%`（`564.4 → 136.8 px`）**；[终帧近照](../../runs/flight/20261208-stageB-alignment-e2e/airport/captures/Aircraft_009/direct/preset_recheck/round2_preset_close.jpg) 肉眼清晰，仅因 `direct` 起点位于断根背面 `view_angle_deg=138.1°` 致背面法向样点有效深度支持仅 `0.082 < 0.32`，故校准仍记 `False`（该目标属需要绕飞的背面视角限制）。

---

## 5. 失败、局限及未验证项（如实记录）

1. **B1a / B1b 的实飞触发未在本轮被“被迫压力测试”**：全 12 个目标本轮首帧选框面积比均 `≥ 3.16%`（`grounded` 目标均 `≥ 4.53%`, `min_side ≥ 0.137`），因此 **实飞直接证实了 B1a/B1b 在正常框上 `0` 误触发**；但由于 `Vessel_037` 本轮偶然首帧直接框对了驾驶室顶，B1a/B1b 对误框的救回效果目前仍仅由 `12/08 Block 1` 离线重放（`1047 → 571 px`）与 `344/344` 单元测试支撑，尚未在实飞中被真实误框案例触发。
2. **机场终评 `ruled_out` 规则与在线 VLM 波动**：[part_recheck.py](../../src/harbor/part_recheck.py#L180-L187) 补齐的 `AIRPORT_FINAL_ASSESS_SYSTEM_PROMPT` 仅用于 `--vlm ollama` 后端（已由 [test_harbor_part_recheck.py](../../tests/test_harbor_part_recheck.py) 单测锁定），本轮为对齐 `Block 1` 运行 `--vlm lora` 未走该提示词分支；`05-aircraft-b-intact` 在本轮近景下因 `12.1 LoRA` 误读机翼后缘纹理记为 `D1`（Block 1 为 `D0`），致使 `--vlm lora` 指标由 `11/12` 变为 `10/12`。
3. **`19-tower-7892` 评分几何耦合**：B3 将入画率修至 `0.939`，但对 `~45 m` 高塔采用固定 `part_clear_max_dist_m = 15.0 m` 与整柱下方样点导致 `dist_to_part_m=29.67 m` 超限。

---

## 6. 产物与日志索引

- **统一分析脚本与结果**：[analyze_stageB_e2e.py](../../runs/flight/20261208-stageB-alignment-e2e/analyze_stageB_e2e.py) · [summary.json](../../runs/flight/20261208-stageB-alignment-e2e/summary.json) · [report.md](../../runs/flight/20261208-stageB-alignment-e2e/report.md)
- **飞行控制脚本与生命周期日志**：[run_stageB_e2e.py](../../runs/flight/20261208-stageB-alignment-e2e/run_stageB_e2e.py) · [lifecycle.log](../../runs/flight/20261208-stageB-alignment-e2e/lifecycle.log) · [harbor.console.log](../../runs/flight/20261208-stageB-alignment-e2e/harbor.console.log) · [airport.console.log](../../runs/flight/20261208-stageB-alignment-e2e/airport.console.log)
- **现场分场景汇总与拼图**：[harbor/summary.json](../../runs/flight/20261208-stageB-alignment-e2e/harbor/summary.json) · [airport/summary.json](../../runs/flight/20261208-stageB-alignment-e2e/airport/summary.json) · [海港拼图](../../runs/flight/20261208-stageB-alignment-e2e/harbor/final_closeups_grid.jpg) · [机场拼图](../../runs/flight/20261208-stageB-alignment-e2e/airport/final_closeups_grid.jpg) · [Stage B 向量分解图](../../runs/flight/20261208-stageB-alignment-e2e/alignment_vector_sheet_stageB.jpg)
