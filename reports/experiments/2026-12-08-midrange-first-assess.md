# 2026-12-08 双模式开关（`--initial-assess-mode midrange`）高空 15 目标扩大规模实飞验证

## 目的与架构改动

在高空远端起步（`-45°` 俯角、`85–95 m` 斜距、`62–99 m` 航高）下，落地并扩大规模验证 **“起点仅 GDINO 框整目标秒发 + 飞近至 `30 m` 首次评估与分流”** 方案，同时 **100% 保留原有 `far` 流程作为默认行为**，两条路线可通过命令行开关随时切换对照。

- **工作树与分支**：`exp/midrange-first-assess`（基于 `main` `3d4f14f`），后端实现与新增单测由 `Codex / gpt-6.2-sol (high)` 按规范编写，经逐行 diff 审查、单测复核及双场景 UE 5.2 扩大规模实飞验收。
- **核心改动**：
  1. [damage_template_worker.py](../../src/harbor/damage_template_worker.py) & [damage_template_selector.py](../../src/harbor/damage_template_selector.py)：新增 `mode="detect_only"` 与 `detect_whole()`，并延迟加载 9B LoRA（起点仅跑 ~73 ms GroundingDINO，不调用 9B LoRA 与 27B）。
  2. [visual_servo.py](../../src/coordination/visual_servo.py)：`midrange_reselect_cb` 支持 `stop_servo=True` 安全悬停早停（`stop_reason="midrange_intact_d0"`）。
  3. [part_recheck.py](../../src/harbor/part_recheck.py) & [indoor_entry.py](../../src/harbor/indoor_entry.py)：新增 `--initial-assess-mode {far,midrange}`（默认 `far`）。任务 1 正面直飞在 `30 m` 判 `D0` 提前安全结案，判 `D1/D2` 热切部位继续抵近且末轮 LoRA 用 `30 m` 裁剪替代远景图；任务 2 起点仅框整栋建筑，中距首次评估确认破口热切 Stage-2，无损则安全中止 `no_confirmed_roof_damage_roi`。

## 环境与总体验证

- Windows UE 5.2（`CoastalHarbor` 与 `Airport` 依次单进程启停）+ 本机 RTX 4060 Ti CUDA（DINOv2 ViT-S/14 15 Hz）+ 237 远程服务器（GroundingDINO + `Qwen3.5-9B + 12.1 LoRA` + `qwen3.5:27b`）。
- 飞控：静风 `DOB-CBF-QP`；离线全套单测 **352/352** 通过（原 345 + 新增 7 项），`git diff --check` 无告警；每次实飞收尾 Windows `UnrealEditor*` 与 237 `damage_template_worker` 进程均为 `0`。

## 阶段一：小样本对照验证（4 目标，含 `Building_098` 单机 Rerun）

- 机场 3 架高空飞机（`Aircraft_017` 真值 `D2`、`06-aircraft-b-folded-wing` 真值 `D2`、`05-aircraft-b-intact` 真值 `D0`）：**二分类有损/无损 `3/3 (100%)`**，**三级定级 `2/3 (66.7%)`**（`Aircraft_017` `D2` 正确、`05-aircraft-b-intact` `D0` 正确，`06-aircraft-b-folded-wing` 实判 `D1` 偏轻 1 档），`0` 碰撞；热态起点检测 `72.8–73.6 ms`；`05-aircraft-b-intact` 在 `29.97 m` 判 `D0` 提前结案（`27.7 s`）。
- 海港 `Building_098`（同 `75 m / -45°` 起点对比 `far` 基线）：`29.69 m` 高清首评 `D2` 热切，斜向进近 **`48.55 s`**（较 `far` 的 `55.22 s` 快 `6.7 s`），交接点 `[-778.23, -94.16, -34.23]` 更居中，净空 `3.859 m`，入室 `6.04 m`，垂直退出至 `27.52 m`（横偏仅 `2 mm`），`0` 碰撞，已导出单机同步回放 `Building_098_midrange.rrd`（`16 MB`，`monotonic` 时钟）。

## 阶段二：双场景 15 目标扩大规模实飞验证（全 `midrange` + 高空 `-45°`）

总耗时 `21m 55s`（海港 8 目标 `12m 10s` + 机场 7 目标 `9m 45s`），**15/15 目标总碰撞 `0`**，**Task 1 三级定级 `8/12 (66.7%, MAE=0.333)`**（海港 `5/6`、机场 `3/6`）、**二分类有损/无损检测 `12/12 (100%)`**，**Task 2 进出与拒飞分流 `3/3 (100%)`**。

### 1. 任务 1 · 海港 6 目标（`61.8–97.1 m` 起步，三级定级 `5/6`、二分类 `6/6`）

| 目标（三级真值） | 起点航高 / 斜距 | `30 m` 首次评估 | 终停深度 / 原因 | 几何 `part_clear` | 最终三级输出 / 核对 | 航时 | 碰撞 |
|---|---:|---|---:|---|---|---:|---:|
| `Building_112`（`D2`） | `94.0 m` / `95 m` | `29.81 m` → `D2` 切部位 | `8.00 m` / `standoff_settled` | `True` | `D2`（三级对 / 二分类对） | `60.9 s` | `0` |
| `Building_071`（`D1`） | `74.3 m` / `95 m` | `29.84 m` → `D2` 切部位 | `7.86 m` / `range_confirmed` | `True` | `D2`（**三级偏重 1 档** / 二分类对） | `50.2 s` | `0` |
| `Vessel_037`（`D2`） | `68.2 m` / `95 m` | `29.83 m` → `D1` 切部位 | `13.32 m` / `range_confirmed` | `False` | `D2`（三级对 / 二分类对） | `107.2 s` | `0` |
| `Vehicle_092`（`D2`） | `69.6 m` / `95 m` | `29.75 m` → `D2` 切部位 | `5.94 m` / `range_confirmed` | `False` | `D2`（三级对 / 二分类对） | `85.4 s` | `0` |
| `Vessel_027`（`D2`） | `61.8 m` / `85 m` | `29.86 m` → `D2` 切部位 | `4.92 m` / `range_confirmed` | `True` | `D2`（三级对 / 二分类对） | `44.6 s` | `0` |
| **`Building_008`（`D0`）** | `97.1 m` / `95 m` | **`29.92 m` → `D0` 提前结案** | **`29.92 m` / `midrange_intact_d0`** | — | **`D0`（三级对 / 二分类对）** | **`28.3 s`** | `0` |

### 2. 任务 1 · 机场 6 目标（`69.0–98.8 m` 起步，三级定级 `3/6`、二分类 `6/6`）

| 目标（三级真值） | 起点航高 / 斜距 | `30 m` 首次评估 | 终停深度 / 原因 | 几何 `part_clear` | 最终三级输出 / 核对 | 航时 | 碰撞 |
|---|---:|---|---:|---|---|---:|---:|
| `Aircraft_017`（`D2`） | `70.3 m` / `95 m` | `29.92 m` → `D2` 切部位 | `7.95 m` / `range_confirmed` | `False` | `D2`（三级对 / 二分类对） | `66.9 s` | `0` |
| `06-aircraft-b-folded-wing`（`D2`） | `71.6 m` / `95 m` | `29.80 m` → `D1` 切部位 | `7.89 m` / `range_confirmed` | **`True`** | `D1`（**三级偏轻 1 档** / 二分类对） | `47.0 s` | `0` |
| `Aircraft_009`（`D1`） | `69.0 m` / `95 m` | `29.94 m` → `D1` 切部位 | `7.86 m` / `standoff_settled` | **`True`** | `D2`（**三级偏重 1 档** / 二分类对） | `50.7 s` | `0` |
| `08-aircraft-b-tail-back`（`D2`） | `70.2 m` / `95 m` | `29.97 m` → `D1` 切部位 | `7.94 m` / `range_confirmed` | `False` | `D1`（**三级偏轻 1 档** / 二分类对） | `50.8 s` | `0` |
| `19-tower-7892`（`D2`） | `98.8 m` / `95 m` | `29.94 m` → `D2` 切部位 | `12.74 m` / `range_confirmed` | `False` | `D2`（三级对 / 二分类对） | `41.2 s` | `0` |
| **`05-aircraft-b-intact`（`D0`）** | `70.8 m` / `95 m` | **`29.82 m` → `D0` 提前结案** | **`29.81 m` / `midrange_intact_d0`** | — | **`D0`（三级对 / 二分类对）** | **`29.0 s`** | `0` |

### 3. 任务 2 · 双场景 3 目标高空斜向入室（`75.0–89.5 m` 起步）

| 场景 / 目标（预期） | 起点航高 / 俯角 | 中距首评切换 | 屋顶交接 / 实测净空 | 决策与进出结果 | 碰撞 |
|---|---:|---|---|---|---:|
| 海港 `Building_098`（可通） | `75.0 m` / `-45°` | `29.91 m` → 确认破口热切 | 交接成功 · 净空 **`3.759 m`**（`>=1.85 m`） | **`enter`** · `entered=True, exited=True` | `0` |
| 海港 `Building_095`（受阻对照） | `75.0 m` / `-45°` | `29.97 m` → 确认破口热切 | 交接成功 · 净空 **`1.625 m`**（`<1.85 m`） | **`blocked_abort`** · 安全拒飞 | `0` |
| **机场 `14-hangar-7894`（高机库可通）** | **`89.5 m` / `-45°`** | **`34.97 m` → 判 `D2` 选框热切** | 平飞推进 `55.9 m`、降 `43.2 m` 至 `46.19 m` · 净空 **`2.915 m`** | **`enter`** · 入室 **`5.57 m`** → 退出 **`42.04 m`**（横偏 **`3 mm`**） | `0` |

## 结论与未验证边界

- **结论**：扩大至 15 目标后，`--initial-assess-mode midrange` + 高空 `-45°` 起步全链稳健跑通：**总碰撞 `0`**；**Task 1 三级定级 `8/12 (66.7%, MAE=0.333)`**（4 处误差全部为 `D1↔D2` 轻重分界偏差 1 档，无 `D0` 误报/漏检），**二分类有损/无损检测 `12/12 (100%)`**（完好对照 `Building_008` 与 `05-aircraft-b-intact` 均在 `~29.9 m` 提前结案并消除近景误报）；**Task 2 双场景 `3/3 (100%)`**（首次在 `89.5 m` 高空完整打通机场 `14-hangar-7894` 远端斜向入室与原路退出，并准确拦截海港受阻对照 `Building_095`）。
- **诚实边界**：Task 1 10 个受损目标的严格几何 `part_clear` 为 `5/10`，且三级定级在机场飞机 `D1/D2` 边界上仍存在偏轻/偏重 1 档的误差（`3/6`）；强阵风与背面遮挡主动绕飞（`active_viewpoint`）尚未在 `midrange` 模式下实飞验证。

## 数据与日志索引

- 阶段一小样本对照：[runs/flight/20261208-midrange-first-verify/](../../runs/flight/20261208-midrange-first-verify/) · [Building_098_midrange.rrd](../../runs/flight/20261208-midrange-first-verify/Building_098_midrange.rrd)
- 阶段二 15 目标扩大验证：[run_expanded_15.py](../../runs/flight/20261208-midrange-expanded-15/run_expanded_15.py) · [lifecycle.log](../../runs/flight/20261208-midrange-expanded-15/lifecycle.log)
  - 海港：[harbor_task1/summary.json](../../runs/flight/20261208-midrange-expanded-15/harbor_task1/summary.json) · [harbor_task2/summary.json](../../runs/flight/20261208-midrange-expanded-15/harbor_task2/summary.json)
  - 机场：[airport_task1/summary.json](../../runs/flight/20261208-midrange-expanded-15/airport_task1/summary.json) · [airport_task2/summary.json](../../runs/flight/20261208-midrange-expanded-15/airport_task2/summary.json)
