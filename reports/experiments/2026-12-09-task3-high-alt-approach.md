# 2026-12-09 任务 3 高空斜向抵近 + 沿线连续巡检（双场景首轮实飞验证）

## 目的与架构统一

将任务 3（沿线连续巡检）与任务 1/2 拉齐为同一套闭环：**`75 m` 高空 `-45°` 起飞 → DINOv2 + DOB-CBF-QP 斜向抵近 → `30 m` 首次评估与损伤确认 → 平滑交接切入沿线基线 → 完整低空连续扫描**；同时保留无 `approach` 配置与 `--replay-from` 离线回放 100% 向后兼容。

- **核心改动**（由 `Codex / gpt-6.2-sol (high)` 按规格实现，经 diff 审查与单测复核）：
  1. [line_inspection.py](../../src/harbor/line_inspection.py)：支持可选 `approach` 前置阶段、`--initial-assess-mode {far,midrange}`、`--controller {baseline_p,cbf_qp}`、`--dino-device`，确认受损后平滑交接至 `s=0` 扫完整条基线，中距确认完好（`midrange_intact_d0`）或未确认损伤则安全提前结案跳过扫线；开启录屏时支持高空抵近至扫线全流程连续录屏。
  2. [groundingdino_crop.py](../../src/perception/groundingdino_crop.py)、[damage_template_selector.py](../../src/harbor/damage_template_selector.py)、[part_recheck.py](../../src/harbor/part_recheck.py)：打通 `is_road=True` 透传；跑道模式直接取 `road_center` 中心裁剪，跳过无意义的 GroundingDINO 独立物体检测。

## 环境与验证

- Windows UE 5.2（`CoastalHarbor` 与 `Airport` 依次单进程启停）+ 本机 RTX 4060 Ti CUDA（DINOv2 ViT-S/14 15 Hz）+ 237 远程服务器（GroundingDINO + `Qwen3.5-9B + 12.1 LoRA` + `qwen3.5:27b`）。
- 飞控：静风 `DOB-CBF-QP`，`--initial-assess-mode midrange`；相关单元测试（含新增屋檐/跑道/完好早停/碰撞/回放测试）全部通过，`git diff --check` 无告警；收尾 Windows `UnrealEditor*` 与 237 `damage_template_worker` 进程均为 `0`。

## 双场景代表目标实飞结果（逐个验证）

| 场景 / 目标（真值） | 高空起点 / 策略 | `30 m` 首评与热切 | 斜向抵近与交接 | 完整沿线扫描指标 | 碰撞 |
|---|---|---|---|---|---:|
| **海港 `Building_100`**（`31.9 m` 檐线，`D2`） | `75.0 m / -45°` · `gdino_only`（`489 ms`, `LoRA=0`） | **`30.00 m`** → 判 **`D2`**（三级对）· `Right-side damaged roof section` | 停 `19.23 m` → 交接 `s=0`（`15.37 m` 航高），推进 **`58.3 m`**、降 **`59.6 m`** | `rgbd` 15 帧 · 覆盖 **`100%`** · `0` 漏拍 · **`IoU = 0.7143`**（与低空直飞基线一致） | `0` |
| **机场 `RUNWAY-14L-32R`**（`300 m` 主跑道，`D2`） | `75.0 m / -45°` · `road_center`（`0.005 ms`, `LoRA=0`） | **`29.92 m`** → 判 **`D2`**（三级对）· `Large Pothole` | 停 `23.72 m` → 压云台 `-90°` 交接 `s=0`（`20.09 m` 航高），推进 **`54.9 m`**、降 **`55.0 m`** | 在线 `hybrid` 121 帧 · 覆盖 **`100%`** · `0` 漏拍 · **`IoU = 0.5880`**（略高于 12/05 离线重放 `0.5761`） | `0` |

## 结论与未验证边界

- **结论**：任务 3 在海港屋檐（`eave` + `rgbd`）和机场 300 m 跑道（`runway` + `is_road=True` + 在线 `hybrid`）两个典型场景均一次跑通高空斜向抵近、30 m 首次评估定级（`2/2` 三级准确）、平滑交接和 100% 覆盖完整扫线，全程 `0` 碰撞。
- **未验证边界**：完好对照目标（如海港 `Building_107`、机场 `RUNWAY-14R-32L`）在 `midrange` 下的 30 m 提前结案实飞、其余受损道路及强阵风场景待后续扩展验证。

## 数据与日志索引

- 调度脚本与生命周期日志：[run_task3_verify.py](../../runs/flight/20261209-task3-high-alt-verify/run_task3_verify.py) · [lifecycle.log](../../runs/flight/20261209-task3-high-alt-verify/lifecycle.log)
- 海港 `Building_100`：[summary.json](../../runs/flight/20261209-task3-high-alt-verify/harbor/summary.json) · [report.md](../../runs/flight/20261209-task3-high-alt-verify/harbor/report.md) · [拼图](../../runs/flight/20261209-task3-high-alt-verify/harbor/line_inspection_grid.jpg) · [全程视频 MP4](../../runs/flight/20261209-task3-high-alt-verify/harbor/line_inspection.mp4)
- 机场 `RUNWAY-14L-32R`：[summary.json](../../runs/flight/20261209-task3-high-alt-verify/airport/summary.json) · [report.md](../../runs/flight/20261209-task3-high-alt-verify/airport/report.md) · [拼图](../../runs/flight/20261209-task3-high-alt-verify/airport/line_inspection_grid.jpg)
