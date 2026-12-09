# 2026-12-09 双场景三类任务统一零先验架构实飞与精简展示视频验收

## 目的与核心改造

将海港（`CoastalHarbor`）与机场（`Airport`）的三类巡检任务收拢为同一套**在线零目标坐标、零目标高度先验**闭环，并统一对外视频展示规范：

1. **任务 1 单一主流程（[part_recheck.py](../../src/harbor/part_recheck.py)）**：移除旧三条件消融分支（`far_only` / `preset_recheck`“预设直飞” / `active_viewpoint`），每个目标按单一 `inspect` 主流程运行（高空起点 → 视角规划 `--planner {vlm,template,none}` 按需深度估计绕飞 → DINOv2 + DOB-CBF-QP 视觉抵近与中距评估 → 近景取证与 `D0/D1/D2` 三档定级）。
2. **任务 2 全三维零高度先验（[indoor_entry.py](../../src/harbor/indoor_entry.py)、[visual_servo.py](../../src/coordination/visual_servo.py)）**：彻底移除 `hover_alt_ue_m`、`target_interior_alt_ue_m`、`exit_alt_ue_m` 依赖；由斜向抵近末帧深度实时估测屋顶高度 `roof_height`，动态计算屋顶上方交接高度（`roof_height + 22 m`）、穿顶后按机载对地深度稳停（`target_floor_clearance_m = 5 m`）和垂直退出高度（`roof_height + 16 m`）。
3. **任务 3 全在线零坐标自主巡线（[line_inspection.py](../../src/harbor/line_inspection.py)）**：高空抵近确认损伤后直接从实测落点启动自主扫线（在线绝不读取 `line_spec` 坐标）：
   - 屋檐模式（`eave`）：回正初始航向后以机载深度保持立面间隔，向左右两侧自动横扫至楼体端部深度跳变或半宽预算；局部深度检测 `analyze_line_frame_rgbd_local` 仅从左右外缘裁剪楼外背景、保留屋面中部深破洞。
   - 跑道模式（`runway`）：压云台 `-90°`、偏航设为初始航向减 `90°`，按姿态补偿后的垂直深度校高至 `20 m` 并锁定航高防漂移，沿航向按里程推进并实时运行零坐标姿态补偿 `analyze_line_frame_hybrid_local` 检测坑裂；飞后才用 `line_spec` 与 `evaluation_gt` 离线投影算覆盖率与 `IoU`。
4. **精简对外展示 HUD（[recorder.py](../../src/harbor/recorder.py)）**：`1280×400` H.264 MP4，顶部 `40 px` 仅显示**任务类型 + 当前阶段 + 实时高度（`actual_pose` 订阅）**，画面左上角标 `外部跟随` / `机载视角`，机载画面仅叠加纯几何框/准星、任务 2 破口绿色掩膜与任务 3 实时深度流 3D 抠图红膜（屋檐上壳封孔抠屋顶破口、跑道相机系抗倾斜 RANSAC 抠弹坑，按仿真时间戳与 `FrontCamera` 逐帧精确对齐，飞行中零漂移）；彻底剔除目标内部编号、消融代号及硬编码错误术语。

## 环境、参数与离线验证

- **环境**：Windows UE 5.2（`CoastalHarbor` 与 `Airport` 依次单进程启停）+ 本机 RTX 4060 Ti CUDA（DINOv2 15 Hz）+ 237 远程服务器（GroundingDINO + `Qwen3.5-9B + 12.1 LoRA` + `qwen3.5:27b`）。
- **参数**：静风 `DOB-CBF-QP`，`--initial-assess-mode midrange`（`30 m` 首次评估与部位热切）；Task 1 启用 `--planner vlm --model qwen3.5:27b`、`--vlm lora --vlm-input-mode both_crop`；Task 2 配置文件已显式删除所有绝对高度键且统一 `min_alt_m = 15.0 m`。
- **离线回归**：7 组单元测试共 **135/135** 通过，`git diff --check` 无告警；实飞收尾 Windows `UnrealEditor*` 与 237 `damage_template_worker` 进程均为 `0`。

## 双场景 6 任务实飞结果（全部 0 碰撞）

| 场景 / 任务 | 代表目标（真值） | 关键自主运行结果 | 核心量化指标 | 碰撞 | 展示视频（`1280×400` H.264） |
|---|---|---|---|---:|---|
| 海港 · 任务 1 | `Building_112`（`D2`） | VLM 规划直进 → `30 m` 首评热切 → 停距 `7.77 m` | 校准拍清 **是** · **三级定级 `D2`（正确，MAE=0）** · 二分类正确 | `0` | [01_harbor_task1_Building_112.mp4](../../runs/demo/20261209-clean-zero-prior-6videos/videos/01_harbor_task1_Building_112.mp4)（`49.4 s`） |
| 海港 · 任务 2 | `Building_098`（可通破口） | `75 m/-45°` → 动态测屋顶 `13.89 m` → `35.89 m` 交接 → 穿顶至 `5.94 m` → `29.89 m` 退出 | **`entered=True` · `exited=True`**（全程 0 高度先验） | `0` | [02_harbor_task2_Building_098.mp4](../../runs/demo/20261209-clean-zero-prior-6videos/videos/02_harbor_task2_Building_098.mp4)（`96.1 s`） |
| 海港 · 任务 3 | `Building_100`（`31.9 m` 檐线，`D2`） | `75 m/-45°` → 零坐标自动左右横扫至端部停机（12 帧） | 覆盖 **`100%`** · 漏拍 **`0`** · 实时 3D 破口红膜（零漂移） · **`IoU = 0.7941`**（超越有坐标基线 `0.7143`） | `0` | [03_harbor_task3_Building_100.mp4](../../runs/demo/20261209-clean-zero-prior-6videos/videos/03_harbor_task3_Building_100.mp4)（`119.9 s`） |
| 机场 · 任务 1 | `Aircraft_017`（`D2`） | VLM 规划直进 → `95 m/-45°` 抵近至 `7.89 m` | 校准拍清 **是** · **三级定级 `D2`（正确，MAE=0）** · 二分类正确 | `0` | [04_airport_task1_Aircraft_017.mp4](../../runs/demo/20261209-clean-zero-prior-6videos/videos/04_airport_task1_Aircraft_017.mp4)（`52.7 s`） |
| 机场 · 任务 2 | `14-hangar-7894`（高机库破口） | `89.5 m/-45°` → 动态测屋顶 `23.33 m` → `45.33 m` 交接 → 穿顶至 `5.63 m` → `39.33 m` 退出 | **`entered=True` · `exited=True`**（全程 0 高度先验） | `0` | [05_airport_task2_14_hangar_7894.mp4](../../runs/demo/20261209-clean-zero-prior-6videos/videos/05_airport_task2_14_hangar_7894.mp4)（`121.5 s`） |
| 机场 · 任务 3 | `RUNWAY-14L-32R`（`300 m` 跑道，`D2`） | `75 m/-45°` → 垂直校高 → 零坐标自主推进 `300 m`（96 帧） | 覆盖 **`100%`** · 漏拍 **`0`** · 抗倾斜 3D RANSAC 弹坑红膜（零漂移） · **`IoU = 0.5778`** | `0` | [06_airport_task3_RUNWAY_14L_32R.mp4](../../runs/demo/20261209-clean-zero-prior-6videos/videos/06_airport_task3_RUNWAY_14L_32R.mp4)（`350.2 s`） |

## 实飞现象复盘与未验证边界

- **海港 Task 3 锚点深度敏感性**：同套代码下，首趟实飞锚点落于完整屋面附近（`anchor_depth_m = 21.56 m`），左右自动在楼体端部停机（`19.2 m / 10.0 m`，13 帧），离线投影取得 **`IoU = 0.7436`**（超过有坐标基线 `0.7143`）；最终录屏趟因 27B 选框落在中部缺失屋面大破洞上方，使中心条带锚点深度偏大（`29.19 m`），触发左右 `30 m` 半宽上限停机，`IoU` 回落至 `0.3889`（覆盖率仍 `100%`、起点误差 `0.46 m`）。后续可改为取整幅横向最浅第 15 百分位作 `anchor_depth_m`，彻底消除落在屋顶大破洞正前方时的锚点深度抬高。
- **机场 Task 3 零坐标跑道中心线偏差**：完全不读 `line_spec` 坐标后，斜向抵近落点距跑道中线约偏移 `3–4 m`，全程纯航向里程推进 `300 m` 仍达成 **100% 覆盖、0 碰撞**，但局部网格横偏使 `IoU = 0.4410`（对比离线同机位 `121` 帧重放 `0.5641` 与有坐标基线 `0.5880`）。后续可在正俯视帧加入跑道边线视觉居中修正。
- **未验证边界**：本次 6 项实飞覆盖静风条件与 2 个 `D2` Task 1 目标（`2/2` 三级准确）；更大规模的零先验 Task 1 背面绕飞与强阵风实飞、以及 Task 3 完好对照中距早停实飞仍待后续扩展验证。

## 数据与日志索引

- 调度脚本与生命周期日志：[run_clean_showcase.py](../../runs/demo/20261209-clean-zero-prior-6videos/run_clean_showcase.py) · [lifecycle.log](../../runs/demo/20261209-clean-zero-prior-6videos/lifecycle.log)
- 各任务汇总 JSON：
  - [harbor_task1/summary.json](../../runs/demo/20261209-clean-zero-prior-6videos/harbor_task1/summary.json) · [harbor_task2/summary.json](../../runs/demo/20261209-clean-zero-prior-6videos/harbor_task2/summary.json) · [harbor_task3/summary.json](../../runs/demo/20261209-clean-zero-prior-6videos/harbor_task3/summary.json)
  - [airport_task1/summary.json](../../runs/demo/20261209-clean-zero-prior-6videos/airport_task1/summary.json) · [airport_task2/summary.json](../../runs/demo/20261209-clean-zero-prior-6videos/airport_task2/summary.json) · [airport_task3/summary.json](../../runs/demo/20261209-clean-zero-prior-6videos/airport_task3/summary.json)
