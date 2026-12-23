# 项目结构与运行原理

## 模块

| 路径 | 职责 |
|---|---|
| `src/common/` | 项目路径、场景档案、日志归档、图像/深度解码、PATCH/HDF5 读写与哈希校验 |
| `src/capture/` | 场景与模板准备、RGB-D 采集、HDF5 整理与目标库生成 |
| `src/perception/` | 冻结 DINO 匹配、模板条件化定位/多候选核验、GroundingDINO 裁窗与 RGB-D 洞口/特征跟踪 |
| `src/control/` | 单机抵近、洞口对准入室、DOB-CBF-QP 安全视觉伺服、采图质量门控与离线动力学压测 |
| `src/training/` | 特征提取、模板定位器/核验器训练，以及 08+14 六类课题图像子集构建与校验 |
| `src/debug/` | 传感器、目标对象、匹配信号与地图诊断 |
| `src/debug/maps/` | UE 几何导出、碰撞采样、网格转换与占用栅格生成 |
| `src/evaluation/` | 位姿、包围盒、部位投影与冻结双场景 GDINO/SAM3/VLM 离线评测 |
| `src/visualization/` | ROS2 地图/轨迹回放，以及 Rerun 离线对照与实时双视角演示录制（`rerun_replay.py`、`rerun_servo_demo.py`） |
| `src/px4/` | MAVSDK/PX4 接口与航向检查 |
| `src/coordination/` | 集中式两阶段多机协同调度中心、SQLite 任务库、三态证据融合、VLM 适配与协同伺服视频合成 |
| `src/harbor/` | 机场与沿海渔港双场景三类巡检闭环（部位二次抵近与主动换位、破口测量入室、沿线巡检与全量 104 目标配置生成） |
| `src/scene_build/` | 沿海渔港与机场关卡的 UE/Blender 建模、场景审计与真值清单核验脚本 |

Python 入口自动定位项目根目录并仅将 `src/` 加入 `sys.path`，跨模块统一以 `common`、`perception`、`control` 等包名导入。资产路径均相对项目根目录解析；`common/profiles.py` 通过 `--profile` 或环境变量 `UAV_SCENE_PROFILE` 加载场景档案（默认 `airport`）。

## 仿真连接、传感器与数据流

- 服务器课题入口为 `/home/ryh2025/2025ryh/research-project/runs/research`，链接到数据盘 `/data/ryh2025/research-project`。课题训练权重保存在 `train/runs/`，六类检测权重在 `detection/runs/scene_subset_6class_20261202/best/`，数据与评估分别在 `datasets/` 和 `eval/`。
- 课题共用服务器 `/data/ryh2025/local/models/` 下的预训练模型、`/data/ryh2025/local/third_party/Grounding-Dino-Sam/` 下的处理器和 SAM3，以及已有运行环境。课题新增数据和训练输出写入课题目录。
- **跨机仿真连接**：本地 WSL 默认通过宿主机虚拟网关 `172.21.192.1` 连接 Windows 主机 UE（`configs/scenes/airport.json`、本地采样与伺服入口均默认该地址以获得更高带宽与更低延迟）；仅当远端服务器 `237` 跨机直连时显式传入局域网地址 `192.168.31.178`。同一时刻仅保持一端完整客户端连接，切换前先断开旧连接。
- **通信端口**：ProjectAirSim 通过 TCP `8989` 传输相机等话题、TCP `8990` 处理控制与场景服务（UE 需处于关卡 Play 状态，Windows 入站规则放行 `192.168.31.237`）；PX4 使用 TCP `4560` 与 UDP `14540` / `14588`。
- **相机与传感器**：标准机载配置为前向 `FrontCamera` 与跟随 `Chase` RGB `1920×1080`、Depth `640×360`（30 Hz，`0.0333333 s`，关闭未用分割流），`Chase` 位于机后 `3 m`、上方 `1.5 m`；多机协同与实时演示另提供 720p 轻量配置（前视与跟随 RGB 均为 `1280×720`、Depth `640×360`）。深度按 `16FC1` 米制透视距离解码并以 float16 存储（无效值记 `0`），跨分辨率测距统一换算为归一化图像坐标；真实独立采集帧率以运行日志和帧索引为准，不以容器编码帧率代替。

```text
configs/scenes/<scene>.json
  ├─ configs/simulation/*.jsonc → ProjectAirSim 无人机与传感器
  ├─ configs/missions/*.json    → 起点、速度上限、相机俯角与停车阈值
  ├─ data/templates/            → 模板图像与特征统计量
  └─ data/maps/                 → 背景占用栅格、目标 ENU 三角网格与体素

src/capture/prepare_scene.py | src/harbor/* | src/coordination/*
  → runs/<domain>/<id>/ (场景档案、模板、采样索引、任务交接包)
  → 实时控制：run_approach.py / run_opening_alignment.py / visual_servo.py (+ cbf_qp_servo.py)
  → 离线可视化与评测：src/visualization/* (ROS2 RViz / Rerun) + src/evaluation/*
```

- **零泄露控制边界**：目标世界坐标与导出的三维网格**仅用于**离线地图显示、起飞前场景准备与事后终点评价；在线感知、匹配重捕获与机体系速度控制全程不读取目标真值坐标或仿真风速真值。

## 双场景与 104 目标真值

仿真工程 `project_520` 包含 `Airport` 与 `CoastalHarbor`（`/Game/CoastalHarbor/Maps/CoastalHarbor`，`2 km × 2 km` 海岸镇区）两个 UE 5.2 关卡，共用 104 个冻结评测目标，总体损伤分布为 **22 D0 / 36 D1 / 46 D2**：

- **沿海渔港（45 目标）**：登记于 [海港真值](../data/metadata/scene_targets/coastal_harbor.json)，含 `ResearchTarget36` 正式评测目标 36 个（建筑、船只、车辆各 12）与补充采集目标 9 个，分布 **8 D0 / 16 D1 / 21 D2**。任务 2 通道对照仓库保留 `Building_098`（可通行屋顶破口约 `6.5 × 6.3 m`）与受阻对照 `Building_095`。关卡布局与坐标入口见 [沿海渔港关卡](沿海渔港关卡.md)。
- **机场主体（53 目标）**：登记于 [机场真值](../data/metadata/scene_targets/airport.json)（标签 `ResearchTarget`，**12 D0 / 18 D1 / 23 D2**）；另独立设置 4 栋机库屋檐沿线目标（`data/metadata/scene_targets/airport_lines.json`，标签 `AirportLineInspection`，跨栋巡检线 `204 m`）并将 5 座完好机库（`Survey_Hangar_10..14`）隔离为外部完好对照。
- **机场道路（6 目标）**：登记于 `data/metadata/scene_targets/airport_runways.json`，包含 3 段跑道与 3 段滑行道（每段 `260–300 m`，**2 D0 / 2 D1 / 2 D2**，`surface_mode=runway`）。
- **字段与构建规范**：稳定 `target_id` 可能保留早期命名后缀，当前损伤等级一律以 `severity` 为准；`assembly` 记录钢梁/雷达等附属部件但不重复计数；`observation_views` 为 UE 世界米制编辑器机位，不直接作无人机 NED 航点。建模与外观校准流程见 [模型损伤构建与迭代指南](模型损伤构建与迭代指南.md)。

## 双场景三类巡检闭环（`src/harbor/`）

- **全量路由与起点生成**：`harbor/build_full104_missions.py` 读取双场景真值清单与冻结基线 `manifest.json`，将 104 个目标无遗漏分流为 **任务 1 部位抵近（80）/ 任务 2 破口入室（17）/ 任务 3 沿线道路（7）**，按斜距与降落高度动态估算 `max_duration_s`，生成 `configs/missions/full104/` 与路由表 `routing_104.json`；`harbor/generate_candidate_starts.py` 扫描 `task_setup == "pending"` 目标生成正/背面起点草稿。
- **任务 1 — 指定部位抵近巡检与定损（`harbor/part_recheck.py`）**：
  - 每个目标与起始视角运行一次 `inspect`。落位后采集或加载冻结的 `round1_far`，通过 `preset` 或 `lora_27b` 准备模板。`--planner {vlm,template,none}` 默认为 `vlm`。规划器建议换位时，用首帧深度估计绕飞中心与半径，并用 `round2_relay` 重选模板。随后执行同一套视觉伺服和取证流程，使用 `cbf_qp` 时由 DOB 补偿悬停。取证图 `round2_close.jpg`、轨迹和可选视频保存在 `captures/<target>/<view>/`。
  - 通用双场景加载 `_load_runtime_scene` 接入 `capture_quality` 门控与 `--dino-device`；`_stage_drone_at_start` 先取消残留任务并经 `80 m` 高空过渡点安全切点；`_needs_sim_reset` 在相机与机体脱节、落位偏差过大或深度贴脸时自动重建场景。
  - **在线选框链（`--roi-source lora_27b`，双模式 `--initial-assess-mode {far,midrange}`）**：`perception/groundingdino_crop.py` 执行六类单短语检测与双档面积门控（常规 `≥ 35,000 px²`，远距内窗高置信小目标 `≥ 5,000 px²`，中心包含加权 `≥ 0.08`，经 `gdino_t025` / `gdino_t010` 或 `center_fallback` 输出裁窗）→ `harbor/damage_template_worker.py` 作为 `237` 常驻 SSH JSONL 服务加载 GroundingDINO 并按需延迟加载 `Qwen3.5-9B + LoRA`（纯 HF/PEFT，支持 `detect_only` / `reassess` / 完整评估三种请求）→ 判为 `D1/D2` 时由 `harbor/damage_template_selector.py`（支持外部注入 `ReferringBoxGrounder` 或回退中心裁剪框）输出毁伤框，取同步深度 ROI 第 35 百分位作部位参考深度；若触发 `center_fallback` 则围绕部位框收紧 Stage-1 整目标框。默认 `far` 模式在起点即完成初评与选框，远景判 `D0` 或 `is_suspect_tiny_eccentric_part`（相对整框面积比 `< 0.035` 且偏心率 `> 0.45`，或最小边比 `< 0.12`）时在 `30 m` 触发 `midrange_reselect_cb` 悬停重选与热切换；`midrange` 模式在远端起点仅运行 `detect_only`（纯 GDINO 整目标框）交由 DINOv2 Stage-1 抵近，飞近至 `30 m` 才执行首次完整评估与分流（判 `D0` 即悬停提前结案 `midrange_intact_d0`，判 `D1/D2` 则热切 Stage-2 继续近拍并在末轮 LoRA 中用 `30 m` 裁剪替代远景图），绕飞换位后亦在中继帧再次选框。
  - **离线几何模板与冻结首帧**：`harbor/damage_geometry_template.py` 用 Assimp 与 Open3D 计算完好/实装 FBX 双向表面差并投影生成部位框；`harbor/far_template_pilot.py` 与 `inspection_reference` 支持参考特征配准迁移；`--frozen-round1-dir` 加载保存的首帧并严格校验开飞位姿。
  - **两阶段 DINOv2 伺服与重捕获**：远段用整目标原型（位置门 `whole_search_radius` 默认 `0.40`、初始 `0.50`，并以模板中心深度限制门限上限），连续 2 帧滤波与原始深度达标后切到面积加权高清裁窗的部位 ROI 原型；若部位框仍属极端微小偏边（`area_ratio < 0.015` 或 `min_side_ratio < 0.10`），由 `stabilize_extreme_part_roi` 向整目标框中心方向内扩至不低于整框边长 `0.22` 后再建原型，以防近距部位裁出画幅。同时 `compute_span_aware_stop_dist` 根据模板参考深度与部位框最大边占空比估算名义停距下的预估画幅占空比，若超出 `1.15` 则将有效停距平滑放宽至不高于 `min(13.5, 0.90 × part_clear_max_dist_m)`；峰值跌破运行参考 72% 或最低置信度时悬停并扩大全图重搜。塔台保持 `5 m` 侧面净空，其余保持顶面 `0.75 m` 以上；无录制伺服按 DINOv2 设备自适应设置前视 RGB-D 频率（CUDA 默认 `15 Hz` / `0.0667 s`，仅 CPU 回退至 `5 Hz` / `0.2 s`），逐步记录 `frame_age_s` 与 `frame_skew_s`，达成条件报告 `range_confirmed` / `standoff_settled`。
  - **末轮 VLM 复评与校准 3D 评分**：`--vlm lora`（默认）按 `both` / `both_crop` / `close_only` / `multiscale_vote` 模式复用常驻 HF/PEFT LoRA worker 评定 `D0/D1/D2`；评分同时输出旧法向规则 `legacy_part_visible`/`legacy_part_clear` 与基于 `evaluation_gt.part_surface_samples_ue_m` 深度投影核验的校准 `part_visible`/`part_clear`（要求 ≥ 90% 样点入画、≥ 32% 有效深度支持、≥ 12 个深度像素，剔除近于样点 `0.8 m` 以上的前景遮挡）。报告按无遮挡、有遮挡和全部试次汇总拍清率、二分类正确率、`D0/D1/D2` 正确率和平均档位误差（MAE）。
- **任务 2 — 远端斜向抵近与穿顶入室（`harbor/indoor_entry.py`）**。`--mode enter` 必须配置远端 `approach` 起点，支持 `--initial-assess-mode {far,midrange}`。默认 `far` 在首帧选框，`midrange` 起点仅用 GDINO 框整栋建筑，在 `part_switch_depth_m` 处首次评估，确认屋顶破口后切到部位跟踪，无损则中止并记录 `no_confirmed_roof_damage_roi`。机载 DINOv2 结合深度和 DOB-CBF-QP 斜向抵近，向下速度上限随配置 `max(1.6, v_down)` 适配 `-45°` 俯角。达到停距后，通过锁定部位附近的深度和相机位姿估计屋顶高度及交接点。交接悬停和垂直退出分别在实测屋顶上方 `hover_clearance_m`（默认 `22 m`）及 `exit_clearance_m`（默认 `16 m`）。俯视 RGB-D 核验开口半径和下降通道，穿过屋顶后按对地深度减速，连续两帧达到 `target_floor_clearance_m`（默认 `5 m`）的 `0.5 m` 容差内即悬停取证，再沿原通道退出。`--mode measure` 支持独立顶视测量。
- **任务 3 — 高空抵近与沿线连续巡检（`harbor/line_inspection.py`）**
  - 配置 `approach` 时，从该段起点斜视选框并执行 DINOv2 RGB-D 伺服，支持 `--initial-assess-mode {far,midrange}` 与 DOB-CBF-QP 控制。`runway` 使用 `road_center` 裁剪。达到停距并确认损伤后，从伺服结束的实测机位开始扫线。确认完好（`midrange_intact_d0`）即结束。
  - `runway` 将相机设为垂直俯视，偏航设为抵近初始航向减 `90°`。根据姿态补偿后的垂直深度校正至离地 `20 m` 并锁定航高防累积漂移，沿初始航向按里程步进。连续三步中心道面（HSV 低饱和度道面占比）离开画面或深度失去平面支持时停机，最大扫线距离默认 `300 m`。
  - `eave` 沿初始航向观察立面，先从锚点横扫左侧，再直接飞到锚点右侧第一站横扫。用中心条带深度维持距立面的间隔。连续两步深度明显增大或缺失时结束该侧扫线，每侧最大范围默认 `45 m`。
  - 在线飞行与逐帧检测使用起点航向、标量参数、机体里程和机载 RGB-D。屋檐检测依据局部深度趋势并仅从画幅左右外侧裁剪楼外背景（保留屋面中部深破洞）；跑道 `hybrid` 检测结合相机姿态在局部水平公制网格上识别坑裂。录像时通过 `_LiveLineCutoutTracker` 订阅 `FrontCamera/depth_camera` 实时逐帧生成 3D 深度抠图掩膜（屋檐按世界高程上壳封孔抠取屋顶破口、跑道在相机三维空间执行抗倾斜 3D RANSAC 平面拟合 + 边界封口抠取弹坑），按仿真时间戳推送至录像器。飞行结束后，`evaluate_line_coverage_and_damage` 才用 `line_spec` 和 `evaluation_gt` 投影计算覆盖率与损伤区间 IoU。报告同时记录扫线停机原因、累计里程与实测离地高度或左右跨度与锚点深度。
  - 无 `approach` 的基线任务沿配置航线采集，支持 `eave`、`runway` 和 `residential_row`。`--replay-from` 可用既有数据离线重算。

- **双视角录像（`harbor/recorder.py`）**。`1280×400` H.264 MP4 包含 `40 px` 精简顶部状态栏（仅显示任务类型、当前阶段与由 `actual_pose` 实时订阅的飞行高度 `高度 XX.X m`，不显示目标编号、内部消融代号或坐标）以及左右两列 `640×360` 画面（间隔 `2 px`，左上角标 `外部跟随` / `机载视角`）；机载视角仅叠加搜索框、目标准星、任务 2 开口绿色掩膜或任务 3 按帧时间戳精确对齐的 3D 深度受损红色实心抠图掩膜（飞行中实时贴合，零漂移）。

## DOB-CBF-QP 安全视觉伺服滤波器

`src/control/cbf_qp_servo.py` 通过 `--controller cbf_qp` 无侵入接入 `coordination/visual_servo.py`（默认保持 `baseline_p`），将斜俯视抵近与正俯视破口入室统一为严格凸对角 QP（4 轴机体系速度 `[vf, vr, vd, yaw_rate]` + 2 个非负松弛变量）：

- **相机交互矩阵视野屏障（FOV-CBF）**：用 `normalized_fov_jacobian` 直接约束目标归一化坐标不越出安全画幅，避免传统 IBVS 雅可比求逆奇异。
- **RGB-D 障碍屏障与盲区记忆（Depth-CBF + `LocalObstacleMemory`）**：斜视对深度分块取第 5 百分位抑制飞点；穿顶入室通过 `extract_opening_rim_obstacles_body` 提取洞缘与钢檩条点云，并以世界系 NED 短时体素记忆（默认 `6 s` TTL）在洞缘出画后继续维持安全漏斗约束。
- **速度扰动观测器（`VelocityDisturbanceObserver`）**：仅由相邻帧位姿差分速度与一阶预测指令速度残差在线辨识未知风扰（不读风速真值），同步用于前馈抵消与鲁棒 CBF 右端项补偿；支持 `seed()` 跨阶段交接、`hold_dob_hover` 稳停拍照、`run_dob_assisted_vertical_exit` 抗风垂直退出，以及 `NativeWindDriver`（`constant` / `sine` / `step` 风场）。
- **高效求解与门控配套**：对偶 FISTA 求解（精确 Lipschitz 步长 + SLSQP 回退）支持四项模块消融开关、`ApproachCorridor` 进近走廊、窄通道障碍裁剪（上限 12）与滞回脱困，以及基于 `NeighborState` 的互惠机间避碰 CBF。`src/control/capture_quality.py` 输出 `accept / recapture_backstep / reject` 采图门控，`src/control/offline_stress_bench.py` 提供离线动力学压测。

## 多机两阶段协同勘测中心

`src/coordination/` 实现“初查 → VLM 初评 → 按需交接 → 次轮补拍 → VLM 复评”的集中式多机协同架构，各目标独立推进：

- `coordination/store.py`：单文件 SQLite（WAL）维护 6 张状态表，以 `UNIQUE` 约束保证图像回传幂等去重与每目标最多一次复查建单，并将“照片收齐”与“飞机返航”分字段追踪。
- `coordination/vlm.py`：定义 `BaseVLMClient`（含离线单测 `MockVLMClient`），严格传入中性编号（`OBJ-A`）与图像字节以防提示词泄露；输出统一三档分级（`intact` / `minor` / `severe` / `uncertain`）、受损部位列表与结构化二次任务单（真实损伤推理统一由 `153-ryh` 上的 HF/PEFT `Qwen3.5-9B + LoRA` worker 承担）。
- `coordination/center.py` & `evidence.py` & `offline_dispatch_replay.py`：`SurveyCenter` 拒绝覆盖非空目录、按目标隔离 VLM 异常、按 `dispatch_policy`（`always_confirm` / `only_flagged` / 三态 `evidence_gated`）生成交接包，并通过 `fuse_round1_round2` 与采图质量融合统计平衡准确率与并行加速比；`coordination/run_replay.py` 支持 `--stress-test` 模拟乱序、重复与延迟返航。
- `coordination/run_sim_e2e.py` & `video_recorder.py`：两批 6 机（`Scout-1..3`、`Inspect-1..3`，75/90/105 m 分层）端到端仿真桥接与 `--probe-only` 帧率压测，导出 `trajectories.json`（NED/ENU）并仅订阅在飞 3 机的 `Chase` + `FrontCamera` 实时合成 `1920×720` 四区中文态势 H.264 MP4。
- `coordination/visual_servo.py`：采用 **1A 并行巡航 + 串行独占 GPU 伺服**，由 `SharedDinoMatcher` 串联斜俯视（`dino_oblique`）与机库正俯视穿顶（`opening_nadir`）复查机闭环；通过 `recorder.set_front_listener` 与 `set_servo_overlay` 共享前视流、实时叠加匹配与测距信息，并落盘 `servo_logs/<target_id>_servo.json`。

## 单机抵近、洞口入室与离线模板核验（Airport 传统链）

### 单机抵近与屋顶洞口入室

- **部位抵近主线**：`capture/prepare_scene.py`（支持 `--oblique`、`--target-part` 及 `--common-start` 共享起点参考采图）与 `common/start_state.py` 完成模板制备与起点状态校验（位置 `0.35 m`、航向 `0.75°`、速度 `0.08 m/s`、倾角 `1°`）；`control/run_approach.py` 调用 `perception/fingerprint.py` 与 `perception/part_matching.py`（支持 `CroppedPartMatcher` 与 `--thin-roi-refinement` 局部尺度/旋转 NCC 精修）从整机原型进入 `roi_switch_dist_m`（45 m）后切至部位原型，12 m 内锁存近端限速 `0.35 m/s`，连续 3 张独立深度帧达标停机；`evaluation/eval_part_approach.py` 通过相机射线与目标三角面求交完成离线或终端几何验收。
- **屋顶洞口对准与入室**：`capture/collect_opening_views.py` 与 `capture/prepare_opening_handoff.py` 准备俯视/斜视交接起点；`perception/opening_geometry.py` 将透视深度转前向/重力分层并提取保留横梁与无效深度的闭合空隙；`perception/opening_matching.py` 做 32×32 DINO 空间筛选；`control/run_opening_alignment.py`（`--enter`、`--oblique`、`--vertical-entry`）结合 `perception/rgbd_entry.py` 的远层 LK 跟踪与三维刚体配准（`4 m` 位移刷新关键帧、不读 UE 坐标修正），对 `1.25 m` 半宽通道按 `0.25 m` 步长核验 `0.3 m` 安全余量（出画盲区缓存上限 `45 s`）后下降穿顶入室悬停并前向采图，再恢复交接相机俯角；`evaluation/eval_opening_entry.py` 独立核验凸包占位、估计屋面以下深度与室内采图。

### 多目标斜视采集

- `capture/build_target_catalog.py` 依据资产核对记录与俯视图离线构建 `catalog.json`，保存整组投影模板、自遮挡射线掩码与部位掩码，并生成按主体网格严格隔离的外观/类别/实例划分（`splits`）及 SHA-256 指纹。
- `capture/collect_target_pilot.py` 与 `capture/label_target_context.py` 在无无人机场景下以无物理观察相机按协议斜距/方位采样并生成同帧多实例标签；样本通过 `common/patches.py` 以 HDF5（无损 `rgb_png`、float16 `depth_m` 与 uint8 掩码）保存，关键监督掩码定义如下：
  - `assembly_mask`：经实测深度一致性核验后的可见整目标区域（含钢梁、塔台雷达等配套 Actor）。
  - `part_mask`：经实测深度核验后的可见主体部位区域。
  - `valid_mask`：可用监督像素掩码，排除无效深度及网格与实测明显不一致的未知区域。
  - `occluded_mask`：实测距离明显更近的前景遮挡像素。
  - `geometry_mask`：未经实测深度过滤的网格几何投影。
  - `ignored_mask`：训练图准备阶段通过投影包围盒标记的非本分区可见目标与同源复制体，仅在特征提取前按均值色擦除并屏蔽监督（测试图不擦除）。

### 模板条件化定位、多候选核验与分级门控

- **模板条件化粗定位与提案融合**：`training/extract_template_features.py` 提取冻结 `DINOv2 ViT-S/14` `448×448`（`32×32×384`）特征；`perception/template_matcher.py` 经 64 维交叉注意力输出 `64×64` 定位图，由 `training/train_template_matcher.py` 与 `training/train_scene_proposals.py` 训练原目标与按实例平衡的全目标双定位头及折外交叉拟合置信度头，再按固定源内顺序与框 IoU 去重融合。
- **候选裁剪与双模态核验**：`perception/template_verification.py` 与 `training/train_template_verifier.py` 在粗定位连通区原图裁剪上叠加 DINO 互近邻仿射一致性与 SIFT 纹理核验；`perception/multicandidate_verification.py` 复用一次整图 DINO 编码与并发线程池，在 GPU 上完成 DINO/SIFT `topk(2)` 互近邻筛选后提取 44 维特征并由线性接受层对候选打分（含单候选跨模板打分接口 `score_candidate`）。
- **影子/主动接入与分级时序门控**：`run_approach.py` 支持 `--shadow-verifier`（`perception/shadow_verification.py` 后台旁路观察不介入控制）与 `--active-verifier`（`perception/active_verification.py` 以冻结核验框驱动 `CroppedPartMatcher` 局部搜框）。启用 `graded_gating.enabled=true` 时，`perception/graded_gating.py` 串联 `DistanceBinCalibrator`（按观测距离分档 PAVA 校准转换 LLR）、`SpatialTracker`（基于相邻帧相机 `ΔT` 与深度做三维重投影时空跟踪）与 `GradedGate`（远段时空一致限速推进、中距通过 SPRT 上界及同类异网模板 `score_candidate` 相对 logit 裕量确认身份后才允许近段部位交接，触发下界即停机悬停）。
- **免训练几何与视觉骨干对照**：`perception/birdseye_matching.py` 与 `perception/metric_birdseye.py` 按实测深度与相机姿态将斜视 RGB-D 重建为局部正交俯视图并执行 RootSIFT / DINOv2 仿射核验；`evaluation/eval_dino_backbones.py` 与 `eval_dino_matching.py` 在统一步骤统计下横向对比冻结骨干及中心聚合方式。

## 冻结基线评测与课题数据集

- `capture/collect_scene_eval_views.py`：在 UE 5.2 `-game` 无物理模式下完成 104 个冻结目标 R1（远景/道路 125 m 斜俯）+ R2（近景/弹坑 `35/22 m`）同步 RGB-D 采集，输出 `manifest.json`、4 张缩略拼图并支持 `--target-ids` 局部重采。
- `evaluation/eval_frozen_scene_baseline.py`、`eval_rgb_detect_crop_vlm.py`、`run_vlm_5fold_lora.py`、`eval_vlm_3models_4inputs.py`：在 237 服务器上完成 GroundingDINO（6 短语 token-span 严格解码 + 无真值中心门控裁剪）+ SAM3，以及基座 `Qwen3.5-9B-hf`、`12.1 LoRA`、`qwen3.5:27b` 和目标分组零泄露 5 折 LoRA 的 `3 模型 × 4 输入` 统一纯 RGB 评测。
- `training/build_research_dataset.py` & `verify_research_dataset.py`：按哈希传播隔离 07 衍生泄露，从服务器 08+14 构建并校验六类合成课题图像子集，详见 [课题图像数据集](课题图像数据集.md)。

## 可视化与回放

- **ROS2 / RViz（不连 UE 离线回放）**：`visualization/matching.launch.py` 与 `map_view.py` 发布全局占用栅格、碰撞体素与按 `0.25 m` 抽稀的目标 ENU 三角网格（每次刷新先发 `DELETEALL`）；`opening_replay.py` 与 `render_opening_features.py` 回放洞口对准点云及离线重算 DINO/LK 特征；`multi_uav_traj_node.py` 与 `multi_uav_replay.launch.py` 在 `world` ENU 坐标系叠加回放多机协同轨迹。
- **Rerun 多模态回放与实时演示（`airsim` 环境，无需 ROS2）**：
  - `visualization/rerun_replay.py`：提供 `opening`（ENU 点云、轨迹、深度与曲线）、`harbor-entry`（任务 2 单次航迹，连续双视角视频、屋顶点云和高度）与 `compare-harbor`（双组任务 2 对照）离线导出 `.rrd`。`harbor-entry` 用同机单调时钟的逐帧时间对齐远端抵近、屋顶交接、入室和退出四段轨迹。
  - `visualization/rerun_servo_demo.py`：面向实时演示的双视角同步 Rerun 录制器，默认通过 WSL 网关 `172.21.192.1` 连接 UE，采用 `FrontCamera` + `Chase` 双路 `1280×720 @ 15 Hz`、独立 `60 Hz` `.rrd` 写盘线程防阻塞伺服、DINOv2 默认 CUDA 推理、5 Hz 降采样深度可视化、`jpeg_quality=80` 与跨分辨率起点对齐核验，并在结束时输出包含实际帧率、`frame_age_s`、`dino_device_resolved` 与 `address` 的 `demo_summary.json`。

## 文件与坐标约定

- **目录职责**：`data/` 存放可复用模板/地图/采集数据；`debug/` 存放诊断输出；`runs/` 按试验归档过程文件与结果；`reports/` 存放实验索引、方案与归档记录；`weights/` 仅存模型权重；`third_party/` 存放第三方源码。
- **运行产物**：每次运行独立存档，控制入口默认拒绝覆盖非空目录；目录内按需保存输入配置快照、`run.h5`、`poses.json`、`signals.csv` / `signals.jsonl`、`report.json` / `summary.json`、录像、帧索引与阶段日志。
- **坐标系转换**：ProjectAirSim 飞行接口采用 **NED 米**（北、东、下 `(N, E, D)`）；RViz 与 Rerun 三维场景采用 **ENU 米**（东、北、上，转换 `(E, N, -D)`）；UE 导出坐标为 **厘米**，导入时同步完成 `0.01` 缩放与垂直轴符号翻转。
- **HDF5 与包围盒**：运行 HDF5 包含 `pose_ned`、`action_body` 与 `t`（完整姿态见同目录 `poses.json`）；`data/metadata/targets/*.h5` 仅存机场网格推导的有向包围盒，用于离线近似评价，不可替代真实部位表面距离。
- **关联文档**：[使用手册](USAGE.md)（含 [场景配置与切换](USAGE.md#场景配置与切换)）、[实验索引](../reports/EXPERIMENTS.md)、[研究方案](../reports/PLAN.md)、[沿海渔港关卡](沿海渔港关卡.md)、[模型损伤构建与迭代指南](模型损伤构建与迭代指南.md)、[课题图像数据集](课题图像数据集.md)。
