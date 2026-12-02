# 2026-12-02 抵近控制、多机并行协同与双场景任务 3 后端离线升级与验证报告

> **独立增量草稿说明**：本报告独立存放于 `reports/drafts/`，遵循并行防冲突红线，未改动 `reports/EXPERIMENTS.md`、`docs/ARCHITECTURE.md`、`reports/PLAN.md`、`src/scene_build/` 及主工作区任何文件，后续由统一合并窗口汇总。

---

## 1. 任务目标与三阶段多模型协作摘要

本轮工作在独立 git worktree（`/home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899`，分支 `t3/offline-control-coordination-upgrade`）完成课题第四部分（单机抵近控制核心缺口）、第三部分（多机共享空域避碰与三态证据调度/融合闭环）及双场景任务 1/3 统一后端与离线候选起点生成的升级与验证。

### 三阶段协作过程
1. **前置只读冻结**：将主工作区两处只读数据（`data/metadata/scene_targets/*.json` 与 `runs/evaluation/20261130-r1r2-fusion-probe/*.json`）完整冻结拷贝至 `runs/offline/20261202-control-coord-upgrade/snapshots/`，并记录 8 个文件的 SHA-256 清单（[SNAPSHOT_SHA256.json](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/runs/offline/20261202-control-coord-upgrade/SNAPSHOT_SHA256.json)）。
2. **阶段 1（方案评审与定稿）**：
   - 先由 `77code / Claude Opus 5.5 (high)` 进行只读源码与原型验证，随后按用户止损指令中断并回收其关键技术发现（确认原控制器在迎面柱体场景 405 步死锁、核实 `coastal_harbor.json` 快照不含 `Building_112`、核实机场 `Survey_Hangar_10..14` 共 5 座 D0 完好机库）；
   - 由 `Antigravity / Gemini 4 Neon (high)` 接手补全源码/快照核对并完成阶段 1 定稿（确立 `src/control` ← `src/coordination` ← `src/harbor` 严格单向分层、DOB 初期预热抑漂与进近走廊/防越中线 CBF、窄通道软松弛与滞回切向脱困、通用采图质量门控、分布式互惠机间避碰 CBF、`evidence_gated` 三态调度与质量门控融合、`line_inspection` 三模式通用化与海港 4 条沿线草稿、`part_recheck` 双场景兼容及动态 `pending` 候选起点生成）。
3. **阶段 2（后端编码与离线测试实现 —— `Codex / gpt-6.2-sol (high)`）**：
   - 严格按阶段 1 定稿完成全部后端代码、4 条海港沿线配置草稿、3 个离线复现/生成脚本及 21 项新增单元测试；
   - 实现无新增外部依赖、无循环依赖、100% 向后兼容既有单机接口与历史调用。
4. **阶段 3（独立核验与报告交付 —— `Antigravity / Gemini 4 Neon (high)`）**：
   - 独立审计 `git status`、AST 跨包导入依赖、8 份冻结快照 SHA-256 及 4 个历史缺失资产用例逐字未改；
   - 审查并顺手修复一处小问题：为新建的 CLI 脚本 `src/control/offline_stress_bench.py` 与 `src/coordination/offline_dispatch_replay.py` 补充标准 `src/` 路径引导，使直接执行 `python src/...` 与 `PYTHONPATH=src python -m ...` 均开箱即用；
   - 亲自重跑全部 3 个离线基准/回放/起点脚本与全量单元测试，逐项核对真实数值并撰写本报告。

---

## 2. 改动与交付清单

| 分层 | 文件 | 改动摘要 |
|---|---|---|
| 控制层 (`src/control`) | [capture_quality.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/control/capture_quality.py)（新建） | 离线/在线通用采图质量门控 `evaluate_capture_quality`（穿模过近深度/前景过近占比/有效深度占比/目标与部位裁边/像素跨度/视角），输出 `accept / recapture_backstep / reject` 与原因码及建议后退距离 |
| 控制层 (`src/control`) | [cbf_qp_servo.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/control/cbf_qp_servo.py)、[__init__.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/control/__init__.py) | DOB 初期自适应增益预热与阵风加速、`ApproachCorridor` 进近走廊与防越中线 CBF、窄通道障碍行裁剪（上限 12）+ 滞回切向脱困防死锁、分布式互惠机间避碰 CBF (`NeighborState`)；不传新参数时与历史单机行为逐值一致 |
| 控制层 (`src/control`) | [offline_stress_bench.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/control/offline_stress_bench.py)（新建） | 18 m/s 强横风狭长目标、窄通道盲区+侧风+迎面柱体、2 机对向交叉、4/6 机并行抵近+侧风离线闭环压测脚本 |
| 协调层 (`src/coordination`) | [evidence.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/coordination/evidence.py)（新建）、[center.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/coordination/center.py) | 新增 `evidence_gated` 三态派发（`confirmed_damaged` / `insufficient_evidence` / `ruled_out`）、`fuse_round1_round2` 质量门控融合及 `compute_dispatch_metrics`（平衡准确率、部位命中率、平均派飞次数、并行加速比）；完全保留 `only_flagged` / `always_confirm` |
| 协调层 (`src/coordination`) | [visual_servo.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/coordination/visual_servo.py)、[run_replay.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/coordination/run_replay.py)、[run_sim_e2e.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/coordination/run_sim_e2e.py)、[vlm.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/coordination/vlm.py) | 收紧近景最小安全停距护栏与低分位前景深度保护，透传新 CBF 参数，在采图与回放链路挂载 `capture_quality` 与 `evidence_gated` 支持 |
| 协调层 (`src/coordination`) | [offline_dispatch_replay.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/coordination/offline_dispatch_replay.py)（新建） | 17 目标冻结快照经真实 `SurveyCenter` 端到端离线回放对比脚本 |
| 巡检层 (`src/harbor`) | [line_inspection.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/harbor/line_inspection.py) | 支持 `surface_mode` ∈ `{"eave", "runway", "residential_row"}`：VLM 提示词自动切换；`"runway"` 引入 Theil-Sen 稳健线性去趋势残差检测弹坑/剥落；`"residential_row"` 支持屋间空档过滤防误报；海港两份旧配置默认 `"eave"` 100% 兼容 |
| 巡检层 (`src/harbor`) | [part_recheck.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/harbor/part_recheck.py) | 解除海港硬编码：支持 `CoastalHarbor` / `Airport` 场景名推断与双场景 VLM 提示词切换、通用 `_load_runtime_scene`（保留 `_load_harbor_runtime_scene` 别名）、采图质量门控挂接 |
| 巡检层 (`src/harbor`) | [generate_candidate_starts.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/src/harbor/generate_candidate_starts.py)（新建） | 只读扫描 `scene_targets/*.json` 中全部 `task_setup == "pending"` 目标生成正面/背面候选起点草稿，明确隔离机场 5 座 D0 完好机库 |
| 任务配置 (`configs/missions`) | 4 份新建海港沿线配置草稿 | [Building_100 (D2)](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/configs/missions/coastal_harbor_line_d2_warehouse_100.json)、[Building_101 (D2)](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/configs/missions/coastal_harbor_line_d2_warehouse_101.json)、[Building_107 (D0 对照)](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/configs/missions/coastal_harbor_line_intact_warehouse_107.json)、[Building_008 成排住宅草稿](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/configs/missions/coastal_harbor_line_residential_row_draft.json) |
| 单元测试 (`tests`) | [test_cbf_qp_servo.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/tests/test_cbf_qp_servo.py)、[test_coordination.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/tests/test_coordination.py)、[test_harbor_line_inspection.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/tests/test_harbor_line_inspection.py)、[test_harbor_part_recheck.py](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/tests/test_harbor_part_recheck.py) | 新增 21 项单元测试覆盖上述全部功能与边界条件 |

---

## 3. 离线动力学压力测试定量对比

环境：`/home/hui/miniconda3/envs/airsim/bin/python`（Python 3.10.20、NumPy 2.2.6、SciPy 1.15.3），步长 $\Delta t = 0.1\text{ s}$，一阶速度响应时间常数 $\tau = 0.22\text{ s}$。完整原始输出见 [control_stress_bench.json](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/runs/offline/20261202-control-coord-upgrade/control_stress_bench.json)。

| 场景 | 关键安全与收敛指标 | 步数 / 状态 | 物理碰撞 / 越界步 | 单步 QP 中位耗时 | 单步 QP P95 耗时 | 不可行次数 |
|---|---|---|---:|---:|---:|---:|
| **强横风狭长目标（基线）**<br>18 m/s 纯横风 + 2 m/s 阶跃 + 1.6 m/s 正弦阵风 | 最小高度 `4.150 m`；最小中线余量 **`-0.904 m`**（越线）；最大横偏 **`25.038 m`**；终点误差 `25.038 m` | 280 步 / 发散漂移 | 越中线 | 0.061 ms | 0.091 ms | 0 |
| **强横风狭长目标（升级）**<br>DOB 预热 + Approach Corridor + 防越中线 CBF | 最小高度 `4.150 m`（≥ 3.5 m 下限）；最小中线余量 **`+0.018 m`**（0 越线）；最大横偏 **`1.348 m`**；稳态最大横偏 **`0.165 m`**；终点误差 **`0.145 m`** | 280 步 / 稳定收敛 | **0 越线** | **0.086 ms** | 0.345 ms | 0 |
| **窄通道绕障（无切向脱困）**<br>2.70 m 双墙 + 迎面柱体 + 侧风 | 停死在柱体前（$x=4.54\text{ m}$）；最小墙距 `1.156 m`；最小柱距 `0.324 m`；最多 24 条障碍约束 | 405 步 / **死锁未通过** | 0 碰撞 | 0.789 ms | 1.611 ms | 0 |
| **窄通道绕障（升级）**<br>软松弛 + 滞回切向脱困 + 12 行裁剪 + 盲区记忆 | 含 **28 步近柱盲区**仍顺利通过；最小墙距 **`0.615 m`**；最小柱距 **`0.470 m`**（> 0.18 m 碰撞半径，略入 0.52 m 软缓冲）；最多 12 条障碍约束 | **154 步 / 通过** | **0 碰撞** | **0.547 ms** | 0.738 ms | 0 |
| **2 机对向交叉**（安全半径 3.50 m） | 全程连续插值最小机间距离 **`3.515 m`**；终点最大误差 `0.224 m` | 156 步 / 全部到达 | **0 越界** | **0.307 ms** | 0.455 ms | 0 |
| **4 机并行抵近相邻目标 + 侧风**（3.50 m） | 全程连续插值最小机间距离 **`3.609 m`**；终点最大误差 `0.227 m` | 118 步 / 全部到达 | **0 越界** | **0.109 ms** | 0.360 ms | 0 |
| **6 机并行抵近相邻目标 + 侧风**（3.50 m） | 全程连续插值最小机间距离 **`3.590 m`**；终点最大误差 `0.235 m` | 118 步 / 全部到达 | **0 越界** | **0.131 ms** | 0.408 ms | 0 |

- **实时性验收**：全部升级场景单步 QP 中位耗时为 **0.086–0.547 ms**（均远低于 `< 1.5 ms` 门槛），P95 耗时 **0.345–0.738 ms**，0 次不可行。
- **单机历史兼容**：不传新参数时，80 步历史单机轨迹与 `HEAD` 版本逐值一致（见 [verification.log](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/runs/offline/20261202-control-coord-upgrade/verification.log)）。

---

## 4. 17 目标三态调度与质量门控离线回放对比

基于冻结快照 `snapshots/20261130-r1r2-fusion-probe/{manifest,vlm_probs,summary}.json`（12 海港 + 5 机场，共 17 个目标：11 受损、6 完好），端到端通过真实 `SurveyCenter` 执行回放。完整逐目标记录见 [dispatch_replay.json](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/runs/offline/20261202-control-coord-upgrade/dispatch_replay.json)。

| 策略 | R2 派发数 | 平均派飞次数 | 原始准确率 / 平衡准确率 (TPR / TNR) | 质量门控后准确率 / 平衡准确率 (TPR / TNR) | 部位命中率 | 1 / 4 / 6 机并行加速比 |
|---|---:|---:|---|---|---|---:|
| `only_flagged` | 7 / 17 (41.2%) | 1.412 | 58.82% / 64.39% (45.45% / 83.33%) | 58.82% / 64.39% (45.45% / 83.33%) | N/A（分母=0） | 1.00 / 3.52 / 4.65× |
| `always_confirm` | 17 / 17 (100.0%) | 2.000 | 64.71% / 61.36% (72.73% / 50.00%) | **70.59% / 69.70%** (72.73% / 66.67%) | N/A（分母=0） | 1.00 / 3.66 / 5.28× |
| `evidence_gated` | 17 / 17 (100.0%) | 2.000 | 64.71% / 61.36% (72.73% / 50.00%) | **70.59% / 69.70%** (72.73% / 66.67%) | N/A（分母=0） | 1.00 / 3.66 / 5.28× |

### 关键结果剖析（客观透明，杜绝数据泄漏）
1. **为什么 `evidence_gated` 在本 17 目标快照上派发了 17/17？**
   - 冻结快照 `manifest.json` 仅包含场景与类别，**不包含首轮观测距离、像素跨度与视角元数据**。按安全优先原则，`classify_round1_evidence` 在缺少充分清晰度几何证明时保守归为 `insufficient_evidence`（触发原因 `missing_geometry_evidence`），不盲目放行漏检；一旦在线接入真实首轮几何元数据（`distance_m <= 15m`、`target_span_px >= 100px`、`view_angle_deg <= 65°`、无遮挡），明确完好目标即可判为 `ruled_out` 免派 R2（已在 `tests/test_coordination.py` 中通过独立单测验证）。
2. **质量门控的明确效果（对照原始组 vs 门控组）**：
   - `only_flagged` 未派发 `OBJ-E` 与 `Building_112` 的 R2，故对 `only_flagged` 无变化；但该策略漏检 6/11 个受损目标（TPR 仅 45.45%）；
   - 在 `always_confirm` 与 `evidence_gated` 下，门控组显式标注并输入三条已知 R2 采图异常（非暗箱标签，已在 JSON 中完整记录来源）：
     - `OBJ-E`（合成极近深度 `1.2 m`）：触发 `reject` (`hard_clip_too_close`) → 拒绝穿模 R2，执行 `fallback_to_r1_reject_r2_clip`，由误报 `confirmed` 恢复为正确 `ruled_out`，TNR 从 50.00% 提升至 **66.67%**，平衡准确率由 61.36% 提升至 **69.70%**；
     - `Building_112`（`clipped_hint=True`）：触发 `recapture_backstep` (`target_border_clipped`) → 执行 `recapture_required`，终评转为 `still_uncertain`（在指标中保守计错 `abstentions=1`，提示必须后退复拍）；
     - `Vessel_035`（`clipped_hint=True`）：触发 `recapture_backstep` (`target_border_clipped`) → 执行 `recapture_preserve_r1_damage`，保留 R1 受损告警并建议后退复拍。
3. **口径说明**：
   - `part_hit_rate`：冻结 `vlm_probs.json` 仅含自由文本 `basis` 而无结构化部位匹配字段，故分母为 `0`、输出 `null`（N/A）；结构化部位命中率计算已在单元测试中单独验证。
   - `parallel_speedup`：基于冻结快照中真实逐目标 VLM 推理耗时按 R1/R2 两批次队列调度估算，不含实际 UE 飞行时长。

---

## 5. 双场景任务 3 沿线草稿与半自动候选起点汇总

1. **海港 4 条复用现成建筑新沿线配置草稿**（全部基于冻结 `coastal_harbor.json` 真实建筑坐标，经合成几何投影单测验证有效覆盖率 100%）：
   - `coastal_harbor_line_d2_warehouse_100.json`：`Building_100`（D2 重损仓库，屋面 12 跨连续损 6 跨，`surface_mode: "eave"`）
   - `coastal_harbor_line_d2_warehouse_101.json`：`Building_101`（D2 重损仓库，屋面 12 跨连续损 5 跨，`surface_mode: "eave"`）
   - `coastal_harbor_line_intact_warehouse_107.json`：`Building_107`（D0 相邻完好仓库阴性对照，`damage_intervals_m: []`，`surface_mode: "eave"`）
   - `coastal_harbor_line_residential_row_draft.json`：`Building_008`（`village_house`，`surface_mode: "residential_row"`，`draft_status: "pending_ue_row_verification"`；注：当前 `coastal_harbor.json` 中仅收录 1 栋 `village_house`，暂以该栋作为模板原型，待 UE 场景补齐连排风损住宅后替换起止点即可）
2. **动态 `pending` 候选起点生成结果**（[summary.json](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/runs/offline/20261202-control-coord-upgrade/candidate_starts/summary.json)）：
   - 从冻结快照动态扫描共生成 **61 个 `pending` 目标**（海港 **21** 个 + 机场 **40** 个；主区表较早期 55 个已新增 6 个，脚本未写死数量）：
     - [coastal_harbor_pending_starts.json](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/runs/offline/20261202-control-coord-upgrade/candidate_starts/coastal_harbor_pending_starts.json)
     - [airport_pending_starts.json](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/runs/offline/20261202-control-coord-upgrade/candidate_starts/airport_pending_starts.json)
   - **机场 5 座 D0 完好机库严格隔离**：`Survey_Hangar_10`–`Survey_Hangar_14` 均标记 `sample_role: "external_intact_control_no_breach_reject_probe"`、`include_as_breach_positive: false`、`expected_entry_decision: "reject_no_opening"`，绝不混入穿洞正样本（`breach_positive_targets` 仅含 `Survey_Hangar_15`）。

---

## 6. 单元测试与合规审计结果

- **测试命令**：`/home/hui/miniconda3/envs/airsim/bin/python -W error::RuntimeWarning -m unittest discover -s tests -v`
- **全量发现**：共 **230 项**（209 既有 + 21 新增），**0 条 RuntimeWarning**：
  - **通过：226 / 226**（全部 205 项可离线运行的既有单测 + 全部 21 项本轮新增单测 100% 通过，见 [unittest_available.log](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/runs/offline/20261202-control-coord-upgrade/unittest_available.log)）；
  - **独立 worktree 缺失历史资产失败：4 项**（均为既有历史测试，源码经 AST 核对与 `HEAD` 逐字一致，未作任何修改，完整记录见 [unittest.log](file:///home/hui/.t3/worktrees/research-project/t3-bc5fa92f-f52dae617e5da899/runs/offline/20261202-control-coord-upgrade/unittest.log)）：
    1. `tests/test_coordination.py::test_real_manifest_mock_replay_stress`（缺 `data/templates/airport_targets_20261116/...`）
    2. `tests/test_project.py::test_airport_run_pose_and_metadata`（缺 `runs/approach/close4-1793954736186/run.h5`）
    3. `tests/test_project.py::test_occupancy_images_and_axes`（缺 `data/maps/airport_scene/grids/summary.json`）
    4. `tests/test_project.py::test_profile_assets_and_scene`（缺 `.gitignore` 忽略的历史模板文件）
- **合规审计**：
  - 8 份冻结快照 SHA-256 校验：`all_match = True`；
  - 红线禁止目录越界检查：`0` 违规；
  - 跨包单向分层检查（`control` ← `coordination` ← `harbor`）：`0` 违规、`0` 循环依赖；
  - 新增外部依赖：`0`。

---

## 7. 明确未验证边界与待 UE 实飞复验清单

本轮所有验证结论均为**离线简化动力学仿真、合成深度测试与历史冻结数据回放**结果，以下项目必须在 Windows UE 场景与 ProjectAirSim 在线联调落地后进行实飞复验：
1. **气动强横风实飞复验**：离线采用一阶速度惯性模型 + 14% 气流地速漂移系数，尚未在 UE / ProjectAirSim 真实多旋翼动力学下复测 18 m/s 强横风 `Vessel_037` 完整抵近（含实时 DINOv2 跟踪抖动与风中姿态倾角耦合）；
2. **窄通道与多机实飞**：真实深度图边缘噪点/天空空洞、异步相机帧率以及多机 AirSim 联机通信延迟下的机间避碰与窄通道绕障待实飞验证；
3. **三态调度在线几何联动与真实复拍闭环**：离线 17 目标快照无 R1 几何字段且无复拍 R2 图像，需在实飞中验证 `ruled_out` 免派节省率、真实深度触发 `recapture_backstep` 后的后退复拍闭环以及真实飞行耗时下的多机并行加速比；
4. **沿线草稿与 61 候选起点 UE 核验**：4 条海港沿线配置草稿的精确檐线/轴向/受损跨区间、住宅连排坐标，以及 61 个候选起点的实际遮挡、朝向与周边障碍净空，需在 UE 场景落地后通过 `verify-starts` 批量拍起点图核验微调。
