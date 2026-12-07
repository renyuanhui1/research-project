# 机场与海港灾损巡查实验记录

本文只保留**通用口径、数据索引与当前有效里程碑摘要**（按日期倒序），完整历史流水日志均按阶段原样归档于 `reports/experiments/`。运行方式见 [使用手册](../docs/USAGE.md)，系统架构见 [架构说明](../docs/ARCHITECTURE.md)，建模规范见 [模型损伤构建与迭代指南](../docs/模型损伤构建与迭代指南.md)，后续规划见 [研究方案](PLAN.md)。

---

## 通用口径

- **视觉控制**：冻结 DINOv2 ViT-S/14（448 输入、32×32 特征格、softmax 温度 0.005），不训练；速度由图像匹配中心与深度生成。
- **坐标使用边界**：目标坐标仅用于模板准备、起点布置、标签生成与事后评价，不进入在线感知与控制；现有记录不代表无先验坐标下的自主搜索。
- **指标口径**：停车深度 / 参考点距离 / 表面距离分别报告；定位并列报告 3 px 容差与面积归一化距离；独立帧率以 `report.json` / `*-frames.csv` 为准（录像 30 FPS 含重复帧）。
- **成功与限制**：部位抵近以 `arrival_confirmed=true`、入室以 `entered=true` 计成功，预检失败与中断如实保留；失败与未验证边界随每条记录单独标明。

## 常用数据位置

| 内容 | 位置 |
|---|---|
| 场景真值清单（104 目标） | [海港 45](../data/metadata/scene_targets/coastal_harbor.json) · [机场主体 53](../data/metadata/scene_targets/airport.json) · [机场道路 6](../data/metadata/scene_targets/airport_runways.json) |
| 离线控制/协同压测与候选起点 | [runs/offline/](../runs/offline/) |
| 部位抵近 / 入室 / 海港三类闭环 | [runs/approach/](../runs/approach/) · [runs/opening-entry/](../runs/opening-entry/) · [runs/harbor/](../runs/harbor/) |
| 多机协同 / 训练 / 离线评测 | [runs/coordination/](../runs/coordination/) · [runs/training/](../runs/training/) · [runs/evaluation/](../runs/evaluation/) |
| 归档模型资产与阶段对照图 | Windows `D:\模型文件\`（104 目标 FBX + 预览图 + `模型清单.csv` + `演进参考\`） |

## 历史实验归档索引

| 归档文件 | 时间与范围 | 核心内容 |
|---|---|---|
| [2026-12-scene-build.md](experiments/2026-12-scene-build.md) | 2026-12-01 至 12-03 | 双场景建模全过程（初版建库 → 可见性放大 → R1–R6 大修 → 多部位与六条既有道路 → 18 目标精修 → 104 目标审图重定级与 13 目标 D0→D1 均衡化），以及 12/1–12/2 数据集/盲审/LoRA/检测/离线控制详细记录 |
| [2026-11-harbor-vlm.md](experiments/2026-11-harbor-vlm.md) | 2026-11-23 至 11-30（25 节） | 海港关卡构建、三类任务首轮实飞闭环、DOB-CBF-QP 原生气动风场实飞对照、海港留出集评测、VLM 三档与 R1+R2 融合横评 |
| [2026-11-airport.md](experiments/2026-11-airport.md) | 2026-11-10 至 11-21（55 节） | 跨机相机链路、机库洞口对准与入室、飞机部位抵近与 19 目标验收、多目标模板匹配、6 机协同实飞与视觉伺服闭环 |

---

## 2026-12-07 视觉伺服抗延迟与抗邻机漂移优化（Option 2 · Attempt 4 实飞复核）

- **问题根因与零泄露改动**：保持 GDINO、12.1 LoRA 与 `qwen3.5:27b` 完全冻结，对 Attempt 2/3 全部轨迹做去 EMA 互相关与管线排查，定位到两大伺服底层缺陷：① [part_recheck.py](../src/harbor/part_recheck.py) 运行时场景沿用 `FrontCamera` 30 FPS 无压缩 1080p RGB + 360p 深度推流（约 `214 MB/s`），CPU DINOv2（~2 Hz）消费期间单条 TCP/pynng 接收队列持续积压，普通目标延迟约 `1.0–1.5 s`、`Vessel_027` 更是线性恶化至 `2.44 → 7.55 s`（`r = 0.94–0.97`），引发 `1771.5°` 原地转圈直至触底，同时部位阶段窗口滞后、船出窗后海面仍以 `0.45–0.51` 高于 `min_peak=0.22` 假锁；② [visual_servo.py](../src/coordination/visual_servo.py) 原把深度门控与跳变剔除限定在 `df < 45.0` 且一阶段全图无位置门，使 `Aircraft_009` 在 `64 m` 处被后方深灰 F-15 截胡（离线验证首帧 F-22 `0.916` vs F-15 `0.860`）。改动仅触及 [part_recheck.py](../src/harbor/part_recheck.py) 与 [visual_servo.py](../src/coordination/visual_servo.py)：无录像时前视 RGB-D 限至 `5 Hz`（~`35.7 MB/s`）、帧缓存优先取同时间戳最新对并将 DINOv2 移入工作线程、记录 `frame_age_s` / `frame_skew_s`、`ema_alpha_xy` 调至 `0.50`；全量程启用由首帧模板深度封顶的深度门与 `whole_search_radius=0.40`（首帧 `0.50`）位置门并支持细结构门内补采与连续两次失锁放宽；部位阶段搜索窗紧跟当前匹配点，峰值跌破 `max(min_peak, 0.72 * part_peak_ref)` 时悬停并在下帧全图重搜。[离线回放详报](experiments/2026-12-07-servo-anti-drift-offline.md)
- **UE 5.2 双场景 12 目标闭环复飞（Attempt 3 → Attempt 4）**：复用完全一致的 Harbor/Airport 12 目标任务配置、模型与 FBX 评分串行实飞（`12/12` 完成、`0` 碰撞、两场 `FrontCamera` 实测间隔均 `0.200 s`）：
  - **整体指标演进（Attempt 2 → Attempt 3 → Attempt 4）**：校准可见/拍清 **`6/5 → 7/7 → 8/8`（/10）**，Legacy 75° 拍清 **`3 → 4 → 5`（/10）**，原图目检 **`6 clear + 1 partial + 3 not_clear` → `7 clear + 1 partial + 2 not_clear` → `8 clear + 2 partial + 0 not_clear`**（**12/12 全部准确抵近真目标，0 邻机截胡、0 转圈失控**，[目检记录](../runs/flight/20261207-servo-antidrift-closed-loop/manual_closeup_review.json)）。
  - **全员延迟消除**：12 个目标实测中位 `frame_age_s` 全部稳在 **`0.659–0.708 s`**（最大 `0.992–1.393 s`，含 CPU DINOv2 约 `0.45 s` 推理耗时，网络队列积压归零），无一例失控积压。
  - **两大靶点全部修复**：① **`Vessel_027`** 由 `altitude_guard` 改为 `standoff_settled`，停距到 GT 损伤部位 **`17.21 → 5.02 m`**，偏航总量 **`1771.5° → 155.8°`（-91.2%）**，互相关延迟 **`6.63 → 0.94 s`**，损伤样点深度支持 **`4.7% → 56.7%`**（`220 → 3300 px`），终帧正对锯齿状甲板破口，校准/目检双通过；② **`Aircraft_009`** 彻底消除漂向 29 m 外深灰 F-15 的跳锁，偏航总量 **`302.3° → 48.1°`（-84.1%）**，GT 部位距离 **`29.39 → 16.44 m`**，实拍终帧稳停真目标浅灰 F-22（`FF 015`）尾部 `7.60 m` 处（邻机 F-15 留在远方背景），但因直飞左侧视角垂尾遮挡右平尾且冻结的 LoRA/M3 仍判 D0 未切部位，校准未通过、目检 `partial`。
  - **其余 10 目标无回退与客观波动**：10 个已有通过目标的校准拍清全部保持，`Building_112` 新增通过 Legacy 拍清（`no → yes`）；`06-aircraft-b-folded-wing`（`371.8° → 168.2°`）与 `05-aircraft-b-intact`（`329.7° → 155.8°`）偏航总量减半。如实记录局部波动：`Building_071`（`291.1° → 594.7°`，停距误差 `0.08 → 1.68 m`，但深度支持 `88.7%` 双口径通过）、`Vessel_037`（`119.9° → 211.5°`）、`Building_008`（`106.3° → 222.7°`，D0 仍误判为 D2）、`19-tower-7892`（`140.7° → 221.8°`，仍因悬挑视角入画 `57.7%` 记 `partial`）的偏航总量上升，`08-aircraft-b-tail-back` 深度支持 `53.2% → 38.3%`（仍校准拍清）；本轮部位阶段未触发真实失锁重捕获，且尚未在原生阵风与遮挡换位下实飞复测。
- **验证与数据**：全量单元测试 **`323/323` 通过**（新增 8 项抗漂移/重捕获/限流单测），`git diff --check` 零问题，结束时 Windows UE 进程 **`0`**、237 worker **`0`**。[Attempt 4 报告](../runs/flight/20261207-servo-antidrift-closed-loop/report.md) · [汇总 JSON](../runs/flight/20261207-servo-antidrift-closed-loop/summary.json) · [Harbor 拼图](../runs/flight/20261207-servo-antidrift-closed-loop/harbor_closed_loop.jpg) · [Airport 拼图](../runs/flight/20261207-servo-antidrift-closed-loop/airport_closed_loop.jpg) · [进程核验](../runs/flight/20261207-servo-antidrift-closed-loop/ue_process_check.json) · [整合详报](experiments/2026-12-07-lora27b-template-closed-loop.md)

## 2026-12-07 海港密集区 GDINO 中心优先与双档小目标门控优化（Attempt 3 实飞复核）

- **问题根因与零泄露改动**：针对 Attempt 2 海港密集区邻屋截胡（`Building_071`、`Vehicle_092`）与远距小目标落回 `center_fallback`（5/12），在 302 张 UE 实图（196 冻结主体图 + 86 实飞首帧 + 8 远距锁定首帧 + 12 Attempt 2 实飞首帧）离线排查确认三大主因：① 原固定 `35,000 px²` 面积下限过滤掉了 7/12 实飞居中真目标（`12,318–31,583 px²`）；② 仅按置信度 `max` 选框使偏心邻屋压过居中目标；③ 最小裁框半边 `192 px` 对小车（`165×77 px`）外扩 5 倍把后方破屋顶拖进裁图。仅修改 [groundingdino_crop.py](../src/perception/groundingdino_crop.py)（不重训 VLM/检测器、不引入任何 GT/名称先验、不改历史评测脚本）：引入**双档面积门控**（常规 `≥ 35,000 px²`；近中心小目标 `≥ 5,000 px²` 且 `score ≥ 0.25`、`(|dx| ≤ 0.125, |dy| ≤ 0.15)`）、**中心距离与边离加权排序** `crop_candidate_score`（下限 `MIN_RANK_SCORE = 0.08`，偏心邻屋宁可回退也不截胡）及**最小裁框半边收紧至 `112 px` 比例缩放**（保持 `0.65×` 正常外扩）。离线复算 `FROZEN_196`（`181/196, mIoU 0.4153`，0 误选零退化）与 `FAR1205_8`（`8/8` 正中命中）。
- **UE 5.2 双场景 12 目标闭环复飞（Attempt 2 → Attempt 3）**：使用完全相同的 12 目标任务配置串行重飞 Harbor → Airport（`12/12` 完成、`0` 碰撞；Harbor 首轮在 `Vessel_027` 收到 SIGTERM，保留前 4 目标后冷重启 UE 续跑 `Vessel_027` 与 `Building_008`，见 [进程核验](../runs/flight/20261207-gdino-center-priority-closed-loop/ue_process_check.json)）：
  - **GDINO 命中与 R1 定位**：首帧 GDINO 居中真目标命中 **`5/12 → 12/12`（100%）**，邻屋截胡 **`2 → 0`**，首帧 `center_fallback` **`5 → 0`**；10 个受损目标 R1 平均 IoU **`0.226 → 0.345`（+52.7%）**，R1 受损召回 **`6/10 → 8/10`**，叠加 M3 召回 **`6/10 → 9/10`**（`06-aircraft-b-folded-wing` 实现首例实飞 M3 30 m 切换部位）。
  - **终帧取证与原图目检（10 受损目标）**：校准可见 **`6/10 → 7/10`**，校准拍清 **`5/10 → 7/10`**，Legacy 75° 拍清 **`3/10 → 4/10`**，原图目检 **`6 clear + 1 partial + 3 not_clear` → `7 clear + 1 partial + 2 not_clear`**（[目检记录](../runs/flight/20261207-gdino-center-priority-closed-loop/manual_closeup_review.json)）。
  - **核心修复验证**：`Building_071`（IoU `0.000 → 0.682`、停距误差 `37.00 → 0.08 m`）与 `Vehicle_092`（IoU `0.000 → 0.381`、停距误差 `0.30 m`）均彻底摆脱邻屋截胡，由 `not_clear` 升为 **`clear`** 且校准/Legacy 双通过；`06-aircraft-b-folded-wing` 经 M3 切换升为校准拍清；`Vessel_037` 摆脱回退框，虽 R1 IoU 降至 `0.009`（指向右舷紧邻驾驶舱），但 6 m 停距下整船与舱顶破口依然双口径拍清；`05-aircraft-b-intact` 摆脱 `tracking_lost`（误差 `3.66 → 0.22 m`）。
- **如实保留的回退与遗留短板**：① **`Vessel_027` 回退**（校准拍清 `yes → no`，目检 `clear → not_clear`）：其 R1 定位实际更优（IoU `0.402 → 0.465`），但进入 Stage-2 后海面反光引起 DINOv2 匹配在 `cx = -0.72 ~ +0.84` 间摆动，131.4 s 触发 `altitude_guard` 停在 `17.21 m` 外的船底背侧；② **`Aircraft_009` 仍未拍清**：首帧 GDINO 已框中本机，但 LoRA 判 D0 后 Stage-1 整机 DINOv2 漂移到 29 m 外滑行道邻机，导致 M3 落回大框；③ **`Building_008`（D0）仍误报 D1**：复核证实两轮 GDINO 均正中框住 `Building_008` 本身，误报源自 `12.1 LoRA` 对山墙木饰的误读，本轮切部位后 `altitude_guard` 误差放大至 `14.81 m`（0 碰撞）；④ **`19-tower-7892`** 停距误差降至 `0.46 m`、控制室清晰但 8 m 下塔柱出画（入画 `50.6%`），仍为 `partial`。
- **验证与数据**：单元测试 **`315/315` 通过**（新增 4 项 GDINO 中心优先与小框回归测试），`git diff --check` 零问题，结束时 Windows UE 进程 **`0`**、237 worker **`0`**。[Attempt 3 报告](../runs/flight/20261207-gdino-center-priority-closed-loop/report.md) · [汇总 JSON](../runs/flight/20261207-gdino-center-priority-closed-loop/summary.json) · [Harbor 拼图](../runs/flight/20261207-gdino-center-priority-closed-loop/harbor_closed_loop.jpg) · [Airport 拼图](../runs/flight/20261207-gdino-center-priority-closed-loop/airport_closed_loop.jpg) · [整合详报](experiments/2026-12-07-lora27b-template-closed-loop.md)

## 2026-12-07 无新增训练选模板算法（M1+M3）接入与双场景 12 目标闭环实飞

- **目的与环境**：不重训任何 VLM/检测器，将 **M1+M3** 在线选模板链路（[groundingdino_crop.py](../src/perception/groundingdino_crop.py) + 237 持久 worker [damage_template_worker.py](../src/harbor/damage_template_worker.py) + [damage_template_selector.py](../src/harbor/damage_template_selector.py) 串联 `12.1 LoRA` 与 `qwen3.5:27b`）接入 [part_recheck.py](../src/harbor/part_recheck.py)（`--roi-source lora_27b`）与 [visual_servo.py](../src/coordination/visual_servo.py)（`M3` 30 m 中距回调）。Windows UE 5.2（`192.168.31.178`，Harbor → Airport 串行）、WSL CPU DINOv2、`cbf_qp`、静风 `direct`（`-35°` 俯角，78/50 m 起飞，8/6 m 停距，`--vlm none`），全程 `evaluation_gt` 不进入在线选框与控制。[完整实验报告](experiments/2026-12-07-lora27b-template-closed-loop.md) · [汇总页面](../runs/flight/20261207-lora27b-closed-loop-validation/closed_loop_summary.html)
- **Attempt 1 暴露的缺陷与修复（Attempt 2 复飞验证）**：Attempt 1（[归档](../runs/flight/20261207-lora27b-closed-loop-validation/attempt1_pre_settle_fix/report.md)）暴露两处在线缺陷——`precise=False` 导致 R1 相机俯仰角在 `-50.82°` 至 `-17.71°` 剧烈波动（最大误差 `17.29°`、起点偏移 `4.01 m`），以及 GDINO 未命中退回 `center_fallback` 大框时把 Stage-1 伺服拉偏背景。修复为 `lora_27b` 启用 `precise=True` 稳态等待+一次复位重试，并在 `prepare_selected_template` 加入 `_fallback_whole_roi_around_part` 围绕部位框收紧 Stage-1 ROI。Attempt 2 将 R1 俯仰收紧到 `-35.41°~-34.61°`（最大误差 **`0.41°`**、起点最大偏移 **`0.11 m`**），校准 3D 可见由 `4/10` 升至 **`6/10`**，`Building_112` 停距误差从 `18.11 m` 降至 **`0.03 m`**，`center_fallback` 收紧命中的 3 个目标（`Vessel_037`、`Aircraft_017`、`08-aircraft-b-tail-back`）**`3/3` 通过校准并拍清**（`Vessel_037` 伺服耗时由 `150.65 s` 降至 `37.27 s`）。
- **Attempt 2 实飞结果与失败分析**：12/12 目标零重试零碰撞完飞；10 个受损目标校准可见 `6/10`、校准拍清 `5/10`、Legacy `3/10`，**原图目检 `6/10 拍清 + 1/10 部分可辨 + 3/10 未拍清`**（[目检记录](../runs/flight/20261207-lora27b-closed-loop-validation/manual_closeup_review.json)）。在 `6/6` 首帧成功定框部位的目标上两级伺服全部收敛（误差 `0.03–1.76 m`，目检 `5/6 拍清 + 1/6 部分可辨`）。主要失误集中在：**① 海港密集区 GDINO 邻近误选**（`Building_071`、`Vehicle_092` 选中旁侧完好住宅导致 LoRA 判 D0，根因是原 `35,000 px²` 面积下限滤掉居中目标且 `choose_crop` 仅按最高置信度选框；注：事后复核确认 `Building_008` D0 对照的首帧 GDINO 实际正中框住 `Building_008` 本身，其 D0→D1 误报来自 `12.1 LoRA` 而非邻屋截胡）；**② D0 + `center_fallback` 大框背景飘移**（`Aircraft_009` 停在机坪、`05-aircraft-b-intact` 正确判 D0 但大框失跟 `tracking_lost`）；**③ `19-tower-7892` 8 m 近距塔柱出画**（样点入画 `47.4%`，上端控制室破口清晰、目检部分可辨）；M3 触发 4 次均判 `confirmed_d0`。静风闭环外尚未在阵风/遮挡绕飞下复测。
- **验证与数据**：全量单元测试 **`311/311` 通过**，`git diff --check` 零问题，结束时 Windows UE 进程 **`0`**、237 残留 worker **`0`**。[Attempt 2 汇总 JSON](../runs/flight/20261207-lora27b-closed-loop-validation/summary.json) · [Harbor 拼图](../runs/flight/20261207-lora27b-closed-loop-validation/harbor_closed_loop.jpg) · [Airport 拼图](../runs/flight/20261207-lora27b-closed-loop-validation/airport_closed_loop.jpg) · [进程核验](../runs/flight/20261207-lora27b-closed-loop-validation/ue_process_check.json)

## 2026-12-06 无新增 VLM 训练的 40 目标三方案离线模板定位评测

- **目的与环境**：在不重训任何 VLM/检测器、保留全部 80/104 UE 验证目标严格零泄露的前提下，在 40 个分层任务 1 目标（30 受损覆盖全部 5 类 + 10 D0 完好，每目标远/中距 `r1/r2` 共 80 图）上对比纯粹 `qwen3.5:27b` 盲测（`M0`）、`12.1 LoRA` 同视角语义引导 + `27B` 视觉紧框（`M1` 主用 / `M3` 中距）、以及融合外部 `20261008` 完好参考的深度掩膜 `dinov2_vits14`（43,808 patch）异常提示（`M2` / `M3b`）。全程使用无真值 GDINO 裁图，142/142 次 Ollama `27B` 调用全部成功。[离线报告](../runs/offline/20261206-template-3methods-40targets/experiment_20261206.md)
- **结果与选型结论**：`M0` 盲测 Recall `14/30 (46.7%)`、F1 `63.6%`、Mean IoU `0.1758`、`IoU ≥ 0.50: 2/30`；胜出方案 **`M1`** 取得 Recall **`24/30 (80.0%)`**、Spec `8/10`、F1 **`85.7%`**、Mean IoU **`0.3513`**（已检出 `0.4392`）、中心命中 **`21/30 (70.0%)`**、`IoU ≥ 0.50: 12/30`（6 倍于 `M0`）；加入外部 DINOv2 提示框的 `M2` 平均 IoU 反而下降 `-0.0321` 至 `0.3193`（跨实例外观噪声拉偏飞机/船舶框选），予以放弃；远距 `M1` 与中距 `M3`（Recall `23/30`, Mean IoU `0.3328`, 车辆 `0.4863, 6/6`）联合召回达 **`26/30 (86.7%)`**、中心命中 **`24/30 (80.0%)`**，由此确立实飞 `M1 + M3` 架构。
- **数据**：[汇总指标 JSON](../runs/offline/20261206-template-3methods-40targets/results.json) · [12 目标双视角对照图](../runs/offline/20261206-template-3methods-40targets/sheet_compare_12.png) · [交互图表](../runs/offline/20261206-template-3methods-40targets/benchmark_chart.html)

## 2026-12-05 高远斜俯视八目标双臂试飞与 3D 可见性校准

- **目的与环境**。在 Windows UE 5.2 上补飞 Harbor 的 Building_071、Vehicle_092，以及 Airport 的 02-aircraft-a-wing-curl、18-tower-7889。合并先导四个目标，共八个目标、十六趟。沿用无风、DOB-CBF-QP、DINOv2 ViT-S/14 CPU、`--vlm none` 与 −35° 光轴。共用锁定 RGB-D 和整目标框，先存 GPT 的 RGB 盲框和哈希，再做同帧 FBX 差分投影。设置 30 m 阶段切换，船和车停距 6 m，其余 8 m。[实验报告](/home/hui/research-project/runs/flight/20261205-full8-far-2way-comparison/report.md) · [盲标溯源](/home/hui/research-project/runs/flight/20261205-full8-far-2way-comparison/blind_box_provenance.json)
- **方法**。保留 75° 单法向旧判定。校准以移除和新增曲面样点在同帧中的入画比例和逐点深度支持衡量屋顶破口、翻折翼等立体损伤。早期档案显示 Building_071 的完好与实装 FBX 局部尺度不同，比较前配准两者。塔台原起点的网格射线局部深度支持为 2.0%，将共用航向从 −136.051° 调整为 −31.051° 后达到 66.2%。93 m 实采 RGB 能看到柱体剥落，塔台最高飞行高度设为 140 m。[建筑配准](/home/hui/research-project/runs/flight/20261205-full8-far-2way-comparison/building_071_registration.json) · [塔台起点核验](/home/hui/research-project/runs/flight/20261205-full8-far-2way-comparison/tower_start_geometry_check.json)
- **塔台侧面进近重飞**。首飞两臂触发 58.02 m 最低高度护栏，3D 和 GPT 终深分别为 29.25 m、28.22 m，均未切到部位跟踪。离线任务准备给塔台沿柱身巡检设置 5.0 m 道面净空，保留 2.5 m 深度护栏和障碍记忆。两趟复用原有 93.03 m 斜距、87.07 m 航高、−35° 俯角、相对 direct 方位 +105° 的锁定起点，以及同一张首帧 RGB-D 和各臂原 ROI。3D 与 GPT 分别在 29.24 m、27.77 m 切换，在 7.88 m、7.58 m 以 `standoff_settled` 停机，停距误差 0.12 m、0.42 m，耗时 67.79 s、81.22 s，均零碰撞。3D 原图可辨中段剥落和露筋，GPT 原图清楚呈现下段一处剥落与分叉裂缝。两张图均裁切了部分损伤带，目检为部分可辨，旧 75° 和校准 3D 均未通过。[首次护栏归档](/home/hui/research-project/runs/flight/20261205-full8-far-2way-comparison/airport/tower_prev_alt_guard/attempt.json) · [锁定输入校验](/home/hui/research-project/runs/flight/20261205-full8-far-2way-comparison/airport/tower_apron_rerun/locked_inputs_check.log) · [机场拼图](/home/hui/research-project/runs/flight/20261205-full8-far-2way-comparison/airport_full4_2way.jpg)
- **结果**。纳入塔台重飞后，十六趟全部切到部位，十一趟确认停距，五趟停距稳定退出，零碰撞。3D 和 GPT 在旧 75° 规则下均拍清 4/8，校准与原图目检各为 7/8、6/8。八组首帧框 IoU 中位数 0.413。低位试飞的目检拍清分别为 5/8、4/8。低位与高远条件同时改变起点、模板和控制，单项贡献尚未消融。[逐趟数据](/home/hui/research-project/runs/flight/20261205-full8-far-2way-comparison/summary.json) · [目检记录](/home/hui/research-project/runs/flight/20261205-full8-far-2way-comparison/manual_closeup_review.json)
- **复核与中断**。机场 3D 臂首轮在卷翼趟终帧前收到 SIGTERM，归档后用原首帧和配置补飞。塔台 3D 臂重飞首次开飞检查仍有 11.36 m 航高偏差，在抵近伺服前退出。冷启动 Airport 后以原配置通过开飞检查并完成该趟。290 项单测通过，覆盖塔台侧面与屋顶进近的高度下限。最终 Windows UnrealEditor 和 UnrealEditor-Cmd 进程数均为 0。[单测](/home/hui/research-project/runs/flight/20261205-full8-far-2way-comparison/unittest_tower_rerun.log) · [卷翼中断记录](/home/hui/research-project/runs/flight/20261205-full8-far-2way-comparison/airport/3d_geom_interrupted/event.json) · [塔台预检日志](/home/hui/research-project/runs/flight/20261205-full8-far-2way-comparison/airport/tower_apron_rerun/3d_geom_start_unsettled/3d_geom.log) · [进程检查](/home/hui/research-project/runs/flight/20261205-full8-far-2way-comparison/ue_final_process_check.json)

## 2026-12-05 高远斜俯视双模板闭环试飞

- **目的与环境**。比较实时 FBX 网格差投影与 GPT-6.2-Sol 首帧 RGB 盲标。Windows UE 5.2 按 Harbor → Airport 串行，AirSim `192.168.31.178`，DINOv2 ViT-S/14 CPU，DOB-CBF-QP，无风，`--vlm none`。四个目标分别按 50 或 78 m 斜距、−35° 俯角起飞，30 m 切换，停距 6 或 8 m。
- **方法**。每目标锁定一张同步 RGB-D，先存盲框及图像哈希，再将真实 FBX 网格差投影到同一相机和深度。两臂共用整目标框和飞行代码 `513f8d4`。用位姿和 RGB 匹配复核开飞一致性，同一 3D 评分器复算并逐张目检终帧。[实验报告](/home/hui/research-project/runs/flight/20261205-pilot-far-2way-comparison/report.md)
- **结果**。八趟有效飞行全部切到部位，六趟确认停距，两趟 Building_112 停距稳定退出。最大停距误差 0.84 m，零碰撞、零超时。3D 和 GPT 分别目检拍清 4/4、3/4，原 3D 评分各 2/4。楼顶开口两臂可辨，Vessel_037 的 GPT 趟确认停距，折翼 3D 趟拍清，GPT 趟仍有翼根裁切。[数据和位姿](/home/hui/research-project/runs/flight/20261205-pilot-far-2way-comparison/summary.json) · [目检记录](/home/hui/research-project/runs/flight/20261205-pilot-far-2way-comparison/manual_closeup_review.json)
- **复核与中断**。早期 Harbor 预检重采，另一次 JSON 记录错误发生于发出伺服速度之前。Airport `Aircraft_017` GPT 趟遇 SIGTERM，按同配置补飞并保留已完成的折翼趟。284 项单测通过，两场 UE 均关闭，最终编辑器及游戏进程 0。高远起点、爬升和停车调整的单项贡献尚未消融验证。[单测日志](/home/hui/research-project/runs/flight/20261205-pilot-far-2way-comparison/unittest.log) · [UE 进程记录](/home/hui/research-project/runs/flight/20261205-pilot-far-2way-comparison/ue_processes.jsonl)

## 2026-12-05 任务 1 损伤部位模板与两级视觉伺服离线核验

80 个目标的 FBX 配对均齐全。65 个受损目标中 60 个通过双向网格差核验，58 个产出受损部位裁图，15 个完好目标产出主体复核图。重点检查、回退原因、测试日志和后续串行实飞命令见 [离线实验记录](experiments/2026-12-route1-damage-templates.md)。

## 2026-12-04 双场景全量 104 目标三类控制闭环实飞与多工况消融

- **目的与环境**：在冻结双场景（`CoastalHarbor` 45 目标 + `Airport` 53 主体 + 6 机场道路 = **104 目标**，`22 D0 / 36 D1 / 46 D2`）的 Windows UE 5.2（`1920×1080` RGB、`640×360` Depth、`90° FOV`）与 WSL `airsim`（`--vlm none` 纯机载感知与控制，`part_recheck` 使用 `--dino-device cpu`）上完成两层控制验证：**第一层**实现全量 `104/104` 目标三类任务无重复无遗漏闭环覆盖（任务 1 `80`、任务 2 `17`、任务 3 `7`）；**第二层**在代表性分层子集上开展抗风、遮挡主动换位及入室退出对比消融。
- **后端修复与全量分流改造**：
  1. [visual_servo.py](../src/coordination/visual_servo.py)：追踪 `eff_depth_m = min(depth_m, guard_depth_m)` 作为 `final_depth_m`，修复原先前景护栏已触发 `range_confirmed` 时误报单点背景深度的问题。
  2. [indoor_entry.py](../src/harbor/indoor_entry.py)：支持逐目标 `target_interior_alt_ue_m` / `exit_alt_ue_m`、按实际爬升高度计算动态退出超时 `exit_max_s = max(35.0, (exit_alt - interior_alt)/1.4 + 25.0)`，并在缺少人工洞口真值时 `score_breach_measurement` 返回 `None`。
  3. [line_inspection.py](../src/harbor/line_inspection.py) 与 [airport_line_eave_gap.json](../configs/missions/airport_line_eave_gap.json)：增加 `building_spans_m` + `depth_sample_inset_m` 多栋跨空档过滤，新增机载 `--detector hybrid`（道面透视矫正后结合形态学黑帽与深度残差联合检测小尺度坑裂），并支持 `--replay-from` 离线重算。
  4. [part_recheck.py](../src/harbor/part_recheck.py)：将跨点高空过渡提到 `80 m` 并先取消残留动作/悬停，加入 `_needs_sim_reset`（检测相机与机体脱节、落位偏离或深度贴脸后自动 `load_scene + takeoff` 软复位）与 `--dino-device` 设备切换。
  5. [build_full104_missions.py](../src/harbor/build_full104_missions.py)：从三份冻结目标清单与 104 实采 `manifest.json` 唯一分流生成 [full104 配置集](../configs/missions/full104/routing_104.json)（`80 / 17 / 7`，按最长初始斜距与垂直降落高度动态放大 `max_duration_s`：海港 `T1 49 s / T2 56 s`，机场 `T1 65 s / T2 73 s`）。
- **起点几何与顶视预检**：海港 `42/42`、机场 `38/38` 任务 1 直视起点全部一次通过；机场 15 座机库纯 nadir RGB-D 预检按净空阈值 `1.85 m` 准确区分 7 座可通行、3 座受阻（`0.676–1.552 m`）与 5 座 D0 完好机库（`5/5` 均为 `0.000 m`，0 误报）。
- **第一层：全量 104 目标 `DOB-CBF-QP` 闭环汇总（`104/104` 精确匹配、总碰撞 `0`）**：

| 任务类别 | 范围与样本 | 模式与来源 | 碰撞 | 核心闭环结果 |
|---|---|---|---:|---|
| 任务 1：部位抵近 | 海港 `42`（建筑8/船15/车19） | 静风 `cbf_qp` 实飞 | `0` | **`41/42`（97.6%）`range_confirmed`**（收敛均值/中位误差 **`0.400 / 0.360 m`**，全体 `0.647 / 0.365 m`），清拍 `30/42`（`71.43%`），触发软复位 12 次，仅 `Vehicle_075` 无碰撞超时（`17.27 m`） |
| 任务 1：部位抵近 | 机场 `38`（飞机32/塔台6） | 静风 `cbf_qp` 实飞 | `0` | **`37/38`（97.4%）`range_confirmed`**（收敛均值/中位误差 **`0.372 / 0.390 m`**，全体 `0.494 / 0.390 m`），清拍 `26/38`（`68.42%`），仅 `Aircraft_028` 无碰撞超时（`err = 5.03 m`） |
| **任务 1 合计** | **全量 `80/80`** | **全实飞** | **`0`** | **`78/80`（97.5%）精确收敛，收敛停距均值/中位误差 `0.387 / 0.370 m`，可见率 `100%`** |
| 任务 2：破口入室 | 海港 `2` 仓库 + 机场 `15` 机库 | 静风 `cbf_qp` 实飞 | `0` | 海港 `Building_098`（净空 `4.123 m`）入室退出、`095`（`1.675 m`）准确拒飞；机场 **6/7 可通行**入室至 `5.51–5.55 m` 并安全退出，边界 `10-hangar-209`（`1.916 m`）无碰撞超时未降落；`3` 受阻拒飞（`1.369–1.536 m`）；**`5/5` D0 完好机库零误报** |
| 任务 3：檐线巡检 | `Building_100`（`31.9 m` D2） | 机载 `rgbd` 实飞 | `0` | 15 帧，有效覆盖 `100%`，0 漏拍，预测 `[6.5, 20.5] m`，**`IoU = 0.7143`** |
| 任务 3：完好道路 | `RUNWAY-14R-32L` / `ROAD-TAXI-03`（D0） | 机载 `hybrid` 实飞 | `0` | 121 / 113 帧，覆盖 `100%`，0 漏拍，均输出 **`[]`**、**`IoU = 1.0000`**（0 区间误报；`ROAD-TAXI-03` 单帧 18/113 误报被多帧投票完全过滤） |
| 任务 3：受损道路 | `RUNWAY-14L-32R`/`06-24`、`ROAD-TAXI-01`/`02` | 12/04 实飞帧 `hybrid` 回放 | `0` | 覆盖 `100%`，IoU 由纯深度 `0.1607 / 0.0 / 0.0 / 0.0` 提升为 **`0.5761 / 0.8028 / 0.6610 / 0.6944`**（6 条道路均值 **`0.7891`**） |
| 任务 3：跨空档对照 | `AIRPORT-EAVE-GAP`（`204 m` 三栋跨空档） | 机载 `rgbd` 实飞（目录外增补） | `0` | 83 帧，覆盖 `100%`，0 漏拍，预测 `[11.0,27.0],[32.0,46.5],[157.0,171.5],[177.0,192.0] m`，**`IoU = 0.8696`**（离线回放 `0.8768`） |

- **第二层：双场景核心多工况消融汇总（全部 `0` 碰撞）**：

| 消融组 | 工况与样本 | 对照组 `baseline_p` / `preset` | 实验组 `cbf_qp` / `active` | 关键结论 |
|---|---|---|---|---|
| 海港 T1 阵风（H4 vs H5） | 6 目标，`5 m/s` 东风 + `2.5 m/s` 正弦阵风 | 6/6 收敛，均值/中位 `0.423 / 0.385 m`，清拍 `6/6` | 6/6 收敛，均值/中位 **`0.335 / 0.300 m`**，清拍 `5/6` | `cbf_qp` 平均停距误差更低（`-20.8%`）；`Building_071` 停在 `8.45 m` 因严苛遮挡几何口径差未计入清拍 |
| 机场 T1 阵风（A6 vs A7） | 6 目标（4 飞机+2 塔台），同阵风 | 6/6 收敛，均值/中位 `0.530 / 0.395 m`，清拍 `3/6` | 5/6 收敛 + 1 限时（`Survey_Tower_03` 已贴近至 `9.66 m`、`err = 0.02 m`），均值 **`0.445 m`**，清拍 **`4/6`** | 高空强风下 `cbf_qp` 均值停距误差与塔台/机翼拍清率均有改善 |
| 海港 T1 遮挡换位（H6） | 6 目标背面起点，`cbf_qp` + 模板规划 | 预设直飞：清拍 **`0/6（0%）`**，均值误差 `0.442 m` | 主动绕飞：5/6 触发 `reposition_opposite`，清拍 **`5/6（83.3%）`**，均值误差 **`0.320 m`** | 验证无真值坐标条件下主动绕飞可将背面可见性由 `0%` 提升到 `83.3%`（仅对称完好渔船 `Vessel_040` 未换位） |
| 海港 T2 阵风（H7 vs H8） | `Building_098`，`4 m/s` + `2 m/s` 阵风 | 0 碰撞入室退出（43.39 s），对准阶段均值横偏 `0.823 m` | 0 碰撞入室退出（44.52 s），对准阶段均值横偏 **`0.554 m（-32.7%）`**，垂直退出最大横偏 **`0.048 m`** | `DOB + 洞缘 CBF` 显著抑制阵风下穿洞水平偏移并保住退出中心锚定 |
| 机场 T2 阵风（A8 vs A9） | `14-hangar-7894`，`4 m/s` + `2 m/s` 阵风 | 0 碰撞入室至 `5.44 m` 并退出（75.55 s） | 0 碰撞入室至 `5.51 m` 并退出（78.01 s），垂直退出最大横偏 **`0.054 m`** | 在 `42.54 m` 高机库强阵风深降与原路退出中均保持 0 碰撞平稳完成 |

- **失败、边界波动与未验证项（如实保留）**：
  - **已修复的重飞前中断**：初版 H1 在第 10 个目标 `Vehicle_053`（跨距 `558 m`）因 65 m 过渡时间不足斜穿半路屋顶触发 154 次碰撞导致飞控锁死、后 33 个目标全原地超时；引入 `80 m` 高空过渡 + 脱节软复位并干净重飞后彻底消除，新版全量 104 实飞 `0` 碰撞。
  - **全量长尾超时与净空边界**：重飞后任务 1 有 2 例无碰撞超时（`Vehicle_075` 终深 `17.27 m`、`Aircraft_028` 停距误差 `5.03 m`）；机场任务 2 中 `10-hangar-209` 悬停实测 `1.916 m` 刚好跨过 `1.85 m` 阈值后在入室阶段无碰撞超时（`45.47 m` 未入室），且 `17-hangar-7933`（预检 `5.335 m` vs 实飞 `1.536 m`）与 `Survey_Hangar_15`（`0.676 m` vs `9.537 m`）受多段破口与机载悬停姿态倾角差异影响，存在临界测量波动。
  - **任务 3 局部局限**：`ROAD-TAXI-03` 单帧出现 `18/113` 黄色标线短误报，经多帧投票成功过滤为 `0` 区间；`AIRPORT-EAVE-GAP` 完全漏检两条不足 `0.5 m` 的细窄缝（`30.6–30.8 m`、`175.5–175.8 m`）；4 条受损道路 `hybrid` 指标为同日实飞帧的离线重放；全部控制闭环使用 `--vlm none`，未联调在线 VLM 复评。
- **验证与数据**：全套严格单元测试 **`270/270` 通过**，`git diff --check` 通过。核心产物：[全量 104 汇总 JSON](../runs/flight/20261204-full104-control/full104_summary.json) · [分流路由表](../configs/missions/full104/routing_104.json) · [实飞与消融根目录](../runs/flight/20261204-full104-control/)。

## 2026-12-04 冻结 104 目标统一评测（3 模型 × 4 输入纯 RGB）

- **目的与环境**：在 237（RTX PRO 6000 96 GB、`ryh-lora` BF16、`enable_thinking=False, do_sample=False, max_new_tokens=384, repetition_penalty=1.05`）基于更新后的 104 目标冻结采图集（98 个未变主体目标 + 重采后的 6 条 `260–300 m` 机场道路段），在不重训、不融合深度的前提下完成统一 **3 模型 × 4 输入** 纯 RGB 评测（[eval_vlm_3models_4inputs.py](../src/evaluation/eval_vlm_3models_4inputs.py)）。单图输入（`r1_full`、`r2_full`）使用原 `basis` 提示词；双图输入（`both_full`、`both_crop`）将首采与二采两张图在单轮对话内同时送入模型联合定级；无真值裁剪图由六类单短语 GroundingDINO（[eval_rgb_detect_crop_vlm.py](../src/evaluation/eval_rgb_detect_crop_vlm.py)，`t=0.25 -> 0.10` 在 196 张主体图上 Top-1 / Target-matched 均达 **`162/196 = 82.65%`**）中心门控框外扩得到，道路采用固定中心裁剪 `1056×792`。
- **评估口径区分**：`qwen35_9b_base` 与 `qwen35_9b_lora_1201` 为**外部评估（`external`）**；`qwen35_9b_lora_5fold` 为**内部按 `target_id` 分层 5 折零泄露折外评估（`internal_5fold_oof_pre_road_remodel`）**，沿用重模前的固定 `adapter_epoch_2` 权重（[folds.json](../runs/evaluation/20261204-vlm-3models-4inputs/folds.json)），未对新道路段重训。
- **3 模型 × 4 输入全量汇总（全部 12 组 JSON 解析率均为 `100.0%`）**：

| 模型（口径） | 输入模式 | 全 104 三档 Acc（Macro-F1） | 主体 98 三档 Acc（Macro-F1） | 海港 45 / 机场主体 53 / 道路 6 | 二分类受损（Acc / TPR / TNR / FP） |
|---|---|---:|---:|---:|---|
| `Qwen3.5-9B-hf` Base（external） | `r1_full` | 35.58%（33.04%） | 33.67%（31.09%） | 35.56% / 32.08% / 66.67%（4/6） | 52.88% / 40.2% / 100.0% / 0 |
| `Qwen3.5-9B-hf` Base（external） | `r2_full` | 43.27%（43.26%） | 40.82%（40.76%） | 42.22% / 39.62% / 83.33%（5/6） | 67.31% / 63.4% / 81.8% / 4 |
| `Qwen3.5-9B-hf` Base（external） | `both_full` | 50.96%（50.94%） | 48.98%（48.97%） | 55.56% / 43.40% / 83.33%（5/6） | 71.15% / 70.7% / 72.7% / 6 |
| `Qwen3.5-9B-hf` Base（external） | `both_crop` | **54.81%（55.59%）** | **55.10%（55.13%）** | 57.78% / 52.83% / 50.00%（3/6） | **83.65%** / 91.5% / 54.5% / 10 |
| `LoRA 1201`（external） | `r1_full` | 56.73%（51.72%） | 56.12%（50.87%） | 57.78% / 54.72% / 66.67%（4/6） | 75.00% / 78.0% / 63.6% / 8 |
| `LoRA 1201`（external） | `r2_full` | **65.38%（61.53%）** | **63.27%（58.71%）** | 64.44% / 62.26% / **100.00%（6/6）** | 80.77% / 80.5% / 81.8% / 4 |
| `LoRA 1201`（external） | `both_full` | 61.54%（55.80%） | 60.20%（53.94%） | 55.56% / 64.15% / 83.33%（5/6） | 77.88% / 89.0% / 36.4% / 14 |
| `LoRA 1201`（external） | `both_crop` | 58.65%（53.79%） | 58.16%（52.85%） | 60.00% / 56.60% / 66.67%（4/6） | 83.65% / 96.3% / 36.4% / 14 |
| `LoRA 5-fold`（internal OOF） | `r1_full` | 59.62%（59.44%） | 58.16%（57.90%） | 60.00% / 56.60% / 83.33%（5/6） | 82.69% / 87.8% / 63.6% / 8 |
| `LoRA 5-fold`（internal OOF） | `r2_full` | **69.23%（67.04%）** | **68.37%（65.50%）** | **73.33%** / 64.15% / 83.33%（5/6） | 82.69% / 84.1% / 77.3% / 5 |
| `LoRA 5-fold`（internal OOF） | `both_full` | 68.27%（62.98%） | 67.35%（60.09%） | 64.44% / **69.81%** / 83.33%（5/6） | **83.65%** / 97.6% / 31.8% / 15 |
| `LoRA 5-fold`（internal OOF） | `both_crop` | 58.65%（52.85%） | 58.16%（51.31%） | 55.56% / 60.38% / 66.67%（4/6） | 81.73% / 96.3% / 27.3% / 16 |

- **核心结论与差异归因**：
  1. **原生基座从联合双图裁剪获益显著**：`Base` 从单图 `r2_full`（`43.27%`）经 `both_full`（`50.96%`）到 `both_crop`（**`54.81%`**）连续提升 **`+11.54 pp`**。
  2. **仅做单图 SFT 的两个 LoRA 模型均在 `r2_full` 达到峰值、联合双图反而退化**：外部 `LoRA 1201` 峰值 **`65.38%（68/104）`**（新版 6 条道路 **`6/6 = 100%`**），内部 5 折 OOF 峰值 **`69.23%（72/104）`**。两者一输入双图就出现 D0 完好误报激增（`FP` 从 `4/5` 飙升至 `14–16`、`TNR` 跌到 `27.3%–36.4%`），原因是微调样本全为单图，缺少“双图完好负样本”训练，双图并看时更倾向把细微差异或光影判成轻损；例外是 5 折 `both_full` 把飞机认准率从 `17/32` 提到 `22/32`（机场主体 `69.81%`）。
- **验证与未验证边界**：3 份逐样本 CSV（各 416 行）与 3 份真值 JSON 经独立脚本逐行重算，与 `summary.json` 最大偏差 `2.22e-16`（浮点精度极限），237 留存完整 208 张裁剪图，冗余旧评估目录已清理；5 折权重系内部折外口径且未经联合双图或新道路重训。
- **数据**：[统一汇总指标](../runs/evaluation/20261204-vlm-3models-4inputs/summary.json) · [Base 预测](../runs/evaluation/20261204-vlm-3models-4inputs/vlm_qwen35_9b_base.csv) · [LoRA 1201 预测](../runs/evaluation/20261204-vlm-3models-4inputs/vlm_qwen35_9b_lora_1201.csv) · [LoRA 5 折预测](../runs/evaluation/20261204-vlm-3models-4inputs/vlm_qwen35_9b_lora_5fold.csv) · [裁剪与检测明细](../runs/evaluation/20261204-vlm-3models-4inputs/crop_plan.csv) · [检测汇总 CSV](../runs/evaluation/20261204-vlm-3models-4inputs/gdino_6class_single_t025_fb010.csv) · [5 折划分](../runs/evaluation/20261204-vlm-3models-4inputs/folds.json) · [4 张裁剪联系表](../runs/evaluation/20261204-vlm-3models-4inputs/) · [运行日志](../runs/evaluation/20261204-vlm-3models-4inputs/run.log)

## 2026-12-04 冻结双场景 DOB-CBF-QP 抵近控制与 Task 1/2/3 UE 实飞闭环（含 4 条新版道路）

- **目的与环境**：在冻结双场景（`CoastalHarbor` + `Airport`）Windows UE 5.2 独立窗口中，纯机载模式（`--vlm none` / `--detector rgbd`，`192.168.31.178:8989/8990`）完成 **14 项**实飞闭环验证（含 10 项原有主任务与 4 条新版 `260–300 m` 机场道路 Task 3 沿线实飞）；跳过已退役的 `airport_line_runway_*.json`（`current_scene_compatible: false`）。
- **原有 10 项双场景实飞与缺陷修复（10/10 正常退出，0 碰撞）**：
  - **Task 2 屋顶破口测绘与穿顶入室**：静风 `cbf_qp` 下 `Building_098` 测得净空半径 `4.087 m ≥ 1.85 m`，降入室内（`5.90 m`）并垂直原路退出（退出水平偏差 `0.006 m`）；`Building_095` 测得 `1.657 m < 1.85 m` 准确拒飞（`blocked_abort`）。时变横风（`4 m/s + 2 m/s` 阵风）下，`cbf_qp`（`4.226 m`，退出偏差 `0.045 m`）与 `baseline_p`（`4.199 m`）均 0 碰撞完成 `Building_098` 入室与退出。
  - **Task 1 指定部位抵近抗风（`Vessel_037`、`Building_071`，`5 m/s + 2.5 m/s` 阵风）**：`baseline_p` 与 `cbf_qp` 拍清率均为 **`2/2`**、0 碰撞；实际到部位距离相近（`Vessel_037`：`7.142 m` vs 基线 `6.777 m`，且 `cbf_qp` 侧风横偏更小 `0.350 m` vs `0.531 m`；`Building_071`：`10.265 m` vs `10.262 m`），`cbf_qp` 表观停距误差偏大（`6.24 / 4.83 m`）系终帧取样深度点落至目标后方背景（`12.74 / 13.83 m`）所致。
  - **Task 3 原 5 条建筑/机库沿线 RGB-D 巡检（`100%` 覆盖、0 漏拍、0 碰撞）**：海港完好对照 `Building_107` **`IoU = 1.0000`**（0 误报）、机场原机库 13 **`IoU = 0.9597`**（起终点误差 `0.50 / 2.00 m`）、海港 `Building_100` `IoU = 0.7059`、机场 80 m 长檐 `IoU = 0.6303`；机场 204 m 跨空档长檐 `IoU = 0.2308`（配置沿用 `surface_mode="eave"` 未切至空档过滤模式，导致 12/14 m 栋间空档误触发）。
  - **实飞暴露并修复的 2 处代码缺陷**：① [capture_quality.py](../src/control/capture_quality.py) 先将 `float16` 深度转 `float32` 再算分位数；② [visual_servo.py](../src/coordination/visual_servo.py) 与 [part_recheck.py](../src/harbor/part_recheck.py) 等待 `hold_dob_hover["final_pulse"]` 完成后再断开连接；回归断言已补入 [test_cbf_qp_servo.py](../tests/test_cbf_qp_servo.py)。
- **新增 4 条新版机场道路 Task 3 沿线实飞（`20 m` 正俯视、`2.5 m/s`、`2.5 m` 采样、纯 RGB-D `residual_thresh_m=0.10`）**：

| 道路配置 | 目标与长度 | 帧数 / 耗时 | 碰撞 / 有效覆盖率 / 漏拍 | 预测损伤区间（m） | 区间 IoU |
|---|---|---|---|---|---:|
| [runway_d2](../configs/missions/airport_road_runway_d2.json) | `RUNWAY-14L-32R` D2（300 m） | 121 帧 / 350.91 s | 0 / **100%** / 0 | 26–32.5、62–67.5、124.5–137.5、161–172.5、205–207.5、238.5–243、262.5–266（7/8 坑） | `0.1607` |
| [runway_d1](../configs/missions/airport_road_runway_d1.json) | `RUNWAY-06-24` D1（300 m） | 121 帧 / 278.16 s | 0 / **100%** / 0 | `[]` | `0.0` |
| [taxi_d2](../configs/missions/airport_road_taxi_d2.json) | `ROAD-TAXI-01` D2（260 m） | 105 帧 / 306.93 s | 0 / **100%** / 0 | `[]` | `0.0` |
| [taxi_d1](../configs/missions/airport_road_taxi_d1.json) | `ROAD-TAXI-02` D1（280 m） | 113 帧 / 329.20 s | 0 / **100%** / 0 | `[]` | `0.0` |

  - **道路巡检分析**：4 条道路共实飞 `1,140 m`（`460` 帧），全部 `0` 碰撞、`100%` 有效覆盖、`0` 漏拍；目检 4 张巡检拼接图，全部弹坑均完整落入画面中央。`runway_d2` 检出 7/8 个大坑（真值将坑间平面裂纹合并为整段 `1.93–294.74 m`，而纯深度只响应立体坑体，故 IoU 为 `0.1607`）；其余 3 条因等比缩放（`scale = 0.55 / 0.44 / 0.20`）把坑体垂直高差同时缩至约 `0.10 m` 以下，在 `20 m` 航高下未触发纯深度残差阈值。
- **验证与未验证边界**：14 项实飞目录与巡检拼图均经目视及字段核查，Windows 0 残留 UE 进程。全程使用 `--vlm none`，未联调在线 VLM 复评，且小尺度路面坑裂的视觉+深度混合巡检尚待接入 RGB 视觉检测。
- **数据**：[14 项实飞总表](../runs/flight/20261204-frozen-dual-scene-control/flight_summary.json) · [实飞目录](../runs/flight/20261204-frozen-dual-scene-control/)

## 2026-12-04 机场 6 条道路 260–300 m 重构与冻结 104 目标 UE 实采

- **UE 开机冒烟与 6 道路巡检段重构**：`CoastalHarbor`（`Building_071` 实测 `19.36 m`）与 `Airport`（`02-aircraft-a-wing-curl` 实测 `57.19 m`）独立窗口冒烟均 0 缺失资产/贴图报错（[smoke_summary.json](../runs/smoke/20261204-ue-smoke/smoke_summary.json)）。随后在不修改 `Airport.umap` 与其余 98 个主体目标的前提下，复用既有 `legacy_crater_with_radiating_branch_cracks` 坑裂结构在原位重导覆盖 `AirportRepair20261203/Roads02/RoadDamage_*`，将 6 条道路收拢为 `260–300 m` 巡检段（[airport_runways.json](../data/metadata/scene_targets/airport_runways.json)）：`RUNWAY-14L-32R`（D2, 300 m, 8 坑, `10.60%`）、`RUNWAY-06-24`（D1, 300 m, 2 坑, `0.71%`）、`RUNWAY-14R-32L`（D0, 300 m, 0 坑）、`ROAD-TAXI-01`（D2, 260 m, 7 坑, `9.56%`）、`ROAD-TAXI-02`（D1, 280 m, 2 坑, `0.54%`）、`ROAD-TAXI-03`（D0, 280 m, 0 坑）。同步新建 4 份道路任务配置并统一机场 24 架飞机 `target_id` 为 `Aircraft_009～032`（原 ID 留存于 `legacy_target_id`）。
- **冻结 104 目标实采（[collect_scene_eval_views.py](../src/capture/collect_scene_eval_views.py)）**：采用 `non-physics` 相机采集 104 目标 × R1/R2 共 **208 组同步 RGB-D**（1920×1080 RGB + 640×360 Depth），脚本支持 `--target-ids` 指定目标重采；6 条新版道路以 R1 `125 m` 斜俯拍覆盖整段密集/稀疏对比、R2 对准最近弹坑近拍（跑道 `35 m` / 滑行道 `22 m`），目检全部更新照片与拼图清晰无遮挡。
- **数据**：[实采清单（208 对）](../runs/captures/20261204-frozen104-airsim/manifest.json) · [机场 R1 拼图](../runs/captures/20261204-frozen104-airsim/contact_sheet_airport_r1.jpg) · [机场 R2 拼图](../runs/captures/20261204-frozen104-airsim/contact_sheet_airport_r2.jpg) · [海港 R1 拼图](../runs/captures/20261204-frozen104-airsim/contact_sheet_harbor_r1.jpg) · [海港 R2 拼图](../runs/captures/20261204-frozen104-airsim/contact_sheet_harbor_r2.jpg)

## 2026-12-03 双场景 104 目标外观冻结、重定级与模型归档

- **目的与环境**：完成双场景（`CoastalHarbor` + `Airport`）损伤可见性提升、既有 6 条完整跑道/滑行道落地、全量 104 目标统一视觉重定级（方案 B，11 项 D1→D2）及 13 个闲置 D0→D1 均衡化改造。Windows UE 5.2、Blender 5.0.1、WSL `airsim` Python。
- **最终冻结分布（共 104 目标，受损占比 78.8%，D1:D2 ≈ 1:1.28）**：

| 场景 | 类别 | D0 | D1 | D2 | 小计 | 地图保存 SHA-256（前 12 位） |
|---|---|---:|---:|---:|---:|---|
| 海港 | 建筑 / 船只 / 车辆 | 4 / 2 / 2 | 5 / 6 / 5 | 9 / 5 / 7 | **45**（8 / 16 / 21） | `ff49aa585b56` |
| 机场 | 飞机 / 机库 / 塔台 | 5 / 5 / 2 | 11 / 5 / 2 | 16 / 5 / 2 | **53**（12 / 18 / 23） | `96c240044a3a` |
| 机场 | 道路（3 跑道 + 3 滑行道） | 2 | 2 | 2 | **6**（2 / 2 / 2） | 同上 |
| **合计** | **全部** | **22** | **36** | **46** | **104** | — |

- **关键结果与验证**：
  - 港口 9 个补充目标并入正式目录，18 目标俯视精修与 13 目标 D0→D1 改造均完成近景 / 30 m / 45 m 俯视目检与冷重开验证；`Building_098` 保留约 `6.5 × 6.3 m` Task-2 入口（169 点静态粗检无阻挡），`Building_095` 保持受阻对照。
  - 11 对仓库/Windows 侧清单与配置逐字节一致；全套单测 **263 / 263 通过（14.848 s，0 警告）**，`git diff --check` 通过。
  - 全部 104 目标的完好源 FBX、当前实装 FBX、预览图及 6 阶段演进参考已独立归档至 `D:\模型文件\`（341 文件，1.61 GiB），并清理历史临时目录释放约 27 GB。
- **未验证边界**：均为静态外观与编辑器 RGB 验收，尚未在新地图上执行新一轮 ProjectAirSim 实飞、RGB-D 实测、物理碰撞通行或在线 VLM 评测；部分 FBX 存在退化切线警告（RGB 渲染无贴图丢失）；`Vessel_026` 在 30 m 俯视线索偏弱，依赖近距局部复查。

## 2026-12-02 抵近控制、多机协同与任务 1/3 离线升级

- **目的与环境**：补齐强横风抗扰、窄通道避障、多机互惠避碰、采图质量门控与双场景任务 1/3 后端；WSL `airsim`（Python 3.10.20 / NumPy / SciPy），0 新增依赖。
- **核心离线结果**：
  - **强横风狭长目标**（18 m/s 横风 + 阵风）：最大横向漂移 **`25.038 m → 1.348 m`**（稳态 `0.165 m`），最小中线余量 `-0.904 m → +0.018 m`（0 越线），QP 中位耗时 `0.086 ms`。
  - **窄通道绕障**（2.70 m 双墙 + 迎面柱体 + 盲区）：由柱前死锁改进为 **154 步 0 碰撞通过**（最小墙距 `0.615 m`、最小柱距 `0.470 m`），QP 中位 `0.547 ms`。
  - **多机共享空域避碰**（安全半径 `3.50 m`）：2 / 4 / 6 机并行全部 0 碰撞到达，最小机间距离 **`3.515 / 3.609 / 3.590 m`**。
  - **17 目标三态调度与质量门控回放**：拦截穿模与裁边后，准确率 `64.71% → 70.59%`、平衡准确率 **`61.36% → 69.70%`**（TNR `50.00% → 66.67%`），6 机并行估算加速比 `5.28×`。
  - **候选起点**：动态生成 61 组 `pending` 候选起点（海港 21 + 机场 40），隔离 5 座 D0 完好机库作外部对照。
- **未验证边界**：为离线简化动力学与冻结快照结果，真实多旋翼气动耦合、RGB-D 噪点与多机异步延迟待 UE 实飞验证。
- **数据**：[离线压测](../runs/offline/20261202-control-coord-upgrade/control_stress_bench.json) · [调度回放](../runs/offline/20261202-control-coord-upgrade/dispatch_replay.json) · [候选起点](../runs/offline/20261202-control-coord-upgrade/candidate_starts/summary.json)

## 2026-12-02 服务器 237 六类 GroundingDINO 微调与 SAM3 联调

- **目的与环境**：在 237（RTX PRO 6000 96 GB）基于无泄露六类子集（`train 1,259 / val 90 / test 90`）微调 `grounding-dino-tiny`（`airplane / ship / building / hangar / control tower / vehicle`），并与 SAM3 联调掩膜分割。
- **90 张无泄露合成测试集对比**：

| 模型 | 命中率 | 漏检 | 平均 IoU | IoU ≥ 0.5 |
|---|---:|---:|---:|---:|
| 原版 `grounding-dino-tiny` | 67/90（74.4%） | 0 | 0.9526 | 87/90（96.7%） |
| 新六类 `best`（Epoch 8） | **90/90（100.0%）** | **0** | **0.9834** | **89/90（98.9%）** |
| 新六类 `final`（Epoch 20） | 89/90（98.9%） | 0 | 0.9824 | 89/90（98.9%） |

- **联调与边界**：SAM3 6 类代表样本 **6/6 通过**（mask-box IoU 均 `0.97+`）；旧 14 类权重查实存在 72/90 图像与 30/30 场景组泄露，不作公平对比。当前仅代表同分布合成测试集，真实 UE 实拍泛化待下一阶段评测。产物位于 237 `/data/ryh2025/local/detection/`。

## 2026-12-01 08+14 六类子集构建、盲审与 Qwen3.5-9B LoRA 基线

- **数据集与盲审**：在 237 构建严格零泄露的六类 08+14 子集 **1,439 张**（`train 1,259 / val 90 / test 90`，D0/D1/D2 = 485/475/479，递归剔除已知 07 溯源 19 张）；324 张盲审与旧标签一致率 **94.8%（307/324）**，分歧集中在 08 批外翼局部损旧标偏重。
- **Qwen3.5-9B LoRA（`20261201_scene_subset_basis_e1/adapter_best_a`，1 epoch）同卷对比**：
  - **90 张合成验证集**：基座 **71/90（78.9%，Macro-F1 0.7816）** → 新 LoRA **86/90（95.6%，Macro-F1 0.9555）**（净增 +16.7 pp）。
  - **24 张旧版 UE 编辑器截图探针**：基座 **8/24** → 旧 08 LoRA **12/24** → 新 LoRA **14/24**（海港 2/12 → 7/12 改善明显，但旧版受损飞机 4 张全漏检，完好误报 1/5）。
- **未验证边界**：上述 UE 探针基于旧版外观与单张截图，冻结后的 104 目标新场景表现待实采后正式评测。
- **数据**：[子集摘要](../runs/datasets/20261201_scene_subset/summary.json) · [盲审统计](../runs/datasets/20261201_scene_subset/direct_review/summary.json) · [训练日志](../runs/training/20261201-scene-subset-basis/console.log) · [24 图三组对比](../runs/evaluation/20261201-ue-scene-screenshot-probe/three_way_summary.json)
