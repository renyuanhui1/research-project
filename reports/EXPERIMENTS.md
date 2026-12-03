# 机场与海港灾损巡查实验记录

本文记录各试验的关键配置、结果和限制。完整逐帧数据、日志、权重与配置快照保留在对应本地实验目录。Git 同步渔港目标表、观察位和关键测量摘要。运行方式见[使用手册](../docs/USAGE.md)，控制与数据流见[架构说明](../docs/ARCHITECTURE.md)，待执行的双场景试验见[研究方案](PLAN.md)。

11 月 16 日的 19 项分阶段验收和 11 月 17 日的 1,920 组 RGB-D 采集均使用 WSL 网关。11 月 18 日的收帧和飞行结果按实际连接地址分别统计，见[当日汇总](experiments/2026-11-airport.md#2026-11-18-相机链路与巡检验证)。[分阶段结果](../runs/approach/20261116-coarse-to-fine/summary.json) · [采集报告](../data/captures/airport_targets/20261117-multitarget/report.json)

## 通用口径

- **视觉控制**：冻结DINOv2 ViT-S/14，448输入、32×32特征格、softmax温度0.005，不训练；统计帧只用于计算标准化均值和方差。速度由图像匹配中心与深度生成。
- **坐标准备不计为视觉闭环**：按已知坐标采集模板、布置起点和转场。目标坐标只用于准备和事后评价，无人机位姿另用于高度、范围等独立保护。全部记录都不能证明未知目标坐标下的自主搜索能力。
- **距离分别报告**：停车滤波深度、到参考点、到整机最近表面、到所选部位表面的距离互不替代；深度阈值确认只说明测距满足停车条件。
- **定位指标**：3像素容差与面积归一化距离并列报告。归一化距离为有符号像素距离除以掩码等效半径√(面积/π)，同时给出峰值落在掩码内的比例；3像素容差对大掩码偏宽松。
- **帧率**：录像按30FPS编码并含重复帧，实际独立帧率以`report.json`和`*-frames.csv`为准。
- **热力图**：红色为相似度或softmax相对权重的显示，绿色十字为滤波后的控制中心；两者都不是分割掩膜或校准置信度，见[热力图说明](../docs/USAGE.md#匹配热力图的显示与解读)。
- **成功计数**：部位抵近以`arrival_confirmed=true`、入室以`entered=true`计为完成；预检失败和中断目录保留实际状态，不计为成功。运行目录中各文件的含义见[运行文件](../docs/USAGE.md#运行文件)。
- **起飞接口**：多次准备中`takeoff`（个别为`move`）返回False，每次都由实际爬升与位姿检查确认后继续；原始返回值保留在各`prepare.log`，原因未查明，下文不再逐次重复。
- **收尾状态**：在线试验结束时无人机悬停、客户端断开，未降落或解除电机，另有说明的除外。
- **共同限制**：已有闭环飞行来自静态 UE 机场开发场景。海港记录覆盖场景检查、视口测量与预设机位取图。各试验的重复次数、留出情况及通道验证范围见对应记录。

## 数据位置

| 内容 | 位置 |
|---|---|
| 部位抵近试验 | [runs/approach/](../runs/approach/) |
| 洞口匹配、对准与入室 | [runs/opening-validation/](../runs/opening-validation/)、[runs/opening-alignment/](../runs/opening-alignment/)、[runs/opening-entry/](../runs/opening-entry/)、[runs/indoor/](../runs/indoor/) |
| 离线评价、复验与多目标全场景评估 | [runs/evaluation/](../runs/evaluation/)、[runs/validation/](../runs/validation/) |
| 模型训练与跨骨干迁移实验 | [runs/training/](../runs/training/)、[runs/transfer/](../runs/transfer/) |
| 多机协同调度与端到端仿真 | [runs/coordination/](../runs/coordination/) |
| 沿海渔港场景构建与三类巡检闭环 | [runs/scenes/](../runs/scenes/)、[runs/harbor/](../runs/harbor/) |
| 资产核对、建库、采集索引与 RViz 审阅 | [runs/inspection/](../runs/inspection/)、[runs/catalog/](../runs/catalog/)、[runs/capture/](../runs/capture/)、[runs/visualization/](../runs/visualization/) |
| 采集素材与开发视图 | [data/captures/](../data/captures/) |
| 模板与统计帧 | [data/templates/airport_7890/](../data/templates/airport_7890/)、[data/templates/airport_7888/](../data/templates/airport_7888/)、[data/templates/airport_targets_20261116/](../data/templates/airport_targets_20261116/)、[data/templates/coastal_harbor_pilot/](../data/templates/coastal_harbor_pilot/) |
| 飞机网格、目标库与占用图 | [data/maps/airport_scene/](../data/maps/airport_scene/)、[data/maps/airport_targets_20261116/](../data/maps/airport_targets_20261116/) |
| 相机帧率（含720p、1080p、采集间隔）与网络诊断 | [debug/camera/](../debug/camera/)、[debug/network/](../debug/network/) |
| 航点飞行 | [runs/waypoint/](../runs/waypoint/) |
| 海港目标与观察位 | [海港目标与观察位](../data/metadata/coastal_harbor/) |
| 离线控制/协同压测与候选起点 | [runs/offline/](../runs/offline/) |

包围盒评价读取`data/metadata/targets/`，表面距离使用机场三角面；占用图上的距离不能代替部位的真实距离。`debug/`在`.gitignore`内，不经Git同步。

## 历史实验归档索引

> 2026 年 11 月共 80 节历史实验记录已原样拆分为两份按阶段归档的文档，本主文件仅保留通用口径、数据位置、阶段速查索引与 2026 年 12 月最新记录（按日期倒序）。

| 归档文件 | 时间与范围 | 核心里程碑与常用直达锚点 |
|---|---|---|
| [2026-11-airport.md](experiments/2026-11-airport.md) | 2026-11-10 至 11-21（55 节） | 跨机器仿真与相机链路（[11-18 汇总](experiments/2026-11-airport.md#2026-11-18-相机链路与巡检验证)）、机库洞口对准与斜/俯视入室、飞机 A/B 部位抵近与 19 目标分阶段验收、多目标模板匹配与分级门控（[11-19 全目标地图](experiments/2026-11-airport.md#2026-11-19-机场全目标网格地图与回放审阅) / [11-20 P2.6 联机](experiments/2026-11-airport.md#2026-11-20-p26-联机闭环采集-191)）、以及两批 6 机多机协同实飞与视觉伺服闭环（[11-21 1A 闭环验收](experiments/2026-11-airport.md#2026-11-21-1a-视觉伺服闭环完整验收v3对齐-6-m-停机标准33-零回退收敛)） |
| [2026-11-harbor-vlm.md](experiments/2026-11-harbor-vlm.md) | 2026-11-23 至 11-30（25 节） | 沿海渔港灾后关卡构建与渲染修复、[11-25 三类任务首轮实飞闭环](experiments/2026-11-harbor-vlm.md#2026-11-25-沿海渔港三类任务首轮实飞闭环验证)、[11-27/30 DOB-CBF-QP 原生气动风场实飞对照](experiments/2026-11-harbor-vlm.md#2026-11-30-dob-cbf-qp-抗风闭环收尾与时变阵风-ue5-实飞对照)、[11-30 海港留出集正式评测](experiments/2026-11-harbor-vlm.md#2026-11-30-沿海渔港留出集正式评测冻结代码-2d44e8f任务-1-跨类别-9-目标--任务-3-跨双栋-66-m-长沿线)、以及 VLM 三档口径统一 / 4B·9B·27B / LoRA 与 R1+R2 融合离线横评（[11-30 融合对比](experiments/2026-11-harbor-vlm.md#2026-11-30-极简二分类探针237-已有微调-9b-lora-横评与-r1r2-融合对比)） |

## 2026-12-03 双场景 104 目标全量审图与统一重定级（方案 B）

**目的、环境与方法**：对冻结的双场景 104 个目标（海港 45、机场主体 53、机场道路 6）进行只读近景与俯视（≥30 m）全量拍摄与统一视觉复核，解决部分大范围缺口或核心舱室毁坏目标仍挂 D1 的问题。只读拍摄使用 Windows UE 5.2 临时相机脚本，不保存地图（两图保存 SHA 均未变化）；由 GPT-6.2（`gpt-6.2-sol high`）逐张复核全部 13 张拼图后输出初审报告，再由主控助手复看拼图给出梯度平衡复核意见，经用户拍板按**方案 B**落地 11 项 `D1 → D2` 升级（不改动 UE 场景与模型）。[全量拼图目录](/mnt/d/research-staging/regrade-atlas-20261203/sheets/) · [GPT-6.2 评审报告](/mnt/d/research-staging/regrade-atlas-20261203/REGRADE_PROPOSAL.md)

**结果与验证**：
- 升级 11 项 `D1 → D2`：海港 6 项（`Building_098`、`Building_112`、`Vessel_037`、`Vehicle_002`、`Vehicle_017`、`Vehicle_039`），机场 5 项（`07-aircraft-b-collapsed-cockpit`、`Local_mig_29_D1`、`Local_su_57_D1`、`Local_f_35_D1`、`Local_f_22_D1`）；原定级分别记录在 `grade_before_regrading_20261203`（本地飞机另保留 `geometry_grade_before_reclassification: "D1"`）。
- 更新后分布（D0 / D1 / D2）：海港 **16 / 8 / 21**（45），机场主体 **17 / 13 / 23**（53），机场道路 **2 / 2 / 2**（6），双场景合计 **35 / 23 / 46**（104）。
- 仓库清单（[coastal_harbor.json](../data/metadata/scene_targets/coastal_harbor.json)、[airport.json](../data/metadata/scene_targets/airport.json)）与 Windows `SourceArt/.../ResearchRoster/targets.json` 逐字节同步一致。

**边界与未验证项**：两条 D0 道路仅核查了采样区（`RUNWAY-14R-32L` 局部有飞机遮挡），未做全长逐段实拍；`Vessel_026` 在 30 m 俯视线索偏弱，实飞依赖近距局部复查确认；本次仅为静态标签与清单定级，未执行新一轮实飞或 VLM 评测。

## 2026-12-03 六条既有道路：恢复旧洞并增加炸裂裂缝

**目的、环境与方法**：按用户确认的道路口径，利用3条既有完整跑道与3条连续滑行道路段，D0/D1/D2各2条，不扩场、不新铺路、不移动建筑和飞机。Windows UE5.2、Blender5.0.1、WSL2；复用R6旧洞实际网格、UV、顶点色及材质，按路宽缩放，增加渐细分叉裂缝。恢复14块原地面，上一版17个整跑道/外围替换Actor隐藏禁碰撞；4个旧短线损伤Actor保留但隐藏。新增6父标记、4坑裂Actor，全场7981 Actor。上一版大平底坑虽保存并通过有限射线检查，但外观被否定，不作为最终成果。

**结果与验证**：23个旧式洞分布于4条受损道路；18张1920×1080近景/30米/45米试装图已审阅、全帧解码。指定机场地图已保存，独立重开确认6父目标、4坑裂模型、53原主体和本次地面状态保持；仓库与Windows三份机场清单一致。全套262项测试16.639秒通过，`git diff --check`通过。[实际图](</mnt/d/research-staging/harbor-repair-20261203/road-delivery02/results/captures/>) · [冷验](</mnt/d/research-staging/harbor-repair-20261203/road-delivery02/results/verify.json>) · [测试日志](</mnt/d/research-staging/harbor-repair-20261203/road-delivery02/logs/repo-suite-final.log>) · [地图备份](</mnt/d/research-staging/harbor-repair-20261203/road-delivery02/backup/Airport-before-six-roads.umap>)。清单为 `data/metadata/scene_targets/airport_runways.json`；旧三条短跑道mission仍是历史GT，未编造新飞行真值。

**失败与边界**：Blender新增颜色层后旧UV引用失效导致内存崩溃，改为重新获取属性引用后四模型均正常生成；连续旧工程读取也改为单份提取、干净进程生成。UE中文回执默认GBK读写失败，统一UTF-8后重验，未重复应用地图。执行前观测到地图较上次清单发生外部保存，原因未确认；备份并在该最新地图基础上操作。旧洞是隆起边缘围住相对低洼底面，不是地下开挖；近景低模棱面、浅色坑沿和风格化裂缝仍明显，小坑45米较弱。截图不是保存后重拍，助手审图不等于用户认可；未做新RGB-D、实飞或工程损伤验证。

## 2026-12-03 多部位飞机与港口建筑/船只正式交付

**目的与环境**：解决机翼损伤重复、缺少解体目标、建筑重复屋顶洞及船损不明显。Windows UE 5.2、Blender 5.0.1、WSL2与既有airsim Python，无新增依赖。飞机7架覆盖机头、座舱、中机身、发动机、尾部及F-16/MiG-29两种解体；港口6建筑、8船采用立面缺损、雨棚下垂、屋架连片坍落、舷墙缺失、驾驶区压折和上舱压溃等不同模式。保留原Actor身份、变换、D0及通道仓库，目录分为正式36与补充9。

**方法与结果**：独立模型冷验后，UE试装拍摄飞机35图、港口56图（1920×1080、水平FOV75°），完整恢复场景，再按助手审图接受的7/14对象备份并保存正式地图；独立新UE进程冷重开快照完全相等。两批图片均已全帧解码。机场命名空间 `/Game/AirportRepair20261203/Delivery02`，港口 `/Game/HarborRepair20261203/Delivery03`。机场保存图SHA `7425a6172f25e4b390ef31d27f7263602035d91294f5d5ae5a62be5743db42e7`；港口 `7f06ba3960236be895d685d46ae43300f174cfd8c49fb999247d6666a9cd09a5`。仓库/Windows清单同步，旧几何与R6证据留在历史字段。首轮内部材质槽后缀失败及港口材质面索引失败已修复后重新验证；未覆盖原资产。[飞机保存/冷验](</mnt/d/research-staging/harbor-repair-20261203/airport-delivery02/results/>) · [港口保存/冷验](</mnt/d/research-staging/harbor-repair-20261203/harbor-delivery03/results/>) · [飞机备份](</mnt/d/research-staging/harbor-repair-20261203/airport-delivery02/backup/Airport.umap>) · [港口备份](</mnt/d/research-staging/harbor-repair-20261203/harbor-delivery03/backup/CoastalHarbor.umap>)。

**验证与边界**：两批发布后全套258项测试16.030秒通过；随后新增旧沿线配置运行前拒绝测试，该文件8项通过。此处图片来自试装，保存后以冷重开快照核同，不称保存后重拍。助手视觉接受不是用户人工认可；小船、局部座舱/发动机等远景或非受损侧仍有遮挡和辨识限制。解体内部为合成概念构件，不是机型工程重建、爆炸仿真、RGB-D或实飞认证。[全套日志](</mnt/d/research-staging/harbor-repair-20261203/harbor-delivery03/logs/repo-suite-after-aircraft-harbor.log>)。

## 2026-12-03 机场多部位与解体早期样例（拒收，后续已返修交付）

**目的、环境与方法**：针对受损飞机集中在机翼、缺少解体目标的反馈，从既有完好F-35/A-10/F-16源制作机头D1、单侧发动机舱D1、后机身解体D2三种候选；不是所有部位已覆盖。Windows Blender 5.0.1、UE 5.2、WSL2，保持原点、UV、原贴图和槽名，不改10架D0或正式飞机数量。源文件与局部材质/截面先只读量测。解体采用两侧配对的非平面断口、沿实际边界内折的有限蒙皮厚度、开口加强框和不等长纵梁；尾段旋转后放到名义地面。内部为合成概念构件，不宣称真实机型内部结构或爆炸物理仿真。[源量测](</mnt/d/research-staging/harbor-repair-20261203/results/aircraft-source-probe.json>)。

**失败与修正**：首版F-35线性下压将原本高于0.55米的机头蒙皮压进0.50米以下保护区，反向有限表面差233.631毫米，未导入UE。诊断长行stdout与stderr交错还导致外层JSON摘要解析失败；原日志保留，不把它当模型根因。改为高度渐消且保底压缩，第二版F-35及A-10通过；F-16新增纵梁伸入 `x>-4.75m` 前机身保护区，反向偏差60.876毫米，独立定位点确认材质为Repair_Metal，不是原蒙皮。第三版只缩短解体内构件，前两候选blend/FBX逐字节复用第二版。完整三项冷验通过，双向最大0.182/0.145/0.154毫米；原0.2毫米阈值和保护区域均未放宽，BVH超限点以float64点到完整对侧三角面复核。[首版失败](</mnt/d/research-staging/harbor-repair-20261203/airport-samples01/logs/verify-samples.log>) · [第二版失败](</mnt/d/research-staging/harbor-repair-20261203/airport-samples02/logs/verify-samples.log>) · [纵梁定位](</mnt/d/research-staging/harbor-repair-20261203/airport-samples02/results/fracture-outlier-probe.json>) · [第三版冷验](</mnt/d/research-staging/harbor-repair-20261203/airport-samples03/results/cold-model-verification.json>)。

**实际UE试装**：第三版manifest `29cace48c8129f2d099ce3e9e39605bb344599466bce6818083264e49a5c07bc`，新资产仅导入 `/Game/AirportRepair20261203/Samples03`。import/capture run `0625bfceb1744eaeb88d0bed9af019dc` / `d85759a5eab74526a3e0d6d6362ae264` 均完成并匹配独立回执；原Actor在内存临时替换，near/30米/45米/反侧/俯视/特写共36张1920×1080、FOV75度图，之后完整场景快照恢复，地图未保存。36图整帧解码、逐SHA及18组前后同机位核对通过；4977个既有Content包指纹未变，机场地图前后均为 `da0aab1751f75a2e70c7dda5052b26fdee5471e588dbe0343895450e9621e7fc`。[导入回执](</mnt/d/research-staging/harbor-repair-20261203/airport-samples03/results/ue-import-launcher.json>) · [拍摄回执](</mnt/d/research-staging/harbor-repair-20261203/airport-samples03/results/ue-capture-launcher.json>) · [图片完整性](</mnt/d/research-staging/harbor-repair-20261203/airport-samples03/results/image-integrity.json>) · [实际图](</mnt/d/research-staging/harbor-repair-20261203/airport-samples03/results/captures/>)。

**外观审阅与拒收**：实现助手逐张查看36张原图、对照全部18组后拒绝本批正式应用，用户未认可。before是正式R6受损网格，candidate是从同机型D0重新制作的另一种受损方案，不是保留旧机翼损伤后继续叠加，不能把前后差异解释为损伤单调加重。F-35近景可见机头破口，但座舱前缘出现新增折皱，30/45米证据偏弱；源glass范围 `x=3.111–6.033m` 与生成器 `x>=5.7m` 选区重叠，且没有按材质排除，冷验只保护 `x<5.35m` 或低位，不能支持冻结manifest中“cockpit retained”的描述。冻结模型/manifest不追改，以本审阅记录纠正结论。A-10后侧破口里新增弧带过于规则、像外伸的板件，机头侧近景受遮挡，30/45米证据弱。F-16分离尾段在30/45米可辨，但断面仍偏环形切割、尾段过完整，简单内构件未形成自然撕裂过渡；实际碰撞接地、承载与净空未验证。三项均需返修，不因技术通过降低外观门槛。[逐项审阅与修正要求](</mnt/d/research-staging/harbor-repair-20261203/airport-samples03/results/visual-review.json>)。后续机头候选需独立保护座舱面片，发动机内部需收进原壳体，解体需保留清晰分离轮廓并重做两侧撕裂层次。

**收尾复核**：新增审图记录与本批manifest、capture run、图片完整性文件及全部36张原图SHA逐项绑定通过；重新读取两张正式地图指纹，机场与目录版港口均保持预期值。机场清单与试装前冻结输入逐字节一致，港口仓库/Windows两份清单一致，36条目标和历史R6外观字段仍等于目录整理前输入。外观元数据6项测试重新运行，0.009秒全部通过，`git diff --check`通过；没有重跑UE/Blender或全套258项测试，前述全套结果仍指目录同步阶段。[最终样例审计](</mnt/d/research-staging/harbor-repair-20261203/airport-samples03/results/final-sample-audit.json>)。

**当前边界与完整跑道草案**：正式机场仍53主体/7954 Actor、外观R6，三候选未写入地图；飞机全部部位多样化和解体真实感尚未完成，没有实际RGB-D、实飞或物理损伤验证，未修改机场真值/mission。当前MAIN/HELDOUT/INTACT只是沿线区域；旧9362点地面采样主要集中在一条跑道窄带，不能用作全场完整跑道选址证明。新增完整跑道数量、边界、布局与整条分级尚未应用。[整跑道草案](</mnt/d/research-staging/harbor-repair-20261203/results/runway-whole-target-proposal.json>) 建议6条、D0/D1/D2各2条，优先核实并复用原两条；坑洞/裂缝作为父跑道的内部证据，不增加目标数。草案不等于用户布局批准，具体长度、落位及数值分级门槛待全场量测后冻结，不能用原平地上的隆起圈冒充地下凹坑。

## 2026-12-03 港口目标目录整理与未通过的返修样例

**目的与环境**：回应用户对目录用途不清、船损不显著及建筑重复屋顶开洞的反馈。Windows UE 5.2、Blender 5.0.1、WSL2，沿用既有模型/UV/材质与airsim Python，无新依赖、不下载资产。目录整理与外观返修分开，保留主体身份、变换、完好对照及通道控制仓库095/098。

**目录保存与冷重开**：旧“36目标评测”下36对象改为“正式评测目标”；原同级建筑6、船1、车2共9对象改为“补充采集目标”，并非删除或复制对象。45个folder差异之外，全场1641个Actor的身份、label、tags、变换、网格、材质与碰撞快照不变。先备份地图，save run `05d206105e3e41d4b39a4028f4fdf00b`，再新进程冷重开run `85e5fd55d5d644d198f9a3e1537cd624`，完整快照相等；4967个既有Content包除指定港口map外哈希未变。旧图 `803ded85e7218b063fc07113eebb93fb8cc8a5250bbb454838253560a811dc25`，当前目录图 `146d5878266666c0e55876bdede3d3dd11a1c0654755b8662841ee1281701a09`。仓库与Windows正式清单同步当前map，历史R6外观证据保留旧hash，目标记录本身不变。[保存回执](</mnt/d/research-staging/harbor-repair-20261203/revision02/results/ue-folders-launcher.json>) · [冷重开](</mnt/d/research-staging/harbor-repair-20261203/revision02/results/ue-verify_folders.json>) · [目录差异](</mnt/d/research-staging/harbor-repair-20261203/revision02/results/folders-plan.json>) · [地图备份](</mnt/d/research-staging/harbor-repair-20261203/revision02/results/CoastalHarbor-before-folders.umap>)。

**样例方法与技术失败**：制作鱼市071、快艇026、小舱船034三个独立候选，保留原点、UV与原材质槽；保护高度分别5.95/0.90/1.72米以下有限采样表面，误差门槛仍0.2毫米。首次冷验在factory reset后引用已删除bpy Mesh，改为独立Python坐标/索引；初版全网格切分又导致保护区0.405毫米变化，被拒绝。第二版固定源实际loop triangles且仅切分上部；skiff细长三角BVH曾报0.797毫米，独立float64点到完整目标三角面复算后最大0.151毫米，未放宽门槛。第二版三项冷回读通过，最大0.131/0.026/0.151毫米；有限点不证明连续表面等价、承载或净空。[初版失败](</mnt/d/research-staging/harbor-repair-20261203/logs/verify-samples-retry01.log>) · [第二版BVH失败](</mnt/d/research-staging/harbor-repair-20261203/revision02/logs/verify-samples.log>) · [冷回读](</mnt/d/research-staging/harbor-repair-20261203/revision02/results/cold-model-verification.json>)。

**实际UE试装与拒收**：新资产仅导入 `/Game/HarborRepair20261203/Samples02`。import/capture run `59d30a7c88ad494da50d1a12aaee06e3` / `e7e772bd8b9945b9860228d1cc6ee1bc`。三个原Actor在内存按near/30米/45米/反侧/俯视拍before/candidate共30张1920×1080、FOV75度图，之后完整恢复全场快照，地图未保存。助手实际复看近景/30米等重点图后拒绝本版：店铺屋角像规整台阶切口；快艇30米仍弱；skiff重损像完整顶棚被压扁，破坏不够明确。技术通过不等于外观通过，用户未认可，本版不批量应用。[试装回执与逐图SHA](</mnt/d/research-staging/harbor-repair-20261203/revision02/results/ue-capture.json>) · [实际图](</mnt/d/research-staging/harbor-repair-20261203/revision02/results/captures/>)。

**第三/四版样例与继续拒收**：第三版店铺改为女儿墙/压顶局部破损、保留完整屋顶，小舱船按实测顶棚/窗框/拱架联动制作，快艇扩大上围板损伤。第三版快艇反向翻折和线性下压令新增几何进入0.90米以下保护区，反向表面差137.954毫米，门控拒绝；失败模型和脚本保留。第四版改为朝内上翻及保底压缩，小舱船顶棚铰接点同步压低；三项完整冷验通过，双向最大0.163/0.026/0.195毫米，部分瘦三角BVH超限由float64复核，原0.2毫米阈值不变。新资产仅在 `/Game/HarborRepair20261203/Samples04`；import/capture run `f687a6b6a5f340a6a36eb5ba31375fd2` / `1db115d5cc234b8b9f04e9207fdb73b1`，30张对照拍摄完成，完整场景恢复，4972个既有包核对通过，当前港口map指纹未变。助手复看三个near、三个30米及skiff反侧图后仍不采用：店铺损伤在30米偏弱；快艇近景翻边可见但30米被水面反光干扰；skiff上舱轮廓变了但边界像整齐拆除，不够自然。未声称逐张看完全部30图或用户认可。[第三版失败](</mnt/d/research-staging/harbor-repair-20261203/revision03/logs/verify-samples.log>) · [第四版冷验](</mnt/d/research-staging/harbor-repair-20261203/revision04/results/cold-model-verification.json>) · [第四版UE回执](</mnt/d/research-staging/harbor-repair-20261203/revision04/results/ue-capture-launcher.json>) · [第四版实际图](</mnt/d/research-staging/harbor-repair-20261203/revision04/results/captures/>)。

**范围与未完成项**：本检查点正式地图只改目录，外观仍R6。继续制作代表性返修，不以历史R6受托意见替代用户本轮反馈。机场当前MAIN/HELDOUT/INTACT为沿线区域，不是三条完整物理跑道；整跑道分级未实现，多部位飞机与解体三样例已完成技术试装但外观拒收，尚未正式应用，详见本日机场样例记录。没有实飞、RGB-D、帧率或物理损伤验证。当前仓库使用airsim Python执行 `-I -W error::RuntimeWarning -m unittest discover -s tests -v`，**258项16.773秒全部通过**；`git diff --check`通过，仓库/Windows清单逐字节一致，全部36条目标记录及R6 appearance_revision与冻结输入相等。此结果不是外观验收。[本轮完整日志](</mnt/d/research-staging/harbor-repair-20261203/revision02/logs/repo-full-suite-folder-sync.log>)。

## 2026-12-03 双场景静态灾损外观全量修订（R6）

**目的、环境与范围**：将已受托验收的静态合成灾损用于现有任务关卡，不另建展示区。Windows UE 5.2、Blender 5.0.1（factory startup、disable-autoexec、打开blend禁用脚本）及既有Python 3.10.20 airsim环境，无新增依赖。机场22架D1/D2飞机保持12/2几何，只深化内腔和克制烟熏；4个既有跑道Actor改为MAIN 200米4坑、HELDOUT 120米3坑，3个受损独立机库保留80米长檐与204米跨栋布局。海港更新6建筑、8船、8车，保留原模型家族。机场53主体/7954全场Actor、海港36主体/1641全场Actor不扩编；10架完好飞机、原15机库/6塔台、海港12个D0和入室控制仓库095/098均受保护。既有8个独立沿线Actor、12/14米空档、完好中栋与原机库13只读对照保留。本节按本地12/3记录，阶段日志使用UTC 12/2；不重命名既有 `20261202` 目录。

**方法与前序失败**：所有候选和UE包按Revision01–06不可变隔离，不覆盖原下载素材。R4自卸车残片曾在真实UE窄接触采样失败：非共面多边形的自动剖分让生成器与旧冷验产生共同盲区。R5固定实际loop triangles，独立float64同XY求交，再以实际UE重导出做双向有限表面核对，未放宽阈值。R5技术链与167图完整性通过，但实现侧审图拒绝整批落盘；受托规划助手复看后将后续返修收敛至6项，鱼市/拖网船规则破口、自卸车侧翻主cue等历史意见不抹除。R6只重建快艇026、小舱船002/034/037、厢车069/084，其余45候选90个FBX/blend逐SHA原字节保留。六项采用非对称凹口、局部压角和绕原铰接边内折的真实源板，保留UV/原材质及低位刚性船体/底盘。首次R6生成误把Blender `tessellate_polygon` 返回的整数索引当Vector，在首项导出前停止；实际API探针确认后改用索引，新retry日志全链通过。[R5拒收](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-05/results/stage-review.json>) · [六项范围](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-05/results/next-revision-scope.json>) · [生成失败](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/logs/repair_visuals.log>) · [生成重试](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/logs/repair_visuals-retry01.log>)。

**离线与试装核验**：manifest SHA-256为 `2aadee50fbfab63056bfa22701e54eda9bf5349158a9cd737915f2d90839755f`。51份独立冷回读、22份飞机原几何、全部11份局部几何、8份整组桅杆及沿线量测/preflight通过；原22项门控测试3.828秒通过、无跳过，原测试日志不覆盖。两图新命名空间实际导入、fresh UE truck重导出、双向有限表面核对、实际接触与167张试装截图全链exit0。两辆truck每辆候选52,419/UE重导出52,319三角面，正向103,633/反向82,756有限样点，最大表面差0.193275/0.188806毫米，低于原0.2毫米门槛；raw BVH的瘦三角数值误差用独立float64点到完整三角面精算，不称拓扑相同或连续等价。机场243沿线样点最大高差3.080919毫米，海港1,796残片接触样点最大误差0.163365毫米。两图保护Actor差异均0，试装恢复通过，正式保存前4,011个原Content包不变。167张试装图全部1920×1080完整解码、SHA与唯一文件名通过。[离线汇总](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/preimport-current-complete.json>) · [实际导入表面](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/imported-truck-surface-verify.json>) · [机场接触](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/Airport-contact_probe.json>) · [海港接触](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/CoastalHarbor-contact_probe.json>) · [试装图完整性](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/stage-image-integrity.json>)。

**审图与正式保存**：用户先前委托的规划助手实际看了六项near/30米及快艇45米共13张试装原图，接受R6且不再开R7；这是代理受托意见，不是用户新人工消息或亲眼认可。实现助手另看全部16张试装分组图、六项三视图和5张重点原图，[stage review](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/stage-review.json>) 绑定manifest、图像SHA及run ID后，依既有授权保存两张正式地图，再各用独立UE进程冷重开成功。Airport apply/cold run为 `0cba8cf3f06e4a589868e8039e1919b7` / `9d47b9ca22694bc0ae25ff9fc6c5ff0f`，当前地图SHA-256为 `da0aab1751f75a2e70c7dda5052b26fdee5471e588dbe0343895450e9621e7fc`；CoastalHarbor为 `bc49135b95114b06ac2364c020a1af77` / `38d80f4632054037be80a8c8f6503a7e`，当前地图为 `803ded85e7218b063fc07113eebb93fb8cc8a5250bbb454838253560a811dc25`。机场29个预定Actor、海港22个预定Actor变化；其余7925/1619个Actor差异0，主体身份/变换规则通过。除两张获授权地图外，4,009个原Content包与冻结哈希一致。[机场冷重开](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/Airport-cold_verify.json>) · [海港冷重开](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/CoastalHarbor-cold_verify.json>)。

**保存后拍摄失败与严格恢复**：首次Airport final run `c32be8e9c87045f8b9cac1cc599ec03c` 已产101帧并恢复场景，但实现助手在UE链后台运行时提前编辑受冻结保护的EXPERIMENTS/ARCHITECTURE，触发启动器后置哈希保护，整链在Harbor final前停止。这是执行顺序错误，不是冷重开失败；没有成功capture-launcher，也不补造。101图、原回执和本人文档草稿完整[归档](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/failed-final-capture-premature-docs/>)，不计入最终证据。恢复脚本首次误把备份manifest中的相对basename当cwd路径，所有写入前报错；改为按实际 `phase-2/backups` 解析后，逐SHA确认草稿仅含本人改动，严格恢复原文档字节，不回滚已通过的地图、不放宽保护、不覆盖并发工作。发布脚本同类路径缺陷同步修正，3项独立回归0.231秒通过、0跳过。[拍图失败日志](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/logs/saved-chain-capture-Airport.log>) · [恢复回执](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/failed-final-capture-premature-docs/recovery-receipt.json>) · [3项回归](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/logs/test-publication-recovery.log>)。

**有效最终截图与外观局限**：capture-only新批次不重apply，先核已通过的冷验和当前地图哈希。Airport run `b47d6155da234bfe9bdb22c8e1ec7465` 101帧、Harbor `0ec9eea11994469582f602839c180775` 66帧，均matching fresh launcher exit0、场景恢复、未保存地图；167帧全部1920×1080解码/唯一性/逐SHA通过，最终image-integrity SHA为 `21844bd783630e93f83d5a3879614cb1c0cdacae8ec6c4782d2e36ad81f38883`。实现助手看完全部16张最终整帧分组图，另看本批快艇near/30/45、002船near、069车near、092车near和071建筑30米，共7张原图；没有把试装原图算成最终原图，也未声称167原图逐张原尺寸审阅。保存后未见相对受托通过试装版的明显回退，[final review](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/final-appearance-review.json>) 记录带保留意见通过，`user_final_image_approval=false`，不声称规划助手已看这批最终图。快艇026近景驾驶台/右舷压损清楚，30米有中段暗区，45米强反光下仍弱，原有敞篷区不算新增破口；鱼市071/085与拖网船032开口仍规则化，自卸车092/099仍以侧翻为主cue，部分飞机D1在45米/非受损侧偏弱。[最终图完整性](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/image-integrity.json>) · [最终图目录](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/captures/>)。

**清单、GT与回归**：四份清单经预发布测试后，按冻结目的SHA检查及逐文件原子替换，同步到仓库/Windows既有8份本地副本，逐字节一致。机场/海港仍53/36主体，海港D0/D1/D2各12，31/14条保护记录完整字段冻结指纹不变；海港环境280条仅改22条，其余258条不变。飞机旧七视角与几何证据保留在历史字段，本轮三视角另列；旧缺失率/拟合记录不作为新几何GT。主体和沿线 `saved_map_sha256` 绑定同一当前机场图，`frozen_aircraft_map_sha256` 保留旧几何证据。MAIN四坑实测区间为28.1–36.1、70.7–83.9、121.4–128.8、168.1–181.7米；HELDOUT三坑17.8–26.7、52.9–66.1、93.7–102.2米。LONG与GAP沿线含真实保留支撑导致的短完好间隔，详见 `evaluation_gt.segments`；不合并成设计大切槽。12/14米空档、中栋72–132米、INTACT 100米和原机库13只读记录不变。`airport_lines.json` SHA为 `94e12fe0543b9a5d14d79ece80bdcbf5a1f5df51d0f3b7b8af82a5e7e5779c15`。[8份发布回执](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/catalog-publication.json>) · [当前机场](../data/metadata/scene_targets/airport.json) · [当前海港](../data/metadata/scene_targets/coastal_harbor.json) · [沿线GT](../data/metadata/scene_targets/airport_lines.json)。

预发布20项首次19通过/1失败：临时fixture把src符号链接到真实仓库，导出器 `__file__.resolve()` 读旧正式清单，与其余测试读到的待发布清单不同。确认根因后仅改临时fixture为逐字节相同的源码副本，不删/改测试断言；重试20项0.115秒全过、无跳过。正式同步后，机场7项、沿线8项、新外观5项共20项再于真实仓库0.091秒全过、无跳过；旧几何/七视角断言保留。独立最终完整性再次核对候选、实际导入表面、接触、原/历史资产包、两张地图、167图及8清单，exit0。全部UE阶段结束后才合并本节与架构文档。场景侧完成此检查点时，新地图指纹、保护0差异和沿线GT已交给规划线程接手6份机场任务配置及全套测试，当时未将待执行全套测试写成通过；后续完成结果见下一段。本线程未修改mission、未commit/push。[首次fixture失败](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/logs/prepared-catalog-tests.log>) · [预发布重试](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/logs/prepared-catalog-tests-retry01.log>) · [正式清单20项](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/logs/repo-published-catalog-tests.log>) · [最终完整性](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/final-integrity.json>) · [详细阶段记录](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/PHASE2_NOTES.md>)。

**任务配置同步与全套离线单测**：规划线程已按同步后的 `airport_lines.json` 更新 6 份机场沿线配置（[configs/missions/airport_line_*.json](../configs/missions/)），同步 `source_revision`、`saved_map_sha256` 与 4/3/0/3/6/1 实测损伤区间（保留跑道 20 m 正俯视与原机库 13 的 42.8891 m 高度校准），并在 [test_harbor_line_inspection.py](../tests/test_harbor_line_inspection.py) 补齐清单一致性断言。规划线程在 `airsim` 环境执行全套离线单测（`-W error::RuntimeWarning -m unittest discover -s tests -v`）：**`Ran 257 tests in 13.960s — OK`**。场景线程随后核对6份配置及测试差异，确认覆盖率与IoU门槛未放宽，并对当前实际仓库独立复跑同一命令：**`Ran 257 tests in 13.548s — OK`**，0失败、0跳过、未出现RuntimeWarning；登记的源码/测试/机场任务与清单输入前后SHA不变。[独立全套日志](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/logs/repo-full-suite-independent.log>) · [输入指纹与结果回执](</mnt/d/research-staging/disaster-overhaul-20261202/phase-2-revision-06/results/repo-full-suite-independent.json>)。`git diff --check` 通过；当前均未 `git commit / push`。

**结论与未验证项**：R6已落入两张正式任务关卡，并完成独立冷重开、保存后审图及清单同步。接受的是带上述客观保留意见的静态任务外观，不是照片级真实、全方向可辨、实际RGB-D/实飞或物理损伤标定。有限表面/接触检查不证明承载、连续表面等价、连续净空或飞行安全；未测帧率改善。已验证的成功恢复路径不代表所有setup异常分支均已覆盖。失败图、日志和恢复草稿作为复核证据保留。

## 2026-12-02 抵近控制、多机协同与双场景任务 1/3 离线升级

**目的、环境与边界**：围绕课题第四部分（单机抵近控制核心缺口）、第三部分（多机共享空域避碰与三态证据调度融合）及双场景任务 1/3 后端统一完成离线升级与回归。运行环境为 `/home/hui/miniconda3/envs/airsim/bin/python`（Python 3.10.20、NumPy 2.2.6、SciPy 1.15.3），0 新增外部依赖，不修改 `src/scene_build/` 与目标真值清单。本轮控制压测与调度回放均为离线简化动力学、合成深度与冻结快照结果，不等同于 UE 实飞验收。

**核心改动**：
- `src/control/`：新增通用采图质量门控 `capture_quality.py`（`accept / recapture_backstep / reject`）；在 `cbf_qp_servo.py` 增加 DOB 初期预热与阵风加速、`ApproachCorridor` 进近走廊与防越中线 CBF、窄通道障碍裁剪（上限 12）+ 滞回切向脱困、以及分布式互惠机间避碰 CBF（`NeighborState`），不传新参数时与历史单机行为逐值一致；新增压测脚本 `offline_stress_bench.py`。
- `src/coordination/`：新增 `evidence.py`（`evidence_gated` 三态派发与质量门控融合 `fuse_round1_round2`、`compute_dispatch_metrics`）及 17 目标端到端回放脚本 `offline_dispatch_replay.py`；在 `center.py`、`visual_servo.py`、`run_replay.py`、`run_sim_e2e.py` 与 `vlm.py` 挂接采图质量门控和近景安全停距护栏。
- `src/harbor/` & `configs/missions/`：`line_inspection.py` 扩展 `surface_mode` ∈ `{"eave", "runway", "residential_row"}`（兼容 `ground` 别名、长沿线动态深度采样密度与 Theil-Sen 线性去趋势/空档过滤）；`part_recheck.py` 支持 `CoastalHarbor` / `Airport` 双场景提示词与通用场景加载；新增 `generate_candidate_starts.py` 动态扫描双场景 `pending` 目标；补齐海港 4 条新沿线草稿与机场 6 条沿线任务配置（跑道 3 条、80 m 单栋、204 m 三栋、原机库 13 对照）。

**离线定量结果**：
- **强横风狭长目标**（18 m/s 纯横风 + 2 m/s 阶跃 + 1.6 m/s 正弦阵风）：最大横向漂移 `25.038 m → 1.348 m`（稳态 `0.165 m`，终点误差 `0.145 m`），最小中线余量 `-0.904 m → +0.018 m`（0 越线），单步 QP 中位耗时 `0.086 ms`（P95 `0.345 ms`），0 次不可行。
- **窄通道绕障**（2.70 m 双墙 + 迎面柱体 + 28 步近柱盲区 + 侧风）：无切向脱困基线 405 步柱前死锁 → 升级后 **154 步 0 碰撞通过**（最小墙距 `0.615 m`、最小柱距 `0.470 m`），QP 中位 `0.547 ms`（P95 `0.738 ms`）。
- **多机共享空域避碰**（安全半径 `3.50 m`）：2 机对向交叉、4 机与 6 机并行抵近+侧风全部到达且 0 碰撞，全程连续插值最小机间距离分别为 **`3.515 m` / `3.609 m` / `3.590 m`**，QP 中位 `0.109–0.307 ms`。
- **17 目标三态调度与质量门控回放**：冻结快照（12 海港 + 5 机场，11 受损 / 6 完好）中因缺首轮几何字段，`evidence_gated` 保守派发 17/17 避免漏检（接入清晰度几何后可对明确完好目标判 `ruled_out` 免派，已单测验证）；质量门控识别 `OBJ-E` 极近穿模并回退 R1、拦截 `Building_112` / `Vessel_035` 裁边，使准确率 `64.71% → 70.59%`、平衡准确率 **`61.36% → 69.70%`**（TNR `50.00% → 66.67%`），6 机并行估算加速比 **`5.28×`**（按 VLM 推理耗时估算，不含实飞耗时）。
- **候选起点生成**：动态扫描双场景最新目标表生成 **61 组 `pending` 候选起点**（海港 21 + 机场 40），明确隔离 5 座机场 D0 完好机库（`Survey_Hangar_10..14`）为外部完好对照，不混入穿洞正样本。

**未验证边界**：18 m/s 真实多旋翼气动耦合、真实 RGB-D 噪点与多机异步延迟、线上几何联动后的 R2 节省率及复拍闭环、以及 4 条海港草稿 / 6 条机场沿线 / 61 组候选起点的 UE 实飞净空均待在线联调验证。

**数据与日志**：[离线压测原始结果](../runs/offline/20261202-control-coord-upgrade/control_stress_bench.json) · [17 目标调度回放](../runs/offline/20261202-control-coord-upgrade/dispatch_replay.json) · [61 候选起点汇总](../runs/offline/20261202-control-coord-upgrade/candidate_starts/summary.json) · [快照哈希清单](../runs/offline/20261202-control-coord-upgrade/SNAPSHOT_SHA256.json) · [独立核验日志](../runs/offline/20261202-control-coord-upgrade/verification.log)。

## 2026-12-02 服务器 237 六类目标检测（GroundingDINO）与 SAM3 联调

**目的、环境与参数**：对齐课题 6 类目标（`airplane`、`ship`、`building`、`hangar`、`control tower`、`vehicle`），在服务器 237（RTX PRO 6000 96 GB）基于与 VLM 100% 同源的无泄露课题子集 `/data/ryh2025/local/datasets/20261201_scene_subset/manifest.jsonl` 构建检测数据集并微调 `grounding-dino-tiny`，随后与 SAM3 做端到端掩膜分割冒烟联调。数据划分：`train 1,259 / val 90 / test 90`（按场景分组严格零泄露，`verify_report.json` 通过），训练 20 epochs，Epoch 8 达到最佳验证损失 `0.0678`。

**测试集定量对比（90 张无泄露合成测试集）**：
- 原版 `grounding-dino-tiny`：命中 **67/90（74.4%）**，0 漏检，平均 IoU `0.9526`，IoU≥0.5 占 `87/90（96.7%）`；
- 新六类 `best`（Epoch 8）：命中 **90/90（100.0%）**，0 漏检，平均 IoU **`0.9834`**，IoU≥0.5 占 **`89/90（98.9%）`**；
- 新六类 `final`（Epoch 20）：命中 **89/90（98.9%）**，0 漏检，平均 IoU `0.9824`，IoU≥0.5 占 `89/90（98.9%）`；
- 旧 14 类 `final` 泄露审计：虽在该测试集达 `90/90`（IoU `0.9821`），但 `contamination_check.json` 查实存在 **72/90 原图与 30/30 场景组重叠**（`scene_clean = 0`），不作为公平对比结论。
- **SAM3 联调冒烟**：6 类代表样本 **6/6（100%）通过**，mask-box IoU 均在 `0.97+`，已保存 6 张可视化核验图。

**边界与位置**：当前成绩仅代表同分布合成测试集与单次冒烟，真正跨场景公平对比待下一步 UE 实拍真图评测。237 产物位于 `/data/ryh2025/local/detection/runs/scene_subset_6class_20261202/{best,final}`、`/data/ryh2025/local/detection/eval/{iou_summary.json,contamination_check.json,sam3_smoke/result.json}`。

## 2026-12-02 独立沿线资产、场景量测与船只碰撞候选

**目的与边界**：在不改变机场原53主体身份、布局及原15座机库的前提下，新建独立跑道/屋檐任务线；海港维持36主体及两座通道控制仓库 `Building_095/098`，只评估独立船碰撞候选。沿用Windows UE 5.2、Blender 5.0.1及既有材质，不下载资产、不增加依赖、不修改控制/训练后端。飞机阶段的 `3082bc6d617f…` 是冻结证据地图，不是扩展后的当前整图。

**只读调查**：机场9362个地面材质点、684条从80米高度向下的射线用于选址，保存前后地图指纹一致；粗审计导出3座机库，海港导出11份独立船网格，共14份FBX回读量测。完好机库实际尺寸约106.72×97.69×35.06米；不把旋转后AABB当真实檐长。船只实际三角面从15,777至531,540不等，不能把渲染顶点数当面数，也不能把高面数警告当帧率下降实测。[机场加密审计](</mnt/d/research-staging/scene-readiness-20261202/Airport-69bcd9ff29da4b5cb1603f91169a06f3/results/>) · [14网格量测](</mnt/d/research-staging/scene-readiness-20261202/exported-geometry-measurements.json>)。

**新增几何与采集方法**：4份跑道浅表隆起/碎片，D1设计高0.16/0.18米、D2为0.54/0.49米；中心低于唇缘但仍高于既有地面，不宣称地下坑。机库独立副本含80米双破口长檐，以及204米三栋线：60米受损栋—12米空档—60米完好栋—14米空档—58米受损栋；最后一栋复用长檐网格，长度缩放58/80、宽度缩放0.28/0.38，不将其视为独立生成的损伤形态。原机库13只读量测约97.69米，缺损区间23–82.5米，0.25米端点分辨率。新檐线以0.1米源采样对照完好屋面，第三栋缩放后沿线采样间距0.0725米；保留支撑实体命中和翻起屋面，不将设计切口端点冒充实际边界。原先七对象版为7953 Actor，补第三栋时逐项保护既有七个新增对象及原7946个Actor，最终8个新增、全场7954个，原53主体清单不扩编。六条登记线中5条新增任务线、1条原机库只读线。截图1920×1080、水平FOV90°，跑道20/25米正俯及18米高斜视；屋檐沿22米侧向距离拍摄。20米正俯时RGB约2.08厘米/像素、640宽Depth约6.25厘米/像素，后者仅理论值，未采实际Depth。

**迭代与失败保留**：初版跑道环面法线修正；同名WorldGrid材质导出导致FBX分区重排，不能按原槽序映射，改用独立赋真实材质的源副本按名称映射，原材质不改。v4跑道径向颜色形成风车纹，v5改散点Delaunay底面和统一骨料颜色；v5机库断口偏直且新增梁鲜蓝，v6仅在新增断面/支撑使用中性金属。v6边界位移影响长三角面，损伤向设计区间外扩散，被拒绝；v7固定源三角化并加窄带约束，v8再固定最终三角面，消除Blender/UE对变形多边形的不同拆分。v7的47/17个不一致点缩小为v8的2/8个；余点由向下 `RoofOuter` 背面导致，独立正面射线复现UE读数，量测分别记录正面物理命中和双面诊断命中，不放宽2厘米阈值。[正反面诊断](</mnt/d/research-staging/airport-lines-20261202/probe-v8-face-culling.log>)。

**流程失败与修正**：Blender脚本异常曾返回进程0，首次测量没有生成文件；外层命令没有阻断后续UE，v6在保存后才读取缺失元数据，留下 `b1f0e251b248…` 未验收地图，未计为成功。其后新增UE前FBX/冷验/量测指纹门控、保存前完整元数据检查、Blender `--python-exit-code 1`，以Python `subprocess.run(check=True)` 严格逐阶段停止。v7首次冷验失败但后续截图曾执行，读到旧v5 `verify.json` 时已明确更正；新增截图门控要求当前地图对应的新鲜成功核验，失败报告及旧结果归档不抹除。首次新檐采样横向符号错误导致射线打到屋外地面，修正后原机库391点保持一致。最终当前状态见本节收尾记录，不能从中间进程0推断通过。[沿线阶段及日志](</mnt/d/research-staging/airport-lines-20261202/results/>)。

**第三栋选址与冷重开**：首次60米宽副本的占地与原信号灯 `StaticMeshActor_2990/2991` 重叠，中间空地候选与原塔台003重叠，均在只读选址阶段拒绝，未移动旧对象。最终选用58米长、横向缩放0.28的较窄副本，25点硬化地面采样通过；外檐与前两栋对齐，第二空档14米。扩展run_id `9f7faef70fd343e6a46febb5683d0b79`、PID19392；独立冷验 `b73e3c99bd604c169e3a174ebd3cd1eb`、PID23300，保存地图SHA-256为 `b3c56d128f297901a75d1bb7f9b46ac4485d8fc1373b17e4f38a024fd69f3340`。长檐800、首栋600、原机库391、第三栋800，共2591个沿线位置、每处3条垂直射线，实体首命中与对应FBX量测均无超过2厘米的差异；新增屋面缺损判定仍来自离线屋面真值，不冒充UE重新独立分割。36条建议飞行带水平射线均无阻挡，18个空档点命中地面、9个完好栋点命中保留屋面；这些只是有限采样。[扩展记录](</mnt/d/research-staging/airport-lines-20261202/results/extend.json>) · [独立冷验](</mnt/d/research-staging/airport-lines-20261202/results/verify.json>) · [几何采样](</mnt/d/research-staging/airport-lines-20261202/results/geometry-audit.json>)。

**截图重名问题**：三栋版首次capture `308aebb3693149fcbd55984fb6aaa69a` 记录43个拍摄任务，但两个Actor复用 `Hangar_Line_Long`，以网格名命名导致总览覆盖，只有42个独立文件；该批不作为最终43图证据，截图及记录已独立归档。修正为网格名加Actor名，新增拍摄前唯一性断言和离线共享网格回归测试，并在拍摄前后核对8个新增对象不变；重拍结果另记，不用删除完整性断言掩盖问题。

**最终证据与清单同步**：修复后只读重拍run_id `93f150641f7d44039c9b596e24beb94e`，43个任务对应43个独立PNG，全部1920×1080完整解码并逐文件记录SHA-256，拍摄前后地图均为上述 `b3c56d128f29…`。六张带文件名整帧接触表全部审阅，并复看80米长檐、第三栋总览和14米空档原图；复核者为助手，未收到用户外观认可。独立 [airport_lines.json](../data/metadata/scene_targets/airport_lines.json) 已同步到仓库和Windows工程 `SourceArt/Airport/LineInspection/airport_lines.json`，两份逐字节一致，文件SHA-256为 `a7be7a26c3985236a52ffc1edf9c5bf1bfc76fd9e800c31608ba47dae24bd4f0`；原53目标清单与冻结副本逐字节一致，仍指向飞机冻结证据 `3082bc6d617f…`，不被扩展地图指纹覆盖。新清单绑定生成/量测指纹、冷验、拍摄及视觉限制，全部任务设置仍为pending。[43图完整性](</mnt/d/research-staging/airport-lines-20261202/results/capture-integrity.json>) · [视觉复核](</mnt/d/research-staging/airport-lines-20261202/results/line-visual-review.json>) · [接触表](</mnt/d/research-staging/airport-lines-20261202/results/visual-review-93f150641f7d44039c9b596e24beb94e/>)。

**离线回归**：现有airsim环境运行 `test_airport_evaluation.py` 7项及 `test_airport_lines.py` 8项，共15项全部通过、无跳过；含第三栋间距/对齐、正式真值连续性、源指纹、旧冷验阻断拍摄和同网格Actor截图重名回归。8份本轮场景脚本/测试AST检查与 `git diff --check` 通过。首次以默认Python通配 `test_airport_*.py` 还收进旧 `test_airport_completion.py`，因该环境缺少numpy发生导入错误，相关15项当时均通过；保留失败日志，未安装依赖，也未将范围外旧模块宣称为通过。[15项回归](</mnt/d/research-staging/airport-lines-20261202/results/offline-tests-scene-final.log>) · [首次环境错误](</mnt/d/research-staging/airport-lines-20261202/results/offline-tests-final.log>) · [静态检查](</mnt/d/research-staging/airport-lines-20261202/results/static-checks-final.json>)。

**船只碰撞候选结果**：7种高面数船逐级试近共面合并，第一轮0.25/1/3°全部拒绝；保守0.001/0.01/0.05/0.1°仅Vessel_032离线通过，368,224→215,404三角面，减少41.50%。冷FBX的15,762条六向射线无命中差异，最大距离约9.07毫米；10,000次双向表面采样最大约6.07毫米，未证明完整Hausdorff界或所有洞口可通行。UE库存1641Actor/36目标保持；挂接自定义碰撞触发副本重建，唯一LOD阈值从2变0、包围盒约0.00001526厘米重算差，渲染顶点246,812及材质不变。安装版 `SetLodScreenSizes` 会将输入限制到0–1，无法原样恢复2，未绕过严格渲染保留门控。**候选未采用，未执行UE碰撞查询/性能测试，未改海港地图**，仍为 `4e07b99b5824535433848a28ef5d169ae2edf0ba14d710034abe50d2d216d8d1`。不声称FPS或深度改进。[保守候选](</mnt/d/research-staging/scene-readiness-20261202/collision-candidates-conservative/manifest.json>) · [冷回读](</mnt/d/research-staging/scene-readiness-20261202/collision-cold-verify.json>) · [UE重建差异](</mnt/d/research-staging/harbor-collision-20261202/results/diagnose.json>) · [未采用决定](</mnt/d/research-staging/harbor-collision-20261202/results/adoption-decision.json>)。

**未完成边界**：三栋对照的几何布置与有限碰撞采样已完成，但本轮无实飞、实际RGB-D传感器验收、模型推理或误报率测量；有限障碍射线不等于连续扫掠净空。跑道唇缘/底面仍呈程序化外观，新机库开口仍有条带状包络；复用源网格造成形态相关性，不能称照片级真实或独立留出损伤形态。两场景全部指定部位世界外法向/左右语义，以及D1 15–30米、D2 30–60米和D0误报陷阱的全目标检查尚未完成，不因新增线几何通过而宣称双场景全部验收。原12/13机库均只读，海港保护对象不动。

## 2026-12-02 两架采集弱项的选择性返修

**目的、环境与参数**：延续飞机损伤可见性优化，仅返修上一版仍偏弱的 `采集_飞机_004`（水平尾翼）与 `采集_飞机_028`（机背），其余20个受损候选、10架完好对照、53目标身份与布局不动。沿用Windows Blender 5.0.1、UE 5.2和既有贴图/UV，不新增依赖。上一正式地图SHA-256为 `37f4e316f10148b31b77d0c01b4e00ada1a62c9bf00fb192dc66e70171ead0a6`；地图、两架候选与UE网格、双清单、224张after图及核验记录已[独立归档](</mnt/d/research-staging/aircraft-visibility-20261202/before-two-target-refinement-37f4e316f101/>)，原始机位/身份基线不覆盖。

**方法与诊断**：Blender垂直射线显示028现有破口在多处确实可直接见到内衬，也有边缘被保留蒙皮遮住；UE碰撞射线读数与模型吻合，排除装反或未导入新网格，不能据此断言渲染显示已通过。004仅外段有较大位移，根部至中段保留平展形状。本轮004将连续折弯区向近根部扩展，使用高度渐消保留垂尾，最大设定折角约81.93度，扩大附着撕口；028将开口设计包络改为约4.83×2.35米，在保留压溃的同时抬起一侧连续肩部蒙皮，最大顶点位移约1.34米。D1/D2仍为合成外观档，非真实结构损伤校准。生成器新增 `--grades D1` 仅重建028对应档位，原机用 `--only` 仅重建004；未选候选保留原生成签名。双清单同步使用显式冻结的上一版清单校验，继续防止覆盖并发修改。

**已完成的技术检查**：本地16架重新冷开与FBX回读、8套D0/40文件哈希检查通过；原六架FBX再次回读通过，三架原机补强候选每架四张4K内嵌贴图的packed字节哈希均正确。其余23份本地记录和5份原机记录不变，实际22份UE网格只有004和028改写。应用PID14484、冷重开PID21872，地图SHA-256为 `3082bc6d617f1d6e82edc9790e2bf7896acfb1d472c92c5e975277e53711014d`；53目标、7946 Actor及7924范围外Actor不变，接地、净空、材质和400点坪面检查通过。新版固定机位重新拍摄224张after图（PID3200，run_id `3181633395e04181986c5b716be9fe9d`），与原224张before图共448张完整解码、尺寸、哈希及同机位计划核验通过，拍摄前后地图指纹不变。22架受损飞机的154张七视角整帧图再次逐架审阅，并复看两弱项原分辨率图：004的45米俯视尾翼投影明显不对称，028的45米俯视能直接定位机背宽幅开口，两者记录为 `improved_with_view_limits`。侧向叠投影、75米细节不足和既有灯杆遮挡仍保留，空的 `weak_target_ids` 不表示全方向通过、用户外观认可或分类准确率。仓库与Windows工程双清单已同步至当前地图；同步后7项离线测试（含单档CLI回归）全部通过、无跳过。补查004和028均只有一个LOD、Nanite关闭；FBX内衬面积统计绝大多数朝上，排除旧LOD切换和内衬整体反面，但未证明旧版差异的单一完整根因。

**提示与清理**：Blender再次提示旧外部贴图路径缺失而保留packed图；已单独核验内嵌数据，不把提示当无贴图成功。UE导入提示两网格有近零切线/副法线，日志保留，不宣称该警告已消除。清理一个与归档旧正式blend哈希完全相同的 `.blend1`（10,077,628字节）；首个清理命令将 `stat.st_size` 错当函数，报错发生在删除前，修正后完成并保存[审计](</mnt/d/research-staging/aircraft-visibility-20261202/results/two-target-cleanup.json>)。最终源、备份、失败及完整日志保留。

**证据**：[Blender射线与尾翼范围](</mnt/d/research-staging/aircraft-visibility-20261202/results/two-target-diagnosis.json>) · [UE表面射线](</mnt/d/research-staging/aircraft-visibility-20261202/results/ue-two-target-rays.json>) · [候选选择性检查](</mnt/d/research-staging/aircraft-visibility-20261202/results/two-target-build-integrity.json>) · [UE网格变化](</mnt/d/research-staging/aircraft-visibility-20261202/results/two-target-ue-integrity.json>) · [当前冷重开](</mnt/d/research-staging/aircraft-visibility-20261202/results/verify.json>)。没有实飞、物理或分类准确率验证。

## 2026-12-02 机场飞机损伤尺度与采集可见性优化

> 以下保留上一阶段 `37f4e316f101…` 的结果及当时两弱项判断；飞机冻结证据 `3082bc6d617f…` 版本见上节“两架采集弱项的选择性返修”，不以旧图或旧指纹认证当前几何。

**目的、环境与参数**：用户指出原受损飞机在正常采集高度下难以分辨，仅正对破口近看有效。本轮处理32架飞机中的22架受损对象（原AircraftA/B六架、本地八机型D1/D2十六架），10架完好对照不动，保留53目标及原身份、编号、分布。Windows Blender 5.0.1、UE 5.2，沿用原UV、贴图和材质，无新增依赖。修改前地图SHA-256为 `5571962fcf6af21c65a12f68b9b9a7d212e4316285625b6a10d76919ad973993`，独立备份。[本轮目录](</mnt/d/research-staging/aircraft-visibility-20261202/>)。

**方法**：候选资产与旧资产隔离；D1采用宽幅局部撕裂、翼面翘曲、机背压溃或水平尾翼扭折，D2增加连接的大段单侧主翼卷折及原B尾段连续折弯，不靠黑色贴图或损伤近景过关。保留实际撕口边界，原曲面蒙皮内缩作为内衬，边界桥接，避免椭圆投影长刺和薄翼下露出网格板。原A/B以完整FBX重做，保留Actor20倍尺度而不烘焙。固定修改前中心及世界机位，32架×7视角：45米斜距四方位35度俯角、75米斜距两个方位、45米俯视，896×504、90度水平视场，每阶段224张。临时相机不保存，写入和取图分进程，run_id、fresh证据、地图哈希和全场快照独立核对。

**结果与技术验证**：原六架及三架补强后的六架FBX回读通过，原始来源SHA、存活蒙皮UV及材质槽顺序不变；本地最终16架已独立重开与FBX回读，8套D0共40份文件哈希与旧库一致。22架受损飞机已导入、原位替换并保存关卡，三架补强版也已更新并冷重开：53目标、32飞机、10架完好对照及其余7924个Actor不变，网格实际尺寸、材质、接地、周边包围盒净空和16架本地受损目标的400点坪面检查通过。398点直接命中混凝土，2点为经同组件、齐平、周边混凝土复核的黄色标线。最终应用PID35668，独立冷重开PID34972，地图SHA-256为 `37f4e316f10148b31b77d0c01b4e00ada1a62c9bf00fb192dc66e70171ead0a6`；最大接地误差约2.64×10⁻⁸米（仅数值读数，不是现实精度）。修改前224张与最终版224张全部解码通过，各阶段图片哈希无重复、机位计划一致、拍摄前后地图哈希不变；最终拍摄PID30840。首版修改后224张、首版地图及三份被补强网格另行归档。仓库与Windows工程53目标清单同步，22份FBX及实际UE网格指纹留档；6项离线测试全部通过、无跳过，覆盖身份/数量、命名、分区/待飞状态、新几何与视觉记录、标线规则正反例及导出不恢复退役目标。AST与 `git diff --check` 通过，UE已退出且无残留阶段锁。

**失败与修正**：一次只读检查括号语法错误和一次输出日志目录未就绪，均未运行Blender/写图；显式准备目录并AST检查后重跑。首轮破口投影造成尖刺，薄翼下的规则采样内衬形成锯齿露边，均作为未采用候选修正。Workbench纹理预览出现条纹，经Cycles正常材质图确认不是最终材质外观；视觉可见性仍由UE同机位对照判断。渲染与NullRHI加载的4个非网格对象图标包围盒不同，保存差异诊断后仅对这4个对象的bounds作明确例外，其他字段仍严格比较。UE5.2没有所用 `CameraActor.get_camera_component` 接口，改用组件查询；默认Python无Pillow时切回既有airsim环境，未安装依赖。失败阶段退出码0但有错误文件，启动器正确判失败，未保存地图。首次应用被黄色标线命中拦下，地图哈希仍与备份一致；只读诊断确认两点是地面网格内与混凝土齐平的标线面，非叠在坪面上的独立薄层。诊断启动器因后台时限过短被终止，但UE已完整输出400点证据并退出；核对fresh run_id、无残留进程与原地图哈希后清理遗留锁。将规则窄化为指定标线材质及四个2米邻点（同组件、高差<2厘米、至少三点混凝土，其余不得为未知材质），同步审计与单测后重新应用、独立重开成功，未移动目标绕过检查。

**整帧复核与迭代**：首版UE整帧图表明主翼折叠已改变轮廓，但原A机鼻侧壳、水平尾翼和原B座舱仍偏弱，未以近景替代验收。保留首版候选及其证据，扩大三处连续压溃/撕口，水平尾翼改为局部明显向上扭折；不移动目标、不改机位。三架补强候选重新导出，六架原有飞机FBX再次回读通过；三架每套四张4K内嵌贴图的尺寸及SHA检查通过。Blender提示旧外部图片路径不存在，但保留packed数据；本轮UE复用既有材质，未靠缺贴图的白膜替代。最终地图与图像已重新核对，首版图不混作最终证据。最终22架×7视角共154张受损目标图在8张整帧缩略板上逐架检查，另复看部分原分辨率图和同机位前后对照。主翼卷折、部分机背压溃和宽幅撕口比旧版更容易定位，但不是所有方向均明显：`采集_飞机_004`（原A水平尾翼）和 `采集_飞机_028`（本地D1机背）仍明确记为 `weak_at_collection_scale`，未通过全面可辨识验收；其他目标也保留75米远距、阴影/迷彩及灯杆遮挡等限制。记录为单次助手视觉审阅，不是用户认可、专家真值或分类准确率，不用“已审阅”替代“外观通过”。16份过时 `.blend1` 自动备份已核对正式成果后清理，最终源、FBX、地图备份、失败日志与复核图保留。

**边界**：本轮为合成外观和编辑器采集可见性改良，不是结构仿真、照片级真实认证、分类准确率或实飞通过；看不清和遮挡仍须保留未知，不能标为完好。受损几何变化后原模板和部位配置必须重新准备，历史飞行记录不改写。

**数据与日志**：[最终摘要](</mnt/d/research-staging/aircraft-visibility-20261202/results/final-summary.json>) · [冷重开](</mnt/d/research-staging/aircraft-visibility-20261202/results/verify.json>) · [逐目标视觉记录及弱项](</mnt/d/research-staging/aircraft-visibility-20261202/results/visual-review.json>) · [448图核验](</mnt/d/research-staging/aircraft-visibility-20261202/results/image-verification.json>) · [最终整机图](</mnt/d/research-staging/aircraft-visibility-20261202/results/captures-after/>) · [俯视前后对照示例](</mnt/d/research-staging/aircraft-visibility-20261202/results/review-nadir45-1.jpg>) · [斜视前后对照示例](</mnt/d/research-staging/aircraft-visibility-20261202/results/review-r45_a0-1.jpg>) · [测试日志](</mnt/d/research-staging/aircraft-visibility-20261202/results/tests.log>) · [原六架证据](</mnt/d/research-staging/aircraft-visibility-20261202/original-library/evidence.json>) · [本地十六架回读](</mnt/d/research-staging/aircraft-visibility-20261202/results/local-cold-verify.json>) · [地图备份](</mnt/d/research-staging/aircraft-visibility-20261202/Airport-before-visibility.umap>) · [首版迭代归档](</mnt/d/research-staging/aircraft-visibility-20261202/results/first-scene-revision/>)。完整阶段日志、地面材质诊断、资产指纹及清理记录保留在本轮目录。

## 2026-12-01 机场24架新飞机评测替换、分布与采集命名

**目的、环境与参数**：按用户要求删除后下载的7架低质量飞机，将本地八机型×三档共24架作为实际场景评测对象，不再保留独立展示阵列；统一全部机场采集目标的大纲显示名。Windows UE 5.2、`project_520` 的 `/Game/Airport/Maps/Airport`，复用已制作、导入的24套网格与贴图，不下载、不重新建模、不增加依赖。原图SHA-256为 `30faea5d7883578de92d6986aa03dfb9b906585faf9f0227607d2882d66142bd`，最终图为 `5571962fcf6af21c65a12f68b9b9a7d212e4316285625b6a10d76919ad973993`。[机场当前真值](../data/metadata/scene_targets/airport.json)

**方法**：先只读记录全场7,953个Actor的身份、变换、材质、碰撞、标签及目录快照，逐一核对 `Survey_Aircraft_09–15` 的对象名和网格，再备份地图。删除七个主体Actor，移动已有24个Actor而非另添副本；保留其余29个评测主体及原机场环境。按八区、每区完好/轻损/重损各一架混合布置，同机型三版本分处不同区域。障碍包围盒与九点地面查询验证平整、净空；进一步在每架占地外扩2米范围内做5×5碰撞面材质采样，仅接受混凝土坪面，排除草地、泥地和跑道。全部53个主体移入 `Airport/采集与抵近目标/评测目标`，主体使用 `ResearchTarget`，新飞机另带 `LocalAircraftEvaluation24`。显示名统一为 `采集_飞机_001–032`、`采集_机库_001–015`、`采集_塔台_001–006`，21个配套Actor追加 `_组件01` 等后缀；`target_id`、实际Actor名与对象路径保持不变。五座完好机库为 `采集_机库_011–015`，两座完好塔台为 `采集_塔台_005–006`，均收进对应采集子目录。[场景脚本](../src/scene_build/airport_evaluation.py) · [启动器](../src/scene_build/run_local_aircraft_ue.py)

**结果与验证**：地图保存并独立重开。机场现有53个评测主体：飞机32、机库15、塔台6；D0/D1/D2为17/18/18，新飞机三档各8，不额外凑配额。场景Actor总数7,946，身份差集恰为删除的七架；7,872个范围外Actor快照不变。保留的29个目标及其配件只改大纲/显示名/主体评测标签，几何、位置、材质、碰撞不变；新飞机保持原网格/材质/碰撞，仅重新落位。每架25个坪面点复核通过，离地误差按当前读数为0，同机型最近距离约217.45米。最终冷重开PID6548，初次写入PID24104；各阶段run_id、地图哈希及fresh结果分别留档。拍摄并解码核对48张1200×800图像：8区总览、24张整机、16张受损近景；取图阶段地图哈希不变。4项离线单测覆盖身份与数量、74个Actor命名、三档分区/任务待验状态、导出不恢复旧七架。[单测](../tests/test_airport_evaluation.py)

**失败与修正**：首次布局只要求命中地面网格，实际截图发现同一地面网格包含草地、跑道和泥地，技术落地通过不等于合理停车。首轮布局撤回，增加碰撞三角面材质识别与25点占地检查后重新落位、拍摄；首轮图像和报告保留为诊断，不作为最终验收图。新增检查代码一次多写右括号，AST检查报 `SyntaxError: unmatched ')'`；同组shell命令仍启动UE，UE退出0但未生成结果，启动器正确判失败，地图未写。修正括号，并把AST检查放入UE启动器自身，语法错误在启动UE前阻止执行。旧机场配额重建入口已禁用，机场导出读取当前53目标清单，迁移后禁止旧展示布置入口，防止复活旧七架或重新堆放24架。

**结论与边界**：完成的是目标替换、评测场景布置、统一命名、真值及编辑器观察位登记，不是53目标闭环飞行通过。新飞机仍为 `task_setup=pending`、`flight_validated=false`；当前profile/模板/无人机mission不会自动由真值表生成，后续须采模板、配置起点并实飞验收。D0/D1/D2沿用合成外观档，未作物理损伤或真实严重度标定；局部轻损在整机远景中仍不显著，撕口/内衬仍有人工建模痕迹，本轮未重做外观或宣称照片级真实。原始下载与历史实验保留，删除指关卡中的旧七架，不是删除溯源文件。

**数据与日志**：[最终摘要](</mnt/d/research-staging/aircraft-textured-20261201/evaluation/results/final-summary.json>) · [独立重开核验](</mnt/d/research-staging/aircraft-textured-20261201/evaluation/results/evaluation-verify.json>) · [布局及74个命名对应](</mnt/d/research-staging/aircraft-textured-20261201/evaluation/results/evaluation-plan.json>) · [图像哈希与解码](</mnt/d/research-staging/aircraft-textured-20261201/evaluation/results/image-verification.json>) · [8区实拍](</mnt/d/research-staging/aircraft-textured-20261201/evaluation/results/review-regions.jpg>) · [24架整机](</mnt/d/research-staging/aircraft-textured-20261201/evaluation/results/review-aircraft.jpg>) · [16张损伤近景](</mnt/d/research-staging/aircraft-textured-20261201/evaluation/results/review-damage.jpg>) · [原图备份](</mnt/d/research-staging/aircraft-textured-20261201/evaluation/Airport-before-evaluation.umap>) · [第一次布局及未采用图](</mnt/d/research-staging/aircraft-textured-20261201/evaluation/results/first-pass-review/>) · [测试日志](</mnt/d/research-staging/aircraft-textured-20261201/evaluation/results/tests.log>)。全部UE阶段、失败及修正日志在同目录；仓库与Windows `SourceArt/Airport/ResearchRoster/targets.json` 同步当前清单，原展示清单明确标记为历史坐标档案。

## 2026-12-01 港口建筑、船只与车辆模型外观优化

**目的、环境与参数**：改良现有 36 目标评测对象的受损外观，保留港口布局、对象编号、标签、位置与三档配额。Windows Blender 5.0.1、UE 5.2，使用工程原有 FBX、UV 和材质，不下载替代模型，不安装依赖。原图先备份，SHA-256 为 `9dae3a3615ba9912abf77d0e0fc651ec02cb140faa1370b541a324ad71125272`；新版图 SHA-256 为 `4e07b99b5824535433848a28ef5d169ae2edf0ba14d710034abe50d2d216d8d1`。输出目录为 [harbor-models-20261201](</mnt/d/research-staging/harbor-models-20261201/>)。

**方法**：保留旧断裂、压塌的大体布局，在附近外板增加连续不齐的断边、渐消折皱和边缘厚度；鱼市只修改已经下垂的雨棚端部。四个重损仓库增加折曲残片，残片锚定实际保留的钢梁端点，并补充 UV 和顶点色。车辆保留轮胎和原点，对受损上车身局部焊接同位顶点、平滑法线，减轻旧版大三角明暗。新资产位于 `/Game/CoastalHarbor/ModelRefinement`，旧资产不覆盖。[生成器](../src/scene_build/harbor_model_meshes.py) · [UE 写入与复核](../src/scene_build/harbor_model_apply.py) · [分阶段启动器](../src/scene_build/run_harbor_models_ue.py)

**结果**：最终应用 **17 个独立网格、22 个受损对象**（6 栋建筑、8 艘船、8 辆车）；12 个完好对照不改。19 个候选曾全部导出并重开，最终库仅保留正式使用的 17 个。UE 分三批导入，保存进程 PID 23756；恢复通道控制后，最终独立重开 PID 13628。1,641 个原 Actor 身份、变换、标签与目录全部保留，1,619 个范围外或受保护 Actor 的网格、材质和碰撞快照一致。36 目标仍为三类×三档、每组 4 个。Windows 当前对象表、仓库元数据同步实际网格路径。60 张 1200×800 实拍图已解码核验，13 个旧版机位供同机位对照；车顶后半大三角阴影减轻，断船边缘不再完全直切，雨棚下垂和屋面残片可见。屋面残片首轮悬空感经实拍修为实际支撑锚定，厢式车法线二次修正后补拍。

**失败及处理**：初版轻损仓库源 FBX 细分改变非共面板的三角化，引起约 9.6 mm 射线差异；限制细分区域后，源文件对照误差降至约 0.003 mm。但 UE 对照发现磁盘源 FBX 与关卡实际旧网格碰撞不一致，不能据此证明保持通道。最终撤回 `Building_095`、`Building_098` 两个替换，恢复原有 UE 网格和材质，完整冷重开快照一致；未把这次碰撞对照记为成功。恢复脚本曾因 Windows 默认 GBK 读取 UTF-8 中文 JSON 失败，UE 退出码却为 0；显式 UTF-8、检查结果文件及冷重开后确认恢复成功。屋面残片曾因端跨锚点找不到支撑触发断言，改为就近查找同跨实际保留端点。失败日志和两套未采用候选保留，重复 `.blend1` 自动备份已清理。

**结论与边界**：模型与地图确已更新并保存，关卡技术核验通过；不等于照片级真实损伤验收。船体断边、皮卡破口及重复小屋面残片仍有程序生成和薄片感，轻损船壳在部分视角仍不突出。UE 提示部分船只高面数碰撞可能影响性能；本轮没有飞行、帧率、物理或真实灾害严重度验证。仓库开口控制采用保留原版解决，没有重新做通行放行实验。

**数据与日志**：[最终摘要](</mnt/d/research-staging/harbor-models-20261201/results/final-summary.json>) · [最终网格重开与哈希](</mnt/d/research-staging/harbor-models-20261201/mesh-verification.json>) · [UE 独立重开](</mnt/d/research-staging/harbor-models-20261201/results/harbor-verify.json>) · [原图备份](</mnt/d/research-staging/harbor-models-20261201/CoastalHarbor-before.umap>) · [建筑近景](</mnt/d/research-staging/harbor-models-20261201/results/review-Building.jpg>) · [船只近景](</mnt/d/research-staging/harbor-models-20261201/results/review-Vessel.jpg>) · [车辆近景](</mnt/d/research-staging/harbor-models-20261201/results/review-Vehicle.jpg>) · [图片检查](</mnt/d/research-staging/harbor-models-20261201/results/image-verification.json>) · [未通过的仓库碰撞对照](</mnt/d/research-staging/harbor-models-20261201/results/roof-collision.json>) · [恢复原仓库记录](</mnt/d/research-staging/harbor-models-20261201/results/passage-controls-restored.json>) · [清理记录](</mnt/d/research-staging/harbor-models-20261201/results/cleanup.json>)。完整生成、导入、保存、验证、截图及失败日志保留在同目录。

## 2026-12-01 课题六类 08+14 合成图像数据集构建

**目的**：复用 08、14 生成数据，为当前机场与海港课题筛选六类统一数据集；明确不纳入 07、09，不启动微调、推理或仿真。

**环境与参数**：服务器 237；源根 `/data/ryh2025/local/datasets/`；输出 `/data/ryh2025/local/datasets/20261201_scene_subset/`。标准库建集，已有 `ryh-lora` 环境 Pillow 12.3.0 逐图解码核验，未增依赖。类别为船只/建筑物/车辆/飞机/机库/塔台，seed `20261201`。本地复核摘要与日志保存在 `runs/datasets/20261201_scene_subset/`。

**方法**：08 六类原始入选 810 张，14 入选 648 张。读取 14 全批溯源但不将其他类别加入数据集，按参考路径和哈希递归追溯，隔离六类中已知 07 参考来源 19 张；不读取或纳入任何 07 图像/标注。08 同类别同场景号的 D0/D1/D2 绑定，每类 5 场景组验证、5 场景组测试，其余训练；14 全部仅训练，避免共用生成参考图横跨切分。记录批次限定 ID、图像/源索引哈希、依据、视角与已知部位；不复制源图、不重标、不编造 08 部位。不输出检测框或掩码。

**结果**：正式 **1,439 张**（08：810；14：629），训练 **1,259**、验证 **90**、测试 **90**；D0/D1/D2 为 **485/475/479**；船只 239、建筑物 230、车辆 248、飞机 276、机库 226、塔台 220。14 保留 nadir 480、oblique 149；08 无逐图可信视角字段，810 张标 unknown，未用关键词猜视角。6 份 level/basis 消息共 2,878 条，兼容现有训练输入结构，但尚未运行模型加载或训练。

**验证**：本地 5 项离线单测覆盖源文件不修改、输出拒绝覆盖、相同种子重现、07 参考链递归隔离、跨切分检查及答案不编造部位。服务器独立核验 **1,439/1,439 图片哈希和解码通过**，源索引/元数据指纹未改变，6 份消息及切分对应关系通过。无失败或中断的建集运行。

**结论与未验证项**：子集文件与切分可直接用于后续训练准备，不等于训练质量或泛化效果已通过。旧标签为 AI 观察，按当前可见结构规则逐图复核未做；旧训练提示词含功能性定义，与当前三档不是无条件等价。14 的 UE 历史参考图与测试目标身份未核实；08 无完整参考溯源，不能声称穷尽未知 07 祖先。验证/测试仅为 08 合成图域内留出，不证明 UE/近景/跨场景泛化。语义质量、视觉近重复及检测分割标注仍未验证，不以 17 个已反复使用的 UE 开发目标声称独立泛化。

脚本：[建集](../src/training/build_research_dataset.py) · [核验](../src/training/verify_research_dataset.py) · [单测](../tests/test_research_dataset.py) · [使用与架构说明](../docs/课题图像数据集.md)。服务器产物：`summary.json`、`counts.csv`、`manifest.jsonl`、`audit/verification.json`、`build.log`；本地复核数据：[摘要](../runs/datasets/20261201_scene_subset/summary.json) · [验证](../runs/datasets/20261201_scene_subset/verification.json) · [建集日志](../runs/datasets/20261201_scene_subset/build.log) · [单测日志](../runs/datasets/20261201_scene_subset/tests.log)。

## 2026-12-01 课题六类图像损伤分级盲审

**目的**：核对 08+14 子集的历史等级与现行可见结构分级是否一致，判断是否需要全量重标。只复核，不修改标签、切分或训练文件。

**环境与抽样**：原图来自 237，当前会话直接阅图。训练集按批次×类别×旧等级分层，每格随机抽 4 张（种子 `20261201`，共 144 张）；验证集和测试集各 90 张全查，共 324 张，未使用 07。服务器按索引核对原图哈希，生成只含匿名编号的全图阅片板。先隐藏旧等级和依据，逐图保存三档或待定及可见依据；17 张初判待定图另看原像素中心裁剪，冻结判读后才用索引关联旧标签。此前服务器模型批跑按用户要求停止并删除，未用于本次判读或统计。

**判定规则**：仅依图中可见结构，局部破损且主体连接完整为轻损，主体/关键结构或大面积破坏、整体失稳为重损；看不清时保留待定。没有用仓库模型判级。这是一次单阅片者的 AI 复核，不是专家真值。

| 范围 | 张数 | 与旧等级一致 | 有分歧 | 待定 |
|---|---:|---:|---:|---:|
| 训练抽查 | 144 | 135 | 8 | 1 |
| 验证全查 | 90 | 86 | 4 | 0 |
| 测试全查 | 90 | 86 | 2 | 2 |
| 合计 | 324 | 307 | 14 | 3 |

**结果与结论**：一致率 94.8%（307/324，待定计入分母，不是模型准确率）。14 个分歧均为下调候选：7 张旧重损飞机的可见缺损主要局限在翼尖或翼缘、翼根与大部分翼面仍连续，盲审判轻损；另有 7 张旧轻损（6 船、1 塔台）没有辨认出明确可见损伤，盲审判完好。待定 3 张（2 船、1 塔台）。建议先由人工裁决 17 张候选，优先裁决验证/测试中的 8 张，再按同类边界追加训练样本复核；当前不足以要求全量重标，也不足以认证其余样本的旧标签、部位或依据。未评测实际训练效果或 UE 泛化。

**复核材料**：[统计](../runs/datasets/20261201_scene_subset/direct_review/summary.json) · [逐图对照（含初判、复看结果和分歧标记）](../runs/datasets/20261201_scene_subset/direct_review/comparison.csv)。阅片板、裁剪图和中间记录已按要求清理。

### 2026-12-01 定向追加盲审与留出图裁决准备

**目的与方法**：查清首轮出现分歧较多的旧标飞机重损和船只轻损是否值得单独复核。固定种子 `20261202`，先打乱 8 张留出候选；在 08、14 各批次的飞机 D2、船只 D1 训练样本中排除首轮已阅样本，每组按 UID 排序后随机再抽 6 张，合计 24 张并打乱阅片顺序。237 原图按 SHA-256 核对后以匿名编号保存为 RGB PNG。本会话直接看图，复看 4 张原像素全图，冻结判读记录后才关联旧标签。WSL 默认 Python 缺 Pillow，转用已有 `airsim` 环境制作阅片板；未安装依赖，也未调用仓库模型。

| 加抽训练样本 | 张数 | 一致 | 分歧 | 待定 |
|---|---:|---:|---:|---:|
| 08 飞机旧标重损 | 6 | 2 | 4 | 0 |
| 14 飞机旧标重损 | 6 | 6 | 0 | 0 |
| 08 船只旧标轻损 | 6 | 6 | 0 | 0 |
| 14 船只旧标轻损 | 6 | 6 | 0 | 0 |
| 合计 | 24 | 20 | 4 | 0 |

**结论与未验证项**：4 张分歧都出在 08 飞机组，图上缺损集中在翼尖或外翼末端，翼根和大部分翼面仍连续，盲判为轻损，列为人工复核候选，不直接改标。建议优先复核 08 飞机旧标重损，不全库重标；每组仅 6 张，且是定向抽样，结果不能当作全库错标率或证明其他组无问题。验证、测试各 4 张已准备匿名图和空白裁决表，尚未获独立人工裁决。正式 manifest 的 SHA-256 与首轮一致；服务器只读复核通过 1,439 张图像哈希、全部切分以及 6 份 VLM 导出的 2,878 条记录。本次未重新解码整库，未修改标签、切分或训练文件，也未训练。

**复核材料**：[训练对照](../runs/datasets/20261201_scene_subset/direct_review/followup/train_comparison.csv) · [统计](../runs/datasets/20261201_scene_subset/direct_review/followup/summary.json) · [服务器核验日志](../runs/datasets/20261201_scene_subset/direct_review/followup/dataset_recheck.log)。裁决包初次打包因源时间戳早于 1980 失败，统一压缩包内时间戳后通过完整性校验，图像字节不变。匿名裁决包、解压副本、空白表及其他中间产物已按要求清理。

### 2026-12-01 留出图人工判读回收与对照

**目的与方法**：对之前筛出的 8 张 08 批留出候选（验证 4、测试 4）收回独立人工判读。WSL 本地用 Python 标准库校验 CSV 的编号、图名和唯一性；原件逐字节归档。H05 的依据中有未加引号的半角逗号，只在解析时将其还原到同一字段。回收之后才关联旧标签和首轮盲判，逐图回看匿名 PNG；原判、原话和复核建议分列保存。未运行仓库模型。

**结果**：H02（验证）和 H03（测试）人工与首轮盲判均为轻损，旧标重损，列为备选改标；可见依据为局部外翼破损而非整翼断裂。H01、H04（验证）人工填完好，但复看可见甲板盖件的局部异常，建议暂留旧标轻损，并记录首轮漏看。H08（验证）人工填“无”但写到甲板缺口，复看支持局部破损，建议保留旧标轻损。H05（测试）填完好但写明看不清，建议待定。H06（测试）人工和旧标均为重损，首轮判轻损；暂留旧标，保留轻重边界分歧，不以“无法飞行”为依据。H07（测试）远景无法可靠区分中央开口是正常舱口还是破坏，建议待定，不写成船壳断开。

**结论与限制**：本次只生成复核建议，未将任何一条写入正式标签或切分，亦未训练。8 张是有争议的候选，不能据此估计整套留出集的准确率；待定样本不宜直接当作三分类真值。[最终逐图对照](../runs/datasets/20261201_scene_subset/direct_review/followup/holdout_human_comparison.csv)保留了人工原判、原话和复核建议；本地归档的回传表副本与接收过程日志已按要求清理。

### 2026-12-01 课题六类 08+14 子集 Qwen3.5-9B LoRA 基线

**目的**：先验证训练链路，再用 08+14 子集建立“可见依据 + 三档等级”的单轮训练基线。与历史适配器分开，从 9B 基座新建 LoRA；不引入 07、不改原始标签和切分、不读取测试集做推理或选点。

**环境与参数**：237 RTX PRO 6000 Blackwell（96 GB），已有 `ryh-lora` 环境，离线 BF16 `Qwen3.5-9B-hf`，`train/scripts/train_lora.py`；训练 1,259 张、验证 90 张。`basis`，seed `20261201`，LoRA `r=8`、`alpha=16`、dropout `0.05`，学习率 `5e-5`，batch 1、梯度累积 8，冻结视觉塔。先跑 10 次更新，检查逐步损失有限且适配器可读；通过后从基座新建适配器跑 1 epoch（158 次更新），用 `val_a` 计算验证损失。

**结果**：14:42（UTC+8）启动的 10 步短测通过，训练计时 41.3 秒，末步损失 2.693169。短测在轮中主动截断，不计算验证损失。正式训练 14:43:35 从基座启动，14:54:53 完成并通过核验；训练计时 672.0 秒（含轮末验证），全部 158 步损失均有限，末步损失 2.050633，90 张验证图的答案损失为 2.113167。LoRA 权重文件可打开，`adapter_best_a` 与 `adapter_epoch_1` 指向同一训练轮的保存结果。可训练参数 7.47M，占 0.079%。运行使用 `causal_conv1d` 的 PyTorch 回退实现，未安装新依赖；无失败或中断，短测按预设步数停止。

**结论与未验证项**：单轮训练、验证损失计算与保存链路已跑通；`val_a_loss` 是答案 token 损失，不是三分类准确率，也不证明优于基座或旧 LoRA。未跑测试集、未测跨场景或 UE 抵近图表现，未改原数据或标签。服务器产物根 `/data/ryh2025/local/train/runs/`，短测和正式目录分别为 `20261201_scene_subset_basis_smoke10` 和 `20261201_scene_subset_basis_e1`；正式适配器为 `20261201_scene_subset_basis_e1/adapter_best_a`。本地 [完整训练日志](../runs/training/20261201-scene-subset-basis/console.log)。

### 2026-12-01 课题六类 90 张验证图：基座与新 LoRA 同卷对比

**目的与设置**：确认单轮微调后的三档判级是否改善，而不是用答案 token loss 推断准确率。237 的 `ryh-lora` 环境，BF16 `Qwen3.5-9B-hf`、不带适配器与带 `20261201_scene_subset_basis_e1/adapter_best_a` 两组，在同一组 90 张 08 批 `val_a` 图像上使用相同 `basis` 提示词和解码参数：关闭思考、贪心解码、最多生成 384 tokens、重复惩罚 1.05。逐图匹配 UID，预检确认训练和验证不共享 UID、场景组或图像哈希。第一次预检因旧评测入口要求 `meta.scene` 而停止在加载模型之前；在评测专用副本补入 manifest 的场景组字段后运行完成，未改动数据源、提示词或脚本。该字段不传给模型。

**结果（原标签）**：基座 71/90（78.9%，Macro-F1 0.7816），新 LoRA 86/90（95.6%，Macro-F1 0.9555）；净增 15 张、16.7 个百分点，没有把基座已判对的样本判错。两组 90/90 等级均可从 JSON 提取、无截断，推理分别耗时 127.0、108.4 秒。飞机组件从 11/15 到 13/15：原标重损的 5 张中，判对从 2 到 3，另有 2 张仍判轻损；轻损从 4/5 到 5/5。新 LoRA 另有两张原标轻损船判为完好。只按既有复核建议将验证图 H02 从重损视为轻损做敏感性核算时，基座 72/90，新 LoRA 87/90，净增不变；没有实际改标。

**结论与限制**：本次证明对当前 08 批合成验证图，单轮 LoRA 的分级与标签更一致，不能外推到 UE 抵近图或跨场景。未对全部可见依据做人工评分，也未比较旧 LoRA 或运行测试集。[运行日志](../runs/evaluation/20261201-scene-subset-val-a/console.log) · [基座逐图结果](../runs/evaluation/20261201-scene-subset-val-a/base/predictions.csv) · [新 LoRA 逐图结果](../runs/evaluation/20261201-scene-subset-val-a/new_lora/predictions.csv) · [配对及标签敏感性统计](../runs/evaluation/20261201-scene-subset-val-a/comparison_summary.json)。

## 2026-12-01 八机型三档飞机外观展示区落地

**目的、环境与参数**。完成用户提供的八种 GLB 飞机的静态外观副本及 UE 机场展示区。Windows Blender 5.0.1 / UE 5.2，GLB 尺寸乘 0.1；保留原 UV、三张 1024×1024 贴图，Cycles 32 采样、降噪、1200×900，每套拍整机、俯视和近景。八种原始 GLB 的 SHA-256 均与各自三档生成记录一致。D0/D1/D2 表示合成外观档位。

**方法**。在飞机本体接入偏心压陷、渐消弯折、短撕口与附着卷边；修改前外壳 BVH 用于采样曲面内衬。轻损内衬加深并去掉凸出的支撑条，内衬限定在破口附近。A-10 首版跨过翼身凸起构件，出现不自然长条，改为平整翼面上的两处局部区域并单独重做三档。FBX 导出 `DamageWear` 顶点色，UE 材质以 R 通道混合原贴图与露底色，法线和金属粗糙度按原材质配方导入。资产分四批导入空地图，FBX 和配方的签名存入 UE 资产元数据供重复执行核对。

**文件与关卡验证结果**。24 个 `.blend` 均独立重开、24 个 FBX 均重新导入，通过有限坐标、UV、三张内嵌贴图、尺寸及受损版顶点色检查；每种机型三档几何哈希各不相同。机场原图先备份，再在 X=280/314/348 米、Y=80–290 米的连续地面按八行三列布置。五点地面射线、障碍包围盒与对象间距检查通过。保存进程 PID 3156，独立重开验证进程 PID 26468；24 个唯一 Actor，D0/D1/D2 各 8 架，底部距地面误差均为 0 米，已有 7,929 个 Actor 的标签、目录、变换、网格及材质快照完全一致。原有正式目标清单不变，展示区独立记录在[外观素材清单](../data/metadata/scene_targets/airport_appearance_display.json)。

**失败与验证边界**。首个长生成批次退出 143，已保存 18 套；保留日志并用检查点续做其余机型和 A-10 修正版，续跑退出 0。首批 UE 导入的外层命令也曾退出 143，但 UE 已写出六资产完成记录，后续独立进程核对了磁盘上的实际资产。其余阶段以新产生的结果文件和冷重开核验判断成功。首轮截图启动采用 `ExecutePythonScript`，注册回调后 UE 自动退出，没有产出图像；启动器根据缺少新结果正确报失败，随后改为 `ExecCmds=py` 保持编辑器运行，等待加载完成并逐帧截图。UE 仍报告部分网格近零或退化切线；局部翻边、内衬边缘仍有多边形感和薄片感。文件与关卡检查通过不等于真实损伤外观已达照片级；未进行力学、真实严重度标定或飞行实验。

**复核材料**：[24 套文件与哈希](</mnt/d/research-staging/aircraft-textured-20261201/results/production-verification.json>) · [原始 GLB 完整性](</mnt/d/research-staging/aircraft-textured-20261201/results/source-integrity.json>) · [独立重开 UE 核验](</mnt/d/research-staging/aircraft-textured-20261201/results/display-verify.json>) · [原地图备份](</mnt/d/research-staging/aircraft-textured-20261201/results/Airport-before-display.umap>) · [第一生成批次日志](</mnt/d/research-staging/aircraft-textured-20261201/results/production-library.log>) · [续跑日志](</mnt/d/research-staging/aircraft-textured-20261201/results/production-remaining.log>)。UE 实拍完成 41 张 1200×800 PNG（总览 1、整机 24、近景 16），文件名唯一、尺寸及文件哈希核对通过；截图前后地图 SHA-256 保持 `30faea5d7883578de92d6986aa03dfb9b906585faf9f0227607d2882d66142bd`。已查看总览、整机和八机型两档近景汇总，能看到原贴图、破口及周围变形；轻损在整机距离仍较弱，局部边缘有薄片感，未宣称外观逼真度全部过关。截图外层命令曾退出 143，Windows UE 子进程继续完成全部回调并正常退出，最终按 `views.json`、41 张实际图片及地图哈希独立核验。[关卡总览](</mnt/d/research-staging/aircraft-textured-20261201/results/ue-display/display-overview.png>) · [重损近景汇总](</mnt/d/research-staging/aircraft-textured-20261201/results/ue-display/review-D2.jpg>) · [轻损近景汇总](</mnt/d/research-staging/aircraft-textured-20261201/results/ue-display/review-D1.jpg>) · [图片核验记录](</mnt/d/research-staging/aircraft-textured-20261201/results/capture-verification.json>)。清理本次 `.blend1` 自动备份、临时探测脚本、原始坐标副本及续作状态文件，保留最终素材、必要生成器快照、地图备份和全部有效日志；明细见[清理记录](</mnt/d/research-staging/aircraft-textured-20261201/results/cleanup.json>)。

## 2026-12-01 本地贴图飞机三档损伤候选制作（未验收）

**目的、环境与参数**。按用户提供的八种飞机 GLB 制作 D0/D1/D2 外观副本，原始文件不变；不使用同目录的 AIM-9。Windows Blender 5.0.1，原尺寸统一乘 0.1，保留 UV 与三张 1024×1024 内嵌贴图。Cycles 32 采样、降噪、1200×900，相同机位分别拍全机、俯视和近景。[脚本](../src/scene_build/airport_local_aircraft.py)

**方法与当前结果**。最初尝试整齐断翼和顶点弯折，视觉检查发现三角尖片、规律锯齿与变形轴高度错误，均未验收。参照用户给定外观图改为局部外壳缺失、周边凹陷、压皱及附着卷边；按机型分别指定不对称区域，并从当地外壳采样高度。旧候选八种各三档共 24 套均已生成，并在 Blender 5.0.1 逐个重开核验 UV、三张 1024×1024 内嵌贴图、材质、有限顶点坐标与不同分档的几何哈希；三档各不相同。汇总图检查发现重损仍像外壳挖洞、轻损取景遮挡，均未外观验收。续做 F-16 样板，增加附着卷皮、短撕裂、局部磨损顶点遮罩及对准损伤区域的机位；仍存在破口偏平滑、内部不够可信等限制。修订版八种三档一次性生成已正常结束（退出码 0，约 11 分 43 秒），逐档保存完成记录；24 套均在 Blender 5.0.1 重开通过，检查三张内嵌贴图、UV、材质、有限坐标、不同分档几何哈希、DamageWear 属性与附着翻皮记录。外观复查仍不通过：部分重损残皮薄片化，内部层次不足；F-16、Su-57 轻损偏弱。当前完整候选库保留，不继续盲目批量重算，不导入机场或视为正式评测素材。

**失败与验证边界**。早期导入尝试遇到配置生成字段类型错误、缺少配置文件与历史配套 Actor 标签断言，未保存关卡。机场地图与备份 SHA-256 均为 `8509bac115233dc4856c493468df52f05ca8e96aef811bf01495ac782a520a34`；已有正式目标清单未更新。Blender 初次模块加载失败通过显式脚本路径修正。外观分档未经结构力学、适航或真实灾害严重度标定；本轮不进行 UE 导入、飞行或评估验证。

**数据与日志**。工作目录为 [Windows 制作目录](</mnt/d/research-staging/aircraft-textured-20261201/>)，其中 `library/<机型>` 为恢复整理后的旧候选，`revised-library` 为已生成但外观未通过的修订候选，`results/revised-verification.json` 为修订版 24 套重开核验记录，`results/revised-D1-review.jpg` 和 `revised-D2-review.jpg` 为修订版核对图；`results/library-verification.json` 为旧候选 24 套重开核验记录，`results/D1-eight-models.jpg` 和 `D2-eight-models.jpg` 为旧候选核对图。旧后台命令因 Bash 双引号内反斜杠转义 `$slug`，输出落在字面目录 `library$slug` 且未正确传入筛选机型，重复运行整批后达到后台超时；已整理旧成果、重建完整清单，并改为不含循环拼接的单次命令。`results/` 保留失败、渲染日志和原地图备份。旧版草稿不作为正式素材；修订结果在任务结束后补记。

**D1 辨识度修订**。用户指出凹陷式 D1 肉眼难以区别完好版后，改为局部凹陷叠加小撕口与相连翘皮，先只生成 F-16 的 D0/D1 样板，不重做 D2、不更新全库或 UE。Windows Blender 5.0.1、Cycles 32 采样、1200×900，同灯光、同机位对照。D1 实际删除 137 个面、修改 4597 个顶点，记录 2 处附着翘皮；名义撕口范围约 0.786×0.205 米（生成参数，不是测量真值）。近景可区分完好与受损，但破口内部偏黑、边缘生硬，逼真度仍未通过，亦未独立重开或完成中远距辨识验证。[同机位完好图](</mnt/d/research-staging/aircraft-textured-20261201/d1-tear-sample/Local_f_16_D0_detail.png>) · [同机位 D1 图](</mnt/d/research-staging/aircraft-textured-20261201/d1-tear-sample/Local_f_16_D1_detail.png>) · [样板与几何记录](</mnt/d/research-staging/aircraft-textured-20261201/d1-tear-sample/>) · [运行日志](</mnt/d/research-staging/aircraft-textured-20261201/results/d1-tear-sample.log>)

**2026-12-01 独立涂漆薄板外观试验**。目的：判断拉远时局部变形是否可见、拉近时撕边是否像金属。不使用飞机模型。Windows Blender 5.0.1、Cycles 28 采样、960×600；同光照与视角，以两种正交取景宽度渲染。首轮连续卷边过于圆滑；次轮改分段翻折与局部露底，重开 `.blend` 检查网格面数、内衬和相机，成功渲染整板图。整板可见撕口，内衬不再全黑；整体仍偏平、折边仍显波浪，不作为真实损伤或飞机资产验收。[近景](</mnt/d/research-staging/panel-study-20261201/panel-detail.png>) · [整板](</mnt/d/research-staging/panel-study-20261201/panel-context.png>) · [源文件](</mnt/d/research-staging/panel-study-20261201/panel.blend>) · [首轮日志](</mnt/d/research-staging/panel-study-20261201/render.log>) · [次轮日志](</mnt/d/research-staging/panel-study-20261201/folds.log>)

**2026-12-01 续试：遮住撕口检查整板变形。** 复用上一版独立薄板、灯光、材质与相机，Blender 5.0.1 / Cycles 28 采样 / 960×600。仅改变外板顶点高度：偏向一侧的压陷、5 道长度和方向不同的折痕；同时下凹局部内衬以留间隙。44886 个外板顶点的 XY 保持不变，通过顶点高度间隙断言、保存及重开渲染检查。新旧整板图用同一矩形 (327,241)–(631,353) 遮住撕口。目视：旧版遮挡外接近平整，新版仍可见左侧压折和右侧斜折；近景几条折线仍太直，未通过真实外观验收。不是盲测或力学验证；未更新飞机或 UE。[旧版遮挡](</mnt/d/research-staging/panel-study-20261201/crease-review/previous-masked.png>) · [新版遮挡](</mnt/d/research-staging/panel-study-20261201/crease-review/masked.png>) · [新版近景](</mnt/d/research-staging/panel-study-20261201/crease-review/detail.png>) · [可编辑样板](</mnt/d/research-staging/panel-study-20261201/crease-review/panel.blend>) · [生成日志](</mnt/d/research-staging/panel-study-20261201/crease-review/run.log>)

## 2026-12-01 新机场与海港编辑器截图：基座与新 LoRA 对照

**目的与环境**：用已有 UE 5.2 编辑器截图检查新 LoRA 相对基座能否改善场景内判级。237 RTX PRO 6000，`ryh-lora` 环境、BF16 Qwen3.5-9B，比较基座和 `20261201_scene_subset_basis_e1/adapter_best_a`。沿用合成验证的 `basis` 提示词，关闭思考、贪心解码、最多 384 tokens、重复惩罚 1.05。

**方法**：从现有截图取机场 12 张（7 张为替换后飞机的全机截图）和海港 12 张，一目标一图，不混入替换前飞机或重复近景。以场景目标 ID 和机位记录匹配布置标签，服务器核对 24 张图片的 SHA-256。推理仅用匿名图片和提示词，标签留在评分端。完好/轻损/重损共 5/5/14 张，海港 12 张全受损。首轮传输和推理启动曾遇 SSH 握手中断，重试后两组完整结束；无输出截断，均解析 24/24。

| 三档判对 | 基座 | 新 LoRA |
|---|---:|---:|
| 机场 | 6/12 | 7/12 |
| 海港 | 2/12 | 7/12 |
| 合计 | 8/24 | 14/24 |

**结果与结论**：新 LoRA 改对 8 张、改错 2 张，净增 6 张。把轻损和重损合并为受损时，检出从 6/19 到 13/19，完好误报从 0/5 到 1/5（`Survey_Hangar_10` 被判为重损）。7 张飞机图的三档结果均为 3/7，判对的均为完好，4 张受损图两组都判完好。说明这批截图上主要改善了海港受损目标识别，不能据此认为机场飞机损伤已能识别。标签是目标布置档，不保证单张图能看到相应损伤；未区分取景和模型导致的漏判，未核实训练参考图资产与目标完全独立。未测全 72 个对象、海港误报率、R1/R2 采集图或飞行闭环，未改数据及权重。

**材料**：[图像和标签清单](../runs/evaluation/20261201-ue-scene-screenshot-probe/manifest.csv) · [基座逐图结果](../runs/evaluation/20261201-ue-scene-screenshot-probe/base/predictions.csv) · [新 LoRA 逐图结果](../runs/evaluation/20261201-ue-scene-screenshot-probe/new_lora/predictions.csv) · [配对汇总](../runs/evaluation/20261201-ue-scene-screenshot-probe/comparison_summary.json) · [完整日志](../runs/evaluation/20261201-ue-scene-screenshot-probe/console.completed.log)。

### 旧 08 LoRA 同图补跑

**设置与验证**：同日用旧 `08_basis/adapter_best_b` 补跑前述 24 张截图。基座、匿名图片、`basis` 提示词、解码设置与评分口径不变。逐图核对编号和标签，24/24 可解析、无截断，推理约 27 秒；未修改原始数据、标签或权重。

| 指标 | 基座 | 旧 LoRA | 新 LoRA |
|---|---:|---:|---:|
| 三档判对（合计） | 8/24 | 12/24 | 14/24 |
| 三档判对（机场） | 6/12 | 7/12 | 7/12 |
| 三档判对（海港） | 2/12 | 5/12 | 7/12 |
| 检出受损（不区分轻重） | 6/19 | 16/19 | 13/19 |
| 完好误报 | 0/5 | 2/5 | 1/5 |
| 受损飞机检出 | 0/4 | 2/4 | 0/4 |

**结论与限制**：旧 LoRA 检出受损更多，但把 7/14 张重损判成轻损（新 LoRA 为 2/14）；新 LoRA 多判对 2 张三档等级，差额全部来自海港。旧 LoRA 检出的两张受损飞机中一张正确判轻损，另一张重损被判轻损，同时误报一张完好飞机。不能用这批截图确定实飞性能或海港误报率，也不能排除取景和资产来源的影响。[旧 LoRA 日志](../runs/evaluation/20261201-ue-scene-screenshot-probe/old_lora.log) · [旧 LoRA 逐图输出](../runs/evaluation/20261201-ue-scene-screenshot-probe/old_lora/predictions.csv) · [三组逐图与汇总](../runs/evaluation/20261201-ue-scene-screenshot-probe/three_way_summary.json)。

**同日清理**：本地删除 3 份重复或已记录的临时日志（6,600 字节）；237 删除 10 步短测适配器、经哈希确认与 `adapter_best_a` 完全相同的 `adapter_epoch_1`、两份临时评测输入及 24 张核对过哈希的截图副本（32 个文件，89,331,838 字节）。保留短测和正式训练指标、旧 LoRA、正式 `adapter_best_a`、本地截图原件、场景清单、逐图预测和完整日志。已核对正式索引及保留权重哈希；重跑截图评测需从本地原图重新暂存输入。

## 2026-12-01 机场新增飞机网格去重与损伤细化

**目的与环境**。在 UE 5.2 的 Airport 关卡中更新 `Survey_Aircraft_09–15`。素材来自 Tevy 的三套 CC0 网格和 vinish.dev 的四套 CC BY 4.0 网格，下载原件、来源许可和散列一并归档。使用 Blender 3.6.23 调整局部蒙皮与断边，导出真实尺度静态 FBX，再用 UE Python 导入源材质和几何。[素材出处](../data/metadata/scene_targets/fighter_sources.json) · [建模脚本](../src/scene_build/airport_fighter_meshes.py)

**方法与结果**。新增部分采用三种不同的完好外形、两种轻损外翼折皱、两种重损断翼。重损网格加入不规则边界、翻卷蒙皮和残留内部构件，完整翼展相对原网格分别减少 2.4773 m 与 2.2335 m。冷启动核对机场 36 个对象的身份、位置与等级，7 架替换飞机均通过地面探测。15 架飞机绑定 15 个不同网格，合计 9 种基础外形。飞机三档仍各 5 架，整张机场地图三档各 12 个。[几何记录](../runs/scenes/20261201-fighter-diversity/fighter-geometry.json) · [重载核验](../runs/scenes/20261201-fighter-diversity/verification.json) · [机场真值表](../data/metadata/scene_targets/airport.json)

**验证边界**。首轮拍摄发现座舱玻璃缺少透光，补上透明材质后重新保存、重载和拍摄全机及损伤近景。部分 FBX 仍报近零切线基底警告。此次验证覆盖网格、贴图、可见外观和布置，未开展新增机体的飞行控制验收。[全机实拍](../runs/scenes/20261201-fighter-diversity/aircraft/) · [损伤近景](../runs/scenes/20261201-fighter-diversity/details/) · [导入与验证日志](../runs/scenes/20261201-fighter-diversity/logs/)

## 2026-12-01 机场与海港 36 目标三档均衡

**目的与环境**。用 Windows UE 5.2 的 `project_520` 单独布置三档损伤评测目标。机场包含飞机、机库、塔台，海港包含建筑、船只、车辆。每张地图各 36 个，无损、轻损、重损各 12 个，类别内同样均衡。大纲路径为原 `采集与抵近目标` 下的 `36目标评测`。主体 Actor 使用 `ResearchTarget36` 标记，配套 Actor 在真值里列为组件，不重复计数。[机场真值](../data/metadata/scene_targets/airport.json) · [海港真值](../data/metadata/scene_targets/coastal_harbor.json)

**方法**。机场复用 19 个历史对象和 7 个完好环境对象，另放置 10 个对象。机场加入来自 FlightGear C172P 项目的公开模型，经 Blender 3.6 保留原 UV，从完整外壳派生局部翼尖弯折及主翼外段断失两个变体。海港在原编号位置替换 10 个背景对象网格，制作 4 栋大范围屋面缺失棚房、4 艘船体断裂或上层结构压塌的船、2 辆车顶折裂车辆。每个船只损伤档均有 2 艘水上船和 2 艘搁浅船。逐目标记录等级、部位、网格来源、判定证据和任务准备状态，通行状态沿用独立入口几何真值。[C172P 来源与哈希](../data/metadata/scene_targets/asset_sources.json) · [场景数量及重载核验](../runs/scenes/20261201-balanced-targets/verification.json)

**结果与限制**。重开两张地图确认各 36 个实际 Actor、各等级 12 个，网格绑定与目录一致。检查了机场 26 个复用对象、海港 36 个编号对象的原点，偏差小于 2 mm。首轮海港导入发现 Blender 默认对象混入，清空场景后重新导出。首轮重载复核遗漏了骨骼网格组件，补齐读取路径后通过。机场纹理重试按 UE 实际导入路径绑定。此次验证为建模、静态重载和编辑器取图，新增对象仍需采图和飞行验收；同源网格变体的 `appearance_family` 用于后续划分评测。[机场复拍](../runs/scenes/20261201-balanced-targets/airport/) · [海港复拍](../runs/scenes/20261201-balanced-targets/coastal_harbor/) · [重载与修复日志](../runs/scenes/20261201-balanced-targets/logs/)


## 2026-12-03 双场景 18 目标俯视外观精修

目的：提升指定港口 12 个、机场 6 个目标在近景和 30/45 m 俯视下的损伤辨认度，保留完好对照、既有 Actor 变换和 Task-2 入口。环境：UE 5.2、Blender 5.0.1、WSL airsim Python；仅本次 18 目标、54 张最终 1920×1080 截图；导入容差 5 cm，无 UE 回导表面比对或全 Content 巡检。方法与逐项返修、来源、参数、数据和日志见[完整实验记录](/mnt/d/research-staging/overhead-polish-20261203/DELIVERY_REPORT.md)。

结果：正式地图保存及分别冷重开通过，港口 9 个补充 Actor 迁入正式目录，028/029 等级对调，仓库与 Windows 清单及机场沿线任务 SHA 同步。262 项单测在 RuntimeWarning 作为错误的条件下全部通过（14.223 s）；[单测日志](/mnt/d/research-staging/overhead-polish-20261203/logs/unittest.log)。首轮仅有历史坐标精度的完全相等断言失败，已按 5 cm 约定同步；构建、导入映射及骨骼网格保护检查的修正均记录于完整实验记录。

结论与未验证项：18/18 通过本次编辑器 RGB 自检，D2 及 004 曾据图返修；098 保留约 6.5 × 6.3 m 入口，169 点粗检无阻挡。未做实飞、RGB-D 或物理损伤校准，部分素材仍有多边形感。没有 git commit/push。

## 2026-12-03 双场景 13 个 D0 → D1 均衡化

目的与环境：将指定港口 8 个、机场 5 个 D0 制作为单侧、外围或局部 D1，保留舱室与主结构，并保留其余 91 个主体/道路记录。环境为 UE 5.2、Blender 5.0.1、WSL airsim Python；直接复用上次轻量管线。导入命名空间限于 `/Game/D0ToD1Balance20261203/{Harbor,Airport}`。源 FBX、UV、材质槽和原点保留，尺寸/底面容差 5 cm；只核对本次 13 个 Actor，未进行密集采样、回导表面比对、全 Content 散列或全场景字段巡检。[完整交付报告与管线](/mnt/d/research-staging/d0-to-d1-balance-20261203/DELIVERY_REPORT.md) · [模型及来源数据](/mnt/d/research-staging/d0-to-d1-balance-20261203/models/manifest.json)

方法：从 UE 导出 13 个源网格，在 Blender 局部撕裂、凹陷或折弯；临时替换原 Actor 拍摄近景、30 m/45 m 俯视共 39 张 1920×1080 图，拼图逐张目检通过后保存。俯视高度相对目标 bounds 中心，视场角为房屋 60°、船/飞机 48°、车辆 30°；不视为固定传感器检出率实验。首轮渔船甲板破损不够明显、049 太贴近山墙、飞机外围缺口偏细，均返修；第二轮 F-22/F-35 切口触及上方垂尾，按蒙皮高度限界重建、恢复垂尾后重拍。Vessel_015 切口后移避开驾驶楼，船近景扩大视场保留全船。[返修记录](/mnt/d/research-staging/d0-to-d1-balance-20261203/results/review-iterations.json) · [港口最终拼图](/mnt/d/research-staging/d0-to-d1-balance-20261203/results/harbor-8-review.jpg) · [机场最终拼图](/mnt/d/research-staging/d0-to-d1-balance-20261203/results/airport-5-review.jpg)

结果：13/13 通过本次编辑器 RGB 外观自检，核心结构保留；源尺寸包络最大误差约 9.54e-7 m、底面 0 m，UE 导入包络最大误差约 1.40e-6 m。保存前备份两张原地图，SHA 与指定基线一致；保存后分别独立进程冷重开，13 个网格绑定、标签和变换通过，SHA 为港口 `ff49aa585b56bab2bde6b99276496020e1717f3b902e53bcda7126399ff80a28`、机场 `96c240044a3afd169a1766832928bc0dd4bdfca5b123761b7098188dd536fb41`。[港口冷重开](/mnt/d/research-staging/d0-to-d1-balance-20261203/results/harbor-verify.json) · [机场冷重开](/mnt/d/research-staging/d0-to-d1-balance-20261203/results/airport-verify.json)

元数据与验证：港口 D0/D1/D2 为 8/16/21（建筑 4/5/9、船只 2/6/5、车辆 2/5/7），机场主体为 12/18/23（飞机 5/11/16、机库 5/5/5、塔台 2/2/2），机场道路为 2/2/2，双场景 104 目标合计 **22 D0 / 36 D1 / 46 D2**（受损占比 78.8%，D1:D2 ≈ 1:1.28）。仅同步指定 8 条港口环境记录的网格、状态和证据字段；11 对仓库/Windows 文件逐字节一致。原有 22 架飞机历史证据不变，新增 5 架没有伪造历史字段；其余 91 个目标及环境余下 247 条受保护记录的指纹通过单测。指定命令在 RuntimeWarning 作为错误的条件下运行，263 项单测全部通过（14.556 s）；`git diff --check` 通过。[单测日志](/mnt/d/research-staging/d0-to-d1-balance-20261203/logs/unittest.log) · [一致性检查](/mnt/d/research-staging/d0-to-d1-balance-20261203/results/final-consistency.json)

结论与未验证项：13/13 已通过主控二次逐张复看验收（近景与 30/45 m 俯视损伤线索清晰，核心舱室与主结构保持完好，未越界至 D2），完成双场景静态外观冻结、清单同步与提交推送准备。尚未开展新一轮实飞、RGB-D、碰撞通行或物理损伤标定；部分源/新 FBX 仍报告退化切线警告，最终 RGB 未见纹理丢失；详细限制见交付报告。最终一致性脚本首次因 Windows 路径未转反斜杠而失败，修正后通过，未影响地图和资产。
