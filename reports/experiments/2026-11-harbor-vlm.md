# 2026 年 11 月实验归档：沿海渔港构建、三类任务实飞与 VLM 评测（11/23–11/30）

> 本文件原样保留 2026-11-23 至 2026-11-30 沿海渔港场景、抗风伺服实飞与 VLM 评测共 25 节完整实验记录。 返回主索引与最新记录：[EXPERIMENTS.md](../EXPERIMENTS.md)。

## 2026-11-23 沿海渔港灾后关卡构建与单机取图验收

**目的。** 在独立民用场景中提供建筑、水上船、搁浅船及道路车辆的巡查样本，并验证同一研究平台可以读到彩色图和深度图。

**环境与参数。** Windows `project_520`、UE 5.2.1、ProjectAirSim、RTX 4060 Ti 8 GB；WSL 通过 Windows 网关 172.21.192.1 运行 `airsim` Python 环境。研究区域为 2 km × 2 km 的灾后静态关卡。采用单机 FrontCamera、90° 水平视场、30° 下俯，RGB 1920×1080、深度 640×360。[场景与素材](../../docs/沿海渔港关卡.md) · [场景配置](../../configs/simulation/scene_coastal_harbor.jsonc)

**方法与结果。** 将地图保存为 UE 原生关卡，再用独立编辑器进程重开。本轮读取到 120 栋建筑、40 艘船（32 艘在水上、8 艘搁浅）、120 辆车；32 个重点对象均能按编号定位。5 处垂直碰撞射线检出了陆地 0.00 m、海面 −2.65 m、岸壁平台 +0.17 m、浮桥 −1.72 m 和街道 +0.09 m。按模型凸包支撑点调整了 8 艘搁浅船和 2 辆侧翻货车的接地高度，输出调整量。保存了 10 个 UE 视角。随后启动 Windows 独立游戏进程，在搁浅港作船 `Vessel_035` 的已知观察点取回三组相互独立的 RGB-D，每组双路时间戳一致。末帧有效正深度占比 100%，全图中位深度 24.172 m；该数值包含岸滩背景。[重开清点和碰撞检查](../../runs/scenes/20261123-coastal-harbor/scene-check.json) · [接地几何记录](../../runs/scenes/20261123-coastal-harbor/ground-contact.json) · [原生画面](../../runs/scenes/20261123-coastal-harbor/views/) · [相机记录](../../runs/scenes/20261123-coastal-harbor/simulation/check.json) · [无人机前摄](../../runs/scenes/20261123-coastal-harbor/simulation/front-rgb.jpg) · [原始深度](../../runs/scenes/20261123-coastal-harbor/simulation/front-depth.npz)

**修正与结论。** 首次导入时出现材质引脚名称、引擎纹理查找和 FBX 自动后缀不匹配，修正后完成导入。第一轮近景存在过重阴影、窗户不透明和部分船体离地，随后调整了天空补光、玻璃材质和接地点。首次加载时 UE 仍在编译着色器，部分画面出现灰色棋盘格。最终编辑器复核显式等待资源编译完成；单机取图入口在已知观察点检查红色船底漆显色，再验收三组同步图像。D3D12 离屏编辑器报告过已处理的交换链警告，完成截图与保存。当前结果支持加载场景、识别对象编号和相机采集；多机性能、自动巡查成功率、真实灾损等级和实景泛化仍未测量。[UE 与模拟器日志](../../runs/scenes/20261123-coastal-harbor/logs/) · [关卡文件哈希](../../runs/scenes/20261123-coastal-harbor/map-sha256.txt)

## 2026-11-24 沿海渔港建筑群与固定机位复拍

**目的与环境。** 检查住宅街、沿街店铺和仓储院落在航拍和抵近观察时的可辨识程度。使用 Windows 上的 UE 5.2.1、Blender 3.6、ProjectAirSim 和 WSL 的 airsim 环境。沿用 2 km × 2 km 任务区、既有对象编号和 32 个复查标签。UE 对照机位使用 72° 水平视场和 1440 × 900 像素。[机位](../../runs/scenes/20261124-coastal-streets/street-cameras.json) · [原关卡对象表](../../runs/scenes/20261124-coastal-streets/targets-before.json)

**方法与结果。** 沿既有街道布置了 84 栋带老虎窗的双拼、68 栋连排、68 栋四坡顶小屋，以及 22 间环境店铺。两处有编号的鱼市换上条纹雨棚，一端脱落下垂。仓库保留屋顶开口，库外增加装卸道、货箱、托盘和集装箱。重新加载原生地图，核对 120 个建筑、40 艘船和 120 辆车的巡查标签。对地面、水面、码头、栈桥和街道的碰撞探测均在原容差内。另对两间鱼市及仓库中心向下检测，均命中对应建筑。12 个机位分别导出图像，从中选出住宅、鱼市及港区的同机位对照。[街区清单](../../runs/scenes/20261124-coastal-streets/street-build.json) · [场景核验](../../runs/scenes/20261124-coastal-streets/scene-check.json) · [对照图](../../runs/scenes/20261124-coastal-streets/buildings-before-after.jpg) · [最终地图哈希](../../runs/scenes/20261124-coastal-streets/map-sha256.txt)

**过程中发现的问题。** 首次写入 UE 网格碰撞设置时遇到属性接口差异，随后改用 UE 5.2 的编辑器属性接口。住宅背面复拍促成了后院边界和附属设施的补建，仓储远景复拍促成了地表纹理更换。混合草地材质第一次连接纹理采样节点失败，修正输入引脚后完成编译和地图保存。无窗口编辑器启动时报告已处理的 DX12 交换链提示，随后完成全部图像导出。首次把无人机从码头直接摆向鱼市时出现仓库碰撞和相机超时，调整为先抬高、再平移和下降的布置顺序。[构建与相机日志](../../runs/scenes/20261124-coastal-streets/logs/)

**模拟无人机取图。** 在最终地图上从码头上方布置观察位，前相机取到了 3 组时间戳同步且递增的 RGB 与深度图。RGB 为 1920 × 1080，深度为 640 × 360，深度图中央小区中位数为 19.74 米。固定观察位的布置与取图没有运行自主抵近控制。[相机记录](../../runs/scenes/20261124-coastal-streets/simulation/check.json) · [RGB 原图](../../runs/scenes/20261124-coastal-streets/simulation/front-rgb.jpg) · [深度数据](../../runs/scenes/20261124-coastal-streets/simulation/front-depth.npz)

**结论边界。** 固定机位照片用于检查布局和可见性。此轮没有测视觉模型对损伤的检出率、多机性能或真实灾害中的识别效果。环境房屋不在带编号的巡查真值表中。

## 2026-11-24 渔港曝光与海雾排查

在 Windows UE 5.2 已保存的渔港地图中，离屏 SceneCapture2D 以 68° 水平视场和 1200 × 750 分辨率观察鱼市同一立面。沿同一观察方向将水平距离从 65 米缩短到 14 米，每次稳定 7 秒后采图。分别沿用项目自动曝光和固定曝光（相机最小、最大 EV100 均为 1，仅为诊断值）。远近分别取中心 12 × 12 及 54 × 54 像素，覆盖近似相同的墙面范围。另在同一个高空机位固定曝光，切换海雾。

自动曝光下远、近处墙面输出亮度中位数为 58.8 和 90.2，固定后为 96.7 和 91.9，数值采用 0–255 显示亮度。高空中央区域的亮暗跨度（第 90 与第 10 百分位之差）在有雾时为 47.8，临时关雾时为 55.6。首次采集出现阴影页池溢出提示，正式复拍将离屏阴影页数调为 1536。此对照解释了当前工程能够复现的现象，用户截图的即时曝光及视口参数未知。未保存关卡变动，复核了地图哈希。道路脚本按 205 米等距生成六条平行主路，街区补建沿用相同基线。[原图、脚本与日志](../../runs/scenes/20261124-harbor-light-audit/) · [测量数据](../../runs/scenes/20261124-harbor-light-audit/measurements.json)

## 2026-11-24 渔港路网重建与固定曝光验证

**目的和环境。** 在原 2 km × 2 km 任务区内重新布置港区、商街、旧镇和外围聚落，核验同一立面抵近时的亮度。以英国纽林的港街与旧聚落关系作形态参照。WSL 负责地块计算，Blender 3.6 导出网格，Windows UE 5.2 保存并重载关卡，ProjectAirSim 在同一关卡采集 RGB-D。关卡固定 EV100 为 1.25，补偿 +1，海雾密度 0.0065。两种取图入口均采用输出伽马 2.2。[场景说明](../../docs/沿海渔港关卡.md) · [纽林社区规划](https://www.pznp.co.uk/wp-content/uploads/2023/11/PZNP-Submission-Plan-13-11-23-v2.9.pdf)

**布局。** 24 条道路连成一张路网，共 362 个建筑地块。对 426 个重新摆放的建筑和车辆复核规划中心及重载后的位置。巡查清单中 120 栋建筑和 64 辆车更新了坐标，280 个目标的其余字段全部一致，含 32 个重点巡查目标。32 艘水上船和 8 艘搁浅船保留原位。关卡重载后，24 个路面探针均通过，植被实例为 4,266 株。高空对照取自改造前备份和最终地图，相机位置、68° 水平视场、1440 × 900 分辨率及输出伽马相同，各自保留对应关卡的曝光。[同机位对照](../../runs/scenes/20261124-port-town/town-before-after.jpg) · [布局核对](../../runs/scenes/20261124-port-town/layout-check.json) · [重载检查](../../runs/scenes/20261124-port-town/scene-check.json) · [地块核对](../../runs/scenes/20261124-port-town/parcel-check.json) · [地图 SHA-256](../../runs/scenes/20261124-port-town/map-sha256.txt)

**鱼市抵近。** UE 相机持续移动约 21 秒，水平距离从 65 米缩短至 14 米，6 个采样点的中心射线均命中 Building_071。保持中心取样的近似物理范围，墙面显示亮度中位数依次为 153.32、152.72、152.64、151.61、151.61、150.75（0–255）。ProjectAirSim 单机在两个端点各取得 3 组同步、递增时间戳，前相机墙面亮度为 152.22、150.61，中心深度为 74.84、16.16 米。这次验证覆盖鱼市这条观察线，模拟器端点使用预设位姿。本次没有执行自主飞行或真实灾害损伤评估。[逐帧测量](../../runs/scenes/20261124-port-town/approach/measurements.json) · [65 米 RGB-D](../../runs/scenes/20261124-port-town/simulation/65/check.json) · [14 米 RGB-D](../../runs/scenes/20261124-port-town/simulation/14/check.json)

**过程中发现的问题。** 初稿中镇外道路过于贴近潮滩，远景农田纹理重复，已调整道路和地表。码头集散棚一度覆盖模拟器出生点，清出净空后重新保存，在出生点及周边四个点向下检测均命中 0.17 米高的码头面。编辑器显示组件会影响部分 Actor 的包围盒，地块中心在无渲染命令行中核对，GPU 重载后再比对 Actor 原点。码头网格导入有切线警告，模拟器日志有虚拟阴影页池告警，个别阴影细节可能缺失。[构建及复验日志](../../runs/scenes/20261124-port-town/logs/)

## 2026-11-24 编辑器主视口移动亮块与内陆地块排查

检查用户提供的 12.1 秒、60 fps、1156 × 770 编辑器录像。在 4.20 秒处，亮区同时覆盖道路、住宅及草地。10.49 秒时，近处海面有带直边与阶梯状过渡的亮区。同帧水面亮边内外各取 32 × 16 像素，左上角坐标分别为 (504, 627)、(504, 692)，显示亮度中位数约为 184 和 86（0–255）。这些区域供比较画面亮度，未做辐射定标。[住宅帧](../../runs/scenes/20261124-viewport-light-audit/frames/4.20.jpg) · [海面帧](../../runs/scenes/20261124-viewport-light-audit/frames/10.49.jpg)

在单独启动的 Windows UE 5.2 编辑器中，通过主透视视口取 1056 × 704 图像。高空、近海和住宅区观察位分别采用 660、145 和 135 米 UE 世界 Z。每次切换后等待至少 5 秒。海面同机位分别关闭 Lumen 漫反射、Lumen 反射、动态阴影、雾和其他候选项，再恢复对照。基线较远和较近采样区的显示亮度约为 92 和 220；关闭 Lumen 漫反射时为 153 和 142，恢复时为 93 和 220。单独关闭反射、阴影或雾仍能看到原来的亮边。亮区对天空光源和 Lumen 辐射缓存也有响应，尚未单独定位引擎内部哪一级采样形成硬边。将渔港全域后处理体积的动态全局光照方法临时设为 None，海面与住宅两处固定机位的亮边均消失，整体色调变浅。没有用该临时设置进行完整航线或无人机 RGB-D 验收。第一次使用 Shot 命令未导出主视口图像，改用 UE AutomationLibrary 的主视口截图。所有诊断只在独立进程生效，保存地图的 SHA-256 复核与建成时一致。[逐项测量](../../runs/scenes/20261124-viewport-light-audit/measurements.json) · [主视口原图](../../runs/scenes/20261124-viewport-light-audit/viewport/) · [取图脚本与日志](../../runs/scenes/20261124-viewport-light-audit/logs/)

对保存的 362 个建筑地块按 UE 世界 Y 统计。在 Y < 250 米处有 259 个，250 至 500 米有 72 个，500 至 750 米有 28 个，750 至 1,000 米只有 3 个。最后一段在任务区内，区内该段巡查清单仅有 3 栋建筑。地块筛选偏向港边与旧镇道路，任务区外另有延伸道路、农田色块、树带和地形，缺少能从空中辨认的聚落层次。图按地块中心绘制，纵轴只展示陆侧和近岸。[地块与道路分布](../../runs/scenes/20261124-viewport-light-audit/inland-layout.png) · [原始地块数据](../../runs/scenes/20261124-port-town/layout.json)

## 2026-11-24 前港后镇布局与主视口复拍

**目的与方法。** 在 2 km × 2 km 任务区内分散原有 362 个建筑地块，把港口作业与内陆生活区沿道路连接。港边保留 16 个作业建筑地块、两处重点鱼市及码头设施。原有路网在内陆增加 7 条支路，建筑沿山脊、谷地和果园路口选址，住宅地块预留侧院并增大道路后退距离。使用 airsim Python 计算米制地块，Blender 3.6 导出 3 个更新网格，Windows UE 5.2 保存并重载原生地图。施工前的地图、相关 UE 资产和 SourceArt 已备份。[地块与道路](../../runs/scenes/20261124-inland-town/layout.json) · [地图校验值](../../runs/scenes/20261124-inland-town/map-sha256.txt) · [备份](</mnt/d/Program Files/Epic Games/Project_5.2/project_520/Saved/Backups/CoastalHarbor/BeforeInlandTown>)

**分布与目标验证。** 按建筑地块中心统计，世界 Y < 250 米的地块从 259 个降至 81 个，最北 250 米从 3 个增至 82 个。362 个地块各自最近邻中心距离的中位数从 23.42 米增至 29.76 米。31 条道路连通，重载后 31 个路面探针及 5 个出生点探针通过。426 个重排 Actor 的原点与保存记录一致，植被为 4,115 个实例。巡查清单共 280 项，其中 120 栋建筑和 64 辆车更新了坐标，目标编号、模型、损伤和重点巡查标签均保留。[平面分布](../../runs/scenes/20261124-inland-town/building-distribution.png) · [地块统计](../../runs/scenes/20261124-inland-town/layout-check.json) · [重载核验](../../runs/scenes/20261124-inland-town/scene-check.json) · [本次目标快照](../../runs/scenes/20261124-inland-town/targets.json)

**光照对照。** 地图的全域后处理体积将动态全局光照设为 None，天空光强度从 1.45 调至 0.80，固定曝光 EV100 仍为 1.25、补偿 +1。在前次出现亮带的主视口海面机位，按水平视场和分辨率将两个水面采样区映射到相同的视线，较远、较近区域的显示亮度由 93.58、219.78 变为 118.02、107.03。住宅区原问题机位的直边亮块也消失。两次俯视对照保持机位相同，图像保留了各版的原生光照。[海面测量](../../runs/scenes/20261124-inland-town/sea-light-check.json) · [改前镇区](../../runs/scenes/20261124-inland-town/before/inland.png) · [改后镇区](../../runs/scenes/20261124-inland-town/after/inland.png)

**构建记录。** 首次主视口导图使用 Windows 反斜杠导致绝对路径被误拼，修正路径后重拍。更新 FBX 来源记录时有渲染进程占用网格包，待进程退出后重试，3 个网格的来源均指向 Windows 工程内的 SourceArt 并成功保存。UE 提示 TownLots 网格切线退化，离屏视口初始化有 DX12 交换链提示，主视口和离屏采图最终均成功。[构建与采图日志](../../runs/scenes/20261124-inland-town/logs/)

**动态与模拟相机复核。** 在主编辑器视口连续移动相机，从内陆山坡经过住宅、码头到海面，再升高观察。检查 13 张沿途取样图，未复现原来的直边亮块。ProjectAirSim 单机前相机在鱼市水平距离 65 米和 14 米处各取得 3 组同步且递增的 RGB-D 时间戳，中心深度分别为 74.84 米、16.16 米。连续移动的是编辑器视口，模拟无人机采用两个固定观察位。[沿途机位与原图](../../runs/scenes/20261124-inland-town/traverse/route.json) · [65 米检查](../../runs/scenes/20261124-inland-town/simulation/65/check.json) · [14 米检查](../../runs/scenes/20261124-inland-town/simulation/14/check.json)

## 2026-11-24 港务办公楼顶层墙脚闪烁排查

用户截图指向 Building_075。用独立的 Windows UE 5.2 主视口复拍蓝门、黄色台阶与空调之间的墙面，移动取景位置并临时关闭动态阴影。深色墙脚的三角斑块在关掉动态阴影后仍然可见。在 Blender 3.6 中读取完整型 harbour_office.fbx，按材质槽提取竖直三角面并在局部 XZ 平面求投影交集。Slot04 与 Slot06 的外表面都在局部 Y ≈ 2.350178 米；在 Z 10.575 至 11.474 米高度带内有 8.273 平方米重合（未缩放的模型面积）。该处发生共面深度冲突。此轮只做诊断，没有重导入模型或保存关卡。[重合面测量](../../runs/scenes/20261124-harbour-office-wall/overlap.json) · [主视口复拍](../../runs/scenes/20261124-harbour-office-wall/close-normal.png) · [关闭动态阴影](../../runs/scenes/20261124-harbour-office-wall/close-off.png) · [取图及日志](../../runs/scenes/20261124-harbour-office-wall/)

## 2026-11-24 渔港巡查目标表面闪烁修复

在 Windows `project_520` 的 UE 5.2.1 中重开 CoastalHarbor，逐个读取 120 栋建筑、40 艘船和 120 辆车的可见网格、材质及变换。43 个不同网格构成 39 种模型或部件组合。对每种组合从 25 个方向投影最高细节网格，图像尺寸为 420 × 420。记录前两层近乎平行、深度相差小于 0.15 毫米、材质或 UV 不同且连通面积至少 4 像素的位置。23 种组合出现候选区域，逐组选取代表目标，在 UE 主视口对着疑点小幅横移相机复拍。建筑底面接触、半透明面、材质动画与正常视差也会造成筛查命中或帧差。[目标与部件](../../runs/scenes/20261124-target-surface-repair/inventory.json) · [几何筛查](../../runs/scenes/20261124-target-surface-repair/exterior-after.json) · [代表目标双机位图](../../runs/scenes/20261124-target-surface-repair/paired-views.jpg)

使用 Blender 3.6.23 修复并重导入 8 份网格，涉及 33 个编号目标。16 栋港务办公楼的墙面与包边有重叠。保留可见包边，裁掉藏在后面的部分，再生成风损版。`Building_075` 顶层墙脚的源模型重合面积为 8.273118 平方米，重新从正式 UE 资源导出后，同一区域只剩约 0.000004 平方米的数值残差。正常光照及关闭动态阴影的原机位和横移画面均显示连续墙脚。四间商铺（072、078、084、090）在木门两边保留玻璃，修复前门窗材质相交的连通区有 2,025 至 2,841 像素，修后均低于 4 像素筛查门槛。[办公楼与商铺对照，含自卸车](../../runs/scenes/20261124-target-surface-repair/comparison.jpg) · [面积、编号和资源哈希](../../runs/scenes/20261124-target-surface-repair/checks.json)

第一次双机位复拍额外确认 `Vehicle_091` 黄色车厢内壁的黑色竖纹。将左右各五条加强筋贴在侧板表面的隐藏端面埋入板内 2 厘米，重新生成完好及风损自卸车，覆盖 11 辆完好车和 2 辆风损车。由正式网格导出的完好车左右侧板上原各有 10 个加强筋端面三角形，修复后两侧均为 0。完好车在同一对机位的中央 128 × 96 像素区中，灰度差超过 24 的像素占比从 6.97% 降至 0。风损车按关卡内侧翻姿态复拍。其他车型、船只和房屋的已拍机位中未确认新的同类大块跳色；未覆盖所有距离、低细节网格、连续飞行轨迹或无人机传感器管线。[自卸车修前两帧](../../runs/scenes/20261124-target-surface-repair/truck-before/) · [两款自卸车两侧复拍](../../runs/scenes/20261124-target-surface-repair/truck-views/) · [帧差](../../runs/scenes/20261124-target-surface-repair/paired-views.json)

首次保存遇到用户编辑器占用，用户关闭工程后完成正式写入。两个导入批次均核对材质槽、碰撞方式和包围盒；独立进程重载后，280 个目标的部件、材质绑定和变换与修前一致。正式地图 SHA-256 与上次保存记录一致。UE 对办公楼提示部分切线退化，对程序化网格提示缺少平滑组，离屏视口启动时有 DX12 交换链提示。各轮复拍均正常导出，复核进程已退出。[导入和渲染日志](../../runs/scenes/20261124-target-surface-repair/logs/) · [修前 FBX 与 UE 资源备份](</mnt/d/Program Files/Epic Games/Project_5.2/project_520/Saved/Backups/CoastalHarbor/BeforeTargetSurfaceRepair>)

## 2026-11-24 渔港活动区外围渲染优化

**目的与改动。** 降低从港口飞向内陆时的背景渲染成本，保留 2 km × 2 km 的活动区及近景巡查内容。对有编号的 280 个 Actor 按模型、材质、标签和变换逐项比对，全部一致；4,115 棵树的树种和变换也逐一相同。区内及边界外 120 米缓冲带共 575 棵树保留原设置。其余 3,540 棵单独使用两种远景植被类型，关闭投影，实例按 1,200 米距离上限剔除。远山在沿岸方向的远端与农田后方改用较疏的地形采样，外围源网格由 149,380 降至 89,312 个三角面。农田、核心地面和近岸接缝保持原采样。[对象与资源复核](../../runs/scenes/20261124-backdrop-performance/checks.json) · [航线三处同机位画面](../../runs/scenes/20261124-backdrop-performance/flight-views.jpg)

**环境和方法。** Windows 11，UE 5.2.1，RTX 4060 Ti 8 GB，D3D12 离屏编辑器主视口。UE 日志记录实际视口为 813 × 655，另存留证图为 1280 × 720。沿同一条从港口到内陆的路径顺序设置 201 个相机位姿。先分别启动新旧版本做独立测量，再在同一进程中按新、旧、旧、新、旧、新的次序重载，旧关卡使用备份的原远山网格。每趟交叉试验均先预热整条航线，使用引擎 CSV Profiler 记录 GPUTime 与 FrameTime，统一取每趟第 8 至 194 条帧记录（各版本 561 帧），避开切换边界。交叉试验用于比较渲染耗时，显存使用独立进程测量，按 PID 采集 Windows 专用 GPU 内存计数器，并限定在每趟 201 个位姿的采样时段。[每趟统计](../../runs/scenes/20261124-backdrop-performance/performance.json) · [交叉测试原始日志](../../runs/scenes/20261124-backdrop-performance/cross/) · [进程显存采样](../../runs/scenes/20261124-backdrop-performance/process-memory.csv)

**结果。** 同进程交叉试验中，GPU 每帧耗时中位数从 35.20 ms 降至 11.35 ms（下降 67.8%）。整帧耗时中位数从 35.63 ms 降至 33.33 ms，第 95 百分位从 51.30 ms 降至 33.91 ms。独立启动的 UE 进程专用显存中位数为 1,649.8 和 1,649.4 MiB，采样峰值为 1,681.8 和 1,649.4 MiB；观察到的稳定收益集中在渲染时间，常态显存相近。高分位耗时改善不能直接换算成多机相机吞吐量。[按航线位置绘制的 GPU 耗时](../../runs/scenes/20261124-backdrop-performance/gpu-route.png)

**功能复验。** 从磁盘重载后，280 个巡查编号（含 32 个重点目标）、31 条道路、5 个出生点、地形边缘、海岸和屋面碰撞等既有检查均通过。单独启动 Windows 游戏和 ProjectAirSim 单机，在距离鱼市目标水平 14 米的观察位取得 3 组时间戳同步的 RGB-D；RGB 为 1920 × 1080，深度为 640 × 360，中心中位深度为 16.16 米，取图超时为 0。此测试没有测量多机同时取图性能。[关卡复核](../../runs/scenes/20261124-backdrop-performance/optimized/scene.json) · [模拟相机记录](../../runs/scenes/20261124-backdrop-performance/simulation/check.json)

**排查记录。** 首次航线试跑只设置了 CSV 文件名，补上启动采集指令后重测；首次使用无渲染命令行核验时地面碰撞探针未命中，改为在已加载的原生编辑器世界中执行相同的碰撞测试，改前和改后均通过。离屏启动日志有 DX12 交换链提示，全部正式采样、截图及模拟取图均完成。修前关卡、外围网格及 FBX 已留存备份。[试验日志](../../runs/scenes/20261124-backdrop-performance/logs/) · [Windows 工程修前备份](</mnt/d/Program Files/Epic Games/Project_5.2/project_520/Saved/Backups/CoastalHarbor/BeforeBackdropPerformance>)

## 2026-11-24 将渔港裁成活动区与 120 米缓冲带

**目标与方法。** 保留 2 km × 2 km 巡查区，在东西南北各保留 120 米缓冲，移除多余场景。Windows UE 5.2.1、Blender 3.6.23、RTX 4060 Ti。对正式 FBX 按世界 XY 边界切割外围地形、田块和街道，收短三条越界道路及计划中的中心线。海面从 60 km 收到 2.24 km 宽，保留原水位及世界空间材质。移除两组外围植被，共 3,540 株，保留的 575 株逐一比对了树种和变换。天空球继续负责绘制天空。一些树冠自然伸出边缘数米；从高处向外俯看能看到地表截断。[重载边界清单](../../runs/scenes/20261124-activity-crop/after/bounds.json) · [俯视实景](../../runs/scenes/20261124-activity-crop/activity-area.png)

**几何与使用验证。** 当前外围地形、街道、田块分别有 4,951、33,152 和 1,441 个三角形。对这三份网格中包围框与活动区相交的三角形逐一配对，材质槽一致，角点偏差不超过 0.14 毫米。首次使用按毫米取整的哈希检查，FBX 往返的浮点舍入使道路哈希不一致，改用一对一匹配和角点最大误差。独立 UE 进程重载正式地图，280 个巡查目标的标签、网格、材质和变换全部与裁切前一致。原 31 条道路与 5 个出生点通过碰撞检查，外边界四侧的 4 个探针均未命中地表或海面。另从原始布局输入完整运行规划脚本，保留地块位置、装饰和树种与已部署计划一致，生成的地表顶点均在边界内。新生成与直接裁切的网格在边缘处有不同的三角划分。[网格测量](../../runs/scenes/20261124-activity-crop/geometry-check.json) · [生成复验](../../runs/scenes/20261124-activity-crop/rebuild-check.json) · [UE 探针](../../runs/scenes/20261124-activity-crop/after/scene.json)

**航线采样。** 在同一台机器、同样的离屏编辑器主视口和港口至内陆的 201 个相机位姿上，新旧版本各独立启动，预热后重复 3 次。每趟去掉首尾后取 187 个位姿，分别合并 561 帧。GPU 帧耗时中位数由 10.98 ms 变为 9.24 ms，整帧耗时中位数均约 33.33 ms。高处向界外观察时两版显示的地形范围不同；本轮未测 UE 进程单独的显存节省量。独立运行 ProjectAirSim，在鱼市水平距离 14 米的机位采到 3 组同步且递增的前向 RGB-D，取图超时为 0。[裁切及性能数据](../../runs/scenes/20261124-activity-crop/checks.json) · [无人机取图](../../runs/scenes/20261124-activity-crop/simulation/check.json) · [Windows 工程备份](</mnt/d/Program Files/Epic Games/Project_5.2/project_520/Saved/Backups/CoastalHarbor/BeforeActivityCrop>)

## 2026-11-24 港池移动视角闪白排查

在用户 60 fps 录屏的第 497、498 帧，水域采样的灰度中位数由 116 升至 171，两个陆地采样点保持稳定。用 Windows UE 5.2 编辑器在港口上方约 482 米的近似机位小幅转动视角，每组取 26 张普通视口截图。以同一机位主动隐藏海面的画面为参照，比较港池开阔水域的 RGB 平均绝对差，低于 3 计为水面消失。[录像采样参数](../../runs/scenes/20261124-water-flash-diagnosis/recording.json) · [原录像第 497 帧](../../runs/scenes/20261124-water-flash-diagnosis/video-497.png) · [第 498 帧](../../runs/scenes/20261124-water-flash-diagnosis/video-498.png)

默认设置两轮各有 13/26 张水面消失，临时关闭遮挡查询后为 0/26。保持遮挡查询开启，仅将 HarborWater 静态网格组件的 Bounds Scale 从 1 调至 2，水面消失为 0/26。该结果验证了测试机位的遮挡剔除问题，未覆盖完整飞行航线和模拟相机。试验只在内存中改参数，结束后正式地图的 SHA-256 与裁切后的记录相同。[逐帧结果](../../runs/scenes/20261124-water-flash-diagnosis/controls.json) · [组件对照日志](../../runs/scenes/20261124-water-flash-diagnosis/targeted.log)

## 2026-11-24 渔港水面闪白与地形切口修复

在 Windows UE 5.2.1 正式关卡中，用潮滩等高线生成水面，保留 −2.65 米水位、原海面材质与碰撞，将 HarborWater 的 Bounds Scale 设为 2。使用 Blender 3.6.23 从正式地形提取两侧及内陆端的外缘，生成贴合坡面的岩质侧壁，底边为 −6 米。水面水平投影从 5.018 减至 2.012 平方公里，420 段岸线中点处水边均藏入潮滩约 15 厘米；三个方向的侧壁逐段测得最大水平接缝为零。首次复核受 FBX 往返浮点误差影响，将近似相同的列当成不同的列，导致个别高度探针落空。将横坐标按毫米归并后复核通过。另从地形规划入口重新导出两种网格。[几何复核](../../runs/scenes/20261124-water-edge/geometry.json) · [正式文件哈希](../../runs/scenes/20261124-water-edge/files.json) · [地图备份](</mnt/d/Program Files/Epic Games/Project_5.2/project_520/Saved/Backups/CoastalHarbor/BeforeWaterEdge/CoastalHarbor.umap>)

用独立 UE 进程从磁盘重载。保持全场遮挡查询开启，在上次复现问题的港口俯视机位小幅转动，26 张普通主视口截图中水面消失次数从 13 降到 0。以主动隐藏水面的同位姿截图为参考，像素判据与上次一致。通过目标签名记录精度核对了全部 280 个目标的模型、变换、标签及材质。31 条道路、5 个出生点、575 棵树、3 处屋顶和界外探针通过原有关卡检查。5 个海上探针均命中原水位，10 个内陆点均无水面，3 个水平探针分别命中三侧边壁。另起游戏进程，在东侧搁浅船机位用 ProjectAirSim 取得三组同步前视 RGB-D，取图超时为零。离屏编辑器启动时记录了 DX12 交换链提示，截图与取图均完成。[移动视口采样](../../runs/scenes/20261124-water-edge/frame-check.json) · [边缘探针](../../runs/scenes/20261124-water-edge/edge-probes.json) · [场景复核](../../runs/scenes/20261124-water-edge/check.json) · [RGB-D 记录](../../runs/scenes/20261124-water-edge/simulation/check.json)

在 RTX 4060 Ti 8 GB 上重复港口至内陆的 201 个机位、全线预热和 3 趟采样，按上次相同规则保留 561 帧。与裁切后的上一轮独立进程比较，GPU 帧耗时中位数从 9.2446 变为 9.3065 毫秒，整帧从 33.3263 变为 33.3121 毫秒。本轮观察到的改善是海面稳定和边缘闭合；未测专用显存和多机吞吐。[航线性能及原始 CSV](../../runs/scenes/20261124-water-edge/performance/) · [港池画面](../../runs/scenes/20261124-water-edge/views/saved-19.png) · [侧面画面](../../runs/scenes/20261124-water-edge/views/east-00.png)

## 2026-11-24 住宅沿既有街道成排

Windows UE 5.2.1、Blender 3.6.23。以正式港镇 362 个地块为基准，在各街侧按路口、急弯、非住宅地块及长空档分组。对同排建筑按宽度及 8 米侧院间距定位，临街退让目标为 5 米，受障碍约束处放宽组内间距。290 栋住宅都保留原街道、街侧及建筑模型，中位平移 8.15 米。226 栋形成 73 排，另 64 栋独立占地。按地块沿街投影估算，同排相邻住宅侧间距的第 10、50、90 百分位由 9.96、19.68、41.75 米变为 7.89、8.00、8.09 米。362 个建筑地基逐对检查没有相交，住宅地基与道路及人行道没有重叠。31 条路的中心线、其他建筑和车辆的布局、田间及港区布置、植被计划均与原布局一致。[布置测量](../../runs/scenes/20261124-residential-rows/layout-check.json) · [住宅俯视](../../runs/scenes/20261124-residential-rows/district.png) · [街面实景](../../runs/scenes/20261124-residential-rows/street.png)

首次规划将入户路生成提取后遗漏了鱼摊使用的门前坐标，规划在写入工程前终止，补回坐标后完整生成并复跑，规划与几何文件逐字节一致。先在独立副本复验，用户关闭占用文件的 Windows 编辑器后备份并写回正式工程。独立重载正式地图，所有 290 栋住宅的底面与地基碰撞高度相差小于 0.01 毫米，31 条道路、5 个出生点及 32 个重点目标通过既有检查，三处主视口已实拍。280 个巡查目标的标签、网格及材质一致，210 个非住宅目标的变换也一致。同步了 70 栋编号住宅的坐标。离屏编辑器有 DX12 交换链提示，截图正常完成。本轮未测 GPU 性能或无人机飞行。[正式地图核验](../../runs/scenes/20261124-residential-rows/scene-check.json) · [地基探针](../../runs/scenes/20261124-residential-rows/foundations.json) · [目标对照](../../runs/scenes/20261124-residential-rows/target-check.json) · [修前备份](</mnt/d/Program Files/Epic Games/Project_5.2/project_520/Saved/Backups/CoastalHarbor/BeforeResidentialRows-9k6qVj>)

## 2026-11-24 渔港不规则外围与住宅聚落

Windows UE 5.2.1、Blender 3.6.23、RTX 4060 Ti。以用户选定的草案多边形裁切外围地形、海面、道路与田块，用地形真实切边生成岩质侧壁。陆地与海面水平投影的并集与草案轮廓的对称差小于 0.01 平方米。外轮廓东西 2,605.6 米，南北 2,601.5 米，面积 5.4176 平方公里，完整覆盖任务方形。保存后从磁盘重载，在曲边均匀取 64 个位置，分别向内、外各偏移 3 米进行竖向探测，64 个内点均命中地形或水面，64 个外点均无命中。全景对照使用相同 2,880 米宽的正交机位；展示图抹去地图外黑色区域上的 UE 天空提示，保留原始截图。[几何测量](../../runs/scenes/20261124-irregular-districts/measurements.json) · [边缘探针](../../runs/scenes/20261124-irregular-districts/edge-check.json) · [原始全景](../../runs/scenes/20261124-irregular-districts/views/after-raw.png)

290 栋住宅分配到五个片区，每区 56 至 59 栋，55 排每排 3 至 8 栋；相较上一版，216 栋平移超过 50 米，中位平移 84.3 米。31 条道路在活动区内的中心线与上版逐条相符。重新测量 290 个地基，全部与房屋底面贴合；建筑地块间无重叠，住宅地块未压道路。280 个目标的网格、材质、标签一致，210 个非住宅编号目标的变换一致。已同步 70 个编号住宅的对象表坐标。海面遮挡测试在原俯视机位转动 26 帧，均与隐藏水面参照有显著差异，消失为 0 帧。离屏编辑器启动有 DX12 交换链提示，测量和截图完成。[关卡复核](../../runs/scenes/20261124-irregular-districts/scene-check.json) · [地基](../../runs/scenes/20261124-irregular-districts/foundations.json) · [海面逐帧结果](../../runs/scenes/20261124-irregular-districts/water-flash.json) · [Windows 修前备份](</mnt/d/Program Files/Epic Games/Project_5.2/project_520/Saved/Backups/CoastalHarbor/BeforeIrregularDistricts-FhyFFd>)

单次独立启动编辑器，沿港口至内陆的 201 个机位预热后运行三趟，统一取每趟 187 帧。561 帧的 GPU 耗时中位数为 9.80 毫秒，整帧中位数为 33.32 毫秒。未单测显存、多机或 RGB-D 取图。[性能采样](../../runs/scenes/20261124-irregular-districts/performance/)


## 2026-11-24 沿海小镇风损的空中可见性

**目的与环境**　在正式 `project_520/CoastalHarbor` 的住宅街、工作码头和潮滩增强风暴过后的外观证据。Windows UE 5.2、Blender 3.6、2 km × 2 km 活动区。先备份地图和编号表，在独立副本验证写入，再在正式工程复拍。选取模型朝向和暴露区域时使用固定随机种子 11944。9 个相同机位各拍改前、改后 1280 × 720 图像，含住宅街、编号住宅屋面、码头碎片和搁浅拖船。[机位](../../runs/scenes/20261124-wind-aftermath/views.json) · [近景机位](../../runs/scenes/20261124-wind-aftermath/close-views.json) · [对照图](../../runs/scenes/20261124-wind-aftermath/comparison.jpg)

**几何与标注**　环境住宅局部揭顶 34 栋，成片剥落 39 栋。替换三栋已标损住宅的屋面和一艘已标损拖船的桅杆。64 组屋面碎片、断枝、码头残件和漂木通过 UE 碰撞查询落地，重载后实放位置与记录相符。原尺寸编号住宅网格按 0.2 m 间隔垂直采样，约 13.88 m² 的采样范围内，表面比原屋顶低 5–170 cm。拖船网格弯折后最高点下降 1.867 m，此值为源模型尺寸。280 个编号对象的位置、分类和损伤状态逐条相同，仅四项更新了网格名与可见证据描述。32 个重点对象仍包含 19 个损伤样本和 13 个完好对照。[几何实测](../../runs/scenes/20261124-wind-aftermath/storm-check.json) · [编号差异](../../runs/scenes/20261124-wind-aftermath/catalog-check.json) · [正式地图校验](../../runs/scenes/20261124-wind-aftermath/files.json) · [引擎日志](../../runs/scenes/20261124-wind-aftermath/logs/live-check_live.log)

**性能与相机**　复用上一版的视口路线、预热、关垂直同步和取样窗口，连续跑三遍，每版统计 561 帧。改前、改后 GPU 帧耗时中位数分别为 9.803 和 9.792 ms，P95 为 19.232 和 19.749 ms，绘制调用数中位数从 888 变为 1117。单条路线的比较未覆盖所有视角及显存峰值。ProjectAirSim 在搁浅拖船机位收到 3 组同时间戳 RGB、深度帧，零超时，保存帧的有效深度比例 100%。此次验证覆盖视觉和静态碰撞，风力和破坏程度采用合成设定。[路线性能数据](../../runs/scenes/20261124-wind-aftermath/performance/summary.json) · [无人机 RGB 图](../../runs/scenes/20261124-wind-aftermath/simulation/front-rgb.jpg) · [RGB-D 检查](../../runs/scenes/20261124-wind-aftermath/simulation/check.json)

**归档复核**　使用 airsim 环境和 Windows 工程保留的规划、对象尺寸与编号表，离线重算风损布局，与已保存的 73 栋受损环境住宅和 64 组散落物的布局逐项一致。核对了前视 RGB-D 分辨率、280 个唯一编号、32 个重点标签及首轮试跑候选。此复核未重新启动 UE 或执行飞行。[风损布局](../../runs/scenes/20261124-wind-aftermath/wind-layout.json) · [巡查目标表](../../data/metadata/coastal_harbor/targets.json)

## 2026-11-25 沿海渔港三类任务首轮实飞闭环验证

**目的**　按[双场景试验方案](../PLAN.md#2026-11-24-双场景灾损复查试验方案)，在正式 `CoastalHarbor` 关卡中完成三类首轮试跑任务的端到端闭环验证与对照评估：（1）指定部位二次抵近观测三条件对照；（2）仓库屋顶破口尺寸量取与入室/受阻核查；（3）连续仓库屋檐沿线巡检与米制损伤起止边界定位。

**环境与参数**　Windows UE 5.2（`CoastalHarbor` Play 模式），WSL `airsim` 环境经 `172.21.192.1:8989` 连接 ProjectAirSim；本地 RTX 4060 Ti 运行冻结 DINOv2 ViT-S/14 实时视觉伺服；237 服务器 Ollama 提供视觉语言模型（`qwen3.5:9b` / `qwen3.5:27b`）。运行时在内存中为 `FrontCamera` 开启深度流推送（不改原 `robot_coastal_harbor_sensors.jsonc`），离线回归测试 `test_harbor_part_recheck.py`、`test_harbor_indoor_entry.py`、`test_harbor_line_inspection.py` 共 **7/7 通过**。目标真值坐标与部位法向仅用于起点准备与事后独立几何评分，不进入在线视觉控制、绕飞圆心估算或 VLM 提示词。

### 任务 1：指定部位二次抵近观测（4 目标 × 2 工况 × 3 条件）

**起点与独立判据**　选用受损渔船 `Vessel_037`、完好渔船 `Vessel_040`、受损鱼市 `Building_071` 和完好商铺 `Building_078`（4 个独立目标），每个目标设置 1 个无遮挡直视起点（`direct`）和 1 个对侧/背面遮挡起点（`occluded`），经 8 起点实拍拼图与几何检查全部核实通过（`direct` 4/4 `vis=True`，`occluded` 4/4 `vis=False`）。独立几何拍清判据事前冻结为：指定部位投影入画（边距 ≥ 4%）+ 正对法向夹角 ≤ 75° + 无前景深度遮挡（差 ≤ 2.5 m）+ 距部位 ≤ 15.0 m 且等效跨度 ≥ 100 px。三种条件共用逐字节相同的首轮远景图，两种飞行条件使用相同起点、时间与取图预算（上限 3 张）。[起点核验图](../../runs/harbor/20261125-task1-starts-check/starts_grid.jpg) · [起点检查](../../runs/harbor/20261125-task1-starts-check/starts_check.json) · [任务配置](../../configs/missions/coastal_harbor_part_recheck.json)

**首轮调试试跑（`qwen3.5:9b --no-think`，`allow_climb=true`，暴露并定位四项工程问题）**　24 组试验 0 碰撞完成，但全部条件指定部位拍清率均为 0/8。逐帧排查确认三项原因：（a）`allow_climb=true` 覆盖了下滑道下降分量，导致无人机沿水平甚至微爬升轨迹从目标头顶掠过；（b）渔船初始中心框偏高将船后黑礁石纳入原型，第 0 步即锁定 37.6 m 外背景石头；（c）商铺 2/2 正确触发 180° 绕飞，但深度只测背面外墙使圆心偏浅 4–5 m；且 `qwen3.5:9b` 在渔船 22 m 远景下无法稳定分辨左右舷。[首轮报告](../../runs/harbor/20261125-task1-qwen9b/report.md) · [首轮近景拼图](../../runs/harbor/20261125-task1-qwen9b/final_closeups_grid.jpg)

**二轮修正实飞（`qwen3.5:27b --no-think`，下滑道 `allow_climb=false` + 绕飞半厚补偿 + 中心自动放大图）**　16 次视觉伺服飞行 **16/16 全部 `range_confirmed` 收敛、0 空中碰撞**；VLM 在 8 个起点上的主动视角决策达到 **8/8（100%）**（`direct` 4/4 选直接抵近，`occluded` 4/4 全部触发无真值深度估算 180° 绕飞换位）。

| 工况 | 条件 | 试验数(目标) | 指定部位拍清率 | 停距误差(m) | 最佳部位距(m) | 平均飞行耗时(s) | 平均张数 | 碰撞 | 复评正确率(带中心裁图 / 纯全画幅) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 无遮挡(`direct`) | A. 只用首轮远景 | 4 (4) | 0/4 (0.0%) | — | 22.14 | 0.0 | 1.00 | 0 | 1/4 (25.0%) / 0/4 (0.0%) |
| 无遮挡(`direct`) | B. 预设直飞复查 | 4 (4) | **4/4 (100.0%)** | 2.50 | 8.99 | 21.9 | 2.00 | 0 | 2/4 (50.0%) / 1/4 (25.0%) |
| 无遮挡(`direct`) | C. 主动选视角 | 4 (4) | **4/4 (100.0%)** | 1.85 | 8.84 | 26.0 | 2.00 | 0 | 2/4 (50.0%) / 1/4 (25.0%) |
| 有遮挡(`occluded`) | A. 只用首轮远景 | 4 (4) | 0/4 (0.0%) | — | 28.21 | 0.0 | 1.00 | 0 | 0/4 (0.0%) / 0/4 (0.0%) |
| 有遮挡(`occluded`) | B. 预设直飞复查 | 4 (4) | **0/4 (0.0%)** | 1.32 | 14.48 | 22.9 | 2.00 | 0 | 2/4 (50.0%) / 0/4 (0.0%) |
| 有遮挡(`occluded`) | C. 主动选视角 | 4 (4) | **3/4 (75.0%)** | 2.35 | 16.32 | 69.7 | 3.00 | 0 | 2/4 (50.0%) / 2/4 (50.0%) |
| 全部合计(`all`) | A. 只用首轮远景 | 8 (4) | 0/8 (0.0%) | — | 25.18 | 0.0 | 1.00 | 0 | 1/8 (12.5%) / 0/8 (0.0%) |
| 全部合计(`all`) | B. 预设直飞复查 | 8 (4) | 4/8 (50.0%) | 1.91 | 11.74 | 22.4 | 2.00 | 0 | 4/8 (50.0%) / 1/8 (12.5%) |
| 全部合计(`all`) | C. 主动选视角 | 8 (4) | **7/8 (87.5%)** | 2.10 | 12.58 | 47.8 | 2.50 | 0 | 4/8 (50.0%) / 3/8 (37.5%) |

- **失败与局限诚实记录**：（1）`Vessel_037 occluded` 的 `active_viewpoint` 已 180° 绕到左舷（中继图 `vis=True, ang=20.6°`），但绕飞落点距船 30.1 m 偏远，末段 DINO 锁定偏移至沙滩未拍清；（2）`qwen3.5:27b` 终评在零误报（FP=0）的同时，对清晰近景中的局部微损（`Building_071` 右端条纹雨棚下垂、`Vessel_037` 左舷白色船壳局部凹陷）均出现漏报（判为 `ruled_out` 或 `still_uncertain`）；离线测试开启 `--think` 后单次推理达 71–195 s 并超时，且 `Vessel_037` 仍漏报。这表明当前瓶颈已从“相机取证/控制”转移到“开源 VLM 对低对比度微损的细粒度定损召回”。[二轮报告](../../runs/harbor/20261125-task1-v2-qwen27b/report.md) · [二轮汇总 JSON](../../runs/harbor/20261125-task1-v2-qwen27b/summary.json) · [全画幅离线对照](../../runs/harbor/20261125-task1-v2-qwen27b/reassess_27b_fullframe.json) · [二轮近景拼图](../../runs/harbor/20261125-task1-v2-qwen27b/final_closeups_grid.jpg)

### 任务 2：海港仓库入室勘测（`Building_098` 与 `Building_095` 破口实测及受阻核查）

**方法与真值**　两栋仓库当前共用 `ShedTornRoof`（31×19×11.4 m），缺失板 `j=4` 理论净宽 5.02 m × 9.50 m = 47.69 m²，但内部保留两根 0.12 m 水平钢檩条，将开口分割为最大 3.39 m 格室（理论最大无障碍内切圆净空半径 `1.695 m`）。机体最大外接半径 `0.472 m`。在 UE Z=34 m 正俯视 RGB-D 下独立量取破口几何，并分别测试 `Building_095`（高余量阈值 `2.0 m`）受阻中止与 `Building_098`（`1.60 m` 阈值）实飞穿洞。[任务配置](../../configs/missions/coastal_harbor_indoor_entry.json) · [执行脚本](../../src/harbor/indoor_entry.py)

**结果**
- **破口几何测量**：深度图成功检出 12 cm 细钢檩条与木椽子。`Building_098` 实测最大净空半径 **`1.682–1.691 m`**（误差仅 `4–13 mm`），宽 `5.86–5.95 m`（含掀翻板缝隙，误差 `0.84–0.93 m`），缺失面积 **`43.09–43.44 m²`**（相对误差 **`8.9%–9.6%`**）；`Building_095` 实测最大净空半径 **`1.660–1.729 m`**，面积 `42.20–42.95 m²`。
- **受阻中止（`Building_095`，阈值 `2.0 m`）**：进入前即判定 `1.66 m < 2.00 m`，执行 `blocked_abort` 安全中止，未尝试穿洞。
- **原状穿洞实飞核查（`Building_098`，阈值 `1.60 m`）**：先后以 `min_floor_guard_m = 2.8 m` 和 `1.1 m` 两次实飞，无人机均精准水平对准中间格并开始垂直下降，但分别在屋面上方 `15.95 m` 和 `14.17 m` 处因两侧水平钢檩条进入中央 40% 安全视锥触发 `floor_depth_guard`（`guard_depth = 1.02 m`）安全拦停，**0 碰撞**，但**未进入室内**（VLM 独立核验 `inside_building = false`）。
- **结论与未验证项**：实飞证实原状 `ShedTornRoof` 因两根钢檩条横跨确属物理受阻样本；待后续离线导出移除 `Building_098` 缺失格中间两根钢檩条的网格变体（净空半径扩至 `2.51 m`）后，再补跑同阈值下 `Building_098`（真入室+室内取证+退出）与 `Building_095`（原状受阻）物理双例对照。[测量记录](../../runs/harbor/20261125-task2-measure/summary.json) · [098 俯视叠加](../../runs/harbor/20261125-task2-measure/Building_098/nadir_breach_overlay.jpg) · [098 首次入室尝试](../../runs/harbor/20261125-task2-entry-passable/summary.json) · [098 入室 v2 核查](../../runs/harbor/20261125-task2-entry-v2/summary.json) · [095 受阻记录](../../runs/harbor/20261125-task2-entry-blocked/summary.json)

### 任务 3：沿线连续巡检（`Building_098` 32.2 m 连续仓库屋檐）

**方法与真值**　沿 `Building_098` 临码头侧 32.2 m 连续屋檐线（完好段 `0.00–16.10 m` → 受损掀翻/缺失段 `16.10–26.83 m` → 恢复完好段 `26.83–32.20 m`），无人机在距屋檐法向 `16.5 m`、高度 `22.0 m`、相机下俯 `-38°` 处以 `2.2 m/s` 从 `s = 0` 连续飞至 `s = 32.2 m`，每 `2.3 m` 采集同步 RGB-D（共 15 帧），由 `qwen3.5:27b --no-think` 逐帧输出屋面受损水平起止比例并经相机外参反投影至参考线融合投票。[任务配置](../../configs/missions/coastal_harbor_line_inspection.json) · [执行脚本](../../src/harbor/line_inspection.py)

**结果（一次通过、0 碰撞）**：飞行耗时 **`34.28 s`**，采集 `15` 帧，空中碰撞 **`0`**；**有效覆盖率 `100.0%`**（每 0.5 m 区段平均被 `9.27` 帧覆盖），**漏拍区段数 `0`**；损伤区间真值 `[16.10, 26.83] m`，实测估计 **`[15.50, 27.00] m`**，**起点误差 `0.60 m`、终点误差 `0.17 m`、损伤区间 IoU `0.9565`**。未验证项：跨多栋连续建筑更长线路及含多段离散损伤的巡检线。[巡检报告](../../runs/harbor/20261125-task3-line-qwen27b/report.md) · [汇总 JSON](../../runs/harbor/20261125-task3-line-qwen27b/summary.json) · [15 帧追踪拼图](../../runs/harbor/20261125-task3-line-qwen27b/line_inspection_grid.jpg)

### 机载独立模式（零服务器依赖，UE 联机实飞验收）

为支持后期真机部署（不依赖 237 大显存服务器评估，保留原有 VLM 模式不变），三类海港任务已统一补齐纯机载独立模式，并在 Windows UE `CoastalHarbor` 中完成零服务器联机实飞验收：

- **任务 1（`--planner template --vlm none`，16 次实飞、0 碰撞、零服务器）**：用本机 22M 冻结 DINOv2（显存 `< 0.5 GB`）做多尺度空间特征格互相关 + 水平翻转自检（`TemplateViewpointPlanner`，单次视角决策仅 `48–161 ms`）。16 次视觉伺服 **16/16（100%）`range_confirmed` 收敛**：
  - **有遮挡（`occluded`）**：本机模板规划 **4/4（100%）** 准确触发无真值 180° 绕飞换位，指定部位拍清率从不换位直飞的 **`0/4 (0%)`** 跃升至 **`3/4 (75%)`**（追平 27B 服务器版，且平均耗时由 `69.7 s` 降至 **`58.0 s`**）；
  - **无遮挡（`direct`）**：`preset_recheck` `4/4 (100%)`，`active_viewpoint` `3/4 (75%)`；全工况合计 **`6/8 (75%)`** vs `preset_recheck` `4/8 (50%)`。
  - **诚实记录 2 例失败**：`Vessel_037 occluded` 绕飞后中继距船 `27.7 m` 致末段未锁船；`Building_078 direct` 因 `Shop4` 正立面本身左右完全对称，悬停微抖下水平翻转优势略低于 `0.012` 阈值误触发翻面（后续对左右对称建筑宜加中继前后分数对比复核，且当前阈值 `0.58 / 0.012` 仅在首轮 4 目标标定，留出泛化待测）。参考模板在 `data/templates/coastal_harbor_pilot/`。[独立实飞报告](../../runs/harbor/20261125-task1-standalone-template/report.md) · [汇总 JSON](../../runs/harbor/20261125-task1-standalone-template/summary.json) · [近景拼图](../../runs/harbor/20261125-task1-standalone-template/final_closeups_grid.jpg)
- **任务 2（`--vlm none`）**：纯 RGB-D 深度几何完成破口测量、净空判定、对准穿洞与退出，零服务器调用（详见上文任务 2 实测）。
- **任务 3（`--detector rgbd`，在线实飞、0 碰撞、零服务器、0 GPU 显存）**：沿 `Building_098` 32.2 m 屋檐线实时采集 15 帧 RGB-D，飞行耗时 **`32.84 s`**，单帧深度平面残差连通段检测仅 **`3.9–8.1 ms`**。**有效覆盖率 `100.0%`**，**漏拍 `0`**，损伤区间估计 **`[16.00, 26.00] m`**（真值 `[16.10, 26.83] m`），**起点误差 `0.10 m`、终点误差 `0.83 m`、IoU `0.9091`**（与离线回放逐项一致）。回归测试共 **15/15 通过**。[实时独立报告](../../runs/harbor/20261125-task3-standalone-live/report.md) · [15 帧追踪拼图](../../runs/harbor/20261125-task3-standalone-live/line_inspection_grid.jpg) · [离线回放对照](../../runs/harbor/20261125-task3-line-standalone-rgbd/report.md)

### 试点收尾修复、任务 2 真入室闭环与全任务双视角录屏（2026-11-25 晚）

针对首轮试点暴露的 3 项缺口完成修复、场景补建与联机实飞复验，并新增轻量单机双视角录屏模块 [recorder.py](../../src/harbor/recorder.py)（1280×416 `Chase + FrontCamera` 20 fps H.264，实时叠加 DINOv2 热力图/破口掩码/屋面破损红框与中文状态栏），三个渔港任务脚本均已支持 `--record-video`。

- **任务 1 两个试点缺口修复与复验（全工况 8/8 = 100% 拍清、0 碰撞）**：
  - **修复内容**：（a）`TemplateViewpointPlanner` 默认翻转优势阈值从 `0.012` 改为 `0.0`（仅当水平镜像相关性高于原图即 `sc_flip > sc_orig` 时判为对侧镜像，消除 `Building_078` 左右对称正立面的误翻面）；（b）`estimate_target_center_from_depth` 优先按目标 `template_roi` 采样前景深度，为小船设置 `depth_center_offset_m = 1.5 m` 与 `max_orbit_standoff_m = 20.0 m`，并按 `orbit_r * tan(|pitch|)` 对齐绕飞落点高度，消除 `Vessel_037 occluded` 中继点偏远致小船落出 `template_roi` 上方的问题。
  - **单机无服务器版全 8 工况复飞（`--planner template --vlm none --record-video`）**：`direct` **`4/4 (100%)`**、`occluded` **`4/4 (100%)`**，总计 **`8/8 (100%)` 拍清、0 碰撞**（平均部位距 `8.60 m`，平均停距误差 `1.65 m`）；其中 `Vessel_037 occluded` 中继点精准居中（`v = 538.8 / 1080 px`）、末帧抵近至 `5.84 m`，`Building_078 direct` 直接抵近 `14.6 s` 拍清，全部 8 次飞行均生成可播 H.264 MP4。[复飞报告](../../runs/harbor/20261125-task1-standalone-v2-video/report.md) · [Vessel_037 绕后录屏](../../runs/harbor/20261125-task1-standalone-v2-video/captures/Vessel_037/occluded/active_viewpoint/flight.mp4)
  - **远端 27B VLM 版单点复测（`Vessel_037 occluded`，`--record-video`）**：绕飞中继距 `19.42 m`、末帧抵近至 `6.32 m`，**`clear = True`、0 碰撞**（同时仍诚实保留其终评对白色船壳微凹陷漏报的原始记录 `verdict = ruled_out`）。[27B 补测报告](../../runs/harbor/20261125-task1-v2-qwen27b-vessel037-fix/report.md) · [27B 绕后录屏](../../runs/harbor/20261125-task1-v2-qwen27b-vessel037-fix/captures/Vessel_037/occluded/active_viewpoint/flight.mp4)
- **任务 2 物理可通行 vs 受阻同阈值对照与真入室闭环（`min_passable_clearance_radius_m = 1.85 m`，0 碰撞）**：
  - **场景补建**：基于 `harbor_meshes.py` 新增 `clear_passable_bay=True` 变体，用 Blender 3.6 导出移除 `j=4` 缺失格室两根水平钢檩条的 `ShedTornRoof_Passable.fbx`（保留 `j=3` 掀翻板与檩条，[harbor_roof_passable.py](../../src/scene_build/harbor_roof_passable.py)），经 UE 5.2 离线命令 [harbor_apply_passable_shed.py](../../src/scene_build/harbor_apply_passable_shed.py) 仅赋给 `Building_098`，`Building_095` 保持原状 `ShedTornRoof` 作受阻对照。
  - **实飞结果（同一 `1.85 m` 阈值）**：
    - `Building_098`（可通行正样本）：顶视测得最大净空半径 **`2.484 m`**（理论真值 `2.51 m`，误差 `2.4 cm`）、面积 `44.41 m²`（误差 `6.88%`）→ 判定 `enter` → RGB-D 实时对准并垂直穿顶入室至 **`alt = 6.04 m`（`stop = interior_reached`）** → 室内前视取证（`qwen3.5:27b` 独立确认 `inside_building = true`, `roof_damage_confirmed = true`，识别出内墙、地面与屋顶破口直射光线）→ **原路垂直安全退出（`exited = true`）**，全程 `53.11 s`、**0 碰撞**，生成 `36.75 s` H.264 双视角录屏。
    - `Building_095`（原状受阻对照）：同阈值下测得最大净空半径 **`1.775 m < 1.85 m`**（面积 `47.56 m²`，误差 `0.27%`）→ 安全触发 **`blocked_abort`** 拒飞，**0 碰撞**。
    - [对照汇总 JSON](../../runs/harbor/20261125-task2-passable-vs-blocked-video/summary.json) · [098 破口叠加图](../../runs/harbor/20261125-task2-passable-vs-blocked-video/Building_098/nadir_breach_overlay.jpg) · [098 室内实拍](../../runs/harbor/20261125-task2-passable-vs-blocked-video/Building_098/interior_forward.jpg) · [098 穿顶入室录屏](../../runs/harbor/20261125-task2-passable-vs-blocked-video/Building_098/indoor_entry.mp4)
- **任务 3 实飞录屏复验（`--detector rgbd --record-video`）**：`35.99 s`、15 帧、**0 碰撞**，有效覆盖率 **`100.0%`**、漏拍 **`0`**、估计区间 `[16.00, 26.00] m`（起点误差 `0.10 m`、终点误差 `0.83 m`、**IoU `0.9091`**），同步生成带实时红色破损框的双视角录屏。[报告](../../runs/harbor/20261125-task3-standalone-video/report.md) · [沿线巡检录屏](../../runs/harbor/20261125-task3-standalone-video/line_inspection.mp4)
- **回归测试与未验证项**：单元测试 `test_harbor_part_recheck.py`、`test_harbor_indoor_entry.py`、`test_harbor_line_inspection.py`、`test_coordination.py` 共 **17/17 全部通过**。未验证项：留出集 26 个重点目标（含 12 辆车与多栋连排仓库沿线）的跨类别泛化评测，以及微损细粒度 VLM 召回率提升。

## 2026-11-26 实验文件盘点与空间清理

**目的**：按用户确认的 A + B + C 清单清理历史中断目录、废弃重试子目录及无回放依赖的新版重型输入缓存，保留全部正式实验结果、RViz 模板切换/入室回放数据、`.mp4` 录屏、多机协同及沿海渔港二场景数据。本次未运行新实验或修改控制代码。

**清理范围与实测结果（共删除 29,601 个文件、61.67 GiB / 66,216,870,651 字节，磁盘使用率由 26% 降至 20%）**：
- **A 组（零散残余与半截中断目录，3,174 个文件、6.45 GiB）**：清理根目录遗留 `projectairsim_client.log`、空目录 `runs/waypoint/waypoint-flight`、`data/captures/aircraft_a_tail/20261114-exposure-check-2`、`runs/scenes/20261124-boundary-concept`、30 个空目录与 17 个 0 字节日志，以及未被引用的中断目录 `20261119-p1-revalidation/10-hangar-209/repeat-01-incomplete-1795100991`、`20261120-p26-graded-active/10-hangar-209/repeat-01-incomplete-1795144684` 与 `1795148791`（保留被引用的 `18-tower-7889/repeat-01-incomplete-1795151552`）。
- **B 组（旧版过程重试与作废批跑，13,452 个文件、16.91 GiB）**：清理 `runs/approach/20261116-coarse-to-fine/` 中未被 `summary.json` 收录的 57 个过程重试子目录（`892.2 MiB`）、`runs/opening-validation/20261112-alignment-preflight`，以及被 11-19 复验取代的 `runs/evaluation/20261118-airport-handoff-revalidation/` 下 19 个目标原始子目录（保留顶层 `summary.json`、`targets.csv`、`shutdown.json` 等摘要文件）。
- **C 组（新版过程调试与无回放依赖缓存，12,975 个文件、38.31 GiB）**：清理 11-18 未入报告的调试目录（`20261118-aircraft-template-e2e`、`20261118-aircraft-b-instance-verification`、`20261118-aircraft-b-staged-shadow`、`20261118-identity-persistence`、`20261118-new-model-e2e`、`20261118-new-model-e2e-repeat`、`20261118-wsl-gateway-retest/attempt-01`、`20261118-shadow-stability`、`evaluation/20261118-{shadow-stability,active-replay,visible-part-evidence}`），并清理 `runs/evaluation/20261120-p26-graded-active/` 下的 58 份 `.h5`（`active-inputs.h5` 等）与 19 个 `viz_dump/` 目录（保留报告、日志与全套 `.mp4` 录像）。

**保留与限制**：`runs/approach/20261116-coarse-to-fine/` 全部 28 个验收目录（含 `viz_dump/`、`frames/`、`run.h5`、`.mp4`）、`runs/approach/20261119-active-remaining-targets/`、`runs/opening-*`、`runs/indoor/`、`runs/coordination/`、`runs/scenes/` 与 `runs/harbor/` 均完整保留；同时在 [review.py](../../runs/visualization/20261119-airport-target-review/review.py) 补齐 `f14`/`f35` 到 `aircraft-a`/`aircraft-b` 的旧档案兼容映射，经 `--batch passed --verify` 与 `--batch active --verify` 对全 19 目标核验通过；已清理目录不再支持离线逐帧回放或重算。

## 2026-11-27 DOB-CBF-QP 安全视觉伺服实现与沿海渔港原生气动风场实飞对照

**目的**：在保持原解耦比例控制器（`baseline_p`）零破坏兼容的前提下，新增统一的 **DOB-CBF-QP**（速度扰动观测器 + 相机交互矩阵 FOV-CBF + RGB-D 障碍与短时盲区记忆 Depth-CBF）安全滤波模块 [cbf_qp_servo.py](../../src/control/cbf_qp_servo.py)，完成离线数学/动力学验证，并在 Windows UE `CoastalHarbor` 中启用 ProjectAirSim 原生空气动力学风场（`world.set_wind_velocity`），对比 `baseline_p` 与 `DOB-CBF-QP` 在正常无风及 `18 m/s`（8 级大风）原生风场下的实飞表现。

**环境与参数**：Windows UE 5.2（`CoastalHarbor` Play 模式），WSL `airsim`（NumPy 2.2.6 + SciPy 1.15.3，零新增外部依赖）经 `172.21.192.1:8989/8990` 连接 ProjectAirSim；本地 RTX 4060 Ti 运行冻结 DINOv2 ViT-S/14；`part_recheck.py` 与 `indoor_entry.py` 新增 `--controller baseline_p|cbf_qp`、消融开关及 `--wind-north-mps / --wind-east-mps`（直接调用引擎原生 `world.set_wind_velocity` 并在退出时归零，风速真值不进入控制器），全部实飞同步开启 `--record-video`。

**原生气动风场标定探针（出生点 15 m 悬停，每档 2.6 s 零速指令）**：东向风速 `0 / 6 / 10 / 15 / 20 m/s` 对应的实测漂移为 `0.000 / 0.146 / 0.455 / 1.057 / 2.030 m`（近似风速平方阻力律），真实机身倾角达 `0.00° / -0.53° / -1.48° / -3.36° / -6.41°`。

**离线验证（`python -W error::RuntimeWarning -m unittest`，29/29 通过、0 警告）**：
- `-30° / -45° / -90°` 解析图像雅可比与 3D 针孔投影有限差分误差 `< 1e-4`；
- 斜视激进前飞下，无 FOV-CBF 丢锁、开启 FOV-CBF 全程稳锁画内（最大偏离 `< 0.88`）；
- 斜视大偏角 + 侧方障碍立柱 + 侧风对照：`baseline_p` 逼近障碍至 `0.71 m`，`cbf_qp` 保持 `> 2.2 m` 安全净距到达停机（单步中位 `0.088 ms`）；
- 穿顶入室盲区记忆消融（关闭 DOB 隔离测试）：洞缘移出下视 FOV 后，`baseline_p` 与 `cbf_no_memory` 均撞壁，完整 `cbf_qp`（含 `LocalObstacleMemory`）凭 6 s 体素记忆 0 碰撞安全穿入；
- 独立 DOB 单测验证 `0.55 m/s` 恒定侧风下稳态位置误差由 `~1.96 m` 收敛至 `< 0.15 m`。

**UE5 联机实飞结果（全部走原生 `world.set_wind_velocity`，全程 0 碰撞）**：

| 试验与原生风场工况 | 控制器 | 实飞结果与停机原因 | 关键指标（耗时 / 误差 / QP 延迟 / DOB 估计） | 记录与录屏 |
|---|---|---|---|---|
| 任务 2 无风（`Building_098` + `095`） | `cbf_qp` | `098` 穿顶入室+退出（`interior_reached`, `alt=6.04 m`）；`095` 受阻拒飞（`1.777 < 1.85 m`） | `28.27 s` / 317 步；QP 中位 **`0.354 ms`**（P95 `0.967 ms`）；0 碰撞 | [汇总](../../runs/harbor/20261127-task2-cbf-normal/summary.json) · [098 录屏](../../runs/harbor/20261127-task2-cbf-normal/Building_098/indoor_entry.mp4) |
| 任务 2 原生东向 `18 m/s` 大风（`Building_098`） | `baseline_p` | **未入室**（`opening_lost`, `alt=34.55 m`） | 最大水平误差被吹至 **`14.753 m`**，505 步 0 下降，最终破口被吹出视野 | [汇总](../../runs/harbor/20261127-task2-nativewind18-baseline/summary.json) · [录屏](../../runs/harbor/20261127-task2-nativewind18-baseline/Building_098/indoor_entry.mp4) |
| 任务 2 原生东向 `18 m/s` 大风（`Building_098`） | **`DOB-CBF-QP`** | **成功穿顶入室**（`interior_reached`, `alt=6.04 m`，`entered=True, exited=False`） | `34.62 s` / 335 步（87 步逆风对准 + 248 步穿洞）；DOB 在线估出等效漂移 **`[-0.001, 0.948, -0.030] m/s`**；QP 中位 **`0.510 ms`**（P95 `1.918 ms`）；0 碰撞 | [汇总](../../runs/harbor/20261127-task2-nativewind18-dob-cbf/summary.json) · [录屏](../../runs/harbor/20261127-task2-nativewind18-dob-cbf/Building_098/indoor_entry.mp4) |
| 任务 1 原生东向 `18 m/s` 大风（`Building_071 / direct`，直飞对照） | `baseline_p` | **未收敛**（`duration_limit`, `42.42 s`） | 从 `24.41 m` 被大风**倒吹至 `28.80 m`**（`stop_d = 26.27 m`），0 碰撞 | [报告](../../runs/harbor/20261127-task1-nativewind18-baseline/report.md) · [录屏](../../runs/harbor/20261127-task1-nativewind18-baseline/captures/Building_071/direct/preset_recheck/flight.mp4) |
| 任务 1 原生东向 `18 m/s` 大风（`Building_071 / direct`，直飞对照） | **`DOB-CBF-QP`** | **逆风收敛停机**（`range_confirmed`, `21.43 s`） | 推进至 **`10.63 m`**（`stop_d = 9.66 m`），DOB 估出 **`[-0.007, 0.665, -0.023] m/s`**，QP 中位 **`0.258 ms`**（P95 `0.916 ms`），0 碰撞 | [报告](../../runs/harbor/20261127-task1-nativewind18-dob-cbf/report.md) · [录屏](../../runs/harbor/20261127-task1-nativewind18-dob-cbf/captures/Building_071/direct/preset_recheck/flight.mp4) |
| 任务 1 原生东向 `18 m/s` 大风（`Vessel_037 / direct`，直飞对照） | `baseline_p` / `DOB-CBF-QP` | 两者均未达近距拍清（0 碰撞） | `baseline_p` 被吹远至 `36.67 m`；`DOB-CBF-QP` 推进至 `17.26 m`（DOB 估风 `+0.803 m/s`，QP 中位 `0.704 ms`），8 级大风下 `~6°` 持续滚转倾角导致小船 DINO 偏移 | [基线报告](../../runs/harbor/20261127-task1-nativewind18-baseline/report.md) · [CBF 报告](../../runs/harbor/20261127-task1-nativewind18-dob-cbf/report.md) |

**过程排查、诚实限制与未验证项**：
1. 首次实现 FISTA 对偶求解器时用全 1 向量做幂迭代低估了正负盒约束矩阵的最大特征值，触发数值溢出警告；改为小矩阵精确最大特征值 `eigvalsh(G)[-1] * 1.05` 后在 `-W error::RuntimeWarning` 下零警告通过。
2. 原生 `18 m/s` 首轮实飞中发现 `speed_cap_mps`（`0.7 m/s`）误截断了含抗风前馈的总输出速度，导致进入 `13 m` 近距限速后顶不动 `~0.95 m/s` 气动风偏；改为限制**对地净速度** `v_ground = u_safe + d_hat_body` 后，`Building_071` 立刻在 `21.43 s` 内逆风收敛至 `9.66 m`。
3. 诚实限制：（a）`Building_098` 在 `18 m/s` 原生大风下穿顶入室成功但退出阶段调用未挂 DOB 的 `move_to_position_async` 报 `exited=False`；（b）`Building_071` 停机后切回 `hover_async()` 拍照的 `0.5 s` 内被 8 级大风略微吹偏，使雨棚参考点滑至右画边外 `15 px`（`u=1935.8`）；（c）早期用指令叠加模拟风的 5 组草稿目录已清理，本节仅保留原生风场与无风实测。未验证项：时变阵风、真实 UE 窄通道障碍绕避与海港 26 个留出目标批跑。

## 2026-11-28 Archify 架构诊断、跨包循环依赖解耦与双场景架构图试点

**目的**：使用 Archify v3.3.2 对 `src/` 执行静态架构体检并生成试点交互式架构图；针对体检检出的唯一错误级包循环依赖（`COUP-6ac7e0b75e73`：`control → perception → evaluation → control`，涉及 `training`）完成最小解耦与全量单测回归。

**环境与参数**：本机 WSL（Ubuntu 22.04），原生 Linux Node `v24.22.1` + Archify v3.3.2（`explainer` 设为 `on-demand`）；Python `airsim` 环境执行 `python -W error::RuntimeWarning -m unittest discover -s tests -v`。

**方法**：
- 首次静态体检分析 `src/` 下 144 个 Python 文件（0 解析错误），共检出 181 条诊断（`error: 1`、`warning: 85`、`info: 95`），其中文件级 `coupling/import-cycle = 0`，唯一 `error` 为 `perception/` 与 `training/` 反向导入 `evaluation/` 通用辅助函数导致的包层级闭环。
- 新增零内部依赖叶子模块 [artifacts.py](../../src/common/artifacts.py)（迁移 `read`、`write`、`digest`）与 [proposal_utils.py](../../src/perception/proposal_utils.py)（迁移 `SOURCES`、`ratio`、`bin_name`、`point_hit`、`crop_coverage`、`grouped`、`box_iou`、`peak_candidates`、`coverage_summary`、`fuse_candidates`）；改写 `active_verification.py`、`shadow_verification.py`、`multicandidate_verification.py`、`train_scene_proposals.py` 的导入，在 `eval_template_selection.py` 与 `eval_proposal_fusion.py` 保留同名重导出以兼容既有调用与单测，并同步更新 `docs/ARCHITECTURE.md` 与 `src/README.md`。
- 同时基于 [candidate.json](../../runs/visualization/20261128-archify-demo/diagram/candidate.json) 运行 `archify finalize architecture` 生成双场景试点交互架构图。

**结果**：
- **全量单元测试**：`205/205` 全部通过（耗时 `7.643 s`，`-W error::RuntimeWarning` 零警告）。
- **Archify 代码体检复核**：共分析 `146` 个 Python 文件（0 解析错误），诊断总数由 `181` 条降至 **`176`** 条，其中 **`error` 由 `1` 降至 `0`**（`coupling/cycle = 0`、`coupling/import-cycle = 0`），`warning` 由 `85` 降至 `81`，`info` 为 `95`。
- **双场景试点架构图**：`validate`（`9/9` 通过，0 错误 0 警告）、`deliver`（36 处源码引用核验通过）、`check`（0 错误 0 警告，`properCrossings = 0`）均通过。

**结论、限制与未验证项**：
1. 跨包循环依赖已消除，`src/` 恢复严格单向层级且离线单测零回归。
2. **源码 SHA-256 变更影响**：修改 `eval_template_selection.py`、`eval_proposal_fusion.py`、`active_verification.py`、`multicandidate_verification.py`、`shadow_verification.py` 会改变其源文件哈希，后续若需加载早期机场已冻结验证产物（`frozen.json`）须重新冻结（本次未实测旧冻结产物回放）。
3. **试点架构图待修订与未验证项**：（a）试点架构图将仅用于机场 6 机的多机协同调度中心（`SurveyCenter` / `SurveyStore`）与海港单机任务放在同一任务调度框内，归属暂未拆分，待项目结构稳定后修订；（b）WSL 内未安装 Linux 版 Chrome/Chromium/Edge，`archify browser-check` 状态为 `skipped`（`viewer/chrome-unavailable`），真实浏览器视口渲染效果尚未经自动化实测。

[代码体检工作台](../../runs/visualization/20261128-archify-demo/code-analysis/analysis/repo.analysis.html) · [体检原始 JSON](../../runs/visualization/20261128-archify-demo/code-analysis/analysis/findings.json) · [试点架构图 HTML](../../runs/visualization/20261128-archify-demo/diagram/research-project.architecture.html) · [架构图配置](../../runs/visualization/20261128-archify-demo/diagram/candidate.json) · [工件读写工具](../../src/common/artifacts.py) · [候选提案工具](../../src/perception/proposal_utils.py)

## 2026-11-30 DOB-CBF-QP 抗风闭环收尾与时变阵风 UE5 实飞对照

**目的**：修复 11 月 27 日 `18 m/s` 原生大风实飞暴露的三项遗留缺口——（1）任务 2 穿顶入室后垂直退出未挂 DOB 导致 `exited=False`；（2）任务 1 停机确认帧与拍照前 `0.5 s` 悬停丢失 DOB 抗风前馈导致目标滑出画边；（3）任务 1 小船在风中因固定下降偏置下沉至 `2.42 m` 致水面触发 `guard_d` 提前停机——并新增原生时变阵风（`sine` 正弦阵风、`step` 阶跃阵风）实飞对照验证。

**环境与参数**：Windows UE 5.2（`CoastalHarbor` Play 模式），WSL `airsim` 经 `172.21.192.1:8989/8990` 连接 ProjectAirSim；本地 RTX 4060 Ti 运行冻结 DINOv2 ViT-S/14；新增 `VelocityDisturbanceObserver.seed()`、`evaluate_wind_profile_ned()`（[cbf_qp_servo.py](../../src/control/cbf_qp_servo.py)）以及 `NativeWindDriver`、`hold_dob_hover()`、`run_dob_assisted_vertical_exit()`（[visual_servo.py](../../src/coordination/visual_servo.py)），接入 [indoor_entry.py](../../src/harbor/indoor_entry.py) 与 [part_recheck.py](../../src/harbor/part_recheck.py)（`--wind-profile constant|sine|step`、`--wind-gust-amp-mps`、`--wind-gust-period-s`），`baseline_p` 保持零改动兼容。

**离线回归验证**：`python -W error::RuntimeWarning -m unittest discover -s tests -v` 共 **208/208 全部通过**（`11.165 s`，零警告），新增风场曲线、DOB 种子初始化与正弦阵风跟踪、异步 DOB 悬停与强横风垂直退出 3 组测试（[test_cbf_qp_servo.py](../../tests/test_cbf_qp_servo.py)）。

**UE5 联机实飞结果（全部走引擎原生 `world.set_wind_velocity`，全程 0 碰撞，均生成 H.264 双视角录屏）**：

| 试验与原生风场工况 | 控制器 | 实飞结果与停机原因 | 关键指标（耗时 / 精度与误差 / QP 延迟 / DOB 估计） | 记录与录屏 |
|---|---|---|---|---|
| 任务 2 恒定东向 `18 m/s`（`Building_098`） | **`DOB-CBF-QP`** | **完整入室 + 原路退出**（`entered=True, exited=True, col=0`） | 破口净空 `2.519 m`（误差 `9 mm`）；入室 `34.75 s`（`alt=6.09 m`，QP 中位 **`0.338 ms`**）；DOB 退出 **`15.94 s`** 爬至 `27.60 m`，全程最大水平偏离仅 **`0.771 m`**（`< 2.51 m`） | [汇总](../../runs/harbor/20261130-task2-nativewind18-dob-cbf-full/summary.json) · [退出轨迹](../../runs/harbor/20261130-task2-nativewind18-dob-cbf-full/Building_098/exit_servo_trace.json) · [录屏](../../runs/harbor/20261130-task2-nativewind18-dob-cbf-full/Building_098/indoor_entry.mp4) |
| 任务 2 正弦阵风 `12 ± 6 m/s, T=8 s`（`Building_098`，`6–18 m/s` 连续波动） | `baseline_p` | **未入室**（`duration_limit`, `entered=False, exited=False`） | 55.39 s / 665 步全程困在 `alt=34.33 m` 无法对准下降，0 碰撞 | [汇总](../../runs/harbor/20261130-task2-gust-sine-baseline/summary.json) · [风场记录](../../runs/harbor/20261130-task2-gust-sine-baseline/wind_history.json) · [录屏](../../runs/harbor/20261130-task2-gust-sine-baseline/Building_098/indoor_entry.mp4) |
| 任务 2 正弦阵风 `12 ± 6 m/s, T=8 s`（`Building_098`，`6–18 m/s` 连续波动） | **`DOB-CBF-QP`** | **完整入室 + 原路退出**（`entered=True, exited=True, col=0`） | 入室 `29.94 s`（`alt=6.05 m`，QP 中位 **`0.406 ms`**）；DOB 退出 **`18.18 s`** 爬至 `27.59 m`，最大水平偏离 **`0.895 m`**；DOB 东向估计随波峰波谷实时跟踪 `0.14–1.25 m/s` | [汇总](../../runs/harbor/20261130-task2-gust-sine-dob-cbf/summary.json) · [风场记录](../../runs/harbor/20261130-task2-gust-sine-dob-cbf/wind_history.json) · [录屏](../../runs/harbor/20261130-task2-gust-sine-dob-cbf/Building_098/indoor_entry.mp4) |
| 任务 1 恒定东向 `18 m/s`（`Building_071 / direct`） | **`DOB-CBF-QP`** | **逆风收敛且拍清**（`range_confirmed`, **`clear=True`**, `col=0`） | `24.92 s`，`stop_d=9.78 m`，部位距 **`10.92 m`**，雨棚参考点稳落画内 **`(1659.5, 794.9)`**（11.27 曾滑出至 `1935.8`），QP 中位 **`0.212 ms`** | [汇总](../../runs/harbor/20261130-task1-nativewind18-dob-cbf-v2/summary.json) · [录屏](../../runs/harbor/20261130-task1-nativewind18-dob-cbf-v2/captures/Building_071/direct/preset_recheck/flight.mp4) |
| 任务 1 恒定东向 `18 m/s`（`Vessel_037 / direct`） | **`DOB-CBF-QP`** | **抵近至近距但偏航越中线**（`duration_limit`, `clear=False`, `col=0`） | 下滑道防下沉修正使 `stop_d` 由 `17.15 m` 改善至 **`7.61 m`**（`dist=7.42 m`，QP 中位 `0.608 ms`），但 8 级纯横风下 DOB 初期收敛瞬态使无人机越过狭长船体左舷中线（`view_angle=153.17°`） | [汇总](../../runs/harbor/20261130-task1-nativewind18-dob-cbf-v2/summary.json) · [录屏](../../runs/harbor/20261130-task1-nativewind18-dob-cbf-v2/captures/Vessel_037/direct/preset_recheck/flight.mp4) |
| 任务 1 阶跃阵风 `10 → 18 m/s, T=10 s`（`Building_071 / direct`） | `baseline_p` | **未收敛**（`duration_limit`, `clear=False`, `col=0`） | `47.97 s` 超时卡在 `stop_d=18.69 m`（`dist=18.22 m`） | [汇总](../../runs/harbor/20261130-task1-gust-step-baseline/summary.json) · [录屏](../../runs/harbor/20261130-task1-gust-step-baseline/captures/Building_071/direct/preset_recheck/flight.mp4) |
| 任务 1 阶跃阵风 `10 → 18 m/s, T=10 s`（`Building_071 / direct`） | **`DOB-CBF-QP`** | **快速收敛停机**（`range_confirmed`, `clear=False`, `col=0`） | **`25.79 s`** 收敛至 `stop_d=11.23 m`（`dist=12.03 m`，比基线快近 1 倍、近 `7.5 m`，QP 中位 `0.225 ms`），但停机瞬间恰逢 `+8 m/s` 阶跃突风使靠右雨棚点瞬时偏至 `(2019.2, 1183.0)` | [汇总](../../runs/harbor/20261130-task1-gust-step-dob-cbf/summary.json) · [录屏](../../runs/harbor/20261130-task1-gust-step-dob-cbf/captures/Building_071/direct/preset_recheck/flight.mp4) |

**结论、局限与未验证项**：
1. 11 月 27 日遗留的两项主收尾缺口均已闭环修复并实飞证实：任务 2 在 `18 m/s` 恒定大风与 `12 ± 6 m/s` 正弦阵风下均实现 **0 碰撞入室 + 取证 + 原路安全退出**；任务 1 `Building_071` 在 `18 m/s` 恒定大风下实现 **`clear=True` 稳停拍清**。
2. **诚实边界**：（a）狭长小船 `Vessel_037` 在 `18 m/s` 纯横风下虽不再陷水停机，但 DOB 初期收敛瞬态仍有横向越线；（b）`+8 m/s` 瞬时方波阶跃突风在停机拍照瞬间仍会造成靠边缘目标点的短暂画幅越界；（c）未验证项：海港剩余 26 个留出重点目标批跑、真实 UE 窄通道障碍绕避，以及 VLM 离线微损定损对照。

## 2026-11-30 沿海渔港留出集正式评测（冻结代码 `2d44e8f`：任务 1 跨类别 9 目标 + 任务 3 跨双栋 66 m 长沿线）

**目的**：在严格冻结控制代码（提交 `2d44e8f`）、模型（冻结 DINOv2 ViT-S/14 + `qwen3.5:27b --no-think`）、伺服参数与几何拍清判据的前提下，在**与首轮试跑 0 重叠的留出目标**上验证跨外观、跨大类（含首次评测的车辆大类与水上目标）及跨双栋长沿线的泛化边界，如实保留全部失败与局限。

**环境与冻结配置**：Windows UE 5.2（`CoastalHarbor` Play 模式），WSL `airsim` 经 `172.21.192.1:8989/8990` 连接 ProjectAirSim；本地 RTX 4060 Ti 运行冻结 DINOv2 + `DOB-CBF-QP` 控制器；237 服务器 Ollama 提供 `qwen3.5:27b --no-think`。两份留出配置：[任务 1 9 目标留出配置](../../configs/missions/coastal_harbor_part_recheck_heldout.json)、[任务 3 跨双栋 66 m 沿线配置](../../configs/missions/coastal_harbor_line_inspection_heldout.json)。

### 任务 3 留出集：跨双栋 66.0 m 连续码头仓库屋檐线（`Building_095` 受损 + 栋间空档 + `Building_107` 完好）

沿码头连续飞行 `66.0 m`（超过首轮单栋 `32.2 m` 的 2 倍），包含 `Building_095` 完好段 `[0, 16.1] m` → 受损破口段 `[16.1, 26.83] m` → 完好东段 `[26.83, 32.2] m` → 栋间空档 `[32.2, 43.0] m` → 完好仓库 `Building_107` `[43.0, 66.0] m`。同一批实飞 27 帧 RGB-D（飞行 `69.58 s`、0 碰撞）对比纯机载 RGB-D 与 27B VLM 离线同帧回放：

| 检测方式 | 有效覆盖率 | 漏拍区段 | 空中碰撞 | 损伤区间真值(m) | 估计区间(m) | 起点/终点误差(m) | 区间 IoU | 栋间空档与完好栋误报 |
|---|---:|---:|---:|---|---|---|---:|---|
| 纯机载 RGB-D（`5.2–20.7 ms/帧`, 0 GPU） | **100.0%** | 0 | 0 | `[16.10, 26.83]` | `[16.5, 24.0]` + `[32.5, 52.5]` | `16.40 / 25.67` | `0.2419` | **有误报**（将栋间空档与屋面阶差判为深度异常） |
| 语义 VLM（`qwen3.5:27b --no-think`） | **100.0%** | 0 | 0 | `[16.10, 26.83]` | **`[15.5, 27.5]`** | **`0.60 / 0.67`** | **`0.9167`** | **零误报**（`F14–F26` 全部 13 帧 `dmg=False`） |

- **核心结论**：清晰界定了双模式适用边界——纯机载深度几何在单栋连续屋面上高速且精准（首轮 IoU `0.9091`），但跨双栋间断空档会产生几何假阳性；语义 VLM 可在跨栋空档与完好对照建筑上实现零误报并保持 `IoU = 0.9167`。[RGB-D 报告](../../runs/harbor/20261130-heldout-task3-line-rgbd/report.md) · [27B 回放报告](../../runs/harbor/20261130-heldout-task3-line-qwen27b/report.md) · [沿线录屏](../../runs/harbor/20261130-heldout-task3-line-rgbd/line_inspection.mp4)

### 任务 1 留出集：9 个跨类别全新目标 × 2 工况 × 3 条件（54 组主试验 + 6 组船只手性因果复验）

**目标构成与起点核验**：3 建筑（`Building_112` 受损港务办公楼、`Building_085` 受损鱼市、`Building_116` 完好办公楼）、3 船只（`Vessel_035` 受损搁浅弯桅拖船、`Vessel_026` 受损水上快艇、`Vessel_033` 完好搁浅快艇）、3 车辆（全新未见大类：`Vehicle_092` 侧翻自卸货车、`Vehicle_084` 压顶厢式货车、`Vehicle_075` 完好皮卡）。经实拍几何核验，18/18 起点全部满足 `direct vis=True`、`occluded vis=False`。[首轮核验拼图](../../runs/harbor/20261130-heldout-starts-check/starts_grid.jpg) · [补验拼图](../../runs/harbor/20261130-heldout-starts-check-patch/starts_grid.jpg)

**1. 原始冻结批跑（54 组试验 / 36 次实飞，零调参）与船只手性因果复验（6 次实飞）**：
- **底层伺服跨类别泛化（36 次主批跑 + 6 次复验 = 42 次实飞）**：**全程 0 空中碰撞（`0/42`）**，**`40/42 (95.2%)` 正常 `range_confirmed` 收敛**，QP 中位求解延迟 **`0.415 ms`**；无遮挡直飞（`preset_recheck`）在 9 个未见目标上达到 **`8/9 (88.9%)` 拍清**（建筑 `3/3`、船只 `3/3` 含水上快艇、车辆 `2/3`）。
- **船只手性标签根因与因果验证**：原始批跑中 3 艘船的 `active_viewpoint` 为 `0/6`，逐帧核查发现系 UE 左手系导出使 `direct` 面实际为**右舷（starboard）**而配置文字沿用首轮写成了**“左舷”**，`qwen3.5:27b` 实际 **6/6（100%）** 正确识别了左右舷并按文字反向绕飞；仅更正 3 艘船任务文字 `左舷 → 右舷`（代码与控制参数零改动）后，3 艘船 `active_viewpoint` 立即跃升至 **`6/6 (100.0%)` 拍清、0 碰撞、有遮挡停距误差仅 `0.44 m`**。

| 工况 | 条件 | 试验数(目标) | 指定部位拍清率（原始 / 更正船只手性标签后） | 复评正确率（三档覆盖后 / 原始五档） | 误报(FP) | 碰撞 |
|---|---|---:|---|---:|---:|---:|
| 无遮挡(`direct`) | A. 只用首轮远景 | 9 (9) | `0/9 (0.0%)` | `3/9 (33.3%)` / `1/9 (11.1%)` | 0 | 0 |
| 无遮挡(`direct`) | B. 预设直飞(`DOB-CBF-QP`) | 9 (9) | **`8/9 (88.9%)`** | `5/9 (55.6%)` / `3/9 (33.3%)` | 0 | 0 |
| 无遮挡(`direct`) | C. 主动选视角(`27B + CBF`) | 9 (9) | `3/9 (33.3%)` / **`6/9 (66.7%)`** | `3/9 (33.3%)` / `2/9 (22.2%)` | 0 | 0 |
| 有遮挡(`occluded`) | A. 只用首轮远景 | 9 (9) | `0/9 (0.0%)` | `3/9 (33.3%)` / `1/9 (11.1%)` | 0 | 0 |
| 有遮挡(`occluded`) | B. 预设直飞(`DOB-CBF-QP`) | 9 (9) | `0/9 (0.0%)` | `5/9 (55.6%)` / `6/9 (66.7%)` | 0 | 0 |
| 有遮挡(`occluded`) | C. 主动选视角(`27B + CBF`) | 9 (9) | `1/9 (11.1%)` / **`4/9 (44.4%)`** | **`6/9 (66.7%)`** / `5/9 (55.6%)` | 0 | 0 |
| 全部合计(`all`) | A / B / C | 18 (9) | A `0/18` · B `8/18 (44.4%)` · C `4/18` / **`10/18 (55.6%)`** | A `33.3%` · B **`55.6%`** · C **`50.0%`**（原 `11.1%/50.0%/38.9%`） | **0** | **0** |

- **跨类别失败模式诚实归因**：
  1. **方向语义明确的目标（3 艘船 + `Building_085` 鱼市正立面）**：更正手性后 `active_viewpoint` 有遮挡换位拍清达到 **`4/4 (100%)`**（vs `preset_recheck 0/4`），证明零真值深度估算 180° 绕飞在未见水上/搁浅船只和商铺上稳定泛化。
  2. **双面外观近似/文本指向模糊的目标（`Building_112/116` 港务办公楼）**：27 m 远景下前后立面均可见屋檐与控制塔，仅靠纯文本描述无法区分目标侧，VLM 均选直飞未绕飞（需靠视觉模板或更明确地标锚定）。
  3. **低对比小尺度车辆目标（全新大类）**：`Vehicle_092`（侧翻自卸车）与 `Vehicle_084`（压顶厢货）直飞拍清且 VLM 成功检出明显损伤（车辆 `preset_recheck` 定损 `4/6 = 66.7%`, FP=0），但 `Vehicle_075` 白色皮卡在平坦绿草背景上 `direct` 方向因 DINO 背景漂移超时未收敛（`occluded` 正常收敛至 `7.23 m`），且 `Vehicle_092 occluded` 仅触发 `90°` 绕飞未完全绕至顶侧。
  4. **VLM 定损召回边界**：全部 60 次评测 **误报 FP = 0**，明显结构损伤（侧翻、屋顶塌陷、翘角）可准确确认，但低对比局部凹陷仍普遍漏报。
- [主批跑报告](../../runs/harbor/20261130-heldout-task1-9targets-qwen27b-cbf/report.md) · [主批跑汇总 JSON](../../runs/harbor/20261130-heldout-task1-9targets-qwen27b-cbf/summary.json) · [近景拼图](../../runs/harbor/20261130-heldout-task1-9targets-qwen27b-cbf/final_closeups_grid.jpg) · [船只手性因果复验报告](../../runs/harbor/20261130-heldout-task1-vessels-chirality-fix/report.md) · [船只复验汇总 JSON](../../runs/harbor/20261130-heldout-task1-vessels-chirality-fix/summary.json)

## 2026-11-30 离线 VLM 微损细粒度定损四条件对照（9B vs 27B、放大裁图与完好参照双图对比）

**目的**：在不依赖 UE 仿真的前提下，固定使用试点与留出集全部 **12 个实飞 `part_clear=True` 独立近景目标**（试点 4 + 留出 8；8 受损 + 4 完好；覆盖建筑/船只/车辆，严禁任何目标自参照），定量定位开源 VLM 在清晰近景下的微损定损瓶颈——分别隔离**模型规模（9B vs 27B）**、**无真值中心放大**与**同类完好参照双图对比**三项因素的影响。

**环境与方法**：脚本 [eval_vlm_micro_damage.py](../../src/evaluation/eval_vlm_micro_damage.py) 经 SSH 调用 237 服务器 Ollama（`think=False`, `temperature=0.1`），沿用 `FINAL_ASSESS_SCHEMA` 与严格二元真值对齐评分（`damaged→confirmed`, `intact→ruled_out`），共执行 `4 × 12 = 48` 次离线推理。条件 D 使用同大类不同目标的实飞完好近景作参照（其中 `Vessel_037/040`、`Building_112/116`、`Vessel_026/033` 为同网格完好对照，`Vehicle_075` 8.25 m 完好近景仅作车辆完好参照不参与自检）。

**结果对比**：

| 条件 | 模型 | 输入方式 | 总体准确率 | 受损召回(TP/8) | 完好特异性(TN/4) | 误报(FP) | 受损 F1 | 平均耗时(ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `A_9b_single` | `qwen3.5:9b` | 单近景全图 | `4/12 (33.3%)` | `0/8 (0.0%)` | `4/4 (100.0%)` | 0 | `0.000` | `4207` |
| `B_27b_single` | `qwen3.5:27b` | 单近景全图 | **`7/12 (58.3%)`** | **`3/8 (37.5%)`** | `4/4 (100.0%)` | 0 | **`0.545`** | `7090` |
| `C_27b_zoom` | `qwen3.5:27b` | 近景全图 + 中心放大 | **`7/12 (58.3%)`** | **`3/8 (37.5%)`** | `4/4 (100.0%)` | 0 | **`0.545`** | `7584` |
| `D_27b_ref_contrast` | `qwen3.5:27b` | 同类完好参照 + 待检全图/放大 | `5/12 (41.7%)` | `1/8 (12.5%)` | `4/4 (100.0%)` | 0 | `0.222` | `7843` |

**结论与工程启示**：
1. **模型规模是主要正向因素**：`9B` 在全部 8 个受损目标上召回为 `0/8`，升至 `27B` 后准确检出并区分了三档严重度与关键受损部位（`Building_085` 轻损：正立面右侧条纹遮阳雨棚；`Vehicle_092` 重损：整车姿态侧翻；`Vehicle_084` 轻损：车顶前段与上车身轮廓），且全部 48 次推理 **误报 FP = 0**。
2. **近景解像力已非瓶颈**：无人机视觉伺服抵近至 `6–12 m` 后，`B_27b_single` 与 `C_27b_zoom` 指标完全一致（`7/12`, F1 `0.545`）。
3. **朴素多图完好参照提示在 `--no-think` 下反而掉点**：同时输入 3 张图（完好参照 + 待检全图 + 放大图）引发跨图注意力稀释与“完好先验锚定”，导致原本在单/双图下已检出的 `Building_085` 与 `Vehicle_092` 反而被判回完好（召回由 `3/8` 降至 `1/8`）。这说明解决低对比表面微凹陷（船壳凹陷、屋角微翘）的召回瓶颈，不能单靠零样本多图提示工程，后续宜结合专用微损微调检测器或 3D RGB-D 几何法向差分。[对照报告](../../runs/evaluation/20261130-vlm-micro-damage-ablation/report.md) · [原始结果 JSON](../../runs/evaluation/20261130-vlm-micro-damage-ablation/summary.json)

## 2026-11-30 VLM 定损口径统一为三档（完好 / 轻损 / 重损）并离线覆盖历史评估

**目的**：去除冗余的 `moderate`（中损）档位，将机场协同模块（`src/coordination/`）与海港复查模块（`src/harbor/`、`src/evaluation/`）的 VLM 输出统一为 **三档定损分级（`intact` 完好 / `minor` 轻损 / `severe` 重损，视野不足时输出 `uncertain` 待定）+ 结构化 `damaged_parts` 关键部位清单 + 语义描述**，并在提示词中给出建筑/船只/车辆/航空器的明确分档物理边界（同时保留历史归档中 `moderate → minor` 的读取兼容）。

**方法与验证**：
- 代码与单测更新：`src/coordination/vlm.py`、`src/coordination/center.py`、`src/coordination/run_sim_e2e.py`、`src/harbor/part_recheck.py`、`src/evaluation/eval_vlm_micro_damage.py`、`tests/test_coordination.py`，全量单测 `208/208 OK`（0 warning）。
- 基于已有实拍原图与飞行轨迹（**原图、轨迹与 `.mp4` 零改动**），经 237 Ollama 离线重跑并原地覆盖三处历史结果：
  1. **12 目标微损四条件对照**（`qwen3.5:9b` / `qwen3.5:27b`）：准确率/召回/F1/FP 与覆盖前完全一致（`B/C=7/12, TP=3/8, FP=0`），新增精准的三档分档与关键部位输出（`Building_085` 轻损、`Vehicle_092` 重损、`Vehicle_084` 轻损）。[对照报告](../../runs/evaluation/20261130-vlm-micro-damage-ablation/report.md)
  2. **海港留出集 9 目标 54 组主批跑**（`qwen3.5:27b`）：明晰三档边界后，**0 误报（`FP=0/54`）保持不变**，整体复评正确率全线提升——`A. far_only`: `11.1% → 33.3%`（6/18）、`B. preset_recheck`: `50.0% → 55.6%`（10/18）、`C. active_viewpoint`: `38.9% → 50.0%`（9/18，有遮挡段 `55.6% → 66.7%`）；`Vehicle_092` 6/6 稳定定级为重损、`Vehicle_084` 5/6 稳定定级为轻损、`Building_112` 3/6 检出屋顶檐口轻损/重损。[主批跑报告](../../runs/harbor/20261130-heldout-task1-9targets-qwen27b-cbf/report.md)
  3. **机场五目标语义协同复核**（`qwen3.5:9b`，按原图重建 `survey.db`、`report.json`、`report.md`）：**`4/5` 正确、0 误报**——`OBJ-B`（机库屋顶破洞）与 `OBJ-C`（塔台主柱断裂与屋顶破洞）均确认 `severe`（重损）并准确列出受损关键部位；`OBJ-D`/`OBJ-E` 均确认 `intact`（完好）；`OBJ-A`（F-14 主翼微卷）在 9B 下仍漏报为完好。[机场协同报告](../../runs/coordination/20261121-semantic-vlm-check/report.md)

## 2026-11-30 轻量化 VLM（4B / 9B）与“先观察后定级”Schema 顺序对比实验

**目的**：面向轻量化部署需求，在不依赖 27B 的前提下，检验将结构化 JSON Schema 字段重排为“先写画面观察描述、再列受损部位、最后下定级与判定”以及开启/关闭思考链（`think=False/True`）对 `qwen3.5:4b`（3.4 GB）和 `qwen3.5:9b`（6.6 GB）的实际影响。

**结果与核心发现**：
1. **7 图快速探针（精简提示词，`think=False` vs `think=True`）**：
   - `qwen3.5:4b (think=False)`：平均 `2.1 s`，检出 `Vehicle_092`（重损侧翻）与 `Vehicle_084`（轻损车顶压凹），**`4/7, FP=0`**；
   - `think=True` 在 `4B`/`9B` 上耗时翻倍（`4.3–5.6 s`）且更保守，反而把原本检出的 `Vehicle_084` 漏报（`3/7`），因此保持 `think=False`。
2. **海港 12 目标全量重跑（保留 `FINAL_ASSESS_SCHEMA` 先观察后定级，新增 `A0_4b_single`）**：
   - `A0_4b_single`（`qwen3.5:4b`，`1875 ms`）：`5/12 (41.7%)`, TP `1/8`（准确判出 `Vehicle_092` 重损侧翻）, **`FP=0`**, F1 `0.222`；
   - `A_9b_single`（`qwen3.5:9b`，`2433 ms`）：`4/12 (33.3%)`, TP `0/8`, `FP=0`——语义描述较改前明显改善（已如实写出 `Vehicle_092`“整车呈侧翻倒地姿态，车身横卧于路面”，不再错写为直立停放），但受长提示词牵绊，末尾 `verdict` 字段仍偏保守；
   - `B_27b_single` / `C_27b_zoom`：维持 `7/12 (58.3%)`, TP `3/8`, `FP=0`, F1 `0.545`，平均耗时由 `7.1–7.6 s` 降至 **`4.6 s`**；`D_27b_ref_contrast` 出现 1 例误报（`Building_116`）。[对照报告](../../runs/evaluation/20261130-vlm-micro-damage-ablation/report.md) · [结果 JSON](../../runs/evaluation/20261130-vlm-micro-damage-ablation/summary.json)
3. **机场两阶段 `ROUND2_SCHEMA` 先观察后定级退化与回退（失败记录）**：
   - 将机场 `ROUND2_SCHEMA` 的 `new_evidence` / `damage_description` 提前到 `verdict` 之前后，`qwen3.5:9b` 与 `qwen3.5:4b` 均对两架完好战机（`OBJ-D`、`OBJ-E`）的机身做旧贴图产生了幻觉误报（“蒙皮剥落/整流罩缺失”），机场 `9B` 由 `4/5 (FP=0)` 退化至 `2/5 (FP=2)`；
   - 已立即回退 `src/coordination/vlm.py` 并重刷机场报告，验证恢复为 **`4/5 (FP=0)`**，单测 `209/209 OK`。
4. **工程结论**：纯靠改提示词/字段顺序可以让 `4B`/`9B` 在 2 秒级稳定识别并正确描述明显宏观异常（侧翻、屋顶破洞、主柱断裂），但零样本 `4B`/`9B` 对局部几何畸变（雨棚局部塌垂、F-14 机翼上卷）仍普遍漏报；若需轻量化模型稳定检出局部损伤，需走“前端异常区域框选/裁图提示 + 小 VLM 语义描述”或面向本场景的 3B/4B LoRA 微调。

## 2026-11-30 极简二分类探针、237 已有微调 9B LoRA 横评与 R1/R2 融合对比

**目的**：① 检验把任务简化为极简二分类（完好/受损）能否提升零样本 `4B`/`9B` 准确率；② 评测 237 服务器 `/data/ryh2025/local/train/runs/` 下已有 `Qwen3.5-9B` 微调 LoRA 在咱们 UE5 海港 12 目标 + 机场 5 目标实拍图上的跨域表现；③ 系统对比 **R1 整目标图 vs R2 近景图 vs `R1+R2` 双图 vs `R1 | R2` 决策级联合 vs 冻结 DINOv2 特征级融合**。

**环境与参数**：237 服务器 RTX PRO 6000（96 GB，`ryh-lora` 环境，BF16 `Qwen3.5-9B-hf`，`enable_thinking=False`，`do_sample=False`，沿用 `prompt.py` 的 `PROMPT_BASIS` / `PROMPT_LEVEL` / `PROMPT_LEVEL_PORT`）；本机冻结 `DINOv2 ViT-S/14`（384 维，严格留一交叉验证 LOO-CV，折内标准化，L2 正则逻辑回归 `C=0.5`）。所有结果均按二元受损/完好口径统计并核查语义依据。

### 1. 零样本极简二分类探针（237 Ollama，`think=False`）
- `qwen3.5:4b`：海港 **`6/12 (50.0%)`**, TP `2/8`（`Vehicle_092`/`Vehicle_084`）, **`FP=0`**, `1.19 s`；机场 `3/5 (60.0%)`, TP `2/3`, FP `1`（误报完好 F-35）, `0.88 s`。
- `qwen3.5:9b`：海港 **`6/12 (50.0%)`**, TP `2/8`, **`FP=0`**, `1.56 s`；机场 `3/5 (60.0%)`, TP `2/3`, FP `1`（误报完好 F-14）, `1.19 s`。
- **结论**：简化成二分类让零样本 `4B`/`9B` 速度减半且海港多召回 `Vehicle_084`，但对局部几何变形（`Building_071/085` 雨棚塌落、`OBJ-A` 机翼上卷）仍全部漏报且语义描述说反；另经逐张复核原图，海港 8 个受损目标中有 4 张存在构图裁切（`Building_112` 屋顶边、`Vessel_035` 弯桅杆）或 RGB 肉眼近乎不可见凹陷（`Vessel_037`/`Vessel_026`）。

### 2. 237 已有微调 `Qwen3.5-9B` LoRA 横评（R2 近景单图，17 目标）

| 模型（BF16） | 输出格式 | 海港 12 目标 | 海港 TP / FP | 机场 5 目标 | 机场 TP / FP | 平均耗时 |
|---|---|---:|---|---:|---|---:|
| `base_basis`（未微调基座） | 语义依据+三档 | `5/12 (41.7%)` | `1/8` / `0` | `3/5 (60.0%)` | `2/3` / `1` | `2.00 s` |
| **`08_basis/adapter_best_b`** | **语义依据+三档** | **`8/12 (66.7%)`** | **`5/8`** / `1` | `3/5 (60.0%)` | **`3/3`** / `2` | **`1.26 s`** |
| `14_basis/adapter_best_b` | 语义依据+三档 | `7/12 (58.3%)` | `5/8` / `2` | `3/5 (60.0%)` | `3/3` / `2` | `1.26 s` |
| `08_basis/adapter_best_a` | 语义依据+三档 | `6/12 (50.0%)` | `4/8` / `2` | `3/5 (60.0%)` | `3/3` / `2` | `1.27 s` |
| `08_level/adapter_best_b` | 纯三档 | `4/12 (33.3%)` | `1/8` / `1` | `1/5 (20.0%)` | `1/3` / `2` | `0.43 s` |
| `phi_net_l4/adapter_best_b` | 纯三档 | `5/12 (41.7%)` | `1/8` / `0` | `3/5 (60.0%)` | `3/3` / `2` | `0.43 s` |

- **关键发现**：
  1. 带语义判断依据的 `basis` 跨域泛化显著强于纯标签 `level`（`08_basis_b` 海港 `8/12` vs `08_level_b` `4/12`），且 **9B 微调反超 27B 零样本（`66.7%` vs `58.3%`）**；机场受损目标首次实现 `3/3` 全召回，准确检出 `OBJ-A`（F-14 主翼上卷，语义描述写出“近侧翼根外缘有局部撕裂孔和附着翻卷边条”）。
  2. 逐图核查 3 处误报根因：`OBJ-E-R2-01.png` 系无人机抵近过近导致**相机穿模破面**（左垂尾/翼根出现锯齿裂口假象）；`OBJ-D-R2-01.png` 系 F-14 资产座舱周围自带厚重焦黑做旧贴图；`Vessel_033` 系敞篷快艇无顶盖构造被误认为“前部顶盖撕裂”。[LoRA 横评 JSON](../../runs/evaluation/20261130-lora-9b-probe/results.json)

### 3. R1 整目标 vs R2 近景、决策级联合（方案 A）vs DINOv2 特征级融合（方案 B）

| 方法 | 海港 12 目标 | 海港 TP / FP | 机场 5 目标 | 机场 TP / FP | 全部 17 目标 |
|---|---:|---|---:|---|---:|
| `A. 08_basis_b` 仅 R1（整目标） | `7/12 (58.3%)` | `3/8` / **`0`** | **`4/5 (80.0%)`** | **`3/3`** / `1` | `11/17 (64.7%)` |
| `A. 08_basis_b` 仅 R2（近景特写） | `8/12 (66.7%)` | `5/8` / `1` | `3/5 (60.0%)` | `3/3` / `2` | `11/17 (64.7%)` |
| `A. 08_basis_b` R1+R2 双图同进 | `7/12 (58.3%)` | `5/8` / `2` | `3/5 (60.0%)` | `3/3` / `2` | `10/17 (58.8%)` |
| **`A. 08_basis_b` 各自单图 → `R1 \| R2` 决策联合** | **`9/12 (75.0%)`** | **`6/8`** / `1` | `3/5 (60.0%)`* | **`3/3`** / `2`* | **`12/17 (70.6%)`** |
| `A. 08_basis_b` `R1 & R2` 一致 | `6/12 (50.0%)` | `2/8` / **`0`** | `4/5 (80.0%)` | `3/3` / `1` | `10/17 (58.8%)` |
| `A. 08_basis_b` 概率均值 (`SoftAvg`) | `6/12 (50.0%)` | `3/8` / `1` | `4/5 (80.0%)` | `3/3` / `1` | `10/17 (58.8%)` |
| `B. DINOv2` 仅 R1 特征（LOO-CV） | `2/12 (16.7%)` | `2/8` / `4` | `2/5 (40.0%)` | `2/3` / `2` | `4/17 (23.5%)` |
| `B. DINOv2` 仅 R2 特征（LOO-CV） | `7/12 (58.3%)` | `6/8` / `3` | `3/5 (60.0%)` | `2/3` / `1` | `10/17 (58.8%)` |
| `B. DINOv2` R1+R2 特征拼接（LOO-CV） | `6/12 (50.0%)` | `6/8` / `4` | `2/5 (40.0%)` | `2/3` / `2` | `8/17 (47.1%)` |
| `B. DINOv2` R1+R2 特征平均（LOO-CV） | `3/12 (25.0%)` | `3/8` / `4` | `3/5 (60.0%)` | `2/3` / `1` | `6/17 (35.3%)` |
| `B. DINOv2` `\|R2-R1\|` 特征差分（LOO-CV） | `5/12 (41.7%)` | `5/8` / `4` | `3/5 (60.0%)` | `3/3` / `2` | `8/17 (47.1%)` |

*\*注：机场 `R1 | R2` 的第 2 处误报为 `OBJ-E-R2-01` 穿模图；若由近距防穿模门控拒收该图，机场回升至 `4/5 (80.0%)`、总计 `13/17 (76.5%)`。*

- **核心结论与后续重训方向**：
  1. **R1 与 R2 单图分评 + `R1 | R2` 决策联合显著优于单视角、双图同进及 DINOv2 特征级融合**：R1 整目标入画贴合训练分布（海港 `FP=0`、机场 `4/5`），R2 补齐局部细节召回（海港 TP 由 `3/8` 增至 `6/8`、`9/12 = 75.0%`）；而 `basis` 模式下 `damage_level` token 概率因前置文本条件化普遍饱和（`0.998–1.000`），且 R1/R2 跨尺度直接拼 DINO 特征会产生严重视角噪声（仅 `35%–47%`）。
  2. **暂不接入旧 `08_basis` 到 Ollama（待重新训练）**：后续重训时建议沿用 `basis`（语义依据+三档）范式，加入本 UE 场景正常完好对照（敞篷快艇、做旧战机）与局部灾损（鱼市雨棚、车顶压凹），同时收紧无人机二次抵近构图安全边距（防止贴脸穿模与裁切屋顶/桅杆）。[融合对比汇总 JSON](../../runs/evaluation/20261130-r1r2-fusion-probe/summary.json) · [逐目标 R1/R2 概率 JSON](../../runs/evaluation/20261130-r1r2-fusion-probe/vlm_probs.json)
