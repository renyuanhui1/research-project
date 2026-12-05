# 2026-12-05 任务 1 损伤部位模板与两级视觉伺服

## 目的与环境

在海港 42、机场 38 个任务 1 目标上，核对成对 FBX 并将实际损伤投影到既有首采图。验证部位模板生成、首采配准、远段整目标和近段部位切换。环境为 WSL、本地 `airsim` Python 3.10、Assimp 5.2、Open3D 0.19、OpenCV 和冻结 DINOv2 ViT-S/14。处理全程在本机 CPU 上运行。Windows UE 端口和 237 GPU 未使用。

输入为模型清单及 FBX 归档、104 目标路由、目录包围盒和现有 Actor 变换记录、12 月 4 日首采 RGB-D 与冻结补视角。首采 RGB 为 1920×1080、深度为 640×360，水平视场角 90°。输入目录以绝对路径只读访问。

## 方法与结果

逐网格按三角面面积确定性采样 18,000 点，比较两个方向的点到表面距离。对齐以存档 Actor 变换为优先，用目录世界包围盒和历史 RGB-D 射线距离复核。样本投影后按首采深度剔除遮挡和远处背景。近段切换使用实测深度，阈值取配置 16 m 与停车距离加 3 m 中较大值，要求连续两张新深度帧触发。在线匹配使用离线定好的图像模板、首采与实时 RGB-D。

| 指标 | 结果 |
|---|---:|
| 完成裁图与画框 | 80/80 |
| 成对 FBX 齐全 | 80/80 |
| D0 完好与实装 FBX 字节一致 | 15/15 |
| D1/D2 通过成对网格差核验 | 60/65 |
| 损伤样本至少 90% 投进历史首采，按通过差分的目标计 | 58/60 |
| 历史首采同时达到入画和深度支持门槛，按通过差分的目标计 | 48/60 |
| 最终选用部位模板 | 58/65 |
| 旧固定框与首采几何投影框 IoU 中位数 | 0.0463 |
| 两框中心距离中位数 / P90 | 234.1 / 415.3 px |

几何框对比共 60 个目标。最终使用的裁图框另由深度有效样本生成。58 个部位模板中，50 个来自历史飞行首采，8 个来自补视角。15 个 D0 保留主体复核图。另有 7 个 D1/D2 使用整目标图。按几何和可见性回退的逐项原因见 [汇总和逐目标 JSON](../../runs/offline/20261205-route1-3d-damage-templates/summary.json)。

`Building_071` 和 `Building_085` 的完好源与实装网格有大范围未匹配曲面，依据模型生成记录的破口范围和实装表面裁出屋顶区域，未计入成对差分覆盖率。`Building_101`、`Building_104`、`Building_106` 虽可从非均匀缩放恢复实装对齐，成对源仍有大范围未匹配曲面。现有检查点单独记录，缺少可靠半径和法向，三条记录使用整目标复核并排除在部位评分分母外。另有 `03-aircraft-a-nose-damage`、`04-aircraft-a-horizontal-tail`、`07-aircraft-b-collapsed-cockpit`、`Survey_Tower_06` 的历史影像未达到部位可见性门槛，使用整目标模板，保留经网格差核验的独立评价数据。

## 重点拼图复核

| 目标 | 实际裁图内容 | 旧框到几何框中心偏移 |
|---|---|---:|
| `Building_112` | 屋顶塌角及破口折边，深度筛除后方建筑 | 269.4 px |
| `Aircraft_017` | 中机身背部凹陷和破损蒙皮 | 151.4 px |
| `Building_071` | 屋顶右侧顶角及女儿墙破口，来自生成记录回退 | 261.2 px |
| `18-tower-7889` | 塔身柱体和外缘，部位跨度较大，框内保留邻接构件 | 56.9 px |
| `06-aircraft-b-folded-wing` | 折起主翼的可见面，背侧撕口受视角限制 | 221.7 px |
| `02-aircraft-a-wing-curl` | 卷起主翼的可见面，旧固定框与几何框无交集 | 440.8 px |
| `Vessel_037` | 驾驶楼和舱顶上缘，首采距离下局部细节有限 | 60.5 px |

[重点拼图](../../runs/offline/20261205-route1-3d-damage-templates/focus_contact.jpg) · [海港全量](../../runs/offline/20261205-route1-3d-damage-templates/harbor_contact.jpg) · [机场全量](../../runs/offline/20261205-route1-3d-damage-templates/airport_contact.jpg) · [离线生成日志](../../runs/offline/20261205-route1-3d-damage-templates/prepare.log)

## 验证边界

离线 CPU 实际加载 DINOv2 权重，对七张参考图运行整目标与局部部位匹配，七个近端响应中心都落入各自裁框。这是同图功能验证。首轮完整单测缺少忽略目录中的历史夹具，通过独立工作树里的绝对路径文件链接补齐后重跑。最终严格单测 280/280 通过，`git diff --check` 通过。详见 [测试日志](../../runs/offline/20261205-route1-3d-damage-templates/unittest.log) 和 [DINOv2 CPU 核验](../../runs/offline/20261205-route1-3d-damage-templates/dino_cpu_smoke.json)。

在线抗风、近端切换可靠性、目标侧面锚定与停车成像尚待 UE 验收。

## 复现离线配置

在当前工作树执行。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
out=runs/offline/20261205-route1-3d-damage-templates
mkdir -p "$out"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  ~/miniconda3/envs/airsim/bin/python -m harbor.damage_geometry_template --out "$out" \
  > "$out/prepare.log" 2>&1
~/miniconda3/envs/airsim/bin/python -m harbor.build_full104_missions \
  --manifest /home/hui/research-project/runs/captures/20261204-frozen104-airsim/manifest.json \
  --task1-config-dir "$out/missions"
```

## UE 串行实飞命令

Windows UE 可用后，从本工作树执行以下两批。第一批进程退出后才启动第二批，共八个目标，含 `Building_078` 完好对照。DINOv2 固定使用本机 CPU。

```bash
cd /home/hui/.t3/worktrees/research-project/t3-a0ed99e1-d3cc54148073953d
export PYTHONPATH="$PWD/src:$PWD/third_party/ProjectAirSim/client/python/projectairsim/src${PYTHONPATH:+:$PYTHONPATH}"
mission_python="$HOME/miniconda3/envs/airsim/bin/python"
asset_root=/home/hui/research-project
out="runs/flight/route1-ue-$(date +%Y%m%d-%H%M%S)"
common=(
  --mode run --address 192.168.31.178 --views direct --conditions preset_recheck
  --controller cbf_qp --vlm none --dino-device cpu
  --dino-weights "$asset_root/weights/dinov2_vits14_pretrain.pth"
  --dino-stats-episode "$asset_root/data/templates/airport_7890/oblique/stats-episode.h5"
)
"$mission_python" -m harbor.part_recheck "${common[@]}" \
  --config configs/missions/full104/harbor_task1_all42.json --out "$out/harbor" \
  --targets Building_112 Building_071 Vessel_037 Building_078 &&
"$mission_python" -m harbor.part_recheck "${common[@]}" \
  --config configs/missions/full104/airport_task1_all38.json --out "$out/airport" \
  --targets Aircraft_017 18-tower-7889 06-aircraft-b-folded-wing 02-aircraft-a-wing-curl
```

核验每个受损目标的 `servo_trace.json` 是否记录 `whole → part`、`range_confirmed`，并检查 `capture_quality`、`best_part_clear` 和碰撞计数。对照首采画框、近景原图和冻结裁图，确认响应对应指定部位。
