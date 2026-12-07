# 2026-12-07 Option-2 视觉伺服离线回放

验证前视 RGB-D 降频与配对、整目标深度和位置门控、部位窗口失锁重捕获。使用 Attempt 3 保存帧和真实 CPU DINOv2 ViT-S/14（WSL2、Python 3.10.20、PyTorch 2.6.0、OpenCV 4.13.0）。回放通过 `run_dino_visual_servo` 注入原尺寸 RGB-D，飞行接口使用测试替身。输入、相机姿态、旧伺服轨迹及独立场景几何见 [Attempt 3 汇总](../../runs/flight/20261207-gdino-center-priority-closed-loop/summary.json) 和 [几何记录](../../runs/flight/20261207-gdino-center-priority-closed-loop/geometry_provenance.json)。

任务配置的深度门余量为 12 m，整目标位置门首帧半径为 0.50，跟踪半径为 0.40，坐标为各轴 `[-1, 1]`。首帧模板中心深度限制深度门的上限，连续两次无有效匹配深度后放宽门控。位置 EMA 系数为 0.50，部位峰值恢复门限为运行参考的 72% 与最低峰值中的较大者。

## 远景目标

每个目标重复输入两次 `round1_far.jpg/.npz`，使搜索从模板中心过渡到上一次锁定点。每次均要求匹配和深度有效、匹配点落在独立场景包围盒的图像投影内，并要求匹配点附近存在相符的深度像素。深度像素在 25×25 窗内，距离输出深度不超过 2 m，反投影后位于放宽 0.75 m 的场景包围盒内。场景几何仅用于事后核验。

| 目标 | 首步峰值 | 首步深度（m） | 两步几何支持像素 |
| --- | ---: | ---: | ---: |
| 05-aircraft-b-intact | 0.914 | 79.69 | 389 / 389 |
| 06-aircraft-b-folded-wing | 0.927 | 83.75 | 74 / 74 |
| 08-aircraft-b-tail-back | 0.914 | 80.94 | 337 / 337 |
| 19-tower-7892 | 0.800 | 70.41 | 14 / 14 |
| Aircraft_009 | 0.916 | 70.88 | 319 / 319 |
| Aircraft_017 | 0.935 | 81.06 | 217 / 217 |
| Building_008 | 0.877 | 76.75 | 424 / 424 |
| Building_071 | 0.936 | 77.81 | 538 / 538 |
| Building_112 | 0.920 | 76.69 | 324 / 324 |
| Vehicle_092 | 0.886 | 56.19 | 90 / 90 |
| Vessel_027 | 0.910 | 58.38 | 218 / 218 |
| Vessel_037 | 0.924 | 55.28 | 34 / 34 |

12/12 目标通过两步检查。塔台匹配点的常规中值读到 190.50 m 背景，门内补采保留了 70.41 m 的细结构深度。无门控首帧的 `05-aircraft-b-intact` 与 `Building_008` 匹配深度分别为 92.31 m 与 112.38 m，门控后的匹配均有场景几何支持。

## 中距邻机与近距海面

- **Aircraft_009** 的远景 F-22 峰值为 0.916，F-15 的 0.860 候选被屏蔽。中距无门控时匹配到 55.81 m、峰值 0.697 的 F-15。45 m 深度门下 F-15 响应为 -1，F-22 峰值为 0.593、深度为 32.31 m。将两次远景和三次中距串成跳帧回放，三次中距都锁定 F-22，并各有 487 个几何支持像素。试跑的跟踪半径 0.50 仍接纳 F-15 边缘，最终跟踪半径收至 0.40。 [中距输入](../../runs/flight/20261207-gdino-center-priority-closed-loop/airport/captures/Aircraft_009/direct/preset_recheck/selector_midrange/midrange_rgb.jpg) · [Attempt 3 轨迹](../../runs/flight/20261207-gdino-center-priority-closed-loop/airport/captures/Aircraft_009/direct/preset_recheck/servo_trace.json)
- **Vessel_027** 的部位回放将切换距离设为 64 m，使保存的远景进入部位阶段，再跳到保存的近景以模拟船离开原窗。峰值从 0.861 降至海面的 0.467（高于绝对下限 0.22，低于相对门限 0.620），控制输出归零。下一步全图重搜峰值 0.733，匹配点回到船的图像投影内。全图匹配读到 41.22 m 的背景中值，该步保持悬停。局部窗口随后拿到 19.22 m 深度、0.719 峰值及 151 个几何支持像素，控制恢复。较早的试跑中，采用首步点深度放宽深度门会让重复的远景帧重新命中海面，保留模板深度上限后两步都通过。 [近景输入](../../runs/flight/20261207-gdino-center-priority-closed-loop/harbor/continuations/01/captures/Vessel_027/direct/preset_recheck/round2_preset_close.jpg) · [Attempt 3 轨迹](../../runs/flight/20261207-gdino-center-priority-closed-loop/harbor/continuations/01/captures/Vessel_027/direct/preset_recheck/servo_trace.json)

全量 `unittest discover -s tests` 通过 323 项（16.216 s），包括 CBF/DOB 与阵风相关的离线测试。5 Hz 下未压缩 RGB-D 的估算数据量为 35.7 MB/s。配对与帧龄日志通过离线输入验证，UE 5.2 在线 TCP 积压、偏航、阵风下的目标保持和飞行终止原因尚待实飞数据确认。高度掩膜未纳入控制，保存帧不足以建立跨屋顶、斜坡和水面的安全阈值。
