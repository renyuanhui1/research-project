# 2026-12-08 海港任务 2 远端斜向抵近

## 目的与设置

在 UE 5.2 CoastalHarbor 的 `Building_098` 验证一条连续航线。无人机从远端斜向下抵近，进入屋顶上方后切俯视核验净空，通过门控后穿顶拍摄室内并从原通道退出。回放展示同一架无人机的机载和第三人称两个视角。

- [任务配置](../../configs/missions/coastal_harbor_indoor_approach.json) 设定 NED 起点 `[-836, -92, -55] m`、相机俯角 `35°`、俯视交接航高 `34 m`、最小净空半径 `1.85 m`。静风，飞控使用 DOB-CBF-QP。
- WSL 连接 Windows UE，RTX 4060 Ti 本地 CUDA 执行 DINOv2，前视相机配置为 15 Hz。远端首帧由 237 的 GroundingDINO、9B LoRA 和 `qwen3.5:27b` 在线定位，整目标与受损部位分阶段跟踪。
- 根据最终锁定点附近的实测深度和相机位姿估计交接点。目标真值只用于起点布置与事后核对。俯视阶段继续用深度同时检查开口和下降通道，入室后用前视图取证。

## 首飞

首飞斜向抵近段耗时 20.69 s。交接时，相对初始实测位置已水平前进 57.42 m、高度从约 55.67 m 降到 34.49 m。俯视最大净空半径 3.465 m，通过门控后降至 6.03 m 拍摄室内，再从原通道退出至 27.51 m，碰撞 0 次。

固定帧率 MP4 的画面与飞行轨迹在后段出现时间偏差。第二趟录制为每个视频帧保存实际时间，供 Rerun 和飞行日志对齐。

[首飞原始汇总](../../runs/demo/20261208-task2-harbor-oblique/attempt-01/summary.json) · [首飞日志](../../runs/demo/20261208-task2-harbor-oblique/attempt-01/flight.log)

## 逐帧时间补录

第二趟取首帧时相机实际姿态与配置存在偏差，在线部位框随之改变。远端伺服停稳后，反投影出的交接点超出 `39 m` 距离上限，任务中止，碰撞 0 次。随后复用精确起点检查，连续确认位置、偏航、速度和机体倾角达到容差后再抓取远端首帧。

[第二趟原始汇总](../../runs/demo/20261208-task2-harbor-oblique/attempt-02/summary.json) · [第二趟日志](../../runs/demo/20261208-task2-harbor-oblique/attempt-02/flight.log)

第三趟稳定在 55.05 m 取首帧，仍触发交接距离上限，碰撞 0 次。保存的近景深度显示，破口中心的回波混有较远的室内表面。改用周边高处分位估算屋面高度，再沿锁定射线反算交接点。用首飞与第三趟近景 RGB-D 离线复算的平移分别为 36.53 m 与 37.23 m，均在 39 m 上限内。

[第三趟原始汇总](../../runs/demo/20261208-task2-harbor-oblique/attempt-03/summary.json) · [第三趟日志](../../runs/demo/20261208-task2-harbor-oblique/attempt-03/flight.log)

第四趟完成入室与退出。无人机从 55.05 m 降到 34.53 m 完成屋顶交接，水平推进 56.65 m，俯视最大净空半径 3.61 m。室内取证航高 6.03 m，退出航高 27.50 m，退出最大横偏 0.005 m，碰撞 0 次。录制期间系统挂钟曾后跳约 5.12 s。第四趟预览保留视频原始帧序，用各阶段的相对运行时间重建轨迹；下一趟在摄像与飞行控制两侧统一记录单调时间以核验同步。

[第四趟原始汇总](../../runs/demo/20261208-task2-harbor-oblique/attempt-04/summary.json) · [第四趟日志](../../runs/demo/20261208-task2-harbor-oblique/attempt-04/flight.log) · [第四趟 Rerun](../../runs/demo/20261208-task2-harbor-oblique/attempt-04/replay.rrd)

## 最终演示

第五趟起点实测航高 54.99 m。完成屋顶交接时航高 34.48 m，水平推进 57.65 m。俯视测得最大净空半径 3.812 m，达到 1.85 m 门槛，随后通过下降通道检查，从破口进入并在 6.03 m 拍摄前视图，再原路退出到 27.52 m。最大退出横偏 0.002 m，碰撞 0 次。

最终录像为 H.264、1280 × 416、2,116 帧。Rerun 使用单调时间显示约 101 s 的连续回放，包含 719 条轨迹采样。抽查开始抵近、开始穿顶和退出终止三个控制节点，最近视频帧的时间差分别为 5.1、36.6、19.9 ms，双路画面均可解码。Rerun 文件通过 CLI 校验，Windows 侧网页端口响应 HTTP 200。345 项单测通过，收尾时 Windows UnrealEditor 和 237 选框 worker 均为 0。

本次结论覆盖海港 `Building_098` 静风仿真。受阻目标、机场与阵风的远端入室均待验证。俯视测量的宽、长、面积是两个候选开口的合并尺寸，通行判断取最大单个候选净空。

[最终 Rerun](../../runs/demo/20261208-task2-harbor-oblique/Building_098.rrd) · [录像](../../runs/demo/20261208-task2-harbor-oblique/attempt-05/Building_098/indoor_entry.mp4) · [室内照片](../../runs/demo/20261208-task2-harbor-oblique/attempt-05/Building_098/interior_forward.jpg) · [汇总](../../runs/demo/20261208-task2-harbor-oblique/attempt-05/summary.json) · [飞行日志](../../runs/demo/20261208-task2-harbor-oblique/attempt-05/flight.log) · [验证数据](../../runs/demo/20261208-task2-harbor-oblique/validation.json) · [单测日志](../../runs/demo/20261208-task2-harbor-oblique/unit-tests.log) · [进程清理](../../runs/demo/20261208-task2-harbor-oblique/cleanup.log)
