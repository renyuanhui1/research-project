# 2026-12-08 · 阶段 A 匹配对齐量化拆解与阶段 B 离线消融

- **核心结论**：在冻结双场景（12 目标严格同起点对照 + `12/04`、`12/05`、`12/06 40目标` 参考）下完成“控制误差 vs 匹配对齐误差”的定量拆解与阶段 B 候选机制离线验证：
  1. **控制链路已不是主要误差源**：`12/08` CUDA 15 Hz 把 **`|\vec{OM}|`（画面中心到 DINO 匹配点的控制剩余误差）** 压至 **`53.0–55.1 px`**；总偏差（`214.6 px`）的 **`83.1%–85.5%` 来自 `|\vec{MG}|`（匹配与模板偏移）**。
  2. **盲目调整 DINOv2 池化权重/温度或刚性 2D 卷积不能普适降误差**（保留原版 `uniform + temp=0.005` 最佳，静风中位 `161.4 px`、阵风 `222.2 px`、15.7 ms）；而 **10 目标中的 7/7 正常选框已达 0.97–1.00 入画并全部拍清**。
  3. **3 例未拍清失败全部各有精准结构成因，其中 `Vessel_037`（B1 极小偏心框保护）与 `19-tower-7892`（B3 溢出占空比停距放宽）已通过离线数据验证可精确命中、零误伤其余目标**。

详细数据见离线分析报告 [stageA/B 离线报告](../../runs/offline/20261208-stageA-alignment-audit/report.md)。

---

## 一、跨代定量对齐向量拆解（`1920 × 1080` 终帧）

| 实验代次与配置 | 受损样本 | 拍清 | 停距误差 m | $|\vec{OG}|$ 总偏 px | $|\vec{OM}|$ 控制 px | $|\vec{MG}|$ 匹配+模板 px | $|\vec{MG}|$ 占比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `12/04` 预设单阶段重叠（近起点，参考） | 10 | 6/10 | 0.265 | 292.7 | 48.4 | 356.9 | 84.7% |
| `12/05` 3D 真值模板（CPU 两阶段） | 8 | 7/8 | 0.385 | 199.5 | 66.8 | 227.5 | 77.3% |
| `12/07` Attempt 4（`lora_27b` · CPU 5 Hz） | 10 | 8/10 | 0.615 | 279.6 | 68.7 | 238.7 | 78.1% |
| **`12/08` Block 1（`lora_27b` · CUDA 15 Hz）** | **10** | **7/10** | **0.165** | **214.6** | **55.1** | **241.6** | **83.1%** |
| `12/08` Block 1（已切部位 9 目标） | 9 | 7/9 | 0.200 | 183.4 | 53.0 | 200.9 | 85.5% |
| `12/08` Block 2 强阵风（`5.0+2.5 m/s`） | 6 | 5/6 | 0.410 | 221.3 | 99.4 | 199.8 | 70.5% |

- 典型失配拆解（见 [向量分解拼图](../../runs/offline/20261208-stageA-alignment-audit/alignment_vector_sheet_1208.jpg)）：
  - **`Vessel_037`（`OG=1020.4 px`, `inFrm=0.34`）**：`27B` 仅框住船尾黑马达（`area_ratio=0.45%`, `ecc=0.638`），伺服把马达稳居中（`OM=81.0 px`）却截断驾驶室；
  - **`19-tower-7892`（`OG=354.4 px`, `inFrm=0.64`）**：部位纵跨 `ph=0.292`（`8 m` 处投影达帧高 `248%`），控制室居中后下段塔柱出底边；
  - **`Aircraft_009`（`OG=564.4 px`, 未切部位）**：`12.1 LoRA` 在 `78 m`（GDINO）与 `29.9 m`（`center_fallback`）均判 `D0`，未切入 Stage 2。

---

## 二、阶段 B 三项候选机制离线验证与最终修改提案

1. **B1a + B1b（极小偏心模板保护，零真值特征）**：
   - **B1a 触发中距复查**：在 [part_recheck.py](../../src/harbor/part_recheck.py#L1261-L1285) 中，若 Round-1 选出的部位满足 `(area_ratio < 0.035 and eccentricity > 0.45) or min_side_ratio < 0.12`，同样启用 `30 m` 中距重选校验（此前仅 `intact_d0` 启用）；实测在 `12/08` 12 目标中 **仅命中 `Vessel_037`（1/12）**。
   - **B1b 极端微框内扩安全网**：若进入 Stage 2 仍存在极端微小框（`area_ratio < 0.015 or min_side_ratio < 0.10`），仅在原型构建阶段向 `whole_roi` 中心内扩保留结构上下文（`min_frac=0.22`），离线实测将 `Vessel_037` 全图定位误差从 `1047.0 → 570.9 px`（并保留 `Aircraft_009` 40 目标 `2.13%` 原精度不变）。
2. **B2（近景匹配策略）**：解耦测试 `{均匀, 中心高斯} × {0.005, 0.012, 0.020, 0.040}` 与多尺度 `Spatial 2D conv2d` 后，确认原版 `uniform + temp=0.005` 在静/阵风整体误差（`161.4 / 222.2 px`）与速度（`15.7 ms`）上全面最优（详见 [B2 对照拼图](../../runs/offline/20261208-stageA-alignment-audit/b2_matcher_compare_1208.jpg)），**维持不变，不做负收益改动**。
3. **B3（溢出占空比停距上限保护）**：依据零真值参数计算 `proj_max = max(pw, ph) * (ref_depth / stop_dist_m)`；当 `proj_max > 1.15` 时自适应后退停距至 `min(13.5, max(stop_dist_m, ref_depth * max(pw, ph) / 0.80))`。在 `12/08` 10 目标上**唯一放宽 `19-tower-7892`（`8.0 → 13.5 m`），零改变其余 9 个目标**。

---

## 三、数据、边界与后续计划

- **零修改源码确认**：本次未改动 `src/` 或 `configs/`（`git diff --exit-code src/ configs/` 通过）。
- **未验证边界**：B1a/B1b 与 B3 目前均为离线几何与像素回放验证，实际闭环效果（尤其 `Vessel_037` 与 `19-tower-7892` 拍清提升、`Building_112`/`Vessel_027` 零回归）待用户确认方案、合入代码并通过单测与 12 目标 UE 复飞后验证。
- **产物**：[audit_summary.json](../../runs/offline/20261208-stageA-alignment-audit/audit_summary.json) · [b1_b2_b3_ablation.json](../../runs/offline/20261208-stageA-alignment-audit/b1_b2_b3_ablation.json) · [stageA/B 报告](../../runs/offline/20261208-stageA-alignment-audit/report.md) · [run_stageA_audit.py](../../runs/offline/20261208-stageA-alignment-audit/run_stageA_audit.py) · [run_stageB_offline_ablation.py](../../runs/offline/20261208-stageA-alignment-audit/run_stageB_offline_ablation.py)
