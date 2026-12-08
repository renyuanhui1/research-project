# 2026-12-08 · `Qwen4-35B-A3B-FP8` 纯 GPU 测速与零泄露离线横评（40 目标模板选型 + Attempt 4 近景定损）

- **实验结论（先说结论）**：**暂不用 `Qwen4-35B-A3B-FP8` 替换线上 `qwen3.5:27b`**。在 237 RTX PRO 6000（`95.6 GiB`）纯 GPU 零卸载下，Qwen4 单图模板选型虽略快于 27B（`M1` 中位 `6.58 vs 8.05 s`），但 **未改善甚至略降部位中心命中率**（`M1` `63.3% vs 70.0%`、`M1+M3` 任一命中 `70.0% vs 80.0%`），也**未解决 `Vessel_037` 船尾马达偏心选框问题**；同时占用 `55.2–56.6 GiB` 显存，且多图 1080p 定损（`Attempt 4`）慢于 27B（`9.46 vs 5.79 s`）。建议保持线上 `qwen3.5:27b` + `12.1 LoRA`，立即转向阶段 B 解决小/偏心模板的匹配对齐机制，并顺带提示修复 `AIRPORT_FINAL_ASSESS_SYSTEM_PROMPT` 缺失 `ruled_out` 规则的问题。

---

## 一、目的、环境与零泄露协议

1. **目的**：趁 237 显卡 LoRA 训练结束释放显存，实测本地直接拉取的 `Qwen/Qwen4-35B-A3B-FP8` 在全 GPU 加载下的真实速度、显存与跨基准精度，对比当前线上 `qwen3.5:27b` 与 `12.1 LoRA`，判断是否值得重构部署以替换线上 `27B`。
2. **软硬件与参数**：
   - 远端算力：237 `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`（总显存 `97,887 MiB`，预加载可用 `88.6–88.7 GiB`），独立轻量环境 `/data/ryh2025/local/venv_qwen4`（继承 `ryh-lora`，`torch 2.11.0+cu128`、`transformers 5.27.0`、`xgrammar 0.2.9`、`triton 3.6.0`），模型 `/data/ryh2025/local/models/Qwen4-35B-A3B-FP8`（57G）。
   - 加载与解码策略：`dtype="auto"`、`device_map={"": 0}`（断言全参数在 `cuda:0`，**零 CPU/meta offload**）、`use_kernels=False` + 离线本地缓存 `kernels-community/finegrained-fp8` v4（`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/data/ryh2025/local/.cache/huggingface`）；`enable_thinking=False`、`do_sample=False`、`max_new_tokens=512`（模板选型）/ `768`（Attempt 4 定损）。
   - 已知运行时降速因子：`causal_conv1d` 未安装，推理触发参考 PyTorch 实现回退提示。
3. **零真值泄露机制**：通过 [run_qwen4_eval.py](../../runs/offline/20261208-qwen4-template-40targets/run_qwen4_eval.py) 生成完全脱敏推理包（全部采用 `req_0001`..`req_0115` 与 `images/img_0001.jpg`.. 匿名键名），**本地断言屏蔽一切 `target_id`、`evaluation_gt`、`gt_part_roi_norm`、`severity_gt` 后才传至 237**，由 [remote_qwen4_worker.py](../../runs/offline/20261208-qwen4-template-40targets/remote_qwen4_worker.py) 纯推理写回 `responses.jsonl`，所有算分与出图仅在本地进行。
4. **代码冻结声明**：本次零修改 `src/` 或 `configs/`（保持 `13fd44d` 冻结状态）。

---

## 二、纯 GPU 速度、显存与鲁棒性表现

### 2.1 门控探针（Block 1A `Vessel_037` 单图 2 连测）

- 加载耗时：`80.06 s`；加载后显存：`55.18 GiB` allocated / `56.66 GiB` reserved（0 CPU/meta offload）。
- Call 1（冷启动，含 Triton FP8 首次 JIT）：`call_s = 19.21 s`、`gen_s = 19.16 s`（`705 → 171 tok`，`8.9 tok/s`，峰值显存 `55.54 GiB`）。
- Call 2（热态）：`call_s = 7.78 s`、`gen_s = 7.75 s`（`22.1 tok/s`，峰值显存 `55.40 GiB`），输出与 Call 1 逐字节一致，首轮无 markdown 围栏即通过严格 JSON 校验（满足 `<= 15.0 s` 门槛）。

### 2.2 全量 115 次持久会话批处理统计

单次模型加载后串行跑完 `40 目标 (91 次) + Attempt 4 (24 次)` 共 **115 次** 请求（总墙钟 `17m36s`，加载耗时 `52.01 s`，加载占用 `55.18 GiB` allocated / `62.89 GiB` reserved）：

| 评测组别 | 调用数 | 错误 / 重试 | 输入 token 中位 | 输出 token 中位 | 吞吐中位 tok/s | 单次总耗时 均值 / 中位 / 极值 s | 峰值显存上限 |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: |
| `M1_r1_lora_qwen4`（远距裁图+LoRA） | 26 | 0 / 0 | 670 | 144 | 22.1 | 7.08 / 6.58（4.89–13.39） | 55.53 GiB |
| `M3_r2_lora_qwen4`（中距裁图+LoRA） | 25 | 0 / 0 | 890 | 137 | 22.1 | 6.18 / 6.28（4.99–7.69） | 55.47 GiB |
| `M0_r1_blind_qwen4`（远距盲测） | 40 | 0 / 0 | 878 | 184 | 21.9 | 8.60 / 8.47（6.70–17.92） | 55.66 GiB |
| `qwen4_far_only`（2 图 1080p+中心裁） | 12 | 0 / 0 | 3132 | 179 | 20.8 | 10.20 / 9.07（6.23–22.11） | 56.62 GiB |
| `qwen4_r1_r2`（3 图双1080p+中心裁） | 12 | 0 / 1 (`req_0093`) | 5200 | 186 | 20.1 | 9.48 / 9.46（6.99–11.33） | 56.52 GiB |

- **JSON 遵循率**：`114/115 (99.1%)` 一次通过，仅 `req_0093` 出现一次 JSON 引号解析失败并于第 2 次自动修复通过；最终 **115/115 零错误**，多图长上下文下无显存泄漏或 OOM。
- **对比 27B 延迟**：单图选框组（`M0`/`M1`/`M3`）Qwen4 中位均快于 27B（约快 `1.3–2.4 s`），但 1080p 多图组（`Attempt 4`，`3.1k–5.4k in_tok`）反而慢于 27B（`9.07–9.46 s vs 5.48–5.79 s`），推测与 `causal_conv1d` 缺席导致的预填充回退开销有关。

---

## 三、基准 1：40 目标无重训模板选型对照（`Qwen4-35B-A3B-FP8` vs `qwen3.5:27b`）

严格复用 [2026-12-06 基准](../../runs/offline/20261206-template-3methods-40targets/results.json) 同一批 40 目标（30 受损 + 10 D0）、同一批 768 长边缩放裁图、完全一致的 `12.1 LoRA` 门控与提示词，以及同一套 `margin=0.06` 3D GT 评分口径。

### 3.1 总体与联合指标

| 组别 | TP/FN/TN/FP | Recall | F1 | 有损平均 IoU | 检出平均 IoU | 中心命中 | IoU >= 0.50 | 均值 / 中位延迟 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0` 盲测（`27B`） | 14/16/10/0 | 46.7% | 63.6% | 0.1758 | 0.3767 | 12/30 (40.0%) | 2/30 (6.7%) | 10.00 / 10.87 |
| `M0` 盲测（`Qwen4`） | 12/18/10/0 | 40.0% | 57.1% | 0.2036 | **0.5091** | 11/30 (36.7%) | **5/30 (16.7%)** | 8.60 / 8.47 |
| `M1` r1+LoRA（`27B`） | 24/6/8/2 | 80.0% | 85.7% | 0.3513 | 0.4392 | **21/30 (70.0%)** | **12/30 (40.0%)** | 7.43 / 8.05 |
| `M1` r1+LoRA（`Qwen4`） | 24/6/8/2 | 80.0% | 85.7% | **0.3600** | **0.4500** | 19/30 (63.3%) | 10/30 (33.3%) | **7.08 / 6.58** |
| `M3` r2+LoRA（`27B`） | 23/7/8/2 | 76.7% | 83.6% | 0.3328 | 0.4341 | **20/30 (66.7%)** | 9/30 (30.0%) | 6.98 / 7.57 |
| `M3` r2+LoRA（`Qwen4`） | 23/7/8/2 | 76.7% | 83.6% | **0.3385** | **0.4415** | 19/30 (63.3%) | **10/30 (33.3%)** | **6.18 / 6.28** |
| **`M1+M3` 联合（`27B`）** | **26/4/6/4** | **86.7%** | **83.9%** | 最佳 **0.4357** | — | **24/30 (80.0%)** | — | 序贯覆盖 IoU **0.3566** |
| **`M1+M3` 联合（`Qwen4`）** | 26/4/6/4 | 86.7% | 83.9% | 最佳 0.4135 | — | **21/30 (70.0%)** | — | 序贯覆盖 IoU 0.3502 |

### 3.2 `M1` 分类别与典型得失分析

| 类别 | `27B` Recall | `Qwen4` Recall | `27B` IoU | `Qwen4` IoU | `27B` 中心命中 | `Qwen4` 中心命中 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `building` | 100.0% | 100.0% | **0.5161** | 0.4861 | 100.0% | 100.0% |
| `vessel` | 66.7% | 66.7% | **0.2542** | 0.2439 | 50.0% | 50.0% |
| `vehicle` | 83.3% | 83.3% | 0.3648 | **0.4777** | 83.3% | 83.3% |
| `aircraft` | 62.5% | 62.5% | **0.1968** | 0.1820 | **37.5%** | 25.0% |
| `tower` | 100.0% | 100.0% | 0.5613 | **0.5627** | **100.0%** | **50.0%** |

- **典型提升（更紧、更稳的车辆与部分机身）**：
  - `Vehicle_008`：`27B IoU 0.207 → Qwen4 0.885`（紧贴货箱角破损，排除完好车身）；
  - `08-aircraft-b-tail-back`：`27B 0.000 → Qwen4 0.671`（27B 在 r1 错框驾驶舱，Qwen4 直接框准机尾裂口）。
- **典型退化（抵近控制最怕的“偏心/过紧丢中心”）**：
  - `Aircraft_012`：`27B 0.535 (hit=True) → Qwen4 0.042 (hit=False)`（Qwen4 错框右机翼而非受损垂尾）；
  - `Aircraft_009`：`27B 0.614 (hit=True) → Qwen4 0.233 (hit=False)`（过分收缩到一个小角，偏离中心）；
  - `19-tower-7892`：M1 与 M3 双视角中心命中均从 27B 的 `True` 退化为 Qwen4 的 `False`。
- **`Vessel_037`（12/08 Block 1A 实飞偏框病例专项复核）**：
  - 在当日实际触发偏框的 `whole_crop.jpg` + LoRA 原文（“船体右舷后部有局部不规则破口”）输入下，`27B` 框在 `[786, 543, 829, 626]`，而 `Qwen4` 框在 `[825, 545, 875, 635]`——**两者都把局部框贴在船尾深色舷外马达上**（见对照图 [vessel_037_compare.jpg](../../runs/offline/20261208-qwen4-template-40targets/vessel_037_compare.jpg)），说明这是“上游文本方位词误导 + 高对比暗色部件吸引 + 无几何边界防偏心机制”的共同结构问题，换更大参数 VLM 并不能根治。
  - 在 12/06 的另一组视角图上，`Vessel_037` 的 Qwen4 M1 IoU 为 `0.725`，低于 27B 的 `0.820`；M3 为 `0.519`，同样低于 27B 的 `0.680`。

---

## 四、基准 2：Attempt 4 12 目标近景 VLM 复评（含机场提示词缺陷核实）

严格复用 [2026-12-07 评测](../../runs/evaluation/20261207-attempt4-closed-loop-vlm/results.json) 的 12 个冻结目标（`2 D0 / 2 D1 / 8 D2`）及 `HarborPartVLM.assess_damage()` 原提示词、中心裁剪与后处理规则（注意 `qwen4` 使用 `do_sample=False / temp=0.0`，`27B` 当初使用 `temp=0.1`）。

### 4.1 指标对比

| 条件 | 二分类正确 | 受损召回 | 完好特异 | 二分类 F1 | 存疑 | 三分类精确 | Macro-F1 | D0/D1/D2 召回 | 有序 MAE（n） | 中位延迟 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `lora_both_crop_r2`（基线） | 10/12 | 10/10 | 0/2 | 0.909 | 0 | 8/12 | 0.403 | 0/2 · 1/2 · 7/8 | 0.333 (12) | 1263 |
| `qwen27b_far_only` | 4/12 | 4/10 | 0/2 | 0.571 | 8 | 2/12 | 0.207 | 0/2 · 1/2 · 1/8 | 0.500 (4) | 5482 |
| `qwen4_far_only` | 6/12 | 6/10 | 0/2 | 0.667 | **4** | 4/12 | 0.277 | 0/2 · 1/2 · 3/8 | 0.500 (8) | 9073 |
| `qwen27b_r1_r2` | **11/12** | **10/10** | 1/2 | **0.952** | 0 | 7/12 | 0.556 | 1/2 · 1/2 · 5/8 | 0.500 (12) | **5785** |
| **`qwen4_r1_r2`（按线上规则）** | 10/12 | 9/10 | 1/2 | 0.900 | 0 | **9/12** | **0.625** | 1/2 · 1/2 · **7/8** | **0.333 (12)** | 9464 |
| `qwen4_r1_r2`（按语义真意*） | 10/12 | 8/10 | **2/2** | 0.889 | 0 | **9/12** | — | **2/2 · 0/2 · 7/8** | 0.333 (12) | 9464 |

### 4.2 逐目标原始输出核查与重要发现

逐条检查 `raw_output` 后发现两个必须写清的事实（详情见 [20261208 Attempt 4 报告](../../runs/evaluation/20261208-qwen4-attempt4-vlm/report.md)）：

1. **意外发现冻结代码 [part_recheck.py](../../src/harbor/part_recheck.py#L180-L185) 机场提示词漏写 `ruled_out` 规则**：
   - 海港提示词明确写了“完好时 `damage_severity=intact` 且 `verdict=ruled_out`”，因此在海港目标上 Qwen4 100% 正确输出 `(intact, ruled_out)`。
   - 但 `AIRPORT_FINAL_ASSESS_SYSTEM_PROMPT` 全文未提及 `"ruled_out"`，导致 Qwen4 在机场判断目标完好时一律输出 `damage_severity="intact", verdict="confirmed", damaged_parts=[]`（意为“确认完好”），随后触发 `part_recheck.py` 第 548 行兜底规则（`verdict=="confirmed" and sev not in {"minor","severe"} -> sev="minor"`）被强转成 **`D1`**：
     - **`05-aircraft-b-intact`（GT `D0`）**：`27B` 真实产生了裂口幻觉判 `D2`、`LoRA` 误报 `D1`，而 **Qwen4 是唯一在文字理由中正确识别其“未见任何异常、判定为完好”的模型**，仅因机场提示词缺陷被规则翻成 `D1`；
     - **`Aircraft_009`（GT `D1`）**：Qwen4 实际以为该机完好（`intact`），碰巧借同一条规则在得分表里算成了 `D1`。
2. **`Vehicle_092`（GT `D2` 侧翻自卸卡车）在 `qwen4_r1_r2` 漏检为 `D0`**：
   - 远景 `qwen4_far_only` 正确依据“整车侧翻失稳”判为 `D2`；但在三图近景中，Qwen4 过度机械地按“指定核查部位（驾驶室/车窗/货厢）”局部观察，写出“虽然车辆整体处于侧翻状态，但可见驾驶室与货厢保持完整，符合完好标准”，最终给出 `(intact, ruled_out) -> D0`，拉低 `qwen4_r1_r2` 二分类召回率至 `9/10`（语义 `8/10`）。
3. **重度辨识度更稳**：`Vessel_037` 与 `19-tower-7892` 在 `qwen4_r1_r2` 中均从 `27B` 的 `D1` 准确提升回 `D2`。

---

## 五、失败、中断、未验证边界与资源收尾

- **失败与重试**：40 目标 91 次推理全部一次通过；Attempt 4 组 `req_0093` 首次出现 JSON 属性引号格式错误，经一次自动修复重试后全部 `115/115` 完成。
- **未验证边界**：
  1. 未在 237 编译安装 `causal-conv1d` 或部署 `vLLM` 服务端，`Qwen4` 速度上限仍受参考 PyTorch 实现限制；
  2. 未修正 `AIRPORT_FINAL_ASSESS_SYSTEM_PROMPT` 后重测机场 6 目标；
  3. Attempt 4 组 `Qwen4` 使用 `temp=0.0`，`27B` 历史基线使用 `temp=0.1`（模板 40 目标两组均严格为 `temp=0.0`）；
  4. 本次为纯离线基准，未启动 UE 实飞。
- **资源清理**：收尾前核验 237 服务器 `/data/ryh2025/local/.tmp_qwen4_eval*` 已删除、`venv_qwen4` / eval 进程为 `0`、显存已释放；本地临时推理包 `_blind_bundle` 已删除，`src/` 与 `configs/` 零改动。

---

## 六、数据与图表索引

- 40 目标评测：[汇总 JSON](../../runs/offline/20261208-qwen4-template-40targets/results.json) · [分组报告](../../runs/offline/20261208-qwen4-template-40targets/report.md) · [`Vessel_037` 探针 JSON](../../runs/offline/20261208-qwen4-template-40targets/vessel_037_probe.json) · [`Vessel_037` 对照图](../../runs/offline/20261208-qwen4-template-40targets/vessel_037_compare.jpg) · [`M1` 差异对照拼图](../../runs/offline/20261208-qwen4-template-40targets/m1_top_diffs_grid.jpg)
- Attempt 4 复评：[汇总 JSON](../../runs/evaluation/20261208-qwen4-attempt4-vlm/results.json) · [复评报告](../../runs/evaluation/20261208-qwen4-attempt4-vlm/report.md) · [中心裁剪缓存](../../runs/evaluation/20261208-qwen4-attempt4-vlm/centercrops/)
- 脚本与原始推理日志：[本地编排与评分脚本](../../runs/offline/20261208-qwen4-template-40targets/run_qwen4_eval.py) · [237 纯 GPU 推理端脚本](../../runs/offline/20261208-qwen4-template-40targets/remote_qwen4_worker.py) · [115 次原始响应 JSONL](../../runs/offline/20261208-qwen4-template-40targets/responses.jsonl) · [推理日志](../../runs/offline/20261208-qwen4-template-40targets/worker.log)
