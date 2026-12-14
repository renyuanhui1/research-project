# 基于视觉的无人机对地目标损伤评估与抵近控制——统一研究体系与控制数学骨架

> **文档定位（2026-12-14 起草）**：本文件用于在现有工程实现（可控仿真与损伤数据集、GDINO + LoRA、DINOv2、`DOB-CBF-QP`、多机协同底座）与开题框架基础上，建立一条**统一、去拼装化、且与具体场景规模解耦的科学主线与控制数学骨架**，同时兼容“仿真性仿真场景 + 基于真实环境的真实性仿真场景（多元化场景验证）”以及后续真机验证。
> 配套文档：[研究现状与原计划](PLAN.md) · [实验总索引](EXPERIMENTS.md) · [架构说明](../docs/ARCHITECTURE.md) · [研究三完整数学建模与稳定性证明](RESEARCH3_CONTROL_THEORY.md)

---

## 一、全篇核心科学矛盾（一根脊梁收编全部模块）

对标《视线角约束下多旋翼无人机拦截控制》用“视线角约束”统领全篇的组织方式，本课题贯穿所有章节的核心物理矛盾是：

> **跨尺度有效观测矛盾：远距能看全目标轮廓但看不清细微损伤，近距能看清局部损伤但极易裁边、偏心失锁、受风扰漂移及碰撞障碍。**

用这一矛盾串起全部模块后，系统中不再有孤立的“工具拼装”，而是形成一条闭环因果链：

1. **为什么建基于真实环境的可控仿真与三维基准（研究一）？** → 真实灾损样本稀缺且无法同时获取“不同距离/遮挡图像”与“三维局部可见性真值”，需要以真实地理/实景环境为基础构建可控、可复现、目标级防泄露的仿真平台与独立几何评价底座。
2. **为什么先做语义检测与 VLM 损伤初评（研究二）？** → 并非所有目标都需近飞；先在远/中距判别可见损伤与证据充分性，识别“需进一步核查的受损部位”或“背面遮挡/信息不足”，从而触发后续主动抵近。
3. **为什么做两阶段匹配、遮挡换位与约束视觉伺服（研究三）？** → 目标背面不可见时需先切入可观测半空间；远→近跨越十几倍尺度时，需由整目标粗定位过渡到部位精对齐；抵近中必须同时克服**风扰与视觉延迟**，并进入“**既不碰撞、又拍清、又不裁边**”的有效观测域。
4. **为什么引入多机并行协同（研究四）？** → 大场景多目标串行执行（采集 + 抵近）耗时长，通过共享视觉推理与安全协调实现多机并行，同时提升研究二的采集效率与研究三的抵近效率。

---

## 二、四项研究总体映射表（仿“工程难点 → 科学问题 → 研究内容”范式）

> 较早期开题初稿的务实调整：① 将原研究三（多机）与研究四（抵近控制）对调，突出“**评估准（研究二）→ 抵近稳/清（研究三）→ 协同快（研究四）**”的逻辑递进；② 精简非必要的天气/光照泛化与图博弈等外延，聚焦核心闭环与效率指标。

| 研究模块 | 工程难点 | 提炼的科学问题 | 核心方法与现有底座 | 核心评价维度 |
|---|---|---|---|---|
| **研究一：多元化可控仿真与损伤数据集构建** | 真实灾损样本稀缺，单一虚拟场景真实感与多样性有限，且难以区分“目标真实损伤”与“当前视角不可见” | 如何构建兼顾仿真多样性与真实环境保真度、可复现、目标级防泄露且支持独立三维几何评测的损伤观测数据基础？ | 仿真性仿真场景 + 真实地理/实景基础仿真场景并行构建、多类型目标损伤建模、二维仿射地理标定、独立三维表面几何评价基准 | 标定误差、标签一致性、零泄露目标级划分、三维几何基准 |
| **研究二：基于视觉语言模型的目标损伤评估** | 损伤表现随距离、视角与背景剧烈变化，且轻度损伤边界模糊、易受背景干扰 | 在复杂视角与尺度变化下，如何提升视觉语义定位与损伤等级判断的准确性与证据一致性？ | Grounding DINO 盲检裁剪 + SAM3 轮廓可视化 + Qwen-VLM LoRA 微调，输出等级/部位/可见依据 | 整体三级准确率（`D0/D1/D2`）、检测/分割指标（mAP/IoU/Dice） |
| **研究三：面向指定区域有效观测的约束视觉抵近控制** *(理论核心章)* | 远到近尺度剧变易漂移；点视场控制不保区域完整入画；视觉延迟与风扰耦合导致抖动或偏心 | 在风扰、避障与视觉延迟约束下，如何构造并稳定收敛至指定区域的**有效观测域**？ | **支柱 1**：有效观测域建模 + 区域感知 `FOV-CBF-QP`<br>**支柱 2**：`DOB` 风扰观测 + 基于 $J_{\text{fov}}$ 的视觉延迟前向补偿 + `ISS` 有界性分析<br>**交接**：遮挡换位 + 整→局两阶段平滑交接 | 有效观测域达标率、部位入画率与像素偏心误差、停距误差、碰撞率（0 碰撞）、延迟/阵风消融 |
| **研究四：面向观测效率的多机协同任务执行** | 大规模多目标下，单机串行采集与抵近耗时过长，多机并行易发生算力争抢、状态混淆与碰撞 | 在保障单机观测质量与机间安全的前提下，如何通过共享视觉感知与多机并行最大化观测效率？ | 共享 DINOv2 批处理推理 + 平台独立状态隔离 + 互惠机间避障 `CBF`（优于开题硬停机）+ 单机异常隔离 | 任务完成率、总耗时加速比、共享推理帧率损耗、最小机间距与安全零冲突 |

---

## 三、总体闭环架构图（单机内环 + 多机外环）

> 答辩/论文可复用同一张总体框图，讲到哪一章就高亮对应色块，保持视觉叙事连贯。

```mermaid
flowchart LR
    subgraph ENV["研究一：基于真实环境的可控仿真与独立三维评价底座"]
        SIM["真实地理/实景基础 UE 仿真平台<br/>（RGB-D + 位姿/里程计 + 气动风场）"]
    end

    subgraph R4["研究四：多机并行调度与共享感知外环（提效：服务研究二采集 + 研究三抵近）"]
        SCHED["多机任务分配与独立状态管理<br/>（目标配置 / 异常隔离）"]
        BATCH["共享 DINOv2 批量特征服务<br/>（按机号隔离返回）"]
        IACBF["机间互惠安全协调<br/>（Inter-Agent CBF）"]
    end

    subgraph R2["研究二：视觉理解与损伤评估（定需求 + 做终判）"]
        DET["GDINO 检测 + SAM3 轮廓可视化"]
        LORA["VLM + LoRA 损伤评估<br/>（等级 / 部位 / 可见证据）"]
        PLAN["可见性与复核决策<br/>（正面可判结案 / 背面换位 / 部位定位）"]
    end

    subgraph R3["研究三：指定区域约束视觉抵近控制（内环核心）"]
        DOMAIN["有效观测域建模<br/>（区域入画 + 清晰度 + 安全半径 → 停距区间）"]
        MATCH["跨尺度视觉对应（整→局）<br/>+ 基于 J_fov 的延迟前向补偿与门控"]
        CTRL["区域感知 DOB-CBF-QP 视觉伺服<br/>（标称 IBVS + 区域 FOV-CBF + 3D Depth-CBF + DOB）"]
    end

    SIM -->|"初始远/中距 RGB-D"| DET
    DET --> LORA --> PLAN
    PLAN -->|"待复核部位模板 / 换位指令"| MATCH
    DOMAIN -.->|"指导停距与区域视场边界"| CTRL

    SIM -->|"实时 RGB-D（带延迟 τ）+ 机体位姿/速度"| MATCH
    MATCH -->|"延迟补偿视觉特征 s_hat + 深度 Z"| CTRL
    SIM -->|"里程计残差"| CTRL
    CTRL -->|"安全速度指令 u_safe"| SIM
    SIM -->|"抵近高质量近景图像"| LORA

    SCHED -.->|"并行派发多目标"| PLAN
    SCHED -.->|"并行派发抵近任务"| MATCH
    BATCH <-->|"多机特征批推理"| MATCH
    IACBF -.->|"机间防撞约束注入"| CTRL
```

---

## 四、研究三（视觉抵近控制）统一数学骨架

本节严格遵循**“少而硬、一套方程贯通全章”**原则：整个控制器、区域视场约束、延迟前向补偿与鲁棒性分析，**共用同一套机体-相机运动学方程与归一化图像交互矩阵 $J_{\text{fov}}$**，消除工程补丁感。

### 4.1 统一坐标系与视觉-机体耦合运动学模型

- **控制输入**（机体系 FRD 速度 + 偏航角速度，直接对应 [cbf_qp_servo.py](../src/control/cbf_qp_servo.py#L988)）：
  $$\mathbf{u} = [v_f,\; v_r,\; v_d,\; \omega_z]^\top \in \mathcal{U} \subset \mathbb{R}^4$$
- **外部未知风扰**（机体系 FRD 等效速度扰动）：
  $$\mathbf{d}_b = [d_f,\; d_r,\; d_d]^\top = R_{\text{yaw}}^\top(\psi)\,\mathbf{d}_{\text{ned}}$$
  令 $\bar{\mathbf{d}}_b = [\mathbf{d}_b^\top,\; 0]^\top \in \mathbb{R}^4$，则无人机实际等效机体系广义速度为 $\mathbf{u}_{\text{eff}} = \mathbf{u} + \bar{\mathbf{d}}_b$。
- **相机固定安装俯角变换**（对应 [cbf_qp_servo.py](../src/control/cbf_qp_servo.py#L44-L64)）：
  $$R_{b \leftarrow c} = R_y(\theta_{\text{cam}})\,R_{\text{cv}\rightarrow\text{sim}}, \qquad R_{c \leftarrow b} = R_{b \leftarrow c}^\top$$
  机体系广义速度到 OpenCV 相机系旋量 $\boldsymbol{\xi}_c = [\mathbf{v}_c^\top,\; \boldsymbol{\omega}_c^\top]^\top \in \mathbb{R}^6$ 的线性映射矩阵为：
  $$M_{c \leftarrow b} = \begin{bmatrix} R_{c \leftarrow b} & \mathbf{0}_{3\times 1} \\ \mathbf{0}_{3\times 3} & R_{c \leftarrow b}\mathbf{e}_3 \end{bmatrix} \in \mathbb{R}^{6\times 4}$$
- **归一化图像特征与交互矩阵**（对应 [cbf_qp_servo.py](../src/control/cbf_qp_servo.py#L79-L124)）：
  设目标或指定部位中心在归一化图像平面坐标为 $\mathbf{s} = [c_x,\; c_y]^\top \in [-1, 1]^2$，对应相机归一化平面坐标 $(x, y) = (c_x \tan\frac{\text{FOV}_x}{2},\; c_y \tan\frac{\text{FOV}_y}{2})$，部位参考深度为 $Z > 0$。由经典针孔交互矩阵 $L_s(x, y, Z) \in \mathbb{R}^{2\times 6}$，归一化像素运动方程精确表示为：
  $$\dot{\mathbf{s}} = J_{\text{fov}}(\mathbf{s}, Z)\,(\mathbf{u} + \bar{\mathbf{d}}_b), \qquad J_{\text{fov}}(\mathbf{s}, Z) = S_{\text{fov}}\,L_s(x, y, Z)\,M_{c \leftarrow b} \in \mathbb{R}^{2\times 4}$$
  其中 $S_{\text{fov}} = \operatorname{diag}\!\big(\tan^{-1}(\frac{\text{FOV}_x}{2}),\; \tan^{-1}(\frac{\text{FOV}_y}{2})\big)$。
- **深度演化方程**（沿光轴近似）：
  设光轴单位向量在机体系中为 $\mathbf{n}_{\text{opt}} = R_{b \leftarrow c}\mathbf{e}_3$，静态目标表面深度变化满足：
  $$\dot{Z} = -\mathbf{n}_{\text{opt}}^\top (\mathbf{v}_b + \mathbf{d}_b) + \delta_Z$$
  其中 $\delta_Z$ 为视点切换引起的局部表面倾角/测距残差。

> **统一价值**：上面这两行方程（$\dot{\mathbf{s}}$ 与 $\dot{Z}$）就是全章唯一的动力学底座；后面的区域视场 CBF、视觉延迟补偿和 ISS 收敛分析全部由此导出。

---

### 4.2 支柱 1：有效观测域 $\mathcal{D}_{\text{obs}}$ 与区域感知 `FOV-CBF`（借鉴杨坤研究内容 1 → 2）

#### (1) 为什么现有实现有“拼装感”？
- [cbf_qp_servo.py:1046-1050](../src/control/cbf_qp_servo.py#L1046-L1050) 的 `FOV-CBF` 约束的是**单个中心点**：$h_{\text{pt}} = c_{\max} \pm c_x \ge 0$；
- 而 [visual_servo.py:480-510](../src/coordination/visual_servo.py#L480-L510) 的高跨度停距 `compute_span_aware_stop_dist`（B3）和 `part_clear` 几何评价关心的是**有物理宽高的指定区域能否完整且清晰入画**。点约束和区域跨度目前是两段分离代码。

#### (2) 统一定义：斜视透视修正的指定区域有效观测域 $\mathcal{D}_{\text{obs}}$
设指定部位在参考深度 $Z_0$ 处的归一化相对框宽/框高为 $(p_w,\; p_h)$，在归一化坐标 $[-1, 1]^2$ 下的角尺度常数为 $\kappa_x = p_w Z_0,\; \kappa_y = p_h Z_0$。在斜视俯角 $\theta_{\text{cam}} \in [-70^\circ, 0^\circ]$ 观测竖直立面时，区域上边缘比中心更靠近相机，产生**斜视近端透视缩短量**：
$$\Delta Z_y = \kappa_y \tan\!\left(\frac{\text{FOV}_y}{2}\right)\tan|\theta_{\text{cam}}|$$
因此在任意观测深度 $Z$ 下，水平与垂直方向的预测归一化半跨度为：
$$\rho_x(Z) = \frac{\kappa_x}{Z}, \qquad \rho_y(Z) = \frac{\kappa_y}{Z - \Delta Z_y}$$
> 实证意义：若忽略 $\Delta Z_y$（仅用平面近似 $\kappa_y / Z$），当无人机斜视逼近高耸立面至近距时，近端上缘深度大幅缩短仍会导致顶部裁边；计入 $\Delta Z_y$ 后可从解析上彻底消除斜视裁顶。

定义**有效观测域** $\mathcal{D}_{\text{obs}}$ 为同时满足以下三类物理约束的相对观测状态集合 $(\mathbf{s}, Z)$：
1. **区域完整入画约束（Framing，默认严格全包络 $\eta = 1.0$）**：
   $$|c_x| + \eta\,\rho_x(Z) \le c_{\max, x}, \qquad |c_y| + \eta\,\rho_y(Z) \le c_{\max, y}$$
2. **成像清晰度 / 最小分辨约束（Resolution）**：
   $$\max\!\big(\rho_x(Z),\; \rho_y(Z)\big) \ge \rho_{\min} \;\;\Longleftrightarrow\;\; Z \le Z_{\max}^{\text{res}}$$
3. **物理安全与避障约束（Safety）**：
   $$Z \ge Z_{\min}^{\text{safe}} = \max(r_{\text{safe}},\; Z_{\text{floor}})$$

#### (3) 从 $\mathcal{D}_{\text{obs}}$ 直接导出“紧缩解析停距”与“区域感知 `FOV-CBF`”
- **紧缩解析停距自然涌现**（收编原有 B3 补丁并衔接 ISS 稳态误差界 $\bar{e}_s$）：当稳态居中误差受风扰/匹配残差约束在 $|c_x|, |c_y| \le \bar{e}_s$ 时，完整入画约束自动给出**稳态必入域的最小停距**：
  $$Z_{\min}^{\text{frame}} = \max\!\left(\frac{\eta\,\kappa_x}{c_{\max,x} - \bar{e}_s},\; \frac{\eta\,\kappa_y}{c_{\max,y} - \bar{e}_s} + \Delta Z_y\right)$$
  于是可行观测停距下界严格定义为 $Z_{\min}^{\text{eff}} = \max(Z_{\min}^{\text{safe}},\; Z_{\min}^{\text{frame}})$。原 `compute_span_aware_stop_dist` 升级为 $\mathcal{D}_{\text{obs}}$ 的解析推论！
- **区域感知 `FOV-CBF`**（收编并升级原 `cbf_qp_servo.py`）：
  将四个点障碍函数升级为含斜视深度耦合的**区域边界障碍函数**：
  $$h_{x}^{\pm}(\mathbf{s}, Z) = c_{\max, x} \mp c_x - \eta\,\frac{\kappa_x}{Z}, \qquad h_{y}^{\pm}(\mathbf{s}, Z) = c_{\max, y} \mp c_y - \eta\,\frac{\kappa_y}{Z - \Delta Z_y}$$
  对其沿 §4.1 运动学方程求时间导数：
  $$\dot{h}_{x}^{\pm} = \left(\mp \mathbf{j}_x^\top - \eta\,\frac{\kappa_x}{Z^2}\,\bar{\mathbf{n}}_{\text{opt}}^\top\right)(\mathbf{u} + \bar{\mathbf{d}}_b), \qquad \dot{h}_{y}^{\pm} = \left(\mp \mathbf{j}_y^\top - \eta\,\frac{\kappa_y}{(Z - \Delta Z_y)^2}\,\bar{\mathbf{n}}_{\text{opt}}^\top\right)(\mathbf{u} + \bar{\mathbf{d}}_b)$$
  其中 $\mathbf{j}_x^\top, \mathbf{j}_y^\top$ 为 $J_{\text{fov}}$ 的两行，$\bar{\mathbf{n}}_{\text{opt}} = [\mathbf{n}_{\text{opt}}^\top, 0]^\top$。该约束对 $\mathbf{u}$ **依然保持严格线性**，QP 求解耗时维持在 `~0.1 ms`！
- **理论反哺评价（对标杨坤研究内容 1 → 2）**：后续所有消融与实飞不仅报 `part_clear`，还直接报**有效观测域达标率（末态 $(\mathbf{s}, Z) \in \mathcal{D}_{\text{obs}}$）**及**过程区域最小边界余量 $\min_t h^{\text{region}}(t)$**。

---

### 4.3 支柱 2：外部风扰 + 内部视觉延迟双补偿估计（借鉴杨坤研究内容 3 / P28 `DKF` 意识）

现有系统存在两类完全不同性质的不确定性，在统一框架中分工明确：

1. **外部动力学不确定性 → 已有自适应速度扰动观测器（`DOB`）**（对应 [cbf_qp_servo.py:390-485](../src/control/cbf_qp_servo.py#L390-L485)）：
   $$\hat{\mathbf{v}}_k^{\text{pred}} = (1 - a_p)\,\hat{\mathbf{v}}_{k-1}^{\text{pred}} + a_p\,R_{\text{yaw}}(\psi_{k-1})\mathbf{v}_{b,k-1}^{\text{cmd}}, \qquad a_p = \frac{\Delta t}{\tau_p + \Delta t}$$
   $$\hat{\mathbf{d}}_{\text{ned},k} = (1 - \beta_k)\,\hat{\mathbf{d}}_{\text{ned},k-1} + \beta_k\,\operatorname{clip}(\mathbf{v}_{\text{meas},k} - \hat{\mathbf{v}}_k^{\text{pred}})$$
   其中 $\beta_k$ 在连续同向残差突增时自适应提升以快速跟踪阵风。

2. **内部视觉感知延迟与野值 → 新增基于 $J_{\text{fov}}$ 的视觉延迟前向补偿 + 一致性门控**（替代 [visual_servo.py:1149-1158](../src/coordination/visual_servo.py#L1149-L1158) 的纯 EMA）：
   - 视觉匹配在时刻 $t_k$ 产出的是图像采集时刻 $t_k - \tau_k$ 的延迟观测 $\mathbf{s}_{\text{meas}}(t_k - \tau_k)$（系统在 [visual_servo.py:1170](../src/coordination/visual_servo.py#L1170) 已测得真实帧龄 $\tau_k = \text{frame\_age\_s}$）。
   - **一致性门控（抗偶发漂移）**：利用上一拍估计 $\hat{\mathbf{s}}_{k-1}$ 与过去步长内已知等效速度 $\mathbf{u}_{\text{eff}} = \mathbf{u}_{\text{prev}} + \bar{\hat{\mathbf{d}}}_b$ 预测当前观测期望值 $\mathbf{s}_{\text{pred}}(t_k - \tau_k)$，若观测新息 $\|\mathbf{s}_{\text{meas}} - \mathbf{s}_{\text{pred}}\|$ 超出置信门限（且匹配峰值偏低），则降权或拒收野值，短时失锁期间由运动学预测维持。
   - **基于 $J_{\text{fov}}$ 的延迟前向补偿**：维护近期控制与里程计短队列 $\{(\mathbf{u}_j + \bar{\hat{\mathbf{d}}}_{b,j},\; \Delta t_j)\}$ 覆盖延迟窗口 $[t_k - \tau_k,\; t_k]$，沿 §4.1 同一交互矩阵前向传播：
     $$\hat{\mathbf{s}}(t_k) = \tilde{\mathbf{s}}(t_k - \tau_k) + \sum_{t_j \in [t_k - \tau_k,\, t_k]} J_{\text{fov}}\!\big(\tilde{\mathbf{s}}, Z_k\big)\,(\mathbf{u}_j + \bar{\hat{\mathbf{d}}}_{b,j})\,\Delta t_j$$
     同时前向补偿深度 $\hat{Z}(t_k) = \tilde{Z}(t_k - \tau_k) - \sum \mathbf{n}_{\text{opt}}^\top (\mathbf{v}_{b,j} + \hat{\mathbf{d}}_{b,j})\,\Delta t_j$。
   - **优势**：无需重型蒙特卡罗粒子滤波，与 `DOB` 和 `CBF-QP` 共享同一相机交互矩阵，且物理上同时消除了延迟相位滞后和阵风导致的帧间画面漂移。

---

### 4.4 统一约束视觉伺服闭环（`IBVS + 区域 DOB-CBF-QP`）与 `ISS` 鲁棒性分析框架

- **统一标称控制律与 `CBF-QP` 安全过滤**（对应 [cbf_qp_servo.py:988-1131](../src/control/cbf_qp_servo.py#L988-L1131)）：
  - 标称视觉伺服 $\mathbf{u}_{\text{nom}}(\hat{\mathbf{s}}, \hat{Z})$ 将误差 $\mathbf{e} = [\hat{c}_x,\; \hat{c}_y,\; \hat{Z} - Z_{\text{ref}}]^\top$ 压向零（斜视下利用偏航与垂向速度消像素偏差、前向速度按平滑衰减函数压深度误差），并叠加速度前馈补偿 $\mathbf{u}_{\text{nom,comp}} = \mathbf{u}_{\text{nom}} - \bar{\hat{\mathbf{d}}}_b$。
  - 在每一控制周期求解严格凸对角二次规划（6 维决策变量 $\mathbf{z} = [\mathbf{u}^\top,\; \delta_{\text{fov}},\; \delta_{\text{obs}}]^\top$）：
    $$\min_{\mathbf{u},\,\delta_{\text{fov}},\,\delta_{\text{obs}} \ge 0} \;\; \frac{1}{2}(\mathbf{u} - \mathbf{u}_{\text{nom,comp}})^\top W (\mathbf{u} - \mathbf{u}_{\text{nom,comp}}) + \frac{1}{2} p_{\text{fov}}\,\delta_{\text{fov}}^2 + \frac{1}{2} p_{\text{obs}}\,\delta_{\text{obs}}^2$$
    $$\text{s.t.}\quad \begin{cases}
    \dot{h}_{x,y}^{\pm}(\hat{\mathbf{s}}, \hat{Z};\,\mathbf{u}, \hat{\mathbf{d}}_b) + \alpha_{\text{fov}}\,h_{x,y}^{\pm}(\hat{\mathbf{s}}, \hat{Z}) \ge -\delta_{\text{fov}} & \text{（区域感知 FOV-CBF）} \\
    \mathbf{n}_i^\top (\mathbf{v}_b + \hat{\mathbf{d}}_b) \le \alpha_{\text{obs}}(d_i - r_{\text{safe}}) + \delta_{\text{obs}} & \text{（3D RGB-D 与 6 s 盲区记忆避障 CBF）} \\
    \text{高度包络 CBF} \;\wedge\; \text{（多机时）机间互惠避障 CBF} \\
    \mathbf{u} \in \mathcal{U}_{\text{box}} \cap \mathcal{U}_{\text{slew}}(\mathbf{u}_{k-1}, \Delta t) & \text{（速度与加速度饱和）}
    \end{cases}$$
- **理论分析目标（清晰界定“可证什么”与“假设什么”）**：
  1. **集合相容性与 QP 递归可行性**：针对停距被任务上限 $Z_{\max}^{\text{stop}}$ 截断的超大尺度结构（如高耸塔台），必须将传入区域 `FOV-CBF` 的有效角尺度经相容性投影 `cbf_consistent_kappa(Z_stop)` 映射至在 $Z_{\text{stop}}$ 处安全集非空的最大可行包络（2026-12-14 UE 5.2 实飞已验证：未投影时在 `19-tower-7892` 触发 1768 步 `slack_fov` 冲突并倒推死锁，相容性投影后冲突直接清零且精准停靠）。同时非负松弛 $(\delta_{\text{fov}}, \delta_{\text{obs}})$ 配合 $p_{\text{obs}} \gg p_{\text{fov}}$ 保证极端冲突时安全优先且 QP 始终严格可行。
  2. **区域前向不变性（条件安全定理）**：在松弛未激活（$\delta_{\text{fov}} = 0, \delta_{\text{obs}} = 0$）且扰动估计误差 $\|\tilde{\mathbf{d}}_b\| \le \bar{\epsilon}_d$、视觉预测残差 $\|\tilde{\mathbf{s}}\| \le \bar{\epsilon}_s$ 有界条件下，通过鲁棒裕度项可保证轨迹维持在安全避障集与区域有效视场集的紧缩不变集内。
  3. **输入到状态稳定性（`ISS` / 最终有界性 `UUB`）**：构造二次误差李雅普诺夫候选函数 $V(\mathbf{e}) = \frac{1}{2}\mathbf{e}^\top P \mathbf{e}$；在不强求理想零误差的前提下，证明闭环视觉-深度跟踪误差以外部风扰估计残差 $\tilde{\mathbf{d}}_b$ 和视觉延迟补偿残差 $\tilde{\mathbf{s}}$ 为输入满足 **ISS / 一致最终有界**——进而直接从理论上解释“为什么压低帧延迟 $\tau_k$ 和风扰残差能单调压低稳态偏心误差”（与 12.08 实飞数据完美互证）。

---

### 4.5 粗到精两阶段平滑交接与遮挡重定位（务实定位，不硬套混杂自动机）

- **可见性前置门控**：若研究二语义规划判定目标正面不可见/背面遮挡，先执行安全绕飞切入可观测半空间，再启动视觉抵近。
- **两阶段平滑交接**：远距先以整目标模板稳定逼近至切换深度 $Z_{\text{sw}} \approx 30\text{ m}$，完成中距精定位与防极小偏心框内扩保护（[visual_servo.py:441-478](../src/coordination/visual_servo.py#L441-L478)）后切入指定部位模板。交接瞬间初始化区域角尺度常数 $(\kappa_x, \kappa_y)$ 并清零观测新息缓冲，避免特征跳变引发控制冲击。

---

## 五、现有代码 ↔ 数学骨架逐项对齐清单

| 骨架要素 | 当前代码位置 | 当前状态 | 下一步动作 |
|---|---|---|---|
| 相机安装变换与归一化交互矩阵 $J_{\text{fov}}$ | [cbf_qp_servo.py:44-124](../src/control/cbf_qp_servo.py#L44-L124) | **已实现并验证** | 直接复用于支柱 1（区域 CBF）与支柱 2（延迟补偿） |
| 速度扰动观测器 `DOB`（含阵风自适应） | [cbf_qp_servo.py:390-485](../src/control/cbf_qp_servo.py#L390-L485) | **已实现并验证** | 纳入 §4.3 双补偿框架，补写残差有界分析 |
| 3D 避障 CBF + 6 s 盲区记忆 + 高度 + 机间互惠 CBF | [cbf_qp_servo.py:126-385, 949-1116](../src/control/cbf_qp_servo.py#L949-L1116) | **已实现并验证** | 保持安全护栏不变，仅升级视场行 |
| 点视场 `FOV-CBF` + 外挂 B3 跨度停距 | [cbf_qp_servo.py:1037-1067](../src/control/cbf_qp_servo.py#L1037-L1067) · [visual_servo.py:480-510](../src/coordination/visual_servo.py#L480-L510) | **割裂（点约束 + 外挂补丁）** | **支柱 1 升级**：接入 $(\kappa_x, \kappa_y, \eta)$ 实现区域感知 `FOV-CBF` + 有效观测域达标率统计 |
| 真实帧龄 `frame_age_s` + 纯 EMA 平滑 | [visual_servo.py:1149-1173](../src/coordination/visual_servo.py#L1149-L1173) | **仅记录帧龄，未补偿** | **支柱 2 升级**：新增基于 $J_{\text{fov}}$ 的控制历史短队列延迟前向补偿 + 新息门控 |
| 标称视觉伺服 `compute_body_cmd` | [servo_closed_loop.py:134-161](../src/control/servo_closed_loop.py#L134-L161) · [visual_servo.py:1184-1210](../src/coordination/visual_servo.py#L1184-L1210) | **有效但含手工分段衰减** | 保留兼容模式，文档中明确其与连续光滑标称律的对应关系 |
| 多机共享 DINOv2 批推理与协调调度 | [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md) · [runs/coordination/](../runs/coordination/) | **底座已有（6 机试飞过）** | 归入研究四，后续补“单机串行 vs 多机并行”效率与质量无损对照 |

---

## 六、下一步落地计划（先小闭环出硬数据，再扩全量）

建议按**两个独立可开关、可做严格消融实验的小闭环**依次落地（均通过显式开关控制，**不破坏既有冻结基线和全量单测**）：

### 闭环 A（支柱 1）：区域感知 `FOV-CBF` + 有效观测域评测
- **代码改动范围**：`CBFQPConfig` / `CBFQPVisualServoFilter.filter_command` 新增可选部位角尺度参数 `(part_span_x_norm, part_span_y_norm, region_fov_margin_eta)`，导出区域边界障碍函数 $h_{x,y}^{\pm}$ 与在线最小边界余量；`visual_servo.py` 传入部位初始角跨度并由 $\mathcal{D}_{\text{obs}}$ 统一计算期望停距。
- **消融设计**：对比 `点 FOV-CBF（旧基线）` vs `点 FOV-CBF + 外挂 B3` vs `统一区域感知 FOV-CBF`；重点测试高耸结构、大跨度目标及偏心受损区域。
- **核心指标**：有效观测域达标率、部位入画率（`in_frame_fraction`）、像素居中误差 $|\vec{OG}|$、停距误差与 `part_clear`。

### 闭环 B（支柱 2）：基于 $J_{\text{fov}}$ 的视觉延迟前向补偿与新息门控
- **代码改动范围**：在 `src/control/` 新增轻量 `VisualDelayCompensator`（~80–120 行，复用 `normalized_fov_jacobian` + 最近 1 s 的 `(u_safe + d_hat_body, dt)` 环缓冲），在 `visual_servo.py` 中按开关替代纯 EMA，记录补偿前后像素误差与拒收野值次数。
- **消融设计**：构建**高区分度鲁棒性消融矩阵**——① 常态 CUDA 15 Hz（验证无退化）；② 强阵风 `5.0+2.5 m/s`；③ **人为注入视觉延迟（如 +200 ms / +400 ms，或限频 4–5 Hz 模拟机载弱算力）**；④ 整→局切模板瞬间。
- **核心指标**：横向跟踪误差 `|cx|`、偏航累计摆动与反转次数、掉锁/触发重搜次数、停距误差与最终拍清率。

> **建议顺序**：先做 **闭环 B（延迟补偿，改动最独立、在“强阵风 + 注入延迟”下消融曲线极震撼）** 或先做 **闭环 A（区域感知 `FOV-CBF`，直接统合有效观测域与 B3 补丁，叙事最呼应杨坤 P23→P31）**——两者完全解耦，先后顺序由用户拍板。
