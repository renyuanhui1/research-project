# 研究三：面向指定区域有效观测的无人机鲁棒约束视觉抵近控制——数学建模与稳定性证明

> **文档定位**：本文档将 [统一研究体系与数学骨架](RESEARCH_FRAMEWORK.md) 中的研究三控制部分展开为**可直接用于学位论文正文与审稿核对的严谨理论章节草稿**。文中全部符号、假设与实现代码（[cbf_qp_servo.py](../src/control/cbf_qp_servo.py)、[visual_delay_estimator.py](../src/control/visual_delay_estimator.py)、[visual_servo.py](../src/coordination/visual_servo.py)）严格对齐，并已经过独立符号/数值差分审查与回归测试核验。

---

## 1. 符号体系与统一视觉-机体耦合运动学

### 1.1 坐标系与变量定义

定义三个右手坐标系：北东地世界坐标系 $\mathcal{F}_w$（NED）、前右下机体坐标系 $\mathcal{F}_b$（FRD）、以及固定安装在机头下方俯角为 $\theta_{\text{cam}} \in [-70^\circ, 0^\circ]$（记 $p = |\theta_{\text{cam}}|$）的 OpenCV 相机坐标系 $\mathcal{F}_c$（右-下-前，光轴沿 $+\mathbf{e}_3$）。视觉雅可比采用名义悬停安装俯角 $\theta_{\text{cam}}$（机体系小横滚/俯仰机动偏差归入有界扰动），机载深度障碍点云投影支持实时相机姿态四元数。

| 符号 | 维数 / 范围 | 物理含义 | 对应代码 |
|---|---|---|---|
| $\mathbf{u} = [v_f, v_r, v_d, \omega_z]^\top$ | $\mathbb{R}^4$ | 机体系 FRD 速度与偏航角速度指令 | `CBFQPResult.u_safe` |
| $\mathbf{d}_b = [d_f, d_r, d_d]^\top$ | $\mathbb{R}^3$ | 机体系未知风扰等效速度，$\bar{\mathbf{d}}_b = [\mathbf{d}_b^\top, 0]^\top$ | `VelocityDisturbanceObserver` |
| $\mathbf{s} = [c_x, c_y]^\top$ | $[-1, 1]^2$ | 指定受损区域中心在归一化图像平面坐标 | `target_cx`, `target_cy` |
| $Z > 0$ | $\mathbb{R}_+$ | 相机光心至指定区域中心的有效观测深度 | `target_depth_m` |
| $\boldsymbol{\kappa} = [\kappa_x, \kappa_y]^\top$ | $\mathbb{R}_+^2$ | 区域角尺度常数，$\kappa_x = p_w Z_0,\; \kappa_y = p_h Z_0$ | `EffectiveObservationDomain` |
| $w_{\text{vert}} \in [0, 1]$ | $[0, 1]$ | 基于阶段切换帧 RGB-D 深度梯度的竖直立面权重 | `estimate_vertical_facade_weight` |
| $\Delta Z_y \ge 0$ | $\mathbb{R}_+$ | 斜视俯角下的竖直立面近端透视深度缩短量 | `oblique_foreshortening_offset_m` |
| $\tau_k \in [0, \bar{\tau}]$ | $\mathbb{R}_+$ | 感知链路帧龄（采图至控制执行总延迟） | `frame_age_s` |

### 1.2 统一视觉-机体耦合运动学方程

由相机安装外参，相机系到机体系的旋转矩阵为
$$
R_{b \leftarrow c} = R_y(\theta_{\text{cam}})\,R_{\text{cv}\rightarrow\text{sim}}, \qquad
R_{\text{cv}\rightarrow\text{sim}} = \begin{bmatrix} 0 & 0 & 1 \\ 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}, \qquad
R_{c \leftarrow b} = R_{b \leftarrow c}^\top.
$$
光轴单位向量在机体系中表示为 $\mathbf{n}_{\text{opt}} = R_{b \leftarrow c}\mathbf{e}_3 = [\cos p,\, 0,\, \sin p]^\top$（俯视 $\theta_{\text{cam}} = -p < 0$ 时 $\sin p > 0$，即 FRD 前下方向）；机体绕 $z$ 轴偏航在相机系中的角速度投影为 $R_{c \leftarrow b}\mathbf{e}_3 = [0,\, \cos p,\, \sin p]^\top$。

机体系广义实际速度 $\mathbf{u}_{\text{eff}} = \mathbf{u} + \bar{\mathbf{d}}_b$ 到相机系六维旋量 $\boldsymbol{\xi}_c = [\mathbf{v}_c^\top, \boldsymbol{\omega}_c^\top]^\top \in \mathbb{R}^6$ 的线性映射矩阵为
$$
M_{c \leftarrow b} = \begin{bmatrix} R_{c \leftarrow b} & \mathbf{0}_{3\times 1} \\ \mathbf{0}_{3\times 3} & R_{c \leftarrow b}\mathbf{e}_3 \end{bmatrix} \in \mathbb{R}^{6\times 4}.
$$
设相机水平半视场正切 $t_x = \tan(\text{FOV}_x / 2)$，纵横比 $a_r = W/H$，垂直半视场正切 $t_y = t_x / a_r$。归一化图像坐标 $\mathbf{s} = [c_x, c_y]^\top$ 对应的针孔归一化平面坐标为 $(x, y) = (c_x t_x,\, c_y t_y)$。由经典针孔视觉伺服交互矩阵 $L_s(x, y, Z) \in \mathbb{R}^{2\times 6}$：
$$
L_s(x, y, Z) = \begin{bmatrix}
-\frac{1}{Z} & 0 & \frac{x}{Z} & xy & -(1+x^2) & y \\
0 & -\frac{1}{Z} & \frac{y}{Z} & 1+y^2 & -xy & -x
\end{bmatrix},
$$
令缩放对角阵 $S_{\text{fov}} = \operatorname{diag}(t_x^{-1}, t_y^{-1})$，则全章统一的**归一化图像特征运动学方程**为：
$$
\dot{\mathbf{s}} = J_{\text{fov}}(\mathbf{s}, Z)\,(\mathbf{u} + \bar{\mathbf{d}}_b), \qquad J_{\text{fov}}(\mathbf{s}, Z) = S_{\text{fov}}\,L_s(x, y, Z)\,M_{c \leftarrow b} \in \mathbb{R}^{2\times 4}. \tag{1}
$$
对三维静止特征点 $\mathbf{P}_c = [X, Y, Z]^\top$，刚体相对运动 $\dot{\mathbf{P}}_c = -\mathbf{v}_c - \boldsymbol{\omega}_c \times \mathbf{P}_c$ 的第三分量给出精确深度演化：
$$
\dot{Z} = -v_{c,z} + \omega_{c,y} X - \omega_{c,x} Y + \delta_{Z,\text{surf}}
= -\bar{\mathbf{n}}_{\text{opt}}^\top (\mathbf{u} + \bar{\mathbf{d}}_b) + \underbrace{Z\,c_x t_x \cos p\;\omega_z + \delta_{Z,\text{surf}}}_{\triangleq\,\delta_Z}, \tag{2}
$$
其中 $\bar{\mathbf{n}}_{\text{opt}} = [\mathbf{n}_{\text{opt}}^\top, 0]^\top \in \mathbb{R}^4$，$\delta_{Z,\text{surf}}$ 为目标表面局部倾角与对应点微漂移引起的深度残差。在线预测与控制中采用平移主导的简化深度模型 $\dot{Z} \approx -\bar{\mathbf{n}}_{\text{opt}}^\top(\mathbf{u} + \bar{\mathbf{d}}_b)$，并将偏航-深度耦合项 $Z c_x t_x \cos p\,\omega_z$ 显式并入总深度残差 $\delta_Z$（在居中段 $|c_x| \ll 1$ 时为小量，且在紧集上满足显式上界 $|\delta_Z| \le Z_{\max}|c_x|t_x\cos p\,\omega_{\max} + \bar{\delta}_{Z,\text{surf}} \triangleq \bar{\delta}_Z$）。

### 1.3 基本工程物理假设

- **假设 1（风扰及变化率有界）**：外部未知风扰等效速度满足 $\|\mathbf{d}_{\text{ned}}(t)\| \le \bar{d}$ 且 $\|\dot{\mathbf{d}}_{\text{ned}}(t)\| \le \bar{\Delta}_d$。
- **假设 2（感知延迟有界且时基一致）**：单帧采图到控制更新的总延迟满足 $0 \le \tau_k \le \bar{\tau}$（CUDA 15 Hz 实测 $\tau_k \approx 0.08\text{–}0.15\text{ s}$，离线压测覆盖至 $0.50\text{ s}$），且仿真与主机单调时钟速率近似一致（无显著漂移）。
- **假设 3（视觉对应残差有界）**：经一致性门控过滤异常野值后，被接受帧的局部视觉特征测量误差满足 $\|\mathbf{s}_{\text{meas}}(t_{\text{img}}) - \mathbf{s}(t_{\text{img}})\| \le \bar{\epsilon}_m$，深度残差满足 $|\delta_Z| \le \bar{\delta}_Z$。
- **假设 4（紧致局部观测域光滑性）**：在工作紧集 $\Omega = [-1,1]^2 \times [Z_{\min}^{\text{safe}}, Z_{\max}]$（$Z_{\min}^{\text{safe}} > 0$）上，$J_{\text{fov}}(\mathbf{s}, Z)$ 无穷次可微且全局 Lipschitz，存在常数 $M_J, L_J > 0$ 使 $\|J_{\text{fov}}\| \le M_J$ 且 $\|J_{\text{fov}}(\mathbf{s}_1, Z_1) - J_{\text{fov}}(\mathbf{s}_2, Z_2)\| \le L_J \|(\mathbf{s}_1 - \mathbf{s}_2, Z_1 - Z_2)\|$。

---

## 2. 支柱 1：斜视有效观测域与轴解耦区域感知 `FOV-CBF-QP`

### 2.1 斜视近端透视缩短（局部近似模型）与有效观测域 $\mathcal{D}_{\text{obs}}$

对于在阶段切换参考深度 $Z_0$ 处归一化相对框宽/框高为 $(p_w, p_h)$ 的指定受损区域，定义区域角尺度常数 $\kappa_x = p_w Z_0,\; \kappa_y = p_h Z_0$（在归一化坐标 $[-1, 1]$ 下，$p_w, p_h$ 即对应区域半宽与半高）。当相机以俯角 $p = |\theta_{\text{cam}}| \in (0, 70^\circ]$ 斜视观测竖直立面（如塔台立面、高墙）时，区域上缘的物理半高 $H \approx \kappa_y t_y / \cos p$ 在光轴方向上的投影使其比区域中心更靠近相机，给出局部透视近端缩短近似量（为避免极大俯角下正切发散，代码对 $\tan p$ 施加饱和截断 $\tau_p = \min(\tan p, 1.2)$，约 $50.2^\circ$ 以上生效）：
$$
\Delta Z_y = w_{\text{vert}}\,\kappa_y\,t_y\,\min(\tan p,\; 1.2), \tag{3}
$$
其中 $w_{\text{vert}} \in [0, 1]$ 为**基于阶段切换帧 RGB-D 深度梯度的距离无关竖直立面权重**。在区域上下半区采样中位深度 $(Z_{\text{top}}, Z_{\text{bot}})$，记上下采样中心归一化纵向间隔为 $\Delta y_{\text{sep}} > 0$，理想竖直墙面的理论深度差为 $\Delta Z_{\text{wall}} = \max(0.35,\; \Delta y_{\text{sep}} Z_c t_y \min(\tan p, 1.2))$，则在线辨识权重定义为：
$$
w_{\text{vert}} = \operatorname{clip}\!\left(\frac{(Z_{\text{bot}} - Z_{\text{top}}) - \delta_{\text{noise}}}{\Delta Z_{\text{wall}}},\; 0,\; 1\right), \qquad \delta_{\text{noise}} = 0.08\text{ m}. \tag{4}
$$
该归一化使同一竖直墙面在近/中/远距离下均稳定趋近 $1$，平躺于地面的机翼/甲板满足 $Z_{\text{top}} \ge Z_{\text{bot}}$（$w_{\text{vert}} = 0$），斜坡屋顶平滑落于 $(0, 1)$ 之间。

由此给出局部透视近似下的水平/垂直预测归一化半跨度（定义于正分母区 $Z > \Delta Z_y$）：
$$
\rho_x(Z) = \frac{\kappa_x}{Z}, \qquad \rho_y(Z) = \frac{\kappa_y}{Z - \Delta Z_y}. \tag{5}
$$
> **近似边界说明**：式 (3)–(5) 刻画小/中视场偏移下的局部中心透视缩放，未显式计入竖直立面上缘横向微扩张与非对称投影高阶项；该模型误差记为有界建模残差 $\bar{\delta}_{\text{persp}}$，由画幅边界阈值 $c_{\max} < 1$ 预留的安全留白吸收。

**定义 1（有效观测域 $\mathcal{D}_{\text{obs}}$）** 给定区域边界阈值 $(c_{\max,x}, c_{\max,y}) \in (0, 1)^2$、区域包络系数 $\eta \in (0, 1]$、最小分辨占比 $\rho_{\min} > 0$ 与最小物理安全深度 $Z_{\min}^{\text{safe}} > 0$，指定区域的**有效观测域**定义为（严格要求 $Z > \Delta Z_y$ 以避免负分母伪可行）：
$$
\mathcal{D}_{\text{obs}} \triangleq \left\{ (\mathbf{s}, Z) \in [-1,1]^2 \times (\Delta Z_y, +\infty) \;\middle|\;
\begin{aligned}
&|c_x| + \eta\,\rho_x(Z) \le c_{\max,x},\;\; |c_y| + \eta\,\rho_y(Z) \le c_{\max,y}, \\
&\max(\rho_x(Z), \rho_y(Z)) \ge \rho_{\min},\;\; Z \ge Z_{\min}^{\text{safe}}
\end{aligned}
\right\}. \tag{6}
$$

**命题 1（$\mathcal{D}_{\text{obs}}$ 的非空性与稳态紧缩最小停距）** 设闭环稳态居中误差满足 $\|\mathbf{s}\|_\infty \le \bar{e}_s < \min(c_{\max,x}, c_{\max,y})$。令
$$
Z_{\min}^{\text{frame}}(\bar{e}_s) = \max\!\left( \frac{\eta\,\kappa_x}{c_{\max,x} - \bar{e}_s},\;\; \frac{\eta\,\kappa_y}{c_{\max,y} - \bar{e}_s} + \Delta Z_y \right), \qquad
Z_{\min}^{\text{eff}} = \max\!\big(Z_{\min}^{\text{safe}},\; Z_{\min}^{\text{frame}}(\bar{e}_s)\big), \tag{7}
$$
$$
Z_{\max}^{\text{res}} = \max\!\left(\frac{\kappa_x}{\rho_{\min}},\;\; \frac{\kappa_y}{\rho_{\min}} + \Delta Z_y\right). \tag{8}
$$
则 $\mathcal{D}_{\text{obs}}$ 非空的必要条件为 $Z_{\min}^{\text{eff}}(0) \le Z_{\max}^{\text{res}}$；若 $Z_{\min}^{\text{eff}}(\bar{e}_s) \le Z_{\max}^{\text{res}}$，则对任意满足 $Z \in [Z_{\min}^{\text{eff}}(\bar{e}_s), Z_{\max}^{\text{res}}]$ 且 $\|\mathbf{s}\|_\infty \le \bar{e}_s$ 的终端状态，必有 $Z > \Delta Z_y$ 且 $(\mathbf{s}, Z) \in \mathcal{D}_{\text{obs}}$。当 $Z_{\min}^{\text{eff}}(0) > Z_{\max}^{\text{res}}$ 时，代码通过 `raw_depth_bounds_m()` 与 `domain_empty=True` 显式上报空域而非掩盖。

*证明*：由 $\eta > 0, c_{\max,y} - \bar{e}_s > 0$ 及 $Z \ge Z_{\min}^{\text{frame}}(\bar{e}_s)$ 自动保证 $Z > \Delta Z_y$（当 $\kappa_y > 0$），且 $\eta\kappa_x/Z \le c_{\max,x} - \bar{e}_s$、$\eta\kappa_y/(Z-\Delta Z_y) \le c_{\max,y} - \bar{e}_s$，叠加 $\|\mathbf{s}\|_\infty \le \bar{e}_s$ 即满足入画约束；由 $Z \le Z_{\max}^{\text{res}}$ 至少有一轴满足 $\rho_i(Z) \ge \rho_{\min}$；结合 $Z \ge Z_{\min}^{\text{safe}}$ 即证。$\square$

### 2.2 停距受限下的集合相容性投影

实际工程中，推荐停距一方面受最大停距上限 $Z_{\text{cap}}$ 截断（例如超高塔台理论无裁边距 $>40\text{ m}$ 时截断在 $13.5\text{ m}$），另一方面在 `stop_fill_limit` 下允许适度紧凑填满画幅。若在 $Z = Z_{\text{stop}}$ 处原始角尺度 $\boldsymbol{\kappa}$ 使 $\eta \rho_i(Z_{\text{stop}}) > c_{\max,i} - \delta_c$，固定该停距处上下或左右两条区域障碍将缺乏足够居中空间，甚至出现 $\{h_y^+ \ge 0\} \cap \{h_y^- \ge 0\} = \varnothing$ 的静态几何冲突，从而在停距保持阶段诱发持续松弛激活与沿 $-\mathbf{n}_{\text{opt}}$ 方向的倒推振荡。

**引理 1（固定立面权重下的停距相容性投影）** 给定冻结的有效立面权重 $w_{\text{vert}}^{\text{eff}} \in [0, 1]$（令常数 $\gamma_y = w_{\text{vert}}^{\text{eff}}\,t_y \min(\tan p, 1.2)$ 在投影前后保持不变）、目标停距 $Z_{\text{stop}} > 0$ 与期望居中裕度 $\delta_c \in (0, \min(c_{\max,x}, c_{\max,y}))$，定义相容性投影 $\tilde{\boldsymbol{\kappa}} = \Pi_{\text{compat}}(\boldsymbol{\kappa}, Z_{\text{stop}}, \delta_c)$（对应 `cbf_consistent_kappa`）：
$$
\tilde{\kappa}_x = \min\!\left(\kappa_x,\; \frac{(c_{\max,x} - \delta_c) Z_{\text{stop}}}{\eta}\right), \qquad
\tilde{\kappa}_y = \min\!\left(\kappa_y,\; \frac{(c_{\max,y} - \delta_c) Z_{\text{stop}}}{\eta + (c_{\max,y} - \delta_c)\,\gamma_y}\right). \tag{9}
$$
记投影后的控制保护包络集合为 $\tilde{\mathcal{C}}_{\text{reg}}(Z) = \{\mathbf{s} : \tilde{h}_x^{\pm}(\mathbf{s}, Z) \ge 0,\; \tilde{h}_y^{\pm}(\mathbf{s}, Z) \ge 0\}$（其中 $\tilde{\Delta Z}_y = \gamma_y \tilde{\kappa}_y$）。则在 $Z = Z_{\text{stop}}$ 处恒有 $Z_{\text{stop}} > \tilde{\Delta Z}_y$，且 $\tilde{\mathcal{C}}_{\text{reg}}(Z_{\text{stop}})$ 非空并**包含闭方块 $[-\delta_c, \delta_c]^2$**（当两轴均触及截断上界时恰等于该方块）。

*证明*：由于 $\eta > 0$ 且 $c_{\max,y} - \delta_c > 0$，由 (9) 得 $\tilde{\Delta Z}_y = \gamma_y \tilde{\kappa}_y \le \frac{(c_{\max,y}-\delta_c)\gamma_y}{\eta + (c_{\max,y}-\delta_c)\gamma_y} Z_{\text{stop}} < Z_{\text{stop}}$，且等价地 $\eta \tilde{\kappa}_y / (Z_{\text{stop}} - \tilde{\Delta Z}_y) \le c_{\max,y} - \delta_c$；同理 $\eta \tilde{\kappa}_x / Z_{\text{stop}} \le c_{\max,x} - \delta_c$。因此对任意 $\|\mathbf{s}\|_\infty \le \delta_c$ 均有 $\tilde{h}_x^{\pm}(\mathbf{s}, Z_{\text{stop}}) \ge 0$ 与 $\tilde{h}_y^{\pm}(\mathbf{s}, Z_{\text{stop}}) \ge 0$。$\square$

> **工程口径区分**：需明确区分**原始区域域 $\mathcal{D}_{\text{obs}}(\boldsymbol{\kappa})$**与**投影控制包络 $\tilde{\mathcal{C}}_{\text{reg}}(\tilde{\boldsymbol{\kappa}})$**——仅当未发生截断（$\tilde{\boldsymbol{\kappa}} = \boldsymbol{\kappa}$）时二者重合；当目标因 $Z_{\text{cap}}$ 截断而触发 $\tilde{\kappa}_i < \kappa_i$ 时，控制器保护的是停距处最大可行子包络 $\tilde{\mathcal{C}}_{\text{reg}}$，系统同时独立评估并上报原始域 $\mathcal{D}_{\text{obs}}$ 的真实入画状态。

### 2.3 轴解耦区域感知 `FOV-CBF-QP` 与条件前向安全界

采用冻结的 $\tilde{\boldsymbol{\kappa}}$ 与 $w_{\text{vert}}^{\text{eff}}$，在未触发数值分母保护分支（$Z - \tilde{\Delta Z}_y > \max(0.35 Z, 0.8)$）的区域内，定义四条区域边界控制障碍函数：
$$
\tilde{h}_x^{\pm}(\mathbf{s}, Z) = c_{\max,x} \mp c_x - \eta\,\frac{\tilde{\kappa}_x}{Z}, \qquad
\tilde{h}_y^{\pm}(\mathbf{s}, Z) = c_{\max,y} \mp c_y - \eta\,\frac{\tilde{\kappa}_y}{Z - \tilde{\Delta Z}_y}. \tag{10}
$$
沿精确动力学 (1)–(2) 求时间导数：
$$
\dot{\tilde{h}}_x^{\pm} = \left(\mp \mathbf{j}_x^\top - \mathbf{g}_{dx}^\top\right)(\mathbf{u} + \bar{\mathbf{d}}_b) + \frac{\eta\tilde{\kappa}_x}{Z^2}\,\delta_Z, \qquad
\mathbf{g}_{dx}^\top = \frac{\eta\tilde{\kappa}_x}{Z^2}\,\bar{\mathbf{n}}_{\text{opt}}^\top,
$$
$$
\dot{\tilde{h}}_y^{\pm} = \left(\mp \mathbf{j}_y^\top - \mathbf{g}_{dy}^\top\right)(\mathbf{u} + \bar{\mathbf{d}}_b) + \frac{\eta\tilde{\kappa}_y}{(Z - \tilde{\Delta Z}_y)^2}\,\delta_Z, \qquad
\mathbf{g}_{dy}^\top = \frac{\eta\tilde{\kappa}_y}{(Z - \tilde{\Delta Z}_y)^2}\,\bar{\mathbf{n}}_{\text{opt}}^\top. \tag{11}
$$

**斜视偏航-纵向交叉耦合病态分析**：由 (1) 展开 $J_{\text{fov}}$ 第 2 行第 4 列，结合 $R_{c\leftarrow b}\mathbf{e}_3 = [0, \cos p, \sin p]^\top$ 及 $L_s$ 第二行旋转部分 $[1+y^2,\, -xy,\, -x]$，精确得：
$$
J_{\text{fov}, 24}(\mathbf{s}, Z) = \frac{\partial \dot{c}_y}{\partial \omega_z}
= \frac{1}{t_y}\big(-xy\cos p - x\sin p\big)
= -\frac{t_x}{t_y}\,c_x\big(c_y t_y \cos p + \sin p\big). \tag{12}
$$
（上式经三维静态点刚体投影中心差分独立验证，与代码最大误差 $< 10^{-10}$。）在典型斜视俯角 $p \ge 30^\circ$ 且 $16:9$ 相机（$t_y \approx 0.5625$）下，全视场内恒有 $c_y t_y \cos p + \sin p \ge \sin 30^\circ - 0.5625 \cos 30^\circ > 0.012 > 0$（对 $p = 45^\circ$ 恒 $\ge 0.309 > 0$）。因此在居中平衡线 $c_x = 0$ 处 $J_{\text{fov},24}$ **严格过零且两侧异号**。若将其保留在高松弛罚权（$w_{\xi,\text{fov}} \gg w_{\omega_z}$）的竖直障碍约束 $\tilde{h}_y^{\pm}$ 中，一旦 $\tilde{h}_y^{\pm}$ 收紧，QP 会强行抢占偏航通道打至 $\pm \omega_{\max}$ 以缩减微小松弛，随即把 $c_x$ 甩过零点并翻转 $J_{\text{fov},24}$ 符号，诱发寄生偏航极限环抖振。

为此采用**轴解耦竖直区域障碍梯度**：令 $\mathbf{j}_{y,\text{tr}}^\top = [J_{\text{fov},21},\, J_{\text{fov},22},\, J_{\text{fov},23},\, 0]$，构造带风扰前馈补偿的凸二次规划 `DOB-CBF-QP`：
$$
\min_{\mathbf{u} \in \mathcal{U}_k,\; \xi_{\text{fov}}, \xi_{\text{obs}} \ge 0}\;\;
\frac{1}{2}(\mathbf{u} - \mathbf{u}_{\text{nom}}^{\text{comp}})^\top H_u (\mathbf{u} - \mathbf{u}_{\text{nom}}^{\text{comp}})
+ \frac{1}{2} w_{\xi,\text{fov}} \xi_{\text{fov}}^2 + \frac{1}{2} w_{\xi,\text{obs}} \xi_{\text{obs}}^2 \tag{13}
$$
约束于：
$$
\begin{aligned}
(\pm \mathbf{j}_x^\top + \mathbf{g}_{dx}^\top)(\mathbf{u} + \bar{\hat{\mathbf{d}}}_b) - \xi_{\text{fov}} &\le \alpha_{\text{fov}}\,\tilde{h}_x^{\pm}(\hat{\mathbf{s}}, \hat{Z}), \\
(\pm \mathbf{j}_{y,\text{tr}}^\top + \mathbf{g}_{dy}^\top)(\mathbf{u} + \bar{\hat{\mathbf{d}}}_b) - \xi_{\text{fov}} &\le \alpha_{\text{fov}}\,\tilde{h}_y^{\pm}(\hat{\mathbf{s}}, \hat{Z}), \\
\mathbf{n}_i^\top(\mathbf{v}_b + \hat{\mathbf{d}}_b) - \xi_{\text{obs}} &\le \alpha_{\text{obs}}\,(d_i - r_{\text{safe}}), \quad i = 1,\dots,m, \\
v_d + \hat{d}_d - \xi_{\text{obs}} &\le \alpha_{\text{alt}}\,(z_{\text{alt}} - z_{\min}).
\end{aligned} \tag{14}
$$
注：后处理地速球形限幅仅在检验修改后指令仍满足全部不等式 (14) 时方予采纳，避免后处理破坏已求解的 CBF 约束。

**定理 1（严格凸性与投影包络的条件输入-状态安全 ISSf 界）** 设权重矩阵 $H_u \succ 0$ 且 $w_{\xi,\text{fov}}, w_{\xi,\text{obs}} > 0$。则：
1. 对任意非空执行盒 $\mathcal{U}_k$，当松弛变量无上界（$\xi_{\text{fov}}, \xi_{\text{obs}} \ge 0$）时，问题 (13)–(14) 为**恒可行严格凸二次规划**，具有唯一全局最优解。（当采用默认有限松弛上界 $\xi \le 10$ 时，仅在约束违反量低于该上界时保证严格可行，越界时求解器标记 `feasible=False`。）
2. 在未触发分母裁剪分支、且连续等效闭环满足不等式 (14) 且松弛项与各项残差有界时，记总等效边界扰动上界为
   $$
   \bar{\nu}_h = \sup_{t} \Big(\|A_h(\hat{\mathbf{s}}, \hat{Z})\|\,\|\tilde{\mathbf{d}}_b\| + |J_{\text{fov},24}\,\omega_z| + \|\Delta A_h\|\,\|\mathbf{u}_{\text{eff}}\| + \alpha_{\text{fov}}|\tilde{h}(\mathbf{s}, Z) - \tilde{h}(\hat{\mathbf{s}}, \hat{Z})| + |\Delta_{h,Z}| + \xi_{\text{fov}} + \bar{\delta}_{\text{zoh}}\Big),
   $$
   其中 $\Delta A_h$ 为估计状态与真实状态间的雅可比/深度梯度偏差，$\Delta_{h,Z}$ 为式 (11) 中含偏航深度耦合的 $\delta_Z$ 项，$\bar{\delta}_{\text{zoh}}$ 为零阶保持采样与执行滞后误差。则四条投影区域障碍函数满足精确指数比较下界：
   $$
   \tilde{h}_i(\mathbf{s}(t), Z(t)) \ge e^{-\alpha_{\text{fov}} t}\,\tilde{h}_i(\mathbf{s}(0), Z(0)) - \frac{\bar{\nu}_h}{\alpha_{\text{fov}}}\big(1 - e^{-\alpha_{\text{fov}} t}\big) \ge \min\!\left(\tilde{h}_i(0),\; -\frac{\bar{\nu}_h}{\alpha_{\text{fov}}}\right). \tag{15}
   $$
   特别地，仅当未触发相容性截断（$\tilde{\boldsymbol{\kappa}} = \boldsymbol{\kappa}$）、$\eta = 1$、初始满足 $\tilde{h}_i(0) \ge 0$、且画幅留白 $1 - c_{\max} \ge \bar{\nu}_h / \alpha_{\text{fov}} + \bar{\delta}_{\text{persp}}$ 时，可保证真实物理目标四角点不裁边。

*证明*：目标函数 Hessian 为 $\operatorname{diag}(H_u, w_{\xi,\text{fov}}, w_{\xi,\text{obs}}) \succ 0$，约束 (14) 对决策变量仿射线性；无松弛上界时取任意 $\mathbf{u} \in \mathcal{U}_k$ 与足够大的 $\xi_{\text{fov}}, \xi_{\text{obs}}$ 即构成可行点，故解存在且唯一。将 $\mathbf{d}_b = \hat{\mathbf{d}}_b + \tilde{\mathbf{d}}_b$、估计与真实状态差以及轴解耦余项代回 (11) 与 (14)，可得微分不等式 $\dot{\tilde{h}}_i \ge -\alpha_{\text{fov}} \tilde{h}_i - \bar{\nu}_h$。两端乘积分因子 $e^{\alpha_{\text{fov}} t}$ 并在 $[0, t]$ 积分即精确得 (15)。$\square$

---

## 3. 支柱 2：外部风扰 `DOB` 与基于 $J_{\text{fov}}$ 的视觉延迟补偿

### 3.1 自适应速度扰动观测器（`DOB`）误差界

考虑一阶执行动力学 $\hat{\mathbf{v}}_k^{\text{pred}} = (1 - a_p)\hat{\mathbf{v}}_{k-1}^{\text{pred}} + a_p R_{\text{yaw}}(\psi_{k-1})\mathbf{v}_{b,k-1}^{\text{cmd}}$（$a_p = \Delta t / (\tau_p + \Delta t)$）。代码中为抑制视觉高度通道垂向噪声，对垂向残差施加阻尼衰减 $D = \operatorname{diag}(1, 1, 0.25)$，离散风扰更新律为：
$$
\hat{\mathbf{d}}_{\text{ned},k} = (1 - \beta_k)\hat{\mathbf{d}}_{\text{ned},k-1} + \beta_k\,\operatorname{clip}\!\big(D(\mathbf{v}_{\text{meas},k} - \hat{\mathbf{v}}_k^{\text{pred}})\big), \qquad \beta_k \in [\beta_{\min}, \beta_{\max}] \subset (0, 1). \tag{16}
$$

**引理 2（水平 `DOB` 指数有界性与垂向衰减偏置）** 在假设 1（水平风扰变化率 $\|\dot{\mathbf{d}}_{xy}\| \le \bar{\Delta}_{d,xy}$）、未触发幅值截断、采样间隔有效 $\Delta t_k \le \Delta t_{\max}$ 且测速与执行预测总误差 $\|\mathbf{w}_{v,k}\| \le \bar{w}_v$ 条件下：
1. **水平通道**（$\tilde{\mathbf{d}}_{xy,k} = \mathbf{d}_{xy,k} - \hat{\mathbf{d}}_{xy,k}$）满足指数收敛有界：
   $$
   \|\tilde{\mathbf{d}}_{xy,k}\| \le (1 - \beta_{\min})^k \|\tilde{\mathbf{d}}_{xy,0}\| + \frac{\bar{\Delta}_{d,xy}\,\Delta t_{\max}}{\beta_{\min}} + \frac{\beta_{\max}}{\beta_{\min}}\,\bar{w}_v. \tag{17a}
   $$
2. **垂向通道**因阻尼系数 $d_v = 0.25$ 实际跟踪 $0.25 d_z$，其误差包含显式稳态衰减偏置 $(1 - d_v)|d_z|$：
   $$
   |\tilde{d}_{z,k}| \le (1 - \beta_{\min})^k |\tilde{d}_{z,0}| + (1 - d_v)\,\sup_{j\le k}|d_{z,j}| + \frac{\bar{\Delta}_{d,z}\,\Delta t_{\max}}{\beta_{\min}} + \frac{\beta_{\max}}{\beta_{\min}}\,\bar{w}_v. \tag{17b}
   $$

*证明*：将 $\mathbf{v}_{\text{meas},k} - \hat{\mathbf{v}}_k^{\text{pred}} = \mathbf{d}_{\text{ned},k} + \mathbf{w}_{v,k}$ 代入 (16) 得 $\tilde{\mathbf{d}}_k = (1 - \beta_k)\tilde{\mathbf{d}}_{k-1} + (1 - \beta_k)(\mathbf{d}_k - \mathbf{d}_{k-1}) + \beta_k(I - D)\mathbf{d}_k - \beta_k D \mathbf{w}_{v,k}$。分别对水平分量（$(I-D)_{xy}=0$）和垂向分量（$(I-D)_{zz}=0.75$）取范数并按几何级数求和即得 (17a)–(17b)。$\square$

### 3.2 同时间戳一致性门控与基于 $J_{\text{fov}}$ 的 RK2 延迟前向补偿

时刻 $t_k$ 到达的视觉匹配结果对应图像采集时刻 $t_{\text{img}} = t_k - \tau_k$。为防止乱序旧帧污染新状态，若 $t_{\text{img}} < t_{\text{base}} - 10^{-5}\text{ s}$ 则直接拒收；同时严格区分“接受的真实视觉-深度测量（用于阶段切换、搜索锚点更新与停距确认）”与“短时运动学预测保持（仅用于维持控制连续性）”。

在有效有序到达帧上，估计器维护近期运动历史队列 $\mathcal{H}_k = \{(\hat{\mathbf{u}}_{\text{eff},j},\, \Delta t_j,\, [t_j, t_{j+1}])\}$ 并执行三步：

1. **同时间戳对齐预测**：从上一基准 $(\tilde{\mathbf{s}}_{k-1}, \tilde{Z}_{k-1})$（时刻 $t_{\text{base}}$）沿 $\mathcal{H}_k$ 积分至 $t_{\text{img}}$，得预测特征 $\mathbf{s}_{\text{pred}}(t_{\text{img}})$（若此前无深度基准则不对新深度做回溯重复传播，直接在 $t_{\text{img}}$ 初始化）；
2. **新息计算与 Huber / 硬拒收 / 高置信豁免门控**：计算新息 $\mathbf{r}_k = \mathbf{s}_{\text{meas}}(t_{\text{img}}) - \mathbf{s}_{\text{pred}}(t_{\text{img}})$。当 $\|\mathbf{r}_k\| > \gamma_{\text{hard}}$、连续拒收次数 $< N_{\text{deadlock}}$ 且匹配置信峰值 $< p_{\text{override}}$ 时，判为野值（$\lambda_k = 0$，保持预测并标记 `outlier_rejected=True`）；否则按 Huber 自适应权重融合：
   $$
   \tilde{\mathbf{s}}(t_{\text{img}}) = \mathbf{s}_{\text{pred}}(t_{\text{img}}) + \lambda_k\,\mathbf{r}_k, \qquad
   \lambda_k = \lambda_0 \min\!\left(1,\; \frac{\gamma_{\text{huber}}}{\max(\|\mathbf{r}_k\|, 10^{-6})}\right). \tag{18}
   $$
   于是融合后窗口起点图像误差满足 $\|e_s^+\| \le (1 - \lambda_k)\|e_s^-\| + \lambda_k \bar{\epsilon}_m \triangleq E_{s,0}$，记窗口起点深度误差为 $|\tilde{Z}(t_{\text{img}})| \le E_{Z,0}$。
3. **基于 $J_{\text{fov}}$ 的 RK2 前向延迟传播**：将 $(\tilde{\mathbf{s}}(t_{\text{img}}), \tilde{Z}(t_{\text{img}}))$ 沿 $[t_{\text{img}}, t_k]$ 窗口内各片段 $(\hat{\mathbf{u}}_{\text{eff},j}, \Delta t_j)$ 以二阶中点法前向推进至当前时刻 $t_k$（深度全程施加正下界保护 $\ge 0.5\text{ m}$）：
   $$
   \begin{aligned}
   \mathbf{s}_{j+\frac{1}{2}} &= \mathbf{s}_j + \frac{1}{2}\Delta t_j\,J_{\text{fov}}(\mathbf{s}_j, Z_j)\,\hat{\mathbf{u}}_{\text{eff},j}, \qquad
   Z_{j+\frac{1}{2}} = \max\!\big(0.5,\; Z_j - \frac{1}{2}\Delta t_j\,\bar{\mathbf{n}}_{\text{opt}}^\top \hat{\mathbf{u}}_{\text{eff},j}\big), \\
   \mathbf{s}_{j+1} &= \mathbf{s}_j + \Delta t_j\,J_{\text{fov}}(\mathbf{s}_{j+\frac{1}{2}}, Z_{j+\frac{1}{2}})\,\hat{\mathbf{u}}_{\text{eff},j}, \qquad
   Z_{j+1} = \max\!\big(0.5,\; Z_j - \Delta t_j\,\bar{\mathbf{n}}_{\text{opt}}^\top \hat{\mathbf{u}}_{\text{eff},j}\big).
   \end{aligned} \tag{19}
   $$

**引理 3（完整运动历史下 RK2 延迟前向补偿误差界）** 在假设 1–4 下，假设延迟窗口 $[t_{\text{img}}, t_k]$ 被有序运动队列完整覆盖、各片段内等效速度分段 $C^2$ 光滑（步长上限 $h_{\max}$）、未触及输出裁剪边界，记等效速度总预测误差（含 `DOB` 误差与执行器动态滞后）上界为 $\bar{e}_u = \sup_{[t_{\text{img}}, t_k]}\|\mathbf{u}_{\text{eff}} - \hat{\mathbf{u}}_{\text{eff}}\|$、有效速度上界 $\bar{u} = \sup\|\mathbf{u}_{\text{eff}}\|$、$a = L_J \bar{u}$。则：
1. **无延迟补偿（裸用延迟观测）**的误差为 $\|\mathbf{s}(t_k) - \mathbf{s}_{\text{meas}}(t_{\text{img}})\| = O(\tau_k M_J \bar{u} + \bar{\epsilon}_m)$，随延迟与机动速度线性放大；
2. **采用式 (19) 补偿后**，存在仅依赖 $\Omega$ 上向量场三阶导数界的常数 $C_{\text{RK}} > 0$，使深度与图像估计误差满足：
   $$
   |\tilde{Z}(t_k)| \le E_{Z,0} + \tau_k(\bar{e}_u + \bar{\delta}_Z), \tag{20a}
   $$
   $$
   \|\tilde{\mathbf{s}}(t_k)\| \le e^{a \tau_k}\!\left[ E_{s,0} + \tau_k M_J \bar{e}_u + a\tau_k E_{Z,0} + \frac{a\tau_k^2}{2}(\bar{e}_u + \bar{\delta}_Z) + C_{\text{RK}}\,\tau_k\,h_{\max}^2 \right]. \tag{20b}
   $$

*证明*：对真实深度 (2) 与传播深度做差并积分直接得 $|\tilde{Z}(t)| \le E_{Z,0} + (t - t_{\text{img}})(\bar{e}_u + \bar{\delta}_Z)$，令 $t = t_k$ 即得 (20a)。对真实与传播图像动力学做差：
$$
\|\dot{\mathbf{s}} - \dot{\hat{\mathbf{s}}}\|
\le L_J \bar{u}\,\big(\|\tilde{\mathbf{s}}\| + |\tilde{Z}|\big) + M_J \bar{e}_u.
$$
将 $|\tilde{Z}(t)|$ 上界代入，叠加二阶中点法在各分段 $C^2$ 光滑子区间上的局部截断误差 $O(h_j^3)$ 累积项 $C_{\text{RK}}\tau_k h_{\max}^2$，对 $[t_{\text{img}}, t_k]$ 应用 Gronwall 不等式并积分 $\int_0^{\tau_k} a(E_{Z,0} + t(\bar{e}_u + \bar{\delta}_Z))dt = a\tau_k E_{Z,0} + \frac{a\tau_k^2}{2}(\bar{e}_u + \bar{\delta}_Z)$ 即证得 (20b)。在运动历史完整且 $\bar{e}_u, E_{Z,0}$ 较小时，延迟引入的一阶主项 $O(\tau_k M_J \bar{u})$ 被显著消去。$\square$

---

## 4. 闭环局部输入-状态实际稳定性（Local ISpS）分析

本节对有效观测域内部（满足 $Z \ge Z_{\min}^{\text{safe}}$、无执行饱和、且 `CBF-QP` 约束严格非激活 $\Delta\mathbf{u}_{\text{cbf}} = \mathbf{0}$）的参考连续时间闭环视觉伺服系统给出**局部输入-状态实际稳定性（Local ISpS）**分析，并将实际工程中分阶段比例控制律（含 `allow_climb` / 停距锁存 / 速度衰减等实现细节）与理想参考 IBVS 律的偏差显式建模为有界标称控制残差 $\mathbf{r}_u(t)$（$\|\mathbf{r}_u\| \le \bar{\Delta}_u$）。

定义图像居中误差 $\mathbf{e}_s = \mathbf{s} \in \mathbb{R}^2$ 与停距误差 $e_Z = Z - Z_{\text{stop}} \in \mathbb{R}$。理想参考标称 IBVS 律满足：
$$
J_{\text{fov}}(\hat{\mathbf{s}}, \hat{Z})\,\mathbf{u}_{\text{ref}} = -K_s\,\hat{\mathbf{s}}, \qquad
-\bar{\mathbf{n}}_{\text{opt}}^\top \mathbf{u}_{\text{ref}} = -k_Z\,(\hat{Z} - Z_{\text{stop}}), \tag{21}
$$
实际标称控制记为 $\mathbf{u}_{\text{nom}} = \mathbf{u}_{\text{ref}} + \mathbf{r}_u$，其中 $K_s = \operatorname{diag}(k_x, k_y) \succ 0$、$k_Z > 0$。采用连续等效 `DOB` 动力学 $\dot{\hat{\mathbf{d}}}_{\text{ned}} = \beta_c(\mathbf{d}_{\text{ned}} - \hat{\mathbf{d}}_{\text{ned}}) + \mathbf{w}_d$（理想无偏水平模型下精确指数等效增益 $\beta_c = -\frac{\ln(1-\beta_{\min})}{\Delta t} > 0$，垂向阻尼偏置与测速噪声统一并入有界扰动 $\mathbf{w}_d$，$\|\mathbf{w}_d\| \le \bar{w}_d$），由 $\tilde{\mathbf{d}} = \mathbf{d}_{\text{ned}} - \hat{\mathbf{d}}_{\text{ned}}$ 得精确误差方程：
$$
\dot{\tilde{\mathbf{d}}} = \dot{\mathbf{d}}_{\text{ned}} - \beta_c\,\tilde{\mathbf{d}} - \mathbf{w}_d. \tag{22}
$$

**定理 2（参考闭环系统的局部输入-状态实际稳定性 Local ISpS）** 在假设 1–4、紧致局部观测域 $\Omega$ 内无执行饱和且 `CBF-QP` 非激活（作为独立局部可行假设）条件下，设估计误差满足 $\|\tilde{\mathbf{s}}(t)\| \le \bar{\epsilon}_s$、$|\tilde{Z}(t)| \le \bar{\epsilon}_Z$（由引理 3 给出），且实际标称控制与参考 IBVS 律偏差满足 $\|\mathbf{r}_u(t)\| \le \bar{\Delta}_u$。构造组合李雅普诺夫候选函数
$$
V(\mathbf{e}_s, e_Z, \tilde{\mathbf{d}}) = \frac{1}{2}\|\mathbf{e}_s\|^2 + \frac{w_Z}{2} e_Z^2 + \frac{w_d}{2}\|\tilde{\mathbf{d}}\|^2, \qquad w_Z, w_d > 0. \tag{23}
$$
则存在衰减率 $\sigma > 0$ 及正常数 $\gamma_d, \gamma_s, \gamma_Z, \gamma_{\delta}, \gamma_u > 0$，使得只要状态轨迹保持在 $\Omega$ 内部，便满足：
$$
\dot{V} \le -\sigma V + \gamma_d (\bar{\Delta}_d^2 + \bar{w}_d^2) + \gamma_s \bar{\epsilon}_s^2 + \gamma_Z \bar{\epsilon}_Z^2 + \gamma_\delta \bar{\delta}_Z^2 + \gamma_u \bar{\Delta}_u^2. \tag{24}
$$
特别地，若初始状态与扰动上界满足其不变子水平集完全落于 $\Omega$ 内部，则闭环误差 $(\mathbf{e}_s, e_Z, \tilde{\mathbf{d}})$ 在 $\Omega$ 内**局部一致最终有界（Local ISpS）**，且图像居中稳态误差满足：
$$
\limsup_{t \to \infty} \|\mathbf{e}_s(t)\| \le \bar{e}_s \triangleq \sqrt{\frac{2}{\sigma}\!\left(\gamma_d (\bar{\Delta}_d^2 + \bar{w}_d^2) + \gamma_s \bar{\epsilon}_s^2 + \gamma_Z \bar{\epsilon}_Z^2 + \gamma_\delta \bar{\delta}_Z^2 + \gamma_u \bar{\Delta}_u^2\right)}. \tag{25}
$$

*证明*：将 $\hat{\mathbf{s}} = \mathbf{e}_s - \tilde{\mathbf{s}}$、$\hat{Z} - Z_{\text{stop}} = e_Z - \tilde{Z}$、$\mathbf{u}_{\text{eff}} = \mathbf{u}_{\text{ref}} + \mathbf{r}_u + \bar{\tilde{\mathbf{d}}}_b$ 代入 (1)–(2) 得：
$$
\dot{\mathbf{e}}_s = -K_s \mathbf{e}_s + K_s \tilde{\mathbf{s}} + J_{\text{fov}}(\mathbf{s}, Z)(\bar{\tilde{\mathbf{d}}}_b + \mathbf{r}_u) + \big(J_{\text{fov}}(\mathbf{s}, Z) - J_{\text{fov}}(\hat{\mathbf{s}}, \hat{Z})\big)\mathbf{u}_{\text{ref}},
$$
$$
\dot{e}_Z = -k_Z e_Z + k_Z \tilde{Z} - \bar{\mathbf{n}}_{\text{opt}}^\top (\bar{\tilde{\mathbf{d}}}_b + \mathbf{r}_u) + \delta_Z.
$$
注意由假设 4，$\|(J_{\text{fov}}(\mathbf{s}, Z) - J_{\text{fov}}(\hat{\mathbf{s}}, \hat{Z}))\mathbf{u}_{\text{ref}}\| \le L_J \bar{u}_{\text{ref}}(\|\tilde{\mathbf{s}}\| + |\tilde{Z}|)$ 同时显式依赖 $\bar{\epsilon}_s$ 与 $\bar{\epsilon}_Z$。记 $k_{\min} = \min(k_x, k_y)$，对 $V$ 求导并逐项应用 Young 不等式：
1. 图像通道：$\mathbf{e}_s^\top \dot{\mathbf{e}}_s \le -\frac{k_{\min}}{2}\|\mathbf{e}_s\|^2 + \frac{2 M_J^2}{k_{\min}}\|\tilde{\mathbf{d}}\|^2 + c_{s1}\bar{\epsilon}_s^2 + c_{s2}\bar{\epsilon}_Z^2 + c_{su}\bar{\Delta}_u^2$；
2. 深度通道：$w_Z e_Z \dot{e}_Z \le -\frac{w_Z k_Z}{2} e_Z^2 + \frac{2 w_Z}{k_Z}\|\tilde{\mathbf{d}}\|^2 + c_{Z1}\bar{\epsilon}_Z^2 + c_{Z2}\bar{\delta}_Z^2 + c_{Zu}\bar{\Delta}_u^2$；
3. 扰动观测通道（由式 (22)）：$w_d \tilde{\mathbf{d}}^\top \dot{\tilde{\mathbf{d}}} \le -\frac{w_d \beta_c}{2}\|\tilde{\mathbf{d}}\|^2 + \frac{w_d}{\beta_c}(\bar{\Delta}_d^2 + \bar{w}_d^2)$。

选取充分大的权重 $w_d > \frac{4}{\beta_c}\!\left(\frac{M_J^2}{k_{\min}} + \frac{w_Z}{k_Z}\right)$，令
$$
\sigma = \min\!\left(k_{\min},\; k_Z,\; \beta_c - \frac{4}{w_d}\!\left(\frac{M_J^2}{k_{\min}} + \frac{w_Z}{k_Z}\right)\right) > 0,
$$
即得 (24)。由比较引理可得 $V(t)$ 指数收敛至由右端扰动项决定的有界子水平集，结合 $\|\mathbf{e}_s\|^2 \le 2 V$ 即得 (25)。$\square$

> **设计耦合说明（支柱 1 与支柱 2 的协同关系）**：式 (25) 揭示了定性且定量的工程耦合——支柱 2 通过 `DOB` 压低风扰残差、通过 $J_{\text{fov}}$ 延迟补偿压低 $(\bar{\epsilon}_s, \bar{\epsilon}_Z)$，可直接缩小稳态居中误差上界 $\bar{e}_s$；更小的 $\bar{e}_s$ 允许支柱 1 在式 (7) 与式 (9) 中预留更紧凑的居中容差，从而在不裁边前提下实现更近、更清晰的抵近观测。（注：由于 $\bar{\epsilon}_s$ 自身亦弱依赖 $\bar{e}_u$，严格闭环小增益分析将在后续离散采样系统研究中进一步展开。）

---

## 5. 在线控制算法执行流程与代码映射

| 步骤 | 数学对应 | 代码位置 |
|---|---|---|
| 1. 阶段切换帧距离无关竖直立面辨识与有效观测域构建 | 式 (3)–(8)，命题 1 | [cbf_qp_servo.py](../src/control/cbf_qp_servo.py) `estimate_vertical_facade_weight`、`EffectiveObservationDomain` |
| 2. 冻结立面权重下的停距相容性投影 | 式 (9)，引理 1 | [cbf_qp_servo.py](../src/control/cbf_qp_servo.py) `effective_vertical_weight`、`cbf_consistent_kappa` |
| 3. 有序同时间戳新息门控 + RK2 延迟前向补偿 | 式 (18)–(19)，引理 3 | [visual_delay_estimator.py](../src/control/visual_delay_estimator.py) `VisualDelayCompensator.update` |
| 4. 自适应 `DOB` 未知风扰估计与前馈 | 式 (16)–(17)，引理 2 | [cbf_qp_servo.py](../src/control/cbf_qp_servo.py) `VelocityDisturbanceObserver.update` |
| 5. 轴解耦区域 `FOV-CBF` + 3D 避障 + 约束感知后处理限速 | 式 (10)–(14)，定理 1 | [cbf_qp_servo.py](../src/control/cbf_qp_servo.py) `CBFQPVisualServoFilter.filter_command` |
| 6. 离线 3D 针孔消融验证基准 | 支柱 1 & 支柱 2 专项对照 | [ablation_effective_obs_bench.py](../src/control/ablation_effective_obs_bench.py) |
| 7. 双场景 12 目标全在线强阵风 UE 实飞与高清出图 | 端到端闭环验证 | [plot_research3_figures.py](../src/evaluation/plot_research3_figures.py) |
