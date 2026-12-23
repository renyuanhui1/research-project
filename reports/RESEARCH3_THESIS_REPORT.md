# 第三章 面向指定区域有效观测的无人机鲁棒约束视觉抵近控制

## 3.1　引言与问题提出

在灾后巡查中，远景能够提供建筑轮廓、相邻设施和遮挡关系，却往往只有少量像素落在裂口、破洞等待复核部位上。缩短观测距离可以增加部位所占像素，同时也会放大局部定位误差和透视变形。尤其在斜视高耸立面时，即使部位中心始终位于画面中央，靠近相机的上缘也可能先越过图像边界。若继续按固定停距前进，所得近景可能失去判断破损范围所需的上下文。这构成了跨尺度有效观测矛盾。

考虑以部位中心为特征的图像视觉伺服（image-based visual servoing，IBVS）。减小中心偏差只能直接调节画面中的位置。以点特征构造视场控制障碍函数（field-of-view control barrier function，FOV-CBF）时，具有相同中心和深度的两个区域受到相同约束，尽管其宽高可能相差很大。根据初始框跨度单独修正停距可以改善终端构图，沿途偏心引起的裁边仍然缺少约束。上述局限针对本文采用的中心点基线，多特征 IBVS 也可通过引入额外几何信息描述尺度。

进一步地，区域边界对深度的灵敏度随抵近而增大。若直接使用数帧之前的图像，控制器可能在区域已接近画幅上限时仍允许前进。阵风引起的侧移既改变当前视场，又使仅凭历史指令预测的图像产生偏差。因而，本章研究的核心问题是，如何在视觉对应跨尺度变化、感知存在延迟且机体受扰的条件下，确定指定区域可被有效观测的距离与位置范围，并将该范围转化为满足飞行约束的在线速度指令。

本章将控制任务限定为单机对静止区域的视觉抵近。上层提供待复核目标，控制器决定接近过程中如何调整视线与速度，以及在何处终止抵近。围绕这一问题，本章提出三项方法。

1. **由指定区域的几何尺度确定停距。** 通过整目标到受损部位的两阶段视觉对应建立区域参考尺度，利用 RGB-D 上下深度差辨识竖直立面，推导同时满足入画、最低分辨占比和安全深度的观测区间。
2. **在停距受限时协调区域约束与飞行约束。** 给出保留居中裕度的尺度投影，分析斜视条件下偏航对图像纵向运动的符号变化，在竖直区域约束中解耦偏航通道，建立统一的六维严格凸二次规划（quadratic programming，QP），给出投影包络的条件安全界。
3. **用同一运动学模型补偿风扰与图像延迟。** 由速度扰动观测器（disturbance observer，DOB）估计机体漂移，在采图时刻检验新息，再按历史运动前推到控制时刻。通过误差传播界和局部稳定性分析，建立感知残差、稳态居中误差与最小观测距离之间的联系。

## 3.2　本章总体研究内容与系统控制架构

![研究内容三总体方法与控制闭环框图](../runs/evaluation/20261214-research3-paper-figs/fig0_research3_framework.png)

**图3.1　研究内容三总体方法与控制闭环框图。** 上排为海港船只 027 同一次仿真飞行的远、中、近景。前两帧局部放大，黄框分别取自整目标和部位选框记录。下方几何、延迟与速度投影为原理示意。

**跨尺度视觉对应。** 远距阶段以 DINOv2 整目标模板定位，按深度和空间门限筛选匹配。中距阶段由在线复核模块重选感兴趣区域（ROI），或切换至预设部位模板。偏心小框可向目标内部扩展以保留上下文。随后按深度比缩放搜索窗，以匹配峰值和前景深度筛选对应。遮挡时需先换位或重选区域。第3.7节的在线对照限定为直接视角。

**两条控制支路。** 图3.1 中的黄色方框标出两阶段分别跟踪的对象。支柱 1 根据交接帧确定停距与区域尺度。支柱 2 根据匹配结果、上一拍指令和里程计，估计当前中心、深度和等效扰动。两者共同确定区域余量及其变化率，前者给出区域随深度变化的规律，后者提供计算余量所需的即时状态。交接时清除旧模板的图像与深度基准，保留运动历史，避免把模板中心跳变误认成机体运动。

**统一滤波与终端判据。** 标称速度负责居中与接近，QP 在执行范围内调整该指令，并对视场、三维障碍和高度约束的违反量施加惩罚。下一拍重新采集 RGB-D 和位姿。在线停距确认、原始有效观测域判定和独立三维几何拍清判定分别回答是否停稳、预测区域是否满足构图要求、实际指定表面是否获得足够观测证据，三者在实验中分别统计。

## 3.3　视觉–机体耦合运动学建模与基本假设

### 3.3.1　坐标系与符号约定

采用右手坐标系。世界系 $\mathcal F_w$ 为北、东、地（NED），机体系 $\mathcal F_b$ 为前、右、下（FRD），相机系 $\mathcal F_c$ 为右、下、前。$R_{a\leftarrow b}$ 将在系 $b$ 表示的向量变换到系 $a$。除特别注明外，向量范数为二范数，矩阵范数为对应诱导范数，时间、距离与角速度分别以 s、m 与 rad/s 计。帽号表示估计值，估计误差统一取真实值减估计值。

**表3.1　主要符号与量纲**

| 符号 | 维数或单位 | 含义 |
|---|---|---|
| $\psi,\theta_{\rm cam},p$ | rad | 偏航角、相机安装俯仰角和俯角绝对值，$p=-\theta_{\rm cam}$ |
| $\mathbf e_3,R_\psi$ | 三维、三阶 | 第三基向量和只计偏航的机体到世界旋转 |
| $\mathbf v_b,\omega_z,\mathbf u$ | m/s，rad/s，四维 | 前右下三轴指令、绕下轴角速度和合成控制量 |
| $\mathbf d_w,\mathbf d_b,B$ | m/s，m/s，$4\times3$ | 世界系与机体系等效漂移速度，补零映射 $B$ |
| $\mathbf n,\mathbf n_4$ | 三维、四维 | 光轴在机体系的方向及其补零形式 |
| $\mathbf P_c,\mathbf v_c,\boldsymbol\omega_c$ | 三维 | 相机系中的特征位置、相机平移速度与角速度 |
| $W,H,t_x,t_y$ | px，px，无量纲 | 图像宽高和水平、竖直半视场正切 |
| $\mathbf s=(c_x,c_y)^\top,x,y$ | 无量纲 | 画幅归一化中心和针孔归一化坐标 |
| $Z,Z_0,Z_{\rm stop}$ | m | 光轴深度、参考深度和指令停距 |
| $p_w,p_h,\kappa_x,\kappa_y$ | 比例、m | ROI 宽高占比及其与参考深度的乘积 |
| $w_{\rm vert},\Delta Z_y,\rho_i$ | 比例、m、比例 | 立面权重、近端缩短量、轴 $i$ 的预测半跨度 |
| $C_i,\eta,\rho_{\min},\delta_c$ | 无量纲 | 画幅阈值、包络系数、最小分辨占比和预留居中裕度 |
| $Z_{\rm safe},Z_{\rm cap},r_{\rm safe}$ | m | 观测深度下限、停距上限和障碍安全半径 |
| $\tilde\kappa_i,h_i^\pm,\alpha_f$ | m，无量纲，$\mathrm{s}^{-1}$ | 投影尺度、两侧边界余量及视场增益 |
| $\xi_f,\xi_o,\mathcal U_k$ | $\mathrm{s}^{-1}$，m/s，集合 | 视场松弛、避障与高度共用松弛、执行盒 |
| $t_k,t_I,\tau_k,\Delta t_k$ | s | 控制时刻、采图时刻、帧龄与控制间隔 |
| $\varepsilon_s,\varepsilon_Z,\varepsilon_d$ | 二维、标量、三维 | 图像、深度及世界系扰动估计误差 |
| $\mathbf e_s,e_Z$ | 二维、m | 真实居中误差与相对停距的深度误差 |

### 3.3.2　由机体速度到图像运动

在名义悬停姿态附近，用偏航旋转近似机体到世界的变换。忽略相机光心相对旋转中心的杆臂速度，安装俯仰取 $-70^\circ\le\theta_{\rm cam}\le0^\circ$。小幅滚转、俯仰和外参偏差产生的附加速度计入模型误差。深度障碍反投影可另用实时相机姿态。

$$
R_\psi=\begin{bmatrix}\cos\psi&-\sin\psi&0\\ \sin\psi&\cos\psi&0\\0&0&1\end{bmatrix},
\quad R_{b\leftarrow c}=\begin{bmatrix}0&-\sin p&\cos p\\1&0&0\\0&\cos p&\sin p\end{bmatrix}.
\tag{3.1}
$$

由 $R_{c\leftarrow b}=R_{b\leftarrow c}^\top$，有 $\mathbf n=R_{b\leftarrow c}\mathbf e_3=(\cos p,0,\sin p)^\top$，且 $R_{c\leftarrow b}\mathbf e_3=(0,\cos p,\sin p)^\top$。定义 $B=[I_3\ \mathbf0]^\top$ 和 $\mathbf n_4=B\mathbf n$，则

$$
\mathbf u=(v_f,v_r,v_d,\omega_z)^\top,\quad
\mathbf d_b=R_\psi^\top\mathbf d_w,\quad
\mathbf u_e=\mathbf u+B\mathbf d_b .
\tag{3.2}
$$

等效速度 $\mathbf u_e$ 到相机旋量的映射为

$$
\begin{bmatrix}\mathbf v_c\\ \boldsymbol\omega_c\end{bmatrix}
=M_{c\leftarrow b}\mathbf u_e,\qquad
M_{c\leftarrow b}=
\begin{bmatrix}R_{c\leftarrow b}&\mathbf0_{3\times1}\\
\mathbf0_{3\times3}&R_{c\leftarrow b}\mathbf e_3\end{bmatrix}.
\tag{3.3}
$$

设主点位于图像中心，像素为正方形，特征像素位置为 $(u_p,v_p)$，相机系位置为 $(X,Y,Z)^\top$。令 $t_x=\tan(\mathrm{FOV}_x/2)$，$t_y=t_xH/W$，则

$$
c_x=2u_p/W-1,\quad c_y=2v_p/H-1,\quad
x=X/Z=t_xc_x,\quad y=Y/Z=t_yc_y .
\tag{3.4}
$$

静止点满足 $\dot{\mathbf P}_c=-\mathbf v_c-\boldsymbol\omega_c\times\mathbf P_c$。将其代入商的求导式 $\dot x=(\dot X-x\dot Z)/Z$ 及 $\dot y=(\dot Y-y\dot Z)/Z$，得到针孔交互矩阵

$$
L_s=\begin{bmatrix}
-1/Z&0&x/Z&xy&-(1+x^2)&y\\
0&-1/Z&y/Z&1+y^2&-xy&-x
\end{bmatrix}.
\tag{3.5}
$$

由式（3.3）至式（3.5），得到区域约束和视觉预测共用的归一化图像运动学

$$
\dot{\mathbf s}=J_{\rm fov}(\mathbf s,Z)\mathbf u_e,\qquad
J_{\rm fov}=\operatorname{diag}(1/t_x,1/t_y)L_s M_{c\leftarrow b}.
\tag{3.6}
$$

深度取光轴分量。由刚体方程第三行并允许局部表面对应改变，可得

$$
\dot Z=-\mathbf n_4^\top\mathbf u_e+\delta_Z,\qquad
\delta_Z=Zc_xt_x\cos p\,\omega_z+\delta_{\rm surf}.
\tag{3.7}
$$

固定空间点的 $\delta_{\rm surf}$ 为零。式（3.7）的偏航项来自 $\omega_{c,y}X$，符号取正。预测器使用平移主项，居中时被忽略的偏航项随 $|c_x|$ 减小。在工作域内可取 $|\delta_Z|\le Z_{\max}|c_x|t_x\cos p\,\omega_{\max}+\bar\delta_{\rm surf}$。等效漂移表示指令与实际运动之间的速度偏差，量纲虽与环境风速相同，两者数值不能直接等同。

### 3.3.3　基本工程物理假设

**假设 1（扰动有界）。** 等效扰动在分段光滑区间满足 $\|\mathbf d_w\|\le\bar d$、$\|\dot{\mathbf d}_w\|\le\bar\Delta_d$，飞行速度及角速度有界。突变和执行饱和需单独检查。

**假设 2（有限延迟与一致时基）。** $0\le\tau_k=t_k-t_I\le\bar\tau$。采图与运动历史之间的时基速率近似一致，时钟误差有界。完整运动历史是后文传播引理的附加条件。

**假设 3（局部对应可靠）。** 在模板固定、部位可见且门控接受的区间，测量误差满足 $\|\mathbf s_m(t_I)-\mathbf s(t_I)\|\le\bar\epsilon_m$，有效深度测量误差和 $|\delta_Z|\le\bar\delta_Z$ 有界。错误选区、长时遮挡和模板切换瞬间不适用此假设。

**假设 4（局部光滑性）。** 在紧集 $\Omega=[-1,1]^2\times[Z_{\rm safe},Z_{\max}]$ 上，$Z_{\rm safe}>0$。记 $q=(\mathbf s,Z)$、$J=J_{\rm fov}$，由式（3.5）知存在 $M_J,L_J>0$ 使 $\|J(q)\|\le M_J$，$\|J(q_1)-J(q_2)\|\le L_J\|q_1-q_2\|$。涉及区域分母时另要求其与零保持正间隔。这一限制保证了区域投影相对于深度的导数有界，便于在同一工作域内比较预测边界与真实边界的变化率。

## 3.4　支柱 1　斜视有效观测域与轴解耦区域感知 FOV-CBF-QP

### 3.4.1　由 RGB-D 立面辨识估计近端透视缩短

设交接参考框在 $[0,1]^2$ 图像中的宽高为 $p_w,p_h>0$。映射至 $[-1,1]^2$ 后全宽高加倍，故 $p_w,p_h$ 恰为相应半跨度。以局部平面尺度近似引入

$$
\kappa_x=p_w Z_0,\qquad \kappa_y=p_h Z_0,\qquad T_p=\min(\tan p,1.2).
\tag{3.8}
$$

仅凭框高宽比难以区分竖墙和沿视线延伸的水平物体。斜视竖墙时上部通常更近，地面区域则往往相反。取切换帧局部上下采样带内的中位深度 $Z_t,Z_{\rm bot}$，切换帧中心深度为 $Z_c$，两带中心在画幅坐标中的纵向间隔为 $\Delta c_y$。对理想竖墙，局部光轴深度差随中心深度和采样间隔近似线性增大。以该差值归一化，得到

$$
D_{\rm wall}=\max(0.35,\Delta c_y Z_c t_y T_p),\qquad
w_{\rm vert}=\operatorname{clip}\left(\frac{Z_{\rm bot}-Z_t-0.08}{D_{\rm wall}},0,1\right).
\tag{3.9}
$$

式（3.9）中的 0.35 和 0.08 均以 m 计。在 $5^\circ<p\le70^\circ$ 且 $Z_c>1$ m 时，采样保留 $[\max(0.5,0.55 Z_c),Z_c+\max(8,0.35 Z_c)]$ 内的有限深度，每带至少需要 8 个有效像素。该距离无关辨识消除了理想深度差中随距离变化的一阶比例因子，噪声扣除和分母下限仍会引入尺度偏差。采样不足或姿态超出辨识范围时，对非退化框回退至 $\operatorname{clip}((\kappa_y/\kappa_x-1.25)/0.40,0,1)$。下文以 $w$ 表示选定并冻结的有效权重。

竖直区域的物理半高可局部近似为 $\kappa_y t_y/\cos p$。其在光轴上的投影缩短了上缘深度。引入立面权重并限制大俯角下的放大率，得到

$$
\gamma=w t_y T_p,\qquad \Delta Z_y=\gamma\kappa_y,\qquad
\rho_x(Z)=\frac{\kappa_x}{Z},\quad \rho_y(Z)=\frac{\kappa_y}{Z-\Delta Z_y}.
\tag{3.10}
$$

式（3.10）定义于 $Z>\Delta Z_y$。水平面权重接近零时恢复反深度缩放。该近端包络用较近一侧代表纵向跨度，未显式重建立面、透视非对称性及近端角点的横向扩张。后文以 $\bar\delta_{\rm persp}$ 表示真实边缘相对模型的最大附加外扩量。

### 3.4.2　有效观测域及紧缩最小停距

**定义 1（有效观测域）。** 给定 $0<C_x,C_y<1$、$0<\eta\le1$ 和 $\rho_{\min}>0$，定义

$$
\mathcal D_{\rm obs}=\left\{(\mathbf s,Z)\ \middle|\
\begin{aligned}
&Z>\Delta Z_y,\quad Z\ge Z_{\rm safe},\\
&|c_i|+\eta\rho_i(Z)\le C_i,\quad i=x,y,\\
&\max(\rho_x(Z),\rho_y(Z))\ge\rho_{\min}
\end{aligned}\right\}.
\tag{3.11}
$$

前两行限制近端深度和画幅占用，末行要求至少一轴具有足够的投影跨度。该分辨条件是像素覆盖的代理量，不能单独判定模糊、遮挡或纹理质量。$Z_{\rm safe}$ 限制目标方向的观测深度，其他方向的障碍由点云约束处理。

**命题 1（非空性与紧缩最小停距）。** 对居中误差预算 $0\le e<\min(C_x,C_y)$，定义

$$
Z_{\rm frame}(e)=\max\left\{\frac{\eta\kappa_x}{C_x-e},
\frac{\eta\kappa_y}{C_y-e}+\Delta Z_y\right\},\quad
Z_{\rm eff}(e)=\max\{Z_{\rm safe},Z_{\rm frame}(e)\}.
\tag{3.12}
$$

$$
Z_{\rm res}=\max\left\{\frac{\kappa_x}{\rho_{\min}},
\frac{\kappa_y}{\rho_{\min}}+\Delta Z_y\right\}.
\tag{3.13}
$$

$\mathcal D_{\rm obs}$ 非空当且仅当 $Z_{\rm eff}(0)\le Z_{\rm res}$。若 $Z_{\rm eff}(e)\le Z_{\rm res}$，则对所有 $\|\mathbf s\|_\infty\le e$ 都有效的深度区间恰为 $[Z_{\rm eff}(e),Z_{\rm res}]$。

**证明。** 给定 $Z$ 后中心位于原点时入画最容易满足。要求整个误差方块均满足式（3.11），只需且必须将两轴中心偏差取为 $e$ 后检验。由于 $\eta\kappa_y>0$，式（3.12）保证 $Z>\Delta Z_y$，从而可在正分母上交叉相乘，得到两轴入画约束的公共下界。任一轴达到分辨阈值即可，两条深度上界取并集后得到式（3.13）。与安全下界求交即得结论。令 $e=0$ 即得非空充要条件。证毕。

因此，提高居中精度只有在画幅约束决定下界时才允许进一步抵近。若安全深度已主导下界，减小偏差主要增加构图裕度。工程实现用 `raw_depth_bounds_m` 检查原始区间，以 `domain_empty` 显式记录空域。

**在线停距选择。** 令基准停距为 $Z_b$，$F_i=\max(0.2,\max(C_i,0.82)-0.05)$。在线推荐采用

$$
Z_r=\max\left\{Z_b,Z_{\rm safe},\frac{\eta\kappa_x}{F_x},
\frac{\eta\kappa_y}{F_y}+\Delta Z_y\right\},\qquad
Z_{\rm stop}=\max\{Z_b,\min(Z_r,Z_{\rm cap})\}.
\tag{3.14}
$$

实现对结果保留两位小数，本文在线配置以 $Z_b$ 作为域的安全深度。默认 $C_x=C_y=0.78$、$\eta=1$、$\rho_{\min}=0.12$、$Z_{\rm cap}=13.5$ m。式（3.14）采用允许的填充比例，且未强制执行 $Z_{\rm res}$ 上界，故仍须用原始尺度核查终端状态。推荐停距中的 0.05 和随后控制包络中的 0.12 承担不同作用。

### 3.4.3　固定停距下的相容性投影

当大跨度区域的最小完整入画深度超过停距上限时，两侧边界可能同时要求向后退。此时即使把中心调至零也无法消除违反量。若保持原始区域约束，停距控制会持续与视场约束竞争。

**引理 1（停距相容性）。** 冻结 $\gamma$，令 $a_i=C_i-\delta_c>0$。在不扩大原区域的条件下，能够在 $Z_{\rm stop}$ 保留中心方块 $[-\delta_c,\delta_c]^2$ 的逐轴最大尺度为

$$
\tilde\kappa_x=\min\left(\kappa_x,\frac{a_x Z_{\rm stop}}{\eta}\right),\qquad
\tilde\kappa_y=\min\left(\kappa_y,\frac{a_y Z_{\rm stop}}{\eta+a_y\gamma}\right).
\tag{3.15}
$$

**证明。** 对纵向要求 $\eta\tilde\kappa_y\le a_y(Z_{\rm stop}-\gamma\tilde\kappa_y)$，移项即得式（3.15）的第二个上界。反之，由该上界知 $\gamma\tilde\kappa_y/Z_{\rm stop}\le a_y\gamma/(\eta+a_y\gamma)<1$，分母严格为正。水平方向取 $\gamma=0$ 即可。两轴条件彼此独立，故截取各自最大允许值可同时容纳整个闭方块。若投影后按新高宽比重估权重，$\gamma$ 可能变化，以上等价关系将失去依据。证毕。

在线调用显式指定 $\delta_c=0.12$。式（3.15）对应 $a_i\ge0.2$、$Z_{\rm stop}\ge0.8$ m、$\eta\ge10^{-3}$ 的正常分支。投影缩小了控制器承诺保护的图像范围，扩大了允许中心移动的范围；原 ROI 及独立评价所用几何信息保持不变。即使投影包络满足约束，仍可能发生原区域裁边。

### 3.4.4　边界运动学与斜视偏航耦合

令 $b_x=0$、$b_y=\gamma\tilde\kappa_y$，用 $\ell\in\{-1,1\}$ 表示两侧，$\mathbf j_i^\top$ 为 $J$ 的第 $i$ 行。投影包络的四条边界及其深度灵敏度为

$$
h_i^\ell=C_i-\ell c_i-\frac{\eta\tilde\kappa_i}{Z-b_i},\qquad
g_i=\frac{\eta\tilde\kappa_i}{(Z-b_i)^2},\quad i=x,y .
\tag{3.16}
$$

在固定尺度且分母保护未触发时，由式（3.6）和式（3.7）得

$$
\dot h_i^\ell=-(\ell\mathbf j_i^\top+g_i\mathbf n_4^\top)\mathbf u_e+g_i\delta_Z .
\tag{3.17}
$$

靠近时 $\mathbf n_4^\top\mathbf u_e>0$，深度项同时减小相对两侧的余量。即使中心静止，区域边界也能限制前进速度。QP 对水平分母使用 $\max(Z,0.8)$，纵向进一步用 $\max(Z-b_y,0.35Z,0.8)$ 保护正常深度分支。域评价采用 0.3 m 的数值下限，并检查 $Z>\Delta Z_y$。裁剪生效时不能直接将式（3.17）视为裁剪函数的精确导数。

将式（3.5）的第二行旋转分量与式（3.3）的偏航列相乘，可得

$$
J_{{\rm fov},24}=\frac{-xy\cos p-x\sin p}{t_y}
=-\frac{t_x}{t_y}c_x(c_y t_y\cos p+\sin p).
\tag{3.18}
$$

水平视场为 $90^\circ$、宽高比为 $16:9$ 时，$t_y=0.5625$。当 $p\ge30^\circ$ 且 $p\le70^\circ$，括号内因子下界为 $\sin30^\circ-0.5625\cos30^\circ>0$，故该项在 $c_x=0$ 处过零变号。若竖直边界处于激活状态，较高的松弛罚权可能使优化器利用偏航减少纵向违反量。偏航又直接改变水平偏差，越过中线后刚才有利的修正方向反转。结合采样滞后和执行惯性，反复切换可能诱发极限环式抖振。符号分析说明了形成机制，不能仅凭过零推出必然存在周期轨道。

为阻断这一路径，取 $\mathbf j_{x,a}^\top=\mathbf j_x^\top$，$\mathbf j_{y,a}^\top=(J_{21},J_{22},J_{23},0)$，定义

$$
A_i^\ell(q)=\ell\mathbf j_{i,a}^\top(q)+g_i(Z)\mathbf n_4^\top .
\tag{3.19}
$$

仅竖直区域约束采用截去偏航列的梯度。水平约束、延迟预测和真实运动学保留偏航作用，式（3.17）中被省略的部分在安全分析中显式计入。

### 3.4.5　六维 DOB-CBF-QP 与条件安全界

记 $\hat q=(\hat{\mathbf s},\hat Z)$、$\mathbf u_c=\mathbf u_{\rm nom}-B\hat{\mathbf d}_b$，决策量为 $\mathbf z=(\mathbf u^\top,\xi_f,\xi_o)^\top$。对本章单机直接抵近，统一优化问题为

$$
\min_{\mathbf z}\quad
\tfrac12(\mathbf u-\mathbf u_c)^\top H_u(\mathbf u-\mathbf u_c)
+\tfrac12 w_f\xi_f^2+\tfrac12 w_o\xi_o^2 .
\tag{3.20}
$$

$$
\begin{aligned}
A_i^\ell(\hat q)(\mathbf u+B\hat{\mathbf d}_b)-\xi_f
&\le\alpha_f h_i^\ell(\hat q),\quad i=x,y,\ \ell=\pm1,\\
\mathbf n_j^\top(\mathbf v_b+\hat{\mathbf d}_b)-\xi_o
&\le\alpha_o(d_j-r_{\rm safe}),\quad j=1,\ldots,m,\\
v_d+\hat d_d-\xi_o&\le\alpha_a(z_a-z_{\min}),\\
-v_d-\hat d_d-\xi_o&\le\alpha_a(z_{\max}-z_a),\\
\mathbf u&\in\mathcal U_k,\quad 0\le\xi_f,\xi_o\le\xi_{\max}.
\end{aligned}
\tag{3.21}
$$

其中，$\mathbf n_j$ 从机体指向第 $j$ 个障碍点，$d_j$ 为距离，$z_a$ 表示向上为正的高度，$\hat d_d$ 为机体向下的扰动估计。深度点经位姿变换后存入世界系体素，体素边长 0.35 m，记忆时限 6 s，保留距离 14 m，查询点数上限 24。近期离开视场的已见障碍仍可参与约束，未观测障碍和动态物体的未来位置不在此保证内。

执行盒以风扰补偿后的速度上下限为基础，叠加近距速度限制和指令变化率限制。令 $\underline{\mathbf u},\overline{\mathbf u}$ 表示调整后的静态界，$\mathbf a$ 为分量变化率上限，$T_k=\operatorname{clip}(\Delta t_k,0.03,0.5)$，正常分支为

$$
\mathcal U_k=[\underline{\mathbf u},\overline{\mathbf u}]
\cap[\mathbf u_{k-1}-T_k\mathbf a,\mathbf u_{k-1}+T_k\mathbf a].
\tag{3.22}
$$

若限幅骤变使上下界交叉，实现取交叉端点的中点重建该维可用区间。停距保持时另限制 $v_f\le-\hat d_f$ 并相应调整下界。此时式（3.22）的原始变化率界可能让位于制动。默认 $H_u=\operatorname{diag}(1,1.2,1,2)$，$w_f=250$、$w_o=1200$，$\alpha_f=1.6$、$\alpha_o=\alpha_a=1.2$。较大的避障罚权提高了避障违反的代价，软约束仍允许非零违反量。

**定理 1（严格凸性与投影包络的条件输入到状态安全界，ISSf）。** 若 $H_u\succ0$、$w_f,w_o>0$，则式（3.20）严格凸。对非空执行盒，取消松弛上界时总有唯一最优解；有上界时仅在可行集非空时成立。进一步假设在固定模板区间内分母保护不激活，指令满足式（3.21）至有界数值误差。记 $\Delta A=A_i^\ell(q)-A_i^\ell(\hat q)$，$\Delta h=h_i^\ell(q)-h_i^\ell(\hat q)$，取覆盖所有时刻和边界的上界

$$
\begin{aligned}
\bar\nu_h\ge\sup_{t,i,\ell}\big\{&
\|A_i^\ell(\hat q)B\|\|\varepsilon_d\|+\|\Delta A\|\|\mathbf u_e\|
+\alpha_f|\Delta h|\\
&+\mathbf1_{i=y}|J_{24}\omega_z|+g_i|\delta_Z|
+\xi_f+\bar\delta_{\rm hold}+\bar\delta_{\rm qp}\big\}.
\end{aligned}
\tag{3.23}
$$

其中最后两项覆盖采样保持、执行滞后与数值可行性残差。令区间起点为零，则对每条投影边界均有

$$
h_i^\ell(t)\ge e^{-\alpha_f t}h_i^\ell(0)
-\frac{\bar\nu_h}{\alpha_f}(1-e^{-\alpha_f t})
\ge\min\{h_i^\ell(0),-\bar\nu_h/\alpha_f\}.
\tag{3.24}
$$

**证明。** Hessian 为 $\operatorname{diag}(H_u,w_f,w_o)\succ0$，每拍固定参数后的约束为仿射不等式。无松弛上界时任取盒内控制量，将两项松弛分别增至覆盖对应各行的最大正违反量，即得可行点。目标强制增长且可行集闭凸，故最小值存在且唯一。默认有限上界为 10，求解器的增强配置可将其置为无穷，前述构造不能据此推广为任意配置均递归可行。

对式（3.17）加减 $A_i^\ell(\hat q)(\mathbf u+B\hat{\mathbf d}_b)$，再代入式（3.21）。由旋转保范，机体系扰动误差范数等于 $\|\varepsilon_d\|$。用式（3.23）控制余项，即有 $\dot h_i^\ell+\alpha_f h_i^\ell\ge-\bar\nu_h$。乘以积分因子 $e^{\alpha_f t}$ 并积分即得式（3.24）。证毕。

若初始余量非负、投影未截断、$\eta=1$，且逐轴满足 $1-C_i\ge\bar\nu_h/\alpha_f+\bar\delta_{\rm persp}$，则在模型误差界有效的区间内可保证真实边缘不越过画幅。该结论未同时证明最低分辨率、原始观测域的全程不变性或任意环境下的无碰撞性。

## 3.5　支柱 2　外部风扰 DOB 与基于 $J_{\rm fov}$ 的视觉延迟前向补偿

### 3.5.1　自适应速度扰动观测器

以世界系位置 $\mathbf r_k$ 的差分估计地速，在世界系预测上一拍机体系指令引起的一阶速度响应。令 $\tau_p=0.22$ s，$a_k=\Delta t_k/(\tau_p+\Delta t_k)$，则

$$
\mathbf v_{m,k}=\frac{\mathbf r_k-\mathbf r_{k-1}}{\Delta t_k},\quad
\mathbf v_{p,k}=(1-a_k)\mathbf v_{p,k-1}+a_k R_{\psi_{k-1}}\mathbf v_{b,k-1}.
\tag{3.25}
$$

有前一位置且 $0.02\le\Delta t_k\le0.6$ s 时更新。先逐分量限幅，再将垂向残差衰减，以降低测高噪声引起的垂向反复调节。记 $D=\operatorname{diag}(1,1,0.25)$，$\Pi_{d_{\max}}$ 表示投影至扰动限幅球，则

$$
\begin{aligned}
\mathbf r_{v,k}&=D\,\operatorname{clip}(\mathbf v_{m,k}-\mathbf v_{p,k},-r_{\max},r_{\max}),\\
\hat{\mathbf d}_{w,k}&=\Pi_{d_{\max}}\big((1-\beta_k)\hat{\mathbf d}_{w,k-1}+\beta_k\mathbf r_{v,k}\big),\\
\hat{\mathbf d}_{b,k}&=R_{\psi_k}^\top\hat{\mathbf d}_{w,k}.
\end{aligned}
\tag{3.26}
$$

基础增益 $\beta_0=0.14$，快速增益 $\beta_h=0.45$。启用自适应时，预热期增益从快速值向基础值指数衰减。令 $\mathbf i_k=(\mathbf r_{v,k}-\hat{\mathbf d}_{w,k-1})_{xy}$，当连续水平新息满足 $\mathbf i_k^\top\mathbf i_{k-1}>(0.6\ \mathrm{m/s})^2$ 时，增益至少提高到 $\beta_h$。这使持续同向偏差比孤立尖峰更容易触发快速跟踪。默认 $d_{\max}=1.25$ m/s、预热步数为零，未设置增强参数时按固定增益运行。第3.7节离线试验通过增大限幅和设置预热步数启用自适应。全在线 A/B 两组均保留 DOB，运行配置未覆盖上述默认限幅与预热参数，因而两组差值不能用于评价增益自适应的独立作用。

**引理 2（水平指数有界与垂向衰减偏置）。** 设连续有效更新中限幅均未激活，$0<\beta_{\min}\le\beta_k\le\beta_{\max}<1$，且 $\mathbf v_{m,k}-\mathbf v_{p,k}=\mathbf d_{w,k}+\mathbf w_{v,k}$，$\|\mathbf w_{v,k}\|\le\bar w_v$。记 $\varepsilon_{d,k}=\mathbf d_{w,k}-\hat{\mathbf d}_{w,k}$，$r=1-\beta_{\min}$，对 $j=xy,z$ 令

$$
E_j=\frac{\bar\Delta_{d,j}\Delta t_{\max}+\beta_{\max}\bar w_v}{\beta_{\min}} .
\tag{3.27}
$$

则水平、垂向误差分别满足

$$
\begin{aligned}
\|\varepsilon_{d,xy,k}\|&\le r^k\|\varepsilon_{d,xy,0}\|+E_{xy},\\
|\varepsilon_{d,z,k}|&\le r^k|\varepsilon_{d,z,0}|+E_z+0.75\sup_{j\le k}|d_{w,z,j}|.
\end{aligned}
\tag{3.28}
$$

**证明。** 将测量残差代入式（3.26），整理得

$$
\begin{aligned}
\varepsilon_{d,k}={}&(1-\beta_k)\varepsilon_{d,k-1}
+(1-\beta_k)(\mathbf d_{w,k}-\mathbf d_{w,k-1})\\
&+\beta_k(I-D)\mathbf d_{w,k}-\beta_kD\mathbf w_{v,k}.
\end{aligned}
\tag{3.29}
$$

水平分量的第三项为零。递推展开后，初值系数不超过 $r^k$，扰动增量与噪声由等比级数给出式（3.27）。垂向偏置项的权重之和为 $\sum_{j=1}^k\beta_j\prod_{l=j+1}^k(1-\beta_l)=1-\prod_{l=1}^k(1-\beta_l)\le1$，故该项至多为式（3.28）的最后一项。证毕。对恒定垂向扰动，理想无噪声估计趋于真实值的四分之一，不能假定三轴均无偏。

### 3.5.2　同时间戳新息检验与短时失锁处理

设 $\mathcal H_k$ 为最近的分段运动历史，记录片段起止时刻、由一阶执行模型得到的平移速度加上一拍 DOB 估计，以及偏航指令。在线由运动学时间戳减去 RGB 和深度时间戳中的较早者估计帧龄，用主机单调时钟定位运动片段。默认保存约 2 s 历史，帧龄小于 0.015 s 时按零处理，超过 0.65 s 时按上限处理。该截断限制计算窗口，不能恢复缺失的运动信息。

若 $t_I<t_{\rm base}-10^{-5}$ s，旧帧被拒收。对于有序帧，从上次融合基准沿历史传播至 $t_I$，得到 $(\mathbf s^-,Z^-)$。有效深度首次出现时直接在该采图时刻初始化，避免重复回推。对已有基准，定义

$$
\mathbf r_s=\mathbf s_m(t_I)-\mathbf s^-(t_I),\qquad R_s=\|\mathbf r_s\|.
\tag{3.30}
$$

以 $P$ 表示匹配峰值、$n_r$ 表示连续硬拒收次数。对具备图像锁定的有序测量，Huber 型权重及更新为

$$
\lambda_k=\begin{cases}
0,&R_s>\gamma_h,\ n_r<N_r,\ P<P_0,\\
\lambda_0\min(1,\gamma_s/\max(R_s,10^{-6})),&\text{otherwise},
\end{cases}
\quad \mathbf s^+=\mathbf s^-+\lambda_k\mathbf r_s .
\tag{3.31}
$$

估计器默认软、硬门限为 0.30、0.55，$P_0=0.68$，$N_r=2$。峰值足够高或达到连续拒收上限时恢复软融合，以免错误先验永久阻断新观测。若有有效先验与被接受的深度，按 $Z^+=\max(0.5,(1-\lambda_Z)Z^-+\lambda_Z Z_m)$ 更新，硬拒收时保留预测。估计器类默认 $\lambda_0=0.55$、$\lambda_Z=0.50$，在线封装未指定时传入的两项系数均为 0.50。失锁时估计器最多维持 4 步，在线重捕获或全图重搜也可能提前重置。预测保持可维持短时控制连续性，不能作为新深度帧累计停距确认。

式（3.31）对被接受帧给出窗口初值界 $E_{s,0}=(1-\lambda_k)\|\mathbf s(t_I)-\mathbf s^-\|+\lambda_k\bar\epsilon_m$。这说明同时间戳检验有两层作用，一是防止将正常运动产生的错时差异计入野值，二是限制单帧大新息对后续传播初值的影响。

### 3.5.3　基于 $J_{\rm fov}$ 的 RK2 延迟前向补偿

将更新基准留在采图时刻，另取副本从 $t_I$ 前推至 $t_k$。令第 $j$ 个子步内估计速度为 $\hat{\mathbf u}_{e,j}$，步长为 $h_j$，$d_{Z,j}=-\mathbf n_4^\top\hat{\mathbf u}_{e,j}$。二阶中点法（RK2）为

$$
\begin{aligned}
\mathbf s_{j+1/2}&=\mathbf s_j+\tfrac12h_jJ(\mathbf s_j,Z_j)\hat{\mathbf u}_{e,j},\\
Z_{j+1/2}&=\max(0.5,Z_j+\tfrac12h_jd_{Z,j}),\\
\mathbf s_{j+1}&=\mathbf s_j+h_jJ(\mathbf s_{j+1/2},Z_{j+1/2})\hat{\mathbf u}_{e,j},\\
Z_{j+1}&=\max(0.5,Z_j+h_jd_{Z,j}).
\end{aligned}
\tag{3.32}
$$

每个运动片段按不超过 0.04 s 的默认子步长等分，内部图像状态限制在 $[-1.5,1.5]^2$，输出限制在 $[-1,1]^2$。预测中仍采用完整的式（3.6），从而保留真实偏航引起的纵向图像运动。

**引理 3（完整历史下的延迟传播界）。** 在假设 1 至 4 下，设窗口被有序片段完整覆盖，积分步不跨越速度跳变，分段向量场光滑且不触发裁剪。令 $\bar e_u=\sup\|\mathbf u_e-\hat{\mathbf u}_e\|$、$\bar u=\sup\|\mathbf u_e\|$、$a=L_J\bar u$，$h_{\max}=\max_j h_j$，初始深度误差不超过 $E_{Z,0}$。直接使用延迟测量时，

$$
\|\mathbf s(t_k)-\mathbf s_m(t_I)\|\le\bar\epsilon_m+\tau_k M_J\bar u .
\tag{3.33}
$$

若采用式（3.32），存在分段局部截断误差常数 $C_{\rm RK}$，使得

$$
|\varepsilon_Z(t_k)|\le E_{Z,0}+\tau_k(\bar e_u+\bar\delta_Z).
\tag{3.34}
$$

$$
\begin{aligned}
\|\varepsilon_s(t_k)\|\le e^{a\tau_k}\big[&
E_{s,0}+\tau_k M_J\bar e_u+a\tau_k E_{Z,0}\\
&+\tfrac12 a\tau_k^2(\bar e_u+\bar\delta_Z)
+C_{\rm RK}\tau_kh_{\max}^2\big].
\end{aligned}
\tag{3.35}
$$

**证明。** 积分式（3.6）并加上测量误差即得式（3.33）。深度预测在片段内为常斜率，对式（3.7）与预测方程之差积分，利用 $\|\mathbf n_4\|=1$ 得式（3.34）。对图像连续传播误差加减 $J(\hat q)\mathbf u_e$，有

$$
\|\dot{\mathbf s}-\dot{\hat{\mathbf s}}\|
\le a(\|\varepsilon_s\|+|\varepsilon_Z|)+M_J\bar e_u .
\tag{3.36}
$$

以 $t-t_I$ 代替式（3.34）的 $\tau_k$ 代入式（3.36），积分深度项得到 $a\tau_kE_{Z,0}+a\tau_k^2(\bar e_u+\bar\delta_Z)/2$。RK2 单步截断误差不超过 $C_{\rm RK}h_j^3$，求和后利用 $\sum_j h_j^3\le\tau_k h_{\max}^2$，再应用 Gronwall 不等式即得式（3.35）。证毕。

比较式（3.33）和式（3.35），由真实运动引起的 $O(\tau_k M_J\bar u)$ 主项被速度预测残差项取代。只有在速度重建和初始深度足够准确时，原有的一阶运动滞后才能得到有效消除。深度初差、速度误差和数值积分误差仍可贡献关于帧龄的一阶项，不能据此声称总误差必为二阶。

## 3.6　闭环局部输入–状态实际稳定性与在线算法实现

### 3.6.1　参考闭环与实际标称控制

定义 $\mathbf e_s=\mathbf s$、$e_Z=Z-Z_{\rm stop}$。对固定停距、约束不激活的局部运动，选择有界参考速度满足

$$
J(\hat q)\mathbf u_{\rm ref}=-K_s\hat{\mathbf s},\qquad
-\mathbf n_4^\top\mathbf u_{\rm ref}=-k_Z(\hat Z-Z_{\rm stop}).
\tag{3.37}
$$

其中 $K_s=\operatorname{diag}(k_x,k_y)\succ0$，$k_Z>0$。在正深度下，堆叠矩阵的平移部分经相机旋转变换后具有非零对角元 $-1/(t_x Z),-1/(t_y Z),-1$，因而满行秩。参考律在局部可取有界解，是否满足执行限幅仍需另验。

在线斜视控制通过比例偏航、偏心衰减和深度减速实现接近。令 $Z_g$ 为中央保护深度，二者均有效时 $Z_e=\min(\hat Z,Z_g)$，缺失保护深度时用 $\hat Z$。对允许爬升且尚未保持停距的正常分支，记 $Z_l$ 为减速起点，$V_f$ 为巡航速度，则

$$
\begin{aligned}
s_v&=\operatorname{clip}((Z_e-Z_{\rm stop})/(Z_l-Z_{\rm stop}),0.22,1),\\
v_f&=V_f\max(0,1-|\hat c_x|/0.55)s_v,\quad v_r=0,\\
v_d&=\operatorname{sat}(v_f\tan p+k_v\hat c_y),\quad
\omega_z=\operatorname{sat}(k_\psi\hat c_x).
\end{aligned}
\tag{3.38}
$$

式（3.38）假设 $Z_l>Z_{\rm stop}$，饱和界由飞行配置给定。进入停距保持后取消前进和相应下沉分量。将实际标称律与参考律的差记作 $\mathbf r_u=\mathbf u_{\rm nom}-\mathbf u_{\rm ref}$。局部分析以 $\|\mathbf r_u\|\le\bar\Delta_u$ 为条件，保留分段减速、保持和模型简化产生的残差。

### 3.6.2　组合李雅普诺夫函数与定理 2

令 $\varepsilon_s=\mathbf s-\hat{\mathbf s}$、$\varepsilon_Z=Z-\hat Z$。取连续等效 DOB 增益 $\beta_c>0$。固定采样、无偏且固定增益时可令 $\beta_c=-\ln(1-\beta)/\Delta t$ 匹配离散衰减因子。将垂向衰减偏置、测量噪声及等效化残差并入 $\mathbf w_d$，假设 $\|\mathbf w_d\|\le\bar w_d$，则

$$
\dot\varepsilon_d=\dot{\mathbf d}_w-\beta_c\varepsilon_d-\mathbf w_d .
\tag{3.39}
$$

**定理 2（参考闭环的局部输入–状态实际稳定性，Local ISpS）。** 设假设 1 至 4 成立，参考平衡点处于局部可行域内部，邻域内无执行饱和、QP 无附加干预、模板和停距固定。设 $\|\varepsilon_s\|\le\bar\epsilon_s$、$|\varepsilon_Z|\le\bar\epsilon_Z$、$\|\mathbf u_{\rm ref}\|\le U_r$，实际标称残差满足前述界。构造

$$
V=\tfrac12\|\mathbf e_s\|^2+\tfrac{w_Z}{2}e_Z^2+
\tfrac{w_d}{2}\|\varepsilon_d\|^2,\qquad w_Z,w_d>0 .
\tag{3.40}
$$

则可选取 $w_d$ 和 $\sigma>0$，使 $\dot V\le-\sigma V+\Gamma$。若初值和输入上界使相应不变子水平集包含于上述邻域，闭环误差局部一致最终有界，并有

$$
V(t)\le e^{-\sigma t}V(0)+\frac{\Gamma}{\sigma}(1-e^{-\sigma t}),
\qquad \limsup_{t\to\infty}\|\mathbf e_s(t)\|\le\sqrt{2\Gamma/\sigma}.
\tag{3.41}
$$

**证明。** 令 $\mathbf b=B R_\psi^\top\varepsilon_d+\mathbf r_u$，则 $\mathbf u_e=\mathbf u_{\rm ref}+\mathbf b$。代入式（3.6）、式（3.7）和式（3.37）可得

$$
\begin{aligned}
\dot{\mathbf e}_s&=-K_s\mathbf e_s+K_s\varepsilon_s+J(q)\mathbf b
+[J(q)-J(\hat q)]\mathbf u_{\rm ref},\\
\dot e_Z&=-k_Ze_Z+k_Z\varepsilon_Z-\mathbf n_4^\top\mathbf b+\delta_Z .
\end{aligned}
\tag{3.42}
$$

设 $k_*=\min(k_x,k_y)$。将不含扰动估计误差的各项合并，定义

$$
B_s=(\|K_s\|+L_JU_r)\bar\epsilon_s+L_JU_r\bar\epsilon_Z+M_J\bar\Delta_u,\quad
B_Z=k_Z\bar\epsilon_Z+\bar\Delta_u+\bar\delta_Z .
\tag{3.43}
$$

注意 $B_s$ 同时包含图像和深度估计误差。由 Young 不等式 $xy\le kx^2/2+y^2/(2k)$ 以及 $(a+b)^2\le2a^2+2b^2$，对式（3.40）中的三项分别求导，得到

$$
\begin{aligned}
\mathbf e_s^\top\dot{\mathbf e}_s
&\le-\tfrac{k_*}{2}\|\mathbf e_s\|^2+
(M_J^2\|\varepsilon_d\|^2+B_s^2)/k_*,\\
w_Ze_Z\dot e_Z
&\le-\tfrac{w_Zk_Z}{2}e_Z^2+w_Z(\|\varepsilon_d\|^2+B_Z^2)/k_Z,\\
w_d\varepsilon_d^\top\dot\varepsilon_d
&\le-\tfrac{w_d\beta_c}{2}\|\varepsilon_d\|^2+
w_d(\bar\Delta_d^2+\bar w_d^2)/\beta_c .
\end{aligned}
\tag{3.44}
$$

令 $A=M_J^2/k_*+w_Z/k_Z$，选取 $w_d>2A/\beta_c$，则

$$
\begin{aligned}
\sigma&=\min(k_*,k_Z,\beta_c-2A/w_d)>0,\\
\Gamma&=B_s^2/k_*+w_ZB_Z^2/k_Z+w_d(\bar\Delta_d^2+\bar w_d^2)/\beta_c .
\end{aligned}
\tag{3.45}
$$

相加即得所需微分不等式，乘积分因子积分得式（3.41）。若存在 $c\ge\max(V(0),\Gamma/\sigma)$ 使 $\{V\le c\}$ 完全位于假设有效的邻域内，则边界上 $\dot V\le0$。由 $V$ 的正定二次上下界，初值影响指数衰减，持续扰动与固有偏置决定最终误差球。证毕。

**两条支路的耦合。** 令 $e_\infty=\sqrt{2\Gamma/\sigma}$，$e_{Z,\infty}=\sqrt{2\Gamma/(w_Z\sigma)}$。若存在正裕度使下式成立，则由式（3.41）和命题 1 可推出轨迹最终进入原始模型的有效观测域。

$$
e_\infty<\min_i C_i,\quad
Z_{\rm eff}(e_\infty)<Z_{\rm stop}-e_{Z,\infty},\quad
Z_{\rm stop}+e_{Z,\infty}<Z_{\rm res}.
\tag{3.46}
$$

严格不等式允许为两个上极限再留出小量。支柱 2 通过降低速度与视觉预测残差缩小式（3.45）中的误差项，支柱 1 则通过式（3.12）把误差预算转化为可用停距。若停距被封顶、原始域为空或长期处于约束激活状态，式（3.46）可能不成立。定理 1 给出边界退化量，定理 2 刻画内部局部收敛。两者均未给出含切换、长时失锁和饱和的离散混杂系统全局稳定性证明。

### 3.6.3　在线求解与控制时序

将盒约束与线性约束统一写为 $A_q\mathbf z\le b_q$，$H_q=\operatorname{diag}(H_u,w_f,w_o)$，$\mathbf z_c=(\mathbf u_c^\top,0,0)^\top$。令 $A'=A_qH_q^{-1/2}$、$b'=b_q-A_q\mathbf z_c$。消去原变量后得到对偶问题

$$
\min_{\boldsymbol\lambda\ge0}
\tfrac12\boldsymbol\lambda^\top G\boldsymbol\lambda+b'^\top\boldsymbol\lambda,\qquad
G=A'A'^\top,\quad
\mathbf z=\mathbf z_c-H_q^{-1/2}A'^\top\boldsymbol\lambda .
\tag{3.47}
$$

若盒投影后的标称解已满足线性不等式，可直接返回。常规分支采用带自适应重启的对偶加速投影梯度法（Dual FISTA），以 $1/\max(1.05\lambda_{\max}(G),10^{-9})$ 为步长，默认最多迭代 250 次。原问题严格凸不要求对偶矩阵正定。残差过大时转入 SLSQP，增强配置可先试缩放后的 SLSQP。近距地速球形限幅仅在相关边界余量均非负且候选指令通过线性约束复核时采纳。最终以最小约束余量和求解状态共同标记可行性。

**Algorithm 1　指定区域鲁棒约束视觉抵近控制**

```text
输入  整目标模板、可选部位模板、相机参数、停距与飞行限制
输出  指令序列、近景、终止原因及原始观测域评价
01  初始化整目标跟踪器、运动历史、DOB、体素记忆和确认计数
02  在任务时间预算内循环
03      读取配对 RGB-D、位姿及时间戳，计算帧龄与中央保护深度
04      按当前模板匹配，检查峰值、空间窗、前景深度与图像质量
05      写入上一拍运动片段，按采图时间对齐先验并检验新息
06      融合有序测量，按式（3.32）前推，短时失锁按保持规则处理
07      区分可维持控制的状态和真实有效深度锁定，更新搜索窗口
08      由式（3.38）生成标称速度，按新深度帧更新交接和停距计数
09      若有效锁定且有深度
10          提取深度障碍，在部位阶段计算式（3.15）的控制尺度
11          更新 DOB 和盲区记忆，组装式（3.20）至式（3.22）
12          求解、复核限速候选，记录松弛量、余量及控制指令
13      无有效跟踪时按失锁逻辑处理，每拍均检查安全与退出条件
14      若触发中距复核，暂停接近，获得新模板或按复核结果结束
15      若交接成功，辨识立面、计算停距，清空旧跟踪基准并保留运动历史
16      若确认计数达标或满足停距稳定条件，分别记录终止原因并退出
17      未终止时执行当前阶段指令，进入下一拍
18  结束后以原始尺度评价末态，保存近景与逐拍轨迹
```

预设模板路径要求连续两帧经验证的深度满足切换要求。在线中距重选由可用深度锁定和距离触发，再依据回调返回的图像与选区决定交接。部位严格确认要求新深度帧通过实际测量验证，$Z_e\le Z_{\rm stop}$、$\hat Z\le Z_{\rm stop}+2.5$ m 且 $\|\hat{\mathbf s}\|_\infty\le0.25$，连续 3 帧后记为 `range_confirmed`。另一终止分支在停距处检查原始与滤波中心均在 0.9 以内且持续满足 6 s，记为 `standoff_settled`。后一分支在实验中单列。

**表3.2　算法步骤与实现映射**

| 步骤 | 对应方法 | 实现入口 |
|---|---|---|
| 03–04、14–15 | 两阶段匹配、搜索与交接 | [visual_servo.py](../src/coordination/visual_servo.py) 中的 `run_dino_visual_servo`、`query_part_window` |
| 05–07 | 同时刻门控与 RK2 前推 | [visual_delay_estimator.py](../src/control/visual_delay_estimator.py) 中的 `record_motion`、`update`、`_propagate_segment` |
| 08、16 | 标称指令与停距确认 | [servo_closed_loop.py](../src/control/servo_closed_loop.py) 中的 `compute_body_cmd`、`depth_speed_scale` 及在线确认逻辑 |
| 10、15、18 | 辨识、投影与原始域评价 | [cbf_qp_servo.py](../src/control/cbf_qp_servo.py) 中的 `estimate_vertical_facade_weight`、`EffectiveObservationDomain` |
| 11–12 | 扰动估计、记忆与求解 | [cbf_qp_servo.py](../src/control/cbf_qp_servo.py) 中的 `VelocityDisturbanceObserver`、`LocalObstacleMemory`、`filter_command`、`solve_diagonal_qp` |
| 18 | 独立三维几何评价 | [part_recheck.py](../src/harbor/part_recheck.py) 中的 `evaluate_capture_geometry` |

## 3.7　实验验证与结果分析

本节使用 2026 年 12 月 14 日的离线针孔闭环记录和 UE 5.2 / ProjectAirSim 在线仿真飞行记录。离线试验分别检验区域几何和延迟估计，在线试验考察两者与视觉对应、深度保护及上层复核共同工作时的表现。文中“实飞”均指仿真平台中逐帧感知、实时下发指令的闭环飞行，尚无室外真机试验依据。

### 3.7.1　支柱 1 的离线三维针孔消融

[离线基准](../src/control/ablation_effective_obs_bench.py) 构建四块竖直矩形，宽高依次为 $3.2\times8.6$、$9.6\times2.8$、$5.8\times4.6$ 和 $1.6\times1.4$ m，分别考察高耸、横向宽跨、偏心和紧凑部位。图中场景名称表示尺度特征。相机安装角为 $-45^\circ$，水平视场 $90^\circ$，画幅比 $16:9$，步长 0.08 s，基准停距 4.5 m。三组均启用 DOB 与高度约束，关闭点云避障，以隔离几何因素。

A0 使用点视场约束。A1 在 A0 上增加跨度停距规则 B3，当预计最大占幅超过 1.15 时按 0.80 的目标占幅调整停距。A2 使用式（3.14）的推荐停距与区域约束。此基准传入原始尺度并使用框高宽比回退权重，未单独检验在线 RGB-D 辨识和相容性投影。以三维角点真实投影独立检验，四角深度均大于 0.2 m 且均位于画幅内才记为完整入画。过程余量为每个采样步四角到最近画幅边界的归一化有符号距离的最小值。

**表3.3　区域视场消融结果（四个工况）**

| 方案 | 末态四角入画 | 末态原始域达标 | 裁边步数 | 过程最小余量 | 滤波耗时中位数 / ms |
|---|---|---|---|---|---|
| A0 点约束 | 1/4 | 1/4 | 188 | −2.7706 | 0.086 |
| A1 点约束与 B3 | 1/4 | 1/4 | 155 | −0.6004 | 0.087 |
| A2 区域约束 | 4/4 | 2/4 | 0 | +0.0297 | 0.101 |

![区域约束消融的角点余量、裁边步数和终端深度](../runs/evaluation/20261214-research3-paper-figs/fig1_pillar1_region_cbf_ablation.png)

**图3.2　三维针孔模型下的区域入画与停距。** 图（a）对极端负值截短显示，表3.3 保留原值。计时取各工况滤波调用耗时中位数的中位数。

A1 减少了高耸工况的裁边步数，但横向宽跨和偏心部位没有触发跨度调距。A2 的四个末态深度依次为 12.60、6.44、8.12 和 4.56 m，紧凑工况与 A0 相同。A2 最小过程余量出现在横向宽跨工况。每步先评价再推进，最后一次推进后的独立末态余量为 +0.0199，和过程最小值的采样点不同。

四角均在实际画幅内，仍可能未进入式（3.11）的保守包络。高耸和偏心两例的末态原始区域余量分别为 −0.0044 和 −0.0041。两者均未通过预留边界的判定。这解释了表3.3 中完整入画与严格达标的差别，也说明单报裁边次数会遗漏观测余量不足的问题。

### 3.7.2　支柱 2 的延迟、强阵风与野值消融

固定随机种子 42，采样频率 20 Hz，目标停距 5.0 m。离线模型在世界系叠加等效速度 $(0.15\cos(0.5t),0.85+0.45\sin(1.25t),0)^\top$ m/s，中心各轴与深度的测量噪声标准差分别为 0.012 和 0.08 m。每档在第 45、95、150 步注入低峰值误匹配，在第 70–71、125–126 步丢帧。三组共用点视场约束和 DOB。B0 使用指数移动平均（EMA），B1 使用延迟前推并关闭有效门控与预测保持，B2 在前推基础上增加门控和短时保持。B2 的软门限、硬门限和峰值豁免阈值分别为 0.28、0.48 和 0.72。

以真实中心的均方根误差 $E_{\rm RMS}$ 和偏航指令绝对值积分 $\Theta$ 评价跟踪与运动平稳性。若深度不超过 5.45 m 且中心范数不超过 0.14，连续 10 步后记为到达。离线偏航反转只计绝对值大于 0.05 rad/s 的指令子序列中的符号变化。

$$
E_{\rm RMS}=\sqrt{\frac{1}{N}\sum_{k=1}^N(c_{x,k}^2+c_{y,k}^2)},\qquad
\Theta=\frac{180}{\pi}\sum_{k=1}^N|\omega_{z,k}|\Delta t_k .
\tag{3.48}
$$

**表3.4　四档注入延迟的真实中心误差与偏航响应**

| 延迟 / s | B0 RMS | B1 RMS | B2 RMS | 摆动 / °（B0、B1、B2） | B2 拒收 / 保持步数 |
|---|---|---|---|---|---|
| 0.10 | 0.0558 | 0.0533 | 0.0616 | 18.6、17.9、12.9 | 3 / 4 |
| 0.20 | 0.0578 | 0.0534 | 0.0618 | 18.6、17.6、12.7 | 3 / 4 |
| 0.35 | 0.0610 | 0.0536 | 0.0622 | 18.6、18.1、12.8 | 3 / 4 |
| 0.50 | 0.0639 | 0.0539 | 0.0629 | 18.3、18.0、12.4 | 3 / 4 |

**表3.5　延迟消融跨工况汇总**

| 方案 | 到达 | 平均 RMS | 平均摆动 / ° | 反转总次数 | 野值时最大偏航指令 / (rad/s) |
|---|---|---|---|---|---|
| B0 | 4/4 | 0.0596 | 18.5 | 16 | 0.091 |
| B1 | 4/4 | 0.0536 | 17.9 | 16 | 0.093 |
| B2 | 4/4 | 0.0621 | 12.7 | 0 | 0.021 |

![延迟前向补偿及门控的离线消融](../runs/evaluation/20261214-research3-paper-figs/fig2_pillar2_delay_comp_ablation.png)

**图3.3　不同帧龄下的中心误差、累计偏航摆动与野值冲击。** 图（b）柱上标注为反转次数，图（c）为注入时刻偏航指令绝对值的最大值。

B1 在四档延迟下均取得最低 RMS，0.50 s 时由 0.0639 降至 0.0539，降幅约 15.6%。但 B1 的野值峰值未下降。B2 四档共记录 12 次拒收，与注入总数一致，四档到达时间均为 13.75 s。相对 B0，平均摆动降低约 31.4%，最大野值冲击降低约 76.9%。同时 B2 的平均 RMS 高于 B0 和 B1，仅在 0.50 s 档低于 B0。各方案按自身到达时刻终止，误差平均窗口也随之变化。因此，数据支持前推对延迟跟踪的改善及门控组合对偏航冲击的抑制，未显示两项指标同时最优。B2 同时启用保持，不能由本组数据分离保持与门控各自的贡献。

### 3.7.3　UE 5.2 强阵风仿真飞行对照

#### （1）平台、评分与统计口径

两场景采用 CUDA DINOv2、固定 $-45^\circ$ 斜视相机和原生正弦风场，北向风速为 $5.0+2.5\sin(2\pi t/10)$ m/s，东向与垂向基值均为零。机场和海港任务分别使用 [75 m 配置](../configs/missions/unified_60_75/airport_task1_75m_all38.json) 与 [60 m 配置](../configs/missions/unified_60_75/harbor_task1_60m_all42.json)。两组均启用跨度停距、深度障碍和盲区记忆。六目标机理试验固定部位来源，十二目标端到端试验采用在线选框。两批记录独立分析。

**停距与构图。** 末态实停深度取 `final_depth_m`，即控制器使用的末步有效深度。停距误差为它与各自 `target_stop_dist_m` 之差的绝对值。原始域达标取 `effective_observation_domain.in_domain`，按末步中心与点深度计算。二者可能因中央保护深度更近而不同。横向偏心取部位阶段轨迹中 $|c_x|$ 的中位数，表示控制器使用的估计特征，缺少独立像素真值。

**几何拍清。** 按 `best_part_clear` 统计全回合是否至少有一帧满足标准。对具有表面样本的目标，要求中心入画、表面入画比例至少 0.90、深度支持比例至少 0.32、支持像素至少 12，并满足部位三维距离不超过 15 m、跨度至少 100 px。该指标与末帧画面、仅用中心估计的观测域以及更近距离的特写判据有不同含义。

**偏航运动。** 按[论文绘图脚本](../src/evaluation/plot_research3_figures.py)复算部位阶段的 `cmd_body[3]`，从第二个样本起用相邻轨迹时间差和 0.02 s 中的较大者作积分步长。在线反转阈值为 0.03 rad/s。摆动量反映控制指令累计幅度，不能直接解释为机体实际航向变化。下文机理分析将 `cbf_slack_fov` 大于 0.001 的部位阶段样本计为明显松弛步。

#### （2）六个典型目标的机理对照

**表3.6　预设部位试验。每格依次列出基线与 v3，箭头表示试验配置变化**

| 目标 | 实停深度 / m | 停距误差 / m | 横向偏心中位数 | 偏航摆动 / ° |
|---|---|---|---|---|
| 机场折翼 06 | 4.41 → 5.27 | 0.09 → 0.07 | 0.0220 → 0.0175 | 50.9 → 41.4 |
| 机场机尾 08 | 9.84 → 10.40 | 0.74 → 0.59 | 0.0235 → 0.0210 | 30.8 → 48.2 |
| 机场塔台 19 | 12.74 → 13.19 | 0.76 → 0.31 | 0.0680 → 0.0315 | 77.9 → 27.7 |
| 海港建筑 013 | 8.20 → 9.85 | 0.98 → 0.05 | 0.0990 → 0.0900 | 88.1 → 115.8 |
| 海港船只 027 | 4.39 → 4.96 | 0.11 → 0.12 | 0.0370 → 0.0390 | 83.5 → 67.6 |
| 海港车辆 092 | 4.02 → 4.37 | 0.48 → 0.13 | 0.0210 → 0.0170 | 25.3 → 19.5 |

折翼首轮基线触发深度保护，表3.6 采用独立复测，原中止记录保留。v3 六例均无碰撞，其中机尾为 `standoff_settled`，其余五例为 `range_confirmed`。以下三组现象分别对应停距冲突、斜视辨识和偏航耦合。

1. **高塔的集合冲突。** 首版记录的理论入画深度为 45.914 m，超过 13.5 m 停距上限，明显松弛 1768 步，最终退至 48.46 m 并超时。引入相容性投影等修正后的 v2 实停 13.41 m，明显松弛降为 0 步。v3 的实停深度见表3.6，原始域仍未达标。恢复停距可达性并未消除大目标自身的几何限制。
2. **机尾的立面误判。** v2 实停 12.01 m，未通过几何拍清判定。v3 的深度辨识权重为 0，实停 10.40 m，并通过几何判定，但偏航摆动高于基线。车辆的 v3 设定停距仍为 4.5 m，说明局部小区域无需统一退远。
3. **建筑的纵向约束。** 建筑 013 在 v3 下的立面权重为 0.087，停距误差降至 0.05 m，同时存在 61 步明显松弛，偏航摆动增加。按绘图函数的较低阈值 $10^{-4}$ 重算，首版塔台和 v3 建筑分别为 1789 和 63 步。两种计数均来自相同轨迹。船只虽降低了偏航摆动，停距误差和横向偏心略有增加，故各目标的改善方向并不完全一致。

#### （3）双场景十二目标全在线 A/B 对照

机场与海港各选 6 个目标，采用 30 m 中距复核、在线 `lora_27b` 选框和直接视角。基线采用点视场约束、B3、EMA 和 `both_crop`，改进组采用轴解耦区域约束、延迟补偿与 `multiscale_vote`。海港改进组首次运行因连接中断退出，统计采用整组独立复飞的完成记录，未将中断片段重复计入。两组相同的 2 个目标在中距结束，其余 10 个目标进入部位抵近。两组部位阶段可用帧龄样本分别为 3069 和 2849 个，中位数分别为 0.112 和 0.109 s，因而高延迟性能主要依据第3.7.2节的注入试验。

**表3.7　全在线强阵风 A/B 汇总。停距与偏心统计保留逐目标汇总精度**

| 指标与分母 | 基线 | 改进组 |
|---|---|---|
| 严格停距确认，10 个抵近目标 | 7/10（70.0%） | 9/10（90.0%） |
| 停距稳定分支，10 个抵近目标 | 3/10 | 1/10 |
| 严格确认或中距结束，全部 12 个目标 | 9/12（75.0%） | 11/12（91.7%） |
| 末态原始域达标，10 个抵近目标 | 5/10（50.0%） | 9/10（90.0%） |
| 几何拍清，10 个抵近目标 | 5/10（50.0%） | 6/10（60.0%） |
| 停距绝对误差中位数 / 均值（m） | 0.225 / 0.440 | 0.125 / 0.195 |
| 各目标横向偏心中位数的中位数 | 0.0315 | 0.0305 |
| 部位阶段偏航摆动均值（°） | 48.8497 | 42.1722 |
| 碰撞次数，全部 12 个目标 | 0 | 0 |
| 整体三级准确率（D0/D1/D2） | 7/12（58.3%） | 8/12（66.7%） |

![双场景全在线十二目标对照](../runs/evaluation/20261214-research3-paper-figs/fig3_ue_12target_ab_metrics.png)

**图3.4　全在线抵近误差、偏航摆动与端到端结果。** 图（a）至（c）只统计 10 个抵近目标。图（d）的“闭环完飞率”按严格确认或中距结束计，分母为 12。图中按显示位数舍入，表3.7 由逐目标数据和指令轨迹直接汇总。

表3.7 的几何拍清沿用图3.4 的任务分母。其中 `Building_008` 无可评分部位表面，两个方案均未计为拍清，故该比例表示全部抵近任务中获得几何证据的比例。原始域达标根据各自在线选出的 ROI 评价，使用飞行记录中保存的判定值。选框改变时，框的几何难度也会改变，不能将该比例的提高全部归因于控制律。

![建筑、船只、塔台和折翼的末次近景对照](../runs/evaluation/20261214-research3-paper-figs/fig4_ue_closeup_framing_strip.png)

**图3.5　全在线试验的近景构图。** 上排为基线，下排为改进组。从左到右依次为建筑、船只、塔台和折翼。标注距离为末步有效深度，图像取自各回合的 `round2_close.jpg`。

建筑 013 的全在线停距误差由 0.87 m 降至 0.12 m，偏航摆动由 45.8° 降至 40.2°，反转由 12 次降至 3 次。但改进组仍有 33 步明显视场松弛，摆动减小与边界松弛消失是两个不同的判据。该现象与式（3.18）的分析相符。表3.6 的 115.8° 来自预设部位 v3 试验，选框和飞行初始状态未与全在线组逐项固定，不能将两批差值解释为轴解耦的独立效应。全在线塔台的停距误差由 0.12 m 增至 0.60 m，说明受限尺度和不同选区仍可能带来局部退化。

折翼近景的有效深度由 4.23 m 调整至 6.96 m，几何判定由未拍清转为拍清。部分目标仍受背面遮挡、中距提前结束或局部框偏至其他部位的影响。对于不含真实待查部位的 ROI，即使中心误差很小，控制器也无法保证获取所需证据。两组同时改变控制与复核输入方式，端到端整体三级准确率只反映联合系统表现。当前试验规模与重复次数不足以支持总体显著性、极端风场安全性或真机泛化结论。

#### （4）数据来源与复核说明

- 理论与系统边界参见[总体研究框架](RESEARCH_FRAMEWORK.md)和[控制建模与证明](RESEARCH3_CONTROL_THEORY.md)。[实验索引](EXPERIMENTS.md)用于定位各轮设置和中断原因。当前源码包含试验后的边界修正，本文未将历史飞行视为对后续全部修正的复飞验证。
- 表3.3 至表3.5 取自[离线逐工况记录及汇总](../runs/offline/20261214-effective-obs-delay-ablation/summary.json)。索引中的部分数值与现存汇总存在差异，A2 过程最小余量、滤波计时和 B1 平均 RMS 均按当前 JSON 与对应图列示。
- 表3.6 取自机场[基线](../runs/flight/20261214-pillar12-control-ab/baseline_point_ema/summary.json)、[折翼复测](../runs/flight/20261214-pillar12-control-ab/baseline_06_retry/summary.json)、[首版](../runs/flight/20261214-pillar12-control-ab/upgraded_pillar12/summary.json)、[v2](../runs/flight/20261214-pillar12-control-ab/upgraded_pillar12_v2/summary.json)、[v3](../runs/flight/20261214-pillar12-control-ab/upgraded_pillar12_v3/summary.json)及海港[基线](../runs/flight/20261214-pillar12-harbor-ab/baseline_point_ema/summary.json)、[v3](../runs/flight/20261214-pillar12-harbor-ab/upgraded_pillar12_v3/summary.json)。松弛计数可查[首版塔台轨迹](../runs/flight/20261214-pillar12-control-ab/upgraded_pillar12/captures/19-tower-7892/direct/servo_trace.json)和[v3 建筑轨迹](../runs/flight/20261214-pillar12-harbor-ab/upgraded_pillar12_v3/captures/Building_013/direct/servo_trace.json)。
- 表3.7 按目标标识配对机场[基线](../runs/flight/20261214-research3-12target-e2e-ab/airport_baseline_e2e/summary.json)与[改进组](../runs/flight/20261214-research3-12target-e2e-ab/airport_upgraded_e2e/summary.json)、海港[基线](../runs/flight/20261214-research3-12target-e2e-ab/harbor_baseline_e2e/summary.json)与[改进组](../runs/flight/20261214-research3-12target-e2e-ab/harbor_upgraded_e2e/summary.json)。使用各目录 `captures/<目标标识>/direct/servo_trace.json` 中的部位阶段复算轨迹统计。配置与复飞状态见[运行脚本](../runs/flight/20261214-research3-12target-e2e-ab/run_benchmark.py)、[首轮日志](../runs/flight/20261214-research3-12target-e2e-ab/run.log)和[海港复飞日志](../runs/flight/20261214-research3-12target-e2e-ab/run_harbor_upgraded_retry.log)。

## 3.8　本章小结

本章从指定部位在图像中的有限跨度出发，将斜视构图、分辨占比和安全深度统一为有效观测域。由该域得到给定居中误差预算下的最小停距。当任务上限使完整区域与停距冲突时，相容性投影为中心调节保留空间，原始域评价仍独立保留。区域约束中对偏航通道的局部解耦降低了纵向边界反复驱动偏航的风险。

基于同一图像交互矩阵，速度扰动估计与采图时刻的新息检验共同支持视觉延迟前推。条件安全界刻画了扰动、解耦余项和松弛量造成的边界损失，局部实际稳定性分析进一步给出了稳态误差与终端观测区间相容的充分条件。离线结果显示，区域控制可以减少裁边，延迟前推和门控分别在中心跟踪与偏航平稳性上体现优势。在线仿真中严格停距确认和几何拍清均有改善，但原始区域入域、真实部位可见和任务级复核仍须分别检验。后续验证应固定同一组部位框，独立切换轴解耦、门控和预测保持，并在重复风场与真实机载时延下检验上述条件的适用范围。
