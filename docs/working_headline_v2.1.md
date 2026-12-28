# ICML 2027 论文大纲（v2.1 实验冻结定稿版 · Feature Freeze）

### 暂定标题（Working Title）
**Look Back to Act Forward: Physics-Calibrated World-Action Models via Coupled Test-Time Training**
*(备选副标题：Converting World-Model Prediction Errors into Search-Free Policy Calibration under Dynamics Shifts)*

### 核心科学假设（Central Scientific Hypothesis）
> **生成式策略适应未知物理动力学所需的交互复杂度，由动力学偏移的可辨识结构维度决定，而非动作空间维数。**
> *(The interaction complexity of adapting a generative policy to unseen dynamics is governed by the identifiable structure of the dynamics shift, rather than the dimensionality of the action space.)*
> 当生成式策略已能免搜索直出动作时，世界模型在部署期的核心价值无需依赖高延迟的前向想象规划——通过跨物理环境元学习一个连接“已执行动作预测残差”与“未执行候选动作速度场”的耦合快权重算子，智能体仅凭 **1～3 个交互块** 即可实现跨动作方向的多峰策略校准（*“向右推一次，学会如何向上推”*）。

---

### 1. Introduction（四段式结构）

* **第 1 段：推理时世界模型的角色之争**
  潜空间世界模型（JEPA-WMs）通过避免像素重建实现了紧凑动力学建模，近期世界动作模型（如 `LeWAM`）进一步将潜状态预测分支与流匹配（Flow Matching）动作分支联合训练。与此同时，`Fast-WAM` 提出了一个尖锐问题：*既然策略分支已能直接输出高质量动作，WAM 在部署时是否还需要世界预测分支？* 在训练与测试物理一致的标准基准上，测试时丢弃未来想象、仅保留动作分支直出即可维持成功率并大幅降低延迟。
* **第 2 段：未见物理动力学偏移下的现有路线瓶颈**
  然而，当部署环境发生**未观测物理动力学偏移**（负载质量/质心变化、接触摩擦突变、执行器增益衰减或关节旋转磨损）时，现有技术路线面临根本权衡：
  1. **隐式历史策略与无动力学监督快权重样本效率受限**：无记忆域随机化策略（`DR-LeWAM`）面对对称/多模态物理不确定性只能输出保守平均动作；依赖原始观测-动作历史的循环策略或键值自重建快权重（`RoboTTT`）未借助预训练世界模型剥离标称状态演化，在有限元训练预算下需从高维混杂状态转移中重新分离背景动力学与物理失配。
  2. **事后测试时微调受困于高延迟或缺乏跨动作迁移先验**：`AdaJEPA`、`JEPA-TTT`、`sft-JEPA` 在测试时微调世界预测器，但必须耦合慢速在线搜索/求逆规划，且单回合事后梯度受限于状态主导切线核（`sft-JEPA` 观察到 91% 收益仅来自常数平移）与已执行动作张成的低秩子空间；而共享主干/视频专家的事后 LoRA 微调（如 `WorldAgen`、`LoCo-WAM`）要么依赖探索回合与分钟级参数更新，要么仍需前向视频想象，均未显式学习从单一已执行方向误差向**未执行正交动作方向**的即时控制迁移。
* **第 3 段：本文核心洞察与方法（Look Back to Act Forward）**
  我们重新定义了世界模型在免搜索推理时的角色：**放弃向前想象搜索，转向向后自监督校准**。基于轻量 `LeWAM`，我们提出 **`PhyTTT-WAM`**：在锚定潜空间上引入连接世界分支与动作流分支的**耦合快权重算子（Coupled Fast-Weight Operator）**。每执行完一个动作块，模型扣除世界分支的标称预测得到一步动力学残差，以自适应步长梯度写入快权重（`Write-via-Dynamics`）；在下一步动作流去噪时，以当前潜状态与**候选带噪动作**为查询调制整个流时间 $s \in [0,1]$ 的速度场（`Read-via-Flow`）。这使得模型不仅能在运动学偏移下实施连续动作补偿，更能在复杂接触偏移下于流积分早期重分配多峰接触模式。
* **第 4 段：四层核心贡献**
  1. **少交互跨未执行动作方向的结构化泛化**：提出并验证生成式策略的少交互物理适应命题，阐明元学习读写核 $\langle \phi_K(\bm{z},\bm{a}), \phi_Q(\bm{z}',\bm{a}',s)\rangle$ 如何突破事后梯度更新在原始动作空间的正交零迁移限制（$\bm{a}^\top\bm{a}'=0$），并建立可辨识条件、风险上界与无结构扰动信息论边界（Proposition 1, Theorem 1–2）。
  2. **世界模型部署期新范式（免搜索残差校准）**：通过 `Write-via-Dynamics, Read-via-Flow` 算子将已执行动作的世界预测残差在 `<2ms` 内直接转化为免搜索流策略的速度场修正，并证明流速度场调制相比动作后处理映射在多峰接触模式切换上的独特优势。
  3. **零特权泄漏的双层物理随机化序列元训练协议**：设计兼顾“精确可逆执行器重标注（零采集成本）”与“特权专家接触轨迹采集（训练期严格屏蔽特权标签）”的防捷径序列动作强制（Sequence Action Forcing + TBPTT）训练框架。
  4. **严格公平基线与因果机理审计**：在同分布随机化训练设定下，通过未执行正交方向反事实探测、残差符号反转因果干预与受控记忆架构拆解，确立方法的机理证据与失败边界。

---

### 2. Related Work（三条脉络，精准卡位最新文献）

* **2.1 Latent World Models & World-Action Models (WAMs)**
  梳理 `DINO-WM`、`V-JEPA 2-AC`、`LeWorldModel` 到联合训练潜动力学与流策略的 `LeWAM`，以及指出分布内测试可跳过未来想象的 `Fast-WAM`。结合无锚点自预测的慢特征退化理论（Sobal et al., 2022; Chen, 2026 `[2612.26987]`），阐明在冻结/锚定编码器标尺上提取扣除标称预测后的动力学残差的必要性。
* **2.2 Test-Time Training for World Models & Policies**
  系统对比两类现有 TTT 路线：(i) **事后世界模型微调 + 规划**（`AdaJEPA`、`JEPA-TTT`、`sft-JEPA`）依赖高延迟在线动作搜索且缺乏跨动作方向先验；(ii) **共享主干或视频专家事后 LoRA 微调**（`PAD`、`WorldAgen` 的探索采集 + 分钟级共享主干 LoRA 更新；`LoCo-WAM` 的视频专家 LoRA 长上下文扩展 + 前向视频想象）。明确本文核心差异：**免探索回合、免前向想象、毫秒级（1～3 交互块）**，且通过元训练显式优化跨动作方向的残差-控制耦合算子，而非依赖预训练权重的偶然参数共享。
* **2.3 Meta-RL, Online System Identification & Fast-Weight Memory**
  正面衔接 `UP-OSI`、`RMA`、循环自适应策略（Meta-RL）与序列快权重记忆（`RoboTTT`、`VANE`）。澄清两点核心边界：(i) 相比在训练期直接监督特权环境编码器的 `RMA`，本文仅利用纯视觉-动作流的世界预测残差实现无特权自监督辨识；(ii) 从信息论数据处理不等式看，残差虽为历史转移的确定性函数，但扣除预训练标称动力学 $f_z$ 充当了**物理偏移辨识的控制变量（Control Variate）**，剥离了任务背景状态演化，显著降低了有限元训练样本下的适应复杂度。

---

### 3. Method（无漏洞数学闭环 + 防泄漏训练协议）

#### 3.1 问题建模与锚定潜空间动力学残差（Problem Setup）
* **结构化动力学偏移族**：环境动力学 $P_\psi(s_{t+1} \mid s_t, a_t)$ 由潜物理参数 $\psi \in \Psi \subset \mathbb{R}^p$（$p \ll d_a d_z$）控制。元训练采样 $\psi \sim \Pi_{\text{train}}$，部署时面对未知且可跨回合跳变的 OOD 参数 $\psi_{\text{test}}$。
* **标称预测扣除残差**：基于锚定编码器 $\bm{z}_t = \mathrm{Enc}(\bm{o}_t)$，`LeWAM` 主干含标称潜动力学预测器 $f_z(\bm{q}_{t+K}^z; \bm{z}_{\le t}, \bm{A}_{t,K})$ 与标称动作流速度场 $f_a(\bm{A}_{t,C}^{(s)}; s, \bm{z}_{\le t}, \bm{c}_t)$。上一动作块 $\bm{A}_{t-K,K}$ 执行并观测到 $\bm{o}_t$ 后，一步世界预测残差为：
  $$\bm{r}_t = \mathrm{sg}(\bm{z}_t) - f_z(\bm{q}_t^z; \bm{z}_{\le t-K}, \bm{A}_{t-K,K}) = \Delta_{\text{phys}}(\bm{z}_{t-K}, \bm{A}_{t-K,K}; \psi) + \bm{\xi}_t$$
  预训练 $f_z$ 先行扣除与 $\psi$ 无关的标称状态演化，使 $\bm{r}_t$ 在信噪比上直接聚焦于动作触发的动力学失配 $\Delta_{\text{phys}}$。

#### 3.2 耦合快权重算子与跨动作迁移核（Write-via-Dynamics, Read-via-Flow）
定义快权重算子 $M(\cdot; W_t): \mathbb{R}^{d_k} \to \mathbb{R}^{d_v}$（默认采用低开销 `TTT-Linear` 或带 LayerNorm 的 2 层 `TTT-MLP`），回合初重置为元学习初值 $W_0$：

1. **动力学残差写入（Backward Write，带先验扣除与自适应步长）**：
   构造状态-动作键 $\bm{k}_t = \phi_K(\bm{z}_{t-K}, \bm{A}_{t-K,K})$ 与残差值 $\bm{v}_t = \phi_V(\bm{r}_t)$，最小化局部损失 $\ell_t(W) = \frac{1}{2}\|M(\bm{k}_t; W) - \bm{v}_t\|_2^2$：
   $$W_t = W_{t-K} - \eta(\bm{k}_t)\nabla_W \ell_t(W_{t-K}), \qquad \text{线性特例： } W_t = W_{t-K} + \eta(\bm{k}_t)\big(\bm{v}_t - W_{t-K}\bm{k}_t\big)\bm{k}_t^\top$$
   其中输入相关学习率 $\eta(\bm{k}_t) = \eta_{\max}\sigma(w_\eta^\top \bm{k}_t + b_\eta)$ 自动吸收单步最优有效步长（无需在同一转移上重复冗余线性内循环）。
2. **候选动作条件流速度场读取（Forward Flow Read）**：
   在流 ODE 积分的每个去噪步 $s \in [0,1]$，仅以当前状态、候选带噪动作与流时间构造查询 $\bm{q}_t^{(s)} = \phi_Q(\bm{z}_t, \bm{A}_{t,C}^{(s)}, s)$（**严格不直接拼接历史动作序列**，杜绝绕过残差的历史动作分布捷径）：
   $$\hat{\bm{v}}_{t,C}^{(s)}(\bm{A}_{t,C}^{(s)}; W_t) = f_a(\bm{A}_{t,C}^{(s)}; s, \bm{z}_{\le t}, \bm{c}_t) + \tanh(\bm{\alpha}_a) \odot \psi_a\big(M(\bm{q}_t^{(s)}; W_t)\big)$$
   *跨动作迁移的核心机制解释*：在线性快权重零初值简化下，一步写入后的读取响应为：
   $$M(\bm{q}_t^{(s)}; W_1) = \eta(\bm{k}_1)\,\phi_V(\bm{r}_1)\,\underbrace{\big\langle \phi_K(\bm{z}_0, \bm{a}_0),\; \phi_Q(\bm{z}_1, \bm{a}_1^{(s)}, s)\big\rangle}_{\text{元学习跨动作方向迁移核 } \mathcal{K}_\theta(\bm{a}_0 \to \bm{a}_1^{(s)})}$$
   普通线性梯度更新受限于原始动作内积 $\langle \bm{a}_0, \bm{a}_1\rangle$（正交方向恒为零），而元训练赋予 $\mathcal{K}_\theta$ 非对称双线性结构，使得即使 $\bm{a}_0^\top \bm{a}_1^{(s)} = 0$，仍可输出精确非零补偿；同时因 $\bm{q}_t^{(s)}$ 显式依赖 $s$ 与 $\bm{A}_{t,C}^{(s)}$，算子可在 $s \approx 0$ 处改变多峰流速度场的分岔盆地（实现接触模式切换），而非仅对已坍缩的单一采样动作做局部微扰。
   *(注：门控 $\bm{\alpha}_a$ 采用 $\pm 0.05$ 小非零初始化配合 $\psi_a$ 小方差初始化以保证首步梯度畅通；同步校准世界预测支持规划作为可选扩展置于附录。)*

#### 3.3 理论分析：可辨识性、实现能力与多峰流风险界（三段式严密拆分）
考虑局部控制仿射动力学 $\bm{z}_{t+K} = g(\bm{z}_t) + \big(B_0(\bm{z}_t) + \Delta B(\psi)\big)\bm{a}_t + \bm{\xi}_{t+K}$。

* **Proposition 1（无结构事后微调的核偏置退化与正交零迁移）**：
  1. 对一般预测器 $f_\theta(\bm{z}, \bm{a})$，单步事后微调的一阶修正满足 $\Delta f_\theta \approx \eta(K_{\text{state}} + K_{\text{action}})\bm{r}$；当状态核占优 $\|K_{\text{action}}\|/\|K_{\text{state}}\| \le \delta \ll 1$ 时，不同候选动作间的修正差异以 $O(\delta)$ 退化为常数偏置；
  2. 对稠密线性控制层 $\Delta B_1 = \eta \bm{r}\bm{a}^\top$，在任意未探测正交子空间 $\bm{a}' \perp \mathrm{span}(\bm{a}_{1:m})$ 上恒有 $\Delta f(\bm{z}, \bm{a}') = \bm{0}$。
* **Theorem 1（共享物理子空间的少交互统计可辨识性与正交下界）**：
  设物理偏移展开于 $p$ 维共享基底 $\Delta B(\psi) = \sum_{i=1}^p \psi_i B_i$（$p \ll d_a d_z$），记 $m$ 步交互的块激励矩阵为 $H(\bm{a}_{1:m}) \in \mathbb{R}^{m d_z \times p}$。
  1. *少交互可辨识性（$m \ll d_a$）*：只要 $\sigma_{\min}(H(\bm{a}_{1:m})) \ge \gamma > 0$，最小二乘估计满足 $\mathbb{E}\|\hat{\psi}_m - \psi\|_2^2 \le \sigma_\xi^2 / \gamma^2$。*精确大角度旋转实例*：平面精确旋转 $R(\theta) - I_2 = (\cos\theta - 1)I_2 + \sin\theta J_2$ 严格位于 $p=2$ 维线性基底 $\{I_2, J_2\}$ 中；对**任意单个**非零动作 $\bm{a}_1 \neq \bm{0}$，激励矩阵 $H(\bm{a}_1) = [\bm{a}_1,\; J_2\bm{a}_1]$ 两列严格正交且满秩（$\sigma_{\min}(H(\bm{a}_1)) = \|\bm{a}_1\|_2 > 0$），故无需任何小角度近似，**仅 $m=1$ 次交互即可全局唯一辨识任意旋转角 $\theta \in (-\pi, \pi]$**！
  2. *无结构扰动的正交动力学不确定性下界*：若 $\Delta B$ 服从各向同性高斯先验 $\mathcal{N}(0, \sigma_B^2 I)$（无跨方向共享结构），则在 $m < d_a$ 时，对任意正交未执行动作 $\bm{a}' \in \mathrm{span}(\bm{a}_{1:m})^\perp$，其动力学响应的后验条件方差恒保持先验方差 $\sigma_B^2 \|\bm{a}'\|_2^2$（零信息增益）；在非退化二次型控制代价下，任何因果自适应策略在该正交方向上的超额控制风险无法低于无适应基线。
* **Theorem 2（快权重表达实现与条件动作流传输风险界）**：
  在 Theorem 1 可辨识条件下，若目标策略速度场 $v_\psi^*(\bm{A}^{(s)}, \bm{z}, s)$ 关于潜物理参数 $\psi$ 局部 Lipschitz（涵盖精确线性推前 $\pi_\psi = (T_\psi^{-1})_\# \pi_0$ 及分段光滑多峰速度场调制），则存在元参数 $(\phi_K, \phi_V, \phi_Q, \psi_a, W_0)$ 使得经 $m$ 步快权重更新后的条件流匹配速度场风险满足：
  $$\mathcal{R}_{\text{flow}}(\hat{v}(\cdot; W_m), v_\psi^*) \le C_1 \frac{\sigma_\xi^2}{\gamma^2} + \varepsilon_{\text{approx}}^2$$
  因此，当跨域策略速度场方差 $\mathrm{Var}_\psi(v_\psi^*) > C_1 \sigma_\xi^2/\gamma^2 + \varepsilon_{\text{approx}}^2$ 时，适应后策略严格优于冻结标称策略与域随机化平均策略 `DR-LeWAM`（其不可消除下界为 $\mathrm{Var}_\psi(v_\psi^*)$）。

#### 3.4 零泄漏双层动作监督与序列元训练协议（Leak-Free Supervision & TBPTT）
针对“不同物理环境下的正确补偿动作监督 $\bm{A}_{t_l,C}^*$ 从何而来且不泄漏域标签”这一关键问题，建立双层协议：
1. **Tier A — 精确可逆执行器重标注（零仿真重采成本，覆盖旋转/增益/偏置/耦合偏移）**：
   直接复用 `LeWAM` 原有离线多峰轨迹 $\{(\bm{o}_t, \bm{u}_t, \bm{o}_{t+K})\}$：采样回合变换 $T_\psi$，令监督动作为 $\bm{a}_t^* = T_\psi^{-1}(\bm{u}_t)$。由于 $T_\psi(\bm{a}_t^*) = \bm{u}_t$，环境物理转移严格保持原轨迹 $(\bm{o}_t \to \bm{o}_{t+K})$（完美保留原数据集多峰分布），而标称世界模型输入 $\bm{a}_t^*$ 时自动产生精确动力学残差 $\bm{r}_{t+K}$。
   *防动作分布捷径（Anti-Shortcut）*：除架构上禁止 $\phi_Q$ 直接读取历史动作外，序列首块 $l=0$ 以 $50\%$ 概率输入**未补偿标称/探索动作前滚一步**以产生与部署期一致的首步盲执行残差 $\bm{r}_1$。
2. **Tier B — 特权专家离线采集（覆盖非可逆接触动力学：质量、摩擦、关节阻尼）**：
   当质量或摩擦改变引发接触模式切换（非全局动作变换可逆）时，在 MuJoCo 中使用**知晓仿真真值 $\psi$ 的特权专家/规划器**离线生成成功轨迹。**严格披露隔离边界**：特权 $\psi$ 仅用于离线数据生成，元训练与测试期的模型输入全程不含任何特权物理量。
3. **Sequence Action Forcing 与 TBPTT 损失**：
   在同物理域连续 $L$ 个块级转移（$L=4$ 或 $8$）上独立采样 $s_l \sim \mathcal{U}(0,1)$，跨片段边界对 $W_{t_L}$ 截断梯度，并对尚未观测残差的 $l=0$ 步动作损失降权（$w_0 = 0.1, w_{l\ge 1} = 1.0$）：
   $$\mathcal{L}_{\text{meta}} = \frac{1}{L}\sum_{l=0}^{L-1} \Big( w_l \mathcal{L}_{\text{act}}(\bm{A}_{t_l, C}^*; W_{t_l}) + \lambda_{\text{base}}\mathcal{L}_{\text{dyn}}^{\text{base}} + \lambda_{\text{cal}}\mathcal{L}_{\text{dyn}}^{\text{cal}}(W_{t_l}) \Big)$$

---

### 4. Experiments（聚焦高信息量对照 · 严控 21 天工程量）

#### 4.1 实验设置、OOD 偏移套件与公平性铁律
* **评测环境**：(1) *Goal-Conditioned*：`OGBench`（`Scene`, `Puzzle`, `Cube`）与 `Push-T / PushObj`；(2) *Goal-Agnostic Contact-Rich*：`LeWAM` 无目标图操作（`ToolHang`, `Transport`, `DrawerCleanup`）。
* **严格 OOD 物理隔离**：训练期在温和分布 $\Pi_{\text{train}}$ 采样，测试期评估未见极端偏移（`sft-JEPA` 四大执行器偏移 `R60`, `O0.3`, 逐回合随机旋转 `WR±60`, 衰减偏置 `G0.5+OE`，以及接触密集环境下的 $3\times\sim 5\times$ 超重质量与 $0.2\times$ 低摩擦打滑）。
* **同数据公平基线**：所有表格强制包含使用**完全相同物理随机化数据**训练的 `DR-LeWAM`。

#### 4.2 主实验一：与世界模型及共享主干事后 TTT 的对比（Table 1）
* **对比方法**：`Frozen LeWAM`、`DR-LeWAM`、`AdaJEPA`、`JEPA-TTT-EC`、`sft-JEPA`（世界微调+在线规划），以及同随机化底座上的 **`Post-hoc LoRA-TTT`**（统一代表 `WorldAgen` / Structured Post-hoc TTT 式的测试时世界损失 LoRA 微调直出），对比免搜索 **`PhyTTT-WAM`**。*(校准后叠加梯度规划的结果放入附录，保持正文“免搜索直出”叙事纯粹。)*
* **核心指标**：成功率 `SR (%)`、前 3 块快速适应率与单步决策延迟 `Latency (ms)`（验证 **20～40× 推理加速** 与逐回合跳变 `WR±60` 下的少交互绝对优势）。

#### 4.3 主实验二：无目标图接触操作与受控记忆架构拆解（Table 2）
* **Part A（无目标图接触密集操作，`AdaJEPA`/`sft-JEPA` 无法适用）**：在 `ToolHang`, `Transport`, `DrawerCleanup` 的质量/摩擦 OOD 偏移下对比 `Diffusion Policy`, `Frozen LeWAM`, `DR-LeWAM`, `RoboTTT-KVB`, `PhyTTT-WAM`。
* **Part B（受控四因子架构拆解，精选 `Scene` 与 `Push-T` 两个环境，严格对齐主干、数据与参数量）**：
  * `History-GRU`（原始历史转移 + GRU，检验无显式世界残差的样本效率差距）
  * `Residual-GRU`（相同世界模型残差 + GRU，检验残差信号本身 vs 快权重双线性读写核）
  * `RoboTTT-KVB`（自重建快权重，检验动力学残差信号必要性）
  * `Post-hoc LoRA-TTT`（有结构随机化底座、无跨步元训练，检验序列元训练必要性）
  * **`PhyTTT-WAM`**（世界残差 + 元耦合快权重，同步对比 1～3 步交互与有限元训练样本量 $25\%/50\%/100\%$ 下的适应效率）

#### 4.4 两大标志性科学机理实验（Figure 3 — 冲击高分的核心图表）
* **Figure 3a（“向右推一次，校准向上推”：未执行方向反事实泛化 — 验证 Theorem 1）**：
  智能体仅执行 **1 次 $+x$ 方向动作**并更新 $W_1$，冻结仿真状态离线探测 $+x, -x$ 及**正交未执行方向 $\pm y$** 上的流生成误差与一步控制效果，横向对比四类物理结构：`共享增益`、`二维精确旋转`、`各轴独立增益`、`无结构随机矩阵`。直观呈现结构化偏移下的正交迁移成功与无结构矩阵下的理论失败边界。
* **Figure 3b（保持历史不变的世界残差因果干预）**：
  固定完全相同的视觉观测、动作历史与流采样噪声种子，仅干预写入残差 $\bm{r}_t$：`真实残差`、`清零`、`随机打乱`、**`替换为相反旋转角（-θ）的残差`**、`纯背景像素扰动`。展示替换为 $-\theta$ 残差时策略动作补偿方向精准反转。

#### 4.5 关键消融实验（Table 3 — 含流速度场调制 vs 动作后处理的关键对照！）
1. **`Read-via-Flow`（流速度场去噪期调制）vs `Post-Action Adapter`（生成动作后直接补偿 $\bm{a}_{\text{corr}} = \bm{a}_{\text{base}} + h(\bm{z}_t, \bm{a}_{\text{base}}, W_t)$）**：验证两者在纯运动学旋转 `R60`（满足全局线性推前）上表现接近，但在**多峰接触操作（低摩擦/超重 `Push-T`、`ToolHang`）上 `Read-via-Flow` 显著占优**（证明流早期多峰接触模式重分配不可被事后局部动作映射替代！）。
2. **残差控制变量价值与潜空间锚定**：标称扣除残差 $\bm{r}_t$ vs 未扣除裸潜态 $\mathrm{sg}(\bm{z}_t)$ vs 测试时放开视觉编码器微调（复现慢背景坍缩）。
3. **快权重形式与元训练窗口**：`TTT-Linear`（自适应步长 $\eta(\bm{k}_t)$）vs 2 层 `TTT-MLP`；序列长度 $L \in \{1, 2, 4, 8\}$。
4. **视觉编码器通用性**：`LeWAM` 原生 ResNet+SIGReg vs 冻结 `V-JEPA 2.1`。
