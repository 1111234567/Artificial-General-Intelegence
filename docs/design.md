# 项目核心设计文档：目标原则、极简图架构与无读出统一空间组织

> **本页专注架构设计、数学定义与演进决策，不堆砌具体实验跑分表格。**（更新于 `2026-12-05`）  
> - **实验实测全表与原始汇总**：[minimal-graph-v1（减法与底牌）](evidence/minimal-graph-v1/README.md) · [minimal-graph-v2（照妖镜 A/B + 对称 Q-TD）](evidence/minimal-graph-v2/README.md) · [spatial-readout-free-v1（空间蓝图与无读出组织）](evidence/spatial-readout-free-v1/README.md) · [true-step-act-wb-v1（真步进稠密基线）](evidence/true-step-act-wb-v1/README.md) · [minimal-flow-toy-v1（无补丁守恒流场玩具）](evidence/minimal-flow-toy-v1/README.md) · [**highres-fluid-v1（无界高分辨率空间流场）**](evidence/highres-fluid-v1/README.md) · [实验总索引](experiments.md)；  
> - **全部缩写、数学符号与变量字典**见 [全仓参数与符号总定义表 `graph-parameter-terms.md`](graph-parameter-terms.md)；项目概览与当前开放问题见 [README.md](../README.md)；文献核验见 [reference.md](reference.md)；历史早期档案已封存于 Git Tag `archive/pre-v3-2026-12-01`。

---

<a id="研究目标"></a>
<a id="愿景建议与证据的层次"></a>

## 一、核心目标、五词原则与七条死规矩

我们要构建和验证的核心问题已剥离多余的生物学拟真，收敛为**五个极简支柱**：

> **极简压缩基因 -> 稀疏有向循环图 -> 成年纯局部自修改 -> 全程零反向传播 -> 零样本可扩容**
>
> 即：**一个出生时没有任何任务记忆的稀疏有向循环图，能否只靠极少数全局与分块基因标量初始化出边连接和局部改写规则，在断掉全部反向传播的连续无重置生活流里，只用局部状态与局域信号边行动边自我重塑——让图内循环动力学与内部边自修改真正担起时序计算与表征重组重任，并在节点规模放大时零重训直接迁移？**

明确放弃两条曾走偏的复杂化路径：
- **放弃生物学拟真（No Bio Cosplay）**：不以模拟 Dale E/I 强制极性、GABA 2 阶分流电导、多巴胺/去甲肾上腺素 ODE、RC 电导多亚步积分或空间反应扩散 GRN 为目的；一切机制取舍完全由数学必要性与受控因果消融决定。
- **放弃无依据对称假设**：图的内部循环与接口拓扑本质是一般**有向**稀疏图，不强加无向对称限制。

为了防止模型靠外部提示、多辅助损失或低成本替代方案蒙混过关，以下**七条死规矩**约束所有主线研究：

1. **脑主体必须是带状态的稀疏有向循环图，且必须用基线证明其不可替代**  
   隐藏状态 `h` 跨拍连续演化，图连通包含 `S -> I`、`I -> I`、`M -> I`、`I -> M`。必须长期并跑**无循环单点门控靶子（`NoRec_8_diag`）**与**仅读出可塑靶子（`ReadoutOnly_12`）**作对照；凡主模型没拉开实质差距，一律视为该图动力学/内部塑形尚未真正派上用场。
2. **基因组极简、每次出生随机重抽、严禁继承任务权重**  
   基因仅编码低维宏观标量规律，参数量远小于成年边槽位。每次运行按全新 `birth_seed` 从零重抽稀疏连接与初值权重，严禁跨生命迁移具体任务权重。
3. **成年期彻底断奶，100% 关闭反向传播与离线回放**  
   演化搜索仅限隔离开发种子（`5101..5105`）；一旦进入成年生命与留出测试集（`5201..5220`），全程在 `torch.no_grad()` 下纯前向逐拍推进，严禁梯度反向传播、离线回放队列与测试期演化微调。
4. **严禁任务/时代边界提示，必须通过纯 FP32 双端排列精确等变与阴性对照**  
   连续流不断电、不重置状态、不传入 `era_id`；必须在关闭 TF32 的纯 FP32（`allow_tf32=False`）下同时随机打乱感官端口与动作通道通过 `dual_perm_max_diff == 0.0`（或 `< 1e-5`）检验，并在奖赏置乱（`shuffled_reward`）与去塑性下退化。
5. **等预算诚实配对，输掉或打平的简化组必须正面置顶**  
   一切对照必须在开发演化预算与世界种子集上严格拉平，使用 $2^{20}$ 精确配对置换与 Holm-Bonferroni / BH-FDR 多重校正配合多随机种子重复检验，严禁挑有利切片 hide failure。
6. **把“瞬时状态记忆”、“突触持久学习”和“长程防饱和/零样本扩容”拆开做因果检验**  
   任何合格底盘必须独立经受无惩罚省略、等待态清零（`zero_h_wait`）、恒定代谢税平移、25% 细胞随机损伤、脑死亡零偏置校验、跨倍长寿命稳态检验以及 `N=32..128` 零样本规模曲线。
7. **绝不硬写显式感官预测拐杖（禁止外加感官预测头 / 重建误差）**  
   **严禁**手写独立感官预测器 `||W_pred h - x_{t+1}||^2` 作为辅助损失或隐藏层强加局部误差来源。强制预测原始输入极易陷入白噪声波动与周期无意义灯柱的 **Noisy TV 陷阱**，且破坏统一图的极简性。智能体对未见未来的预判应当由生存奖惩与无反传局部信用原语**自发演化涌现**。

<a id="目标假说与实现选择"></a>

### 经验与因果验证口径

本项目把**参数**统一定义为全部偏置、接线和权重，并在发育模型中严格区分**压缩基因组参数**与**出生重抽的成年边槽位**（详尽计数口径见 [graph-parameter-terms.md](graph-parameter-terms.md)）。保留运行状态、保存旧经历、更新长期连接是三件不同的事，必须用控制干预拆开验证：

| 要分清的问题 | 有说服力的检验 |
|---|---|
| 这一条命令是否被记住 | 提示出现一次，此后保持相同输入和回执。只交换等待中途的内部状态，或按延迟前 `zero_h_wait` / `zero_h_on_delay` 清空瞬时活动，看后续行动是否随之改变。 |
| 一个技能是否真的学会 | 在隔离留出世界上让模型不断电自行启动、等候、试探和出手，同步验证纯 FP32 双端端口置换等变（`dual_perm`）与反馈置乱阴性对照（`shuffled_feedback`）。 |
| 旧规则是否保住 | 先确认撤出前已习得，继续练习其他规则，在旧规则突袭回访的前几步直接复测（如 `old_return_first3_acc` 与 `revisit_first4_acc`），并与亚群定向静默对照。 |
| 旧经验是否帮助学新事物 | 让新规则与旧规则部分重合、部分冲突。同基因参数、同边槽位、同训练预算比较有相关前史与无相关前史、真循环/内部塑形组与无循环/仅读出对照。 |

---

<a id="路线演进与放弃手工补丁的原因"></a>

## 二、设计演进脉络

1. **手工补丁期（`self-evolving-v1 ~ v6`）**：依次探索过正交投影防遗忘、快慢权重双分、好奇心探索与双隔室树突（详见 [v6 报告](evidence/self-evolving-v6/README.md) 与 [外标基线](evidence/continual-standard-v1/README.md)），查明逐点加补丁始终存在“此消彼长”天花板，促使路线转向基因发育。
2. **生物拟真发育期（`genomic-agent-v1 / v2 / v3`）**：[v2](evidence/genomic-agent-v2/README.md) 对齐了等参对照；[v3 阶段 1.5](evidence/genomic-agent-v3/README.md) 因自审暴露出 `8` 项隐性脚手架于 `2026-12-02` 标作历史作废，随后在 [v3_genome.py](../experiments/genomic_agent/v3_genome.py)、[v3_organism.py](../experiments/genomic_agent/v3_organism.py) 与 [v3_cuda_kernel.py](../experiments/genomic_agent/v3_cuda_kernel.py) 重建了清零拐杖的四方程生物 RC 版，但仍留有近 280 维生理机制拟合。
3. **去生物化极简减法期（`2026-12-03`，`minimal-graph-v1`）**：暂缓对 `v3_*.py` 动刀，独立编写极简无反传步核 [minimal_cuda_kernel.py](../experiments/genomic_agent/minimal_cuda_kernel.py) 与三套递进消融实验，把承重部件压清到核心骨架，并用 `NoRec_8_diag` 彻底测清“原世界太简单 + 原底盘三硬伤”（见 [minimal-graph-v1 证据报告](evidence/minimal-graph-v1/README.md)）。
4. **照妖镜基准与 1 跳对称参考底盘（`2026-12-03`，`minimal-graph-v2`）**：建立 [litmus_worlds.py](../experiments/genomic_agent/litmus_worlds.py)（时序分心 XOR `mirror_a` 与高维噪海漂移 `mirror_b`）及 5 步 `Q-TD` 步核 [minimal_v2_kernel.py](../experiments/genomic_agent/minimal_v2_kernel.py)，首次把无循环与仅读出基线在严格统计下拉开大差距；但同时审出该底盘依赖 1 跳对称回传 $W_{MI}^T$ 与 `mirror_a/b` 的 `2/4` 动作盲猜漏洞（见 [minimal-graph-v2 证据报告](evidence/minimal-graph-v2/README.md)）。
5. **Route-B 空间高斯场局域探索与特权读出证伪（`2026-12-03`，`spatial-local-probe`）**：引入 `2D` 圆柱流形 $(z_i, c_i) \in [0, 1] \times S^1$、有序 $G=4$ 高斯发育蓝图与全融合 L2 常驻核 [spatial_local_kernel.py](../experiments/genomic_agent/spatial_local_kernel.py)（提速 ~`6.4×`），同时搭建 4 动作严格平衡的 `mirror_s`；结果 `SpatialB_FrozenInternal` 直接与 `SpatialB_Blueprint_G4` 打平，正面证明独立特权读出层 `W_MI` 本身就是最大偷懒拐杖（见 [spatial-readout-free-v1 Part I](evidence/spatial-readout-free-v1/README.md)）。
6. **无读出统一空间组织（`2026-12-03`，`readout-free-probe`）**：**彻底砍掉 `W_MI` 与独立 `TD(0)` 价值头**，构建全同构阵列 $N_{\text{tot}} = N_{\text{int}} + A$（[readout_free_kernel.py](../experiments/genomic_agent/readout_free_kernel.py)）及 `3 信号 + 13 噪` 4 动作平衡试金石 `mirror_b4`，结合尺度不变稀疏正半波 RMS 侧抑制 `u_rms_pos` 与逐边 `Edge-RMS` 步长自校准，首次实现**零权重回传、零特权读出**下纯局域 `Hebb` 在高噪海中的真实内部去噪（`SNR` 超越对称回传组）（见 [spatial-readout-free-v1 Part II](evidence/spatial-readout-free-v1/README.md)）。
7. **极简真步进稠密基线与无补丁守恒流场校验（`2026-12-04`，`true-step-act-wb-v1` & `minimal-flow-toy-v1`）**：先在全连接直连 [unified_tissue_kernel.py](../experiments/genomic_agent/unified_tissue_kernel.py) 实证极简 `3D/4D` 基因真展开深度与 `freeze_middle` 读出依赖边界（见 [true-step-act-wb-v1](evidence/true-step-act-wb-v1/README.md)）；随后在独立原型 [minimal_flow_toy.py](../experiments/genomic_agent/minimal_flow_toy.py) 验证三方程质量守恒流场 + $G=3$ 核团发育 + 流场潮汐驱动，证实纯零反传局部演化的极限与 `BPTTBoot` 先验记忆依赖（见 [minimal-flow-toy-v1](evidence/minimal-flow-toy-v1/README.md)）。
8. **高分辨率无界全演化空间流场（`2026-12-05`，`highres-fluid-v1`）**：在前导 Metropolis 核流体 [kernel_fluid_probe.py](../experiments/genomic_agent/kernel_fluid_probe.py) (`N_mid=64, D=8`) 之上彻底拆除分辨率瓶颈与**全部参数人工上下界**，以高速 v2 NVRTC 内核 [highres_fluid_kernel.py](../experiments/genomic_agent/highres_fluid_kernel.py) 在 $N_{\text{mid}}=192, K_{\text{SYN}}=32, K_{\text{FL}}=32$（严格零直连 `s_to_m_shortcuts=0`）演化时间深度 $D \in \mathbb{Z}_{\ge 1}$ 与全物理/稳态参数，双世界实证 `3D_Fluid_Matched` 胜出 2D 且为 `mirror_b4` 唯一通过因果检验的架构，同时实证淘汰逐拍 Rademacher 节点微扰白噪声并暴露高维核团 `DEV` 过拟合陷阱与物理耦合参数冗余（见 [highres-fluid-v1](evidence/highres-fluid-v1/README.md)）。

---

## 三、现行极简有向图底盘的数学定义（`minimal-graph-v1`）

### 3.1 统一有向图与出生尺度归一化

全图顶点统一排布为 $V = P + N + A$（$S$ 感官端口 $P$、$I$ 内部节点 $N$、$M$ 动作端口 $A$），全部前向、状态更新与可塑性均封装在单次同步步进核 [minimal_cuda_kernel.py](../experiments/genomic_agent/minimal_cuda_kernel.py) 中：
- **拓扑邻接掩码 $A^{\text{valid}}$**：`I<-S`、`I<-M`、`M<-I` 保持密连，内部循环 `I<-I`（去自环）按演化连接概率 $p_{\text{conn}} \in (0.05, 0.95)$ 稀疏采样。
- **双层权重复合**：任意连接有效权重均由**出生固化随机骨架**与**成年就地改写增量**叠加而成：
  $$W_{\text{eff}} = W_{\text{init}} + W_d$$
- **$\mu$P 风格出生缩尺（支撑跨体量零样本迁移与损伤鲁棒性）**：各入度块的初值标准差按出生期望扇入平方根倒数缩放 $W_{\text{init}}[blk] \sim \mathcal{N}(0, \sigma_{\text{init},blk}^2 / d_{\text{exp},blk})$，可塑性学率按期望扇入倒数固定缩放 $\eta_{blk} / d_{\text{exp},blk}$——该扇入值在出生时固化，成年期遭遇细胞敲除或扩展 $N$ 时均不发生重标定漂移。

### 3.2 现行极简前向与 1 步因果可塑性方程

从最初 21 参原型中经严格消融保留 `5` 项承重组件并削去多余的 `E` 资格迹矩阵、1D 节点特征向量 $z_i$ 及冗杂调质通道后，15 参有向图基线（`Compact_15_fixT`，按 4 个有向块 `IS / II / IM / MI` 分别解码初值方差 $\sigma$ 与学率 $\eta$）定义如下：

1. **感官幅度门控状态积分**：
   $$s_i = \operatorname{sorted\_sum}_p(W_{\text{eff}}[i, p] x_{t,p}),\qquad u_i = s_i + \sum_{j \in I} W_{\text{eff}}[i, j]\,\tilde{h}_{t-1,j} + \operatorname{sorted\_sum}_m(W_{\text{eff}}[i, m] a_{t-1,m})$$
   $$\alpha_i = \sigma\!\big(w_a + w_c |s_i|\big),\qquad h_{t,i} = (1 - \alpha_i) h_{t-1,i} + \alpha_i \tanh(u_i)$$
2. **局部慢去直流均值**：
   $$\bar{h}_{t,i} = (1 - \alpha_{\text{ema}})\bar{h}_{t-1,i} + \alpha_{\text{ema}} h_{t,i},\qquad \tilde{h}_{t,i} = h_{t,i} - \bar{h}_{t,i}$$
3. **零参数纯突触自价值与在线 `TD(0)`**：
   $$Q_{t,m} = \sum_{i \in I} W_{\text{eff}}[m, i]\,\tilde{h}_{t,i},\qquad \pi_t = \operatorname{softmax}(Q_t / T),\quad (T=0.05)$$
   $$V_t = \operatorname{sorted\_sum}_m\big(\pi_{t,m} \cdot 2\tanh(0.5\, Q_{t,m})\big) + v_0,\qquad \delta_t = \operatorname{clip}\big(r_{t-1} + \gamma V_t - V_{t-1},\; -3,\; 3\big)$$
   $$v_0 \leftarrow \operatorname{clip}(v_0 + \alpha_v \delta_t,\; -3,\; 3)$$
4. **1 步严格因果局部权重改写（无资格迹、无反向梯度）**：  
   取上拍末端有效迹 $\text{tr}_{uv}(t-1) = \text{post}_u(t-1)\cdot\text{pre}_v(t-1)$，在当前惊奇调制与轻量防饱和衰减小步 $\rho_0 |\tanh(\delta_t)|$ 下就地更新并限幅于 $[-3, 3]$：
   $$W_{d,uv} \leftarrow \operatorname{clip}\!\Big(\big(1 - \min(0.99, \rho_0 |\tanh(\delta_t)|)\big) W_{d,uv} + \eta_{uv}\tanh(\delta_t)\,\text{tr}_{uv}(t-1),\; -3,\; 3\Big)\cdot A^{\text{valid}}_{uv}$$

**单拍严格因果 5 步执行序**（从 `t` 拍开始到结束，杜绝任何 `t` 与 `t-1` 下标混淆或未来信息泄漏）：  
`① 读入 x_t 与 r_{t-1} -> ② 用当前 W_eff = W_init + W_d 与上拍状态算 h_t、hc_t -> ③ 更新前读纯突触 V_t^pre 并算 delta_t、就地更新 v_0 -> ④ 严格只用上拍末端迹 tr(t-1) 更新 W_d -> ⑤ 用更新后 W_eff 读出 Q_t、采样 a_t、重算 V_t^post 并轮转 prev 缓存`。

### 3.3 诚实基准对照组的结构定义

为客观检验上述有向图究竟是否真正用上了“循环边”与“内部自修改”，设计并锁定两组剥离靶子：
- **`ReadoutOnly_12`（水库对照组）**：保留完整 $W_{\text{init}}$ 有向图（含 `I<-I` 与 `I<-M`），仅将内部三块学习率强制清零（$\eta_{IS} = \eta_{II} = \eta_{IM} = 0$），只允许读出层 `M<-I` 学习。
- **`NoRec_8_diag`（极端 8 参无循环靶子）**：物理切除图内所有循环边（$A^{\text{valid}}[I\leftarrow I]=0$）、动作回馈边（$A^{\text{valid}}[I\leftarrow M]=0$）、初始读出权（$W_{\text{init}}[M\leftarrow I]=0$）以及所有内部可塑性，使系统严格退化为**“随机感官展开 `W_IS` + 单节点事件门控锁存器 + `ema` 去直流 + 线性读出 TD(0)”**的 8 参数极限下界。

> 在当前基准流上的全部受控消融结论、9 项因果检验及长寿命对比数字均已移至 [minimal-graph-v1 证据报告](evidence/minimal-graph-v1/README.md)；结果显示，`NoRec_8_diag` 在现行基准与 OOD 迁移上均已打平甚至微幅占优（仅在 4 倍长寿命下出现读出边先触及 `3.0` 截断上限的迹象），彻底揭示了下节的两重根本瓶颈。

---

<a id="实现选择仍然开放"></a>

## 四、双重机理诊断与人工拐杖清零台账

### 4.1 为什么现有底盘用不上稀疏循环与内部自修改？—— 模型自身的三大结构硬伤

1. **硬伤一：单一感官门控把“内部循环时钟”一起掐死了**  
   更新律 `h_new = (1 - alpha_i) * h_old + alpha_i * tanh(s_sum + i_sum + m_sum)` 用同一个基于外刺激响度的开关 `alpha_i(|s_sum_i|)` 同时锁住了外部写入与内部循环。静默等待期 $\alpha_i \ll 1$ 直接将 `i_sum` 乘零停表，使图在无外部信号时无法进行多步推演或计数；外部信号一来又用 $\alpha_i \approx 1$ 瞬间覆写整颗节点，遇到与正信号等幅的无意义分心帧即失忆——系统完全缺乏根据内部上下文决定“写或不写”的控制能力。
2. **硬伤二：一刀切慢去均值抹杀跨时代上下文，且隐状态对奖惩全盲**  
   统一的 `hc = h - h_ema` 是时间常数固定在十余步的高通滤波器，强行清掉了单回合均值，代价是把任何跨回合维持规则语境的慢上下文削为零；同时前向积分对 `prev_reward` 与惊奇 `delta` 全盲，导致智能体无法在动态隐藏态中察觉成败转折、只能靠覆盖读出权重反复重启。
3. **硬伤三：内部自修改缺乏局部“信用方向盘”**  
   现行三因子律 `tanh(delta) * post * pre` 在读出层 `M<-I` 奏效，因为突触后活动 `a_m` 本身就是带探索噪声的 one-hot 责任指示器；然而在 `I<-S / I<-I / I<-M` 内部边上，全部内部节点仅共用同一全局 1-bit 标量 `delta`，没有各自独立的升高/降低归因方向。硬调高内部学率只会将随机展开的高维感官特征涂抹成低秩塌缩。

### 4.2 现有测试基准自身的三大简化要害

1. **单帧即线性可分**：`CUE` 本质只是 4 个离散组合状态，高增益随机投影进 `64` 维 `tanh` 后已直接可分，不逼出任何内部表征重组；
2. **等待期无等幅扰动且无需时序演算**：每回合本质仅需**采样保持**最后一帧有效快照，这恰好是单点漏桶锁存器在数学上的绝对最优域；
3. **规则切换无共享隐结构**：时代变迁接近独立重排查表，浅层读出层重学比维护内部状态迁移更省事。

### 4.3 “人工拐杖”清零与红线台账

| 审计条目 | 排除对象 | 设计定性与处置结论 |
|---|---|---|
| **1–8. 早期 `v3` 阶段 1.5 的 8 项隐性脚手架**（`2026-12-02` 清理） | 器官区块表与硬边界偏置、预布线调质语义通道、两遍 `h_pre` 反事实倒带、`logsumexp` 伪价值 / `r_avg` 均奖漂移 / 外挂动作偏置 `b_m`、免费全局方差压制与 `r_mem` 写扼流、负稳态目标与全局敲除重标定、分器官三分支可塑性 + 离散 `topk`、7 项人工拼盘适应度 | **永久废弃**（见 `v3` 历史作废提示）。 |
| **9. 显式感官预测头 / 预测重建损失**（`2026-12-03` 红线新增） | 独立感官预测矩阵与 `||W_pred h - x_{t+1}||^2` 作为辅助损失或隐藏层固定误差信号 | **明确禁止当成默认拐杖**：免疫不了白噪与无关周期信号导致的 Noisy TV 陷阱，也破坏单一有向图法则统一性。 |
| **10. 独立特权读出层 `W_MI`（高维浅层捷径）**（`2026-12-03` Route-B 实证新增） | 把带高学率重塑权的 `W_MI` 从统一神经组织剥离出去，仅靠高增益 `tanh` + 末层线性拟合直接出动作 | **正式剔除出主路线**：经 `SpatialB_FrozenInternal` 实证，只要 `W_MI` 存在，演化即拒绝训练内部循环与内部自修改；主线全面转向无读出统一阵列 $N_{\text{tot}} = N_{\text{int}} + A$。 |
| **11. 非满秩动作时代盲排除漏洞**（`2026-12-03` 基准审计新增） | 每时代只启用 4 个候选动作中的 2 个（如早期 `mirror_a` / `mirror_b`） | **降级为补充对照基准**：该设计会使 `omit_sensory` 盲猜仍拿 `0.43–0.49`；所有新生硬门槛评测统一改用严密 4 动作均衡的 `mirror_s` 与 `mirror_b4`（保证 `omit_sensory == 0.2500`）。 |

---

## 五、照妖镜测试谱系与统一无读出空间组织前沿设计

> [!NOTE]
> **当前演进态势声明**：`minimal-graph-v2`（1 跳对称回传参考底盘）、`spatial-local-probe`（Route-B）、`readout-free-probe`、`true-step-act-wb-v1`、`minimal-flow-toy-v1`、`highres-fluid-v1` 与 **`laminar-fluid-18d-v1`（减法层流矢量场 + 18D 解耦 Speciated SHADE）** 均已完成受控盲测与诊断验证；当前已完成“无密度/无对称流体图减法重构 + 18D 正交约简 + 动态隔离 `dev` + 延寿 `era_len=2400`”闭环并突破稠密直连基线，下一步物理攻关聚焦打破沿深度 $x \in [0, 1]$ 的 `O(h⁴)` 断流坍缩及提升 `rev4` 旧规则保持，待全项过关后再重构 `experiments/genomic_agent/v3_*.py` 正式落库。

### 5.1 照妖镜世界谱系：从 A/B 初版到 4 动作严格平衡试金石（`mirror_s` / `mirror_b4`）

1. **`mirror_a`（`TemporalXORDistractorWorld`, `P=12, A=4, T=2160`）**：`CUE1`（端口 `0..1` 反对称 `±1`）$\to d \in \{1,2\}$ 拍同能量干扰（端口 `2..3`）$\to$ `CUE2`（**复用同组端口 `0..1`**）$\to$ `READY` 提交时代映射的 $c_1 \cdot c_2$ 异或结果；从数学上将无循环 `NoRec_8_diag` 的时间异或上界锁死在可加极限。
2. **`mirror_b`（`SubspaceDriftWorld`, `P=16, A=4, T=1800, xor2_4act`）**：每时代仅 `2/16` 未知端口决定标签，其余 `14` 通道填等幅 `±1` Rademacher 白噪，逼出内部子空间权值重排 `SNR`。因 `mirror_a/b` 每时代只启用 2/4 动作，存在 `omit_sensory ~0.45..0.49` 漏洞，故进一步构造下述两大严格平衡基准：
3. **`mirror_s` / `mirror_s_long`（`StructuredRevisitWorld`, `P=16, A=4, T=1080 / 3600`）**：严格均衡使用全部 `4` 个离散动作且跨 `r0 -> r1 -> r0` 执行错排切换，将线性脊回归天花板压低至 `0.31`、`omit_sensory` 严格锁在 `0.2500`（`frozen_ro64_tanh = 0.9995`），专门检验无特权读出底盘仅靠自组织空间竞争能否拿下非线性组合。
4. **`mirror_b4`（`RotatingSubspace4ClassWorld`, `P=16, A=4, T=3600`）**：每时代仅 **`3` 个活跃输入通道**构成双异或 4 分类、其余 **`13/16`** 全为等幅随机噪点且 4 动作完全均衡，使线性脊回归仅 `0.244`、**固定 64 维随机特征 `frozen_ro64_tanh` 亦被压死至 `0.3555`**、`omit_sensory` 严格 `0.2500`，成为测试**真无反传内部去噪与跨时代重组**的最硬试金石。

### 5.2 已实证的参考天际线：`minimal-graph-v2`（1 跳对称回传 Q-TD 底盘）

面向解决 `minimal-graph-v1` 的三大结构短板，[minimal_v2_kernel.py](../experiments/genomic_agent/minimal_v2_kernel.py) 先行实证了保留对称权重转置回传的参考底盘（仅作机制上限标尺）：
- **前向线性泄漏与奖励惊奇注入**：删除 `alpha(|s_sum|)` 门控与高频 `h_ema`，允许自环并仅喂入截断惊奇双曲正切 $w_\delta \tanh(\delta_{t-1})$（严格隔离常数代谢偏移）：
  $$u_{t,i} = \operatorname{sorted\_sum}_p\!\left(\frac{W_{IS,ip}}{\sqrt{P}} x_{t,p}\right) + \sum_{j \in I}\frac{W_{II,ij}}{\sqrt{d_{II}}} h_{t-1,j} + \operatorname{sorted\_sum}_m\!\left(\frac{W_{IM,im}}{\sqrt{A}} a_{t-1,m}\right) + w_{\delta}\tanh(\delta_{t-1}) + b_i$$
  $$h_{t,i} = \big((1 - \alpha)\,h_{t-1,i} + \alpha\,\tanh(u_{t,i})\big)\cdot \text{lm}_i$$
- **零偏置 `Q-TD` 与显式 $\mu$P 宽度闭合**：
  $$Q^{\text{rel}}_{t,m} = \frac{1}{N}\sum_{i \in I}\tilde{W}_{d,mi}\, h_{t,i},\qquad V_t = \operatorname{sorted\_sum}_m\big(\pi_{t,m}\, Q^{\text{rel}}_{t,m}\big) + v_0,\qquad \delta_t = \operatorname{clip}\!\Big(r_{t-1} + \gamma V_t - (Q^{\text{rel}}_{t-1, a_{t-1}} + v_0),\; -3,\; 3\Big)$$
- **1 跳对称回传 $m_i$ 与边局部自适应**：计算 $e_m = \delta_t a_{t-1,m}$、对称读出回传信用 $m_i = \operatorname{sorted\_sum}_m(\tilde{W}_{d,mi} e_m)$，乘以 0 额外参数灵敏度迹 $e_{uv}(t)$ 得驱动梯度 $g_{uv} = m_u e_{uv}$，再用局域一二阶矩 $(M_{uv}, V_{uv})$ 与惊奇门槛 $|\tanh(\delta_t)|$ 更新 $W_d$（完整数据见 [minimal-graph-v2 证据报告](evidence/minimal-graph-v2/README.md)）。

### 5.3 现行前沿设计：**无读出统一空间组织（`readout-free`）**

针对 `spatial-local-probe` 揭露的“**特权 `W_MI` 截胡一切内部学习**”教训，[readout_free_kernel.py](../experiments/genomic_agent/readout_free_kernel.py) **彻底取消独立 `W_MI` 与独立 `Q-head`**，建立纯前向、无转置回传、时空局部可微发育的统一组织模型：

1. **统一神经阵列与 $2\text{D}$ 圆柱体高斯发育蓝图**：
   - 将全部 $N_{\text{tot}} = N_{\text{int}} + A$ 个节点统一排入唯一阵列（无外部读出层）：内部节点赋予 2D 圆柱坐标 $(z_i, c_i) \in [0, 1] \times S^1$（含 `15%` Fibonacci 底层铺底 + `85%` 最大余数配比、黄金分割步长 $\phi$ 交错排序保敲除空间均衡）；$A$ 个边界运动单元固定安放于出口端面 $(z_m=1.0, c_m=(m+0.5)/A)$ 且全参数跨动作严格轴对称。
   - 演化仅优化 $G=4$ 个序化高斯核中心 $\mu_{z,0}<\dots<\mu_{z,3}$、半径 $\sigma_k$、密度配比 $w_k$ 及核特性模板 $(\alpha_k, \eta_{\text{lr},k}, \eta_{\text{fat},k}, c_{0,k})$，出生瞬间经圆柱高斯距离核 $\pi_{ik} = \exp(-d_{\text{cyl}}^2/(2\sigma_k^2)) / \sum_g(\cdot)$ 自动插值出分区神经性质（且按出生固定扇入 `inv_d = 1/d_exp` 严格保持 $\mu$P 尺度不变性）。
   - **稀疏空间连边**：$p_{IS}(i) = \exp(-z_i^2 / 2\sigma_s^2)$，$p_{\text{exit}}(i) = \exp(-(1-z_i)^2 / 2\sigma_m^2)$，$p_{II}(i,j) = \exp(-d_{\text{cyl}}(i, j; \text{drift}_z)^2 / 2r_{\text{loc}}^2)$；**严格禁止 `S->M` 捷径与 `M->M` 权值连边**，且仅 `exit_flag == 1` 的出口区内部节点连接至运动单位 $M$。

2. **单拍 `k_inner=2` 微步竞赛、正半波 RMS 侧抑制与纯局部因果 4 步律**：
   - **① 微步整合与尺度不变 `u_rms_pos` 稀疏侧抑制（重复 $k_{\text{inner}}=2$ 微步）**：
     $$u_i = \operatorname{sorted\_sum}_p(W_{\text{eff}}[i,p] x_{t,p}) + \sum_{j \in I} W_{\text{eff}}[i,j] h_{\text{sub},j} + \operatorname{sorted\_sum}_m(W_{\text{eff}}[i,m] a_{t-1,m}) + w_\delta\tanh(\delta_{t-1}) + b_{\text{init},i}$$
     $$u_{\text{rms},i}^+ = \sqrt{\sum_{k \in \text{comp}(i)} \text{comp\_w}_{ik}\,\max(0, u_k)^2 + 10^{-8}},\qquad u_{\text{net},i} = u_i - \gamma_{\text{inh}}\, u_{\text{rms},i}^+ - \theta_i$$
     $$\text{act}_{\text{clean},i} = \max\big(0, \tanh(u_{\text{net},i})\big),\qquad \text{act}_{\text{noisy},i} = \max\big(0, \tanh(u_{\text{net},i} + \sigma_\xi \xi_i)\big)$$
     $$\Delta h_{\text{sub},i} = \begin{cases} \alpha_{\text{sub},i}(\text{act}_{\text{noisy},i} - \text{act}_{\text{clean},i})\cdot\text{lm}_i, & \text{NP 探索模式} \\ \text{act}_{\text{clean},i}\cdot\text{lm}_i, & \text{纯局域 Hebb 模式} \end{cases}$$
     $$h_i \leftarrow \big((1 - \alpha_{\text{sub},i}) h_i + \alpha_{\text{sub},i}\,\text{act}_{\cdot,i}\big)\cdot \text{lm}_i,\qquad \alpha_{\text{sub},i} = 1 - (1 - \alpha_i)^{1/k_{\text{inner}}}$$
   - **② 全阵列统一无反传三因子自修改 + `Edge-RMS` + 内星归一化（涵盖 `I` 与 `M` 所有合法有向边，当 $t \ge 1$）**：
     $$\delta_t = \operatorname{clip}(r_{t-1} - v_0,\; -3,\; 3),\qquad v_0 \leftarrow \operatorname{clip}(v_0 + v_{\text{lr}}\delta_t,\; -3,\; 3)$$
     $$\theta_i \leftarrow \operatorname{clip}\big((1-\lambda_\theta)\theta_i - \eta_{\text{fat},i}\delta_t h_{t-1,i},\; 0,\; 8\big)\cdot\text{lm}_i,\qquad \text{mod}_i = \begin{cases} \tanh(\delta_t), & \text{NP} \\ c_{0,i} + \tanh(\delta_t), & \text{Hebb} \end{cases}$$
     $$k_{w} = 1 - \min(0.99, \rho_0|\tanh(\delta_t)|),\qquad k_{\text{inst},i} = \frac{1}{1 + 0.25\,\eta_{\text{lr},i}|\text{mod}_i|\,e_{\text{post},i}}$$
     $$g_{uv} = \text{mod}_u \cdot E_{uv},\qquad V_{uv} \leftarrow \beta_2 V_{uv} + (1-\beta_2) g_{uv}^2,\qquad W_{d,uv} \leftarrow \operatorname{clip}\!\left(k_w k_{\text{inst},u} W_{d,uv} + k_{\text{inst},u}\eta_{\text{lr},u}\frac{g_{uv}}{\sqrt{\frac{V_{uv}}{1-\beta_2^t}} + 10^{-4}},\; -C_{\text{cap}},\; C_{\text{cap}}\right)$$
   - **③ 更新后边界运动单位直接竞争采样（零独立读出层）**：
     $$u_m = \sum_{j \in I} W_{\text{eff}}[m,j] h_{t,j},\qquad u_{\text{rms},m}^+ = \sqrt{\operatorname{sorted\_sum}_{k \neq m}\big(\tfrac{1}{A-1}\max(0,u_k)^2\big)+10^{-8}},\qquad u_{\text{net},m} = (u_m - \gamma_{\text{inh}} u_{\text{rms},m}^+ - \theta_m)\cdot\text{lm}_m$$
     $$\pi_m = \frac{\exp(u_{\text{net},m}/T)}{\operatorname{sorted\_sum}_k \exp(u_{\text{net},k}/T)},\qquad a_t \sim \text{Gumbel-Max}(\pi),\qquad \Delta h_m = \begin{cases} (a_m - \pi_m)\,\text{lm}_m, & \text{NP} \\ a_m\,\text{lm}_m, & \text{Hebb} \end{cases}$$
   - **④ 统一拍末局域资格迹与突触后活跃积分轮转**：
     $$e_{\text{post},i} \leftarrow \big((1-\alpha_i)e_{\text{post},i} + \alpha_i |\Delta h_i|\big)\cdot\text{lm}_i,\qquad E_{uv} \leftarrow (1-\alpha_u)E_{uv} + \alpha_u\,\Delta h_u\,\text{pre}_v$$

> **本节符号就地速查**（完整定义与取值域见 [graph-parameter-terms.md](graph-parameter-terms.md)）：
> - $N_{\text{tot}}=N_{\text{int}}+A$：总神经元数与内部/运动分配；$(z_i,c_i)\in[0,1]\times S^1$：圆柱轴向/环向坐标；$d_{\text{cyl}}$：圆柱流形距离；$\sigma_s,\sigma_m,r_{\text{loc}},r_{\text{comp}},\text{drift}_z$：感官带宽、出口带宽、局域连接半径、局部侧抑制半径与前向偏爱位移；
> - $u_{\text{rms},i}^+$：去自环局部竞争正半波均方根抑制场；$\gamma_{\text{inh}}$：侧抑制系数；$\theta_i,\lambda_\theta,\eta_{\text{fat},i}$：神经元动态疲劳阈值、阈值自然衰退率与疲劳调节强度；$\text{lm}_i$：物理存活掩码；$\alpha_i,\alpha_{\text{sub},i}$：主时间/微步整合漏率；
> - $\xi_i,\sigma_\xi$：Rademacher 随机微扰与微扰振幅（`NP` 专用）；$c_{0,i}$：纯局域赫布共激活偏置（`Hebb` 专用）；$k_w, k_{\text{inst},i}, e_{\text{post},i}$：防饱和衰减、基于突触后总活动的局部内星稳态收缩因子与后向活跃积分；$E_{uv}, g_{uv}, V_{uv}, \beta_2, \eta_{\text{lr},u}, C_{\text{cap}}$：因果合意迹、局部驱动、逐边 RMS 二阶状态、矩衰变率、局域学率与硬裁剪壁；$v_0, v_{\text{lr}}, \delta_t$：全局纯滑动奖赏均值基线、学率与截断惊讶信号；$T$：策略温度。

#### 实证定调的下一步待攻克三大科学难题

1. **融合低噪信号分配与高噪自组织去噪、并彻底淘汰有害的逐拍白噪声**：在 `readout-free` 中 `NP` 死于高噪而纯 `Hebb` 受限于种子方差；随后 `highres-fluid-v1` 在零界演化中进一步证实微扰白噪声（`2D_Fluid_EvolvedNoise`）会系统性淹没细微局部迹且难以靠对角 NES 归零，证明稳定信用分配不能建立在无约束白噪声上。
2. **解耦长时保护（`rev4`）与平均总收益短视坍缩，并堵住 `DEV` 静态作弊捷径**：除早先 `lambda_th -> 0.08` 短视外，`highres-fluid-v1` 还暴露出高维基因（如 `56D MultiNuclei`）可退化成饱和常输出以背诵少数静态 `DEV` 世界的作弊路径。后续需配合动态重抽 `DEV` 世界种子与跨阶段保旧压力测试。
3. **非正交物理旋钮约简与高维进化器升级（超越稠密与对称回传天际线）**：当前 20 维稀疏 3D 流场含多个手写耦合系数，使 32 子代对角 NES 难以稳定穿越参数峡谷，且纯稀疏 `3D_Fluid_Matched` 在 `mirror_b4 / mirror_s_long` 上仍落后于允许直连的 `true-step-act-wb-v1` 与对称 `V2_Full_18`。需先做物理无量纲约简 + 引入允许演化精确关断的可触零编码 + 协方差进化器后再冲击正式重构 `v3_*.py`。

### 5.4 高分辨率无界全演化空间流场扩展（`highres-fluid-v1`）

为解除低分辨率（`N_mid=64`）与固定内步深（`D=8`）的双重束缚，[highres_fluid_kernel.py](../experiments/genomic_agent/highres_fluid_kernel.py) 在 [0, 1]$_x \times S^1$（2D）与 $[0, 1]_x \times T^2$（3D）上扩展出纯物理三方程对称图组织（完整方程与实验详表见 [highres-fluid-v1 证据报告](evidence/highres-fluid-v1/README.md)）：
1. **双稀疏精确对称静态图**：固定 $N_{\text{mid}}=192$、$K_{\text{SYN}}=32$ 与严格对称无向流场邻域 $K_{\text{FL}} \le 32$，严禁任何 `S -> M` 直连捷径；
2. **自然数学域全无界基因组**：舍弃一切人工区间截断，比例率采用 $\sigma(\cdot) \in (0,1)$、正物理尺度和速率采用 $\exp(\cdot) \in (0,+\infty)$、时间展开微步深采用 $D_b = \max(1, \operatorname{round}(\exp(g_{12})))$（按 $D_b$ 批内排序分段执行），其余均值偏置与基线下界处于 $\mathbb{R}$；
3. **双向因果交错迹与有界吸引子稳态**：突触前流场速度导向增强 $\alpha_{j\to i} = \max(0.05, 1 + c_\alpha \hat{v}_i\cdot\hat{u}_{j\to i})$ 注入极简二阶因果滤波迹 `(c, e)`，在提交拍受动态阈值稳态 $\theta_i$ 与指数目标吸引子 $w_{\text{scale},i}\operatorname{sign}(\delta e_{ij})$ 约束下原地更新，并伴随严格质量守恒 $\sum_i \rho_i \equiv N_{\text{tis}}$ 的对称拉流平流更新。

### 5.5 极简非对称 3D 层流矢量场与 18D 解耦演进（`laminar-fluid-18d-v1`）

针对 `highres-fluid-v1` 的冗余复杂性与非正交耦合瓶颈，[laminar_fluid_kernel.py](../experiments/genomic_agent/laminar_fluid_kernel.py) 与 [highres_fluid_genetics.py](../experiments/genomic_agent/highres_fluid_genetics.py) 实施彻底“减法重构”（完整实测见 [laminar-fluid-18d-v1 证据报告](evidence/laminar-fluid-18d-v1/README.md)）：
1. **减法层流物理方程**：彻底废除标量密度 $\rho$、质量守恒平流、压力梯度 $c_p$、对称无向流体图 `fl_nb`、`l_field`、`h_bar / lam_bar`、`cov_mix`、`r_floor` 与 `0.05` 硬下限；仅保留单一有向稀疏突触邻域 `syn_nb`（$K_{\text{SYN}}=32$，`s_to_m_shortcuts=0`）、有向层流黏性混合 $\vec{v}_{\text{lam},i} = (1-\mu_{\text{visc},i})\vec{v}_i + \mu_{\text{visc},i}\tilde{\vec{v}}_{\text{nb},i}$、带符号无界正/抑双驱动 $c_{f,\text{pos}}, c_{f,\text{neg}} \in \mathbb{R}$（正推/负阻尼/`0` 静止）、无截断矢量定向增益 $\alpha_{j\to i}=\exp(c_\alpha \hat{v}_i\cdot\hat{u}_{j\to i})$、双极负逻辑迹 $s_{\text{trace},i}=h_i^+-\beta_{\text{neg},i}h_i^-$ 与局部流速门控靶向可塑性 $\gamma_{ij}=\eta_{w,i}\|\vec{v}_i\||\delta e_{ij}|$；
2. **18D 三块正交基因 + Speciated SHADE**：按试次时间常数正交折算 `eta_th_trial, lam_th_trial, lam_c_trial, lam_e_trial` 及无界 `headroom / lr_abs / beta_neg / mu_visc / c_f_pos_ss / c_f_neg_ss / c_alpha`，配合归一化表型动态分种 `current-to-pbest/1`、动态重抽隔离 `dev` 与静态 `VAL_DEV_SEEDS` 选冠、延寿至 `era_len=2400`；
3. **机理定位（深度断流 `O(h⁴)` 坍缩）**：时间平均流场骨架虽已收稳，但沿深度 $x\in[0,1]$ 因半波整流衰减叠加 `push` 与 `e` 乘积形成 `O(h⁴)` 马太效应，导致 $x>0.6$ 及全部运动出口层流速与改变量趋近于零，明确下一步核心机理修正方向。

---

## 六、仓库五层文档职责与维护规矩

| 层级 | 文件 | 职责边界（严禁串层堆砌） |
|---|---|---|
| **1. 首页总览** | [README.md](../README.md) | 放研究愿景、当前研究状态卡片、三大开放科学瓶颈与一键运行/目录入口。 |
| **2. 纯净设计** | **`docs/design.md`（本页）** | 只放五词宗旨、科学死规矩、数学方程定义、机理诊断、拐杖清零线与现行架构前沿设计；**严禁再往本页堆实验跑分明细表**。 |
| **3. 术语符号字典** | [graph-parameter-terms.md](graph-parameter-terms.md) | 全仓唯一权威字典：严格定义全部缩写、数学符号、代码变量、测试世界、实验臂、诊断与统计指标。 |
| **4. 实验索引** | [experiments.md](experiments.md) | 串联历轮时间线脉络与各期实验一句话结论地图，逐轮导向各期正式报告。 |
| **5. 正式证据** | [evidence/](evidence/README.md) | 按 `evidence/<study>/README.md` + 原始汇总 JSON 独立归档每一轮受控实验的全部原始数值、统计检验、CI 与消融详表。 |

> [!IMPORTANT]
> **活文档同步硬规矩**：以后凡修改核心机制方程、增加新受控实验证据包、新增缩写/符号或正式重构 `experiments/` 与 `scripts/` 模块，必须在同一次变更中按上述五层职责精确分流更新，并同时运行 `python -B scripts/check_docs.py` 与针对新增证据页的 `python -B scripts/check_docs.py --verbose ...` 保证全仓零断链。
