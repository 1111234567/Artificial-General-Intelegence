# 图模型的参数、缩写、数学符号与代码变量总定义表

> 本文档为全仓统一的术语与符号辞典（更新于 `2026-12-05`），对设计主文档 [design.md](design.md)、实验总索引 [experiments.md](experiments.md)、各期正式证据报告 [evidence/](evidence/README.md) 以及实验代码中出现的**全部缩写、数学符号、代码变量、测试世界、实验臂、诊断与统计指标**作出唯一精确定义（涵盖 `true-step-act-wb-v1`、`minimal-flow-toy-v1`、`highres-fluid-v1` 与 **`laminar-fluid-18d-v1`**）。

本文档采用项目基本约定：**图模型中的“成年参数”指全部偏置、接线和权重**；在基因发育路线中，必须把**演化优化的压缩发育基因组参数**与**按 `birth_seed` 重抽生成的成年突触槽位**严格分开计数。对固定节点集合的早期图，记为 $P = (b, M, W)$：

| 名称 | 在本项目中的含义 |
|---|---|
| 偏置 $b_i$ | 节点 $i$ 自身的带符号偏置。写入节点也各有偏置。 |
| 接线 $M_{ij}$ | 从发送节点 $j$ 到接收节点 $i$ 的连接是否存在。这是独立的布尔状态。 |
| 权重 $W_{ij}$ | 已存在连接传递信号的带符号数值。存在且权重为零，与连接不存在可以由读回区分。新版对不存在的连接读回为零，去掉连接时也清除其权重。 |
| 参数地址 | 一条有向连接的地址可操作其存在位和权重，偏置有自己的地址。对允许自环的 $N$ 节点图，地址数为 $N^2 + N$，最多有 $N^2$ 个连接位、$N^2$ 个活跃权重和 $N$ 个偏置。报告“活跃数值数”时仅计实际存在的边权和偏置。 |
| 写入器 | 图中产生写入决策的部分。它的入边、出边和节点偏置也属于图参数。移植实验只取预登记的写入节点入边、对应权重和偏置，读数覆盖这部分可移植的改变。 |
| 活动 $h$ | 节点在某一拍的激活。连续生命中，活动和图参数都能影响下一拍。清活动是需注明的实验干预。 |
| 执行规则与实验设置 | 端口的物理含义、更新时钟、地址解码、采样器、执行器、节点数及实验中的优化器设置单列。当前图参数的写入权限不包含改写这些程序和增删节点。 |
| 生内快权重 $F$ | 随单次生命经历按局部三因子收缩 Delta 规则实时改写的快突触矩阵；与跨生命演化的慢权重 $W$、瞬时活动 $h$ 分开计量并在消融中分别清零验证。 |
| 资格迹与传出副本 | 行动时刻将局部动作极性（$e_{\text{post}}$）与慢滞留状态键（$k_{\text{elig}}$）绑定并跨延迟等待衰减的局部痕迹；仅在延迟全局标量多巴胺脉冲到达时触发写入并消费，确保静默窗零漂移。 |
| 休眠储备与活跃掩码 | 自主演化谱系中预留的休眠神经元池及按收益停滞/骤降触发募集的布尔活跃掩码；报告参数量时分别标明当前活跃参数数与节点上限容量。 |
| 压缩发育基因组参数 | `genomic-agent` 系列及 `minimal-graph-v1/v2`、`spatial-local-probe`、`readout-free-probe`、`true-step-act-wb`（`3..4` 维）、`minimal-flow-toy`（`9..48` 维）、`highres-fluid`（`13..56` 维，纯自然域无截断）与 **`laminar-fluid-18d-v1`**（`18` 维三物理连锁块解耦基因）在胚胎/演化期优化、成年期彻底冻结的低维基因编码参数总量（早期生物拟真版为 `140 / 280 / 560` 维）；不直接存储任何具体任务的突触权重。 |
| 成年突触槽位 | 出生时刻由发育规则重抽 `birth_seed` 生成并在成年期于 `torch.no_grad()` 内就地自修改的全部有向边/读出连接总数（如 $N=64, P=12, A=5$ 时为 `6,332` 条、$N=128$ 零样本扩脑为 `20,796` 条；统一无读出组织 $N_{\text{tot}}=64, P=16, A=4$ 时最多包含 $(P + N_{\text{tot}}) \times N_{\text{tot}} = 5,120$ 条有向入边地址），须与发育基因组参数量分别报告。 |

**完整寻址**指所有偏置和全部有序节点对（包括自身）都可以选到。**完整操作**还要求已有边能独立调权或退出、缺边能连入并给定初值，且写入器自身没有保护行。写入是否受额外约束另行记录，如数值限幅、强连通保护、单次命令数。一次写入能执行、模型曾经自主发出该操作、该操作改善未来学习，是三个不同的验证问题（早期逐地址执行器验证记录封存于 Git Tag `archive/pre-v3-2026-12-01`）。

---

## 一、图结构、顶点分块与尺度维度记号

| 符号 / 缩写 / 变量 | 全称 / 类型 | 在本项目中的精确定义、数值范围与用途 |
|---|---|---|
| `S` | Sensory Port Set（感官输入顶点集） | 接收环境观测向量 $x_t \in \mathbb{R}^P$ 的输入端口节点集合，顶点下标为 `0 .. P-1`。 |
| `I` | Internal Neuron Set（内部神经顶点集） | 承担时序整合、非线性混合与生内自修改的内部循环图节点集合；分立读出架构中节点数为 $N$（下标 `P .. P+N-1`），无读出统一组织中记为 $N_{\text{int}}$（下标 `P .. P+N_int-1`）。 |
| `M` | Motor / Action Unit Set（运动动作顶点集） | 输出动作采样或直接竞争执行的运动端口集合，共 $A$ 个单元（下标 `P+N .. V-1` 或无读出架构中直接并入神经阵列末尾 `P+N_int .. P+N_tot-1`）。 |
| $P$ / `port_dim` | 感官端口维度 | 每个时间步输入向量 $x_t$ 的通道数（常见 $P \in \{12, 16, 32\}$，内核编译上限 `MAX_P = 64`）。 |
| $N$ / `num_neurons` | 分立架构中的内部节点数 | `minimal-graph-v1/v2` 与 `spatial-local-probe` 中的内部隐藏节点数（基准 $N=64$，零样本扩容测试 $N \in \{32, 48, 64, 96, 128\}$，内核上限 `MAX_N = 128`）。 |
| $N_{\text{tot}}, N_{\text{int}}$ | Readout-Free 总神经元数与内部神经元数 | 无读出统一空间组织（`readout_free_kernel.py`）将内部单元与边界运动单元合为同一张组织：`N_tot = num_neurons`（基准 `64`），`N_int = N_tot - A`（基准 `64 - 4 = 60` 内部节点 + `4` 边界运动单元），总有向节点索引跨度 `[P, P+N_tot)`。 |
| $A$ / `action_dim` | 动作空间维度 | 离散动作候选总数（`minimal-graph-v1` 为 $A=5$；`mirror_a / mirror_b / mirror_s / mirror_b4` 均为 $A=4$，内核上限 `MAX_A = 8`）。 |
| $V$ / `v_tot` | 全图总顶点数 | 统一有向图顶点总槽位：`V = P + N + A`（分立读出）或 `V = P + N_tot`（无读出架构，此时 $M$ 已包含于 $N_{\text{tot}}$ 之中）。 |
| $B$ / `batch_B` | 并行生命批大小 | 单次 GPU 并行滚动推演的独立个体条数（例如演化期 `B = 1 + 2 * pop_pairs * (init_pop // pop_pairs)`；典型 `init_pop=96/128, pop_pairs=16` 时每小批 `B = 330`，或整代评价 `20` 世界 × `4` 出生 = `B = 80`）。 |
| $T$ / `total_ticks` | 单生命总时间拍数 | 一生无重置连续环境流的总步数，由 `era_lengths` 累加得到（`mirror_s` `1080`、`mirror_b` `1800`、`mirror_a` `2160`、`mirror_s_long` 与 `mirror_b4` `3600`）。 |
| $t$ / `t_step` | 离散时间拍索引 | 当前环境与神经网络同步推进的离散步号，$t \in \{0, 1, \dots, T-1\}$；$t=0$ 尚无上一拍动作奖励反馈，$t \ge 1$ 起执行生内可塑性更新。 |
| `k_inner` | 单拍微步数（Micro-steps per Tick） | 每个环境拍内 `I<-I` 内部循环与局部竞争额外展开的子步数：`minimal-graph-v1/v2` 为 `k_inner=1`，空间局部路线（`spatial-local` / `readout-free`）默认 `k_inner=2`，单微步泄露系数按 $\alpha_{\text{sub}} = 1 - (1-\alpha)^{1/k_{\text{inner}}}$ 精确等效。 |
| $G$ / `MAX_G` | 空间高斯核数量 | 空间蓝图或随机斑块划分的高斯场中心数目：蓝图模式（`SpatialB` / `RF_Blueprint`）使用演化编码的 $G=4$ 个序化高斯核；随机斑块模式（`SpatialA`）使用 $G=6$ 个随机出生高斯核；编译上限 `MAX_G = 8`。 |
| `W_IS / W_II / W_IM / W_MI` | 四类有向突触分块矩阵 | 统一张量 $W$ 按接收 $\leftarrow$ 发送划分的四块：`W_IS = W[I<-S]`（感官到内部）、`W_II = W[I<-I]`（内部循环）、`W_IM = W[I<-M]`（动作传出副本回投内部）、`W_MI = W[M<-I]`（分立架构的内部到动作读出，无读出架构中改为与内部组织同律演化的边界连接）。 |

---

## 二、英文缩写与核心算法/架构术语全表

| 符号 / 缩写 / 变量 | 全称 / 类型 | 在本项目中的精确定义、数值范围与用途 |
|---|---|---|
| `AGI` | Artificial General Intelligence（通用人工智能） | 本项目代号，特指无需任务边界提示、可在连续无重置流中依托稀疏局部可塑性自主学习并保持旧能力的通用神经图架构探索。 |
| `BP` | Backpropagation（误差反向传播） | 跨层链路求导算法。本项目主线要求智能体在**成年生命周期内 100% 禁用 BP**。 |
| `BPTT` / `Meta-TBPTT` | (Truncated) Backpropagation Through Time | 随时间展开的截断反向传播。仅用于外部对照天际线（如 `continual-standard-v1` 的 `bptt_agi_orth`）或早先 `v2/v3` 发育梯度基线；新极简与空间主线外环亦已彻底改用无梯度演化。 |
| `RTRL` | Real-Time Recurrent Learning（实时循环学习） | 早期历史上曾探讨的在线灵敏度传播法，已封存于 `archive/pre-v3-2026-12-01`。 |
| `e-prop` | Eligibility Propagation（资格迹传播） | 用局部前向敏感度/资格迹近似时间信用的生物启发学习范式。 |
| `DFA` | Direct Feedback Alignment（直接反馈对齐） | 用固定随机矩阵直接向隐藏层传回误差的无权重转置对照方法（如 `continual_benchmark` 中的 `dfa` 臂）。 |
| `WM` | Weight Mirroring（权重镜像） | 源于 Akrout et al. (2019) 的前向微扰使反馈矩阵趋近前向权重的转置，用于早先 `v5/v6` 外标实验（区别于真实神经元本地 `Hebb`/`NP`）。 |
| `PoU` | Partition of Unity（单位分解门控） | 互补门控权重的和恒为 1，用于 `self-evolving-v6` 与 `continual-standard-v1` 解决掌握期负迁移。 |
| `GRN` | Gene Regulatory Network（基因调控网络） | 早期 `genomic-agent-v3` 用来无坐标自发分化神经元类型的 12 步调控网（后被空间坐标高斯场替代以彻底简化）。 |
| `LIF` / `GRU` / `RC` / `ODE` | Leaky Integrate-and-Fire / Gated Recurrent Unit / Resistor-Capacitor / Ordinary Differential Equation | 漏积分发放神经元 / 门控循环单元 / 阻容电导模型 / 常微分方程。均为早先历史线或拟真对比对象，现行极简/空间路线已明确放弃过度拟真。 |
| `Dale` / `E/I` / `GABA` | 戴尔定律（兴奋性/抑制性极性约束）与 $\gamma$-氨基丁酸分流抑制 | 早先 `v3` 拟真生物约束（强迫神经元全正/全负出边或二阶分流电导），现行 `minimal` 与 `spatial/readout-free` 路线已解除纯符号拟真限制。 |
| `MLP` / `ELM` | Multi-Layer Perceptron / Extreme Learning Machine | 多层感知机 / 极限学习机（固定随机特征投影 + 仅训练输出层读出，等价于本项目用以揭穿偷懒的 `ReadoutOnly` 靶子）。 |
| `SNES` | Separable Natural Evolution Strategies（可分自然演化策略） | 本项目用于**发育外环**演化低维压缩基因向量的无梯度黑箱优化器（对偶正反扰动 + 秩效用变换 + Adam 更新种群均值与步长）。 |
| `CRN` | Common Random Numbers（公共随机数） | 在同一演化代内及配对基线对比时，强迫所有竞争实验臂共享完全一致的世界种子序列与采样噪音序列，消除配对比较方差。 |
| `Adam` / `SGD` | Adaptive Moment Estimation / Stochastic Gradient Descent | 一/二阶矩自适应动量更新规则 / 随机梯度下降；注意在本项目中 Adam 也以纯局域形式用于演化外环或单边可塑性尺度自适应（零全局视角）。 |
| `RMS` / `Edge-RMS` | Root Mean Square（均方根）/ 逐边二阶矩归一化 | 仅保留二阶指数移动平均 $V_{uv}$（无一阶动量 $\beta_1 = 0$）对局域权重更新步长作 $g_{uv} / (\sqrt{\hat{V}_{uv}} + \varepsilon)$ 自校准的极简自适应器。 |
| `EMA` | Exponential Moving Average（指数移动平均） | 形如 $\bar{h}_t = (1-\alpha_{\text{ema}})\bar{h}_{t-1} + \alpha_{\text{ema}} h_t$ 的一阶滑动平均；在 `minimal-graph-v1` 中用以去直流均值防饱和。 |
| `TD` / `TD(0)` / `Q-TD` | Temporal Difference / Zero-Trace TD / Action-Value Q-TD | 时序差分学习；`Q-TD` 指用当前策略期望值 $V_t = \sum_m \pi_{t,m} Q^{\text{rel}}_{t,m} + v_0$ 与上拍实际执行动作价值 $Q^{\text{rel}}_{t-1,a_{t-1}} + v_0$ 计算零偏置 TD 误差 $\delta_t$ 的策略价值一体化形式。 |
| `RPE` | Reward Prediction Error（奖赏预测误差） | 当步实际获得奖赏与预测预期之差，即 TD 误差 $\delta_t$。 |
| `WTA` / `k-WTA` | Winner-Take-All / $k$-Winners-Take-All | 赢者通吃 / 前 $k$ 名激活竞赛。在空间路线中表现为软侧抑制 $\operatorname{ReLU}(\tanh(u - \gamma_{\text{inh}}\text{comp}))$ 实现平滑稀疏竞争。 |
| `NP` | Node Perturbation（节点微扰信用分配） | 在纯前向推理中为内部节点注入无偏零均值 Rademacher 随机微扰 $\xi_i \in \{-1, +1\}$（以及运动端口探索差 $a_m - \pi_m$），利用局部差分 $(\Delta h_i)\cdot x_j$ 与全局奖赏惊奇相乘提供无反传、不依赖权重对称回传的局部方向梯度估计。 |
| `Hebb` / `Instar` / `Anti-Hebb` | 赫布可塑性 / 内星归一化规则 / 反赫布竞争 | 纯突触前后共激活驱动 $c_0 + \tanh(\delta_t)$（即便在奖励无波动或高噪期间也有稳定基线增益 $c_0 \ge 0$）叠加基于突触后总活动的除法稳态衰变 $k_{\text{inst}} = (1 + 0.25\,\eta_i |\text{mod}_i| e_{\text{post},i})^{-1}$ 的纯局部自组织可塑性；无节点微扰、无 $W_{MI}^T$ 回传。 |
| `RF` | Readout-Free（无独立读出层架构） | 彻底废除特权 `W_MI` 读出层与独立 `TD(0) Q-head` 的统一空间组织范式：运动单元 $M$ 并入总组织 $N_{\text{tot}}$、直接通过与内部完全同构的局域侧抑制、疲劳和三因子可塑性竞争动作。 |
| `XOR` | Exclusive OR（异或，线性不可分逻辑组合） | 二元反对称乘积组合（如 $c_1 \cdot c_2 \in \{-1, +1\}$）；任何纯线性模型或单点可加门控（如 `NoRec_8_diag`）在标准对称编码下的准确率理论天花板锁死为随机猜测率。 |
| `OOD` | Out-of-Distribution（分布外泛化） | 模型在未经过训练的世界长度（`4×` 长寿命）、新体量规模（$N=32..128$ 零样本缩放）或未见切换世界上的泛化评测。 |
| `DEV` / `EVAL` | Development Set（开发演化集）/ Held-out Evaluation Set（留出盲测集） | 严格物理隔离的种子集：演化搜索仅接触 `DEV` 种子，一切报告主分与统计结论全部在从未参与演化的 `EVAL` 种子上单次跑出。 |
| `CL` / `Domain-IL` / `Task-IL` | Continual Learning / Domain-Incremental / Task-Incremental Learning | 持续学习 / 域增量学习（共享输出头，无任务边界标签，本课题标准设定）/ 任务增量学习（带已知多头界限）。 |
| `OWM` / `GPM` / `EWC` | Orthogonal Weight Modification / Gradient Projection Memory / Elastic Weight Consolidation | 持续学习领域经典的三大外部参考基线算法（正交权重修改、梯度投影记忆、弹性权重巩固）。 |
| `NLMS` | Normalized Least Mean Squares（归一化最小均方） | 用于 `v3_noisy_tv` 动作条件好奇心在线预测器的自适应线性滤波算法。 |
| `Noisy TV` | Noisy TV Trap（噪声电视陷阱） | 依赖无约束感官预测误差或内部状态熵作为内在奖励时，智能体会沉迷于观测白噪声/周期无意义灯柱而停止真实任务学习的经典病态。 |
| `muP` ($\mu$P) | Maximal Update Parametrization（最大更新参数化） | 通过精确按入度扇入期望 $d_{\text{exp}}$ 分别以 $1/\sqrt{d_{\text{exp}}}$ 缩放初始随机骨架、以 $1/d_{\text{exp}}$ 缩放动态更新增量，使神经元输入方差与特征学习率跨宽度 $N=32..128$ 严格尺度不变并零样本兼容 25% 随机损毁。 |
| $O(1)$ / $O(V^2)$ | 算法空间或渐近复杂度记号 | $O(1)$ 表示随网络宽度 $N$ 无关的常数阶局域量级或常数跳步数；$O(V^2)$ 表示随节点数平方增长的边矩阵开销（例如早先全连接资格迹矩阵 `E`）。 |

---

## 三、硬件、CUDA 内核与纯 FP32 数值工程术语

| 符号 / 缩写 / 变量 | 全称 / 类型 | 在本项目中的精确定义、数值范围与用途 |
|---|---|---|
| `FP32` | IEEE 754 Single-Precision Floating Point（单精度浮点，32 位） | 主线全过程强制精度；配合 `torch.backends.cuda.matmul.allow_tf32 = False` 与 `torch.backends.cudnn.allow_tf32 = False` 确保精确零漂移。 |
| `FP64` | Double-Precision Floating Point（双精度浮点，64 位） | 严格**禁止**在神经网络主体前向/可塑性内核中使用（受静态扫描规则 `torch\.float64` 检查约束）；仅限统计显著性校验工具内部精密累加。 |
| `TF32` | TensorFloat-32（19 位尾数截断张量核心格式） | Ampere 及以上 GPU 默认加速格式；在本项目所有内核及 `PyTorch` 等价校验中强制关闭，防止矩阵求和顺序或低尾数精度破坏双端排列精确等变。 |
| `CUDA` / `NVRTC` | Compute Unified Device Architecture / NVIDIA Runtime Compilation | NVIDIA GPU 并行计算平台 / 运行时 C++ 编译接口。本项目核心步核与全周期融合滚动核均通过 `ctypes` 直接驱动 `nvrtc` + `nvcuda.dll`，零外部 `cupy`/`triton` 依赖。 |
| `CUBIN` / `PTX` | CUDA Binary / Parallel Thread Execution | `nvrtc` 编译生成的目标 GPU 原生机器码（`sm_89` 等按 SHA-256 原子缓存于 `data/*/nvrtc_cache/`）与中间虚拟指令集回退。 |
| `SM` (`sm_89` / `sm_120`) | Streaming Multiprocessor（流式多处理器架构代号） | 本机卡 `RTX 4060 Ti` 对应架构 `sm_89`，局域网副机 `RTX 5070 Ti` 对应 `sm_120`。 |
| `L2` | Level-2 Cache（GPU 二级高速缓存） | 本机 4060 Ti 拥有 32 MB L2 缓存；`spatial_local_rollout_fused_kernel` 与 `readout_free_rollout_fused_kernel` 将神经元状态与 32 位稀疏掩码常驻寄存器，权阵以 `(B, V, N)` 合并转置布局驻留 L2，实现高吞吐。 |
| `ULP` / `FMA` | Unit in the Last Place / Fused Multiply-Add | 浮点最小尾数单位误差 / 融合乘加指令；多步混沌系统下极微小的 `1-ULP` FMA 排程差异即可在长时间尺度下放大（需靠全合并等价校验与固定 1-chunk vs 3-chunk 确认）。 |
| `PCG` / `U32_MASK` | Permuted Congruential Generator / 32 位无符号整型掩码 | 用确定性无偏哈希 `rademacher_hash_pytorch` 与 CUDA 端精确同步的 `PCG32` 位混洗原语生成 `±1` 无偏随机微扰（`U32_MASK = 0xFFFFFFFF`），保证 PyTorch 参考与 NVRTC 内核逐拍比特级一致。 |
| `WAR` | Write-After-Read Hazard（读后写数据冒险） | 多线程/多 warp 并行中读操作未完成前写覆盖共享内存引发的并发错误；融合内核内已在共享内存读取与写回间严格插入 `__syncthreads()` 栅栏消除之。 |
| `sorted_sum` | 排序降序/按键确定性求和原语 | 为保证**同时打乱感官端口与动作通道排列后结果严格逐位一致（`dual_perm_max_diff == 0.0`）**，对跨越 `P` 维感官端口与 `A` 维动作端口的归约和，在 PyTorch 与 CUDA 均先对参与加数或索引键排序后再累加，消除浮点加法非结合律造成的排列敏感漂移。 |
| `s/gen` | Seconds per Generation（每演化代耗时，秒） | 外环完成整批 $B$ 条完整生命周期滚动推演 + SNES 更新的平均单代墙钟秒数（越低越快）。 |
| `num_regs` / `shared_bytes` / `local_spill_bytes` / `TPN` | 线程寄存器占用 / 共享内存字节 / 本地栈溢出字节 / 每神经元协同线程数 | 由驱动 `cuFuncGetAttribute` 查询的 NVRTC 内核硬件编译指标（理想值为零溢出 `local_spill_bytes == 0`，如 `laminar_fluid_kernel.py` 采用 `TPN=4` sub-warp 寄存器常驻排布实现双卡 `regs=72, 0B spill`；早期 `readout_free` 融合核在 `(85 regs, 1704B shmem, 128B spill)` 下运行）。 |
| `chunk3_vs_chunk1_diff` | 3 段分块恢复 vs 1 段连续整跑最大误差 | 将长达 `T=1080..3600` 的整段生命切成 3 个连续接续片段分别调用内核，检查状态延续接口是否漏掉任何隐藏缓存（要求严格等于 `0.0`）。 |
| `ZERO_BANNED_HITS` | 零历史拐杖/禁用词正则扫描通过标识 | 通过扫描新建内核与实验脚本源码，确认零包含作弊历史残留标识（如 `0.005|0.018|r_avg|h_pre|v_pre|b_m|q_bias_lr|h_norm_eps|inv_norm_bvv|torch.float64`）。 |
| `torch.no_grad()` | PyTorch 禁用自动求导上下文 | 成年期与留出集评估阶段必须全程包裹于此上下文中，物理锁死梯度图构建与反向传播。 |

---

## 四、测试世界、协议事件与全部实验臂命名表

### 4.1 连续流世界与回合事件协议

| 名称 | 类型 / 默认规模 | 在本项目中的精确结构、难点与设计目的 |
|---|---|---|
| `MixedHorizon / MultiScale` (`Exp 1 / Exp 2`) | 早先基准世界 (`P=12, A=5, T=765 / 840`) | `v1/v2` 与 `minimal-graph-v1` 使用的混合延迟与多时代世界（包含 `PROBE -> ECHO -> COMMIT` 规则探查与 `(1,2,4)` 步空白等待窗）。因单帧 `CUE` 线性高维可分且等待期无扰动，被 `NoRec_8_diag` 打平，促使升级为下述“照妖镜世界家族”。 |
| `mirror_a` (`TemporalXORDistractorWorld`) | 照妖镜 A（时序异或 + 等幅分心世界） | 默认配置：`port_dim=12, action_dim=4, era_lengths=(720, 720, 720), delay_choices=(1, 2), T=2160`。单回合结构为 `CUE1`（端口 `0..1` 反对称 `±1`）-> `d ∈ {1,2}` 拍等能量反对称分心干扰（端口 `2..3` `±1`）-> `CUE2`（**复用同组**端口 `0..1`）-> `READY`（端口 `4..5` 提交受当前时代规则映射的 $c_1 \cdot c_2$）。迫使节点真循环整合历史态；注：该初版每时代仅使用 4 动作中的 2 个（导致 `omit_sensory` 盲排除上限可达 `~0.45`）。 |
| `mirror_b` (`SubspaceDriftWorld`) | 照妖镜 B（高维噪海漂移子空间世界） | 默认配置：`port_dim=16, action_dim=4, era_lengths=(600, 600, 600), task_mode="xor2_4act", T=1800`。16 个输入通道中每时代仅有 2 个未知有效通道携带 `xor` 信号，其余 14 个通道填充等幅 `±1` Rademacher 随机噪点，随 `r0 -> r1 -> r0` 漂移切换；同样每时代仅映射 2/4 动作（`omit_sensory ~0.48`）。 |
| `mirror_s` / `mirror_s_long` (`StructuredRevisitWorld`) | 照妖镜 S（4 动作严格非线性结构回访世界） | `mirror_s`: `port_dim=16, action_dim=4, era_lengths=(360, 360, 360), T=1080`；`mirror_s_long`: `era_lengths=(1200, 1200, 1200), T=3600`。严格均衡使用全部 4 个离散动作并跨时代实施 4 动作错排反转（`r0 -> r1 -> r0`），使线性脊回归天花板压至 `0.31`、`omit_sensory` 严格封死为 `0.2500`，而 `frozen_ro64_tanh` 仍高达 `0.9995`。 |
| `mirror_b4` (`RotatingSubspace4ClassWorld`) | 照妖镜 B4（4 类高噪漂移双异或世界） | 最新核心难关：`port_dim=16, action_dim=4, era_lengths=(1200, 1200, 1200), T=3600, noise_std=0.05`。每时代仅有 **3 个活跃信号端口**构成非线性双异或（4 分类），**13/16** 端口全为等幅随机干扰且 4 动作完全均衡，使线性 `0.244`、固定随机特征 `frozen_ro64_tanh` 仅有 **`0.3555`**、且 `omit_sensory` 严格为 **`0.2500`**——成为检验无反传内部去噪与特征筛选的真正试金石。 |
| `r0 -> r1 -> r0` / `derangement` | 三时代连续切换与错排反转 | 无边界提示连续三时代生命流协议：先经历规则 `r0`，无停机切换为所有类别与先前严格错位（无一类保留原动作标签，即错排）的新规则 `r1`，最终突袭回访旧规则 `r0` 检验灾难性遗忘与快速恢复。 |
| `DelayedVetoRevisitWorld` (`DEV_TOY_SEEDS` / `EVAL_TOY_SEEDS`) | `minimal-flow-toy` 延迟抑止回访世界与奇偶置换隔离 | `P=4, A=4, D_TRIAL=6, 450` 试 (`2700` 拍) 不断电 `r0 -> r1 -> r0` 任务，包含 `[A, B, I_veto, Distractor]` 端口（含条件抑止与随机干扰项）与 1 拍延迟全局奖励；`DEV_TOY_SEEDS = (101..104)` 在 `r1` 仅采样偶置换 `DEV_PERMS_4`，`EVAL_TOY_SEEDS = (201..212)`（12 世界）强制采样互不相交的奇置换 `EVAL_PERMS_4`。 |
| `CUE / CUE1 / CUE2 / READY / WAIT / PROBE / ECHO / COMMIT` | 回合内部时序事件 | 感官输入通道承载的时序状态信号：提示帧（`CUE`、`CUE1`、`CUE2`）、纯干扰等待（`WAIT`）、准备提交触发（`READY`）、及早期探索任务中的试探/回执/提交步（`PROBE -> ECHO -> COMMIT`）。 |

### 4.2 四轮主线实验臂完整对照索引

| 实验臂名称 | 所属研究阶段 | 基因维度 (`dim`) | 结构、可塑性机制与对照定位 |
|---|---|---|---|
| `Full_21` | `minimal-graph-v1` (Study 1) | `21` | 21 参极简全配原型（含 `|s_sum_i|` 感官门控、资格迹矩阵 `E`、`h_ema`、`T`、自价值 `V_t`、`W_init+W_d`、1D `z_i`）。 |
| `Sub_no_elig20` / `Sub_homo21` / `Sub_v0_only21` / `Sub_single_W21` / `Sub_no_gate19` / `Sub_no_ema20` / `Sub_no_temp20` / `Bare_16` / `Ctrl_random` | `minimal-graph-v1` (Study 1) | `16..21` | Study 1 逐项减法消融组：依次剔除 `E`、`1D z_i`、`V_t`、`W_init+W_d` 分离、感官门控、`h_ema`、锐利 `T`、四全砍（`Bare_16`）与未演化随机冻结体（`Ctrl_random`）。 |
| `Combo_homo_noE_20` / `Compact_16` / `Compact_15_fixT` / `Compact_14_noDec` / `ReadoutOnly_12 (RO12)` / `Ultra_9_shared` | `minimal-graph-v1` (Study 2) | `9..20` | 去除 `E` 与 `z_i` 后直接显式 4 块参数化的压缩群：`Compact_15_fixT` 固定 `T=0.05`；`Compact_14_noDec` 砍掉 $\rho_0$ 防饱和衰减；`ReadoutOnly_12` 将内部学率归零（水库靶子）；`Ultra_9_shared` 强迫 4 块共用单组尺度而崩溃。 |
| `NoRec_8_diag` | `minimal-graph-v1` / `v2` (Study 3) | `8` | 极端 8 参无循环靶子：物理切断 `I<-I`、`I<-M`、出生 `W_init[M<-I]` 与一切内部可塑性，仅余感官随机展开 + 单点锁存 + 去直流 + TD(0) 线性读出下界。 |
| `V2_Full_18` | `minimal-graph-v2` & 对照基线 | `18` | 含 5 步 Q-TD、**1 跳对称权重回传 `W_MI^T`**、前向解析迹 `e_ij`、`tanh(prev_delta)` 反馈及逐边自适应 `Adam`（$\beta_1, \beta_2$）的参考上限臂（用作后续无回传局部方案的天际线/对比）。 |
| `V2_RMSOnly_17` / `V2_NoAdapt_16` / `V2_NoTrace_18` / `V2_ReadoutOnly_14` | `minimal-graph-v2` | `14..18` | `V2_Full_18` 单因子消融组：去掉一阶矩 $\beta_1$（仅 RMS）、全去二阶自校准与惊喜门（回归普通三因子）、去掉前向解析迹 `e_ij`、以及仅允许读出端可塑的 `V2` 水库靶子。 |
| `SpatialB_Blueprint_G4` | `spatial-local-probe` (Route B) | `41` | 保留特权 `W_MI` 读出、具有 2D 圆柱坐标 + $G=4$ 演化高斯蓝图 + 局部均值侧抑制 `u_bar` + 突触疲劳 $\theta_i$ + 纯局部三因子可塑性的空间组织主臂。 |
| `SpatialA_RandPatch_G6` | `spatial-local-probe` (Route A) | `25` | 随机撒下 $G=6$ 个高斯斑块的对照发育方式（验证演化高斯蓝图 vs 随机斑块布局差异）。 |
| `SpatialB_FrozenInternal` / `SpatialB_NoFatigue` / `UniformNoSpace_Local` | `spatial-local-probe` | `36 / 36 / 17` | Route B 同预算消融组：冻结全部内部权重可塑性（暴露 `W_MI` 拐杖的决定性对照）、关闭神经元疲劳机制 $\theta_i$、去掉空间坐标退化为均匀密连随机组织。 |
| `RF_Blueprint_NP` | `readout-free-probe` (核心候选) | `41` | 彻底废除 `W_MI` 的统一组织 $N_{\text{tot}} = N_{\text{int}} + A$、$G=4$ 演化高斯蓝图、`u_rms_pos` 稀疏侧抑制、突触疲劳 $\theta_i$、**节点微扰 `NP`（$\xi_i$ 与 $a_m - \pi_m$）+ 逐边 `Edge-RMS` 归一化**。 |
| `RF_Blueprint_Hebb` | `readout-free-probe` (纯局域去噪突破臂) | `44` | 同结构下关停节点微扰（`use_np=False, sigma_xi=0`），在各高斯核增配基线驱动 `kern_c0`（共 `41 + 4 - 1 = 44` 维），靠纯局域 **`(c_0 + tanh(delta))` 共激活 + `keep_inst` 内星归一化 + 逐边 RMS** 自组织，在 `mirror_b4` 实现纯局域内部去噪。 |
| `RF_MotorOnly` / `RF_Blueprint_NoFatigue` / `RF_Uniform_NP` | `readout-free-probe` | `41 / 36 / 16` | 无读出框架下三条关键消融：冻结所有内部边只允许边界 `M<-I` 塑形（`RF_MotorOnly`）、移除神经元疲劳 `theta`（`RF_Blueprint_NoFatigue`）、剔除 2D 空间组织改均匀网络并配 `NP`（`RF_Uniform_NP`）。 |
| `Pos_D1_3D` / `Pos_D{4,8}_{Rew,All}Tick_4D` / `Bi_D4_RewTick_4D` | `unified_tissue_probe` | `3 / 4 / 4` | 真步进无自环稠密有向图 `act(W h + b)` 六臂矩阵：对比内步深度 $D \in \{1, 4, 8\}$、资格迹与价值刷新节拍（`RewTick` 仅提交拍 vs `AllTick` 全微步）以及激活极性（`PosTanh` 非负稀疏 vs `BiTanh` 双极）。 |
| `MultiNuclei_{3D,2D}_Fluid_{Full,Dam}` / `Uniform_3D_Fluid_Dam` / `MultiNuclei_3D_NoFluid` / `*_BPTTBoot` | `minimal_flow_toy` | `9 / 45 / 48` | 无补丁三方程质量守恒流场 `9` 臂对照：`5` 支纯零反传局部可塑性臂对比 `3D/2D`、`G=3` 核团 vs 均匀、流场开关及 `dam_only` 仅抑阻门控；另有 `4` 支 `BPTTBoot`（出生前 `40` 步动作先验微调初权）对照组。 |
| `3D_Fluid_Matched` / `2D_Fluid_HighRes` / `2D_NoFluid_HighRes` / `2D_Fluid_MultiNuclei` / `2D_Fluid_EvolvedNoise` | `highres_fluid_probe` | `20 / 13 / 56 / 22` | 高分辨率（`N_mid=192, K_SYN=32, K_FL<=32, s_to_m_shortcuts=0`）无人工上下界 `5` 臂对照：检验 `3D` vs `2D` 圆柱流场（同 `20D`）、有/无流场（`13D`）、`G=3` 多核团（`56D`）与可演化 Rademacher 微扰白噪（`22D`）；Stage-1 固定浅深 `D=8` 原型另见 `kernel_fluid_probe` 七臂。 |
| `3D_Laminar_SHADE_18D` | `laminar-fluid-18d-v1` (`highres_fluid_genetics`) | `18` | 极简非对称 3D 层流矢量场 + 18D 三物理块解耦基因组 + Speciated SHADE 演进主线：砍除 `rho / fl_nb / c_p / 0.05` 截断，以单一有向 `syn_nb` + 层流混合 + 无界带符号正/抑双驱动 + 流速门控可塑性配合 `era_len=2400` 跑通双世界与 5 项因果对照。 |

---

## 五、空间几何、高斯核发育蓝图与连接拓扑参数

| 符号 / 缩写 / 变量 | 全称 / 类型 | 在本项目中的精确定义、数值范围与用途 |
|---|---|---|
| $(z_i, c_i) \in [0, 1] \times S^1$ | 神经元二维圆柱体空间坐标 | $z_i \in [0,1]$ 为轴向（输入端口位于 $z=0$ 端面、运动出口位于 $z=1$ 端面）；$c_i \in [0,1) \cong S^1$ 为圆周环向周期坐标。$M$ 单元固定安放在 $z=1.0, c_m = (m+0.5)/A$ 保持动作排列轴对称。 |
| $S^1$ | 一维单位圆周环面 | 周期边界环形方位维度（$c=0$ 与 $c=1$ 相连），令环向距离定义为 $dc = \min(|c_a - c_b|,\; 1 - |c_a - c_b|)$。 |
| $d_{\text{cyl}}$ | 圆柱带方向偏移流形距离 | 神经元对在圆柱面的距离：$d_{\text{cyl}}(a,b) = \sqrt{(z_a - z_b - \text{drift}_z)^2 + dc^2 + 10^{-12}}$；内部特性场与同向竞争测量使用对称 $d_{\text{cyl}}$（即 $\text{drift}_z = 0$）。 |
| $\phi$ / `PHI_GOLD` | 黄金分割共轭小数 | $\phi = \frac{\sqrt{5}-1}{2} \approx 0.6180339887498949$；用于确定性低差异 Fibonacci 撒点及按索引黄金步长重排 `perm_idx`，保证物理数组切片的任意前 25% 连续敲除（`lesion_25pct`）在空间圆柱上都均匀分散而不塌缩某一功能脑区。 |
| `kern_z` / `kern_z_logits` ($\mu_{z,k}$) | 第 $k$ 个高斯核序化轴向中心 | 蓝图模式用 $G=4$ 个序化增量 softmax 将总轴长 $[0.05, 0.95]$ 递增分配为有序区域中心 $\mu_{z,0} < \mu_{z,1} < \mu_{z,2} < \mu_{z,3}$（$\mu_c$ 由确定性周期错位生成），天然对应“感官浅层 $\to$ 中间整合层 $\to$ 出口决策层”发育分区。 |
| `kern_sigma` ($\sigma_k$) | 第 $k$ 个高斯核空间半径 | 核宽 $\sigma_k \in [0.10, 0.55]$，控制该高斯核在圆柱上的神经元空间分布半径与特性插值权重 $\pi_{ik} = K_{ik} / (\sum_g K_{ig} + 10^{-8})$，$K_{ik} = \exp(-d_{\text{cyl}}(i, k)^2 / (2\sigma_k^2))$。 |
| `kern_w` / `kern_mix_logits` ($w_k$) | 第 $k$ 个高斯核细胞数量配比权重 | Softmax 归一化后的混合比例 $w_k \in (0,1), \sum_k w_k = 1$；总内部神经元按 `15%` 确定性底层均匀铺底 + `85%` 最大余数分配归属到 $G$ 个高斯核区域中。 |
| `kern_alpha` / `kern_lr` / `kern_lr_int` | 高斯核局部动力学特性模板 | 每个高斯核携带该脑区的基本时间漏率 `kern_alpha` $\in [0.05, 0.99]$ 与局域学习率 `kern_lr`（或 `kern_lr_int`）$\in [0, 1.50]$，通过软混合 $\sum_k \pi_{ik}(\cdot)$ 平滑赋予到每个神经元 $i$ 上（`M` 边界神经元在 $z=1$ 轴对称混合取值，保证严密置换不变性）。 |
| `kern_eta_fat` / `kern_c0` | 高斯核局部疲劳耦合与共激活基线 | 每个高斯核携带该脑区的神经疲劳调节强度 `kern_eta_fat` $\in [0, 3.00]$ 以及 `RF_Blueprint_Hebb` 专属的局部常驻共激活偏置 `kern_c0` $\in [0, 1]$。 |
| `patch_sigma`, `dens_conc`, `alpha_mu/disp`, `lr_int_mu/disp`, `eta_fat_mu/disp` | Route A 随机斑块参数化基因 | `SpatialA_RandPatch_G6` 演化标量：均匀半径 `patch_sigma` $\in [0.10, 0.55]$、斑块拥挤对比度 `dens_conc` $\in [0, 4.00]$、随机样本特性均值 `*_mu_logit` 与离散度 `*_disp` $\in [0, 2.00]$。 |
| $\sigma_s$ / `sigma_s`, $\sigma_m$ / `sigma_m` | 感官入口束宽与运动出口连接带宽 | 决定端口向空间组织的投影视野：感官连入概率 $p_{\text{IS}}(i) = \exp(-z_i^2 / (2\sigma_s^2))$；靠近运动出口区（$z=1$）被选为输出界元概率 $p_{\text{exit}}(i) = \exp(-(1-z_i)^2 / (2\sigma_m^2))$，范围均解码于 $[0.15, 1.50]$（至少保底 $\max(4, \lfloor N/8 \rfloor)$ 个最贴近 $z=1$ 节点连向出口）。 |
| `r_loc`, `r_comp`, `drift_z` | 局部连接半径、侧抑制半径与前向轴向漂移 | `r_loc` $\in [0.10, 0.65]$（内部校验宽限 $[0.08, 0.70]$）决定边连接高斯概率 $p_{\text{II}}(i,j) = \exp(-d_{\text{cyl}}(i,j; \text{drift}_z)^2 / (2r_{\text{loc}}^2))$；`r_comp` $\in [0.10, 0.55]$（内部校限 $[0.08, 0.70]$）划分去自环的局部竞争邻域 $d_{\text{iso}} \le r_{\text{comp}}$；`drift_z` $\in [-0.30, +0.30]$ 演化出由 $z=0 \to z=1$ 前馈或反馈的定向连接偏爱。 |
| `comp_w` / `comp_u32` | 局部竞争权重掩码矩阵 | 在侧抑制邻域内的归一化均方权（`readout-free` 中内部去自环、运动区 $M \setminus \{m\}$ 互为竞争邻域，无自环竞争，严格保障跨动作对称与排列等变）。 |
| `p_conn` / `p_conn_uniform` | 非空间模型内部稀疏连接密度 | `minimal-graph` 与 `Uniform` 无空间对照组全局均匀采样的 `I<-I` 边连接概率，范围 $[0.05, 0.95]$。 |
| `exit_flag`, `p_is`, `p_ii`, `p_exit` | 出口标志向量与各层连接概率场 | `exit_flag` $\in \{0, 1\}^{N_{\text{int}}}$ 标识哪些内部节点拥有直连运动层 $M$ 的轴突投影与运动副本回流权。 |
| $A^{\text{valid}}$ / `valid` / `valid_*_u32` | 静态有向拓扑掩码 | 出生阶段确定后成年期严禁擅改的布尔掩码，决定合法边集合（在 CUDA 融合核中按每 32 条边压缩打包为 `uint32` 位图 `valid_is_u32`, `valid_ii_u32`, `comp_u32` 实现 `__ffs` 零分支遍历）。 |
| $d_{\text{exp}}$, `inv_d` (`inv_d_is/ii/im/mi`) | 出生期望扇入与 $\mu$P 倒数缩放张量 | 每个节点入度 $d_{\text{exp}} = \max(1, \text{入边总数})$ 在出生时固化，`inv_d = 1 / d_exp` 乘在可塑增量 `W_d` 上，使得 $W_{\text{eff}} = W_{\text{init}} + W_d \cdot \text{inv\_d}$；$N$ 倍增减或 25% 细胞敲除时坚决不重算分母以实现严格零漂移缩放。 |

---

## 六、前向动力学、局部竞争、疲劳阈值与突触可塑性变量

### 6.1 输入、动作输出与自价值基准

| 符号 / 缩写 / 变量 | 类型 / 公式位置 | 精确定义、取值范围与因果时序说明 |
|---|---|---|
| $x_t$, `x_in` | 感官观测张量 `(B, P)` | 第 $t$ 拍环境送入的感官向量；在感官省略/盲测试验证中设 `omit_sensory=True` 使 `x_in = 0`。 |
| $r_{t-1}$ / `prev_reward` | 上一拍延迟到达标量奖励 `(B,)` | 智能体在第 $t$ 拍开头收到的上一拍行为结果回报（严禁偷窥当前尚未发生的动作回报 $r_t$）。 |
| `hit_reward`, `miss_penalty`, `reward_offset`, `noise_std` | 世界收益与噪声配置常量 | 正确提交得 `hit_reward`（$+1.0$）、错误提交罚 `miss_penalty`（$-1.0$）、全局代谢基底平移量 `reward_offset`（标准为 `0.0`，平移不变性测试为 `-0.05`）、背景高斯噪声标准差 `noise_std`（默认 `0.05`）。 |
| `logits`, `Q` / `Q^{rel}` / `q_cur` / `q_after` / `prev_q` | 动作偏好值输出 `(B, A)` | $A$ 个运动通道在动作采样前的非线性竞争净潜力（`readout-free` 中即 $u_{\text{net},m}$）或分立读出相对价值 $Q^{\text{rel}}_{t,m} = \frac{1}{N} W_d[m, I] h_t$；区分权重更新前快照 `q_cur` 与更新后用于实际行动采样的 `q_after`。 |
| $\pi_t$ / `pi_cur` / `pi_m` | 动作 Softmax 概率分布 `(B, A)` | $\pi_m = \exp(Q_m / T) / \operatorname{sorted\_sum}_a \exp(Q_a / T)$，控制温度下随机探测与策略期望计算。 |
| `temp` / $T$ | Softmax 策略温度系数 | `minimal-graph-v1` 优化后锁死为 `T = 0.05`；`v2` 与空间组可演化范围 `temp` $\in [0.04, 0.40]$。 |
| `gumbel_noise`, $a_t$ / `prev_a` / `a_new` | Gumbel-Max 噪声与 one-hot 动作 | 非确定性采样时用统一预生或确定性的 Gumbel 随机张量 `gumbel_noise` 选取最大分值索引为离散动作索引 `action`，转换为独热向量 $a_t \in \{0, 1\}^A$（`readout-free` 中 `M` 的活跃值直接使用 $a_m \cdot \text{lm}_m$）。 |
| $V_t$, `v_cur`, $v_0$ | 瞬时策略价值与纯标量基线 | 分立 TD 模型下 $V_t = \sum_m \pi_{t,m} Q_{t,m} + v_0$；**`readout-free` 无独立价值头模型直接退化为纯全局滑动平均标量基准 `v_0`**，$\delta_t = \operatorname{clip}(r_{t-1} - v_0,\; -3, 3)$，并通过 `v_0 <- clip(v_0 + v_lr * delta_t, -3, 3)` 在线吸收常偏移代谢税 `-0.05`。 |
| `v_lr` ($\alpha_v$), $\gamma$ (`gamma`) | 基线学率与未来折扣因子 | `v_lr` $\in [0, 0.30]$ 控制 $v_0$ 追踪平均回报速率；$\gamma \in [0, 0.90/0.95]$ 为跨步 TD 未来价值折扣（在 `readout-free` 中已移除独立价值预测故不再需要演化 $\gamma$）。 |
| $\delta_t$ / `delta` / `prev_delta`, `d_tanh`, `d_fb` | 截断时序差分 / 惊奇信号 | 限幅于 $[-3, 3]$ 的标量惊讶误差 $\delta_t$，双曲正切压扁 `d_tanh = tanh(delta_t)` $\in (-1, 1)$，上一拍存入状态用于本拍前向驱动的 `d_fb = tanh(prev_delta)`（如 `use_delta_fb=False` 则恒零）。 |
| `lesion_mask` / `lm`, `birth_seed`, `noise_seed` | 物理损毁掩码与可复现出生/微扰种子 | `lm` $\in \{0, 1\}^{N}$ 在 25% 随机细胞敲除实验中静默 1/4 节点（在脑死亡校验中全置 0）；`birth_seed` 唯一决定发育随机数抽样；`noise_seed` 控制 `PCG` / `Rademacher Hash` 可复现生成微扰序列。 |

### 6.2 膜电位整合、局部竞争与神经疲劳动态

| 符号 / 缩写 / 变量 | 类型 / 公式 | 精确定义、取值范围与功能作用 |
|---|---|---|
| `s_sum` ($s_i$), `i_sum`, `m_sum`, `static_drive` / `static_int` | 四分路前向膜电位汇流 | 对每个内部节点 $i$：$s_i = \operatorname{sorted\_sum}_p(W_{\text{eff}}[i, p] x_{t,p})$（感官入流），`i_sum` $= \sum_j W_{\text{eff}}[i,j] h_{\text{sub},j}$（循环微步入流），`m_sum` $= \operatorname{sorted\_sum}_m(W_{\text{eff}}[i,m] a_{t-1,m})$（上拍动作入流），`static_int` $= w_{\delta,i}\tanh(\delta_{t-1}) + b_{\text{init},i}$。 |
| `u` / `u_int` / `u_m` | 侧抑制前原始总膜驱动 | `u_int = s_sum + i_sum + m_sum + static_int`；对于运动出口单元 $m$（严格无 `S->M`、无 `M->M` 连边）$u_m = \sum_{j \in I} W_{\text{eff}}[m,j] h_{t,j}$。 |
| `u_bar` ($\bar{u}_i$) | 均值竞争场 (`spatial-local-probe`) | 在 `SpatialB/A` 中邻域竞争均值 $\bar{u}_i = \sum_k \text{comp\_w}_{ik} u_k$；因 `SpatialB` 验证正负对称均相消无法形成有效稀疏竞争而升级为下述 `u_rms_pos`。 |
| `u_rms` / `u_rms_pos` / `u_rms_m` | 正半波均方根局部竞争场 (`readout-free`) | 尺度不变的正半部均方根局部侧抑制：$$u_{\text{rms},i}^+ = \sqrt{\sum_{k \in \text{comp}(i)} \text{comp\_w}_{ik}\,\max(0, u_k)^2 + 10^{-8}}$$（运动边界区仅跨越其他动作 $M\setminus\{m\}$ 取正半波 RMS 求和），强力驱使组织自发涌现稀疏约 `8%..16%` 的赢者活跃峰。 |
| $\gamma_{\text{inh}}$ / `gamma_inh` | 局部竞争侧抑制强度标量 | `spatial-local` 中解码范围 $[0, 1.20]$；`readout-free` 中解码范围 $[0, 2.50]$；形成净竞争驱动 $u_{\text{net}} = u - \gamma_{\text{inh}} u_{\text{rms}}^+ - \theta$。 |
| `u_net` / `u_net_m` | 竞争及疲劳扣减后的净膜电位 | 最终送入非线性激活的净驱动；对运动单元，`u_net_m` 直接充当后续 softmax 策略采样的 `logits`。 |
| $\theta_i$ / `theta`, $\lambda_\theta$ / `lambda_th`, $\eta_{\text{fat},i}$ / `eta_fat_n` | 动态神经元适应阈值（突触/细胞疲劳） | 内稳态适应阈值状态：$\theta_i \leftarrow \operatorname{clip}\big((1 - \lambda_\theta)\theta_i - \eta_{\text{fat},i}\,\delta_t\,h_{t-1,i},\; 0,\; C_\theta\big)\cdot \text{lm}_i$（`spatial-local` 上限 $C_\theta=6.0$、`readout-free` 上限 $C_\theta=8.0$）；正奖赏期间激活节点的疲劳阈值降低（鼓励保留），负奖赏期间高激活节点阈值迅速升高（逼使失活切换，实现局部信用重路由）。衰减率 `lambda_th` 在 `readout-free` 中按对数尺度 $0.0002\times 500^{\sigma(g)}$ 解码于 $[0.0002, 0.10]$，长半衰期慢巩固即依赖更小的 $\lambda_\theta$。 |
| `act`, `act_clean`, `act_noisy` | 神经元非线性输出值 | 空间组织中统一为正半波双曲正切 $\operatorname{ReLU}(\tanh(u_{\text{net}})) \in [0, 1)$（令不活动神经元严格置 `0`，实现物理精确稀疏计算与零静默噪声）；`act_clean` 为零扰动净输出，`act_noisy` 为注入 $\sigma_\xi \xi_i$ 微扰后的实际采样输出。 |
| `h_i` / `h` / `h_new` / `prev_h` / `h_sub_last` | 神经元激活状态向量 | `minimal-graph-v1/v2` 中 $h \in (-1, 1)^N$；空间组织中内部神经元 $h_i \in [0, 1)$；`h_sub_last` 为上一个 `k_inner` 微步态。 |
| $\bar{h}_i$ / `h_ema`, $\tilde{h}_i$ / `hc`, `alpha_ema` / `ema` | 慢均值与去直流高通滤波状态 | 仅 `minimal-graph-v1` 使用：`h_ema` 以学率 `alpha_ema` 跟踪慢均值，`hc = h - h_ema` 去直流防饱和（`minimal-graph-v2` 及空间路线因证实其抹杀跨时代上下文而予以彻底废弃）。 |
| $\alpha_i$ / `alpha` / `alpha_n`, `alpha_sub_i` / `alpha_sub_n` | 时间整合泄露率与微步泄露率 | 主时间拍漏率 $\alpha_i \in [0.05, 0.99]$（`1` 为全覆写即时响应，接近 `0` 为长时记忆滞留）；在 `k_inner` 展开内按 $\alpha_{\text{sub},i} = 1 - (1 - \alpha_i)^{1/k_{\text{inner}}}$ 精确折算，使宏步衰变率严格等价于 `k_inner=1`。 |
| `w_a`, `w_c` | `minimal-graph-v1` 感官幅度门控参数 | 现已废弃的 `v1` 单一事件开关 $\alpha_i = \sigma(w_a + w_c |s_i|)$（静态高保守 `w_a < -4.6` 导致静默期内部循环直接停表）。 |

### 6.3 权重、偏置、局部轨迹、微扰与元可塑性更新参数

| 符号 / 缩写 / 变量 | 类型 / 公式位置 | 精确定义、取值范围与作用 |
|---|---|---|
| $W_{\text{init}}$, $W_d$ ($\tilde{W}_d$), $W_{\text{eff}}$ (`W_init`, `W_d`, `W_eff`) | 出生固定骨架、成年就地改写增量与有效权矩阵 | 有效突触权重恒遵守复合式：$W_{\text{eff}} = W_{\text{init}} + W_d$（在显式 $\mu$P 版本与空间内核中写作 `w_eff = w_init + w_d * inv_d`），将出生随机高维拓扑与生内局部自修改增量物理隔离。 |
| `b_init` / $b_i$ / `b_d` | 节点固有随机偏置与可塑偏置增量 | 内部神经元固定/可演化微弱偏置，`is_b`（`init_std_b`）控制其初始化方差（空间路线为 $[0, 2.0]$，保持初始激活对称打破），`v2` 还包含可塑偏置 `b_d`（学率 `lr_b` $\in [-1, 1]$）。 |
| `is_IS` / `is_II` / `is_IM` / `is_MI` / `is_b` (`init_std_blocks`) | 四大功能区块初始化标准差倍数 | 控制不同有向投射区块初值尺度：`minimal-v2` 中 `is_IS, is_II ∈ [0, 3.5]`、`is_IM ∈ [0, 2.5]`；空间组织中 `is_IS, is_II ∈ [0, 3.0]`、`is_IM ∈ [0, 2.0]`（配合扇入方根倒数 $1/\sqrt{\deg}$ 初始化）。 |
| $w_\delta$ / `w_delta` / `w_delta_std` | 上拍奖赏惊奇前向反馈权重与标度 | 将上一拍全局标量 $\tanh(\delta_{t-1})$ 缩放投射入每个内部节点 $i$ 的随机向量，令隐藏动力学在不泄露原始奖励常偏移的前提下感知环境成败转折。 |
| `lr_IS / lr_II / lr_IM / lr_MI / lr_b / lr_int / lr_n` ($\eta$) | 局域突触可塑性学习率 | 演化得到的无反传就地更新步长：`v2` 中带符号 `lr_* = scale * tanh(0.3*g) ∈ [-4, +4]`；`spatial/readout-free` 中各局部神经元非负 `lr_n ∈ [0, 1.50]`（在 `SpatialB/Uniform` 中还需保留带符号的独立读出学率 `lr_mi ∈ [-3, +3]`，直至 `readout-free` 将其合并进同一神经法则 `lr_n` 并彻底废除特权 `lr_mi`）。 |
| `c_0` / `c0_n`, `mod_n` / `td_mod` | 纯赫布共激活基线项与三因子神经调制项 | 在非微扰纯局部规则中，总修饰信号设为 $\text{mod}_n = c_{0,n} + \tanh(\delta_t)$：`c0_n` 使赫布绑定即使在持续奖励恒定期间亦持续固化局部相关表征，再叠加突发正负惊奇调向；`NP` 微扰组仅使用零均值 $\text{mod}_n = \tanh(\delta_t)$ 以保障无偏估计。 |
| $\rho_0$ / `rho_0`, `keep_w`, `keep_inst`, `keep_tr`, $C_{\text{cap}}$ / `w_cap` | 长程防饱和衰减与边界保护算子 | - `rho_0` $\in [0, 0.10]$ (`v2`) 或 $[0, 0.02]$ (`spatial/RF`)：惊奇依赖的软遗忘系数 `keep_w = 1 - min(0.99, rho_0 * |tanh(delta)|)`，防止无限长寿命下突触饱和。<br>- `keep_inst = 1 / (1 + 0.25 * lr_n * |mod_n| * e_post)`：内星归一化项，由突触后神经元自身总活跃积分反比收缩自身旧权重以防赢者垄断与权重爆炸。<br>- `keep_tr = (1 - alpha_n)`：时间资格迹自然衰减保持率。<br>- `w_cap`（`v2` 取 `64.0`，`spatial/RF` 取 `DEFAULT_W_CAP = 16.0`）：单槽硬限幅区间 $[-C_{\text{cap}}, +C_{\text{cap}}]$。 |
| $e_m$, $m_i$ (`1-hop credit`) | `v2` 中专用的 1 跳对称行动误差及回传信号 | $e_m = \delta_t a_{t-1,m}$ 仅在刚执行动作通道上记录 TD 误差；$m_i = \operatorname{sorted\_sum}_m(\tilde{W}_{d,mi} e_m)$ 作为 1 跳对称信用信号回授内部神经元（**这是 `v2` 与后续彻底取消对称权重转置的 `spatial/readout-free` 路线最本质的分水岭**）。 |
| $E$ / `e_mat` / $e_{ij}$ / `tr_{uv}` | 局域资格迹（Eligibility Trace）矩阵 | - 在 `minimal-graph-v2` 中表示 0 新增参数的内部灵敏度迹 $e_{ij}(t) = (1-\alpha)e_{ij}(t-1) + \alpha(1-\tanh^2 u_{t,i})\text{pre}_j(t)$；<br>- 在 `spatial/readout-free` 中表示严格因果的因果扰动/共激活合意迹：`e_mat` 按 `(1 - alpha_n)*e + alpha_n * (dh * pre)`（其中 `NP` 模式 `dh_int = sum alpha_sub * (act_noisy - act_clean)`、`dh_m = a_new - pi_m`；`Hebb` 模式 `dh_int = act_clean`、`dh_m = a_new`）累积并等待延迟回报核销。 |
| `e_post` | 突触后局部平均活动强度迹 | $e_{\text{post},i} \leftarrow (1 - \alpha_i) e_{\text{post},i} + \alpha_i |dh_i|$；专门用于计算局部内星归一化收缩分母 `keep_inst`，无任何全局信息。 |
| $\xi_i$ / `xi_int`, $\sigma_\xi$ / `sigma_xi` | 内部节点无偏探索微扰与振幅标量 | 由确定性硬件哈希 `rademacher_hash_pytorch` / CUDA `PCG` 生成独立同分布 $\xi_i \in \{-1, +1\}$，按振幅 $\sigma_\xi \in [0.02, 0.80]$ 加在 `act_noisy` 的净膜电位 $u_{\text{net}} + \sigma_\xi \xi_i$ 上构造 `NP` 节点微扰差分探索。 |
| `dh_i` / `dh_acc_int` / `dh_last_int` / `dh_m` | 当拍局部后向活动差分驱动量 | 累积整个 `k_inner` 微步跨度内净活动偏移（`S/M -> I` 用全步累计 `dh_acc_int`，微步间递归 `I -> I` 用最末微步 `dh_last_int`，运动出口用 `dh_m`）填入资格迹 `e_mat`。 |
| `d_ticks` (`D_b`) / `D_TRIAL` / `chunk_trials` | 演化微步展开深度与分块试次 | 每个环境试次在核内真实步进的微步数：`highres-fluid-v1` 中 `d_ticks = max(1, round(exp(g[12]))) >= 1`（无人工上限，逐体按需演化）；`true-step` 固定 $D \in \{1,4,8\}$；`minimal-flow-toy` 固定 `D_TRIAL = 6`；`chunk_trials` 为流场核分段执行与显存控制的分块试次数（默认 `150`）。 |
| `K_SYN` / `K_FL` / `N_mid` / `N_tis` / `N_src` | 高分辨率稀疏度与分域节点数 | `N_mid` 为中间内部节点数（`highres-fluid=192`, `true-step=64`, `minimal-flow-toy=48`），`N_tis = N_mid + A`、`N_src = P + N_tis`；`K_SYN`（`32`）与 `K_FL`（`<=32`）分别为每节点的稀疏突触入度与精确对称无向流场图最大度界（含第 0 位自环）。 |
| `l_syn` / `l_field` | 突触与流场空间核尺度 | 控制周期高斯距离核的局部带宽参数：`l_syn` 调制突触整合权重 `K_syn`，`l_field` 调制对称流场扩散与粘滞/对齐作用距离（`highres` 仅设 `1e-6` 防除零，余交基因演化）。 |
| `rho_i` / `v_i` / `nu` / `c_f` / `c_p` / `c_dam` / `c_alpha` / `c_rho` / `g_rho` | 空间流场物理量与调制系数 | 质量守恒密度 `rho_i`（严格保持总质量等于 `N_tis`）、局域流速矢量 `v_i`、黏滞阻尼 `nu`、活动推力系数 `c_f`、密度梯度压差系数 `c_p`、抑制堰塞门控系数 `c_dam`（`dam_only` 仅响应用于 `u_i < 0` 的抑制阻滞）、流向对齐突触门控系数 `c_alpha` 与密度增益 `g_rho(c_rho)`。 |
| `sigma_eps` / `np_mix` / `z_init_std` / `w_scale` / `r_floor` / `cov_mix` | 无界自然域参数 | `highres-fluid-v1` 摒弃上下界截断，采用 `exp()` 映射正尺度（噪声强度 `sigma_eps`、潜变量初标 `z_init_std`、靶标尺度 `w_scale`）与实轴恒等映射（奖励基线下界 `r_floor`、协方差减均值混合比例 `cov_mix`），`np_mix` 为 `sigmoid()` 映射的可塑性微扰混合比。 |
| `mu_visc`, `c_f_pos_ss / c_f_neg_ss`, `c_f_pos / c_f_neg`, `beta_neg`, `lam_c_trial / lam_e_trial / lam_th_trial`, `sigma_w0 / headroom / lr_abs` | `laminar-fluid-18d-v1` 18D 正交物理与层流驱动基因 | 砍除守恒密度后独立解耦的核心旋钮：`mu_visc ∈ (0,1)` 为向邻域均流场混合的层流黏性系数；`c_f_pos_ss, c_f_neg_ss ∈ R` 经 `c_f_* = nu * c_f_*_ss` 还原正（$h^+$）/抑（$h^-$）无界带符号推力/阻尼系数；`beta_neg ∈ R` 控制双极胞体迹 $h^+ - \beta_{\text{neg}}h^-$ 权重；`lam_c_trial, lam_e_trial, lam_th_trial, eta_th_trial` 按 $D_b$ 正交折算为单拍时间常数；`sigma_w0` 与 `headroom` 正交参数化初权尺度与稳态靶标上限 $w_{\text{scale}} = \sigma_{w0}(1+\text{headroom})$、`lr_abs = eta_w * w_scale`。 |
| `alpha_std` | 流场矢量定向门控标准差 | 统计突触定向增益 $\alpha_{j\to i}=\exp(c_\alpha \hat{v}_i\cdot\hat{u}_{j\to i})$ 在组织边上的离散标准差，衡量 3D 矢量场方向挑选通路是否真正激活（如 `mirror_s_long s0` 达 `0.090..0.139`）。 |
| `RewTick` / `AllTick` / `TAU_SLOW` / `BPTTBoot` / `BPTT_BOOT_TRIALS` | 真步进刷新节拍与引导对照 | `TAU_SLOW = 0.05` 慢基线时间常数；`RewTick` 仅在提交微步 $\tau = D-1$ 刷新价值与权重，`AllTick` 则在全部 $D$ 微步持续驱动更新；`BPTTBoot` 为 `minimal-flow-toy` 中出生前 `BPTT_BOOT_TRIALS = 40` 步反向传播预热初权对照组。 |
| `g_mat` / `g_{uv}`, `M_tr` / `V_sq`, $\beta_1, \beta_2$, `inv_bc1` / `inv_bc2`, $\varepsilon$ (`ADAPT_EPS`) | 局域元可塑性自适应一二阶统计量 | 边局部梯度驱动 $g_{uv} = \text{mod}_u \cdot e_{uv}$；一阶动量态 `M_tr` / $M_{uv}$（仅 `v2` 带 $\beta_1 \in [0, 0.95]$）、二阶累积均方态 `V_sq` / $V_{uv}$（`v2` $\beta_2 \in [0.50, 0.995]$、`readout-free` $\beta_2 \in [0.80, 0.998]$），偏差修正系数 `inv_bc1 / inv_bc2` $= 1 / \max(1 - \beta_{1,2}^t,\; 10^{-6})$，分母稳定项 $\varepsilon = 10^{-4}$ (`readout-free`) 或 `ADAPT_EPS = 1e-5` (`v2`)，执行逐边自定标步长（无动量仅用 RMS 称 `Edge-RMS`）。 |

---

## 七、评估指标、机理诊断、因果控制与统计量

### 7.1 行为表现与内部结构诊断指标

| 指标简称 / JSON 键名 | 中文全称与物理计算公式 | 解释与判断标准 |
|---|---|---|
| `overall_return` / `ret` | 全局平均每拍净收益 | 跨全部 $T$ 拍的总奖励平均值（若设为零代谢偏置则在正对 `+1.0`、错答 `-1.0` 下对应提交步准确率直接变换：$2 \times \text{acc} - 1$ 于纯提交流，或带等待计税的连续流总分），为演化搜索的唯一单一优化适应度目标（无任何拼盘辅助项）。 |
| `commit_acc` / `acc` | 全部提交步平均准确率 | 只在需要做决策输出的触发步（`READY` / `COMMIT` 步）统计智能体选中唯一正确目标动作的总体比例（4 选 1 严格平衡任务下纯蒙猜基线为 **`0.2500`**）。 |
| `era0_late_acc` / `e0`, `era1_late_acc` / `e1` | Era 0 / Era 1 末期稳定掌握准确率 | 在规则切换前首个及第二个时代的后半段（规则稳定掌握后）动作提交准确率，评估**单规则可学性极限与新规则从冲突中恢复学习能力**。 |
| `post_switch_acc` / `post`, `post_switch_return` | 规则发生切换后的全局平均表现 | 跨越 Era 0 首次边界切入 Era 1 错排与 Era 2 回访后的全段平均准确率与平均回报（剥离初始容易学习的 Era 0，直接衡量**非平稳迁移适应**）。 |
| `revisit_first4_acc` / `rev4`, `revisit_first8_acc` / `rev8` | 旧规则突然回归后前 4 / 前 8 个提交回合准确率 | 当规则从冲突的 `r1` 毫无征兆突然切回老规则 `r0` 后，最开始仅有的 `4` 次或 `8` 次交手内智能体表现如何（**直接揭露系统是否真正保住了旧规则慢骨架，而非仅仅每次快速推翻重学**；如模型只会快速覆盖重学，哪怕后期分极高，`rev4` 仍会跌到 `0.02..0.25` 甚至低于随机线）。 |
| `delay_commit_acc`, `long_delay`, `probe_efficiency`, `old_return_first3_acc` (`old3`) | 早期基准细分准确率与探针指标 | 分别为变长等待黑窗后提交准确率、最长黑窗 `d=4` 准确率、通过探针动作试出未知规则的净效率与老规则重访前 3 次尝试准确率。 |
| `ACC`, `BWT` | 外部标准持续学习平均精度与后向迁移率 | 仅用于 `continual-standard-v1` / `v6`（MNIST/Fashion 等 Domain-IL）：`ACC` 为终末历任所有任务测试均值，`BWT`（Backward Transfer）为学完后续任务后对以前任务的精度变化均差（负值即遗忘）。 |
| `subspace_snr_era0` / `subspace_snr_era1` (`SNR`) | 高维噪海因果子空间权值信噪比 | 专门在 `mirror_b` / `mirror_b4` 上测量内部 `I<-S` 有效权重在真实少数因果端口上的均方根强度与无关白噪干扰端口均方根强度之比：$$\text{SNR} = \frac{\operatorname{RMS}(W_{\text{eff}}[I, \mathcal{S}_{\text{sig}}])}{\operatorname{RMS}(W_{\text{eff}}[I, \mathcal{S}_{\text{noise}}])}$$ `ReadoutOnly` 等固定随机投射严格 $\approx 1.00\times$，表明内部 `W_IS` 无真去噪；$\text{SNR} > 2.0\times$ 则实证神经元真正在高维噪海中学会了修剪无用噪声通道。 |
| `mean_active_frac` / `act` | 空间组织平均神经激活稀疏比例 | 全生命周期全部内部节点满足 $h_i > 10^{-3}$ 的时均占空比；`V2_Full_18` 用双曲正切 $\tanh$ 近乎稠密 `0.997..0.999`，而无读出 `u_rms_pos` 竞争压到健康的稀疏活动 `0.088..0.167`。 |
| `era0_era1_active_jaccard` / `jac` | 跨时代活跃亚群重合度 (Jaccard Index) | Era 0 末与 Era 1 末高频活跃内部节点集合的 $|\mathcal{A}_0 \cap \mathcal{A}_1| / |\mathcal{A}_0 \cup \mathcal{A}_1|$；若近 `1.0` 说明全脑一锅端一起改，下降至 `0.40..0.75` 说明不同时代征召了差异化功能亚群与路由分工。 |
| `mean_theta` / `th` | 内部神经元平均适应疲劳阈值 | 全周期全部节点 $\theta_i$ 的时间-群落均值；无疲劳对照组恒为 `0.000`。 |
| `wd_sat_frac` / `sat`, `wd_*_rms` | 动态权重撞墙饱和比例与块级 RMS 幅值 | `wd_sat_frac` 为可塑边 $|W_d|$ 触及或逼近裁剪上限 $C_{\text{cap}}$ 的槽位比例（检测长程奔溃爆炸）；`wd_is_rms / wd_ii_rms / wd_mi_rms` 分别监测感官入边、内环与出口读出三块动态增量 `W_d` 的整体振幅。 |
| `linear_ridge_ceiling`, `frozen_ro64_tanh_ceiling`, `nonlinear_oracle_ceiling` | Oracle 理论可学性门禁天花板 | 开跑任何神经演化之前必须在世界流上预标的三大能力下/上界：(1) 在线滑窗线性岭回归天花板；(2) `N=64` 固定随机特征矩阵 $\tanh(W x)$ + 仅线性读出（直接标定 `ELM`/`ReadoutOnly` 上限）；(3) 含全部交叉非线性基的真实最优点天花板（用于验证基准本身是否“足够难”且严格区分架构层次）。 |

### 7.2 因果干预控制、不变式检查与统计推断术语

| 术语 / 控制组名 | 含义与验证要求 |
|---|---|
| `no_plasticity` / `zero_plasticity` | **去可塑性阴性对照**：锁定已演化基因参数但强制 `plastic=False`（`W_d ≡ 0`），验证模型行为必须彻底退化到蒙猜基准线（证明性能并非来自出生自带固定规则记忆）。 |
| `shuffled_reward` / `shuffled_feedback` | **奖赏因果置乱阴性对照**：跨步骤打乱送入模型的奖励时间顺序，保留奖赏边缘分布但破坏行动因果联动，验证性能必须同步崩塌到盲猜随机线（严禁模型仅依赖感官共现偷学而不管奖赏）。 |
| `omit_sensory` / `zero_sensory` | **盲感官省略漏洞自检**：强制将每步环境输入全部清零 (`x_in = 0`) 令模型完全“闭眼”运行。在严密平衡 4 动作世界（`mirror_s`、`mirror_b4`）中必须精确落到 `0.2500`；此前因 `mirror_a / mirror_b` 存在每时代只启用 2/4 动作的结构盲区，曾借此探照出智能体仅靠记住 2 选 1 统计偏好拿 `0.45..0.49` 的漏洞，进而驱动设计出了严格封死到 `0.2500` 的 `mirror_s` 与 `mirror_b4`。 |
| `zero_h_wait` / `zero_h_on_delay` | **等待期内部状态归零干涉**：仅在无奖惩等待/延迟步瞬间清零全部 $h$ 状态（保留持久权重 `W_d`），拆分检验短期在线工作记忆与长期突触权重存储各自承重比例。 |
| `tax_neg005` | **恒定代谢税平移不变性验证**：对全部输入奖赏额外加平移 `-0.05`（`reward_offset=-0.05`），检验 `v_0` 是否完整吸收常数偏移且还原税后准确率和动作轨迹高度保持不变。 |
| `silent_omission_0` | **无惩罚静默省略测试**：不提交动作也不扣分背景下测试等待态持续保持稳定性。 |
| `lesion_25pct` | **25% 物理神经元随机损毁鲁棒性**：在成年周期中强行令连续 25% 神经元切片死亡（`lm=0`），验证凭借 $\mu$P 固定扇入缩尺与黄金比例交错撒点，模型性能无断裂崩溃且无重标定漂移。 |
| `zeroshot_scale_N32..128` | **跨体量零样本直接缩放曲线**：将仅在 `N=64` 演化的基因，**不经任何二次微调或参数重写**直接发育构建为 $N \in \{32, 48, 64, 96, 128\}$ 个节点的更大/更小神经组织并上留出集盲测准确率趋势。 |
| `s_to_m_shortcuts` | **感官到动作直连捷径边数**：统计从感官输入端 $S$ 直接连向动作出口 $M$ 的边数（`highres-fluid-v1` 严格禁止为 `0`；`true-step-act-wb-v1` 全连允许直达）。 |
| `dead_motor_frac` / `active_motor_mean` | **运动出口失活率与平均激活数**：前者检测噪声打死出口的比例，后者接近 `4.0`（如 `3.9991`）时指示四出口全开饱和作弊（忽略输入按常数输出）。 |
| `min_rho` / `mass_drift_max` / `v_norm` / `vx_mean` | **空间流场守恒与动力学健康度**：最低节点密度、全生命期总质量相对 `N_tis` 的最大误差漂移、平均流速模长及 $x$ 轴净流速。 |
| `freeze_middle` / `random_rewire` | **机械因果控制（冻结内部 / 端口置换）**：`freeze_middle` 冻结全部 `0..N_mid-1` 中间节点可塑性，检测学习是否仅发生在表层读出（`true-step-act-wb-v1`）；注：`random_rewire` 在 `highres_fluid_probe` 与 `unified_tissue_probe` 中实为联合置换 `S/M` 外部端口映射以检验无坐标置换不变性（与 `v2` 重连内部拓扑语义区分）。 |
| `brain_dead_max_abs_logit` / `brain_dead_wd` / `brain_dead_logits` | **脑死亡零偏置安全检查**：所有神经元 `lm=0` 全灭时强制所有动态更新和输出 logits 严格为 `0.0`（杜绝任何外挂全局偏置兜底作弊）。 |
| `dual_perm` / `dual_perm_trained` / `dual_perm_max_diff` (`port_perm`, `action_perm`) | **纯 FP32 双端排列精确等变性校验**：同时对环境端口映射 `port_perm`（`S`）与动作通道 `action_perm`（`M`）施加随机排列并对应重排个体状态，验证在关闭 TF32 的纯 FP32 下两次轨迹输出误差与动作索引不匹配次数严格为 **`0.0`**。 |
| `mup` ratios | **$\mu$P 尺度不变性校验**：在 `readout_free_kernel.py --verify` 下跨 $N_{\text{tot}} \in \{32, 64, 128\}$ 检查入流总标准差比例严格处于稳定包络内（实测比值 $< 1.20$）。 |
| `n / m`, `CI95`, `t_ci95_half`, `boot_ci95_low/high`, `cohens_dz` ($d_z$), `p_exact`, `p_holm`, `p_fdr`, `audit_flags` | **统计显著性与审计算子**：配对世界样本数（通常 `n=20` 留出测试、`m=5` 开发）、95% 学生 t 置信半径与自助抽样置信区间、配对 Cohen's $d_z$ 效应量、精确全枚举配对符号置换检验 $p_{\text{exact}}$（$2^{20} = 1,048,576$ 精确枚举，两尾最小值约 `2e-6`）、Holm-Bonferroni 族误校正 $p_{\text{holm}}$ 与 Benjamini-Hochberg 错误发现率 $p_{\text{fdr}}$，以及诚实记录任何简化对照组反超主模型的审计标签 `audit_flags`。 |

---

## 八、演化训练外环与评测脚本配置变量

| 变量 / 配置名 | 默认典型值 / 范围 | 精确定义 |
|---|---|---|
| `DEV_WORLD_SEEDS` / `EVAL_WORLD_SEEDS` | `5101..5105` / `5201..5220` | 物理隔离的 5 个开发世界种子（演化仅可见此集）与 20 个隔离盲测留出世界种子（最终测试报告全部产出源）。 |
| `train_seeds` | 如 `(0,1)` 或 `(0,1,2)` 或 `(0..4)` | 独立从头演化多次完整随机种群的重复随机种子列表，用以检验结论对初始化幸运种子的稳健性而非挑单峰结果。 |
| `init_pop`, `evo_gens`, `pop_pairs` | 如 `96/128`, `45/60/75/140`, `16` | SNES 种群中心初始化随机探测数、演化总代数、及每代对偶正反采样的候选向量对数（构成批大小 $B$）。 |
| `birth_reps`, `eval_reps` (`n_eval_reps`) | `2` / `4` | 训练适应度单个体重复采样 `birth_seed` 重抽次数，与留出盲测阶段每个测试世界独立分配的不同出生体量（故 `n=20` × `4` 代表每组实际评价 `80` 个独立成年个体生命周期）。 |
| `dim`, `spec` (`V2ArmSpec` / `ProbeArmSpec` / `RFArmSpec`) | `8..44` | 该实验臂编码基因向量的精确自由参数整数维度及结构描述符（`engine`, `spatial_mode`, `k_inner`, `use_np`, `use_rms`, `frozen_internal`, `no_fatigue` 等开关配置）。 |
| `total_wall_sec` / `world_wall_sec` | 实测秒数 | 全实验套或单个世界从预检、多随机种子训练到全盲评测、对照与跨体量缩放完毕的实际端到端耗时（秒）。 |
| `VAL_DEV_SEEDS` / `DYN_DEV_BASE` / `Speciated SHADE` / `mem_F` / `mem_CR` | `laminar-fluid-18d-v1` 演化隔离器与自适应微分进化参数 | `DYN_DEV_BASE = 20000` 为每代在线动态重抽 `split="dev"` 的隔离起始种子区，彻底杜绝静态少数样本背题过拟合；`VAL_DEV_SEEDS = 10000..10019` 为进化结束后专门负责挑选最终冠军的独立静态验证开发集；`Speciated SHADE` 在归一化表型空间动态划分物种并以 `current-to-pbest/1`、历史档案 `archive`、3 物理连锁块交叉及 Lehmer 加权自适应记忆 `mem_F / mem_CR` 替代早先单中心 `SNES`。 |
| `cross_world_transfer` | 跨世界迁移评估矩阵 | 把在甲世界（如 `mirror_b4`）演化学得的冻结基因组不经修改直接放入乙/丙世界（如 `mirror_s`、`mirror_s_long`）生长评测其跨任务泛化分，检验基因是通用自组织规则还是仅过拟合特定世界的时空分布。 |
