# 极简非对称 3D 层流矢量场与 18D 解耦演化证据（`laminar-fluid-18d-v1`）

> 本证据包归档 `2026-12-05` 对空间流场架构实施**“减法重构”**后的新一代纯层流矢量场实证结果：彻底砍掉标量密度 $\rho$、质量守恒平流、压力梯度 $c_p$、对称无向流体图 `fl_nb` 与 `0.05` 截断等全部冗余机制，仅保留**单向有向稀疏突触邻域 + 3D 层流黏性速度场 $\vec{v}_i$ + 可正可负无界双极神经驱动（正推/负阻尼/`0` 静止）+ 流速门控可塑性**，并将全套硬编码时间尺度参数解耦进 **18D 3 物理连锁块基因组**，以 **Speciated SHADE** + **动态隔离 `dev` 世界** + **静态 `VAL_DEV_SEEDS` 选冠** + **延寿 `era_len=2400`（`T=7200`）**，通过 `TPN=4` 寄存器常驻 NVRTC 内核（`0B spill`）与双卡 LPT 动态工作窃取完成 `EVAL=5201..5220` 双轨盲测与三维度收敛诊断。
>
> - **源码模块**：[laminar_fluid_kernel.py](../../../experiments/genomic_agent/laminar_fluid_kernel.py)、[highres_fluid_genetics.py](../../../experiments/genomic_agent/highres_fluid_genetics.py)、[test_highres_fluid_genetics.py](../../../experiments/genomic_agent/tests/test_highres_fluid_genetics.py)；
> - **前序对比**：无界对称密度流场 [highres-fluid-v1](../highres-fluid-v1/README.md)、稠密直连基线 [true-step-act-wb-v1](../true-step-act-wb-v1/README.md)；
> - **正式汇总 JSON**：[highres_laminar3d_genetics_20seed.json](highres_laminar3d_genetics_20seed.json)（`59,288` 字节，SHA-256 `be01c31928f3f8c0dd8702eef49ee5b566efadebbe3c324b7b94b02f60dc04b1`）。

---

## 一、减法物理模型、18D 解耦基因组与 Speciated SHADE 协议

### 1.1 相对 `highres-fluid-v1` 的减法重构

1. **彻底移除的冗余机制**：删除质量守恒标量密度 $\rho_i$、密度梯度压差 $c_p$、对称无向流体邻域 `adj | adj.T`（`fl_nb`）与第二空间尺度 `l_field`、时间均值 $\bar{h}_i / \lambda_{\text{bar}}$、协方差混合 `cov_mix`、奖赏截断下界 `r_floor`、微扰噪声与门控 `0.05` 硬下限截断。
2. **单一有向稀疏突触几何（$N_{\text{mid}}=192, P=16, A=4, K_{\text{SYN}}=32$）**：全部组织单元 $N_{\text{tis}}=196$ 与感官/组织源 $N_{\text{src}}=212$ 嵌入无坐标边界三维环柱流形 $[0, 1]_x \times T^2$（感官位于 $x=0$，动作位于 $x=1$），每个节点按周期距离取最近 `32` 个源节点构成单一有向邻域 `syn_nb`（出生实测全员 `s_to_m_shortcuts = 0`），共享归一化高斯核权 $\hat{K}_{\text{syn}}[i,m] = \exp(-d_{im}^2 / 2 l_{\text{syn},i}^2) / \sqrt{\sum_{m'} \exp(-d_{im'}^2 / l_{\text{syn},i}^2) + 10^{-8}}$。

### 1.2 三条核心单拍动力学方程（每试次展开 `D_b` 微拍，无人工截断）

每个试次 $k$ 在内核内执行 $\tau = 0, \dots, D_b - 1$ 拍（$D_b \ge 1$，硬件守护上限 `96`）：

1. **矢量定向传播与双极胞体稳态**：
   $$\hat{v}_i = \frac{\vec{v}_i}{\sqrt{\|\vec{v}_i\|^2 + 1}},\qquad \alpha_{j\to i} = \exp\!\big(c_\alpha (\hat{v}_i \cdot \hat{u}_{j\to i})\big),\qquad \text{syn}_i = \sum_{m=0}^{31} \hat{K}_{\text{syn}}[i,m]\,\alpha_{j_m\to i}\,W_{i,j_m}\,\text{src}_{j_m}$$
   $$u_i \leftarrow (1-\lambda_{u,i})u_i + \lambda_{u,i}\,\text{syn}_i,\qquad \tilde{u}_i = \tanh(u_i + \theta_i),\qquad h_i^+ = \max(0, \tilde{u}_i),\qquad h_i^- = \max(0, -\tilde{u}_i)$$
   $$\theta_i \leftarrow (1 - \lambda_{\theta,i})\theta_i + \eta_{\theta,i}(h_{\text{target},i} - h_i^+),\qquad s_{\text{trace},i} = h_i^+ - \beta_{\text{neg},i}\,h_i^-$$
   其中轴突输出单向取非负 $h_i^+$，胞体抑制端 $h_i^-$ 以无界带符号系数 $\beta_{\text{neg}} \in \mathbb{R}$ 参与双极负逻辑归因，动态阈值自然衰减 $\lambda_\theta$ 与适应率 $\eta_\theta$ 解耦。
2. **有向层流黏性混合与正/抑无界双驱动**：
   $$\vec{v}_{\text{lam},i} = (1 - \mu_{\text{visc},i})\vec{v}_i + \mu_{\text{visc},i}\frac{\sum_{j_m \ge P}\hat{K}_{\text{syn}}[i,m]\vec{v}_{j_m}}{\sum_{j_m \ge P}\hat{K}_{\text{syn}}[i,m]}$$
   $$\text{push}_i = \max(0, c_{f,\text{pos}})\,h_i^+ + \max(0, c_{f,\text{neg}})\,h_i^-,\qquad \text{damp}_i = \max(0, -c_{f,\text{pos}})\,h_i^+ + \max(0, -c_{f,\text{neg}})\,h_i^-$$
   $$\vec{v}_i \leftarrow (1-\nu_i)e^{-\text{damp}_i}\vec{v}_{\text{lam},i} + \text{push}_i \sum_{m=0}^{31} \hat{K}_{\text{syn}}[i,m]\,| \text{src}_{j_m} |\,\hat{u}_{j_m\to i}$$
   其中神经元激活充当唯一非守恒驱动力：$c_{f,\text{pos}}, c_{f,\text{neg}} \in \mathbb{R}$ 正值为顺流推力、负值为指数阻尼、`0` 为无驱动。
3. **双时间常数因果迹与流速门控靶向可塑性**：
   $$q_{ij} = \alpha_{j\to i}\,\text{src}_j,\qquad c_{ij} \leftarrow (1-\lambda_{c,i})c_{ij} + \lambda_{c,i}\,s_{\text{trace},i}\,q_{ij},\qquad e_{ij} \leftarrow (1-\lambda_{e,i})e_{ij} + \lambda_{e,i}\,c_{ij}$$
   仅在提交拍 $\tau = D_b - 1$ 且环境就绪时更新奖赏基线 $\delta = r_{\text{eff}} - \bar{r}$、$\bar{r} \leftarrow (1-\lambda_r)\bar{r} + \lambda_r r_{\text{eff}}$，并由本地流速模长 $\|\vec{v}_i\|$ 直接门控学习速度：
   $$\gamma_{ij} = \eta_{w,i}\,\|\vec{v}_i\|\,|\delta \cdot e_{ij}|,\qquad W_{ij} \leftarrow W_{ij} e^{-\gamma_{ij}} + w_{\text{scale},i}\operatorname{sign}(\delta\cdot e_{ij})(1 - e^{-\gamma_{ij}})$$

### 1.3 18D 正交三连锁块基因组与 Speciated SHADE 协议

| 连锁块 | 维度范围 | 解码物理量（全自然数学域，无人工截断） |
|---|---|---|
| **Block 0**（快传播与稳态） | `0..6` | `d_ticks = max(1, round(exp(g[0])))`, `sigma_w0 = exp(g[1])`, `lam_u = sigmoid(g[2])`, `h_target = exp(g[3])`, `eta_th_trial = exp(g[4])`, `lam_th_trial = sigmoid(g[5])`, `l_syn = max(1e-6, exp(g[6]))` |
| **Block 1**（试次塑性与奖赏） | `7..12` | `headroom = max(1e-12, exp(g[7]))`（$w_{\text{scale}}=\sigma_{w0}(1+\text{headroom})$, $z_{\text{init}}=\frac{1}{2}\ln(1+2/\text{headroom})$）, `lr_abs = exp(g[8])`（$\eta_w=\text{lr\_abs}/w_{\text{scale}}$）, `lam_c_trial = sigmoid(g[9])`, `lam_e_trial = sigmoid(g[10])`, `beta_neg = g[11] ∈ R`, `lam_r = sigmoid(g[12])` |
| **Block 2**（3D 层流矢量场） | `13..17` | `nu = sigmoid(g[13])`, `mu_visc = sigmoid(g[14])`, `c_f_pos_ss = g[15] ∈ R`（$c_{f,\text{pos}}=\nu c_{f,\text{pos,ss}}$）, `c_f_neg_ss = g[16] ∈ R`（$c_{f,\text{neg}}=\nu c_{f,\text{neg,ss}}$）, `c_alpha = g[17] ∈ R` |

- 所有试次尺度衰减率均通过 $1 - (1 - \lambda)^{D_b} = \lambda_{\text{trial}}$ 精确折算至单拍系数，实现微步深 $D_b$ 与塑形/稳态时间常数的正交解耦。
- **演化与隔离协议**：Speciated SHADE（种群 `n_pop=48`, 历史档案 `archive_max=96`, 归一化表型空间动态物种划分 + 类内 `current-to-pbest/1` + 40% 3-block 连锁交叉 + 加权 Lehmer 均值自适应 `(M_F, M_CR)` + 同世界 1-on-1 配对淘汰）；训练代数 `evo_gens = 80`，每代在线重抽 `n_dev = 4` 个动态隔离 `split="dev"` 世界（种子自 `DYN_DEV_BASE = 20000` 起），生命周期拉长为 **`era_len = 2400`（`3 × 2400 = 7,200` 试次）**；进化结束后仅用独立静态开发集 `VAL_DEV_SEEDS = 10000..10019` 从末期/历史候选池选出冠军；最终在严格隔离盲测集 **`EVAL = 5201..5220`**（`n=20`, `eval_reps=4`, `chunk_trials=600`）同时汇报 **`3×2400` 主口径** 与 **`3×1200` 规范对齐口径**。

---

## 二、`TPN=4` NVRTC 内核预检与双卡 LPT 动态调度实测

采用 `TPN=4`（每神经元 4 线程协同处理 `EDGES_PER_T=8` 条有向边、`bthreads=800`、`__launch_bounds__(800, 1)`、`short4(ux, uy, uz, j)` 驻留动态共享内存 `51,200 B`、`float4 sh_node[2][MAX_SRC]` 乒乓缓冲、`COLLECT_DIAG` 编译期隔离与 LPT 批内 `d_ticks` 降序调度）。双卡预检与调度指标如下：

| 门禁 / 调度项 | 实测结果（`sm_89 RTX 4060 Ti` 与 `sm_120 RTX 5070 Ti Laptop`） |
|---|---|
| **4 核变体寄存器与溢出** | `3D_Laminar_{Pl,NP}_{Fast,Diag}` 全员 **`regs = 72, local_spill_bytes = 0 B`**, `shared = 17936..23088 B`, `dyn_shared = 51200 B`, `block_threads = 800` |
| **禁忌词与 18D 双射精确性** | `zero_banned_hits = True`；`bijection_max_err = 8.404e-06`（全参数反推偏差 $< 10^{-5}$） |
| **PyTorch vs CUDA 逐拍等价** | 异质 `d_ticks` + 混合 `+/-/0` 符号输入下：`hit_diff = 0`, `w_diff = 5.102e-05`, `vel_diff = 6.941e-05`, `diag_acc_diff = 6.104e-05`, `diag_max_w_diff = 4.8e-07` |
| **双边 `(S+M)` 联合置换等变 & 闭眼检验** | `dual_perm_max_diff`: **`w_diff = 0.0, vel_diff = 0.0`**；`omit_sensory_acc = 0.2487`（严守四选一随机线 `0.25`） |
| **SHADE `T=7200` 单代烟雾耗时** | 本机 `RTX 4060 Ti`: `4.72 s/gen`（单次完整 SHADE 冒烟总计 `12.98 s`） |
| **4 任务双卡 LPT 正式运行** | 总墙钟 **`1475.66 s`（`24.6 min`）**，**`balance_efficiency = 0.8799`**（本机 `2` 任务 `1473.24 s` + 副机 `2` 任务 `1119.36 s`；`mirror_b4: 709.46 s`, `mirror_s_long: 762.13 s`） |

---

## 三、双世界双轨盲测主表与五项因果控制

### 3.1 隔离盲测对比主表（`EVAL=5201..5220`, `n=20`, `eval_reps=4`）

| 世界与对照线 | 评测寿命 | `overall_return` [95% Boot CI] | `commit_acc` [CI] | `e0 / e1` | `post_switch_acc` | `rev4 / rev8` | 分种子 (`s0 / s1`) |
|---|---|---|---|---|---|---|---|
| **`mirror_b4` · `3D_Fluid_Matched`（[highres-fluid-v1](../highres-fluid-v1/README.md)）** | `3×1200` | `-0.47668` `[-0.48050, -0.47267]` | `0.26166` | `0.2712 / 0.2636` | `0.2613` | `0.2391 / 0.2422` | `-0.49809 / -0.45528` |
| **`mirror_b4` · `18D Laminar`（同口径对齐）** | `3×1200` | **`-0.42830`** `[-0.43445, -0.42206]` | **`0.28585`** `[0.28277, 0.28897]` | **`0.3047 / 0.3085`** | **`0.28890`** | `0.2344 / 0.2555` | — |
| **`mirror_b4` · `18D Laminar`（完整主口径）** | `3×2400` | **`-0.37578`** `[-0.38340, -0.36818]` | **`0.31211`** `[0.30830, 0.31591]` | **`0.3491 / 0.3429`** | **`0.31731`** | **`0.2703 / 0.2633`** | **`0.31563 / 0.30859`** (`acc`) |
| **`mirror_s_long` · `3D_Fluid_Matched`（[highres-fluid-v1](../highres-fluid-v1/README.md)）** | `3×1200` | `-0.34534` `[-0.35277, -0.33844]` | `0.32733` | `0.3241 / 0.3429` | `0.3329` | `0.2516 / 0.2383` | `-0.36839 / -0.32228` |
| **`mirror_s_long` · `18D Laminar`（同口径对齐）** | `3×1200` | **`-0.24640`** `[-0.25838, -0.23393]` | **`0.37680`** `[0.37081, 0.38304]` | **`0.3868 / 0.4251`** | **`0.39660`** | `0.2172 / 0.2367` | — |
| **`mirror_s_long` · `18D Laminar`（完整主口径）** | `3×2400` | **`-0.15244`** `[-0.16708, -0.13807]` | **`0.42378`** `[0.41646, 0.43096]` | **`0.4542 / 0.4651`** | **`0.44322`** | **`0.1656 / 0.1734`** | **`0.42398 / 0.42358`** (`acc`) |

> **关键进步**：1）在同口径 `3×1200` 上全面大幅超越 `highres-fluid-v1` 的 `3D_Fluid_Matched`（`mirror_b4` `+0.0484` 回报、`mirror_s_long` `+0.0989` 回报），且在主口径 `3×2400` 均已超过稠密直连 `true-step-act-wb-v1`（`0.30004 / 0.40834`）；2）**彻底消除种子分化**：两个独立随机种子在 `mirror_b4`（`-0.36875 / -0.38282`）与 `mirror_s_long`（`-0.15205 / -0.15283`）双双稳定收敛破局，无一失效；3）`sat90% = 0.00%`（全程零权重触顶饱和）。

### 3.2 五项独立因果控制验证（`3×2400`, `n=20`）

| 控制组 | `mirror_b4` (`ret / acc / diff_acc / p_exact`) | `mirror_s_long` (`ret / acc / diff_acc / p_exact`) | 因果含义 |
|---|---|---|---|
| **完整基线（`intact`）** | `-0.37578 / 0.31211` | `-0.15244 / 0.42378` | 正常生内可塑 + 层流工作态 |
| **`no_plasticity`** | `-0.49926 / 0.25037` (`+0.06174, p=2e-6`) | `-0.51332 / 0.24334` (`+0.18044, p=2e-6`) | 冻结突触立即跌回随机线（非出生背题） |
| **`shuffled_reward`** | `-0.50009 / 0.24995` (`+0.06215, p=2e-6`) | `-0.50183 / 0.24909` (`+0.17469, p=2e-6`) | 打乱奖赏序列即归零（真奖赏因果信用分配） |
| **`omit_sensory`** | `-0.50059 / 0.24970` (`+0.06240, p=2e-6`) | `-0.50173 / 0.24914` (`+0.17464, p=2e-6`) | 闭眼运行严守 `0.2500` 四分类随机线 |
| **`tax_neg005`** | `-0.42555 / 0.31223` (`+0.00012, p=0.9463`) | `-0.20088 / 0.42456` (`+0.00078, p=0.8397`) | `-0.05` 常数代谢税平移严格不变 |
| **`random_rewire`**（端口联合置换） | `-0.38744 / 0.30628` (`-0.00583, p=0.0290`) | `-0.15533 / 0.42234` (`-0.00144, p=0.7164`) | 打乱外部 `S/M` 映射保持无坐标工作能力 |

---

## 四、18D 冠军基因解剖、三维度收敛诊断与深度断流发现

### 4.1 4 个冠军解码物理参数全表

| 参数 | `mirror_b4 s0` | `mirror_b4 s1` | `mirror_s_long s0` | `mirror_s_long s1` | 共识 / 脊特征 |
|---|---:|---:|---:|---:|---|
| `d_ticks` | `94` | `42` | `55` | `79` | 全员自发扩容至 `42..94` |
| `sigma_w0` / `headroom` | `0.5303 / 435.97` | `0.7550 / 335.86` | `0.7123 / 138.32` | `0.3309 / 777.29` | 小初权 + 极大 headroom（`w_scale = 99..258`） |
| `lr_abs` / `eta_w` | `1.7585 / 0.00759` | `0.4322 / 0.00170` | `0.7410 / 0.00747` | `2.7676 / 0.01075` | 温和单步更新速率 |
| `lam_u` / `l_syn` | `0.4459 / 4336.1` | `0.5064 / 0.5476` | `0.6259 / 2.3581` | `0.3521 / 0.4346` | `l_syn` 在 `b4 s0` 呈平坦脊 |
| `h_target` / `eta_th_trial` / `lam_th_trial` | `0.00024 / 0.0287 / 0.0253` | `0.01613 / 0.0158 / 0.00091` | `0.01625 / 0.0303 / 0.00119` | `0.00018 / 0.0066 / 0.00522` | 长记忆慢阈值衰减（极小 `lam_th_trial`） |
| `lam_c_trial` / `lam_e_trial` | `0.99993 / 0.99823` | `0.92840 / 0.99281` | `0.97521 / 0.89026` | `0.90314 / 0.86719` | 自发分化快 `c` 与慢 `e` 双时间窗口 |
| `beta_neg` / `lam_r` | `+0.4502 / 0.0961` | `+1.0905 / 0.0210` | `+2.3614 / 0.1007` | `+0.4289 / 0.0221` | 全员选用正 `beta_neg`（负逻辑归因有效） |
| `nu` / `mu_visc` | `0.9137 / 0.0259` | `0.8299 / 0.0826` | `0.3598 / 0.4510` | `0.6746 / 0.2877` | `mu_visc` 显著低于旧隐式 `~0.97`，保留局部通道 |
| `c_f_pos_ss` / `c_f_neg_ss` | `+1.1637 / +0.6089` | `+6.2245 / +1.1750` | `+1.6469 / +0.0744` | `+3.3258 / +0.5828` | **4/4 均取正值**（纯推进、未取负阻尼） |
| `c_alpha` | `+0.4368` | `-0.1700` | `+1.5820` | `-0.1789` | 仅 `s_long s0` 演化出强正向定向门控 |

### 4.2 三维度收敛实测诊断

1. **基因演化收敛（80 代 Speciated SHADE）**：
   - `mirror_b4` 动态 `dev` 增益在 `0->40` 代为 `+0.0812 / +0.0736`，到 `60->80` 代已入平台（`+0.0061 / -0.0076`）；`mirror_s_long` 前 40 代完成 `+0.2213 / +0.2283` 绝大部分爬坡，`60->80` 代微动 `-0.0052 / +0.0380`；
   - 终态 `final_mem_F ∈ [0.5892, 0.7229]`、`final_mem_CR ∈ [0.8263, 0.9449]`、`archive = 96` 满载，物种数维持 `[1, 10]`，未发生早熟收敛；同一世界存在双峰等效脊（如 `mirror_s_long s0` 走 `h_target=0.0163, th_rms≈2.55, W_rms≈4.62, c_alpha=+1.582`，`s1` 走 `h_target=0.00018, th_rms≈0.22, W_rms≈10.56, c_alpha=-0.179`，盲测 `commit_acc` 同为 `0.424`）。
2. **个体寿命收敛（`3×2400` + `3×3600` 补测探针）**：
   - 按 300 试次滑窗及补跑 `3×3600 = 10,800` 试次探针：
     - `mirror_b4 s0`：`E0[1200=0.3013, 2400=0.3568, 3600=0.3530]`, `E1[0.3222, 0.3662, 0.3687]`, `E2[0.3127, 0.3810, 0.3807]`；
     - `mirror_b4 s1`：`E0[0.2995, 0.3235, 0.3598]`, `E1[0.3090, 0.3355, 0.3343]`, `E2[0.3030, 0.3412, 0.3758]`；
     - `mirror_s_long s0`：`E0[0.4030, 0.4195, 0.4420]`, `E1[0.4768, 0.5032, 0.5402]`, `E2[0.4297, 0.5280, 0.4900]`（在 `3×2400` E2 第 2100 试次窗口冲上 **`0.5187`**）；
     - `mirror_s_long s1`：`E0[0.3573, 0.4510, 0.4415]`, `E1[0.4110, 0.4673, 0.4777]`, `E2[0.4280, 0.4807, 0.4872]`。
   - 表明 `era_len = 2400` 已过主学习拐点（除 `b4 s1` 因极低 `lam_th_trial=0.00091` 阈值的缓漂微涨外均已接近饱和）；同时跨 Era 权矩阵余弦 `E0->E1` 仅 `0.1787..0.4613`、`E0->E2` `0.1162..0.3603`，个体仍偏重覆写重学（`mirror_s_long rev4=0.1656`）。
3. **流场时间骨架与单试次微拍收敛、因果双通路拆解**：
   - **时间平均骨架**：以 200 试次窗口均值 $\mathbb{E}[\vec{v}(x)]$ 检验，4 个冠军跨 Era 余弦均已收稳：`E0->E1 cos = 0.6716..0.7657`、`E1->E2 cos = 0.7274..0.8437`、`E0->E2 cos = 0.7093..0.8056`，净轴向流速 `vx_m > 0`；
   - **能量分配与单拍稳态**：E2 末流场总能量中静态骨架占 `39.7%–79.2%`，试次间动态响应占 `20.8%–60.3%`（`mirror_s_long s0` 动态最高达 `60.3%`，且动态变化中 **`16.1%`** 可由当前目标刺激类别解释）；试次内微拍流速通常在 `v_settle = 17..32` 拍收平（`b4 s1` 末拍 `dv=0.0020`）；
   - **矢量定向通路 A（`c_alpha=0` 敲除探针）**：仅 **`mirror_s_long s0`** 真正利用了矢量定向门控（`alpha_std = 0.090..0.139`），置零 `c_alpha` 后盲测精度立刻下跌 **`-3.32%`**（`0.4230 -> 0.3898`）；其余三者几乎不用定向门控（`c_alpha=0` 微变 `+0.45%..+0.94%`）；
   - **流速门控可塑性通路 B**：跨 196 组织节点，$\|\vec{v}_i\|$ 与 Era 1 实际权重增量 $\|\Delta W_i\|$ 的 Pearson 相关高达 **`r = +0.8352..+0.8826`**，流场高度决定全脑可塑性空间分布。

### 4.3 最关键机理发现：沿深度 `x ∈ [0, 1]` 的严重“深度断流坍缩”

对 E1 末（`k=4700..4800`）按深度区间统计 `||v||`、平均正向活动 `h_pos`、`W_rms` 及单时代权重改变量 `dW_E1_rms`，暴露出全员一致的结构瓶颈：

| 深度区间 $x$ | `mirror_b4 s0` (`||v|| / h_pos / dW_E1`) | `mirror_b4 s1` (`||v|| / h_pos / dW_E1`) | `mirror_s_long s0` (`||v|| / h_pos / dW_E1`) | `mirror_s_long s1` (`||v|| / h_pos / dW_E1`) |
|---|---|---|---|---|
| **`mid [0.0, 0.2)`** | `0.4076 / 0.3037 / 12.103` | `1.0470 / 0.1948 / 9.357` | `0.1446 / 0.2043 / 7.434` | `0.6759 / 0.2926 / 24.774` |
| **`mid [0.2, 0.4)`** | `0.2308 / 0.1039 / 3.818` | `0.5216 / 0.0674 / 3.350` | `0.0901 / 0.0931 / 3.939` | `0.4297 / 0.1086 / 8.794` |
| `mid [0.4, 0.6)` | `0.0133 / 0.0174 / 0.066` | `0.0320 / 0.0187 / 0.086` | `0.0210 / 0.0250 / 0.464` | `0.0348 / 0.0119 / 0.259` |
| `mid [0.6, 0.8)` | `0.0007 / 0.0030 / 0.0006` | `0.0027 / 0.0155 / 0.0005` | `0.0043 / 0.0161 / 0.0093` | `0.0018 / 0.0014 / 0.0010` |
| `mid [0.8, 1.0)` | **`0.0000 / 0.0007 / 0.0000`** | **`0.0028 / 0.0153 / 0.0000`** | **`0.0017 / 0.0158 / 0.0002`** | **`0.0002 / 0.0003 / 0.0000`** |
| **`motor (x=1.0)`** | **`0.0000 / 0.0004 / 0.0000`** | **`0.0044 / 0.0154 / 0.0000`** | **`0.0017 / 0.0158 / 0.0001`** | **`0.0001 / 0.0003 / 0.0000`** |

- **根因诊断**：1）半波整流 $h^+=\max(0, \tanh(u_{\text{eff}}))$ 叠加初始小权重 $\sigma_{w0} \in [0.33, 0.75]$ 与 L2 归一化高斯核 $\hat{K}_{\text{syn}}$，导致前向信号从 $x=0$ 每传一跳呈指数级衰减，`x > 0.6` 后残余 `|u_eff|` 缩水 2–3 个数量级；2）流体驱动 `push · d_vec` 与资格迹 `e` 同为前后激活乘积，二者在权重更新 $\gamma_{ij} \propto \|\vec{v}_i\| \cdot |e_{ij}|$ 相乘形成 **`O(h⁴)` 四次方马太效应**——前 40% 节点越学越快（最热 `10%` 节点拿走全脑 **`45%–53%`** 流速、`W_rms` 飙至 `8–21`），而后 60% 与全部运动出口层彻底冻死在随机初始权重（`dW ≈ 0.0000`），成为下一步亟待突破的核心物理课题。

---

## 五、开箱即用复现指南

1. **第一步：运行 4 核 `0B spill`、18D 双射、PyTorch/CUDA 混合符号等价、双置换及 2 代 SHADE 冒烟预检**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --preflight --device cuda
   ```
2. **第二步：完整复现双世界 80 代演化 + 静态 `val_dev` 选冠 + 双轨盲测与五项因果控制**：
   - **单卡本机模式**：
     ```powershell
     .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --run --device cuda --workers local --no-resume
     ```
   - **双卡 LPT 动态工作窃取协同模式**（需按 [scripts/README.md](../../../scripts/README.md) 配置好副机 SSH 后执行）：
     ```powershell
     .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --run --device cuda --workers both --no-resume
     ```
   - 默认参数精确对应本次归档：`--worlds mirror_b4,mirror_s_long --seeds 0 1 --evo-gens 80 --era-len 2400 --n-pop 48 --n-dev 4 --n-mid 192 --chunk-trials 600 --max-d-ticks 96 --eval-reps 4`。
3. **第三步：离线 CPU 回归单测校验（9 项全过）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_highres_fluid_genetics.py
   ```
4. **预期产物与哈希**：
   - 正式归档 JSON：[highres_laminar3d_genetics_20seed.json](highres_laminar3d_genetics_20seed.json)（`59,288` 字节，SHA-256 `be01c31928f3f8c0dd8702eef49ee5b566efadebbe3c324b7b94b02f60dc04b1`）。
