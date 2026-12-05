# 无界演化高分辨率稀疏空间流场组织证据（`highres-fluid-v1`）

> 本证据包归档 `2026-12-05` 采用重构后高速 v2 NVRTC CUDA 内核、通过**双卡并行（主机 `RTX 4060 Ti sm_89` 跑 `mirror_s_long` + 副机 `RTX 5070 Ti sm_120` 跑 `mirror_b4`）**完成的**无人工上下界、全物理/可塑性/时间深度 `D` 交由基因演化**的高分辨率对称稀疏空间流场 5 臂对照实证研究。
>
> - **核心设计原则**：$N_{\text{mid}} = 192$、$K_{\text{SYN}} = 32$ 稀疏突触邻域 + $K_{\text{FL}} = 32$ 精确对称无向流场图、严格禁止 `S -> M` 直连捷径（`s_to_m_shortcuts = 0`）、全参数自然数学域映射（**零人工截断上下界**）、神经元内部演化动态展开微步深 $D \in \mathbb{Z}_{\ge 1}$。
> - **源码模块**：[highres_fluid_kernel.py](../../../experiments/genomic_agent/highres_fluid_kernel.py)、[highres_fluid_probe.py](../../../experiments/genomic_agent/highres_fluid_probe.py)（依赖共享几何与前导接口 [kernel_fluid_kernel.py](../../../experiments/genomic_agent/kernel_fluid_kernel.py)；前导 Stage-1 原型 [kernel_fluid_probe.py](../../../experiments/genomic_agent/kernel_fluid_probe.py) 见文末附录）；
> - **正式合并 JSON**：[highres_fluid_20seed.json](highres_fluid_20seed.json)（`265,887` 字节，SHA-256 `4a5dc3fcc7f40ad789b95c9154c39379b23fbef195a939ab2fcc98e8bbd1d409`）。

---

## 一、数学模型与无界自然域基因组

### 1.1 空间流形与双稀疏图构造

节点嵌入无坐标依赖的二维圆柱流形 $[0, 1]_x \times S^1$（`2D`）或三维环柱 $[0, 1]_x \times T^2$（`3D`）：感官端口 $P=16$ 安放于 $x=0$，动作端口 $A=4$ 轴对称安放于 $x=1$，$N_{\text{mid}}=192$ 个内部节点在 $[0, 1]^d$ 中均匀采样；组织单元数 $N_{\text{tis}} = 196$，总源节点 $N_{\text{src}} = 212$。

- **稀疏突触邻域（$K_{\text{SYN}}=32$）**：对每个组织节点 $i$ 剔除自身自环后按周期差距离选最近的 32 个源节点作为入边表 `syn_nb`（出生时实测全员 `s_to_m_shortcuts = 0`），并计算归一化高斯突触核权：

$$\hat{K}_{\text{syn}}[i, j] = \frac{\exp(-d_{ij}^2 / 2 l_{\text{syn},i}^2)}{\sqrt{\sum_m \exp(-d_{im}^2 / l_{\text{syn},i}^2) + 10^{-8}}}$$

- **精确对称流体图（$K_{\text{FL}} \le 32$）**：取 16-最近邻对称并集 `adj | adj.T`（若度数超 $31$ 则从最远邻裁边保持对称性，第 0 号位固定为自环 `ni`），并归一化流场核：

$$\tilde{K}_{\text{fl}}[i, k] = \frac{\exp(-d_{ik}^2 / 2 l_{\text{field}}^2)}{\sum_m \exp(-d_{im}^2 / 2 l_{\text{field}}^2) + 10^{-8}}$$

### 1.2 三方程单拍内部演化 dynamics（每试次展开 `D` 拍，无人工截断）

每个试次 $k$ 在核内真实步进 $\tau = 0, \dots, D_b - 1$（不同个体 `b` 演化出独立 $D_b \ge 1$）：

1. **流场定向调制突触整合、神经动力学与动态阈值稳态**：

$$\hat{v}_i = \frac{v_i}{\sqrt{\|v_i\|^2 + 1}},\qquad \alpha_{j\to i} = \max\!\big(0.05,\; 1 + c_\alpha(\hat{v}_i \cdot \hat{u}_{j\to i})\big),\qquad g_{\rho,i} = \max\!\big(0.05,\; 1 + c_\rho(\rho_i - 1)\big)$$

$$\text{syn}_i = g_{\rho,i}\sum_{m=0}^{31}\hat{K}_{\text{syn}}[i,m]\,\alpha_{j_m\to i}\,W_{i,j_m}\,\text{src}_{j_m},\qquad u_i \leftarrow (1-\lambda_{u,i})u_i + \lambda_{u,i}\,\text{syn}_i$$

$$u_{\text{eff},i} = u_i + \theta_i + \sigma_\varepsilon \xi_i,\qquad \tilde{h}_i = \tanh(u_{\text{eff},i}),\qquad h_i = \max(0, \tilde{h}_i)$$

$$\theta_i \leftarrow (1 - 0.25\,\eta_{\theta,i})\theta_i + \eta_{\theta,i}(h_{\text{target},i} - h_i),\qquad \bar{h}_i \leftarrow (1 - \lambda_{\text{bar},i})\bar{h}_i + \lambda_{\text{bar},i} h_i$$

2. **质量守恒对称拉流流场（仅 `use_fluid=True` 时执行）**：

$$f_i = c_{f,i}\, h_i \sum_{m=0}^{31}\hat{K}_{\text{syn}}[i,m]\,\alpha_{j_m\to i}\,|W_{i,j_m}|\,\text{src}_{j_m}\,\hat{u}_{j_m\to i}$$

$$v_i \leftarrow (1 - \nu_i)\sum_{k}\tilde{K}_{\text{fl}}[i,k] v_k + f_i + c_p\sum_k \tilde{K}_{\text{fl}}[i,k]\big(\log\rho_i - \log\rho_k\big)\hat{u}_{i\to k}$$

$$\text{dam}_i = -c_{\text{dam}}\max(0, -\tanh(u_i)),\qquad s_{k\to i} = -\frac{d_{ik}^2}{2 l_{\text{field}}^2} + \hat{v}^{\text{new}}_k\cdot\hat{u}_{k\to i} + \text{dam}_i$$

$$\rho_i \leftarrow \sum_k \frac{\exp(s_{k\to i})}{\sum_{i'} \exp(s_{k\to i'})}\,\rho_k \qquad (\text{严格质量守恒 }\sum_i\rho_i \equiv N_{\text{tis}})$$

3. **因果双阶局部迹与饱和有界目标吸引子可塑性**：
   - 无噪组后信号 $h_{\text{post},i} = h_i - \text{cov\_mix}_i\,\bar{h}_i$；`EvolvedNoise` 组附加 Rademacher 微扰项 `np_mix` 混合比例；
   - 仅在每个试次最后一拍 $\tau = D_b - 1$ 且世界进入就绪步时结算奖励反馈：$\delta = r_{\text{eff}} - \max(r_{\text{floor}}, \bar{r})$，$\bar{r} \leftarrow (1-\lambda_r)\bar{r} + \lambda_r r_{\text{eff}}$；
   - 更新连续交错存储 `ce_mat_T`（`c` 与 `e` 双级滤波迹，流场启用时附带 $q_{ij} = \alpha_{j\to i}\,\text{src}_j$）并执行指数平滑靶标更新：

$$\gamma_{ij} = \eta_{w,i}\,|\delta\cdot e_{ij}|,\qquad W_{ij} \leftarrow W_{ij} e^{-\gamma_{ij}} + w_{\text{scale},i}\operatorname{sign}(\delta\cdot e_{ij})(1 - e^{-\gamma_{ij}})$$

### 1.3 五组实验臂与全无界参数编码

| 实验臂 | 空间维度 | 流场 | 空间发育核团 | 微扰噪声 | 基因维度 | 参数结构说明 |
|---|---|---|---|---|---|---|
| `2D_Fluid_HighRes` | `2D` | 有 | 均匀 | 无 (`0`) | `20` | 基础 `13D` + 流场 `7D` (`l_field, nu, c_f, c_p, c_dam, c_alpha, c_rho`) |
| `2D_NoFluid_HighRes` | `2D` | 无 | 均匀 | 无 (`0`) | `13` | `z_init_std, lam_u, lam_e, lam_bar, cov_mix, eta_w, w_scale, h_target, eta_th, l_syn, lam_r, r_floor, d_ticks` |
| `3D_Fluid_Matched` | `3D` | 有 | 均匀 | 无 (`0`) | `20` | 与 `2D_Fluid_HighRes` 严格同维同初始化，仅几何变为 `[0,1]_x x T^2` |
| `2D_Fluid_MultiNuclei` | `2D` | 有 | `G=3` 核团 | 无 (`0`) | `56` | `20D` + `3 × (mu_x, mu_y, sigma_g, w_mix_g + 8 核团局部偏移)` |
| `2D_Fluid_EvolvedNoise` | `2D` | 有 | 均匀 | 可演化 | `22` | `20D` + `sigma_eps = exp(g[20])`, `np_mix = sigmoid(g[21])` |

- **纯自然数学域映射（无截断区间）**：比例量用 `sigmoid` 落入 `(0, 1)`（`lam_u, lam_e, lam_bar, lam_r, nu, np_mix`）；正物理尺度与速率用 `exp` 落入 `(0, +inf)`（`z_init_std, eta_w, w_scale, h_target, eta_th, l_syn, l_field, c_f, c_p, c_dam, c_alpha, c_rho, sigma_eps`；仅 `l_syn/l_field` 设极小正下限 `1e-6` 防除零）；时间步深 `d_ticks = max(1, round(exp(g[12])))`；实轴量 `cov_mix` 与 `r_floor` 使用恒等映射 $\mathbb{R}$。
- **训练预算**：两世界 `mirror_b4` 与 `mirror_s_long`（`P=16, A=4, T=3600 = 1200+1200+1200`），`train_seeds=(0,1)`，进化只在 `DEV=5101..5105`（`init_pop=64, evo_gens=40, pop_pairs=16, birth_reps=2, chunk_trials=150`），盲测在 `EVAL=5201..5220`（`eval_reps=4`, `torch.no_grad()`）。

---

## 二、高速 v2 NVRTC 内核与双卡预检门禁

| 预检项 | 主机 `RTX 4060 Ti (sm_89)` (`mirror_s_long`) | 副机 `RTX 5070 Ti (sm_120)` (`mirror_b4`) |
|---|---|---|
| **8 内核寄存器与溢出 (`local_spill_bytes`)** | `regs = 40..96`, `shmem = 1808..15252B`, **`0B spill`** | `regs = 56..115`, `shmem = 1808..15252B`, **`0B spill`** |
| **PyTorch 逐拍等价（含异质 `d_ticks_batch`）** | 5 组全部 PASS (`hit_diff=0`, `rew_diff=0.0`, `w<=3.70e-6`, `u<=9.94e-6`, `rho<=4.65e-6`, `mdrift<=6.02e-7`, `s_to_m=0`) | 5 组全部 PASS (`hit_diff=0`, `rew_diff=0.0`, `w<=3.70e-6`, `u<=9.94e-6`, `rho<=4.65e-6`, `mdrift<=6.02e-7`, `s_to_m=0`) |
| **双边 `(S+M)` 联合置换等变性** | 5 组全员 `hit_diff=0`, `rew_diff=0.0`, **`w_diff=0.0`** | 5 组全员 `hit_diff=0`, `rew_diff=0.0`, **`w_diff=0.0`** |
| **`omit_sensory_init` 基线检查** | `0.2485..0.2524`（严守四分类随机 `0.25`） | `0.2485..0.2524`（严守四分类随机 `0.25`） |
| **`B=330` 冒烟单代速度** | `sum = 56.16 s/gen` (`3D=16.52s`, `2D=11.21s`, `NoFl=3.53s`) | `sum = 45.47 s/gen` (`3D=11.54s`, `2D=9.79s`, `NoFl=2.85s`) |
| **断点续跑实测墙钟耗时** | `4475.01 s` | `1485.53 s` |

---

## 三、双世界 20-World 盲测主表、统计对比与因果控制

### 3.1 `mirror_s_long` 盲测总表（`EVAL=5201..5220`, `n=20`）

| 实验臂 (`dim`) | 演化 `D` `[s0, s1]` | `overall_return` [95% Boot CI] | `commit_acc` | `e0 / e1` | `ps_acc` | `rev4 / rev8` | 分种子回报 `[s0, s1]` |
|---|---|---|---|---|---|---|---|
| **`3D_Fluid_Matched`** (`20`) | `[26, 54]` | **`-0.34534`** `[-0.35277, -0.33844]` | **`0.32733`** | **`0.3241 / 0.3429`** | **`0.3329`** | **`0.2516 / 0.2383`** | `[-0.36839, -0.32228]` |
| `2D_Fluid_MultiNuclei` (`56`) | `[73, 90]` | `-0.39576` `[-0.40755, -0.38395]` | `0.30212` | `0.3098 / 0.3038` | `0.3023` | `0.2141 / 0.2352` | `[-0.39555, -0.39598]` |
| `2D_Fluid_HighRes` (`20`) | `[73, 60]` | `-0.39745` `[-0.40330, -0.39139]` | `0.30128` | `0.3043 / 0.3216` | `0.3080` | `0.1984 / 0.2164` | `[-0.40274, -0.39216]` |
| `2D_NoFluid_HighRes` (`13`) | `[27, 32]` | `-0.40700` `[-0.41523, -0.39882]` | `0.29650` | `0.3039 / 0.2979` | `0.2944` | `0.2359 / 0.2305` | `[-0.40644, -0.40756]` |
| `2D_Fluid_EvolvedNoise` (`22`) | `[9, 12]` | `-0.49900` `[-0.50135, -0.49673]` | `0.25050` | `0.2489 / 0.2513` | `0.2510` | `0.2219 / 0.2250` | `[-0.49974, -0.49826]` |

### 3.2 `mirror_b4` 盲测总表（`EVAL=5201..5220`, `n=20`）

| 实验臂 (`dim`) | 演化 `D` `[s0, s1]` | `overall_return` [95% Boot CI] | `commit_acc` | `e0 / e1` | `ps_acc` | `rev4 / rev8` | 分种子回报 `[s0, s1]` |
|---|---|---|---|---|---|---|---|
| **`3D_Fluid_Matched`** (`20`) | `[18, 27]` | **`-0.47668`** `[-0.48050, -0.47267]` | **`0.26166`** | **`0.2712 / 0.2636`** | **`0.2613`** | `0.2391 / 0.2422` | `[-0.49809, -0.45528]` |
| `2D_NoFluid_HighRes` (`13`) | `[9, 43]` | `-0.49878` `[-0.50140, -0.49631]` | `0.25061` | `0.2515 / 0.2549` | `0.2505` | `0.2484 / 0.2438` | `[-0.49890, -0.49866]` |
| `2D_Fluid_EvolvedNoise` (`22`) | `[48, 9]` | `-0.49919` `[-0.50131, -0.49711]` | `0.25040` | `0.2453 / 0.2458` | `0.2514` | `0.2453 / 0.2422` | `[-0.49994, -0.49845]` |
| `2D_Fluid_MultiNuclei` (`56`) | `[31, 37]` | `-0.49948` `[-0.50642, -0.49297]` | `0.25026` | `0.2490 / 0.2410` | `0.2462` | `0.1750 / 0.1813` | `[-0.49951, -0.49945]` |
| `2D_Fluid_HighRes` (`20`) | `[33, 18]` | `-0.49980` `[-0.50144, -0.49814]` | `0.25010` | `0.2572 / 0.2496` | `0.2501` | `0.2391 / 0.2383` | `[-0.49974, -0.49986]` |

### 3.3 配对统计学对比与四项因果控制

1. **配对显著性对比（$m=20$）**：
   - **`mirror_s_long`**：`3D_Fluid_Matched` 以 `diff = +0.05211`（表记 `2D - 3D = -0.05211`, `dz=-2.1686, p_exact=4e-6, p_holm=1.2e-5, p_fdr=6.67e-6`）压倒性胜过 `2D_Fluid_HighRes`，`post_switch_acc +0.02494 (p=6e-6)`、`revisit_first4 +0.05312 (p=0.0111)`；`2D_Fluid_HighRes` vs `2D_NoFluid_HighRes` 在总回报上为 `+0.00956 (p_exact=0.0615, p_holm=0.123)`，但在切换适应期显著胜出（`era1_late_acc +0.02369, p=0.00326`; `post_switch_acc +0.01352, p=0.000214`; `post_switch_return +0.02692, p=0.000124`）；`2D_Fluid_EvolvedNoise` 相对 `2D_Fluid_HighRes`（`-0.10155, p_holm=1e-5`）与 `2D_NoFluid_HighRes`（`-0.09200, p_holm=1e-5`）均显著跌落；`MultiNuclei` 与 `2D_Fluid_HighRes` 打平（`diff=+0.00168, p=0.791`）。
   - **`mirror_b4`**：**唯有 `3D_Fluid_Matched`** 显著胜过 `2D_Fluid_HighRes`（表记 `2D - 3D = -0.02312`, `dz=-2.1614, p_exact=4e-6, p_holm=2e-5, p_fdr=2e-5`），其余四组配对差全在 `-0.001..+0.001` 之间（`p_holm = 1.0`）。
2. **因果控制验证（含对 `random_rewire` 实现的准确口径）**：
   - `mirror_s_long` 上，前四组有效模型全部通过三大破坏性控制（`no_plasticity`, `shuffled_reward`, `omit_sensory` 全数回落至 `-0.502..-0.498`, `p_exact = 2e-6`），`EvolvedNoise` 因本来就在随机线而无差（`p >= 0.557`）；
   - `mirror_b4` 上，**仅 `3D_Fluid_Matched`** 通过全部破坏性控制（`no_plasticity -> -0.49969`, `shuffled_reward -> -0.50031`, `omit_sensory -> -0.50126`, 均 `p_exact = 2e-6`）；
   - `random_rewire`（实为打乱外部 `P=16` 感官端口与 `A=4` 动作标签映置的端口联合置换测试，不破坏内部突触结构）：`3D_Fluid_Matched` 在两世界上几乎零变化（`mirror_s_long`: `-0.34479`, `diff=+0.00055`, `p=0.9336`；`mirror_b4`: `-0.48135`, `diff=-0.00467`, `p=0.1946`）。

---

## 四、演化基因组解剖、核心发现与诚实局限

1. **核心机制演化解剖（关键参数代表值）**：
   - **时间深度自主按需膨胀**：无任何上限下，有效组织在 `mirror_s_long` 自主演化出 $D \in [26, 90]$（`3D_Fluid_Matched: [26, 54]`, `2D_Fluid_HighRes: [73, 60]`, `2D_Fluid_MultiNuclei: [73, 90]`）与大尺度突触连通（`l_syn = 0.95..1.54`）；失败组 `EvolvedNoise` 缩回 `D=[9, 12]`。
   - **3D 拓扑稳流体保密度**：`3D_Fluid_Matched` 的流体最低密度下限最高（`min_rho = 0.205 / 0.283` vs 2D `0.112..0.124`）、平均流速温和（`v_norm = 0.057 / 0.061` vs `0.070..0.248`）、质量守恒漂移极低（`mass_drift_max = 1.1e-5 / 4.9e-5`）且有效权重充沛（`w_rms = 1.53 / 1.05`），兼顾多世界破局。
2. **明确否证与诊断问题**：
   - **微扰白噪声纯有害**：`2D_Fluid_EvolvedNoise` 演出了非零内步 Rademacher 微扰（`s_long`: `sigma_eps=0.2418/0.1843, np_mix=0.344/0.371`; `b4`: `0.3510/0.1092`），导致动作失活比升至 `6.3%–7.8%` 并将性能全面打死在 `0.250` 随机线；因零点在 $-\infty$，小种群斜坡下 `exp()` 编码在有限代内无法归零清除该机制。
   - **`56D MultiNuclei` 在难任务上的常输出作弊过拟合**：在 `mirror_b4` 上该组 `DEV` 停在 `-0.478` 假提升，而盲测暴跌至 `-0.49948`，诊断直接证实其权重塌缩（`w_rms = 0.1029`）、四出口全开饱和（`active_motor_mean = 3.9991`）、两训练种子输出统计完全相同，且 `omit_sensory` 与完整版的准确率差精确为 `0.0000` (`p=1`)——即过拟合了 5 个静态 `DEV` 世界的有限样本偏差。
   - **现存主要差距**：① 两世界重访前 4 拍 `rev4` 仅 `0.239–0.252`，跨阶段瞬间保持未破；② 与稠密直连无流场基线 [true-step-act-wb-v1](../true-step-act-wb-v1/README.md)（`mirror_s_long 0.408`, `mirror_b4 0.300`）相比，纯稀疏无直连 3D 组织仍有明显绝对差距且在 `mirror_b4` 上存在两训练种子分化（仅 `seed=1` 破局至 `-0.455`）；③ 20 维强耦合非正交物理旋钮 + 对角 32 子代 NES 导致演化搜索效率偏低。

---

## 五、开箱即用复现指南

1. **硬件与环境前提**：Windows PowerShell 5.1，根目录 `f:\agi` 下激活好的 `.venv`（CUDA + NVRTC）。
2. **第一步：仅运行预检与双核门禁（约数十秒，零溢出、PyTorch 等价、双置换与 `B=330` 冒烟）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --preflight-only --device cuda
   ```
3. **第二步：单卡从零完整复现双世界（或双卡分世界并行 + 原子合并）**：
   - **方案 A（单卡一次跑完全部 2 世界 × 5 臂 × 2 种子）**：
     ```powershell
     .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --device cuda --no-resume --out data/highres-fluid-probe/highres_fluid_20seed.json --ckpt data/highres-fluid-probe/highres_fluid_unbounded_ckpt.pt
     ```
   - **方案 B（按世界拆分并行，与本次归档实测口径完全一致）**：
     ```powershell
     # 卡片/副机跑 mirror_b4：
     .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --device cuda --worlds mirror_b4 --no-resume --ckpt data/highres-fluid-probe/highres_fluid_b4_ckpt.pt --out data/highres-fluid-probe/highres_fluid_b4_20seed.json
     # 主机跑 mirror_s_long：
     .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --device cuda --worlds mirror_s_long --no-resume --ckpt data/highres-fluid-probe/highres_fluid_unbounded_s_long_ckpt.pt --out data/highres-fluid-probe/highres_fluid_s_long_20seed.json
     ```
   - 默认参数精确对应本次归档：`--evo-gens 40 --init-pop 64 --pop-pairs 16 --birth-reps 2 --eval-reps 4 --n-mid 192 --chunk-trials 150 --seeds 0 1`。
4. **第三步：离线 CPU 回归单测校验**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_fluid_and_tissue_probes.py
   ```
5. **预期产物与哈希**：
   - 正式归档 JSON：[highres_fluid_20seed.json](highres_fluid_20seed.json)（`265,887` 字节，SHA-256 `4a5dc3fcc7f40ad789b95c9154c39379b23fbef195a939ab2fcc98e8bbd1d409`）。

---

## 附录：Stage-1 前导固定深度原型（`kernel_fluid_kernel.py` / `kernel_fluid_probe.py`）

- **定位与代码依赖**：在进入“高分辨率无界演化 `D`”前，先期构建了固定 $N_{\text{mid}}=64$、固定微步深 `DEFAULT_D_TICKS = 8`、`8D / 17D / 18D` 有界进化基因的 Stage-1 Metropolis 核流体 7 臂对照套件（[kernel_fluid_kernel.py](../../../experiments/genomic_agent/kernel_fluid_kernel.py) + [kernel_fluid_probe.py](../../../experiments/genomic_agent/kernel_fluid_probe.py)），包含 `3D_Fluid_LocalHebb`、`3D_NoFluid_LocalHebb`、`3D_Fluid_CoherentNP`、`3D_NoFluid_CoherentNP`、`3D_Fluid_NoFlowCredit`、`2D_Fluid_LocalHebb`、`2D_Fluid_CoherentNP` 7 臂。
- **阶段中断原因与断点状态**：在 `mirror_b4` 跑完前 7 颗演化种子（存档于本机 `data/kernel-fluid-probe/kernel_fluid_7arm_ckpt.pt`：`3D_Fluid_LocalHebb s0/s1 dev=-0.4959/-0.4950`、`3D_NoFluid_LocalHebb s0/s1 dev=-0.4968/-0.4983`、`3D_Fluid_CoherentNP s0/s1 dev=-0.5038/-0.4974`、`3D_NoFluid_CoherentNP s0 dev=-0.5006`）后，定位到 **固定浅步深 $D=8$ 压制演化空间** 与 **流场网格分辨率过低（`N_mid=64`）**，因此保留 `kernel_fluid_kernel.py` 的无坐标边界几何原语（被 `highres_fluid_kernel.py` 直接导入复用），并全面升级至上述无上下界高分辨率 `highres-fluid-v1` 正式实验。
- **如需复现/续跑该前导原型**：
  ```powershell
  .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.kernel_fluid_kernel --verify --device cuda
  .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.kernel_fluid_probe --preflight --run --device cuda
  ```
