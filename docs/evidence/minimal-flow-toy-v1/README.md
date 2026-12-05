# 无补丁三方程守恒空间流场玩具验证（`minimal-flow-toy-v1`）

> 本证据包归档单文件自包含原型 [minimal_flow_toy.py](../../../experiments/genomic_agent/minimal_flow_toy.py) 在 **RTX 4060 Ti（纯 FP32 `allow_tf32=False`、`0` 非有限值、`local_spill_bytes = 0B`、`dual_perm_max_diff = 0.0`）** 上的端到端 9 臂（5 支纯零反传 + 4 支 BPTT 启动）实证测试。本实验旨在验证“**去掉所有历史补丁后，仅靠三方程质量守恒空间流场 + `G=3` 多核团时空发育场 + 流场潮汐驱动局部可塑性**”能否在无反传条件解出延迟抑止-反转世界 `DelayedVetoRevisitWorld`。
>
> - **核心结论一句话（如实记录阴性结果与 BPTT 启动对照）**：5 支纯零反传局部演化臂在 `EVAL` 盲测上全部停留在 `0.2400..0.2520` 纯随机猜线（`p_holm = 1.0`），彻底暴露“未经对齐初始骨架下，单靠流场涨落潮汐 + 局部可塑性无法从零信用分配解开延迟抑止逻辑”；而开启 `BPTTBoot`（出生前 `40` 步微调初始权重）的 4 支对照抬升至 `0.2778..0.3434`，其中 `NoFluid_BPTTBoot (0.3434)` 名义高于 `Fluid_Dam_BPTTBoot (0.3150)` 且 `no_plasticity` 下仍保有 `0.309..0.494` 的初权重记忆。
> - **源码模块**：[minimal_flow_toy.py](../../../experiments/genomic_agent/minimal_flow_toy.py)（单文件内含世界、基因组、NVRTC/PyTorch 内核、预检、训练与统计）；
> - **正式汇总 JSON**：[minimal_flow_toy_results.json](minimal_flow_toy_results.json)（`79,197` 字节，SHA-256 `c61a284d6baec748b77e1c04702e2d96f1c13a39cdc206c10e28d4b28c57e190`，端到端全套运行 `222.68 s`）。

---

## 一、实验世界、发育几何与三方程物理定义

### 1.1 延迟抑止回访世界 `DelayedVetoRevisitWorld`

- **通道与序列**：`P=4`, `A=4`, `N_mid=48`, `N_tis=52`, `N_src=56`；标准端口 `[A, B, I_veto, Distractor]`（随 `world_seed` 随机置换感官与动作标签）：
  - `type 0 (Pos_A)`: `[1, 0, 0, Bern(0.5)] -> pi[0]`；`type 1 (Veto_A)`: `[1, 0, 1, Bern(0.5)] -> pi[1]`；
  - `type 2 (Pos_B)`: `[0, 1, 0, Bern(0.5)] -> pi[2]`；`type 3 (Veto_B)`: `[0, 1, 1, Bern(0.5)] -> pi[3]`。
- **不断电连续时间表（`D_TRIAL = 6`, 每时代 `150` 试 × `3` 时代 `r0 -> r1 -> r0` = `450` 试 = `2700` 拍）**：
  - `tau = 0, 1`：感官呈现；`tau = 2, 3`：全零等待推演窗；`tau = 4`：动作读取 `argmax_m u_M`；`tau = 5`：延迟 1 拍发放全局标量奖励 `r_t in {+1, -1}`（无任何外部状态清零与任务提示）。
- **奇偶置换隔离**：`DEV_TOY_SEEDS = (101, 102, 103, 104)` 仅采样 4 排列的偶置换集 `DEV_PERMS_4`；`EVAL_TOY_SEEDS = (201..212)`（12 个世界）的偏移时代 `r1` 强制采样互不相交的奇置换集 `EVAL_PERMS_4`。

### 1.2 无补丁三方程空间物理与多核团基因组

剔除 `rho_0`、`gamma_inh`、`W_CAP` 硬截断、`h_ema`、`sigma_0 * eps`、`K_TARGET` 等全部历史补丁：神经元嵌入连续边界对称空间 `[0,1]_x x S^1` (2D) 或 `[0,1]_x x T^2` (3D)，由背景 `bg` 与 `G=3` 个高斯核团平滑插值出逐节点物理参数 `(lam_u, lam_e, nu, eta_w, eta_rho, l_syn, l_field, w_scale)`（确保 `l_field >= l_syn + 0.02`）。

1. **Eq 1（无特权 `PosTanh` 流场调制前向）**：

$$\alpha_{j \to i} = 1 + \hat{v}_i \cdot \hat{u}_{j \to i},\qquad W_{ij} = w_{\text{scale},i} \tanh(z_{ij})$$

$$u_i(t) = (1-\lambda_{u,i}) u_i(t-1) + \lambda_{u,i}\,\rho_i \sum_j \hat{K}_{\text{syn}}[i,j]\,\alpha_{j\to i} W_{ij} h_j(t-1),\qquad h_i(t) = \max(0, \tanh(u_i(t)))$$

2. **Eq 2（质量守恒双核空间流体与 $\sum_i \rho_i \equiv N_{\text{tis}}$ 精确守恒）**：

$$f_i = h_i(t)\sum_j \hat{K}_{\text{syn}}[i,j]\alpha_{j\to i}|W_{ij}|h_j(t-1)\hat{u}_{j\to i}$$

$$v_i(t) = (1-\nu_i)\sum_k \tilde{K}_{\text{fl}}[i,k] v_k(t-1) + f_i - \nabla_l\log\rho_i$$

$$\rho_{\text{adv}}[i] = \sum_j P_{j\to i}\rho_j(t-1),\qquad \text{延迟奖励时 } \rho(t) = N_{\text{tis}}\cdot\operatorname{softmax}\!\big(\log\rho_{\text{adv}} + \eta_\rho (r_t-\bar{r}) m\big)$$

其中迁移概率门控 $\text{gate}_i$ 在 `dam_only=True` 时为 $-\max(0, -\tanh(u_i))$（仅抑制阻滞），`dam_only=False` 时为 $\tanh(u_i)$。

3. **Eq 3（流场潮汐驱动零补丁局部可塑性）**：

$$g_{\text{field},i} = \begin{cases} \Delta\log\rho_i - \sum_k \tilde{K}_{\text{fl}}[i,k]\Delta\log\rho_k & (\text{Fluid}) \\ \eta_{\rho,i}\delta m_i - \overline{\eta_\rho\delta m} & (\text{NoFluid 极限}) \end{cases}$$

$$c_{ij} \leftarrow (1-\lambda_{e,i})c_{ij} + \lambda_{e,i}\alpha_{j\to i}\text{src}_j,\quad e_{ij} \leftarrow (1-\lambda_{e,i})e_{ij} + \lambda_{e,i}c_{ij},\quad z_{ij} \leftarrow z_{ij} + \eta_{w,i}\,g_{\text{field},i}\,e_{ij}$$

### 1.3 九组实验臂配置与基因编码

- **零反传演化组（5 臂）**：
  - `MultiNuclei_3D_Fluid_Full`（`space_dim=3, G=3, Fluid, dam=False, 48D`）
  - `MultiNuclei_3D_Fluid_Dam`（`space_dim=3, G=3, Fluid, dam=True, 48D`）
  - `MultiNuclei_2D_Fluid_Dam`（`space_dim=2, G=3, Fluid, dam=True, 45D`）
  - `Uniform_3D_Fluid_Dam`（`space_dim=3, G=0, Fluid, dam=True, 9D`）
  - `MultiNuclei_3D_NoFluid`（`space_dim=3, G=3, NoFluid, dam=False, 48D`）
- **`BPTTBoot` 对照组（4 臂）**：分别在 `MultiNuclei_3D_Fluid_Full`、`MultiNuclei_3D_Fluid_Dam`、`Uniform_3D_Fluid_Dam` 与 `MultiNuclei_3D_NoFluid` 进化好的相同 `raw_genome` 上附加 `40` 试次出生前 BPTT 初始引导矩阵优化（`BPTT_BOOT_TRIALS = 40`）。
- **进化设置**：`train_seeds=(0,1)`，`init_pop=64, evo_gens=40, pop_pairs=16 (B=264), birth_reps=2, eval_reps=2`；参数范围详见 `_decode_8_block`：`lam_u ∈ (0.05, 0.95)`, `lam_e ∈ (0.05, 0.70)`, `nu ∈ (0.05, 0.80)`, `eta_w/eta_rho ∈ (0.02, 2.50)`, `l_syn ∈ (0.08, 0.30)`, `l_field >= l_syn + 0.02`, `w_scale ∈ (0.5, 5.0)`, `z_init_std ∈ (0.10, 1.50)`。

---

## 二、预检与 NVRTC 硬件核验（`--verify` 全过）

- **编译属性（RTX 4060 Ti，零溢出）**：`3D_NoFluid` (`70 regs, 1316B shmem, 0B spill`)、`3D_Fluid_Full/Dam` (`125 regs, 4284B shmem, 0B spill`)、`2D_Fluid_Dam` (`127 regs, 3436B shmem, 0B spill`)。
- **逐步等价与对称不变量**：
  - `min_l_field_minus_l_syn`: `0.0438..0.0627 > 0`；
  - `pytorch_cuda_parity`（60 试短程全组 `hit60_mis = 0`, `logits60_diff <= 3.82e-6`, `z60_diff <= 4.89e-6`；`3D_Fluid_Dam`, `2D_Fluid_Dam`, `3D_NoFluid` 在全 2700 拍也达成 `hit_mis = 0`, `rew_diff = 0.0`, `mass_drift_max <= 2.4e-7`；`3D_Fluid_Full` 因 2700 拍双向门控混沌对 `fma` 舍入敏感触发 `t2700_chaotic_lyapunov = True`）；
  - `dual_perm_max_diff = 0.0`（全臂）、`omit_sensory_acc = 0.2494`（全臂）、`B=264` 单代耗时 `0.1747–0.1820 s/gen`（流场）与 `0.0683 s/gen`（无流场）。

---

## 三、完整评估结果、配对检验与因果控制（`EVAL n=12`）

| 实验臂 | 类型 | `overall_acc` [95% Boot CI] | `e0 / e1 / e2` | `rev4 / rev8` | 分种子 `overall_acc` `[s0, s1]` | `omit_sensory` | `no_plasticity` | `shuffled_rewards` |
|---|---|---|---|---|---|---|---|---|
| `MultiNuclei_3D_Fluid_Full` | 零BPTT | `0.2444` `[0.2206,0.2673]` | `0.2379 / 0.2475 / 0.2313` | `0.2448 / 0.2344` | `[0.2543, 0.2344]` | `0.2494` | `0.2500` | `0.2459` |
| `MultiNuclei_3D_Fluid_Dam` | 零BPTT | `0.2497` `[0.2361,0.2645]` | `0.2617 / 0.2083 / 0.2679` | `0.2708 / 0.2448` | `[0.2561, 0.2433]` | `0.2494` | `0.2535` | `0.2607` |
| `MultiNuclei_2D_Fluid_Dam` | 零BPTT | `0.2520` `[0.2374,0.2660]` | `0.2458 / 0.2521 / 0.2367` | `0.2500 / 0.2578` | `[0.2487, 0.2554]` | `0.2494` | `0.2580` | `0.2514` |
| `Uniform_3D_Fluid_Dam` | 零BPTT | `0.2400` `[0.2274,0.2523]` | `0.2254 / 0.2292 / 0.2283` | `0.2240 / 0.2526` | `[0.2494, 0.2306]` | `0.2494` | `0.2521` | `0.2343` |
| `MultiNuclei_3D_NoFluid` | 零BPTT | `0.2486` `[0.2319,0.2650]` | `0.2371 / 0.2550 / 0.2479` | `0.2448 / 0.2188` | `[0.2445, 0.2526]` | `0.2494` | `0.2557` | `0.2443` |
| `MultiNuclei_3D_Fluid_Full_BPTTBoot` | BPTT引导 | `0.2778` `[0.2613,0.2948]` | `0.3071 / 0.2354 / 0.2929` | `0.3021 / 0.3151` | `[0.2646, 0.2910]` | `0.2506` | `0.2727` | `0.2678` |
| `MultiNuclei_3D_Fluid_Dam_BPTTBoot` | BPTT引导 | `0.3150` `[0.2919,0.3346]` | `0.3996 / 0.1704 / 0.3854` | `0.4062 / 0.3932` | `[0.3304, 0.2997]` | `0.2506` | `0.4118` | `0.3784` |
| `Uniform_3D_Fluid_Dam_BPTTBoot` | BPTT引导 | `0.3154` `[0.2952,0.3347]` | `0.3837 / 0.1842 / 0.3850` | `0.4010 / 0.4141` | `[0.2920, 0.3387]` | `0.2506` | `0.3094` | `0.3178` |
| **`MultiNuclei_3D_NoFluid_BPTTBoot`** | BPTT引导 | **`0.3434`** `[0.3204,0.3660]` | `0.4346 / 0.1392 / 0.4517` | `0.5052 / 0.4974` | `[0.3493, 0.3375]` | `0.2506` | **`0.4937`** | **`0.4264`** |

- **关键配对对比（`n=12`）**：
  - 五支零反传组间互比全部持平且等于纯随机（`p_exact = 0.399..0.953`, `p_holm = 1.0`）；
  - `MultiNuclei_3D_Fluid_Dam_BPTTBoot` 显著高于 `MultiNuclei_3D_Fluid_Dam`（`+0.06532, dz=+1.352, p_exact=0.00195, p_holm=0.0195`）与 `MultiNuclei_3D_Fluid_Full_BPTTBoot`（`+0.03725, p_exact=0.00781`），证明仅抑制阻塞门控 `dam_only` 相比双向流门控更利于保持信号；
  - `MultiNuclei_3D_Fluid_Dam_BPTTBoot` 与 `Uniform_3D_Fluid_Dam_BPTTBoot` 无差（`-0.00030, p_exact=0.991`），且名义低于 `MultiNuclei_3D_NoFluid_BPTTBoot`（`-0.02835, p_exact=0.130`）；同时可见 `BPTTBoot` 组在 `era1`（切换到孤立奇排列新规则）掉至 `0.139–0.235` 而 `era0 / era2` 高，且 `no_plasticity` 对照达 `0.4118 / 0.4937`——说明 `BPTTBoot` 主要学到的是对齐初始世界规则 `r0` 的固定先验权重而非纯无先验在线学习，该发现直接促使后续工作彻底放弃 `BPTTBoot` 与手写流场潮汐归因，转向在无先验 `mirror_b4 / mirror_s_long` 上重构无反传局部可塑性律（[highres-fluid-v1](../highres-fluid-v1/README.md)）。

---

## 四、开箱即用复现指南

1. **硬件与环境前提**：Windows PowerShell 5.1，根目录 `f:\agi`，已配置 CUDA 与 NVRTC 的 `.venv`。
2. **第一步：运行预检验证（NVRTC 编译零溢出、PyTorch 等价、双置换 `0.0`、去感官 `0.2494` 与单代冒烟耗时）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_flow_toy --verify --device cuda
   ```
3. **第二步：从零复现完整 9 臂试验并保存结果（约 4 分钟，RTX 4060 Ti）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_flow_toy --run --device cuda --out data/minimal-flow-toy/minimal_flow_toy_results.json
   ```
4. **第三步：离线单测与证据完整性校验**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_fluid_and_tissue_probes.py
   ```
5. **预期产物与哈希**：
   - 正式归档 JSON：[minimal_flow_toy_results.json](minimal_flow_toy_results.json)（`79,197` 字节，SHA-256 `c61a284d6baec748b77e1c04702e2d96f1c13a39cdc206c10e28d4b28c57e190`）。
