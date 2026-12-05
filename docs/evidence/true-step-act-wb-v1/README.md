# 极简真步进稠密有向图基线证据（`true-step-act-wb-v1`）

> 本证据包归档在 **RTX 4060 Ti（纯 FP32 `allow_tf32=False`、`0` 非有限值、`zero_banned_hits = True`、`dual_perm_max_diff = 0.0`）** 上完成的极简 `3D / 4D` 基因真步进有向图 `act(W h + b)` 基线研究：检验在完全不加空间流场、保持全连接有向拓扑与全局节点微扰三因子律的前提下，真内步展开深度 $D \in \{1, 4, 8\}$、持续更新节奏（`AllTick` vs `RewTick`）与激活极性（`PosTanh` vs `BiTanh`）在严格 `4` 动作平衡基准 `mirror_b4` 与 `mirror_s_long` 上的真实性能上限，以及内部塑性与读出端各自的因果贡献。
>
> - **理论架构与全仓口径**见 [核心设计文档 `docs/design.md`](../../design.md) 与 [参数术语表 `graph-parameter-terms.md`](../../graph-parameter-terms.md)；
> - **源码模块**：[unified_tissue_kernel.py](../../../experiments/genomic_agent/unified_tissue_kernel.py)、[unified_tissue_probe.py](../../../experiments/genomic_agent/unified_tissue_probe.py)；
> - **正式汇总 JSON**：[true_step_act_wb_20seed.json](true_step_act_wb_20seed.json)（`471,527` 字节，SHA-256 `7600a5f6f86a6ae23e834c89077e4b0a2ada165c075e01512b2287e93e4d14ef`）；
> - **本机前序探索说明**：本实验为 `data/unified-tissue-probe/` 四轮连续消融的最终定型版，早先三轮过程快照（`unified_tissue_probe_20seed.json`、`postanh_2arm_20seed.json`、`minimal_single_w_20seed.json`）及 `.pt` 检查点留存于本机 `data/unified-tissue-probe/`。

---

## 一、模型方程、拓扑结构与基因组定义

### 1.1 全连接无自环统一有向图与出生尺度

- 输入端口维度 $P=16$，中间节点数 $N_{\text{mid}}=64$（测试缩放时遍历 $\{32, 48, 64, 96, 128\}$），动作端口数 $A=4$，组织节点总数 $N_{\text{tis}} = N_{\text{mid}} + A = 68$，总源节点数 $N_{\text{src}} = P + N_{\text{tis}} = 84$。
- **拓扑约束**：每个节点 $i \in [0, N_{\text{tis}})$ 仅屏蔽自身自环 `non_self[i, P+i] = 0`，对所有其他入源（包括 $S \to M$ 直连、`I <-> I` 与 `I <-> M`）全连，固定扇入度 $\deg = N_{\text{src}}$，出生尺度因子 $\text{scale} = \text{is\_w} / \sqrt{\deg}$。
- **单权重与偏置出生**：

$$W_{ij}(0) \sim \mathcal{N}(0, 1) \cdot \frac{\text{is\_w}}{\sqrt{\deg}} \cdot \text{non\_self}_{ij},\qquad b_i(0) \sim \mathcal{N}(0, 1) \cdot \frac{\text{is\_w}}{\sqrt{\deg}}$$

### 1.2 真步进前向动力学与三因子节点微扰可塑性

每次环境刺激 $k$ 真实展开 $\tau = 0, \dots, D-1$ 个完整微步（仅在提交微步 $\tau = D - 1$ 当拍判定动作与延迟奖励，其余微步处于环境反馈 $r_{\text{off}} = 0$；时间缩放常数 `TAU_SLOW = 0.05`，$\tau_h = \text{TAU\_SLOW} / D$，`inv_d = 1 / N_src`）：

1. **线性加权、偏置与 Rademacher 节点微扰**：
   由位级哈希 `rademacher_tick`（PCG32）生成 $\xi_{k,\tau,i} \in \{-1, +1\}$（非零条件为 $\sigma_0 \neq 0$ 且非 `det_noise`）：

$$u_i = \sum_{j=0}^{N_{\text{src}}-1} W_{ij} h_{\text{src}, j} + b_i + \sigma_0 \xi_i,\qquad \tilde{h} = \tanh(u),\qquad h^{\text{new}}_i = \begin{cases} \max(0, \tilde{h}_i), & \text{PosTanh} \\ \tilde{h}_i, & \text{BiTanh} \end{cases}$$

2. **局部微扰敏感度信号 $\text{post}_i$ 与慢均值中心化 $\text{pre}_j$**：
   对于中间节点 $i < N_{\text{mid}}$，$\text{post}_i = \xi_i \cdot \mathbb{I}(\text{active}_i)(1 - \tilde{h}_i^2)$（`PosTanh` 下 $\text{active}_i = (u_i > 0)$）；对于动作输出单元 $m \ge N_{\text{mid}}$，线性导数直接为 $\text{post}_m = \xi_m$。突触前中心化信号为：

$$\text{pre}_j = h_{\text{src}, j} - \bar{h}_{\text{ema}, j},\qquad \bar{h}_{\text{ema}} \leftarrow (1 - \tau_h)\bar{h}_{\text{ema}} + \tau_h [x_t; h^{\text{new}}]$$

3. **资格迹、惊奇门控与硬限幅权重/偏置更新（`w_cap = 4.0`）**：
   - `RewTick` 模式下 $\tau_v = \text{TAU\_SLOW}$ 且仅在 $\tau = D-1$ 更新价值基线与权重；`AllTick` 模式下 $\tau_v = \text{TAU\_SLOW} / D$ 且每个微步均可触发调制。
   - 对 `no_trace=False` 分支，保留每边与每节点指数资格迹 $(e_W, e_b)$：

$$e_b \leftarrow (1-\lambda_e)e_b + \lambda_e \cdot \text{post},\qquad e_W \leftarrow (1-\lambda_e)e_W + \lambda_e (\text{post} \otimes \text{pre})$$

$$\delta = \operatorname{clip}(r_{\text{step}} - v_0, -3, 3),\qquad v_0 \leftarrow \operatorname{clip}(v_0 + \tau_v \delta, -3, 3)$$

$$W \leftarrow \operatorname{clip}\!\left(W + \frac{\text{lr}\cdot\delta}{\deg} e_W,\; -4,\; 4\right)\cdot\text{non\_self},\qquad b \leftarrow \operatorname{clip}\!\left(b + \frac{\text{lr}\cdot\delta}{\deg} e_b,\; -4,\; 4\right)$$

### 1.3 六组实验臂与基因组参数表（`3D / 4D`）

| 实验臂 | 步深 $D$ | 激活极性 | 更新节拍 | 资格迹 `lam_e` | 基因维度 | 参数域映射 |
|---|---|---|---|---|---|---|
| `Pos_D1_3D` | `1` | `PosTanh` | `RewTick` | 无（`1.0`） | `3` | `(is_w, sigma_0, lr)` |
| `Pos_D4_AllTick_4D` | `4` | `PosTanh` | `AllTick` | 有 | `4` | `(is_w, sigma_0, lr, lam_e)` |
| `Pos_D4_RewTick_4D` | `4` | `PosTanh` | `RewTick` | 有 | `4` | `(is_w, sigma_0, lr, lam_e)` |
| `Pos_D8_AllTick_4D` | `8` | `PosTanh` | `AllTick` | 有 | `4` | `(is_w, sigma_0, lr, lam_e)` |
| `Pos_D8_RewTick_4D` | `8` | `PosTanh` | `RewTick` | 有 | `4` | `(is_w, sigma_0, lr, lam_e)` |
| `Bi_D4_RewTick_4D` | `4` | `BiTanh` | `RewTick` | 有 | `4` | `(is_w, sigma_0, lr, lam_e)` |

- **数学编码映射**：`is_w = 0.10 + 2.40 * sigmoid(g[0]) ∈ (0.10, 2.50)`；`sigma_0 = 0.004 * 150^{sigmoid(g[1])} ∈ (0.004, 0.60)`；`lr = 0.01 * 250^{sigmoid(g[2])} ∈ (0.01, 2.50)`；`lam_e = 0.05 + 0.95 * sigmoid(g[3]) ∈ (0.05, 1.00)`。

---

## 二、实验协议与预检门禁

- **隔离配置**：`worlds = ("mirror_b4", "mirror_s_long")`（均 `P=16, A=4, T=3600`），`train_seeds = (0, 1)`，进化于 `DEV = 5101..5105`（`init_pop=96, evo_gens=65, pop_pairs=16, birth_reps=2, N_mid=64`），盲测于 `EVAL = 5201..5220`（`eval_reps=4`, `torch.no_grad()`，统计采用 $2^{20}$ 精确配对置换 + Bootstrap 95% CI + Holm-Bonferroni）。
- **预检结果（RTX 4060 Ti，全项 PASS）**：
  - `6/6` 内核（`W3/W5` × `Pos_NoTrace / Pos_WithTrace / Bi_WithTrace`）：`num_regs = 63..64`, `shared_bytes = 804..1316`, **`local_spill_bytes = 0B`**；
  - `zero_banned_hits = True`；
  - `omit_sensory_init`（未训前去感官盲测）：全臂严格处于 `0.2465..0.2478`（零动作偏置作弊）；
  - `B=330` 单代冒烟耗时：`Pos_D1_3D 0.0938s`, `Pos_D4_RewTick_4D 0.4526s`, `Bi_D4_RewTick_4D 0.4552s`, `Pos_D4_AllTick_4D 0.6685s`, `Pos_D8_RewTick_4D 0.8324s`, `Pos_D8_AllTick_4D 1.3189s`（总和 `3.82 s/gen`）；端到端总耗墙钟 `1295.29s`（`mirror_b4 640.82s` + `mirror_s_long 654.47s`）。

---

## 三、双世界盲测结果、配对检验与因果控制（`n=20`）

### 3.1 `mirror_b4`（3 信号 + 13 噪 XOR，随机猜线 `ret=-0.500 / acc=0.250`）

| 实验臂 (`dim`) | `overall_return` [95% Boot CI] | `commit_acc` | `e0 / e1` | `ps_acc` | `rev4 / rev8` | `SNR(e0/e1)` | `N32 -> N64 -> N128` (`acc`) | 分种子回报 `[s0, s1]` |
|---|---|---|---|---|---|---|---|---|
| **`Pos_D8_RewTick_4D`** (`4`) | **`-0.39992`** `[-0.40710,-0.39183]` | **`0.30004`** | `0.3410 / 0.2746` | **`0.3032`** | `0.2938 / 0.3047` | `2.92 / 1.18×` | `0.2900 -> 0.3000 -> 0.2899` | `[-0.39614, -0.40371]` |
| `Pos_D4_RewTick_4D` (`4`) | `-0.40267` `[-0.41037,-0.39462]` | `0.29866` | `0.3468 / 0.2769` | `0.3012` | `0.2906 / 0.3055` | `2.83 / 1.21×` | `0.2894 -> 0.2987 -> 0.2904` | `[-0.40060, -0.40474]` |
| `Pos_D1_3D` (`3`) | `-0.40813` `[-0.41521,-0.40078]` | `0.29593` | `0.3360 / 0.2760` | `0.2987` | `0.2969 / 0.2938` | **`3.12 / 1.24×`** | `0.2898 -> 0.2959 -> 0.2901` | `[-0.41051, -0.40575]` |
| `Bi_D4_RewTick_4D` (`4`) | `-0.40905` `[-0.41558,-0.40177]` | `0.29548` | `0.3336 / 0.2792` | `0.2992` | `0.2922 / 0.2914` | `1.00 / 1.00×` | `0.2880 -> 0.2955 -> 0.2868` | `[-0.40488, -0.41322]` |
| `Pos_D8_AllTick_4D` (`4`) | `-0.41838` `[-0.42658,-0.40929]` | `0.29081` | `0.3238 / 0.2782` | `0.2938` | `0.2812 / 0.3094` | `2.73 / 1.27×` | `0.2850 -> 0.2908 -> 0.2834` | `[-0.41766, -0.41910]` |
| `Pos_D4_AllTick_4D` (`4`) | `-0.42120` `[-0.42932,-0.41233]` | `0.28940` | `0.3304 / 0.2797` | `0.2915` | `0.2641 / 0.2898` | `2.87 / 1.24×` | `0.2840 -> 0.2894 -> 0.2813` | `[-0.42647, -0.41592]` |

- **配对统计检验**：`Pos_D4_AllTick_4D` 显著劣于 `Pos_D4_RewTick_4D`（`-0.01853, dz=-1.266, p_holm=1.6e-5`），`Pos_D8_AllTick_4D` 同样显著劣于 `Pos_D8_RewTick_4D`（`-0.01845, dz=-1.477, p_holm=0.000161`），`Pos_D4_RewTick_4D` 显著优于 `Bi_D4_RewTick_4D`（`+0.00638, p_holm=0.0339`）；而 `D=1, 4, 8`（`RewTick` 之间）三者统计打平（`p_holm >= 0.309`）。

### 3.2 `mirror_s_long`（4 动作持续反转流，随机猜线 `ret=-0.500 / acc=0.250`）

| 实验臂 (`dim`) | `overall_return` [95% Boot CI] | `commit_acc` | `e0 / e1` | `ps_acc` | `rev4 / rev8` | `SNR(e0/e1)` | `N32 -> N64 -> N128` (`acc`) | 分种子回报 `[s0, s1]` |
|---|---|---|---|---|---|---|---|---|
| **`Bi_D4_RewTick_4D`** (`4`) | **`-0.18333`** | **`0.40834`** | `0.4749 / 0.4592` | **`0.4129`** | `0.3141 / 0.2984` | `1.00 / 1.05×` | `0.4049 -> 0.4083 -> 0.3903` | `[-0.17952, -0.18713]` |
| `Pos_D1_3D` (`3`) | `-0.19080` | `0.40460` | `0.4688 / 0.4590` | `0.4079` | **`0.3375`** `/ 0.3398` | **`5.57 / 4.62×`** | `0.4041 -> 0.4046 -> 0.3879` | `[-0.19010, -0.19149]` |
| `Pos_D4_AllTick_4D` (`4`) | `-0.19768` | `0.40116` | `0.4770 / 0.4507` | `0.3977` | `0.3109 / 0.3000` | `3.82 / 3.15×` | `0.3982 -> 0.4012 -> 0.3946` | `[-0.19169, -0.20367]` |
| `Pos_D8_AllTick_4D` (`4`) | `-0.19927` | `0.40036` | `0.4773 / 0.4554` | `0.3967` | `0.2875 / 0.3039` | `3.85 / 3.11×` | `0.4004 -> 0.4004 -> 0.3934` | `[-0.19288, -0.20566]` |
| `Pos_D8_RewTick_4D` (`4`) | `-0.20238` | `0.39881` | `0.4769 / 0.4557` | `0.3972` | `0.2938 / 0.3023` | `4.08 / 3.42×` | `0.4048 -> 0.3988 -> 0.3854` | `[-0.19722, -0.20754]` |
| `Pos_D4_RewTick_4D` (`4`) | `-0.21016` | `0.39492` | `0.4725 / 0.4516` | `0.3900` | `0.3141 / 0.2938` | `4.11 / 4.00×` | `0.3980 -> 0.3949 -> 0.3714` | `[-0.21315, -0.20718]` |

- **配对统计检验**：`Bi_D4_RewTick_4D` 显著胜出 `Pos_D4_RewTick_4D`（`+0.02684, dz=+1.310, p_holm=8e-5`）；`D=1 / 4 / 8`（`AllTick` 与 `RewTick` 之间）在 `p_holm` 校正后均统计打平（`p_holm >= 0.070`）。

### 3.3 六项因果控制检验与关键机械诊断（正面如实披露）

1. **三项破坏性对照全员严密退化至随机线（`p_exact = 2e-6`）**：
   - `no_plasticity`：两世界全员回落至 `-0.502..-0.498`（`mirror_b4` 差 `+0.079..+0.102`，`mirror_s_long` 差 `+0.288..+0.315`）；
   - `shuffled_reward`：两世界全员回落至 `-0.505..-0.497`（`p_exact = 2e-6`）；
   - `omit_sensory`：两世界全员回落至 `-0.503..-0.498`（`p_exact = 2e-6`），彻底杜绝盲猜；
   - `tax_neg005`（平移保持）与 `random_rewire`（港口联合置换）：全员稳定通过（除 `mirror_s_long` 个别组随机采样波动外主体保持）。
2. **`freeze_middle` 决定性揭示“稠密直连下学习主要落在输出读出端”**：
   - 冻结 `0..N_mid-1` 全部中间神经元可塑性后，**`mirror_b4` 无一受损（`p_exact = 0.080..0.953`）**，甚至在 **`mirror_s_long` 中比完整可塑组名义更高**（`Pos_D1_3D` `-0.18297 vs -0.19080, p=0.0103`；`Pos_D4_RewTick_4D` `-0.19800 vs -0.21016, p=0.0138`；`Pos_D8_AllTick_4D` `-0.19234 vs -0.19927, p=0.0133`）！
   - 解码基因组同样印证：两世界下全员自主收敛到极小初始化尺度 `is_w = 0.106..0.272`、`sigma_0 = 0.104..0.373`、`lr = 0.060..0.258` 与极大衰减 `lam_e = 0.77..0.97`。因模型允许 `S -> M` 全连直达且 `PosTanh` 随机投影本身已产生高维特征（`SNR` 在 `mirror_s_long` 上可达 `3.8–5.6×`），单纯全局 `rpe` 节点微扰在稠密直连网络上仍优先通过输出线性读出解题——这正是后续推动走向“禁用 `S->M` 直连 + 空间局部流场组织”的直接动因。

---

## 四、开箱即用复现指南

1. **硬件与环境前提**：Windows PowerShell 5.1，根目录 `f:\agi` 下激活好的 `.venv`（含 PyTorch CUDA 与 NVRTC 运行环境；预检与运行会强制关闭 TF32）。
2. **第一步：运行 NVRTC 内核等价与溢出预检（约几秒）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.unified_tissue_kernel --verify --device cuda
   ```
3. **第二步：单独执行实验预检门禁（检查编译属性、去感官随机基线与吞吐）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.unified_tissue_probe --preflight --device cuda
   ```
4. **第三步：从零完整复现双世界 6 臂 × 2 种子 × 20 盲测结果（约 22 分钟，RTX 4060 Ti）**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m experiments.genomic_agent.unified_tissue_probe --preflight --run --device cuda --no-resume --out data/unified-tissue-probe/true_step_act_wb_20seed.json --ckpt data/unified-tissue-probe/true_step_act_wb_ckpt.pt
   ```
   > 亦可通过 `--worlds mirror_b4` / `--arms Pos_D1_3D,Bi_D4_RewTick_4D` / `--seeds 0 1` 按需子集运行，或去掉 `--no-resume` 启用原子断点续跑。
5. **第四步：离线 CPU 回归单测与证据完整性校验**：
   ```powershell
   .\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent/tests/test_fluid_and_tissue_probes.py
   ```
6. **预期产物与哈希**：
   - 正式归档 JSON：[true_step_act_wb_20seed.json](true_step_act_wb_20seed.json)（`471,527` 字节，SHA-256 `7600a5f6f86a6ae23e834c89077e4b0a2ada165c075e01512b2287e93e4d14ef`）；
   - 本机检查点：`data/unified-tissue-probe/true_step_act_wb_ckpt.pt`。
