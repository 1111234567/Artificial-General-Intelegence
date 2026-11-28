# 去形式化自主演化 `self-evolving-v2`（峰值算力 NVRTC 内核 · 通用动作传出 · 无回放正交巩固 · 主动探究）

**承接 [self-evolving-v1](../self-evolving-v1/README.md) 的去形式化基线，本轮沿 `4 → 2 → 1B → 3` 顺序打通四项核心能力，在零端口硬编码、零 BPTT、零任务 ID 与零离线回放的前提下完成全部机制闭环：**

1. **阶段 4（极致算力与零同步演化）**：新增零外部依赖的 NVRTC 寄存器常驻 CUDA 内核与全 GPU 零同步演化引擎（[self_evolving_cuda.py](../../../experiments/pulse_game/self_evolving_cuda.py)）。全部内核 `local_spill_bytes = 0`：`two-site W=16` 单代 `fused_nes_step` 在 RTX 5070 Ti 降至 **`1.266 ms/gen`**（较 eager **`1009.1×`** / 较 CUDAGraph **`37.7×`**），`L=128` 在 RTX 4060 Ti 达到 **`6.24M lives/s`**（`3.79 TFLOP/s`，占实测 `11.98 TFLOP/s` FP32 SGEMM 峰值的 **`31.6%`**），`run-multi-era` 全套 `5` 种子 × `7` 组由 `1169.82 s` 降至 **`45.73 s`**（**`25.6×`**）。
2. **阶段 2（通用 $A$ 动作与连续运动传出 + 双端等变）**：将 `tag_efference` 从硬编码二元动作 `(node 0, node 1)` 推广至通用分散中心化单纯形传出 `simplex_centered` 与连续 `2D` 执行传出 `continuous_executed`（[self_evolving_multi_action.py](../../../experiments/pulse_game/self_evolving_multi_action.py)），并通过“感觉端口 + 动作轴”双端联合随机置换全等变验证（数值偏差 `8.94e-8–7.58e-4`）。在 `two-site-v1` 上 `simplex_centered` 达到 **`99.77%`** 验证双对；在 $A=4$ 延迟反转中达到 **`99.72% / 99.66%`**（常规/双洗牌）；在 $A=8$ 中双洗牌组 **`3/3`** 全部大幅越过 `12.5%` 随机线（均值 **`60.77%`**）；在连续 `2D` 圆周反转任务上达到 **`+0.8922 / +0.8943`** 余弦收益（随机为 `0.0`）。
3. **阶段 1B（无回放、任务盲的正交子空间巩固 `orth_subspace`）**：在 `SelfEvolvingLineage` 中引入奖励门控（`cons_reward_thresh = 0.35`）、100% 端口等变的全周期输入协方差 $C_x \in \mathbb{R}^{10\times 10}$ 与全 `14` 拍仿射神经状态协方差 $C_h \in \mathbb{R}^{(N+1)\times(N+1)}$（将偏置 `b` 统一纳入常 `1` 维通道投影）、有界特征值封顶（`eig_cap_x = 4.0`, `eig_cap_h = 8.0`）与受保护巩固边机制（[self_evolving_consolidation.py](../../../experiments/pulse_game/self_evolving_consolidation.py)）。在零离线回放与零时代 ID 下，`10` 颗种子（`5101–5110`）经全新不相交 `Era 3` 后直接回测 `Era 1 / Era 2` 的零样本保持从 `v1` 的 `60.62% / 60.08%`（`era4_era2_opp = 55.95%`）提升至 **`83.24% / 78.17%`**（`opp = 76.48%`；`Era 2 → Era 1` 为 **`95.95%`**），同时 `Era 3` 达标更快（**`10/10`**，均值 **`8.2` 代**）、`Era 3b` 十端口洗牌 **`10/10`** 收敛至 **`86.45%`**，`shuffled_history_orth` 的统计协方差与稳定度严格为 **`0.0`**。
4. **阶段 3（物种分化纯奖励逃逸 3A 与感官信息增益好奇心探究 3B）**：
   - **3A（`two-site-v1`）**：用 `4` 岛物种分化 Rank-NES + 胜出岛精调（严格保持与 `v1` 完全相同的 **`256,000` rollouts/seed** 与零验证偷看边界），冷启动收敛率由 `v1` 的 **`6/10`** 提升至 **`10/10`**（`speciated_normal` `5/5` 验证双对 **`94.98%`**、`speciated_permuted` `5/5` 验证双对 **`95.42%`**，清零 $h$ 仍保 `93.29%–94.35%`，清零 $F$ 跌至 `19.80%–21.69%`）。
   - **3B（统一 $A=3$ 多步主动探究 `ActiveInquiryWorld`）**：构造兼含探索代价（`-0.12`）、局部欺骗谷、`1`-槽陷阱、延迟等待与因果组合的多步任务（[self_evolving_inquiry.py](../../../experiments/pulse_game/self_evolving_inquiry.py)）。端口全等变的**感官信息增益方差**好奇心 $c_{\text{cur}} \max(0, 1 - \max(0, \text{ema}_r)/0.72)\cdot \mathrm{Var}_t(x_{\text{obs}})$ 在 `delayed_xor`（`99.92%` 准确率、`99.99%–100.00%` 主动探查率 vs 纯外在奖励 `49.55%` / `0.02%`）与 `context_reversal`（常规 **`86.92%` / 相反门 `89.26%`**、双洗牌 **`86.92%` / `90.04%`**，探查率 `93.46%–94.56%` vs `extrinsic_only` 相反门 `50.12%`、`unguided_gate_cur` `54.48%`、`no_plastic_cur` `57.90%`）上实现清晰因果双分离。

**工程测试与材料入口**：双 GPU（本地 RTX 4060 Ti `sm_89` 用时 `67.94s`；副机 RTX 5070 Ti `sm_120` 用时 `372.45s`）均完整通过 **`45` 项单元测试**（`local_spill_bytes == 0` 断言）：[test_self_evolving_graph.py](../../../experiments/pulse_game/tests/test_self_evolving_graph.py)（20 项）、[test_self_evolving_multi_action.py](../../../experiments/pulse_game/tests/test_self_evolving_multi_action.py)（5 项）、[test_self_evolving_consolidation.py](../../../experiments/pulse_game/tests/test_self_evolving_consolidation.py)（4 项）、[test_self_evolving_inquiry.py](../../../experiments/pulse_game/tests/test_self_evolving_inquiry.py)（4 项）与 [test_unified_plastic_graph.py](../../../experiments/pulse_game/tests/test_unified_plastic_graph.py)（12 项）。正式汇总 JSON：
[two_site_efference_compare.json](two_site_efference_compare.json) · [discrete_a4_a8.json](discrete_a4_a8.json) · [continuous_reversal.json](continuous_reversal.json) · [stage1b_consolidation_suite.json](stage1b_consolidation_suite.json) · [stage1b_orth_10seed.json](stage1b_orth_10seed.json) · [two_site_speciated.json](two_site_speciated.json) · [inquiry_delayed_xor.json](inquiry_delayed_xor.json) · [inquiry_context_reversal.json](inquiry_context_reversal.json)。

---

## 1. 阶段 4：NVRTC 寄存器常驻 CUDA 内核与峰值量级加速

`self_evolving_cuda.py` 将此前逐 tick 的 PyTorch / `CUDAGraph` 调度彻底下沉为 **NVRTC 运行时编译的寄存器常驻全生命融合内核**（每个生命 / 克隆由单线程块内单 warp 或全寄存器常驻持有隐藏态 $h$、慢迹 $\bar{h}$、快权重行 $F[i,:]$ 与资格迹 $e_{\text{post}}, k_{\text{elig}}$），消除了中间全局显存往返与每代 CPU 同步：

- **五大融合执行器与零寄存器溢出**：`FusedTwoSiteRunner`（`two-site-v1` 训练与冻结评估）、`FusedTwoSiteNESRunner`（种群向量噪声注入 + 缓存重打包 + 全 rollout + Rank-NES Adam 单核推进）、`FusedMultiEraEvolutionEngine`（GPU 端无分支采样 + 变异 + 多时代 rollout + `(1+64)` 选择与 SMEM `cov_x/cov_h` 统计全零同步闭环）、`FusedMultiActionRunner` + `FusedGeneralNESRunner`（通用离散 $A$ 动作与 `2D` 连续控制）、`FusedActiveInquiryRunner` + `FusedActiveInquiryNESRunner`（主动探查双阶段 rollout 与感官方差计算）。所有核函数经 `kernel_attributes` 校验均满足 **`local_spill_bytes = 0`**。

双显卡（RTX 4060 Ti 实测 `4096×4096` FP32 SGEMM 峰值 **`11.98 TFLOP/s`**；副机 RTX 5070 Ti 实测 FP32 SGEMM 峰值 **`17.13 TFLOP/s`**）实测性能与数量级对比如下：

| 评测平台 / 模式 | 任务与配置 | 耗时 / 单代步长 | 吞吐（`lives/s`） | 相对 `eager` / `CUDAGraph` 提速 | 等效算力与峰值占比（`local_spill`） |
|---|---|---:|---:|---:|---|
| RTX 4060 Ti (`sm_89`) `fused_nvrtc` | `two-site W=16, K=256, L=32` | **`1.497 ms/gen`** | `5,473,460.1` | **`146.3×`** / **`36.8×`** | `local_spill=0` |
| RTX 4060 Ti (`sm_89`) `fused_nes_step` | `two-site W=16, K=256, L=32` 端到端 | **`1.569 ms/gen`** | — | **`139.6×`** / **`35.1×`** | `1000` 代端到端 **`4.08 s`**（`val_dual=0.9793`） |
| RTX 4060 Ti (`sm_89`) `fused_nvrtc` | `two-site W=16, K=256, L=128` | — | **`6,237,797.0`** | — | **`3.79 TFLOP/s`**（占 FP32 峰值 **`31.6%`**，`0`） |
| RTX 4060 Ti (`sm_89`) `fused_nvrtc` | `two-site W=24, K=256, L=32 / L=128` | **`3.636 ms/gen`** (`L=32`) | — | — / **`30.9×`** (`L=32`) | **`3.10 TFLOP/s`**（`L=128`，占峰值 **`25.9%`**，`0`） |
| RTX 4060 Ti (`sm_89`) `FusedMultiEraEvolutionEngine` | `multi-era W=24, K=64, L=32` 端到端 | **`0.640 ms/gen`** | — | — / **`36.4×`** (`23.30 → 0.640 ms`) | 零同步闭环，`local_spill=0` |
| RTX 5070 Ti (`sm_120`) `fused_nes_step` | `two-site W=16, K=256, L=32` 端到端 | **`1.266 ms/gen`** | — | **`1009.1×`** / **`37.7×`** | `1000` 代端到端 **`6.80 s`**（`val_dual=0.9847`） |
| RTX 5070 Ti (`sm_120`) `fused_nvrtc` | `two-site W=16, K=256, L=128` | — | **`7,620,000`** | — | 占 `17.13 TFLOP/s` 峰值的 **`27.0%`**（`0`） |
| RTX 5070 Ti (`sm_120`) `run-multi-era` | 完整 `5` 种子 × `7` 组 + `Era 3b` | **`45.73 s`** 套件总耗时 | — | 较 `CUDAGraph` `1169.82 s` 提速 **`25.6×`** | `self_evolving` `5/5`（`e2_opp=0.9013`, `era3b_perm=0.8649`） |

计算效率已从 `v1` 前的毫秒/秒级纯开销成功推进至**实测硬件 FP32 SGEMM 算力峰值的 `25.9%–31.6%`**，从而允许后续 Stage 2/1B/3 在分钟级内完成多种子可控对照与严格消融。

---

## 2. 阶段 2：通用 $A$ 动作与连续 `2D` 运动传出副本 + 双端全等变

为了消除 `v1` 中 `tag_efference` 硬编码二元动作 `(node 0, node 1)` 的限制，[self_evolving_multi_action.py](../../../experiments/pulse_game/self_evolving_multi_action.py) 实现了一般化的**执行后中心化三因子传出编码**（同时在 [MinimalPlasticGraphPop](../../../experiments/pulse_game/self_evolving_graph.py) 与 NVRTC `FusedMultiActionRunner` 中实现）：

- **离散 $A$ 分类任务（`simplex_centered`）**：对执行动作 $a_t \in \{0,\dots,A-1\}$，构造零和单纯形包络传出向量
  $$e_{\text{env}}[a] = \frac{A}{A - 1}\left(\mathbf{1}[a = a_t] - \frac{1}{A}\right),$$
  经由正交/置换等价通道映射矩阵映射至内部图动作通道并写入三因子资格迹 `e_post`（保持零和性与幅度尺度不变，对比不满足执行绑定零和约束的 `softmax_residual` 对照组 `p_t` 残差模式）。
- **连续 `2D` 角度控制（`continuous_executed`）**：输出单位方向向量 $u_t = (\cos\theta_t, \sin\theta_t) \in S^1$，环境以当前真实执行矢量作用于三因子传出通道（对比仅写入噪声残差的 `residual` 对照组）。
- **严格双端全等变（`dual_perm`）**：在多组对照中**同时打乱感官输入端口排列与运动动作通道排列**，并在每个模型与世界组合上验证行为输出轨迹与期望回报的最大逐点偏差处于浮点误差量级（`8.94e-8–7.58e-4`）。

### 2.1 `two-site-v1` 上的通用化验证（`binary` vs `simplex_centered` vs `softmax_residual`，`3` 种子 × `1000` 代）

结果来自 [two_site_efference_compare.json](two_site_efference_compare.json)（`seeds=[0,1,2]`）：

| 传出模式 | 验证双对 `val_dual` | 验证全命中 `val_all_actual` | 冲突折返 `conflict_return` | 清零 `F` 双对 | 清零 `h` 双对 | 3 种子总耗时 |
|---|---:|---:|---:|---:|---:|---:|
| **`simplex_centered`** | **`99.77%`** | **`87.46%`** | **`99.93%`** | `24.22%` | **`99.82%`** | `9.69 s` |
| `binary`（`v1` 原式二元） | `98.96%` | `87.21%` | `99.65%` | `38.06%` | `98.65%` | `9.95 s` |
| `softmax_residual`（对照） | `43.39%` | `74.29%` | `78.88%` | `22.90%` | `39.77%` | `9.84 s` |

通用 `simplex_centered` 不仅在 `two-site-v1` 上无损替代了二元手写规则，且均值更稳（`99.77%`），而 `softmax_residual` 由于混合未选中残差导致双语境冲突坍缩（`43.39%`）。

### 2.2 `MultiActionDelayedWorld`（$A=4$ 与 $A=8$ 多分类延迟反转，`RTX 5070 Ti`，`3` 种子 × `1000` 代）

环境每次访问有 `16` 个随机排列感觉端口、`24` 访、含延迟提示窗与中途语境规则反转。结果来自 [discrete_a4_a8.json](discrete_a4_a8.json)：

| 动作数 / 实验组（`n=3`） | 均值回报 `mean_reward` | 反转前末段 `pre_late` | 反转后末段 `post_late` | 完整探针 `probe_intact` | 清零 `F` 探针 | 清零 `h` 探针 | 双端等变最大误差 | 逐种子 `probe_intact` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **$A=4$（随机概率 `25.0%`）** | | | | | | | | |
| `dopamine_simplex` | **`+0.6151`** | **`95.31%`** | **`95.36%`** | **`99.72%`** | `87.57%` | **`98.36%`** | `2.98e-7` | `[0.9930, 0.9989, 0.9997]` |
| `dopamine_simplex_dual_perm` | **`+0.6178`** | **`95.23%`** | **`95.23%`** | **`99.66%`** | `91.35%` | **`89.91%`** | `2.98e-7` | `[0.9938, 0.9998, 0.9961]` |
| `dopamine_softmax_residual` | `+0.4367` | `87.91%` | `88.15%` | `93.31%` | `27.51%` | `84.82%` | `1.79e-7` | `[0.9241, 0.9299, 0.9453]` |
| `unguided_gate`（无多巴胺门） | `+0.3753` | `80.88%` | `79.25%` | `82.01%` | `81.73%` | `45.01%` | `1.79e-7` | `[0.6718, 0.8943, 0.8942]` |
| `no_plastic`（无快权重） | `-0.0841` | `51.37%` | `49.88%` | `55.56%` | `55.56%` | `24.79%` | `8.94e-8` | `[0.4210, 0.7061, 0.5397]` |
| **$A=8$（随机概率 `12.5%`）** | | | | | | | | |
| `dopamine_simplex_dual_perm` | **`-0.0947`** | **`60.23%`** | **`56.70%`** | **`60.77%`** | `26.64%` | **`53.79%`** | `1.79e-7` | **`[0.6470, 0.5763, 0.5996]`** |
| `dopamine_simplex` | `-0.2941` | `45.19%` | `42.68%` | `45.01%` | `20.49%` | `41.63%` | `2.98e-7` | `[0.1457, 0.6180, 0.5865]` |
| `dopamine_softmax_residual` | `-0.3512` | `43.02%` | `39.61%` | `43.28%` | `20.24%` | `29.43%` | `1.49e-7` | `[0.3457, 0.4534, 0.4992]` |
| `unguided_gate` | `-0.7008` | `15.39%` | `15.27%` | `15.70%` | `15.42%` | `12.82%` | `3.28e-5` | `[0.2068, 0.1368, 0.1274]` |
| `no_plastic` | `-0.5723` | `23.20%` | `23.21%` | `24.84%` | `24.84%` | `13.91%` | `5.66e-7` | `[0.2534, 0.3532, 0.1386]` |

**机制解析**：在 $A=4$ 上，慢循环状态 `h` 在不清空前也能部分承接近期工作记忆（故 `zero_F` 下仍保持一定分数），但**一旦清零 `h` 后，`unguided_gate`（`45.01%`）与 `no_plastic`（`24.79%`）均大幅塌缩，唯独 `dopamine_simplex`（`98.36%`）与 `dopamine_simplex_dual_perm`（`89.91%`）稳固保存在快权重 `F` 中**；到更具挑战性的 $A=8$ 上（稀疏 8 选 1 初始探索极难），无多巴胺门控的 `unguided_gate`（`15.70%`）几乎退回随机基线（`12.5%`），而 `dopamine_simplex_dual_perm` **3/3** 全部学会快权重巩固并跨过语境反转。

### 2.3 `ContinuousTargetReversalWorld`（连续 `2D S^1` 角度反转，`RTX 4060 Ti`，`3` 种子 × `1200` 代）

随机基线余弦值为 `0.0`，环境共 `10` 端口、`20` 访。结果来自 [continuous_reversal.json](continuous_reversal.json)：

| 实验组（`n=3`） | 平均余弦收益 `mean_reward` | 反转前末段 `pre_late` | 反转后末段 `post_late` | 完整探针 `probe_intact` | 清零 `F` 探针 | 清零 `h` 探针 | 双端等变误差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`dopamine_executed`** | **`+0.6382`** | **`+0.9096`** | **`+0.8697`** | **`+0.8922`** | `-0.1219` | **`+0.8489`** | `7.58e-4` |
| **`dopamine_executed_dual_perm`** | **`+0.6430`** | **`+0.9032`** | **`+0.8720`** | **`+0.8943`** | `-0.2301` | **`+0.7568`** | **`2.98e-7`** |
| `dopamine_residual` | `+0.4958` | `+0.8808` | `+0.7641` | `+0.8370` | `-0.0404` | `+0.8311` | `1.79e-7` |
| `unguided_gate` | `+0.4224` | `+0.5118` | `+0.5510` | `+0.5523` | `+0.5517` | `+0.0146` | `5.96e-8` |
| `no_plastic` | `+0.3478` | `+0.4324` | `+0.4441` | `+0.4709` | `+0.4709` | `+0.0464` | `6.56e-7` |

执行传出与双端全洗牌组达成精确符号级双分离：清零 `F` 直接跌落至负方向误选（`-0.1219 / -0.2301`），清零 `h` 仍保留 `+0.7568–+0.8489`，而 `unguided_gate` / `no_plastic` 清零 `h` 即完全归零（`+0.0146 / +0.0464`）。

---

## 3. 阶段 1B：无回放、任务盲、100% 端口等变的正交子空间巩固 `orth_subspace`

`self-evolving-v1` 在连续 4 时代演化流末端直接回测 `Era 1 / Era 2` 时，零样本保持仅 **`60.62% / 60.08%`**（`era4_era2_opp = 55.95%`）。在 **Stage 1A → 1B** 迭代中，我们通过机械诊断与局部消融精确分离出五处跨时代遗忘根因并全部在局部演化框架内解决（**零离线样本回放、零时代 ID/任务标签、严格 100% 感官端口等变**，实现于 [self_evolving_graph.py](../../../experiments/pulse_game/self_evolving_graph.py) 与 [self_evolving_consolidation.py](../../../experiments/pulse_game/self_evolving_consolidation.py)）：

1. **全周期无漏采样 `cov_x (10, 10)`**：此前仅采样 `prompt[0]` 遗漏了反馈阶段的 `action_echo` 与味觉评估端口，留下零空间泄漏 `(0.45 u_+ - v_+)`（残差 `0.2902`）；现由 NVRTC 内核 `fused_multi_era_rollout` 的共享内存直接累加线索与反馈全部 6 个活跃输入节拍并归一化 `cov_x`。
2. **全 `14` 拍仿射神经状态协方差 `cov_h ((N+1), (N+1))` 与偏置 `b` 联合投影**：仅采单拍 `tp=7` 会遗漏循环路径变化；同时，孤立偏置 `b` 是作用于常量 `1` 的隐式权重，新节点激活也会向旧通道注入共模偏置漂移。现沿每个访问全 `14` 拍累计增广特征 `[h_t; 1]` 的协方差 `cov_h`，由 `_project_masked_affine_rows` 在行支撑集上联合求解 $(I + \beta_h \cdot \mathrm{diag}(m)\, C_h^{\text{sym}}\, \mathrm{diag}(m))^{-1}$ 来正交约束 `[W_row, b_i]`，彻底杜绝新节点干扰旧电路。
3. **仅高回报奖励门控与特征值有界封顶 `_cap_sym_eigs`**：只有核心适应度达到 `cons_reward_thresh = 0.35`（净准确率约 `67.5%` 以上）时才以 `cons_rate = 0.05` 累计协方差并单调提高受保护巩固权重与 `plastic_stab`，且对对称协方差特征值分别封顶 `eig_cap_x = 4.0`（`beta_x = 150.0`）、`eig_cap_h = 8.0`（`beta_h = 120.0`）与 `gamma_node = 15.0`，既保护旧解子空间又保留足够正交自由度供 `Era 3` 快速招募与适应。
4. **受保护稀疏拓扑与提交即刷新投影**：已巩固神经节点间的现有突触不再被随机拓扑增删撕裂，并在每次低幅度/结构提交时立即设置 `_proj_dirty = True` 重算精确投影器。

5 种子（`5101–5105`）全对照套件 [stage1b_consolidation_suite.json](stage1b_consolidation_suite.json)（总耗时 `374.02 s`）与 `orth_subspace` 扩大至 10 种子（`5101–5110`）[stage1b_orth_10seed.json](stage1b_orth_10seed.json) 汇总如下：

| 对照组（`Era 1 → Era 2 → Era 3 → Era 4`） | `Era 1` 终值 | `Era 2`（总 / `opp`） | `Era 2 → E1` 零样本 | `Era 3` 终值（达 78% / 代数） | `Era 3b` 洗牌（达 75% / 代数） | `Era 4 → E1` 零样本 | `Era 4 → E2` 零样本（总 / `opp`） | `Era 2` 迹 `cov_x` / `cov_h` / `stab` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`orth_subspace`（10 种子 `5101–5110`）** | **`99.72%`** | **`86.57%` / `89.83%`** | **`95.95%`±`7.91%`** | **`87.05%`（`10/10`, `8.2` 代）** | **`86.45%`（`10/10`, `14.2` 代）** | **`83.24%`±`14.00%`** | **`78.17%`±`7.20%` / `76.48%`±`8.67%`** | `9.29` / `14.33` / `2.01` |
| `orth_subspace`（同批 `5` 种子 `5101–5105`） | `99.70%` | `86.58%` / `90.11%` | **`97.90%`** | `87.01%`（`5/5`, `10.6` 代） | `86.60%`（`5/5`, `9.8` 代） | **`84.71%`** | **`75.61%` / `74.68%`** | `9.42` / `13.49` / `2.35` |
| `orth_x_only`（消融 `C_h` 仿射巩固） | `99.41%` | `81.65%` / `76.77%` | `73.51%` | `82.51%`（`3/5`, `6.0` 代） | `82.29%`（`4/5`, `18.0` 代） | `62.92%` | `62.62%` / `55.25%` | `7.45` / `0.00` / `2.05` |
| `monotonic_diag`（仅对角元素稳态衰减） | `99.61%` | `86.01%` / `88.54%` | `76.86%` | `86.79%`（`5/5`, `7.2` 代） | `86.48%`（`5/5`, `7.8` 代） | `61.35%` | `66.48%` / `61.02%` | `0.00` / `0.00` / `2.36` |
| `legacy_v1`（`self-evolving-v1` 机制） | `99.66%` | `86.90%` / `90.13%` | `65.40%` | `86.82%`（`5/5`, `10.2` 代） | `86.49%`（`5/5`, `15.0` 代） | `66.31%` | `59.12%` / `58.35%` | `0.00` / `0.00` / `0.00` |
| `no_consolidation`（完全移除保护） | `99.63%` | `84.16%` / `84.11%` | `50.57%` | `84.81%`（`5/5`, `18.2` 代） | `83.89%`（`5/5`, `39.0` 代） | `46.56%` | `52.83%` / `51.98%` | `0.00` / `0.00` / `0.00` |
| `shuffled_history_orth`（随机伪奖励负对照） | `50.48%` | `49.46%` / `49.74%` | `51.36%` | `83.27%`（`4/5`, `21.5` 代） | — | `57.57%` | `75.29%` / `76.47%` | **`0.00` / `0.00` / `0.00`**（全归零） |

**核心因果结论**：
1. 相对 `no_consolidation` 与 `legacy_v1`，`orth_subspace` 将刚学完冲突语境后的 `Era 2 → Era 1` 零样本保持从 `50.57% / 65.40%` 拉升至 **`97.90%`**（`10` 种子 `95.95%`），并将跨越全新 `Era 3` 后的 `Era 4` 旧世界零样本保持从 `46.56% / 52.83%` 与 `66.31% / 59.12%`（`opp=58.35%`）跃升至 `5` 种子 **`84.71% / 75.61%`（`opp=74.68%`）** 与 `10` 种子 **`83.24% / 78.17%`（`opp=76.48%`）**。
2. 缺一不可的消融拆解：`orth_x_only`（保留输入协方差 `C_x` 而移除隐状态/偏置联合投影 `C_h`）在冲突学习阶段即被过度锁定在 `Era 2 opp = 76.77%`、`Era 3` 仅 `3/5` 达标，证明跨内部表征空间的仿射正交子空间 `C_h` 才是兼顾“保旧与新学可塑空间”的关键。
3. **零随机噪声污染防线**：在 `Era 1/2` 动作无关随机回报条件下，`shuffled_history_orth` 全 5 颗种子的 `era2_cov_x_trace`、`era2_cov_h_trace` 与 `era2_plastic_stab` 均为精确 **`0.0`**，确认巩固门控绝不会固化无意义噪声。

---

## 4. 阶段 3：物种分化纯奖励逃逸（3A）与感官好奇心多步主动探究（3B）

### 4.1 阶段 3A：`two-site-v1` 物种分化 Rank-NES（`10/10` 冷启动全收敛）

在前期预研中，我们曾测试在 `two-site-v1` 上加入基于内部记忆键变化率（`||k_t||^2 - <k_t, k_ema>`）的内部新颖性奖励，但观测到进化迅速通过干扰/混沌内部振荡将内部新颖性刷至 `0.69–0.86`（高于真实双地点切换的 `0.50`）从而发生作弊。因此我们**果断放弃内部键新颖性奖赏**，回归**纯环境外在标量 `+1/-1` 奖励**，构建 `4` 岛物种分化演化 + 胜出岛精调（[self_evolving_inquiry.py](../../../experiments/pulse_game/self_evolving_inquiry.py)）：每岛 `64` 克隆独立演化 `850` 代（共 `217,600` rollouts）并每 `100` 代依据自身**训练批次 EMA 适应度**执行岛间弱岛重初始化与有限迁移，最后将胜出岛扩展至 `256` 克隆精调 `150` 代（总预算严格等于单岛基准 **`256,000` rollouts/seed**，且全程仅用训练期 `train_all` 随机切片，**零验证偷看**）。

在 RTX 4060 Ti 上（总耗时 `58.18 s`）测试汇总自 [two_site_speciated.json](two_site_speciated.json)：

| 实验组（`256,000` rollouts/seed） | 收敛数（`val_dual > 0.5`） | `val_all` | `val_dual`（全均值 / 收敛均值） | `ext_all` | `ext_dual`（全均值） | `h48` 误导 | `lw48` 误导 | 清零 `F` / 清零 `h` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`speciated_normal`**（`4101–4105`） | **`5 / 5`** | `87.02%` | **`94.98%`** / `94.98%` | `90.31%` | **`81.57%`** | `97.03%` | **`91.61%`** | `21.69%` / **`93.29%`** |
| **`speciated_permuted`**（`4101–4105`） | **`5 / 5`** | `87.01%` | **`95.42%`** / `95.42%` | `90.10%` | **`79.18%`** | `96.40%` | **`90.71%`** | `19.80%` / **`94.35%`** |
| `single_normal`（同预算单岛 `v1` 对照） | `5 / 5` | `86.73%` | `88.42%` / `88.42%` | `89.06%` | `73.35%` | `93.95%` | `85.32%` | `28.51%` / `91.35%` |
| `single_permuted`（同预算单岛洗牌） | `3 / 5` | `78.59%` | `56.81%` / `93.69%` | `81.10%` | `46.56%` | `71.47%` | `64.96%` | `8.30%` / `59.62%` |
| `no_plastic`（`4101–4102`） | `0 / 2` | `50.01%` | `12.66%` / — | `49.99%` | `12.69%` | `50.00%` | `49.97%` | `12.66%` / `16.01%` |

物种分化组合实现常规与全端口随机洗牌双组合计 **`10 / 10` 全收敛**（单一洗牌均值从 `56.81%` 直接翻升至 **`95.42%`**，超越了此前 [v1](../self-evolving-v1/README.md) 的 `6/10` 边界），单种子最长 OOD 等待表现（如 `4101` `lw48` 保持与高扩展双对）全部依赖快权重 `F`（清零 `F` 跌破 `22%`，清零 `h` 保持 `93.29%–94.35%`）。

### 4.2 阶段 3B：统一 $A=3$ 多步主动探究与感官信息增益好奇心

`ActiveInquiryWorld` 在**不增加任何外部监督标签与任务切换端口**的情况下构造了一个带有欺骗性局部山谷的多步闭环环境（每次访问两步决定，动作空间 `A=3` 通用单纯形传出 + 同 NVRTC 内核 `fused_active_inquiry_rollout`）：
- 第 1 步模型需决定是否付出 **`-0.12` 探究代价** 选择动作 `2` 触发隐含条件线索 $z_t$ 观测（若不探查则收到零向量且面临 `-0.12` 到 `0` 的诱惑性短路）；
- 随后历经 `4` 拍线索呈现与隐状态延迟保持窗（消融挂钩 `zero_h_delay` 验证是否真正跨越延迟保持了 $z_t$）；
- 第 2 步结合第 2 个即时线索 $c_{2,t}$ 与延迟记忆做出动作选择（在 `context_reversal` 中还叠加跨访问的规则语境翻转，最高收益上界 `0.88` 需兼具主动探查、局内延迟工作记忆 $h$ 与跨局快权重规则 $F$）。

由于内部状态好奇心可被混沌振荡作弊，我们在 Stage 3B 设计完全不可被内部造假的**感官信息增益方差好奇心**（100% 对输入端口置换与动作排列不变）：
$$r_{\text{cur}} = w_{\text{cur}} \cdot \mathrm{Mean}_p\big(\mathrm{Var}_t(x_{\text{obs}, t, p})\big), \qquad w_{\text{cur}} = c_{\text{cur}} \max\left(0,\; 1 - \frac{\max(0, \text{ema}_r)}{0.72}\right),$$
其中外在收益一旦提升，好奇心权重 $w_{\text{cur}}$ 平滑衰减归零并在末期精调阶段（`150` 代）完全由纯外在净回报指导行为（`204,800` rollouts/seed，5 种子 `7101–7105`）。

#### 4.2.1 `delayed_xor` 模式（RTX 4060 Ti `45.19 s`，见 [inquiry_delayed_xor.json](inquiry_delayed_xor.json)）

| 实验组（`n=5`） | 净回报 `net_return` | 准确率 `acc` | 主动探查率 `probe_rate` | 感官方差 `sens_var` | 清零 `F` 准确率 | 清零延迟 `h` 准确率 `zero_h_delay` |
|---|---:|---:|---:|---:|---:|---:|
| **`sensory_curiosity`** | **`+0.8784`** | **`99.92%`** | **`99.99%`** | `0.9195` | `99.92%` | `48.67%` |
| **`sensory_curiosity_dual_perm`** | **`+0.8783`** | **`99.92%`** | **`100.00%`** | `0.9195` | `99.92%` | `49.26%` |
| `extrinsic_only`（无好奇心） | `-0.0090` | `49.55%` | `0.02%` | `0.0004` | `49.54%` | `46.78%` |
| `unguided_gate_cur` | `+0.8785` | `99.93%` | `100.00%` | `0.9195` | `99.72%` | `38.62%` |
| `no_plastic_cur` | `+0.8774` | `99.87%` | `99.99%` | `0.9195` | `99.87%` | `45.22%` |

- `extrinsic_only` 陷入回避 `-0.12` 探查代价的懒惰陷阱（`probe_rate = 0.02%`, `acc = 49.55%`, 净回报 `-0.0090`）；启用感官方差好奇心后无论是常规端口还是感觉+动作双洗牌均在理论满分附近（`+0.8783–+0.8784`, `acc = 99.92%`, `zero_h_delay` 跌回随机线 `48.67%–49.26%` 确认跨越延迟窗全由状态 $h$ 承载）。同时如实报告：因为 `delayed_xor` 属于单局内固定组合规则，无需跨访问改写规则，所以 `no_plastic_cur` 仅凭 $h$ 也能达到 `99.87%`。

#### 4.2.2 `context_reversal` 模式（RTX 5070 Ti `165.12 s`，见 [inquiry_context_reversal.json](inquiry_context_reversal.json)）

在此模式中既有 `-0.12` 探究谷也有 `~+0.40/+0.72` 的局部单槽陷阱与规则反转：

| 实验组（`n=5`） | 净回报 `net_return` | 总准确率 `acc` | 相反语境 `opp_acc` | 主动探查率 `probe_rate` | 清零 `F`（`acc / opp`） | 清零延迟 `h`（`acc / opp`） | 平均 `||F||_F` |
|---|---:|---:|---:|---:|---|---|---:|
| **`sensory_curiosity`** | **`+0.6261`** | **`86.92%`** | **`89.26%`** | **`93.46%`** | `50.70% / 53.35%` | `56.85% / 43.98%` | `3.5504` |
| **`sensory_curiosity_dual_perm`** | **`+0.6249`** | **`86.92%`** | **`90.04%`** | **`94.56%`** | `49.18% / 50.41%` | `66.44% / 49.49%` | `3.4858` |
| `extrinsic_only`（无好奇心） | `+0.4379` | `71.90%` | `50.12%` | `0.03%` | `48.52% / 50.29%` | `53.12% / 49.43%` | `2.6060` |
| `unguided_gate_cur`（无多巴胺门） | `+0.3877` | `73.65%` | `54.48%` | `71.12%` | `71.72% / 51.04%` | `31.52% / 31.64%` | `2.9524` |
| `no_plastic_cur`（关闭快权重） | `+0.4104` | `74.73%` | `57.90%` | `70.15%` | `74.73% / 57.90%` | `48.98% / 49.23%` | `0.0000` |

**机制完整闭环**：`extrinsic_only` 拒绝主动花代价探查隐条件（`probe_rate = 0.03%`, `opp_acc = 50.12%`）；`no_plastic_cur` 和 `unguided_gate_cur` 虽然因好奇心学会探查，却无法凭多巴胺三因子可塑性跨越语境翻转（`opp_acc` 仅 `54.48%–57.90%`）；唯独完整系统在常规与双洗牌均同时获得 **`93.46%–94.56%`** 主动探查率与 **`89.26%–90.04%`** 相反语境准确率，且在因果钩子上**清零 $F$（跌至 `50.41%–53.35%`）与清零延迟 $h$（跌至 `43.98%–49.49%`）双双失效**，证明快突触长期巩固、循环状态工作记忆与感官好奇心探测三者构成了不可或缺的因果协作。

---

## 5. 诚实局限与下一步研究边界

- **$A=8$ 离散高维动作的纯随机奖励冷启动稀疏性**：在 $A=8$ 任务上，受限于仅有 `12.5%` 随机命中率与 `1000` 代演化预算，`dopamine_simplex` 非洗牌组仍有 `1/3` 种子（`0.1457`）未能突破局部极值，收敛个体（`57.63%–64.70%`）距离理想访次切换上界（`~87.5%`）仍有清晰提升空间，可与阶段 3A 物种分化多岛与阶段 3B 探索驱力结合以进一步缩小差距。
- **固定 `24` 节点上限下的多时代容量与尾部离散度**：在 `orth_subspace` 10 种子测试中，虽然均值达 `era4_era1_zs = 83.24%`、`era4_era2_zs = 78.17%`，但仍个别出现容量偏紧的尾部种子（如 `era4_era1_zs` 最低 `56.81%`, `era4_era2_zs` 最低 `58.15%`），说明仅在 `max_nodes = 24` 内依靠线性能量正交投影尚不足以在任意长时代链上实现零损失无限扩展，未来需检验弹性网络扩容与稀疏模块化路由的长期收益。
- **感官信息增益方差好奇心对“不可控噪声电视（Noisy TV）”的敏感性**：目前采用的感官信号输入方差 $\mathrm{Var}_t(x_{\text{obs}})$ 天然免疫于内部循环混沌造假且满足严格端口置换不变性，但如果外部环境本身存在高频随机无关刺激（即“噪声电视”诱饵），无压缩/不可预测度区分的感官方差会将其误判为信息增益；后续演进需要转向**跨时间预测互信息 / 误差衰减量（Learning Progress）**以分离真实可预测因果结构与纯环境熵。

---

## 6. 核验与复现命令

- **全套 `45` 项双 GPU 单元与数值等价测试**（本地 RTX 4060 Ti `67.94 s`，副机 RTX 5070 Ti `372.45 s`，含 NVRTC `local_spill_bytes == 0` 校验）：
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -q experiments/pulse_game/tests/test_self_evolving_graph.py experiments/pulse_game/tests/test_self_evolving_multi_action.py experiments/pulse_game/tests/test_self_evolving_consolidation.py experiments/pulse_game/tests/test_self_evolving_inquiry.py experiments/pulse_game/tests/test_unified_plastic_graph.py
  ```
- **阶段 4（NVRTC 峰值吞吐与连续多时代提速）**：
  ```powershell
  .\.venv\Scripts\python.exe -u -m experiments.pulse_game.self_evolving_graph benchmark --device cuda
  .\.venv\Scripts\python.exe -u -m experiments.pulse_game.self_evolving_graph run-multi-era --output data/self-evolving-v2-stage4/multi_era_fused.json --seeds 5101 5102 5103 5104 5105 --device cuda
  ```
- **阶段 2（通用 `A` 动作对比、离散 `A=4,8` 与 `2D` 连续反转）**：
  ```powershell
  .\.venv\Scripts\python.exe -u -m experiments.pulse_game.self_evolving_multi_action two-site-compare --output docs/evidence/self-evolving-v2/two_site_efference_compare.json --seeds 0,1,2 --device cuda
  .\.venv\Scripts\python.exe -u -m experiments.pulse_game.self_evolving_multi_action discrete-suite --action-dims 4,8 --seeds 0,1,2 --device cuda --output docs/evidence/self-evolving-v2/discrete_a4_a8.json
  .\.venv\Scripts\python.exe -u -m experiments.pulse_game.self_evolving_multi_action continuous-suite --seeds 0,1,2 --device cuda --output docs/evidence/self-evolving-v2/continuous_reversal.json
  ```
- **阶段 1B（无回放正交子空间巩固 `6` 组套件）**：
  ```powershell
  .\.venv\Scripts\python.exe -u -m experiments.pulse_game.self_evolving_consolidation run-stage1-suite --seeds 5101,5102,5103,5104,5105 --device cuda --output docs/evidence/self-evolving-v2/stage1b_consolidation_suite.json
  ```
- **阶段 3（`two-site-v1` 物种分化与 `ActiveInquiryWorld` 好奇心探究）**：
  ```powershell
  .\.venv\Scripts\python.exe -u -m experiments.pulse_game.self_evolving_inquiry two-site-speciated --seeds 4101,4102,4103,4104,4105 --device cuda --output docs/evidence/self-evolving-v2/two_site_speciated.json
  .\.venv\Scripts\python.exe -u -m experiments.pulse_game.self_evolving_inquiry active-inquiry-suite --mode delayed_xor --seeds 7101,7102,7103,7104,7105 --device cuda --output docs/evidence/self-evolving-v2/inquiry_delayed_xor.json
  .\.venv\Scripts\python.exe -u -m experiments.pulse_game.self_evolving_inquiry active-inquiry-suite --mode context_reversal --seeds 7101,7102,7103,7104,7105 --device cuda --output docs/evidence/self-evolving-v2/inquiry_context_reversal.json
  ```
