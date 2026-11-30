<a id="跨版本持续学习评测标准-v1"></a>
# 跨版本持续学习基准与统计标准（`continual-standard-v1`）

**定位与目标**：从本规范起，所有持续学习架构或局部可塑性改动，除在各自专项任务中做机制验证外，**必须在同一套冻结、基于外部公开数据集且统一统计口径的跨版本基准上横向报告**，不再以随版本新造的封闭微世界作为主结论依据。本文件正式冻结 `continual-standard-v1` 的任务构建、架构公平约束、开发/留出种子隔离、单一主指标、多重比较校正及反夸大披露规则。

---

## 1. 跨版本固定基准清单

`continual-standard-v1` 由三条**单共享头（Domain-IL）、无 `task_id` 输入、零样本回放**的外部公开序列轨道，配合两套既有冻结基线组成：

| 轨道 / 基准 | 数据来源与结构 | 每任务样本（均衡分层） | 单对比组序列预算 | 核心考察能力 | 代码与文档 |
|---|---|---|---|---|---|
| `seq_fashion_delay` | Fashion-MNIST 5 组二分类对（0/1, 2/3, …, 8/9），`14×56` 行扫描 + `6` 拍白噪声延迟（`σ=0.12`, 共 `20` 拍） | 训练 `2,500`（`1,250/类`），测试 `1,000`（`500/类`） | `6 epochs × 5 batches/ep = 30` 步，`batch_size=500` | 低维跨类别二分类遗忘抑制 + 延迟保持 + 突发噪声抗扰 | [tasks.py](../experiments/continual_benchmark/tasks.py) |
| `seq_pmnist_delay` | Permuted-MNIST 5 任务 10 分类（`T0` 恒等，`T1..T4` 独立像素置换），`14×56` + `6` 拍延迟噪声（共 `20` 拍） | 训练 `2,500`（`250/类`），测试 `1,000`（`100/类`） | `6 epochs × 5 batches/ep = 30` 步，`batch_size=500` | 高干扰 10 类随机置换下的顶树突长程记忆保持与子空间隔离 | [tasks.py](../experiments/continual_benchmark/tasks.py) |
| `seq_rotmnist` | Rotated-MNIST 5 域 10 分类（`0°, 25°, 50°, 75°, 100°` 连续旋转），`14×56` 扫描，`delay=0` | 训练 `2,500`（`250/类`），测试 `1,000`（`100/类`） | `6 epochs × 5 batches/ep = 30` 步，`batch_size=500` | 几何流形渐进偏移下的可塑性-稳定性权衡与前向/后向迁移 | [tasks.py](../experiments/continual_benchmark/tasks.py) |
| **既有静态对比与闭环历史基线** | `Permuted-MNIST 10T`、`Split-Fashion Domain-IL/Task-IL`（`784→256→256` MLP）；两地点闭环 `two-site-v1` | — | 按对应冻结协议独立运行 | 静态 MLP 大网络对比参照；既有闭环历史不变锚点 | [外标 CL 审计](evidence/standard-cl-audit/README.md) · [two-site-v1](two-site-v1.md) |

---

## 2. 等架构与等预算公平对比协议

在 `continual-standard-v1` 的全部 3 条新轨道上，所有 8 个对比臂**共享完全一致的统一网络与前向动力学**（`DualCompartmentBPTTModel` 与无反传 `jit_local_eval_rollout` 的前向 logits 数值等价误差 `< 1e-5`）：

- **共享拓扑与参数规模**：固定稀疏随机感官拓展 `W_rf ∈ ℝ^{192×(56+14)}`（含 `14` 拍相位编码 `phase_bank`），`N=64 (4×16)` 模块化泄漏胞体（`W_loc, W_cross, U_h, b_h, τ_h ∈ [0.32, 0.72]`）、显著性门控慢顶树突隔室（`U_d, b_d`, `τ_d=0.03`, `κ_d=0.90`）与单一共享分类头（`W_out, b_out`）。Fashion 二分类总可训练参数 **`26,498`**；MNIST 10 分类总可训练参数 **`27,530`**。
- **8 个标准对比臂**：
  1. `local_wm_dendrite`（主测局部有机体）：在线 $O(1)$-in-$T$ 对角前向资格迹 + Akrout 2019 零均值微扰权重镜像（`B_wm`）+ 全轨迹协方差特征值截断正交投影（`P_m, P_loc, P_cross, P_z`, `max_eig=4.0`）。
  2. `local_wm_soma_only`（因果消融 1 — 去树突）：关闭顶树突门控路径与慢状态输出，仅保留胞体与读出权重镜像 + 正交投影。
  3. `local_wm_no_orth`（因果消融 2 — 去正交子空间）：保留顶树突与权重镜像，移除跨任务正交投影约束。
  4. `local_dfa_dendrite`（反馈机制对照）：保留顶树突、对角迹与正交投影，将 `B_wm` 替换为固定随机投影（Direct Feedback Alignment）。
  5. `bptt_adam_naive`（纯反传无约束下界）：对完全同构网络运行精确 BPTT + Adam。
  6. `bptt_ewc`（经典参数正则对照）：精确 BPTT + 任务末在线 Fisher 信息矩阵二次惩罚。
  7. `bptt_owm`（经典外标 OWM 移植版）：精确 BPTT + 无截断逆协方差正交权重修改投影（`max_eig=None`）。
  8. `bptt_agi_orth`（全反传天际线参考）：精确 BPTT + 与 `local_wm_dendrite` 完全同构的特征值截断全轨迹正交投影。

> [!IMPORTANT]
> **等调参宽度原则**：无额外正则项的 `local_wm_no_orth` 与 `bptt_adam_naive` 固定使用基准学习率 `lr=7.0e-3`；其余 6 个含稳定性系数（`β_orth ∈ {3.0, 18.0, 60.0}`、`λ_EWC ∈ {200, 1500, 8000}`、`α_OWM ∈ {0.015, 0.06, 0.25}`）的方法均在独立开发集上执行严格 **3 点网格校准**，严禁单方面微调主模型或泄露测试种子。

---

## 3. 种子隔离与统计检验标准（`continual-stats-v1`）

本标准在 [stats.py](../experiments/continual_benchmark/stats.py) 中固化为单一可复用的统计内核，后续版本的报告必须直接输出并保留其字段：

1. **开发/留出种子严格物理隔离**：
   - 开发标定种子：`DEV_SEEDS_V1 = (1901, 1902, 1903, 1904, 1905)`（`m = 5`，仅用于确定每个对比臂在各轨道的锁定超参 `LOCKED_HPARAMS_V1`）。
   - 正式留出评测种子：`EVAL_SEEDS_V1 = (2001, ..., 2020)`（`n = 20`；单轨道 8 臂共 `160` 次，全套 3 轨道共 `480` 次正式评估运行）。主运行器禁止 `eval_seeds` 与 `DEV_SEEDS_V1` 出现任何交集。
2. **唯一预设主指标（Primary Endpoint）**：
   - 每条轨道唯一主指标固定为 **`ACC`**（序列全部分阶段训练完成后在全部 5 个任务测试集上的最终平均准确率）。
3. **探索性次要指标（Secondary / Diagnostic Metrics）**：
   - **`BWT`**：后向迁移均值 $\frac{1}{K-1}\sum_{k=1}^{K-1}(R_{K,k} - R_{k,k})$。
   - **`MIN_ACC`**：第 $K$ 阶段结束时全部 5 个任务中的最差单项保持准确率。
   - **`DIAG_ACC`**：刚学完每个任务时的即时准确率均值 $\frac{1}{K}\sum_{k=1}^{K} R_{k,k}$（度量单任务学习可塑性）。
   - **`FWT`**：新任务尚未训练前的零样本前向迁移均值（$t=1..4$）。
   - **`EARLY_ACC`**：新任务开始训练前 5 个 batch 内的在线即时准确率均值（度量早期适应速度，不单独作为正迁移主依据）。
   - **`OOD_D12_ACC`**：存在延迟的轨道（`seq_fashion_delay`, `seq_pmnist_delay`）在序列结束时将噪声延迟加倍外推至 `delay_ticks=12` 的保持准确率。
4. **统计推断与双重多重比较校正**：
   - **检验量**：同种子配对双侧精确符号置换检验（`exact_paired_sign_perm_pvalue`）。在 $n=20$ 下通过向量化遍历全 $2^{20} = 1,048,576$ 种符号翻转排列（零随机近似），将 $p$ 值下限从原先 $n=10$ 的 $2/2^{10}=0.00195$ 压低三个数量级至 **$2/2^{20} \approx 1.91\times 10^{-6}$**。
   - **区间与效应量**：同时报告 **4,000 次固定种子百分位 Bootstrap 95% 置信区间**（含均差 CI）与 **配对 Cohen's $d_z = \bar{\Delta} / s_{\Delta,\text{ddof}=1}$**。
   - **多重校正**：针对主指标 `ACC` 跨 7 个非基线臂执行 **Holm-Bonferroni FWER 校正**（输出 `p_holm_primary`）；针对同轨道全部 $7 \times 8 = 56$ 组“臂 ×（指标与耗时）”对照计算 **Benjamini-Hochberg FDR 校正**（输出 `q_bh_track`）。

---

## 4. 对称性验证分工与反夸大自动审计准则

1. **双置换对称性归入离线单测门禁**：环境端口与动作双置换（`S_P × S_A`）在按构造置换权重后数学恒等，不作为经验发现写进实验榜单，而是由 [test_continual_benchmark.py](../experiments/continual_benchmark/tests/test_continual_benchmark.py) 在 CI 中强制验证代数精度（`< 1e-5`）及全局部组 `Tensor.backward()` 零调用。
2. **强制披露 `audit_flags` 准则**：`summarize_track_runs(...)` 自动计算并导出两类审查标记，任何基于本标准生成的文档摘要必须在开头如实陈述结果：
   - `ablation_beats_primary`：列出所有主指标 `ACC` 显著优于完整组 `local_wm_dendrite`（差值 `> 0` 且 `p_holm_primary < 0.05`）的消融/简化组（如树突或重量镜像反而受损）。
   - `plasticity_stability_tradeoff`：当完整组相对 `local_wm_no_orth` 显著改善遗忘（`BWT` 差值 `< 0` 且 `q_bh_track < 0.05`），却伴随单任务即时塑料性显著跌落（`DIAG_ACC` 显著低于 `no_orth`, `q_bh_track < 0.05`）时自动置为 `true`。
   - 此外，必须正面列出完整局部组相对等架构反传天际线 `bptt_agi_orth` 的统计差值与检验显著性，不得只报局部消融胜出而回避与精确 BPTT 的真实差距。
