<a id="continual-benchmark-包说明"></a>
# `experiments/continual_benchmark` — 外部持续学习统一基准包

本目录实现跨版本不变的外部公开数据集持续学习评测套件与统计内核（完整规范见 [continual-standard-v1 标准](../../docs/benchmark-standard-v1.md)；锁定 8 臂 `480` 次基线见 [continual-standard-v1 证据报告](../../docs/evidence/continual-standard-v1/README.md)，`v6` 新增第 9 臂 `local_pou_dendrite` 的 `540` 次同台汇总见 [self-evolving-v6 证据报告](../../docs/evidence/self-evolving-v6/README.md#第二部分continual-standard-v1-外部三轨-9-臂-540-次同台汇总)）。

## 1. 模块组成

| 文件 | 核心职责 |
|---|---|
| [tasks.py](tasks.py) | 基于本地缓存 MNIST / Fashion-MNIST IDX 数据构建三条无 `task_id`、单共享头 Domain-IL 序列轨道（`seq_fashion_delay`, `seq_pmnist_delay`, `seq_rotmnist`）及轻量化 CPU 单测轨道（`synthetic_seq_delay`），统一按 `N_tr=2,500 / N_te=1,000` 均衡分层采样。 |
| [models.py](models.py) | 定义 `N=64 (4×16)` 双隔室模块化持续学习有机体及同构可微封装 `DualCompartmentBPTTModel`；包含批量预投射前馈 + 循环内原地 $O(1)$-in-$T$ 对角资格迹滚动 `jit_local_rollout_train`、联结读出扩展 `pou_conj_rollout_train` / `pou_conj_eval_rollout`、零迹推理 `jit_local_eval_rollout`、全轨迹协方差收集 `local_eval_with_traj` / `pou_eval_with_traj`、Akrout 权重镜像探针 `akrout_weight_mirror_probe` 及子空间正交投影构建 `build_orth_projectors` / `build_hier_orth_projectors`（FP64 `_cap_eigs_f64`）。 |
| [stats.py](stats.py) | `continual-stats-v1` 统计引擎：定义 `DEV_SEEDS_V1 (1901..1905)` 与 `EVAL_SEEDS_V1 (2001..2020)`、$2^{20}$ 向量化精确配对符号置换检验 `exact_paired_sign_perm_pvalue`、确定性 4,000 次百分位 Bootstrap 95% CI、配对 Cohen's $d_z$、Holm-Bonferroni 校正、BH-FDR 校正及自动反夸大标记 `audit_flags`。 |
| [runner.py](runner.py) | 统一 9 臂训练/评测循环 `run_benchmark_arm`、`m=5` 等预算网格校准 `calibrate_dev_track`、已锁定超参字典 `LOCKED_HPARAMS_V1`（含 `local_pou_dendrite` 三轨锁定超参 `β_orth=75.0 / 6.0 / 24.0`）与 CLI 入口。 |
| [tests/test_continual_benchmark.py](tests/test_continual_benchmark.py) | 6 项离线单测：精确 $2^{20}$ 置换下限与 Holm/BH 单调性、`audit_flags` 触发、开发/评测种子物理隔离、`monkeypatch(Tensor.backward)` 零反传证明（覆盖全部 5 个 `local_*` 臂）、双隔室算子等价性（`< 1e-5`）、同步感官-动作双置换等变（`< 1e-5`）及端到端合成序列遗忘分离检查。 |

---

## 2. 动力学、在线资格迹及与精确 BPTT 的口径边界

1. **统一前向动力学（局部组与 BPTT 组 100% 同构）**：
   - 感官与阶段编码经固定稀疏投影进入 `M=192` 皮层特征：`m_t = ReLU(W_rf [x_t; phase_t] + b_rf)`。
   - `4×16=64` 胞体隔室由局部块内循环 `W_loc`、跨块桥接 `W_cross[:, idx_cross]` 与顶树突偏置保持信号共同驱动：`h_t = (1 - τ_h) ⊙ h_{t-1} + τ_h ⊙ tanh(W_loc h_{t-1} + W_cross h_{t-1}[idx_cross] + U_h m_t + b_h + 0.90 · d_{t-1})`。
   - 顶树突隔室受当前输入向量模长显著性门控：`g_t = 0.22 · σ(14 · (||x_t||_2 / √P - 0.18))`，`d_t = 0.97(1 - g_t) d_{t-1} + g_t tanh(U_d m_t + b_d)`。
   - 所有样本序列结束后由单一共享线性头 `[h_T; d_T] → logits` 输出动作或类别预测。

2. **局部学习规则的精确范围与文献边界（遵循 [文献对比边界](../../docs/reference.md#在线学习与信用分配)）**：
   - `local_*` 五组全程运行于 `torch.no_grad()`，在时间步内原地更新**对角自衰减前向资格迹** `e_uh, e_ud, e_bh, e_bd, e_wloc, e_wcross`（其中胞体衰减系数 `(1 - τ_h) + φ'_t ⊙ diag(W_loc)` 仅包含自身自连接导数）。
   - 该局部规则**忽略跨神经元时间伴随 Jacobian 与树突到胞体的跨隔室伴随传回项**，属于严格局部在线近似，不等价于脉冲 `e-prop` 或精确时间反传（BPTT）。
   - 读出层回传误差投影 `fb = err @ B_wm^T` 分别考察 Akrout et al. (2019) 零均值前向输出差分权重镜像（`local_wm_*`）与固定随机 DFA（`local_dfa_dendrite`）；第 9 臂 `local_pou_dendrite` 在零额外参数下将读出改为联结交互 `[h_T; d_T + α(h_T ⊙ d_T)]`（`α=0.55`），并用 `0.70 B_wm + 0.55 P_z[:-1,:-1] B_null` 与层级隐层软化正交 `build_hier_orth_projectors`（`β_m = max(1.5, 0.40 β_orth)`）改进梯度流与可塑性；对照臂 `bptt_*` 组则直接在相同前向图上计算精确反传梯度。

3. **全轨迹协方差子空间保护（`build_orth_projectors` / `build_hier_orth_projectors`）**：
   - 针对带噪声延迟或跨步循环结构，每个任务结束时调用 `local_eval_with_traj` / `pou_eval_with_traj` 收集完整时间步 `t = 1..T` 的隐藏状态轨迹 `h_traj`（而非仅用延迟清零后的单一末态 `h_T`），与刺激期皮层特征 `m_stim` 及读出增广特征 `[z_T; 1]` 一起累积特征值上限截断（`max_eig=4.0`）协方差，分别构造特征投影 `P_m`、块内矩阵 `P_loc`、跨块稀疏邻域 `P_cross` 与读出投影 `P_z`。

---

## 3. 运行测试与复现

```shell
# 1. 运行本模块全部 6 项离线单测（约 11–17 s，含零反传、统计精确性与双置换等变）
.\.venv\Scripts\python.exe -B -m pytest -q experiments/continual_benchmark/tests/test_continual_benchmark.py

# 2. 直接使用已锁定超参（LOCKED_HPARAMS_V1）在本机 GPU 复现 n=20 留出集（9 臂 540 次）
.\.venv\Scripts\python.exe -B -m experiments.continual_benchmark.runner --tracks seq_fashion_delay,seq_pmnist_delay,seq_rotmnist --device cuda --output data/self-evolving-v6/continual_standard_v1_9arms_eval20.json

# 3. 单独标定并评测第 9 臂 local_pou_dendrite（m=5 开发标定 + n=20 留出评测共 60 次）
.\.venv\Scripts\python.exe -B -m experiments.continual_benchmark.runner --tracks seq_fashion_delay,seq_pmnist_delay,seq_rotmnist --arms local_pou_dendrite --calibrate-dev --device cuda --output data/self-evolving-v6/local_pou_dendrite_raw_20seed.json
```
