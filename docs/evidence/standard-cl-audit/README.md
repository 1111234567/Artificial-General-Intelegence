# 外部标准持续学习基准横向对比（`OWM / GPM / EWC / Adam / agi_orth_subspace`）

为确定本仓库无回放正交子空间巩固算子（`agi_orth_subspace`）在文献中的客观位置，[standard_cl_benchmark.py](../../../experiments/pulse_game/standard_cl_benchmark.py) 在**非本仓库自建**的两个标准公开图像持续学习基准上，使用完全相同的 MLP 骨干网络、零样本回放、同 Adam 正交保护步长封装、独立开发种子（`seed=100`）调优后冻结超参，对 `6` 种方法完成 `n=5` 独立随机种子（`101–105`）横向测评（报告均值 ± 95% Student-t 置信区间与配对精确符号置换检验，详细逐种子与完整转移矩阵见 [standard_cl_suite.json](standard_cl_suite.json)）。

---

## 1. 实验协议与公平性对齐

- **统一骨干与训练预算**：`784 → 256 (ReLU) → 256 (ReLU)` + 输出头，小批大小 `256`，基线学习率固定 `lr = 1e-3`，零历史样本回放。
  - **基准 A — `Permuted-MNIST`（10-Task Domain-IL）**：共享 10 类输出头，每任务 1 组固定随机像素置换，每任务 `3` epochs（共 30 epochs）。
  - **基准 B — `Split-FashionMNIST`（5-Task Task-IL）**：`5` 个二分类任务 `(0,1)..(8,9)` 配 `5` 个独立任务输出头，仅对共享主干层施加防遗忘保护，每任务 `4` epochs。
- **公平性对齐细节**：初版评测中发现若仅在 `pre-Adam` 对梯度施加 OWM/GPM 投影，Adam 自适应分母 $\sqrt{v}$ 会重新破坏正交补约束；正式版本通过 `_apply_projected_adam` 对 `owm`、`gpm`、`agi_orth_subspace` 与 `agi_orth_local_dfa` 四组施加**完全相同的 pre-Adam + post-Adam 增广仿射 `[act; 1]` 重投影**，并给出同等宽度的独立 `dev` 调参网格（`seed=100`）。

---

## 2. `Permuted-MNIST 10-Task` 实测结果（`n=5` 独立种子 `101–105`）

| 方法 | `dev` 冻结超参 | 末代全任务均值 `ACC` | 后向遗忘 `BWT` | 最差历史任务 `MIN_ACC` | 末任务 `LAST_ACC` | 对比 `agi_orth_subspace` `ACC` 差（`p_exact`） |
|---|---|---:|---:|---:|---:|---|
| `owm`（Zeng et al. 2019） | `alpha_owm = 0.2` | **`96.11% ± 0.08%`** | `-1.11% ± 0.11%` | `92.88% ± 0.54%` | **`96.79% ± 0.16%`** | `+0.08 ± 0.09 pp` (`0.0625`) |
| **`agi_orth_subspace`（本仓特征值封顶版）** | `beta = 20, max_eig = 4.0` | `96.03% ± 0.09%` | **`-0.54% ± 0.05%`** | **`95.07% ± 0.28%`** | `95.45% ± 0.39%` | 基准 |
| `agi_orth_local_dfa`（无反传直接反馈对齐） | `beta = 20, max_eig = 4.0` | `93.82% ± 0.17%` | `-0.92% ± 0.13%` | `92.72% ± 0.45%` | `93.10% ± 0.16%` | `-2.21 ± 0.25 pp` (`0.0625`) |
| `gpm`（Saha et al. 2021） | `eps_th = 0.95` | `93.11% ± 0.29%` | `-4.55% ± 0.26%` | `85.49% ± 1.03%` | `96.84% ± 0.16%` | `-2.92 ± 0.34 pp` (`0.0625`) |
| `ewc`（Kirkpatrick et al. 2017） | `lambda_ewc = 5000` | `90.94% ± 1.17%` | `-5.00% ± 1.21%` | `77.51% ± 5.02%` | `92.97% ± 0.37%` | `-5.09 ± 1.16 pp` (`0.0625`) |
| `adam_naive` | `lr = 1e-3` | `48.63% ± 2.75%` | `-53.91% ± 3.10%` | `15.10% ± 5.08%` | `97.04% ± 0.19%` | `-47.40 ± 2.75 pp` (`0.0625`) |

---

## 3. `Split-FashionMNIST 5-Task` 实测结果（`n=5` 独立种子 `101–105`）

| 方法 | `dev` 冻结超参 | 末代全任务均值 `ACC` | 后向遗忘 `BWT` | 最差历史任务 `MIN_ACC` | 末任务 `LAST_ACC` | 对比 `agi_orth_subspace` `ACC` 差（`p_exact`） |
|---|---|---:|---:|---:|---:|---|
| `owm` | `alpha_owm = 0.2` | **`99.06% ± 0.10%`** | `-0.08% ± 0.11%` | `96.96% ± 0.25%` | `99.76% ± 0.05%` | `+0.05 ± 0.06 pp` (`0.125`) |
| `gpm` | `eps_th = 0.95` | `99.04% ± 0.10%` | `-0.13% ± 0.14%` | **`96.98% ± 0.36%`** | **`99.79% ± 0.03%`** | `+0.03 ± 0.07 pp` (`0.4375`) |
| **`agi_orth_subspace`（本仓）** | `beta = 20, max_eig = 4.0` | `99.02% ± 0.10%` | **`-0.03% ± 0.07%`** | `96.68% ± 0.40%` | `99.68% ± 0.11%` | 基准 |
| `agi_orth_local_dfa`（无反传 DFA） | `beta = 20, max_eig = 4.0` | `98.21% ± 0.19%` | `-0.23% ± 0.14%` | `94.87% ± 0.67%` | `99.20% ± 0.35%` | `-0.80 ± 0.17 pp` (`0.0625`) |
| `adam_naive` | `lr = 1e-3` | `86.32% ± 6.40%` | `-15.95% ± 7.92%` | `56.03% ± 15.57%` | `99.77% ± 0.03%` | `-12.70 ± 6.39 pp` (`0.0625`) |
| `ewc` | `lambda_ewc = 200` | `84.89% ± 4.80%` | `-17.76% ± 5.93%` | `52.93% ± 5.23%` | `99.79% ± 0.03%` | `-14.13 ± 4.80 pp` (`0.0625`) |

---

## 4. 文献定位与客观判断

1. **算法本质属 OWM 同源正则化家族**：在标准外部基准与等价优化步封装下，`agi_orth_subspace` 与标准 OWM 的均值表现属于同一梯队——在 `Split-FashionMNIST` 上与 OWM、GPM 基本持平（差距 `< 0.05 pp`）；在 `Permuted-MNIST` 上整体 `ACC` 接近满血 OWM（`96.03%` vs `96.11%`），并超出 GPM（`93.11%`）与 EWC（`90.94%`）。
2. **对称特征值封顶的真实稳定性—可塑性权衡**：在 `Permuted-MNIST` 上，`agi_orth_subspace` 通过 `_cap_sym_eigs(..., max_eig=4.0)` 防止协方差奇异值跨任务无限累加，使后向遗忘 `BWT`（`-0.54%`）显著低于 OWM（`-1.11%`，配对差 `-0.56 ± 0.09 pp`）、最差历史任务保持 `MIN_ACC` 提升 `+2.19 ± 0.30 pp`（`95.07%` vs `92.88%`），但以末任务可塑性 `LAST_ACC` 微降 `-1.33 ± 0.25 pp` 为代价（`95.45%` vs `96.79%`）。
3. **无反传局部学习的现实落差与后续扩展**：用随机固定反馈矩阵（DFA）替代端到端反向传播时，`agi_orth_local_dfa` 虽不经历崩溃且在两个基准均优于 `EWC / Adam`，但仍稳定落后端到端反传 `2.21 pp`（Permuted-MNIST）与 `0.80 pp`（Split-FashionMNIST）。注：当 `n=5` 时全枚举双侧符号置换检验最小可达精确 p 值为 $2 / 2^5 = 0.0625$；多头 `Split-FashionMNIST` 处于 ~99% 饱和区间。`n=10` 全 7 方法（含无反传 Akrout 权重镜像 `agi_orth_local_wm` 与单头非饱和 `Split-FashionMNIST Domain-IL`）扩展对比见 [v5 外标 CL 扩展对比](../self-evolving-v5/README.md#支柱-v5-3外部标准-cl-无反传前向镜像-agi_orth_local_wm)。

---

## 5. 复现命令

```powershell
# 运行全套外部标准对比（自动缓存数据集于 data/standard-cl/ 并按 seed=100 调参冻结后评测 5 种子）
.\.venv\Scripts\python.exe -B -m experiments.pulse_game.standard_cl_benchmark --benchmarks permuted_mnist,split_fashion --seeds 101,102,103,104,105 --dev-tune --device cuda --output data/standard-cl/standard_cl_suite.json

# 离线单元测试（不依赖网络，验证投影数学与 R 矩阵算子）
.\.venv\Scripts\python.exe -B -m pytest -q experiments/pulse_game/tests/test_standard_cl_benchmark.py
```
