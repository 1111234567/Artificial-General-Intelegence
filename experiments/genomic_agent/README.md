# `experiments/genomic_agent` (`genomic-agent-v1`)

基因发育异构体原型包：用压缩基因组（约 674 个参数）发育出具有多种时间常数与可塑性规律的异构神经群体，在不断电、不重置状态、无阶段边界提示的连续因果世界中进行主动试探与在线自修改。

## 模块结构

- `world.py`：`CompositionalCausalWorld`（4 段连续时间流：初始机制 → 未见组合变体 → 符号反转变体 → 突袭回访早期机制；支持试探动作改变下一拍物理特征与 `permute_ports` / `permute_actions` 双置换）。
- `genome.py`：`DevelopmentalGenome`（$K=6$ 细胞原型与 $K \times K$ 类间连接/可塑性规则，严禁直接编码 $N \times N$ 任务连接；每次出生按全新 `birth_seed` 重抽稀疏图与初始连接）及 `extract_cell_type_anatomy`。
- `organism.py`：细胞物理时间常数 $\tau \in (0.03, 0.92)$、E/I 极性与稀疏侧向竞争、下一拍感官预测 $\hat{x}_{t+1}$ 与预测落差驱动的全网 2D 调质广播 $m_t$、局部无反传改写（含冻结可塑性与固定超参三因子基线 `HandcraftedLocalOrganism`）。
- `evolve.py`：仅在开发世界种子（`5101..5105`）运行的混合胚胎训练（截断时间反传 Meta-TBPTT + 种群结构/类型比例进化 NES）。
- `evaluate.py`：在隔离留出种子（`5201..5220`，`n=20`）上全程 `torch.no_grad()` 的五臂对照与对称/阴性检验，调用 `experiments.continual_benchmark.stats` 输出精确配对置换 `p_exact`、Holm-Bonferroni、BH-FDR、Bootstrap CI 与 `audit_flags`，并保存至 `docs/evidence/genomic-agent-v1/genomic_agent_v1_20seed.json`。
- `tests/test_genomic_agent.py`：CPU 离线单元测试。

## 运行命令

```powershell
# 运行本包单元测试
.\.venv\Scripts\python.exe -B -m pytest -q experiments/genomic_agent/tests/test_genomic_agent.py

# 运行训练与 n=20 盲测（CUDA 或 CPU）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.evaluate --device cuda
```
