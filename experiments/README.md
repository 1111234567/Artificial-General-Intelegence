# 实验代码包索引

2026-12-01 全仓深度精简后，`experiments/` 下只保留**两套活跃、彼此无历史包袱的独立 Python 包**；早期（10 月–11 月）的 `pulse_game/`（1,067 个脚本）与 37 个历史实验目录均已完整封存至远端 Git Tag `archive/pre-v3-2026-12-01`。

| 实验包 | 核心定位与包含模块 | 证据与文档 |
|---|---|---|
| [**`genomic_agent/`**](genomic_agent/README.md) | **当前研究主线**：压缩基因组出生发育出异构稀疏循环神经图，成年期彻底关闭反向传播并靠单迹局域可塑性演化。<br>- `v3` 无拐杖协同发育（阶段 1.5 通过：`C1+C2+C3` 已拆通，严格 `280p`）：`v3_genome.py`, `v3_organism.py`, `v3_run_experiments.py`, [`tests/test_genomic_agent_v3.py`](genomic_agent/tests/test_genomic_agent_v3.py)<br>- `v2` 等参数主线：`iso_genome.py`, `v2_organism.py`, `multi_scale_world.py`, `v2_evolve.py`, `v2_evaluate.py`, `v2_ablate_and_scale.py`, [`tests/test_genomic_agent_v2.py`](genomic_agent/tests/test_genomic_agent_v2.py)<br>- `v1` 冻结原型基线：`world.py`, `genome.py`, `organism.py`, `evolve.py`, `evaluate.py`, [`tests/test_genomic_agent.py`](genomic_agent/tests/test_genomic_agent.py) | [基因发育模块说明](genomic_agent/README.md) · [单元测试说明](genomic_agent/tests/README.md) · [v3 证据报告](../docs/evidence/genomic-agent-v3/README.md) · [v2 证据报告](../docs/evidence/genomic-agent-v2/README.md) · [设计主文档](../docs/design.md) |
| [**`continual_benchmark/`**](continual_benchmark/README.md) | **跨版本外部持续学习统一基准**：已彻底解耦对历史模块的依赖，直接基于公开 MNIST / Fashion-MNIST 构建 `seq_fashion_delay`、`seq_pmnist_delay`、`seq_rotmnist` 与离线 `synthetic_seq_delay`，并提供 $2^{20}$ 精确配对置换 + Holm/BH-FDR 统计内核。<br>- 模块：`tasks.py`, `models.py`, `stats.py`, `runner.py`, [`tests/test_continual_benchmark.py`](continual_benchmark/tests/test_continual_benchmark.py) | [外标包说明](continual_benchmark/README.md) · [单元测试说明](continual_benchmark/tests/README.md) · [评测标准 v1](../docs/benchmark-standard-v1.md) · [8 臂基线报告](../docs/evidence/continual-standard-v1/README.md) |

## 常用运行命令

```powershell
# 运行全部活跃实验单测
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent experiments/continual_benchmark

# 运行 genomic-agent-v3 阶段 1.5 完整 exp1~exp3 评测
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v3_run_experiments --exp all --device cuda

# 运行 genomic-agent-v2 完整 exp2a~exp3b 评测
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_ablate_and_scale --exp all --device cuda

# 运行外部公开持续学习基准（使用已锁定超参 LOCKED_HPARAMS_V1）
.\.venv\Scripts\python.exe -B -m experiments.continual_benchmark.runner --tracks seq_fashion_delay,seq_pmnist_delay,seq_rotmnist --device cuda --output data/continual_standard_eval20.json
```
