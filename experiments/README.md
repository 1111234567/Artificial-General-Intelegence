# 实验代码包索引

2026-12-01 全仓深度精简后，`experiments/` 下只保留**两套活跃、彼此无历史包袱的独立 Python 包**；早期（10 月–11 月）的 `pulse_game/`（1,067 个脚本）与 37 个历史实验目录均已完整封存至远端 Git Tag `archive/pre-v3-2026-12-01`。

| 实验包 | 核心定位与包含模块 | 证据与文档 |
|---|---|---|
| [**`genomic_agent/`**](genomic_agent/README.md) | **当前研究主线**：<br>- **极简非对称 3D 层流矢量场与 18D Speciated SHADE（`laminar-fluid-18d-v1`）**：`laminar_fluid_kernel.py`, `highres_fluid_genetics.py`, [`tests/test_highres_fluid_genetics.py`](genomic_agent/tests/test_highres_fluid_genetics.py)<br>- **无界演化高分辨率 3D 稀疏空间流场（`highres-fluid-v1`）**：`highres_fluid_kernel.py`, `highres_fluid_probe.py`, `kernel_fluid_kernel.py`, `kernel_fluid_probe.py`<br>- **零补丁三方程玩具流场证伪与真步进稠密基线（`minimal-flow-toy-v1` / `true-step-act-wb-v1`）**：`minimal_flow_toy.py`, `unified_tissue_kernel.py`, `unified_tissue_probe.py`<br>- **无读出统一空间组织与空间高斯蓝图（`spatial-readout-free-v1`）**：`readout_free_kernel.py`, `readout_free_probe.py`, `spatial_local_kernel.py`, `spatial_local_probe.py`<br>- **照妖镜 A/B 与 1 跳对称 `Q-TD` 参考底盘（`minimal-graph-v2`）**：`litmus_worlds.py`, `minimal_v2_kernel.py`, `minimal_v2_benchmark.py`<br>- **极简去生物化有向图套件（`minimal-graph-v1`）**：`minimal_cuda_kernel.py`, `minimal_ablation_study.py`, `minimal_compact_study.py`, `minimal_floor_study.py`, [`tests/test_minimal_graph.py`](genomic_agent/tests/test_minimal_graph.py)<br>- **`v3` 四方程生物 RC 重建版（待新底盘验证后重构接替）**：`v3_genome.py`, `v3_organism.py`, `v3_cuda_kernel.py`, `v3_run_experiments.py`, [`tests/test_genomic_agent_v3.py`](genomic_agent/tests/test_genomic_agent_v3.py)<br>- **`v2` 等参数主线**：`iso_genome.py`, `v2_organism.py`, `multi_scale_world.py`, `v2_evolve.py`, `v2_evaluate.py`, `v2_ablate_and_scale.py`, [`tests/test_genomic_agent_v2.py`](genomic_agent/tests/test_genomic_agent_v2.py)<br>- **`v1` 冻结原型基线**：`world.py`, `genome.py`, `organism.py`, `evolve.py`, `evaluate.py`, [`tests/test_genomic_agent.py`](genomic_agent/tests/test_genomic_agent.py) | [基因发育模块说明](genomic_agent/README.md) · [单元测试说明](genomic_agent/tests/README.md) · [laminar-fluid-18d-v1 证据报告](../docs/evidence/laminar-fluid-18d-v1/README.md) · [highres-fluid-v1 证据报告](../docs/evidence/highres-fluid-v1/README.md) · [spatial-readout-free-v1 证据报告](../docs/evidence/spatial-readout-free-v1/README.md) · [minimal-graph-v2 证据报告](../docs/evidence/minimal-graph-v2/README.md) · [minimal-graph-v1 证据报告](../docs/evidence/minimal-graph-v1/README.md) · [设计主文档](../docs/design.md) |
| [**`continual_benchmark/`**](continual_benchmark/README.md) | **跨版本外部持续学习统一基准**：已彻底解耦对历史模块的依赖，直接基于公开 MNIST / Fashion-MNIST 构建 `seq_fashion_delay`、`seq_pmnist_delay`、`seq_rotmnist` 与离线 `synthetic_seq_delay`，并提供 $2^{20}$ 精确配对置换 + Holm/BH-FDR 统计内核。<br>- 模块：`tasks.py`, `models.py`, `stats.py`, `runner.py`, [`tests/test_continual_benchmark.py`](continual_benchmark/tests/test_continual_benchmark.py) | [外标包说明](continual_benchmark/README.md) · [单元测试说明](continual_benchmark/tests/README.md) · [评测标准 v1](../docs/benchmark-standard-v1.md) · [8 臂基线报告](../docs/evidence/continual-standard-v1/README.md) |

## 常用运行命令

```powershell
# 运行全部活跃实验单测
.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q experiments/genomic_agent experiments/continual_benchmark

# 运行前沿层流与无读出统一空间组织探针（CUDA）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --preflight --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_genetics --run --device cuda --workers both --no-resume
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.highres_fluid_probe --preflight-only --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.unified_tissue_probe --preflight --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_flow_toy --verify --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.readout_free_probe --preflight --device cuda

# 运行 minimal-graph-v1 预检与全套三轮研究（CUDA）
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_ablation_study --verify --run --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_compact_study --verify --run --device cuda
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.minimal_floor_study --verify --run --device cuda

# 运行 genomic-agent-v2 完整 exp2a~exp3b 评测
.\.venv\Scripts\python.exe -B -m experiments.genomic_agent.v2_ablate_and_scale --exp all --device cuda

# 运行外部公开持续学习基准（使用已锁定超参 LOCKED_HPARAMS_V1）
.\.venv\Scripts\python.exe -B -m experiments.continual_benchmark.runner --tracks seq_fashion_delay,seq_pmnist_delay,seq_rotmnist --device cuda --output data/continual_standard_eval20.json
```
