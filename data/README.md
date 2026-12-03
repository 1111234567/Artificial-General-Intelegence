# 本机数据索引

2026-12-01 全仓深度精简后，`data/` 仅跟踪本说明文件，工作区本机精简保留**现行主线与外部基准真正需要使用的运行资产**；此前 10 月–11 月的历史旧实验数据目录、日志与大型 `.npz` 包（共计 `1,715` 个文件、约 `934.40 MB`）已全部从当前分支清理，并完整封存于远端 Git Tag `archive/pre-v3-2026-12-01`。

## 当前工作区保留的数据资产

| 本地路径（`.gitignore` 忽略、本机留存） | 内容与数量 | 对应代码与证据 |
|---|---|---|
| `data/readout-free-probe/` | 无读出统一空间组织探针演化检查点 `readout_free_probe_ckpt.pt`（正式汇总 JSON 已 SHA-256 校验迁入证据包 [spatial-readout-free-v1](../docs/evidence/spatial-readout-free-v1/README.md)） | [spatial-readout-free-v1 证据报告](../docs/evidence/spatial-readout-free-v1/README.md) · [experiments/genomic_agent/](../experiments/genomic_agent/README.md) |
| `data/spatial-local-probe/` | Route-B 空间高斯蓝图探针演化检查点 `spatial_local_probe_ckpt.pt`（正式汇总 JSON 已迁入 [spatial-readout-free-v1](../docs/evidence/spatial-readout-free-v1/README.md)） | [spatial-readout-free-v1 证据报告](../docs/evidence/spatial-readout-free-v1/README.md) · [experiments/genomic_agent/](../experiments/genomic_agent/README.md) |
| `data/minimal-graph-v2/` | 照妖镜基准与 1 跳对称 `Q-TD` 演化检查点 `minimal_v2_benchmark_ckpt.pt`（正式汇总 JSON 已 SHA-256 校验迁入证据包 [minimal-graph-v2](../docs/evidence/minimal-graph-v2/README.md)） | [minimal-graph-v2 证据报告](../docs/evidence/minimal-graph-v2/README.md) · [experiments/genomic_agent/](../experiments/genomic_agent/README.md) |
| `data/genomic-agent-v3/nvrtc_cache/` | `minimal_cuda_kernel.py`、`minimal_v2_kernel.py`、`spatial_local_kernel.py`、`readout_free_kernel.py` 与 `v3_cuda_kernel.py` 编译生成的本机 CUDA `.cubin` 缓存（三轮极简减法正式汇总 JSON 已 SHA-256 校验迁入证据包 [minimal-graph-v1](../docs/evidence/minimal-graph-v1/README.md)） | [minimal-graph-v1 证据报告](../docs/evidence/minimal-graph-v1/README.md) · [experiments/genomic_agent/](../experiments/genomic_agent/README.md) |
| `data/genomic-agent-v3/checkpoints/` | `6` 个早先 `v3` 阶段 1.5 演化基因检查点 `.pt` 文件（对应已标作废历史版本） | [experiments/genomic_agent/](../experiments/genomic_agent/README.md) · [genomic-agent-v3 历史归档](../docs/evidence/genomic-agent-v3/README.md) |
| `data/genomic-agent-v2/checkpoints/` | `21` 个演化后的基因检查点 `.pt` 文件（覆盖 `exp1a / exp1b / exp2a / exp2c / exp3a` 各规模与对照臂） | [experiments/genomic_agent/](../experiments/genomic_agent/README.md) · [genomic-agent-v2 证据报告](../docs/evidence/genomic-agent-v2/README.md) |
| `data/standard-cl/` | `11` 个外部公开基准缓存文件：MNIST 与 Fashion-MNIST 原始 `.gz` IDX 文件（8 个）及早期静默基线参考 JSON（3 个，共约 `40.69 MB`） | [experiments/continual_benchmark/](../experiments/continual_benchmark/README.md) · [continual-standard-v1 证据报告](../docs/evidence/continual-standard-v1/README.md) |
| `data/ssh/desk-t3c3gmf-known-hosts` | 局域网双机调度 SSH `known_hosts` 指纹文件（从原历史目录平迁并经 SHA-256 校验，专供 `scripts/scheduler/remote_ssh.py` 默认读取） | [scripts/README.md](../scripts/README.md) |

## 使用约定

- 跑新实验时统一将临时运行日志、`.pt` 权重和 `.ckpt.jsonl` 断点写入 `data/<run>/`，**不要**放进 `docs/evidence/<run>/`。
- 只有经过严格盲测和 `audit_flags` 核验的正式结果摘要 JSON 与 Markdown 报告，才归档提交到 [docs/evidence/](../docs/evidence/README.md)。
