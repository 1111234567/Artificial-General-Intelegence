# 本机数据索引

2026-12-01 全仓深度精简后，`data/` 仅跟踪本说明文件，工作区本机精简保留**现行主线与外部基准真正需要使用的运行资产**；此前 10 月–11 月的历史旧实验数据目录、日志与大型 `.npz` 包（共计 `1,715` 个文件、约 `934.40 MB`）已全部从当前分支清理，并完整封存于远端 Git Tag `archive/pre-v3-2026-12-01`。

## 当前工作区保留的数据资产

| 本地路径（`.gitignore` 忽略、本机留存） | 内容与数量 | 对应代码与证据 |
|---|---|---|
| `data/highres-fluid-genetics/` | 18D 非对称 3D 层流 SHADE 双卡协同增量断点 `highres_laminar3d_genetics_20seed.ckpt.jsonl`（正式双世界汇总 JSON 已通过 SHA-256 校验晋级 [laminar-fluid-18d-v1](../docs/evidence/laminar-fluid-18d-v1/README.md)） | [laminar-fluid-18d-v1 证据报告](../docs/evidence/laminar-fluid-18d-v1/README.md) · [experiments/genomic_agent/](../experiments/genomic_agent/README.md) |
| `data/highres-fluid-probe/` | 高分辨率无界 3D/2D 流场演化断点 `highres_fluid_unbounded_s_long_ckpt.pt`（合并后的双世界正式 JSON 已 SHA-256 校验晋级 [highres-fluid-v1](../docs/evidence/highres-fluid-v1/README.md)） | [highres-fluid-v1 证据报告](../docs/evidence/highres-fluid-v1/README.md) · [experiments/genomic_agent/](../experiments/genomic_agent/README.md) |
| `data/kernel-fluid-probe/` | Stage-1 固定浅深 `D=8` 核流体 7 臂对照断点 `kernel_fluid_7arm_ckpt.pt`（前导原型记录于 `highres-fluid-v1` 附录） | [highres-fluid-v1 附录](../docs/evidence/highres-fluid-v1/README.md#附录stage-1-前导固定深度原型kernel_fluid_kernelpy--kernel_fluid_probepy) · [experiments/genomic_agent/](../experiments/genomic_agent/README.md) |
| `data/unified-tissue-probe/` | 真步进稠密有向图 `4` 个 `.pt` 检查点及 `3` 份前序探索快照 JSON（定型版 `true_step_act_wb_20seed.json` 已 SHA-256 校验晋级 [true-step-act-wb-v1](../docs/evidence/true-step-act-wb-v1/README.md)） | [true-step-act-wb-v1 证据报告](../docs/evidence/true-step-act-wb-v1/README.md) · [experiments/genomic_agent/](../experiments/genomic_agent/README.md) |
| `data/minimal-flow-toy/` | 零补丁三方程玩具流场默认本地输出路径（正式结果 JSON 已 SHA-256 校验晋级 [minimal-flow-toy-v1](../docs/evidence/minimal-flow-toy-v1/README.md)） | [minimal-flow-toy-v1 证据报告](../docs/evidence/minimal-flow-toy-v1/README.md) · [experiments/genomic_agent/](../experiments/genomic_agent/README.md) |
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
