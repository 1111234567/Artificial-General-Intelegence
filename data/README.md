# 本机数据索引

`data/` 保存 Git 追踪或文档引用的原始运行结果、检查点、恢复材料及发布包。公开材料包括[晨间 CPU 分发材料](pulse-game/morning-20261119/README.md)、[自编辑回执](edit-receipt-20261119/run.json)、[一次反馈回访](revisit-choice-20261119/run.json)和[局部迹训练](local-trace-20261119/local/run.json)的检查点与评估记录，以及历史报告引用的研究资料。大型逐世界数据使用 Git LFS。本机已先后于 `2026-11-28`（清理 10 月–11 月中旬未入 Git 的历史中间目录，释放约 `666 GB`）及 `2026-11-30`（清理已正式归档至 `docs/evidence/` 的 `continual-standard-v1`、`dual-gpu-bench`、`self-evolving-v2 ~ v6` 共 `18` 个未跟踪临时跑批目录 `74` 个文件，释放 `5,342,343` 字节 / `5.34 MB`）完成冗余瘦身；现完整保留全部 Git 追踪材料、文档直链目录、两地点基准 `v1`、同质图 `v1` 检查点、外部公开 IDX 缓存 `data/standard-cl/`、文献参考与日志校验清单。按研究问题查报告与证据，见[研究证据索引](../docs/evidence/README.md)；运行与恢复入口见[实验代码索引](../experiments/README.md)。

## 研究档案与分发

[两地点闭环数据集 v1](../docs/two-site-v1.md)固定了训练、验证和长程冲突拓展三个分区。本机数据入口是 `data/two-site-v1/manifest.json`，移交另一个环境可直接使用[含分片和 NumPy 示例的完整压缩包](../docs/evidence/two-site-v1/two-site-v1.zip)。

| 目的 | 本机入口 | 关联说明 |
|---|---|---|
| 查基因发育 `genomic-agent-v1 / v2` 原始检查点与汇总 | 本机保留 `data/genomic-agent-v2/checkpoints/`（`21` 个 `.pt` 发育基因检查点；已等 SHA-256 核验清理 8 份重复及早期试验 JSON，释放 `~2.47 MB`） | 7 份正式盲测 JSON 与总报告均归档于 [docs/evidence/genomic-agent-v2/](../docs/evidence/genomic-agent-v2/README.md)；首轮原型见 [docs/evidence/genomic-agent-v1/](../docs/evidence/genomic-agent-v1/README.md) |
| 查外部公开数据集原始 IDX 缓存与 `continual-standard-v1` / `v6` 正式结果 | 本机保留原始缓存 `data/standard-cl/`（原始 MNIST / Fashion-MNIST IDX） | `continual-standard-v1`（`480` 次基线）与 `self-evolving-v6`（`A=8` `320` 次 + 外标 9 臂 `540` 次）正式汇总均归档于 [docs/evidence/continual-standard-v1/](../docs/evidence/continual-standard-v1/README.md) 与 [docs/evidence/self-evolving-v6/](../docs/evidence/self-evolving-v6/README.md) |
| 查同质可塑图与自主演化的检查点及证据边界 | 本机保留 [unified-plastic-v1/](unified-plastic-v1/) 检查点（`v2~v6` 临时跑批中间文件已随正式归档后清理） | 正式汇总、速度基准与逐组诊断 JSON 均保存在 `docs/evidence/` 对应目录：[v1](../docs/evidence/unified-plastic-v1/README.md) · [v2](../docs/evidence/unified-plastic-v2/README.md) · [v3](../docs/evidence/unified-plastic-v3/README.md) · [self-evolving-v1 ~ v6](../docs/evidence/README.md) |
| 找某条研究线的逐种子数据和原始存档 | `data/<研究名>/<运行版本>/`，具体路径见证据索引 | 先看报告的指标口径，再核对对应协议、逐种子结果和来源 SHA。[研究证据索引](../docs/evidence/README.md) |
| 查共享图、私有符号或局部学习规则 | [undirected/](undirected/) | 首轮共享图为 `main-v1/`。后续运行按起始日期与实验命名。[共享图结果](../docs/undirected-results-2026-10-30.md) · [局部学习规则](../docs/local-rule-experiment-2026-11-19.md) |
| 查初始化搜索的代际进度和恢复材料 | [11 月 11 日 FP32 主研究](seed-evolution/2026-11-11-large-v1/) · [11 月 15 日 BF16 放大](seed-evolution/2026-11-15-scale-bf16-v1/) | `progress.json` 是阶段状态。按对应协议和调度修订辨认恢复入口。[FP32 完整结果](../docs/evidence/seed-evolution-2026-11-11-large/report.md) · [初始化搜索代码说明](../experiments/seed_evolution/README.md) |
| 下载或复验 Pulse game 晨包，查训练及冻结证据 | [pulse-game/](pulse-game/README.md) | 有 CPU 运行包、发布 SHA-256 清单以及各阶段原始材料的入口 |
| 查配置与源码参考件 | [literature/memt-2026-11-07/](literature/memt-2026-11-07/) | 存放外部实现的配置、源码和来源清单。对应 [MEMT 研究笔记](../docs/memt-research-2026-11-07.md) |

移交完整实验时，按该轮协议一并携带原始结果、恢复存档、源检查点和源码快照。结果 JSON、图和摘录适用于读数。恢复还可能需要世界、随机数、优化器及训练状态，具体由各研究的检查点和协议定义。新复跑使用独立输出目录，已有报告和审计可直接读现存文件。

## Coverage 两个目录

| 路径 | 内容与用途 |
|---|---|
| [coverage-exit/](coverage-exit/) | 正式结果。[启动覆盖协议](coverage-exit/coverage-v1/protocol.json) · [删边配对报告](coverage-exit/retirement-v1/report.json) · [弱边退出恢复核验](coverage-exit/magnitude-v1/actual_retirement_recovery.json) · [性能实测](coverage-exit/perf/) |
| [coverage_exit/](coverage_exit/) | [早期覆盖烟雾检查](coverage_exit/coverage-smoke-v1/protocol.json)及 [删边算子验证](coverage_exit/retirement-validation-v1.json)。正式删边协议通过这个确切路径读取并记录验证文件 SHA-256。[协议生成代码](../experiments/coverage_exit/retirement_study.py) |

完整命令及后续复访用到的恢复材料见 [Coverage 实验入口](../experiments/coverage_exit/README.md)与 [研究报告](../docs/reports/structure/coverage-exit-experiment-2026-11-02.md)。

## 共享框架与历史日志

- [results.jsonl](results.jsonl) 是 [共享框架 CLI](../scripts/README.md) 追加和查询的登记文件，使用文件环境时写入 `env/`。
- [results-pre-2026-10-24.jsonl](results-pre-2026-10-24.jsonl) 保留旧版登记。两份登记的来历见 [变更记录](../CHANGELOG.md)。
- 根目录原有的 27 份控制台日志按研究线归入 [consolidation](logs/consolidation/)、[continuity](logs/continuity/)、[dynamics](logs/dynamics/)和 [integration](logs/integration/)。文件名与字节内容可用 [SHA-256 清单](logs/SHA256SUMS)核对，清单路径相对 `data/logs/`。各运行目录内的日志随原档案查找。
