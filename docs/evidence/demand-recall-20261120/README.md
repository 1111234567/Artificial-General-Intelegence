# 按需读取的证据和复算入口

[本轮报告](../../demand-recall-2026-11-20.md)给出严格旧图留出、成对真实行动与条件读取的结论。

| 核对的问题 | 对应材料 |
|---|---|
| 读取到了哪块物理状态，什么是实验提供的 | [图内接口](world.md) · [代码](../../../experiments/pulse_game/demand_recall_model.py) |
| 本体用什么回执训练，覆盖了哪些旧图 | [训练审计](fit-results.md) · [固定查询方向的补充训练](constant-results.md) |
| 匹配训练的其它网络与同体临场关读各有什么影响 | [正式留出和真实走门](eval-results.md) |
| 房号是否决定读回了哪笔经历 | [固定方向与两房方向](centroid-results.md) · [问题×历史的同一受体干预](query-results.md) |
| 主快权里有什么，等多久还能用上 | [离线容量诊断](capacity-results.md) · [等待长度](delay-results.md) · [等待后读法变化与电流移植](retention-results.md) |

本机数据在 `data/demand-recall-20261120`；每个出生的正式训练模型由 [load_final](../../../experiments/pulse_game/demand_recall_fit.py) 读取，保留全部神经参数、优化器和初始来源。四格查询的原始文件在 `cross/`，校准读数在 `capacity/`，均不进入自然部署。
