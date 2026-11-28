# 固定出生 732 的训练分岔

[本轮结论](../../learning-fork-2026-11-26.md)追踪相同初始模型在不同训练经历下如何形成两地读方向，以及这种变化能否移植。研究在 11 月 21 日开始，11 月 26 日完成复算及补充检验。原始检查点、逐次实际动作与训练日志在本机 `data/learning-fork-20261121`。

| 待核对的问题 | 协议、结果与代码 |
|---|---|
| 原轨迹能否逐步复现，何时开始分开 | [选窗规则](path-plan.md) · [路径报告](path-report.md) · [完整几何时间序列](path-geometry.json) |
| 同一段训练移给原来的另一前史，有多大影响 | [互换登记](swap-plan.md) · [即时、终点和相邻窗口对照](swap-report.md) |
| 原有窗口对全新前史和后续是否有效 | [确认方案](future-plan.md) · [96 个新后续终点](future-report.md) |
| 是前几局选门还是后来的收益贡献梯度 | [信用分叉](experience-plan.md) · [实际反馈、打乱反馈和动量对照](experience-report.md) |
| 保持同一头时，训练器此前的状态有多大影响 | [Adam 互换方案](adam-plan.md) · [两种前史配对](adam-report.md) · [一阶和二阶历史分开互换](moments-results.json) |
| 一段中的哪一个输入因素有用 | [世界、动作抽签与事件时间的完整交叉](components-plan.md) · [组分结果](components-results.md) · [原高分组合的独立前史和后续验证](components-confirm-results.md) |
| 单换一批，可以破坏或恢复多少已出现的分工 | [十五个位置的互换与新后续登记](single-plan.md) · [即时、反向插入及第 270 步的结果](single-report.md) · [当批三类输入的全部组合](single-inputs.json) |
| 当下实际走几次门，能否选出更好的训练分支 | [独立行为验收方案](choice-plan.md) · [验证结果、实际成本及区间](choice-report.md) |

第一次重放使用和旧运行相同的项目 Python 环境及单线程 CPU 算子。单批和优化器诊断均复用原训练更新。重做窗口重放、信用干预和新后续评估的命令见上表对应分项报告。

在仓库根目录下，可用以下命令重做窗口内单批及训练器历史检验。所需的原始路径快照、窗口选择和八个未来对照由上表前三项生成。

```powershell
.\.venv\Scripts\python.exe -m experiments.pulse_game.learning_fork_single --jobs 5
.\.venv\Scripts\python.exe -m experiments.pulse_game.learning_fork_single_audit
.\.venv\Scripts\python.exe -m experiments.pulse_game.learning_fork_single_tail --jobs 7
.\.venv\Scripts\python.exe -m experiments.pulse_game.learning_fork_single_original
.\.venv\Scripts\python.exe -m experiments.pulse_game.learning_fork_single_inputs
.\.venv\Scripts\python.exe -m experiments.pulse_game.learning_fork_adam
.\.venv\Scripts\python.exe -m experiments.pulse_game.learning_fork_moments
.\.venv\Scripts\python.exe -m experiments.pulse_game.learning_fork_report
```
