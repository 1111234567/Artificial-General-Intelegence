# 等待训练的实验记录

[完整报告](../../wait-curriculum-2026-11-21.md)给出两种等时长课程如何改变实际选门、长时内容留存以及首次观察前的状态。

| 核对的问题 | 方案与结果 |
|---|---|
| 两组是否从相同的身体出发，实际反馈和总时间怎样计算 | [训练登记](fit-plan.md) · [训练审计](fit-results.md) · [完整账本校验](fit-audit.json) |
| 长时间后是否走对门，短时能力保留多少 | [行为登记](eval-plan.md) · [选门、实收、关读与错史](eval-results.md) · [逐出生读数](eval-results.json) |
| 快权保存了什么，零等待的读法还能否沿用 | [离线探针登记](memory-plan.md) · [结果](memory-results.md) · [逐出生与旧图](memory-results.json) |
| 将等待移到观察前或中途，或互换快矩阵与读地址 | [事前方案](transfer-plan.md) · [全部交叉和等待位置](transfer-results.json) |
| 空转后，哪类内部状态影响下一次学习 | [观察前状态的追加互换](warm-start-results.json) · [实现](../../../experiments/pulse_game/wait_curriculum_warm_start.py) |

本机检查点、真实路线和神经状态归档在 `data/wait-curriculum-20261120`。重做行为检验及探针的命令分别见对应报告。复算等待位置和状态互换时，从仓库根目录运行如下 PowerShell 命令，环境需能加载六个母体和十二个续训终点。

```powershell
foreach ($kind in 'parent','wide','narrow') {
    foreach ($birth in 731..736) {
        .\.venv\Scripts\python.exe -m experiments.pulse_game.wait_curriculum_transfer --kind $kind --birth $birth
    }
}
.\.venv\Scripts\python.exe -m experiments.pulse_game.wait_curriculum_transfer
.\.venv\Scripts\python.exe -m experiments.pulse_game.wait_curriculum_warm_start
.\.venv\Scripts\python.exe -m experiments.pulse_game.wait_curriculum_figure
```
