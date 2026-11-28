# 终点提示和实际收益的证据与复算

[研究报告](../../receipt-order-2026-11-21.md)检验一种持续运行的两地点控制器。真实门表决定味觉、收益和选优评分；显示终点可以独立变化。原始检查点、动作抽签、真实账本和冻结回放在本机 `data/receipt-order-20261121`。

| 问题 | 对应材料 |
|---|---|
| 四种时间和可靠性课程如何配对，第五组多学了什么 | [主训练登记](fit-plan.md) · [逐出生协议和代码指纹](fit-protocol.json) · [真实账本核验](fit-audit.json) |
| 新的事件顺序与持续误导的地点上实际怎么选 | [闭环评估方案](eval-plan.md) · [冻结报告](eval-report.md) · [各出生及预登记主指标](eval-results.json) |
| 在同一选择后分别改变真实和显示符号会怎样 | [四格分叉方案](fork-plan.md) · [选择、写入和单一先后组](fork-results.md) · [局部写入切断](write-cut-results.json) |
| 为什么个体 732 在连续误导中切回失效 | [实际访问与等长空转](eval-blank-replay.json) · [身体、痕迹与两个动作系数的交叉置换](state-fork.json) |
| 去掉以前的痕迹指导后，实际收益能否独立训出表现 | [不同起点的同课程延续](unguided-plan.md) · [先前指导的影响](unguided-results.md) |
| 原 40 节点在相同的两种课程下如何表现 | [原图训练与冻结登记](inside-plan.md) · [原图冻结比较](inside-results.md) |

复算单一先后课程和四格分叉的命令如下。先准备主训练报告中的五组终点和上轮的六个感觉指导亲本。

主五组在系统 Python 3.15.2、Torch 2.15.0 CPU 训练。单一先后两组在项目 Python 3.14.5、Torch 2.11.0 的 CPU 后端训练；两组互相比较时共用环境，所有四格分叉也共用项目环境。抽查同一出生、两个课程的头三步，两个运行时真实账本逐项相同；最大慢参数差为 0.00000626。此检查覆盖三次更新，跨运行时比较不作 360 步逐位等同的假设。[环境与对照重放](backend-check.json)

```powershell
.\.venv\Scripts\python.exe -m experiments.pulse_game.receipt_order_direction --jobs 5
foreach ($kind in 'parent','together_true','together_mixed','independent_true','independent_mixed','independent_mixed_guided','endpoint_first','taste_first') {
    foreach ($birth in 731..736) {
        .\.venv\Scripts\python.exe -m experiments.pulse_game.receipt_order_fork --kind $kind --birth $birth
        .\.venv\Scripts\python.exe -m experiments.pulse_game.receipt_order_signals --kind $kind --birth $birth
    }
}
.\.venv\Scripts\python.exe -m experiments.pulse_game.receipt_order_fork
.\.venv\Scripts\python.exe -m experiments.pulse_game.receipt_order_signals
.\.venv\Scripts\python.exe -m experiments.pulse_game.receipt_order_write_cut
.\.venv\Scripts\python.exe -m experiments.pulse_game.receipt_order_fork_report
```
