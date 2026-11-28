# 地点绑定、运动入边与可写读出

[本轮研究](../../motor-binding-2026-11-21.md)检验一个持续运行的 40 节点个体能否在两地好门相反时根据当地实际反馈选门。

| 核对的问题 | 方案和结果 |
|---|---|
| 原 61.63% 的 B 读数是否能在访问先后反转时继续读 B | [顺序与标记登记](trace-plan.md) · [两组身体的逐阶段结果](trace-results.md) |
| 只放开原运动入边时哪些参数变了，全身续训有何不同 | [训练方案](native-fit-plan.md) · [共同权重与轨迹审计](native-fit-results.md) |
| 原生图在访问切换、回访以及隐藏回执时做什么 | [冻结行为登记](eval-plan.md) · [原生实际行动](eval-results.md) |
| 让地点引导动作倾向的写入能否绑定两份经验 | [感觉接口登记](port-plan.md) · [路线、写键互换及六个写入网络](port-results.md) |
| 回执来到时能否用原神经活动找到位置 | [活动地址登记](activity-plan.md) · [训练与系数](activity-fit.json) · [行为及逐出生数据](activity-results.json) · [实际读写方向](address-alignment.json) |
| 出生后突然改变一地好门，另一地能否保住 | [改门检验登记](reversal-plan.md) · [逐笔回执结果](port-results.md) · [各组的原始行为汇总](port-results.json) |

原生组每个条件含六出生 × 512 步 × 32 生命 × 六局。新增动作接口每个条件含六出生 × 512 步 × 48 生命 × 六局。两类续训的梯度目标不同，在各自内部配平。原始检查点、路线及抽签归档位于本机 `data/motor-binding-20261121`，机器可读的结果记录其文件指纹。

原生图的复算见上述分项报告；新增接口的 PowerShell 复算命令如下。先准备上一轮每个出生的回执归因终点，在仓库根目录使用项目环境。

```powershell
.\.venv\Scripts\python.exe -m experiments.pulse_game.motor_binding_port_fit --jobs 8
.\.venv\Scripts\python.exe -m experiments.pulse_game.motor_binding_activity --jobs 6
foreach ($kind in 'parent','state','pooled','plastic') {
    foreach ($birth in 731..736) {
        .\.venv\Scripts\python.exe -m experiments.pulse_game.motor_binding_port_eval --birth $birth --kind $kind
    }
}
.\.venv\Scripts\python.exe -m experiments.pulse_game.motor_binding_port_eval
foreach ($kind in 'latch','rekey') {
    foreach ($birth in 731..736) {
        .\.venv\Scripts\python.exe -m experiments.pulse_game.motor_binding_activity_eval --birth $birth --kind $kind
    }
}
.\.venv\Scripts\python.exe -m experiments.pulse_game.motor_binding_activity_eval
.\.venv\Scripts\python.exe -m experiments.pulse_game.motor_binding_address_audit
.\.venv\Scripts\python.exe -m experiments.pulse_game.motor_binding_report
```
