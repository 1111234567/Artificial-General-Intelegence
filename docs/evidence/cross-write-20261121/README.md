# 跨地点干扰的证据与复算

[研究报告](../../cross-write-2026-11-21.md)从个体 732 的实际错误出发，检查另一地点访问的哪一拍写入沿旧地的读取方向发生，停掉它要损失多少新收益，同预算改变实收训练能否让两处同时可用。逐出生原始路线、检查点和两系数轨迹在本机 `data/cross-write-20261121`。

| 核对的问题 | 方案与证据 |
|---|---|
| 每一拍的系数变化对真实动作有多大贡献 | [归因登记](ticks-plan.md) · [六个出生](ticks-report.md) · [逐拍汇总及原始档案指纹](ticks-results.json) |
| 哪个冻结切口在新抽签上重复出现，同时影响哪一地 | [锁定方案](cut-plan.md) · [旧史与新史的实测](cut-report.md) · [实走复核](cut-replay-audit.json) |
| 两处读方向重合时，已有两维存储能否同时支持相反动作 | [事后几何诊断](geometry-plan.md) · [投影、下界与实际移动量](geometry-results.json) |
| 真实规则突然反转时，能否既学会新门又保住另一处 | [未知反转登记](reversal-plan.md) · [自然写入、停写与两笔反馈](reversal-report.md) |
| 同预算重新安排末次行动和回报，哪些身体得到改善 | [三组续训](practice-plan.md) · [冻结验收](practice-eval-plan.md) · [完整结果](practice-report.md) · [配对数据](practice-results.json) · [训练审计](practice-fit.json) |
| 续训后读方向有无改变；改变是否仅由自选路线差异造成 | [轨迹锁定与自然部署](relearn-trace-plan.md) · [各出生读方向](relearn-trace-report.md) |
| 只改地址层或写门层，按相同回报训练 | [参数限制与对应学习目标](selective-plan.md) · [各组的成本及收益](selective-report.md) |
| 生命从六局延长到二十四局后能否继续应答 | [额外检验登记](long-plan.md) · [各出生与长期末段](long-results.json) |
| 同一出生、更换后续训练抽签能否重复恢复 | [八组配对方案](replica-plan.md) · [固定 732 的重复结果](replica-report.md) · [固定历史上的读方向](replica-geometry.json) |

从仓库根目录使用项目 Python 环境，可用以下命令复算几何检验与三种整控制器续训。逐拍原始档案先依照相应报告生成。

```powershell
.\.venv\Scripts\python.exe -m experiments.pulse_game.cross_write_geometry
.\.venv\Scripts\python.exe -m experiments.pulse_game.cross_write_practice --jobs 8
.\.venv\Scripts\python.exe -m experiments.pulse_game.cross_write_practice_audit
foreach ($kind in 'parent','serial','separate','joint') {
    foreach ($birth in 731..736) {
        .\.venv\Scripts\python.exe -m experiments.pulse_game.cross_write_practice_eval --kind $kind --birth $birth
    }
}
.\.venv\Scripts\python.exe -m experiments.pulse_game.cross_write_practice_eval
.\.venv\Scripts\python.exe -m experiments.pulse_game.cross_write_long --jobs 5
.\.venv\Scripts\python.exe -m experiments.pulse_game.cross_write_practice_report
```

行为评估首次启动时，路线审计收到了张量类型的抽签数组，程序在完成首份档案前退出。按原审计接口转换为 NumPy 数组后，所有正式档案均重新计算，检查点、试验分配和评分定义沿用原登记。
