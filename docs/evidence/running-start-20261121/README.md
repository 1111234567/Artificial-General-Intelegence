# 运行中学习的证据和复算入口

[本轮研究](../../running-start-2026-11-21.md)覆盖两个世界。双复查世界检验身体在跑过一段时间之后，能否根据两笔局部观察立即选门。两地点世界检验同一生命能否根据实际走门的反馈，记住 A 和 B 两个独立的正确选择。

| 问题 | 方案及实测 |
|---|---|
| 同预算移动等待的训练是否配对 | [正式方案](fit-plan.md) · [训练、初跑时序更正与审计](fit-results.md) · [账本核验](fit-audit.json) |
| 先等待、先走过一段真实任务，对新任务的首次行动分别影响多少 | [行为登记](eval-plan.md) · [正式读数](eval-results.md) · [审计程序的更正](eval-audit-amendment.json) |
| 空白时段哪类连接更新影响后来的选门 | [冻结干预](idle-plan.md) · [结果](idle-results.md) |
| 在 A、B 自行采取行动，实际回报能否教会身体同时使用两个规律 | [设计](two-site-plan.md) · [推导前笔回执的教学对照](receipt-credit-plan.md) · [行动与回访](two-site-results.md) |
| 熟悉的 A/B 短交错顺序是否不同于先做四次 A 再学 B | [追加检验方案](site-order-plan.md) · [全部 20 种顺序的实走与积分](site-order-results.md) |
| 询问地点前能否解码两地的好门 | [探针设置](site-probe-plan.md) · [全部等待点的读数](site-probe-results.json) · [同一批生命上的行动与读数差](site-probe-matched.json) |

训练最终权重和逐生命原始档案位于本机 `data/running-start-20261121`；各结果 JSON 记录原始数据的文件指纹。两个专练组的账本分别核对了实际到房、终点、收益和上一笔同地点回执推导的目标。[实收训练账本](two-site-fit.json) · [归因教学账本](receipt-credit-fit.json)

使用已配置的项目 Python 环境，从仓库根目录可按下列顺序复算两地点实验。双复查和空转复算命令见上表对应报告。

```powershell
.\.venv\Scripts\python.exe -m experiments.pulse_game.running_start_sites_fit --jobs 6
.\.venv\Scripts\python.exe -m experiments.pulse_game.running_start_credit --jobs 6
foreach ($kind in 'parent','late','placed','two-site','credit') {
    .\.venv\Scripts\python.exe -m experiments.pulse_game.running_start_sites_eval --kind $kind
}
.\.venv\Scripts\python.exe -m experiments.pulse_game.running_start_sites_eval
.\.venv\Scripts\python.exe -m experiments.pulse_game.running_start_sites_probe --jobs 3
.\.venv\Scripts\python.exe -m experiments.pulse_game.running_start_sites_report
.\.venv\Scripts\python.exe -m experiments.pulse_game.running_start_figure
```
