# 原图延迟回执续训

六个冻结回执信用亲本逐出生配对，全部原生慢参数开放。变动臂在选定门并经过房间脉冲和原有三次空白 tick 后插入 0、4、12 或 24 个全零 tick，随后收到同一路线的两次原生房间、终点和尝味脉冲。固定臂插入 10 个 tick。每四次更新内，各访问序位在两个条件都累计 40 个额外 tick。两臂复用世界、地点顺序和均匀抽签，各自的原生查询和动作实际决定路线。[预注册](native-fit-plan.md) · [机器可读注册](native-fit-protocol.json)

12 组正式拟合全部通过审计。每组完成 384 次更新、12,288 条生命、73,728 次实际访问、737,280 个额外空白 tick，合计 2,433,024 个原图 tick。审计从同一随机带和原生 logits 重建 884,736 次真实查询、门、房间、终点及实收，用同地前次实收重建 589,824 个 BCE 目标。各组第一次更新逐位重放，递归权重和局部可塑规则都有非零梯度与实质参数变化。亲本和续训终点在零延迟下均与原路线逐位一致，包括正常和隐藏回执两种条件。部署载入原 `RecallGraph`，冻结慢参数，保持快权重的原生更新。[逐出生审计](native-fit-audit.json)

最后 64 次在线训练更新的好门命中率，变动臂六出生平均 50.37%，固定臂 50.17%。这两项是训练期间带探索的实走命中率。延迟绑定的判断使用独立冻结面板。

四项回归检查覆盖配对延迟预算、实际脉冲序列、延迟中四个原生状态张量的连续演化、零延迟外层更新与原训练逐位相同，以及从下一次原生查询跨延迟回到四个原生状态张量的有限非零梯度。

终点和原始账本位于本地 `data/delayed-binding-20261121/native-fit`。从仓库根目录可复跑训练与审计。

```powershell
.\.venv\Scripts\python.exe -B -m experiments.pulse_game.delayed_binding_native --jobs 8
.\.venv\Scripts\python.exe -B -m experiments.pulse_game.delayed_binding_native_audit
.\.venv\Scripts\python.exe -B -m pytest -q experiments/pulse_game/tests/test_delayed_binding_native.py
```
