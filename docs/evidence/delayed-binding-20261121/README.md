# 延迟回执的证据与复算

[研究报告](../../delayed-binding-2026-11-21.md)比较在选门后真实等待、期间持续运行的原生身体和连续控制器。原始权重、实际回执与动作抽签在本机 `data/delayed-binding-20261121`。

| 核对的问题 | 证据 |
|---|---|
| 随机与固定延迟下的原生训练是否等预算，零延迟能否复现旧动力学 | [训练方案](native-fit-plan.md) · [训练与审计](native-fit-results.md) |
| 冻结身体和原先带保留线的接口能否耐受延迟 | [行为登记](eval-plan.md) · [冻结协议](eval-protocol.json) · [六种身体的闭环实走对照](eval-results.md) |
| 身体自己还能读出刚才看过的物理标记吗 | [探针方案](probe-plan.md) · [单体、配对及自然访问](probe-results.md) |
| 撤掉地址保留线与定时写入，连续控制器怎样选门 | [逐拍运行的训练方案](stream-plan.md) · [全部起点的前两次更新重放](stream-replay.json) · [冻结动作及单地改门方案](stream-eval-plan.md) · [选择曲线与真实写入量](stream-results.md) |
| 让原 40 节点承担这条痕迹是否有用 | [原图活动直接读出与全身反传方案](inside-plan.md) · [原图内的读出及结果](inside-results.md) |
| 途中经过另一地标，或先看见终点再尝到收益，会改到哪里 | [冻结后的事件分离检验](distractor-plan.md) · [感觉与收益拆开的结果](distractor-results.md) |

新增八单元的复算从仓库根目录使用项目解释器。其它条件的入口见各分项报告。

```powershell
.\.venv\Scripts\python.exe -m experiments.pulse_game.delayed_binding_stream_fit --jobs 8
.\.venv\Scripts\python.exe -m experiments.pulse_game.delayed_binding_stream_audit
foreach ($kind in 'carried','sense','sense_guided','body','body_guided') {
    foreach ($birth in 731..736) {
        .\.venv\Scripts\python.exe -m experiments.pulse_game.delayed_binding_stream_eval --kind $kind --birth $birth
    }
}
.\.venv\Scripts\python.exe -m experiments.pulse_game.delayed_binding_stream_eval
.\.venv\Scripts\python.exe -m experiments.pulse_game.delayed_binding_stream_usage
.\.venv\Scripts\python.exe -m experiments.pulse_game.delayed_binding_stream_report
```
