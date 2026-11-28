"""Render the registered delayed-binding evaluation summary in Chinese."""

import json

from . import delayed_binding_eval as ev


LABELS = {
    "credit": "原生归因终点",
    "fixed": "原生固定延迟续训",
    "variable": "原生变动延迟续训",
    "sensory": "保留感觉键",
    "latch": "保留活动键",
    "rekey": "回执时重新寻址",
}
ORDER = ("credit", "fixed", "variable", "sensory", "latch", "rekey")


def cell(value, *, signed=False, interval=True):
    mean, low, high = (100 * x for x in value)
    center = f"{mean:+.2f}" if signed else f"{mean:.2f}"
    return f"{center} [{low:.2f}, {high:.2f}]" if interval else center


def render():
    result = json.loads(ev.RESULTS.read_text(encoding="utf8"))
    summary, counts = result["summary"], result["sample_counts_per_birth"]
    switches = counts["zero/live/switch_conflict"]
    pairs = counts["zero/live/block_both"]
    archives = len(result["archives"])
    tolerance = max(result["counterfactual_max_delta"].values())
    lines = [
        "# 延迟回执后的实际地点选择",
        "",
        f"六个出生、{archives} 份冻结复算档案。每个出生、每种延迟及遮挡条件各有 {switches:,} 个冲突切回选择，"
        f"另有 {pairs:,} 个冲突八局后状态在同一身体上分叉查询两处。以下先对每个出生平均，再等权平均。"
        "区间为六出生的 95% 重抽区间。",
        "",
        "## 从另一地切回有回执的地点",
        "",
        "两地好门相反。下表数值为精确期望正确率，单位为百分比。"
        "带符号读数为两倍正确率减一。50% 对应零，低于 50% 表示倾向此前另一地的好门。",
        "",
        "| 冻结终点 | 额外 0 拍 | 局间交错 0/4/12/24 拍 | 额外 48 拍 |",
        "|---|---:|---:|---:|",
    ]
    for kind in ORDER:
        vals = [cell(summary[f"{kind}/{time}/live/switch_conflict"]) for time in ev.TIMINGS]
        lines.append(f"| {LABELS[kind]} | {' | '.join(vals)} |")

    lines.extend(("", "下表为保留回执时的实际抽签成绩、遮住终点和味觉后的精确期望、保留回执减遮挡的配对差。"
                  "每个数字单位为百分比或百分点。", "",
                  "| 冻结终点 | 额外 0 拍 | 局间交错 0/4/12/24 拍 | 额外 48 拍 |",
                  "|---|---:|---:|---:|"))
    for kind in ORDER:
        vals = []
        for time in ev.TIMINGS:
            sample = cell(summary[f"{kind}/{time}/live/switch_conflict_sampled"], interval=False)
            hidden = cell(summary[f"{kind}/{time}/hidden/switch_conflict"], interval=False)
            delta = cell(summary[f"{kind}/{time}/live-hidden/switch_conflict"], signed=True)
            vals.append(f"{sample} / {hidden} / {delta}")
        lines.append(f"| {LABELS[kind]} | {' | '.join(vals)} |")

    lines.extend(("", "下表在同一出生内先求差，再计算配对区间，单位为百分点。", "",
                  "| 配对比较 | 额外 0 拍 | 局间交错 0/4/12/24 拍 | 额外 48 拍 |",
                  "|---|---:|---:|---:|"))
    for contrast, label in (("fixed-credit", "原生固定续训 − 归因终点"),
                            ("variable-credit", "原生变动续训 − 归因终点"),
                            ("variable-fixed", "原生变动续训 − 原生固定续训")):
        vals = [cell(summary[f"{contrast}/{time}/live/switch_conflict"], signed=True) for time in ev.TIMINGS]
        lines.append(f"| {label} | {' | '.join(vals)} |")

    lines.extend(("", "同一冻结终点相对零额外延迟的配对差，单位为百分点。", "",
                  "| 冻结终点 | 交错延迟 − 零额外延迟 | 48 拍 − 零额外延迟 |",
                  "|---|---:|---:|"))
    for kind in ORDER:
        vals = [cell(summary[f"{kind}/{time}-zero/live/switch_conflict"], signed=True)
                for time in ev.TIMINGS[1:]]
        lines.append(f"| {LABELS[kind]} | {' | '.join(vals)} |")

    lines.extend(("", "## 八局前史中的早先和最近地点", "",
                  "从 A⁴B⁴ 或 B⁴A⁴ 完成后的同一身体分别试探两处，随后按两次独立动作计算都正确的概率。"
                  "每格依次是早先、最近、两处都对，单位为百分比。完整逐出生和遮挡分支见原始汇总。", "",
                  "| 冻结终点 | 额外 0 拍 | 局间交错 0/4/12/24 拍 | 额外 48 拍 |",
                  "|---|---:|---:|---:|"))
    for kind in ORDER:
        vals = [" / ".join(cell(summary[f"{kind}/{time}/live/block_{role}"], interval=False)
                           for role in ("earlier", "recent", "both")) for time in ev.TIMINGS]
        lines.append(f"| {LABELS[kind]} | {' | '.join(vals)} |")

    lines.extend(("", "对原生图，同一身体的两处都对概率减去遮挡回执时的两处都对概率，单位为百分点。", "",
                  "| 冻结终点 | 额外 0 拍 | 局间交错 0/4/12/24 拍 | 额外 48 拍 |",
                  "|---|---:|---:|---:|"))
    for kind in ("credit", *ev.NATIVE):
        vals = [cell(summary[f"{kind}/{time}/live-hidden/block_both"], signed=True) for time in ev.TIMINGS]
        lines.append(f"| {LABELS[kind]} | {' | '.join(vals)} |")

    lines.extend(("", "## 路线和隐私配对审计", "",
                  f"每份档案含 {len(ev.PREFIXES) * 384 * len(ev.TIMINGS) * len(ev.MODES):,} 条去重后的前缀续走路线，"
                  "逐行复核内部试探和动作抽签、实际门、房间、终点与实收。遮住终点和味觉以及未访问某一处时，"
                  f"只翻转对应私有好门的配对中动作完全相同，三个精确概率的最大绝对差为 {tolerance:.2g}。"
                  "出生状态对两处无历史分叉的精确概率平均为 50%。", "",
                  "[登记](eval-plan.md) · [冻结协议](eval-protocol.json) · [原生续训终点](eval-checkpoints.json)"
                  " · [逐出生和档案哈希](eval-results.json)", "",
                  "## 复算", "",
                  "在仓库根目录准备冻结的六组身体和上轮接口终点后运行。", "",
                  "```powershell",
                  ".\\.venv\\Scripts\\python.exe -m experiments.pulse_game.delayed_binding_eval --jobs 4",
                  ".\\.venv\\Scripts\\python.exe -m experiments.pulse_game.delayed_binding_eval_report",
                  "```", ""))
    (ev.EVIDENCE / "eval-results.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    render()
