"""Summarize feedback efficiency, context discrimination and the information in each actual receipt."""

from itertools import product
import json

import numpy as np

from . import running_start_sites_eval as ev


NAMES = {"parent": "续训前", "late": "只在目标前等", "placed": "分散等待",
         "two-site": "两地点实收训练", "credit": "实收加回执归因教学"}


def context(archives):
    """Compare two site queries forked from the same living state, on conflicting private maps."""
    scores = {}
    evidence = {}
    for kind in ev.KINDS:
        tracked = {}
        checks = 0
        for birth in ev.sites.previous.BIRTHS:
            name = ev.path(birth, kind)
            assert ev.sites.previous.digest(name) == archives[kind][str(birth)]
            with np.load(name) as z:
                a, b = z["design"][:, 1:3].T
                conflict = a != b
                for site, key, desired in (("A", "A/0/receipt", a), ("B", "after_A/live/0/receipt", b)):
                    query, chosen, room, endpoint, paid = z[key].T
                    inferred = np.where(paid == 1, chosen, 1 - chosen)
                    np.testing.assert_array_equal(inferred, desired)
                    checks += len(chosen)
                for mode, n in product(("live", "hidden"), ev.COUNTS):
                    prefix = f"after_A/{mode}/{n}"
                    p_a, p_b = (z[prefix + "/probe_" + site].astype(float) for site in ("A", "B"))
                    a_correct = np.where(a, p_a, 1 - p_a)
                    b_correct = np.where(b, p_b, 1 - p_b)
                    results = {"signed_cue_effect": (a_correct + b_correct - 1)[conflict],
                               "unsigned_cue_effect": np.abs(p_a - p_b)[conflict],
                               "both_independent_draws": (a_correct * b_correct)[conflict]}
                    for measure, rows in results.items():
                        tracked.setdefault(f"{mode}/{n}/{measure}", []).append(float(rows.mean()))
        scores[kind] = tracked
        evidence[kind] = checks
    draw = np.random.default_rng(91403803).integers(6, size=(20000, 6))
    result = {}
    for kind, metrics in scores.items():
        result[kind] = {}
        for key, values in metrics.items():
            arr = np.asarray(values)
            result[kind][key] = [arr.mean().item(), *np.quantile(arr[draw].mean(1), (.025, .975)).tolist()]
    ev.store._write_json(ev.sites.EVIDENCE / "two-site-context.json",
                         dict(by_birth=scores, summary=result, informative_receipts_checked=evidence))
    return result


def matched_readout():
    """Compare native and offline reads on the identical held-out lives and physical states."""
    probe = json.loads((ev.sites.EVIDENCE / "site-probe-results.json").read_text(encoding="utf8"))
    draws = np.random.default_rng(91403807).integers(6, size=(20000, 6))
    result = {}
    for kind in ("parent", "two-site", "credit"):
        samples = []
        for birth in ev.sites.previous.BIRTHS:
            file = ev.sites.DATA / "site-probe" / f"{kind}-{birth}.npz"
            if ev.sites.previous.digest(file) != probe["archives"][file.name]:
                raise ValueError(f"Probe archive has changed: {file}")
            with np.load(ev.path(birth, kind)) as native, np.load(file) as fitted:
                rows = np.isin(native["design"][:, 0], (1, 2, 5))
                design = fitted["test_design"]
                np.testing.assert_array_equal(native["design"][rows], design)
                cell = []
                for column, site in enumerate(("A", "B")):
                    wanted = design[:, column + 1]
                    choice = native[f"after_A/live/4/probe_{site}"][rows]
                    score = fitted["live/4/all"][:, column]
                    read = np.where(np.abs(score) < 1e-7, .5, (score > 0).astype(float))
                    actual, decoded = (np.where(wanted, p, 1 - p).mean() for p in (choice, read))
                    cell.extend((actual, decoded, decoded - actual))
                samples.append(cell)
        arr = np.array(samples)
        intervals = np.vstack((arr.mean(0), np.quantile(arr[draws].mean(1), (.025, .975), axis=0))).T
        result[kind] = dict(order=["native_A", "decoder_A", "difference_A", "native_B", "decoder_B", "difference_B"],
                            by_birth=arr.tolist(), intervals=intervals.tolist())
    ev.store._write_json(ev.sites.EVIDENCE / "site-probe-matched.json", result)


def fmt(values):
    return "{:.1f} [{:.1f}, {:.1f}]".format(*(100 * x for x in values))


def main():
    e = ev.sites.EVIDENCE
    data = json.loads((e / "two-site-results.json").read_text(encoding="utf8"))
    matched_readout()
    s = data["summary"]
    c = context(data["archives"])
    lines = ["# 从真实反馈学习两个地点", "",
             "[预登记](two-site-plan.md) · [回执归因教学的补充登记](receipt-credit-plan.md) · "
             "[所有出生、两种回访和实走账本哈希](two-site-results.json) · [同一状态换地点提示](two-site-context.json)", "",
             "每个出生有 384 条配对生命，完整交叉六种目标顺序、两地各自的优门、地点提示与到房映射，含四套抽签。每条在 A 实走四次，再到 B 连续实走八次。"
             "表中为收到指定笔数后再做一次决策的选优概率。先前行动按原生策略真实抽取，本次试探和选门按该身体在此状态的两阶段概率积分。"
             "独立的出生为六个，区间是按出生配对重抽的 95% 区间。", "",
             "| 做完 A 后学习 B | 0 笔 | 1 笔 | 2 笔 | 4 笔 | 8 笔 | 首次均值达到 70% 的实测点 |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for kind, title in NAMES.items():
        curve = [s[f"{kind}/after_A/live/{n}/probe_B/all"] for n in ev.COUNTS]
        first = next((str(n) for n, row in zip(ev.COUNTS, curve) if row[0] >= .70), "未达到")
        lines.append("| " + " | ".join([title, *(fmt(x) for x in curve), first]) + " |")
    lines += ["", "## 同样四笔 B 回执，从不同状态出发", "",
              "| 身体 | 直接起步 | 先空转 92 拍 | 先做 A 四次 | A 后自然减隐藏 B 回执 |",
              "|---|---:|---:|---:|---:|"]
    for kind, title in NAMES.items():
        vals = [s[f"{kind}/{origin}/live/4/probe_B/all"] for origin in ev.PREFIXES]
        vals.append(s[f"{kind}/after_A/feedback_gain/4/all"])
        lines.append("| " + " | ".join([title, *map(fmt, vals)]) + " |")
    lines += ["", "## 两地正确门相反时，是否会按地点分开回答", "",
              "所有读数限 A 与 B 要求相反门的生命。离开 A 前已收到四笔 A 回执。后来在同一个身体状态分别询问 A 或 B，两个测量分支均不会改变真正经历。"
              "提示作用表示仅改询问地点所带来的朝正确方向切换的概率差；两处永远沿用同一门时，该差恰为零。", "",
              "| 身体 | 刚离开 A 时的 A | 空等四局后 A | 做四次 B 后 A | 此时 B | 提示作用（百分点） |",
              "|---|---:|---:|---:|---:|---:|"]
    for kind, title in NAMES.items():
        vals = [s[f"{kind}/{key}"] for key in ("after_A/live/0/probe_A/conflict", "blank_after_A/4/probe_A/conflict",
                "after_A/live/4/probe_A/conflict", "after_A/live/4/probe_B/conflict")]
        vals.append(c[kind]["live/4/signed_cue_effect"])
        lines.append("| " + " | ".join([title, *map(fmt, vals)]) + " |")
    lines += ["", "两扇门一好一坏，所以一次实收加自己刚走的门就足以确定该地点的优门。每一组逐笔核验了全部出生第一个 A 和第一个 B 的回执，"
              "两种地点的推断都与环境真值逐条相等。隐藏 B 回执时去掉到达终点的身份和味觉，同一路线、到房、时长及实际账目照常。"
              "此时按两种私有 B 门表配对的决策概率逐行一致。", "",
              "部署参数冻结。两种两地点专练组各只用每生六次实走的训练序列，每地点三次且次序打乱。"
              "归因教学组额外通过前次同地点的成功或失败推导下次训练目标，部署时身体没有外接表。"
              "两种专练组各 442,368 条实走；两种等待位置组练习双复查任务，直接比较专练和位置训练时应同时考虑任务与训练预算。"
              " [两地点实收训练账本核验](two-site-fit.json) · [回执教学核验](receipt-credit-fit.json)", ""]
    (e / "two-site-results.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
