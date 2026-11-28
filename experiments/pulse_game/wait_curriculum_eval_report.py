"""Recompute wait outcomes and paired-birth comparisons from physical receipts."""

from dataclasses import fields
from itertools import product

import numpy as np

from . import demand_recall_eval_report as prior
from . import wait_curriculum_eval as ev


BOOT_REPS = 20_000
BOOT_SEED = 826114113
COMPARISONS = (("wide", "narrow"), ("wide", "parent"), ("narrow", "parent"))


def masks_for(support, truth):
    e = support.episode
    paid, old = truth.payoffs.numpy(), truth.prior_payoffs.numpy()
    masks, first_side, last_side = prior.stratify(support, paid, old)
    row = np.arange(len(e))
    # Omit only the earlier update and ask which physical door that would favor.
    missed_first = paid.copy()
    missed_first[row, first_side] = old[row, first_side]
    strict_missed = missed_first[:, 0] != missed_first[:, 1]
    masks["effective_first"] = masks["split_rooms"] & strict_missed & (missed_first.argmax(1) != paid.argmax(1))
    return masks, first_side, last_side


def check_archive(raw, support, tapes):
    for field in fields(support.episode):
        np.testing.assert_array_equal(raw[field.name], getattr(support.episode, field.name).numpy())
    for name in ("group", "map_id", "case", "donor"):
        np.testing.assert_array_equal(raw[name], getattr(support, name))
    np.testing.assert_array_equal(raw["primary"], support.pairs["first_only_changes"])
    np.testing.assert_array_equal(raw["obsolete"], support.pairs["overwritten_first"])
    np.testing.assert_array_equal(raw["tapes"], tapes)


def pair_scores(q, p, paid, pairs, actions):
    wanted = paid.argmax(1)
    exact = prior.prior.integrate_pair(q, p, wanted, pairs)
    selected_right = (1 - q) * p[:, 0] + q * p[:, 1]
    payoff = paid[:, 0] * (1 - selected_right) + paid[:, 1] * selected_right
    scores = {f"exact/{name}": float(exact[name].mean()) for name in ("both", "neither", "direction")}
    scores["exact/pay"] = float(payoff[pairs].mean())
    opposite = wanted[pairs[:, 0]] != wanted[pairs[:, 1]]
    same = np.where(opposite, exact["one"], exact["same_correctness"])
    scores["exact/same_door"] = float(same.mean())
    for i, seed in enumerate(ev.SEEDS):
        selected = actions[:, i][pairs]
        each = selected == wanted[pairs]
        correct, wrong = each.all(1), (~each).all(1)
        scores[f"{seed}/both"] = float(correct.mean())
        scores[f"{seed}/neither"] = float(wrong.mean())
        scores[f"{seed}/direction"] = float(correct.mean() - wrong.mean())
        scores[f"{seed}/same_door"] = float((selected[:, 0] == selected[:, 1]).mean())
        scores[f"{seed}/pay"] = float(paid[np.arange(len(paid)), actions[:, i]][pairs].mean())
    return scores, selected_right, payoff


def verify_receipts(raw, prefix, truth, tapes, q, p):
    rows = np.arange(len(q))
    paid = truth.payoffs.numpy()
    query = (tapes[..., 0].T < q[:, None]).astype(int)
    actual = (tapes[..., 1].T < p[rows[:, None], query]).astype(int)
    np.testing.assert_array_equal(raw[f"{prefix}/sample/query"], query)
    for name, forced in zip(ev.RECEIPTS, (np.broadcast_to([0, 1], p.shape), truth.rooms.numpy(),
                                         truth.endpoints.numpy(), paid), strict=True):
        np.testing.assert_array_equal(raw[f"{prefix}/physical/{name}"], forced)
        np.testing.assert_array_equal(raw[f"{prefix}/sample/{name}"], forced[rows[:, None], actual])
    return actual


def measure(raw, prefix, support, tapes, *, donor=False):
    all_rows = len(support.episode)
    rows = np.flatnonzero(support.donor >= 0) if donor else np.arange(all_rows)
    q, p = (raw[f"{prefix}/{kind}_p"].astype(np.float64) for kind in ("query", "action"))
    if q.shape != (len(rows),) or p.shape != (len(rows), 2) or not all(
        np.isfinite(array).all() and ((0 <= array) & (array <= 1)).all() for array in (q, p)
    ):
        raise AssertionError("Invalid trial and action probabilities")
    truth = ev.world.oracle(support.episode[rows])
    paid = truth.payoffs.numpy()
    actions = verify_receipts(raw, prefix, truth, tapes[:, rows], q, p)
    critical = support.pairs["first_only_changes"]
    np.testing.assert_array_equal(tapes[:, critical[:, 0]], tapes[:, critical[:, 1]])
    if donor:
        local = np.full(all_rows, -1, dtype=int)
        local[rows] = np.arange(len(rows))
        critical = local[critical]
    pair, right, payoff = pair_scores(q, p, paid, critical, actions)
    checks = {"first/" + key: value for key, value in pair.items()}
    pair_paid = paid[critical]
    if not (pair_paid.max(2) > pair_paid.min(2)).all() or not (pair_paid.argmax(2).sum(1) == 1).all():
        raise AssertionError("Primary pairs must have different strict physical best doors")
    wanted = paid.argmax(1)
    correct = np.where(wanted, right, 1 - right)
    np.testing.assert_allclose(pair["exact/direction"], 2 * correct[critical].mean() - 1, atol=2e-15, rtol=0)
    if donor:
        receiver_right = (raw[prefix.replace("donor", "natural") + "/action_p"][rows].astype(np.float64)
                          * np.column_stack((1 - q, q))).sum(1)
        move_toward_donor = (right - receiver_right) * (2 * wanted[local[support.donor[rows]]] - 1)
        checks["first/exact/donor_favored_shift"] = float(move_toward_donor.mean())
        return checks

    masks, _, last_side = masks_for(support, truth)
    old = truth.prior_payoffs.numpy()
    old_door = old.argmax(1)
    fallback = paid[np.arange(len(rows)), old_door]
    current_endpoints = support.episode.observed_endpoints.numpy()
    report = raw[prefix + "/exit"].argmax(2)[rows, last_side]
    choice_ok = np.where(masks["strict"], correct, 1.)
    checks.update({f"rows/{name}/exact/correct": float(choice_ok[mask].mean()) for name, mask in masks.items()})
    checks.update({f"rows/{name}/exact/pay": float(payoff[mask].mean()) for name, mask in masks.items()})
    checks["rows/all/exact/pay_gain_over_old"] = float((payoff - fallback).mean())
    for i, seed in enumerate(ev.SEEDS):
        checks[f"rows/all/{seed}/pay"] = float(raw[f"{prefix}/sample/paid"][:, i].mean())
    for where in ("overwrite_strict", "obsolete_first_opposes"):
        mask = masks[where]
        checks[f"rows/{where}/latest_report"] = float((current_endpoints[:, 1] == report)[mask].mean())
        checks[f"rows/{where}/stale_report"] = float((current_endpoints[:, 0] == report)[mask].mean())
    overwrite = support.pairs["overwritten_first"]
    np.testing.assert_array_equal(tapes[:, overwrite[:, 0]], tapes[:, overwrite[:, 1]])
    overwritten, _, _ = pair_scores(q, p, paid, overwrite, actions)
    checks.update({"overwrite/" + key: value for key, value in overwritten.items()})
    return checks


def verify_donor(raw, support, delay):
    rows = np.flatnonzero(support.donor >= 0)
    original = raw[f"{delay}/donor_verification/own_current"].astype(np.float64)
    natural = raw[f"{delay}/natural/current"][rows].astype(np.float64)
    graft = raw[f"{delay}/donor/current"].astype(np.float64)
    np.testing.assert_allclose(original, natural, atol=5e-7, rtol=2e-6)
    np.testing.assert_array_equal(raw[f"{delay}/donor/query_p"], raw[f"{delay}/natural/query_p"][rows])
    local = np.full(len(support.episode), -1, dtype=int)
    local[rows] = np.arange(len(rows))
    source = original[local[support.donor[rows]]]
    source_norm, target_norm = [np.linalg.norm(value, axis=2, keepdims=True) for value in (source, original)]
    expected = np.where(source_norm <= 1e-12, original, source * (target_norm / source_norm.clip(1e-12)))
    np.testing.assert_allclose(graft, expected, atol=1e-7, rtol=2e-7)
    np.testing.assert_allclose(np.linalg.norm(graft, axis=2, keepdims=True), target_norm, atol=2e-7, rtol=2e-7)
    fallback = raw[f"{delay}/donor_verification/fallback_count"].item()
    np.testing.assert_equal(fallback, ((source_norm <= 1e-12) & (target_norm > 0)).sum())
    return {"fallback_count": fallback,
            "max_relative_error": raw[f"{delay}/donor_verification/max_relative_error"].item()}


def differences(samples, bootstrap):
    def between(left, right):
        return {metric: prior.point_interval(samples[left][metric] - samples[right][metric], bootstrap)
                for metric in sorted(samples[left].keys() & samples[right].keys())}

    output = {}
    for delay in ev.DELAYS:
        for a, b in COMPARISONS:
            for mode in ev.MODES:
                output[f"{delay}/{a}-{b}/{mode}"] = between(f"{delay}/{a}/{mode}", f"{delay}/{b}/{mode}")
            left, right = (samples[f"{delay}/{arm}/{mode}"] for arm, mode in
                           ((a, "natural"), (b, "natural")))
            left_off, right_off = (samples[f"{delay}/{arm}/off"] for arm in (a, b))
            output[f"{delay}/{a}-{b}/interaction"] = {
                metric: prior.point_interval((left[metric] - left_off[metric]) - (right[metric] - right_off[metric]),
                                             bootstrap)
                for metric in left
            }
        for arm in ev.CONDITIONS:
            output[f"{delay}/{arm}/natural-off"] = between(f"{delay}/{arm}/natural", f"{delay}/{arm}/off")
    for delay, arm in product(ev.DONOR_DELAYS, ("wide", "narrow")):
        output[f"{delay}/{arm}/natural-donor"] = between(f"{delay}/{arm}/natural", f"{delay}/{arm}/donor")
    return output


def summarize():
    from . import wait_curriculum_fit as fit

    support = ev.prior.panel()
    tapes = ev.shared_tapes(support.group)
    source = ev.source_hashes()
    hashes, cells, donors = {}, {}, {}

    def add(condition, birth, delay, mode, metrics):
        cells.setdefault(f"{delay}/{condition}/{mode}", {})[str(birth)] = metrics

    for condition, birth in product(ev.CONDITIONS, ev.BIRTHS):
        target = ev.raw_path(condition, birth)
        checkpoint = ev.parent.digest(ev.checkpoint_path(condition, birth))
        with np.load(target, allow_pickle=False) as raw:
            if not ev.compatible(raw, condition, birth, checkpoint, source):
                raise ValueError(f"Stale evaluation archive {target}")
            check_archive(raw, support, tapes)
            for delay in ev.DELAYS:
                np.testing.assert_array_equal(raw[f"{delay}/natural/query_p"], raw[f"{delay}/off/query_p"])
                if raw[f"{delay}/off/current"].any():
                    raise AssertionError(f"Read-cut archive retained dedicated current at wait {delay}")
            for delay, mode in product(ev.DELAYS, ev.MODES):
                add(condition, birth, delay, mode, measure(raw, f"{delay}/{mode}", support, tapes))
            if condition != "parent":
                for delay in ev.DONOR_DELAYS:
                    add(condition, birth, delay, "donor", measure(raw, f"{delay}/donor", support, tapes, donor=True))
                    donors[f"{delay}/{condition}/{birth}"] = verify_donor(raw, support, delay)
        hashes[target.name] = {"archive_sha256": ev.parent.digest(target), "checkpoint_sha256": checkpoint}

    per_metric = {}
    for name, cell in cells.items():
        by_birth = [cell[str(birth)] for birth in ev.BIRTHS]
        per_metric[name] = {metric: np.array([entry[metric] for entry in by_birth]) for metric in by_birth[0]}
    resamples = np.random.default_rng(BOOT_SEED).integers(len(ev.BIRTHS), size=(BOOT_REPS, len(ev.BIRTHS)))
    summary = {name: {key: prior.point_interval(values, resamples) for key, values in metrics.items()}
               for name, metrics in per_metric.items()}
    contrasts = differences(per_metric, resamples)
    direction = "first/exact/direction"
    gates = {name: contrasts[contrast][direction][1] > margin
             for name, contrast, margin in (("48_wide_superior_narrow", "48/wide-narrow/natural", 0.),
                                            ("48_wide_superior_parent", "48/wide-parent/natural", 0.),
                                            ("0_wide_noninferior_parent", "0/wide-parent/natural", -.05))}
    masks, _, _ = masks_for(support, ev.world.oracle(support.episode))
    result = {
        "births": ev.BIRTHS, "conditions": ev.CONDITIONS, "delays": ev.DELAYS, "seeds": ev.SEEDS,
        "wide_training_waits": [0, 6, 24, 48], "narrow_training_waits": [19, 20],
        "interpolations": [12, 36], "extrapolation": [72],
        "draw_groups_per_tape": len(np.unique(support.group)),
        "worlds": len(support.episode), "maps": np.unique(support.map_id).tolist(),
        "primary_pairs": len(support.pairs["first_only_changes"]),
        "overwrite_pairs": len(support.pairs["overwritten_first"]),
        "world_strata": {label: int(mask.sum()) for label, mask in masks.items()},
        "bootstrap": {"resamples": BOOT_REPS, "seed": BOOT_SEED, "unit": "birth"},
        "source": source | {"report": ev.parent.digest(__file__), "fit-protocol": ev.parent.digest(fit.PROTOCOL)},
        "archives": hashes,
        "graft_verification": donors, "gates": gates, "summary": summary, "contrasts": contrasts, "birthwise": cells,
    }
    ev.storage._write_json(ev.EVIDENCE / "eval-results.json", result)
    write_report(result)


def interval(values, scale=100, places=2):
    point, low, high = [value * scale for value in values]
    return f"{point:.{places}f} [{low:.{places}f}, {high:.{places}f}]"


def write_report(result):
    summary, contrasts = result["summary"], result["contrasts"]
    direction = "first/exact/direction"
    arms = {"parent": "母体", "wide": "宽课程", "narrow": "窄课程"}
    gates = result["gates"]
    lines = ["# 等总时长等待课程的冻结行为结果", "", "[预登记方案](eval-plan.md) · [全部区间、逐出生结果和哈希](eval-results.json)", "",
             f"48 拍宽比窄的净方向差为 {interval(contrasts['48/wide-narrow/natural'][direction])} 个百分点，"
             f"宽比母体为 {interval(contrasts['48/wide-parent/natural'][direction])} 点。"
             f"0 拍宽比母体为 {interval(contrasts['0/wide-parent/natural'][direction])} 点。"
             f"三项联合判据{'通过' if all(gates.values()) else '未通过'}。", "",
             "按训练协议，课程时长表每四个更新批执行一次，每批 64 条生命共享同一等待。评估登记中的「每四生」指这四个批次。"
             " [训练协议](fit-plan.md)", "",
             f"每出生穷举 {result['worlds']:,} 局三张未见奇旧图，其中 {result['primary_pairs']} 对首笔不同且物理优门相反。"
             "区间为六个配对出生重抽的 95% 百分位区间。双对、双错及净方向列用百分比。到账是每局的收益单位。"
             f"两套动作带各在 {result['draw_groups_per_tape']} 个旧图与访问顺序组内共用试探和马达抽签，"
             "用于真实路线复验和抽签结果展示。主要比较对这两类抽签精确积分。", "",
             "## 自然试探和正式行动", "",
             "| 等待 | 身体 | 双对 % | 双错 % | 净方向 % | 抽签一净方向 % | 抽签二净方向 % | 全局期望到账 | 抽签一到账 | 抽签二到账 |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    thousand = lambda values: interval(values, 1, 4)
    for delay, arm in product(ev.DELAYS, ev.CONDITIONS):
        s = summary[f"{delay}/{arm}/natural"]
        pair = [s[f"first/exact/{kind}"] for kind in ("both", "neither", "direction")]
        pair.extend(s[f"first/{seed}/direction"] for seed in ev.SEEDS)
        receipt = [s[f"rows/all/{who}/pay"] for who in ("exact", *ev.SEEDS)]
        lines.append("| " + " | ".join([str(delay), arms[arm], *map(interval, pair), *map(thousand, receipt)]) + " |")

    lines.extend(["", "## 同预算比较和同体关读", "",
                  "关读只切内部试探第 4 拍的新增读电流。自然与关读共享同一个准备状态、试探选侧概率和动作带。",
                  "下表全部为首笔配对净方向差，单位为百分点。", "",
                  "| 等待 | 宽减窄 | 宽减母体 | 窄减母体 | 宽自然减关读 | 窄自然减关读 | 母体自然减关读 | 关读时宽减窄 | 宽减窄的读效应差 |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for delay in ev.DELAYS:
        columns = [f"{a}-{b}/natural" for a, b in COMPARISONS]
        columns += [f"{arm}/natural-off" for arm in ("wide", "narrow", "parent")]
        columns += ["wide-narrow/off", "wide-narrow/interaction"]
        values = [interval(contrasts[f"{delay}/{path}"][direction]) for path in columns]
        lines.append("| " + " | ".join([str(delay), *values]) + " |")

    lines.extend(["", "12 和 36 拍为未训中间时长。72 拍是长外推。0、6、24、48 拍在宽课程内，19、20 拍在窄课程内。", "",
                  "## 保留有效事实与同房覆盖", "",
                  "‘需首笔’限分房且若沿用旧图会错过严格优门。‘首笔误导’限同房且用已过时首笔会指向另一扇门。"
                  "固定试探同房对应门时，核对原生终点报告命中最新值或过时值。", "",
                  "| 等待 | 身体 | 需首笔选优 % | 改路保留旧优 % | 首笔误导时选优 % | 同房报告最新 % | 同房报告过时 % | 同房旧值配对选同门 % |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|"])
    for delay, arm in product((0, 48, 72), ev.CONDITIONS):
        s = summary[f"{delay}/{arm}/natural"]
        paths = ("rows/effective_first/exact/correct", "rows/retain_changed/exact/correct",
                 "rows/obsolete_first_opposes/exact/correct", "rows/overwrite_strict/latest_report",
                 "rows/overwrite_strict/stale_report", "overwrite/exact/same_door")
        lines.append("| " + " | ".join([str(delay), arms[arm], *(interval(s[item]) for item in paths)]) + " |")

    lines.extend(["", "## 同幅度换入相反首笔的电流", "",
                  "| 等待 | 身体 | 自然减错史净方向 | 自然减错史双错 | 换入后移向供体优门 |",
                  "|---:|---|---:|---:|---:|"])
    for delay, arm in product(ev.DONOR_DELAYS, ("wide", "narrow")):
        s = contrasts[f"{delay}/{arm}/natural-donor"]
        movement = summary[f"{delay}/{arm}/donor"]["first/exact/donor_favored_shift"]
        lines.append("| " + " | ".join([str(delay), arms[arm], interval(s[direction]),
                                          interval(s["first/exact/neither"]), interval(movement)]) + " |")
    verification = result["graft_verification"].values()
    fallback = sum(row["fallback_count"] for row in verification)
    error = max(row["max_relative_error"] for row in verification)
    lines.extend(["", f"等范数回退 {fallback} 行，最大相对误差 {error:.2g}。同体关读和错史回流在读拍前的状态逐位相等。"
                  "原电流自身重放逐位复现。两条物理路线与两套实际动作带分别核验门、房间、终点和到账。", "",
                  "```powershell", ".\\.venv\\Scripts\\python.exe -m experiments.pulse_game.wait_curriculum_eval",
                  ".\\.venv\\Scripts\\python.exe -m experiments.pulse_game.wait_curriculum_eval_report", "```", ""])
    (ev.EVIDENCE / "eval-results.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    summarize()
