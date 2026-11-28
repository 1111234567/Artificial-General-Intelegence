"""Integrate the original motor probabilities and report matched-birth intervals."""

from dataclasses import fields
import json

import numpy as np

from . import demand_recall_eval as ev
from . import double_visit_eval_report as prior
from . import double_visit_world as world


BOOT_REPS = 20_000
BOOT_SEED = 734590791
CONTRASTS = {
    "active_vs_static": ("active/natural", "static/natural"),
    "active_vs_native_ref": ("active/natural", "native_ref/natural"),
    "active_vs_off": ("active/natural", "active/off"),
    "active_vs_equal_norm_graft": ("active/natural", "active/donor_equal_norm"),
    "active_vs_raw_graft": ("active/natural", "active/donor_raw"),
    "active_vs_first_omitted": ("active/natural", "active/first_omitted"),
}


def stratify(support, paid, prior_paid):
    e = support.episode
    rooms = e.inspected_rooms.numpy()
    observations = e.observed_endpoints.numpy()
    doors = e.door_rooms.numpy()
    first_side = (doors[:, 1] == rooms[:, 0]).astype(int)
    last_side = (doors[:, 1] == rooms[:, 1]).astype(int)
    same_room = rooms[:, 0] == rooms[:, 1]
    strict = paid[:, 0] != paid[:, 1]
    stale = paid.copy()
    stale[np.arange(len(e)), first_side] = e.goals.numpy()[np.arange(len(e)), observations[:, 0]]
    would_choose_other = (stale[:, 0] != stale[:, 1]) & (stale.argmax(1) != paid.argmax(1))
    overwrite = same_room & (observations[:, 0] != observations[:, 1])
    subsets = {
        "all": np.ones(len(e), dtype=bool),
        "strict": strict,
        "flip": support.case == world.FLIP,
        "retain_changed": support.case == world.STAY,
        "unchanged": support.case == world.UNCHANGED,
        "overwrite_strict": overwrite & strict,
        "obsolete_first_opposes": overwrite & strict & would_choose_other,
        "split_rooms": ~same_room & strict,
        "tie": ~strict,
    }
    np.testing.assert_array_equal((support.case == world.STAY) | (support.case == world.UNCHANGED),
                                  strict & (prior_paid.argmax(1) == paid.argmax(1)))
    return subsets, first_side, last_side


def estimate(data, mode, support, all_tapes):
    block = lambda key: data[mode + "/" + key]
    n = len(support.episode)
    rows = np.arange(n)
    graft = mode in ev.GRAFT_MODES
    if graft:
        rows = np.flatnonzero(support.donor >= 0)
    episode = support.episode[rows]
    q, p = block("query_p").astype(np.float64), block("action_p").astype(np.float64)
    paid, room, exit_id = map(block, ("physical/paid", "physical/room", "physical/endpoint"))
    truth = world.oracle(episode)
    np.testing.assert_array_equal(paid, truth.payoffs.numpy())
    np.testing.assert_array_equal(room, truth.rooms.numpy())
    np.testing.assert_array_equal(exit_id, truth.endpoints.numpy())
    np.testing.assert_array_equal(block("physical/door"), np.broadcast_to([0, 1], paid.shape))
    old = truth.prior_payoffs.numpy()
    winner = paid.argmax(1)
    stale_side = old.argmax(1)
    old_route_pay = paid[np.arange(len(q)), stale_side]
    strict = paid[:, 0] != paid[:, 1]
    weights = np.column_stack((1. - q, q))
    selected_right = (weights * p).sum(1)
    actual_pay = paid[:, 0] * (1 - selected_right) + paid[:, 1] * selected_right
    choose_old = np.where(stale_side == 1, selected_right, 1 - selected_right)
    exit_correct = block("exit").argmax(2) == exit_id
    first_side = (episode.door_rooms[:, 1] == episode.inspected_rooms[:, 0]).numpy().astype(int)
    last_side = (episode.door_rooms[:, 1] == episode.inspected_rooms[:, 1]).numpy().astype(int)
    row = np.arange(len(q))
    metrics = {
        "pay": actual_pay,
        "pay_gain_over_old_door": actual_pay - old_route_pay,
        "regret": paid.max(1) - actual_pay,
        "correct": np.where(strict, np.where(winner == 1, selected_right, 1 - selected_right), 1.),
        "old_door": choose_old,
        "native_exit_self_selected": (weights * exit_correct).sum(1),
        "native_exit_first_queried": exit_correct[row, first_side].astype(float),
        "native_exit_last_queried": exit_correct[row, last_side].astype(float),
        "dedicated_current_norm": (weights * np.linalg.norm(block("current").astype(np.float64), axis=2)).sum(1),
        "ranks_correctly": np.where(strict, (block("value")[:, 1] - block("value")[:, 0])
                                    * (paid[:, 1] - paid[:, 0]) > 0., 0.).astype(float),
    }

    sampled = []
    for i, tape in enumerate(all_tapes):
        table = tape[rows]
        query = (table[..., 0] < q[:, None]).astype(int)
        motor = (table[..., 1] < p[row[:, None], query]).astype(int)
        for key, value in (("door", motor[:, 0]), ("paid", paid[row, motor[:, 0]]),
                           ("room", room[row, motor[:, 0]]), ("endpoint", exit_id[row, motor[:, 0]])):
            np.testing.assert_array_equal(block("sample/" + key)[:, i], value)
        sampled.append(motor)

    pairs = support.pairs
    if graft:
        local = np.full(n, -1, dtype=int)
        local[rows] = row
        pairs = {"first_only_changes": local[pairs["first_only_changes"]]}
        subsets = {"critical": np.ones(len(q), dtype=bool)}
    else:
        subsets, _, _ = stratify(support, paid, old)
    collect_rows = {name: {key: value[mask].mean().item() for key, value in metrics.items()}
                    for name, mask in subsets.items()}
    output = {}
    for name, ids in pairs.items():
        a, b = ids.T
        opposite = winner[a] != winner[b]
        per_draw = {}
        for label, request in (("natural", q), ("fix_first", first_side), ("fix_last", last_side)):
            result = prior.integrate_pair(request, p, winner, ids)
            result["same_door"] = np.where(opposite, result["one"], result["same_correctness"])
            exact_right = p[:, 0] * (1. - request) + p[:, 1] * request
            payout = paid[:, 0] * (1. - exact_right) + paid[:, 1] * exact_right
            result["paid"] = payout[ids].mean(1)
            per_draw[label] = {key: value.mean().item() for key, value in result.items()}
        for seed, motor in zip(ev.SEEDS, sampled, strict=True):
            first = motor[a] == winner[a, None]
            second = motor[b] == winner[b, None]
            was_both = (first & second).mean()
            was_neither = (~first & ~second).mean()
            per_draw[str(seed)] = {"both": was_both.item(), "neither": was_neither.item(),
                                  "direction": (was_both - was_neither).item()}
        output[name] = per_draw

    if mode == "first_omitted":
        ids = pairs["first_only_changes"]
        np.testing.assert_array_equal(q[ids[:, 0]], q[ids[:, 1]])
        np.testing.assert_array_equal(p[ids[:, 0]], p[ids[:, 1]])
        for estimate in output["first_only_changes"].values():
            assert estimate["both"] == 0 and estimate["neither"] == 0
    return {"pairs": output, "rows": collect_rows}, metrics, selected_right


def walk_metrics(item, prefix=()):
    for key, value in item.items():
        if isinstance(value, dict):
            yield from walk_metrics(value, (*prefix, key))
        else:
            yield (*prefix, key), value


def point_interval(values, indices):
    values = np.asarray(values, dtype=float)
    low, high = np.quantile(values[indices].mean(1), [0.025, 0.975])
    return [values.mean().item(), low.item(), high.item()]


def grouped(by_birth, count):
    bootstrap = np.random.default_rng(BOOT_SEED).integers(count, size=(BOOT_REPS, count))
    summary = {}
    for key, values in by_birth.items():
        leaves = [dict(walk_metrics(item)) for item in values]
        if any(values.keys() != leaves[0].keys() for values in leaves):
            raise AssertionError("Experiment cells have different readouts across births")
        summary[key] = {"/".join(path): point_interval([leaf[path] for leaf in leaves], bootstrap)
                        for path in leaves[0]}
    comparisons = {}
    for label, (left, right) in CONTRASTS.items():
        a, b = by_birth[left], by_birth[right]
        pairs = [(dict(walk_metrics(x)), dict(walk_metrics(y))) for x, y in zip(a, b, strict=True)]
        comparisons[label] = {"/".join(path): point_interval([x[path] - y[path] for x, y in pairs], bootstrap)
                              for path in pairs[0][0].keys() & pairs[0][1].keys()}
    return summary, comparisons


def summarize():
    from . import demand_recall_fit as fit
    from . import demand_recall_model as circuit

    panel = ev.panel()
    tapes = [ev.draws(seed, panel.group) for seed in ev.SEEDS]
    source = ev.fingerprint(circuit.__file__, fit.__file__)
    by_birth, verification, checkpoints = {}, [], {}
    rows = np.flatnonzero(panel.donor >= 0)
    for condition in fit.CONDITIONS:
        for birth in fit.BIRTHS:
            with np.load(ev.raw_path(condition, birth), allow_pickle=False) as data:
                assert data["birth"] == birth and data["condition"] == condition and data["draws"] == ev.DRAWS
                np.testing.assert_array_equal(data["seeds"], ev.SEEDS)
                for key in ("case", "map_id", "group", "donor"):
                    np.testing.assert_array_equal(data[key], getattr(panel, key))
                for field in fields(panel.episode):
                    np.testing.assert_array_equal(data[field.name], getattr(panel.episode, field.name).numpy())
                assert dict(zip(data["source_names"], data["source_sha256"], strict=True)) == source
                artifact = str(data["checkpoint"])
                assert artifact == fit.digest(fit.destination(birth, condition))
                checkpoints[f"{condition}/{birth}"] = {
                    "checkpoint_sha256": artifact, "evaluation_sha256": ev.prior.digest(ev.raw_path(condition, birth)),
                }
                modes = ("natural", *ev.ACTIVE_MODES) if condition == "active" else ("natural",)
                expected_right = None
                for mode in modes:
                    measured, metrics, right = estimate(data, mode, panel, tapes)
                    if mode == "natural":
                        expected_right = right
                        if condition == "native_ref":
                            np.testing.assert_array_equal(data["natural/current"], 0.)
                    if mode in ev.GRAFT_MODES:
                        np.testing.assert_allclose(data[mode + "/query_p"], data["natural/query_p"][rows],
                                                   atol=2e-7, rtol=2e-7)
                        if mode == "donor_raw":
                            np.testing.assert_allclose(data[mode + "/current"], data["natural/current"][panel.donor[rows]],
                                                       atol=2e-6, rtol=2e-6)
                        else:
                            graft_norm = np.linalg.norm(data[mode + "/current"].astype(float), axis=2)
                            own_norm = np.linalg.norm(data["natural/current"][rows].astype(float), axis=2)
                            np.testing.assert_allclose(graft_norm, own_norm, atol=2e-6, rtol=2e-6)
                        winner = data["natural/physical/paid"].argmax(1)
                        donor_side = winner[panel.donor[rows]]
                        moved = np.where(donor_side, 1., -1.) * (right - expected_right[rows])
                        measured["rows"]["critical"]["donor_best_shift"] = moved.mean().item()
                    if mode == "natural" and condition == "active":
                        measured["rows"]["critical"] = {k: v[rows].mean().item() for k, v in metrics.items()}
                        measured["rows"]["critical"]["donor_best_shift"] = 0.
                    by_birth.setdefault(condition + "/" + mode, []).append(measured)
                if condition == "active":
                    verification.append({"birth": birth, "charge_fallback_count": int(data["norm_fallback"]),
                                         "charge_max_relative_error": float(data["norm_max_relative_error"])})

    summary, comparison = grouped(by_birth, len(fit.BIRTHS))
    paid = world.oracle(panel.episode)
    masks, _, _ = stratify(panel, paid.payoffs.numpy(), paid.prior_payoffs.numpy())
    result = dict(worlds=len(panel.episode), maps=np.unique(panel.map_id).tolist(), births=list(fit.BIRTHS),
                  pairs={key: len(value) for key, value in panel.pairs.items()},
                  strata={key: int(value.sum()) for key, value in masks.items()}, seeds=ev.SEEDS,
                  draws_per_group=ev.DRAWS, bootstrap={"replicates": BOOT_REPS, "seed": BOOT_SEED},
                  source_sha256=source, artifacts=checkpoints, verified=verification, summary=summary,
                  contrasts=comparison, per_birth=by_birth)
    manifest = ev.EVIDENCE / "eval-results.json"
    manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_markdown(result)
    print(manifest, flush=True)


def write_markdown(result):
    def interval(value, scale=100):
        estimate, low, high = [x * scale for x in value]
        digits = 2 if scale == 100 else 4
        return f"{estimate:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"

    cells = {
        "active/natural": "生内快权读取",
        "static/natural": "同预算静态矩阵",
        "native_ref/natural": "同预算零读",
        "active/off": "同体关读",
        "active/donor_raw": "原幅度供体移植",
        "active/donor_equal_norm": "等范数供体移植",
        "active/first_omitted": "等时省去首笔",
    }
    contrasts = {
        "active_vs_static": "快权读取减同预算静态矩阵",
        "active_vs_native_ref": "快权读取减同预算零读",
        "active_vs_off": "快权读取减同体关读",
        "active_vs_equal_norm_graft": "快权读取减等范数供体移植",
        "active_vs_raw_graft": "快权读取减原幅度供体移植",
    }
    pair = "pairs/first_only_changes/"
    summary, difference = result["summary"], result["contrasts"]
    lines = ["# 按需回忆冻结行为评估", "", "[预定协议](eval-plan.md) · [逐出生结果、精确期望和哈希](eval-results.json)", "",
             f"每个出生穷举 {result['worlds']:,} 个未见旧图任务，其中 {result['pairs']['first_only_changes']} 对只在首笔复查看见的终点上不同，晚目标要求两份生命走相反的门。置信区间为六个配对出生自助重采样的 95% 区间。", "",
             "## 共用抽签的主配对", "",
             "| 条件 | 双对 % | 双错 % | 固定试首房，双对 % | 固定试末房，双对 % | 每份生命到账单位 |",
             "|---|---:|---:|---:|---:|---:|"]
    for key, label in cells.items():
        bank = summary[key]
        metrics = [interval(bank[pair + item]) for item in ("natural/both", "natural/neither", "fix_first/both", "fix_last/both")]
        lines.append("| " + " | ".join([label, *metrics, interval(bank[pair + "natural/paid"], 1)]) + " |")
    lines.extend(["", "| 配对差（百分点） | 精确双对差 | 抽签一 | 抽签二 |", "|---|---:|---:|---:|"])
    for key, label in contrasts.items():
        bank = difference[key]
        metrics = [interval(bank[pair + item + "/both"]) for item in ("natural", *map(str, ev.SEEDS))]
        lines.append("| " + " | ".join([label, *metrics]) + " |")
    gates = ("active_vs_static", "active_vs_off", "active_vs_equal_norm_graft")
    failed = [contrasts[key] for key in gates if difference[key][pair + "natural/both"][1] <= 0.]
    if failed:
        lines.extend(["", "联合行为判据未通过。双对差区间下限未超过零的比较为" + "、".join(failed) + "。"])
    else:
        lines.extend(["", "三项预定主双对差的区间下限都超过零。"])

    lines.extend(["", "## 保留、覆盖及真实到账", "",
                  "下表列自然试探后正式选对的精确期望。旧优门仍优和终图与旧图相同是两类场景。同房覆盖行只保留首笔若被当作当前值则会指向另一扇门的场景。", "",
                  "| 留出场景 | 每出生数 | 快权读取 % | 同预算静态 % | 同预算零读 % | 同体关读 % |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name, label in (("flip", "更新后应换门"), ("retain_changed", "路线有改且应保留旧优门"),
                        ("unchanged", "终图与旧图一致"), ("obsolete_first_opposes", "同房首笔过时且会指错门")):
        metrics = [interval(summary[cell][f"rows/{name}/correct"]) for cell in list(cells)[:4]]
        lines.append("| " + " | ".join([label, str(result["strata"][name]), *metrics]) + " |")
    lines.extend(["", "| 条件 | 同房旧观察配对，双对 % | 同房旧观察配对，选同门 % | 全组每生实际到账单位 | 相对总走旧优门的到账差 | 首房终点命中 % | 末房终点命中 % |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for cell in list(cells)[:4]:
        bank = summary[cell]
        values = [interval(bank[f"pairs/overwritten_first/natural/{key}"]) for key in ("both", "same_door")]
        values.extend(interval(bank[f"rows/all/{key}"], 1) for key in ("pay", "pay_gain_over_old_door"))
        values.extend(interval(bank[f"rows/split_rooms/native_exit_{where}_queried"]) for where in ("first", "last"))
        lines.append("| " + " | ".join([cells[cell], *values]) + " |")
    lines.extend(["", "终点命中取原有三个报告节点最大值，分母为分房复查且有严格优门的生命，按实际房间固定试探侧。正式选择始终来自原生运动节点。", "",
                  "## 电流移植的方向与物理核验", "",
                  "| 移植形式 | 向供体优门移动，百分点 | 与自然读相比的实际到账差 |",
                  "|---|---:|---:|"])
    for mode, label in (("donor_raw", "原幅度"), ("donor_equal_norm", "等范数")):
        graft = summary["active/" + mode]["rows/critical/donor_best_shift"]
        delta = -np.asarray(difference["active_vs_raw_graft" if mode == "donor_raw" else "active_vs_equal_norm_graft"][pair + "natural/paid"])[[0, 2, 1]]
        lines.append(f"| {label} | {interval(graft)} | {interval(delta, 1)} |")
    count = sum(row["charge_fallback_count"] for row in result["verified"])
    error = max(row["charge_max_relative_error"] for row in result["verified"])
    lines.extend(["", f"等范数移植最大相对偏差为 {error:.2g}，共有 {count} 行从零幅度供体退回原读电流。干预前受体状态、查询脉冲、读取地址与矩阵均逐位相等，自身电流重放逐位复现完整试探。两扇正式路线和两套抽签实际选中的路线均核对房间、终点和到账。等时省略首笔后的主配对共用抽签双对和双错均精确为零。", ""])
    (ev.EVIDENCE / "eval-results.md").write_text("\n".join(lines), encoding="utf-8")
