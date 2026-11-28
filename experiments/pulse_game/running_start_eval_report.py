"""Audit the frozen physical receipts and summarize the paired running-start evaluation."""

from dataclasses import fields, replace
from itertools import combinations, product

import numpy as np

from . import demand_recall_eval as prior
from . import demand_recall_eval_report as scoring
from . import double_visit_eval_report as pair_scoring
from . import double_visit_world as world
from . import interleave_revisit_train as store
from . import running_start_eval as ev
from . import wait_curriculum_fit as prior_fit


PRIMARY = "critical/first_correct"
RECEIPTS = ("door", "room", "endpoint", "paid")
BASELINES = ("late", "wide")
INTEGRATION_EPSILON = 5e-16
OMISSION_EPSILON = 2e-7


def alternate_rows(support, truth):
    subsets, first_side, last_side = scoring.stratify(support, truth.payoffs.numpy(), truth.prior_payoffs.numpy())
    e = support.episode
    omit_observed = e.observed_endpoints.clone()
    row = np.arange(len(e))
    omit_observed[:, 0] = e.prior_endpoints[row, e.inspected_rooms[:, 0]]
    absent = world.oracle(replace(e, observed_endpoints=omit_observed)).payoffs.numpy()
    winner = truth.payoffs.argmax(1).numpy()
    # Reverting the first physical change now makes the other door strictly better.
    subsets["effective_first"] = (subsets["split_rooms"] & (absent[:, 0] != absent[:, 1])
                                  & (absent.argmax(1) != winner))
    return subsets, first_side, last_side


def select_by_tape(q, p, draw):
    requested = (draw[:, 0] < q).astype(int)
    decision = (draw[:, 1] < p[np.arange(len(q)), requested]).astype(int)
    return requested, decision


def check_a(raw, a, groups, draws):
    draws = np.asarray(draws)
    np.testing.assert_array_equal(raw["a_context"], groups)
    np.testing.assert_array_equal(raw["a_draws"], draws)
    for field in fields(a):
        np.testing.assert_array_equal(raw[f"a/world/{field.name}"], getattr(a, field.name))
    receipt = {key: raw[f"a/receipt/{key}"] for key in (*RECEIPTS, "query", "query_p", "action_p", "inputs")}
    side = receipt["door"]
    np.testing.assert_array_equal(receipt["query"], draws[:, 0] < receipt["query_p"])
    np.testing.assert_array_equal(side, draws[:, 1] < receipt["action_p"])
    truth = world.oracle(a)
    rows = np.arange(len(a))
    for field, value in (("room", truth.rooms), ("endpoint", truth.endpoints), ("paid", truth.payoffs)):
        np.testing.assert_array_equal(receipt[field], value.numpy()[rows, side])
    received = receipt["inputs"]
    if len(received) != ev.A_TICKS or not received[:world.HISTORY_TICKS].any():
        raise AssertionError("A archive has an empty or mistimed input history")
    np.testing.assert_array_equal(received[-2:, :, world.REWARD_PORTS], np.broadcast_to(
        np.column_stack((np.maximum(receipt["paid"], 0), np.maximum(-receipt["paid"], 0))), (2, len(a), 2)))
    return {"a/paid": float(receipt["paid"].mean()),
            "a/correct": float((receipt["paid"] == truth.payoffs.numpy().max(1)).mean()),
            "a/nonzero_feedback": float((receipt["paid"] != 0).mean())}


def audit_cell(raw, name, support, truth, tape, inputs, control):
    pairs = support.pairs
    subset, first_side, last_side = inputs
    row_ids = np.arange(len(support.episode))
    if control:
        row_ids = np.sort(pairs["first_only_changes"].ravel())
        local = np.full(len(support.episode), -1, dtype=int)
        local[row_ids] = np.arange(len(row_ids))
        pairs = {"first_only_changes": local[pairs["first_only_changes"]]}
        subset = {"all": np.ones(len(row_ids), dtype=bool)}
        first_side = first_side[row_ids]
        last_side = last_side[row_ids]
    rows = np.arange(len(row_ids))
    physical = {key: raw[f"{name}/physical/{key}"] for key in RECEIPTS}
    np.testing.assert_array_equal(physical["door"], np.broadcast_to((0, 1), physical["door"].shape))
    for key, value in (("room", truth.rooms), ("endpoint", truth.endpoints), ("paid", truth.payoffs)):
        np.testing.assert_array_equal(physical[key], value.numpy()[row_ids])

    q, p = (raw[f"{name}/{key}"] for key in ("query_p", "action_p"))
    exact_q, exact_p = q.astype(float), p.astype(float)
    right = exact_p[:, 0] * (1 - exact_q) + exact_p[:, 1] * exact_q
    paid = physical["paid"]
    winner = paid.argmax(1)
    strict = paid[:, 0] != paid[:, 1]
    chance_correct = np.where(winner == 1, right, 1 - right)
    exact_pay = paid[:, 0] * (1. - right) + paid[:, 1] * right
    predicted = raw[f"{name}/exit"].argmax(2)
    reported_latest = predicted[rows, last_side] == physical["endpoint"][rows, last_side]
    reported_first = predicted[rows, first_side] == physical["endpoint"][rows, first_side]
    reported_stale = predicted[rows, last_side] == support.episode.observed_endpoints.numpy()[row_ids, 0]
    result = {}

    row_metrics = {
        "pay": exact_pay, "correct": np.where(strict, chance_correct, 1.),
        "latest_endpoint": reported_latest, "stale_endpoint": reported_stale, "first_room_endpoint": reported_first,
    }
    for tag, mask in subset.items():
        if mask.any():
            for key, values in row_metrics.items():
                result[f"{tag}/{key}"] = float(values[mask].mean())

    sampled = {}
    for i, seed in enumerate(ev.B_SEEDS):
        request, side = select_by_tape(q, p, tape[i, row_ids])
        np.testing.assert_array_equal(raw[f"{name}/sample/query"][:, i], request)
        for key in RECEIPTS:
            np.testing.assert_array_equal(raw[f"{name}/sample/{key}"][:, i], physical[key][rows, side])
        result[f"all/sample_{seed}_pay"] = float(paid[rows, side].mean())
        sampled[seed] = side

    for pair_name, ids in pairs.items():
        label = "critical" if pair_name == "first_only_changes" else pair_name
        score = pair_scoring.integrate_pair(q, p, winner, ids)
        result[f"{label}/first_correct"] = float(chance_correct[ids].mean())
        result[f"{label}/pay"] = float(exact_pay[ids].mean())
        np.testing.assert_allclose(chance_correct[ids].mean(1), (score["first"] + score["second"]) * .5,
                                   rtol=0., atol=INTEGRATION_EPSILON)
        for key in ("both", "neither", "direction"):
            result[f"{label}/{key}"] = float(score[key].mean())
        differing_optima = winner[ids[:, 0]] != winner[ids[:, 1]]
        same = np.where(differing_optima, score["one"], score["same_correctness"])
        result[f"{label}/same_door"] = float(same.mean())
        for seed, side in sampled.items():
            correct = side[ids] == winner[ids]
            both = float(correct.all(1).mean())
            neither = float((~correct).all(1).mean())
            for key, value in (("first_correct", float(correct.mean())), ("both", both), ("neither", neither),
                               ("direction", both - neither)):
                result[f"{label}/sample_{seed}_{key}"] = value

    np.testing.assert_allclose(result["critical/direction"], 2. * result[PRIMARY] - 1.,
                               rtol=0., atol=INTEGRATION_EPSILON)
    if control:
        a, b = pairs["first_only_changes"].T
        result["control/max_probability_residue"] = float(max(abs(q[a] - q[b]).max(), abs(p[a] - p[b]).max()))
        if result["control/max_probability_residue"] > OMISSION_EPSILON:
            raise AssertionError("A B omission pair's motor probabilities differ beyond float32 rounding")
        np.testing.assert_allclose(result[PRIMARY], .5, rtol=0., atol=OMISSION_EPSILON)
        np.testing.assert_allclose([result["critical/both"], result["critical/neither"]], 0.,
                                   rtol=0., atol=OMISSION_EPSILON)
        for side in sampled.values():
            np.testing.assert_array_equal(side[a], side[b])
    return result


def validate_inputs(raw, support, b_draws):
    for item in fields(support.episode):
        np.testing.assert_array_equal(raw[f"b/world/{item.name}"], getattr(support.episode, item.name))
    for name, pair in support.pairs.items():
        np.testing.assert_array_equal(raw[f"b/pairs/{name}"], pair)
    np.testing.assert_array_equal(raw["map_id"], support.map_id)
    np.testing.assert_array_equal(raw["b_group"], support.group)
    np.testing.assert_array_equal(raw["b_tapes"], b_draws)
    np.testing.assert_array_equal(raw["omitted_rows"], np.sort(support.pairs["first_only_changes"].ravel()))


def paired_comparisons(by_birth):
    table = {}

    def difference(name, left, right):
        table[name] = {key: (np.asarray(values) - right[key]).tolist()
                       for key, values in left.items() if key in right}

    for x, y in (("placed", "late"), ("placed", "wide"), ("late", "wide")):
        for cell in ev.CELLS:
            difference(f"{cell}/{x}-{y}", by_birth[f"{x}/{cell}"], by_birth[f"{y}/{cell}"])

    for kind in ev.KINDS:
        difference(f"{kind}/after_a-blank45", by_birth[f"{kind}/after_a"], by_birth[f"{kind}/blank45"])
        for name in ev.OMISSIONS:
            difference(f"{kind}/{name}-omit", by_birth[f"{kind}/{name}"], by_birth[f"{kind}/omit/{name}"])
        for slot, d in product(("before", "pre_revision", "between"), ev.DELAYS):
            cell = f"{slot}{d}"
            difference(f"{kind}/{cell}-post{d}", by_birth[f"{kind}/{cell}"], by_birth[f"{kind}/post{d}"])

    for other in BASELINES:
        difference(f"prefix_interaction/placed-{other}", table["placed/after_a-blank45"],
                   table[f"{other}/after_a-blank45"])
    return table


def write_markdown(result):
    summary = result["summary"]
    differences = result["paired_differences"]

    def percent(value):
        return f"{value * 100:.2f}%"

    def ci(data, factor=100, count=2):
        center, lo, hi = [value * factor for value in data]
        return f"{center:+.{count}f} [{lo:+.{count}f}, {hi:+.{count}f}]"

    def hit(kind, cell, key=PRIMARY):
        value, lo, hi = summary[f"{kind}/{cell}"][key]
        return f"{percent(value)} [{percent(lo)}, {percent(hi)}]"

    labels = {
        "zero": "立即开始", "pre_revision48": "已走访旧图、首笔复查前 48 拍",
        "before48": "任何外部信号前 48 拍", "between48": "两笔复查之间 48 拍",
        "post48": "两笔复查后 48 拍", "before72": "任何外部信号前 72 拍",
        "blank45": "空前缀 45 拍后开始 B", "after_a": "经历完整 A 后开始 B",
    }
    lines = [
        "# 运行中首次观察的冻结行为结果", "",
        "六个出生分别比较上轮多时长组 `wide`、位置课程 `placed` 和同预算的目标前课程 `late`。"
        "B 的三张留出旧图共 2,592 局，各格包含 144 对首笔观察要求相反选门的关键历史。"
        "区间为同一批六个出生的 20,000 次配对重抽，三图及 A 的条件化支持固定。", "",
        "## 各条件下关键历史的首次选优", "",
        "表内为一次真实选门的期望正确率及 95% 区间。配对差以百分点表示。", "",
        "| B 开始条件 | `wide` | `late` | `placed` | `placed−late` | `placed−wide` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, label in labels.items():
        late = ci(differences[f"{name}/placed-late"][PRIMARY])
        wide = ci(differences[f"{name}/placed-wide"][PRIMARY])
        lines.append(f"| {label} | {hit('wide', name)} | {hit('late', name)} | {hit('placed', name)} | {late} | {wide} |")
    gate = result["registered_gates"]
    gates = (("首次外部信息前等 48 拍的改善", "early_superiority"),
             ("零等待的保留", "zero_retention"), ("末次复查后等 48 拍的保留", "post48_retention"),
             ("同时改善并保留", "joint"))
    lines.extend(("", "[方案中登记的验收条件](eval-plan.md)如下。", ""))
    for label, key in gates:
        status = "通过" if gate[key] else "未通过"
        lines.append(f"- {label}：{status}。")

    lines.extend(("", "## 相同时长、不同等待位置", "",
                  "各格为 `placed−late` 首次选优的百分点差及 95% 区间。同一出生逐格保持相同的 B 世界和抽签。", "",
                  "| 时长 | 任意外部信号前 | 已走访、首笔复查前 | 复查之间 | 目标出现前 |",
                  "|---:|---:|---:|---:|---:|"))
    for delay in ev.DELAYS:
        cells = [ci(differences[f"{slot}{delay}/placed-late"][PRIMARY]) for slot in ev.SLOTS]
        lines.append("| " + " | ".join([str(delay), *cells]) + " |")

    lines.extend(("", "## 完整 A 之后的接续", "",
                  "A 完成自主试探、实际走门和环境结算，共 45 拍，所有生内状态继续进入 B。"
                  "等长空前缀从同一出生经历 45 个零输入拍。A 对每个 B 情境使用独立固定的世界及抽样，"
                  "每对替代史共享输入。A 的动作和反馈可因身体而变。", "",
                  "| 身体 | A 真实到账 | B 首次选优差 `after_a−blank45`（百分点） | B 实收差 |",
                  "|---|---:|---:|---:|"))
    for kind in ev.KINDS:
        comparison = differences[f"{kind}/after_a-blank45"]
        lines.append(f"| `{kind}` | {summary[f'{kind}/A']['a/paid'][0]:.4f} | {ci(comparison[PRIMARY])} "
                     f"| {ci(comparison['all/pay'], factor=1, count=4)} |")
    lines.extend(("", "`placed−late` 的真实前缀与空前缀差的差为 "
                  f"{ci(differences['prefix_interaction/placed-late'][PRIMARY])} 点。", "",
                  "## 全任务到账、首笔有效与覆盖控制", "",
                  "下表按语义分开全局到账、关键历史的双对和双错，以及身体是否在覆盖后的局面仍采用旧观察。"
                  "覆盖控制中的“同门”仅改写已覆盖的首笔观察。", "",
                  "| B 条件 | 身体 | 每局期望到账 | 双对 | 双错 | 净方向 | 有效首笔选优 | 过时值指错时选优 | 最新 / 过时终点命中 | 覆盖配对同门 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"))
    for name in ("zero", "before48", "between48", "post48", "before72", "blank45", "after_a"):
        for kind in ev.KINDS:
            row = summary[f"{kind}/{name}"]
            values = [percent(row[key][0]) for key in ("critical/both", "critical/neither", "critical/direction",
                                                            "effective_first/correct", "obsolete_first_opposes/correct")]
            endpoints = " / ".join(percent(row[f"overwrite_strict/{val}_endpoint"][0]) for val in ("latest", "stale"))
            lines.append("| " + " | ".join([name, kind, f"{row['all/pay'][0]:.4f}", *values, endpoints,
                                             percent(row["overwritten_first/same_door"][0])]) + " |")
    residue = result["omission_max_probability_residue"]
    lines.extend(("", "每格均使用从回执恢复的物理路线。首笔感觉消融在四个预设格、"
                  "六个出生和三组身体中，全部重现 50% 单生选优及零净方向。"
                  f"配对原生概率的最大浮点残差为 {residue:.2e}，两套真实抽样在每对选门一致。"
                  "两套固定动作带的原生试探、走门、进房、终点及到账均与逐生命概率和路径回执相符。", "",
                  "[逐出生结果、全部配对区间、原始指纹和归档核验](eval-results.json) · [冻结协议](eval-protocol.json)"
                  " · [复算审计修订](eval-audit-amendment.json)", ""))
    store._atomic(ev.EVIDENCE / "eval-results.md", lambda path: path.write_text("\n".join(lines), encoding="utf8"))


def summarize():
    protocol = ev.register()
    support = prior.panel()
    a, a_groups, a_draws = ev.prefix_tape(support)
    draws = ev.tapes(ev.B_SEEDS, support.group)
    truth = world.oracle(support.episode)
    inputs = alternate_rows(support, truth)
    hashes, checkpoints, anchors, by_birth = {}, {}, {}, {}

    def collect(cell, scores):
        bank = by_birth.setdefault(cell, {})
        for name, score in scores.items():
            bank.setdefault(name, []).append(score)

    for kind, birth in product(ev.KINDS, ev.BIRTHS):
        raw_name = ev.raw_path(kind, birth)
        sha = prior_fit.digest(ev.checkpoint_path(kind, birth))
        checkpoints[f"{kind}/{birth}"] = sha
        hashes[raw_name.name] = prior_fit.digest(raw_name)
        with np.load(raw_name, allow_pickle=False) as raw:
            if not ev.compatible(raw, kind, birth, sha, protocol):
                raise ValueError(f"Incompatible frozen raw data {raw_name}")
            validate_inputs(raw, support, draws)
            collect(f"{kind}/A", check_a(raw, a, a_groups, a_draws))
            for name in ev.CELLS:
                collect(f"{kind}/{name}", audit_cell(raw, name, support, truth, draws, inputs, control=False))
            for name in ev.OMISSIONS:
                collect(f"{kind}/omit/{name}", audit_cell(raw, f"omit/{name}", support, truth, draws, inputs, control=True))
            if kind == "wide":
                anchor = ev.verify_old(birth, sha, raw, support)
                if anchor != dict(zip(raw["anchors"], raw["anchor_sha256"], strict=True)):
                    raise AssertionError("Previous archived provenance differs")
                anchors.update(anchor)

    differences = paired_comparisons(by_birth)
    bootstrap = np.random.default_rng(ev.BOOT_SEED).integers(len(ev.BIRTHS), size=(ev.BOOT_REPS, len(ev.BIRTHS)))

    def intervals(cells):
        return {cell: {name: scoring.point_interval(values, bootstrap) for name, values in measures.items()}
                for cell, measures in cells.items()}

    summary = intervals(by_birth)
    paired = intervals(differences)

    def gate(cell, margin):
        return all(paired[f"{cell}/placed-{other}"][PRIMARY][1] > margin for other in BASELINES)

    early, zero, post = gate("before48", 0.), gate("zero", ev.NONINFERIOR), gate("post48", ev.NONINFERIOR)
    residue = max(max(values["control/max_probability_residue"]) for cell, values in by_birth.items()
                  if "/omit/" in cell)
    result = {
        "protocol": protocol, "birth_order": ev.BIRTHS, "rows_per_birth": len(support.episode),
        "audit_amendment_sha256": prior_fit.digest(ev.AUDIT_AMENDMENT),
        "omission_max_probability_residue": residue,
        "pair_counts": {name: len(pair) for name, pair in support.pairs.items()},
        "strata_counts": {name: int(mask.sum()) for name, mask in inputs[0].items()},
        "raw_sha256": hashes, "checkpoint_sha256": checkpoints, "wide_reference_sha256": anchors,
        "summary": summary, "by_birth": by_birth, "paired_differences": paired, "differences_by_birth": differences,
        "registered_gates": {"early_superiority": early, "zero_retention": zero, "post48_retention": post,
                             "joint": early and zero and post},
    }
    store._write_json(ev.EVIDENCE / "eval-results.json", result)
    write_markdown(result)
    return result


if __name__ == "__main__":
    summarize()
