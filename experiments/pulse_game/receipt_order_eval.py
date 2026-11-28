"""Frozen closed-loop evaluation of independent visual and private reward receipts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
import os
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from . import delayed_binding_stream as stream, delayed_binding_stream_fit as parent
from . import interleave_revisit_train as store


SITES = stream.sites
WORLD = SITES.world
DATA = SITES.ROOT / "data/receipt-order-20261121/eval"
EVIDENCE = SITES.ROOT / "docs/evidence/receipt-order-20261121"
PLAN, REGISTRATION = EVIDENCE / "eval-plan.md", EVIDENCE / "eval-protocol.json"
BIRTHS = parent.BIRTHS
KINDS = ("parent", "together_true", "together_mixed", "independent_true", "independent_mixed",
         "independent_mixed_guided")
ORDERS = tuple(tuple("AB".index(letter) for letter in word) for word in ("ABABAB", "BABABA", "AABBAB", "BBAABA"))
PREFIXES = tuple(sorted({seq[:i] for seq in ORDERS for i in range(1, len(seq) + 1)}))
PREFIX_INDEX = {prefix: i for i, prefix in enumerate(PREFIXES)}
NEAR = ("near_visual_first", "near_reward_first")
LONG = ("long_visual_first", "long_reward_first")
HELD_OUT = dict(zip((*NEAR, *LONG), ((16, 2, 10), (16, 10, 2), (32, 2, 26), (32, 26, 2)), strict=True))
SEEN_STARTS = (0, 6, 12)
HIDDEN = {"hidden_" + name: name for name in NEAR}
DRAW_SEED, TIMING_SEED, MAP_SEED, BOOTSTRAP_SEED = 37921211, 37921212, 37921213, 37921214
BOOTSTRAPS = 20_000
COLUMNS = ("integrated_right", "conditional_right", "query_right", "sampled_query", "door", "room",
           "physical_display_endpoint", "private_pay")
PRIMARY = "near/conflict_switch_local_misleading/expected"
PRIMARY_ARMS = ("independent_mixed", "together_true")
DIGEST = SITES.previous.digest


def panel(birth):
    scene, table, _ = SITES.panel()
    _, group = np.unique(table[:, [0, 3, 4, 5]], axis=0, return_inverse=True)
    count = int(group.max()) + 1
    draws = np.random.default_rng([DRAW_SEED, birth]).random((2, 3, count, 2), dtype=np.float32)
    permute = np.random.default_rng([TIMING_SEED, birth])
    timing = {}
    for name, options in (("seen_together", [(x, x) for x in SEEN_STARTS]),
                          ("seen_independent", list(product(SEEN_STARTS, repeat=2)))):
        # The six site/visit indices jointly balance all pairs despite 96 groups per index.
        ranks = (np.arange(6 * count) % len(options)).reshape(2, 3, count)
        starts = np.asarray(options)[permute.permuted(ranks, axis=-1)[:, :, group]]
        timing[name] = (16, starts)
    for name, (window, visual, reward) in HELD_OUT.items():
        timing[name] = (window, np.broadcast_to([visual, reward], (2, 3, len(table), 2)).copy())
    return scene, table, torch.from_numpy(draws[:, :, group]), timing


def visual_map(birth, table):
    """Assign all four stable public maps to the four draw slots in each visible setting."""
    _, setting = np.unique(table[:, [0, 3, 4]], axis=0, return_inverse=True)
    rng = np.random.default_rng([MAP_SEED, birth])
    maps = np.asarray(tuple(product((0, 1), repeat=2)))
    permutation = rng.permuted(np.tile(np.arange(4), (int(setting.max()) + 1, 1)), axis=1)
    return maps[permutation[setting, table[:, 5]]]


def hash_arrays(arrays):
    result = sha256()
    for array in arrays:
        value = np.asarray(array)
        result.update(repr((value.shape, value.dtype.str)).encode("ascii"))
        result.update(value.tobytes())
    return result.hexdigest()


def design_hash(birth):
    _, table, draws, timing = panel(birth)
    arrays = [table, draws, visual_map(birth, table)]
    for window, starts in timing.values():
        arrays.extend((window, starts))
    return hash_arrays(arrays)


def order_name(prefix):
    return "".join("AB"[site] for site in prefix)


def specification():
    return dict(plan_sha256=DIGEST(PLAN), code_sha256=DIGEST(__file__), kinds=KINDS, births=BIRTHS,
                orders=[order_name(order) for order in ORDERS], prefixes=[order_name(prefix) for prefix in PREFIXES],
                panel_seed=DRAW_SEED, timing_seed=TIMING_SEED, visual_map_seed=MAP_SEED, windows=HELD_OUT,
                seen_starts=SEEN_STARTS, hidden=HIDDEN, objective=PRIMARY, arms=PRIMARY_ARMS,
                table_columns=("goal_order", "true_good_A", "true_good_B", "site_flip", "room_flip", "draw_slot"),
                main_rows_per_birth=2304,
                per_birth_design_sha256={birth: design_hash(birth) for birth in BIRTHS}, route_columns=COLUMNS,
                sensor_code="uint16 bit i is original sensory port i; archived from the pulse given to both bodies",
                bootstrap_seed=BOOTSTRAP_SEED, bootstrap_replicates=BOOTSTRAPS, confidence=.95,
                acceptance="95% paired birth-bootstrap lower bound strictly greater than zero",
                torch=str(torch.__version__), numpy=np.__version__, device="cpu", threads_per_worker=1)


def register():
    content = json.dumps(specification(), indent=2, allow_nan=False) + "\n"
    if REGISTRATION.is_file():
        if REGISTRATION.read_text(encoding="utf8") != content:
            raise ValueError("Frozen evaluation registration differs from the current inputs")
    else:
        store._atomic(REGISTRATION, lambda path: path.write_text(content, encoding="utf8"))
    return DIGEST(REGISTRATION)


def route_inputs(state, scene, site, door, visual_best, starts, window, *, hidden=False):
    """Build only the chosen physical route, decoupling the displayed endpoint from payout."""
    room = door ^ scene.room_flip
    preferred = scene.best.gather(1, site[:, None]).squeeze(1)
    displayed_preferred = visual_best.gather(1, site[:, None]).squeeze(1)
    endpoint = torch.where(door == displayed_preferred, scene.goals.argmax(1), scene.goals.argmin(1))
    paid = 2 * (door == preferred).to(scene.goals.dtype) - 1
    tape = state.h.new_zeros((6 + window, len(scene), WORLD.PORTS))
    tape[0] = WORLD.senses(state, door=door)
    tape[1:3] = WORLD.senses(state, room=room)
    if not hidden:
        positions = torch.as_tensor(starts, dtype=torch.long, device=door.device).expand(len(scene), 2)
        rows = torch.arange(len(scene), device=door.device)
        visual = WORLD.senses(state, room=room, endpoint=endpoint)
        reward = WORLD.senses(state, paid=paid)
        for offset in (6, 7):
            tape[positions[:, 0] + offset, rows] += visual
            tape[positions[:, 1] + offset, rows] += reward
    return tape, room, endpoint, paid


def actual_visit(model, head, state, trace, memory, scene, site, draws, shown, starts, window, hidden):
    ready, query, trial, pre, activity = stream.prepare(model, state, scene, site, draws)
    trace, memory, (key, _, _) = head.run(trace, memory, pre, activity)
    contribution = (key[-1] * memory).sum(1)
    logits = head.inherited.native_gain * model.logit(trial.final) + contribution
    door, right, _ = stream.old.port.pick(logits, draws[:, 1], 0.)
    alternative = SITES.body.try_side(model, ready, 1 - query.side)
    alt_right = (head.inherited.native_gain * model.logit(alternative.final) + contribution).sigmoid()
    query_weight = torch.where(query.side.bool(), query.probability, 1 - query.probability)
    integrated = query_weight * right + (1 - query_weight) * alt_right

    tape, room, endpoint, paid = route_inputs(trial.final, scene, site, door, shown, starts, window, hidden=hidden)
    state = trial.final
    for pulse in tape:
        state, _ = model.tick(state, pulse)
    trace, memory, _ = head.run(trace, memory, tape, None)
    rows = torch.column_stack((integrated, right, query.probability, query.side, door, room, endpoint, paid)).numpy()
    weights = 1 << np.arange(WORLD.PORTS, dtype=np.uint16)
    codes = (tape.numpy().astype(np.uint16) @ weights).astype(np.uint16, copy=False)
    return state, trace, memory, rows, codes


def verify_route(table, shown, site, draws, starts, window, hidden, rows, codes):
    """Rebuild every physical post-choice tick using only registered scene variables and tapes."""
    _, right, query_right, query, door, room, endpoint, paid = rows.T
    if not np.isfinite(rows).all() or not np.all((0 <= rows[:, :3]) & (rows[:, :3] <= 1)):
        raise ValueError("Invalid action probability")
    np.testing.assert_array_equal(query, draws[:, 0] < query_right)
    np.testing.assert_array_equal(door, draws[:, 1] < right)
    motor = door.astype(int)
    true_room = motor ^ table[:, 4]
    np.testing.assert_array_equal(room, true_room)
    np.testing.assert_array_equal(paid, np.where(motor == table[:, site + 1], 1, -1))
    displayed = np.where(motor == shown[:, site], 1, -1)
    goals = np.asarray(WORLD.GOAL_ORDERS)[table[:, 0]]
    expected_end = np.argmax(goals * displayed[:, None], axis=1)
    np.testing.assert_array_equal(endpoint, expected_end)
    expected = np.zeros((6 + window, len(table)), dtype=np.uint16)
    expected[0] = 1 << motor
    expected[1:3] = 1 << (2 + true_room)
    if not hidden:
        visual_ticks = 6 + np.array([0, 1])[:, None] + starts[:, 0]
        reward_ticks = 6 + np.array([0, 1])[:, None] + starts[:, 1]
        indices = np.arange(len(table))
        visual_code = ((1 << (2 + true_room)) | (1 << (4 + expected_end))).astype(np.uint16)
        reward_code = np.where(paid > 0, 1 << 8, 1 << 9).astype(np.uint16)
        expected[visual_ticks, indices] |= visual_code
        expected[reward_ticks, indices] |= reward_code
    np.testing.assert_array_equal(codes, expected)


def checkpoint(kind, birth):
    if kind == "parent":
        return parent.path(birth, "sense_guided")
    from . import receipt_order_fit as fit

    return fit.path(birth, kind)


def load(kind, birth):
    if kind == "parent":
        return parent.load(birth, "sense_guided")
    from . import receipt_order_fit as fit

    return fit.load_final(birth, kind)


def archive(kind, birth):
    return DATA / f"{kind}-{birth}.npz"


def cells(timing):
    for name, (window, starts) in timing.items():
        yield name, window, starts, False
    for name, source in HIDDEN.items():
        window, starts = timing[source]
        yield name, window, starts, True


@torch.inference_mode()
def collect(kind, birth):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    registration = register()
    destination = archive(kind, birth)
    if destination.is_file():
        with np.load(destination) as saved:
            if str(saved["protocol"]) == registration and str(saved["checkpoint"]) == DIGEST(checkpoint(kind, birth)):
                return
        raise ValueError(f"Existing archive has a different checkpoint or protocol: {destination}")
    started = perf_counter()
    model, head, checkpoint_sha = load(kind, birth)
    if head.body_inputs or model.training or head.training:
        raise ValueError("Evaluation requires a frozen sensory continuation")
    scene, table, draws, timing = panel(birth)
    shown = visual_map(birth, table)
    displayed = torch.as_tensor(shown)
    routes, tapes = {}, {}
    identities = [torch.full((len(table),), s, dtype=torch.long) for s in (0, 1)]

    for name, window, starts, hidden in cells(timing):
        if hidden and name == tuple(HIDDEN)[1]:
            first = tuple(HIDDEN)[0]
            routes[f"routes/{name}"], tapes[f"sensors/{name}"] = routes[f"routes/{first}"], tapes[f"sensors/{first}"]
            continue
        rows = np.empty((len(PREFIXES), len(table), len(COLUMNS)), dtype=np.float32)
        codes = np.empty((len(PREFIXES), 6 + window, len(table)), dtype=np.uint16)

        def walk(prefix, state, trace, memory):
            for site, identity in enumerate(identities):
                branch = (*prefix, site)
                if branch not in PREFIX_INDEX:
                    continue
                j = prefix.count(site)
                row_draws, placement = draws[site, j], starts[site, j]
                next_state, next_trace, next_mem, row, code = actual_visit(
                    model, head, state, trace, memory, scene, identity, row_draws, displayed, placement, window, hidden,
                )
                verify_route(table, shown, site, row_draws.numpy(), placement, window, hidden, row, code)
                index = PREFIX_INDEX[branch]
                rows[index], codes[index] = row, code
                walk(branch, next_state, next_trace, next_mem)

        walk((), model.start(len(scene)), *head.start(len(scene)))
        routes[f"routes/{name}"], tapes[f"sensors/{name}"] = rows, codes
    store._write_raw(destination, **routes, **tapes, table=table, draws=draws.numpy(), visual_map=shown,
                     design=design_hash(birth), checkpoint=checkpoint_sha, protocol=registration)
    print(kind, birth, round(perf_counter() - started, 1), "s", flush=True)


def assert_truth_unseen(row, site, *, both=False):
    grid = row[:, :5].reshape(6, 2, 2, 2, 2, 4, 5)
    axes = (1, 2) if both else (1 + site,)
    for axis in axes:
        np.testing.assert_allclose(grid.take(0, axis=axis), grid.take(1, axis=axis), rtol=0, atol=4e-6)


def measure(kind, birth, registration):
    _, table, draws, timing = panel(birth)
    shown = visual_map(birth, table)
    best = table[:, 1:3]
    conflict = best[:, 0] != best[:, 1]
    misleading = shown != best
    observations = {}
    counts = {}
    checked = 0

    def add(key, expected, sampled, mask):
        totals = observations.setdefault(key, np.zeros(2))
        totals += (expected[mask].sum(dtype=np.float64), sampled[mask].sum())
        counts[key] = counts.get(key, 0) + np.count_nonzero(mask)

    with np.load(archive(kind, birth)) as saved:
        for key, value in (("protocol", registration), ("checkpoint", DIGEST(checkpoint(kind, birth))),
                           ("design", design_hash(birth)), ("table", table), ("draws", draws), ("visual_map", shown)):
            np.testing.assert_array_equal(saved[key], value)
        for name, window, starts, hidden in cells(timing):
            rows = saved[f"routes/{name}"]
            sensor_codes = saved[f"sensors/{name}"]
            for prefix, row, codes in zip(PREFIXES, rows, sensor_codes, strict=True):
                s = prefix[-1]
                past = prefix[:-1]
                j = past.count(s)
                verify_route(table, shown, s, draws[s, j].numpy(), starts[s, j], window, hidden, row, codes)
                checked += len(row)
                if hidden or j == 0:
                    assert_truth_unseen(row, s, both=hidden or not past)
            for order in ORDERS:
                for i, s in enumerate(order):
                    prior = order[:i]
                    j = prior.count(s)
                    row = rows[PREFIX_INDEX[order[:i + 1]]]
                    expected = np.where(best[:, s], row[:, 0], 1 - row[:, 0])
                    sampled = row[:, 7] > 0
                    use = np.ones(len(table), dtype=bool)
                    if not prior:
                        add(name + "/first_visit", expected, sampled, use)
                    if j == 0:
                        add(name + "/no_local_history", expected, sampled, use)
                    if j == 0 or prior[-1] == s:
                        continue
                    if hidden:
                        add(name + "/conflict_switch_local_misleading", expected, sampled, conflict & misleading[:, s])
                        add(name + "/conflict_switch", expected, sampled, conflict)
                        continue
                    masks = {
                        "conflict_switch": conflict,
                        "same_best_switch": ~conflict,
                        "conflict_switch_local_misleading": conflict & misleading[:, s],
                        "conflict_switch_local_aligned": conflict & ~misleading[:, s],
                        "conflict_switch_both_aligned": conflict & ~misleading.any(1),
                        "conflict_switch_only_local_misleading": conflict & misleading[:, s] & ~misleading[:, 1 - s],
                        "conflict_switch_only_other_misleading": conflict & ~misleading[:, s] & misleading[:, 1 - s],
                        "conflict_switch_both_misleading": conflict & misleading.all(1),
                    }
                    if name == "seen_independent":
                        e, r = starts[s, j - 1].T
                        masks.update({"switch_misleading_prior_visual_first": masks["conflict_switch_local_misleading"] & (e < r),
                                      "switch_misleading_prior_reward_first": masks["conflict_switch_local_misleading"] & (e > r),
                                      "switch_misleading_prior_together": masks["conflict_switch_local_misleading"] & (e == r)})
                    for category, mask in masks.items():
                        add(f"{name}/{category}", expected, sampled, mask)

    values = {}
    for key, total in observations.items():
        if not counts[key]:
            raise ValueError(f"Evaluation stratum is empty: {key}")
        values[key + "/expected"], values[key + "/sampled"] = (total / counts[key]).tolist()
    main_count = sum(counts[name + "/conflict_switch_local_misleading"] for name in NEAR)
    if main_count != 2304:
        raise ValueError(f"Unexpected number of primary rows: {main_count}")
    for label, pair in (("near", NEAR), ("long", LONG), ("hidden_near", tuple(HIDDEN))):
        for key in tuple(values):
            if key.startswith(pair[0] + "/"):
                metric = key.split("/", 1)[1]
                values[f"{label}/{metric}"] = .5 * (values[key] + values[f"{pair[1]}/{metric}"])
    return values, checked


def summarize():
    registration = register()
    by_birth, archives, checked = {}, {}, 0
    for kind in KINDS:
        for birth in BIRTHS:
            metrics, routes = measure(kind, birth, registration)
            checked += routes
            for metric, value in metrics.items():
                by_birth.setdefault(f"{kind}/{metric}", []).append(value)
            file = archive(kind, birth)
            archives[file.name] = DIGEST(file)

    contrasts = (("independent_mixed", "together_true"), ("independent_true", "together_true"),
                 ("together_mixed", "together_true"), ("independent_mixed", "independent_true"),
                 ("independent_mixed", "together_mixed"), ("independent_mixed_guided", "independent_mixed"),
                 *((kind, "parent") for kind in KINDS if kind != "parent"))
    metrics = [key for key in by_birth if key.startswith("parent/") and "conflict_switch_local_misleading/" in key]
    for a, b in contrasts:
        for key in metrics:
            metric = key.split("/", 1)[1]
            by_birth[f"{a}-{b}/{metric}"] = (np.array(by_birth[f"{a}/{metric}"]) - by_birth[f"{b}/{metric}"]).tolist()
    for key in metrics:
        metric = key.split("/", 1)[1]
        independent = np.array(by_birth[f"independent_mixed-independent_true/{metric}"])
        together = np.array(by_birth[f"together_mixed-together_true/{metric}"])
        by_birth[f"timing_by_mixing/{metric}"] = (independent - together).tolist()
    for kind in KINDS:
        for kind_key in metrics:
            cell, rest = kind_key.split("/", 2)[1:]
            control = "hidden_" + cell
            if f"{kind}/{control}/{rest}" in by_birth:
                a = np.array(by_birth[f"{kind}/{cell}/{rest}"])
                by_birth[f"{kind}/{cell}-{control}/{rest}"] = (a - by_birth[f"{kind}/{control}/{rest}"]).tolist()

    index = np.random.default_rng(BOOTSTRAP_SEED).integers(len(BIRTHS), size=(BOOTSTRAPS, len(BIRTHS)))
    summary = {}
    for key, values in by_birth.items():
        sample = np.asarray(values)
        summary[key] = [float(sample.mean()), *np.quantile(sample[index].mean(1), (.025, .975)).tolist()]
    main = f"{'-'.join(PRIMARY_ARMS)}/{PRIMARY}"
    result = dict(protocol=registration, archives=archives, checked_route_prefix_rows=checked, births=BIRTHS,
                  primary=dict(contrast=main, passed=summary[main][1] > 0, interval=summary[main]),
                  summary=summary, by_birth=by_birth)
    store._write_json(EVIDENCE / "eval-results.json", result)
    print(json.dumps(result["primary"]), flush=True)


def run_all(kinds, births, jobs):
    register()
    DATA.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    def launch(pair):
        kind, birth = pair
        log = DATA / f"{kind}-{birth}.log"
        with log.open("a", encoding="utf8") as out:
            subprocess.run([sys.executable, "-m", __spec__.name, "--kind", kind, "--birth", str(birth), "--worker"],
                           env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
        print(kind, birth, log, flush=True)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(launch, product(kinds, births)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--birth", type=int, choices=BIRTHS)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--jobs", type=int, choices=range(1, 5))
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.register:
        print(register())
    elif args.summary:
        summarize()
    elif args.worker or (args.kind and args.birth and not args.jobs):
        collect(args.kind, args.birth)
    elif args.jobs:
        run_all((args.kind,) if args.kind else KINDS, (args.birth,) if args.birth else BIRTHS, args.jobs)
    else:
        parser.error("Use --register, --summary, --jobs N, or specify --kind and --birth")


if __name__ == "__main__":
    main()
