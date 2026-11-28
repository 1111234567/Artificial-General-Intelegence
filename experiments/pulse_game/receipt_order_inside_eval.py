"""Evaluate and audit closed-loop receipt-order continuations of the original graph."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
from itertools import product
import json
import os
import subprocess
import sys

import numpy as np
import torch

from . import receipt_order_eval as panel
from . import receipt_order_inside as game, receipt_order_inside_fit as fit
from . import interleave_revisit_train as store
from .delayed_binding_native_audit import assert_bits


DIR = game.world.DATA / "inside-eval"
RESULT = game.world.EVIDENCE / "inside-results.json"
PROTOCOL = game.world.EVIDENCE / "inside-eval-protocol.json"
CELLS = ("near_visual_first", "near_reward_first")
MODES = ("true", "inverted", "hidden")
BOOTSTRAP_SEED, BOOTSTRAPS = 94720427, 20_000
COLUMNS = ("integrated_right", "selected_query_right", "query", "door", "room", "endpoint",
           "displayed_endpoint", "paid", "read_key_dot", "taste_key_dot", "taste_door_hit", "choice_gate")


def path(birth, arm):
    return DIR / f"{arm}-{birth}.npz"


def panel_hash():
    return hashlib.sha256(inspect.getsource(panel.panel).encode()).hexdigest()


def register():
    panels = {}
    for birth in fit.BIRTHS:
        _, table, draws, timing = panel.panel(birth)
        panels[birth] = panel.hash_arrays((table, draws, *(timing[cell][1] for cell in CELLS)))
    specification = dict(plan_sha256=fit.digest(fit.PLAN), fit_protocol_sha256=fit.digest(fit.PROTOCOL),
                         source_sha256=fit.digest(__file__), panel_function_sha256=panel_hash(),
                         shared_panel_seeds=(panel.DRAW_SEED, panel.TIMING_SEED), panel_sha256=panels,
                         orders=panel.ORDERS, arms=fit.ARMS, births=fit.BIRTHS,
                         route_timings={cell: panel.HELD_OUT[cell] for cell in CELLS}, modes=MODES,
                         columns=COLUMNS, panel_rows=384, query_exploration=0., action_exploration=0.,
                         endpoint="latent conflict, switch into previously visited place; integrate current query",
                         pooled="equal-weight mean over both directions", bootstrap_seed=BOOTSTRAP_SEED,
                         bootstrap_replicates=BOOTSTRAPS, confidence=.95, inference_threads=1)
    content = json.dumps(specification, indent=2) + "\n"
    if PROTOCOL.is_file():
        if PROTOCOL.read_text(encoding="utf8") != content:
            raise ValueError(f"Registered evaluation differs at {PROTOCOL}")
    else:
        fit.atomic(PROTOCOL, lambda tmp: tmp.write_text(content, encoding="utf8"))
    return fit.digest(PROTOCOL)


def audited_training(birth, arm):
    checkpoint = fit.path(birth, arm)
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model, head, sha = fit.initialize(birth)
    spec = fit.signature(birth, arm, model, head, sha)
    fit.validate(ck, spec)
    assert ck["step"] == fit.STEPS
    assert torch.isfinite(ck["logs"]).all() and torch.isfinite(ck["logits"]).all()
    assert (ck["logs"][:, -2:] > 0).all()
    assert ck["body_sha256"] != spec["initial_body"] and ck["head_sha256"] != spec["initial_head"]
    for name, value in head.inherited.state_dict().items():
        assert_bits(ck["head"]["inherited." + name], value)
    for name, value in model.named_buffers():
        assert_bits(ck["body"][name], value)
    changed = {name: int((ck["body"][name] != value).sum()) for name, value in model.named_parameters()}
    assert all(changed[k] > 0 for k in ("weight", "return_weight", *fit.parent.native.PLASTIC_PARAMETERS))

    optimizer = fit.parent.new_optimizer(model, head, "body")
    for key, replay in zip(("logs", "routes", "logits"), fit.update(model, head, optimizer,
                                                                 *fit.sample(birth, 1, arm)), strict=True):
        assert_bits(ck[key][0], replay)
    optimizer.load_state_dict(ck["optimizer"])
    assert game.sites.previous.optimizer_digest(optimizer) == ck["optimizer_sha256"]
    assert all(value["step"].item() == fit.STEPS for value in optimizer.state.values())

    clock, inversion_count = [], 0
    pick = game.stream.old.port.pick
    for step, route in enumerate(ck["routes"], 1):
        scene, order, uniforms, e, r, invert = fit.sample(birth, step, arm)
        clock.append(np.stack((e, r), -1))
        inversion_count += int(invert.sum())
        site, query, door, room, endpoint, displayed, paid = route.long().unbind(2)
        assert_bits(site, order)
        assert_bits(site.sum(0), torch.full((fit.BATCH,), 3))
        logit_q, logit_d = ck["logits"][step - 1].unbind(2)
        uq, ud = uniforms.unbind(2)
        q, _, lq = pick(logit_q, uq, 0.)
        d, _, ld = pick(logit_d, ud, fit.parent.EXPLORATION)
        assert_bits(query, q)
        assert_bits(door, d)
        assert_bits(room, door ^ scene.room_flip)
        best = scene.best.T.gather(0, site)
        high, low = scene.goals.argmax(1), scene.goals.argmin(1)
        good = door == best
        assert_bits(endpoint, torch.where(good, high, low))
        assert_bits(displayed, torch.where(good ^ invert, high, low))
        assert_bits(paid, 2 * good.long() - 1)
        assert_bits(paid.float(), scene.goals.T.gather(0, endpoint))
        returns = paid.float().flip((0,)).cumsum(0).flip((0,))
        advantage = (returns - returns.mean(1, keepdim=True)) * (fit.BATCH / (fit.BATCH - 1))
        policy = -((lq + ld) * advantage).mean()
        torch.testing.assert_close(policy, ck["logs"][step - 1, 1], atol=1e-7, rtol=1e-5)

    n = fit.STEPS * fit.BATCH * game.world.VISITS
    assert inversion_count == (n // 4 if arm == "independent_mixed" else 0)
    clock = np.asarray(clock)
    assert np.isin(clock, game.world.STARTS).all()
    if arm == "together_true":
        np.testing.assert_array_equal(clock[..., 0], clock[..., 1])
    else:
        for start in range(0, fit.STEPS - len(game.world.TIMES) + 1, len(game.world.TIMES)):
            block = clock[start:start + len(game.world.TIMES)]
            assert all(set(map(tuple, site)) == set(game.world.TIMES) for site in block.transpose(1, 0, 2))
    return dict(checkpoint=fit.digest(checkpoint), body_sha256=ck["body_sha256"], head_sha256=ck["head_sha256"],
                optimizer_sha256=ck["optimizer_sha256"], initial_body=spec["initial_body"],
                initial_head=spec["initial_head"], parent=sha, visits=n, inverted=inversion_count,
                route_ticks=n * game.world.ROUTE_TICKS, first_update_bitwise=True,
                seconds=ck["seconds"], body_changed=changed, last64=ck["logs"][-64:].mean(0).tolist())


def used_cells():
    return product(CELLS, MODES)


def order_times(starts, order):
    return np.stack([starts[site, order[:i].count(site)] for i, site in enumerate(order)], 1)


def label(cell, mode, order):
    return f"{cell}/{mode}/{''.join('AB'[s] for s in order)}"


def check_route(result, scene, site, uniform, inverted):
    receipt = result.receipt
    assert_bits(result.query.side, (uniform[:, 0] < result.query.probability).long())
    assert_bits(receipt.door, (uniform[:, 1] < result.probability).long())
    assert_bits(receipt.room, receipt.door ^ scene.room_flip)
    good = receipt.door == scene.best[:, site]
    high, low = scene.goals.argmax(1), scene.goals.argmin(1)
    assert_bits(receipt.endpoint, torch.where(good, high, low))
    assert_bits(receipt.displayed_endpoint, torch.where(good ^ inverted, high, low))
    assert_bits(receipt.paid, 2 * good.float() - 1)
    assert_bits(receipt.paid, scene.goals.gather(1, receipt.endpoint[:, None]).squeeze(1))


@torch.inference_mode()
def collect(birth, arm):
    model, head, sha = fit.load_final(birth, arm)
    scene, table, draws, timing = panel.panel(birth)
    assert len(table) == 384 and len(panel.ORDERS) == 4
    prefixes = {order[:i] for order in panel.ORDERS for i in range(1, len(order) + 1)}
    identities = [torch.full((len(table),), site) for site in (0, 1)]
    data = {}
    for cell, mode in used_cells():
        window, starts = timing[cell]
        assert window == game.world.WINDOW
        np.testing.assert_array_equal(starts, np.broadcast_to(starts[0, 0, 0], starts.shape))
        if mode == "hidden":
            e, r = None, None
        else:
            e, r = starts[0, 0, 0]
        inversion = torch.full((len(table),), mode == "inverted")
        by_prefix, gates_by_prefix = {}, {}

        def walk(past, state, memory):
            for site, identity in enumerate(identities):
                seq = past + (site,)
                if seq not in prefixes:
                    continue
                uniform = draws[site, past.count(site)]
                result = game.visit(model, head, state, memory, scene, identity, uniform, e, r,
                                    inversion, integrate=True)
                check_route(result, scene, site, uniform, inversion)
                receipt = result.receipt
                by_prefix[seq] = torch.column_stack((
                    result.integrated, result.probability, result.query.side, receipt.door, receipt.room,
                    receipt.endpoint, receipt.displayed_endpoint, receipt.paid, result.diagnostic)).numpy()
                gates_by_prefix[seq] = result.gate.T.numpy()
                walk(seq, result.state, result.memory)

        # With neither event delivered both directions have the same physical inputs.
        reuse_hidden = mode == "hidden" and cell != CELLS[0]
        if not reuse_hidden:
            walk((), model.start(len(table)), head.start(len(table)))
        for order in panel.ORDERS:
            if reuse_hidden:
                canonical = label(CELLS[0], mode, order)
                values, gates = (data[f"{canonical}/{k}"] for k in ("rows", "gate_by_tick"))
            else:
                values = np.stack([by_prefix[order[:i]] for i in range(1, len(order) + 1)])
                gates = np.stack([gates_by_prefix[order[:i]] for i in range(1, len(order) + 1)])
                for i, site in enumerate(order):
                    axes = (1 + site,) if site not in order[:i] else ()
                    if mode == "hidden":
                        axes = (1, 2)
                    for axis in axes:
                        actions = values[i, :, :4].reshape(6, 2, 2, 2, 2, 4, 4)
                        np.testing.assert_allclose(np.take(actions, 0, axis=axis),
                                                   np.take(actions, 1, axis=axis), atol=4e-6, rtol=0)
            name = label(cell, mode, order)
            data[f"{name}/rows"] = values
            data[f"{name}/gate_by_tick"] = gates
            data[f"{name}/clock"] = order_times(starts, order)

    for order in panel.ORDERS:
        first = data[f"{label(CELLS[0], 'true', order)}/rows"][0, :, :4]
        for cell, mode in used_cells():
            np.testing.assert_allclose(data[f"{label(cell, mode, order)}/rows"][0, :, :4], first, atol=4e-6, rtol=0)
    DIR.mkdir(parents=True, exist_ok=True)
    store._write_raw(path(birth, arm), **data, design=table, draws=draws.numpy(), checkpoint=sha,
                     fit_protocol=fit.digest(fit.PROTOCOL), protocol=fit.digest(PROTOCOL), panel=panel_hash())


def measure(birth, arm):
    measurements = defaultdict(list)
    _, table, draws, timing = panel.panel(birth)
    best = table[:, 1:3]
    conflict = best[:, 0] != best[:, 1]
    clock_index = np.arange(game.world.ROUTE_TICKS)[None, None, :]
    with np.load(path(birth, arm)) as raw:
        for key, value in (("design", table), ("draws", draws.numpy()), ("panel", panel_hash()),
                           ("protocol", fit.digest(PROTOCOL)), ("checkpoint", fit.digest(fit.path(birth, arm))),
                           ("fit_protocol", fit.digest(fit.PROTOCOL))):
            np.testing.assert_array_equal(raw[key], value)
        for cell, mode in used_cells():
            for order in panel.ORDERS:
                name = label(cell, mode, order)
                row, gates, clock = (raw[f"{name}/{key}"] for key in ("rows", "gate_by_tick", "clock"))
                np.testing.assert_array_equal(clock, order_times(timing[cell][1], order))
                assert np.isfinite(row).all() and ((gates >= 0) & (gates <= 1)).all()
                e, r = (clock.transpose(2, 1, 0)[..., None] + game.world.ROUTE_PREFIX)
                endpoint = (clock_index >= e) & (clock_index < e + game.world.PULSE_TICKS)
                taste = (clock_index >= r) & (clock_index < r + game.world.PULSE_TICKS)
                tag = f"{cell}/{mode}"
                for i, s in enumerate(order):
                    wins = (row[i, :, 7] + 1) / 2
                    expected = np.where(best[:, s], row[i, :, 0], 1 - row[i, :, 0])
                    np.testing.assert_array_equal(wins, row[i, :, 3] == best[:, s])
                    if s not in order[:i]:
                        measurements[f"{tag}/unseen_expected"].append(expected)
                    elif order[i - 1] != s:
                        measurements[f"{tag}/conflict_expected"].append(expected[conflict])
                        measurements[f"{tag}/conflict_actual"].append(wins[conflict])
                        measurements[f"{tag}/agreement_expected"].append(expected[~conflict])
                for col in COLUMNS[8:]:
                    if mode != "hidden" or not col.startswith("taste_"):
                        measurements[f"{tag}/{col}"].append(row[:, :, COLUMNS.index(col)].flatten())
                for gate_label, mask in (
                    ("endpoint_clock_gate", endpoint), ("taste_clock_gate", taste),
                    ("endpoint_only_clock_gate", endpoint & ~taste), ("taste_only_clock_gate", taste & ~endpoint),
                    ("blank_window_gate", (clock_index >= game.world.ROUTE_PREFIX) & ~endpoint & ~taste),
                    ("first_endpoint_tick_gate", clock_index == e), ("first_taste_tick_gate", clock_index == r),
                    ("second_endpoint_tick_gate", clock_index == e + 1), ("second_taste_tick_gate", clock_index == r + 1),
                    ("pre_taste_tick_gate", clock_index == r - 1), ("post_taste_tick_gate", clock_index == r + 2),
                    ("door_gate", clock_index == 0), ("room_gate", (clock_index >= 1) & (clock_index < 3)),
                ):
                    selected = gates[np.broadcast_to(mask, gates.shape)]
                    if len(selected):
                        measurements[f"{tag}/{gate_label}"].append(selected)

    effects = {k: float(np.concatenate(v).mean(dtype=np.float64)) for k, v in measurements.items()}
    for mode, metric in product(MODES, ("conflict_expected", "conflict_actual")):
        directional = [effects[f"near_{event}_first/{mode}/{metric}"] for event in ("visual", "reward")]
        effects[f"near_pooled/{mode}/{metric}"] = float(np.mean(directional))
    return effects


def summarize():
    training, values, archives = {}, {}, {}
    comparison_count = 0
    for birth in fit.BIRTHS:
        audits, checkpoints = [], []
        for arm in fit.ARMS:
            audit = audited_training(birth, arm)
            training[f"{arm}/{birth}"] = audit
            audits.append(audit)
            checkpoints.append(torch.load(fit.path(birth, arm), weights_only=True, map_location="cpu"))
            for metric, value in measure(birth, arm).items():
                values.setdefault(f"{arm}/{metric}", []).append(value)
            source = path(birth, arm)
            archives[source.name] = fit.digest(source)
            print("Native continuation verified", arm, birth, flush=True)
        a, b = audits
        for key in ("parent", "initial_body", "initial_head", "visits", "route_ticks"):
            assert a[key] == b[key]
        for key in ("routes", "logits"):
            assert_bits(checkpoints[0][key][0, 0, :, :4], checkpoints[1][key][0, 0, :, :4])
        comparison_count += 1

    for key, baseline in list(values.items()):
        if key.startswith("together_true/"):
            metric = key.removeprefix("together_true/")
            values[f"independent_mixed-together_true/{metric}"] = (
                np.asarray(values[f"independent_mixed/{metric}"]) - baseline).tolist()
    for arm, event, metric in product(fit.ARMS, ("visual", "reward", "pooled"),
                                      ("conflict_expected", "conflict_actual")):
        cell = "near_pooled" if event == "pooled" else f"near_{event}_first"
        for counterfactual in ("inverted", "hidden"):
            a, b = (values[f"{arm}/{cell}/{mode}/{metric}"] for mode in ("true", counterfactual))
            values[f"{arm}/{cell}/true-{counterfactual}/{metric}"] = (np.asarray(a) - b).tolist()
    bootstrap = np.random.default_rng(BOOTSTRAP_SEED).integers(len(fit.BIRTHS), size=(BOOTSTRAPS, len(fit.BIRTHS)))
    summary = {k: [float(np.mean(v)), *np.quantile(np.asarray(v)[bootstrap].mean(1), (.025, .975)).tolist()]
               for k, v in values.items()}
    store._write_json(RESULT, dict(summary=summary, by_birth=values, training_audit=training, archives=archives,
                                   paired_native_fits=comparison_count, columns=COLUMNS,
                                   protocol=fit.digest(PROTOCOL), source=fit.digest(__file__), panel=panel_hash(),
                                   fit_protocol=fit.digest(fit.PROTOCOL)))


def run_all(jobs):
    fit.register()
    register()
    env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    def run(case):
        birth, arm = case
        if path(birth, arm).is_file():
            try:
                measure(birth, arm)
                return
            except (AssertionError, EOFError, KeyError, OSError, ValueError):
                pass
        subprocess.run((sys.executable, "-B", "-m", __spec__.name, arm, str(birth)), env=env,
                       cwd=game.sites.ROOT, check=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(run, product(fit.BIRTHS, fit.ARMS)))
    game.sites.previous.base.prior_fit.configure("cpu")
    summarize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=fit.ARMS, nargs="?")
    parser.add_argument("birth", type=int, choices=fit.BIRTHS, nargs="?")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4))
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.jobs:
        run_all(args.jobs)
    elif args.summarize:
        register()
        game.sites.previous.base.prior_fit.configure("cpu")
        summarize()
    elif args.arm and args.birth:
        if not PROTOCOL.is_file():
            register()
        game.sites.previous.base.prior_fit.configure("cpu")
        collect(args.birth, args.arm)
        print("Native continuation evaluated", args.arm, args.birth, flush=True)
    else:
        parser.error("Use --jobs N, --summarize, or specify arm and birth")


if __name__ == "__main__":
    main()
