"""Frozen within-life reversal of one known site while querying an unchanged site."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
import json
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from . import receipt_order_eval as evaluation, receipt_order_fork as fork
from . import receipt_order_fit as fit, receipt_order_world as world


KIND = "independent_mixed"
EVIDENCE = world.sites.ROOT / "docs/evidence/cross-write-20261121"
DATA = world.sites.ROOT / "data/cross-write-20261121"
PLAN = EVIDENCE / "reversal-plan.md"
REGISTRATION = EVIDENCE / "reversal-protocol.json"
MODES = ("natural", "cut_reward", "cut_visual", "cut_sham", "off_route")
PREFIX_STARTS = ((6, 6), (0, 12), (12, 0), (12, 0), (0, 12), (6, 6))
TIMES = {"visual_first": (2, 10), "reward_first": (10, 2)}
BRANCHES = tuple(product(("stay", "flip"), ("old", "new")))
DRAW_SEED = 48321211
BOOTSTRAP_SEED = 48321212
BOOTSTRAPS = 20_000
PROBE_COLUMNS = ("query_right", "right_without_query", "right_with_query", "query", "door")


def panel(birth):
    scene, table, _ = world.sites.panel()
    _, group = np.unique(table[:, (0, 3, 4, 5)], axis=0, return_inverse=True)
    rng = np.random.default_rng([DRAW_SEED, birth])
    draws = rng.random((2, 5, group.max() + 1, 2), dtype=np.float32)[:, :, group]
    probes = rng.random((2, 3, group.max() + 1, 2), dtype=np.float32)[:, :, group]
    return scene, table, torch.from_numpy(draws), torch.from_numpy(probes)


def spec():
    sources = (world, world.stream, evaluation, fork)
    return dict(code=fit.digest(__file__), plan=fit.digest(PLAN), births=fit.BIRTHS, kind=KIND,
                checkpoints={birth: fit.digest(fit.path(birth, KIND)) for birth in fit.BIRTHS},
                dependencies={source.__name__: fit.digest(source.__file__) for source in sources},
                draws=DRAW_SEED, bootstrap_seed=BOOTSTRAP_SEED, bootstraps=BOOTSTRAPS,
                rows_per_birth=384, mirrors=["B=A_phys", "B=B_phys"], prefix="BABABA",
                prefix_starts=PREFIX_STARTS, post_starts=TIMES, sham_start=6, window=world.WINDOW,
                branches=BRANCHES, modes=MODES, probe_columns=PROBE_COLUMNS,
                route_columns=evaluation.COLUMNS + ("policy_door",),
                primary="prior_aligned/1/natural/flip-old", match="prior_aligned/1/natural/stay-old",
                practical_retention_margin=-.02, torch=str(torch.__version__), numpy=np.__version__)


def register():
    encoded = json.dumps(spec(), indent=2, allow_nan=False) + "\n"
    if REGISTRATION.exists():
        if REGISTRATION.read_text(encoding="utf8") != encoded:
            raise ValueError("Current inputs differ from the frozen reversal protocol")
    else:
        evaluation.store._atomic(REGISTRATION, lambda path: path.write_text(encoded, encoding="utf8"))
    return fit.digest(REGISTRATION)


def archive(birth):
    return DATA / f"reversal-{birth}.npz"


def choice(model, head, source, scene, site, draws):
    state, trace, memory = source
    ready, query, trial, pre, activity = world.stream.prepare(model, state, scene, site, draws)
    trace, memory, (key, _, _) = head.run(trace, memory, pre, activity)
    shift = (key[-1] * memory).sum(1)
    right = (head.inherited.native_gain * model.logit(trial.final) + shift).sigmoid()
    other = world.sites.body.try_side(model, ready, 1 - query.side)
    alternate = (head.inherited.native_gain * model.logit(other.final) + shift).sigmoid()
    weight = torch.where(query.side.bool(), query.probability, 1 - query.probability)
    row = (weight * right + (1 - weight) * alternate, right, query.probability, query.side)
    return (trial.final, trace, memory), (draws[:, 1] < right).long(), row


def probe(model, head, source, scene, visited, draws, dose):
    state, trace, memory = source
    rows = []
    for site in (visited, 1 - visited):
        mark = torch.full((len(scene),), site, dtype=torch.long)
        ticket = draws[site, dose]
        native = fork.prep_query(model, state, scene, mark, ticket)
        rows.append(fork.probe(head, trace, memory, native, ticket))
    return np.stack(rows)


def writes(head, trace, memory, route, starts, modes, audit):
    states, final_trace = head.trace(route, trace)
    keys = F.normalize(head.address(states), dim=-1, eps=1e-5)
    actions = head.direction(states).squeeze(-1).tanh()
    strength = head.when(torch.cat((states, route), -1)).squeeze(-1).sigmoid() * head.inherited.rate.sigmoid()
    taste = route[..., 8] - route[..., 9]
    events = torch.stack((actions, taste), -1)
    value = torch.tanh(F.linear(events, head.inherited.value_in, head.inherited.value_bias)) @ head.inherited.value_out
    visual, reward = starts
    blocks = {"cut_reward": reward, "cut_visual": visual, "cut_sham": 6}
    output = {}
    if audit:
        original_trace, original_memory, _ = head.run(trace, memory, route, None)
        torch.testing.assert_close(final_trace, original_trace, atol=0, rtol=0)
    for mode in modes:
        gate = strength.clone()
        if mode == "off_route":
            gate.zero_()
        if mode in blocks:
            index = world.ROUTE_PREFIX + blocks[mode]
            gate[index:index + world.PULSE_TICKS].zero_()
        final_memory = world.stream.compose_writes(memory, keys, gate, value)
        if audit:
            if mode == "natural":
                torch.testing.assert_close(final_memory, original_memory, atol=3e-6, rtol=0)
            stepwise = memory[:8].double()
            for key, write, val in zip(keys[:, :8].double(), gate[:, :8].double(), value[:, :8].double(), strict=True):
                stepwise = stepwise + (write * (val - (stepwise * key).sum(-1)))[:, None] * key
            torch.testing.assert_close(final_memory[:8].double(), stepwise, atol=3e-6, rtol=2e-6)
        output[mode] = (final_trace, final_memory)
    return output


def advance(model, head, prepared, policy_door, row, scene, site, shown, starts, modes, audit, forced=None):
    state, trace, memory = prepared
    door = policy_door if forced is None else forced
    invert = shown.gather(1, site[:, None]).squeeze(1) != scene.best.gather(1, site[:, None]).squeeze(1)
    route, receipt = world.route_tape(state, scene, site, door, *starts, invert)
    for pulse in route:
        state, _ = model.tick(state, pulse)
    results = writes(head, trace, memory, route, starts, modes, audit)
    rows = torch.column_stack((*row, door, receipt.room, receipt.displayed_endpoint, receipt.paid, policy_door)).numpy()
    powers = 1 << np.arange(evaluation.WORLD.PORTS, dtype=np.uint16)
    codes = route.numpy().astype(np.uint16) @ powers
    return {mode: (state, z, m) for mode, (z, m) in results.items()}, rows, codes


def verify(table, shown, site, draw, starts, rows, codes, forced=None):
    np.testing.assert_array_equal(rows[:, 8], draw[:, 1].numpy() < rows[:, 1])
    if forced is None:
        np.testing.assert_array_equal(rows[:, 4], rows[:, 8])
    else:
        np.testing.assert_array_equal(rows[:, 4], forced.numpy())
        draw = draw.clone()
        draw[:, 1] = 1 - forced.float()
    schedule = np.tile(starts, (len(table), 1))
    evaluation.verify_route(table, shown, site, draw.numpy(), schedule, world.WINDOW, False, rows[:, :8], codes)


def audit_visit(model, head, source, expected, scene, site, draw, shown, starts, row):
    invert = shown[:, site[0]] != scene.best[:, site[0]]
    state, trace, memory, receipt, _, exact, _, _ = world.visit(
        model, head, *source, scene, site, draw, *starts, invert, integrate=True)
    torch.testing.assert_close(trace, expected[1], atol=0, rtol=0)
    torch.testing.assert_close(memory, expected[2], atol=3e-6, rtol=0)
    torch.testing.assert_close(state.h, expected[0].h, atol=0, rtol=0)
    actual = torch.column_stack((exact, receipt.door, receipt.room, receipt.displayed_endpoint, receipt.paid)).numpy()
    np.testing.assert_allclose(actual, row[:, (0, 4, 5, 6, 7)], atol=3e-6, rtol=0)


@torch.inference_mode()
def collect(birth):
    registration = register()
    destination = archive(birth)
    if destination.exists():
        with np.load(destination) as prior:
            if str(prior["protocol"]) == registration:
                return
        raise ValueError(f"Archive protocol mismatch: {destination}")
    model, head, digest = evaluation.load(KIND, birth)
    if model.training or head.training or head.body_inputs:
        raise ValueError("Reversal expects a frozen sensory checkpoint")
    scene, table, draws, probes = panel(birth)
    n = len(scene)
    site_ids = [torch.full((n,), i, dtype=torch.long) for i in (0, 1)]
    raw = dict(design=table, draws=draws.numpy(), probes=probes.numpy(), protocol=registration, checkpoint=digest)
    for visited in (0, 1):
        site = site_ids[visited]
        source = (model.start(n), *head.start(n))
        initial = probe(model, head, source, scene, visited, probes, 0)
        raw[f"{visited}/initial"] = initial
        prefix = []
        for visit, starts in enumerate(PREFIX_STARTS):
            actual_site = visited ^ (visit % 2)
            draw = draws[actual_site, visit // 2]
            *source, row, codes = evaluation.actual_visit(model, head, *source, scene, site_ids[actual_site],
                                                          draw, scene.best, starts, world.WINDOW, False)
            verify(table, table[:, 1:3], actual_site, draw, starts, np.column_stack((row, row[:, 4])), codes)
            prefix.append(row)
        raw[f"{visited}/prefix"] = np.stack(prefix)
        raw[f"{visited}/zero"] = probe(model, head, source, scene, visited, probes, 0)
        prepared, first_door, first_row = choice(model, head, source, scene, site, draws[visited, 3])
        for timing, starts in TIMES.items():
            for truth, display in BRANCHES:
                new_best, shown = scene.best.clone(), scene.best.clone()
                new_best[:, visited] ^= truth == "flip"
                shown[:, visited] ^= display == "new"
                altered = replace(scene, best=new_best)
                label = f"{visited}/{timing}/{truth}-{display}"
                design = table.copy()
                design[:, 1:3] = new_best.numpy()
                first, rows, codes = advance(model, head, prepared, first_door, first_row, altered, site, shown,
                                             starts, MODES, audit=True)
                verify(design, shown.numpy(), visited, draws[visited, 3], starts, rows, codes)
                audit_visit(model, head, source, first["natural"], altered, site, draws[visited, 3], shown, starts, rows)
                raw[label + "/first_route"] = rows
                raw[label + "/first_codes"] = codes
                for mode, live in first.items():
                    condition = label + "/" + mode
                    raw[condition + "/1"] = probe(model, head, live, altered, visited, probes, 1)
                    prepared2, next_door, next_row = choice(model, head, live, altered, site, draws[visited, 4])
                    for kind, forced in (("natural", None), ("fixed", first_door)):
                        final, rows2, codes2 = advance(model, head, prepared2, next_door, next_row, altered, site,
                                                       shown, starts, (mode,), audit=mode == "natural", forced=forced)
                        verify(design, shown.numpy(), visited, draws[visited, 4], starts, rows2, codes2, forced)
                        if mode == "natural" and forced is None:
                            audit_visit(model, head, live, final[mode], altered, site, draws[visited, 4], shown, starts, rows2)
                        raw[condition + f"/2_{kind}"] = probe(model, head, final[mode], altered, visited, probes, 2)
                        raw[condition + f"/2_{kind}_route"] = rows2
                        raw[condition + f"/2_{kind}_codes"] = codes2
    evaluation.store._write_raw(destination, **raw)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--birth", type=int, choices=fit.BIRTHS)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    register()
    if args.register:
        return
    if args.birth:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        collect(args.birth)
        return
    commands = [[sys.executable, "-m", __spec__.name, "--birth", str(birth)] for birth in fit.BIRTHS]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda command: subprocess.run(command, check=True), commands))


if __name__ == "__main__":
    cli()
