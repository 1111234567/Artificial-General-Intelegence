"""Frozen closed-loop replay on three independently registered receipt schedules."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from itertools import product
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from . import motor_binding_activity as activity, motor_binding_eval as prior
from . import motor_binding_port as port, motor_binding_port_fit as fit


sites, world, policy, credit = prior.sites, prior.world, prior.policy, prior.credit
store, digest = prior.store, prior.digest
DATA = sites.ROOT / "data/delayed-binding-20261121/eval"
EVIDENCE = sites.ROOT / "docs/evidence/delayed-binding-20261121"
PLAN = EVIDENCE / "eval-plan.md"
PROTOCOL = EVIDENCE / "eval-protocol.json"
FINALS = EVIDENCE / "eval-checkpoints.json"
RESULTS = EVIDENCE / "eval-results.json"
FROZEN = ("credit", "sensory", "latch", "rekey")
NATIVE = ("fixed", "variable")
KINDS = FROZEN + NATIVE
MODES = ("live", "hidden")
TIMINGS = ("zero", "jitter", "long48")
JITTER = (0, 4, 12, 24)
BIRTHS, ORDERS, BLOCKS = prior.BIRTHS, prior.ORDERS, prior.BLOCKS
PANEL_SHAPE = prior.PANEL_SHAPE
TAPE_SEED, WAIT_SEED, BOOT_SEED, BOOT_COUNT = 91422119, 91422131, 91422141, 20000
PROBABILITY = ("query_right", "action_right_if_query_left", "action_right_if_query_right")
ROUTE = ("query", "door", "room", "endpoint", "paid")
PREFIXES = sorted({sequence[:n] for sequence in ORDERS + BLOCKS for n in range(1, len(sequence) + 1)},
                  key=lambda sequence: (len(sequence), sequence))
PROBES = ((), *BLOCKS)


def checkpoint(birth, kind):
    if kind == "credit":
        return credit.path(birth)
    if kind == "sensory":
        return fit.path(birth, "plastic")
    return activity.path(birth, kind)


def load(birth, kind):
    if kind in NATIVE:
        from . import delayed_binding_native as native

        model, _, checksum = native.load_final(birth, kind)
        return model, None, checksum
    if kind == "credit":
        model, _, checksum = credit.load(birth)
        return model, None, checksum
    if kind == "sensory":
        return fit.load(birth, "plastic")
    return activity.load(birth, kind)


def register_protocol():
    sources = (PLAN, Path(__file__), *(Path(module.__file__) for module in (
        sites, credit, world, policy, sites.body, prior, port, fit, activity, store,
    )))
    return prior.register(PROTOCOL, {
        "prior_checkpoint_sha256": {f"{kind}-{b}": digest(checkpoint(b, kind))
                                     for kind, b in product(FROZEN, BIRTHS)},
        "source_sha256": {path.name: digest(path) for path in sources},
        "births": BIRTHS, "arms": KINDS, "modes": MODES, "timings": TIMINGS,
        "orders": ORDERS, "block_orders": BLOCKS, "prefixes": PREFIXES, "probe_from": PROBES,
        "panel_shape": PANEL_SHAPE, "scene_fields": ["goal", "best_A", "best_B", "site_flip", "room_flip", "rep"],
        "tape_seed": TAPE_SEED, "wait_seed": WAIT_SEED,
        "bootstrap_seed": BOOT_SEED, "bootstrap_replicates": BOOT_COUNT,
        "jitter_ticks": JITTER, "long_ticks": 48, "blank_ticks_before_extra": 3,
        "baseline_round_ticks": sites.ROUND_TICKS, "exploration": 0,
        "probability_fields": PROBABILITY, "receipt_fields": ROUTE,
        "backend": "CPU", "threads_per_worker": 1,
        "torch": str(torch.__version__), "numpy": np.__version__,
    })


def register_finals(protocol_sha):
    from . import delayed_binding_native as native

    return prior.register(FINALS, {
        "protocol_sha256": protocol_sha, "native_source_sha256": digest(native.__file__),
        "checkpoint_sha256": {f"{kind}-{b}": load(b, kind)[2] for kind, b in product(NATIVE, BIRTHS)},
    })


def panel(birth):
    table = np.asarray(list(product(*(range(n) for n in PANEL_SHAPE))))
    _, group = np.unique(table[:, [0, 3, 4]], axis=0, return_inverse=True)
    rng = np.random.default_rng([TAPE_SEED, birth])
    tapes = rng.random((2, 5, group.max() + 1, PANEL_SHAPE[-1], 2), dtype=np.float32)
    rng = np.random.default_rng([WAIT_SEED, birth])
    mixed = np.asarray(JITTER)[rng.random(tapes.shape[:-1]).argsort(axis=-1)]
    mixed = mixed[:, :, group, table[:, -1]]
    waits = np.stack((np.zeros_like(mixed), mixed, np.full_like(mixed, 48)))
    return sites.make_game(table[:, :5]), table, torch.from_numpy(tapes[:, :, group, table[:, -1]]), waits


def physical(model, state, scene, site, door, waits, *, hide):
    room = door ^ scene.room_flip
    best = scene.best.gather(1, site[:, None]).squeeze(1)
    endpoint = torch.where(door == best, scene.goals.argmax(1), scene.goals.argmin(1))
    paid = scene.goals.gather(1, endpoint[:, None]).squeeze(1)
    state = model.advance(state, world.senses(state, door=door), 1)
    state = model.advance(state, world.senses(state, room=room), 2)
    receipt = world.senses(state, room=room) if hide else world.senses(
        state, room=room, endpoint=endpoint, paid=paid,
    )
    blank = world.senses(state)
    delays = np.unique(waits)
    if len(delays) == 1:
        state = model.advance(state, blank, 3 + int(delays[0]))
        state = model.advance(state, receipt, 2)
    else:
        pieces, indexes = [], []
        for delay in delays:
            ix = np.flatnonzero(waits == delay)
            chunk = type(state)(*(getattr(state, field.name)[ix] for field in fields(state)))
            chunk = model.advance(chunk, blank[ix], 3 + int(delay))
            pieces.append(model.advance(chunk, receipt[ix], 2))
            indexes.extend(ix)
        order = np.argsort(indexes)
        state = type(state)(*(torch.cat([getattr(p, f.name) for p in pieces])[order] for f in fields(state)))
    return state, world.Outcome(door, room, endpoint, paid)


def step(model, head, state, memory, scene, site, tape, waits, *, hide=False, probe=False):
    key = None
    if isinstance(head, activity.ActivityPort):
        marked = model.advance(state, world.senses(state, room=site ^ scene.site_flip), sites.SITE_TICKS)
        key = head.key(marked.h - state.h)
        ready = model.advance(marked, world.senses(marked, goal=scene.goals), world.GOAL_TICKS)
        ready = model.advance(ready, world.senses(ready), world.PREPARATION_TICKS)
    else:
        ready = sites.prepare(model, state, scene, site)
        if head is not None:
            key = head.key(port.marker(state, scene, site))

    q = policy.motor_p(model, ready)
    trials = policy.run_pair(model, ready)
    logits = [model.logit(trial.final) for trial in trials]
    if head is not None:
        logits = [head.logit(state, logit, key, memory) for logit in logits]
    p0, p1 = [logit.sigmoid() for logit in logits]
    query = (tape[:, 0] < q).long()
    door = (tape[:, 1] < torch.where(query.bool(), p1, p0)).long()
    probabilities = torch.column_stack((q, p0, p1))
    if probe:
        return state, memory, probabilities, torch.column_stack((query, door))

    chosen = policy.reroute.select_state(query, [trial.final for trial in trials])
    final, receipt = physical(model, chosen, scene, site, door, waits, hide=hide)
    if head is not None:
        address = key
        if isinstance(head, activity.ActivityPort) and not head.latch:
            address = F.normalize(final.h @ head.receipt_map, dim=1)
        taste = torch.zeros_like(receipt.paid) if hide else receipt.paid
        memory = head.write(memory, address, door, taste)
    route = torch.column_stack((query, door, receipt.room, receipt.endpoint, receipt.paid.long()))
    return final, memory, probabilities, route


def exact(probs):
    q, p0, p1 = np.moveaxis(probs.astype(np.float64), -1, 0)
    return (1 - q) * p0 + q * p1


def compare_reference(kind, model, head, state, memory, scene, site, tape, wait, hide):
    final, mem, p, actual = step(model, head, state, memory, scene, site, tape,
                                 np.full(len(scene), wait), hide=hide)
    if kind in NATIVE:
        from . import delayed_binding_native as native

        ref, receipt, query, action = native.visit(model, state, scene, site, tape, extra=wait, hide=hide)
    elif kind == "credit":
        ref, receipt, query, action = sites.visit(model, state, scene, site, tape, hide=hide)
    elif kind == "sensory":
        ref, ref_mem, receipt, _, ref_p = port.visit(model, head, state, memory, scene, site, tape,
                                                     mode="hidden" if hide else "natural", integrate=True)
    else:
        ref, ref_mem, receipt, _, ref_p = activity.visit(model, head, state, memory, scene, site, tape,
                                                         hidden=hide, integrate=True)
    for field in fields(ref):
        torch.testing.assert_close(getattr(final, field.name), getattr(ref, field.name), atol=2e-6, rtol=0)
    for i, field in enumerate(fields(receipt), 1):
        torch.testing.assert_close(actual[:, i], getattr(receipt, field.name).long(), atol=0, rtol=0)
    if head is None:
        torch.testing.assert_close(actual[:, 0], query.side, atol=0, rtol=0)
        torch.testing.assert_close(p[:, 0], query.probability, atol=2e-6, rtol=0)
        selected = p.gather(1, (1 + query.side)[:, None]).squeeze(1)
        torch.testing.assert_close(selected, action.probability, atol=2e-6, rtol=0)
    else:
        torch.testing.assert_close(mem, ref_mem, atol=2e-6, rtol=0)
        np.testing.assert_allclose(exact(p.numpy()), ref_p.numpy(), atol=2e-6, rtol=0)


def verify(raw, table, tape, waits):
    assigned = table[:, 1:3]
    goals = np.array(world.GOAL_ORDERS)[table[:, 0]]
    flipped = prior.flips(table)
    for pair in flipped:
        np.testing.assert_array_equal(tape[:, :, pair], tape)
        np.testing.assert_array_equal(waits[:, :, :, pair], waits)
    np.testing.assert_array_equal(np.sort(waits[1].reshape(-1, PANEL_SHAPE[-1]), axis=1),
                                  np.broadcast_to(JITTER, (waits[1].size // len(JITTER), len(JITTER))))

    worst = 0.

    def check(p, r, draws, untouched):
        nonlocal worst
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise AssertionError("Invalid frozen motor probability")
        prior.verify_choices(p, draws, r[:, :2])
        for selected in untouched:
            pair = flipped[selected]
            worst = max(worst, float(np.abs(p - p[pair]).max()))
            np.testing.assert_allclose(p, p[pair], atol=3e-6, rtol=0)
            np.testing.assert_array_equal(r[:, :min(3, r.shape[1])], r[pair, :min(3, r.shape[1])])

    for timing, mode in product(TIMINGS, MODES):
        stem = f"{timing}/{mode}"
        probabilities, routes = raw[f"{stem}/p"], raw[f"{stem}/r"]
        for i, path in enumerate(PREFIXES):
            s, local = path[-1], path[:-1].count(path[-1])
            p, r = probabilities[i], routes[i]
            untouched = [label for label in (0, 1) if mode == "hidden" or label not in path[:-1]]
            check(p, r, tape[s, local], untouched)
            _, door, room, end, paid = r.T
            correct = door == assigned[:, s]
            np.testing.assert_array_equal(room, door ^ table[:, 4])
            np.testing.assert_array_equal(end, np.where(correct, goals.argmax(1), goals.argmin(1)))
            np.testing.assert_array_equal(paid, 2 * correct - 1)
            np.testing.assert_array_equal(paid, goals[np.arange(len(table)), end])
        probe_p, probe_r = raw[f"{stem}/probe_p"], raw[f"{stem}/probe_r"]
        for i, path in enumerate(PROBES):
            for s in (0, 1):
                check(probe_p[i, s], probe_r[i, s], tape[s, 4], (0, 1) if mode == "hidden" or not path else ())
    return worst


def path(kind, birth):
    return DATA / f"{kind}-{birth}.npz"


@torch.inference_mode()
def collect(kind, birth, protocol_sha):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    scene, table, tape, waits = panel(birth)
    model, head, sha = load(birth, kind)
    for net in (model, head):
        if net is not None and (net.training or any(p.requires_grad for p in net.parameters())):
            raise AssertionError("Frozen evaluation requires a frozen graph and head")
    start = model.start(len(scene)), torch.zeros(len(scene), 2) if head is not None else None
    ports = [torch.full((len(scene),), s, dtype=torch.long) for s in (0, 1)]
    children = defaultdict(list)
    for sequence in PREFIXES:
        children[sequence[:-1]].append(sequence)

    raw = {}
    for mode in MODES:
        hide = mode == "hidden"
        for wait in ((0, 12, 48) if kind in NATIVE else (0,)):
            compare_reference(kind, model, head, *start, scene, ports[0], tape[0, 0], wait, hide)
        for timing, delay in zip(TIMINGS, waits, strict=True):
            observations, probes = {}, {}

            def roll(sequence, state, mem):
                if sequence in PROBES:
                    probes[sequence] = [step(model, head, state, mem, scene, ports[s], tape[s, 4],
                                              None, probe=True)[2:] for s in (0, 1)]
                for child in children[sequence]:
                    s, local = child[-1], sequence.count(child[-1])
                    final, written, p, r = step(model, head, state, mem, scene, ports[s], tape[s, local],
                                                 delay[s, local], hide=hide)
                    observations[child] = (p.numpy(), r.numpy().astype(np.int8))
                    roll(child, final, written)

            roll((), *start)
            stem = f"{timing}/{mode}"
            for channel, label in enumerate(("p", "r")):
                raw[f"{stem}/{label}"] = np.stack([observations[p][channel] for p in PREFIXES])
                raw[f"{stem}/probe_{label}"] = np.stack([[item[channel].numpy() for item in probes[p]]
                                                         for p in PROBES])
    tolerance = verify(raw, table, tape.numpy(), waits)
    store._write_raw(path(kind, birth), **raw, table=table, tape=tape.numpy(), waits=waits,
                     checkpoint=sha, protocol=protocol_sha, counterfactual_max_delta=tolerance)


def score(raw, table):
    assignments = table[:, 1:3]
    conflict = assignments[:, 0] != assignments[:, 1]
    previous = {sequence: i for i, sequence in enumerate(PREFIXES)}
    by_metric = defaultdict(list)
    counts = {}

    def add(key, vals):
        by_metric[key].append(np.asarray(vals))

    for timing, mode in product(TIMINGS, MODES):
        stem = f"{timing}/{mode}"
        native = exact(raw[f"{stem}/p"])
        sampled = raw[f"{stem}/r"][..., 1]
        probes = exact(raw[f"{stem}/probe_p"])
        for order in ORDERS:
            for t, s in enumerate(order):
                idx = previous[order[:t + 1]]
                local = order[:t].count(s)
                p = np.where(assignments[:, s], native[idx], 1 - native[idx])
                add(f"{stem}/previous_{local}", p)
                if local and order[t - 1] != s:
                    add(f"{stem}/switch_conflict", p[conflict])
                    add(f"{stem}/switch_conflict_signed", 2 * p[conflict] - 1)
                    add(f"{stem}/switch_conflict_sampled", (sampled[idx] == assignments[:, s])[conflict])
                    add(f"{stem}/switch_agree", p[~conflict])

        correct = np.where(assignments.T, probes, 1 - probes)
        add(f"{stem}/no_history", correct[0, :][:, conflict].flatten())
        for i, block in enumerate(BLOCKS, 1):
            earlier, recent = correct[i, block[0], conflict], correct[i, block[-1], conflict]
            add(f"{stem}/block_earlier", earlier)
            add(f"{stem}/block_recent", recent)
            add(f"{stem}/block_both", earlier * recent)
    result = {}
    for key, items in by_metric.items():
        vals = np.concatenate(items)
        result[key] = float(vals.mean())
        counts[key] = len(vals)
    return result, counts


def summarize(protocol_sha):
    finals = register_finals(protocol_sha)
    bank, archives, tolerance = defaultdict(list), {}, {}
    for kind, birth in product(KINDS, BIRTHS):
        _, _, sha = load(birth, kind)
        name = path(kind, birth)
        with np.load(name, allow_pickle=False) as raw:
            if str(raw["protocol"]) != protocol_sha or str(raw["checkpoint"]) != sha:
                raise ValueError(f"Stale replay: {name}")
            _, table, tape, waits = panel(birth)
            np.testing.assert_array_equal(raw["table"], table)
            np.testing.assert_array_equal(raw["tape"], tape.numpy())
            np.testing.assert_array_equal(raw["waits"], waits)
            tolerance[name.name] = verify(raw, table, tape.numpy(), waits)
            metrics, counts = score(raw, table)
        archives[name.name] = digest(name)
        for key, value in metrics.items():
            bank[f"{kind}/{key}"].append(value)

    def contrast(left, right, label):
        bank[label] = (np.asarray(bank[left]) - bank[right]).tolist()

    metrics = ("switch_conflict", "switch_conflict_signed", "switch_conflict_sampled",
               "block_earlier", "block_recent", "block_both")
    for kind, timing, key in product(KINDS, TIMINGS, metrics):
        live = f"{kind}/{timing}/live/{key}"
        contrast(live, f"{kind}/{timing}/hidden/{key}", f"{kind}/{timing}/live-hidden/{key}")
        if kind != "credit":
            contrast(live, f"credit/{timing}/live/{key}", f"{kind}-credit/{timing}/live/{key}")
        if kind == "variable":
            contrast(live, f"fixed/{timing}/live/{key}", f"variable-fixed/{timing}/live/{key}")
        if timing != "zero":
            contrast(live, f"{kind}/zero/live/{key}", f"{kind}/{timing}-zero/live/{key}")
    rng = np.random.default_rng(BOOT_SEED)
    draw = rng.integers(len(BIRTHS), size=(BOOT_COUNT, len(BIRTHS)))
    summary = {key: [float(np.mean(vals)), *np.quantile(np.asarray(vals)[draw].mean(1), (.025, .975)).tolist()]
               for key, vals in bank.items()}
    store._write_json(RESULTS, {"protocol_sha256": protocol_sha, "finals_sha256": finals,
                               "archives": archives, "sample_counts_per_birth": counts, "by_birth": bank,
                               "counterfactual_max_delta": tolerance, "summary": summary})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--group", choices=("prior", "native", "all"), default="all")
    parser.add_argument("--birth", type=int, choices=BIRTHS)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if (args.kind is None) != (args.birth is None):
        parser.error("--kind and --birth must be supplied together")
    DATA.mkdir(parents=True, exist_ok=True)
    protocol_sha = register_protocol()
    if args.register:
        return
    if args.summary:
        summarize(protocol_sha)
        return
    if args.kind:
        collect(args.kind, args.birth, protocol_sha)
        return
    kinds = {"prior": FROZEN, "native": NATIVE, "all": KINDS}[args.group]

    def launch(case):
        kind, birth = case
        subprocess.run([sys.executable, "-m", __spec__.name, "--kind", kind, "--birth", str(birth)], check=True)
        print(f"verified {kind}-{birth}", flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(launch, product(kinds, BIRTHS)))
    if args.group == "all":
        summarize(protocol_sha)


if __name__ == "__main__":
    main()
