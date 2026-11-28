"""Frozen native behavior after matched continuation of two-site receipt credit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from . import running_start_site_order as replay


sites = replay.sites
store, credit = replay.ev.store, replay.ev.credit
world, policy = sites.world, sites.evaluation
digest = replay.digest
DATA = sites.ROOT / "data/motor-binding-20261121/eval"
EVIDENCE = sites.ROOT / "docs/evidence/motor-binding-20261121"
PLAN = EVIDENCE / "eval-plan.md"
PROTOCOL = EVIDENCE / "eval-protocol.json"
FINALS = EVIDENCE / "eval-checkpoints.json"
RESULTS = EVIDENCE / "eval-results.json"
KINDS = ("credit", "motor", "whole")
BIRTHS = replay.BIRTHS
ORDERS, MODES = replay.ORDERS, replay.MODES
BLOCKS = ((0,) * 4 + (1,) * 4, (1,) * 4 + (0,) * 4)
BLOCK_NAMES = ("A4B4", "B4A4")
AUDIT_ORDERS = BLOCKS + ((0, 1) * 3, (1, 0) * 3)
TAPE_SEED, BOOT_SEED, BOOT_COUNT = 91416327, 91416331, 20000
PANEL_SHAPE = (6, 2, 2, 2, 2, 4)
TOLERANCE = 3e-6


def register(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if not path.exists():
        sites.previous.atomic(path, lambda tmp: tmp.write_text(payload, encoding="utf8"))
    if path.read_text(encoding="utf8") != payload:
        raise ValueError(f"Registered behavior specification changed: {path}")
    return digest(path)


def register_protocol():
    sources = [PLAN, Path(__file__), *(Path(module.__file__) for module in
               (replay, replay.ev, sites, credit, world, sites.body, store, policy, policy.reroute))]
    return register(PROTOCOL, {
        "checkpoint_sha256": {str(birth): digest(credit.path(birth)) for birth in BIRTHS},
        "sources_sha256": policy.fingerprint(sites.body.__file__, sites.previous.__file__)
        | {path.name: digest(path) for path in sources},
        "arms": KINDS, "births": BIRTHS, "orders": ORDERS,
        "block_orders": dict(zip(BLOCK_NAMES, BLOCKS, strict=True)), "modes": MODES,
        "design_columns": ("goal", "best_A", "best_B", "site_marker_flip", "door_room_flip", "tape_replicate"),
        "design_shape": PANEL_SHAPE, "tape_seed_domain": TAPE_SEED, "tape_visits_per_site": 5,
        "bootstrap_seed": BOOT_SEED, "bootstrap_replicates": BOOT_COUNT,
        "probability_fields": replay.PROBABILITY_FIELDS, "receipt_fields": replay.RECEIPT_FIELDS,
        "native_round_ticks": sites.ROUND_TICKS, "exploration": 0., "backend": "CPU",
        "threads_per_worker": 1, "torch": str(torch.__version__), "numpy": np.__version__,
    })


def register_finals(protocol_sha):
    from . import motor_binding_native as native

    checkpoints = {}
    for birth, kind in product(BIRTHS, KINDS[1:]):
        _, _, sha = native.load_final(birth, kind)
        checkpoints[f"{kind}-{birth}"] = sha
    return register(FINALS, {
        "protocol_sha256": protocol_sha, "native_training_sha256": digest(native.__file__),
        "checkpoint_sha256": checkpoints,
    })


def panel(birth):
    table = np.asarray(list(product(*(range(n) for n in PANEL_SHAPE))))
    _, group = np.unique(table[:, (0, 3, 4, 5)], axis=0, return_inverse=True)
    rng = np.random.default_rng([TAPE_SEED, birth])
    tape = rng.random((2, 5, int(group.max()) + 1, 2), dtype=np.float32)
    return sites.make_game(table[:, :5]), table, torch.from_numpy(tape[:, :, group])


def flips(table):
    return tuple(np.ravel_multi_index(tuple(1 - col if i == j else col for i, col in enumerate(table.T)), PANEL_SHAPE)
                 for j in (1, 2))


class SensoryTrace:
    """Record actual native pulses on fixed replay paths."""

    def __init__(self, model):
        self.model = model
        self.pulses = []

    def __getattr__(self, name):
        return getattr(self.model, name)

    def tick(self, state, sensory, **controls):
        self.pulses.append(sensory)
        return self.model.tick(state, sensory, **controls)

    def advance(self, state, sensory, ticks):
        for _ in range(ticks):
            state, _ = self.tick(state, sensory)
        return state


def audit_visit(model, before, after, probabilities, receipts, scene, site, tape, hide):
    visit = SensoryTrace(model)
    native, receipt, query, action = sites.visit(visit, before, scene, site, tape, hide=hide)
    replay.same_state(after, native)
    actual = replay.ev.audit_visit(receipt, query, action, scene, site, tape)
    np.testing.assert_array_equal(receipts, actual.numpy())
    np.testing.assert_array_equal(probabilities[:, 0], query.probability.numpy())
    np.testing.assert_array_equal(probabilities[np.arange(len(site)), 1 + query.side.numpy()], action.probability.numpy())
    full_pulse = torch.stack(visit.pulses)
    if len(full_pulse) != sites.ROUND_TICKS:
        raise AssertionError("The native replay changed a visit's duration")
    expected = (
        (sites.SITE_TICKS, world.senses(before, room=site ^ scene.site_flip)),
        (world.GOAL_TICKS, world.senses(before, goal=scene.goals)),
        (world.PREPARATION_TICKS + world.TRIAL_TICKS, world.senses(before)),
        (1, world.senses(before, door=receipt.door)), (2, world.senses(before, room=receipt.room)),
        (3, world.senses(before)),
        (2, world.senses(before, room=receipt.room) if hide else world.senses(
            before, room=receipt.room, endpoint=receipt.endpoint, paid=receipt.paid)),
    )
    torch.testing.assert_close(full_pulse, torch.cat([pulse.expand(ticks, -1, -1) for ticks, pulse in expected]), rtol=0, atol=0)


def probes(model, state, scene, ports, tape, local):
    frozen = replace(state, **{field.name: getattr(state, field.name).clone() for field in fields(state)})
    probabilities, choices = [], []
    for label, site in enumerate(ports):
        ready = sites.prepare(model, state, scene, site)
        q = policy.motor_p(model, ready)
        left, right = policy.run_pair(model, ready)
        p0, p1 = policy.motor_p(model, left.final), policy.motor_p(model, right.final)
        query = tape[label, local, :, 0] < q
        door = tape[label, local, :, 1] < torch.where(query, p1, p0)
        probabilities.append(torch.column_stack((q, p0, p1)))
        choices.append(torch.column_stack((query, door)))
        replay.same_state(state, frozen)
    return torch.stack(probabilities).numpy(), torch.stack(choices).numpy()


def trajectories(model, scene, tape):
    schedules = ORDERS + BLOCKS
    prefixes = {order[:n] for order in schedules for n in range(1, len(order) + 1)}
    audit_prefixes = {order[:n] for order in AUDIT_ORDERS for n in range(1, len(order) + 1)}
    children = {prefix: [prefix + (label,) for label in (0, 1) if prefix + (label,) in prefixes]
                for prefix in prefixes | {()}}
    ports = (torch.zeros(len(scene), dtype=torch.long), torch.ones(len(scene), dtype=torch.long))
    initial = model.start(len(scene))
    no_history_p, no_history_choice = probes(model, initial, scene, ports, tape, 4)
    raw = {"birth/probabilities": no_history_p, "birth/choices": no_history_choice}

    for mode in MODES:
        observations = {}
        hide = mode == "hidden"

        def roll(prefix, state):
            for child in children[prefix]:
                label = child[-1]
                draws = tape[label, prefix.count(label)]
                own_site = ports[label]
                updated, probabilities, receipts = replay.next_round(model, state, scene, own_site, draws,
                                                                     hide=hide, audit=False)
                if child in audit_prefixes:
                    audit_visit(model, state, updated, probabilities, receipts, scene, own_site, draws, hide)
                observations[child] = probabilities, receipts
                if child in BLOCKS:
                    name = BLOCK_NAMES[BLOCKS.index(child)]
                    prob, choice = probes(model, updated, scene, ports, tape, 4)
                    raw[f"{mode}/{name}/probabilities"], raw[f"{mode}/{name}/choices"] = prob, choice
                roll(child, updated)

        roll((), initial)
        if set(observations) != prefixes:
            raise AssertionError("A registered history prefix was omitted")
        for channel, field in enumerate(("probabilities", "receipts")):
            for name, paths in (("A3B3", ORDERS), ("blocks", BLOCKS)):
                raw[f"{mode}/{name}/{field}"] = np.asarray([
                    [observations[order[:n]][channel] for n in range(1, len(order) + 1)] for order in paths])
    return raw, len(prefixes), len(audit_prefixes)


def verify_choices(probabilities, tape, observed):
    q, p0, p1 = np.moveaxis(probabilities, -1, 0)
    query = tape[..., 0] < q
    door = tape[..., 1] < np.where(query, p1, p0)
    np.testing.assert_array_equal(observed, np.stack((query, door), axis=-1))


def audit_data(raw, table, tape):
    if any(not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
           for name, p in raw.items() if name.endswith("probabilities")):
        raise AssertionError("Invalid native probability")
    private_pairs = flips(table)
    worst = 0.

    def null(probs, actions, changed):
        nonlocal worst
        paired = private_pairs[changed]
        delta = np.max(np.abs(probs - probs[paired]))
        worst = max(worst, float(delta))
        np.testing.assert_allclose(probs, probs[paired], atol=TOLERANCE, rtol=0)
        np.testing.assert_array_equal(actions, actions[paired])

    for changed, paired in enumerate(private_pairs):
        want = table.copy()
        want[:, changed + 1] = 1 - want[:, changed + 1]
        np.testing.assert_array_equal(table[paired], want)
        np.testing.assert_array_equal(tape[:, :, paired], tape)

    for mode, (name, paths) in product(MODES, (("A3B3", ORDERS), ("blocks", BLOCKS))):
        probabilities = raw[f"{mode}/{name}/probabilities"]
        receipts = raw[f"{mode}/{name}/receipts"]
        for row, order in enumerate(paths):
            for t, label in enumerate(order):
                local = order[:t].count(label)
                p, r = probabilities[row, t], receipts[row, t]
                verify_choices(p, tape[label, local], r[:, :2])
                if mode == "hidden":
                    for changed in (0, 1):
                        null(p, r[:, :3], changed)
                else:
                    for changed in (0, 1):
                        if changed not in order[:t]:
                            null(p, r[:, :3], changed)
        if mode == "hidden":
            for field in ("probabilities", "receipts"):
                np.testing.assert_array_equal(raw[f"live/{name}/{field}"][:, 0], raw[f"hidden/{name}/{field}"][:, 0])

    for key in ("birth", *(f"{mode}/{name}" for mode, name in product(MODES, BLOCK_NAMES))):
        p, v = raw[f"{key}/probabilities"], raw[f"{key}/choices"]
        verify_choices(p, tape[:, 4], v)
        if key == "birth" or key.startswith("hidden/"):
            for site, changed in product((0, 1), repeat=2):
                null(p[site], v[site], changed)
    return worst


def archive_path(kind, birth):
    return DATA / f"{kind}-{birth}.npz"


@torch.inference_mode()
def collect(kind, birth, protocol_sha, finals_sha):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    protocol = json.loads(PROTOCOL.read_text(encoding="utf8"))
    if digest(PROTOCOL) != protocol_sha or protocol["sources_sha256"][Path(__file__).name] != digest(__file__):
        raise ValueError("Frozen evaluation specification changed")
    if kind == "credit":
        model, _, sha = credit.load(birth)
        expected = protocol["checkpoint_sha256"][str(birth)]
    else:
        from . import motor_binding_native as native

        if digest(FINALS) != finals_sha:
            raise ValueError("Frozen final checkpoint specification changed")
        finals = json.loads(FINALS.read_text(encoding="utf8"))
        if finals["protocol_sha256"] != protocol_sha or finals["native_training_sha256"] != digest(native.__file__):
            raise ValueError("Final training specification changed")
        model, _, sha = native.load_final(birth, kind)
        expected = finals["checkpoint_sha256"][f"{kind}-{birth}"]
    if sha != expected or model.training or any(param.requires_grad for param in model.parameters()) or model.source != "live":
        raise ValueError("The loaded model differs from the registered frozen body")
    seal = "credit" if kind == "credit" else finals_sha
    target = archive_path(kind, birth)
    if target.exists():
        with np.load(target, allow_pickle=False) as previous:
            if (str(previous["checkpoint"]), str(previous["protocol"]), str(previous["seal"])) == (sha, protocol_sha, seal):
                return
    scene, table, tape = panel(birth)
    initial_parameters = sites.previous.state_digest(model.state_dict())
    raw, n_prefixes, n_audits = trajectories(model, scene, tape)
    if initial_parameters != sites.previous.state_digest(model.state_dict()):
        raise AssertionError("The frozen run changed static weights")
    leakage = audit_data(raw, table, tape.numpy())
    store._write_raw(target, **raw, design=table, draws=tape.numpy(), orders=ORDERS, blocks=BLOCKS, kind=kind, birth=birth,
                     checkpoint=sha, protocol=protocol_sha, seal=seal, max_hidden_probability_error=leakage,
                     unique_prefixes_per_mode=n_prefixes, bit_equal_native_replays_per_mode=n_audits)
    print(f"{kind} {birth}: {n_prefixes} prefixes × {len(MODES)} feedback modes verified", flush=True)


def right_probability(parts):
    q, p0, p1 = np.moveaxis(parts.astype(float), -1, 0)
    return (1. - q) * p0 + q * p1


def correct(p, best):
    return np.where(best, p, 1. - p)


def scene_strata(table):
    conflict = table[:, 1] != table[:, 2]
    return {"all": np.ones(len(table), dtype=bool), "agree": ~conflict, "conflict": conflict,
            "conflict-mark0": conflict & (table[:, 3] == 0), "conflict-mark1": conflict & (table[:, 3] == 1)}


def measures(data):
    out, counts = {}, {}
    table = data["design"]
    strata = scene_strata(table)
    local, trans = replay.event_layout()
    event_groups = {"switch-return": (trans == "switch") & (local > 0),
                    "switch-return-one-prior": (trans == "switch") & (local == 1),
                    "switch-return-two-prior": (trans == "switch") & (local == 2),
                    "same-revisit": (trans == "same") & (local > 0), "first-at-site": local == 0}
    best = table[:, 1:3].astype(bool).T
    current = best[np.asarray(ORDERS)]

    for mode in MODES:
        prob = correct(right_probability(data[f"{mode}/A3B3/probabilities"]), current)
        sample = data[f"{mode}/A3B3/receipts"][..., -1] > 0
        for (group, events), (label, scenes) in product(event_groups.items(), strata.items()):
            key = f"switch/{group}/{label}"
            counts[key] = int(events.sum() * scenes.sum())
            for method, values in (("expected", prob), ("actual", sample)):
                out[f"{mode}/{method}/{key}"] = float(values[events][:, scenes].mean())
        if mode == "hidden":
            np.testing.assert_allclose(prob.mean(axis=2), .5, rtol=0, atol=TOLERANCE)
            np.testing.assert_array_equal(sample.mean(axis=2), .5)
        else:
            np.testing.assert_allclose(prob[local == 0].mean(1), .5, rtol=0, atol=TOLERANCE)
            np.testing.assert_array_equal(sample[local == 0].mean(1), .5)

    endpoints = [("birth", "no-history", "initial"),
                 *((f"{mode}/{name}", mode, name) for mode, name in product(MODES, BLOCK_NAMES))]
    for path, mode, name in endpoints:
        prob = right_probability(data[f"{path}/probabilities"])
        sample = data[f"{path}/choices"][..., 1].astype(float)
        for method, values in (("expected", prob), ("actual", sample)):
            own = correct(values, best)
            other = correct(values[::-1], best)
            for stratum, selection in strata.items():
                key = f"dual/{name}/{stratum}"
                counts[key] = int(selection.sum())
                a, b = own[:, selection]
                for label, result in (("A", a), ("B", b), ("both", a * b),
                                      ("cue-gain", (own - other)[:, selection])):
                    out[f"{mode}/{method}/{key}/{label}"] = float(result.mean())
            if mode != "live":
                np.testing.assert_allclose(own.mean(1), .5, rtol=0, atol=TOLERANCE)
                np.testing.assert_allclose(own.prod(0).mean(), .25, rtol=0, atol=TOLERANCE)
                np.testing.assert_allclose((own - other)[:, strata["conflict"]].mean(), 0., rtol=0, atol=TOLERANCE)

    for key in tuple(out):
        if key.startswith("live/"):
            endpoint = key.removeprefix("live/")
            out[f"feedback-gain/{endpoint}"] = out[key] - out[f"hidden/{endpoint}"]
    return out, counts


def summarize(protocol_sha, finals_sha):
    protocol = json.loads(PROTOCOL.read_text(encoding="utf8"))
    finals = json.loads(FINALS.read_text(encoding="utf8"))
    bank, files = {}, {}
    for kind, birth in product(KINDS, BIRTHS):
        target = archive_path(kind, birth)
        _, table, tape = panel(birth)
        sha = (protocol["checkpoint_sha256"][str(birth)] if kind == "credit"
               else finals["checkpoint_sha256"][f"{kind}-{birth}"])
        seal = "credit" if kind == "credit" else finals_sha
        with np.load(target, allow_pickle=False) as data:
            if (str(data["kind"]), int(data["birth"]), str(data["protocol"]), str(data["checkpoint"]), str(data["seal"])) != (
                    kind, birth, protocol_sha, sha, seal):
                raise ValueError(f"Stale raw behavior in {target}")
            for key, registered in (("design", table), ("draws", tape.numpy()), ("orders", ORDERS), ("blocks", BLOCKS)):
                np.testing.assert_array_equal(data[key], registered)
            worst = audit_data({key: data[key] for key in data.files if key.count("/")}, table, tape.numpy())
            if worst != float(data["max_hidden_probability_error"]):
                raise ValueError("Archived null audit differs from replayed audit")
            values, counts = measures(data)
            files[target.name] = {"sha256": digest(target), "checkpoint_sha256": sha,
                                  "max_hidden_probability_error": worst,
                                  "unique_prefixes_per_mode": int(data["unique_prefixes_per_mode"]),
                                  "bit_equal_native_replays_per_mode": int(data["bit_equal_native_replays_per_mode"])}
        for key, value in values.items():
            bank.setdefault(f"{kind}/{key}", []).append(value)
    for top, bottom in (("motor", "credit"), ("whole", "credit"), ("whole", "motor")):
        for key in values:
            bank[f"{top}-minus-{bottom}/{key}"] = (np.array(bank[f"{top}/{key}"]) - bank[f"{bottom}/{key}"]).tolist()
    indices = np.random.default_rng(BOOT_SEED).integers(len(BIRTHS), size=(BOOT_COUNT, len(BIRTHS)))
    summary = {}
    for key, values in bank.items():
        arr = np.asarray(values)
        summary[key] = [float(arr.mean()), *np.quantile(arr[indices].mean(1), (.025, .975)).tolist()]
    store._write_json(RESULTS, dict(protocol_sha256=protocol_sha, finals_sha256=finals_sha, births=BIRTHS,
                                   counts_per_birth=counts, archives=files, by_birth=bank, summary=summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--birth", type=int, choices=BIRTHS)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        collect(args.kind, args.birth, *args.worker)
        return
    protocol_sha = register_protocol()
    print(f"Behavior protocol {protocol_sha}", flush=True)
    if args.register:
        return
    finals_sha = "credit" if args.kind == "credit" and not args.summarize else register_finals(protocol_sha)
    if args.summarize:
        summarize(protocol_sha, finals_sha)
        return
    arms = (args.kind,) if args.kind else KINDS
    births = (args.birth,) if args.birth else BIRTHS

    def run(case):
        kind, birth = case
        subprocess.run([sys.executable, "-m", __spec__.name, "--kind", kind, "--birth", str(birth),
                        "--worker", protocol_sha, finals_sha], check=True)

    with ThreadPoolExecutor(args.jobs) as workers:
        list(workers.map(run, product(arms, births)))
    if not (args.kind or args.birth):
        summarize(protocol_sha, finals_sha)


if __name__ == "__main__":
    main()
