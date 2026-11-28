"""Evaluate the frozen running-start courses with native action and settlement."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from . import demand_recall_eval as prior
from . import demand_recall_model as circuit
from . import double_visit_world as world
from . import interleave_revisit_train as store
from . import reroute_eval as reroute
from . import wait_curriculum_eval as prior_eval
from . import wait_curriculum_fit as prior_fit


ROOT = prior.ROOT
DATA = ROOT / "data/running-start-20261121"
EVIDENCE = ROOT / "docs/evidence/running-start-20261121"
PLAN = EVIDENCE / "eval-plan.md"
PROTOCOL = EVIDENCE / "eval-protocol.json"
AUDIT_AMENDMENT = EVIDENCE / "eval-audit-amendment.json"
KINDS = ("wide", "placed", "late")
BIRTHS = prior_eval.BIRTHS
B_SEEDS = (901721083, 901721121)
A_WORLD_SEED = 901720913
A_MOTOR_SEED = 901721013
BOOT_SEED = 901721193
BOOT_REPS = 20_000
NONINFERIOR = -.025
TRAJECTORY = (world.HISTORY_TICKS, world.GOAL_TICKS + world.PREPARATION_TICKS,
              world.TRIAL_TICKS, world.COMMIT_TICKS)
A_TICKS = sum(TRAJECTORY)
FIRST_REVISION = 2 * world.VISIT_TICKS
SECOND_REVISION = FIRST_REVISION + world.INSPECTION_TICKS
DELAYS = (6, 24, 48)
SLOTS = {"before": 0, "pre_revision": FIRST_REVISION,
         "between": SECOND_REVISION, "post": world.HISTORY_TICKS}
CELLS = ("zero", *(f"{slot}{delay}" for slot in SLOTS for delay in DELAYS),
         "before72", "blank45", "after_a")
OMISSIONS = ("zero", "before48", "blank45", "after_a")
ANCHOR_KEYS = ("query_p", "action_p", "exit", "current")


def raw_path(kind, birth):
    return DATA / f"eval-{kind}-{birth}.npz"


def checkpoint_path(kind, birth):
    if kind == "wide":
        return prior_fit.destination(birth, "wide")
    return DATA / "fit" / kind / f"seed-{birth}" / "final.pt"


def load(kind, birth):
    if kind == "wide":
        return prior_fit.load_final(birth, "wide")
    from . import running_start_fit as fit

    return fit.load_final(birth, kind)


def specification():
    fingerprint = prior.fingerprint(circuit.__file__, prior_fit.__file__)
    paths = (PLAN, Path(__file__), Path(prior_eval.__file__), Path(store.__file__),
             Path(__file__).with_name("running_start_eval_report.py"))
    fingerprint.update({p.relative_to(ROOT).as_posix(): prior_eval.parent.digest(p) for p in paths})
    return {
        "births": BIRTHS, "arms": KINDS, "cells": CELLS, "omitted_first_revision_cells": OMISSIONS,
        "rows": 2592, "critical_pairs": 144, "heldout_old_maps": (1, 2, 5),
        "silent_delay_offsets": SLOTS, "matched_delays": DELAYS,
        "a": {"world_seed": A_WORLD_SEED, "motor_seed": A_MOTOR_SEED, "contexts": 48,
              "ticks_by_phase": TRAJECTORY, "ticks": A_TICKS},
        "b_motor_seeds": B_SEEDS, "bootstrap_seed": BOOT_SEED, "bootstrap_draws": BOOT_REPS,
        "first_correct_noninferiority_margin": NONINFERIOR, "source_sha256": fingerprint,
        "torch": str(torch.__version__), "numpy": np.__version__, "threads": 1,
    }


def register():
    content = json.dumps(specification(), indent=2, ensure_ascii=False) + "\n"
    if PROTOCOL.exists():
        registered = PROTOCOL.read_text(encoding="utf8")
        if registered != content:
            check_amendment(json.loads(registered), json.loads(content))
    else:
        store._atomic(PROTOCOL, lambda path: path.write_text(content, encoding="utf8"))
    return prior_eval.parent.digest(PROTOCOL)


def check_amendment(registered, current):
    if not AUDIT_AMENDMENT.is_file():
        raise ValueError(f"Inputs differ from the frozen evaluation protocol {PROTOCOL}")
    amendment = json.loads(AUDIT_AMENDMENT.read_text(encoding="utf8"))
    if amendment["protocol_sha256"] != prior_eval.parent.digest(PROTOCOL):
        raise ValueError("The report amendment refers to another protocol")
    frozen = registered["source_sha256"]
    actual = current["source_sha256"]
    for file, pair in amendment["source_sha256"].items():
        if (frozen[file], actual[file]) != (pair["before"], pair["after"]):
            raise ValueError(f"The report amendment hashes disagree for {file}")
        actual[file] = frozen[file]
    if current != registered:
        raise ValueError(f"Evaluation changed outside of the audited amendment: {PROTOCOL}")


def tapes(seeds, group):
    count = int(group.max()) + 1
    return np.stack([
        np.column_stack([np.random.default_rng(child).random(count, dtype=np.float32)[group]
                         for child in np.random.SeedSequence(seed).spawn(2)])
        for seed in seeds
    ])


def prefix_tape(support):
    e = support.episode
    context = np.column_stack((support.map_id, e.door_rooms, e.visit_order, e.inspected_rooms))
    _, group = np.unique(context, axis=0, return_inverse=True)
    count = int(group.max()) + 1
    if count != 48:
        raise AssertionError("The fixed prefix panel changed")
    for pair in support.pairs.values():
        np.testing.assert_array_equal(group[pair[:, 0]], group[pair[:, 1]])
    scene = world.scenes(A_WORLD_SEED, count)
    if world.heldout_map(scene).any():
        raise AssertionError("A must use the course's even old maps")
    draws, = tapes((A_MOTOR_SEED,), np.arange(count))
    return scene, group, torch.from_numpy(draws)


class PulseReceipt:
    """Record only the actual external inputs and native starts of an A route."""

    def __init__(self, model):
        self.model = model
        self.starts = 0
        self.pulses = []

    def __getattr__(self, name):
        return getattr(self.model, name)

    def start(self, rows):
        self.starts += 1
        return self.model.start(rows)

    def advance(self, state, pulse, ticks):
        self.pulses.extend([pulse] * ticks)
        return self.model.advance(state, pulse, ticks)

    def tick(self, state, pulse, **kwargs):
        self.pulses.append(pulse)
        return self.model.tick(state, pulse, **kwargs)


def prefix_a(model, scene, draws):
    traced = PulseReceipt(model)
    history, receipt = world.history(traced, scene, return_receipts=True)
    prepared = world.prepare(traced, scene, shared=history)
    request = world.select(traced, prepared, draws[:, 0], 0.)
    trial = circuit.try_side(traced, prepared, request.side)
    decision = world.select(traced, trial.final, draws[:, 1], 0.)
    state, physical = world.settle(traced, trial.final, scene, decision, return_state=True)
    prior.prior.check_settle(world.oracle(scene), decision, physical)

    zero = world.senses(state)
    goal = world.senses(state, goal=scene.goals)
    door = world.senses(state, door=physical.door)
    room = world.senses(state, room=physical.room)
    reward = world.senses(state, room=physical.room, endpoint=physical.endpoint, paid=physical.paid)
    expected = (*receipt.inputs, *([goal] * world.GOAL_TICKS),
                *([zero] * (world.PREPARATION_TICKS + world.TRIAL_TICKS)),
                door, room, room, zero, zero, zero, reward, reward)
    actual = torch.stack(traced.pulses)
    if traced.starts != 1 or len(actual) != A_TICKS or A_TICKS != 45:
        raise AssertionError("A must complete exactly one continuous native route in 45 ticks")
    torch.testing.assert_close(actual, torch.stack(expected), rtol=0, atol=0)
    audit = {item.name: getattr(physical, item.name).numpy() for item in fields(physical)}
    audit.update(query=request.side.numpy(), query_p=request.probability.numpy(),
                 action_p=decision.probability.numpy(), inputs=actual.numpy())
    return state, audit


def rows_from_state(state, rows):
    return type(state)(*(getattr(state, item.name)[rows] for item in fields(state)))


def apply_history(model, start, pulse_tape):
    for pulse in pulse_tape:
        start = model.advance(start, pulse, 1)
    return start


def blank_state(model, state, delay):
    return model.advance(state, world.senses(state), delay)


def B_states(model, scene, a_state):
    """Replay the same B sensations from native states at the registered offsets."""
    zero_end, receipt = world.history(model, scene, return_receipts=True)
    pulses = receipt.inputs
    if len(pulses) != world.HISTORY_TICKS or pulses[:, :, world.GOAL_PORT:].any():
        raise AssertionError("B history delivered a premature goal or reward")
    if pulses[0].count_nonzero() or not pulses[1].count_nonzero():
        raise AssertionError("B onset no longer precedes the first external signal")
    birth_state = model.start(len(scene))
    starts = {0: birth_state}
    left = 0
    for tick in (FIRST_REVISION, SECOND_REVISION, world.HISTORY_TICKS):
        starts[tick] = apply_history(model, starts[left], pulses[left:tick])
        left = tick
    if not reroute.equal_state(starts[left], zero_end):
        raise AssertionError("B pulse replay differs from native history at zero delay")
    yield "zero", zero_end, birth_state, pulses

    for slot, split in SLOTS.items():
        delays = (6, 24, 45, 48, 72) if slot == "before" else DELAYS
        waiting = starts[split]
        previous = 0
        for duration in delays:
            waiting = blank_state(model, waiting, duration - previous)
            previous = duration
            name = "blank45" if duration == A_TICKS else f"{slot}{duration}"
            end = apply_history(model, waiting, pulses[split:])
            opening = waiting if split == 0 else birth_state
            yield name, end, opening, pulses

    yield "after_a", apply_history(model, a_state, pulses), a_state, pulses


def record_b(model, scene, history, tape):
    prepared = world.prepare(model, scene, shared=history)
    branches = prior.run_pair(model, prepared)
    return prior_eval.run_routes(model, scene, prepared, branches, tape)


def verify_old(birth, checkpoint, data, support):
    checks = {}
    baseline = prior_eval.raw_path("wide", birth)
    with np.load(baseline, allow_pickle=False) as anchor:
        if str(anchor["checkpoint"]) != checkpoint:
            raise AssertionError("Frozen wide baseline changed")
        np.testing.assert_array_equal(anchor["primary"], support.pairs["first_only_changes"])
        for trial, delay in (("zero", 0), ("post48", 48)):
            for key in ANCHOR_KEYS:
                np.testing.assert_array_equal(data[f"{trial}/{key}"], anchor[f"{delay}/natural/{key}"])
    checks[baseline.name] = prior_eval.parent.digest(baseline)
    position = prior_eval.DATA / "transfer" / f"wide-{birth}.npz"
    if position.is_file():
        with np.load(position, allow_pickle=False) as anchor:
            if str(anchor["checkpoint"]) != checkpoint:
                raise AssertionError("Frozen wide placement baseline changed")
            for trial, position_key in (("before48", "before"), ("between48", "between")):
                for key in ("query_p", "action_p"):
                    np.testing.assert_array_equal(data[f"{trial}/{key}"], anchor[f"place/{position_key}/{key}"])
        checks["transfer/" + position.name] = prior_eval.parent.digest(position)
    return checks


@torch.inference_mode()
def collect(kind, birth, protocol, support):
    model, _, checkpoint = load(kind, birth)
    if model.source != "live" or model.width != 40:
        raise AssertionError("The frozen body or read route changed")
    model.eval().requires_grad_(False)
    target = raw_path(kind, birth)
    if target.is_file():
        with np.load(target, allow_pickle=False) as old:
            if compatible(old, kind, birth, checkpoint, protocol):
                print(f"{kind} {birth} already evaluated", flush=True)
                return
        raise ValueError(f"Existing incompatible results in {target}")

    a, groups, a_draws = prefix_tape(support)
    a_state, receipt = prefix_a(model, a, a_draws)
    all_tapes = torch.from_numpy(tapes(B_SEEDS, support.group))
    selected = np.sort(support.pairs["first_only_changes"].ravel())
    data = {}

    def save(prefix, arrays):
        for key, values in arrays.items():
            data.setdefault(f"{prefix}/{key}", []).append(values)

    for left in range(0, len(support.episode), prior.BATCH):
        block = slice(left, left + prior.BATCH)
        scene = support.episode[block]
        tape = all_tapes[:, block]
        continuation = rows_from_state(a_state, groups[block])
        local = selected[(selected >= left) & (selected < block.stop)] - left
        for name, state, opening, pulses in B_states(model, scene, continuation):
            save(name, record_b(model, scene, state, tape))
            if name in OMISSIONS and len(local):
                omission = pulses[:, local].clone()
                omission[FIRST_REVISION:SECOND_REVISION].zero_()
                hidden = apply_history(model, rows_from_state(opening, local), omission)
                save(f"omit/{name}", record_b(model, scene[local], hidden, tape[:, local]))

    arrays = {key: np.concatenate(blocks) for key, blocks in data.items()}
    anchor = verify_old(birth, checkpoint, arrays, support) if kind == "wide" else {}
    store._write_raw(target, **arrays,
                     **{f"a/receipt/{key}": value for key, value in receipt.items()},
                     **{f"a/world/{item.name}": getattr(a, item.name).numpy() for item in fields(a)},
                     **{f"b/world/{item.name}": getattr(support.episode, item.name).numpy()
                        for item in fields(support.episode)},
                     **{f"b/pairs/{key}": value for key, value in support.pairs.items()},
                     kind=kind, birth=birth, checkpoint=checkpoint, protocol=protocol,
                     map_id=support.map_id, a_context=groups, a_draws=a_draws.numpy(),
                     b_tapes=all_tapes.numpy(), b_group=support.group, omitted_rows=selected,
                     anchors=list(anchor), anchor_sha256=list(anchor.values()))
    print(f"{kind} {birth} verified and saved {target.name}", flush=True)


def compatible(raw, kind, birth, checkpoint, protocol):
    return (str(raw["kind"]) == kind and int(raw["birth"]) == birth
            and str(raw["checkpoint"]) == checkpoint and str(raw["protocol"]) == protocol)


def run_available(kinds, births, jobs):
    register()
    logs = DATA / "eval-logs"
    logs.mkdir(parents=True, exist_ok=True)
    ready = [(kind, birth) for kind, birth in product(kinds, births) if checkpoint_path(kind, birth).is_file()]

    def run(pair):
        kind, birth = pair
        log = logs / f"{kind}-{birth}.txt"
        environment = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        with log.open("a", encoding="utf8") as stream:
            command = [sys.executable, "-m", __spec__.name, "--kind", kind, "--birth", str(birth), "--worker"]
            completed = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        print(f"{kind} {birth}: {completed.returncode} {log}", flush=True)
        return completed.returncode

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        status = list(pool.map(run, ready))
    if any(status):
        raise RuntimeError("Frozen evaluations failed; inspect the individual worker logs")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=KINDS, action="append")
    parser.add_argument("--birth", type=int, choices=BIRTHS, action="append")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    if args.register:
        print(register(), flush=True)
    elif args.worker:
        prior_eval.parent.parent_fit.prior_fit.configure("cpu")
        collect(*args.kind, *args.birth, register(), prior.panel())
    else:
        run_available(args.kind or KINDS, args.birth or BIRTHS, args.jobs)


if __name__ == "__main__":
    main()
