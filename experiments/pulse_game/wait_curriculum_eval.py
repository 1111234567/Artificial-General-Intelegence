"""Run frozen bodies on unseen maps with explicit wait and read interventions."""

from argparse import ArgumentParser
from dataclasses import fields
from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import demand_recall_eval as prior
from . import demand_recall_fit as parent
from . import demand_recall_model as recall
from . import double_visit_world as world
from . import interleave_revisit_train as storage
from . import reroute_eval as reroute


EVIDENCE = parent.ROOT / "docs/evidence/wait-curriculum-20261120"
DATA = parent.ROOT / "data/wait-curriculum-20261120"
PLAN = EVIDENCE / "eval-plan.md"
DELAYS = (0, 6, 12, 19, 20, 24, 36, 48, 72)
DONOR_DELAYS = (0, 48)
SEEDS = (826114013, 826114081)
CONDITIONS = ("parent", "wide", "narrow")
BIRTHS = parent.BIRTHS
MODES = ("natural", "off")
RECEIPTS = ("door", "room", "endpoint", "paid")
BATCH = prior.BATCH


def raw_path(condition, birth):
    return DATA / f"eval-{condition}-{birth}.npz"


def source_hashes():
    return prior.fingerprint(recall.__file__, parent.__file__) | {
        PLAN.parent.name + "/" + PLAN.name: parent.digest(PLAN),
        Path(__file__).name: parent.digest(__file__),
        Path(storage.__file__).name: parent.digest(storage.__file__),
    }


def load_body(condition, birth):
    if condition == "parent":
        return parent.load_final(birth, "active")
    from . import wait_curriculum_fit as fit

    return fit.load_final(birth, condition)


def checkpoint_path(condition, birth):
    if condition == "parent":
        return parent.destination(birth, "active")
    return DATA / f"fit-{condition}-{birth}.pt"


def shared_tapes(group):
    count = int(group.max()) + 1
    return np.stack([
        np.column_stack([np.random.default_rng(child).random(count, dtype=np.float32)[group]
                         for child in np.random.SeedSequence(seed).spawn(2)])
        for seed in SEEDS
    ])


def checked_history(model, scene):
    history, receipt = world.history(model, scene, return_receipts=True)
    if len(receipt.inputs) != world.HISTORY_TICKS or receipt.inputs[:, :, world.GOAL_PORT:].any():
        raise AssertionError("History before the wait contained a goal or payout")
    return history


def wait_states(model, history, delays):
    zero = world.senses(history)
    if zero.count_nonzero():
        raise AssertionError("Wait was not silent")
    state = history
    previous = 0
    for delay in delays:
        state = model.advance(state, zero, delay - previous)
        yield delay, state
        previous = delay


def run_routes(model, scene, prepared, branches, tapes, *, mode="natural", override=None):
    q = prior.motor_p(model, prepared)
    zeros = torch.zeros_like(q)
    rows = torch.arange(len(scene))
    truth = world.oracle(scene)
    result = {"query_p": q}
    for name, field in (("value", "forecast"), ("exit", "endpoint_logits"), ("room", "mid")):
        result[name] = torch.stack([getattr(branch, field) for branch in branches], dim=1)
    result["current"] = torch.stack([branch.read.current for branch in branches], dim=1)
    result["action_p"] = torch.stack([prior.motor_p(model, branch.final) for branch in branches], dim=1)

    physical, sampled, queries = [], [], []
    for side, branch in enumerate(branches):
        decision = world.select(model, branch.final, zeros, 0., forced=side)
        receipt = world.settle(model, branch.final, scene, decision)
        prior.prior.check_settle(truth, decision, receipt)
        physical.append(receipt)

    for tape in tapes:
        query = world.select(model, prepared, tape[:, 0], 0.).side
        kwargs = {"mode": mode}
        if override is not None:
            kwargs["current_override"] = override[rows, query]
        trial = recall.try_side(model, prepared, query, **kwargs)
        selected = reroute.select_state(query, [branch.final for branch in branches])
        if not reroute.equal_state(trial.final, selected):
            raise AssertionError("Autonomous trial differed from the integration branches")
        decision = world.select(model, trial.final, tape[:, 1], 0.)
        torch.testing.assert_close(decision.probability, result["action_p"][rows, query], atol=0., rtol=0.)
        receipt = world.settle(model, trial.final, scene, decision)
        prior.prior.check_settle(truth, decision, receipt)
        sampled.append(receipt)
        queries.append(query)

    prior.prior._store_receipts(result, "physical", physical)
    prior.prior._store_receipts(result, "sample", sampled)
    result["sample/query"] = torch.stack(queries, dim=1)
    if not all(torch.isfinite(value).all() for value in result.values()):
        raise AssertionError("Frozen run produced nonfinite probabilities or readouts")
    return {name: value.numpy() for name, value in result.items()}


def verify_cut(natural, off):
    for own, cut in zip(natural, off, strict=True):
        prior.verify_pre_read(own, cut, recall.READ_TICK)
        if cut.read.current.count_nonzero():
            raise AssertionError("Cut retained dedicated read current")


def collect_donors(model, support, tapes, save):
    critical = np.flatnonzero(support.donor >= 0)
    local = np.full(len(support.episode), -1, dtype=int)
    local[critical] = np.arange(len(critical))
    donor = local[support.donor[critical]]
    scene = support.episode[critical]
    history = checked_history(model, scene)
    for delay, state in wait_states(model, history, DONOR_DELAYS):
        prepared = world.prepare(model, scene, shared=state)
        own = prior.run_pair(model, prepared)
        currents = [branch.read.current for branch in own]
        replay = prior.run_pair(model, prepared, currents=currents)
        for reference, repeated in zip(own, replay, strict=True):
            reroute.check_trial(reference, repeated)
        matched = [prior.norm_graft(current, current[donor]) for current in currents]
        replacement = [item[0] for item in matched]
        graft = prior.run_pair(model, prepared, currents=replacement)
        for natural, changed in zip(own, graft, strict=True):
            prior.verify_pre_read(natural, changed, recall.READ_TICK)
        result = run_routes(model, scene, prepared, graft, tapes[:, critical], mode="current",
                            override=torch.stack(replacement, 1))
        save(f"{delay}/donor", result)
        save(f"{delay}/donor_verification", {
            "own_current": torch.stack(currents, 1).numpy(),
            "fallback_count": np.array([sum(item[1] for item in matched)]),
            "max_relative_error": np.array([max(item[2] for item in matched)]),
        })


@torch.inference_mode()
def collect(condition, birth, support):
    model, _, checkpoint = load_body(condition, birth)
    model.eval().requires_grad_(False)
    if model.source != "live":
        raise AssertionError("Wait evaluation requires the native live read body")
    sources = source_hashes()
    target = raw_path(condition, birth)
    if target.is_file():
        try:
            with np.load(target, allow_pickle=False) as old:
                if compatible(old, condition, birth, checkpoint, sources):
                    print(f"{condition} {birth} already evaluated", flush=True)
                    return
        except (KeyError, OSError, ValueError):
            pass

    tape = shared_tapes(support.group)
    all_arrays = {}

    def save(prefix, arrays):
        for name, data in arrays.items():
            all_arrays.setdefault(f"{prefix}/{name}", []).append(data)

    for start in range(0, len(support.episode), BATCH):
        block = slice(start, start + BATCH)
        scene = support.episode[block]
        all_tapes = torch.from_numpy(tape[:, block])
        history = checked_history(model, scene)
        for delay, state in wait_states(model, history, DELAYS):
            prepared = world.prepare(model, scene, shared=state)
            natural = prior.run_pair(model, prepared)
            off = prior.run_pair(model, prepared, mode="off")
            verify_cut(natural, off)
            for mode, branches in zip(MODES, (natural, off), strict=True):
                save(f"{delay}/{mode}", run_routes(model, scene, prepared, branches, all_tapes, mode=mode))

    if condition != "parent":
        collect_donors(model, support, torch.from_numpy(tape), save)

    arrays = {name: np.concatenate(items) for name, items in all_arrays.items()}
    if condition == "parent":
        # Different draws are expected, but the frozen policy and all physical routes must match at 0.
        with np.load(prior.raw_path("active", birth), allow_pickle=False) as anchor:
            if str(anchor["checkpoint"]) != checkpoint:
                raise AssertionError("The existing zero-delay mother body differs")
            for mode, key in product(MODES, ("query_p", "action_p", "exit", "current")):
                np.testing.assert_array_equal(arrays[f"0/{mode}/{key}"], anchor[f"{mode}/{key}"])

    storage._write_raw(target, **arrays, **{item.name: getattr(support.episode, item.name).numpy()
                                          for item in fields(support.episode)},
                       group=support.group, map_id=support.map_id, case=support.case, donor=support.donor,
                       primary=support.pairs["first_only_changes"], obsolete=support.pairs["overwritten_first"],
                       tapes=tape, condition=condition, birth=birth, checkpoint=checkpoint, seeds=SEEDS,
                       delays=DELAYS, source_names=list(sources), source_sha256=list(sources.values()))
    print(f"{condition} {birth} verified and saved {target.name}", flush=True)


def compatible(raw, condition, birth, checkpoint, sources):
    return (str(raw["condition"]) == condition and int(raw["birth"]) == birth
            and str(raw["checkpoint"]) == checkpoint
            and tuple(raw["delays"].tolist()) == DELAYS and tuple(raw["seeds"].tolist()) == SEEDS
            and dict(zip(raw["source_names"], raw["source_sha256"], strict=True)) == sources)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=CONDITIONS, action="append")
    parser.add_argument("--birth", choices=BIRTHS, type=int, action="append")
    parser.add_argument("--available", action="store_true", help="Evaluate only final checkpoints already published")
    args = parser.parse_args()
    parent.parent_fit.prior_fit.configure("cpu")
    support = prior.panel()
    for birth, condition in product(args.birth or BIRTHS, args.condition or CONDITIONS):
        if args.available and not checkpoint_path(condition, birth).is_file():
            continue
        collect(condition, birth, support)


if __name__ == "__main__":
    main()
