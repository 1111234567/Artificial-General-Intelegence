"""Verify paired wait schedules, the physical route targets, and early updates."""

from argparse import ArgumentParser
from itertools import permutations
import json
from unittest.mock import patch

import numpy as np
import torch

from . import demand_recall_fit_audit as previous_audit
from . import wait_curriculum_fit as fit


require, exact = previous_audit.require, previous_audit.exact
world = fit.world


def exposure(birth):
    """Reconstruct the paired worlds and routes directly from their registered random tapes."""
    maps = np.array(fit.prior.TRAINING_MAPS)
    goals = np.array(tuple(permutations((-1, 0, 1))))
    all_worlds, all_draws = [], []
    for step in range(1, fit.STEPS + 1):
        rng = np.random.default_rng([fit.DOMAIN, birth, step, 0])
        old = maps[rng.choice(len(maps), size=fit.BATCH), :2]
        door, order = rng.integers(2, size=(2, fit.BATCH))
        checks = rng.integers(2, size=(fit.BATCH, 2))
        observed = rng.integers(3, size=(fit.BATCH, 2))
        if step <= fit.EASY_STEPS:
            kept = rng.random((fit.BATCH, 2)) < .625
            first, second = old[np.arange(fit.BATCH)[:, None], checks].T
            observed[:, 0] = np.where(kept[:, 0], first, observed[:, 0])
            latest = np.where(checks[:, 0] == checks[:, 1], observed[:, 0], second)
            observed[:, 1] = np.where(kept[:, 1], latest, observed[:, 1])
        payoff = goals[rng.integers(len(goals), size=fit.BATCH)]
        all_worlds.append(np.column_stack((door, 1 - door, old, checks, observed, order, 1 - order, payoff)))
        motor = np.random.default_rng([fit.DOMAIN, birth, step, 1])
        all_draws.append(motor.random((2, fit.BATCH), dtype=np.float32).T)

    tape = torch.from_numpy(np.stack(all_draws))
    worlds = torch.from_numpy(np.stack(all_worlds).astype(np.int8))
    room, old, checks, observed = (worlds[..., offset:offset + 2].long() for offset in (0, 2, 4, 6))
    current = old.clone()
    for rank in (0, 1):
        current.scatter_(-1, checks[..., rank:rank + 1], observed[..., rank:rank + 1])
    endpoint = current.gather(-1, room)
    payoff = worlds[..., -3:].float().gather(-1, endpoint)
    counts = {",".join(map(str, pattern)): int(old.eq(torch.tensor(pattern[:2])).all(-1).sum())
              for pattern in fit.prior.TRAINING_MAPS}
    require(all(counts.values()) and sum(counts.values()) == fit.STEPS * fit.BATCH, "Invalid old map support")
    return (worlds, tape, room, endpoint, payoff), counts


def audit_routes(record, tape):
    # Apply the earlier route/loss reconstruction to the registered horizon and native trace prefix.
    original = fit.base.LEDGER_TRACE
    with patch.object(fit.base, "STEPS", fit.STEPS):
        rows, counts = previous_audit.parent_audit.audit_routes(
            "identity", record | {"trace": record["trace"][..., :len(original)]}, (*tape, None),
        )
    extensions = fit.LEDGER_TRACE[len(original):]
    dedicated = record["trace"][..., len(original):]
    require(dedicated.shape[-1] == len(extensions), "Incomplete reader ledger")
    require(torch.isfinite(dedicated).all(), "Nonfinite reader record")
    reader = dict(zip(extensions, dedicated.unbind(-1), strict=True))
    require(reader["read_gate"].ge(0).all() and reader["read_gate"].le(1).all(), "Invalid reader gate")
    return rows, counts | {
        "read_current_nonzero_rows": int(reader["read_current_norm"].count_nonzero()),
        "last_128_read_mean": {name: float(value[-128:].mean()) for name, value in reader.items()},
    }


def check_schedule(birth, condition, record=None):
    tables = {"wide": (0, 6, 24, 48), "narrow": (19, 19, 20, 20)}
    expected = []
    for block in range(fit.STEPS // 4):
        slots = np.random.default_rng([fit.DOMAIN, birth, block, 2]).permutation(4)
        expected.extend(tables[condition][int(slot)] for slot in slots)
    expected = torch.tensor(expected, dtype=torch.int8)
    pauses = fit.wait_schedule(birth, condition)
    exact(pauses, expected, "Waits did not follow registered scheduling tape")
    if record is not None:
        exact(record["waits"], pauses, "Completed run used different waits")
    blocks = pauses.reshape(-1, 4)
    require(blocks.sum(-1).eq(78).all(), "Wait budget differed within a four-update block")
    exact(blocks.sort(dim=-1).values, torch.tensor(tables[condition], dtype=torch.int8).expand_as(blocks),
          "Incorrect wait durations in a block")
    return pauses


def verify_clock(clock, trace, scene, wait):
    history = world.HISTORY_TICKS
    goal_start = history + wait
    before_settlement = goal_start + world.GOAL_TICKS + world.PREPARATION_TICKS + world.TRIAL_TICKS
    require(len(clock) == before_settlement + world.COMMIT_TICKS, "Incorrect total clock length")
    inputs = torch.stack([pulse for pulse, _ in clock])
    require(not inputs[:goal_start, :, world.GOAL_PORT:].count_nonzero(), "Goal or reward entered before waiting ended")
    require(not inputs[history:goal_start].count_nonzero(), "A wait tick carried sensory input")
    goal = torch.zeros((world.GOAL_TICKS, len(scene), world.PORTS))
    goal[:, :, world.ENDPOINT_PORTS] = scene.goals
    goal[:, :, world.GOAL_PORT] = 1.
    exact(inputs[goal_start:goal_start + world.GOAL_TICKS], goal, "Incorrect goal pulse after waiting")
    blank_start = goal_start + world.GOAL_TICKS
    require(not inputs[blank_start:before_settlement].count_nonzero(), "Preparation or trial received an external cue")
    previous_audit.verify_physical_settlement(clock[:history] + clock[goal_start:], trace, scene)
    return before_settlement


def replay_start(birth, condition, waits, record=None):
    model = fit.initial_model(birth)
    optimizer = fit.new_optimizer(model)
    checks = {}
    native_tick, native_read = model.tick, model.read
    native_witness = fit.base.gradient_evidence
    for step, wait in enumerate(waits[:4].tolist(), 1):
        scene, query, action = fit.episode(birth, step)
        clock, states, reads = [], [], []
        phase_gradients = {}

        def tick(state, pulse, **kwargs):
            output = native_tick(state, pulse, **kwargs)
            clock.append((pulse, torch.is_grad_enabled()))
            states.append(output[0])
            return output

        def read(state, **kwargs):
            read_prefix = world.HISTORY_TICKS + wait + world.GOAL_TICKS + world.PREPARATION_TICKS + fit.recall.READ_TICK - 1
            require(len(clock) == read_prefix and state is states[-1], "Wrong state or tick at the live reader")
            require(kwargs.pop("mode") == "natural" and all(value is None for value in kwargs.values()),
                    "Reader received an intervention during training")
            result = native_read(state)
            n = world.REGION
            exact(result.matrix, state.fast[:, :n, :n], "Reader was supplied a different fast matrix")
            reads.append(result)
            return result

        def witness(history, trial, objectives):
            require(history is states[world.HISTORY_TICKS - 1], "Wrong pre-wait state for the gradient witness")
            phase_points = [world.VISIT_TICKS, 2 * world.VISIT_TICKS, world.HISTORY_TICKS - world.INSPECTION_TICKS]
            if wait > 1:
                phase_points.append(world.HISTORY_TICKS + wait // 2)
            for count in phase_points:
                phase_gradients[str(count)] = {name: fit.base.prior_fit.witness(loss, states[count - 1])
                                                for name, loss in objectives.items()}
            require(len(reads) == 1 and reads[0] is trial.read, "Trial did not use exactly one live read")
            return native_witness(history, trial, objectives)

        with (patch.object(model, "tick", new=tick), patch.object(model, "read", new=read),
              patch.object(fit.base, "gradient_evidence", new=witness)):
            curve, trace, gradients = fit.update(model, optimizer, scene, query, action, wait, check_grad=True)
        before_settlement = verify_clock(clock, trace, scene, wait)
        require(all(enabled for _, enabled in clock[:before_settlement]), "Differentiable ticks were detached")
        evidence = {"wait": wait, "pre_wait_gradient": gradients,
                    "state_sha256": fit.state_digest(model.state_dict()),
                    "optimizer_sha256": fit.optimizer_digest(optimizer)}
        if record is not None:
            exact(curve, record["curve"][step - 1], "Early learning curve changed on replay")
            exact(trace, record["trace"][step - 1], "Early route changed on replay")
            require(evidence == record["checks"][str(step)], "Early parameter or optimizer update changed on replay")
        checks[str(step)] = evidence | {"total_ticks": len(clock), "differentiable_ticks": before_settlement,
                                        "other_phase_gradients": phase_gradients}
    return checks


def verify_zero_wait(birth):
    """Use an identical start, world, and action tape in the sealed earlier update and the new code."""
    models = [fit.initial_model(birth) for _ in range(2)]
    optimizers = [fit.new_optimizer(model) for model in models]
    episode = fit.episode(birth, 1)
    actual = fit.update(models[0], optimizers[0], *episode, 0, check_grad=True)
    expected = fit.prior.update(models[1], optimizers[1], *episode, check_grad=True)
    for measured, reference in zip(actual[:2], expected[:2], strict=True):
        exact(measured, reference, "Zero-delay update diverged from the earlier implementation")
    require(actual[2] == expected[2], "Zero-delay history gradient changed")
    require(fit.state_digest(models[0].state_dict()) == fit.state_digest(models[1].state_dict()),
            "Zero-delay weights diverged from the earlier implementation")
    require(fit.optimizer_digest(optimizers[0]) == fit.optimizer_digest(optimizers[1]),
            "Zero-delay optimizer diverged from the earlier implementation")


def audit_birth(birth, preflight):
    original, source, sha = fit.prior.load_final(birth, fit.PARENT_CONDITION)
    require(source["step"] == 1792 and original.source == "live", "Incorrect active parent")
    registered = json.loads(fit.PROTOCOL.read_text(encoding="utf8"))["inheritance"]["files"][str(birth)]
    require(sha == registered["sha256"] and source["state_sha256"] == registered["state_sha256"],
            "Active parent differs from the registration")
    verify_zero_wait(birth)
    result = {"original": registered, "zero_wait_matches_sealed_update_bitwise": True, "conditions": {}}
    tapes, counts = exposure(birth)
    result["worlds"] = counts
    routes = {}
    for condition in fit.CONDITIONS:
        waits = check_schedule(birth, condition)
        result["conditions"][condition] = details = {
            "wait_distribution": {str(delay): int(count) for delay, count in zip(
                *waits.unique(return_counts=True), strict=True)},
            "wait_ticks_per_life_summed_over_all_batches": int(waits.sum()),
            "wait_ticks_over_all_lives": int(waits.sum()) * fit.BATCH,
            "live_nodes": 2 * world.REGION,
        }
        if preflight:
            details["first_four"] = replay_start(birth, condition, waits)
            continue

        model, meta, weights_sha = fit.load_final(birth, condition)
        ledger_path = fit.ledger_path(birth, condition)
        ledger = torch.load(ledger_path, weights_only=True, map_location="cpu")
        require(fit.digest(ledger_path) == meta["ledger_sha256"], "Final route ledger checksum mismatch")
        require(ledger["signature"] == meta["signature"] and ledger["step"] == fit.STEPS, "Incomplete route ledger")
        require(ledger["initial_sha256"] == meta["initial_sha256"] == source["state_sha256"], "Different initial body")
        require(fit.state_digest(ledger["state"]) == ledger["state_sha256"] == meta["state_sha256"],
                "Ledger and frozen body diverged")
        optimizer = fit.new_optimizer(model)
        optimizer.load_state_dict(ledger["optimizer"])
        require(fit.optimizer_digest(optimizer) == ledger["optimizer_sha256"], "Incompatible final optimizer")
        native_buffers = dict(original.named_buffers())
        for name, value in model.named_buffers():
            exact(value, native_buffers[name], f"A fixed buffer changed: {name}")
        check_schedule(birth, condition, ledger)
        rows, route_counts = audit_routes(ledger, tapes)
        routes[condition] = rows
        details.update(route_counts)
        details["first_four"] = replay_start(birth, condition, waits, ledger)
        details["replayed_bitwise"] = True
        details["weights_path"] = fit.destination(birth, condition).relative_to(fit.ROOT).as_posix()
        details["weights_sha256"] = weights_sha
        details["ledger_sha256"] = meta["ledger_sha256"]
        details["seconds"] = ledger["seconds"]
        details["training_curve_means"] = {
            name: dict(zip(fit.METRICS, ledger["curve"][part].mean(0).tolist(), strict=True))
            for name, part in (("first_128", slice(0, 128)), ("last_128", slice(-128, None)))
        }
    if routes:
        result["paired"] = {"identical_worlds_and_draws": fit.STEPS * fit.BATCH,
                            **{f"same_{name}": int(routes["wide"][name].eq(routes["narrow"][name]).sum())
                               for name in ("query", "action")}}
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--birth", type=int, choices=fit.BIRTHS, action="append")
    args = parser.parse_args()
    fit.base.prior_fit.configure("cpu")
    protocol = fit.register()
    births = tuple(args.birth or fit.BIRTHS)
    result = {"protocol_sha256": protocol, "audit_source_sha256": fit.digest(__file__),
              "births": births, "preflight_only": args.preflight, "batch": fit.BATCH, "steps": fit.STEPS,
              "by_birth": {}}
    for birth in births:
        result["by_birth"][str(birth)] = audit_birth(birth, args.preflight)
        print(birth, "passed", flush=True)
    if births == fit.BIRTHS:
        name = "fit-preflight.json" if args.preflight else "fit-audit.json"
        fit.base.prior_fit.storage._write_json(fit.EVIDENCE / name, result)


if __name__ == "__main__":
    main()
