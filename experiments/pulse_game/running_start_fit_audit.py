"""Reconstruct placement, physical receipts and paired continuation budgets."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import json
from unittest.mock import patch

import numpy as np
import torch

from . import running_start_fit as fit
from . import wait_curriculum_fit_audit as inherited


require, exact = inherited.require, inherited.exact
world = fit.world
BOUNDARIES = {"pre": 0, "between": 18, "post": 24}


def check_schedule(birth, condition):
    rows = list(product((0, 6, 24, 48), range(3)))
    expected = []
    for block in range(43):
        selected = rows
        if block == 42:
            omitted = {(wait, (birth - 731 + i) % 3) for i, wait in enumerate((0, 6, 24, 48))}
            selected = [row for row in rows if row not in omitted]
        permutation = np.random.default_rng([fit.DOMAIN, birth, block, 2]).permutation(len(selected))
        expected.extend(selected[index] for index in permutation)
    if condition == "late":
        expected = [(delay, 2) for delay, _ in expected]
    planned = fit.schedule(birth, condition)
    exact(planned, torch.tensor(expected, dtype=torch.int8), "Registered placement schedule changed")
    require(len(planned) == 512 and planned[:, 0].sum() == 9984, "Incorrect aggregate wait budget")
    distribution = Counter(expected)
    for delay in (0, 6, 24, 48):
        require(sum(count for (wait, _), count in distribution.items() if wait == delay) == 128,
                "Delay frequency differed across the selected horizon")
    for start in range(0, 504, 12):
        block = expected[start:start + 12]
        require(sum(delay for delay, _ in block) == 234, "Incorrect wait budget in a full block")
        if condition == "placed":
            require(sorted(block) == rows, "Missing slot and delay combination in a full block")
    require(sum(delay for delay, _ in expected[504:]) == 156, "Incorrect tail wait budget")
    counts = {fit.SLOTS[i]: {str(delay): distribution[delay, i] for delay in fit.DELAYS}
              for i in range(len(fit.SLOTS))}
    return planned, counts


def native_history_inputs(scene):
    """Build the physical pulse tape from scene labels without calling the body's history."""
    rows = torch.arange(len(scene))
    pulses = scene.goals.new_zeros((world.HISTORY_TICKS, len(scene), world.PORTS))
    for visit, door in enumerate(scene.visit_order.unbind(-1)):
        start = 6 * visit
        room = scene.door_rooms[rows, door]
        endpoint = scene.prior_endpoints[rows, room]
        pulses[start + 1:start + 4, rows, world.DOOR_PORTS.start + door] = 1
        pulses[start + 2:start + 6, rows, world.ROOM_PORTS.start + room] = 1
        pulses[start + 4:start + 6, rows, world.ENDPOINT_PORTS.start + endpoint] = 1
    for revision, (room, endpoint) in enumerate(zip(scene.inspected_rooms.unbind(-1),
                                                    scene.observed_endpoints.unbind(-1), strict=True)):
        start = 12 + 6 * revision
        pulses[start + 1:start + 5, rows, world.ROOM_PORTS.start + room] = 1
        pulses[start + 3:start + 5, rows, world.ENDPOINT_PORTS.start + endpoint] = 1
    return pulses


def verify_clock(clock, trace, scene, delay, insertion):
    inputs = torch.stack([pulse for pulse, _ in clock])
    history = native_history_inputs(scene)
    gap = inputs.new_zeros((delay, len(scene), world.PORTS))
    expected = torch.cat((history[:insertion], gap, history[insertion:]))
    goal_start = world.HISTORY_TICKS + delay
    exact(inputs[:goal_start], expected, "Physical history or gap pulses were reordered")
    goal = inputs.new_zeros((world.GOAL_TICKS, len(scene), world.PORTS))
    goal[..., world.ENDPOINT_PORTS] = scene.goals
    goal[..., world.GOAL_PORT] = 1
    blank_start = goal_start + world.GOAL_TICKS
    exact(inputs[goal_start:blank_start], goal, "Goal arrived at the wrong tick")
    settle = blank_start + world.PREPARATION_TICKS + world.TRIAL_TICKS
    require(not inputs[blank_start:settle].count_nonzero(), "Preparation or trial received external input")
    require(all(enabled for _, enabled in clock[:settle]), "A history, gap or trial tick disabled gradients")
    inherited.previous_audit.verify_physical_settlement(clock[:insertion] + clock[insertion + delay:], trace, scene)
    return settle


def replay_update(model, optimizer, birth, step, delay, slot):
    scene, query, action = fit.episode(birth, step)
    insertion = BOUNDARIES[slot]
    native_start, native_tick, native_read = model.start, model.tick, model.read
    native_witness = fit.base.gradient_evidence
    clock, states, reads = [], [], []
    gradients = {}

    def start(batch):
        require(not states, "Body was reinitialized within a life")
        fresh = native_start(batch)
        require(fresh.h.shape == (len(scene), 40), "Body changed its graph size")
        states.append(fresh)
        return fresh

    def tick(state, pulse, **kwargs):
        require(states and state is states[-1], "A tick received a reset or replaced body state")
        output = native_tick(state, pulse, **kwargs)
        states.append(output[0])
        clock.append((pulse, torch.is_grad_enabled()))
        return output

    def read(state, **kwargs):
        read_prefix = world.HISTORY_TICKS + delay + world.GOAL_TICKS + world.PREPARATION_TICKS + fit.recall.READ_TICK - 1
        require(len(clock) == read_prefix and state is states[-1], "Reader used the wrong state or clock")
        require(kwargs.get("mode") == "natural" and all(value is None for key, value in kwargs.items() if key != "mode"),
                "Training changed the native reading operation")
        result = native_read(state, **kwargs)
        n = world.REGION
        exact(result.matrix, state.fast[:, :n, :n], "Read came from a different fast matrix")
        reads.append(result)
        return result

    def witness(history, trial, objectives):
        history_anchor = world.HISTORY_TICKS if slot == "post" else world.HISTORY_TICKS + delay
        require(history is states[history_anchor], "Physical history disappeared from the update witness")
        require(len(reads) == 1 and reads[0] is trial.read, "Update did not use exactly one live read")
        points = {"after_first_visit": world.VISIT_TICKS + (delay if insertion == 0 else 0)}
        if delay:
            if insertion:
                points["before_gap"] = insertion
            points["first_gap_tick"] = insertion + 1
        tensors = [(states[i].h, states[i].fast, states[i].trace, states[i].candidate) for i in points.values()]
        for name, loss in objectives.items():
            combined = torch.autograd.grad(loss, tuple(value for state in tensors for value in state), retain_graph=True)
            for rank, (phase, tick_index) in enumerate(points.items()):
                norms = [float(grad.norm()) for grad in combined[4 * rank:4 * (rank + 1)]]
                require(np.isfinite(norms).all() and sum(norms) > 0., f"Missing {name} gradient at tick {tick_index}")
                entry = gradients.setdefault(phase, {"tick": tick_index, "by_loss": {}})
                entry["by_loss"][name] = norms
        return native_witness(history, trial, objectives)

    with (patch.object(model, "start", new=start), patch.object(model, "tick", new=tick),
          patch.object(model, "read", new=read), patch.object(fit.base, "gradient_evidence", new=witness)):
        curve, trace, history_gradients = fit.update(
            model, optimizer, scene, query, action, delay, slot, check_grad=True,
        )
    before_settle = verify_clock(clock, trace, scene, delay, insertion)
    saved = {"delay": delay, "slot": slot, "history_gradient": history_gradients,
             "state_sha256": fit.state_digest(model.state_dict()), "optimizer_sha256": fit.optimizer_digest(optimizer)}
    observed = {"gap_begins_after_ticks": insertion if delay else None, "life_ticks": len(clock),
                "differentiable_ticks": before_settle, "gradient_witnesses": gradients}
    return curve, trace, saved, observed


def replay_block(birth, schedule, record=None):
    model = fit.initial_model(birth)
    optimizer = fit.new_optimizer(model)
    first = {}
    for step, (delay, slot_index) in enumerate(schedule[:fit.BLOCK].tolist(), 1):
        curve, trace, training, details = replay_update(model, optimizer, birth, step, delay, fit.SLOTS[slot_index])
        if record is not None:
            exact(curve, record["curve"][step - 1], "First block curve changed on replay")
            exact(trace, record["trace"][step - 1], "First block route changed on replay")
            require(training == record["checks"][str(step)], "First block gradient, parameter or Adam mismatch")
        first[str(step)] = training | details
    return first


def check_parent_update(birth):
    """Compare the same inherited state and actual update with the sealed entry point."""
    episode = fit.episode(birth, 1)
    initial = fit.initial_model(birth)
    zero_slots = [("pre", 0), ("between", 0)]
    comparisons = {}
    for delay in (0, 6, 24, 48):
        reference = fit.initial_model(birth)
        ref_optimizer = fit.new_optimizer(reference)
        expected_curve, expected_trace, expected_gradient = fit.parent.update(
            reference, ref_optimizer, *episode, delay, check_grad=True,
        )
        for slot, wait in [("post", delay)] + (zero_slots if delay == 0 else []):
            model = fit.initial_model(birth)
            model.load_state_dict(initial.state_dict(), strict=True)
            optimizer = fit.new_optimizer(model)
            curve, trace, gradient = fit.update(model, optimizer, *episode, wait, slot, check_grad=True)
            exact(curve, expected_curve, "Sealed late or zero curve changed")
            exact(trace, expected_trace, "Sealed late or zero route changed")
            require(gradient == expected_gradient, "Sealed late or zero gradient changed")
            require(fit.state_digest(model.state_dict()) == fit.state_digest(reference.state_dict()),
                    "Sealed late or zero parameter update changed")
            require(fit.optimizer_digest(optimizer) == fit.optimizer_digest(ref_optimizer),
                    "Sealed late or zero Adam update changed")
            comparisons[f"{slot}:{wait}"] = True
    return comparisons


def audit_birth(birth, *, protocol, preflight):
    parent, parent_meta, parent_file_sha = fit.parent.load_final(birth, fit.PARENT_CONDITION)
    source = protocol["inheritance"]["files"][str(birth)]
    initial = source["state_sha256"]
    require(parent_file_sha == source["sha256"] and parent_meta["state_sha256"] == initial,
            "The inherited body differs from the registered wide endpoint")
    require(parent_meta["step"] == source["update"] == 1024 and parent.source == "live",
            "The inherited wide body was incomplete")
    require(fit.digest(fit.parent.ledger_path(birth, fit.PARENT_CONDITION)) == parent_meta["ledger_sha256"],
            "The inherited wide ledger does not match the endpoint")

    with patch.multiple(fit.parent, STEPS=fit.STEPS, DOMAIN=fit.DOMAIN):
        exposure, map_counts = inherited.exposure(birth)
    schedules = {condition: check_schedule(birth, condition) for condition in fit.CONDITIONS}
    exact(schedules["placed"][0][:, 0], schedules["late"][0][:, 0], "Wait times differed for individual lives")
    result = {"inheritance": source, "old_maps": map_counts, "held_out_map_rows": 0,
              "sealed_updates_match_bitwise": check_parent_update(birth), "conditions": {}}
    routes = {}
    for condition, (schedule, counts) in schedules.items():
        details = {"updates_by_slot_and_delay": counts, "batch_wait_ticks": int(schedule[:, 0].sum()),
                   "life_wait_ticks": int(schedule[:, 0].sum()) * fit.BATCH, "live_nodes": 40}
        result["conditions"][condition] = details
        if preflight:
            details["first_block"] = replay_block(birth, schedule)
            continue

        model, metadata, weights_sha = fit.load_final(birth, condition)
        ledger = fit.ledger_path(birth, condition)
        record = torch.load(ledger, weights_only=True, map_location="cpu")
        require(fit.digest(ledger) == metadata["ledger_sha256"], "Final route ledger digest mismatch")
        require(record["signature"] == metadata["signature"] and record["step"] == fit.STEPS, "Incomplete ledger")
        require(record["initial_sha256"] == metadata["initial_sha256"] == initial, "Paired initial body differed")
        require(fit.state_digest(record["state"]) == record["state_sha256"] == metadata["state_sha256"],
                "Final checkpoint and ledger differ")
        optimizer = fit.new_optimizer(model)
        optimizer.load_state_dict(record["optimizer"])
        require(fit.optimizer_digest(optimizer) == record["optimizer_sha256"], "Final optimizer digest mismatch")
        parameter_count = inherited.previous_audit.parent_audit.prior_audit.state_count(record)
        require(parameter_count == len(list(model.parameters())), "Final optimizer missed a model parameter")
        buffers = dict(parent.named_buffers())
        for name, value in model.named_buffers():
            exact(value, buffers[name], f"Fixed buffer changed: {name}")
        exact(record["schedule"], schedule, "Ledger did not follow the registered schedule")
        with patch.object(fit.parent, "STEPS", fit.STEPS):
            routes[condition], route_counts = inherited.audit_routes(record, exposure)
        details.update(route_counts)
        details.update(weights_path=fit.destination(birth, condition).relative_to(fit.ROOT).as_posix(),
                       weights_sha256=weights_sha, state_sha256=metadata["state_sha256"],
                       ledger_path=ledger.relative_to(fit.ROOT).as_posix(), ledger_sha256=metadata["ledger_sha256"],
                       optimizer_sha256=record["optimizer_sha256"], seconds=record["seconds"],
                       first_block_matches_bitwise=True, first_block=replay_block(birth, schedule, record))
        details["curve_means"] = {name: dict(zip(fit.METRICS, record["curve"][part].mean(0).tolist(), strict=True))
                                  for name, part in (("first_128", slice(0, 128)), ("last_128", slice(-128, None)))}
    paired = {"identical_delay_batches": len(schedules["placed"][0]),
              "full_crossed_blocks": 42, "balanced_tail_batches": 8}
    if routes:
        paired.update(identical_worlds_and_draws=fit.STEPS * fit.BATCH,
                      **{f"same_{name}": int(routes["placed"][name].eq(routes["late"][name]).sum())
                         for name in ("query", "action")})
    result["paired"] = paired
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--birth", type=int, choices=fit.BIRTHS, action="append")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    configure = fit.base.prior_fit.configure
    identity = fit.register()
    protocol = json.loads(fit.PROTOCOL.read_text(encoding="utf8"))
    require(protocol["slots"] == BOUNDARIES, "The registered pre gap does not start at birth")
    births = tuple(args.birth or fit.BIRTHS)
    result = {"protocol_sha256": identity, "audit_source_sha256": fit.digest(__file__),
              "preflight_only": args.preflight, "births": births, "batch": fit.BATCH, "updates": fit.STEPS,
              "by_birth": {}}
    audit = partial(audit_birth, protocol=protocol, preflight=args.preflight)

    def collect(items):
        for birth, details in zip(births, items, strict=True):
            result["by_birth"][str(birth)] = details
            print(birth, "passed", flush=True)

    if args.jobs == 1:
        configure("cpu")
        collect(map(audit, births))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=configure, initargs=("cpu",)) as pool:
            collect(pool.map(audit, births))
    if births == fit.BIRTHS:
        name = "fit-preflight.json" if args.preflight else "fit-audit.json"
        fit.base.prior_fit.storage._write_json(fit.EVIDENCE / name, result)


if __name__ == "__main__":
    main()
