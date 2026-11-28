"""Audit paired new lives, physical teaching, and the first parameter updates."""

from argparse import ArgumentParser
from io import BytesIO
from itertools import combinations, permutations
from unittest.mock import patch

import numpy as np
import torch

from . import demand_recall_fit as fit
from . import double_visit_fit_audit as parent_audit
from . import double_visit_world as world


require, exact = parent_audit.require, parent_audit.exact


def independent_tables(birth, *, parent=False):
    """Recreate the sampled tape and calculate both destinations without calling the fit world."""
    run = fit.parent_fit if parent else fit
    maps = np.array(fit.TRAINING_MAPS)
    assignments = np.array(tuple(permutations((-1, 0, 1))))
    labels = np.arange(2)
    all_worlds = np.empty((run.STEPS, run.BATCH, len(run.LEDGER_WORLD)), dtype=np.int8)
    all_tapes = np.empty((run.STEPS, run.BATCH, 2), dtype=np.float32)
    for step in range(1, run.STEPS + 1):
        rng = np.random.default_rng([run.DOMAIN, birth, step, 0])
        old = maps[rng.choice(len(maps), size=run.BATCH), :2]
        door, order = rng.integers(2, size=(2, run.BATCH))
        inspect = rng.integers(2, size=(run.BATCH, 2))
        observed = rng.integers(3, size=(run.BATCH, 2))
        if step <= run.EASY_STEPS:
            keep = rng.random((run.BATCH, 2)) < .625
            row = np.arange(run.BATCH)
            observed[:, 0] = np.where(keep[:, 0], old[row, inspect[:, 0]], observed[:, 0])
            previous = np.where(inspect[:, 1] == inspect[:, 0], observed[:, 0], old[row, inspect[:, 1]])
            observed[:, 1] = np.where(keep[:, 1], previous, observed[:, 1])
        goals = assignments[rng.integers(len(assignments), size=run.BATCH)]
        all_worlds[step - 1] = np.column_stack((door, 1 - door, old, inspect, observed, order, 1 - order, goals))
        motor = np.random.default_rng([run.DOMAIN, birth, step, 1])
        all_tapes[step - 1] = motor.random((2, run.BATCH), dtype=np.float32).T
    worlds, tapes = map(torch.from_numpy, (all_worlds, all_tapes))
    door, old, inspect, observation, order = (worlds[..., offset:offset + 2].long() for offset in range(0, 10, 2))
    goals = worlds[..., 10:].float()
    require((order.sum(-1) == 1).all(), "Two old doors were not visited")
    current = np.where(inspect[..., 1:].numpy() == labels, observation[..., 1:].numpy(),
                       np.where(inspect[..., :1].numpy() == labels, observation[..., :1].numpy(), old.numpy()))
    reached = torch.from_numpy(np.take_along_axis(current, door.numpy(), axis=-1))
    counts = {",".join(map(str, prior)): int(old.eq(torch.tensor(prior[:2])).all(-1).sum())
              for prior in fit.TRAINING_MAPS}
    require(all(counts.values()) and sum(counts.values()) == run.STEPS * run.BATCH, "Wrong map support")
    description = {"old_maps": counts, "odd_old_map_rows": 0,
                   "same_room_revisited": int(inspect[..., 0].eq(inspect[..., 1]).sum()),
                   "different_rooms_inspected": int(inspect[..., 0].ne(inspect[..., 1]).sum()),
                   "current_route_endpoint_tie": int(reached[..., 0].eq(reached[..., 1]).sum())}
    return worlds, tapes, door, reached, goals.gather(-1, reached), description


def audit_inheritance(birth):
    parent, metadata, sha = fit.load_parent(birth)
    ledger_path = fit.parent_fit.ledger_path(birth, fit.PARENT)
    require(metadata["ledger_sha256"] == fit.digest(ledger_path), "Mother ledger provenance failed")
    ledger = torch.load(ledger_path, map_location="cpu", weights_only=True)
    require(ledger["signature"] == metadata["signature"] and ledger["step"] == fit.parent_fit.STEPS,
            "Continued from an incomplete or incompatible mother")
    require(fit.state_digest(ledger["state"]) == metadata["state_sha256"], "Mother ledger/state differ")
    tables = independent_tables(birth, parent=True)
    _, actual = parent_audit.audit_routes(fit.PARENT, ledger, tables)
    mother_maps = tables[-1]["old_maps"]
    generation = parent_audit.inheritance(birth)
    del ledger, tables
    initial = fit.initial_model(birth, "active")
    for name, tensor in parent.state_dict().items():
        exact(initial.state_dict()[name], tensor, "Native weights differ from inherited identity mother")
    birth_model = world.DoubleVisitGraph(birth)
    n = world.REGION
    exact(initial.birth_matrix, birth_model.weight[:, :n] * birth_model.mask[:n, :n],
          "Static matrix differs from initial native birth anatomy")
    native_parameter_count = sum(parameter.numel() for parameter in parent.parameters())
    initial_parameter_count = sum(parameter.numel() for parameter in initial.parameters())
    return {
        "weights_path": fit.source_weight_file(birth).relative_to(fit.ROOT).as_posix(),
        "weights_sha256": sha, "state_sha256": metadata["state_sha256"], "ledger_sha256": metadata["ledger_sha256"],
        "prior_maps": mother_maps, "odd_old_map_rows": 0,
        "mother_routes": actual["real_routes"], "older_generation": generation,
        "augmented_state_sha256": fit.state_digest(initial.state_dict()),
        "native_parameter_count": native_parameter_count, "augmented_parameter_count": initial_parameter_count,
    }


def audit_routes(condition, record, tables):
    trace = record["trace"]
    require(trace.shape == (fit.STEPS, fit.BATCH, len(fit.LEDGER_TRACE)), "Incomplete new-life ledger")
    require(torch.isfinite(trace).all(), "Nonfinite ledger row")
    old_trace = trace[..., :len(fit.parent_fit.LEDGER_TRACE)]
    rows, counts = parent_audit.audit_routes(fit.PARENT, record | {"trace": old_trace}, tables)
    read = dict(zip(fit.LEDGER_TRACE[old_trace.shape[-1]:], trace[..., old_trace.shape[-1]:].unbind(-1), strict=True))
    current = read["read_current_norm"]
    gate = read["read_gate"]
    require(gate.ge(0).all() and gate.le(1).all(), "Nonphysical read gate")
    require(current[0].count_nonzero() == 0, "Initial zero projection changed a natural action")
    if condition == "native_ref":
        require(current.count_nonzero() == 0, "No-read reference had a nonzero current")
    else:
        require(current[-1].gt(0).all(), "Read failed to activate after training")
    counts.update({"query_right": int(rows["query"].sum()), "action_right": int(rows["action"].sum()),
                   "read_current_nonzero_rows": int(current.count_nonzero()),
                   "each_decision_direction_was_explored": all(bool(rows[choice].min() < rows[choice].max())
                                                              for choice in ("query", "action")),
                   "last_256_mean_read": {key: float(value[-256:].mean()) for key, value in read.items()}})
    require(counts["each_decision_direction_was_explored"], "Training failed to explore both decisions")
    return rows, counts


def verify_physical_settlement(clock, trace, scene):
    """Check the individual physical sensors after the action against its recorded one route."""
    first = world.HISTORY_TICKS + world.GOAL_TICKS + world.PREPARATION_TICKS + world.TRIAL_TICKS
    require(len(clock) == first + world.COMMIT_TICKS, "Wrong life length")
    require([enabled for _, enabled in clock] == [True] * first + [False] * world.COMMIT_TICKS,
            "Physical settlement differed from the gradient boundary")
    silent_trial = [signal for signal, _ in clock[first - world.TRIAL_TICKS:first]]
    require(not torch.stack(silent_trial).count_nonzero(), "A sensory answer entered during the trial")
    action, room, endpoint, paid = (trace[:, fit.LEDGER_TRACE.index(name)] for name in
                                    ("action", "actual_room", "actual_endpoint", "paid"))
    terminal = torch.zeros((world.COMMIT_TICKS, len(scene), world.PORTS))
    terminal[0, torch.arange(len(scene)), world.DOOR_PORTS.start + action.long()] = 1.
    terminal[1:3, torch.arange(len(scene)), world.ROOM_PORTS.start + room.long()] = 1.
    terminal[-2:, torch.arange(len(scene)), world.ROOM_PORTS.start + room.long()] = 1.
    terminal[-2:, torch.arange(len(scene)), world.ENDPOINT_PORTS.start + endpoint.long()] = 1.
    terminal[-2:, :, world.REWARD_PORTS.start] = torch.clamp_min(paid, 0.)
    terminal[-2:, :, world.REWARD_PORTS.start + 1] = torch.clamp_min(-paid, 0.)
    exact(torch.stack([signal for signal, _ in clock[first:]]), terminal, "Physical sensors did not match the one walk")
    return first


def replay_first_updates(birth, condition, record, final):
    model = fit.initial_model(birth, condition)
    initial = {name: value.detach().clone() for name, value in model.state_dict().items()}
    optimizer = fit.new_optimizer(model)
    phases = (world.VISIT_TICKS, 2 * world.VISIT_TICKS,
              2 * world.VISIT_TICKS + world.INSPECTION_TICKS, world.HISTORY_TICKS)
    base_tick, base_read, base_grad = model.tick, model.read, fit.parent_fit.gradient_evidence
    history_gradients, reads, clock, states = {}, [], [], []
    scene, q_draw, a_draw = fit.episode(birth, 1)

    def tick(state, signal, **kwargs):
        output = base_tick(state, signal, **kwargs)
        states.append(output[0])
        clock.append((signal, torch.is_grad_enabled()))
        return output

    def read(state, **kwargs):
        read_prefix = world.HISTORY_TICKS + world.GOAL_TICKS + world.PREPARATION_TICKS + fit.recall.READ_TICK - 1
        require(len(clock) == read_prefix and state is states[-1], "Reader used an incorrect tick or history")
        require(kwargs.get("mode") == "natural" and all(value is None for key, value in kwargs.items() if key != "mode"),
                "Training received an intervention instead of its own natural read")
        result = base_read(state, **kwargs)
        reads.append(result)
        n = world.REGION
        matrix = state.fast[:, :n, :n] if condition == "active" else model.birth_matrix.expand(len(scene), -1, -1)
        exact(result.matrix, matrix, "Reader used the wrong source")
        exact(result.response, torch.bmm(matrix, result.address.unsqueeze(2)).squeeze(2), "Reader contraction differed")
        return result

    def witness(history, trial, objectives):
        require(history is states[world.HISTORY_TICKS - 1], "Detached history during optimizer objective")
        for phase in phases:
            history_gradients[str(phase)] = {
                key: fit.parent_fit.prior_fit.witness(loss, states[phase - 1]) for key, loss in objectives.items()}
        require(len(reads) == 1 and reads[0] is trial.read, "More than one read entered a natural trial")
        return base_grad(history, trial, objectives)

    with (patch.object(model, "tick", side_effect=tick), patch.object(model, "read", side_effect=read),
          patch.object(fit.parent_fit, "gradient_evidence", side_effect=witness)):
        curve, trace, gradient = fit.update(model, optimizer, scene, q_draw, a_draw, check_grad=True)
    before_settle = verify_physical_settlement(clock, trace, scene)
    exact(curve, record["curve"][0], "First curve was not bitwise-reproducible")
    exact(trace, record["trace"][0], "First route was not bitwise-reproducible")
    require(gradient == record["gradients"]["1"], "First history witness changed")
    require(record["first_update"] == {"state_sha256": fit.state_digest(model.state_dict()),
                                       "optimizer_sha256": fit.optimizer_digest(optimizer)},
            "First optimizer or parameter update was not bitwise-reproducible")

    comparison = None
    if condition == "native_ref":
        native, _, _ = fit.load_parent(birth)
        native.requires_grad_(True).train()
        native_curve, native_trace, _ = fit.parent_fit.update(native, fit.new_optimizer(native), fit.PARENT,
                                                               scene, q_draw, a_draw)
        exact(trace[:, :native_trace.shape[-1]], native_trace, "No-read first lives differ from native fit")
        exact(curve[:-1], native_curve[:-1], "No-read first update losses differ from native fit")
        torch.testing.assert_close(curve[-1], native_curve[-1], rtol=1e-6, atol=0.)
        state = model.state_dict()
        comparison = {"physical_lives_and_preclip_losses_equal": True,
                      "abs_gradient_norm_difference": float((curve[-1] - native_curve[-1]).abs()),
                      "max_abs_native_parameter_difference": 0., "native_parameters_differing": 0}
        for name, value in native.state_dict().items():
            if not value.is_floating_point():
                exact(state[name], value, "No-read original native anatomy differs")
                continue
            torch.testing.assert_close(state[name], value, rtol=0., atol=1e-7)
            comparison["native_parameters_differing"] += int(state[name].ne(value).sum())
            comparison["max_abs_native_parameter_difference"] = max(
                comparison["max_abs_native_parameter_difference"], float((state[name] - value).abs().max()))

    checkpoint = BytesIO()
    torch.save(dict(state=model.state_dict(), optimizer=optimizer.state_dict()), checkpoint)
    checkpoint.seek(0)
    stored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = fit.initial_model(birth, condition)
    optimizer = fit.new_optimizer(model)
    model.load_state_dict(stored["state"], strict=True)
    optimizer.load_state_dict(stored["optimizer"])
    second_curve, second_trace, _ = fit.update(model, optimizer, *fit.episode(birth, 2))
    exact(second_curve, record["curve"][1], "Second curve changed after the first weight update")
    exact(second_trace, record["trace"][1], "Second route changed after the first weight update")
    read_gradients = {name: float(value.grad.norm()) for name, value in model.named_parameters()
                      if name in fit.recall.READER_STATE_KEYS}
    require((all(value == 0. for value in read_gradients.values()) if condition == "native_ref"
             else all(value > 0. for value in read_gradients.values())), "Reader gradients did not follow source condition")

    require(fit.state_digest(initial) == record["initial_sha256"], "Initial model fingerprint mismatch")
    require(set(record["gradients"]) == {"1", str(fit.EASY_STEPS + 1)}, "Missing gradient witnesses")
    require(parent_audit.prior_audit.state_count(record) == len(list(model.parameters())), "Adam state incomplete")
    require(final.keys() == initial.keys(), "Model parameter layout changed")
    for name, value in model.named_buffers():
        exact(initial[name], final[name], "Frozen anatomical state changed during training")
        exact(initial[name], value, "Frozen anatomical state changed during replay")
    if condition == "native_ref":
        for name in read_gradients:
            exact(initial[name], final[name], "Disabled reader parameters changed")
    return {"first_update_replayed_bitwise": True, "second_update_replayed_bitwise": True,
            "second_update_resumed_from_serialized_state": True, "native_reference_original_first_step": comparison,
            "life_ticks": len(clock), "differentiable_ticks": before_settle, "settlement_ticks": world.COMMIT_TICKS,
            "through_history_gradient_norms": record["gradients"],
            "first_gradients_by_physical_tick": history_gradients, "second_reader_gradient_norms": read_gradients,
            "changed_parameters": {key: int(value.ne(final[key]).sum()) for key, value in initial.items()}}


def summarize(births, *, inherited_only=False):
    fit.parent_fit.prior_fit.configure("cpu")
    identity = fit.register()
    result = {"audit_sha256": fit.digest(__file__), "fit_protocol_sha256": identity,
              "births": list(births), "updates": fit.STEPS, "worlds_per_update": fit.BATCH, "pairs": {}}
    for birth in births:
        inherited = audit_inheritance(birth)
        record = {"inherited": inherited}
        result["pairs"][str(birth)] = record
        if inherited_only:
            print(birth, inherited["prior_maps"], flush=True)
            continue
        tables = independent_tables(birth)
        record["worlds"], record["conditions"] = tables[-1], {}
        choices, first_original_trace = {}, {}
        for condition in fit.CONDITIONS:
            model, metadata, sha = fit.load_final(birth, condition)
            checkpoint = fit.ledger_path(birth, condition)
            require(metadata["ledger_sha256"] == fit.digest(checkpoint), "Ledger checksum mismatch")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            require(saved["signature"] == metadata["signature"] and saved["step"] == fit.STEPS, "Ledger identity mismatch")
            require(fit.state_digest(saved["state"]) == metadata["state_sha256"] == saved["state_sha256"],
                    "Weights and ledger disagree")
            require(saved["initial_sha256"] == metadata["initial_sha256"] == inherited["augmented_state_sha256"],
                    "Initial states differed across training conditions")
            optimizer = fit.new_optimizer(model)
            optimizer.load_state_dict(saved["optimizer"])
            require(fit.optimizer_digest(optimizer) == saved["optimizer_sha256"], "Final optimizer digest mismatch")
            rows, route_counts = audit_routes(condition, saved, tables)
            parameters = replay_first_updates(birth, condition, saved, model.state_dict())
            initial = fit.initial_model(birth, condition).state_dict()
            model_file = fit.destination(birth, condition)
            delta = torch.load(model_file, map_location="cpu", weights_only=True)["parameter_delta"]
            require(delta.keys() == dict(model.named_parameters()).keys(), "Incomplete parameter delta")
            for key, value in delta.items():
                exact(value, saved["state"][key] - initial[key], f"Parameter delta differs for {key}")
            record["conditions"][condition] = {
                "weights_path": model_file.relative_to(fit.ROOT).as_posix(), "weights_sha256": sha,
                "ledger_path": checkpoint.relative_to(fit.ROOT).as_posix(), "ledger_sha256": metadata["ledger_sha256"],
                "seconds": saved["seconds"], "parameter_delta_sha256": fit.state_digest(delta),
                **route_counts, **parameters,
                **{name: dict(zip(fit.METRICS, saved["curve"][section].mean(0).tolist(), strict=True))
                   for name, section in (("first_256", slice(0, 256)), ("last_256", slice(-256, None)))},
            }
            choices[condition] = torch.stack((rows["query"], rows["action"]))
            first_original_trace[condition] = saved["trace"][0, :, :len(fit.parent_fit.LEDGER_TRACE)].clone()
        record["paired"] = {"identical_worlds_and_draws": choices["active"][0].numel(), "pairs": {}}
        for left, right in combinations(fit.CONDITIONS, 2):
            exact(first_original_trace[left], first_original_trace[right], "First history or route differed within a birth")
            same = choices[left].eq(choices[right])
            record["paired"]["pairs"][f"{left}-{right}"] = {"identical_pre_update_lives": fit.BATCH,
                                                              "same_query": int(same[0].sum()),
                                                              "same_action": int(same[1].sum()),
                                                              "same_both": int(same.all(0).sum())}
        print(birth, record["worlds"], record["paired"], flush=True)
    if not inherited_only:
        result["condition_totals"] = {}
        for condition in fit.CONDITIONS:
            cohort = [entry["conditions"][condition] for entry in result["pairs"].values()]
            result["condition_totals"][condition] = {
                key: sum(entry[key] for entry in cohort) for key in
                ("real_routes", "eligible_routes", "identity_targets", "query_right", "action_right",
                 "read_current_nonzero_rows")}
            for window in ("first_256", "last_256", "last_256_mean_read"):
                result["condition_totals"][condition][window] = {
                    key: sum(entry[window][key] for entry in cohort) / len(cohort) for key in cohort[0][window]}
    if tuple(births) == fit.BIRTHS:
        path = fit.EVIDENCE / ("fit-inheritance-audit.json" if inherited_only else "fit-audit.json")
        fit.parent_fit.prior_fit.storage._write_json(path, result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--birth", type=int, choices=fit.BIRTHS, action="append")
    parser.add_argument("--inherited-only", action="store_true")
    args = parser.parse_args()
    summarize(tuple(args.birth) if args.birth else fit.BIRTHS, inherited_only=args.inherited_only)


if __name__ == "__main__":
    main()
