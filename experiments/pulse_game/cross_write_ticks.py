"""Attribute natural cross-site coefficient changes to their original ticks."""

import argparse
from dataclasses import dataclass
from itertools import product
import json

import numpy as np
import torch
from torch.nn.functional import linear

from . import receipt_order_eval as evaluation, receipt_order_fork as fork


KIND = "independent_mixed"
DATA = evaluation.SITES.ROOT / "data/cross-write-20261121"
EVIDENCE = evaluation.SITES.ROOT / "docs/evidence/cross-write-20261121"
PLAN = EVIDENCE / "ticks-plan.md"
STUDY_BIRTHS = tuple(range(731, 737))
POSITIONS = (3, 5)
OTHER_DRAW_SEED = 37922173
ATOL = 2e-5
PRE_PHASES = (
    *(("site",) * evaluation.SITES.SITE_TICKS),
    *(("goal",) * evaluation.WORLD.GOAL_TICKS),
    *(("prepare",) * evaluation.WORLD.PREPARATION_TICKS),
    *(("trial",) * evaluation.WORLD.TRIAL_TICKS),
)
PHASES = ("site", "goal", "prepare", "trial", "door", "room",
          "before_events", "visual", "reward", "between_events", "after_events")


@dataclass(frozen=True)
class Writes:
    key: np.ndarray
    gate: np.ndarray
    value: np.ndarray


def phases(window, visual, reward):
    """Physical meaning of every zero-based tick in the intervening visit."""
    first, last = sorted((visual, reward))
    pre = (*PRE_PHASES, "door", "room", "room", *("before_events",) * 3)
    window_phases = ["between_events"] * window
    window_phases[:first] = ["before_events"] * first
    window_phases[last + 2:] = ["after_events"] * (window - last - 2)
    window_phases[visual:visual + 2] = ["visual"] * 2
    window_phases[reward:reward + 2] = ["reward"] * 2
    return (*pre, *window_phases)


def writes(head, tape, readout):
    key, action, gate_logit = readout
    taste = tape[..., 8] - tape[..., 9]
    event = torch.stack((action, taste), dim=-1)
    inherited = head.inherited
    value = linear(event, inherited.value_in, inherited.value_bias).tanh() @ inherited.value_out
    gate = inherited.rate.sigmoid() * gate_logit.sigmoid()
    return Writes(*(tensor.numpy().astype(np.float64) for tensor in (key, gate, value)))


def forward_increments(w, memory):
    """Sequential double-precision evaluation of the natural affine writes."""
    increments = []
    for key, gate, value in zip(w.key, w.gate, w.value, strict=True):
        error = value - (key * memory).sum(-1)
        increment = (gate * error)[:, None] * key
        increments.append(increment)
        memory = memory + increment
    return np.stack(increments), memory


def effective_read(w):
    """Fold the affine update sequence backward from the natural final read."""
    reader = w.key[-1].copy()
    offset = np.zeros(reader.shape[0])
    for key, gate, value in zip(w.key[::-1], w.gate[::-1], w.value[::-1], strict=True):
        weight = gate * (key * reader).sum(-1)
        offset += weight * value
        reader -= weight[:, None] * key
    return reader, offset


def close_error(reconstructed, native):
    np.testing.assert_allclose(reconstructed, native, rtol=0, atol=ATOL)
    return float(np.max(abs(reconstructed - native)))


def between(model, head, previous, reached, scene, site, draw, shown, starts, window, route):
    """Trace actual native gates and the chosen route without changing a replay decision."""
    state, trace, memory = previous
    _, query, trial, pre, activity = evaluation.stream.prepare(model, state, scene, site, draw)
    post_trace, post_memory, output = head.run(trace, memory, pre, activity)
    p = (head.inherited.native_gain * model.logit(trial.final)
         + (output[0][-1] * post_memory).sum(1)).sigmoid()
    np.testing.assert_array_equal(query.side.numpy(), route[:, 3])
    np.testing.assert_array_equal(p.numpy(), route[:, 1])
    door = (draw[:, 1] < p).long()
    np.testing.assert_array_equal(door.numpy(), route[:, 4])
    post, *_ = evaluation.route_inputs(trial.final, scene, site, door, shown, starts, window)
    final_trace, final_memory, post_output = head.run(post_trace, post_memory, post, None)
    torch.testing.assert_close(final_trace, reached[1], rtol=0, atol=0)
    torch.testing.assert_close(final_memory, reached[2], rtol=0, atol=0)
    pre_writes = writes(head, pre, output)
    post_writes = writes(head, post, post_output)
    pre_change, reconstructed_mid = forward_increments(pre_writes, memory.numpy().astype(np.float64))
    post_change, reconstructed_final = forward_increments(post_writes, reconstructed_mid)
    err_mid = close_error(reconstructed_mid, post_memory.numpy())
    err_final = close_error(reconstructed_final, reached[2].numpy())
    change = np.concatenate((pre_change, post_change))
    all_writes = Writes(*(np.concatenate((getattr(pre_writes, name), getattr(post_writes, name)))
                         for name in ("key", "gate", "value")))
    assert len(change) == 37
    return change, all_writes, (err_mid, err_final)


def right_probabilities(q, branches):
    return (1 - q) * branches[..., 0] + q * branches[..., 1]


def correct(probability, best):
    return np.where(best == 1, probability, 1 - probability)


def probe(model, head, reached, old_memory, scene, site, draw, best):
    """Extract final branch logits and their affine dependence on incoming coefficients."""
    state, trace, live_memory = reached
    q, left, right, tape = fork.prep_query(model, state, scene, site, draw)
    mem, outputs = [], []
    for memory in (old_memory, live_memory):
        _, end, output = head.run(trace, memory, tape, None)
        mem.append(end)
        outputs.append(output)
    for left_output, right_output in zip(*outputs, strict=True):
        torch.testing.assert_close(left_output, right_output, rtol=0, atol=0)
    w = writes(head, tape, outputs[0])
    directional, offset = effective_read(w)
    coefficients = np.stack((old_memory.numpy(), live_memory.numpy()))
    analytical = (directional * coefficients).sum(-1) + offset
    native = head.inherited.native_gain * torch.stack((left, right), dim=-1)
    choices = [(native + (outputs[0][0][-1] * end).sum(1)[:, None]) for end in mem]
    logits = torch.stack(choices)
    signed = 2 * best - 1
    q = q.numpy().astype(np.float64)
    sampled_query = draw[:, 0].numpy() < q
    probabilities = logits.sigmoid().numpy().astype(np.float64)
    sampled_door = draw[:, 1].numpy() < np.where(sampled_query, probabilities[..., 1], probabilities[..., 0])
    error = close_error(analytical[..., None] + native.numpy(), logits.numpy())
    return dict(reader=directional, final_key=w.key[-1], offset=offset, native=native.numpy(),
                logits=logits.numpy(), query=q, sample_query=sampled_query,
                hit=correct(right_probabilities(q, probabilities), best), sample_hit=sampled_door == best,
                sign=signed, draw=draw.numpy(), logit_error=error)


def other_draws(table, birth):
    _, paired = np.unique(table[:, [0, 3, 4, 5]], axis=0, return_inverse=True)
    rng = np.random.default_rng([OTHER_DRAW_SEED, birth])
    return torch.from_numpy(rng.random((paired.max() + 1, 2), dtype=np.float32)[paired])


def old_state_forks(model, head, history, scene, place, draw, best):
    """Replicate all eight cells of the earlier body/trace/coefficient fork."""
    natives = [fork.prep_query(model, src[0], scene, place, draw) for src in history]
    hit = {}
    for body, trace, memory in product((0, 1), repeat=3):
        observation = fork.probe(head, history[trace][1], history[memory][2], natives[body], draw)
        branches = observation[:, 1:3].astype(np.float64)
        right = right_probabilities(observation[:, 0].astype(np.float64), branches)
        hit[f"body{body}_trace{trace}_memory{memory}"] = correct(right, best)
    return hit


def case_arrays(model, head, history, scene, table, sites, draw_bank, shown, starts, window, order, i, routes, timing):
    old, reached = history[i - 1:i + 1]
    target, other = order[i], order[i - 1]
    draws, independent = draw_bank
    old_draw = draws[target, order[:i].count(target)]
    intervening_draw = draws[other, order[:i - 1].count(other)]
    visit_starts = starts[other, order[:i - 1].count(other)]
    previous_choice, intervening, current = routes[i - 2:i + 1]
    best = table[:, 1:3]
    mask = (best[:, 0] != best[:, 1]) & (shown[:, target].numpy() != best[:, target])
    old_fork = old_state_forks(model, head, (old, reached), scene, sites[target], old_draw, best[:, target])
    change, actual, errors = between(model, head, old, reached, scene, sites[other], intervening_draw, shown,
                                     visit_starts, window, intervening)
    result = dict(table=table, panel_row=np.arange(len(table)), shown=shown.numpy(),
                  timing=np.full(len(table), timing), order=np.full(len(table), evaluation.order_name(order)),
                  position=np.full(len(table), i), target=np.full(len(table), target),
                  memory=np.stack((old[2].numpy(), reached[2].numpy()), axis=1),
                  increment=change.transpose(1, 0, 2), address=actual.key.transpose(1, 0, 2),
                  gate=actual.gate.T, value=actual.value.T,
                  previous_choice=previous_choice, intervening_choice=intervening, current_choice=current)
    logit_errors, telescoping_errors = [], []
    for role, site, draw in (("old", target, old_draw), ("other", other, independent)):
        query = probe(model, head, reached, old[2], scene, sites[site], draw, best[:, site])
        logit_errors.append(query.pop("logit_error"))
        sign = query["sign"]
        attribution = (change * query["reader"]).sum(-1).T * sign[:, None]
        shift = (query["logits"][1].astype(np.float64) - query["logits"][0]) * sign[:, None]
        telescoping_errors.append(close_error(np.repeat(attribution.sum(1)[:, None], 2, axis=1), shift))
        for field in ("logits", "hit", "sample_hit"):
            # Raw arrays are row-first, then coefficient condition.
            query[field] = np.swapaxes(query[field], 0, 1)
        result.update({f"{role}_{name}": value for name, value in query.items()})
        result[f"{role}_attribution"] = attribution
    np.testing.assert_array_equal(result["old_sample_query"], current[:, 3])
    np.testing.assert_array_equal(result["old_sample_hit"][:, 1], current[:, 7] > 0)
    np.testing.assert_allclose(result["old_hit"][:, 1], correct(current[:, 0], best[:, target]), rtol=0, atol=1e-7)
    for mode in (0, 1):
        np.testing.assert_allclose(result["old_hit"][:, mode], old_fork[f"body1_trace1_memory{mode}"],
                                   rtol=0, atol=1e-7)
    checks = dict(intervening_pre_memory=errors[0], intervening_final_memory=errors[1],
                  old_logit=logit_errors[0], other_logit=logit_errors[1],
                  old_tick_sum=telescoping_errors[0], other_tick_sum=telescoping_errors[1])
    return {name: value[mask] for name, value in result.items()}, {key: val[mask] for key, val in old_fork.items()}, checks


def raw_path(birth):
    return DATA / f"ticks-{birth}.npz"


def protocol():
    return dict(plan=evaluation.DIGEST(PLAN), code=evaluation.DIGEST(__file__),
                evaluation=evaluation.DIGEST(evaluation.REGISTRATION), births=STUDY_BIRTHS,
                old_state_fork=evaluation.DIGEST(evaluation.EVIDENCE / "state-fork.json"),
                orders=[evaluation.order_name(order) for order in evaluation.ORDERS[:2]],
                timing={label: evaluation.HELD_OUT[label] for label in evaluation.NEAR},
                tick_phases={label: phases(*evaluation.HELD_OUT[label]) for label in evaluation.NEAR},
                phases=PHASES, positions=POSITIONS, other_draw_seed=OTHER_DRAW_SEED,
                native_logit_max_abs_error=ATOL, design={birth: evaluation.design_hash(birth) for birth in STUDY_BIRTHS},
                selection="conflicting true best doors, misleading display at old site",
                split="even goal indices for calibration, odd goal indices for check",
                torch=str(torch.__version__), numpy=np.__version__, device="cpu", threads=1)


@torch.inference_mode()
def collect(birth):
    model, head, checkpoint = evaluation.load(KIND, birth)
    assert not head.body_inputs
    scene, table, draws, timing_panel = evaluation.panel(birth)
    shown = torch.from_numpy(evaluation.visual_map(birth, table))
    independent_draw = other_draws(table, birth)
    sites = [torch.full((len(scene),), site, dtype=torch.long) for site in (0, 1)]
    canonical = evaluation.archive(KIND, birth)
    parts, impact, errors = [], [], []
    with np.load(canonical) as archive:
        for name, expected in (("checkpoint", checkpoint), ("protocol", evaluation.DIGEST(evaluation.REGISTRATION)),
                               ("design", evaluation.design_hash(birth)), ("table", table), ("draws", draws.numpy()),
                               ("visual_map", shown.numpy())):
            np.testing.assert_array_equal(archive[name], expected)
        for timing in evaluation.NEAR:
            window, starts = timing_panel[timing]
            route_archive, code_archive = archive[f"routes/{timing}"], archive[f"sensors/{timing}"]
            for order in evaluation.ORDERS[:2]:
                history, routes = [(model.start(len(scene)), *head.start(len(scene)))], []
                for position, site in enumerate(order):
                    rank = order[:position].count(site)
                    result = evaluation.actual_visit(model, head, *history[-1], scene, sites[site],
                                                     draws[site, rank], shown, starts[site, rank], window, False)
                    prefix = evaluation.PREFIX_INDEX[order[:position + 1]]
                    np.testing.assert_array_equal(result[3], route_archive[prefix])
                    np.testing.assert_array_equal(result[4], code_archive[prefix])
                    history.append(result[:3])
                    routes.append(result[3])
                for i in POSITIONS:
                    part, change, check = case_arrays(model, head, history, scene, table, sites,
                                                      (draws, independent_draw), shown, starts, window,
                                                      order, i, routes, timing)
                    parts.append(part)
                    impact.append(change)
                    errors.append(check)
    rows = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    assert len(rows["table"]) == 768
    forks = {key: float(np.concatenate([case[key] for case in impact]).mean()) for key in impact[0]}
    old_report = json.loads((evaluation.EVIDENCE / "state-fork.json").read_text(encoding="utf8"))["by_birth"]
    prior_error = None
    if str(birth) in old_report:
        previous = old_report[str(birth)]
        assert previous["rows"] == len(rows["table"]) and previous["checkpoint"] == checkpoint
        prior_error = close_error(np.array(list(forks.values())),
                                  np.array([previous["mean"][name] for name in forks]))
    qa = {key: max(check[key] for check in errors) for key in errors[0]}
    qa.update(fork_max_abs_error=prior_error, verified_visit_rows=2 * 2 * 6 * len(table))
    evaluation.store._write_raw(raw_path(birth), **rows, checkpoint=checkpoint, archive=evaluation.DIGEST(canonical),
                                plan=evaluation.DIGEST(PLAN), code=evaluation.DIGEST(__file__),
                                checks=json.dumps(qa), state_fork=json.dumps(forks))
    return qa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--birth", type=int, choices=STUDY_BIRTHS, action="append")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    evaluation.store._write_json(EVIDENCE / "ticks-protocol.json", protocol())
    for birth in args.birth or STUDY_BIRTHS:
        print(birth, collect(birth), flush=True)


if __name__ == "__main__":
    main()
