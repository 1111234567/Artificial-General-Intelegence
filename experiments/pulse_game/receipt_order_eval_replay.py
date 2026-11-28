"""Matched illustrative replay of the last local receipt in canonical alternating lives."""

import argparse
from collections import defaultdict

import numpy as np
import torch

from . import receipt_order_eval as evaluation


METRICS = ("factual_immediate_expected", "factual_immediate_sampled", "factual_switch_expected",
           "factual_switch_sampled", "faithful_immediate_expected", "faithful_immediate_sampled",
           "faithful_switch_expected", "faithful_switch_sampled", "intervening_door_changed")
BLANK_METRICS = ("blank_expected", "blank_sampled")


def advance_silently(model, head, source, window):
    state, trace, memory = source
    world = evaluation.WORLD
    pre = evaluation.SITES.SITE_TICKS + world.GOAL_TICKS + world.PREPARATION_TICKS + world.TRIAL_TICKS
    zero = world.senses(state)
    for count in (pre, 6 + window):
        for _ in range(count):
            state, _ = model.tick(state, zero)
        trace, memory, _ = head.run(trace, memory, zero.expand(count, -1, -1), None)
    return state, trace, memory


@torch.inference_mode()
def replay(birth, *, blank=False):
    kind = "independent_mixed"
    model, head, checkpoint = evaluation.load(kind, birth)
    scene, table, draws, timing = evaluation.panel(birth)
    shown = torch.from_numpy(evaluation.visual_map(birth, table))
    best = table[:, 1:3]
    conflict = best[:, 0] != best[:, 1]
    metrics = METRICS + BLANK_METRICS if blank else METRICS
    totals, counts = defaultdict(lambda: np.zeros(len(metrics))), defaultdict(int)

    def hit(rows, s):
        return np.where(best[:, s], rows[:, 0], 1 - rows[:, 0]), rows[:, -1] > 0

    with np.load(evaluation.archive(kind, birth)) as raw:
        np.testing.assert_array_equal(raw["checkpoint"], checkpoint)
        for label in evaluation.NEAR:
            window, starts = timing[label]
            archived = raw[f"routes/{label}"]
            for order in evaluation.ORDERS[:2]:
                target = order[1]
                identities = [torch.full((len(scene),), site, dtype=torch.long) for site in (0, 1)]
                source = (model.start(len(scene)), *head.start(len(scene)))
                before, rows, codes = [], [], []

                def visit(current, position, visible=shown):
                    site = order[position]
                    j = order[:position].count(site)
                    return evaluation.actual_visit(model, head, *current, scene, identities[site], draws[site, j],
                                                   visible, starts[site, j], window, False)

                for i in range(len(order)):
                    before.append(source)
                    state, trace, memory, row, code = visit(source, i)
                    source = state, trace, memory
                    np.testing.assert_array_equal(row, archived[evaluation.PREFIX_INDEX[order[:i + 1]]])
                    rows.append(row)
                    codes.append(code)

                last_faithful = shown.clone()
                last_faithful[:, target] = scene.best[:, target]
                scope = conflict & (shown[:, target].numpy() != best[:, target])
                for i in (3, 5):
                    previous = i - 2
                    factual_immediate = visit(before[previous + 1], i)[3]
                    state, trace, memory, intervened, changed_codes = visit(before[previous], previous, last_faithful)
                    # Only the visual endpoint identity on the same already-chosen route is switched.
                    np.testing.assert_array_equal(intervened[:, [0, 1, 2, 3, 4, 5, 7]],
                                                  rows[previous][:, [0, 1, 2, 3, 4, 5, 7]])
                    pulse_delta = codes[previous] ^ changed_codes
                    outside_endpoint = np.uint16(1023 ^ (16 + 32 + 64))
                    np.testing.assert_array_equal(pulse_delta & outside_endpoint, np.zeros_like(pulse_delta))
                    first_visual_tick = 6 + starts[target, order[:previous].count(target), 0, 0]
                    np.testing.assert_array_equal(np.flatnonzero(pulse_delta[:, scope].any(1)),
                                                  [first_visual_tick, first_visual_tick + 1])

                    faithful_immediate = visit((state, trace, memory), i)[3]
                    a, b, c, other, _ = visit((state, trace, memory), i - 1)
                    faithful_switch = visit((a, b, c), i)[3]
                    outcomes = (*hit(factual_immediate, target), *hit(rows[i], target),
                                *hit(faithful_immediate, target), *hit(faithful_switch, target),
                                other[:, 4] != rows[i - 1][:, 4])
                    if blank:
                        rested = advance_silently(model, head, before[previous + 1], window)
                        outcomes += hit(visit(rested, i)[3], target)
                    values = np.column_stack(outcomes)
                    own = f"own_{order[:i].count(target)}"
                    paid = rows[previous][:, 7]
                    door = rows[previous][:, 4]
                    marker = target ^ table[:, 3]
                    filters = {"all": scope, own: scope, label: scope}
                    for name, variable, levels in (("pay", paid, (-1, 1)), ("door", door, (0, 1)),
                                                   ("marker", marker, (0, 1)), ("goal", table[:, 0], range(6))):
                        for level in levels:
                            filters[f"{name}_{level}"] = scope & (variable == level)
                            filters[f"{own}/{name}_{level}"] = filters[f"{name}_{level}"]
                    for physical_door in (0, 1):
                        for sign in (-1, 1):
                            filters[f"door_{physical_door}/pay_{sign}"] = scope & (door == physical_door) & (paid == sign)
                    for key, mask in filters.items():
                        totals[key] += values[mask].sum(0, dtype=np.float64)
                        counts[key] += np.count_nonzero(mask)

    return dict(checkpoint=checkpoint, strata={key: dict(rows=int(counts[key]), **{
        name: float(value / counts[key]) for name, value in zip(metrics, row, strict=True)
    }) for key, row in totals.items() if counts[key]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--birth", type=int, choices=evaluation.BIRTHS, action="append")
    parser.add_argument("--blank", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    registration = evaluation.register()
    by_birth = {}
    for birth in args.birth or (732, 731):
        by_birth[str(birth)] = replay(birth, blank=args.blank)
        print(birth, by_birth[str(birth)]["strata"]["all"], flush=True)
    destination = "eval-blank-replay.json" if args.blank else "eval-replay.json"
    evaluation.store._write_json(evaluation.EVIDENCE / destination, dict(
        designation="Exploratory matched replay requested after primary outcome",
        protocol=registration, orders=("ABABAB", "BABABA"), cases=("round 4", "round 6"),
        meanings=dict(factual_immediate="same query/decision uniform draws as later switch, tested earlier read-only",
                      faithful="last same-site display endpoint alone set faithful on the already-chosen route",
                      switch="actual schedule carries state through the intervening other-site visit",
                      blank="advance the factual body, trace and memory for 37 silent ticks instead of the other-site visit"),
        by_birth=by_birth,
    ))


if __name__ == "__main__":
    main()
