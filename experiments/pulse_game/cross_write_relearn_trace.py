"""Replay the same physical histories through frozen practice continuations."""

import argparse
from dataclasses import replace
import json

import numpy as np
import torch

from . import cross_write_practice as practice, cross_write_ticks as ticks
from . import cross_write_ticks_report as metrics, receipt_order_eval as evaluation


PLAN = ticks.EVIDENCE / "relearn-trace-plan.md"
KINDS = ("parent", *practice.KINDS)
EXTRA = ("sense_guided", "independent_mixed_guided")
MODES = ("matched", "natural")
SENSOR_BITS = 1 << np.arange(evaluation.WORLD.PORTS, dtype=np.uint16)


def kinds(birth):
    return (*KINDS, *EXTRA) if birth == 732 else KINDS


def load(birth, kind):
    if kind in KINDS:
        return practice.load(birth, kind)
    old_kind = "parent" if kind == "sense_guided" else kind
    return evaluation.load(old_kind, birth)


def path(birth, kind):
    return ticks.DATA / f"relearn-trace-{kind}-{birth}.npz"


def visit(model, head, source, scene, site, draw, shown, starts, window, archived=None, trace_writes=False):
    state, trace, memory = source
    forced = torch.from_numpy(archived[0][:, 3]) if archived else None
    ready, query, trial, pre, activity = evaluation.stream.prepare(
        model, state, scene, site, draw, forced_query=forced)
    z_choice, m_choice, pre_output = head.run(trace, memory, pre, activity)
    contribution = (pre_output[0][-1] * m_choice).sum(1)
    p = (head.inherited.native_gain * model.logit(trial.final) + contribution).sigmoid()
    alternative = evaluation.SITES.body.try_side(model, ready, 1 - query.side)
    alt_p = (head.inherited.native_gain * model.logit(alternative.final) + contribution).sigmoid()
    weight = torch.where(query.side.bool(), query.probability, 1 - query.probability)
    integrated = weight * p + (1 - weight) * alt_p
    if archived:
        row, codes = archived
        np.testing.assert_array_equal(query.side.numpy(), row[:, 3])
        np.testing.assert_array_equal(query.probability.numpy(), row[:, 2])
        post = torch.from_numpy(((codes[..., None] & SENSOR_BITS) != 0).astype(np.float32))
        # The forced actual door is the recorded motor pulse, outside the sensory trace's feature construction.
        np.testing.assert_array_equal(post[0, :, :2].argmax(1).numpy(), row[:, 4])
        physical = row[:, 4:]
    else:
        door = (draw[:, 1] < p).long()
        post, room, endpoint, paid = evaluation.route_inputs(trial.final, scene, site, door, shown, starts, window)
        codes = post.numpy().astype(np.uint16) @ SENSOR_BITS
        physical = torch.stack((door, room, endpoint, paid), 1).numpy()
    row = np.column_stack((integrated.numpy(), p.numpy(), query.probability.numpy(), query.side.numpy(), physical))
    state = trial.final
    for pulse in post:
        state, _ = model.tick(state, pulse)
    trace, memory, post_output = head.run(z_choice, m_choice, post, None)
    reached = (state, trace, memory)
    if not trace_writes:
        return reached, row, codes, None, 0.
    w_pre, w_post = ticks.writes(head, pre, pre_output), ticks.writes(head, post, post_output)
    change_pre, check_mid = ticks.forward_increments(w_pre, source[2].numpy().astype(np.float64))
    change_post, check_end = ticks.forward_increments(w_post, check_mid)
    err = max(ticks.close_error(check_mid, m_choice.numpy()), ticks.close_error(check_end, memory.numpy()))
    return reached, row, codes, np.concatenate((change_pre, change_post)), err


def measure_pair(model, head, scene, sites, old, reached, change, roles, draws, current, *, natural):
    measured = []
    errors = []
    for site, draw in zip(roles, draws, strict=True):
        identity = sites[site]
        truth = scene.best[:, site].numpy()
        query = ticks.probe(model, head, reached, old[2], scene, identity, draw, truth)
        # Grading truth has no path into the unlabelled query vectors or motor outputs.
        altered = replace(scene, best=1 - scene.best)
        invisible = ticks.probe(model, head, reached, old[2], altered, identity, draw, 1 - truth)
        for key in ("reader", "final_key", "offset", "native", "logits", "query", "sample_query"):
            np.testing.assert_array_equal(query[key], invisible[key])
        np.testing.assert_allclose(query["hit"], 1 - invisible["hit"], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(query["sample_hit"], ~invisible["sample_hit"])
        if natural and site == roles[0]:
            np.testing.assert_allclose(query["hit"][1], ticks.correct(current[:, 0], truth), rtol=0, atol=1e-7)
            np.testing.assert_array_equal(query["sample_hit"][1], current[:, 7] > 0)
        sign = query["sign"]
        attribution = (change * query["reader"]).sum(-1).T * sign[:, None]
        observed = (query["logits"][1].astype(np.float64) - query["logits"][0]) * sign[:, None]
        errors.append(max(query["logit_error"], ticks.close_error(
            np.repeat(attribution.sum(axis=1)[:, None], 2, axis=1), observed)))
        measured.append(dict(reader=query["reader"], final_key=query["final_key"], sign=sign,
                             hit=query["hit"].T, sample_hit=query["sample_hit"].T, attribution=attribution))
    return {f"{role}_{key}": vals[key] for role, vals in zip(metrics.ROLES, measured, strict=True)
            for key in vals}, max(errors)


@torch.inference_mode()
def collect(birth, kind):
    model, head, sha = load(birth, kind)  # practice.load rejects partial and mismatched fit checkpoints.
    assert not model.training and not head.training and not head.body_inputs
    scene, table, draws, timing_data = evaluation.panel(birth)
    shown = torch.from_numpy(evaluation.visual_map(birth, table))
    sites = [torch.full((len(scene),), s, dtype=torch.long) for s in (0, 1)]
    independent = ticks.other_draws(table, birth)
    base_path = evaluation.archive(ticks.KIND, birth)
    arms, checked, abs_errors = {}, {}, {}
    with np.load(base_path) as archive:
        np.testing.assert_array_equal(archive["design"], evaluation.design_hash(birth))
        np.testing.assert_array_equal(archive["checkpoint"], evaluation.DIGEST(evaluation.checkpoint(ticks.KIND, birth)))
        for mode in MODES:
            parts = []
            errors = []
            n_verified = 0
            forced = mode == "matched"
            for label in evaluation.NEAR:
                window, starts = timing_data[label]
                for order in evaluation.ORDERS[:2]:
                    initial = (model.start(len(scene)), *head.start(len(scene)))
                    history, rows, changes = [initial], [], []
                    for i, site in enumerate(order):
                        rank = order[:i].count(site)
                        idx = evaluation.PREFIX_INDEX[order[:i + 1]]
                        old_row = archive[f"routes/{label}"][idx]
                        old_codes = archive[f"sensors/{label}"][idx]
                        draw = draws[site, rank]
                        starts_at = starts[site, rank]
                        replay = (old_row, old_codes) if forced else None
                        source = history[-1]
                        updated, row, codes, change, err = visit(model, head, source, scene, sites[site], draw,
                                                                 shown, starts_at, window, replay,
                                                                 trace_writes=i + 1 in ticks.POSITIONS)
                        if forced:
                            np.testing.assert_array_equal(row[:, 2:], old_row[:, 2:])
                            np.testing.assert_array_equal(codes, old_codes)
                        else:
                            natural = evaluation.actual_visit(model, head, *source, scene, sites[site], draw,
                                                              shown, starts_at, window, False)
                            for a, b in zip(updated, natural[:3], strict=True):
                                if torch.is_tensor(a):
                                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                                else:
                                    for field in a.__dataclass_fields__:
                                        torch.testing.assert_close(getattr(a, field), getattr(b, field), rtol=0, atol=0)
                            np.testing.assert_array_equal(row, natural[3])
                            np.testing.assert_array_equal(codes, natural[4])
                        evaluation.verify_route(table, shown.numpy(), site, draw.numpy(), starts_at,
                                                window, False, old_row if forced else row, codes)
                        if kind == "parent":
                            np.testing.assert_array_equal(row, old_row)
                            np.testing.assert_array_equal(codes, old_codes)
                        n_verified += len(table)
                        history.append(updated)
                        rows.append(row)
                        changes.append(change)
                        errors.append(err)
                    for i in ticks.POSITIONS:
                        target, other = order[i], order[i - 1]
                        old, reached = history[i - 1:i + 1]
                        target_draw = draws[target, order[:i].count(target)]
                        query, err = measure_pair(model, head, scene, sites, old, reached, changes[i - 1],
                                                  (target, other), (target_draw, independent), rows[i], natural=not forced)
                        errors.append(err)
                        scope = (table[:, 1] != table[:, 2]) & (shown[:, target].numpy() != table[:, target + 1])
                        part = dict(panel_row=np.arange(len(table)), table=table, intervening_choice=rows[i - 1],
                                    timing=np.full(len(table), label), order=np.full(len(table), evaluation.order_name(order)),
                                    position=np.full(len(table), i), target=np.full(len(table), target), **query)
                        parts.append({key: value[scope] for key, value in part.items()})
            checked[mode] = n_verified
            abs_errors[mode] = max(errors)
            combined = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
            assert len(combined["table"]) == 768
            if kind == "parent":
                with np.load(ticks.raw_path(birth)) as saved:
                    for field in ("table", "timing", "order", "position", "old_reader", "other_reader",
                                  "old_hit", "other_hit", "old_attribution", "other_attribution"):
                        np.testing.assert_array_equal(combined[field], saved[field])
            arms.update({f"{mode}/{key}": value for key, value in combined.items()})
    ticks.evaluation.store._write_raw(path(birth, kind), **arms, checkpoint=sha, plan=evaluation.DIGEST(PLAN),
                                      code=evaluation.DIGEST(__file__), parent_archive=evaluation.DIGEST(base_path),
                                      qa=json.dumps(dict(verified=checked, max_abs_error=abs_errors)))
    print(birth, kind, checked, abs_errors, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--birth", type=int, choices=ticks.STUDY_BIRTHS, required=True)
    parser.add_argument("--kind", choices=(*KINDS, *EXTRA))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for kind in (args.kind,) if args.kind else kinds(args.birth):
        collect(args.birth, kind)


if __name__ == "__main__":
    main()
