"""Trace one paired, physically identical panel example from the original body."""

from dataclasses import replace
import json

import numpy as np
import torch

from . import cross_write_selective_eval as study, cross_write_ticks as ticks, receipt_order_eval as evaluation


BIRTH = 732
OUT = study.ASSETS / "selective-trace.json"
RULE = ("First timing then site then panel index with final conflict, identical five physical routes, "
        "parent failure on either terminal door, and either restricted arm correct on both. "
        "Fallback to first common route with parent failure.")


def archive(kind):
    location = study.official.path if kind in study.BASE else study.path
    return location(BIRTH, kind)


@torch.inference_mode()
def replay(terrain, table, tape, label, active):
    known = terrain.best
    altered = known.clone()
    altered[:, active] ^= 1
    target = replace(terrain, best=altered)
    starts = np.broadcast_to(study.PLACEMENTS[label], (len(terrain), 2)).copy()
    sites = [torch.full((len(terrain),), value, dtype=torch.long) for value in (0, 1)]
    order = (active, 1 - active) * 2
    cases = {}
    for kind in study.KINDS:
        model, head, digest = study.load(BIRTH, kind)
        source = (model.start(len(terrain)), *head.start(len(terrain)))
        history = []
        for i, site in enumerate(order):
            st, z, m, row, _ = evaluation.actual_visit(model, head, *source, terrain, sites[site],
                                                        tape[site, order[:i].count(site)], known, starts, 16, False)
            history.append(row[:, 3:])
            source = (st, z, m)
        st, z, m, receipt, _ = evaluation.actual_visit(model, head, *source, target, sites[active], tape[active, 2],
                                                        known, starts, 16, False)
        reached = (st, z, m)
        history.append(receipt[:, 3:])
        with np.load(archive(kind)) as raw:
            stem = f"reversal/{label}/{active}/1/0"
            np.testing.assert_equal(receipt, raw[stem + "/receipt"])
            real = {role: raw[stem + "/" + role] for role in ("old", "current")}
        cases[kind] = dict(model=model, head=head, origin=source, reached=reached, route=receipt, checkpoint=digest,
                           physical=np.stack(history, axis=1), terminal=real)
    shared = np.ones(len(table), dtype=bool)
    factual = cases["parent"]
    for case in cases.values():
        shared &= (factual["physical"] == case["physical"]).all(axis=(1, 2))
    disagreement = altered[:, 0].numpy() != altered[:, 1].numpy()
    eligible = shared & disagreement
    passed = {kind: (case["terminal"]["old"][:, 7] > 0) & (case["terminal"]["current"][:, 7] > 0)
              for kind, case in cases.items()}
    failure = eligible & ~passed["parent"]
    repaired = failure & (passed["address"] | passed["gate"])
    return cases, sites, starts, target, failure, repaired


def inspect(row, cases, target, starts, sites, tape, known, active):
    output = {}
    pre = len(ticks.PRE_PHASES)
    reward = pre + 6 + int(starts[row, 1])
    packet = slice(reward, reward + 2)
    for kind, case in cases.items():
        model, head = case["model"], case["head"]
        source, reached = case["origin"], case["reached"]
        change, terms, errors = ticks.between(model, head, source, reached, target, sites[active], tape[active, 2],
                                               known, starts, 16, case["route"])
        branch = dict(checkpoint=case["checkpoint"], memories=[source[2][row].tolist(), reached[2][row].tolist()],
                      reward_keys=terms.key[packet, row].tolist(), reward_gates=terms.gate[packet, row].tolist(),
                      reward_values=terms.value[packet, row].tolist(), reward_increments=change[packet, row].tolist(),
                      max_memory_reconstruction_error=max(errors))
        for role, site in (("old", 1 - active), ("current", active)):
            truth = target.best[:, site].numpy()
            measured = ticks.probe(model, head, reached, source[2], target, sites[site], tape[site, 3], truth)
            actual = case["terminal"][role]
            np.testing.assert_allclose(measured["hit"][1], study.probability(actual, truth), atol=2e-7, rtol=0)
            np.testing.assert_array_equal(measured["sample_hit"][1], actual[:, 7] > 0)
            reader = measured["reader"][row]
            shift = measured["sign"][row] * (change[:, row] @ reader)
            direct = measured["sign"][row] * (measured["logits"][1, row] - measured["logits"][0, row])
            ticks.close_error(np.repeat(shift.sum(), 2), direct)
            branch[role] = dict(effective_reader=reader.tolist(), right_door=int(actual[row, 4]),
                                true_good_door=int(truth[row]), payoff=int(actual[row, 7]),
                                expected_hit=float(study.probability(actual, truth)[row]),
                                signed_logit_shift_all_writes=float(shift.sum()), reward_logit_shifts=shift[packet].tolist())
        readers = [np.array(branch[role]["effective_reader"]) for role in ("old", "current")]
        branch["reader_cosine"] = float(readers[0] @ readers[1] / np.prod([np.linalg.norm(x) for x in readers]))
        output[kind] = branch
    np.testing.assert_array_equal(output["parent"]["reward_gates"], output["address"]["reward_gates"])
    np.testing.assert_array_equal(output["parent"]["reward_values"], output["address"]["reward_values"])
    np.testing.assert_array_equal(output["parent"]["reward_keys"], output["gate"]["reward_keys"])
    np.testing.assert_array_equal(output["parent"]["reward_values"], output["gate"]["reward_values"])
    return output


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    terrain, table, tape, _ = study.official.panel(BIRTH)
    fallback, chosen = None, None
    for label in study.PLACEMENTS:
        for active in (0, 1):
            entry = replay(terrain, table, tape, label, active)
            failure, repaired = entry[-2:]
            if fallback is None and failure.any():
                fallback = label, active, int(np.flatnonzero(failure)[0]), entry
            if repaired.any():
                chosen = label, active, int(np.flatnonzero(repaired)[0]), entry
                break
        if chosen is not None:
            break
    example = chosen if chosen is not None else fallback
    if example is None:
        raise ValueError("No common, parent-failing physical trajectory was found")
    label, active, row, (cases, sites, starts, target, failure, repaired) = example
    output = dict(birth=BIRTH, timing=label, site=active, panel_row=row, scene=table[row].tolist(),
                  physical=cases["parent"]["physical"][row].tolist(),
                  selection=RULE, qualifying_parent_failures=int(failure.sum()),
                  qualifying_restricted_successes=int(repaired.sum()),
                  by_arm=inspect(row, cases, target, starts, sites, tape, terrain.best, active),
                  source=study.DIGEST(__file__), evaluation=study.DIGEST(study.OUTPUT))
    study.store._write_json(OUT, output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
