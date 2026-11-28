"""Exploratory follow-up on receipt count and the other site's cue alignment."""

from itertools import product

import numpy as np

from . import receipt_order_eval as evaluation


def read_strata(kind, birth):
    _, table, _, _ = evaluation.panel(birth)
    best = table[:, 1:3]
    misleading = evaluation.visual_map(birth, table) != best
    conflict = best[:, 0] != best[:, 1]
    strata = {}

    def add(key, exact, sampled, select):
        values = strata.setdefault(key, np.zeros(3))
        values += np.count_nonzero(select), exact[select].sum(dtype=np.float64), sampled[select].sum()

    with np.load(evaluation.archive(kind, birth)) as data:
        for timing in evaluation.NEAR:
            rows = data[f"routes/{timing}"]
            for order in evaluation.ORDERS:
                for j, site in enumerate(order):
                    own = order[:j].count(site)
                    if not own or order[j - 1] == site:
                        continue
                    row = rows[evaluation.PREFIX_INDEX[order[:j + 1]]]
                    right = row[:, 0]
                    exact = np.where(best[:, site], right, 1 - right)
                    sampled = row[:, -1] > 0
                    scope = conflict & misleading[:, site]
                    add("pooled", exact, sampled, scope)
                    add(timing, exact, sampled, scope)
                    add(f"own_{own}", exact, sampled, scope)
                    for aligned in (False, True):
                        other = ~misleading[:, 1 - site] if aligned else misleading[:, 1 - site]
                        label = "other_aligned" if aligned else "other_misleading"
                        add(label, exact, sampled, scope & other)
                        add(f"own_{own}/{label}", exact, sampled, scope & other)

    return {label: dict(rows=int(count), expected=p / count, sampled=r / count)
            for label, (count, p, r) in strata.items()}


def run():
    registration = evaluation.register()
    values = {}
    for kind, birth in product(evaluation.PRIMARY_ARMS, evaluation.BIRTHS):
        registered, _ = evaluation.measure(kind, birth, registration)
        strata = read_strata(kind, birth)
        for label in ("expected", "sampled"):
            np.testing.assert_allclose(strata["pooled"][label],
                                       registered[f"near/conflict_switch_local_misleading/{label}"], atol=1e-12, rtol=0)
        values.setdefault(kind, {})[str(birth)] = strata

    mixed, together = (values[key] for key in evaluation.PRIMARY_ARMS)
    paired = {birth: {mode: mixed[birth]["pooled"][mode] - together[birth]["pooled"][mode]
                      for mode in ("expected", "sampled")} for birth in mixed}
    averages = {kind: {label: {mode: float(np.mean([v[label][mode] for v in rows.values()]))
                               for mode in ("expected", "sampled")}
                       for label in next(iter(rows.values()))} for kind, rows in values.items()}
    evaluation.store._write_json(evaluation.EVIDENCE / "eval-exploratory.json", dict(
        designation="Exploratory, requested after the preregistered primary comparison", protocol=registration,
        by_birth=values, paired_primary_difference=paired, mean_by_stratum=averages,
    ))
    for birth, rows in paired.items():
        print(birth, mixed[birth]["pooled"], together[birth]["pooled"], rows)


if __name__ == "__main__":
    run()
