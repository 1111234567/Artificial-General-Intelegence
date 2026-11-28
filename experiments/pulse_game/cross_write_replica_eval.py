"""Evaluate replicated practice on the original 732 held-out factorial panel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from math import comb
import subprocess
import sys

import numpy as np
import torch

from . import cross_write_replica as replica


original = replica.evaluation
physics = original.ev
REPORT = replica.practice.EVIDENCE / "replica-results.json"
PRIMARY = "reversal/1/0/final_conflict/both"
REFERENCES = ("parent", *replica.KINDS)


def path(tape, kind):
    return replica.DIR / f"eval-{kind}-{tape}.npz"


@torch.inference_mode()
def measure_routes(model, head):
    scene, table, tape, shown = original.panel(replica.BIRTH)
    n = len(scene)
    sites = [torch.full((n,), s, dtype=torch.long) for s in (0, 1)]
    initial = (model.start(n), *head.start(n))
    rows, sensors = {}, {}

    def visit(key, source, terrain, s, j, visual, starts, hidden=False):
        positions = np.tile(starts, (n, 1))
        st, z, m, row, codes = physics.actual_visit(model, head, *source, terrain, sites[s], tape[s, j],
                                                    visual, positions, 16, hidden)
        grading = table.copy()
        grading[:, 1:3] = terrain.best.numpy()
        physics.verify_route(grading, visual.numpy(), s, tape[s, j].numpy(), positions, 16, hidden, row, codes)
        if key:
            rows[key], sensors["sensors/" + key] = row, codes
        return st, z, m

    for label, time in original.TIMES.items():
        cached = {(): initial}
        for order in physics.ORDERS:
            for i, s in enumerate(order):
                prefix = order[:i + 1]
                if prefix not in cached:
                    key = f"{label}/0/{physics.order_name(prefix)}"
                    cached[prefix] = visit(key, cached[prefix[:-1]], scene, s, order[:i].count(s), shown, time)
        for first in (0, 1):
            prefix = (first, 1 - first) * 2
            current = initial
            for i, s in enumerate(prefix):
                key = f"prefix/{label}/{first}/{i + 1}"
                current = visit(key, current, scene, s, prefix[:i].count(s), scene.best, time)
            for flip, hidden in product((0, 1), repeat=2):
                altered = scene.best.clone()
                altered[:, first] ^= flip
                terrain = replace(scene, best=altered)
                base = f"reversal/{label}/{first}/{flip}/{hidden}"
                new = visit(base + "/receipt", current, terrain, first, 2, scene.best, time, hidden)
                visit(base + "/current", new, terrain, first, 3, scene.best, time)
                visit(base + "/old", new, terrain, 1 - first, 3, scene.best, time)
            for hidden in (0, 1):
                a = f"reversal/{label}/{first}/0/{hidden}"
                b = f"reversal/{label}/{first}/1/{hidden}"
                np.testing.assert_array_equal(rows[a + "/receipt"][:, :7], rows[b + "/receipt"][:, :7])
                np.testing.assert_array_equal(rows[a + "/receipt"][:, 7], -rows[b + "/receipt"][:, 7])
                if hidden:
                    for probe in ("/current", "/old"):
                        np.testing.assert_array_equal(rows[a + probe][:, :5], rows[b + probe][:, :5])
    return rows, sensors, dict(design=table, draws=tape.numpy(), display=shown.numpy())


def collect(tape, kind):
    spec, registered = replica.register()
    if tape == replica.BIRTH:
        model, head, digest = replica.practice.load(tape, kind)
        checkpoint = None
    else:
        model, head, checkpoint, digest = replica.load(tape, kind, spec, registered)
    audit = {} if checkpoint is None else replica.audit(tape, checkpoint)
    destination = path(tape, kind)
    if destination.is_file():
        with np.load(destination, allow_pickle=False) as previous:
            if (str(previous["registration"]), str(previous["checkpoint"]), str(previous["source"])) == (
                    registered, digest, replica.DIGEST(__file__)):
                return
        raise ValueError(f"Incompatible replica evaluation archive: {destination}")
    rows, sensors, panel = measure_routes(model, head)
    if tape == replica.BIRTH:
        with np.load(original.path(tape, kind), allow_pickle=False) as published:
            if str(published["checkpoint"]) != digest:
                raise ValueError("Practice baseline digest changed")
            for key, value in panel.items():
                np.testing.assert_array_equal(value, published[key])
            for key, value in rows.items():
                if not key.startswith("prefix/"):
                    np.testing.assert_allclose(value, published[key], atol=2e-6, rtol=0)
    replica.practice.store._write_raw(destination, **rows, **sensors, **panel,
        registration=registered, checkpoint=digest, source=replica.DIGEST(__file__),
        train_steps=audit.get("steps", 0), audited_visits=audit.get("visits", 0), final_45_training=audit.get("final45", []))


def site_scores(raw, best):
    expected = np.where(best, raw[:, 0], 1 - raw[:, 0]).astype(np.float64)
    actual = raw[:, 4] == best
    return expected, actual


def scores(receipt, current, old, active_goal, old_goal):
    pre, sampled_pre = site_scores(receipt, active_goal)
    new, sampled_new = site_scores(current, active_goal)
    absent, sampled_old = site_scores(old, old_goal)
    return dict(before_current=pre, current=new, old=absent, both=new * absent, before_sample=sampled_pre,
                sample_current=sampled_new, sample_old=sampled_old, sample_both=sampled_new & sampled_old)


def score_archive(tape, kind, registered):
    records = {}
    def add(key, values):
        records.setdefault(key, []).append(np.asarray(values).mean().item())

    with np.load(path(tape, kind), allow_pickle=False) as raw:
        checkpoint = replica.DIGEST(replica.path(tape, kind)) if tape != replica.BIRTH else replica.practice.load(tape, kind)[2]
        if (str(raw["registration"]), str(raw["checkpoint"]), str(raw["source"])) != (
                registered, checkpoint, replica.DIGEST(__file__)):
            raise ValueError(f"Archive fingerprint mismatch: {kind}/{tape}")
        _, table, draws, display = original.panel(replica.BIRTH)
        for key, value in (("design", table), ("draws", draws.numpy()), ("display", display.numpy())):
            np.testing.assert_array_equal(raw[key], value)
        best, public = table[:, 1:3], display.numpy()
        for label in original.TIMES:
            for order in physics.ORDERS:
                for i, site in enumerate(order):
                    prefix = order[:i + 1]
                    if order[:i].count(site) and order[i-1] != site:
                        row = raw[f"{label}/0/{physics.order_name(prefix)}"]
                        conflict = best[:, site] != best[:, 1 - site]
                        misled = conflict & (public[:, site] != best[:, site])
                        expected, actual = site_scores(row, best[:, site])
                        add("stable/canonical/conflict", expected[conflict])
                        add("stable/canonical/misled", expected[misled])
                        add("stable/canonical/actual_misled", actual[misled])
            for first, flip, hidden in product((0, 1), repeat=3):
                base = f"reversal/{label}/{first}/{flip}/{hidden}"
                receipt, current, old = [raw[f"{base}/{tag}"] for tag in ("receipt", "current", "old")]
                prev, absent = best[:, first], best[:, 1 - first]
                changed = prev ^ flip
                stats = scores(receipt, current, old, changed, absent)
                for stratum, mask in (("all", np.ones(len(prev), dtype=bool)), ("final_conflict", changed != absent),
                                      ("final_agree", changed == absent), ("prior_aligned", prev == absent)):
                    for measure, value in stats.items():
                        add(f"reversal/{flip}/{hidden}/{stratum}/{measure}", value[mask])
                flip_scored = scores(receipt, current, old, prev ^ 1, absent)
                for metric, values in flip_scored.items():
                    add(f"matched_flip_scored/{flip}/{hidden}/{metric}", values[prev == absent])
        evaluation = dict(archive=replica.DIGEST(path(tape, kind)), checkpoint=checkpoint,
                          audited_train_visits=int(raw["audited_visits"]), steps=int(raw["train_steps"]),
                          final45=raw["final_45_training"].tolist(),
                          physically_audited_eval_visits=sum(len(raw[key]) for key in raw.files if "sensors/" + key in raw))
    return {key: np.mean(val).item() for key, val in records.items()}, evaluation


def no_ties_sign(values):
    higher = int((values > 0).sum())
    lower = int((values < 0).sum())
    n = higher + lower
    p = min(1., 2 * sum(comb(n, i) for i in range(min(higher, lower) + 1)) / (2 ** n))
    return dict(higher=higher, lower=lower, ties=len(values) - n, two_sided_sign_p=p)


def summarize():
    spec, registered = replica.register()
    all_runs = {(tape, kind): score_archive(tape, kind, registered) for tape, kind in product(replica.TAPES, replica.KINDS)}
    references = {kind: score_archive(replica.BIRTH, kind, registered) for kind in REFERENCES}
    for kind, (row, _) in references.items():
        for key, val in original.by_birth(replica.BIRTH, kind).items():
            if key in row:
                np.testing.assert_allclose(row[key], val, rtol=0, atol=2e-7)
    idx = np.random.default_rng(replica.BOOTSTRAP_SEED).integers(8, size=(20000, 8))
    results = {}
    for key in references["parent"][0]:
        separate, joint = [np.array([all_runs[tape, kind][0][key] for tape in replica.TAPES]) for kind in replica.KINDS]
        deltas = joint - separate
        numbers = dict(separate=separate, joint=joint, delta=deltas)
        def describe(values):
            return dict(values=values.tolist(), mean=values.mean().item(), median=np.median(values).item(),
                        minimum=values.min().item(), maximum=values.max().item(),
                        interval=np.quantile(values[idx].mean(axis=1), (.025, .975)).tolist())
        results[key] = {arm: describe(values) for arm, values in numbers.items()} | {"sign_count": no_ties_sign(deltas)}
        if key == PRIMARY:
            results[key]["over_70"] = dict(separate=int(np.count_nonzero(separate > .70)),
                                           joint=int(np.count_nonzero(joint > .70)),
                                           both_arms=int(np.count_nonzero((separate > .70) & (joint > .70))))
    audit = {f"{kind}/{tape}": item[1] for (tape, kind), item in all_runs.items()}
    replica.practice.store._write_json(REPORT, dict(birth=replica.BIRTH, tapes=replica.TAPES, registration=registered,
        source=replica.DIGEST(__file__), primary=PRIMARY, results=results, audit=audit,
        reference={kind: dict(score=val[0], audit=val[1]) for kind, val in references.items()}, tape_audit=spec["tape_audit"]))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tape", type=int, choices=(replica.BIRTH, *replica.TAPES))
    parser.add_argument("--kind", choices=REFERENCES)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.tape and args.kind:
        collect(args.tape, args.kind)
        return
    if args.summarize:
        summarize()
        return
    references = tuple((replica.BIRTH, kind) for kind in REFERENCES)
    cases = references if args.reference else (*references, *product(replica.TAPES, replica.KINDS))
    with ThreadPoolExecutor(args.jobs) as pool:
        def run(case):
            tape, kind = case
            command = [sys.executable, "-m", __spec__.name, "--tape", str(tape), "--kind", kind]
            subprocess.run(command, check=True)
        list(pool.map(run, cases))
    if not args.reference:
        summarize()


if __name__ == "__main__":
    cli()
