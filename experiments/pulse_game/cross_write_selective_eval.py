"""Evaluate selective continuations on the registered practice evaluation panel."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
import json

import numpy as np
import torch

from . import cross_write_practice_eval as official, cross_write_selective as fit
from . import receipt_order_eval as evaluation, interleave_revisit_train as store


DIR = fit.DATA / "selective-eval"
ASSETS = fit.EVIDENCE
REGISTRATION = ASSETS / "selective-eval-protocol.json"
OUTPUT = ASSETS / "selective-results.json"
BASE = ("parent", "separate")
KINDS = (*BASE, *fit.PARAMETERS)
ORDERS, PLACEMENTS = official.ORDERS, official.TIMES
HIDDEN_PREFIXES = {order[:i] for order in evaluation.ORDERS[:2] for i in range(1, 7)}
PRIMARY = "reversal/1/0/final_conflict/"
BOOTSTRAP_SEED = 5621381
WINDOW = 16
DIGEST = fit.DIGEST


def path(birth, kind):
    return DIR / f"{kind}-{birth}.npz"


def load(birth, kind):
    return official.fit.load(birth, kind) if kind in BASE else fit.load(birth, kind)


def register():
    source = dict(plan=DIGEST(fit.PLAN), study=DIGEST(__file__), fit=DIGEST(fit.REGISTRATION),
                  evaluation=DIGEST(official.__file__), evaluation_plan=DIGEST(official.PLAN),
                  receipt_environment=DIGEST(evaluation.__file__), kinds=KINDS,
                  timings=PLACEMENTS, window=WINDOW, primary=PRIMARY,
                  birth_bootstrap=dict(seed=BOOTSTRAP_SEED, replicates=20_000, members=6))
    payload = json.dumps(source, indent=2, allow_nan=False) + "\n"
    if REGISTRATION.is_file():
        if REGISTRATION.read_text(encoding="utf8") != payload:
            raise ValueError("The selective evaluation registration no longer matches its source")
    else:
        store._atomic(REGISTRATION, lambda tmp: tmp.write_text(payload, encoding="utf8"))
    return DIGEST(REGISTRATION)


@torch.inference_mode()
def collect(birth, kind, *, official_audit=False):
    model, head, checkpoint = load(birth, kind)
    scene, table, tape, shown = official.panel(birth)
    identities = [torch.full((len(scene),), s, dtype=torch.long) for s in (0, 1)]
    initial = (model.start(len(scene)), *head.start(len(scene)))
    outcomes = {}

    def visit(source, terrain, site, count, displayed, positions, hidden=False):
        draw = tape[site, count]
        reached = evaluation.actual_visit(model, head, *source, terrain, identities[site], draw,
                                          displayed, positions, WINDOW, hidden)
        row, codes = reached[3:]
        grading = table.copy()
        grading[:, 1:3] = terrain.best.numpy()
        evaluation.verify_route(grading, displayed.numpy(), site, draw.numpy(), positions, WINDOW, hidden, row, codes)
        return reached[:3], row

    for label, timing in PLACEMENTS.items():
        starts = np.broadcast_to(timing, (len(scene), 2)).copy()
        for hidden, prefixes in ((False, official.KEYS), (True, HIDDEN_PREFIXES)):
            states = {(): initial}
            for prefix in sorted(prefixes, key=lambda p: (len(p), p)):
                past, site = prefix[:-1], prefix[-1]
                states[prefix], row = visit(states[past], scene, site, past.count(site), shown, starts, hidden)
                outcomes[f"{label}/{int(hidden)}/{evaluation.order_name(prefix)}"] = row
        for active in (0, 1):
            unchanged = initial
            order = (active, 1 - active) * 2
            for i, site in enumerate(order):
                unchanged, _ = visit(unchanged, scene, site, order[:i].count(site), scene.best, starts)
            for flip, hidden in product((0, 1), repeat=2):
                changed = scene.best.clone()
                changed[:, active] ^= flip
                target = replace(scene, best=changed)
                reached, receipt = visit(unchanged, target, active, 2, scene.best, starts, bool(hidden))
                stem = f"reversal/{label}/{active}/{flip}/{hidden}"
                outcomes[stem + "/receipt"] = receipt
                for role, site in (("current", active), ("old", 1 - active)):
                    _, row = visit(reached, target, site, 3, scene.best, starts)
                    outcomes[stem + "/" + role] = row
                if flip:
                    control = f"reversal/{label}/{active}/0/{hidden}"
                    np.testing.assert_array_equal(receipt[:, :7], outcomes[control + "/receipt"][:, :7])
                    np.testing.assert_array_equal(receipt[:, 7], -outcomes[control + "/receipt"][:, 7])
                    if hidden:
                        for probe in ("current", "old"):
                            np.testing.assert_array_equal(outcomes[stem + "/" + probe][:, :5],
                                                          outcomes[control + "/" + probe][:, :5])
    if official_audit:
        with np.load(official.path(birth, kind)) as prior:
            for name, expected in outcomes.items():
                np.testing.assert_array_equal(expected, prior[name])
        return len(scene) * len(outcomes)
    store._write_raw(path(birth, kind), **outcomes, design=table, draws=tape.numpy(), display=shown.numpy(),
                     checkpoint=checkpoint, protocol=DIGEST(REGISTRATION))
    print(birth, kind, "physical routes", len(scene) * len(outcomes), flush=True)
    return len(scene) * len(outcomes)


def probability(row, truth):
    return np.where(truth, row[:, 0], 1. - row[:, 0]).astype(float)


def calculate(birth, kind):
    _, table, tape, displayed = official.panel(birth)
    visual = displayed.numpy()
    best = table[:, 1:3]
    measures = {}

    def add(key, values):
        measures.setdefault(key, []).append(float(np.mean(values)))

    def pair(row_old, row_current, truth_old, truth_current):
        pc, po = probability(row_current, truth_current), probability(row_old, truth_old)
        cs, os = row_current[:, 7] > 0, row_old[:, 7] > 0
        return dict(current=pc, old=po, both=pc * po, sample_current=cs, sample_old=os, sample_both=cs & os)

    base = kind in BASE
    archive = official.path(birth, kind) if base else path(birth, kind)
    with np.load(archive) as saved:
        for name, expected in (("design", table), ("draws", tape), ("display", displayed),
                               ("checkpoint", load(birth, kind)[2])):
            np.testing.assert_array_equal(saved[name], expected)
        if not base:
            np.testing.assert_array_equal(saved["protocol"], DIGEST(REGISTRATION))
        for label in PLACEMENTS:
            for order in ORDERS:
                for i, site in enumerate(order):
                    site_truth = best[:, site]
                    old = order[:i]
                    suffix = evaluation.order_name(order[:i + 1])
                    row = saved[f"{label}/0/{suffix}"]
                    expected = probability(row, site_truth)
                    if site not in old:
                        add("stable/first", expected)
                        continue
                    if site == old[-1]:
                        continue
                    different = site_truth != best[:, 1 - site]
                    misleading = different & (visual[:, site] != site_truth)
                    groups = ("full", "canonical") if order in evaluation.ORDERS else ("full",)
                    for group in groups:
                        add(f"stable/{group}/conflict", expected[different])
                        add(f"stable/{group}/misled", expected[misleading])
                        add(f"stable/{group}/actual_misled", row[misleading, 7] > 0)
                    if order in evaluation.ORDERS[:2]:
                        hidden = saved[f"{label}/1/{suffix}"]
                        add("hidden/all", probability(hidden, site_truth))
                        add("hidden/sample_all", hidden[:, 7] > 0)
            for active, flip, hidden in product((0, 1), repeat=3):
                stem = f"reversal/{label}/{active}/{flip}/{hidden}"
                receipt, current, old = (saved[stem + "/" + suffix] for suffix in ("receipt", "current", "old"))
                truth_current, truth_old = best[:, active] ^ flip, best[:, 1 - active]
                results = pair(old, current, truth_old, truth_current)
                results["before_current"] = probability(receipt, truth_current)
                for name, mask in (("all", np.ones(len(table), bool)), ("final_conflict", truth_current != truth_old),
                                   ("final_agree", truth_current == truth_old)):
                    key = f"reversal/{flip}/{hidden}/{name}"
                    for tag, values in results.items():
                        add(key + "/" + tag, values[mask])
                        if key == PRIMARY.rstrip("/"):
                            add(key + f"/{label}/" + tag, values[mask])
    result = {k: float(np.mean(v)) for k, v in measures.items()}
    if base:
        reference = official.by_birth(birth, kind)
        for key, expected in reference.items():
            np.testing.assert_allclose(result[key], expected, atol=2e-7, rtol=0)
    return result, DIGEST(archive)


def summarize(official_audit):
    by_birth, files = {}, {}
    for kind in KINDS:
        for birth in fit.BIRTHS:
            row, sha = calculate(birth, kind)
            files[f"{kind}/{birth}"] = sha
            for key, value in row.items():
                by_birth.setdefault(f"{kind}/{key}", []).append(value)
    for a, b in (("address", "parent"), ("gate", "parent"), ("separate", "parent"),
                 ("address", "gate"), ("address", "separate"), ("gate", "separate")):
        for key in row:
            by_birth[f"{a}-{b}/{key}"] = (np.array(by_birth[f"{a}/{key}"]) - by_birth[f"{b}/{key}"]).tolist()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(len(fit.BIRTHS), size=(20000, len(fit.BIRTHS)))
    summary = {}
    for key, observed in by_birth.items():
        values = np.asarray(observed)
        lo, hi = np.quantile(values[indices].mean(1), (0.025, 0.975))
        summary[key] = [values.mean().item(), lo.item(), hi.item()]
    achieved = {kind: all(summary[f"{kind}-parent/{PRIMARY}{outcome}"][1] > criterion
                          for outcome, criterion in (("both", 0.), ("old", -.05), ("current", -.05)))
                for kind in fit.PARAMETERS}
    store._write_json(OUTPUT, dict(protocol=DIGEST(REGISTRATION), archives=files, by_birth=by_birth,
                                    summary=summary, passed_joint_improvement=achieved,
                                    exact_732_parent_route_replay=official_audit))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--birth", type=int, choices=fit.BIRTHS)
    p.add_argument("--kind", choices=fit.PARAMETERS)
    p.add_argument("--jobs", type=int, choices=range(1, 4), default=3)
    p.add_argument("--stage", choices=("register", "collect", "summarize", "all"), default="all")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DIR.mkdir(parents=True, exist_ok=True)
    registration = register()
    print("registration", registration, flush=True)
    if (args.birth is None) != (args.kind is None):
        p.error("--birth and --kind must be paired")
    if args.birth is not None:
        collect(args.birth, args.kind)
    elif args.stage != "register":
        if args.stage in ("collect", "all"):
            with ThreadPoolExecutor(args.jobs) as executor:
                list(executor.map(lambda case: collect(*case), product(fit.BIRTHS, fit.PARAMETERS)))
        if args.stage in ("summarize", "all"):
            summarize(collect(732, "parent", official_audit=True))


if __name__ == "__main__":
    main()
