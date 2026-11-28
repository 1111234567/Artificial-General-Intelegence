"""Evaluate the matched teaching-history extension on the registered near orders."""

import argparse
import json

import numpy as np
import torch

from . import interleave_revisit_train as store
from . import receipt_order_eval as ev
from . import receipt_order_fit as fit
from . import receipt_order_unguided as unguided


ARMS = ("past_returns", "past_returns_continued", "past_guidance_continued")
REGISTRATION = fit.EVIDENCE / "unguided-eval-protocol.json"


def register():
    specification = dict(plan=fit.digest(unguided.PLAN), code=fit.digest(__file__), evaluator=fit.digest(ev.__file__),
                         evaluator_plan=fit.digest(ev.PLAN), arms=ARMS, births=fit.BIRTHS,
                         timing={name: ev.HELD_OUT[name] for name in ev.NEAR}, orders=ev.ORDERS,
                         metric=ev.PRIMARY, draws={birth: ev.design_hash(birth) for birth in fit.BIRTHS},
                         bootstrap_seed=ev.BOOTSTRAP_SEED, bootstrap_replicates=ev.BOOTSTRAPS)
    if REGISTRATION.exists():
        if json.loads(REGISTRATION.read_text(encoding="utf8")) != json.loads(json.dumps(specification)):
            raise ValueError("Frozen return-only-history evaluation differs from the registered design")
    else:
        store._write_json(REGISTRATION, specification)
    return fit.digest(REGISTRATION)


def checkpoint(arm, birth):
    if arm == "past_returns":
        return fit.parent.path(birth, unguided.PARENT)
    if arm == "past_returns_continued":
        return unguided.path(birth)
    if arm == "past_guidance_continued":
        return fit.path(birth, unguided.KIND)
    raise ValueError(arm)


def load(arm, birth):
    if arm == "past_returns":
        return fit.parent.load(birth, unguided.PARENT)
    if arm == "past_returns_continued":
        return unguided.load_final(birth)
    if arm == "past_guidance_continued":
        return fit.load_final(birth, unguided.KIND)
    raise ValueError(arm)


@torch.inference_mode()
def collect(arm, birth, registration):
    torch.set_num_threads(1)
    file = unguided.DIR / f"heldout-{arm}-{birth}.npz"
    sha = fit.digest(checkpoint(arm, birth))
    design = ev.design_hash(birth)
    if file.exists():
        with np.load(file) as saved:
            np.testing.assert_array_equal(saved["registration"], registration)
            np.testing.assert_array_equal(saved["checkpoint"], sha)
            np.testing.assert_array_equal(saved["design"], design)
        return file
    model, head, loaded = load(arm, birth)
    assert loaded == sha and not head.body_inputs and not model.training and not head.training
    scene, table, draws, timing = ev.panel(birth)
    shown = torch.as_tensor(ev.visual_map(birth, table))
    identities = tuple(torch.full((len(table),), s, dtype=torch.long) for s in (0, 1))
    result = {}
    for name in ev.NEAR:
        window, starts = timing[name]
        rows = np.empty((len(ev.PREFIXES), len(table), len(ev.COLUMNS)), dtype=np.float32)
        codes = np.empty((len(ev.PREFIXES), 6 + window, len(table)), dtype=np.uint16)
        histories = {(): (model.start(len(table)), *head.start(len(table)))}
        for i, prefix in enumerate(ev.PREFIXES):
            past, s = prefix[:-1], prefix[-1]
            j = past.count(s)
            # PREFIXES is sorted lexicographically, so the direct ancestor is already stored.
            state, trace, memory, result_rows, result_codes = ev.actual_visit(
                model, head, *histories[past], scene, identities[s], draws[s, j], shown, starts[s, j], window, False,
            )
            histories[prefix] = state, trace, memory
            rows[i], codes[i] = result_rows, result_codes
        result[f"routes/{name}"], result[f"sensors/{name}"] = rows, codes
    store._write_raw(file, registration=registration, checkpoint=sha, design=design, **result)
    return file


def measure(file, birth):
    _, table, draws, timing = ev.panel(birth)
    best = table[:, 1:3]
    shown = ev.visual_map(birth, table)
    conflict = best[:, 0] != best[:, 1]
    estimates = {}
    count = 0
    with np.load(file) as saved:
        for name in ev.NEAR:
            window, starts = timing[name]
            rows = saved[f"routes/{name}"]
            codes = saved[f"sensors/{name}"]
            for prefix, row, tape in zip(ev.PREFIXES, rows, codes, strict=True):
                past, s = prefix[:-1], prefix[-1]
                j = past.count(s)
                ev.verify_route(table, shown, s, draws[s, j].numpy(), starts[s, j], window, False, row, tape)
                if not j:
                    ev.assert_truth_unseen(row, s, both=not past)

            values = []
            for order in ev.ORDERS:
                for i, s in enumerate(order):
                    past = order[:i]
                    if s not in past or past[-1] == s:
                        continue
                    mask = conflict & (shown[:, s] != best[:, s])
                    row = rows[ev.PREFIX_INDEX[order[:i + 1]]]
                    expected = np.where(best[:, s], row[:, 0], 1 - row[:, 0])
                    values.append(np.column_stack((expected[mask], row[mask, 7] > 0)))
            selected = np.concatenate(values)
            count += len(selected)
            estimates[name] = selected.mean(axis=0, dtype=np.float64).tolist()
    if count != 2304:
        raise ValueError(f"Unexpected number of primary rows: {count}")
    estimates["near"] = np.mean(list(estimates.values()), axis=0).tolist()
    return estimates


def evaluate():
    registration = register()
    results, archives = {}, {}
    for arm in ARMS:
        by_birth = []
        for birth in fit.BIRTHS:
            file = collect(arm, birth, registration)
            by_birth.append(measure(file, birth))
            archives[file.name] = fit.digest(file)
        results[arm] = {name: [row[name] for row in by_birth] for name in (*ev.NEAR, "near")}

    for a, b in ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[1])):
        results[f"{a}-{b}"] = {name: (np.asarray(results[a][name]) - np.asarray(results[b][name])).tolist()
                               for name in (*ev.NEAR, "near")}
    index = np.random.default_rng(ev.BOOTSTRAP_SEED).integers(len(fit.BIRTHS), size=(ev.BOOTSTRAPS, len(fit.BIRTHS)))
    summary = {}
    for group, cells in results.items():
        summary[group] = {}
        for name, rows in cells.items():
            sample = np.asarray(rows)
            summary[group][name] = np.vstack((sample.mean(0), np.quantile(sample[index].mean(1), (.025, .975), axis=0))).T.tolist()
    store._write_json(fit.EVIDENCE / "unguided-eval-results.json", dict(
        protocol=registration, births=fit.BIRTHS, primary_rows_per_birth=2304,
        metrics=("expected", "sampled"), interval_fields=("mean", "lower", "upper"),
        by_birth=results, summary=summary, archives=archives))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    if args.register:
        print(register(), flush=True)
    else:
        evaluate()
