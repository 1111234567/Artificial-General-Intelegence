"""Cross-check the forced old-door diagnostic by changing only stored motor draws."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_pair_train as prior
from .two_site_data_audit import require


EVIDENCE = prior.ROOT / "docs/evidence/two-site-bonus-v1"
GROUP = "warm-732-37927801"
FORCED_ARMS = ("force_old_correct", "force_old_wrong")
FIELDS = ("case_id", "family_id", "site", "best", "visual_best", "starts", "draws", "goal", "site_flip", "room_flip")


def enumerate_rows(dataset):
    selected = []
    for batch in dataset.batches("validation", 128):
        if not batch["scenario"].startswith("reversal_"):
            continue
        require(batch["window"] == 16, "Unexpected validation window")
        for row, (sites, doors) in enumerate(zip(batch["site"], batch["best"], strict=True)):
            changes = np.argwhere(doors[1:] != doors[:-1])
            require(changes.shape == (1, 2), "Expected one reversal in each reversal life")
            before, changed = changes[0]
            switch = before + 1
            if not (np.any(sites[:switch] == changed) and np.any(sites[:switch] != changed)):
                continue
            receipt = next(t for t in range(switch, len(sites)) if sites[t] == changed)
            if receipt != switch or doors[receipt, 0] == doors[receipt, 1]:
                continue
            old = next(t for t in range(receipt + 1, len(sites)) if sites[t] != changed)
            new = next(t for t in range(old + 1, len(sites)) if sites[t] == changed)
            selected.append((batch, row, old, new))
    return selected


@torch.inference_mode()
def measure(dataset, model, head):
    selected = enumerate_rows(dataset)
    require(len(selected) == 852, "Independent schedule differs from the diagnostic denominator")
    table, measurements = [], []
    for first in range(0, len(selected), 128):
        chunk = selected[first:first + 128]
        data = {key: np.stack([batch[key][row] for batch, row, _, _ in chunk]) for key in FIELDS}
        batch = dict(data, window=16)
        rows = np.arange(len(chunk))
        old = np.array([old for _, _, old, _ in chunk])
        new = np.array([new for _, _, _, new in chunk])
        table.extend(zip(data["family_id"], data["case_id"], old, new, strict=True))
        old_doors = data["best"][rows, old, data["site"][rows, old]]
        natural = bench.run_lives(model, head, batch, integrate=True)
        natural_old = natural.paid[rows, old].numpy() > 0
        natural_new = natural.paid[rows, new].numpy() > 0
        scores = [natural_old, natural_new]
        prefix = np.arange(data["site"].shape[1])[None, :] < old[:, None]
        for intended, is_correct in ((old_doors, True), (1 - old_doors, False)):
            draws = batch["draws"].copy()
            draws[rows, old, 1] = np.where(intended == 1, -1., 1.)
            changed = np.argwhere(draws != data["draws"])
            require(np.array_equal(changed, np.column_stack((rows, old, np.ones(len(rows), dtype=int)))),
                    "Unexpected changes to the validation tape")
            run = bench.run_lives(model, head, dict(batch, draws=draws), integrate=True)
            require(np.array_equal(run.door[rows, old].numpy(), intended) and
                    np.all((run.paid[rows, old].numpy() == 1) == is_correct) and
                    torch.equal(run.query[rows, old], natural.query[rows, old]),
                    "Forced old door does not produce the correct real receipt or changed the query")
            matching_natural = natural_old == is_correct
            for key in ("query", "door", "room", "endpoint", "paid"):
                actual, reference = (getattr(life, key).numpy() for life in (run, natural))
                require(np.array_equal(actual[prefix], reference[prefix]) and
                        np.array_equal(actual[matching_natural], reference[matching_natural]),
                        f"Pre-intervention or same-action physical replay differs: {key}")
            scores.extend((run.expected[rows, new].numpy(), run.paid[rows, new].numpy() > 0))
        measurements.append(np.column_stack(scores))
    ids = np.asarray(table, dtype="<u8")
    order = np.lexsort((ids[:, 1], ids[:, 0]))
    return ids[order], np.concatenate(measurements)[order]


def audit(dataset):
    control_path = EVIDENCE / "controls.json"
    diagnostic = EVIDENCE / "recovery" / f"{GROUP}-per_visit.json"
    controls = json.loads(control_path.read_text(encoding="utf8"))
    frozen = controls["groups"][GROUP]
    source = frozen["checkpoint"]
    target = prior.ROOT / source["path"]
    archived = json.loads(diagnostic.read_text(encoding="utf8"))
    require(dataset.manifest_sha256 == archived["manifest_sha256"] == controls["manifest_sha256"] and
            bench.fit.digest(target) == source["sha256"] == archived["sha256"], "Audit source hashes differ")
    model, head, birth = bench.load_checkpoint(target, dataset)
    ids, scores = measure(dataset, model, head)
    families, inverse, counts = np.unique(ids[:, 0], return_inverse=True, return_counts=True)
    panel_hash = bench.ev.hash_arrays((ids,))
    require((len(ids), len(families), panel_hash) == (archived["cases"], archived["families"], archived["panel_sha256"]) and
            np.all(counts == 4) and [str(x) for x in families] == archived["family_ids"], "Independent panel differs")
    natural_cells = np.bincount((2 * scores[:, 0] + scores[:, 1]).astype(int), minlength=4).tolist()
    require(natural_cells == archived["natural_outcomes"] and
            np.array_equal(np.bincount(inverse, weights=scores[:, 0] * scores[:, 1]),
                           frozen["physical"]["real_pair_sums"]), "Natural pair cells or family numerators differ")

    outcomes = {}
    for name, col in zip(FORCED_ARMS, (2, 4), strict=True):
        expected, realized = scores[:, col:col + 2].T.astype(np.float64)
        previous = archived[name]
        actual_hits = int(realized.sum())
        family_error = np.max(np.abs(np.bincount(inverse, weights=expected) - previous["family_expected_sums"]))
        require(actual_hits == previous["new_successes"] and abs(expected.mean() - previous["new_expected"]) < 1e-7 and
                family_error < 1e-6, f"Diagnostic and draw replacement differ: {name}")
        outcomes[name] = dict(new_expected=expected.mean(), new_successes=actual_hits,
                              max_family_expected_sum_abs_difference=float(family_error))
    examples = []
    lag = ids[:, 3] - ids[:, 2]
    for label, eligible in (("adjacent", lag == 1), ("separated", lag > 1)):
        family = families[inverse[np.flatnonzero(eligible)[0]]]
        rows = ids[:, 0] == family
        examples.append(dict(gap=label, family_id=str(family), visits=ids[rows, 2:].tolist(),
                             cases=[str(x) for x in ids[rows, 1]], values=scores[rows].tolist()))
    return dict(format="pulse-game-two-site-bonus-recovery-audit-v1", status="passed", birth=birth, group=GROUP,
                manifest_sha256=dataset.manifest_sha256, checkpoint_sha256=source["sha256"],
                diagnostic_sha256=bench.fit.digest(diagnostic), panel_sha256=panel_hash, lives=len(ids), families=len(families),
                intervention="Replace only the old visit motor draw with -1 for door 1 or +1 for door 0.",
                factual_prefix_query_door_room_endpoint_paid_exact=True,
                forced_matching_natural_old_door_reproduces_all_real_choices_and_receipts=True,
                natural_pair_cells=natural_cells, outcomes=outcomes,
                example_value_columns=["natural_old_hit", "natural_new_hit", "forced_old_correct_new_probability",
                                       "forced_old_correct_new_hit", "forced_old_wrong_new_probability",
                                       "forced_old_wrong_new_hit"], examples=examples)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=EVIDENCE / "recovery-audit.json")
    args = parser.parse_args(argv)
    prior.configure_threads()
    prior.write_json(args.output, audit(bench.Dataset(args.root)))
    print(args.output)


if __name__ == "__main__":
    main()
