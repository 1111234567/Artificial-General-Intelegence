"""Hold the old-site outcome fixed and let the policy choose again on the changed site."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import two_site_benchmark as bench
from .reporting import two_site_pair_credit as prior


def return_keys(family, case, old, new):
    # Combining signed positions and unsigned 64-bit IDs directly would promote the IDs to float.
    if family.dtype.kind != "u" or case.dtype.kind != "u" or (old < 0).any() or (new <= old).any():
        raise ValueError("Invalid family identifiers or return times")
    return np.column_stack((family.astype("<u8", copy=False), case.astype("<u8", copy=False),
                            old.astype("<u8"), new.astype("<u8")))


def recovery_batches(dataset):
    """Preserve each original batch layout and intervene only on eligible rows."""
    for batch in dataset.batches("validation", 128):
        eligible = bench.metric_masks(batch, dual=True)["dual_probe"]
        eligible &= batch["best"][..., 0] != batch["best"][..., 1]
        selected = prior.actual_indices(batch, eligible)
        if selected:
            rows, _, old, new = np.asarray(selected, dtype=np.int64).T
            old_best = batch["best"][rows, old, batch["site"][rows, old]]
            yield batch, rows, old, new, old_best


def intervene(model, head, batch, rows, old, side):
    """Use the official real-motor pick at each visit and override just the designated old door."""
    picks = bench.stream.old.port
    original = picks.pick
    tick = 0
    natural_old = np.full(len(rows), -1, dtype=np.int64)

    def pick_at_visit(logit, draws, exploration):
        nonlocal tick
        natural, probability, logp = original(logit, draws, exploration)
        at_old = old == tick
        tick += 1
        if not at_old.any():
            return natural, probability, logp
        indices = torch.as_tensor(rows[at_old], dtype=torch.long)
        natural_old[at_old] = natural[indices].numpy()
        forced = natural.clone()
        forced[indices] = torch.as_tensor(side[at_old], dtype=torch.long)
        return original(logit, draws, exploration, forced=forced)

    with patch.object(picks, "pick", pick_at_visit):
        run = bench.run_lives(model, head, batch, integrate=True)
    if tick != batch["site"].shape[1] or (natural_old < 0).any():
        raise ValueError("Did not intervene at the registered real door")
    return run, natural_old


@torch.inference_mode()
def recovery(dataset, model, head, target, sha, reference):
    keys, scores = [], []
    for batch, rows, old, new, old_best in recovery_batches(dataset):
        good, old_sample = intervene(model, head, batch, rows, old, old_best)
        bad, check = intervene(model, head, batch, rows, old, 1 - old_best)
        if not np.array_equal(old_sample, check):
            raise ValueError("The pre-intervention natural old action differs")
        prefix = np.arange(batch["site"].shape[1])[None, :] < old[:, None]
        for field in ("query", "door", "room", "endpoint", "paid"):
            a = getattr(good, field).numpy()[rows]
            b = getattr(bad, field).numpy()[rows]
            if not np.array_equal(a[prefix], b[prefix]):
                raise ValueError(f"Pre-intervention {field} histories differ in the original layout")
        if not (np.all(good.paid.numpy()[rows, old] == 1) and np.all(bad.paid.numpy()[rows, old] == -1)):
            raise ValueError("The designated doors did not give the requested receipts")
        good_hit = good.paid.numpy()[rows, new] == 1
        bad_hit = bad.paid.numpy()[rows, new] == 1
        natural_hit = old_sample == old_best
        # uint64 IDs must stay exact even when the positional indices are signed integers.
        keys.append(return_keys(batch["family_id"][rows], batch["case_id"][rows], old, new))
        scores.append(np.column_stack((good.expected.numpy()[rows,new], bad.expected.numpy()[rows,new],
                                       good_hit, bad_hit, natural_hit, np.where(natural_hit, good_hit, bad_hit))))
    ids = np.concatenate(keys)
    order = np.lexsort((ids[:,1],ids[:,0]))
    ids = ids[order]
    v = np.concatenate(scores)[order]
    family_ids, inverse, counts = np.unique(ids[:,0], return_inverse=True,return_counts=True)
    if len(v) != 852 or len(np.unique(ids[:,1])) != 852 or len(counts)!=213 or np.any(counts!=4):
        raise ValueError("Unmatched intervention panel")
    natural_cells = np.bincount((2*v[:,4] + v[:,5]).astype(int), minlength=4).tolist()
    expected_cells = reference["groups"]["opposite"]["outcomes"]
    if natural_cells != [expected_cells[k] for k in ("neither","new_only","old_only","both")]:
        raise ValueError(f"Reconstructed natural action pairs differ from the official layout: {natural_cells}, {expected_cells}")
    if not np.array_equal(np.bincount(inverse, weights=v[:,4]*v[:,5]), reference["real_pair_sums"]):
        raise ValueError("Family-level natural action outcomes changed")
    if [str(f) for f in family_ids] != reference["family_ids"]:
        raise ValueError("Intervention family identifiers differ from the native panel")
    result = dict(sha256=sha, manifest_sha256=dataset.manifest_sha256, panel_sha256=bench.ev.hash_arrays((ids,)),
                  cases=852, families=213, natural_outcomes=natural_cells, family_ids=[str(x) for x in family_ids])
    for j,key in enumerate(("force_old_correct","force_old_wrong")):
        result[key] = dict(new_expected=float(v[:,j].mean()), new_successes=int(v[:,2+j].sum()),
                           new_actual=float(v[:,2+j].mean()),
                           family_expected_sums=np.bincount(inverse, weights=v[:,j]).tolist())
    prior.write(Path(target),result)
