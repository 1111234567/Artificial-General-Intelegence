"""Compare visible-cue decodability with the geometry actually used to read writable memory."""

import numpy as np
import torch
from torch.nn import functional as F

from . import two_site_order_probe as probe
from .reporting import two_site_write as study


CASES = ("warm-732-37927801-per_visit", "warm-732-37927801-joint_bonus", "warm-732-37927801-immediate")
DIMENSIONS = {"marked_gru":8, "final_gru":8, "final_raw_address":2, "marked_key":2, "final_key":2, "effective_read":2}


def cue_pair(model, head, state, trace, memory, scene, changed):
    values = []
    for visible in (0, 1):
        # The private site identity is assigned to a visible room port differently across families.
        site = scene.site_flip ^ visible
        _, _, _, pre, _ = probe.stream.prepare(model, state, scene, site, state.h.new_zeros((len(scene),2)), forced_query=0)
        activity, _ = head.trace(pre, trace)
        raw = head.address(activity)
        key = F.normalize(raw, dim=-1, eps=1e-5)
        logits = head.when(torch.cat((activity, pre), -1)).squeeze(-1)
        marked = probe.ev.SITES.SITE_TICKS - 1
        values.extend((activity[marked], activity[-1], raw[-1], key[marked], key[-1],
                       probe.effective_read(head, key, logits)))
    return torch.cat(values, dim=1)


def crossfit(features, families):
    """Predict one query's visible site in families excluded from the diagnostic fit."""
    unique = np.unique(families)
    folds = np.array_split(np.random.default_rng(37928702).permutation(unique), 5)
    # The two examples at each snapshot differ only in the physical cue.
    x = features.reshape(-1, features.shape[-1])
    design = np.column_stack((x, np.ones(len(x))))
    y = np.tile([-1, 1], len(features))
    hits = 0
    tested = 0
    fold_rates = []
    for families_out in folds:
        test = np.repeat(np.isin(families, families_out), 2)
        weights, _, _, _ = np.linalg.lstsq(design[~test], y[~test], rcond=None)
        decision = design[test] @ weights > 0
        correct = int((decision == (y[test] == 1)).sum())
        hits += correct
        tested += int(test.sum())
        fold_rates.append(correct / int(test.sum()))
    if tested != len(x):
        raise ValueError("Incomplete diagnostic holdout coverage")
    return dict(correct=hits, queries=tested, accuracy=hits/tested, fold_accuracy=fold_rates)


def inspect(ds, panel, name):
    model, head, sha = study.load_endpoint(ds, name)
    state_hash = probe.fit.state_digest(head.state_dict())
    width = sum(DIMENSIONS.values())
    cols = tuple(f"v{i}" for i in range(2*width))
    result = probe.score_panel(model, head, panel, probe=cue_pair, columns=cols, keep_snapshots=True)
    features = result["snapshot_scores"].astype(float).reshape(-1, 2, width)
    ids = result["snapshot_ids"]
    if features.shape[0] != 852 or len(np.unique(ids[:,0])) != 213:
        raise ValueError("Wrong snapshot panel")
    offset, groups = 0, {}
    for key, dim in DIMENSIONS.items():
        x = features[:,:,offset:offset+dim]
        offset += dim
        change = np.linalg.norm(x[:,0] - x[:,1], axis=1)
        row = dict(decoder=crossfit(x,ids[:,0]), paired_cue_l2_mean=float(change.mean()))
        if dim == 2:
            norm = np.linalg.norm(x,axis=2)
            if not (norm > 0).all():
                raise ValueError("Zero vector has no read direction")
            cosine = ((x[:,0]*x[:,1]).sum(1)/norm.prod(1)).clip(-1,1)
            row.update(mean_cosine=float(cosine.mean()), mean_acute_angle=float(np.degrees(np.arccos(abs(cosine))).mean()))
        groups[key] = row
    weights = head.address.weight.detach().numpy().astype(float)
    sv = np.linalg.svd(weights, compute_uv=False)
    if probe.fit.state_digest(head.state_dict()) != state_hash:
        raise ValueError("Diagnostic changed model weights")
    return dict(source_sha256=sha, panel_sha256=result["sample_sha256"] if "sample_sha256" in result else panel.sample_sha256,
                fields=groups, address_singular_values=sv.tolist(), address_bias_norm=float(head.address.bias.norm()))


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ds = study.bench.Dataset(study.bench.DEFAULT_ROOT)
    panel = probe.prepare_panel(ds, preserve_batches=True)
    result = {name:inspect(ds,panel,name) for name in CASES}
    study.pairs.write(study.EVIDENCE / "cue.json", dict(
        plan_sha256=study.bench.fit.digest(study.EVIDENCE/"cue-plan.md"), cases=result,
        definition="One linear least-squares fit per training-family fold. Each held-out question is classified separately."))


if __name__ == "__main__":
    main()
