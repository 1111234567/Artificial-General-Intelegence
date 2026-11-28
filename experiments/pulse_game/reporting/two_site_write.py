"""Summarize matched writes and follow a single first-reversal event in longer lives."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from .. import two_site_benchmark as bench
from .. import two_site_bonus_eval as bonuses
from .. import two_site_receipt_fork as forks
from .. import two_site_return_eval as returns
from . import two_site_pair_credit as pairs


ROOT = returns.ROOT
DATA = ROOT / "data/two-site-write-v1"
EVIDENCE = ROOT / "docs/evidence/two-site-write-v1"
EXT_CASES = ("warm-731-37927801-per_visit", "warm-732-37927801-per_visit",
             "warm-736-37927801-per_visit", "warm-732-37927801-joint_bonus",
             "warm-732-37927801-immediate", "fresh-733-37927801-per_visit")
EXT_SCENES = tuple(f"{length}_48_{treatment}" for length in ("horizon", "long_wait")
                   for treatment in ("repeated_truthful", "repeated_persistent_conflict"))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def load_endpoint(dataset, name):
    cohort, birth, seed, kind = name.split("-", 3)
    group = cohort, int(birth), int(seed)
    if kind == "immediate":
        path, origin = returns.checkpoint_provenance(returns.CASES[f"{birth}-{seed}-{kind}"], returns.DATA)
        model, head, _ = bench.load_checkpoint(path, dataset)
    else:
        model, head, origin = bonuses.load_case(dataset, group, kind)
    return model, head, origin["sha256"]


def first_reversal(batch):
    """Schedule one cut at the first phase change; stop before any subsequent reversal affects either scored action."""
    best, sites = batch["best"], batch["site"]
    changes = np.any(best[:, 1:] != best[:, :-1], axis=-1)
    phase = np.cumsum(np.column_stack((np.zeros(len(sites), dtype=int), changes)), axis=1)
    mask = bench.metric_masks(batch, dual=True)["dual_probe"] & (phase == 1)
    if (mask.sum(1) > 1).any():
        raise ValueError("Multiple first-reversal receipts in one life")
    if not mask.any():
        return None
    _, _, old, new = np.array(pairs.actual_indices(batch, mask)).T
    rows, tick = np.nonzero(mask)
    if not np.all((phase[rows, old] == 1) & (phase[rows, new] == 1)):
        raise ValueError("Another rule change intervened before the return pair")
    stop = int(new.max()) + 1
    truncated = dict(batch)
    for field in ("site","best","visual_best","starts","draws"):
        truncated[field] = batch[field][:, :stop]
    return truncated, mask[:, :stop]


def metrics(z):
    probe = z["probe_normal"].astype(np.float64) - z["probe_omit"]
    actual = z["actual_normal"].astype(float) - z["actual_omit"]
    if (z["actual_normal"] < 0).any() or (z["actual_omit"] < 0).any():
        raise ValueError("Incomplete natural return pair")
    expected = z["expected_normal"].astype(float) - z["expected_omit"]
    return dict(new=probe[:,0], old=probe[:,1], both=probe[:,2],
                actual_old=actual[:,0], actual_new=actual[:,1], actual_both=actual[:,2],
                next_old_probability=expected[:,0], next_new_probability=expected[:,1],
                new_up_old_down=(probe[:,0]>=.05)&(probe[:,1]<=-.05),
                old_down_without_new_gain=(probe[:,1]<=-.05)&(probe[:,0]<.05),
                new_up_without_old_loss=(probe[:,0]>=.05)&(probe[:,1]>-.05),
                read_abs_cosine=np.abs(z["read_cosine"].astype(float)),
                signed_new_logit=z["correct_logit_shift"][:,0], signed_old_logit=z["correct_logit_shift"][:,1],
                write_distance=np.linalg.norm(z["memory_delta"].astype(float), axis=1))


def describe(z, mask, diffs=None):
    n = int(mask.sum())
    if not n:
        return dict(events=0, families=0)
    vals = metrics(z) if diffs is None else diffs
    return dict(events=n, families=len(np.unique(z["family_id"][mask])),
                normal=z["probe_normal"][mask].mean(0,dtype=float).tolist(),
                skipped=z["probe_omit"][mask].mean(0,dtype=float).tolist(),
                real_normal=z["actual_normal"][mask].sum(0,dtype=int).tolist(),
                real_skipped=z["actual_omit"][mask].sum(0,dtype=int).tolist(),
                effect={k:float(np.mean(v[mask],dtype=float)) for k,v in vals.items()})


def run_extension(name):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ds = bench.Dataset(bench.DEFAULT_ROOT)
    model, head, sha = load_endpoint(ds, name)
    output = EVIDENCE / "extension" / f"{name}.json"
    if output.exists():
        existing = read(output)
        if existing["checkpoint_sha256"] != sha or existing["manifest_sha256"] != ds.manifest_sha256:
            raise ValueError("Incompatible existing extension report")
        return
    result = {}
    panel_digest = None
    for scene in EXT_SCENES:
        pieces, panel = [], []
        for batch in ds.batches("extension",128,scenarios=[scene]):
            task = first_reversal(batch)
            if task is None:
                continue
            truncated, mask = task
            run = forks.fork_batch(model, head, truncated, mask)
            z = run.arrays
            if run.checks["masked_write_ticks"] != 2*len(z["visit"]):
                raise ValueError("Not exactly two receipt ticks removed")
            pieces.append(z)
            # Case IDs vary by treatment, which retains the same family, initial doors, itinerary and draws.
            pos = {int(cid):i for i,cid in enumerate(batch["case_id"])}
            for family,cid,tick,old,new in zip(*(z[k] for k in ("family_id","case_id","visit","old_visit","new_visit")),strict=True):
                r = pos[int(cid)]
                pair = batch["best"][r,0]
                panel.append((int(family),int(pair[0]),int(pair[1]),int(tick),int(old),int(new)))
        z = {key:np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
        if len(z["visit"])!=176 or z["opposite"].sum()!=88:
            raise ValueError("Unexpected first-reversal extension denominator")
        panel_sha = bench.ev.hash_arrays((np.array(sorted(panel),dtype="<u8"),))
        if panel_digest is not None and panel_digest != panel_sha:
            raise ValueError("Waits or display conditions use different evaluation families or route positions")
        panel_digest = panel_sha
        result[scene] = dict(opposite=describe(z,z["opposite"]), same=describe(z,~z["opposite"]))
    pairs.write(output, dict(case=name, checkpoint_sha256=sha, manifest_sha256=ds.manifest_sha256,
                             matched_panel_sha256=panel_digest, scenarios=result))


def extensions(workers):
    def one(name):
        cmd=[sys.executable, "-u","-m",__spec__.name,"extension",name]
        done=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True)
        if done.returncode:
            raise RuntimeError(f"{name}: {done.stderr}")
        print(f"{name} complete",flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, EXT_CASES))


def family_effects(z, mask, diffs, ids):
    families, inverse, counts = np.unique(z["family_id"][mask], return_inverse=True, return_counts=True)
    if not np.array_equal(families, ids) or np.any(counts != 4):
        raise ValueError("Unmatched or incomplete validation families")
    return {k: np.bincount(inverse, weights=v[mask], minlength=len(ids)) / counts for k,v in diffs.items()}


def receipt_strata(z):
    relation = z["opposite"]
    visual, taste = z["visual_start"], z["taste_start"]
    return {
        "opposite": relation, "same": ~relation,
        "opposite_paid_positive": relation & (z["paid"] == 1),
        "opposite_paid_negative": relation & (z["paid"] == -1),
        "opposite_display_misleading": relation & z["misleading"],
        "opposite_display_truthful": relation & ~z["misleading"],
        "opposite_visual_before_taste": relation & (visual < taste),
        "opposite_visual_after_taste": relation & (visual > taste),
        "opposite_simultaneous": relation & (visual == taste),
    }


def group_summary(names, all_effects, resampling_weights):
    result = {}
    for relation in ("opposite","same"):
        cells = [all_effects[name][relation] for name in names]
        keys = list(cells[0])
        family_means = np.column_stack([np.mean([cell[key] for cell in cells], axis=0) for key in keys])
        intervals = np.quantile(resampling_weights @ family_means, (.025,.975), axis=0)
        result[relation] = {k: dict(mean=float(family_means[:,i].mean()), ci95=intervals[:,i].tolist())
                            for i,k in enumerate(keys)}
    return dict(cases=names, **result)


def summarize():
    manifest = read(EVIDENCE / "controls.json")
    cases = manifest["cases"]
    ids = np.asarray(manifest["panel"]["family_ids"], dtype="<u8")
    draws = np.random.default_rng(37928701).integers(len(ids), size=(10000,len(ids)))
    offsets = len(ids) * np.arange(len(draws))[:, None]
    weights = np.bincount((draws + offsets).ravel(), minlength=draws.size).reshape(draws.shape) / len(ids)
    endpoints, by_family = {}, {}
    for case in cases:
        name = case["slug"]
        report = read(EVIDENCE / f"{name}.json")
        event_ref = report["events"]
        path = ROOT / event_ref["path"]
        if (report["status"] != "passed" or report["case"]["checkpoint"]["sha256"] != case["checkpoint"]["sha256"]
                or bench.fit.digest(path) != event_ref["sha256"]):
            raise ValueError(f"Unverified source or interventions at {name}")
        with np.load(path, allow_pickle=False) as f:
            z = dict(f)
        strata = receipt_strata(z)
        diffs = metrics(z)
        summary = {k:describe(z, m, diffs) for k,m in strata.items()}
        if (summary["opposite"]["events"],summary["same"]["events"])!=(852,852):
            raise ValueError("Validation snapshot count changed")
        for both in (("opposite_paid_positive","opposite_paid_negative"),
                     ("opposite_display_misleading","opposite_display_truthful"),
                     ("opposite_visual_before_taste","opposite_visual_after_taste","opposite_simultaneous")):
            if sum(summary[k]["events"] for k in both)!=852:
                raise ValueError(f"Non-exhaustive validation stratum: {both}")
        by_family[name] = {k:family_effects(z, strata[k], diffs, ids) for k in ("opposite","same")}
        summary["opposite_interval"] = group_summary([name], by_family, weights)["opposite"]
        endpoints[name] = summary
    cohorts = {}
    for kind in ("per_visit","linear_bonus","joint_bonus"):
        for cohort, births, seeds in (("weak_warm",(732,736),pairs.SEEDS),("fresh",(733,734,735,736),pairs.SEEDS),
                                      ("retention",(731,),(pairs.SEEDS[0],))):
            names = [f"{'fresh' if cohort=='fresh' else 'warm'}-{birth}-{seed}-{kind}" for birth in births for seed in seeds]
            cohorts[f"{cohort}/{kind}"] = group_summary(names, by_family, weights)
    x = {}
    for name in EXT_CASES:
        r = read(EVIDENCE / "extension" / f"{name}.json")
        source = next(c["checkpoint"]["sha256"] for c in cases if c["slug"] == name)
        if r["checkpoint_sha256"] != source or set(r["scenarios"]) != set(EXT_SCENES):
            raise ValueError(f"Incomplete extension result for {name}")
        x[name] = r
    if len({r["matched_panel_sha256"] for r in x.values()}) != 1 or len(endpoints)!=41:
        raise ValueError("Extension matching or validation case coverage differs")
    pairs.write(EVIDENCE / "summary.json", dict(
        plan_sha256=bench.fit.digest(EVIDENCE/"plan.md"), sources_sha256=bench.fit.digest(EVIDENCE/"controls.json"),
        direction="normal two taste-pulse writes minus omission of only those two coefficient updates",
        bootstrap=dict(seed=37928701, draws=len(draws), families=len(ids), unit="shared task family",
                       scope="pointwise, conditional on fixed model endpoints"),
        endpoints=endpoints, cohorts=cohorts, extension=x))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("extension","extensions","summarize"))
    parser.add_argument("name",nargs="?",choices=EXT_CASES)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    if args.action=="summarize":
        summarize()
    elif args.action=="extensions":
        extensions(args.workers)
    elif args.name is None:
        parser.error("extension requires a checkpoint name")
    else:
        run_extension(args.name)


if __name__=="__main__":
    main()
