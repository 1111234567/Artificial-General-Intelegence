"""Reconcile the bonus objectives, standardized error interventions and held-out extension."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from .. import two_site_benchmark as bench
from .. import two_site_pair_eval as archived
from .. import two_site_bonus_recovery as intervention
from ..two_site_data import _build_lock
from . import two_site_pair_credit as pairs
from . import two_site_settled as settled


ROOT = archived.ROOT
EVIDENCE = ROOT / "docs/evidence/two-site-bonus-v1"
DATA = ROOT / "data/two-site-bonus-v1"
GROUPS = pairs.GROUPS
ARMS = ("per_visit", "linear_bonus", "joint_bonus")
FIXED = [g for g in GROUPS if (g[0]=="warm" and g[1]!=731) or g==("fresh",733,37927801)]


def slug(group):
    return settled.slug(group)


def source(group, objective):
    if objective == "per_visit":
        return archived.resolve_source(archived.Case(*group, objective))
    return DATA / pairs.name(group, objective) / "final.pt"


def record(group, objective):
    if objective == "per_visit":
        return pairs.read(EVIDENCE / "controls.json")["groups"][slug(group)]
    return pairs.read(EVIDENCE / "validation" / f"{pairs.name(group,objective)}.json")


def evaluate(group, objective, action):
    path = source(group, objective)
    tag = pairs.name(group, objective)
    sha = bench.fit.digest(path)
    output = EVIDENCE / action / f"{tag}.json"
    if output.exists():
        r = pairs.read(output)
        measured = r["sha256"] if action=="recovery" else r["checkpoint"]["sha256"]
        if measured != sha:
            raise ValueError(f"Changed {tag} weights")
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dataset = bench.Dataset(bench.DEFAULT_ROOT)
    if action=="extension":
        prior = pairs.EVIDENCE / "extension" / f"{tag}.json"
        if objective=="per_visit" and prior.exists():
            r = pairs.read(prior)
            r["reference_file"] = dict(path=prior.relative_to(ROOT).as_posix(), sha256=bench.fit.digest(prior))
        else:
            model, head, birth = bench.load_checkpoint(path,dataset)
            if birth != group[1]:
                raise ValueError("Birth does not match")
            r = bench.evaluate(dataset,"extension",model,head,batch_size=128,dual_probe=True)
            r["checkpoint"] = dict(arm=tag,birth=birth,sha256=sha)
        if (r["checkpoint"]["sha256"] != sha or r["manifest_sha256"] != dataset.manifest_sha256
                or r["overall"]["all"]["visits"] != 276480
                or r["dual_probe"]["true_map_agreement"][pairs.KEY]["snapshots"] != 3468):
            raise ValueError(f"Incomplete or wrong extension checkpoint for {tag}")
        pairs.write(output, r)
    else:
        rr = record(group, objective)
        if rr["checkpoint"]["sha256"] != sha:
            raise ValueError("Validation and intervention source mismatch")
        model, head, _ = bench.load_checkpoint(path, dataset)
        intervention.recovery(dataset, model, head, output, sha, rr["physical"])


def selected(rows):
    groups = list(FIXED)
    groups.extend(group for group in GROUPS if group[0]=="fresh" and group not in FIXED and
                  any(c["validation"]["both"] > .5 for c in rows[slug(group)]["arms"].values()))
    return groups


def confirmation(rows):
    candidates = []
    for cohort,birth in sorted({g[:2] for g in GROUPS if g[1]!=731}):
        gains, crossings = [], 0
        for seed in pairs.SEEDS:
            r = rows[slug((cohort,birth,seed))]
            baseline = max(r["arms"][o]["validation"]["both"] for o in ARMS[:2])
            bonus = r["arms"]["joint_bonus"]["validation"]["both"]
            gains.append(bonus-baseline)
            crossings += int(r["start"]["both"]<=.5 and baseline<=.5<bonus)
        if crossings:
            candidates.append((crossings,float(np.mean(gains)),birth,cohort))
    if candidates:
        n,gain,b,c=min(candidates,key=lambda t:(-t[0],-t[1],t[2],t[3]))
        return dict(cohort=c,birth=b,newly_crossing_orders=n,mean_gain=gain,seeds=[37928611,37928612])
    return None


def dispatch():
    active, done = {}, set()
    logdir = DATA / "extra-eval-logs"
    logdir.mkdir(parents=True,exist_ok=True)
    deadline = time.monotonic()+7200
    controls = EVIDENCE / "controls.json"
    try:
        while True:
            for key,(proc,log) in list(active.items()):
                if proc.poll() is not None:
                    log.close()
                    del active[key]
                    if proc.returncode:
                        raise RuntimeError(f"Evaluation failed for {key}, see {logdir}")
                    done.add(key)
            jobs, pending = [], False
            for g in GROUPS:
                val_ready = {a:(controls if a=="per_visit" else EVIDENCE/"validation"/f"{pairs.name(g,a)}.json").is_file() for a in ARMS}
                if not all(val_ready.values()):
                    pending = True
                extended = g in FIXED
                if not extended and g[0]=="fresh" and all(val_ready.values()):
                    extended = any(pairs.compact(record(g,a)["validation"])["both"]>.5 for a in ARMS)
                for a in ARMS:
                    if extended:
                        if source(g,a).exists() and (a=="per_visit" or source(g,a).with_name("run.json").is_file()):
                            jobs.append(("extension",g,a))
                        else:
                            pending = True
                    if val_ready[a]:
                        jobs.append(("recovery",g,a))
            trained = len(list(DATA.glob("*/run.json")))
            capacity = 4 if trained < 18 else (6 if trained < 26 else 9)
            for key in jobs:
                if len(active)>=capacity:
                    break
                if key in active or key in done:
                    continue
                action,g,a=key
                tag=pairs.name(g,a)
                log=(logdir/f"{action}-{tag}.log").open("a",encoding="utf8")
                log.write(f"Running {action} for {tag}.\n")
                log.flush()
                cmd=[sys.executable,"-u","-m",__spec__.name,action,slug(g),a]
                active[key]=(subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT),log)
            if not pending and not active and len(done)==len(jobs):
                return
            if time.monotonic()>deadline:
                raise TimeoutError("Missing registered bonus scores")
            time.sleep(3)
    finally:
        for proc,log in active.values():
            proc.wait()
            log.close()


def cohort_summary(rows, groups, family_scores):
    arms, contrasts = {}, {}
    for a in ARMS:
        cells = [rows[slug(g)]["arms"][a] for g in groups]
        wins = [c["validation"]["both"] > .5 for c in cells]
        old_failures = sum(c["pair_outcomes"]["neither"]+c["pair_outcomes"]["new_only"] for c in cells)
        recovery_hits = sum(c["pair_outcomes"]["new_only"] for c in cells)
        old_successes = sum(c["pair_outcomes"]["both"]+c["pair_outcomes"]["old_only"] for c in cells)
        consecutive_hits = sum(c["pair_outcomes"]["both"] for c in cells)
        arms[a] = dict(paths=len(cells), above_half=sum(wins), newly_above_half=sum(
            win and rows[slug(g)]["start"]["both"]<=.5 for win,g in zip(wins,groups,strict=True)),
            both=float(np.mean([c["validation"]["both"] for c in cells])),
            real_pair=float(np.mean([c["actual_both"] for c in cells])),
            full_pair=float(np.mean([c["all_pairs_both"] for c in cells])),
            visits_correct=float(np.mean([c["validation"]["all_actual"] for c in cells])),
            natural_old_failures=old_failures, natural_recovery_hits=recovery_hits,
            natural_old_successes=old_successes, natural_consecutive_hits=consecutive_hits,
            forced_error=float(np.mean([c["forced"]["force_old_wrong"]["new_expected"] for c in cells])),
            forced_success=float(np.mean([c["forced"]["force_old_correct"]["new_expected"] for c in cells])))
    draws = np.random.default_rng(37928501).integers(213,size=(10000,213))
    for left,right in (("joint_bonus","per_visit"),("joint_bonus","linear_bonus"),("linear_bonus","per_visit")):
        contrast = {}
        for metric in ("dual","real_pair","forced_wrong","forced_correct","wrong_minus_correct"):
            effects = np.array([(np.asarray(family_scores[(slug(g),left)][metric])
                                 - family_scores[(slug(g),right)][metric])/4 for g in groups])
            # Four snapshots per family, and equal numbers of orders per birth within each cohort.
            distribution = effects.mean(0)[draws].mean(1)
            contrast[metric] = dict(difference=float(effects.mean()), path_differences=effects.mean(1).tolist(),
                conditional_ci95=np.quantile(distribution,(.025,.975)).tolist())
        contrasts[f"{left}_minus_{right}"] = contrast
    return dict(arms=arms, contrasts=contrasts)


def summarize():
    reference = pairs.read(EVIDENCE/"controls.json")
    mids = pairs.read(EVIDENCE/"midpoint.json")["paths"]
    prior_report = pairs.EVIDENCE/"summary.json"
    prior_joint = {slug((r["cohort"], r["birth"], r["seed"])): r["arms"]["joint"]
                   for r in pairs.read(prior_report)["rows"]}
    keys, recovery_keys = set(), set()
    rows, stats = {}, {}
    for group in GROUPS:
        tag=slug(group)
        control=reference["groups"][tag]
        r=dict(cohort=group[0],birth=group[1],seed=group[2],start=pairs.compact(control["start"]["validation"]),arms={})
        shared = set()
        for a in ARMS:
            s=pairs.name(group,a)
            v=control if a=="per_visit" else record(group,a)
            checkpoint=bench.fit.digest(source(group,a))
            f=pairs.read(EVIDENCE/"recovery"/f"{s}.json")
            if (v["checkpoint"]["sha256"]!=checkpoint or f["sha256"]!=checkpoint
                    or v["validation"]["manifest_sha256"]!=archived.legacy.MANIFEST_SHA256):
                raise ValueError(f"Wrong source for {s}")
            t=v["training"]; wc=v["checkpoint"]["warm_start"]
            shared.add(tuple(t[k] for k in ("updates","lives","visits","body_ticks","ordered_case_ids_sha256",
                "native_sites_sha256","effective_sites_sha256","lr","exploration"))+tuple(wc[k] for k in (
                "initial_head_sha256","frozen_body_sha256","frozen_inherited_sha256")))
            if (t["updates"],t["lives"],t["visits"],t["body_ticks"])!=(384,49152,589824,21823488):
                raise ValueError("Wrong training budget")
            raw=v["physical"]
            if raw["family_ids"]!=f["family_ids"] or f["cases"]!=852:
                raise ValueError("Intervention families do not match")
            keys.add((raw["pairing_sha256"],tuple(raw["family_ids"])))
            recovery_keys.add(f["panel_sha256"])
            cell=settled.as_cell(dict(v,midpoint=mids[s]))
            cell["forced"]={k:{x:y for x,y in f[k].items() if x!="family_expected_sums"}
                            for k in ("force_old_wrong","force_old_correct")}
            stats[tag,a]=dict(dual=raw["dual_sums"],real_pair=raw["real_pair_sums"],
                             forced_wrong=f["force_old_wrong"]["family_expected_sums"],
                             forced_correct=f["force_old_correct"]["family_expected_sums"])
            stats[tag,a]["wrong_minus_correct"] = (np.asarray(stats[tag,a]["forced_wrong"])
                                                   - stats[tag,a]["forced_correct"])
            r["arms"][a]=cell
        if len(shared)!=1:
            raise ValueError(f"Unequal training starts, tapes or budgets at {tag}")
        old = prior_joint[tag]
        old_path = archived.resolve_source(archived.Case(*group, "joint"))
        if bench.fit.digest(old_path) != old["sha256"]:
            raise ValueError("The historical joint-only reference has changed")
        r["historical_joint_only"] = dict(sha256=old["sha256"], validation=old["validation"],
                                          actual_both=old["physical"]["opposite"]["both_actual"])
        rows[tag]=r
    if len(keys)!=1 or len(recovery_keys)!=1 or len(rows)!=13:
        raise ValueError("Mismatched held-out histories")
    exts=selected(rows)
    for g in exts:
        for a in ARMS:
            tag=slug(g); path=EVIDENCE/"extension"/f"{pairs.name(g,a)}.json"; ext=pairs.read(path)
            if ext["checkpoint"]["sha256"]!=rows[tag]["arms"][a]["checkpoint"]:
                raise ValueError("A different endpoint was used for extension")
            rows[tag]["arms"][a]["extension"]=dict(**pairs.compact(ext),report_sha256=bench.fit.digest(path))
    cohorts={"weak_warm":settled.MAIN,"fresh":settled.FRESH,"retention":[("warm",731,pairs.SEEDS[0])]}
    report=dict(rows=rows,cohorts={k:cohort_summary(rows,g,stats) for k,g in cohorts.items()},
                extension_groups=list(map(slug,exts)),confirmation_candidate=confirmation(rows),
                plan_sha256=bench.fit.digest(EVIDENCE/"plan.md"),
                confirmation_plan_sha256=bench.fit.digest(EVIDENCE/"confirmation-plan.md"),
                historical_joint_report_sha256=bench.fit.digest(prior_report),
                recovery_panel_sha256=recovery_keys.pop(), bootstrap_seed=37928501)
    pairs.write(EVIDENCE/"summary.json",report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","recovery","extension","summarize"))
    groups={slug(g):g for g in GROUPS}
    parser.add_argument("group",nargs="?",choices=groups)
    parser.add_argument("objective",nargs="?",choices=ARMS)
    args=parser.parse_args()
    if args.action=="run":
        dispatch()
    elif args.action=="summarize":
        summarize()
    elif args.group and args.objective:
        locks = DATA / "report-locks"
        locks.mkdir(parents=True, exist_ok=True)
        lock = locks / f"{args.action}-{args.group}-{args.objective}.lock"
        with ExitStack() as stack:
            while True:
                try:
                    stack.enter_context(_build_lock(lock))
                    break
                except ValueError as error:
                    if not isinstance(error.__cause__, OSError):
                        raise
                    time.sleep(2)
            evaluate(groups[args.group],args.objective,args.action)
        print(f"Verified {args.action} for {args.group} {args.objective}")
    else:
        parser.error("Select a group and an objective")


if __name__ == "__main__":
    main()
