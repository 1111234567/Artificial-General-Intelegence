"""Evaluate registered long-horizon endpoints and summarize settled-failure credit changes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from .. import two_site_benchmark as bench
from .. import two_site_pair_eval as previous
from . import two_site_pair_credit as pairs


ROOT = previous.ROOT
DATA = ROOT / "data/two-site-settled-v1"
EVIDENCE = ROOT / "docs/evidence/two-site-settled-v1"
GROUPS = tuple(pairs.GROUPS)
MAIN = [g for g in GROUPS if g[0] == "warm" and g[1] != 731]
FRESH = [g for g in GROUPS if g[0] == "fresh"]
FIXED_EXT = [*MAIN, ("fresh", 733, pairs.SEEDS[0])]
ARMS = ("joint", "corrected")


def slug(group):
    return "-".join(map(str, group))


def source(group, arm):
    if arm == "joint":
        return previous.resolve_source(previous.Case(*group, "joint"))
    return DATA / slug(group) / "final.pt"


def rate(counts, a, b):
    denominator = counts[a] + counts[b]
    return counts[a] / denominator if denominator else None


def score_extension(group, arm):
    path = source(group, arm)
    sha = bench.fit.digest(path)
    tag = slug(group)
    path_out = EVIDENCE / "extension" / f"{tag}-{arm}.json"
    prior = previous.EVIDENCE / "extension" / f"{tag}-joint.json"
    if path_out.exists():
        report = pairs.read(path_out)
    elif arm == "joint" and prior.exists():
        report = pairs.read(prior)
        report["reference_file"] = dict(path=prior.relative_to(ROOT).as_posix(), sha256=bench.fit.digest(prior))
    else:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        dataset = bench.Dataset(bench.DEFAULT_ROOT)
        model, head, birth = bench.load_checkpoint(path, dataset)
        if birth != group[1]:
            raise ValueError(f"Unexpected checkpoint birth for {tag}")
        report = bench.evaluate(dataset, "extension", model, head, batch_size=128, dual_probe=True)
        report["checkpoint"] = dict(birth=birth, cohort=group[0], seed=group[2], arm=arm, sha256=sha)
    all_visits = report["overall"]["all"]
    opposite = report["dual_probe"]["true_map_agreement"][pairs.KEY]
    if (report["checkpoint"]["sha256"] != sha or report["split"] != "extension"
            or report["manifest_sha256"] != previous.legacy.MANIFEST_SHA256
            or (all_visits["lives"], all_visits["visits"], opposite["snapshots"]) != (7680, 276480, 3468)):
        raise ValueError(f"Invalid held-out score for {tag}/{arm}")
    if not path_out.exists():
        pairs.write(path_out, report)
    return report


def selected_groups(rows):
    selected = list(FIXED_EXT)
    for group in FRESH:
        if group in selected:
            continue
        arms = rows[slug(group)]["arms"]
        if any(cell["validation"]["both"] > .5 for cell in arms.values()):
            selected.append(group)
    return selected


def confirmation_candidate(rows):
    """Rank only learners with a corrected-only crossing, using both registered orders."""
    candidates = []
    for cohort, birth in sorted({g[:2] for g in MAIN + FRESH}):
        pair = [rows[slug((cohort, birth, seed))] for seed in pairs.SEEDS]
        scores = [(r["arms"]["joint"]["validation"]["both"], r["arms"]["corrected"]["validation"]["both"]) for r in pair]
        crossings = sum(before <= .5 < after for before, after in scores)
        if crossings and pair[0]["start"]["both"] <= .5:
            candidates.append((crossings, sum(after-before for before,after in scores)/len(scores), birth, cohort))
    if candidates:
        n, diff, b, c = min(candidates, key=lambda item: (-item[0],-item[1],item[2],item[3]))
        return dict(cohort=c, birth=b, distinct_conversions=n, mean_paired_gain=diff, new_seeds=[37928411,37928412])
    return None


def one_extension(task):
    group, arm = task
    cmd = [sys.executable, "-m", __spec__.name, "score-extension", slug(group), arm]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Extension failed for {task}\n{result.stderr}")
    return task


def as_cell(record):
    validation = record["validation"]
    physical, realized = record["physical"], record["realized"]
    checkpoint = validation["checkpoint"]["sha256"]
    if physical["sha256"] != checkpoint or realized["sha256"] != checkpoint:
        raise ValueError("Physical replays and the full benchmark used different weights")
    if (physical["opposite_counts"] != [4] * 213 or realized["pairs"] != 6144
            or sum(realized["outcomes"]) != 6144 or realized["successes_all_visits"] != validation["overall"]["all"]["successes"]):
        raise ValueError("Incomplete validation action ledger")
    opposite = physical["groups"]["opposite"]
    counts = opposite["outcomes"]
    if sum(counts.values()) != 852 or sum(physical["real_pair_sums"]) != counts["both"]:
        raise ValueError("Family counts do not reproduce the observed pairs")
    val = pairs.compact(validation)
    if abs(sum(physical["dual_sums"])/852 - val["both"]) > 1e-6:
        raise ValueError("Probe replay differs from the official validation value")
    return dict(checkpoint=checkpoint, validation=val, pair_outcomes=counts, actual_both=opposite["both_actual"],
                all_pairs=realized["outcomes"], all_pairs_both=realized["both_actual"],
                same_actual_both=physical["groups"]["same"]["both_actual"],
                new_after_old_failure=rate(counts, "new_only", "neither"),
                new_after_old_success=rate(counts, "both", "old_only"),
                validation_midpoint=record["midpoint"]["probe"]["both_sites_expected"])


def differences(groups, rows, family_effects, draws):
    values = {}
    for arm in ARMS:
        cells = [rows[slug(g)]["arms"][arm] for g in groups]
        counts = {key: sum(c["pair_outcomes"][key] for c in cells) for key in cells[0]["pair_outcomes"]}
        values[arm] = dict(
            paths=len(cells), above_half=sum(c["validation"]["both"] > .5 for c in cells),
            dual=float(np.mean([c["validation"]["both"] for c in cells])),
            actual=float(np.mean([c["actual_both"] for c in cells])),
            all_pairs_both=float(np.mean([c["all_pairs_both"] for c in cells])),
            all_visits=float(np.mean([c["validation"]["all_actual"] for c in cells])),
            old_failed=counts["neither"] + counts["new_only"], new_after_old_failure=rate(counts, "new_only", "neither"),
            old_succeeded=counts["both"] + counts["old_only"], new_after_old_success=rate(counts, "both", "old_only"))
    intervals = {}
    for metric in ("dual_sums", "real_pair_sums"):
        # Each family contributes four snapshots, each birth the same number of training orders.
        effects = np.array([family_effects[slug(g)][metric] for g in groups]) / 4
        by_family = effects.mean(axis=0)
        bootstrap = by_family[draws].mean(axis=1)
        intervals[metric] = dict(difference=float(by_family.mean()), ci95=np.quantile(bootstrap,[.025,.975]).tolist(),
                                 by_order=effects.mean(axis=1).tolist())
    return dict(arms=values, contrasts=intervals)


def summarize():
    archive = pairs.read(EVIDENCE / "controls.json")
    controls = archive["groups"]
    family_ids = controls[slug(MAIN[0])]["physical"]["family_ids"]
    prior_rows = {slug((r["cohort"],r["birth"],r["seed"])):r for r in pairs.read(pairs.EVIDENCE / "summary.json")["rows"]}
    rows, effects = {}, {}
    for group in GROUPS:
        tag = slug(group)
        old = controls[tag]
        new = pairs.read(EVIDENCE / "validation" / f"{tag}.json")
        cells = {"joint": as_cell(old), "corrected": as_cell(new)}
        shared = ("objective","updates","visits","lives","body_ticks","lr","exploration","batch_size",
                  "pair_plan_sha256","ordered_case_ids_sha256","native_sites_sha256","ordered_pair_indices_sha256")
        if (any(old["training"][key] != new["training"][key] for key in shared)
                or new["training"]["objective"] != "joint" or new["training"]["body_ticks"] != 21823488
                or new["training"]["visits"] != 589824 or new["training"]["updates"] != 384):
            raise ValueError(f"Unmatched action budget, credit objective or future tape for {tag}")
        for arm, cell in cells.items():
            if bench.fit.digest(source(group, arm)) != cell["checkpoint"]:
                raise ValueError(f"Score no longer matches {tag}/{arm}")
        a, b = old["physical"], new["physical"]
        if (a["family_ids"] != b["family_ids"] or b["family_ids"] != family_ids
                or a["pairing_sha256"] != b["pairing_sha256"] or b["pairing_sha256"] != archive["snapshot_key_sha256"]):
            raise ValueError(f"Mismatch in paired validation rows for {tag}")
        effects[tag] = {k: np.asarray(b[k]) - np.asarray(a[k]) for k in ("dual_sums", "real_pair_sums")}
        rows[tag] = dict(cohort=group[0], birth=group[1], seed=group[2], arms=cells,
                         start=prior_rows[tag]["start"], per_visit=prior_rows[tag]["arms"]["per_visit"]["validation"])
    selected = selected_groups(rows)
    draws = np.random.default_rng(37928401).integers(213,size=(10000,213))
    cohorts = {key: differences(groups, rows, effects, draws) for key, groups in (
        ("weak_warm", MAIN), ("fresh", FRESH), ("retention", [("warm",731,pairs.SEEDS[0])]))}
    result = dict(plan_sha256=bench.fit.digest(EVIDENCE / "plan.md"), rows=rows, cohorts=cohorts,
                  bootstrap=dict(seed=37928401, draws=10000, families=213),
                  confirmation_plan_sha256=bench.fit.digest(EVIDENCE / "order-confirmation-plan.md"),
                  confirmation_candidate=confirmation_candidate(rows),
                  selected_extensions=[slug(g) for g in selected])
    pairs.write(EVIDENCE / "summary.json", result)


def finish_extensions(workers):
    summary = pairs.read(EVIDENCE / "summary.json")
    names = set(summary["selected_extensions"])
    selected = [g for g in GROUPS if slug(g) in names]
    todo = [(g, a) for g in selected for a in ARMS]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one_extension, todo))
    rows = {}
    for group, arm in todo:
        tag = slug(group)
        path = EVIDENCE / "extension" / f"{tag}-{arm}.json"
        record = pairs.read(path)
        if record["checkpoint"]["sha256"] != summary["rows"][tag]["arms"][arm]["checkpoint"]:
            raise ValueError("Validated and extended policies do not match")
        rows.setdefault(tag,{})[arm] = dict(**pairs.compact(record), report=path.relative_to(ROOT).as_posix(),
                                          report_sha256=bench.fit.digest(path))
    pairs.write(EVIDENCE / "extension-results.json", dict(rows=rows, summary_sha256=bench.fit.digest(EVIDENCE / "summary.json")))


def watch_fixed(workers):
    # Prefer the scored checkpoints that exist, so a slow arm cannot block other finished arms.
    pending = [(g, a) for g in FIXED_EXT for a in ARMS]
    active = set()
    until = time.monotonic() + 5400
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending or active:
            for task in pending.copy():
                if len(active) >= workers:
                    break
                group, arm = task
                path = source(group, arm)
                if path.is_file() and (arm == "joint" or path.with_name("run.json").is_file()):
                    active.add(pool.submit(one_extension, task))
                    pending.remove(task)
            for f in list(active):
                if f.done():
                    f.result()
                    active.remove(f)
            if time.monotonic() >= until:
                raise TimeoutError(f"Missing extension states: {pending}")
            if pending or active:
                time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score-extension", "watch-fixed", "summarize", "finish-extensions"))
    by_name = {slug(g):g for g in GROUPS}
    parser.add_argument("group", nargs="?", choices=by_name)
    parser.add_argument("arm", nargs="?", choices=ARMS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "score-extension":
        if not args.group or not args.arm:
            parser.error("score-extension needs a group and an arm")
        score_extension(by_name[args.group], args.arm)
    elif args.action == "summarize":
        summarize()
    elif args.action == "watch-fixed":
        watch_fixed(args.workers)
    else:
        finish_extensions(args.workers)


if __name__ == "__main__":
    main()
