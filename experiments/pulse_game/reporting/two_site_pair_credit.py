"""Follow real old/new return pairs on untouched lives, and reconcile the three credit rules."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from .. import two_site_benchmark as bench


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/two-site-pair-credit-v1"
EVIDENCE = ROOT / "docs/evidence/two-site-pair-credit-v1"
OBJECTIVES = ("per_visit", "delayed_sum", "joint")
SEEDS = (37927801, 37927802)
FRESH = (733, 734, 735, 736)
GROUPS = ([("warm", b, s) for b in (732, 736) for s in SEEDS]
          + [("fresh", b, s) for b in FRESH for s in SEEDS] + [("warm", 731, SEEDS[0])])
KEY = "opposite_best_doors"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, data):
    bench.new_output(path, lambda stream: stream.write((json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf8")))


def name(group, objective):
    cohort, birth, seed = group
    return f"{cohort}-{birth}-{seed}-{objective}"


def actual_indices(batch, mask):
    """Return real old- then new-site choices, retaining the pre-return snapshot index."""
    result = []
    for row, tick in zip(*np.nonzero(mask), strict=True):
        sites = batch["site"][row]
        other = np.flatnonzero(sites[tick + 1:] != sites[tick])
        if not len(other):
            raise ValueError("Missing later old-site choice")
        old = int(tick + 1 + other[0])
        again = np.flatnonzero(sites[old + 1:] == sites[tick])
        if not len(again):
            raise ValueError("Missing later changed-site choice")
        result.append((int(row), int(tick), old, int(old + 1 + again[0])))
    return result


def validation_pair_schedule(dataset):
    """Construct the held-out analogue for scoring, without a training plan or reward target."""
    pairs = {}
    for batch in dataset.batches("validation", 128, scenarios=["reversal_truthful"]):
        changes = batch["best"][:, 1:] != batch["best"][:, :-1]
        if not np.all(changes.sum((1, 2)) == 1):
            raise ValueError("Expected one held-out switch per row")
        receipts = np.zeros_like(batch["site"], dtype=bool)
        for row, before, target in np.argwhere(changes):
            visits = np.flatnonzero(batch["site"][row, before+1:] == target)
            receipts[row, before+1+visits[0]] = True
        for row, tick, old, new in actual_indices(batch, receipts):
            key = int(batch["family_id"][row])
            pair = (batch["site"][row].tobytes(), tick, old, new)
            if pairs.setdefault(key, pair) != pair:
                raise ValueError("Held-out family calibration differs across maps")
    if len(pairs) != 384:
        raise ValueError("Incomplete held-out family calibration")
    return pairs


@torch.inference_mode()
def physical(dataset, slug):
    from .. import two_site_pair_eval as evaluation

    official = read(EVIDENCE / "validation" / f"{slug}.json")
    model, head, origin = evaluation.load_case(dataset, evaluation.CASES[slug])
    if origin["sha256"] != official["checkpoint"]["sha256"]:
        raise ValueError(f"Validation weights differ for {slug}")
    out = EVIDENCE / "physical" / f"{slug}.json"
    all_path = EVIDENCE / "realized" / f"{slug}.json"
    if out.exists() and all_path.exists():
        if any(read(file)["sha256"] != origin["sha256"] for file in (out, all_path)):
            raise ValueError("Physical score has a different endpoint")
        return
    schedule = validation_pair_schedule(dataset)
    bins = {}
    hits = 0
    keys, measurements = [], []
    for batch in dataset.batches("validation", 128):
        mask = bench.metric_masks(batch, dual=True)["dual_probe"]
        indices = actual_indices(batch, mask)
        run = bench.run_lives(model, head, batch, integrate=False, dual_mask=mask if indices else None)
        paid = run.paid.numpy() > 0
        hits += int(paid.sum())
        for row, family in enumerate(batch["family_id"]):
            route, tick, old, new = schedule[int(family)]
            if batch["site"][row].tobytes() != route:
                raise ValueError("Family validation route differs from its calibration")
            relation = "opposite" if batch["best"][row,tick,0] != batch["best"][row,tick,1] else "same"
            cell = bins.setdefault(batch["scenario"], {}).setdefault(relation, [0,0,0,0])
            cell[2 * int(paid[row,old]) + int(paid[row,new])] += 1
        if not indices:
            continue
        probe = run.dual.numpy()
        for row, tick, old, new in indices:
            if (tick,old,new) != schedule[int(batch["family_id"][row])][1:]:
                raise ValueError("Held-out pairs and snapshot-specific pairs do not align")
            opposite = int(batch["best"][row, tick, 0] != batch["best"][row, tick, 1])
            keys.append((batch["family_id"][row], batch["case_id"][row], tick, old, new, opposite))
            measurements.append((*probe[row, tick], int(paid[row, old]), int(paid[row, new])))
    keys = np.asarray(keys, dtype="<u8")
    values = np.asarray(measurements, dtype=np.float64)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys, values = keys[order], values[order]
    families, family_row = np.unique(keys[:, 0], return_inverse=True)
    sides = keys[:, -1].astype(bool)
    if sides.sum() != 852 or len(keys) != 1704 or len(families) != 213:
        raise ValueError("Unexpected validation return panel")
    opposite = values[sides]
    expected = official["dual_probe"]["true_map_agreement"][KEY]
    for j, k in enumerate(("new_site_expected", "old_site_expected", "both_sites_expected")):
        if not np.isclose(opposite[:, j].mean(), expected[k], rtol=0, atol=1e-6):
            raise ValueError(f"Query/door replay disagree at {slug}/{k}")

    def summarize(selection):
        rows = values[selection]
        old, new = rows[:, 3:].astype(int).T
        bins = np.bincount(2*old + new, minlength=4)
        return dict(lives=len(rows), outcomes=dict(zip(("neither", "new_only", "old_only", "both"),
                                                        bins.tolist(), strict=True)),
                    old_correct=int(old.sum()), new_correct=int(new.sum()), both_actual=float((old*new).mean()))

    stats = {label: summarize(mask) for label, mask in (("opposite", sides), ("same", ~sides),
             ("immediate_opposite", sides & (keys[:, 3] - keys[:, 2] == 1)),
             ("delayed_opposite", sides & (keys[:, 3] - keys[:, 2] > 1)))}
    counts = np.bincount(family_row[sides], minlength=len(families))
    if not np.all(counts == 4):
        raise ValueError("Matched validation families are incomplete")
    data = dict(case=slug, sha256=origin["sha256"], manifest_sha256=dataset.manifest_sha256,
                pairing_sha256=bench.ev.hash_arrays((keys,)), groups=stats, family_ids=[str(f) for f in families],
                opposite_counts=counts.tolist(),
                dual_sums=np.bincount(family_row[sides], weights=opposite[:, 2], minlength=len(families)).tolist(),
                real_pair_sums=np.bincount(family_row[sides], weights=opposite[:, 3]*opposite[:, 4],
                                           minlength=len(families)).astype(int).tolist())
    if out.exists():
        if read(out) != data:
            raise ValueError("Recomputed physical measurements differ from the saved report")
    else:
        write(out, data)
    totals = np.array([c for cells in bins.values() for c in cells.values()]).sum(axis=0)
    if (hits != official["overall"]["all"]["successes"] or int(totals.sum()) != 6144
            or any(sum(c) != 768 for cells in bins.values() for c in cells.values())):
        raise ValueError("Replayed action ledger or full-pair denominator differs from validation")
    write(all_path, dict(case=slug, sha256=origin["sha256"], manifest_sha256=dataset.manifest_sha256,
         successes_all_visits=hits, pairs=6144, outcome_order=["neither","new_only","old_only","both"],
         scenarios=bins, outcomes=totals.tolist(), both_actual=float(totals[-1]/6144)))


def extension(dataset, slug):
    from .. import two_site_pair_eval as evaluation

    path = EVIDENCE / "extension" / f"{slug}.json"
    expected_sha = read(EVIDENCE / "validation" / f"{slug}.json")["checkpoint"]["sha256"]
    existing = path.is_file()
    if existing:
        result = read(path)
    else:
        case = evaluation.CASES[slug]
        prior = ROOT / "docs/evidence/two-site-return-v1/extension" / f"{case.birth}-{case.seed}-native.json"
        if case.cohort == "warm" and case.objective == "per_visit" and prior.is_file():
            result = read(prior)
            result["reused_from"] = dict(path=prior.relative_to(ROOT).as_posix(), sha256=bench.fit.digest(prior))
        else:
            result = evaluation.evaluate_case(dataset, case, split="extension")
    totals = result["overall"]["all"]
    snapshots = result["dual_probe"]["true_map_agreement"][KEY]["snapshots"]
    if (result["split"] != "extension" or result["manifest_sha256"] != dataset.manifest_sha256
            or result["checkpoint"]["sha256"] != expected_sha
            or (totals["lives"], totals["visits"], snapshots) != (7680, 276480, 3468)):
        raise ValueError("Wrong extension weights or denominators")
    if not existing:
        write(path, result)


def extension_groups():
    result = []
    for group in GROUPS:
        c, b, s = group
        if c == "warm":
            if b != 731:
                result.append(group)
            continue
        if b == 733 and s == SEEDS[0]:
            result.append(group)
            continue
        refs = [EVIDENCE / "validation" / f"{name(group, o)}.json" for o in OBJECTIVES]
        if all(p.exists() for p in refs) and any(
            read(p)["dual_probe"]["true_map_agreement"][KEY]["both_sites_expected"] > .5 for p in refs
        ):
            result.append(group)
    return result


def dispatch():
    jobs = {}
    done = set()
    logs = DATA / "report-logs"
    logs.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 7200
    try:
        while True:
            for tag, (proc, log) in list(jobs.items()):
                if proc.poll() is not None:
                    log.close()
                    del jobs[tag]
                    if proc.returncode:
                        raise RuntimeError(f"{tag} failed, see {logs}")
                    done.add(tag)
            extensions = extension_groups()
            ready, missing = [], False
            for group in GROUPS:
                for objective in OBJECTIVES:
                    slug = name(group, objective)
                    if not (EVIDENCE / "validation" / f"{slug}.json").exists():
                        missing = True
                        continue
                    if group in extensions:
                        ready.append(("extension", slug))
                    ready.append(("physical", slug))
            # While training is running the other CPU workers are used by the trainer and validation scorer.
            trained = len(list(DATA.glob("*/run.json")))
            capacity = 3 if trained < 18 else (5 if trained < 27 else 8)
            for tag in ready:
                if len(jobs) >= capacity:
                    break
                if tag in done or tag in jobs:
                    continue
                action, slug = tag
                path = logs / f"{action}-{slug}.log"
                out = path.open("a", encoding="utf8")
                cmd = [sys.executable, "-u", "-m", __spec__.name, action, slug]
                jobs[tag] = (subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT), out)
            if not missing and not jobs and len(done) == len(ready):
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Reports are incomplete")
            time.sleep(3)
    finally:
        for proc, log in jobs.values():
            proc.wait()
            log.close()


def compact(report):
    totals = report["overall"]["all"]
    probe = report["dual_probe"]["true_map_agreement"][KEY]
    return dict(all_actual=totals["actual"], successes=totals["successes"], visits=totals["visits"],
                new=probe["new_site_expected"], old=probe["old_site_expected"], both=probe["both_sites_expected"],
                same_motor=probe["new_site_expected"] + probe["old_site_expected"] - 2*probe["both_sites_expected"],
                misleading_return=report["overall"]["misleading_conflict_return"]["expected"])


def cohort_effects(rows, family_rows):
    """Weight births equally with orders paired; resample the same test families across policies."""
    summary = {}
    for obj in OBJECTIVES:
        cells = [r["arms"][obj] for r in rows]
        passed = [r["birth"] for r, cell in zip(rows, cells, strict=True) if cell["validation"]["both"] > .5]
        births = sorted({r["birth"] for r in rows})
        n_orders = len(rows) // len(births)
        if not all(sum(r["birth"] == b for r in rows) == n_orders for b in births):
            raise ValueError("Cohort has an unbalanced number of orders")
        summary[obj] = dict(validation_dual=float(np.mean([cell["validation"]["both"] for cell in cells])),
            opposite_actual=float(np.mean([cell["physical"]["opposite"]["both_actual"] for cell in cells])),
            same_actual=float(np.mean([cell["physical"]["same"]["both_actual"] for cell in cells])),
            all_lives_pair_rate=float(np.mean([cell["all_lives_pair_rate"] for cell in cells])),
            all_actual=float(np.mean([cell["validation"]["all_actual"] for cell in cells])),
            above_half=len(passed), paths=len(rows), births=len(births),
            all_orders_above_half=sum(passed.count(b) == n_orders for b in births))
        if all("extension" in cell for cell in cells):
            summary[obj]["extension_dual"] = float(np.mean([cell["extension"]["both"] for cell in cells]))
            summary[obj]["extension_all_actual"] = float(np.mean([cell["extension"]["all_actual"] for cell in cells]))
    contrasts = {}
    draws = np.random.default_rng(37928101).integers(213, size=(10000, 213))
    for left, right in (("joint","delayed_sum"), ("delayed_sum","per_visit"), ("joint","per_visit")):
        effects = {}
        for metric in ("dual_sums", "real_pair_sums"):
            differences = np.array([np.asarray(family_rows[r["arms"][left]["slug"]][metric]) -
                                    np.asarray(family_rows[r["arms"][right]["slug"]][metric]) for r in rows]) / 4
            order_differences = differences.mean(axis=1)
            mean_family_difference = differences.mean(axis=0)
            boot = mean_family_difference[draws].mean(axis=1)
            effects[metric] = dict(difference=float(mean_family_difference.mean()),
                positive_paths=int((order_differences > 0).sum()), pointwise_family_ci95=np.quantile(boot,[.025,.975]).tolist(),
                path_differences=order_differences.tolist())
        contrasts[f"{left}_minus_{right}"] = effects
    return dict(conditions=summary, contrasts=contrasts)


def summarize():
    from .. import two_site_pair_eval as evaluation

    expected_extensions = set(extension_groups())
    by_family = {}
    rows = []
    for group in GROUPS:
        cohort, birth, seed = group
        start_file = EVIDENCE / "validation" / f"{cohort}-{birth}-start.json"
        row = dict(cohort=cohort, birth=birth, seed=seed, start=compact(read(start_file)), arms={})
        pair_checks = set()
        for obj in OBJECTIVES:
            slug = name(group, obj)
            raw = read(EVIDENCE / "validation" / f"{slug}.json")
            provenance = raw["checkpoint"]
            sha = bench.fit.digest(evaluation.resolve_source(evaluation.CASES[slug]))
            phys = read(EVIDENCE / "physical" / f"{slug}.json")
            if sha != provenance["sha256"] or sha != phys["sha256"] or phys["opposite_counts"] != [4]*213:
                raise ValueError(f"Weights or family panel disagree at {slug}")
            meta = provenance["training"]
            if (meta["updates"], meta["lives"], meta["visits"], meta["body_ticks"]) != (384,49152,589824,21823488):
                raise ValueError(f"Training budget differs at {slug}")
            pair_checks.add(tuple(meta[k] for k in ("ordered_case_ids_sha256", "native_sites_sha256",
                                                     "effective_sites_sha256", "lr", "exploration")) +
                            tuple(provenance["warm_start"][k] for k in (
                                "initial_head_sha256","frozen_body_sha256","frozen_inherited_sha256")))
            cell = dict(slug=slug, sha256=sha, validation=compact(raw), physical=phys["groups"])
            realized = read(EVIDENCE / "realized" / f"{slug}.json")
            if realized["sha256"] != sha or realized["pairs"] != 6144 or sum(realized["outcomes"]) != 6144:
                raise ValueError("Full physical task check failed")
            cell.update(all_lives_pair_counts=realized["outcomes"], all_lives_pair_rate=realized["both_actual"])
            if group in expected_extensions:
                ext = read(EVIDENCE / "extension" / f"{slug}.json")
                if ext["checkpoint"]["sha256"] != sha or ext["split"] != "extension":
                    raise ValueError(f"Wrong extension endpoint at {slug}")
                cell["extension"] = compact(ext)
            by_family[slug] = {k: phys[k] for k in ("family_ids","pairing_sha256","dual_sums","real_pair_sums")}
            row["arms"][obj] = cell
        if len(pair_checks) != 1:
            raise ValueError(f"Sources, order or training recipe differ across objectives in {group}")
        rows.append(row)
    panel_hashes = {v["pairing_sha256"] for v in by_family.values()}
    family_ids = {tuple(v["family_ids"]) for v in by_family.values()}
    if len(panel_hashes) != 1 or len(family_ids) != 1 or len(rows) != 13:
        raise ValueError("Incomplete matched panels")
    groups = {"weak_warm":[r for r in rows if r["cohort"]=="warm" and r["birth"]!=731],
              "fresh":[r for r in rows if r["cohort"]=="fresh"], "retention":[r for r in rows if r["birth"]==731]}
    result = dict(plan_sha256=bench.fit.digest(EVIDENCE / "plan.md"), snapshot_key_sha256=panel_hashes.pop(),
        opportunities_sha256=bench.fit.digest(EVIDENCE / "opportunities.json"), bootstrap_seed=37928101,
        bootstrap_caption="10,000 shared family bootstrap draws; fixed births, orders and policies.",
        cohorts={key:cohort_effects(subset,by_family) for key,subset in groups.items()}, rows=rows,
        registered_extension_groups=sorted([list(g) for g in expected_extensions]))
    write(EVIDENCE / "summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("physical", "extension", "run","summarize"))
    parser.add_argument("slug", nargs="?")
    args = parser.parse_args()
    if args.action == "run":
        dispatch()
        return
    if args.action == "summarize":
        summarize()
        return
    if not args.slug:
        parser.error("An endpoint slug is required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dataset = bench.Dataset(bench.DEFAULT_ROOT)
    (extension if args.action == "extension" else physical)(dataset, args.slug)


if __name__ == "__main__":
    main()
