"""Score and reconcile the equal-budget return-schedule experiment."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from .. import two_site_benchmark as bench
from .. import two_site_return_eval as ev


PRIMARY = (733, 734, 735, 736)
CASES = tuple(ev.Case(b, s, a) for b in PRIMARY for s in ev.SHUFFLE_SEEDS for a in ev.ARMS)
OPPOSITE = "opposite_best_doors"
PANEL_COUNTS = {"validation": (6144, 73728, 852), "extension": (7680, 276480, 3468)}


def json_read(file):
    return json.loads(Path(file).read_text(encoding="utf8"))


def physical_indices(batch):
    """Select actual old-site and subsequent changed-site visits after an eligible receipt."""
    mask = bench.metric_masks(batch, dual=True)["dual_probe"]
    mask &= batch["best"][:, :, 0] != batch["best"][:, :, 1]
    result = []
    for row, tick in zip(*np.nonzero(mask), strict=True):
        here = batch["site"][row, tick]
        later = batch["site"][row, tick + 1:]
        other = np.flatnonzero(later != here)
        if not len(other):
            raise ValueError("No physical return to old site in validation life")
        old = tick + 1 + int(other[0])
        revisits = np.flatnonzero(batch["site"][row, old + 1:] == here)
        new = old + 1 + int(revisits[0]) if len(revisits) else None
        result.append((int(row), int(old - tick), int(old), int(new) if new is not None else None))
    return result


@torch.inference_mode()
def actual_returns(dataset, case, model, head, sha):
    groups = {"immediate": Counter(), "delayed": Counter()}
    gaps = Counter()
    for batch in dataset.batches("validation", 128):
        indices = physical_indices(batch)
        if not indices:
            continue
        # Preserve the benchmark's complete original batch and its pre-receipt action history.
        paid = bench.run_lives(model, head, batch).paid.numpy() > 0
        for row, gap, old, new in indices:
            gaps[gap] += 1
            cell = groups["immediate" if gap == 1 else "delayed"]
            cell["old_visits"] += 1
            cell["old_hits"] += int(paid[row, old])
            if new is not None:
                cell["old_then_new_pairs"] += 1
                cell["subsequent_new_hits"] += int(paid[row, new])
                cell["both_actual_hits"] += int(paid[row, old] and paid[row, new])
    if dict(gaps) != {1: 600, 2: 236, 3: 16}:
        raise ValueError("Unexpected physical return lags in the unchanged validation set")
    if any(cell["old_visits"] != cell["old_then_new_pairs"] for cell in groups.values()):
        raise ValueError("Expected another changed-site visit after each old-site return")
    return dict(case=case.name, sha256=sha, split="validation", manifest_sha256=dataset.manifest_sha256,
                gaps=dict(gaps), groups=groups)


def score_physical(case):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dataset = bench.Dataset(bench.DEFAULT_ROOT)
    path, provenance = ev.checkpoint_provenance(case, ev.DATA)
    output = ev.EVIDENCE / "physical" / f"{case.name}.json"
    if output.exists():
        if json_read(output)["sha256"] != provenance["sha256"]:
            raise ValueError(f"Physical-return scores no longer match {case.name}")
        return
    model, head, birth = bench.load_checkpoint(path, dataset)
    if birth != case.birth:
        raise ValueError("Checkpoint birth differs")
    ev.write_json(output, actual_returns(dataset, case, model, head, provenance["sha256"]))


def score_extension(case):
    dataset = bench.Dataset(bench.DEFAULT_ROOT)
    path, source = ev.checkpoint_provenance(case, ev.DATA)
    file = ev.EVIDENCE / "extension" / f"{case.name}.json"
    if file.exists():
        report = json_read(file)
    else:
        model, head, birth = bench.load_checkpoint(path, dataset)
        if birth != case.birth:
            raise ValueError("Extension birth differs")
        report = bench.evaluate(dataset, "extension", model, head, batch_size=128, dual_probe=True)
        report["checkpoint"] = source
    if (report["checkpoint"]["sha256"] != source["sha256"] or report["manifest_sha256"] != dataset.manifest_sha256
            or report["split"] != "extension"):
        raise ValueError("Extension score provenance differs")
    scores(report)
    if not file.exists():
        ev.write_json(file, report)


def score_ready():
    """Start extension scoring as checkpoints are published; increase slots once training ends."""
    pending = list(CASES)
    active = {}
    completed = []
    logs = ev.DATA / "extension-logs"
    logs.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 7200
    try:
        while pending or active:
            for name, (proc, out) in list(active.items()):
                if proc.poll() is not None:
                    out.write(f"Completed attempt with exit code {proc.returncode}.\n")
                    out.close()
                    del active[name]
                    if proc.returncode:
                        raise RuntimeError(f"Extension or physical scoring failed: {name}; see {logs}")
                    completed.append(name)
            trained = len(list(ev.DATA.glob("*/run.json")))
            capacity = 3 if trained < 18 else (6 if trained < 24 else 9)
            for case in pending.copy():
                if len(active) >= capacity:
                    break
                if not (ev.DATA / case.name / "run.json").is_file():
                    continue
                out = (logs / f"{case.name}.log").open("a", encoding="utf8")
                out.write(f"Starting frozen evaluation of {case.name}.\n")
                out.flush()
                cmd = [sys.executable, "-u", "-m", __spec__.name, "score-case", case.name]
                active[case.name] = (subprocess.Popen(cmd, cwd=ev.ROOT, stdout=out, stderr=subprocess.STDOUT), out)
                pending.remove(case)
            if time.monotonic() > deadline:
                raise TimeoutError(f"No complete evaluation for {[c.name for c in pending]}")
            if active or pending:
                time.sleep(3)
    finally:
        for proc, out in active.values():
            proc.wait()
            out.close()
    print(f"Completed {len(completed)} registered warm-start endpoints.")


def scores(report):
    all_visits = report["overall"]["all"]
    dual = report["dual_probe"]["true_map_agreement"][OPPOSITE]
    expected_counts = PANEL_COUNTS[report["split"]]
    if (all_visits["lives"], all_visits["visits"], dual["snapshots"]) != expected_counts:
        raise ValueError("Unexpected denominator on the original held-out panel")
    result = dict(all_actual=all_visits["actual"], successes=all_visits["successes"], visits=all_visits["visits"],
                new=dual["new_site_expected"], old=dual["old_site_expected"], both=dual["both_sites_expected"],
                misleading_return=report["overall"]["misleading_conflict_return"]["expected"],
                actual_old_return=report["overall"]["old_site_retention"]["actual"],
                actual_new_revisit=report["overall"]["post_reversal_acquisition"]["actual"])
    if report["split"] == "extension":
        for scene, window in (("horizon_48", "16"), ("long_wait_48", "48")):
            cell = report["scenarios"][f"{scene}_repeated_persistent_conflict"]["misleading_conflict_return"]
            if cell["visits"] != 1922:
                raise ValueError("Unpaired persistent-conflict return panels")
            result[f"persistent_conflict_window_{window}"] = cell["expected"]
    return result


def verify_training(directory, birth, seed, arm, start_report):
    report = json_read(directory / "run.json")
    tr = report["training"]
    if (report["birth"], tr["seed"], tr["arm"], tr["updates"], tr["visits"], tr["lives"], tr["body_ticks"]) != (
            birth, seed, arm, 384, 589824, 49152, 21823488):
        raise ValueError(f"Wrong training budget or case at {directory}")
    if report["manifest_sha256"] != ev.MANIFEST_SHA256 or tr["trainable_parameters"] != 526:
        raise ValueError("Changed dataset or model size")
    init = report["warm_start"]
    start = start_report["checkpoint"]
    if init["initialization"] == bench.WARM_START:
        if init["sha256"] != start["sha256"]:
            raise ValueError("Warm-start hash mismatch")
    elif init["initial_head_sha256"] != start["initial_head_sha256"] or init["sha256"] != start["inherited_source_sha256"]:
        raise ValueError("Fresh initialization hash mismatch")
    expected_counts = (0, 0) if arm == "native" else (14320, 28640)
    if (tr["changed_lives"], tr["changed_visits"]) != expected_counts:
        raise ValueError("Unexpected number of altered training lives or visit slots")
    if (tr["native_sites_sha256"] == tr["effective_sites_sha256"]) != (arm == "native"):
        raise ValueError("Unexpected physical training schedule")
    sha = bench.fit.digest(directory / "final.pt")
    if report["checkpoints"]["final.pt"]["sha256"] != sha:
        raise ValueError(f"Endpoint checkpoint hash mismatch at {directory}")
    return sha, init, tr


def paired_rows(birth, seed, fresh, include_extension):
    base = ev.EVIDENCE / "fresh" if fresh else ev.EVIDENCE / "validation"
    start = json_read(base / (f"validation-{birth}-start.json" if fresh else f"{birth}-start.json"))
    outcome = dict(birth=birth, seed=seed, start=scores(start), arms={})
    records = []
    for arm in ev.ARMS:
        case = ev.Case(birth, seed, arm)
        directory = ev.DATA / "fresh" / f"{birth}-{arm}" if fresh else ev.DATA / case.name
        sha, init, training = verify_training(directory, birth, seed, arm, start)
        validation = json_read(base / (f"validation-{birth}-{arm}.json" if fresh else f"{case.name}.json"))
        if validation["checkpoint"]["sha256"] != sha or validation["manifest_sha256"] != ev.MANIFEST_SHA256:
            raise ValueError("Validation used different data or weights")
        cell = dict(checkpoint_sha256=sha, validation=scores(validation))
        if include_extension:
            xfile = base / f"extension-{birth}-{arm}.json" if fresh else ev.EVIDENCE / "extension" / f"{case.name}.json"
            extension = json_read(xfile)
            if extension["checkpoint"]["sha256"] != sha or extension["manifest_sha256"] != ev.MANIFEST_SHA256:
                raise ValueError("Extension used different data or weights")
            cell["extension"] = scores(extension)
            if not fresh:
                physical = json_read(ev.EVIDENCE / "physical" / f"{case.name}.json")
                if physical["sha256"] != sha or physical["gaps"] != {"1": 600, "2": 236, "3": 16}:
                    raise ValueError("Mismatch in physical return assessment")
                cell["physical"] = physical["groups"]
        outcome["arms"][arm] = cell
        records.append((init, training))
    lo, hi = records
    shared = ("ordered_case_ids_sha256", "native_sites_sha256", "lives_by_scenario", "lr", "exploration")
    if lo[0] != hi[0] or any(lo[1][key] != hi[1][key] for key in shared):
        raise ValueError(f"Paired arms differ in source weights, training cases or optimizer recipe at {birth}/{seed}")
    return outcome


def aggregate(rows, split):
    results = {}
    for arm in ev.ARMS:
        values = np.array([r["arms"][arm][split]["both"] for r in rows])
        qualified = [r["birth"] for r, v in zip(rows, values, strict=True) if v > .5]
        births = {r["birth"] for r in rows}
        results[arm] = dict(mean=float(values.mean()), median=float(np.median(values)),
            above_half=int((values > .5).sum()), paths=len(rows), all_orders_above_half=sum(
                qualified.count(b) == sum(r["birth"] == b for r in rows) for b in births),
            births=len(births))
        if split == "validation":
            below_start = [r for r in rows if r["start"]["both"] <= .5]
            results[arm].update(below_start_paths=len(below_start),
                                newly_above_half=sum(r["arms"][arm][split]["both"] > .5 for r in below_start))
    gaps = {key: [r["arms"]["immediate"][split][key] - r["arms"]["native"][split][key] for r in rows]
            for key in ("both", "new", "old", "all_actual", "misleading_return", "actual_old_return", "actual_new_revisit")}
    birth_effects = {str(b): float(np.mean([v for r, v in zip(rows, gaps["both"]) if r["birth"] == b]))
                     for b in sorted({r["birth"] for r in rows})}
    return dict(arms=results, paired_mean={k: float(np.mean(v)) for k, v in gaps.items()},
                paired_both_differences=gaps["both"], paired_both_by_birth=birth_effects)


def summarize():
    from .. import two_site_return_fresh as fresh
    primary = [paired_rows(b,s,False,True) for b in PRIMARY for s in ev.SHUFFLE_SEEDS]
    familiar = [paired_rows(b,s,False,False) for b in (731,732) for s in ev.SHUFFLE_SEEDS]
    cold = [paired_rows(b, fresh.SEED, True, False) for b in fresh.BIRTHS]
    selected = [r["birth"] for r in cold if r["start"]["both"] <= .5 and any(
        cell["validation"]["both"] > .5 for cell in r["arms"].values())]
    def extend_both(task):
        b, a = task
        cmd = [sys.executable, "-m", "experiments.pulse_game.two_site_return_fresh", "evaluate",
               "--birth", str(b), "--arm", a, "--split", "extension"]
        subprocess.run(cmd, cwd=ev.ROOT, check=True)

    if selected:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(extend_both, ((b, a) for b in selected for a in ev.ARMS)))
        cold = [paired_rows(r["birth"], fresh.SEED, True, True) if r["birth"] in selected else r for r in cold]
    result = dict(plan_sha256=bench.fit.digest(ev.EVIDENCE / "plan.md"),
                  schedule_sha256=bench.fit.digest(ev.EVIDENCE / "schedule.json"),
                  return_lags_sha256=bench.fit.digest(ev.EVIDENCE / "return-lags.json"),
                  manifest_sha256=ev.MANIFEST_SHA256,
                  primary=primary, familiar=familiar, fresh=cold, fresh_extension_births=selected,
                  primary_validation=aggregate(primary, "validation"), primary_extension=aggregate(primary, "extension"),
                  familiar_validation=aggregate(familiar, "validation"), fresh_validation=aggregate(cold, "validation"))
    ev.write_json(ev.EVIDENCE / "summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score-ready", "score-case", "physical", "summarize"))
    parser.add_argument("case", choices=[c.name for c in ev.CASES.values() if c.arm is not None], nargs="?")
    args = parser.parse_args()
    if args.action == "score-ready":
        score_ready()
        return
    if args.action == "summarize":
        summarize()
        return
    if not args.case:
        parser.error("Specify the endpoint case")
    case = ev.CASES[args.case]
    score_physical(case)
    if args.action == "score-case":
        score_extension(case)
        print(f"{case.name}: physical and extension scores verified", flush=True)


if __name__ == "__main__":
    main()
