"""Verify archived per-visit controls and score the two bonus policies on frozen validation."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_bonus_train as training
from . import two_site_pair_eval as prior
from . import two_site_pair_train as prior_train
from . import two_site_pair_training_audit as prior_audit
from . import two_site_settled_eval as settled
from .two_site_adam_reference import optimizer_digest
from .reporting import two_site_pair_credit as report


ROOT = prior.ROOT
DATA = ROOT / "data" / "two-site-bonus-v1"
EVIDENCE = ROOT / "docs" / "evidence" / "two-site-bonus-v1"
SPLIT = "validation"
FORMAT = "pulse-game-two-site-bonus-eval-v1"
OBJECTIVES = training.OBJECTIVES
GROUPS = settled.GROUPS
CASES = {condition.name: (settled.slug_for((condition.cohort, condition.birth, condition.seed)), condition.objective)
         for condition in training.conditions()}
MATCHED_TRAINING = tuple(key for key in settled.MATCHED_TRAINING
                         if key not in {"objective", "pair_plan_sha256", "ordered_pair_indices_sha256"})
require = settled.require
source_ref = settled.source_ref


def verify_archived_outcomes(dataset, record, archived_summary):
    official, physical, realized = (record[key] for key in (SPLIT, "physical", "realized"))
    layout, denominators, scenarios = settled.registered_validation_pairs(dataset.root.resolve())
    slug = archived_summary["slug"]
    checkpoint_sha = record["checkpoint"]["sha256"]
    require(all(item["sha256"] == checkpoint_sha and item["case"] == slug
                and item["manifest_sha256"] == dataset.manifest_sha256 for item in (physical, realized)),
            f"Archived reports refer to a different checkpoint: {slug}")
    require(all(physical[key] == layout[key] for key in ("pairing_sha256", "family_ids", "opposite_counts")),
            f"Archived physical families or pairing keys differ: {slug}")
    groups = physical["groups"]
    require({key: value["lives"] for key, value in groups.items()} == denominators,
            f"Archived snapshot counts differ: {slug}")
    outcomes = {key: np.array([group["outcomes"][cell] for cell in settled.OUTCOMES])
                for key, group in groups.items()}
    require(all(np.all(cells >= 0) and settled.outcome_stats(cells) == groups[key]
                for key, cells in outcomes.items())
            and np.array_equal(outcomes["opposite"], outcomes["immediate_opposite"] + outcomes["delayed_opposite"]),
            f"Archived snapshot cells disagree: {slug}")
    expected = official["dual_probe"]["true_map_agreement"][report.KEY]["both_sites_expected"]
    dual, actual = (np.asarray(physical[k]) for k in ("dual_sums", "real_pair_sums"))
    require(dual.shape == actual.shape == (213,) and np.all((dual >= 0) & (dual <= 4))
            and np.all((actual >= 0) & (actual <= 4)) and np.all(actual == np.rint(actual))
            and abs(dual.sum() / denominators["opposite"] - expected) <= 1e-10
            and int(actual.sum()) == outcomes["opposite"][-1],
            f"Archived opposite-door family scores do not reconstruct the official totals: {slug}")
    bins = realized["scenarios"]
    cells = np.asarray([cells for relations in bins.values() for cells in relations.values()])
    total = cells.sum(axis=0)
    visits = official["overall"]["all"]
    require({name: {side: sum(cells) for side, cells in relations.items()}
             for name, relations in bins.items()} == scenarios
            and cells.shape == (8, 4) and np.all(cells >= 0)
            and realized["outcome_order"] == list(settled.OUTCOMES)
            and realized["outcomes"] == total.tolist()
            and realized["pairs"] == visits["lives"] == total.sum() == 6144 and visits["visits"] == 73728
            and realized["successes_all_visits"] == visits["successes"]
            and realized["both_actual"] == total[3] / total.sum(),
            f"Archived whole-panel actual choices do not reconcile to official validation: {slug}")
    require(archived_summary["sha256"] == checkpoint_sha and archived_summary["validation"] == report.compact(official)
            and archived_summary["physical"] == groups and archived_summary["all_lives_pair_counts"] == total.tolist()
            and archived_summary["all_lives_pair_rate"] == realized["both_actual"],
            f"Archived endpoint does not reproduce the prior study summary: {slug}")


@lru_cache(maxsize=2)
def train_orders(root, seed):
    dataset = bench.Dataset(root)
    return prior_audit.order_receipts(dataset, prior._pair_plan(root), seed)


def verify_controls(dataset, evidence=EVIDENCE):
    """Catalog verified frozen per-visit endpoints without a new controller rollout."""
    prior.legacy.ensure_manifest(dataset)
    root = dataset.root.resolve()
    plan = prior._pair_plan(root)
    training_path = prior.EVIDENCE / "training.json"
    training = prior.read_json(training_path)
    require((training["status"], training["manifest_sha256"], training["pair_plan_sha256"], training["conditions"])
            == ("passed", dataset.manifest_sha256, plan.sha256, 39), "Archived training audit disagrees with registry")
    training_runs = {run["name"]: run for run in training["runs"]}
    summary_path = prior.EVIDENCE / "summary.json"
    summary = prior.read_json(summary_path)
    summary_rows = {(row["cohort"], row["birth"], row["seed"]): row for row in summary["rows"]}
    layout, _, _ = settled.registered_validation_pairs(root)
    require(summary_rows.keys() == set(GROUPS.values()) and summary["snapshot_key_sha256"] == layout["pairing_sha256"],
            "Archived summary differs from the registered cases or held-out pair panel")

    groups = {}
    for key, group in GROUPS.items():
        condition = prior_train.Condition(*group, "per_visit")
        case = prior.CASES[condition.name]
        *_, initial = prior_train.start(condition)
        audited = prior_audit.check_condition(dataset, condition, prior.DATA, initial,
                                              train_orders(root, case.seed), plan)
        require(audited == training_runs[case.slug], f"Archived training audit differs: {case.slug}")
        if not case.reused:
            require(audited["implementation_sha256"] == settled.training_hashes(),
                    f"Archived per-visit training implementation differs: {case.slug}")

        model, head, origin = prior.load_case(dataset, case)
        start_path = prior.EVIDENCE / origin["start_validation"]["path"]
        start = prior.read_json(start_path)
        row = summary_rows[group]
        require(start == prior.start_report(case) and row["start"] == report.compact(start),
                f"Archived start report differs: {case.slug}")
        origin["start_validation"]["sha256"] = bench.fit.digest(start_path)
        paths = {kind: prior.EVIDENCE / kind / f"{case.slug}.json" for kind in (SPLIT, "physical", "realized")}
        reports = {kind: prior.read_json(path) for kind, path in paths.items()}
        official = reports[SPLIT]
        prior.verify_panel(official, SPLIT)
        require(official["dual_probe"]["true_map_agreement"]["same_best_door"]["snapshots"] == 852,
                f"Archived same-door panel differs: {case.slug}")
        if case.reused:
            expected = prior._evaluate_loaded(dataset, case, SPLIT, model, head, origin)
            require(official == expected, f"Archived per-visit validation differs from its original: {case.slug}")
        else:
            require(official["checkpoint"] == origin, f"Archived per-visit validation origin differs: {case.slug}")
        record = dict(cohort=case.cohort, birth=case.birth, seed=case.seed, arm=case.objective,
                      objective=case.objective, checkpoint=official["checkpoint"], training=audited["training"],
                      training_audit=audited, start=dict(source=source_ref(start_path), validation=start),
                      sources={kind: source_ref(path) for kind, path in paths.items()}, **reports)
        verify_archived_outcomes(dataset, record, row["arms"]["per_visit"])
        groups[key] = record
    destination = evidence / "controls.json"
    prior._publish(destination, dict(format=FORMAT, manifest_sha256=dataset.manifest_sha256, groups=groups,
                                     snapshot_key_sha256=layout["pairing_sha256"],
                                     prior_summary=source_ref(summary_path), prior_training=source_ref(training_path)))
    return destination


@lru_cache(maxsize=2)
def control_catalog(evidence):
    return prior.read_json(evidence / "controls.json")


@lru_cache(maxsize=1)
def training_hashes():
    return training.implementations()


def check_checkpoint(path, run, step, metadata, start):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    inherited = {name.removeprefix("inherited."): value for name, value in saved["head"].items()
                 if name.startswith("inherited.")}
    hashes = dict(sha256=bench.fit.digest(path), head_sha256=bench.fit.state_digest(saved["head"]),
                  body_sha256=bench.fit.state_digest(saved["body"]), optimizer_sha256=optimizer_digest(saved["optimizer"]),
                  updates=step)
    require(all(saved[k] == v for k, v in metadata.items()) and hashes == run["checkpoints"][path.name]
            and all(saved[key] == hashes[key] for key in ("head_sha256", "body_sha256", "optimizer_sha256"))
            and saved["training"]["updates"] == step and saved["training"]["seed"] == run["training"]["seed"]
            and saved["training"]["objective"] == run["objective"]
            and hashes["body_sha256"] == start["frozen_body_sha256"]
            and bench.fit.state_digest(inherited) == start["frozen_inherited_sha256"],
            f"Frozen bonus checkpoint differs from its recorded identity or state: {path}")
    return saved, dict(path=prior.display_path(path), **hashes)


def bonus_source(dataset, key, objective, data, evidence):
    """Check the frozen endpoint against the physical control and original stream."""
    prior.legacy.ensure_manifest(dataset)
    catalog = control_catalog(evidence)
    require(catalog["manifest_sha256"] == dataset.manifest_sha256 and catalog["format"] == FORMAT,
            "Per-visit catalog identifies a different dataset or evaluation format")
    cohort, birth, seed = GROUPS[key]
    control = catalog["groups"][key]
    case = report.name((cohort, birth, seed), objective)
    path = data / case / "final.pt"
    run_path = path.with_name("run.json")
    run = prior.read_json(run_path)
    condition = training.Condition(cohort, birth, seed, objective)
    _, _, _, empty_adam, start = prior_train.start(condition)
    empty_adam = empty_adam.state_dict()
    initial_optimizer_sha = optimizer_digest(empty_adam)
    metadata = dict(format=bench.CHECKPOINT_FORMAT, cohort=cohort, birth=birth, objective=objective,
                    manifest_sha256=dataset.manifest_sha256, warm_start=start, implementation_sha256=training_hashes(),
                    initial_optimizer_sha256=initial_optimizer_sha)
    root = dataset.root.resolve()
    plan = prior._pair_plan(root)
    _, _, _, _, order = train_orders(root, seed)[prior_train.STEPS]
    ledger = run["training"]
    require(all(run[k] == v for k, v in metadata.items())
            and start == control["training_audit"]["source"]
            and ledger["objective"] == objective and ledger["pair_plan_sha256"] == plan.sha256
            and all(ledger[key] == control["training"][key] for key in MATCHED_TRAINING)
            and all(ledger[key] == value for key, value in order.items())
            and (run["torch_threads"], run["torch_interop_threads"]) == (1, 1),
            f"Matched training recipe, initial state, order or budget differs: {case}")

    initial_saved, initial = check_checkpoint(path.with_name("initial.pt"), run, 0, metadata, start)
    require(initial["head_sha256"] == start["initial_head_sha256"]
            == control["checkpoint"]["initial_checkpoint"]["head_sha256"]
            and initial["optimizer_sha256"] == initial_optimizer_sha
            and all(not initial_saved["training"][key] for key in ("lives", "visits", "body_ticks")),
            f"Bonus initial state or Adam differs: {case}")
    final_saved, final = check_checkpoint(path, run, prior_train.STEPS, metadata, start)
    adam = final_saved["optimizer"]
    require(all(run[key] == value for key, value in training.metadata_only(final_saved).items())
            and adam["param_groups"] == empty_adam["param_groups"]
            and set(adam["state"]) == set(empty_adam["param_groups"][0]["params"])
            and all(int(state["step"].item()) == prior_train.STEPS for state in adam["state"].values()),
            f"Final bonus weights or Adam differ from the training receipt: {case}")
    model, head, restored_birth = bench.load_checkpoint(path, dataset)
    require(restored_birth == birth and bench.fit.state_digest(head.state_dict()) == final["head_sha256"],
            f"Restored bonus controller differs from the verified checkpoint: {case}")
    origin = dict(**final, cohort=cohort, birth=birth, seed=seed, arm=objective, objective=objective,
                  kind=bench.CHECKPOINT_FORMAT, training_run=source_ref(run_path), training=ledger, warm_start=start,
                  initial_checkpoint=initial, per_visit_checkpoint_sha256=control["checkpoint"]["sha256"],
                  implementation_sha256=metadata["implementation_sha256"])
    return model, head, origin, control


def load_case(dataset, group, objective, *, data=DATA, evidence=EVIDENCE):
    """Return the evaluator-ready frozen model, head and endpoint provenance."""
    key = settled.slug_for(group)
    require(key in GROUPS and objective in ("per_visit", *OBJECTIVES), f"Unknown bonus case: {key}, {objective}")
    if objective != "per_visit":
        model, head, origin, _ = bonus_source(dataset, key, objective, data, evidence)
        return model, head, origin
    case = prior.CASES[report.name(GROUPS[key], objective)]
    model, head, checked = prior.load_case(dataset, case)
    origin = control_catalog(evidence)["groups"][key]["checkpoint"]
    require(all(origin[field] == checked[field] for field in ("path", "sha256", "head_sha256", "training_run")),
            f"Frozen per-visit checkpoint changed: {case.slug}")
    return model, head, origin


def conditional_new(cells):
    """Use the old-site actual choice as the condition and new-site success as the outcome."""
    neither, new_only, old_only, both = cells
    return dict(old_wrong=dict(hits=new_only, total=neither + new_only),
                old_correct=dict(hits=both, total=old_only + both))


def natural_return(physical, realized):
    outcomes = {name: [row["outcomes"][cell] for cell in settled.OUTCOMES]
                for name, row in physical["groups"].items()}
    return dict(all_lives=conditional_new(realized["outcomes"]),
                **{name: conditional_new(cells) for name, cells in outcomes.items()})


def score_case(dataset, case, data=DATA, evidence=EVIDENCE):
    key, objective = CASES[case]
    model, head, origin, control = bonus_source(dataset, key, objective, data, evidence)
    destination = evidence / SPLIT / f"{case}.json"
    sources = dict(controls=source_ref(evidence / "controls.json"), evaluator=source_ref(Path(__file__)),
                   benchmark=source_ref(Path(bench.__file__)), replay=source_ref(Path(settled.__file__)),
                   pair_indices=source_ref(Path(report.__file__)))
    if destination.is_file():
        result = prior.read_json(destination)
        require(result["checkpoint"] == result[SPLIT]["checkpoint"] == origin and result["sources"] == sources,
                f"Frozen validation has different provenance: {destination}")
    else:
        validation, physical, realized = settled.evaluate_and_capture(dataset, model, head, case, origin)
        result = dict(format=FORMAT, cohort=origin["cohort"], birth=origin["birth"], seed=origin["seed"],
                      arm=objective, objective=objective, checkpoint=origin, training=origin["training"],
                      start=control["start"], validation=validation, physical=physical, realized=realized,
                      natural_return=natural_return(physical, realized), sources=sources)
    prior.verify_panel(result[SPLIT], SPLIT)
    settled.verify_outcomes(dataset, result)
    require(result["natural_return"] == natural_return(result["physical"], result["realized"])
            and result["physical"]["pairing_sha256"] == control["physical"]["pairing_sha256"]
            and result["validation"]["dual_probe"]["true_map_agreement"]["same_best_door"]["snapshots"] == 852,
            f"Bonus validation differs from the frozen pair panel: {case}")
    prior._publish(destination, result)
    return destination


def worker(root, case, data, evidence):
    return score_case(bench.Dataset(root), case, data, evidence)


def watch(root, data, evidence, workers, wait_seconds):
    pending, active, failures = list(CASES), {}, []
    deadline = monotonic() + wait_seconds
    with ProcessPoolExecutor(max_workers=workers, initializer=prior._single_thread) as pool:
        while pending or active:
            ready = [case for case in pending if (data / case / "final.pt").is_file()
                     and (data / case / "run.json").is_file()]
            for case in ready[:workers - len(active)]:
                pending.remove(case)
                active[pool.submit(worker, root, case, data, evidence)] = case
            if active:
                finished, _ = wait(active, timeout=5, return_when=FIRST_COMPLETED)
                for job in finished:
                    case = active.pop(job)
                    try:
                        print(f"{case}: {job.result()}", flush=True)
                    except Exception as error:
                        failures.append(case)
                        print(f"{case}: {error}", flush=True)
            elif pending:
                if monotonic() >= deadline:
                    raise TimeoutError(f"Missing bonus receipts after the wait: {', '.join(pending)}")
                sleep(5)
    if failures:
        raise RuntimeError(f"Validation failed for: {', '.join(failures)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("controls", help="Verify the thirteen archived per-visit endpoints")
    selected = commands.add_parser("score", help="Verify and score completed bonus cases")
    selected.add_argument("cases", nargs="+", choices=CASES)
    monitor = commands.add_parser("watch", help="Score the bonus endpoints as training receipts are published")
    monitor.add_argument("--workers", type=int, default=4, choices=(1, 2, 3, 4))
    monitor.add_argument("--wait-seconds", type=int, default=7200)
    args = parser.parse_args(argv)
    if args.command == "watch":
        watch(args.root, args.data, args.evidence, args.workers, args.wait_seconds)
        return
    prior._single_thread()
    dataset = bench.Dataset(args.root)
    if args.command == "controls":
        print(verify_controls(dataset, args.evidence), flush=True)
        return
    for case in args.cases:
        print(score_case(dataset, case, args.data, args.evidence), flush=True)


if __name__ == "__main__":
    main()
