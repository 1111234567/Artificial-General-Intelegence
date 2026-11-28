"""Score frozen two-site pair-credit endpoints on the original held-out panels."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_pair_reward as reward
from . import two_site_return_eval as legacy
from . import two_site_return_fresh as fresh
from . import two_site_return_train as original


ROOT = legacy.ROOT
DATA = ROOT / "data" / "two-site-pair-credit-v1"
EVIDENCE = ROOT / "docs" / "evidence" / "two-site-pair-credit-v1"
SEEDS = original.SEEDS
OBJECTIVES = reward.OBJECTIVES
GROUPS = (("warm", 731, SEEDS[0]),
          *(("warm", birth, seed) for birth, seed in product((732, 736), SEEDS)),
          *(("fresh", birth, seed) for birth, seed in product(fresh.BIRTHS, SEEDS)))
STARTS = tuple(dict.fromkeys((cohort, birth) for cohort, birth, _ in GROUPS))
PANEL_COUNTS = {"validation": legacy.PANEL_COUNTS, "extension": (7680, 276480, 3468)}


@dataclass(frozen=True)
class Case:
    cohort: str
    birth: int
    seed: int
    objective: str

    @property
    def slug(self):
        return f"{self.cohort}-{self.birth}-{self.seed}-{self.objective}"

    @property
    def reused(self):
        return self.objective == "per_visit" and (self.cohort == "warm" or self.seed == fresh.SEED)


CASES = {case.slug: case for case in (Case(*group, objective) for group in GROUPS for objective in OBJECTIVES)}


def display_path(path):
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def resolve_source(case, data=DATA):
    """Locate the immutable final checkpoint, including legacy native controls."""
    if case.reused and case.cohort == "warm":
        directory = legacy.DATA / f"{case.birth}-{case.seed}-native"
    elif case.reused:
        directory = fresh.DATA / f"{case.birth}-native"
    else:
        directory = data / case.slug
    return directory / "final.pt"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_start(case):
    """Reconstruct the registered frozen pre-training state for either cohort."""
    if case.cohort == "warm":
        model, head, source_sha = bench.fit.load_final(case.birth, bench.WARM_START)
        initialization = bench.WARM_START
        details = {}
        legacy_provenance = dict(kind=initialization, birth=case.birth, sha256=source_sha)
    elif case.cohort == "fresh":
        model, head, details = fresh.initialize(case.birth)
        source_sha = details["inherited_source_sha256"]
        initialization = fresh.INITIALIZATION
        legacy_provenance = dict(birth=case.birth, arm="start", kind=initialization, **details,
                                 sha256=details["initial_head_sha256"])
    else:
        raise ValueError(f"Unknown cohort: {case.cohort}")
    initial = dict(kind=bench.WARM_START, initialization=initialization, sha256=source_sha,
                   frozen_body_sha256=bench.fit.state_digest(model.state_dict()),
                   frozen_inherited_sha256=bench.fit.state_digest(head.inherited.state_dict()),
                   initial_head_sha256=bench.fit.state_digest(head.state_dict()))
    return model, head, dict(cohort=case.cohort, birth=case.birth, warm_start=initial,
                             fresh_initialization=details, legacy_provenance=legacy_provenance)


def _legacy_score_path(case, *, start=False):
    if case.cohort == "fresh":
        arm = "start" if start else "native"
        return fresh.EVIDENCE / f"validation-{case.birth}-{arm}.json"
    name = f"{case.birth}-start" if start else f"{case.birth}-{case.seed}-native"
    return legacy.EVIDENCE / "validation" / f"{name}.json"


def verify_panel(report, split):
    overall = report["overall"]["all"]
    opposite = report["dual_probe"]["true_map_agreement"]["opposite_best_doors"]
    observed = overall["lives"], overall["visits"], opposite["snapshots"]
    if (report["format"] != bench.REPORT_FORMAT or report["manifest_sha256"] != legacy.MANIFEST_SHA256
            or report["split"] != split or observed != PANEL_COUNTS[split]):
        raise ValueError(f"Unexpected {split} evidence panel: {observed}")


def _legacy_score(path, expected_checkpoint):
    payload = path.read_bytes()
    report = json.loads(payload)
    verify_panel(report, "validation")
    if report["checkpoint"] != expected_checkpoint:
        raise ValueError(f"Legacy validation checkpoint provenance differs: {path}")
    return report, dict(path=display_path(path), sha256=sha256(payload).hexdigest())


def start_report(case, start=None):
    """Verify and reuse the original pre-training benchmark score."""
    if start is None:
        _, _, start = load_start(case)
    path = _legacy_score_path(case, start=True)
    report, source = _legacy_score(path, start["legacy_provenance"])
    report["checkpoint"] = dict(cohort=case.cohort, birth=case.birth, stage="start",
                                warm_start=start["warm_start"], fresh_initialization=start["fresh_initialization"],
                                original_validation=source)
    return report


@lru_cache(maxsize=4)
def _train_stream(root, seed):
    """Hash the registered order independently of any training receipts."""
    dataset = bench.Dataset(root)
    legacy.ensure_manifest(dataset)
    plan = _pair_plan(root)
    cases, sites, pairs = sha256(), sha256(), sha256()
    scenarios, body_ticks = Counter(), 0
    for batch in dataset.batches("train", original.BATCH_SIZE, shuffle_seed=seed):
        cases.update(np.asarray(batch["case_id"], dtype="<u8").tobytes())
        sites.update(batch["site"].tobytes())
        pairs.update(np.column_stack(plan.indices(batch)).astype("<i8").tobytes())
        scenarios[batch["scenario"]] += len(batch["case_id"])
        body_ticks += batch["site"].size * (bench.PRE_TICKS + 6 + batch["window"])
    stream = dict(ordered_case_ids_sha256=cases.hexdigest(), native_sites_sha256=sites.hexdigest(),
                  effective_sites_sha256=sites.hexdigest(), lives_by_scenario=dict(scenarios), body_ticks=body_ticks)
    return stream, dict(pair_plan_sha256=plan.sha256, ordered_pair_indices_sha256=pairs.hexdigest())


@lru_cache(maxsize=2)
def _pair_plan(root):
    return reward.PairPlan(bench.Dataset(root))


def _verify_saved(path, endpoint, dataset, case, initial):
    file_sha = bench.fit.digest(path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model, head, birth = bench.load_checkpoint(path, dataset)
    head_sha = bench.fit.state_digest(head.state_dict())
    observed = dict(sha256=file_sha, head_sha256=head_sha, updates=saved["training"]["updates"])
    if (birth != case.birth or endpoint != observed or saved["warm_start"] != initial
            or saved["head_sha256"] != head_sha):
        raise ValueError(f"Checkpoint weights or provenance differ: {path}")
    return model, head, saved, observed


def load_case(dataset, case, data=DATA):
    """Load a frozen endpoint after independently checking its start, order and counts."""
    legacy.ensure_manifest(dataset)
    source = resolve_source(case, data)
    run_path = source.with_name("run.json")
    run = read_json(run_path)
    _, birth_head, start = load_start(case)
    initial = start["warm_start"]
    recorded_start = initial
    if not case.reused:
        recorded_start = dict(initial, source_path=display_path(bench.fit.path(case.birth, bench.WARM_START)))
        if case.cohort == "fresh":
            recorded_start.update({key: start["fresh_initialization"][key]
                                   for key in ("head_seed", "trainable_at_birth_sha256")})
    trainable = sum(p.numel() for name, p in birth_head.named_parameters() if not name.startswith("inherited."))
    stream, pairs = _train_stream(dataset.root.resolve(), case.seed)
    training = dict(split="train", requested_epochs=1, batch_size=original.BATCH_SIZE, seed=case.seed,
                    arm="native", lr=original.LR, exploration=original.EXPLORATION,
                    updates=original.STEPS, lives=original.LIVES, visits=original.ACTIONS,
                    changed_lives=0, changed_visits=0, changed_lives_by_scenario={}, trainable_parameters=trainable,
                    **stream)
    if not case.reused:
        training.update(objective=case.objective, **pairs)
    expected = dict(format=bench.CHECKPOINT_FORMAT, manifest_sha256=dataset.manifest_sha256,
                    birth=case.birth, warm_start=recorded_start)
    if not case.reused:
        expected.update(cohort=case.cohort, objective=case.objective,
                        implementation_sha256=run["implementation_sha256"])
    if (any(run[key] != value for key, value in expected.items())
            or any(run["training"][key] != value for key, value in training.items())
            or (run["torch_threads"], run["torch_interop_threads"]) != (1, 1)):
        raise ValueError(f"Training order, budget or start provenance differs: {run_path}")

    checkpoints = run["checkpoints"]
    _, _, initial_saved, initial_checkpoint = _verify_saved(source.with_name("initial.pt"),
                                                            checkpoints["initial.pt"], dataset, case, recorded_start)
    if (initial_checkpoint["head_sha256"] != initial["initial_head_sha256"] or initial_checkpoint["updates"] != 0
            or any(initial_saved[key] != value for key, value in expected.items())
            or initial_saved["training"]["seed"] != case.seed or initial_saved["training"]["arm"] != "native"):
        raise ValueError(f"Initial checkpoint differs from the registered weights: {source.parent}")
    model, head, saved, final_checkpoint = _verify_saved(source, checkpoints["final.pt"], dataset, case, recorded_start)
    if (saved["training"] != run["training"] or saved["head_sha256"] != run["head_sha256"]
            or any(saved[key] != value for key, value in expected.items())):
        raise ValueError(f"Final checkpoint differs from the training receipt: {source}")

    report, old_start = _legacy_score(_legacy_score_path(case, start=True), start["legacy_provenance"])
    provenance = dict(cohort=case.cohort, birth=case.birth, seed=case.seed, objective=case.objective,
                      kind=bench.CHECKPOINT_FORMAT, path=display_path(source),
                      sha256=final_checkpoint["sha256"], head_sha256=final_checkpoint["head_sha256"],
                      training_run=dict(path=display_path(run_path), sha256=bench.fit.digest(run_path)),
                      training=training, warm_start=initial, fresh_initialization=start["fresh_initialization"],
                      initial_checkpoint=initial_checkpoint, original_start_validation=old_start,
                      start_validation=dict(path=f"validation/{case.cohort}-{case.birth}-start.json",
                                            overall_expected=report["overall"]["all"]["expected"],
                                            both_sites_expected=report["dual_probe"]["true_map_agreement"]
                                                                 ["opposite_best_doors"]["both_sites_expected"]))
    return model, head, provenance


def _legacy_endpoint(case, provenance):
    if case.cohort == "warm":
        checkpoint = dict(kind=bench.CHECKPOINT_FORMAT, birth=case.birth, seed=case.seed, arm="native",
                          sha256=provenance["sha256"], head_sha256=provenance["head_sha256"],
                          warm_start_sha256=provenance["warm_start"]["sha256"])
    else:
        checkpoint = dict(kind=fresh.INITIALIZATION, birth=case.birth, arm="native", sha256=provenance["sha256"],
                          **provenance["fresh_initialization"])
    return _legacy_score(_legacy_score_path(case), checkpoint)


def evaluate_case(dataset, case, split="validation", *, data=DATA):
    """Evaluate the original benchmark, or reuse its verified legacy validation score."""
    model, head, provenance = load_case(dataset, case, data)
    return _evaluate_loaded(dataset, case, split, model, head, provenance)


def _evaluate_loaded(dataset, case, split, model, head, provenance):
    if case.reused and split == "validation":
        report, original_validation = _legacy_endpoint(case, provenance)
        provenance = dict(provenance, original_validation=original_validation)
    else:
        report = bench.evaluate(dataset, split, model, head, batch_size=legacy.BATCH_SIZE, dual_probe=True)
    report["checkpoint"] = provenance
    verify_panel(report, split)
    return report


def _publish(path, report):
    try:
        legacy.write_json(path, report)
    except FileExistsError:
        if read_json(path) != report:
            raise ValueError(f"Existing evaluation differs: {path}")


def score(dataset, case, split="validation", *, data=DATA, evidence=EVIDENCE):
    """Publish one score, preserving and verifying existing frozen evidence."""
    destination = evidence / split / f"{case.slug}.json"
    model, head, provenance = load_case(dataset, case, data)
    if split == "validation":
        start_path = evidence / provenance["start_validation"]["path"]
        _publish(start_path, start_report(case))
        provenance["start_validation"]["sha256"] = bench.fit.digest(start_path)
    if destination.exists():
        report = read_json(destination)
        verify_panel(report, split)
        if case.reused and split == "validation":
            expected = _evaluate_loaded(dataset, case, split, model, head, provenance)
            if report != expected:
                raise ValueError(f"Reused score differs from the audited original: {destination}")
        elif report["checkpoint"] != provenance:
            raise ValueError(f"Checkpoint provenance changed: {destination}")
    else:
        _publish(destination, _evaluate_loaded(dataset, case, split, model, head, provenance))
    return destination


def _single_thread():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _worker(root, slug, data, evidence):
    return score(bench.Dataset(root), CASES[slug], data=data, evidence=evidence)


def _replay_start(root, cohort, birth):
    dataset = bench.Dataset(root)
    legacy.ensure_manifest(dataset)
    case = Case(cohort, birth, SEEDS[0], "per_visit")
    model, head, start = load_start(case)
    expected = start_report(case, start)
    provenance = expected.pop("checkpoint")
    observed = bench.evaluate(dataset, "validation", model, head, batch_size=legacy.BATCH_SIZE, dual_probe=True)
    verify_panel(observed, "validation")
    if observed != expected:
        raise ValueError(f"Pre-training replay differs from original validation: {cohort}-{birth}")
    score_bytes = json.dumps(observed, sort_keys=True, allow_nan=False).encode("utf-8")
    return dict(**provenance, validation_metrics_sha256=sha256(score_bytes).hexdigest())


def audit_starts(root, evidence, workers):
    """Replay each distinct pre-training head to check exact benchmark score equality."""
    with ProcessPoolExecutor(max_workers=workers, initializer=_single_thread) as executor:
        jobs = [executor.submit(_replay_start, root, cohort, birth) for cohort, birth in STARTS]
        starts = [job.result() for job in jobs]
    destination = evidence / "start-validation-audit.json"
    _publish(destination, dict(manifest_sha256=legacy.MANIFEST_SHA256, split="validation", batch_size=legacy.BATCH_SIZE,
                               dual_probe=True, every_metric_matches_original=True, starts=starts))
    return destination


def watch(root, data, evidence, workers):
    """Evaluate each validation endpoint once its complete training receipt is published."""
    pending, active, failures = dict(CASES), {}, []
    with ProcessPoolExecutor(max_workers=workers, initializer=_single_thread) as executor:
        while pending or active:
            for slug, case in list(pending.items()):
                if len(active) >= workers:
                    break
                source = resolve_source(case, data)
                if source.exists() and source.with_name("run.json").exists():
                    active[executor.submit(_worker, root, slug, data, evidence)] = slug
                    del pending[slug]
            if not active:
                time.sleep(3)
                continue
            completed, _ = wait(active, timeout=3, return_when=FIRST_COMPLETED)
            for result in completed:
                slug = active.pop(result)
                if result.exception() is None:
                    print(f"{slug}: {result.result()}", flush=True)
                else:
                    failures.append(slug)
                    print(f"{slug}: {result.exception()}", flush=True)
    if failures:
        raise RuntimeError(f"Validation failed for: {', '.join(failures)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("score", help="Score completed cases")
    single.add_argument("cases", nargs="+", choices=CASES)
    single.add_argument("--split", default="validation", choices=PANEL_COUNTS)
    monitor = commands.add_parser("watch", help="Score all endpoints as training finishes")
    start = commands.add_parser("audit-starts", help="Replay original scores of the distinct pre-training heads")
    for command in (monitor, start):
        command.add_argument("--workers", default=3, type=int, choices=(1, 2, 3, 4))
    args = parser.parse_args(argv)
    if args.command == "watch":
        watch(args.root, args.data, args.evidence, args.workers)
        return
    if args.command == "audit-starts":
        print(audit_starts(args.root, args.evidence, args.workers), flush=True)
        return
    _single_thread()
    dataset = bench.Dataset(args.root)
    for slug in args.cases:
        print(score(dataset, CASES[slug], args.split, data=args.data, evidence=args.evidence), flush=True)


if __name__ == "__main__":
    main()
