"""Compare matched return-training endpoints on shared validation snapshots."""

import argparse
import json
from pathlib import Path
from time import sleep

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_order_probe as probe
from . import two_site_return_eval as evaluation
from . import two_site_return_fresh as fresh


OUTPUT = evaluation.EVIDENCE / "paired-validation.json"
PANEL_SHA256 = "3b01a0c9d373783590832cbb105aa1c74cfae38d9adb0ef815a08eecb6888ccd"
PANEL_COUNTS = (852, 852, 213)
BOOTSTRAP_SEED, DRAWS = 37927819, 10_000
COLUMNS = ("new_site_expected", "old_site_expected", "both_sites_expected")
METRIC = COLUMNS[-1]
COHORTS = {bench.WARM_START: evaluation.SHUFFLE_SEEDS, fresh.INITIALIZATION: (fresh.SEED,)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def paths(initialization, birth, seed, arm):
    if initialization == fresh.INITIALIZATION:
        return fresh.DATA / f"{birth}-{arm}", fresh.EVIDENCE / f"validation-{birth}-{arm}.json"
    case = evaluation.Case(birth, seed, arm)
    return evaluation.DATA / case.name, evaluation.EVIDENCE / "validation" / f"{case.name}.json"


def fresh_provenance(directory, birth, seed, arm):
    path = directory / "final.pt"
    run = read_json(directory / "run.json")
    training, warm_start = run["training"], run["warm_start"]
    endpoint = run["checkpoints"][path.name]
    counts = (training["updates"], training["lives"], training["visits"])
    model, head, start = fresh.initialize(birth)
    sha = bench.fit.digest(path)
    if (run["format"] != bench.CHECKPOINT_FORMAT or run["manifest_sha256"] != evaluation.MANIFEST_SHA256
            or run["birth"] != birth or training["seed"] != seed or training["arm"] != arm
            or training["split"] != "train" or counts != evaluation.TRAINING_COUNTS
            or warm_start["initialization"] != fresh.INITIALIZATION
            or warm_start["initial_head_sha256"] != start["initial_head_sha256"]
            or warm_start["sha256"] != start["inherited_source_sha256"]
            or warm_start["frozen_body_sha256"] != bench.fit.state_digest(model.state_dict())
            or warm_start["frozen_inherited_sha256"] != bench.fit.state_digest(head.inherited.state_dict())
            or endpoint["head_sha256"] != run["head_sha256"] or endpoint["sha256"] != sha
            or endpoint["updates"] != training["updates"]):
        raise ValueError(f"Fresh endpoint provenance differs: {directory}")
    return dict(birth=birth, arm=arm, kind=fresh.INITIALIZATION, **start, sha256=sha), endpoint["head_sha256"]


def score_endpoint(dataset, panel, job):
    initialization, birth, seed, arm = job
    directory, official_path = paths(*job)
    if initialization == fresh.INITIALIZATION:
        provenance, head_sha = fresh_provenance(directory, birth, seed, arm)
        path = directory / "final.pt"
    else:
        path, provenance = evaluation.checkpoint_provenance(evaluation.Case(birth, seed, arm), evaluation.DATA)
        head_sha = provenance["head_sha256"]
    official = read_json(official_path)
    evaluation.verify_report(official, provenance)
    model, head, loaded_birth = bench.load_checkpoint(path, dataset)
    if loaded_birth != birth or bench.fit.state_digest(head.state_dict()) != head_sha:
        raise ValueError(f"Loaded state differs from the endpoint: {path}")

    result = probe.score_panel(model, head, panel, probe=bench.probe_sites, columns=COLUMNS, keep_snapshots=True)
    recorded = official["dual_probe"]["true_map_agreement"]["opposite_best_doors"]
    score_keys = ("snapshots", "lives", "families")
    errors = {key: abs(result[key] - recorded[key]) for key in COLUMNS}
    if (tuple(result[key] for key in score_keys) != PANEL_COUNTS
            or tuple(recorded[key] for key in score_keys) != PANEL_COUNTS or max(errors.values()) > 1e-6):
        raise ValueError(f"Replay disagrees with official endpoint probabilities: {path}, {errors}")
    scores = result["snapshot_scores"][:, COLUMNS.index(METRIC)].astype(np.float64)
    if not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError(f"Replay contains a score outside [0, 1]: {path}")
    reference = dict(checkpoint_sha256=provenance["sha256"], head_sha256=head_sha,
                     official_report=official_path.relative_to(evaluation.ROOT).as_posix(),
                     official_report_sha256=bench.fit.digest(official_path),
                     official_probabilities={key: recorded[key] for key in COLUMNS},
                     maximum_absolute_probability_error=max(errors.values()))
    return result["snapshot_ids"], result["snapshot_scenarios"], scores, reference


def score_available(dataset, panel, *, wait):
    jobs = [(initialization, birth, seed, arm) for initialization, seeds in COHORTS.items()
            for birth in fresh.BIRTHS for seed in seeds for arm in evaluation.ARMS]
    results = {}
    while jobs:
        ready = []
        for job in jobs:
            directory, official_path = paths(*job)
            if (directory / "run.json").is_file() and official_path.is_file():
                ready.append(job)
            elif not wait:
                raise FileNotFoundError(f"Waiting for a training and validation report for {directory}")
        for job in ready:
            results[job] = score_endpoint(dataset, panel, job)
            jobs.remove(job)
            print(f"Verified validation replay {job}", flush=True)
        if not ready:
            sleep(5)
    return results


def paired_report(dataset, *, wait=False):
    evaluation.ensure_manifest(dataset)
    panel = probe.prepare_panel(dataset, batch_size=evaluation.BATCH_SIZE, preserve_batches=True)
    if (panel.sample_sha256 != PANEL_SHA256 or (panel.snapshots, panel.lives, panel.families) != PANEL_COUNTS):
        raise ValueError("Expected the released 852 opposing-door snapshots")
    endpoints = score_available(dataset, panel, wait=wait)
    ids, scenarios, _, _ = next(iter(endpoints.values()))
    families, inverse, counts = np.unique(ids[:, 0], return_inverse=True, return_counts=True)
    if (len(np.unique(ids, axis=0)) != panel.snapshots or len(np.unique(ids[:, 1])) != panel.lives
            or len(families) != panel.families):
        raise ValueError("Invalid validation pairing keys")
    for other_ids, other_scenarios, _, _ in endpoints.values():
        if not np.array_equal(ids, other_ids) or not np.array_equal(scenarios, other_scenarios):
            raise ValueError("Endpoints do not share exactly the same family, case and visit keys")

    # One shared draw of test families preserves pairing across all paths and births.
    samples = np.random.default_rng(BOOTSTRAP_SEED).integers(len(families), size=(DRAWS, len(families)))
    sample_sizes = counts[samples].sum(axis=1)

    def summarize(native, immediate, differences):
        draws = differences[samples].sum(axis=1) / sample_sizes
        return dict(native=float(native), immediate=float(immediate),
                    difference=float(differences.sum() / counts.sum()),
                    conditional_ci95=np.quantile(draws, (0.025, 0.975)).tolist())

    def average(rows):
        native = np.mean([row["native"] for row in rows])
        immediate = np.mean([row["immediate"] for row in rows])
        differences = np.mean([row["family_difference_sums"] for row in rows], axis=0)
        return dict(summarize(native, immediate, differences), family_difference_sums=differences.tolist())

    cohorts = {}
    for initialization, seeds in COHORTS.items():
        births = []
        for birth in fresh.BIRTHS:
            path_rows = []
            for seed in seeds:
                _, _, native, native_ref = endpoints[initialization, birth, seed, "native"]
                _, _, immediate, immediate_ref = endpoints[initialization, birth, seed, "immediate"]
                differences = np.bincount(inverse, weights=immediate - native, minlength=len(families))
                path_rows.append(dict(seed=seed, **summarize(native.mean(), immediate.mean(), differences),
                                      family_difference_sums=differences.tolist(),
                                      provenance=dict(native=native_ref, immediate=immediate_ref)))
            births.append(dict(birth=birth, **average(path_rows), paths=path_rows))
        cohorts[initialization] = dict(four_birth_mean=average(births), by_birth=births)

    return dict(format="pulse-game-two-site-return-paired-validation-v1", split="validation", metric=METRIC,
                manifest_sha256=panel.manifest_sha256, validation_panel_sha256=panel.sample_sha256,
                panel=dict(batch_size=evaluation.BATCH_SIZE, snapshots=panel.snapshots, lives=panel.lives,
                           families=panel.families, pairing_keys=["family_id", "case_id", "visit"],
                           scores_in=[0, 1], family_ids=[str(family) for family in families],
                           snapshots_per_family=counts.tolist()),
                bootstrap=dict(seed=BOOTSTRAP_SEED, draws=DRAWS, unit="family_id", quantiles=[0.025, 0.975],
                               estimand="Immediate minus native. Average paths within each birth and weight the four births equally.",
                               interpretation="Pointwise percentile intervals quantify resampling of the test families and are conditional on these four births, the selected orders and the trained controllers."),
                cohorts=cohorts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--wait", action="store_true", help="Wait for registered training and validation products")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Evidence already exists: {args.output}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = paired_report(bench.Dataset(bench.DEFAULT_ROOT), wait=args.wait)
    evaluation.write_json(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()
