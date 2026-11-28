"""Score the registered two-site return study on the original held-out lives."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from . import two_site_benchmark as bench


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "two-site-return-v1"
EVIDENCE = ROOT / "docs" / "evidence" / "two-site-return-v1"
MANIFEST_SHA256 = "a111125df413659997d747f9512bde081c08302cd67ef3905abef8637de2287d"
SPLIT = "validation"
PANEL_COUNTS = (6144, 73728, 852)
TRAINING_COUNTS = (384, 49152, 589824)
BATCH_SIZE = 128
BIRTHS = tuple(range(731, 737))
SHUFFLE_SEEDS = (37927801, 37927802)
ARMS = ("native", "immediate")


@dataclass(frozen=True)
class Case:
    birth: int
    seed: int | None = None
    arm: str | None = None

    @property
    def name(self):
        if self.arm is None:
            return f"{self.birth}-start"
        return f"{self.birth}-{self.seed}-{self.arm}"


CASES = {case.name: case for case in (
    *(Case(birth) for birth in BIRTHS),
    *(Case(birth, seed, arm) for birth in BIRTHS for seed in SHUFFLE_SEEDS for arm in ARMS),
)}


def ensure_manifest(dataset):
    if dataset.manifest_sha256 != MANIFEST_SHA256:
        raise ValueError("Expected the original two-site-v1 manifest")


def checkpoint_provenance(case, data):
    if case.arm is None:
        source = bench.fit.path(case.birth, bench.WARM_START)
        return source, dict(kind=bench.WARM_START, birth=case.birth, sha256=bench.fit.digest(source))

    directory = data / case.name
    source = directory / "final.pt"
    run = json.loads((directory / "run.json").read_text(encoding="utf8"))
    training, warm_start = run["training"], run["warm_start"]
    endpoint = run["checkpoints"][source.name]
    warm_source = bench.fit.path(case.birth, bench.WARM_START)
    counts = (training["updates"], training["lives"], training["visits"])
    sha = bench.fit.digest(source)
    if (run["format"] != bench.CHECKPOINT_FORMAT or run["manifest_sha256"] != MANIFEST_SHA256
            or run["birth"] != case.birth or training["seed"] != case.seed or training["arm"] != case.arm
            or training["split"] != "train" or counts != TRAINING_COUNTS
            or endpoint["sha256"] != sha or endpoint["head_sha256"] != run["head_sha256"]
            or endpoint["updates"] != training["updates"]
            or warm_start["initialization"] != bench.WARM_START
            or warm_start["sha256"] != bench.fit.digest(warm_source)):
        raise ValueError(f"Expected complete registered training checkpoint for {case.name}")
    return source, dict(kind=bench.CHECKPOINT_FORMAT, birth=case.birth, seed=case.seed, arm=case.arm, sha256=sha,
                        head_sha256=endpoint["head_sha256"], warm_start_sha256=warm_start["sha256"])


def verify_report(report, provenance):
    overall = report["overall"]["all"]
    opposite = report["dual_probe"]["true_map_agreement"]["opposite_best_doors"]
    observed = (overall["lives"], overall["visits"], opposite["snapshots"])
    if (report["format"] != bench.REPORT_FORMAT or report["manifest_sha256"] != MANIFEST_SHA256
            or report["split"] != SPLIT or observed != PANEL_COUNTS):
        raise ValueError(f"Unexpected held-out panel for {SPLIT}: {observed}")
    if report["checkpoint"] != provenance:
        raise ValueError("Report checkpoint provenance differs from the current source")


def score(dataset, case, data=DATA, evidence=EVIDENCE):
    ensure_manifest(dataset)
    source, provenance = checkpoint_provenance(case, data)
    destination = evidence / SPLIT / f"{case.name}.json"
    if destination.is_file():
        verify_report(json.loads(destination.read_text(encoding="utf8")), provenance)
        return destination

    if case.arm is None:
        model, head, sha = bench.fit.load_final(case.birth, bench.WARM_START)
        if sha != provenance["sha256"]:
            raise ValueError(f"Warm-start hash changed while loading {case.name}")
    else:
        model, head, birth = bench.load_checkpoint(source, dataset)
        if birth != case.birth or bench.fit.state_digest(head.state_dict()) != provenance["head_sha256"]:
            raise ValueError(f"Loaded checkpoint differs from the reported endpoint for {case.name}")
    report = bench.evaluate(dataset, split=SPLIT, model=model, head=head, batch_size=BATCH_SIZE, dual_probe=True)
    report["checkpoint"] = provenance
    verify_report(report, provenance)
    write_json(destination, report)
    return destination


def return_lags(dataset):
    """Match each official old-site return to its preceding post-receipt snapshot."""
    ensure_manifest(dataset)
    splits = {}
    for split in bench.HELD_OUT:
        all_lags, opposite_lags = Counter(), Counter()
        for batch in dataset.batches(split, BATCH_SIZE):
            masks = bench.metric_masks(batch, dual=True)
            snapshot, old_return = masks["dual_probe"], masks["old_site_retention"]
            steps = np.arange(snapshot.shape[1])
            latest = np.maximum.accumulate(np.where(snapshot, steps, -1), axis=1)
            rows, visits = np.nonzero(old_return)
            preceding = latest[rows, visits]
            if np.any(preceding < 0) or np.any(preceding >= visits):
                raise ValueError(f"Missing preceding snapshot for an old-site visit in {split}")
            snapshots_used = np.zeros_like(snapshot)
            snapshots_used[rows, preceding] = True
            if not np.array_equal(snapshot, snapshots_used) or len(rows) != snapshot.sum():
                raise ValueError(f"Snapshots and old-site returns do not match one-to-one in {split}")
            lag = visits - preceding
            best = batch["best"][rows, preceding]
            all_lags.update(lag.tolist())
            opposite_lags.update(lag[best[:, 0] != best[:, 1]].tolist())
        splits[split] = {"all": dict(sorted(all_lags.items())), "opposite_best_doors": dict(sorted(opposite_lags.items()))}
    return dict(manifest_sha256=dataset.manifest_sha256,
                definition="Visit-index difference from the post-receipt snapshot to the first realized unchanged-site return included in old_site_retention. One means the immediately following visit.",
                splits=splits)


def write_json(path, report):
    payload = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf8")
    bench.new_output(path, lambda out: out.write(payload))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluation = commands.add_parser("score", help="Score one frozen start or endpoint")
    evaluation.add_argument("case", choices=CASES)
    evaluation.add_argument("--data", type=Path, default=DATA)
    evaluation.add_argument("--evidence", type=Path, default=EVIDENCE)
    lag = commands.add_parser("return-lags", help="Count waiting visits in the original held-out schedules")
    lag.add_argument("--output", type=Path, default=EVIDENCE / "return-lags.json")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dataset = bench.Dataset(args.root)
    if args.command == "return-lags":
        write_json(args.output, return_lags(dataset))
        print(args.output)
    else:
        print(score(dataset, CASES[args.case], args.data, args.evidence))


if __name__ == "__main__":
    main()
