"""Compare a two-site checkpoint with its unchanged warm start on paired held-out lives."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from . import two_site_benchmark as benchmark


REPORT_FORMAT = "pulse-game-two-site-paired-effect-v1"
BOOTSTRAP_SEED = 82917437
METRICS = (
    "all.actual",
    "all.expected",
    "misleading_conflict_return.expected",
    "dual_probe.opposite_best_doors.new_site_expected",
    "dual_probe.opposite_best_doors.old_site_expected",
    "dual_probe.opposite_best_doors.both_sites_expected",
)


def summarize_families(tallies_by_length, draws):
    """Compute pooled event rates with paired family resampling within each life length."""
    visits, lives, trained, reference = np.moveaxis(np.concatenate(tallies_by_length), -1, 0)
    differences = trained - reference
    strata = [(counts, after - before)
              for counts, _, after, before in (np.moveaxis(tallies, -1, 0) for tallies in tallies_by_length)]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap = np.full((draws, len(METRICS)), np.nan)
    for first in range(0, draws, 256):
        sample = bootstrap[first:first + 256]
        numerator, denominator = np.zeros_like(sample), np.zeros_like(sample)
        for counts, effects in strata:
            indices = rng.integers(len(counts), size=(len(sample), len(counts)))
            numerator += effects[indices].sum(axis=1)
            denominator += counts[indices].sum(axis=1)
        np.divide(numerator, denominator, out=sample, where=denominator > 0)

    results = {}
    for index, name in enumerate(METRICS):
        observed = int(visits[:, index].sum())
        support = int(np.count_nonzero(visits[:, index]))
        samples = bootstrap[:, index]
        valid = samples[np.isfinite(samples)]
        results[name] = dict(
            observation_unit="snapshots" if name.startswith("dual_probe.") else "visits",
            observations=observed,
            lives=int(lives[:, index].sum()),
            families=support,
            trained=float(trained[:, index].sum() / observed) if observed else None,
            reference=float(reference[:, index].sum() / observed) if observed else None,
            difference=float(differences[:, index].sum() / observed) if observed else None,
            ci95=np.quantile(valid, (.025, .975)).tolist() if support >= 2 and len(valid) else None,
            bootstrap_draws_valid=len(valid),
        )
    return results


def batch_tallies(batch, masks, trained, reference):
    """Return event counts, contributing lives and both score sums for each life."""
    opposite = masks["dual_probe"] & (batch["best"][..., 0] != batch["best"][..., 1])
    trained_expected, reference_expected = trained.expected.numpy(), reference.expected.numpy()
    trained_dual, reference_dual = trained.dual.numpy(), reference.dual.numpy()
    measures = (
        (masks["all"], trained.paid.numpy() > 0, reference.paid.numpy() > 0),
        (masks["all"], trained_expected, reference_expected),
        (masks["misleading_conflict_return"], trained_expected, reference_expected),
        *((opposite, trained_dual[..., i], reference_dual[..., i]) for i in range(3)),
    )
    return np.stack([
        np.column_stack((include.sum(axis=1), include.any(axis=1),
                         trained_scores.sum(axis=1, where=include, dtype=np.float64),
                         reference_scores.sum(axis=1, where=include, dtype=np.float64)))
        for include, trained_scores, reference_scores in measures
    ], axis=1)


@torch.inference_mode()
def evaluate(dataset, split, trained, reference, *, batch_size, scenarios=None, draws=10000):
    if split not in benchmark.HELD_OUT:
        raise ValueError(f"Use a held-out split: {split}")
    if draws < 1:
        raise ValueError("Use at least one bootstrap draw")
    for model, head in (trained, reference):
        if any(net.training or any(p.requires_grad for p in net.parameters()) for net in (model, head)):
            raise ValueError("Evaluation requires frozen bodies and heads")

    by_length = defaultdict(lambda: defaultdict(lambda: np.zeros((len(METRICS), 4))))
    evaluated_scenarios = set()
    for batch in dataset.batches(split, batch_size, scenarios=scenarios):
        masks = benchmark.metric_masks(batch, dual=True)
        run_args = dict(integrate=True, dual_mask=masks["dual_probe"])
        trained_run = benchmark.run_lives(*trained, batch, **run_args)
        reference_run = benchmark.run_lives(*reference, batch, **run_args)
        family_tallies = by_length[batch["site"].shape[1]]
        for family, tally in zip(batch["family_id"], batch_tallies(batch, masks, trained_run, reference_run),
                                 strict=True):
            family_tallies[family] += tally
        evaluated_scenarios.add(batch["scenario"])
    if not by_length:
        raise ValueError(f"No lives matched the requested {split} scenarios")

    tallies_by_length = {
        str(length): np.stack([families[family] for family in sorted(families)])
        for length, families in sorted(by_length.items())
    }
    family_counts = {length: len(tallies) for length, tallies in tallies_by_length.items()}
    return dict(
        format=REPORT_FORMAT, manifest_sha256=dataset.manifest_sha256, split=split,
        scenarios=sorted(evaluated_scenarios), batch_size=batch_size,
        bootstrap=dict(
            unit="family_id", families=sum(family_counts.values()), families_by_life_length=family_counts,
            draws=draws, seed=BOOTSTRAP_SEED,
            interval="Pointwise 95% percentile interval for trained minus reference, conditional on this birth.",
            resampling="Resample family IDs with replacement separately within each life length, retaining "
                       "the observed number of families per length, all selected lives "
                       "and both controllers per family. Divide pooled score differences by pooled eligible "
                       "visits or snapshots. Omit draws with zero eligible observations. "
                       "Intervals require at least two contributing families.",
        ),
        metrics=summarize_families(list(tallies_by_length.values()), draws),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=benchmark.DEFAULT_ROOT, help="Materialized dataset directory")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint from the benchmark train command")
    parser.add_argument("--split", choices=benchmark.HELD_OUT, default="extension")
    parser.add_argument("--scenario", action="append", help="Evaluate only the named scenario, repeatable")
    parser.add_argument("--batch-size", type=benchmark.positive, default=128)
    parser.add_argument("--threads", type=benchmark.positive, default=1)
    parser.add_argument("--bootstrap-draws", type=benchmark.positive, default=10000)
    parser.add_argument("--output", type=Path, help="New JSON output file. Defaults to stdout.")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    torch.set_num_threads(args.threads)
    dataset = benchmark.Dataset(args.root)
    trained_model, trained_head, birth = benchmark.load_checkpoint(args.checkpoint, dataset)
    reference_model, reference_head, reference_sha = benchmark.fit.load_final(birth, benchmark.WARM_START)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved["warm_start"]["sha256"] != reference_sha:
        raise ValueError("Checkpoint warm-start hash differs from the unchanged reference")
    checkpoint_sha = benchmark.fit.digest(args.checkpoint)

    result = evaluate(dataset, args.split, (trained_model, trained_head), (reference_model, reference_head),
                      batch_size=args.batch_size, scenarios=args.scenario, draws=args.bootstrap_draws)
    result["trained"] = dict(kind=benchmark.CHECKPOINT_FORMAT, birth=birth, sha256=checkpoint_sha)
    result["reference"] = dict(kind=benchmark.WARM_START, birth=birth, sha256=reference_sha)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        benchmark.new_output(args.output, lambda out: out.write(payload.encode("utf8")))
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
