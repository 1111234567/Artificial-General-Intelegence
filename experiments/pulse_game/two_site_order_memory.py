"""Measure immediate dual-probe dependence on the two sensory controller state blocks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import two_site_benchmark as benchmark
from . import two_site_order_probe as replay


ROOT = Path(__file__).resolve().parents[2]
BIRTH = 732
SEEDS = (37927101, 37927102, 37927103)
FORMAT = "pulse-game-two-site-order-memory-v1"
CONDITIONS = ("natural", "zero_coefficients", "zero_trace", "zero_both")
SCORES = ("new_site_expected", "old_site_expected", "both_sites_expected", "same_door_expected")
COLUMNS = tuple(f"{condition}.{score}" for condition in CONDITIONS for score in SCORES)
SNAPSHOTS = 852
FAMILIES = 213
REFERENCE_ATOL = 1e-12


@torch.inference_mode()
def probe_interventions(model, head, state, trace, memory, scene, changed):
    """Zero a state block at branch entry and use the unmodified probe for both queries."""
    if trace.shape[-1] != 8 or memory.shape[-1] != 2:
        raise ValueError("The assay expects eight GRU state dimensions and two writable coefficients")
    zero_trace, zero_memory = torch.zeros_like(trace), torch.zeros_like(memory)
    results = []
    for initial_trace, initial_memory in ((trace, memory), (trace, zero_memory),
                                          (zero_trace, memory), (zero_trace, zero_memory)):
        scores = benchmark.probe_sites(model, head, state, initial_trace, initial_memory, scene, changed)
        new, old = scores[:, :2].unbind(dim=1)
        same = new * (1 - old) + (1 - new) * old
        results.append(torch.column_stack((scores, same)))
    return torch.cat(results, dim=1)


def summarize(scores):
    """Average current correctness and paired changes over identical snapshots."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != len(CONDITIONS) * len(SCORES) or not len(scores):
        raise ValueError("Expected a nonempty panel with four scores per intervention")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("The probe produced invalid probabilities")
    scores = scores.reshape(len(scores), len(CONDITIONS), len(SCORES))
    differences = (scores - scores[:, :1]).mean(axis=0)
    means = scores.mean(axis=0)
    return {
        label: {
            **dict(zip(SCORES, means[index].tolist(), strict=True)),
            "change_from_natural": dict(zip(SCORES, differences[index].tolist(), strict=True)),
        }
        for index, label in enumerate(CONDITIONS)
    }


def check_reference(path, manifest, checkpoint, natural, *, snapshots, lives, families):
    """Require the published baseline's provenance, denominator and probability scores."""
    published = json.loads(path.read_text(encoding="utf8"))
    if (published["format"], published["split"], published["manifest_sha256"], published["checkpoint"]) != (
            benchmark.REPORT_FORMAT, "validation", manifest, checkpoint):
        raise ValueError(f"Validation provenance differs from {path}")
    recorded = published["dual_probe"]["true_map_agreement"]["opposite_best_doors"]
    for key, observed in (("snapshots", snapshots), ("lives", lives), ("families", families)):
        if recorded[key] != observed:
            raise ValueError(f"Validation {key} differs from {path}")
    differences = {key: natural[key] - recorded[key] for key in SCORES[:3]}
    if any(not np.isfinite(gap) or abs(gap) > REFERENCE_ATOL for gap in differences.values()):
        raise ValueError(f"Natural validation probabilities differ from {path}: {differences}")
    return dict(sha256=benchmark.fit.digest(path), reference={key: recorded[key] for key in SCORES[:3]},
                observed_minus_reference=differences, absolute_tolerance=REFERENCE_ATOL,
                exact=all(gap == 0 for gap in differences.values()))


def evaluate(dataset, checkpoint_dir, evidence_dir):
    panel = replay.prepare_panel(dataset, preserve_batches=True)
    if (panel.snapshots, panel.lives, panel.families) != (SNAPSHOTS, SNAPSHOTS, FAMILIES):
        raise ValueError("Validation requires 852 eligible lives from 213 families")

    fit = benchmark.fit
    model, head, source_sha = fit.load_final(BIRTH, benchmark.WARM_START)
    endpoints = {}
    for seed in (None, *SEEDS):
        if seed is None:
            checkpoint = dict(kind=benchmark.WARM_START, birth=BIRTH, sha256=source_sha)
            reference = evidence_dir / "two-site-v1" / f"ref-{BIRTH}-validation.json"
        else:
            checkpoint = replay.restore_checkpoint(checkpoint_dir / f"{BIRTH}-{seed}.pt", dataset,
                                                   model, head, BIRTH, source_sha)
            reference = evidence_dir / "two-site-training-v1" / f"validation-{BIRTH}-{seed}.json"

        if any(net.training or any(p.requires_grad for p in net.parameters()) for net in (model, head)):
            raise ValueError("The assay requires a frozen body and sensory controller")
        result = replay.score_panel(model, head, panel, probe=probe_interventions, columns=COLUMNS,
                                    keep_snapshots=True)
        conditions = summarize(result["snapshot_scores"])
        support = {key: result[key] for key in ("snapshots", "lives", "families")}
        alignment = check_reference(reference, dataset.manifest_sha256, checkpoint, conditions["natural"], **support)
        endpoints["original" if seed is None else str(seed)] = dict(
            checkpoint=checkpoint,
            natural_validation=dict(report=reference.relative_to(evidence_dir).as_posix(), **alignment),
            conditions=conditions,
        )

    return dict(
        format=FORMAT, split="validation", birth=BIRTH, manifest_sha256=dataset.manifest_sha256,
        panel=dict(snapshots=panel.snapshots, lives=panel.lives, families=panel.families,
                   sample_sha256=panel.sample_sha256, lived_visits_through_snapshot=panel.lived_visits,
                   replay_batching="Original validation batches of up to 128 lives"),
        protocol=dict(
            time="After the first actual receipt on the changed site under its new rule, before returning to the "
                 "unchanged site, with both sites previously experienced and current best doors opposite.",
            rollouts="Each controller follows its own choices under the stored validation draws until the probe.",
            interventions=dict(natural=[], zero_coefficients=["two writable coefficients"],
                               zero_trace=["eight-dimensional sensory GRU state"],
                               zero_both=["two writable coefficients", "eight-dimensional sensory GRU state"]),
            branch="Two independent official benchmark probes start from the same state for each condition. The "
                   "body is kept, any selected tensor is zeroed once at branch entry, and subsequent sensory "
                   "trace updates, memory writes and reads run as usual.",
            scores="Probabilities averaged over snapshots. Both-site correctness averages the within-snapshot "
                   "product of the two marginal correctness probabilities. Same-door measures agreement in "
                   "the motor door index. Each reported change uses the natural score at the same snapshot.",
            interpretation="These effects measure dependence on the incoming state in this immediate query. "
                           "Clearing the GRU state can also change cue processing and subsequent addressing and writes.",
        ),
        endpoints=endpoints,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=benchmark.DEFAULT_ROOT)
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "data" / "two-site-training-v1")
    parser.add_argument("--evidence-dir", type=Path, default=ROOT / "docs" / "evidence")
    parser.add_argument("--output", type=Path, help="New JSON report file. Defaults to stdout.")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = evaluate(benchmark.Dataset(args.root), args.checkpoint_dir, args.evidence_dir)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        benchmark.new_output(args.output, lambda out: out.write(payload.encode("utf8")))
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
