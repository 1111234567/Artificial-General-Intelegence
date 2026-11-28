"""Diagnose post-receipt memory dependence in the four continued 732 endpoints."""

import argparse
from pathlib import Path

import torch

from . import two_site_benchmark as bench
from . import two_site_order_memory as memory
from . import two_site_order_probe as replay
from . import two_site_return_eval as validation


def evaluate(dataset):
    validation.ensure_manifest(dataset)
    panel = replay.prepare_panel(dataset, batch_size=validation.BATCH_SIZE, preserve_batches=True)
    support = dict(snapshots=panel.snapshots, lives=panel.lives, families=panel.families)
    if support != dict(snapshots=memory.SNAPSHOTS, lives=memory.SNAPSHOTS, families=memory.FAMILIES):
        raise ValueError("Expected the original 852 snapshots, 852 lives and 213 families")
    endpoints = {}
    for case in validation.CASES.values():
        if case.birth != memory.BIRTH or case.arm is None:
            continue
        path, checkpoint = validation.checkpoint_provenance(case, validation.DATA)
        model, head, birth = bench.load_checkpoint(path, dataset)
        if birth != case.birth or bench.fit.state_digest(head.state_dict()) != checkpoint["head_sha256"]:
            raise ValueError(f"Loaded endpoint does not match the validation provenance: {case.name}")
        result = replay.score_panel(model, head, panel, probe=memory.probe_interventions,
                                    columns=memory.COLUMNS, keep_snapshots=True)
        conditions = memory.summarize(result["snapshot_scores"])
        reference = validation.EVIDENCE / "validation" / f"{case.name}.json"
        alignment = memory.check_reference(reference, dataset.manifest_sha256, checkpoint, conditions["natural"],
                                           **support)
        endpoints[case.name] = dict(checkpoint=checkpoint, conditions=conditions,
                                    natural_validation=dict(report=f"validation/{reference.name}", **alignment))
    if len(endpoints) != 4:
        raise ValueError("Expected the four registered frozen 732 endpoints")
    return dict(
        format="pulse-game-two-site-return-memory-v1", split="validation", birth=memory.BIRTH,
        manifest_sha256=dataset.manifest_sha256, endpoints=endpoints,
        panel=dict(**support, sample_sha256=panel.sample_sha256, original_batch_size=validation.BATCH_SIZE,
                   lived_visits_through_snapshot=panel.lived_visits),
        protocol=dict(
            timing="Post hoc diagnostic requested after the final validation results were seen.",
            scope="Descriptive follow-up on all four registered 732 endpoints. Model selection follows the original plan.",
            snapshot="Immediately after the first actual receipt under the changed site's rule, before the old site is revisited, with opposing current best doors.",
            branches="Two independent benchmark probes use the same lived snapshot. The selected state block is zeroed once at branch entry; the body and subsequent trace updates, writes and reads follow the ordinary probe.",
            state_blocks=dict(zero_coefficients="two writable coefficients", zero_trace="eight-unit sensory GRU state",
                              zero_both="both state blocks"),
            score="Both-site correctness averages the product of the two correct-door probabilities within each snapshot. Each change is paired to the corresponding natural snapshot.",
            interpretation="Clearing the sensory GRU state can also alter processing of the probe, including later addressing and writes.",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=validation.EVIDENCE / "732-memory.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    validation.write_json(args.output, evaluate(bench.Dataset()))


if __name__ == "__main__":
    main()
