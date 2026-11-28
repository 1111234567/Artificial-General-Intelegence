"""Verify and score the nine existing controls for the two-site Adam experiment."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_order_fork as fork
from . import two_site_order_probe as probe
from . import two_site_order_replay as replay


START, END = 192, 208
STEPS = (END, 240, replay.TOTAL_STEPS)
SEEDS = replay.SEEDS[:2]
PERMUTATIONS = tuple(range(37927501, 37927509))
OUTPUT = replay.ROOT / "docs" / "evidence" / "two-site-adam-v1" / "reference.json"
METRIC = "both_sites_expected"


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def ids_sha(ids):
    return sha256(np.asarray(ids, dtype="<u8").tobytes()).hexdigest()


def historical_tape(dataset, seed, archived):
    ids, scenarios = [], []
    for row, (step, batch) in zip(archived["updates"], replay.step_batches(dataset, seed), strict=True):
        verify((step, replay.batch_identity(batch), batch["scenario"]) ==
               (row["step"], row["case_ids_sha256"], row["scenario"]), f"Changed replay batch {seed}/{step}")
        verify(len(batch["case_id"]) == replay.BATCH_SIZE, f"Changed replay batch size {seed}/{step}")
        ids.append(batch["case_id"])
        scenarios.append(batch["scenario"])
    return np.stack(ids), scenarios


def coverage(prefix, future, universe):
    ids, counts = np.unique(np.concatenate((prefix, future)).ravel(), return_counts=True)
    verify(not len(np.setdiff1d(ids, universe)), "Training IDs outside the registered universe")
    return dict(presentations=int(counts.sum()), distinct_lives=len(ids),
                repeated_lives=int(np.count_nonzero(counts > 1)),
                extra_presentations=int((counts - 1).sum()), missing_lives=len(universe) - len(ids),
                frequency={str(n): int((counts == n).sum()) for n in np.unique(counts)},
                ordered_prefix_ids_sha256=ids_sha(prefix))


def optimizer_digest(optimizer):
    tensors = {f"{index}.{key}": row[key] for index, row in sorted(optimizer["state"].items()) for key in sorted(row)}
    layout = json.dumps(optimizer["param_groups"], sort_keys=True, allow_nan=False)
    return sha256((layout + "\n" + bench.fit.state_digest(tensors)).encode()).hexdigest()


def measure(path, saved, step, state, panel, archived):
    head, model = state.head, state.model
    verify(saved["step"] == step, f"Wrong checkpoint step: {path}")
    head.load_state_dict(saved["head"], strict=True)
    inherited_sha = bench.fit.state_digest(head.inherited.state_dict())
    verify(inherited_sha == state.warm_start["frozen_inherited_sha256"], f"Inherited head changed: {path}")
    optimizer = saved["optimizer"]
    groups = state.optimizer.state_dict()["param_groups"]
    verify(optimizer["param_groups"] == groups and optimizer["state"].keys() == set(groups[0]["params"]),
           f"Optimizer layout changed: {path}")
    for index, parameter in zip(groups[0]["params"], state.live, strict=True):
        item = optimizer["state"][index]
        verify(item.keys() == {"step", "exp_avg", "exp_avg_sq"} and item["step"].item() == step,
               f"Wrong Adam state fields or clock for parameter {index}: {path}")
        for key in ("exp_avg", "exp_avg_sq"):
            value = item[key]
            verify(value.shape == parameter.shape and value.dtype == parameter.dtype and torch.isfinite(value).all(),
                   f"Invalid Adam buffer {index}/{key}: {path}")
        verify(torch.all(item["exp_avg_sq"] >= 0), f"Negative Adam square for parameter {index}: {path}")
    actual_sha = bench.fit.digest(path)
    verify(actual_sha == archived["checkpoint_sha256"], f"Archived probe points to different checkpoint: {path}")
    score = probe.score_panel(model, head, panel)
    reference = archived["probe"]
    verify(score.keys() == reference.keys() and all(score[key] == reference[key] for key in ("snapshots", "lives", "families")),
           f"Changed validation denominator: {path}")
    return dict(step=step, head_checkpoint_path=path.resolve().relative_to(replay.ROOT).as_posix(),
                head_checkpoint_sha256=actual_sha, head_sha256=bench.fit.state_digest(head.state_dict()),
                optimizer_sha256=optimizer_digest(optimizer), probe=score, archived_probe=reference)


def natural_checkpoint(dataset, seed, step, state, panel, replay_report, archive):
    path = replay.checkpoint_path(seed, step)
    saved = replay._read_step(dataset, seed, step, replay.DEFAULT_REPLAY_ROOT)
    verify(saved["warm_start"] == state.warm_start, f"Changed warm-start provenance: {path}")
    proof = next(row for row in replay_report["checkpoints"] if row["step"] == step)
    verify(archive["checkpoint"]["sha256"] == proof["sha256"], f"Historical probe/replay hashes differ: {path}")
    archived = dict(checkpoint_sha256=proof["sha256"], probe=archive["probe"])
    return saved, measure(path, saved, step, state, panel, archived)


def natural_terminal(dataset, seed, state, replay_report):
    path = replay.ORIGINAL_ROOT / f"{replay.BIRTH}-{seed}.pt"
    original = read_checkpoint(path)
    terminal = replay._read_step(dataset, seed, replay.TOTAL_STEPS, replay.DEFAULT_REPLAY_ROOT)
    verify(bench.fit.digest(path) == replay_report["original_sha256"]
           and original["warm_start"] == terminal["warm_start"] == state.warm_start
           and fork.exact(original["body"], state.model.state_dict()) and fork.exact(original["head"], terminal["head"]),
           f"Original trained checkpoint differs bitwise from the frozen body or replayed head: {path}")
    return dict(path=path.resolve().relative_to(replay.ROOT).as_posix(), sha256=replay_report["original_sha256"],
                body_and_head_bitwise_verified=True)


def checked_fork(directory, perm, spec_fields, expected_scenarios, panel, state, natural):
    run = read_json(directory / "run.json")
    scores = read_json(directory / "scores.json")
    agenda = STEPS if perm is not None else STEPS[:-1]
    verify(scores["validation_panel_sha256"] == panel.sample_sha256 and tuple(run["checkpoints"]) == agenda
           and scores["training"] == {key: value for key, value in run.items() if key != "updates"}
           and tuple(row["step"] for row in scores["measures"]) == agenda,
           f"Archived run or evaluation changed: {directory}")
    verify(all(run[key] == value for key, value in spec_fields.items()), f"Changed fork specification: {directory}")
    expected_steps = zip(range(START + 1, agenda[-1] + 1), expected_scenarios[:agenda[-1] - START], strict=True)
    verify([(row[0], row[1]) for row in run["updates"]] == list(expected_steps),
           f"Archived scenario order disagrees with the reconstructed tape: {directory}")
    rows = []
    for record in scores["measures"]:
        step = record["step"]
        path = directory / f"step-{step:03d}.pt"
        saved = read_checkpoint(path)
        verify(saved["spec"] == {key: value for key, value in scores["training"].items() if key != "checkpoints"},
               f"Checkpoint specification disagrees with its archived run: {path}")
        archived = dict(checkpoint_sha256=record["head_checkpoint_sha256"], probe=record["probe"])
        if perm is None:
            verify(all(fork.exact(saved[key], natural[step][0][key]) for key in ("head", "optimizer")),
                   f"Original self-fork differs bitwise from the replay: {path}")
            verify(bench.fit.digest(path) == archived["checkpoint_sha256"], f"Self-fork checkpoint hash changed: {path}")
            natural[step][1].update(self_fork_sha256=archived["checkpoint_sha256"], self_fork_bitwise_verified=True,
                                    self_fork_archived_probe=archived["probe"])
        else:
            rows.append(measure(path, saved, step, state, panel, archived))
    return rows


def peak(rows):
    row = max(rows, key=lambda row: row["probe"][METRIC])
    return dict(step=row["step"], both_sites_expected=row["probe"][METRIC])


def reference(dataset):
    panel = probe.prepare_panel(dataset)
    receiver = SEEDS[0]
    state = replay.initialize(dataset, receiver)
    state.head.eval().requires_grad_(False)
    evidence = replay.DEFAULT_EVIDENCE_ROOT
    archived = {seed: read_json(evidence / f"replay-{seed}.json") for seed in SEEDS}
    tapes, scenarios, anchors, terminal_checks, measured, archived_peaks = {}, {}, {}, {}, {}, {}
    for seed in SEEDS:
        trajectories = [read_json(evidence / f"probe-{part}{seed}.json") for part in ("", "fine-")]
        verify(all(report["sample_sha256"] == panel.sample_sha256 and report["manifest_sha256"] == dataset.manifest_sha256
                   for report in trajectories) and archived[seed]["verified"], f"Probe or replay provenance differs: {seed}")
        tapes[seed], scenarios[seed] = historical_tape(dataset, seed, archived[seed])
        coarse = {row["checkpoint"]["step"]: row for row in trajectories[0]["scores"]}
        archived_peaks[seed] = peak([dict(step=row["checkpoint"]["step"], probe=row["probe"])
                                     for trajectory in trajectories for row in trajectory["scores"]])
        _, anchors[seed] = natural_checkpoint(dataset, seed, START, state, panel, archived[seed], coarse[START])
        terminal_checks[seed] = natural_terminal(dataset, seed, state, archived[seed])
        if seed == receiver:
            for step in STEPS:
                measured[step] = natural_checkpoint(dataset, seed, step, state, panel, archived[seed], coarse[step])

    original_tape = tapes[receiver]
    universe = np.unique(original_tape)
    verify(len(universe) == original_tape.size == dataset.manifest["splits"]["train"]["lives"]
           and all(np.array_equal(np.sort(tape.ravel()), universe) for tape in tapes.values()),
           "Expected two permutations of the same full training set")
    future_ids = original_tape[START:]
    suffix_sha = ids_sha(original_tape[END:])
    populations = {str(seed)[-2:]: coverage(tapes[seed][:START], future_ids, universe) for seed in SEEDS}
    arms = []
    for perm in (None, *PERMUTATIONS):
        indices = np.arange(START, END)
        if perm is not None:
            indices = np.random.default_rng(perm).permutation(indices)
        steps = (indices + 1).tolist()
        block_sha = ids_sha(original_tape[indices])
        batch_scenarios = [scenarios[receiver][index] for index in indices]
        historical_spec = dict(start=START, end=END, receiver=receiver, donor=receiver, reverse=False,
                               manifest_sha256=dataset.manifest_sha256, anchor_sha256=anchors[receiver]["head_checkpoint_sha256"],
                               ordered_block_ids_sha256=block_sha, repeated_lives_if_completed_epoch=0,
                               missing_lives_if_completed_epoch=0, scenarios=dict(Counter(batch_scenarios)))
        if perm is not None:
            historical_spec.update(permutation_seed=perm, original_one_based_steps=steps)
        directory = fork.case_directory(START, receiver, receiver, False, perm)
        rows = checked_fork(directory, perm, historical_spec, batch_scenarios + scenarios[receiver][END:],
                            panel, state, measured)
        if perm is None:
            rows = [measured[step][1] for step in STEPS]
        order = "original" if perm is None else f"perm{perm}"
        spec = dict(head="01", first="01", second="01", permutation_seed=perm, future_seed=receiver,
                    manifest_sha256=dataset.manifest_sha256, original_one_based_steps=steps,
                    ordered_block_ids_sha256=block_sha, ordered_suffix_ids_sha256=suffix_sha,
                    ordered_future_ids_sha256=ids_sha(np.concatenate((original_tape[indices], original_tape[END:]))),
                    source_anchor_sha256=anchors[receiver]["head_checkpoint_sha256"])
        arms.append(dict(slug=f"h01-m01-v01-{order}", training=dict(spec=spec), validation_panel_sha256=panel.sample_sha256,
                         measures=rows, peak_on_registered_checkpoints=peak(rows)))
        print(f"verified {arms[-1]['slug']} step={STEPS[-1]} both={rows[-1]['probe'][METRIC]:.9f}", flush=True)
    verify(len({arm["training"]["spec"]["ordered_block_ids_sha256"] for arm in arms}) == len(arms),
           "Reference arms must have distinct batch orders")
    best = max(arms[1:], key=lambda arm: arm["measures"][-1]["probe"][METRIC])
    return dict(format="pulse-game-two-site-adam-reference-v1", manifest_sha256=dataset.manifest_sha256,
                validation_panel_sha256=panel.sample_sha256,
                panel=dict(snapshots=panel.snapshots, lives=panel.lives, families=panel.families,
                           lived_visits=panel.lived_visits, batch_size=256, preserve_batches=False),
                runtime=dict(torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
                             interop_threads=torch.get_num_interop_threads()),
                warm_start=state.warm_start, source_anchors=anchors, original_terminal_checks=terminal_checks,
                archived_natural_peaks=archived_peaks, reference_arms=arms,
                best_permutation_at_384=dict(slug=best["slug"], both_sites_expected=best["measures"][-1]["probe"][METRIC]),
                whole_epoch_exposure=dict(fixed_future_seed=receiver, from_step=START + 1, through_step=STEPS[-1],
                                          by_weight_source=populations),
                tape_hash_definition="Ordered case_id as little-endian uint64 including row order within each batch.",
                suffix_verification="Reconstructed with the historical recipe, verified against exact replay batch IDs and recorded fork scenario order.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Evidence already exists: {args.output}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = reference(bench.Dataset(bench.DEFAULT_ROOT))
    encoded = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    bench.new_output(args.output, lambda output: output.write(encoded))


if __name__ == "__main__":
    main()
