"""Replace or reverse one training block, preserving the receiver's Adam state and later batches."""

import argparse
from collections import Counter
import hashlib
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_order_replay as replay


SEEDS = (37927101, 37927102, 37927103)
STEPS = 384
WIDTH = 16
ROOT = Path("data/two-site-order-v1/forks")


def choose_window(rows):
    """Inputs are checkpoint-step -> the three dual accuracies in seed order."""
    for step in range(WIDTH, STEPS, WIDTH):
        if step + WIDTH not in rows:
            return None
        if all(rows[t][0] - max(rows[t][1:]) >= .10 for t in (step, step + WIDTH)):
            return step - WIDTH, step, "two_consecutive"
    if STEPS in rows:
        step = max(range(WIDTH, STEPS, WIDTH), key=lambda t: rows[t][0] - max(rows[t][1:]))
        return step - WIDTH, step, "largest_single_gap"
    return None


def case_directory(start, receiver, donor, reverse, permutation_seed=None):
    name = f"r{receiver}-d{donor}" + ("-reverse" if reverse else "")
    if permutation_seed is not None:
        name += f"-perm{permutation_seed}"
    return ROOT / f"{start:03d}-{start + WIDTH:03d}" / name


def checkpoints(start, receiver, donor, reverse):
    end = start + WIDTH
    reached = {end, min(end + 32, STEPS)}
    if receiver in SEEDS[:2] and donor in SEEDS[:2] and (reverse or receiver != donor):
        reached.add(STEPS)
    return sorted(reached)


def batch_ids(batches):
    ids = np.concatenate([batch["case_id"] for batch in batches])
    if len(ids) != WIDTH * 128 or len(np.unique(ids)) != len(ids):
        raise ValueError("A training block must contain 16 disjoint batches of 128 lives")
    return ids


def state_output(path, values):
    bench.new_output(path, lambda stream: torch.save(values, stream))


def run(start, receiver, donor, reverse, permutation_seed=None):
    if start not in range(0, STEPS, WIDTH) or (reverse and receiver != donor):
        raise ValueError("Use a 16-step boundary and reverse only the receiver's own block")
    end = start + WIDTH
    if permutation_seed is not None and (receiver != SEEDS[0] or donor != receiver or reverse):
        raise ValueError("Randomize the successful receiver's original block")
    directory = case_directory(start, receiver, donor, reverse, permutation_seed)
    if (directory / "run.json").exists():
        raise FileExistsError(directory / "run.json")
    ds = bench.Dataset(bench.DEFAULT_ROOT)
    local = replay.step_batches(ds, receiver, start=start, stop=STEPS)
    original = [batch for _, batch in islice(local, WIDTH)]
    if donor == receiver:
        block = original[::-1] if reverse else original
    else:
        block = [batch for _, batch in replay.step_batches(ds, donor, start=start, stop=end)]
    order = None
    if permutation_seed is not None:
        order = np.random.default_rng(permutation_seed).permutation(WIDTH).tolist()
        block = [block[index] for index in order]
    original_ids, donor_ids = batch_ids(original), batch_ids(block)
    repeated = len(set(donor_ids.tolist()) - set(original_ids.tolist()))
    agenda = checkpoints(start, receiver, donor, reverse)
    if permutation_seed is not None:
        agenda = sorted(set(agenda + [STEPS]))
    anchor = replay.checkpoint_path(receiver, start)
    anchor_sha = bench.fit.digest(anchor)
    state = replay.load_step(ds, receiver, start)
    spec = dict(start=start, end=end, receiver=receiver, donor=donor, reverse=reverse,
                manifest_sha256=ds.manifest_sha256, anchor_sha256=anchor_sha,
                ordered_block_ids_sha256=hashlib.sha256(donor_ids.astype("<u8").tobytes()).hexdigest(),
                repeated_lives_if_completed_epoch=repeated, missing_lives_if_completed_epoch=repeated,
                scenarios=dict(Counter(batch["scenario"] for batch in block)))
    if permutation_seed is not None:
        spec.update(permutation_seed=permutation_seed, original_one_based_steps=[start + 1 + i for i in order])
    log = []
    for step in range(start + 1, agenda[-1] + 1):
        if step <= end:
            batch = block[step - start - 1]
        else:
            expected_step, batch = next(local)
            if step != expected_step:
                raise ValueError(f"Discontinuous receiver suffix at {step}")
        update = replay.train_step(state, batch)
        if state.step != step:
            raise ValueError(f"Optimizer and tape step disagree at {step}")
        log.append([step, batch["scenario"], update.successes, update.loss])
        if step in agenda:
            path = directory / f"step-{step:03d}.pt"
            state_output(path, dict(spec=spec, step=step, head=state.head.state_dict(),
                                    optimizer=state.optimizer.state_dict()))
            print(f"{directory.name} step={step} saved", flush=True)
    payload = dict(**spec, checkpoints=agenda, updates=log)
    bench.new_output(directory / "run.json", lambda stream: stream.write((json.dumps(payload) + "\n").encode()))


def exact(actual, reference):
    if isinstance(reference, torch.Tensor):
        return isinstance(actual, torch.Tensor) and replay.tensor_bit_equal(actual, reference)
    if isinstance(reference, dict):
        return (isinstance(actual, dict) and actual.keys() == reference.keys()
                and all(exact(actual[key], val) for key, val in reference.items()))
    if isinstance(reference, (list, tuple)):
        return (type(actual) is type(reference) and len(actual) == len(reference)
                and all(exact(x, y) for x, y in zip(actual, reference, strict=True)))
    return actual == reference


def measure(start, receiver, donor, reverse, permutation_seed=None):
    from . import two_site_order_probe as probe

    directory = case_directory(start, receiver, donor, reverse, permutation_seed)
    run = json.loads((directory / "run.json").read_text())
    dataset = bench.Dataset(bench.DEFAULT_ROOT)
    model, head, _ = bench.fit.load_final(732, bench.WARM_START)
    panel = probe.prepare_panel(dataset)
    results = []
    for step in run["checkpoints"]:
        path = directory / f"step-{step:03d}.pt"
        record = torch.load(path, weights_only=True)
        spec = record["spec"]
        if step != record["step"] or any(spec[key] != run[key] for key in spec):
            raise ValueError("Branch checkpoint does not match training record")
        self_replay = receiver == donor and not reverse and permutation_seed is None
        if self_replay:
            saved = torch.load(replay.checkpoint_path(receiver, step), weights_only=True)
            if not all(exact(record[key], saved[key]) for key in ("head", "optimizer")):
                raise ValueError(f"Factual control does not reproduce the original at step {step}")
        head.load_state_dict(record["head"])
        metrics = probe.score_panel(model, head, panel)
        results.append(dict(step=step, head_checkpoint_sha256=bench.fit.digest(path),
                            factual_identity_verified=self_replay, probe=metrics))
    del run["updates"]
    result = dict(training=run, validation_panel_sha256=panel.sample_sha256, measures=results)
    bench.new_output(directory / "scores.json", lambda f: f.write((json.dumps(result, indent=2, allow_nan=False) + "\n").encode()))


def collect(start, evidence):
    """Join all registered branches and reconcile the natural controls with the time series."""
    def read(path):
        return json.loads(path.read_text(encoding="utf8"))

    selected = read(evidence / "window.json")
    if selected["start"] != start or selected["end"] != start + WIDTH:
        raise ValueError("Window report disagrees with branch interval")
    rows = []
    discrepancies = {}
    for receiver in SEEDS:
        trajectory = read(evidence / f"probe-{receiver}.json")
        points = {row["checkpoint"]["step"]: row["probe"] for row in trajectory["scores"]}
        for donor, reverse in [(seed, False) for seed in SEEDS] + [(receiver, True)]:
            row = read(case_directory(start, receiver, donor, reverse) / "scores.json")
            spec = row["training"]
            if (spec["receiver"], spec["donor"], spec["reverse"], spec["start"]) != (receiver, donor, reverse, start):
                raise ValueError("Recorded branch does not match requested intervention")
            if (spec["manifest_sha256"] != trajectory["manifest_sha256"]
                    or row["validation_panel_sha256"] != trajectory["sample_sha256"]):
                raise ValueError("Branch and original trajectory use different data")
            if [point["step"] for point in row["measures"]] != checkpoints(start, receiver, donor, reverse):
                raise ValueError("Missing branch measurements")
            for point in row["measures"]:
                natural = points[point["step"]]
                if (point["probe"]["snapshots"], point["probe"]["families"]) != (natural["snapshots"], natural["families"]):
                    raise ValueError("Mismatched probe counts")
                if receiver == donor and not reverse:
                    if not point["factual_identity_verified"] or point["probe"].keys() != natural.keys():
                        raise ValueError("Factual checkpoint or probe fields differ")
                    for key, value in natural.items():
                        diff = abs(point["probe"][key] - value)
                        # Cosine-to-angle conversion near one amplifies floating-point roundoff.
                        tol = 0 if key in ("snapshots", "families", "lives") else (
                            .001 if key.endswith("_degrees") else 1e-6)
                        if diff > tol:
                            raise ValueError(f"Factual probe differs at {receiver}/{point['step']}/{key}: {diff}")
                        discrepancies[key] = max(diff, discrepancies.get(key, 0))
            rows.append(row)
    result = dict(selection=selected, factual_max_abs_difference=discrepancies, branches=rows)
    bench.new_output(evidence / "fork-results.json", lambda f: f.write((json.dumps(result, indent=2, allow_nan=False) + "\n").encode()))


def extension(start, receiver, donor, reverse):
    directory = case_directory(start, receiver, donor, reverse)
    path = directory / f"step-{STEPS}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    ds = bench.Dataset(bench.DEFAULT_ROOT)
    spec = saved["spec"]
    if (saved["step"], spec["start"], spec["receiver"], spec["donor"], spec["reverse"], spec["manifest_sha256"]) != (
            STEPS, start, receiver, donor, reverse, ds.manifest_sha256):
        raise ValueError("Expected the specified branch's final checkpoint")
    model, head, source = bench.fit.load_final(732, bench.WARM_START)
    inherited = bench.fit.state_digest(head.inherited.state_dict())
    head.load_state_dict(saved["head"])
    if bench.fit.state_digest(head.inherited.state_dict()) != inherited:
        raise ValueError("Inherited parameters changed")
    report = bench.evaluate(ds, "extension", model, head, batch_size=128, dual_probe=True)
    report["checkpoint"] = dict(kind="two-site-order-fork", birth=732, sha256=bench.fit.digest(path),
                                warm_start_sha256=source, training=spec)
    output = replay.DEFAULT_EVIDENCE_ROOT / f"extension-{directory.name}.json"
    bench.new_output(output, lambda f: f.write((json.dumps(report, indent=2, allow_nan=False) + "\n").encode()))


def collect_permutations(start, evidence):
    receiver = SEEDS[0]
    ds = bench.Dataset(bench.DEFAULT_ROOT)
    original = [b for _, b in replay.step_batches(ds, receiver, start=start, stop=start + WIDTH)]
    rows = []
    for seed in range(37927501, 37927509):
        path = case_directory(start, receiver, receiver, False, seed) / "scores.json"
        row = json.loads(path.read_text(encoding="utf8"))
        spec = row["training"]
        indices = np.random.default_rng(seed).permutation(WIDTH)
        ordered = batch_ids([original[i] for i in indices])
        expected_hash = hashlib.sha256(ordered.astype("<u8").tobytes()).hexdigest()
        if (spec["receiver"] != receiver or spec["donor"] != receiver or spec["reverse"]
                or spec["permutation_seed"] != seed or spec["manifest_sha256"] != ds.manifest_sha256
                or spec["repeated_lives_if_completed_epoch"] or spec["missing_lives_if_completed_epoch"]
                or spec["ordered_block_ids_sha256"] != expected_hash
                or spec["original_one_based_steps"] != (start + 1 + indices).tolist()
                or spec["checkpoints"] != [start + WIDTH, start + WIDTH + 32, STEPS]):
            raise ValueError(f"Unexpected exposure or budget in permutation {seed}")
        rows.append(row)
    if len({row["training"]["anchor_sha256"] for row in rows}) != 1 or len({
            row["validation_panel_sha256"] for row in rows}) != 1 or len({
            row["training"]["ordered_block_ids_sha256"] for row in rows}) != len(rows):
        raise ValueError("Expected the same prefix and panel with distinct batch orders")
    both = [row["measures"][-1]["probe"]["both_sites_expected"] for row in rows]
    result = dict(median=float(np.median(both)), minimum=min(both), maximum=max(both),
                  above_half=sum(value > .5 for value in both), branches=rows)
    bench.new_output(evidence / "permutations.json",
                     lambda f: f.write((json.dumps(result, indent=2, allow_nan=False) + "\n").encode()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "measure", "collect", "extension", "collect-permutations"))
    parser.add_argument("start", type=int)
    parser.add_argument("receiver", type=int, choices=SEEDS, nargs="?")
    parser.add_argument("donor", type=int, choices=SEEDS, nargs="?")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--permutation-seed", type=int, choices=range(37927501, 37927509))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.action == "collect":
        collect(args.start, replay.DEFAULT_EVIDENCE_ROOT)
    elif args.action == "collect-permutations":
        collect_permutations(args.start, replay.DEFAULT_EVIDENCE_ROOT)
    elif args.receiver is None or args.donor is None:
        parser.error("Branch operations require both receiver and donor seeds")
    else:
        if args.action == "extension":
            if args.permutation_seed is not None:
                parser.error("The extension comparison uses the four registered swap or reverse branches")
            extension(args.start, args.receiver, args.donor, args.reverse)
        else:
            (run if args.action == "train" else measure)(
                args.start, args.receiver, args.donor, args.reverse, args.permutation_seed)


if __name__ == "__main__":
    main()
