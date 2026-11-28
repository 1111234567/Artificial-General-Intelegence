"""Independently check and score the original validation snapshots at step 192."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_order_probe as probe
from . import two_site_pair_train as train
from . import two_site_return_eval as original_eval
from . import two_site_return_midpoint as original_midpoint
from .two_site_adam_reference import optimizer_digest
from .two_site_data_audit import require
from .two_site_pair_reward import OBJECTIVES, PairPlan


FORMAT = "pulse-game-two-site-pair-credit-midpoint-v1"
STEP, BATCH_SIZE = train.MIDPOINT, train.BATCH_SIZE
SCORES = original_midpoint.SCORES
ARCHIVED = original_eval.EVIDENCE / "midpoint.json"
OUTPUT = train.EVIDENCE / "midpoint.json"


def native_prefix(dataset, seed, plan):
    prefix = original_midpoint.native_prefix(dataset, seed)
    pair_order = sha256()
    for batch in islice(dataset.batches("train", BATCH_SIZE, shuffle_seed=seed), STEP):
        pair_order.update(np.column_stack(plan.indices(batch)).astype("<i8").tobytes())
    return dict(prefix, effective_sites_sha256=prefix["native_sites_sha256"],
                ordered_pair_indices_sha256=pair_order.hexdigest())


def verify_adam(saved, head, path):
    optimizer = saved["optimizer"]
    parameters = [value for name, value in head.named_parameters() if not name.startswith("inherited.")]
    groups = torch.optim.Adam(parameters, lr=train.LR).state_dict()["param_groups"]
    require(optimizer["param_groups"] == groups and optimizer["state"].keys() == set(groups[0]["params"]),
            f"Adam parameter layout differs: {path}")
    for index, parameter in zip(groups[0]["params"], parameters, strict=True):
        item = optimizer["state"][index]
        require(item.keys() == {"step", "exp_avg", "exp_avg_sq"} and item["step"].item() == STEP,
                f"Adam parameter clock differs: {path}")
        for key in ("exp_avg", "exp_avg_sq"):
            value = item[key]
            require(value.shape == parameter.shape and value.dtype == parameter.dtype and torch.isfinite(value).all(),
                    f"Invalid Adam moment {index}/{key}: {path}")
        require(torch.all(item["exp_avg_sq"] >= 0), f"Negative Adam second moment for parameter {index}: {path}")
    return {"status": "verified", "step": STEP, "parameter_tensors": len(parameters),
            "parameter_elements": sum(value.numel() for value in parameters), "sha256": optimizer_digest(optimizer)}


def verify_empty_start(dataset, path, saved, condition, start):
    ledger = saved["training"]
    empty = sha256().hexdigest()
    expected = dict(split="train", seed=condition.seed, arm="native", updates=0, batch_size=BATCH_SIZE, lr=train.LR,
                    exploration=train.EXPLORATION, trainable_parameters=526, ordered_case_ids_sha256=empty,
                    native_sites_sha256=empty, effective_sites_sha256=empty, ordered_pair_indices_sha256=empty,
                    lives_by_scenario={}, outcomes_by_scenario={}, last_update=None)
    require(saved["warm_start"] == start and all(ledger[key] == value for key, value in expected.items()) and
            all(ledger.get(key, 0) == 0 for key in ("lives", "visits", "body_ticks")),
            f"Initial checkpoint has different provenance or nonempty training: {path}")
    _, head, birth = bench.load_checkpoint(path, dataset)
    head_sha = bench.fit.state_digest(head.state_dict())
    require(birth == condition.birth and head_sha == saved["head_sha256"] == start["initial_head_sha256"],
            f"Initial head fingerprint differs: {path}")
    return ledger, dict(sha256=bench.fit.digest(path), head_sha256=head_sha)


def score_one(dataset, panel, condition, directory, prefix, plan, archived, implementation):
    start, fresh_details = original_midpoint.registered_start(condition.birth, condition.cohort)
    if not condition.legacy:
        start["source_path"] = bench.fit.path(condition.birth, bench.WARM_START).relative_to(train.ROOT).as_posix()
        start.update({key: fresh_details[key] for key in ("head_seed", "trainable_at_birth_sha256") if key in fresh_details})
    expected = dict(birth=condition.birth, seed=condition.seed, arm="native", start=start)
    initial_path = directory / "initial.pt"
    if condition.legacy:
        initial, initial_hashes = original_midpoint.checkpoint(dataset, initial_path, step=0, **expected)
    else:
        untrained = torch.load(initial_path, map_location="cpu", weights_only=True)
        initial, initial_hashes = verify_empty_start(dataset, initial_path, untrained, condition, start)
    path = directory / f"step{STEP}.pt"
    ledger, midpoint_hashes = original_midpoint.checkpoint(dataset, path, step=STEP, **expected)
    fields = {key: value for key, value in prefix.items() if not condition.legacy or key != "ordered_pair_indices_sha256"}
    for snapshot in (initial, ledger):
        require(snapshot["changed_lives"] == snapshot["changed_visits"] == 0 and not snapshot["changed_lives_by_scenario"],
                f"Training itinerary differs from native: {path}")
    require(all(ledger[key] == value for key, value in fields.items()), f"Training prefix differs: {path}")

    model, head, birth = bench.load_checkpoint(path, dataset)
    require(birth == condition.birth and bench.fit.state_digest(head.state_dict()) == midpoint_hashes["head_sha256"],
            f"Restored midpoint differs: {path}")
    if condition.legacy:
        optimizer = {"status": "not_stored_in_original_checkpoint"}
        run_path = directory / "run.json"
        receipts = json.loads(run_path.read_text(encoding="utf-8"))["checkpoints"]
        for name, hashes, step in (("initial.pt", initial_hashes, 0), (path.name, midpoint_hashes, STEP)):
            require(receipts[name] == dict(hashes, updates=step), f"Original checkpoint receipt differs: {directory / name}")
    else:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        for raw in (untrained, saved):
            require((raw["cohort"], raw["objective"], raw["implementation_sha256"], raw["training"]["objective"],
                     raw["training"]["pair_plan_sha256"]) == (condition.cohort, condition.objective, implementation,
                                                               condition.objective, plan.sha256),
                    f"Pair-credit provenance differs: {path}")
        require("optimizer" not in untrained, f"Unexpected initial optimizer state: {directory}")
        optimizer = verify_adam(saved, head, path)
        cells = ledger["pair_outcomes"]
        penalty = 2 * (cells["old_only"] + cells["new_only"]) if condition.objective == "joint" else 0
        require(sum(cells.values()) == ledger["lives"] and ledger["physical_reward_sum"] == 2 * ledger["successes"] - ledger["visits"]
                and ledger["outer_reward_sum"] == ledger["physical_reward_sum"] - penalty,
                f"Midpoint reward accounting differs: {path}")

    scores = probe.score_panel(model, head, panel, probe=bench.probe_sites, columns=SCORES, keep_snapshots=True)
    scores = {key: scores[key] for key in ("snapshots", "lives", "families", *SCORES)}
    if condition.legacy:
        key = f"fresh/{condition.birth}-native" if condition.cohort == "fresh" else f"{condition.birth}-{condition.seed}-native"
        previous = archived["paths"][key]
        require((previous["checkpoint"]["sha256"], previous["checkpoint"]["head_sha256"], previous["probe"]) ==
                (midpoint_hashes["sha256"], midpoint_hashes["head_sha256"], scores),
                f"Original midpoint probe or checkpoint hash differs: {path}")
    return dict(cohort=condition.cohort, birth=condition.birth, shuffle_seed=condition.seed, objective=condition.objective,
                reused_native=condition.legacy, initial_checkpoint=initial_hashes, warm_start=start,
                checkpoint=dict(path=path.relative_to(train.ROOT).as_posix() if path.is_relative_to(train.ROOT) else path.as_posix(),
                                **midpoint_hashes), optimizer=optimizer,
                training=dict({key: ledger[key] for key in ("updates", "lives", "visits", "body_ticks")}, **fields),
                probe=scores)


def evaluate(dataset, data, wait_seconds):
    original_eval.ensure_manifest(dataset)
    panel = probe.prepare_panel(dataset)
    require((panel.snapshots, panel.lives, panel.families) == original_midpoint.PANEL_COUNTS and
            panel.sample_sha256 == original_midpoint.PANEL_SHA256, "Changed original midpoint validation panel")
    archived = json.loads(ARCHIVED.read_text(encoding="utf-8"))
    require((archived["format"], archived["manifest_sha256"], archived["training_step"], archived["panel"]["sample_sha256"]) ==
            (original_midpoint.FORMAT, dataset.manifest_sha256, STEP, panel.sample_sha256), "Changed archived midpoint report")
    plan = PairPlan(dataset)
    prefixes = {seed: native_prefix(dataset, seed, plan) for seed in train.SEEDS}
    implementation = {name: bench.fit.digest(Path(module.__file__))
                      for name, module in (("reward", train.reward), ("rollout", bench), ("trainer", train))}
    pending = {condition: condition.prior_path if condition.legacy else data / condition.name
               for condition in train.conditions()}
    results, groups = {}, {}
    total, deadline = len(pending), monotonic() + wait_seconds
    while pending:
        for condition, directory in list(pending.items()):
            if not (directory / f"step{STEP}.pt").is_file():
                continue
            result = score_one(dataset, panel, condition, directory, prefixes[condition.seed], plan, archived, implementation)
            results[condition.name] = result
            group = f"{condition.cohort}/{condition.birth}/{condition.seed}"
            groups.setdefault(group, {})[condition.objective] = condition.name
            del pending[condition]
            print(f"{len(results)}/{total} {condition.name}: joint={result['probe']['both_sites_expected']:.6f}", flush=True)
        if pending:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Missing step-{STEP} checkpoints: {', '.join(case.name for case in pending)}")
            sleep(min(10, remaining))

    pairs = {}
    for key, members in sorted(groups.items()):
        controls = [results[members[objective]] for objective in OBJECTIVES]
        common = ("kind", "initialization", "sha256", "frozen_body_sha256", "frozen_inherited_sha256", "initial_head_sha256")
        require(len({tuple(result["warm_start"][field] for field in common) for result in controls}) == 1,
                f"Initial controllers do not match: {key}")
        per_visit, delayed, joint = (result["probe"] for result in controls)
        pairs[key] = dict(members=members,
                          joint_minus_delayed_sum={score: joint[score] - delayed[score] for score in SCORES},
                          joint_minus_per_visit={score: joint[score] - per_visit[score] for score in SCORES},
                          delayed_sum_minus_per_visit={score: delayed[score] - per_visit[score] for score in SCORES})
    statuses = dict(Counter(result["optimizer"]["status"] for result in results.values()))
    require((len(results), len(pairs), statuses) == (39, 13, {"verified": 30, "not_stored_in_original_checkpoint": 9}),
            "Incomplete midpoint controls or optimizer coverage")
    return dict(format=FORMAT, status="passed", manifest_sha256=dataset.manifest_sha256, training_step=STEP,
                counts=dict(controllers=len(results), matched_groups=len(pairs), adam=statuses), pair_plan_sha256=plan.sha256,
                original_report_sha256=bench.fit.digest(ARCHIVED), implementation_sha256=implementation,
                panel=dict(split="validation", snapshots=panel.snapshots, lives=panel.lives, families=panel.families,
                           sample_sha256=panel.sample_sha256, lived_visits_through_snapshot=panel.lived_visits,
                           replay_batching="compact"), protocol=archived["protocol"],
                paths=dict(sorted(results.items())), pairs=pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--data", type=Path, default=train.DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args(argv)
    if args.output.exists() or args.wait_seconds < 0:
        parser.error("Use a new output path and a nonnegative wait")
    train.configure_threads()
    train.write_json(args.output, evaluate(bench.Dataset(args.root), args.data, args.wait_seconds))
    print(args.output)


if __name__ == "__main__":
    main()
