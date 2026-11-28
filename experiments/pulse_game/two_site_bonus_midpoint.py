"""Verify the bonus study checkpoints and score the registered step-192 panel."""

import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
from time import monotonic, sleep

import torch

from . import two_site_bonus_train as train
from . import two_site_order_probe as probe
from . import two_site_pair_midpoint as archived_midpoint
from . import two_site_return_eval as return_eval
from . import two_site_return_midpoint as registered
from .two_site_adam_reference import optimizer_digest
from .two_site_data_audit import require


FORMAT = "pulse-game-two-site-bonus-midpoint-v1"
ARCHIVE = train.original.EVIDENCE / "midpoint.json"
OUTPUT = train.EVIDENCE / "midpoint.json"
STEP, SCORES = train.MIDPOINT, registered.SCORES
FILENAME = f"step{STEP}.pt"


def verify_prior(dataset, condition, previous, prefix, panel):
    path = train.ROOT / previous["checkpoint"]["path"]
    expected = condition.prior_path if condition.legacy else train.original.DATA / condition.name
    require(path == expected / FILENAME, f"Unregistered per-visit location: {path}")
    for filename, archived_hashes, step in (("initial.pt", previous["initial_checkpoint"], 0),
                                             (FILENAME, previous["checkpoint"], STEP)):
        source = path.with_name(filename)
        start = previous["warm_start"]
        if not step and not condition.legacy:
            raw = torch.load(source, map_location="cpu", weights_only=True)
            ledger, hashes = archived_midpoint.verify_empty_start(dataset, source, raw, condition, start)
        else:
            ledger, hashes = registered.checkpoint(dataset, source, birth=condition.birth, seed=condition.seed,
                                                   arm="native", start=start, step=step)
        require(all(archived_hashes[k] == value for k, value in hashes.items()), f"Archived checkpoint hash differs: {path}")
    keys = ("ordered_case_ids_sha256", "native_sites_sha256", "effective_sites_sha256", "lives_by_scenario")
    if not condition.legacy:
        keys += ("ordered_pair_indices_sha256",)
    fields = {key: prefix[key] for key in keys}
    require(all(ledger[key] == previous["training"][key] == expected for key, expected in fields.items()) and
            not (ledger["changed_lives"] or ledger["changed_visits"]) and
            (previous["probe"]["snapshots"], previous["probe"]["lives"], previous["probe"]["families"]) ==
            (panel.snapshots, panel.lives, panel.families), f"Archived probe or training prefix differs: {path}")
    return dict(previous, measurement="archive_checkpoint_sha256_verified")


def verify_bonus_checkpoint(dataset, path, condition, start, plan_hash, implementation, optimizer_at_birth, step):
    ledger, hashes = registered.checkpoint(dataset, path, birth=condition.birth, seed=condition.seed,
                                           arm="native", start=start, step=step)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    require((raw["cohort"], raw["objective"], raw["implementation_sha256"], raw["initial_optimizer_sha256"],
             raw["body_sha256"], ledger["pair_plan_sha256"], ledger["objective"], ledger["changed_lives"],
             ledger["changed_visits"]) == (condition.cohort, condition.objective, implementation, optimizer_at_birth,
                                          start["frozen_body_sha256"], plan_hash, condition.objective, 0, 0),
            f"Checkpoint objective, initialization, or native pair differs: {path}")
    require(optimizer_digest(raw["optimizer"]) == raw["optimizer_sha256"], f"Adam snapshot digest differs: {path}")
    if not step:
        require(not raw["optimizer"]["state"] and raw["optimizer_sha256"] == optimizer_at_birth,
                f"Initial Adam must be empty: {path}")
    return ledger, hashes, raw


def score_bonus(dataset, path, condition, initialization, prefix, plan_hash, implementation, panel):
    start, optimizer_at_birth = initialization
    initial, initial_hashes, _ = verify_bonus_checkpoint(dataset, path.with_name("initial.pt"), condition, start,
                                                        plan_hash, implementation, optimizer_at_birth, 0)
    ledger, midpoint_hashes, saved = verify_bonus_checkpoint(dataset, path, condition, start, plan_hash,
                                                             implementation, optimizer_at_birth, STEP)
    require(all(ledger[key] == value for key, value in prefix.items()) and
            not initial["lives_by_scenario"], f"Bonus checkpoint prefix differs: {path}")
    cells = ledger["pair_outcomes"]
    mixed, both = cells["old_only"] + cells["new_only"], cells["both_correct"]
    expected_dose = both + (.5 * mixed if condition.objective == "linear_bonus" else 0.)
    expected_active = both + (mixed if condition.objective == "linear_bonus" else 0)
    require(sum(cells.values()) == ledger["lives"] and
            ledger["physical_reward_sum"] == 2 * ledger["successes"] - ledger["visits"] and
            ledger["outer_reward_sum"] == ledger["physical_reward_sum"] + expected_dose and
            ledger["bonus_sum"] == expected_dose and ledger["bonus_count"] == expected_active,
            f"Bonus ledger fails to reconcile with the physical receipts: {path}")
    model, head, birth = train.bench.load_checkpoint(path, dataset)
    require(birth == condition.birth and train.bench.fit.state_digest(head.state_dict()) == midpoint_hashes["head_sha256"],
            f"Restored midpoint differs: {path}")
    optimizer = archived_midpoint.verify_adam(saved, head, path)
    scores = probe.score_panel(model, head, panel, probe=train.bench.probe_sites, columns=SCORES, keep_snapshots=True)
    kept_scores = {key: scores[key] for key in ("snapshots", "lives", "families", *SCORES)}
    return dict(cohort=condition.cohort, birth=condition.birth, shuffle_seed=condition.seed, objective=condition.objective,
                measurement="compact_replay", initial_checkpoint=initial_hashes, warm_start=start,
                checkpoint=dict(path=path.relative_to(train.ROOT).as_posix() if path.is_relative_to(train.ROOT)
                                else path.as_posix(), **midpoint_hashes), optimizer=optimizer,
                training=dict({key: ledger[key] for key in ("updates", "lives", "visits", "body_ticks", "pair_outcomes",
                                                             "bonus_count", "bonus_sum", "outer_reward_sum",
                                                             "physical_reward_sum")}, **prefix), probe=kept_scores)


def training_prefix(dataset, seed, plan):
    order = train.BatchOrder()
    scenarios = Counter()
    for batch in islice(train.original.train_batches(dataset, seed), STEP):
        order.record(batch, *plan.indices(batch))
        scenarios[batch["scenario"]] += len(batch["case_id"])
    require(len(order.cases) == sum(scenarios.values()) == STEP * train.BATCH_SIZE, "Incomplete registered prefix")
    return dict(order.hashes(), lives_by_scenario=dict(scenarios))


def evaluate(dataset, data, wait_seconds):
    return_eval.ensure_manifest(dataset)
    panel = probe.prepare_panel(dataset)
    require((panel.snapshots, panel.lives, panel.families, panel.sample_sha256) ==
            (*registered.PANEL_COUNTS, registered.PANEL_SHA256), "Validation probe panel differs from the registration")
    archive = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    plan = train.reward.PairPlan(dataset)
    require((archive["format"], archive["status"], archive["manifest_sha256"], archive["pair_plan_sha256"],
             archive["training_step"], archive["panel"]["sample_sha256"]) ==
            (archived_midpoint.FORMAT, "passed", dataset.manifest_sha256, plan.sha256, STEP, panel.sample_sha256),
            "Archived midpoint report differs from the registered experiment")
    prefixes = {seed: training_prefix(dataset, seed, plan) for seed in train.SEEDS}
    initializations, paths, groups = {}, {}, {}
    pending = train.conditions()
    for case in pending:
        group = f"{case.cohort}/{case.birth}/{case.seed}"
        members = groups.setdefault(group, {})
        members[case.objective] = case.name
        if "per_visit" not in members:
            control = train.Condition(case.cohort, case.birth, case.seed, "per_visit")
            paths[control.name] = verify_prior(dataset, control, archive["paths"][control.name], prefixes[case.seed], panel)
            members[control.objective] = control.name
        key = case.cohort, case.birth
        if key not in initializations:
            _, _, _, optimizer, start = train.original.start(case)
            initializations[key] = start, optimizer_digest(optimizer.state_dict())

    implementation = train.implementations()
    deadline = monotonic() + wait_seconds
    while pending:
        for case in pending[:]:
            path = data / case.name / FILENAME
            if not path.is_file():
                continue
            paths[case.name] = score_bonus(dataset, path, case, initializations[case.cohort, case.birth], prefixes[case.seed],
                                          plan.sha256, implementation, panel)
            pending.remove(case)
            both = paths[case.name]["probe"]["both_sites_expected"]
            print(f"{len(paths)}/39 {case.name}: joint={both:.6f}", flush=True)
        if pending:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Missing step-{STEP} checkpoints: {', '.join(case.name for case in pending)}")
            sleep(min(10, remaining))

    comparisons = (("joint_bonus", "linear_bonus"), ("joint_bonus", "per_visit"), ("linear_bonus", "per_visit"))
    pairs = {}
    for key, members in sorted(groups.items()):
        require(set(members) == set(train.reward.OBJECTIVES), f"Incomplete comparison: {key}")
        states = [paths[slug]["warm_start"] for slug in members.values()]
        common = ("sha256", "frozen_body_sha256", "frozen_inherited_sha256", "initial_head_sha256", "initialization")
        require(len({tuple(state[k] for k in common) for state in states}) == 1, f"Initial controllers do not match: {key}")
        pairs[key] = dict(members=members, **{
            f"{right}_minus_{left}": {score: paths[members[right]]["probe"][score] - paths[members[left]]["probe"][score]
                                      for score in SCORES}
            for right, left in comparisons
        })
    measurements = Counter(record["measurement"] for record in paths.values())
    require((len(paths), len(pairs), dict(measurements)) ==
            (39, 13, {"archive_checkpoint_sha256_verified": 13, "compact_replay": 26}), "Incomplete midpoint comparisons")
    return dict(format=FORMAT, status="passed", manifest_sha256=dataset.manifest_sha256, training_step=STEP,
                counts=dict(controllers=len(paths), matched_groups=len(pairs), measurements=dict(measurements)),
                pair_plan_sha256=plan.sha256, archived_midpoint_sha256=train.bench.fit.digest(ARCHIVE),
                implementation_sha256=implementation, panel=archive["panel"], protocol=archive["protocol"],
                paths=dict(sorted(paths.items())), pairs=pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=train.bench.DEFAULT_ROOT)
    parser.add_argument("--data", type=Path, default=train.DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args(argv)
    if args.output.exists() or args.wait_seconds < 0:
        parser.error("Use a new output path and a nonnegative wait")
    train.original.configure_threads()
    train.original.write_json(args.output, evaluate(train.bench.Dataset(args.root), args.data.resolve(), args.wait_seconds))
    print(args.output)


if __name__ == "__main__":
    main()
