"""Verify all paired-credit training and prior native controls against the source panel."""

import argparse
from collections import Counter
from pathlib import Path
import json

import torch

from . import two_site_pair_train as study


CHECKPOINT_STEPS = {"initial.pt": 0, f"step{study.MIDPOINT}.pt": study.MIDPOINT, "final.pt": study.STEPS}
DEFAULT_REPORT = study.EVIDENCE / "training.json"


def order_receipts(dataset, plan, seed):
    order = study.StreamOrder()
    ticks, actions = 0, 0
    scenarios = Counter()
    steps = {0: (0, 0, 0, {}, order.hashes())}
    for step, batch in enumerate(study.train_batches(dataset, seed), start=1):
        order.record(batch, *plan.indices(batch))
        count, visits = batch["site"].shape
        actions += count * visits
        ticks += count * visits * (study.bench.PRE_TICKS + 6 + batch["window"])
        scenarios[batch["scenario"]] += count
        if step in CHECKPOINT_STEPS.values():
            steps[step] = len(order.cases), actions, ticks, dict(scenarios), order.hashes()
    if (step, len(order.cases), actions) != (study.STEPS, study.prior.LIVES, study.prior.ACTIONS):
        raise ValueError(f"Incomplete independent stream traversal for seed {seed}")
    return steps


def check_outcomes(training, objective):
    lives, visits, wins = (training[key] for key in ("lives", "visits", "successes"))
    cells = training["pair_outcomes"]
    if set(cells) != set(study.CELLS) or min(cells.values()) < 0 or sum(cells.values()) != lives:
        raise ValueError("The four realized pair cells do not account for all lives")
    neither, new_only, old_only, both = (cells[key] for key in study.CELLS)
    mixed = old_only + new_only
    other_wins = wins - 2 * both - mixed
    other_losses = visits - 2 * lives - other_wins
    if min(other_wins, other_losses) < 0:
        raise ValueError("Pair receipts cannot be reconciled against physical visit receipts")
    physical_sum = 2 * wins - visits
    if objective == "per_visit":
        expected = {"-1": visits - wins, "1": wins}
        outer_sum = physical_sum
    elif objective == "delayed_sum":
        expected = {"-2": neither, "-1": other_losses, "0": lives + mixed, "1": other_wins, "2": both}
        outer_sum = physical_sum
    else:
        expected = {"-2": lives - both, "-1": other_losses, "0": lives, "1": other_wins, "2": both}
        outer_sum = physical_sum - 2 * mixed
    if (training["physical_reward_sum"] != physical_sum or training["outer_reward_sum"] != outer_sum or
            training["outer_reward_counts"] != {key: value for key, value in expected.items() if value}):
        raise ValueError("The loss ledger does not match the physical receipts and realized pair cells")


def check_training(training, condition, order, step, pair_plan_sha256):
    lives, visits, ticks, scenarios, digests = order
    if condition.legacy:
        digests = {key: value for key, value in digests.items() if key != "ordered_pair_indices_sha256"}
    specification = dict(split="train", requested_epochs=1, batch_size=study.BATCH_SIZE, seed=condition.seed,
                         arm="native", lr=study.LR, exploration=study.EXPLORATION, updates=step,
                         changed_lives=0, changed_visits=0, changed_lives_by_scenario={},
                         lives_by_scenario=scenarios, trainable_parameters=526, **digests)
    if step or condition.legacy:
        specification.update(lives=lives, visits=visits, body_ticks=ticks)
    if not condition.legacy:
        specification.update(objective=condition.objective, pair_plan_sha256=pair_plan_sha256)
    if {key: training[key] for key in specification} != specification:
        raise ValueError("Checkpoint differs from the matched training budget or native order")
    if step and not 0 <= training["successes"] <= visits:
        raise ValueError("Invalid physical success count")
    if step and not condition.legacy:
        check_outcomes(training, condition.objective)
        total = {}
        if training["outcomes_by_scenario"].keys() != scenarios.keys():
            raise ValueError("Outcome ledger does not cover each trained scenario")
        for name, counts in training["outcomes_by_scenario"].items():
            if counts["lives"] != scenarios[name]:
                raise ValueError(f"Scenario {name} has a different case budget")
            check_outcomes(counts, condition.objective)
            study.add_counts(total, counts)
        if {key: training[key] for key in total} != study.finalize_counts(total):
            raise ValueError("Per-scenario physical receipts do not reconstruct the overall ledger")


def check_condition(dataset, condition, output_root, initialization, order, plan):
    bench = study.bench
    directory = condition.prior_path if condition.legacy else output_root / condition.name
    receipt_path = directory / "run.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf8"))
    if (receipt["birth"] != condition.birth or receipt["manifest_sha256"] != dataset.manifest_sha256 or
            (receipt["torch_threads"], receipt["torch_interop_threads"]) != (1, 1)):
        raise ValueError("Training provenance differs from the registered source or execution settings")
    expected_source = initialization
    if condition.legacy:
        required_keys = {"kind", "initialization", "sha256", "frozen_body_sha256",
                         "frozen_inherited_sha256", "initial_head_sha256"}
        expected_source = {key: value for key, value in initialization.items() if key in required_keys}
    elif receipt["cohort"] != condition.cohort or receipt["objective"] != condition.objective:
        raise ValueError("Checkpoint cohort or objective differs from the registered condition")
    if receipt["warm_start"] != expected_source:
        raise ValueError("Initial head, inherited weights or prior source do not match")

    checkpoints = {}
    for filename, step in CHECKPOINT_STEPS.items():
        path = directory / filename
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model, head, birth = bench.load_checkpoint(path, dataset)
        restored_head_hash = bench.fit.state_digest(head.state_dict())
        file_hash = bench.fit.digest(path)
        checkpoint = receipt["checkpoints"][filename]
        if (checkpoint != dict(sha256=file_hash, head_sha256=restored_head_hash, updates=step) or
                saved["head_sha256"] != restored_head_hash or birth != condition.birth or
                saved["warm_start"] != expected_source or
                bench.fit.state_digest(model.state_dict()) != initialization["frozen_body_sha256"] or
                bench.fit.state_digest(head.inherited.state_dict()) != initialization["frozen_inherited_sha256"]):
            raise ValueError(f"Checkpoint and archived receipt differ: {path}")
        if not condition.legacy and any(saved[field] != receipt[field]
                                        for field in ("cohort", "objective", "implementation_sha256")):
            raise ValueError(f"Checkpoint training identity differs from its archived receipt: {path}")
        check_training(saved["training"], condition, order[step], step, plan.sha256)
        if step == 0 and restored_head_hash != initialization["initial_head_sha256"]:
            raise ValueError("Checkpoint zero does not reproduce the registered initial state")
        if step == study.MIDPOINT and not condition.legacy:
            states = saved["optimizer"]["state"].values()
            state_steps = {int(state["step"].item()) for state in states}
            if not states or state_steps != {step}:
                raise ValueError("Midpoint optimizer state has an incorrect update count")
        if step == study.STEPS and (saved["training"] != receipt["training"] or
                                    restored_head_hash != receipt["head_sha256"] or
                                    restored_head_hash == initialization["initial_head_sha256"]):
            raise ValueError("Final checkpoint differs from its training receipt or did not learn")
        checkpoints[filename] = dict(path=path.relative_to(study.ROOT).as_posix() if path.is_relative_to(study.ROOT)
                                     else str(path), **checkpoint)

    training = dict(receipt["training"])
    if condition.legacy:
        payoff = 2 * training["successes"] - training["visits"]
        training.update(objective=condition.objective, physical_reward_sum=payoff, outer_reward_sum=payoff,
                        outer_reward_counts={"-1": training["visits"] - training["successes"],
                                             "1": training["successes"]}, pair_outcomes=None)
    return dict(name=condition.name, cohort=condition.cohort, birth=condition.birth, seed=condition.seed,
                objective=condition.objective, provenance="prior_native_run" if condition.legacy else "new_run",
                source=initialization, checkpoints=checkpoints, training=training,
                receipt_path=receipt_path.relative_to(study.ROOT).as_posix() if receipt_path.is_relative_to(study.ROOT)
                else str(receipt_path), receipt_sha256=bench.fit.digest(receipt_path),
                implementation_sha256=receipt.get("implementation_sha256"), elapsed_seconds=receipt["elapsed_seconds"])


def audit(dataset, output_root):
    plan = study.reward.PairPlan(dataset)
    budget = study.expected_budget(dataset)
    orders = {seed: order_receipts(dataset, plan, seed) for seed in study.SEEDS}
    if len({order[study.STEPS][-1]["ordered_case_ids_sha256"] for order in orders.values()}) != len(study.SEEDS):
        raise ValueError("Training shuffles repeat the same order")
    initializations = {}
    runs = []
    for condition in study.conditions():
        key = condition.cohort, condition.birth
        if key not in initializations:
            *_, initializations[key] = study.start(condition)
        try:
            runs.append(check_condition(dataset, condition, output_root, initializations[key], orders[condition.seed], plan))
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            raise ValueError(f"Training audit failed for {condition.name}: {error}") from error
    totals = Counter(run["provenance"] for run in runs)
    if totals != {"new_run": 30, "prior_native_run": 9}:
        raise ValueError("The audit did not cover the registered condition counts")
    implementations = {key: study.bench.fit.digest(Path(mod.__file__)) for key, mod in
                       (("reward", study.reward), ("rollout", study.bench), ("trainer", study))}
    if any(run["implementation_sha256"] != implementations for run in runs if run["provenance"] == "new_run"):
        raise ValueError("New conditions do not share the audited training implementation")
    return dict(status="passed", manifest_sha256=dataset.manifest_sha256, pair_plan_sha256=plan.sha256,
                budget_per_condition=dict(batch_size=study.BATCH_SIZE, lr=study.LR, exploration=study.EXPLORATION,
                                          **budget), conditions=len(runs), condition_provenance=dict(totals),
                new_training_budget={key: value * totals["new_run"] for key, value in budget.items()
                                     if isinstance(value, int)},
                legacy_pair_outcomes="The prior native runs did not save train-time per-pair action outcomes.",
                ordered_pair_indices_sha256="SHA-256 over zero-based old/new index pairs, as little-endian int64s in shuffled case order.",
                runs=runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.bench.DEFAULT_ROOT)
    parser.add_argument("--output-root", type=Path, default=study.DATA)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    study.configure_threads()
    report = audit(study.bench.Dataset(args.root), args.output_root.resolve())
    study.write_json(args.report, report)
    print(f"Audited {report['conditions']} conditions: {args.report}")


if __name__ == "__main__":
    main()
