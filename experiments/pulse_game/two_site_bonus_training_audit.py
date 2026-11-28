"""Verify registered bonus training from saved weights, Adam, and the native dataset."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from struct import pack

import numpy as np
import torch

from . import two_site_bonus_train as study


DEFAULT_REPORT = study.EVIDENCE / "training.json"
original = study.original
bench = study.bench


def require(check, message):
    if not check:
        raise ValueError(message)


def report_path(path):
    return path.relative_to(study.ROOT).as_posix() if path.is_relative_to(study.ROOT) else str(path)


def orders(dataset, plan, seed):
    """Walk the underlying native generator independently of the trainer."""
    case_hash, site_hash, pair_hash, batch_hash = (sha256() for _ in range(4))
    seen, budgets = set(), {}

    def snapshot():
        sites = site_hash.hexdigest()
        hashes = dict(ordered_case_ids_sha256=case_hash.hexdigest(), native_sites_sha256=sites,
                      effective_sites_sha256=sites, ordered_pair_indices_sha256=pair_hash.hexdigest(),
                      ordered_batches_sha256=batch_hash.hexdigest())
        return {name: counts.copy() for name, counts in budgets.items()}, hashes

    snapshots = {0: snapshot()}
    step = 0
    for step, batch in enumerate(dataset.batches("train", study.BATCH_SIZE, shuffle_seed=seed), 1):
        case_ids = np.asarray(batch["case_id"], dtype="<u8")
        sites = batch["site"]
        count, visits = sites.shape
        require(count == study.BATCH_SIZE == len(set(case_ids)) and seen.isdisjoint(case_ids),
                f"Duplicate case or non-native batch size in shuffle {seed}, update {step}")
        seen.update(case_ids)
        name, window = batch["scenario"], int(batch["window"])
        name_bytes = name.encode("utf8")
        case_bytes = case_ids.tobytes()
        old, new = plan.indices(batch)
        pairs = np.asarray((old, new), dtype="<i8").T
        case_hash.update(case_bytes)
        site_hash.update(sites.tobytes())
        pair_hash.update(pairs.tobytes())
        batch_hash.update(pack("<IIII", len(name_bytes), count, visits, window) + name_bytes + case_bytes)
        budget = budgets.setdefault(name, Counter())
        budget.update(lives=count, visits=count * visits, body_ticks=count * visits * (bench.PRE_TICKS + 6 + window))
        if step in study.CHECKPOINT_STEPS.values():
            snapshots[step] = snapshot()
    require(step == study.STEPS and len(seen) == original.prior.LIVES, f"Incomplete source stream for shuffle {seed}")
    return snapshots


def check_counts(ledger, objective):
    lives, visits, wins = (ledger[key] for key in ("lives", "visits", "successes"))
    cells = ledger["pair_outcomes"]
    require(set(cells) == set(original.CELLS) and
            all(type(value) is int and value >= 0 for value in (lives, visits, wins, *cells.values())) and
            sum(cells.values()) == lives and 0 <= wins <= visits and 2 * lives <= visits,
            "Pair cells or physical success total are invalid")
    neither, new_only, old_only, both = (cells[key] for key in original.CELLS)
    physical_sum = 2 * wins - visits
    if objective == "linear_bonus":
        mixed = new_only + old_only
        doses = {"0": neither, "0.5": mixed, "1": both}
        bonus_sum = .5 * mixed + both
        values = {"-1": visits - wins - old_only, "-0.5": old_only,
                  "1": wins - new_only - both, "1.5": new_only, "2": both}
    elif objective == "joint_bonus":
        doses = {"0": lives - both, "1": both}
        bonus_sum = float(both)
        values = {"-1": visits - wins, "1": wins - both, "2": both}
    else:
        raise ValueError(f"Unknown bonus objective: {objective}")
    require(wins >= new_only + old_only + 2 * both and visits - wins >= 2 * neither + new_only + old_only,
            "Pair outcomes cannot be part of the certified physical reward total")
    require(ledger["bonus_counts"] == {key: count for key, count in doses.items() if count} and
            ledger["outer_reward_counts"] == {key: count for key, count in values.items() if count} and
            ledger["bonus_count"] == lives - doses["0"],
            "Reward dose or outer histogram cannot be reconstructed from the realized cells")
    require(ledger["physical_reward_sum"] == physical_sum and
            isinstance(ledger["outer_reward_sum"], float) and isinstance(ledger["bonus_sum"], float) and
            ledger["bonus_sum"] == bonus_sum and ledger["outer_reward_sum"] == physical_sum + bonus_sum and
            sum(float(value) * count for value, count in values.items()) == ledger["outer_reward_sum"],
            "Outer or physical reward sum does not balance")


def check_training(training, condition, step, summary, pair_plan_sha256):
    budgets, hashes = summary
    expected = dict(split="train", requested_epochs=1, batch_size=study.BATCH_SIZE,
                    seed=condition.seed, arm="native", objective=condition.objective,
                    lr=original.LR, exploration=original.EXPLORATION, trainable_parameters=526,
                    changed_lives=0, changed_visits=0, changed_lives_by_scenario={}, updates=step,
                    lives_by_scenario={name: counts["lives"] for name, counts in budgets.items()},
                    pair_plan_sha256=pair_plan_sha256, **hashes)
    for key in ("lives", "visits", "body_ticks"):
        expected[key] = sum(counts[key] for counts in budgets.values())
    require(all(training[key] == value for key, value in expected.items()),
            "Saved training differs from the source batch order, pair indices, or native budget")
    check_counts(training, condition.objective)
    outcomes = training["outcomes_by_scenario"]
    require(outcomes.keys() == budgets.keys(), "Scenario coverage differs from the source traversal")
    if step:
        counts = {}
        for name, ledger in outcomes.items():
            require(all(ledger[key] == value for key, value in budgets[name].items()),
                    f"Native case budget differs for scenario {name}")
            check_counts(ledger, condition.objective)
            original.add_counts(counts, ledger)
        require(all(training[key] == value for key, value in original.finalize_counts(counts).items()),
                "Per-scenario ledgers do not reconstruct totals")
        last = training["last_update"]
        require(last.keys() == {"loss", "gradient_norm"} and all(isfinite(value) for value in last.values()),
                "Last update has nonfinite loss or gradient norm")
    else:
        require(training["last_update"] is None, "Initial checkpoint records an executed update")


def check_optimizer(saved, empty, trainable, step):
    adam = saved["optimizer"]
    require(adam["param_groups"] == empty["param_groups"], "Adam configuration or parameter ordering changed")
    require(study.optimizer_digest(adam) == saved["optimizer_sha256"], "Adam fingerprint differs from saved tensors")
    slots = adam["state"]
    if step == 0:
        require(not slots, "Adam has update state before any training")
        return
    indices = [index for group in empty["param_groups"] for index in group["params"]]
    require(slots.keys() == set(indices), "Adam state does not cover all trainable parameters")
    for index, parameter in zip(indices, trainable, strict=True):
        slot = slots[index]
        require(slot.keys() == {"step", "exp_avg", "exp_avg_sq"} and slot["step"].item() == step,
                f"Adam clock or fields differ for parameter {index}")
        for name in ("exp_avg", "exp_avg_sq"):
            value = slot[name]
            require(value.shape == parameter.shape and value.dtype == parameter.dtype and torch.isfinite(value).all(),
                    f"Invalid Adam buffer {name} for parameter {index}")
        require(torch.all(slot["exp_avg_sq"] >= 0), f"Negative Adam second moment for parameter {index}")


def check_condition(dataset, condition, output_root, initialization, order, plan):
    _, _, trainable, optimizer, source = original.start(condition)
    require(source == initialization, "Registered source did not reproduce its initial state")
    empty = optimizer.state_dict()
    directory = output_root / condition.name
    receipt_path = directory / "run.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf8"))
    expected = dict(format=bench.CHECKPOINT_FORMAT, birth=condition.birth, cohort=condition.cohort,
                    objective=condition.objective, manifest_sha256=dataset.manifest_sha256, warm_start=initialization,
                    implementation_sha256=study.implementations(), initial_optimizer_sha256=study.optimizer_digest(empty))
    require(all(receipt[key] == value for key, value in expected.items()) and
            (receipt["torch_threads"], receipt["torch_interop_threads"]) == (1, 1) and
            receipt["checkpoints"].keys() == study.CHECKPOINT_STEPS.keys(),
            "Run identity or thread budget differs from the registered condition")
    checkpoints, stages = {}, {}
    for filename, step in study.CHECKPOINT_STEPS.items():
        path = directory / filename
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model, head, birth = bench.load_checkpoint(path, dataset)
        head_digest = bench.fit.state_digest(head.state_dict())
        body_digest = bench.fit.state_digest(model.state_dict())
        require(birth == condition.birth and saved["head_sha256"] == head_digest and
                saved["body_sha256"] == body_digest == initialization["frozen_body_sha256"] and
                bench.fit.state_digest(head.inherited.state_dict()) == initialization["frozen_inherited_sha256"] and
                all(saved[key] == value for key, value in expected.items()),
                f"Restored model or provenance differs at update {step}")
        require((head_digest == initialization["initial_head_sha256"]) == (step == 0),
                f"Initial state differs or head has not updated at update {step}")
        check_training(saved["training"], condition, step, order[step], plan.sha256)
        check_optimizer(saved, empty, trainable, step)
        checkpoint = dict(sha256=bench.fit.digest(path), head_sha256=head_digest, body_sha256=body_digest,
                          optimizer_sha256=saved["optimizer_sha256"], updates=step)
        require(receipt["checkpoints"][filename] == checkpoint, f"Receipt differs from checkpoint at update {step}")
        if step == study.STEPS:
            require(all(receipt[key] == value for key, value in study.metadata_only(saved).items()),
                    "Run receipt differs from the final checkpoint")
        checkpoints[filename] = dict(path=report_path(path), **checkpoint)
        stages[str(step)] = dict(training=saved["training"], elapsed_seconds=saved["elapsed_seconds"])
    return dict(name=condition.name, cohort=condition.cohort, birth=condition.birth, seed=condition.seed,
                objective=condition.objective, provenance="new_run", source=initialization, checkpoints=checkpoints,
                stages=stages, training=receipt["training"], receipt_path=report_path(receipt_path),
                receipt_sha256=bench.fit.digest(receipt_path), implementation_sha256=receipt["implementation_sha256"],
                elapsed_seconds=receipt["elapsed_seconds"])


def audit(dataset, output_root):
    plan = study.reward.PairPlan(dataset)
    budget = original.expected_budget(dataset)
    order = {seed: orders(dataset, plan, seed) for seed in study.SEEDS}
    require(len({item[study.STEPS][1]["ordered_case_ids_sha256"] for item in order.values()}) == 2,
            "Registered shuffles used the same cases in the same order")
    runs, starts = [], {}
    for condition in study.conditions():
        key = condition.cohort, condition.birth
        if key not in starts:
            starts[key] = original.start(condition)[-1]
        try:
            runs.append(check_condition(dataset, condition, output_root, starts[key], order[condition.seed], plan))
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            raise ValueError(f"Failed bonus audit for {condition.name}: {error}") from error
    require(len(runs) == 26 and len(starts) == 7 and len({run["name"] for run in runs}) == 26,
            "Incomplete or duplicate bonus run set")
    return dict(status="passed", study="two-site-bonus-v1", manifest_sha256=dataset.manifest_sha256,
                pair_plan_sha256=plan.sha256, conditions=len(runs), condition_provenance={"new_run": len(runs)},
                budget_per_condition=dict(batch_size=study.BATCH_SIZE, lr=original.LR,
                                          exploration=original.EXPLORATION, **budget),
                new_training_budget={key: value * len(runs) for key, value in budget.items()
                                     if isinstance(value, int)},
                ordered_batches_sha256="Each batch contributes scenario byte length, row count, visit count, and "
                "window as four little-endian uint32 values, followed by UTF-8 scenario and little-endian uint64 case IDs.",
                ordered_pair_indices_sha256="Zero-based old/new visit indices as pairs of little-endian int64s "
                "in the same shuffled case order.",
                runs=runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--output-root", type=Path, default=study.DATA)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    original.configure_threads()
    result = audit(bench.Dataset(args.root), args.output_root.resolve())
    original.write_json(args.report, result)
    print(f"Audited {result['conditions']} new bonus conditions at {args.report}")


if __name__ == "__main__":
    main()
