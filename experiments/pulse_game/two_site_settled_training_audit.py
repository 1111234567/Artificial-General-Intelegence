"""Audit settled training against the raw native stream and matched joint checkpoints."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from . import two_site_pair_training_audit as prior_audit
from . import two_site_settled_train as study


original = study.original
bench = study.bench


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def path_for_report(path):
    return path.relative_to(study.ROOT).as_posix() if path.is_relative_to(study.ROOT) else str(path)


def independent_order(dataset, plan, seed):
    seen = set()
    ids_hash, sites_hash, pairs_hash = sha256(), sha256(), sha256()
    budgets = Counter()
    limits = {}

    def snapshot():
        scenarios = {name: histogram[1] for name, histogram in limits.items()}
        site_digest = sites_hash.hexdigest()
        order = dict(ordered_case_ids_sha256=ids_hash.hexdigest(), native_sites_sha256=site_digest,
                     effective_sites_sha256=site_digest, ordered_pair_indices_sha256=pairs_hash.hexdigest())
        return (len(seen), budgets["visits"], budgets["ticks"], scenarios, order), {
            name: histogram.copy() for name, histogram in limits.items()}

    prefix = {0: snapshot()}
    stream = dataset.batches("train", original.BATCH_SIZE, shuffle_seed=seed)
    for step, batch in enumerate(stream, start=1):
        ids = batch["case_id"]
        old, new = plan.indices(batch)
        lives, visits = batch["site"].shape
        verify(lives == original.BATCH_SIZE and len(set(ids)) == lives and seen.isdisjoint(ids),
               f"Repeated case or unexpected native batch size at step {step}")
        seen.update(ids)
        ids_hash.update(np.asarray(ids, dtype="<u8").tobytes())
        sites_hash.update(batch["site"].tobytes())
        pairs_hash.update(np.array([old, new], dtype="<i8").T.tobytes())
        budgets["visits"] += lives * visits
        budgets["ticks"] += lives * visits * (bench.PRE_TICKS + 6 + batch["window"])
        histogram = limits.setdefault(batch["scenario"], Counter())
        histogram.update({offset: int((new - old >= offset).sum()) for offset in range(1, visits)})
        if step in (study.MIDPOINT, study.STEPS):
            prefix[step] = snapshot()
    verify(step == study.STEPS and len(seen) == original.prior.LIVES and budgets["visits"] == original.prior.ACTIONS,
           f"Incomplete native training order for {seed}")
    return prefix


def check_adjustment(summary, ledger, capacity):
    freq = {int(offset): count for offset, count in summary["visits_by_offset"].items()}
    cells = ledger["pair_outcomes"]
    affected = cells["neither_correct"] + cells["new_only"]
    verify(summary["affected_lives"] == freq.get(1, 0) == affected,
           "Adjusted lives must be exactly the two failed-old cells")
    verify(summary["affected_visits"] == sum(freq.values()) ==
           summary["new_only_visits"] + summary["neither_correct_visits"],
           "Offset and physical-cell correction counts do not reconstruct the total")
    max_gap = max(offset for offset, eligible in capacity.items() if eligible)
    for cell in ("new_only", "neither_correct"):
        verify(cells[cell] <= summary[f"{cell}_visits"] <= cells[cell] * max_gap,
               f"Adjusted visit count cannot be explained by cell {cell}")
    verify(set(freq) == set(range(1, max(freq, default=0) + 1)) and
           all(0 < count <= min(capacity[offset], freq.get(offset - 1, count)) for offset, count in freq.items()),
           "Adjustment extends beyond an opportunity or skips a visit in the settled window")


def check_optimizer(saved, empty, live, step):
    adam = saved["optimizer"]
    verify(study.optimizer_digest(adam) == saved["optimizer_sha256"], "Adam hash differs from checkpoint")
    verify(adam["param_groups"] == empty["param_groups"], "Adam options or parameter order changed")
    rows = adam["state"]
    if step == 0:
        verify(not rows and saved["optimizer_sha256"] == study.optimizer_digest(empty),
               "Checkpoint zero must have newly initialized empty Adam state")
        return
    ids = [index for group in adam["param_groups"] for index in group["params"]]
    verify(rows.keys() == set(ids), "Adam state does not cover every trainable parameter")
    for index, parameter in zip(ids, live, strict=True):
        row = rows[index]
        verify(row.keys() == {"step", "exp_avg", "exp_avg_sq"} and row["step"].item() == step,
               f"Adam clock differs for parameter {index}")
        for field in ("exp_avg", "exp_avg_sq"):
            value = row[field]
            verify(value.shape == parameter.shape and value.dtype == parameter.dtype and torch.isfinite(value).all(),
                   f"Adam {field} invalid for parameter {index}")
        verify(torch.all(row["exp_avg_sq"] >= 0), f"Adam second moment is negative for parameter {index}")


def check_condition(dataset, plan, orders, condition, output_root, implementation):
    model, _, live, optimizer, warm_start = original.start(condition)
    empty = optimizer.state_dict()
    old = prior_audit.check_condition(dataset, condition, original.DATA, warm_start,
                                      {step: data[0] for step, data in orders.items()}, plan)
    verify(all(implementation[key] == value for key, value in old["implementation_sha256"].items()),
           "Archived joint implementation fingerprint differs from the original source")
    directory = output_root / study.name(condition)
    receipt_path = directory / "run.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf8"))
    verify(receipt["estimator"] == study.ESTIMATOR and receipt["objective"] == old["objective"] == "joint" and
           receipt["implementation_sha256"] == implementation and receipt["old_joint_run_sha256"] == old["receipt_sha256"]
           and receipt["initial_optimizer_sha256"] == study.optimizer_digest(empty), "Receipt uses different training provenance")
    verify((receipt["torch_threads"], receipt["torch_interop_threads"]) == (1, 1), "Thread counts exceed the experiment plan")

    checkpoints, stages = {}, {}
    for filename, step in study.CHECKPOINT_STEPS.items():
        path = directory / filename
        saved = torch.load(path, map_location="cpu", weights_only=True)
        old_path = study.ROOT / old["checkpoints"][filename]["path"]
        archived = torch.load(old_path, map_location="cpu", weights_only=True)
        training = saved["training"]
        for key in ("format", "birth", "cohort", "objective", "manifest_sha256", "warm_start"):
            verify(saved[key] == receipt[key] == archived[key], f"Training identity differs from archived joint at {step}: {key}")
        for key in ("estimator", "implementation_sha256", "initial_optimizer_sha256", "old_joint_run_sha256"):
            verify(saved[key] == receipt[key], f"Checkpoint run provenance differs at {step}: {key}")
        prior_audit.check_training(training, condition, orders[step][0], step, plan.sha256)
        verify(training["estimator"] == study.ESTIMATOR, f"Unexpected loss estimator at {step}")
        verify(all(training[key] == archived["training"][key] for key in orders[step][0][-1]),
               f"Actual case, site or pair ordering differs from joint at {step}")
        check_optimizer(saved, empty, live, step)
        if step == study.MIDPOINT:
            verify(saved["optimizer"]["param_groups"] == archived["optimizer"]["param_groups"],
                   "Adam layout differs from the independently saved joint midpoint")
        loaded_model, loaded_head, birth = bench.load_checkpoint(path, dataset)
        body_digest = bench.fit.state_digest(loaded_model.state_dict())
        head_digest = bench.fit.state_digest(loaded_head.state_dict())
        verify(birth == condition.birth and head_digest == saved["head_sha256"] and
               body_digest == saved["body_sha256"] == warm_start["frozen_body_sha256"] == bench.fit.state_digest(model.state_dict()),
               f"Restored head or frozen body differs at step {step}")
        verify((head_digest == old["checkpoints"]["initial.pt"]["head_sha256"]) == (step == 0),
               f"The head did not start at the same weights or change from them at step {step}")
        stage = study.metadata_from(saved)
        checkpoint = dict(sha256=bench.fit.digest(path), head_sha256=head_digest, body_sha256=body_digest,
                          optimizer_sha256=saved["optimizer_sha256"], updates=step)
        verify(checkpoint == receipt["checkpoints"][filename], f"Checkpoint and run receipt differ at step {step}")
        correction = training["credit_adjustment"]
        if step:
            limits = orders[step][1]
            aggregate, capacity = {}, Counter()
            verify(correction["by_scenario"].keys() == limits.keys(), "Credit audit is missing a scenario")
            for scenario, summary in correction["by_scenario"].items():
                check_adjustment(summary, training["outcomes_by_scenario"][scenario], limits[scenario])
                original.add_counts(aggregate, summary)
                capacity.update(limits[scenario])
            overall = {key: value for key, value in correction.items() if key != "by_scenario"}
            verify(original.finalize_counts(aggregate) == overall, "Per-scenario corrections do not reconstruct the total")
            check_adjustment(overall, training, capacity)
        else:
            verify(correction == {"by_scenario": {}} and training["last_update"] is None,
                   "Initial checkpoint contains completed adjustments or update statistics")
        if step == study.STEPS:
            verify(all(receipt[key] == value for key, value in stage.items()), "Final checkpoint differs from the run receipt")
        checkpoints[filename] = dict(path=path_for_report(path), **checkpoint)
        stages[str(step)] = dict(training=training, elapsed_seconds=stage["elapsed_seconds"],
                                 old_joint_training=archived["training"],
                                 old_joint_optimizer_sha256=study.optimizer_digest(archived["optimizer"])
                                 if "optimizer" in archived else None)

    return dict(name=study.name(condition), cohort=condition.cohort, birth=condition.birth, seed=condition.seed,
                objective="joint", estimator=study.ESTIMATOR, source=warm_start, checkpoints=checkpoints,
                initial_optimizer_sha256=study.optimizer_digest(empty), stages=stages, training=receipt["training"],
                receipt_path=path_for_report(receipt_path), receipt_sha256=bench.fit.digest(receipt_path),
                old_joint=dict(receipt_path=old["receipt_path"], receipt_sha256=old["receipt_sha256"],
                               checkpoints=old["checkpoints"]), elapsed_seconds=receipt["elapsed_seconds"])


def audit(dataset, output_root):
    budget = original.expected_budget(dataset)
    plan = original.reward.PairPlan(dataset)
    implementation = study.implementations()
    orders = {seed: independent_order(dataset, plan, seed) for seed in original.SEEDS}
    verify(len({results[study.STEPS][0][-1]["ordered_case_ids_sha256"] for results in orders.values()}) == len(orders),
           "The registered training orders repeat the same case sequence")
    runs = []
    for condition in study.conditions():
        try:
            runs.append(check_condition(dataset, plan, orders[condition.seed], condition, output_root, implementation))
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            raise ValueError(f"Training audit failed for {study.name(condition)}: {error}") from error
    verify(len(runs) == len({run["name"] for run in runs}) == 13, "The audit did not cover 13 distinct training conditions")
    return dict(status="passed", study="two-site-settled-v1", conditions=len(runs), manifest_sha256=dataset.manifest_sha256,
                pair_plan_sha256=plan.sha256, implementation_sha256=implementation,
                budget_per_condition=dict(batch_size=original.BATCH_SIZE, lr=original.LR,
                                          exploration=original.EXPLORATION, **budget),
                new_training_budget={key: value * len(runs) for key, value in budget.items() if isinstance(value, int)},
                credit_window="old < t <= new, after physical old-site failure. +2 enters only that row's advantage.",
                ordered_pair_indices_sha256="SHA-256 of old/new pairs in shuffled case order as little-endian int64s.",
                adam_comparison="Empty state independently initialized from the original setup. The archived joint midpoint provides an independent Adam layout check.",
                runs=runs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--output-root", type=Path, default=study.DATA)
    parser.add_argument("--report", type=Path, default=study.EVIDENCE / "training.json")
    args = parser.parse_args(argv)
    original.configure_threads()
    report = audit(bench.Dataset(args.root), args.output_root.resolve())
    original.write_json(args.report, report)
    print(f"Audited {report['conditions']} conditions: {args.report}")


if __name__ == "__main__":
    main()
