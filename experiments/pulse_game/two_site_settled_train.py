"""Retrain native two-site joint controllers with a row-local settled advantage."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch

from . import two_site_pair_train as original
from . import two_site_settled_loss as credit
from .two_site_adam_reference import optimizer_digest


bench = original.bench
ROOT = original.ROOT
DATA = ROOT / "data/two-site-settled-v1"
EVIDENCE = ROOT / "docs/evidence/two-site-settled-v1"
ESTIMATOR = "settled"
STEPS, MIDPOINT = original.STEPS, original.MIDPOINT
CHECKPOINT_STEPS = {"initial.pt": 0, f"step{MIDPOINT}.pt": MIDPOINT, "final.pt": STEPS}


def conditions():
    return [condition for condition in original.conditions() if condition.objective == "joint"]


def name(condition):
    return f"{condition.cohort}-{condition.birth}-{condition.seed}"


def implementations():
    modules = {"reward": original.reward, "rollout": bench, "trainer": original,
               "batches": original.prior, "fresh_initializer": original.fresh,
               "settled_credit": credit, "settled_trainer": sys.modules[__name__]}
    return {key: bench.fit.digest(Path(module.__file__)) for key, module in modules.items()}


def adjustment_counts(run, mask, old, new):
    rows = torch.arange(len(run.paid))
    old, new = torch.as_tensor(old), torch.as_tensor(new)
    old_failed = run.paid[rows, old] == -1
    affected = mask.any(dim=1)
    if not torch.equal(affected, old_failed):
        raise RuntimeError("Unexpected lives received an advantage adjustment")
    offsets = mask.nonzero(as_tuple=True)
    offset_frequency = Counter((offsets[1] - old[offsets[0]]).tolist())
    new_correct = run.paid[rows, new] == 1
    return dict(affected_lives=int(affected.sum()), affected_visits=int(mask.sum()),
                new_only_visits=int(mask[new_correct].sum()), neither_correct_visits=int(mask[~new_correct].sum()),
                visits_by_offset={str(offset): count for offset, count in sorted(offset_frequency.items())})


def update(model, head, live, optimizer, batch, old, new):
    run = bench.run_lives(model, head, batch, exploration=original.EXPLORATION)
    outer = original.reward.training_rewards(run.paid, old, new, "joint")
    loss, mask = credit.settled_policy_loss(run, outer, old, new)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(live, 2., error_if_nonfinite=True)
    optimizer.step()
    return run, outer, adjustment_counts(run, mask, old, new), dict(loss=loss.item(), gradient_norm=norm.item())


def metadata_from(saved):
    return {key: value for key, value in saved.items() if key not in {"body", "head", "optimizer"}}


def train(dataset, output, condition):
    if condition not in conditions():
        raise ValueError(f"Unregistered condition: {condition}")
    budget = original.expected_budget(dataset)
    plan = original.reward.PairPlan(dataset)
    model, head, live, optimizer, warm_start = original.start(condition)
    empty_adam = optimizer.state_dict()
    if empty_adam["state"]:
        raise RuntimeError("Adam must start empty")
    implementation = implementations()
    joint_run_path = original.DATA / condition.name / "run.json"
    joint = json.loads(joint_run_path.read_text(encoding="utf8"))
    spec = dict(split="train", requested_epochs=1, batch_size=original.BATCH_SIZE, seed=condition.seed, arm="native",
                objective="joint", estimator=ESTIMATOR, lr=original.LR, exploration=original.EXPLORATION,
                trainable_parameters=526, changed_lives=0, changed_visits=0, changed_lives_by_scenario={},
                pair_plan_sha256=plan.sha256)
    if (joint["warm_start"] != warm_start or joint["manifest_sha256"] != dataset.manifest_sha256
            or any(joint["training"][key] != value for key, value in spec.items() if key != "estimator")
            or any(implementation[key] != value for key, value in joint["implementation_sha256"].items())):
        raise ValueError(f"Archived joint run differs from the registered setup: {joint_run_path}")
    provenance = dict(format=bench.CHECKPOINT_FORMAT, birth=condition.birth, cohort=condition.cohort,
                      objective="joint", estimator=ESTIMATOR, manifest_sha256=dataset.manifest_sha256,
                      warm_start=warm_start, initial_optimizer_sha256=optimizer_digest(empty_adam),
                      implementation_sha256=implementation,
                      old_joint_run_sha256=bench.fit.digest(joint_run_path))
    clock = perf_counter()
    order = original.StreamOrder()
    batches = iter(original.train_batches(dataset, condition.seed))
    checkpoints, total, by_scenario = {}, {}, {}
    adjusted, adjusted_by_scenario = {}, {}
    updates, previous_elapsed, last = 0, 0., None

    def receipt(path, metadata):
        checkpoints[path.name] = dict(sha256=bench.fit.digest(path), head_sha256=metadata["head_sha256"],
                                      body_sha256=metadata["body_sha256"], optimizer_sha256=metadata["optimizer_sha256"],
                                      updates=metadata["training"]["updates"])

    def save(filename):
        body, state, adam = model.state_dict(), head.state_dict(), optimizer.state_dict()
        body_hash = bench.fit.state_digest(body)
        if (body_hash != warm_start["frozen_body_sha256"] or
                bench.fit.state_digest(head.inherited.state_dict()) != warm_start["frozen_inherited_sha256"]):
            raise RuntimeError("Frozen inherited parameters changed")
        scenarios = {key: original.finalize_counts(counts) for key, counts in sorted(by_scenario.items())}
        credit_summary = original.finalize_counts(adjusted)
        credit_summary["by_scenario"] = {key: original.finalize_counts(counts)
                                         for key, counts in sorted(adjusted_by_scenario.items())}
        training = dict(**spec, updates=updates, **original.finalize_counts(total), **order.hashes(),
                        lives_by_scenario={key: counts["lives"] for key, counts in scenarios.items()},
                        outcomes_by_scenario=scenarios, credit_adjustment=credit_summary, last_update=last)
        metadata = dict(**provenance, training=training, head_sha256=bench.fit.state_digest(state), body_sha256=body_hash,
                        optimizer_sha256=optimizer_digest(adam), elapsed_seconds=previous_elapsed + perf_counter() - clock)
        path = output / filename
        payload = dict(metadata, body=body, head=state, optimizer=adam)
        bench.new_output(path, lambda out: torch.save(payload, out))
        receipt(path, metadata)
        return metadata

    def load(path, step):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        training = saved["training"]
        if ({key: saved[key] for key in provenance} != provenance or
                {key: training[key] for key in spec} != spec or training["updates"] != step or
                bench.fit.state_digest(saved["head"]) != saved["head_sha256"] or
                bench.fit.state_digest(saved["body"]) != saved["body_sha256"] or
                saved["body_sha256"] != warm_start["frozen_body_sha256"] or
                optimizer_digest(saved["optimizer"]) != saved["optimizer_sha256"]):
            raise ValueError(f"Incompatible saved state: {path}")
        receipt(path, saved)
        return saved

    def check_order(training, path):
        if any(training[key] != value for key, value in order.hashes().items()):
            raise ValueError(f"Saved order differs from a fresh traversal: {path}")

    def finish(metadata):
        training = metadata["training"]
        if ({key: training[key] for key in budget} != budget or len(order.cases) != original.prior.LIVES or
                sum(training["pair_outcomes"].values()) != original.prior.LIVES or
                training["physical_reward_sum"] != 2 * training["successes"] - original.prior.ACTIONS or
                any(training[key] != joint["training"][key] for key in order.hashes())):
            raise RuntimeError("Training differs from the registered budget or joint input order")
        report = dict(metadata, checkpoints=checkpoints, torch_threads=torch.get_num_threads(),
                      torch_interop_threads=torch.get_num_interop_threads())
        original.write_json(output / "run.json", report)
        return report

    initial, middle, final = (output / filename for filename in CHECKPOINT_STEPS)
    report_path = output / "run.json"
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf8"))
    if initial.exists():
        saved = load(initial, 0)
        if (saved["head_sha256"] != warm_start["initial_head_sha256"] or
                saved["optimizer_sha256"] != provenance["initial_optimizer_sha256"]):
            raise ValueError(f"Initial state differs: {initial}")
    else:
        save(initial.name)
    if final.exists():
        load(middle, MIDPOINT)
        saved = load(final, STEPS)
        for batch in batches:
            order.record(batch, *plan.indices(batch))
        check_order(saved["training"], final)
        return finish(metadata_from(saved))
    if middle.exists():
        saved = load(middle, MIDPOINT)
        head.load_state_dict(saved["head"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        updates = MIDPOINT
        training = saved["training"]
        previous_elapsed, last = saved["elapsed_seconds"], training["last_update"]
        for batch in islice(batches, MIDPOINT):
            order.record(batch, *plan.indices(batch))
        check_order(training, middle)
        for scenario, counts in training["outcomes_by_scenario"].items():
            original.add_counts(by_scenario.setdefault(scenario, {}), counts)
            original.add_counts(total, counts)
        for scenario, counts in training["credit_adjustment"]["by_scenario"].items():
            original.add_counts(adjusted_by_scenario.setdefault(scenario, {}), counts)
            original.add_counts(adjusted, counts)
        print(f"{name(condition)} resumed after {MIDPOINT} updates", flush=True)

    for batch in batches:
        old, new = plan.indices(batch)
        order.record(batch, old, new)
        run, outer, correction, last = update(model, head, live, optimizer, batch, old, new)
        counts = original.batch_counts(run, outer, old, new)
        scenario = batch["scenario"]
        original.add_counts(total, counts)
        original.add_counts(by_scenario.setdefault(scenario, {}), counts)
        original.add_counts(adjusted, correction)
        original.add_counts(adjusted_by_scenario.setdefault(scenario, {}), correction)
        updates += 1
        if updates == MIDPOINT:
            save(middle.name)
        if updates == 1 or updates % 24 == 0:
            print(f"{name(condition)} {updates}/{STEPS} updates in {previous_elapsed + perf_counter() - clock:.1f}s",
                  flush=True)

    return finish(save(final.name))


def launch(data_root, output_root, workers):
    pending = [condition for condition in conditions() if not (output_root / name(condition) / "run.json").is_file()]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def run_job(condition):
        log = output_root / "logs" / f"{name(condition)}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", "-m", __spec__.name, "train", "--root", str(data_root),
                   "--output-root", str(output_root), "--cohort", condition.cohort, "--birth", str(condition.birth),
                   "--seed", str(condition.seed)]
        with log.open("ab") as out:
            subprocess.run(command, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=env, check=True)
        print(f"{name(condition)} completed", flush=True)

    print(f"Starting {len(pending)} pending conditions with up to {workers} workers", flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(run_job, condition): condition for condition in pending}
        for finished in as_completed(jobs):
            condition = jobs[finished]
            try:
                finished.result()
            except subprocess.CalledProcessError as error:
                failures.append(name(condition))
                print(f"{name(condition)} failed with exit code {error.returncode}", flush=True)
    if failures:
        raise RuntimeError(f"Training failed for: {', '.join(failures)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "launch"))
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--cohort", choices=original.LANES)
    parser.add_argument("--birth", type=int)
    parser.add_argument("--seed", type=int, choices=original.SEEDS)
    args = parser.parse_args(argv)
    if args.action == "launch":
        launch(args.root.resolve(), args.output_root.resolve(), args.workers)
        return
    condition = original.Condition(args.cohort, args.birth, args.seed, "joint")
    if condition not in conditions():
        parser.error("Specify a registered cohort, birth, and seed")
    original.configure_threads()
    train(bench.Dataset(args.root), args.output_root / name(condition), condition)


if __name__ == "__main__":
    main()
