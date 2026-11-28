"""Train matched native two-site controllers with additive pair bonuses."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from hashlib import sha256
from itertools import islice, product
import json
import os
from pathlib import Path
from struct import pack
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from . import two_site_bonus_reward as reward
from . import two_site_pair_train as original
from .two_site_adam_reference import optimizer_digest


bench = original.bench
ROOT = original.ROOT
DATA = ROOT / "data/two-site-bonus-v1"
EVIDENCE = ROOT / "docs/evidence/two-site-bonus-v1"
Condition = original.Condition
SEEDS = original.SEEDS
BATCH_SIZE, STEPS, MIDPOINT = original.BATCH_SIZE, original.STEPS, original.MIDPOINT
OBJECTIVES = ("linear_bonus", "joint_bonus")
CHECKPOINT_STEPS = {"initial.pt": 0, f"step{MIDPOINT}.pt": MIDPOINT, "final.pt": STEPS}


def conditions():
    """Prioritize the first shuffle at each weak or fresh start."""
    starts = [("warm", birth) for birth in original.WARM_BIRTHS]
    starts.extend(("fresh", birth) for birth in original.FRESH_BIRTHS)
    schedules = [(cohort, birth, SEEDS[0]) for cohort, birth in starts]
    schedules.append(("warm", 731, SEEDS[0]))
    schedules.extend((cohort, birth, SEEDS[1]) for cohort, birth in starts)
    return [Condition(*schedule, objective) for schedule, objective in product(schedules, OBJECTIVES)]


def implementations():
    modules = dict(reward=reward, pair_plan=original.reward, rollout=bench, initialization=original.fresh,
                   order=original.prior, original_trainer=original, trainer=sys.modules[__name__])
    return {key: bench.fit.digest(Path(module.__file__)) for key, module in modules.items()}


class BatchOrder(original.StreamOrder):
    def __init__(self):
        super().__init__()
        self.batches = sha256()

    def record(self, batch, old, new):
        super().record(batch, old, new)
        scenario = batch["scenario"].encode("utf8")
        ids = np.asarray(batch["case_id"], dtype="<u8")
        self.batches.update(pack("<4I", len(scenario), *batch["site"].shape, int(batch["window"])))
        self.batches.update(scenario)
        self.batches.update(ids.tobytes())

    def hashes(self):
        return dict(super().hashes(), ordered_batches_sha256=self.batches.hexdigest())


def update(model, head, live, optimizer, batch, old, new, objective):
    run = bench.run_lives(model, head, batch, exploration=original.EXPLORATION)
    ledger = reward.training_rewards(run.paid, old, new, objective)
    loss = bench.policy_loss(replace(run, paid=ledger))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(live, 2., error_if_nonfinite=True)
    optimizer.step()
    return run, ledger, dict(loss=loss.item(), gradient_norm=norm.item())


def histogram(values):
    doses, counts = np.unique(values, return_counts=True)
    return {f"{dose:g}": int(count) for dose, count in zip(doses, counts, strict=True)}


def empty_counts():
    return dict(lives=0, visits=0, successes=0, body_ticks=0, physical_reward_sum=0, outer_reward_sum=0.0,
                pair_outcomes=Counter(dict.fromkeys(original.CELLS, 0)), outer_reward_counts=Counter(),
                bonus_count=0, bonus_sum=0.0, bonus_counts=Counter())


def batch_counts(run, outer, old, new):
    paid = run.paid.detach().numpy()
    ledger = outer.detach().numpy()
    if not np.isin(paid, (-1, 1)).all():
        raise RuntimeError("Physical receipts must stay in {-1, +1}")
    row = np.arange(len(paid))
    outcomes = 2 * (paid[row, old] == 1) + (paid[row, new] == 1)
    cells = dict(zip(original.CELLS, np.bincount(outcomes, minlength=4).tolist(), strict=True))
    added = ledger - paid
    dose = added[row, new].copy()
    added[row, new] = 0
    if added.any() or not np.isin(dose, (0, .5, 1)).all():
        raise RuntimeError("Unexpected addition outside the registered pair's second visit or dose range")
    return dict(lives=len(paid), visits=paid.size, successes=int((paid > 0).sum()),
                body_ticks=len(paid) * run.ticks_per_life, physical_reward_sum=int(paid.sum()),
                outer_reward_sum=float(ledger.sum(dtype=np.float64)), pair_outcomes=cells,
                outer_reward_counts=histogram(ledger), bonus_count=int(np.count_nonzero(dose)),
                bonus_sum=float(dose.sum(dtype=np.float64)), bonus_counts=histogram(dose))


def metadata_only(checkpoint):
    return {key: value for key, value in checkpoint.items() if key not in {"body", "head", "optimizer"}}


def train(dataset, output, condition):
    """Run the full native budget, with restart from the midpoint's head and Adam."""
    if condition not in conditions():
        raise ValueError(f"Unregistered new-training condition: {condition.name}")
    budget = original.expected_budget(dataset)
    plan = reward.PairPlan(dataset)
    model, head, live, optimizer, start = original.start(condition)
    spec = dict(split="train", requested_epochs=1, batch_size=BATCH_SIZE, seed=condition.seed, arm="native",
                objective=condition.objective, lr=original.LR, exploration=original.EXPLORATION,
                trainable_parameters=526, changed_lives=0, changed_visits=0, changed_lives_by_scenario={},
                pair_plan_sha256=plan.sha256)
    provenance = dict(format=bench.CHECKPOINT_FORMAT, birth=condition.birth, cohort=condition.cohort,
                      objective=condition.objective, manifest_sha256=dataset.manifest_sha256, warm_start=start,
                      initial_optimizer_sha256=optimizer_digest(optimizer.state_dict()),
                      implementation_sha256=implementations())
    clock = perf_counter()
    order = BatchOrder()
    batches = iter(original.train_batches(dataset, condition.seed))
    checkpoints, by_scenario = {}, {}
    total = empty_counts()
    updates, previous_elapsed, last = 0, 0., None

    def record_checkpoint(path, metadata):
        checkpoints[path.name] = dict(sha256=bench.fit.digest(path), head_sha256=metadata["head_sha256"],
                                      body_sha256=metadata["body_sha256"], optimizer_sha256=metadata["optimizer_sha256"],
                                      updates=metadata["training"]["updates"])

    def save(path):
        body, state, adam = model.state_dict(), head.state_dict(), optimizer.state_dict()
        body_digest = bench.fit.state_digest(body)
        if (body_digest != start["frozen_body_sha256"] or
                bench.fit.state_digest(head.inherited.state_dict()) != start["frozen_inherited_sha256"]):
            raise RuntimeError("Frozen inherited parameters changed")
        scenarios = {key: original.finalize_counts(counts) for key, counts in sorted(by_scenario.items())}
        training = dict(**spec, updates=updates, **original.finalize_counts(total), **order.hashes(),
                        lives_by_scenario={key: counts["lives"] for key, counts in scenarios.items()},
                        outcomes_by_scenario=scenarios, last_update=last)
        metadata = dict(**provenance, training=training, head_sha256=bench.fit.state_digest(state),
                        body_sha256=body_digest, optimizer_sha256=optimizer_digest(adam),
                        elapsed_seconds=previous_elapsed + perf_counter() - clock)
        payload = dict(metadata, body=body, head=state, optimizer=adam)
        bench.new_output(path, lambda out: torch.save(payload, out))
        record_checkpoint(path, metadata)
        return metadata

    def load(path, step):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        training = saved["training"]
        if ({key: saved[key] for key in provenance} != provenance or
                {key: training[key] for key in spec} != spec or training["updates"] != step or
                bench.fit.state_digest(saved["head"]) != saved["head_sha256"] or
                bench.fit.state_digest(saved["body"]) != saved["body_sha256"] or
                saved["body_sha256"] != start["frozen_body_sha256"] or
                optimizer_digest(saved["optimizer"]) != saved["optimizer_sha256"]):
            raise ValueError(f"Incompatible saved state: {path}")
        record_checkpoint(path, saved)
        return saved

    def check_order(training, path):
        if any(training[key] != value for key, value in order.hashes().items()):
            raise ValueError(f"Saved stream differs from a fresh traversal: {path}")

    def finish(metadata):
        training = metadata["training"]
        if ({key: training[key] for key in budget} != budget or len(order.cases) != budget["lives"] or
                sum(training["pair_outcomes"].values()) != budget["lives"] or
                training["physical_reward_sum"] != 2 * training["successes"] - budget["visits"] or
                training["outer_reward_sum"] != training["physical_reward_sum"] + training["bonus_sum"]):
            raise RuntimeError("Training did not traverse the registered budget and balance both ledgers")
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
        if (saved["head_sha256"] != start["initial_head_sha256"] or
                saved["optimizer_sha256"] != provenance["initial_optimizer_sha256"]):
            raise ValueError(f"Initial state differs: {initial}")
    else:
        save(initial)
    if middle.exists():
        saved = load(middle, MIDPOINT)
        training = saved["training"]
        for batch in islice(batches, MIDPOINT):
            order.record(batch, *plan.indices(batch))
        check_order(training, middle)
        if final.exists():
            saved = load(final, STEPS)
            for batch in batches:
                order.record(batch, *plan.indices(batch))
            check_order(saved["training"], final)
            return finish(metadata_only(saved))
        head.load_state_dict(saved["head"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        updates = MIDPOINT
        previous_elapsed, last = saved["elapsed_seconds"], training["last_update"]
        for scenario, counts in training["outcomes_by_scenario"].items():
            original.add_counts(by_scenario.setdefault(scenario, {}), counts)
            original.add_counts(total, counts)
        print(f"{condition.name} resumed after {MIDPOINT} updates", flush=True)
    elif final.exists():
        raise ValueError(f"Final checkpoint has no matching midpoint: {output}")

    for batch in batches:
        old, new = plan.indices(batch)
        order.record(batch, old, new)
        run, outer, last = update(model, head, live, optimizer, batch, old, new, condition.objective)
        counts = batch_counts(run, outer, old, new)
        original.add_counts(total, counts)
        original.add_counts(by_scenario.setdefault(batch["scenario"], {}), counts)
        updates += 1
        if updates == MIDPOINT:
            save(middle)
        if updates == 1 or updates % 24 == 0:
            elapsed = previous_elapsed + perf_counter() - clock
            print(f"{condition.name} {updates}/{STEPS} updates in {elapsed:.1f}s", flush=True)

    return finish(save(final))


def launch(data_root, output_root, workers):
    pending = [condition for condition in conditions() if not (output_root / condition.name / "run.json").is_file()]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def run_job(condition):
        log = output_root / "logs" / f"{condition.name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", "-m", __spec__.name, "train", "--root", str(data_root),
                   "--output-root", str(output_root), "--cohort", condition.cohort, "--birth", str(condition.birth),
                   "--seed", str(condition.seed), "--objective", condition.objective]
        with log.open("ab") as out:
            subprocess.run(command, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=env, check=True)
        print(f"{condition.name} completed", flush=True)

    print(f"Starting {len(pending)} pending conditions with up to {workers} workers", flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(run_job, condition): condition for condition in pending}
        for finished in as_completed(jobs):
            condition = jobs[finished]
            try:
                finished.result()
            except subprocess.CalledProcessError as error:
                failures.append(condition.name)
                print(f"{condition.name} failed with exit code {error.returncode}", flush=True)
    if failures:
        raise RuntimeError(f"Training failed for: {', '.join(failures)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "launch"))
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--cohort", choices=original.LANES)
    parser.add_argument("--birth", type=int)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--objective", choices=OBJECTIVES)
    args = parser.parse_args(argv)
    if args.action == "launch":
        launch(args.root.resolve(), args.output_root.resolve(), args.workers)
        return
    condition = Condition(args.cohort, args.birth, args.seed, args.objective)
    if condition not in conditions():
        parser.error("Specify a registered new-training cohort, birth, seed and objective")
    original.configure_threads()
    train(bench.Dataset(args.root), args.output_root / condition.name, condition)


if __name__ == "__main__":
    main()
