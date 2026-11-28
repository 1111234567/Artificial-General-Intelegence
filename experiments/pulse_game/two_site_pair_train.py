"""Train original-route two-site controllers with paired outer credit."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import islice, product
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from . import two_site_benchmark as bench
from . import two_site_pair_reward as reward
from . import two_site_return_fresh as fresh
from . import two_site_return_train as prior


ROOT = bench.DEFAULT_ROOT.parents[1]
DATA = ROOT / "data/two-site-pair-credit-v1"
EVIDENCE = ROOT / "docs/evidence/two-site-pair-credit-v1"
WARM_BIRTHS = (732, 736)
FRESH_BIRTHS = fresh.BIRTHS
SEEDS = prior.SEEDS
BATCH_SIZE, STEPS, MIDPOINT = prior.BATCH_SIZE, prior.STEPS, prior.MIDPOINT
LR, EXPLORATION = prior.LR, prior.EXPLORATION
LANES = {"warm": (*WARM_BIRTHS, 731), "fresh": FRESH_BIRTHS}
CELLS = ("neither_correct", "new_only", "old_only", "both_correct")


@dataclass(frozen=True)
class Condition:
    cohort: str
    birth: int
    seed: int
    objective: str

    @property
    def name(self):
        return f"{self.cohort}-{self.birth}-{self.seed}-{self.objective}"

    @property
    def legacy(self):
        return self.objective == "per_visit" and (self.cohort == "warm" or self.seed == fresh.SEED)

    @property
    def prior_path(self):
        if self.cohort == "fresh":
            return fresh.DATA / f"{self.birth}-native"
        return prior.DEFAULT_OUTPUT / f"{self.birth}-{self.seed}-native"


def conditions():
    """Order the first shuffle before the second, with warm representatives first."""
    cohorts = [("warm", birth) for birth in (*WARM_BIRTHS, 731)]
    cohorts += [("fresh", birth) for birth in FRESH_BIRTHS]
    return [Condition(cohort, birth, seed, objective)
            for seed, (cohort, birth), objective in product(SEEDS, cohorts, reward.OBJECTIVES)
            if birth != 731 or seed == SEEDS[0]]


def start(condition):
    birth = condition.birth
    if condition.cohort == "fresh":
        model, head, details = fresh.initialize(birth)
        source = details["inherited_source_sha256"]
        initialization = fresh.INITIALIZATION
        details = {key: details[key] for key in ("head_seed", "trainable_at_birth_sha256")}
    else:
        model, head, source = bench.fit.load_final(birth, bench.WARM_START)
        initialization = bench.WARM_START
        details = {}
    model.eval().requires_grad_(False)
    head.train().requires_grad_(True)
    head.inherited.eval().requires_grad_(False)
    state_digest = bench.fit.state_digest
    warm_start = dict(kind=bench.WARM_START, initialization=initialization, sha256=source,
                      source_path=str(bench.fit.path(birth, bench.WARM_START).relative_to(ROOT).as_posix()),
                      frozen_body_sha256=state_digest(model.state_dict()),
                      frozen_inherited_sha256=state_digest(head.inherited.state_dict()),
                      initial_head_sha256=state_digest(head.state_dict()), **details)
    live = [value for value in head.parameters() if value.requires_grad]
    if sum(value.numel() for value in live) != 526:
        raise ValueError("Unexpected trainable sensory parameters")
    return model, head, live, torch.optim.Adam(live, lr=LR), warm_start


def train_batches(dataset, seed):
    for native, batch in prior.training_batches(dataset, seed, "native"):
        if native is not batch or len(native["case_id"]) != BATCH_SIZE:
            raise ValueError("Unexpected edited or partial training batch")
        yield native


def update(model, head, live, optimizer, batch, old, new, objective):
    run = bench.run_lives(model, head, batch, exploration=EXPLORATION)
    rewards = reward.training_rewards(run.paid, old, new, objective)
    loss = bench.policy_loss(replace(run, paid=rewards))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(live, 2., error_if_nonfinite=True)
    optimizer.step()
    return run, rewards, dict(loss=loss.item(), gradient_norm=norm.item())


def batch_counts(run, outer, old, new):
    paid = run.paid.detach().numpy()
    if not np.isin(paid, (-1, 1)).all():
        raise RuntimeError("Physical receipts must stay in {-1, +1}")
    row = np.arange(len(paid))
    outcomes = 2 * (paid[row, old] == 1) + (paid[row, new] == 1)
    cells = dict(zip(CELLS, np.bincount(outcomes, minlength=4).tolist(), strict=True))
    values, frequencies = np.unique(outer.detach().numpy(), return_counts=True)
    return dict(lives=len(paid), visits=paid.size, successes=int((paid > 0).sum()),
                body_ticks=len(paid) * run.ticks_per_life, physical_reward_sum=int(paid.sum()),
                outer_reward_sum=int(outer.detach().sum().item()), pair_outcomes=cells,
                outer_reward_counts={str(int(key)): int(count) for key, count in zip(values, frequencies, strict=True)})


class StreamOrder:
    def __init__(self):
        self.cases = set()
        self.case_order = sha256()
        self.site_order = sha256()
        self.pair_order = sha256()

    def record(self, batch, old, new):
        ids = np.asarray(batch["case_id"], dtype="<u8")
        self.cases.update(ids.tolist())
        self.case_order.update(ids.tobytes())
        self.site_order.update(batch["site"].tobytes())
        self.pair_order.update(np.column_stack((old, new)).astype("<i8").tobytes())

    def hashes(self):
        sites = self.site_order.hexdigest()
        return dict(ordered_case_ids_sha256=self.case_order.hexdigest(), native_sites_sha256=sites,
                    effective_sites_sha256=sites, ordered_pair_indices_sha256=self.pair_order.hexdigest())


def add_counts(total, batch):
    for name, value in batch.items():
        if isinstance(value, dict):
            total.setdefault(name, Counter()).update(value)
        else:
            total[name] = total.get(name, 0) + value


def finalize_counts(total):
    return {name: dict(value) if isinstance(value, Counter) else value for name, value in total.items()}


def write_json(path, value):
    payload = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf8")
    bench.new_output(path, lambda out: out.write(payload))


def configure_threads():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def expected_budget(dataset):
    panel = dataset.manifest["splits"]["train"]
    scenarios = {name: spec["lives"] for name, spec in panel["scenarios"].items()}
    actions = sum(spec["lives"] * spec["visits"] for spec in panel["scenarios"].values())
    ticks = sum(spec["lives"] * spec["visits"] * (bench.PRE_TICKS + 6 + spec["window"])
                for spec in panel["scenarios"].values())
    if (panel["lives"], actions) != (prior.LIVES, prior.ACTIONS):
        raise ValueError("The dataset does not match the registered training budget")
    return dict(updates=STEPS, lives=prior.LIVES, visits=prior.ACTIONS, body_ticks=ticks, lives_by_scenario=scenarios)


def train(dataset, output, condition):
    """Train one matched condition; an interrupted run resumes from the saved Adam state."""
    if condition not in conditions() or condition.legacy:
        raise ValueError(f"No new training registered for {condition.name}")
    budget = expected_budget(dataset)
    plan = reward.PairPlan(dataset)
    model, head, live, optimizer, warm_start = start(condition)
    spec = dict(split="train", requested_epochs=1, batch_size=BATCH_SIZE, seed=condition.seed, arm="native",
                objective=condition.objective, lr=LR, exploration=EXPLORATION, trainable_parameters=526,
                changed_lives=0, changed_visits=0, changed_lives_by_scenario={}, pair_plan_sha256=plan.sha256)
    provenance = dict(format=bench.CHECKPOINT_FORMAT, birth=condition.birth, cohort=condition.cohort,
                      objective=condition.objective, manifest_sha256=dataset.manifest_sha256, warm_start=warm_start,
                      implementation_sha256=dict(reward=bench.fit.digest(Path(reward.__file__)),
                                                 rollout=bench.fit.digest(Path(bench.__file__)),
                                                 trainer=bench.fit.digest(Path(__file__))))
    output.mkdir(parents=True, exist_ok=True)
    clock = perf_counter()
    order = StreamOrder()
    batches = iter(train_batches(dataset, condition.seed))
    checkpoints, total, by_scenario = {}, {}, {}
    updates, previous_elapsed, last = 0, 0., None

    def save(name):
        body, state = model.state_dict(), head.state_dict()
        if (bench.fit.state_digest(body) != warm_start["frozen_body_sha256"] or
                bench.fit.state_digest(head.inherited.state_dict()) != warm_start["frozen_inherited_sha256"]):
            raise RuntimeError("Frozen inherited parameters changed")
        training = dict(**spec, updates=updates, **finalize_counts(total), **order.hashes(),
                        lives_by_scenario={name: counts["lives"] for name, counts in sorted(by_scenario.items())},
                        outcomes_by_scenario={name: finalize_counts(counts) for name, counts in sorted(by_scenario.items())},
                        last_update=last)
        metadata = dict(**provenance, training=training, head_sha256=bench.fit.state_digest(state))
        path = output / f"{name}.pt"
        payload = dict(metadata, body=body, head=state)
        if name == f"step{MIDPOINT}":
            payload.update(optimizer=optimizer.state_dict(), elapsed_seconds=previous_elapsed + perf_counter() - clock)
        bench.new_output(path, lambda out: torch.save(payload, out))
        receipt(path, metadata)
        return metadata

    def receipt(path, metadata):
        checkpoints[path.name] = dict(sha256=bench.fit.digest(path), head_sha256=metadata["head_sha256"],
                                      updates=metadata["training"]["updates"])

    def load(path, step):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        training = saved["training"]
        if ({key: saved[key] for key in provenance} != provenance or
                {key: training[key] for key in spec} != spec or training["updates"] != step or
                bench.fit.state_digest(saved["head"]) != saved["head_sha256"] or
                bench.fit.state_digest(saved["body"]) != warm_start["frozen_body_sha256"]):
            raise ValueError(f"Incompatible saved state: {path}")
        receipt(path, saved)
        return saved

    def finish(metadata):
        training = metadata["training"]
        if ({key: training[key] for key in budget} != budget or len(order.cases) != prior.LIVES or
                sum(training["pair_outcomes"].values()) != prior.LIVES or
                training["physical_reward_sum"] != 2 * training["successes"] - prior.ACTIONS):
            raise RuntimeError("Training did not traverse the registered budget and pair counts")
        report = dict(metadata, checkpoints=checkpoints, elapsed_seconds=previous_elapsed + perf_counter() - clock,
                      torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads())
        write_json(output / "run.json", report)
        return report

    initial = output / "initial.pt"
    middle = output / f"step{MIDPOINT}.pt"
    final = output / "final.pt"
    if (output / "run.json").is_file():
        return json.loads((output / "run.json").read_text(encoding="utf8"))
    if initial.exists():
        saved = load(initial, 0)
        if saved["head_sha256"] != warm_start["initial_head_sha256"]:
            raise ValueError(f"Initial state differs: {initial}")
    else:
        save("initial")
    if final.exists():
        if not middle.exists():
            raise ValueError(f"Final checkpoint has no matching midpoint: {output}")
        load(middle, MIDPOINT)
        saved = load(final, STEPS)
        for batch in batches:
            order.record(batch, *plan.indices(batch))
        if any(saved["training"][key] != value for key, value in order.hashes().items()):
            raise ValueError(f"Saved final case order differs: {final}")
        return finish({key: value for key, value in saved.items() if key not in ("body", "head")})
    if middle.exists():
        saved = load(middle, MIDPOINT)
        head.load_state_dict(saved["head"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        updates = MIDPOINT
        training = saved["training"]
        previous_elapsed, last = saved["elapsed_seconds"], training["last_update"]
        for batch in islice(batches, MIDPOINT):
            order.record(batch, *plan.indices(batch))
        if any(training[key] != value for key, value in order.hashes().items()):
            raise ValueError(f"Saved midpoint case order differs: {middle}")
        by_scenario = {name: {} for name in training["outcomes_by_scenario"]}
        for name, counts in training["outcomes_by_scenario"].items():
            add_counts(by_scenario[name], counts)
            add_counts(total, counts)
        print(f"{condition.name} resumed after {MIDPOINT} updates", flush=True)

    for batch in batches:
        old, new = plan.indices(batch)
        order.record(batch, old, new)
        run, outer, last = update(model, head, live, optimizer, batch, old, new, condition.objective)
        counts = batch_counts(run, outer, old, new)
        add_counts(total, counts)
        add_counts(by_scenario.setdefault(batch["scenario"], {}), counts)
        updates += 1
        if updates == MIDPOINT:
            save(f"step{MIDPOINT}")
        if updates == 1 or updates % 24 == 0:
            print(f"{condition.name} {updates}/{STEPS} updates in {previous_elapsed + perf_counter() - clock:.1f}s",
                  flush=True)

    return finish(save("final"))


def smoke(dataset):
    """Compare one identical stored batch against the unchanged original native trainer."""
    plan = reward.PairPlan(dataset)
    results = []
    for cohort, birth, seed in (("warm", 732, SEEDS[0]), ("fresh", 733, SEEDS[1])):
        condition = Condition(cohort, birth, seed, "per_visit")
        model, head, live, optimizer, source = start(condition)
        native, _ = next(prior.training_batches(dataset, seed, "native"))
        batch = next(train_batches(dataset, seed))
        if not np.array_equal(batch["case_id"], native["case_id"]):
            raise RuntimeError("Case order differs in the paired training entry point")
        reference = bench.run_lives(model, head, native, exploration=EXPLORATION)
        loss = bench.policy_loss(reference)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(live, 2., error_if_nonfinite=True)
        optimizer.step()
        reference_state = bench.fit.state_digest(head.state_dict())
        objectives = {}
        old, new = plan.indices(batch)
        for objective in reward.OBJECTIVES:
            model, head, live, optimizer, same_source = start(condition)
            if same_source != source:
                raise RuntimeError("The smoke test changed its initialization")
            run, outer, last = update(model, head, live, optimizer, batch, old, new, objective)
            state = bench.fit.state_digest(head.state_dict())
            for name in ("paid", "door", "endpoint", "query", "logp", "memory"):
                if not torch.equal(getattr(run, name), getattr(reference, name)):
                    raise RuntimeError(f"The initial physical rollout differs for {objective}: {name}")
            if objective == "per_visit" and (outer is not run.paid or state != reference_state or
                                               last != dict(loss=loss.item(), gradient_norm=norm.item())):
                raise RuntimeError("The per-visit update differs from the original trainer")
            objectives[objective] = dict(**last, head_sha256=state, **batch_counts(run, outer, old, new))
        results.append(dict(cohort=cohort, birth=birth, seed=seed, source=source,
                            objective_accounting=objectives, per_visit_bitwise_unchanged=True))
    return dict(status="passed", manifest_sha256=dataset.manifest_sha256, pair_plan_sha256=plan.sha256, runs=results)


def launch(data_root, output_root, workers):
    registered = [condition for condition in conditions() if not condition.legacy]
    pending = [condition for condition in registered if not (output_root / condition.name / "run.json").is_file()]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def run_job(condition):
        log = output_root / "logs" / f"{condition.name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-u", "-m", __spec__.name, "train", "--root", str(data_root),
               "--output-root", str(output_root), "--cohort", condition.cohort, "--birth", str(condition.birth),
               "--seed", str(condition.seed), "--objective", condition.objective]
        with log.open("ab") as out:
            subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=env, check=True)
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
    parser.add_argument("action", choices=("train", "launch", "smoke"))
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--cohort", choices=LANES)
    parser.add_argument("--birth", type=int)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--objective", choices=reward.OBJECTIVES)
    parser.add_argument("--smoke-output", type=Path, default=EVIDENCE / "training-smoke.json")
    args = parser.parse_args(argv)
    if args.action == "launch":
        launch(args.root.resolve(), args.output_root.resolve(), args.workers)
        return
    configure_threads()
    dataset = bench.Dataset(args.root)
    if args.action == "smoke":
        write_json(args.smoke_output, smoke(dataset))
        return
    condition = Condition(args.cohort, args.birth, args.seed, args.objective)
    if condition not in conditions() or condition.legacy:
        parser.error("Specify a registered new-training cohort, birth, seed and objective")
    train(dataset, args.output_root / condition.name, condition)


if __name__ == "__main__":
    main()
