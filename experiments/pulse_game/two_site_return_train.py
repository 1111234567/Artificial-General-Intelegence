"""Continue the sensory controller with paired native and immediate site schedules."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import two_site_benchmark as bench


BIRTHS = (731, 732, 733, 734, 735, 736)
SEEDS = (37927801, 37927802)
ARMS = ("native", "immediate")
BATCH_SIZE, STEPS, MIDPOINT = 128, 384, 192
LIVES, ACTIONS = 49_152, 589_824
LR, EXPLORATION = .012, .12
DEFAULT_OUTPUT = bench.DEFAULT_ROOT.parent / "two-site-return-v1"


def training_batches(dataset, seed, arm):
    """Yield native/effective inputs from the same ordered case stream in either arm."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    schedule = None
    if arm == "immediate":
        from .two_site_return_schedule import ReturnSchedule

        schedule = ReturnSchedule(dataset)
    for native in dataset.batches("train", BATCH_SIZE, shuffle_seed=seed):
        yield native, dict(native, site=schedule.apply(native)["site"]) if schedule else native


def train(dataset, output, *, birth, seed, arm, start=None, initialization=bench.WARM_START):
    """Train one full arm and publish compatible checkpoints and ordered-case accounting."""
    manifest = dataset.manifest["splits"]["train"]
    scenarios = {name: spec["lives"] for name, spec in manifest["scenarios"].items()}
    if (manifest["lives"] != LIVES or
            sum(spec["lives"] * spec["visits"] for spec in manifest["scenarios"].values()) != ACTIONS):
        raise ValueError("The training panel does not match the registered life and action budget")
    model, head, source = bench.fit.load_final(birth, bench.WARM_START) if start is None else start
    model.eval().requires_grad_(False)
    head.train().requires_grad_(True)
    head.inherited.eval().requires_grad_(False)
    live = [value for value in head.parameters() if value.requires_grad]
    optimizer = torch.optim.Adam(live, lr=LR)
    body_hash = bench.fit.state_digest(model.state_dict())
    inherited_hash = bench.fit.state_digest(head.inherited.state_dict())
    initial_head_hash = bench.fit.state_digest(head.state_dict())
    warm_start = dict(kind=bench.WARM_START, initialization=initialization, sha256=source,
                      frozen_body_sha256=body_hash, frozen_inherited_sha256=inherited_hash,
                      initial_head_sha256=initial_head_hash)
    output.mkdir(parents=True, exist_ok=False)
    clock = perf_counter()
    updates = lives = visits = wins = ticks = changed_lives = changed_visits = 0
    by_scenario, changes_by_scenario = Counter(), Counter()
    case_order, native_sites, effective_sites = sha256(), sha256(), sha256()
    all_cases = set()
    checkpoints = {}
    last = None

    def save(name):
        body, state = model.state_dict(), head.state_dict()
        if (bench.fit.state_digest(body) != body_hash or
                bench.fit.state_digest(head.inherited.state_dict()) != inherited_hash):
            raise RuntimeError("Frozen inherited parameters changed during training")
        training = dict(split="train", requested_epochs=1, batch_size=BATCH_SIZE, seed=seed, arm=arm,
                        lr=LR, exploration=EXPLORATION, updates=updates, lives=lives, visits=visits,
                        successes=wins, body_ticks=ticks, lives_by_scenario=dict(sorted(by_scenario.items())),
                        changed_lives=changed_lives, changed_visits=changed_visits,
                        changed_lives_by_scenario=dict(sorted(changes_by_scenario.items())),
                        ordered_case_ids_sha256=case_order.hexdigest(), native_sites_sha256=native_sites.hexdigest(),
                        effective_sites_sha256=effective_sites.hexdigest(), last_update=last,
                        trainable_parameters=sum(value.numel() for value in live))
        metadata = dict(format=bench.CHECKPOINT_FORMAT, manifest_sha256=dataset.manifest_sha256, birth=birth,
                        warm_start=warm_start, training=training, head_sha256=bench.fit.state_digest(state))
        path = output / f"{name}.pt"
        bench.new_output(path, lambda out: torch.save(dict(metadata, body=body, head=state), out))
        checkpoints[path.name] = dict(sha256=bench.fit.digest(path), head_sha256=metadata["head_sha256"],
                                      updates=updates)
        return metadata

    save("initial")
    for native, batch in training_batches(dataset, seed, arm):
        if len(batch["case_id"]) != BATCH_SIZE:
            raise ValueError("The training panel yielded a partial batch")
        ids = np.asarray(native["case_id"], dtype="<u8")
        case_order.update(ids.tobytes())
        all_cases.update(ids.tolist())
        native_sites.update(native["site"].tobytes())
        effective_sites.update(batch["site"].tobytes())
        changed = native["site"] != batch["site"]
        changed_rows = int(changed.any(axis=1).sum())
        changed_lives += changed_rows
        changed_visits += int(changed.sum())
        if changed_rows:
            changes_by_scenario[batch["scenario"]] += changed_rows

        run = bench.run_lives(model, head, batch, exploration=EXPLORATION)
        loss = bench.policy_loss(run)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(live, 2., error_if_nonfinite=True)
        optimizer.step()

        updates += 1
        lives += len(run.paid)
        visits += run.paid.numel()
        wins += int((run.paid > 0).sum().item())
        ticks += len(run.paid) * run.ticks_per_life
        by_scenario[batch["scenario"]] += len(run.paid)
        last = dict(loss=loss.item(), gradient_norm=norm.item())
        if updates == MIDPOINT:
            save(f"step{MIDPOINT}")
        if updates == 1 or updates % 24 == 0:
            print(f"{birth}/{seed}/{arm} {updates}/{STEPS} updates in {perf_counter() - clock:.1f}s", flush=True)

    if (updates, lives, visits, len(all_cases)) != (STEPS, LIVES, ACTIONS, LIVES) or by_scenario != scenarios:
        raise RuntimeError("Training did not traverse the complete registered one-pass budget")
    if (arm == "immediate") != (changed_lives > 0):
        raise RuntimeError("Observed site changes are inconsistent with the training arm")
    report = dict(save("final"), checkpoints=checkpoints, elapsed_seconds=perf_counter() - clock,
                  torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads())
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    bench.new_output(output / "run.json", lambda out: out.write(payload.encode("utf-8")))
    return report


def audit_completed_runs(dataset, output_root):
    """Check all full checkpoints, training budgets, inherited weights and paired orders."""
    scenarios = dataset.manifest["splits"]["train"]["scenarios"]
    expected_scenarios = {name: spec["lives"] for name, spec in scenarios.items()}
    expected_ticks = sum(spec["lives"] * spec["visits"] * (bench.PRE_TICKS + 6 + spec["window"])
                         for spec in scenarios.values())
    expected_batches = {}
    for seed, arm in product(SEEDS, ARMS):
        cases, native_sites, effective_sites = sha256(), sha256(), sha256()
        changed_visits = 0
        changes = Counter()
        for native, effective in training_batches(dataset, seed, arm):
            cases.update(np.asarray(native["case_id"], dtype="<u8").tobytes())
            native_sites.update(native["site"].tobytes())
            effective_sites.update(effective["site"].tobytes())
            changed = native["site"] != effective["site"]
            changed_visits += int(changed.sum())
            changed_lives = int(changed.any(axis=1).sum())
            if changed_lives:
                changes[native["scenario"]] += changed_lives
        expected_batches[seed, arm] = dict(
            ordered_case_ids_sha256=cases.hexdigest(), native_sites_sha256=native_sites.hexdigest(),
            effective_sites_sha256=effective_sites.hexdigest(), changed_lives=sum(changes.values()),
            changed_visits=changed_visits, changed_lives_by_scenario=dict(changes),
        )
    for seed in SEEDS:
        native, immediate = (expected_batches[seed, arm] for arm in ARMS)
        if (native["ordered_case_ids_sha256"] != immediate["ordered_case_ids_sha256"] or
                native["native_sites_sha256"] != immediate["native_sites_sha256"] or
                native["effective_sites_sha256"] == immediate["effective_sites_sha256"]):
            raise ValueError(f"Training routes fail paired-order checks: {seed}")

    runs = []
    for birth in BIRTHS:
        model, head, source = bench.fit.load_final(birth, bench.WARM_START)
        warm_start = dict(kind=bench.WARM_START, initialization=bench.WARM_START, sha256=source,
                          frozen_body_sha256=bench.fit.state_digest(model.state_dict()),
                          frozen_inherited_sha256=bench.fit.state_digest(head.inherited.state_dict()),
                          initial_head_sha256=bench.fit.state_digest(head.state_dict()))
        trainable = sum(value.numel() for name, value in head.named_parameters() if not name.startswith("inherited."))
        for seed, arm in product(SEEDS, ARMS):
            path = output_root / f"{birth}-{seed}-{arm}"
            run = json.loads((path / "run.json").read_text(encoding="utf-8"))
            budget = dict(split="train", requested_epochs=1, batch_size=BATCH_SIZE, seed=seed, arm=arm,
                          lr=LR, exploration=EXPLORATION, updates=STEPS, lives=LIVES, visits=ACTIONS,
                          body_ticks=expected_ticks, lives_by_scenario=expected_scenarios,
                          trainable_parameters=trainable, **expected_batches[seed, arm])
            if (run["birth"] != birth or run["manifest_sha256"] != dataset.manifest_sha256 or
                    run["warm_start"] != warm_start or
                    {key: run["training"][key] for key in budget} != budget or
                    (run["torch_threads"], run["torch_interop_threads"]) != (1, 1)):
                raise ValueError(f"Training budget or provenance differs: {path}")
            for filename, step in (("initial.pt", 0), (f"step{MIDPOINT}.pt", MIDPOINT), ("final.pt", STEPS)):
                checkpoint = run["checkpoints"][filename]
                body, frozen, checkpoint_birth = bench.load_checkpoint(path / filename, dataset)
                if (checkpoint_birth != birth or bench.fit.digest(path / filename) != checkpoint["sha256"] or
                        bench.fit.state_digest(frozen.state_dict()) != checkpoint["head_sha256"] or
                        bench.fit.state_digest(body.state_dict()) != warm_start["frozen_body_sha256"] or
                        bench.fit.state_digest(frozen.inherited.state_dict()) != warm_start["frozen_inherited_sha256"] or
                        checkpoint["updates"] != step):
                    raise ValueError(f"Checkpoint differs: {path / filename}")
            if (run["checkpoints"]["initial.pt"]["head_sha256"] != warm_start["initial_head_sha256"] or
                    run["checkpoints"]["final.pt"]["head_sha256"] != run["head_sha256"] or
                    run["head_sha256"] == warm_start["initial_head_sha256"]):
                raise ValueError(f"Initial or trained head differs: {path}")
            runs.append(run)
    return dict(status="passed", runs=runs, paired_birth_orders=len(BIRTHS) * len(SEEDS),
                total_updates=len(runs) * STEPS, total_lives=len(runs) * LIVES, total_actions=len(runs) * ACTIONS,
                total_sensory_ticks=len(runs) * expected_ticks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT, help="Materialized dataset directory")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--birth", type=int, choices=BIRTHS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--audit-output", type=Path, help="Verify all 24 completed arms and write a new receipt")
    args = parser.parse_args(argv)
    selected = (args.birth, args.seed, args.arm)
    if (args.audit_output and any(selected)) or (not args.audit_output and not all(selected)):
        parser.error("Use --birth, --seed and --arm together, or use --audit-output")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dataset = bench.Dataset(args.root)
    if args.audit_output:
        report = audit_completed_runs(dataset, args.output_root)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        bench.new_output(args.audit_output, lambda out: out.write(payload.encode("utf-8")))
        return
    output = args.output_root / f"{args.birth}-{args.seed}-{args.arm}"
    train(dataset, output, birth=args.birth, seed=args.seed, arm=args.arm)


if __name__ == "__main__":
    main()
