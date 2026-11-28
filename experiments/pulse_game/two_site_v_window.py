"""Continue the two-site Adam intervention after the sixteen-batch window."""

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

import numpy as np
import torch

from . import two_site_adam_swap as adam
from . import two_site_benchmark as bench
from . import two_site_order_fork as fork
from . import two_site_order_probe as probe
from . import two_site_order_replay as replay
from . import two_site_v_window_anchor as anchors


FORMAT = "pulse-game-two-site-v-window-v1"
DATA_ROOT = replay.ROOT / "data" / "two-site-v-window-v1"
EVIDENCE_ROOT = replay.ROOT / "docs" / "evidence" / "two-site-v-window-v1"
STEPS = (adam.END, 224, adam.FOLLOWUP, adam.STOP)
ORDERS = (None, *adam.PERMUTATION_SEEDS)
PARTNER_ORDERS = ORDERS[:2]


@dataclass(frozen=True)
class Case:
    order: int | None
    early: str
    mode: str

    def __post_init__(self):
        if self.order not in ORDERS or self.early not in adam.SEEDS:
            raise ValueError("Use a registered order and an early second moment source")
        if self.mode not in ("shadow", "partner") or self.mode == "partner" and self.order not in PARTNER_ORDERS:
            raise ValueError("This second moment intervention is not registered for the order")

    @property
    def order_name(self):
        return "original" if self.order is None else f"perm{self.order}"

    @property
    def late(self):
        return "02" if self.early == "01" else "01"

    @property
    def slug(self):
        return f"{self.order_name}-e{self.early}-l{self.late}-{self.mode}"

    @property
    def identity(self):
        return dict(order=self.order_name, early=self.early, late=self.late, mode=self.mode, slug=self.slug)


def registered_cases():
    for order in ORDERS:
        for mode in ("shadow", "partner") if order in PARTNER_ORDERS else ("shadow",):
            for early in adam.SEEDS:
                yield Case(order, early, mode)


def load_start(dataset, case, anchor_root):
    """Load the verified receiving arm and replace only its Adam second moment."""
    anchor = anchors.read_anchor(dataset, case.order, case.early, root=anchor_root)
    state = replay.initialize(dataset, adam.FUTURE_SEED)
    names = adam.optimizer_names(state)
    early_case = adam.Case("01", "01", case.early, case.order)
    tape, tape_spec = adam.training_tape(dataset, early_case)
    if (anchor["step"] != adam.END or anchor["spec"]["slug"] != early_case.slug
            or anchor["spec"]["warm_start"] != state.warm_start
            or anchor["spec"]["manifest_sha256"] != dataset.manifest_sha256
            or any(anchor["spec"][key] != value for key, value in tape_spec.items())):
        raise ValueError("Early checkpoint identity or training data differs")
    adam.validate_updates(anchor["updates"], tape, adam.END)
    expected_groups = state.optimizer.state_dict()["param_groups"]
    adam.validate_adam(anchor["optimizer"], expected_groups, names, anchor["head"], adam.END)
    optimizer = deepcopy(anchor["optimizer"])
    replacement = anchor["shadow_v" if case.mode == "shadow" else "whole_v"]
    if replacement.keys() != names.keys():
        raise ValueError("Replacement Adam parameter IDs differ from the receiving arm")
    for index in names:
        optimizer["state"][index]["exp_avg_sq"] = replacement[index].clone()
    adam.validate_adam(optimizer, expected_groups, names, anchor["head"], adam.END)
    state.head.load_state_dict(anchor["head"], strict=True)
    state.optimizer.load_state_dict(optimizer)
    state.step = adam.END
    adam.assert_frozen(state)
    if (not fork.exact(state.head.state_dict(), anchor["head"])
            or not fork.exact(state.optimizer.state_dict(), optimizer)):
        raise ValueError("Loaded intervention differs from its verified input tensors")
    identity_checks = dict(head=True, exp_avg=True, step=True, param_groups=True,
                           replacement_exp_avg_sq=True)
    spec = dict(format=FORMAT, **case.identity, permutation_seed=case.order,
                birth=replay.BIRTH, start=adam.START, intervention_step=adam.END, stop=adam.STOP,
                manifest_sha256=dataset.manifest_sha256, warm_start=state.warm_start,
                anchor=adam.hash_path(anchors.anchor_path(case.order, case.early, root=anchor_root)),
                early_provenance=anchor["checks"], intervention_identity_verified=identity_checks,
                optimizer_groups=anchor["spec"]["optimizer_groups"], **tape_spec)
    return state, spec, names, tape, anchor["updates"]


def runtime_record():
    return dict(torch_version=str(torch.__version__), numpy_version=np.__version__,
                torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads())


def checkpoints(directory):
    return {step: adam.checkpoint_path(directory, step) for step in STEPS}


def totals(updates):
    width = adam.END - adam.START
    return dict(window=adam.training_totals(updates[:width]), suffix=adam.training_totals(updates[width:]),
                full_future=adam.training_totals(updates))


def train(dataset, case, directory, anchor_root):
    run_path = directory / "run.json"
    if run_path.exists():
        return
    state, spec, names, tape, updates = load_start(dataset, case, anchor_root)
    runtime = runtime_record()
    paths = checkpoints(directory)
    available = [step for step, path in paths.items() if path.exists()]
    if available != list(STEPS[:len(available)]):
        raise ValueError(f"Missing intermediate checkpoints in {directory}")
    saved = []
    for step in available:
        path = paths[step]
        record = adam.read_checkpoint(path, state, spec, names, tape, step)
        if record["runtime"] != runtime or record["updates"][:len(updates)] != updates:
            raise ValueError(f"Checkpoint runtime or previous updates differ: {path}")
        if step == adam.END and (not fork.exact(state.head.state_dict(), record["head"])
                                 or not fork.exact(state.optimizer.state_dict(), record["optimizer"])):
            raise ValueError(f"Step 208 does not reproduce the intervention state: {path}")
        state.head.load_state_dict(record["head"], strict=True)
        state.optimizer.load_state_dict(record["optimizer"])
        state.step, updates = step, record["updates"]
        adam.assert_frozen(state)
        saved.append(dict(step=step, **adam.hash_path(path)))
    if not available:
        saved.append(adam.save_checkpoint(directory, state, spec, names, updates, runtime))
    print(f"{case.slug} start={state.step}", flush=True)
    for step, (source_step, batch) in enumerate(tape[state.step - adam.START:], state.step + 1):
        if source_step != step:
            raise ValueError(f"Suffix must replay path 01 unchanged, got {source_step} at {step}")
        result = replay.train_step(state, batch)
        if state.step != step:
            raise ValueError(f"Optimizer and training tape step disagree at {step}")
        updates.append(dict(step=step, original_step=source_step, scenario=batch["scenario"],
                            case_ids_sha256=replay.batch_identity(batch), **asdict(result)))
        if step in paths:
            adam.validate_updates(updates, tape, step)
            saved.append(adam.save_checkpoint(directory, state, spec, names, updates, runtime))
            print(f"{case.slug} step={step} batch_successes={result.successes}", flush=True)
    adam.write_json(run_path, dict(spec=spec, runtime=runtime, checkpoints=saved, updates=updates,
                                  totals=totals(updates)))


def early_probe(case, spec):
    """Find the previously scored factual receiver at the shared step 208."""
    early = adam.Case("01", "01", case.early, case.order)
    if case.early == "02":
        path = adam.EVIDENCE_ROOT / f"{early.slug}.json"
        record = adam.read_json(path)
        expected = record["training"]["spec"]
        if (expected["slug"] != early.slug or expected["manifest_sha256"] != spec["manifest_sha256"]
                or expected["ordered_block_ids_sha256"] != spec["ordered_block_ids_sha256"]):
            raise ValueError(f"Unexpected early path provenance: {path}")
        panel_hash, measures = record["validation_panel_sha256"], record["measures"]
    elif case.order is None:
        path = replay.DEFAULT_EVIDENCE_ROOT / f"probe-{adam.FUTURE_SEED}.json"
        record = adam.read_json(path)
        if record["manifest_sha256"] != spec["manifest_sha256"]:
            raise ValueError(f"Unexpected early path data: {path}")
        panel_hash = record["sample_sha256"]
        measures = [dict(step=row["checkpoint"]["step"], probe=row["probe"]) for row in record["scores"]]
    else:
        path = (replay.ROOT / "data" / "two-site-order-v1" / "forks" / f"{adam.START}-{adam.END}"
                / f"r{adam.FUTURE_SEED}-d{adam.FUTURE_SEED}-perm{case.order}" / "scores.json")
        record = adam.read_json(path)
        expected = record["training"]
        if (expected["permutation_seed"] != case.order or expected["manifest_sha256"] != spec["manifest_sha256"]
                or expected["ordered_block_ids_sha256"] != spec["ordered_block_ids_sha256"]):
            raise ValueError(f"Unexpected early path provenance: {path}")
        panel_hash, measures = record["validation_panel_sha256"], record["measures"]
    if panel_hash != adam.PANEL_SHA256:
        raise ValueError(f"Early path used a different validation panel: {path}")
    point, = (point for point in measures if point["step"] == adam.END)
    return point["probe"], adam.hash_path(path)


def measure(dataset, case, directory, evidence, anchor_root):
    if evidence.exists():
        return
    run_path = directory / "run.json"
    run = adam.read_json(run_path)
    state, spec, names, tape, _ = load_start(dataset, case, anchor_root)
    # The archived provenance maps integer steps to files. JSON renders those keys as strings.
    json_spec = json.loads(json.dumps(spec))
    if run["spec"] != json_spec or [row["step"] for row in run["checkpoints"]] != list(STEPS):
        raise ValueError(f"Training case provenance differs: {run_path}")
    if run["totals"] != totals(run["updates"]):
        raise ValueError(f"Training totals disagree with complete update log: {run_path}")
    reference, reference_file = early_probe(case, spec)
    panel = probe.prepare_panel(dataset)
    if panel.sample_sha256 != adam.PANEL_SHA256 or (panel.snapshots, panel.lives, panel.families) != (852, 852, 213):
        raise ValueError("Validation panel differs from the prior two-site study")
    measures = []
    for checkpoint in run["checkpoints"]:
        step = checkpoint["step"]
        path = adam.checkpoint_path(directory, step)
        if checkpoint != dict(step=step, **adam.hash_path(path)):
            raise ValueError(f"Training checkpoint has changed: {path}")
        record = adam.read_checkpoint(path, state, spec, names, tape, step)
        if record["runtime"] != run["runtime"] or record["updates"] != run["updates"][:step - adam.START]:
            raise ValueError(f"Checkpoint disagrees with recorded training: {path}")
        if step == adam.END and (not fork.exact(state.head.state_dict(), record["head"])
                                 or not fork.exact(state.optimizer.state_dict(), record["optimizer"])):
            raise ValueError(f"Step 208 does not reproduce the intervention state: {path}")
        state.head.load_state_dict(record["head"], strict=True)
        adam.assert_frozen(state)
        metrics = probe.score_panel(state.model, state.head.eval(), panel)
        measures.append(dict(step=step, head_checkpoint_sha256=checkpoint["sha256"], probe=metrics))
        if step == adam.END:
            if metrics.keys() != reference.keys():
                raise ValueError("Step 208 probe fields differ from the early control")
            differences = {key: abs(metrics[key] - value) for key, value in reference.items()}
            for key, difference in differences.items():
                tolerance = 0 if key in ("snapshots", "families", "lives") else (
                    .001 if key.endswith("_degrees") else 1e-6)
                if difference > tolerance:
                    raise ValueError(f"Step 208 differs from the early control at {key}: {difference}")
            measures[-1]["early_control"] = dict(reference=reference_file, abs_difference=differences)
        print(f"{case.slug} step={step} both_sites={metrics['both_sites_expected']:.6f}", flush=True)
    adam.write_json(evidence, dict(format=FORMAT, **case.identity, training=run, training_record=adam.hash_path(run_path),
                                   validation_panel_sha256=panel.sample_sha256, measures=measures))


def run_all(args):
    """Queue each registered arm once as its immutable early checkpoint becomes available."""
    logs = args.data_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    pending = [case for case in registered_cases() if not (args.evidence_root / f"{case.slug}.json").exists()]
    active, failures = [], []
    deadline = monotonic() + args.anchor_wait_seconds
    worker_env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    try:
        while pending or active:
            for job in active[:]:
                case, worker, path = job
                code = worker.poll()
                if code is not None:
                    active.remove(job)
                    print(f"{case.slug} exit={code} log={path}", flush=True)
                    if code != 0:
                        failures.append(case.slug)
            for case in pending[:]:
                if len(active) >= args.jobs:
                    break
                if not anchors.anchor_path(case.order, case.early, root=args.anchor_root).exists():
                    continue
                path = logs / f"{case.slug}.log"
                command = [sys.executable, "-m", __spec__.name, "run", "--case", case.slug,
                           "--root", str(args.root), "--data-root", str(args.data_root),
                           "--evidence-root", str(args.evidence_root), "--anchor-root", str(args.anchor_root)]
                with path.open("ab") as log:
                    worker = subprocess.Popen(command, cwd=replay.ROOT, env=worker_env,
                                              stdout=log, stderr=subprocess.STDOUT)
                active.append((case, worker, path))
                pending.remove(case)
                print(f"{case.slug} pid={worker.pid}", flush=True)
            if pending and not active and monotonic() >= deadline:
                failures.extend(case.slug for case in pending)
                break
            if pending or active:
                sleep(2)
    finally:
        for _, worker, _ in active:
            worker.terminate()
        for _, worker, _ in active:
            worker.wait()
    if failures:
        raise RuntimeError(f"Cases failed or lacked anchors: {', '.join(failures)}")


def main(argv=None):
    cases = {case.slug: case for case in registered_cases()}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "measure", "run", "run-all"))
    parser.add_argument("--case", choices=cases)
    parser.add_argument("--root", type=Path, default=bench.DEFAULT_ROOT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--evidence-root", type=Path, default=EVIDENCE_ROOT)
    parser.add_argument("--anchor-root", type=Path, default=anchors.DATA_ROOT)
    parser.add_argument("--jobs", type=int, default=10, choices=range(1, 11))
    parser.add_argument("--anchor-wait-seconds", type=int, default=1800)
    args = parser.parse_args(argv)
    for name in ("root", "data_root", "evidence_root", "anchor_root"):
        setattr(args, name, getattr(args, name).resolve())
    if args.action == "run-all":
        run_all(args)
        return
    if args.case is None:
        parser.error("--case is required for one-arm operations")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dataset = bench.Dataset(args.root)
    case = cases[args.case]
    directory = args.data_root / case.slug
    if args.action in ("train", "run"):
        train(dataset, case, directory, args.anchor_root)
    if args.action in ("measure", "run"):
        measure(dataset, case, directory, args.evidence_root / f"{case.slug}.json", args.anchor_root)


if __name__ == "__main__":
    main()
