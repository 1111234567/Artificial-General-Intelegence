"""Seal and audit the four unchanged birth-732 training trajectories."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from . import cross_write_replica as replica


practice = replica.practice
store = practice.store
BIRTH = replica.BIRTH
TAPES = (34701, 34702)
KINDS = replica.KINDS
STRIDE = 5
STEPS = tuple(range(0, practice.STEPS + 1, STRIDE))
DIR = practice.ROOT / "data/learning-fork-20261121/path"
EVIDENCE = practice.ROOT / "docs/evidence/learning-fork-20261121"
PLAN = EVIDENCE / "path-plan.md"
REGISTRATION = EVIDENCE / "path-replay-protocol.json"
AUDIT = EVIDENCE / "path-replay-audit.json"
DIGEST = replica.DIGEST


def checkpoint_path(tape, kind, step):
    if tape not in TAPES or kind not in KINDS or step not in STEPS:
        raise ValueError(f"Unknown training checkpoint {kind}/{tape}/{step}")
    return DIR / f"{kind}-{tape}" / f"{step:03d}.pt"


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def register():
    old_spec, old_registration = replica.register()
    geometry = read_json(practice.EVIDENCE / "replica-geometry.json")["rows"]
    old_paths = {
        f"{kind}/{tape}": DIGEST(replica.path(tape, kind))
        for kind, tape in product(KINDS, TAPES)
    }
    for name, digest in old_paths.items():
        if digest != geometry[name]["checkpoint"]:
            raise ValueError(f"Registered old terminal checkpoint changed: {name}")
    spec = dict(
        plan=DIGEST(PLAN), source=DIGEST(__file__), birth=BIRTH,
        old_registration=old_registration, old_terminals=old_paths,
        initial=old_spec["initial"], steps=list(STEPS), device="cpu",
        torch=str(torch.__version__), numpy=np.__version__, intraop=1, interop=1,
        step_semantics="Checkpoint t follows t completed updates",
    )
    if not REGISTRATION.is_file():
        store._write_json(REGISTRATION, spec)
    if read_json(REGISTRATION) != spec:
        raise ValueError("Path replay registration differs from the current inputs")
    return spec, DIGEST(REGISTRATION)


def checkpoint_key(tape, kind, step, registration):
    return dict(registration=registration, tape=tape, kind=kind, step=step)


def load_saved(tape, kind, step, registration=None):
    """Load an atomic checkpoint on CPU with its last block of update records."""
    registration = DIGEST(REGISTRATION) if registration is None else registration
    saved = torch.load(checkpoint_path(tape, kind, step), weights_only=True, map_location="cpu")
    if saved["key"] != checkpoint_key(tape, kind, step, registration):
        raise ValueError(f"Incompatible replay checkpoint {kind}/{tape}/{step}")
    return saved


def load(tape, kind, step):
    """Return frozen body, trainable head, restored Adam and checkpoint SHA256."""
    spec, registration = register()
    model, head = replica.start(spec)
    optimizer = practice.prior.new_optimizer(head)
    saved = load_saved(tape, kind, step, registration)
    head.load_state_dict(saved["head"], strict=True)
    optimizer.load_state_dict(saved["opt"])
    replica.verify_frozen(model, head, spec)
    return model, head, optimizer, DIGEST(checkpoint_path(tape, kind, step))


def assert_exact(actual, expected, name):
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or actual.dtype != expected.dtype or not torch.equal(actual, expected):
            raise ValueError(f"Tensor differs at {name}")
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Dictionary keys differ at {name}")
        for key in expected:
            assert_exact(actual[key], expected[key], f"{name}/{key}")
    elif isinstance(expected, (tuple, list)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise ValueError(f"Sequence differs at {name}")
        for index, (current, saved) in enumerate(zip(actual, expected, strict=True)):
            assert_exact(current, saved, f"{name}/{index}")
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"Scalar differs at {name}: {actual!r} vs {expected!r}")


def old_run(tape, kind, spec):
    path = replica.path(tape, kind)
    if DIGEST(path) != spec["old_terminals"][f"{kind}/{tape}"]:
        raise ValueError(f"Old terminal changed for {kind}/{tape}")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    key = dict(registration=spec["old_registration"], tape=tape, kind=kind, body=BIRTH)
    if saved["key"] != key or saved["step"] != practice.STEPS:
        raise ValueError(f"Invalid old terminal for {kind}/{tape}")
    return saved


def verify_block(saved, old, end):
    start = max(0, end - STRIDE)
    assert_exact(saved["ledger"], old["ledger"][start:end], f"ledger/{start + 1}..{end}")
    assert_exact(saved["logs"], old["logs"][start:end], f"metrics/{start + 1}..{end}")


def train(tape, kind):
    spec, registration = register()
    old = old_run(tape, kind, spec)
    model, head = replica.start(spec)
    optimizer = practice.prior.new_optimizer(head)
    previous_sha = None
    last = -1
    for step in STEPS:
        path = checkpoint_path(tape, kind, step)
        if not path.is_file():
            break
        saved = load_saved(tape, kind, step, registration)
        assert_exact(saved["previous"], previous_sha, f"provenance/{step}")
        verify_block(saved, old, step)
        previous_sha, last = DIGEST(path), step
    if last >= 0:
        saved = load_saved(tape, kind, last, registration)
        head.load_state_dict(saved["head"], strict=True)
        optimizer.load_state_dict(saved["opt"])
        replica.verify_frozen(model, head, spec)

    def seal(step, ledger, logs):
        nonlocal previous_sha
        replica.verify_frozen(model, head, spec)
        path = checkpoint_path(tape, kind, step)
        if path.exists():
            raise ValueError(f"Unexpected later checkpoint after a gap: {path}")
        saved = dict(key=checkpoint_key(tape, kind, step, registration), previous=previous_sha,
                     head=head.state_dict(), opt=optimizer.state_dict(), ledger=ledger, logs=logs)
        verify_block(saved, old, step)
        if step == practice.STEPS:
            assert_exact(saved["head"], old["head"], "terminal/head")
            assert_exact(saved["opt"], old["opt"], "terminal/Adam")
        store._atomic(path, lambda temporary: torch.save(saved, temporary))
        previous_sha = DIGEST(path)
        print(kind, tape, step, previous_sha, flush=True)

    if last < 0:
        seal(0, [], [])
    ledger, logs = [], []
    for step in range(max(last, 0) + 1, practice.STEPS + 1):
        sampled, metrics = practice.update(model, head, optimizer, tape, step, kind)
        ledger.append(sampled)
        logs.append(metrics)
        if step % STRIDE == 0:
            seal(step, ledger, logs)
            ledger, logs = [], []


def audit_lane(tape, kind, spec, registration):
    old = old_run(tape, kind, spec)
    model, head = replica.start(spec)
    adam_initial = practice.prior.new_optimizer(head).state_dict()
    previous_sha = None
    hashes = {}
    for step in STEPS:
        saved = load_saved(tape, kind, step, registration)
        assert_exact(saved["previous"], previous_sha, f"provenance/{step}")
        verify_block(saved, old, step)
        if step == 0:
            assert_exact(saved["head"], head.state_dict(), "initial/head")
            assert_exact(saved["opt"], adam_initial, "initial/Adam")
        head.load_state_dict(saved["head"], strict=True)
        replica.verify_frozen(model, head, spec)
        previous_sha = hashes[str(step)] = DIGEST(checkpoint_path(tape, kind, step))
    assert_exact(saved["head"], old["head"], "terminal/head")
    assert_exact(saved["opt"], old["opt"], "terminal/Adam")
    return dict(checkpoints=hashes, old_terminal=spec["old_terminals"][f"{kind}/{tape}"],
                ledger_updates=practice.STEPS, ledger_fields=6, visits=practice.STEPS * practice.BATCH * 6,
                metric_values=practice.STEPS * 4, exact_terminal_head=True, exact_terminal_adam=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tape", type=int, choices=TAPES)
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if (args.tape is None) != (args.kind is None):
        parser.error("Use --tape and --kind together")
    spec, registration = register()
    if args.tape is not None:
        train(args.tape, args.kind)
        return

    def launch(case):
        kind, tape = case
        path = checkpoint_path(tape, kind, 0)
        path.parent.mkdir(parents=True, exist_ok=True)
        with (path.parent / "replay.log").open("a", encoding="utf8") as log:
            subprocess.run([sys.executable, "-m", __spec__.name, "--tape", str(tape), "--kind", kind],
                           cwd=Path(practice.ROOT), stdout=log, stderr=subprocess.STDOUT, check=True)

    cases = tuple(product(KINDS, TAPES))
    if not args.audit:
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(launch, cases))
    audit = {f"{kind}/{tape}": audit_lane(tape, kind, spec, registration) for kind, tape in cases}
    store._write_json(AUDIT, dict(protocol=registration, by_lane=audit))


if __name__ == "__main__":
    main()
