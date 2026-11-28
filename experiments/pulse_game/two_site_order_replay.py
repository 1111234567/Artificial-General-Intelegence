"""Replay the original two-site training and record Adam state at four-update intervals."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch

from . import two_site_benchmark as benchmark
from .two_site_data import DEFAULT_ROOT, Dataset


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPLAY_ROOT = ROOT / "data" / "two-site-order-v1" / "replay"
DEFAULT_EVIDENCE_ROOT = ROOT / "docs" / "evidence" / "two-site-order-v1"
ORIGINAL_ROOT = ROOT / "data" / "two-site-training-v1"
FORMAT = "pulse-game-two-site-order-replay-v1"
BIRTH = 732
SEEDS = (37927101, 37927102, 37927103)
BATCH_SIZE = 128
TOTAL_STEPS = 384
SAVE_EVERY = 4
LR = .012
EXPLORATION = .12


@dataclass
class ReplayState:
    model: torch.nn.Module
    head: torch.nn.Module
    optimizer: torch.optim.Adam
    live: list[torch.nn.Parameter]
    warm_start: dict
    manifest_sha256: str
    seed: int
    step: int = 0


@dataclass(frozen=True)
class StepResult:
    loss: float
    gradient_norm: float
    successes: int
    lives: int
    visits: int


def initialize(dataset, seed):
    """Reconstruct the frozen body, the warm-start head, and empty Adam state."""
    model, head, source = benchmark.fit.load_final(BIRTH, benchmark.WARM_START)
    head.train().requires_grad_(True)
    head.inherited.eval().requires_grad_(False)
    live = [value for value in head.parameters() if value.requires_grad]
    optimizer = torch.optim.Adam(live, lr=LR)
    warm_start = dict(kind=benchmark.WARM_START, sha256=source,
                      frozen_body_sha256=benchmark.fit.state_digest(model.state_dict()),
                      frozen_inherited_sha256=benchmark.fit.state_digest(head.inherited.state_dict()))
    return ReplayState(model, head, optimizer, live, warm_start, dataset.manifest_sha256, seed)


def step_batches(dataset, seed, *, start=0, stop=TOTAL_STEPS):
    """Yield original (one-based update, batch) pairs after `start` through `stop`."""
    if not 0 <= start <= stop <= TOTAL_STEPS:
        raise ValueError(f"Invalid training interval: ({start}, {stop}]")
    batches = dataset.batches("train", BATCH_SIZE, shuffle_seed=seed)
    yield from zip(range(start + 1, stop + 1), islice(batches, start, stop), strict=True)


def train_step(state, batch, *, exploration=EXPLORATION):
    """Execute the historical policy update on one batch of whole lives."""
    run = benchmark.run_lives(state.model, state.head, batch, exploration=exploration)
    loss = benchmark.policy_loss(run)
    state.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(state.live, 2., error_if_nonfinite=True)
    state.optimizer.step()
    state.step += 1
    return StepResult(loss.item(), norm.item(), int((run.paid > 0).sum().item()), len(run.paid), run.paid.numel())


def batch_identity(batch):
    """Fingerprint the exact row order using little-endian unsigned 64-bit case IDs."""
    return sha256(np.asarray(batch["case_id"], dtype="<u8").tobytes()).hexdigest()


def checkpoint_path(seed, step, replay_root=DEFAULT_REPLAY_ROOT):
    return Path(replay_root) / str(seed) / f"step-{step:03d}.pt"


def save_step(state, updates, replay_root=DEFAULT_REPLAY_ROOT):
    path = checkpoint_path(state.seed, state.step, replay_root)
    payload = dict(format=FORMAT, birth=BIRTH, seed=state.seed, step=state.step,
                   manifest_sha256=state.manifest_sha256, warm_start=state.warm_start,
                   head=state.head.state_dict(), optimizer=state.optimizer.state_dict(), updates=updates)
    benchmark.new_output(path, lambda out: torch.save(payload, out))
    return path


def _read_step(dataset, seed, step, replay_root):
    path = checkpoint_path(seed, step, replay_root)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    identity = payload["format"], payload["birth"], payload["seed"], payload["step"], payload["manifest_sha256"]
    if identity != (FORMAT, BIRTH, seed, step, dataset.manifest_sha256):
        raise ValueError(f"Replay checkpoint provenance differs: {path}")
    return payload


def load_step(dataset, seed, step, replay_root=DEFAULT_REPLAY_ROOT):
    """Restore head and Adam after `step`, with the next original batch at `step + 1`."""
    payload = _read_step(dataset, seed, step, replay_root)
    state = initialize(dataset, seed)
    if payload["warm_start"] != state.warm_start:
        raise ValueError("Replay checkpoint warm-start provenance differs")
    state.head.load_state_dict(payload["head"], strict=True)
    state.optimizer.load_state_dict(payload["optimizer"])
    state.step = step
    return state


def tensor_bit_equal(left, right):
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    lhs = left.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    rhs = right.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return torch.equal(lhs, rhs)


def _tensor_comparison(replayed, original):
    return {name: name in replayed and name in original and tensor_bit_equal(replayed[name], original[name])
            for name in sorted(replayed.keys() | original.keys())}


def prove_replay(dataset, seed, state, original_path, replay_root=DEFAULT_REPLAY_ROOT):
    """Verify all original endpoint tensors, frozen provenance and training totals."""
    original = torch.load(original_path, map_location="cpu", weights_only=True)
    checkpoints = [dict(step=step, path=str(path.relative_to(Path(replay_root))), sha256=benchmark.fit.digest(path))
                   for step in range(0, TOTAL_STEPS + 1, SAVE_EVERY)
                   for path in (checkpoint_path(seed, step, replay_root),)]
    updates = [row for checkpoint in checkpoints
               for row in _read_step(dataset, seed, checkpoint["step"], replay_root)["updates"]]
    ordered_steps = [row["step"] for row in updates] == list(range(1, TOTAL_STEPS + 1))
    batch_checks = (row["case_ids_sha256"] == batch_identity(batch) and row["scenario"] == batch["scenario"]
                    for row, (_, batch) in zip(updates, step_batches(dataset, seed), strict=True))
    identical_batches = ordered_steps and all(batch_checks)
    grouped = Counter()
    for row in updates:
        grouped[row["scenario"]] += row["lives"]
    replayed_totals = {key: sum(row[key] for row in updates) for key in ("successes", "lives", "visits")}
    replayed_totals.update(updates=len(updates), lives_by_scenario=dict(sorted(grouped.items())),
                          last_update={key: updates[-1][key] for key in ("loss", "gradient_norm")})
    original_totals = {key: original["training"][key] for key in replayed_totals}
    terminal = _read_step(dataset, seed, TOTAL_STEPS, replay_root)
    body = _tensor_comparison(state.model.state_dict(), original["body"])
    head = _tensor_comparison(terminal["head"], original["head"])
    matches = dict(original_provenance=(original["format"] == benchmark.CHECKPOINT_FORMAT
                                        and original["manifest_sha256"] == dataset.manifest_sha256
                                        and original["birth"] == BIRTH and original["warm_start"] == state.warm_start),
                   original_recipe=all(original["training"][key] == value for key, value in dict(
                       split="train", seed=seed, requested_epochs=1, max_updates=None, batch_size=BATCH_SIZE,
                       lr=LR, exploration=EXPLORATION).items()),
                   head=all(head.values()), body=all(body.values()), batches=identical_batches,
                   totals=replayed_totals == original_totals)
    return dict(format=FORMAT, birth=BIRTH, seed=seed, manifest_sha256=dataset.manifest_sha256,
                warm_start=state.warm_start, original_path=str(original_path),
                original_sha256=benchmark.fit.digest(original_path), torch_version=str(torch.__version__),
                numpy_version=np.__version__, torch_threads=torch.get_num_threads(),
                batch_recipe=dict(split="train", epochs=1, batch_size=BATCH_SIZE, shuffle_seed=seed,
                                  fingerprint="SHA-256 of batch case_id in row order as little-endian uint64"),
                verified=all(matches.values()), matches=matches, tensors=dict(body=body, head=head),
                original_totals=original_totals, replayed_totals=replayed_totals,
                checkpoints=checkpoints, updates=updates)


def replay(dataset, seed, replay_root=DEFAULT_REPLAY_ROOT):
    """Continue a previously interrupted replay from the last committed checkpoint."""
    available = [step for step in range(0, TOTAL_STEPS + 1, SAVE_EVERY)
                 if checkpoint_path(seed, step, replay_root).exists()]
    if available:
        start = available[-1]
        if available != list(range(0, start + 1, SAVE_EVERY)):
            raise ValueError(f"Replay of seed {seed} is missing intermediate checkpoints")
        state = load_step(dataset, seed, start, replay_root)
    else:
        state = initialize(dataset, seed)
        save_step(state, [], replay_root)
    print(f"seed={seed} start={state.step} torch={torch.__version__} threads={torch.get_num_threads()}", flush=True)
    updates = []
    for step, batch in step_batches(dataset, seed, start=state.step):
        result = train_step(state, batch)
        updates.append(dict(step=step, scenario=batch["scenario"], case_ids_sha256=batch_identity(batch), **asdict(result)))
        if step % SAVE_EVERY == 0:
            save_step(state, updates, replay_root)
            print(f"seed={seed} step={step}/{TOTAL_STEPS} batch_successes={result.successes}", flush=True)
            updates.clear()
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--replay-root", type=Path, default=DEFAULT_REPLAY_ROOT)
    parser.add_argument("--evidence-root", type=Path, default=DEFAULT_EVIDENCE_ROOT)
    args = parser.parse_args(argv)
    evidence = args.evidence_root / f"replay-{args.seed}.json"
    if evidence.exists():
        parser.error(f"Evidence already exists: {evidence}")
    torch.set_num_threads(1)
    dataset = Dataset(args.root)
    original_path = ORIGINAL_ROOT / f"{BIRTH}-{args.seed}.pt"
    state = replay(dataset, args.seed, args.replay_root)
    report = prove_replay(dataset, args.seed, state, original_path, args.replay_root)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    benchmark.new_output(evidence, lambda out: out.write(payload.encode("utf-8")))
    print(f"seed={args.seed} verified={report['verified']} successes={report['replayed_totals']['successes']}", flush=True)
    if not report["verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
