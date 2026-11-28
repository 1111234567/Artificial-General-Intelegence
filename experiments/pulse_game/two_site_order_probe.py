"""Track the validation two-site probe through a training replay."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, fields
import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import torch
from torch.nn import functional as F

from . import two_site_benchmark as benchmark


ev, fit, stream = benchmark.ev, benchmark.fit, benchmark.stream
REPLAY_FORMAT = "pulse-game-two-site-order-replay-v1"
REPORT_FORMAT = "pulse-game-two-site-order-probe-v1"
PROBE_COLUMNS = ("new_site_expected", "old_site_expected", "both_sites_expected", "same_door_expected",
                 "effective_read_abs_cosine", "effective_read_acute_angle_degrees")


@dataclass(frozen=True)
class PrefixBatch:
    scenario: str
    window: int
    sites: torch.Tensor
    best: torch.Tensor
    shown: torch.Tensor
    starts: torch.Tensor
    draws: torch.Tensor
    goals: torch.Tensor
    site_flip: torch.Tensor
    room_flip: torch.Tensor
    sample_ids: np.ndarray
    probe_rows: tuple[torch.Tensor, ...]
    selected_rows: tuple[torch.Tensor, ...]
    active_after: tuple[int, ...]


@dataclass(frozen=True)
class Panel:
    batches: tuple[PrefixBatch, ...]
    snapshots: int
    lives: int
    families: int
    lived_visits: int
    sample_sha256: str
    manifest_sha256: str


def prepare_panel(dataset, batch_size=None, *, preserve_batches=False):
    """Find benchmark-eligible opposing maps before replay and discard all later visits."""
    if batch_size is None:
        batch_size = 128 if preserve_batches else 256
    groups = defaultdict(list)
    samples = []
    for index, batch in enumerate(dataset.batches("validation", batch_size)):
        dual = benchmark.metric_masks(batch, dual=True)["dual_probe"]
        mask = dual & (batch["best"][..., 0] != batch["best"][..., 1])
        row, visit = np.nonzero(mask)
        if not len(row):
            continue
        samples.extend(zip(batch["family_id"][row], batch["case_id"][row], visit, strict=True))
        include = np.ones(len(mask), dtype=bool) if preserve_batches else mask.any(1)
        group = index if preserve_batches else None
        # The original-sized counterfactual batch can also contain same-door snapshots.
        probe_mask = (dual & mask.any(0)) if preserve_batches else mask
        groups[batch["scenario"], batch["window"], mask.shape[1], group].append({
            **{name: batch[name][include] for name in ("site", "best", "visual_best", "starts", "draws", "goal",
                                                       "site_flip", "room_flip", "family_id", "case_id")},
            "mask": mask[include],
            "probe_mask": probe_mask[include],
        })
    if not samples:
        raise ValueError("Validation split has no eligible snapshots with opposite best doors")

    batches = []
    lived_visits = 0
    goal_orders = torch.tensor(ev.WORLD.GOAL_ORDERS, dtype=torch.float32)
    for (scenario, window, visits, _), parts in groups.items():
        data = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
        last = np.where(data["mask"], np.arange(visits), -1).max(1)
        if preserve_batches:
            last[:] = last.max()
        lived_visits += int((last + 1).sum())
        order = np.argsort(-last, kind="stable")
        for first in range(0, len(order), batch_size):
            idx = order[first:first + batch_size]
            limit = int(last[idx[0]]) + 1
            mask = data["probe_mask"][idx, :limit]
            probe_rows = tuple(torch.from_numpy(np.flatnonzero(mask[:, t])) for t in range(limit))
            selected_rows = tuple(torch.from_numpy(data["mask"][idx[rows.numpy()], t])
                                  for t, rows in enumerate(probe_rows))
            active_after = tuple(int(np.count_nonzero(last[idx] > t)) for t in range(limit))

            def tensor(name, dtype=torch.long):
                return torch.as_tensor(data[name][idx], dtype=dtype)

            ids = np.column_stack((data["family_id"][idx], data["case_id"][idx]))
            batches.append(PrefixBatch(scenario, window, tensor("site")[:, :limit], tensor("best")[:, :limit],
                                       tensor("visual_best")[:, :limit], tensor("starts")[:, :limit],
                                       tensor("draws", torch.float32)[:, :limit], goal_orders[tensor("goal")],
                                       tensor("site_flip"), tensor("room_flip"), ids, probe_rows, selected_rows,
                                       active_after))
    sample_ids = np.asarray(sorted(samples), dtype="<u8")
    return Panel(tuple(batches), len(samples), len(np.unique(sample_ids[:, 1])), len(np.unique(sample_ids[:, 0])),
                 lived_visits, ev.hash_arrays((sample_ids,)), dataset.manifest_sha256)


def effective_read(head, keys, write_logits):
    """Differentiate the door logit w.r.t. the incoming two-dimensional memory."""
    # With the trace fixed the sensory write is affine, with linear part I-g kk^T.
    gates = head.inherited.rate.sigmoid() * write_logits.sigmoid()
    vector = keys[-1]
    for key, gate in zip(keys.flip(0), gates.flip(0), strict=True):
        vector = vector - (gate * (key * vector).sum(1))[:, None] * key
    return vector


@torch.no_grad()
def read_site(model, head, state, trace, memory, scene, site):
    """Integrate both internal queries with the same sensory read as the benchmark."""
    copied = type(state)(*(getattr(state, part.name).clone() for part in fields(state)))
    ready, query, left, pre, _ = stream.prepare(model, copied, scene, site, state.h.new_zeros((len(scene), 2)),
                                                forced_query=0)
    right = ev.SITES.body.try_side(model, ready, 1 - query.side)
    _, copied_memory, (keys, _, write_logits) = head.run(trace.clone(), memory.clone(), pre, None)
    contribution = (keys[-1] * copied_memory).sum(1)
    left_right = (head.inherited.native_gain * model.logit(left.final) + contribution).sigmoid()
    right_right = (head.inherited.native_gain * model.logit(right.final) + contribution).sigmoid()
    p_right = (1 - query.probability) * left_right + query.probability * right_right
    goal = scene.best.gather(1, site[:, None]).squeeze(1).bool()
    return torch.where(goal, p_right, 1 - p_right), effective_read(head, keys, write_logits)


def paired_scores(new, old):
    """Compute probabilities for two independent responses with opposite correct doors."""
    return torch.stack((new, old, new * old, new * (1 - old) + (1 - new) * old), 1)


def probe_sites(model, head, state, trace, memory, scene, changed):
    new, new_read = read_site(model, head, state, trace, memory, scene, changed)
    old, old_read = read_site(model, head, state, trace, memory, scene, 1 - changed)
    cos = F.cosine_similarity(new_read, old_read, dim=1).abs().clamp(max=1.)
    return torch.column_stack((paired_scores(new, old), cos, cos.acos().rad2deg()))


@torch.inference_mode()
def score_panel(model, head, panel, *, probe=probe_sites, columns=PROBE_COLUMNS, keep_snapshots=False):
    """Replay actual draws through the receipt, then run a probe on that state."""
    if head.body_inputs or model.training or head.training:
        raise ValueError("Probe requires the frozen sensory controller")
    sums = np.zeros(len(columns), dtype=np.float64)
    count = 0
    kept_ids, kept_scenarios, kept_scores = [], [], []
    for batch in panel.batches:
        active = len(batch.sites)
        state, (trace, memory) = model.start(active), head.start(active)
        for t, (rows, selected, remaining) in enumerate(zip(batch.probe_rows, batch.selected_rows,
                                                             batch.active_after, strict=True)):
            site = batch.sites[:active, t]
            scene = ev.SITES.Game(batch.goals[:active], batch.best[:active, t],
                                  batch.site_flip[:active], batch.room_flip[:active])
            tape = batch.draws[:active, t]
            _, _, trial, pre, _ = stream.prepare(model, state, scene, site, tape)
            trace, memory, (key, _, _) = head.run(trace, memory, pre, None)
            logits = head.inherited.native_gain * model.logit(trial.final) + (key[-1] * memory).sum(1)
            door, _, _ = stream.old.port.pick(logits, tape[:, 1], 0.)
            state = trial.final
            post, _, _, _ = ev.route_inputs(state, scene, site, door, batch.shown[:active, t],
                                             batch.starts[:active, t], batch.window)
            for pulse in post:
                state, _ = model.tick(state, pulse)
            trace, memory, _ = head.run(trace, memory, post, None)
            if len(rows):
                snapshot = type(state)(*(getattr(state, part.name)[rows] for part in fields(state)))
                scores = probe(model, head, snapshot, trace[:, rows], memory[rows], scene.select(rows), site[rows])
                if scores.shape != (len(rows), len(columns)) or not torch.isfinite(scores).all():
                    raise ValueError("Probe returned an invalid score matrix")
                rows, scores = rows[selected], scores[selected]
                sums += scores.numpy().sum(0, dtype=np.float64)
                count += len(rows)
                if keep_snapshots:
                    kept_ids.append(np.column_stack((batch.sample_ids[rows.numpy()], np.full(len(rows), t, dtype="<u8"))))
                    kept_scenarios.extend([batch.scenario] * len(rows))
                    kept_scores.append(scores.numpy())
            if remaining != active:
                state = type(state)(*(getattr(state, part.name)[:remaining] for part in fields(state)))
                trace, memory = trace[:, :remaining], memory[:remaining]
                active = remaining
    if count != panel.snapshots:
        raise RuntimeError("Replayed snapshot count differs from the fixed panel")
    result = dict(snapshots=count, lives=panel.lives, families=panel.families,
                  **dict(zip(columns, (sums / count).tolist(), strict=True)))
    if keep_snapshots:
        ids = np.concatenate(kept_ids)
        order = np.lexsort((ids[:, 2], ids[:, 1], ids[:, 0]))
        ids = ids[order]
        if ev.hash_arrays((ids,)) != panel.sample_sha256:
            raise RuntimeError("Replayed snapshot IDs differ from the fixed panel")
        result.update(snapshot_ids=ids, snapshot_scenarios=np.asarray(kept_scenarios)[order],
                      snapshot_scores=np.concatenate(kept_scores)[order])
    return result


def restore_checkpoint(path, dataset, model, head, birth, source_sha):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    kind = saved.get("format")
    provenance = {"kind": kind, "birth": birth, "sha256": fit.digest(path)}
    if kind in (benchmark.CHECKPOINT_FORMAT, REPLAY_FORMAT):
        if saved.get("birth") != birth or saved.get("manifest_sha256") != dataset.manifest_sha256:
            raise ValueError(f"Checkpoint birth or manifest differs from this probe: {path}")
        warm = saved["warm_start"]
        if (warm["kind"] != benchmark.WARM_START or warm["sha256"] != source_sha
                or fit.state_digest(model.state_dict()) != warm["frozen_body_sha256"]
                or fit.state_digest(head.inherited.state_dict()) != warm["frozen_inherited_sha256"]):
            raise ValueError(f"Checkpoint warm start differs: {path}")
        if kind == benchmark.CHECKPOINT_FORMAT and warm["frozen_body_sha256"] != fit.state_digest(saved["body"]):
            raise ValueError(f"Checkpoint body differs from its frozen hash: {path}")
        if kind == REPLAY_FORMAT:
            provenance.update(seed=saved["seed"], step=saved["step"])
    else:
        provenance["kind"] = "head_state_dict"
    inherited_sha = fit.state_digest(head.inherited.state_dict())
    head.load_state_dict(saved.get("head", saved), strict=True)
    if fit.state_digest(head.inherited.state_dict()) != inherited_sha:
        raise ValueError(f"Checkpoint's inherited parameters differ: {path}")
    return provenance


def checkpoint_paths(args):
    if args.checkpoint:
        yield from args.checkpoint
    elif args.replay_dir:
        steps = sorted(set(args.step)) if args.step else range(0, 385, args.stride)
        for step in steps:
            path = args.replay_dir / f"step-{step:03d}.pt"
            deadline = monotonic() + args.wait_seconds
            while not path.is_file():
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise FileNotFoundError(path)
                sleep(min(2., remaining))
            yield path
    else:
        yield None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, action="append", help="Benchmark checkpoint, replay file, or head state_dict")
    source.add_argument("--replay-dir", type=Path, help="Directory containing step-###.pt files for one seed")
    source.add_argument("--reference", action="store_true", help="Evaluate the published receipt-order warm start")
    parser.add_argument("--birth", type=int, choices=fit.BIRTHS, default=732)
    parser.add_argument("--root", type=Path, default=benchmark.DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, help="New JSON report file")
    parser.add_argument("--threads", type=benchmark.positive, default=1)
    parser.add_argument("--batch-size", type=benchmark.positive)
    parser.add_argument("--preserve-batches", action="store_true", help="Keep original benchmark batch grouping")
    parser.add_argument("--step", type=int, action="append", help="Specific replay step, repeatable")
    parser.add_argument("--stride", type=benchmark.positive, default=16, help="Measure 0..384 at this spacing")
    parser.add_argument("--wait-seconds", type=int, default=0, help="Maximum wait for each replay checkpoint")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.wait_seconds < 0:
        parser.error("Wait seconds must be nonnegative")
    if args.step and (not args.replay_dir or any(s < 0 or s > 384 or s % 4 for s in args.step)):
        parser.error("Replay steps must be multiples of 4 from 0 to 384")
    if args.replay_dir and not args.step and (args.stride % 4 or 384 % args.stride):
        parser.error("Replay stride must be a multiple of 4 that divides 384")
    torch.set_num_threads(args.threads)
    dataset = benchmark.Dataset(args.root)
    batch_size = args.batch_size or (128 if args.preserve_batches else 256)
    panel = prepare_panel(dataset, batch_size, preserve_batches=args.preserve_batches)
    model, head, source_sha = fit.load_final(args.birth, benchmark.WARM_START)
    report = dict(format=REPORT_FORMAT, manifest_sha256=panel.manifest_sha256, split="validation",
                  sample_sha256=panel.sample_sha256, batch_size=batch_size, lived_visits=panel.lived_visits,
                  preserve_batches=args.preserve_batches,
                  same_door_definition="Probability that independent current responses pick the same door index.",
                  effective_read_definition="Derivative of a door logit with respect to the shared incoming writable memory; acute angle between the two vectors.",
                  scores=[])
    for path in checkpoint_paths(args):
        provenance = (restore_checkpoint(path, dataset, model, head, args.birth, source_sha) if path else
                      dict(kind=benchmark.WARM_START, birth=args.birth, sha256=source_sha))
        point = dict(checkpoint=provenance, probe=score_panel(model, head, panel))
        report["scores"].append(point)
        if args.output:
            print(json.dumps(point, allow_nan=False), flush=True)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        benchmark.new_output(args.output, lambda out: out.write(payload.encode("utf8")))
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
