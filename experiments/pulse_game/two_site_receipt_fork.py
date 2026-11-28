"""Omit two private-receipt writes in otherwise unmodified two-site lives."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
from types import FunctionType
from unittest.mock import patch

import numpy as np
import torch

from . import two_site_benchmark as bench
from .two_site_data import PULSE_TICKS, ROUTE_PREFIX
from .two_site_order_probe import effective_read


PROBE_COLUMNS = ("new", "old", "both")
ACTUAL_COLUMNS = ("old_return", "new_return", "both")
SITE_COLUMNS = ("new", "old")
SPLIT = "validation"
BATCH_SIZE = 128
_run_lives = bench.run_lives


@dataclass
class BatchFork:
    arrays: dict
    normal: bench.LifeRun
    omit: bench.LifeRun | None
    checks: dict


class _ObservedHead:
    """Observe the benchmark's own calls and change only the local compose argument."""

    def __init__(self, head, batch, mask, *, omit):
        self.head = head
        self.body_inputs = head.body_inputs
        self.inherited = head.inherited
        self.batch = batch
        self.omit = omit
        self.targets = tuple(torch.from_numpy(np.flatnonzero(col)) for col in mask.T)
        steps = np.arange(mask.shape[1])
        last = np.where(mask, steps, -1).max(axis=1)
        self.prefix = tuple(torch.from_numpy(np.flatnonzero(last >= t)) for t in steps)
        self.events = iter((t, event) for t, target in enumerate(self.targets)
                           for event in (("pre", "post", "new", "old") if len(target) else ("pre", "post")))
        self.fingerprint = sha256()
        self.snapshots = {}
        self.reads = {}
        self.write_touches = 0

    def start(self, count):
        return self.head.start(count)

    def _local_cut_run(self, trace, memory, x, h, cut):
        # Rebind only this call's composer. The original GRU, key, gate, value
        # and affine composition execute on the original whole-route tensor.
        run = self.head.run.__func__
        if run is not bench.stream.Stream.run:
            raise TypeError("The receipt fork requires the original Stream.run")
        compose = run.__globals__["compose_writes"]

        def masked_compose(memory, keys, gates, values):
            return compose(memory, keys, gates.masked_fill(cut, 0.), values)

        namespace = dict(run.__globals__, compose_writes=masked_compose)
        local_run = FunctionType(run.__code__, namespace, run.__name__, run.__defaults__)
        self.write_touches += int(cut.sum())
        return local_run(self.head, trace, memory, x, h)

    def run(self, trace, memory, x, h):
        t, event = next(self.events)
        if event in SITE_COLUMNS:
            result = self.head.run(trace, memory, x, h)
            if not self.omit:
                keys, _, write_logits = result[2]
                self.reads[t, event] = effective_read(self.head, keys, write_logits).numpy()
            return result

        expected_ticks = bench.PRE_TICKS if event == "pre" else ROUTE_PREFIX + self.batch["window"]
        if tuple(x.shape[:2]) != (expected_ticks, len(self.batch["site"])):
            raise RuntimeError(f"Unexpected original benchmark input dimensions at {event} visit {t}")
        prefix = self.prefix[t]
        if len(prefix):
            # Include the real sensory path and controller state as seen at
            # both call boundaries through the fork visit's original receipt.
            for value in (x[:, prefix], trace[:, prefix], memory[prefix]):
                self.fingerprint.update(value.numpy().tobytes())

        rows = self.targets[t]
        if event == "post" and len(rows):
            starts = torch.from_numpy(self.batch["starts"][rows.numpy(), t, 1].astype(np.int64))
            ticks = ROUTE_PREFIX + starts[:, None] + torch.arange(PULSE_TICKS)
            taste = x[..., 8] - x[..., 9]
            cut = torch.zeros_like(taste, dtype=torch.bool)
            cut[ticks, rows[:, None]] = True
            if not torch.equal(cut[:, rows], taste[:, rows].ne(0)) or not (taste[cut].abs() == 1).all():
                raise RuntimeError(f"Expected exactly two real signed receipt pulses at visit {t}")
            if self.omit:
                result = self._local_cut_run(trace, memory, x, h, cut)
            else:
                result = self.head.run(trace, memory, x, h)
            keys, direction, logits = result[2]
            self.snapshots[t] = dict(
                memory=result[1][rows].numpy(), pre_memory=memory[rows].numpy(),
                tape=taste[ticks, rows[:, None]].numpy(),
                gates=(self.inherited.rate.sigmoid() * logits[ticks, rows[:, None]].sigmoid()).numpy(),
                keys=keys[ticks, rows[:, None]].numpy(), direction=direction[ticks, rows[:, None]].numpy(),
            )
        else:
            result = self.head.run(trace, memory, x, h)
        if len(prefix):
            self.fingerprint.update(result[0][:, prefix].numpy().tobytes())
        return result


def _return_indices(batch, rows, visits):
    sites = batch["site"]
    steps = np.arange(sites.shape[1])
    where = sites[rows, visits]
    old = np.where((steps > visits[:, None]) & (sites[rows] != where[:, None]), steps, len(steps)).min(1)
    new = np.where((steps > old[:, None]) & (sites[rows] == where[:, None]), steps, len(steps)).min(1)
    return np.where(old == len(steps), -1, old), np.where(new == len(steps), -1, new)


def _future(run, rows, old, new, branch):
    times = np.column_stack((old, new))
    valid = times >= 0
    row = rows[:, None]
    paid = run.paid.numpy()[row, times]
    correct = np.where(valid, paid > 0, -1)
    both = np.where(valid.all(1), (correct == 1).all(1), -1)
    result = {
        f"actual_{branch}": np.column_stack((correct, both)).astype(np.int8),
        f"expected_{branch}": np.where(valid, run.expected.numpy()[row, times], np.nan),
    }
    for column in ("query", "door", "paid", "room", "endpoint"):
        result[f"future_{column}_{branch}"] = np.where(valid, getattr(run, column).numpy()[row, times], -2).astype(np.int8)
    return result


@torch.inference_mode()
def fork_batch(model, head, batch, mask=None):
    """Use the same original batch layout, probes and uniform tape for both lives."""
    if mask is None:
        mask = bench.metric_masks(batch, dual=True)["dual_probe"]
    if mask.shape != batch["site"].shape or mask.dtype != np.bool_ or (mask.sum(1) > 1).any():
        raise ValueError("Expected at most one boolean fork anchor per life")
    if not mask.any():
        run = _run_lives(model, head, batch, integrate=True, dual_mask=mask)
        return BatchFork({}, run, None, {})

    observer = _ObservedHead(head, batch, mask, omit=False)
    intervention = _ObservedHead(head, batch, mask, omit=True)
    normal = _run_lives(model, observer, batch, integrate=True, dual_mask=mask)
    omit = _run_lives(model, intervention, batch, integrate=True, dual_mask=mask)
    for instrument in (observer, intervention):
        if next(instrument.events, None) is not None:
            raise RuntimeError("The original benchmark did not finish its scheduled calls")
    prefix_normal = observer.fingerprint.hexdigest()
    prefix_omit = intervention.fingerprint.hexdigest()
    if prefix_normal != prefix_omit:
        raise RuntimeError("Original receipt prefix differs in sensory input, memory, or recurrent trace")
    if intervention.write_touches != PULSE_TICKS * int(mask.sum()) or observer.write_touches:
        raise RuntimeError("Write-gate intervention does not match the eligible receipt ticks")

    steps = np.arange(mask.shape[1])
    prefix = steps <= np.where(mask, steps, -1).max(1)[:, None]
    prefixes = ("query", "door", "paid", "room", "endpoint", "logp", "expected")
    for column in prefixes:
        if not np.array_equal(getattr(normal, column).numpy()[prefix], getattr(omit, column).numpy()[prefix]):
            raise RuntimeError(f"The recorded physical prefix differs before the write cut: {column}")

    # Use visit-major order so the row order matches the benchmark's probe calls.
    visits, rows = np.nonzero(mask.T)
    anchor_site = batch["site"][rows, visits]
    best = batch["best"][rows, visits]
    best_new = best[np.arange(len(rows)), anchor_site]
    best_old = best[np.arange(len(rows)), 1 - anchor_site]
    shown = batch["visual_best"][rows, visits, anchor_site]
    starts = batch["starts"][rows, visits]
    old, new = _return_indices(batch, rows, visits)
    anchor_paid = normal.paid.numpy()[rows, visits].astype(np.int8)
    active = np.unique(visits)

    def gather(instrument, key):
        return np.concatenate([instrument.snapshots[t][key] for t in active])

    if not np.array_equal(gather(observer, "tape"), np.repeat(anchor_paid[:, None], PULSE_TICKS, 1)):
        raise RuntimeError("The written taste differs from the original booked payout")
    for key in ("tape", "gates", "keys", "direction"):
        if not np.array_equal(gather(observer, key), gather(intervention, key)):
            raise RuntimeError(f"The receipt write changed its sensory or learned inputs: {key}")

    memory_normal, memory_omit = gather(observer, "memory"), gather(intervention, "memory")
    delta = memory_normal - memory_omit
    read = np.concatenate([np.stack([observer.reads[t, site] for site in SITE_COLUMNS], 1) for t in active])
    new_read, old_read = read[:, 0], read[:, 1]
    cos = torch.nn.functional.cosine_similarity(torch.from_numpy(new_read), torch.from_numpy(old_read), dim=1)
    chosen_sign = 2 * np.column_stack((best_new, best_old)).astype(np.int8) - 1
    result = dict(
        case_id=batch["case_id"][rows], family_id=batch["family_id"][rows],
        scenario=np.repeat(batch["scenario"], len(rows)), length=np.full(len(rows), mask.shape[1]),
        visit=visits, old_visit=old, new_visit=new, site=anchor_site, opposite=best_new != best_old,
        best_new=best_new, best_old=best_old, paid=anchor_paid, misleading=shown != best_new,
        visual_start=starts[:, 0], taste_start=starts[:, 1], draws=batch["draws"][rows, visits],
        probe_normal=normal.dual.numpy()[rows, visits], probe_omit=omit.dual.numpy()[rows, visits],
        anchor_pre_memory=gather(observer, "pre_memory"), memory_normal=memory_normal, memory_omit=memory_omit,
        taste_gates=gather(observer, "gates"), taste_keys=gather(observer, "keys"),
        taste_direction=gather(observer, "direction"), memory_delta=delta, effective_read=read,
        read_cosine=cos.clamp(-1., 1.).numpy(), correct_logit_shift=chosen_sign * (read * delta[:, None]).sum(2),
    )
    for column in ("query", "door", "room", "endpoint"):
        result[f"anchor_{column}"] = getattr(normal, column).numpy()[rows, visits].astype(np.int8)
    result.update(_future(normal, rows, old, new, "normal"))
    result.update(_future(omit, rows, old, new, "omit"))
    shared_draws = batch["draws"][rows[:, None], np.column_stack((old, new))]
    result["future_draws"] = np.where(np.column_stack((old, new))[:, :, None] >= 0, shared_draws, np.nan)
    checks = dict(prefix_sha256=prefix_normal, matched_prefix_visits=int(prefix.sum()),
                  masked_write_ticks=intervention.write_touches, snapshots=len(rows))
    return BatchFork(result, normal, omit, checks)


class _LimitedPanel:
    def __init__(self, dataset, count):
        self.dataset = dataset
        self.manifest_sha256 = dataset.manifest_sha256
        self.count = count

    def batches(self, *args, **kwargs):
        return islice(self.dataset.batches(*args, **kwargs), self.count)


def evaluate(dataset, model, head, *, batch_size=BATCH_SIZE, max_batches=None, scenarios=None, observe_normal=None):
    """Evaluate the original validation batches and retain paired fork rows."""
    if batch_size != BATCH_SIZE:
        raise ValueError("Use the archived 128-life benchmark batch layout")
    panel = dataset if max_batches is None else _LimitedPanel(dataset, max_batches)
    chunks = []
    counts = dict(batches=0, fork_batches=0, snapshots=0, matched_prefix_visits=0, masked_write_ticks=0)
    fingerprint = sha256()

    def paired_rollout(model, head, batch, *, exploration=0., integrate=False, dual_mask=None):
        if exploration or not integrate or dual_mask is None:
            raise RuntimeError("The receipt forks require an integrated natural benchmark evaluation")
        result = fork_batch(model, head, batch, dual_mask)
        counts["batches"] += 1
        if result.arrays:
            chunks.append(result.arrays)
            counts["fork_batches"] += 1
            for field in ("snapshots", "matched_prefix_visits", "masked_write_ticks"):
                counts[field] += result.checks[field]
            fingerprint.update(bytes.fromhex(result.checks["prefix_sha256"]))
        if observe_normal is not None:
            observe_normal(batch, result.normal, dual_mask)
        return result.normal

    # Only the reporting driver is rebound. fork_batch calls the saved
    # original rollout for each independent branch.
    with patch.object(bench, "run_lives", paired_rollout):
        natural = bench.evaluate(panel, SPLIT, model, head, batch_size=batch_size, scenarios=scenarios, dual_probe=True)
    if not chunks:
        raise ValueError("The selected panel yielded no eligible reversal receipts")
    arrays = {name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0]}
    for key in ("case_id", "family_id"):
        if arrays[key].dtype != np.dtype("<u8"):
            raise ValueError(f"Expected uint64 {key}")
    if len(np.unique(arrays["case_id"])) != counts["snapshots"]:
        raise ValueError("Case IDs are not unique across validation forks")
    order = np.lexsort((arrays["visit"], arrays["case_id"], arrays["family_id"]))
    arrays = {name: values[order] for name, values in arrays.items()}
    keys = np.column_stack((arrays["family_id"], arrays["case_id"], arrays["visit"].astype("<u8")))
    checks = dict(**counts, prefix_sha256=fingerprint.hexdigest(), sample_sha256=bench.ev.hash_arrays((keys,)))
    return arrays, dict(natural=natural, checks=checks)
