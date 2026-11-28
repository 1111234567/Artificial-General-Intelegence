"""Exploratory frozen replay with neutral room pulses and separated endpoint and taste signals."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from . import delayed_binding_stream as stream, delayed_binding_stream_fit as fit
from .interleave_revisit_train import _write_json, _write_raw
from .reroute_eval import equal_state


ROOT, EVIDENCE = stream.sites.ROOT, stream.EVIDENCE
DATA = stream.DATA / "distractor"
PLAN = EVIDENCE / "distractor-plan.md"
BIRTHS = fit.BIRTHS
KINDS = ("carried", "sense_guided", "body_guided", "sense")
WAIT, TAPE_SEED = 24, 611210749
ORDERS = ("ABABAB", "BABABA", "AABBAB", "BBAABA")
CELLS = tuple(product(("zero", "same", "opposite"), ("combined", "split")))
AFTER_ROUTE = 6  # after one door tick, two room ticks and the standard three blank ticks
LANDMARK = slice(AFTER_ROUTE + 11, AFTER_ROUTE + 13)
EARLY_ENDPOINT = slice(AFTER_ROUTE + 20, AFTER_ROUTE + 22)
RECEIPT = slice(AFTER_ROUTE + WAIT, AFTER_ROUTE + WAIT + 2)
FIELDS = ("query_p", "right_if_left", "right_if_right", "query", "door", "room", "endpoint", "paid",
          "landmark_gate", "early_endpoint_gate", "pay_gate", "idle_gate", "read_key", "write_key", "write_door")
BOOT_SEED, BOOT_DRAWS = 611210761, 20000
sites, world = stream.sites, stream.sites.world
digest = sites.previous.digest


def load(kind, birth):
    return stream.old.load(birth, "plastic") if kind == "carried" else fit.load(birth, kind)


def registration(kind):
    return EVIDENCE / f"distractor-{kind}-protocol.json"


def archive(kind, birth):
    return DATA / f"{kind}-{birth}.npz"


def register(kind):
    sources = (Path(__file__), PLAN, *(Path(module.__file__) for module in (
        stream, fit, sites, world, world.reroute, sites.body, stream.old, stream.old.port)))
    spec = dict(kind=kind, births=BIRTHS, cells=CELLS, orders=ORDERS, tape_seed=TAPE_SEED, extra=WAIT,
                landmark_extra_ticks=[12, 13], endpoint_extra_ticks=[21, 22], fields=FIELDS,
                boot_seed=BOOT_SEED, boot_draws=BOOT_DRAWS, backend="CPU", threads=1, exploratory=True,
                numpy=np.__version__, torch=str(torch.__version__),
                checkpoints={str(b): load(kind, b)[2] for b in BIRTHS},
                sources={path.relative_to(ROOT).as_posix(): digest(path) for path in sources})
    dest = registration(kind)
    if not dest.exists():
        _write_json(dest, spec)
    if json.loads(dest.read_text(encoding="utf8")) != json.loads(json.dumps(spec)):
        raise ValueError(f"Registered inputs changed for {kind}")
    return digest(dest)


def panel(birth):
    scene, design, _ = sites.panel()
    _, groups = np.unique(design[:, [0, 3, 4, 5]], axis=0, return_inverse=True)
    rng = np.random.default_rng([TAPE_SEED, birth])
    draws = rng.random((2, 3, groups.max() + 1, 2), dtype=np.float32)
    return scene, design, torch.from_numpy(draws[:, :, groups])


def route_inputs(state, scene, site, door, landmark, packet):
    room = door ^ scene.room_flip
    best = scene.best.gather(1, site[:, None]).squeeze(1)
    endpoint = torch.where(door == best, scene.goals.argmax(1), scene.goals.argmin(1))
    paid = scene.goals.gather(1, endpoint[:, None]).squeeze(1)
    x = world.senses(state).expand(RECEIPT.stop, -1, -1).clone()
    x[0] = world.senses(state, door=door)
    x[1:3] = world.senses(state, room=room)
    if landmark != "zero":
        mark = site ^ scene.site_flip ^ int(landmark == "opposite")
        x[LANDMARK] = world.senses(state, room=mark)
    if packet == "combined":
        x[RECEIPT] = world.senses(state, room=room, endpoint=endpoint, paid=paid)
    else:
        x[EARLY_ENDPOINT] = world.senses(state, room=room, endpoint=endpoint)
        x[RECEIPT] = world.senses(state, paid=paid)
    return x, world.Outcome(door, room, endpoint, paid)


def route(model, state, scene, site, door, landmark, packet):
    x, outcome = route_inputs(state, scene, site, door, landmark, packet)
    final, consumed, h = stream.drive(model, state, ((pulse, 1) for pulse in x))
    torch.testing.assert_close(consumed, x, rtol=0, atol=0)
    return final, x, h, outcome


def select_action(model, head, state, trace, memory, scene, site, draw):
    ready, query, trial, x, h = stream.prepare(model, state, scene, site, draw)
    alternate = sites.body.try_side(model, ready, 1 - query.side)
    if head.kind == "plastic":
        inherited = head
        target = head.key(x[0, :, world.ROOM_PORTS])
        key = target
        z_choice, m_choice = trace, memory
        contribution = (key * memory).sum(1)
        alternative = contribution
    else:
        inherited = head.inherited
        target = inherited.key(x[0, :, world.ROOM_PORTS])
        z_choice, m_choice, (keys, _, _) = head.run(trace, memory, x, h)
        key = keys[-1]
        contribution = (key * m_choice).sum(1)
        if head.body_inputs:
            alt_h = torch.cat((h[:-world.TRIAL_TICKS], alternate.activities))
            _, alt_mem, (alt_keys, _, _) = head.run(trace, memory, x, alt_h)
            alternative = (alt_keys[-1] * alt_mem).sum(1)
        else:
            alternative = contribution
    chosen_p = (inherited.native_gain * model.logit(trial.final) + contribution).sigmoid()
    alt_p = (inherited.native_gain * model.logit(alternate.final) + alternative).sigmoid()
    p_left = torch.where(query.side.bool(), alt_p, chosen_p)
    p_right = torch.where(query.side.bool(), chosen_p, alt_p)
    door = (draw[:, 1] < chosen_p).long()
    return trial.final, z_choice, m_choice, key, target, door, torch.column_stack((query.probability, p_left, p_right,
                                                                                 query.side))


def visit(model, head, state, trace, memory, scene, site, draw, cell):
    trial, z, m, key, target, door, motor = select_action(model, head, state, trace, memory, scene, site, draw)
    final, x, h, receipt = route(model, trial, scene, site, door, *cell)
    taste = (x[-1, :, 8] - x[-1, :, 9])
    torch.testing.assert_close(taste, receipt.paid, rtol=0, atol=0)
    if head.kind == "plastic":
        m = head.write(m, key, door, taste)
        gate = h.new_zeros((len(h), len(door)))
        gate[-1] = head.rate.sigmoid()
        write_key = (key * target).sum(1)
        write_door = write_key.new_ones(len(door))
    else:
        z, m, (keys, direction, glogit) = head.run(z, m, x, h)
        gate = glogit.sigmoid() * head.inherited.rate.sigmoid()
        write_key = (keys[RECEIPT] * target).sum(-1).mean(0)
        write_door = (direction[RECEIPT].sign() == (2 * door - 1)).float().mean(0)
    read_key = (key * target).sum(1)
    idle = torch.cat((gate[AFTER_ROUTE:LANDMARK.start], gate[LANDMARK.stop:EARLY_ENDPOINT.start],
                      gate[EARLY_ENDPOINT.stop:RECEIPT.start])).mean(0)
    row = torch.column_stack((motor, door, receipt.room, receipt.endpoint, receipt.paid, gate[LANDMARK].mean(0),
                              gate[EARLY_ENDPOINT].mean(0), gate[RECEIPT].mean(0), idle, read_key, write_key,
                              write_door))
    if row.shape != (len(scene), len(FIELDS)) or not torch.isfinite(row).all():
        raise AssertionError("Nonfinite or malformed motor and gate ledger")
    return final, z, m, row


def audit_inputs(model, scene):
    state = model.start(len(scene))
    for site_id, door_id in product((0, 1), repeat=2):
        site, door = (torch.full((len(scene),), value) for value in (site_id, door_id))
        final, x, h, outcome = route(model, state, scene, site, door, "zero", "combined")
        reference, ref_x, ref_h, expect = stream.route(model, state, scene, site, door, WAIT, False)
        if not equal_state(final, reference):
            raise AssertionError("Blank conventional route differs from unperturbed stream route")
        for actual, expected in ((x, ref_x), (h, ref_h)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for field in fields(outcome):
            torch.testing.assert_close(getattr(outcome, field.name), getattr(expect, field.name), rtol=0, atol=0)
        for landmark in ("zero", "same", "opposite"):
            combined, _ = route_inputs(state, scene, site, door, landmark, "combined")
            split, _ = route_inputs(state, scene, site, door, landmark, "split")
            torch.testing.assert_close(combined.sum(0), split.sum(0), rtol=0, atol=0)
            torch.testing.assert_close(combined[..., 8:10], split[..., 8:10], rtol=0, atol=0)
            torch.testing.assert_close(combined[LANDMARK], split[LANDMARK], rtol=0, atol=0)
            unchanged = torch.ones(len(x), dtype=torch.bool)
            unchanged[LANDMARK] = False
            torch.testing.assert_close(combined[unchanged], x[unchanged], rtol=0, atol=0)
            if landmark == "zero":
                expected = world.senses(state)
            else:
                expected = world.senses(state, room=site ^ scene.site_flip ^ (landmark == "opposite"))
            torch.testing.assert_close(combined[LANDMARK], expected.expand(2, -1, -1), rtol=0, atol=0)


def exact(row):
    q, p0, p1 = np.moveaxis(row[..., :3].astype(np.float64), -1, 0)
    return (1 - q) * p0 + q * p1


def initial(model, head, count):
    if head.kind == "plastic":
        return model.start(count), None, head.rate.new_zeros((count, 2))
    z, m = head.start(count)
    return model.start(count), z, m


def audit_policy(model, head, scene, draw):
    start = initial(model, head, len(scene))
    site = torch.zeros(len(scene), dtype=torch.long)
    final, z, m, row = visit(model, head, *start, scene, site, draw, ("zero", "combined"))
    if head.kind != "plastic":
        ref, trace, mem, receipt, _, p, _, _ = stream.visit(model, head, *start, scene, site, draw, WAIT, integrate=True)
        torch.testing.assert_close(z, trace, rtol=0, atol=0)
    else:
        state, _, memory = start
        ready, query, trial, x, _ = stream.prepare(model, state, scene, site, draw)
        key = head.key(x[0, :, world.ROOM_PORTS])
        chosen = head.logit(state, model.logit(trial.final), key, memory).sigmoid()
        door = (draw[:, 1] < chosen).long()
        ref, _, _, receipt = stream.route(model, trial.final, scene, site, door, WAIT, False)
        mem = head.write(memory, key, door, receipt.paid)
        other = sites.body.try_side(model, ready, 1 - query.side)
        other_p = head.logit(state, model.logit(other.final), key, memory).sigmoid()
        selected = torch.where(query.side.bool(), query.probability, 1 - query.probability)
        p = selected * chosen + (1 - selected) * other_p
    if not equal_state(final, ref):
        raise AssertionError("Unperturbed route differs from reference policy")
    torch.testing.assert_close(m, mem, rtol=0, atol=0)
    for column, field in enumerate(fields(receipt), 4):
        torch.testing.assert_close(row[:, column], getattr(receipt, field.name).float(), rtol=0, atol=0)
    np.testing.assert_allclose(exact(row.numpy()), p.numpy(), rtol=0, atol=2e-7)


@torch.inference_mode()
def collect(kind, birth, signature):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    started = perf_counter()
    manifest = json.loads(registration(kind).read_text(encoding="utf8"))
    model, head, sha = load(kind, birth)
    if signature != digest(registration(kind)) or sha != manifest["checkpoints"][str(birth)]:
        raise ValueError("Probe input provenance changed before collection")
    for filename, sha_source in manifest["sources"].items():
        if digest(ROOT / filename) != sha_source:
            raise ValueError(f"Probe source changed before collection: {filename}")
    if model.training or head.training or any(p.requires_grad for net in (model, head) for p in net.parameters()):
        raise ValueError("Expected frozen body and controller")
    path = archive(kind, birth)
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if (str(saved["protocol"]), str(saved["checkpoint"])) != (signature, sha):
                raise ValueError(f"Incompatible archive {path}")
        return
    scene, design, draws = panel(birth)
    audit_inputs(model, scene.select(np.arange(32)))
    audit_policy(model, head, scene.select(np.arange(32)), draws[0, 0, :32])
    outcomes = np.empty((len(CELLS), len(ORDERS), 6, len(scene), len(FIELDS)), dtype=np.float32)
    for (cell_idx, cell), (order_idx, order) in product(enumerate(CELLS), enumerate(ORDERS)):
        body, trace, mem = initial(model, head, len(scene))
        for event, label in enumerate(order):
            site = int(label == "B")
            row_draw = draws[site, order[:event].count(label)]
            site_ids = torch.full((len(scene),), site, dtype=torch.long)
            body, trace, mem, row = visit(model, head, body, trace, mem, scene, site_ids, row_draw, cell)
            outcomes[cell_idx, order_idx, event] = row.numpy()
    for cell in range(1, len(CELLS)):
        np.testing.assert_array_equal(outcomes[cell, :, 0, :, :8], outcomes[0, :, 0, :, :8])
    _write_raw(path, outcomes=outcomes, design=design, draws=draws.numpy(), protocol=signature, checkpoint=sha)
    print(kind, birth, "audited", round(perf_counter() - started, 2), "s", flush=True)


def measure(rows, design, draws):
    metrics = {}
    best = design[:, 1:3]
    conflict = best[:, 0] != best[:, 1]
    for cell_idx, cell in enumerate(CELLS):
        values = {name: [] for name in ("exact", "sampled", "agree_exact")}
        for order_idx, order in enumerate(ORDERS):
            for event, label in enumerate(order):
                row = rows[cell_idx, order_idx, event]
                site = int(label == "B")
                draw = draws[site, order[:event].count(label)]
                query_right, p0, p1, query, door, room, end, pay = row[:, :8].T
                p_chosen = np.where(query, p1, p0)
                np.testing.assert_array_equal(query, draw[:, 0] < query_right)
                mismatch = ((draw[:, 1] < p_chosen) != door) & (np.abs(draw[:, 1] - p_chosen) > 2e-7)
                if mismatch.any():
                    raise AssertionError("Motor draw does not replay")
                np.testing.assert_array_equal(room, door.astype(int) ^ design[:, 4])
                np.testing.assert_array_equal(pay, 2 * (door == best[:, site]).astype(int) - 1)
                np.testing.assert_array_equal(pay, np.asarray(world.GOAL_ORDERS)[design[:, 0], end.astype(int)])
                if label in order[:event] and label != order[event - 1]:
                    p = exact(row)
                    correct = np.where(best[:, site], p, 1 - p)
                    values["exact"].append(correct[conflict])
                    values["sampled"].append((pay[conflict] + 1) / 2)
                    values["agree_exact"].append(correct[~conflict])
        tag = "/".join(cell)
        for name, points in values.items():
            metrics[f"{tag}/{name}"] = float(np.concatenate(points).mean())
        for idx, name in enumerate(FIELDS[8:], 8):
            metrics[f"{tag}/{name}"] = float(rows[cell_idx, ..., idx].mean(dtype=np.float64))
            metrics[f"{tag}/first/{name}"] = float(rows[cell_idx, :, 0, :, idx].mean(dtype=np.float64))
    tracked = list(metrics)
    for mark, packet in CELLS:
        tag = f"{mark}/{packet}/"
        if mark != "zero":
            for key in (key for key in tracked if key.startswith(tag)):
                name = key.removeprefix(tag)
                metrics[f"contrast/{mark}-zero/{packet}/{name}"] = metrics[key] - metrics[f"zero/{packet}/{name}"]
        if packet == "split":
            for key in (key for key in tracked if key.startswith(tag)):
                name = key.removeprefix(tag)
                metrics[f"contrast/{mark}/split-combined/{name}"] = metrics[key] - metrics[f"{mark}/combined/{name}"]
    return metrics


def summarize(kind, signature):
    by_birth, archives = {}, {}
    metadata = json.loads(registration(kind).read_text(encoding="utf8"))
    for birth in BIRTHS:
        path = archive(kind, birth)
        archives[str(birth)] = digest(path)
        _, design, draw = panel(birth)
        with np.load(path, allow_pickle=False) as z:
            if str(z["protocol"]) != signature or str(z["checkpoint"]) != metadata["checkpoints"][str(birth)]:
                raise ValueError(f"Invalid archive provenance {path}")
            np.testing.assert_array_equal(z["design"], design)
            np.testing.assert_array_equal(z["draws"], draw.numpy())
            for key, value in measure(z["outcomes"], design, draw.numpy()).items():
                by_birth.setdefault(key, []).append(value)
    rng = np.random.default_rng(BOOT_SEED)
    picks = rng.integers(len(BIRTHS), size=(BOOT_DRAWS, len(BIRTHS)))
    result = {}
    for key, values in by_birth.items():
        values = np.asarray(values)
        lo, hi = np.percentile(values[picks].mean(1), [2.5, 97.5])
        result[key] = [float(values.mean()), float(lo), float(hi)]
    _write_json(EVIDENCE / f"distractor-{kind}-results.json", dict(
        kind=kind, births=BIRTHS, protocol=signature, archives=archives, worlds=len(design),
        by_birth=by_birth, aggregate=result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--birth", type=int, choices=BIRTHS)
    parser.add_argument("--signature")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.birth is not None:
        collect(args.kind, args.birth, args.signature or register(args.kind))
        return
    signature = register(args.kind)
    if not args.summarize:
        env = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

        def run(birth):
            subprocess.run([sys.executable, "-m", __spec__.name, args.kind, "--birth", str(birth), "--signature",
                            signature], cwd=ROOT, env=env, check=True)

        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run, BIRTHS))
    summarize(args.kind, signature)


if __name__ == "__main__":
    main()
