"""Read an earlier physical site marker from frozen native bodies around a delayed receipt."""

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

from . import running_start_credit as credit, running_start_sites as sites
from .interleave_revisit_train import _write_json, _write_raw
from .reroute_eval import equal_state


ROOT = sites.ROOT
DATA = ROOT / "data/delayed-binding-20261121/probe"
EVIDENCE = ROOT / "docs/evidence/delayed-binding-20261121"
PLAN = EVIDENCE / "probe-plan.md"
BIRTHS = sites.previous.BIRTHS
KINDS = ("parent", "variable")
WAITS = (0, 4, 12, 24, 48)
GOAL_SPLITS = ((0, 3, 4), (1, 2, 5))
HISTORY_SEEDS = (611210705, 611210719)
HISTORY_VISITS, REPEATS, BLOCK = 6, 4, 96
MODES = ("forced", "sham", "natural")
FIELDS = ("h", "trace", "fast", "candidate")
READS = FIELDS + ("all",)
METHODS = ("recalibrated", "stage-zero", "cue-fixed")
STAGES = ("precue", "cue", "ready", "trial", "route") + tuple(
    f"{boundary}/{wait}" for boundary, wait in product(("before", "after"), WAITS))
RIDGE, TIE = .01, 1e-7
BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 611210727, 20000
digest = sites.previous.digest


def load(kind, birth):
    if kind == "parent":
        return credit.load(birth)
    from . import delayed_binding_native

    return delayed_binding_native.load_final(birth, kind)


def registration(kind):
    return EVIDENCE / f"probe-{kind}-protocol.json"


def archive(kind, birth):
    return DATA / f"{kind}-{birth}.npz"


def register(kind):
    directory = Path(__file__).parent
    sources = [PLAN, Path(__file__), *(directory / name for name in (
        "running_start_credit.py", "running_start_sites.py", "demand_recall_model.py", "double_visit_world.py",
        "reroute_world.py", "fork_lesson_native_request.py", "fork_lesson_world.py", "native_rehearsal_trial.py",
        "native_rehearsal_graph.py", "reroute_eval.py"))]
    if kind != "parent":
        sources.append(directory / "delayed_binding_native.py")
    spec = dict(
        kind=kind, births=BIRTHS, waits=WAITS, goals=GOAL_SPLITS, history_seeds=HISTORY_SEEDS,
        history_visits=HISTORY_VISITS, repeats=REPEATS, block=BLOCK, modes=MODES, stages=STAGES, reads=READS,
        methods=METHODS, ridge=RIDGE, tie=TIE, bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS,
        backend="CPU", torch=str(torch.__version__), numpy=np.__version__, deterministic=True, threads=1,
        checkpoints={str(birth): load(kind, birth)[2] for birth in BIRTHS},
        sources={path.relative_to(ROOT).as_posix(): digest(path) for path in sources},
    )
    dest = registration(kind)
    if not dest.exists():
        _write_json(dest, spec)
    if json.loads(dest.read_text(encoding="utf8")) != json.loads(json.dumps(spec)):
        raise ValueError(f"Current {kind} inputs differ from {dest}")
    return digest(dest)


def panel():
    tables, orders, draws = [], [], []
    for split, (goals, seed) in enumerate(zip(GOAL_SPLITS, HISTORY_SEEDS, strict=True)):
        part = np.array(tuple(product(goals, range(2), range(2), range(2), range(2), range(2), range(REPEATS))))
        goal, best, site_flip, room_flip, query, door, repeat = part.T
        tables.append(np.column_stack((goal, best, best, site_flip, room_flip, query, door, repeat,
                                       np.full(len(part), split))))
        rng = np.random.default_rng(seed)
        sequence = np.repeat(np.array([[0, 0, 0, 1, 1, 1]]), len(part), axis=0)
        order = rng.permuted(sequence, axis=1)
        tape = rng.random((HISTORY_VISITS + 1, len(part), 2), dtype=np.float32)
        orders.append(order.T)
        draws.append(tape)
    design = np.concatenate(tables)
    return design, torch.from_numpy(np.concatenate(orders, axis=1)), torch.from_numpy(np.concatenate(draws, axis=1))


def physical_stages(model, state, scene, site, door):
    if sites.world.COMMIT_TICKS != 8:
        raise AssertionError("Three blank route ticks must precede the added delay and two receipt ticks")
    room = door ^ scene.room_flip
    best = scene.best.gather(1, site[:, None]).squeeze(1)
    endpoint = torch.where(door == best, scene.goals.argmax(1), scene.goals.argmin(1))
    paid = scene.goals.gather(1, endpoint[:, None]).squeeze(1)
    state = model.advance(state, sites.world.senses(state, door=door), 1)
    route = model.advance(state, sites.world.senses(state, room=room), 2)
    blank = sites.world.senses(route)
    before = model.advance(route, blank, 3)
    receipt = sites.world.senses(before, room=room, endpoint=endpoint, paid=paid)
    stages = {"route": route}
    previous = 0
    for wait in WAITS:
        before = model.advance(before, blank, wait - previous)
        stages[f"before/{wait}"] = before
        stages[f"after/{wait}"] = model.advance(before, receipt, 2)
        previous = wait
    return stages, sites.world.Outcome(door, room, endpoint, paid)


def branch(model, shared, scene, mark, query, door, uniform, mode):
    site = scene.site_flip ^ mark
    cue_pulse = (sites.world.senses(shared) if mode == "sham"
                 else sites.world.senses(shared, room=torch.full_like(site, mark)))
    cue = model.advance(shared, cue_pulse, sites.SITE_TICKS)
    goal = model.advance(cue, sites.world.senses(cue, goal=scene.goals), sites.world.GOAL_TICKS)
    ready = model.advance(goal, sites.world.senses(goal), sites.world.PREPARATION_TICKS)
    if mode != "sham" and not equal_state(ready, sites.prepare(model, shared, scene, site)):
        raise AssertionError("Split preparation differs from the ordinary native preparation")
    if mode == "natural":
        query = sites.world.select(model, ready, uniform[:, 0], 0.).side
    trial = sites.body.try_side(model, ready, query).final
    if mode == "natural":
        door = sites.world.select(model, trial, uniform[:, 1], 0.).side
    visited, receipt = physical_stages(model, trial, scene, site, door)
    original, original_receipt = sites.physical(trial, scene, site, door, model)
    if not equal_state(visited["after/0"], original):
        raise AssertionError("Split zero-wait route differs from the native physical visit")
    for field in fields(receipt):
        torch.testing.assert_close(getattr(receipt, field.name), getattr(original_receipt, field.name), rtol=0, atol=0)
    if mode == "natural":
        original, _, native_query, native_action = sites.visit(model, shared, scene, site, uniform)
        if not equal_state(visited["after/0"], original):
            raise AssertionError("Natural branch differs from the complete native visit")
        torch.testing.assert_close(query, native_query.side, rtol=0, atol=0)
        torch.testing.assert_close(door, native_action.side, rtol=0, atol=0)
    return dict(precue=shared, cue=cue, ready=ready, trial=trial) | visited, query, receipt


def histories(model, design, order, draws):
    history = []
    for start in range(0, len(design), BLOCK):
        rows = slice(start, start + BLOCK)
        scene = sites.make_game(design[rows, :5])
        shared = model.start(len(scene))
        for site, uniform in zip(order[:, rows], draws[:-1, rows], strict=True):
            shared = sites.visit(model, shared, scene, site, uniform)[0]
        query, door = torch.from_numpy(design[rows, 5:7].T.copy())
        history.append((shared, scene, query, door, draws[-1, rows]))
    return history


def collect_mode(model, common_history, mode):
    records = {stage: {field: [] for field in FIELDS} for stage in STAGES}
    visited = []
    selected = []
    n = sites.world.REGION
    mask = model.mask
    active_fast = mask.clone()
    active_fast[n:, n:] = False
    active = {"fast": active_fast, "candidate": mask[:n, :n]}
    for history in common_history:
        shared, scene, query, door, uniform = history
        left, left_query, left_outcome = branch(model, shared, scene, 0, query, door, uniform, mode)
        right, right_query, right_outcome = branch(model, shared, scene, 1, query, door, uniform, mode)
        matched = left_query.eq(right_query) & left_outcome.door.eq(right_outcome.door)
        if mode != "natural" and not matched.all():
            raise AssertionError("The forced query or door differs across paired branches")
        for field in fields(left_outcome):
            left_value = getattr(left_outcome, field.name)[matched]
            right_value = getattr(right_outcome, field.name)[matched]
            torch.testing.assert_close(left_value, right_value, rtol=0, atol=0)
        selected.append(matched.numpy())
        visited.append(torch.stack([torch.column_stack((trial, outcome.door, outcome.room, outcome.endpoint,
                                                       outcome.paid.long())) for trial, outcome in (
                                                           (left_query, left_outcome), (right_query, right_outcome))], 1).numpy())
        for stage in STAGES:
            if (stage == "precue" or mode == "sham") and not equal_state(left[stage], right[stage]):
                raise AssertionError(f"Cue-free paired state mismatch at {stage}")
            for field, chunks in records[stage].items():
                values = torch.stack((getattr(left[stage], field), getattr(right[stage], field)), 1)
                if field in active:
                    values = values[:, :, active[field]]
                if not torch.isfinite(values).all():
                    raise AssertionError(f"Nonfinite state at {stage}/{field}")
                chunks.append(values.numpy())
    records = {stage: {field: np.concatenate(chunks) for field, chunks in group.items()}
               for stage, group in records.items()}
    return records, np.concatenate(selected), np.concatenate(visited)


def fit_readout(blocks, train, read):
    active = FIELDS if read == "all" else (read,)
    normalized, means, scales = [], [], []
    for field in active:
        x = blocks[field][train].reshape(-1, blocks[field].shape[-1]).astype(np.float64)
        mean = x.mean(axis=0)
        x -= mean
        scale = np.sqrt(np.mean(np.square(x).sum(axis=1)) * len(active))
        scale = scale if scale > 1e-14 else 1.
        normalized.append(x / scale)
        means.append(mean)
        scales.append(scale)
    x = np.concatenate(normalized, axis=1)
    y = np.tile([-1., 1.], int(train.sum()))
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += RIDGE * len(y)
    weights = np.linalg.solve(gram, x.T @ y)
    limit = np.cumsum([0] + [len(mean) for mean in means])
    return tuple((field, mean, weights[a:b] / scale)
                 for field, mean, scale, a, b in zip(active, means, scales, limit[:-1], limit[1:], strict=True))


def decode(blocks, heldout, weights):
    return sum((blocks[field][heldout] - mean) @ weight for field, mean, weight in weights)


def zero_stage(stage):
    return f"{stage.split('/')[0]}/0" if "/" in stage else stage


def read_stage(method, stage):
    return {"recalibrated": stage, "stage-zero": zero_stage(stage), "cue-fixed": "cue"}[method]


@torch.inference_mode()
def collect(kind, birth, signature):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    started = perf_counter()
    if digest(registration(kind)) != signature:
        raise ValueError("Probe registration changed before collection")
    spec = json.loads(registration(kind).read_text(encoding="utf8"))
    for name, sha in spec["sources"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Registered source changed: {name}")
    model, _, sha = load(kind, birth)
    if sha != spec["checkpoints"][str(birth)] or model.width != 40 or model.source != "live":
        raise ValueError("Expected registered original live-recall 40-node body")
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Expected frozen birth parameters")
    dest = archive(kind, birth)
    if dest.exists():
        with np.load(dest, allow_pickle=False) as saved:
            if (str(saved["protocol"]), str(saved["checkpoint"])) != (signature, sha):
                raise ValueError(f"Incompatible probe archive {dest}")
        return
    design, order, draws = panel()
    split = design[:, -1]
    common_history = histories(model, design, order, draws)
    fitted = {}
    result = {"design": design, "order": order.numpy(), "draws": draws.numpy(), "protocol": signature,
              "checkpoint": sha}
    for mode in MODES:
        data, selected, visited = collect_mode(model, common_history, mode)
        result[f"{mode}/matched"] = selected
        result[f"{mode}/visited"] = visited
        for part in range(len(GOAL_SPLITS)):
            heldout = split == part
            if mode == "forced":
                fitted[part] = {(stage, read): fit_readout(data[stage], ~heldout, read)
                                for stage, read in product(STAGES, READS)}
            for method, stage, read in product(METHODS, STAGES, READS):
                key = f"{mode}/{method}/{stage}/{read}"
                if part == 0:
                    result[key] = np.full((len(design), 2), np.nan)
                trained = fitted[part][read_stage(method, stage), read]
                result[key][heldout] = decode(data[stage], heldout, trained)
        for stage, field in product(STAGES, FIELDS):
            difference = data[stage][field][:, 1].astype(np.float64) - data[stage][field][:, 0]
            result[f"{mode}/delta/{stage}/{field}"] = np.sqrt(np.square(difference).mean(axis=1))
        del data
    _write_raw(dest, **result)
    print(f"{kind} {birth}: {len(design)} pairs, {result['natural/matched'].sum()} natural matches, "
          f"{perf_counter() - started:.2f}s", flush=True)


def signed_correct(margin):
    return np.where(np.abs(margin) <= TIE, .5, margin > 0)


def summarize(kind, signature):
    by_birth, archives, match_counts = {}, {}, {}
    design, order, draws = panel()
    for birth in BIRTHS:
        path = archive(kind, birth)
        archives[str(birth)] = digest(path)
        with np.load(path, allow_pickle=False) as raw:
            if (str(raw["protocol"]), str(raw["checkpoint"])) != (
                    signature, json.loads(registration(kind).read_text(encoding="utf8"))["checkpoints"][str(birth)]):
                raise ValueError(f"Invalid registration or checkpoint provenance in {path}")
            for key, expected in (("design", design), ("order", order.numpy()), ("draws", draws.numpy())):
                np.testing.assert_array_equal(raw[key], expected)
            match_counts[str(birth)] = {}
            for mode in MODES:
                eligible = raw[f"{mode}/matched"]
                visited = raw[f"{mode}/visited"]
                matched = (visited[:, 0, :2] == visited[:, 1, :2]).all(axis=1)
                np.testing.assert_array_equal(eligible, matched)
                np.testing.assert_array_equal(visited[matched, 0, :], visited[matched, 1, :])
                if not eligible.any() or (mode != "natural" and not eligible.all()):
                    raise AssertionError("Missing matched paired-motor cases")
                match_counts[str(birth)][mode] = int(eligible.sum())
                for method, stage, read in product(METHODS, STAGES, READS):
                    key = f"{mode}/{method}/{stage}/{read}"
                    scores = raw[key][eligible]
                    if not np.isfinite(scores).all():
                        raise AssertionError(f"Nonfinite held-out score in {key}")
                    point = signed_correct(scores * [-1., 1.]).mean()
                    ranking = signed_correct(scores[:, 1] - scores[:, 0]).mean()
                    if (mode == "sham" or stage == "precue") and (point != .5 or ranking != .5):
                        raise AssertionError("A cue-free decoder exceeds its exact paired null")
                    by_birth.setdefault(f"{key}/accuracy", []).append(float(point))
                    by_birth.setdefault(f"{key}/ordering", []).append(float(ranking))
                for stage, field in product(STAGES, FIELDS):
                    key = f"{mode}/delta/{stage}/{field}"
                    delta = raw[key][eligible]
                    by_birth.setdefault(f"{key}/mean_RMS", []).append(float(delta.mean()))
                    by_birth.setdefault(f"{key}/nonidentical", []).append(float((delta > 0).mean()))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    picks = rng.integers(len(BIRTHS), size=(BOOTSTRAP_DRAWS, len(BIRTHS)))
    aggregate = {}
    for key, values in by_birth.items():
        data = np.asarray(values)
        low, high = np.percentile(data[picks].mean(1), [2.5, 97.5])
        aggregate[key] = [float(data.mean()), float(low), float(high)]
    _write_json(EVIDENCE / f"probe-{kind}-results.json", dict(
        kind=kind, births=BIRTHS, design_columns=("goal", "best_A", "best_B", "site_flip", "room_flip", "fixed_query",
                                                "fixed_door", "repeat", "history_split"),
        route_columns=("query", "door", "room", "endpoint", "paid"), protocol=signature, archives=archives,
        n_pairs=len(design), match_counts=match_counts, by_birth=by_birth, aggregate=aggregate,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--birth", type=int, choices=BIRTHS)
    parser.add_argument("--signature")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.birth is not None:
        collect(args.kind, args.birth, args.signature or register(args.kind))
        return
    signature = register(args.kind)
    if not args.summarize:
        DATA.mkdir(parents=True, exist_ok=True)
        env = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

        def run(birth):
            subprocess.run([sys.executable, "-m", __spec__.name, args.kind, "--birth", str(birth),
                            "--signature", signature], cwd=ROOT, env=env, check=True)

        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run, BIRTHS))
    summarize(args.kind, signature)


if __name__ == "__main__":
    main()
