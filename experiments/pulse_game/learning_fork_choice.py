"""Select an existing training branch using only checkpoint-time observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np
import torch

from . import learning_fork_future as future
from . import learning_fork_future_eval as evaluation
from . import learning_fork_path_probe as probe


paths, fit = future.paths, future.fit
store, digest = paths.store, paths.DIGEST
physics = probe.physics
PLAN = future.EVIDENCE / "choice-plan.md"
PROTOCOL = future.EVIDENCE / "choice-protocol.json"
SELECTION = future.EVIDENCE / "choice-selection.json"
RESULTS = future.EVIDENCE / "choice-results.json"
DATA = future.DATA.parent / "choice"
VALIDATION_SEED, BOOTSTRAP_SEED = 5621591, 5621601
REPEATS, LIVES_PER_CELL, BOOTSTRAPS = 32, 12, 100_000
CELLS = tuple(product(probe.old_panel.TIMES.values(), (0, 1)))
CANDIDATES = future.ORIGINALS


def register():
    _, replay = paths.register()
    spec = dict(
        plan=digest(PLAN), code=digest(__file__), replay=replay, final_eval=evaluation.register(),
        final_draw_seed=evaluation.DRAW_SEED, probe=probe.register(),
        dependencies={module.__name__: digest(module.__file__) for module in (physics, physics.SITES, future, fit)},
        windows={kind: future.window(kind)[1] for kind in future.OBJECTIVES},
        objectives=list(future.OBJECTIVES), pairs=[list(pair) for pair in zip(future.PREFIXES, future.FUTURES, strict=True)],
        candidates=list(CANDIDATES), timing_site_cells=[[list(timing), site] for timing, site in CELLS],
        validation_seed=VALIDATION_SEED, repeats=REPEATS, lives_per_cell=LIVES_PER_CELL,
        bootstrap_seed=BOOTSTRAP_SEED, bootstraps=BOOTSTRAPS,
        torch=str(torch.__version__), numpy=np.__version__, intraop=1, interop=1,
    )
    if not PROTOCOL.is_file():
        store._write_json(PROTOCOL, spec)
    if paths.read_json(PROTOCOL) != spec:
        raise ValueError("Choice protocol changed")
    return digest(PROTOCOL)


def validation_design(prefix):
    """Draw independently within each timing and first-site cell."""
    designs, visits = [], []
    for repeat in range(REPEATS):
        rng = np.random.default_rng([VALIDATION_SEED, prefix, repeat])
        latent = rng.integers([6, 2, 2, 2], size=(len(CELLS), LIVES_PER_CELL, 4))
        designs.append(latent[..., [0, 1, 1, 2, 3]])
        visits.append(rng.random((len(CELLS), 7, LIVES_PER_CELL, 2), dtype=np.float32))
    return np.stack(designs, axis=1), np.stack(visits, axis=2)


@torch.inference_mode()
def validation_rows(model, head, designs, visits):
    _, repeats, lives, _ = designs.shape
    n = repeats * lives
    cells = []
    for (timing, first), design, draws in zip(CELLS, designs, visits, strict=True):
        table = design.reshape(n, 5)
        scene = physics.SITES.make_game(table)
        old = 1 - first
        ids = tuple(torch.full((n,), site, dtype=torch.long) for site in (0, 1))
        positions = np.broadcast_to(timing, (n, 2)).copy()
        state = (model.start(n), *head.start(n))
        records = []

        def visit(source, terrain, site, index):
            ticket = draws[index].reshape(n, 2)
            *updated, row, codes = physics.actual_visit(model, head, *source, terrain, ids[site],
                                                        torch.from_numpy(ticket), scene.best, positions, 16, False)
            grading = table.copy()
            grading[:, 1:3] = terrain.best.numpy()
            physics.verify_route(grading, scene.best.numpy(), site, ticket, positions, 16, False, row, codes)
            records.append(row.reshape(repeats, lives, -1))
            return updated

        for index, site in enumerate((first, old, first, old)):
            state = visit(state, scene, site, index)
        truth = scene.best.clone()
        truth[:, first] ^= 1
        altered = replace(scene, best=truth)
        after = visit(state, altered, first, 4)
        visit(after, altered, first, 5)
        visit(after, altered, old, 6)
        cells.append(np.stack(records))
    return np.stack(cells)


def immediate_both(model, head, panel):
    _, table, draws = panel
    eligible = table[:, 1] == table[:, 2]
    design = table[eligible, :5]
    cells = []
    targets = []
    draws = draws.numpy()[:, :, eligible]
    for _, first in CELLS:
        old = 1 - first
        cells.append(draws[[first, old, first, old, first, first, old], [0, 0, 1, 1, 2, 3, 3]])
        targets.append(np.stack((1 - design[:, 1 + first], design[:, 1 + old])))
    by_cell = np.broadcast_to(design, (len(CELLS), 1, *design.shape))
    rows = validation_rows(model, head, by_cell, np.stack(cells)[:, :, None])
    integrated = rows[:, -2:, 0, :, 0]
    return np.where(np.stack(targets), integrated, 1 - integrated).astype(np.float64).prod(axis=1).mean().item()


def probability_first(signed_difference):
    difference = np.asarray(signed_difference)
    return np.where(difference > 0, 1., np.where(difference < 0, 0., .5)).mean().item()


def observe_pair(task):
    kind, prefix, protocol = task
    name = f"{kind}-{prefix}"
    archive = DATA / f"{name}.npz"
    result = DATA / f"{name}.json"
    if result.is_file():
        record = paths.read_json(result)
        if record["protocol"] != protocol or record["archive"] != digest(archive):
            raise ValueError(f"Choice validation cache changed: {name}")
        return name, record

    spec, _ = paths.register()
    model, head = paths.replica.start(spec)
    head.eval().requires_grad_(False)
    histories = probe.geometry_inputs()
    immediate_panel = evaluation.panel()
    window, window_hash = future.window(kind)
    prefix_file = future.DATA / "starts" / f"prefix-{kind}-{prefix}.pt"
    prefix_hash = digest(prefix_file)
    designs, draws = validation_design(prefix)
    sealed, raw, check = {}, {}, None
    for block in CANDIDATES:
        path = future.starts_path(kind, prefix, block)
        initial = evaluation.start_key(kind, prefix, window, window_hash)
        key = dict(**initial, block=block, prefix_sha=prefix_hash)
        saved = evaluation.load_checkpoint(path, key, window["hi"], spec)
        head.load_state_dict(saved["head"], strict=True)
        paths.replica.verify_frozen(model, head, spec)
        rows = validation_rows(model, head, designs, draws)
        counts = (rows[:, -2:, ..., -1] > 0).all(axis=1).sum(axis=(0, 2))
        probability = immediate_both(model, head, immediate_panel)
        if (kind, prefix, block) == (future.OBJECTIVES[0], future.PREFIXES[0], CANDIDATES[0]):
            complete, _ = evaluation.measure_behavior(model, head, immediate_panel)
            check = probability - complete["after"]["both"]
            np.testing.assert_allclose(check, 0., atol=2e-7, rtol=0.)
        geometry = probe.geometry(model, head, histories)
        raw[str(block)] = rows
        sealed[str(block)] = dict(checkpoint=digest(path), counts=counts.tolist(), heldout_both=probability,
                                  absolute_cosine=geometry["absolute_cosine"])
    first, second = (sealed[str(block)] for block in CANDIDATES)
    count_gap = np.asarray(first["counts"]) - np.asarray(second["counts"])
    probabilities = dict(
        actual_receipts=probability_first(count_gap), uniform=.5,
        smaller_cosine=probability_first(second["absolute_cosine"] - first["absolute_cosine"]),
        larger_immediate=probability_first(first["heldout_both"] - second["heldout_both"]),
    )
    store._write_raw(archive, designs=designs, draws=draws, protocol=protocol, **raw)
    record = dict(protocol=protocol, candidates=sealed, probability_first=probabilities,
                  count_ties=int((count_gap == 0).sum()), prefix_checkpoint=prefix_hash, archive=digest(archive),
                  immediate_score_cross_check=check)
    store._write_json(result, record)
    print(name, probabilities, flush=True)
    return name, record


def observe(protocol, jobs):
    tasks = list(product(future.OBJECTIVES, future.PREFIXES, [protocol]))
    if jobs == 1:
        records = dict(map(observe_pair, tasks))
    else:
        with ProcessPoolExecutor(jobs, initializer=evaluation.worker_init) as workers:
            records = dict(workers.map(observe_pair, tasks))
    store._write_json(SELECTION, dict(protocol=protocol, cases=records))


def terminal_score(kind, prefix, block, suffix, start, final_protocol):
    name = f"{kind}-{prefix}-{block}-{suffix}"
    path = evaluation.DIRECTORY / f"{name}.json"
    record = paths.read_json(path)
    checkpoint = digest(future.endpoint(kind, prefix, block, suffix))
    key = record["key"]
    expected = dict(kind=kind, prefix=prefix, block=block, future=suffix, initial=start, checkpoint=checkpoint,
                    source=digest(future.__file__), plan=digest(future.PLAN), protocol=final_protocol)
    if key != expected or record["steps"] != fit.STEPS or record["archive"] != digest(path.with_suffix(".npz")):
        raise ValueError(f"Future outcome fingerprint changed: {name}")
    return record["reversal"]["after"]["both"], record["shared_tape_sha256"], digest(path)


def assess(protocol):
    observed = paths.read_json(SELECTION)
    if observed["protocol"] != protocol:
        raise ValueError("Choice selection must be sealed before reading future outcomes")
    for name, choice in observed["cases"].items():
        if choice["archive"] != digest(DATA / f"{name}.npz"):
            raise ValueError(f"Validation archive changed: {name}")
    final_protocol = digest(evaluation.PROTOCOL)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(len(future.PREFIXES), size=(BOOTSTRAPS, len(future.PREFIXES)))
    out = {}
    for kind in future.OBJECTIVES:
        pairs = {}
        for prefix, suffix in zip(future.PREFIXES, future.FUTURES, strict=True):
            choice = observed["cases"][f"{kind}-{prefix}"]
            levels, tape_hashes, fingerprints = zip(*(terminal_score(
                kind, prefix, block, suffix, choice["candidates"][str(block)]["checkpoint"], final_protocol)
                for block in CANDIDATES), strict=True)
            if tape_hashes[0] != tape_hashes[1]:
                raise ValueError(f"Unmatched future for {kind}/{prefix}")
            gap = levels[0] - levels[1]
            metrics = {}
            for rule, probability in choice["probability_first"].items():
                level = probability * levels[0] + (1. - probability) * levels[1]
                hit = probability if gap > 0 else (1. - probability if gap < 0 else .5)
                metrics[rule] = dict(terminal_both=level, gain_vs_uniform=(probability - .5) * gap, hit=hit)
            pairs[str(prefix)] = dict(suffix=suffix, terminal_both=list(levels), terminal_gap=gap, metrics=metrics,
                                      final_outcomes=list(fingerprints), shared_tape=tape_hashes[0])
        summary = {}
        rules = next(iter(pairs.values()))["metrics"]
        for rule in rules:
            columns = {}
            for field in ("terminal_both", "gain_vs_uniform", "hit"):
                values = np.asarray([pair["metrics"][rule][field] for pair in pairs.values()])
                columns[field] = dict(mean=values.mean().item(),
                                      ci95=np.quantile(values[indices].mean(1), [.025, .975]).tolist())
            summary[rule] = columns
        out[kind] = dict(pairs=pairs, summary=summary)
    store._write_json(RESULTS, dict(protocol=protocol, selection=digest(SELECTION), final_protocol=final_protocol,
                                   result=out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("register", "validate", "score"))
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    protocol = register()
    if args.phase == "validate":
        DATA.mkdir(parents=True, exist_ok=True)
        observe(protocol, args.jobs)
    elif args.phase == "score":
        assess(protocol)


if __name__ == "__main__":
    main()
