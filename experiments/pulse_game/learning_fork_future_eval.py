"""Audit and evaluate the complete registered continuation panel on CPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from itertools import product
import os

import numpy as np
import torch

from . import learning_fork_future as future
from . import learning_fork_path_behavior as behavior
from . import learning_fork_path_probe as probe
from . import learning_fork_swap as swap


paths, fit = future.paths, future.fit
published = probe.published_eval
store, digest = paths.store, paths.DIGEST
DIRECTORY = future.DATA / "eval"
PROTOCOL = future.EVIDENCE / "future-eval-protocol.json"
DRAW_SEED = 5621549
BOOTSTRAP_SEED = 5621561
BOOTSTRAP_DRAWS = 100_000


def panel():
    scene, table, old = behavior.behavior_panel()
    _, group = np.unique(table[:, [0, 3, 4, 5]], axis=0, return_inverse=True)
    rng = np.random.default_rng([DRAW_SEED, paths.BIRTH])
    draws = rng.random((2, 6, int(group.max()) + 1, 2), dtype=np.float32)[:, :, group]
    prior_fresh = behavior.behavior_panel(fresh=True)[2]
    if np.array_equal(old.numpy(), draws) or np.array_equal(prior_fresh.numpy(), draws):
        raise ValueError("Fresh evaluation draws reused a previous panel")
    return scene, table, torch.from_numpy(draws)


def array_digest(*values):
    contents = sha256()
    for value in values:
        value = np.asarray(value)
        contents.update(repr((value.shape, value.dtype.str)).encode("ascii"))
        contents.update(value.tobytes())
    return contents.hexdigest()


def register():
    _, replay = paths.register()
    scene, table, draws = panel()
    spec = dict(
        plan=digest(future.PLAN), script=digest(__file__), replay=replay,
        windows={kind: future.window(kind)[1] for kind in future.OBJECTIVES},
        dependencies={module.__name__: digest(module.__file__) for module in
                      (future, behavior, probe, published, probe.physics, fit, fit.world, swap)},
        birth=paths.BIRTH, fresh_draw_seed=DRAW_SEED,
        fresh_panel=array_digest(table, draws, scene.best),
        timing={name: list(pair) for name, pair in probe.old_panel.TIMES.items()},
        history_fixture=digest(probe.HISTORY), published_behavior=digest(published.REPORT),
        published_geometry=digest(fit.EVIDENCE / "replica-geometry.json"),
        original_prefixes=list(future.ORIGINALS), fresh_prefixes=list(future.PREFIXES),
        common_suffixes=list(future.FUTURES), jobs_intraop=1, jobs_interop=1,
        torch=str(torch.__version__), numpy=np.__version__,
        bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED,
        primary="After-receipt both-correct probability product on reversal final-conflict rows",
        retention="No-change control on final-conflict rows and on the same prior-agree rows as reversal",
    )
    if not PROTOCOL.is_file():
        store._write_json(PROTOCOL, spec)
    if paths.read_json(PROTOCOL) != spec:
        raise ValueError(f"Continuation evaluation registration changed: {PROTOCOL}")
    return digest(PROTOCOL)


@torch.inference_mode()
def measure_behavior(model, head, inputs):
    """Share the four real visits and match the reversal and unchanged branches."""
    scene, table, draws = inputs
    n = len(scene)
    identities = tuple(torch.full((n,), site, dtype=torch.long) for site in (0, 1))
    initial = (model.start(n), *head.start(n))
    totals = {}
    archive = {}

    def record(label, mask, local, old, local_goal, old_goal):
        p_local, sample_local = published.site_scores(local, local_goal)
        p_old, sample_old = published.site_scores(old, old_goal)
        measures = (p_local * p_old, p_local, p_old, sample_local & sample_old, sample_local, sample_old)
        totals.setdefault(label, []).append([int(mask.sum()), *(float(value[mask].mean()) for value in measures)])

    for (timing, time), first in product(probe.old_panel.TIMES.items(), (0, 1)):
        other = 1 - first
        name = f"{timing}/{first}"
        positions = np.broadcast_to(time, (n, 2)).copy()

        def visit(key, state, terrain, site, draw):
            *next_state, row, codes = probe.physics.actual_visit(
                model, head, *state, terrain, identities[site], draws[site, draw], scene.best, positions, 16, False)
            grading = table.copy()
            grading[:, 1:3] = terrain.best.numpy()
            probe.physics.verify_route(grading, scene.best.numpy(), site, draws[site, draw].numpy(),
                                       positions, 16, False, row, codes)
            archive[f"{name}/{key}"] = row
            archive[f"sensors/{name}/{key}"] = codes
            return next_state, row

        stable = initial
        for index, site in enumerate((first, other, first, other)):
            stable, _ = visit(f"history/{index + 1}", stable, scene, site, index // 2)
        altered = scene.best.clone()
        altered[:, first] ^= 1
        changed = replace(scene, best=altered)
        other_goal = scene.best[:, other].numpy()
        new_goal = changed.best[:, first].numpy()
        original_goal = scene.best[:, first].numpy()
        conflict = new_goal != other_goal
        current, paid_flip = visit("flip/receipt", stable, changed, first, 2)
        retained, paid_stay = visit("stay/receipt", stable, scene, first, 2)
        np.testing.assert_array_equal(paid_flip[:, :7], paid_stay[:, :7])
        np.testing.assert_array_equal(paid_flip[:, 7], -paid_stay[:, 7])
        before_new = visit("flip/before_new", stable, changed, first, 3)[1]
        before_old = visit("flip/before_old", stable, changed, other, 3)[1]
        flip_new = visit("flip/after_new", current, changed, first, 3)[1]
        flip_old = visit("flip/after_old", current, changed, other, 3)[1]
        stay_first = visit("stay/first", retained, scene, first, 3)[1]
        stay_other = visit("stay/other", retained, scene, other, 3)[1]
        record("before", conflict, before_new, before_old, new_goal, other_goal)
        record("after", conflict, flip_new, flip_old, new_goal, other_goal)
        record("stay_conflict", ~conflict, stay_first, stay_other, original_goal, other_goal)
        record("stay_same_lives", conflict, stay_first, stay_other, original_goal, other_goal)
        for label, paid, goal in (("flip_receipt", paid_flip, new_goal), ("stay_receipt", paid_stay, original_goal)):
            prob, actual = published.site_scores(paid, goal)
            totals.setdefault(label, []).append([int(conflict.sum()), float(prob[conflict].mean()),
                                                float(actual[conflict].mean())])

    metrics = ("both", "current", "old", "sample_both", "sample_current", "sample_old")
    result = {}
    for label, groups in totals.items():
        names = ("current", "sample_current") if label.endswith("receipt") else metrics
        values = np.asarray(groups)
        if not np.all(values[:, 0] == 192):
            raise ValueError("The reversal panel is no longer balanced")
        result[label] = dict(zip(names, values[:, 1:].mean(0).tolist(), strict=True))
    result["rows_per_measure"] = 768
    result["audited_route_rows"] = sum(len(value) for key, value in archive.items() if not key.startswith("sensors/"))
    return result, archive


def load_checkpoint(path, expected, step, spec):
    values = torch.load(path, weights_only=True, map_location="cpu")
    if values["key"] != expected or values["step"] != step:
        raise ValueError(f"Incompatible checkpoint: {path}")
    check_frozen_adam(values, step, spec)
    return values


def check_frozen_adam(values, step, spec):
    if values.get("frozen_body", spec["initial"]["body"]) != spec["initial"]["body"]:
        raise ValueError("Frozen body fingerprint differs")
    inherited = {key.split(".", 1)[1]: tensor for key, tensor in values["head"].items() if key.startswith("inherited.")}
    if fit.prior.state_digest(inherited) != spec["initial"]["inherited"]:
        raise ValueError("Frozen inherited head fingerprint differs")
    state = values["opt"]["state"]
    recorded = {parameter for group in values["opt"]["param_groups"] for parameter in group["params"]}
    if not recorded or set(state) != recorded or any(item["step"].item() != step for item in state.values()):
        raise ValueError(f"Adam state is inconsistent with step {step}")
    for tensor in (*values["head"].values(), *(column for item in state.values() for column in item.values())):
        if not torch.isfinite(tensor).all():
            raise ValueError("Nonfinite checkpoint tensor")


def tape_batches(tape, steps):
    return [fit.episode(tape, step) for step in steps]


def tape_hash(batches):
    return array_digest(*(tensor for pre, post, order, display, draws, visual, reward in batches for tensor in
                          (pre.goals, pre.best, pre.site_flip, pre.room_flip, post.best, order, display, draws, visual, reward)))


def audit_updates(checkpoint, batches):
    ledger, logs = checkpoint["ledger"], np.asarray(checkpoint["logs"])
    if len(ledger) != len(batches) or logs.shape != (len(batches), 4) or not np.isfinite(logs).all():
        raise ValueError("Training budget or metric count differs")
    actual = []
    for row, (before, after, order, shown, *_) in zip(ledger, batches, strict=True):
        if row.shape != (6, fit.BATCH, 6) or row.dtype != torch.int8:
            raise ValueError("Incorrect visit count or receipt format")
        site, door, room, endpoint, visible, paid = row.long().unbind(-1)
        if not torch.all((door == 0) | (door == 1)):
            raise ValueError("Invalid sampled physical door")
        np.testing.assert_array_equal(site, order)
        good = torch.cat((before.best.T.gather(0, order[:3]), after.best.T.gather(0, order[3:])))
        truth = 2 * (door == good).long() - 1
        display = 2 * (door == shown.T.gather(0, order)).long() - 1
        np.testing.assert_array_equal(room, door ^ before.room_flip)
        np.testing.assert_array_equal(paid, truth)
        np.testing.assert_array_equal(before.goals.T.gather(0, endpoint), truth)
        np.testing.assert_array_equal(before.goals.T.gather(0, visible), display)
        if not torch.all((site == 0).sum(0) == 3) or not torch.all(site[-1] != site[-2]):
            raise ValueError("Training visit balance differs")
        actual.append((paid.float().mean().item(), paid[-2:].gt(0).all(0).float().mean().item()))
    np.testing.assert_array_equal(logs[:, :2], actual)
    return dict(updates=len(ledger), lives=len(ledger) * fit.BATCH, visits=len(ledger) * fit.BATCH * 6,
                sampled_door_sha256=array_digest(*(row[:, :, 1] for row in ledger)),
                sampled_paid_sha256=array_digest(*(row[:, :, 5] for row in ledger)),
                last_training_metrics=logs[-min(fit.INTERVAL, len(logs)):].mean(0).tolist())


def start_key(kind, prefix, config, window_hash):
    return dict(kind=kind, prefix=prefix, lo=config["lo"], hi=config["hi"], window=window_hash,
                source=digest(future.__file__), plan=digest(future.PLAN), update=digest(fit.__file__))


def audit_starts(spec):
    results = {}
    for kind in future.OBJECTIVES:
        config, window_hash = future.window(kind)
        lo, hi = config["lo"], config["hi"]
        batches = {tape: tape_batches(tape, range(lo, hi + 1)) for tape in future.ORIGINALS}
        hashes = {str(tape): tape_hash(rows) for tape, rows in batches.items()}
        if len(set(hashes.values())) != len(hashes):
            raise ValueError(f"The two {kind} donated block tapes are identical")
        prefixes, starts = {}, {}
        swap_spec = paths.read_json(future.EVIDENCE / f"swap-protocol-{kind}.json")
        swap_cases = {(case.receiver, case.block_tape): case for case in swap.cases(kind, swap_spec["schedule"])
                      if case.window == "selected"}
        for prefix in (*future.ORIGINALS, *future.PREFIXES):
            key = start_key(kind, prefix, config, window_hash)
            if prefix in future.ORIGINALS:
                path = paths.checkpoint_path(prefix, kind, lo - 1)
                original = paths.load_saved(prefix, kind, lo - 1)
                check_frozen_adam(original, lo - 1, spec)
                prefixes[str(prefix)] = dict(checkpoint=digest(path), updates=lo - 1,
                    lives=(lo - 1) * fit.BATCH, visits=(lo - 1) * fit.BATCH * 6,
                    sealed_replay=True, shared_tape_sha256=tape_hash(tape_batches(prefix, range(1, lo))))
            else:
                path = future.DATA / "starts" / f"prefix-{kind}-{prefix}.pt"
                initial = load_checkpoint(path, key, lo - 1, spec)
                prefix_batches = tape_batches(prefix, range(1, lo))
                prefixes[str(prefix)] = dict(checkpoint=digest(path), sealed_replay=False,
                    shared_tape_sha256=tape_hash(prefix_batches), **audit_updates(initial, prefix_batches))
            for block in future.ORIGINALS:
                location = future.starts_path(kind, prefix, block)
                identity = key | dict(block=block, prefix_sha=prefixes[str(prefix)]["checkpoint"])
                saved = load_checkpoint(location, identity, hi, spec)
                checks = {}
                if prefix in future.ORIGINALS:
                    case = swap_cases[prefix, block]
                    independent = swap.DIR / case.name / "block.pt"
                    replayed = torch.load(independent, weights_only=True, map_location="cpu")
                    for field in ("step", "head", "opt", "ledger", "logs"):
                        paths.assert_exact(saved[field], replayed[field], f"{case.name}/{field}")
                    checks["exact_independent_swap"] = digest(independent)
                starts[f"{prefix}/{block}"] = dict(checkpoint=digest(location), prefix_sha=identity["prefix_sha"],
                    shared_tape_sha256=hashes[str(block)], **audit_updates(saved, batches[block]), **checks)
        if len({item["shared_tape_sha256"] for item in prefixes.values()}) != len(prefixes):
            raise ValueError(f"Unintended common {kind} prefixes")
        for block in future.ORIGINALS:
            if len({item["sampled_door_sha256"] for name, item in starts.items() if name.endswith(f"/{block}")}) < 2:
                raise ValueError(f"Block {block} did not record receiver-specific actions")
        results[kind] = dict(lo=lo, hi=hi, source=config["source_tape"], other=config["other_tape"],
                             shared_block_hashes=hashes, prefixes=prefixes, starts=starts)
    return results


def verify_references(protocol, spec):
    report = paths.read_json(published.REPORT)
    path_report = paths.read_json(behavior.RESULTS)["by_lane"]
    model, head = paths.replica.start(spec)
    head.eval().requires_grad_(False)
    old_panel = behavior.behavior_panel()
    measures = {"parent": behavior.reversal(model, head, old_panel)}
    references = report["reference"]["parent"]["score"]
    labels = tuple(measures["parent"]["after"])
    prefix = published.PRIMARY.rsplit("/", 1)[0] + "/"
    for name in labels:
        np.testing.assert_allclose(measures["parent"]["after"][name], references[prefix + name], atol=2e-7, rtol=0)
    measures["parent"]["checkpoint"] = digest(paths.replica.PARENT)
    for kind, tape in product(future.OBJECTIVES, future.ORIGINALS):
        lane = f"{kind}/{tape}"
        saved = paths.load_saved(tape, kind, fit.STEPS)
        original = paths.old_run(tape, kind, spec)
        for name in ("head", "opt"):
            paths.assert_exact(saved[name], original[name], f"reference/{lane}/{name}")
        head.load_state_dict(saved["head"], strict=True)
        paths.replica.verify_frozen(model, head, spec)
        measured = behavior.reversal(model, head, old_panel)
        for name in labels:
            expected = report["results"][prefix + name][kind]["values"][report["tapes"].index(tape)]
            np.testing.assert_allclose(measured["after"][name], expected, atol=2e-7, rtol=0)
        path_sha = digest(paths.checkpoint_path(tape, kind, fit.STEPS))
        paths.assert_exact(dict(checkpoint=path_sha, **measured), path_report[lane][str(fit.STEPS)], f"reference/{lane}")
        measures[lane] = dict(checkpoint=path_sha, **measured)
    return dict(protocol=protocol, measures=measures)


def worker_init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def evaluate_group(task):
    kind, tape, protocol = task
    spec = paths.read_json(paths.REGISTRATION)
    config, _ = future.window(kind)
    model, head = paths.replica.start(spec)
    head.eval().requires_grad_(False)
    geometry = probe.geometry_inputs()
    inputs = panel()
    scene, table, draws = inputs
    _, hi = config["lo"], config["hi"]
    suffix = tape_batches(tape, range(hi + 1, fit.STEPS + 1))
    suffix_hash = tape_hash(suffix)
    cases = [case for case in future.cases() if case[0] == kind and case[-1] == tape]
    for _, prefix, block, _ in cases:
        name = f"{kind}-{prefix}-{block}-{tape}"
        checkpoint = future.endpoint(kind, prefix, block, tape)
        initial = future.starts_path(kind, prefix, block)
        key = dict(kind=kind, prefix=prefix, block=block, future=tape,
                   initial=digest(initial), source=digest(future.__file__), plan=digest(future.PLAN))
        audit_key = dict(protocol=protocol, checkpoint=digest(checkpoint), **key)
        result = DIRECTORY / f"{name}.json"
        destination = DIRECTORY / f"{name}.npz"
        if result.is_file():
            previous = paths.read_json(result)
            if previous["key"] != audit_key or previous["archive"] != digest(destination):
                raise ValueError(f"Incompatible evaluation result: {name}")
            continue
        saved = load_checkpoint(checkpoint, key, fit.STEPS, spec)
        training = audit_updates(saved, suffix)
        head.load_state_dict(saved["head"], strict=True)
        paths.replica.verify_frozen(model, head, spec)
        measured, archive = measure_behavior(model, head, inputs)
        cosine = probe.geometry_rows(model, head, geometry)
        store._write_raw(destination, **archive, design=table, draws=draws.numpy(), display=scene.best.numpy(),
                         effective_read_cosine=cosine, checkpoint=audit_key["checkpoint"], protocol=protocol)
        store._write_json(result, dict(key=audit_key, archive=digest(destination), steps=fit.STEPS,
            shared_tape_sha256=suffix_hash, training=training, reversal=measured,
            geometry=probe.geometry_summary(cosine)))
        print(name, f'{measured["after"]["both"]:.4f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    worker_init()
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    protocol = register()
    spec = paths.read_json(paths.REGISTRATION)
    cases = [(kind, tape, protocol) for kind, tape in product(future.OBJECTIVES, future.FUTURES)]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=worker_init) as pool:
        pending = [pool.submit(evaluate_group, case) for case in cases]
        store._write_json(DIRECTORY / "starts-audit.json", dict(protocol=protocol, results=audit_starts(spec)))
        store._write_json(DIRECTORY / "reference-audit.json", verify_references(protocol, spec))
        for result in pending:
            result.result()


if __name__ == "__main__":
    main()
