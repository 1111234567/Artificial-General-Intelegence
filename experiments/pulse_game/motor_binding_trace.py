"""Trace frozen place and visit-order information across paired native requests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from . import running_start_credit as credit, running_start_sites as sites
from .running_start_sites_eval import audit_visit, store


EVIDENCE = sites.ROOT / "docs/evidence/motor-binding-20261121"
DATA = sites.ROOT / "data/motor-binding-20261121/trace"
PLAN = EVIDENCE / "trace-plan.md"
BIRTHS = sites.previous.BIRTHS
ORDERS = {
    "A4B4": (0,) * 4 + (1,) * 4,
    "B4A4": (1,) * 4 + (0,) * 4,
    "ABABABAB": (0, 1) * 4,
}
CALIBRATIONS = {"A4B4": (0,), "B4A4": (1,), "both": (0, 1)}
FOLDS = ((0, 3, 4), (1, 2, 5))
STAGES = ("precue", "mark", "prepare", "trial")
FIELDS = ("h", "trace", "fast", "candidate")
HEADS = ("A", "B", "mark0", "mark1", "earlier", "latest", "current")
POLICIES = ("natural", "integrated", "sampled")
MODES = ("live", "hidden")
KINDS = ("credit", "motor")
RIDGE, TIE = .01, 1e-7
BOOTSTRAP_SEED, BOOTSTRAP_N = 91406329, 20000
digest = sites.previous.digest


def load(kind, birth):
    if kind == "credit":
        return credit.load(birth)
    from . import motor_binding_native

    return motor_binding_native.load_final(birth, "motor")


def register(kind):
    sources = [PLAN, Path(__file__), Path(sites.__file__), Path(sites.world.__file__), Path(sites.world.reroute.__file__),
               Path(sites.body.__file__), Path(credit.__file__), Path(sites.evaluation.__file__)]
    if kind == "motor":
        from . import motor_binding_native

        sources.append(Path(motor_binding_native.__file__))
    spec = dict(
        kind=kind, births=BIRTHS, orders=ORDERS, fit_orders=CALIBRATIONS, stages=STAGES,
        panel="running_start_sites.panel, all 384 rows and per-site, per-local-visit original tape",
        checkpoints={str(birth): load(kind, birth)[2] for birth in BIRTHS},
        explored=0., modes=MODES, folds=FOLDS, fields=FIELDS, heads=HEADS, policies=POLICIES,
        ridge=RIDGE, tie=TIE, bootstrap_seed=BOOTSTRAP_SEED, bootstrap_repeats=BOOTSTRAP_N,
        sources={str(path.relative_to(sites.ROOT)): digest(path) for path in sources},
        torch=str(torch.__version__), numpy=np.__version__, backend="CPU", threads_per_worker=1,
    )
    path = protocol_path(kind)
    if not path.exists():
        store._write_json(path, spec)
    if json.loads(path.read_text(encoding="utf8")) != json.loads(json.dumps(spec)):
        raise ValueError(f"{kind} no longer matches its registered protocol")
    return spec, digest(path)


def protocol_path(kind):
    return EVIDENCE / f"trace-{kind}-protocol.json"


def archive_path(kind, birth):
    return DATA / f"{kind}-{birth}.npz"


def dual_request(model, state, game, tape, *, audit):
    """Fork the two real physical mark pulses before observing the next receipt."""
    fields = [(tuple(getattr(state, field) for field in FIELDS),)]
    branches = []
    policy = []
    draws = tape[0, 4]
    for mark in (0, 1):
        site = game.site_flip ^ mark
        marked = model.advance(state, sites.world.senses(state, room=site ^ game.site_flip), sites.SITE_TICKS)
        goal = model.advance(marked, sites.world.senses(marked, goal=game.goals), sites.world.GOAL_TICKS)
        ready = model.advance(goal, sites.world.senses(goal), sites.world.PREPARATION_TICKS)
        query = sites.world.select(model, ready, draws[:, 0], 0.)
        actual = sites.body.try_side(model, ready, query.side).final
        action = sites.world.select(model, actual, draws[:, 1], 0.)
        both = sites.evaluation.run_pair(model, ready)
        p_left, p_right = (sites.evaluation.motor_p(model, trial.final) for trial in both)
        marginal = (1. - query.probability) * p_left + query.probability * p_right
        torch.testing.assert_close(action.probability, torch.where(query.side.bool(), p_right, p_left), rtol=0, atol=3e-6)
        if audit:
            if not sites.evaluation.reroute.equal_state(ready, sites.prepare(model, state, game, site)):
                raise AssertionError("Split preparation differs from native preparation")
            committed, receipt = sites.physical(actual, game, site, action.side, model)
            native, native_receipt, native_query, native_action = sites.visit(model, state, game, site, draws)
            if not sites.evaluation.reroute.equal_state(committed, native):
                raise AssertionError("Split request differs from native physical visit")
            torch.testing.assert_close(audit_visit(receipt, query, action, game, site, draws),
                                       audit_visit(native_receipt, native_query, native_action, game, site, draws),
                                       rtol=0, atol=0)
        branches.append(tuple(tuple(getattr(stage, field) for field in FIELDS) for stage in (marked, ready, actual)))
        policy.append(torch.column_stack((action.probability, marginal, action.side)))
    fields.extend(zip(*branches, strict=True))
    return {stage: {field: torch.stack(block).flatten(2).numpy() for field, block in zip(FIELDS, zip(*group), strict=True)}
            for stage, group in zip(STAGES, fields, strict=True)}, torch.stack(policy).numpy()


def collect_order(model, game, tape, order, *, hide):
    blocks = {stage: {field: [] for field in FIELDS} for stage in STAGES}
    policies = []
    for chunk, ix in enumerate(np.array_split(np.arange(len(game)), 4)):
        subset = game.select(ix)
        draws = tape[:, :, ix]
        state = model.start(len(subset))
        for event, label in enumerate(order):
            site = torch.full((len(subset),), label, dtype=torch.long)
            draw = draws[label, order[:event].count(label)]
            state, receipt, query, action = sites.visit(model, state, subset, site, draw, hide=hide)
            audit_visit(receipt, query, action, subset, site, draw)
        stages, policy = dual_request(model, state, subset, draws, audit=chunk == 0)
        for stage in STAGES:
            for field in FIELDS:
                blocks[stage][field].append(stages[stage][field])
        policies.append(policy)
    return {stage: {field: np.concatenate(chunks, axis=1) for field, chunks in group.items()}
            for stage, group in blocks.items()}, np.concatenate(policies, axis=1)


def read_targets(table):
    _, a, b, flip, _, _ = table.T
    latent = (a, b)
    mark = (np.where(flip, b, a), np.where(flip, a, b))
    result = []
    for order in ORDERS.values():
        last = order[-1]
        result.append(np.stack([np.column_stack((*latent, *mark, latent[1 ^ last], latent[last], cue)) for cue in mark]))
    truth = np.stack(result)
    for ids in FOLDS:
        check = np.isin(table[:, 0], ids)
        np.testing.assert_array_equal(truth[:, :, check].mean(axis=2), .5)
    for goal in np.unique(table[:, 0]):
        np.testing.assert_array_equal(truth[:, :, table[:, 0] == goal].mean(axis=2), .5)
    return truth


def fit(blocks, truth, goals, *, precue):
    """Use the legacy block-normalized dual ridge with independent held-out goals."""
    norder, ncue, nscene, nhead = truth.shape
    if precue:
        # The shared pre-cue state gets the average label of the two prospective requests.
        target = truth.mean(axis=1, keepdims=True)
    else:
        target = truth
    shape = target.shape[:-1]
    target = torch.from_numpy((2. * target - 1.).reshape(-1, nhead))
    grams = []
    for field in FIELDS:
        x = torch.from_numpy(blocks[field].reshape(len(target), -1)).double()
        # Shift by a single reference for precision; fold-specific centering below cancels it.
        x -= x[0].clone()
        grams.append(x @ x.T)
    scores = np.full((len(FOLDS), len(CALIBRATIONS), norder, ncue, nscene, nhead), np.nan)
    for (fold, goal_ids), (calibration, order_ids) in product(enumerate(FOLDS), enumerate(CALIBRATIONS.values())):
        train = np.isin(np.arange(norder), order_ids)[:, None, None] & np.isin(goals, goal_ids)[None, None, :]
        train = np.flatnonzero(np.broadcast_to(train, shape))
        test = np.flatnonzero(np.broadcast_to(~np.isin(goals, goal_ids), shape))
        combined = torch.zeros((len(target), len(train)), dtype=torch.float64)
        for gram in grams:
            cross = gram[:, train]
            local = cross[train]
            local_mean = local.mean(dim=0)
            grand = local_mean.mean()
            variance = local.diag().mean() - grand
            if variance > 1e-14:
                combined += (cross - cross.mean(dim=1, keepdim=True) - local_mean + grand) / variance
        combined /= len(grams)
        response = target[train]
        center = response.mean(0)
        kernel = combined[train]
        kernel.diagonal().add_(RIDGE)
        coefficient = torch.linalg.solve(kernel, response - center)
        score = np.full((len(target), nhead), np.nan)
        score[test] = (combined[test] @ coefficient + center).numpy()
        scores[fold, calibration] = np.broadcast_to(score.reshape(*shape, nhead), (norder, ncue, nscene, nhead))
    return scores


def right_choice(score):
    return np.where(np.abs(score) <= TIE, .5, (score > 0).astype(float))


def audit_hidden(blocks, policy, table):
    goal, _, _, site_flip, room_flip, repeat = table.T
    blank = np.zeros(len(table), dtype=int)
    canonical = np.ravel_multi_index((goal, blank, blank, site_flip, room_flip, repeat), (6, 2, 2, 2, 2, 4))
    for values in (*blocks.values(), policy):
        np.testing.assert_array_equal(values, values[:, :, canonical])


@torch.inference_mode()
def collect(kind, birth, protocol_sha):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    path = protocol_path(kind)
    if digest(path) != protocol_sha:
        raise ValueError("Protocol changed between registration and collection")
    spec = json.loads(path.read_text(encoding="utf8"))
    for source, sha in spec["sources"].items():
        if digest(sites.ROOT / source) != sha:
            raise ValueError(f"Registered source changed: {source}")
    model, _, sha = load(kind, birth)
    if model.training or any(param.requires_grad for param in model.parameters()) or model.source != "live":
        raise ValueError("Expected a frozen, live-recall body")
    if sha != spec["checkpoints"][str(birth)]:
        raise ValueError("Checkpoint changed between registration and collection")
    path = archive_path(kind, birth)
    if path.exists():
        with np.load(path, allow_pickle=False) as prior:
            if (str(prior["protocol"]), str(prior["checkpoint"])) == (protocol_sha, sha):
                return
    game, table, tape = sites.panel()
    if len(game) != 384:
        raise ValueError("The registered panel no longer has 384 rows")
    truth = read_targets(table)
    raw = {}
    for mode in MODES:
        tracked, probabilities = zip(*(collect_order(model, game, tape, order, hide=mode == "hidden")
                                      for order in ORDERS.values()), strict=True)
        policy = np.stack(probabilities)
        raw[f"{mode}/policy"] = policy
        for stage in STAGES:
            blocks = {field: np.stack([row[stage][field] for row in tracked]) for field in FIELDS}
            if mode == "hidden":
                audit_hidden(blocks, policy, table)
            score = fit(blocks, truth, table[:, 0], precue=stage == "precue")
            expected = np.broadcast_to(np.array([np.isin(table[:, 0], ids) for ids in FOLDS])[:, None, None, None, :, None],
                                       score.shape)
            np.testing.assert_array_equal(np.isnan(score), expected)
            if not np.isfinite(score[~expected]).all():
                raise AssertionError("Nonfinite held-out readout")
            if stage == "precue":
                np.testing.assert_array_equal(score[:, :, :, 0], score[:, :, :, 1])
            raw[f"{mode}/{stage}"] = score
    store._write_raw(path, **raw, truth=truth, design=table, checkpoint=sha, protocol=protocol_sha)
    print(f"{kind} {birth}: stages and no-feedback equality verified", flush=True)


def correct(right, best):
    return np.where(best, right, 1. - right)


def current_measures(right, truth, cue_is_earlier, conflict, *, continuous=None):
    current, latest = truth[..., -1], truth[..., -2]
    agreement = correct(right, current)
    uses_latest = correct(right, latest)
    earlier_conflict = cue_is_earlier & conflict
    result = {
        "current/all": float(agreement.mean()),
        "current/conflict": float(agreement[conflict].mean()),
        "current/earlier_conflict": float(agreement[earlier_conflict].mean()),
        "current/latest_conflict": float(agreement[~cue_is_earlier & conflict].mean()),
        "latest/conflict": float(uses_latest[conflict].mean()),
        "latest/earlier_conflict": float(uses_latest[earlier_conflict].mean()),
        "current_minus_latest/conflict": float((agreement[conflict] - uses_latest[conflict]).mean()),
        "both_forks/conflict": float(agreement.prod(axis=0)[conflict[0]].mean()),
    }
    switches = (2. * current[1] - 1.) * (right[1] - right[0])
    # Across conflict pairs, accuracy minus 0.5 is half this orthogonalized switch score.
    result["paired_switch/conflict"] = float(switches[conflict[0]].mean())
    if continuous is not None:
        delta = (2. * current[1] - 1.) * (continuous[1] - continuous[0])
        result["paired_switch_continuous/conflict"] = float(delta[conflict[0]].mean())
    return result


def reader_measures(score, truth, table, order):
    right = right_choice(score)
    # Marker 0 names site_flip, which is older iff it differs from the last site.
    mark0_is_earlier = table[:, 3] != order[-1]
    earlier = np.stack((mark0_is_earlier, ~mark0_is_earlier))
    conflict = truth[..., 0] != truth[..., 1]
    result = current_measures(right[..., -1], truth, earlier, conflict, continuous=score[..., -1])
    marks = np.stack((right[0, :, 2], right[1, :, 3]))
    result.update({f"mark_read/{k}": v for k, v in current_measures(marks, truth, earlier, conflict).items()})
    all_correct = correct(right, truth)
    for i, head in enumerate(HEADS[:-1]):
        result[f"heads/{head}/all"] = float(all_correct[..., i].mean())
        result[f"heads/{head}/conflict"] = float(all_correct[..., i][conflict].mean())
        if head in HEADS[:2]:
            lat = HEADS.index(head)
            age = "latest" if lat == order[-1] else "earlier"
            result[f"fixed_label_as_{age}/all"] = result[f"heads/{head}/all"]
            opposite = right[..., 1 ^ lat]
            result[f"swapped_labels_as_{age}/all"] = float(correct(opposite, truth[..., lat]).mean())
    return result


def measures(raw, design):
    truth = raw["truth"]
    np.testing.assert_array_equal(truth, read_targets(design))
    goals = design[:, 0]
    selections = [~np.isin(goals, ids) for ids in FOLDS]
    result = {}
    for mode in MODES:
        for j, (test_order, order) in enumerate(ORDERS.items()):
            conflict = truth[j, ..., 0] != truth[j, ..., 1]
            mark0_is_earlier = design[:, 3] != order[-1]
            earlier = np.stack((mark0_is_earlier, ~mark0_is_earlier))
            for p, policy in enumerate(POLICIES):
                value = raw[f"{mode}/policy"][j, ..., p]
                for k, v in current_measures(value, truth[j], earlier, conflict).items():
                    result[f"{mode}/policy/{test_order}/{policy}/{k}"] = v
            for stage, (k, calibration) in product(STAGES, enumerate(CALIBRATIONS)):
                score = raw[f"{mode}/{stage}"][:, k, j]
                combined = np.where(selections[0][None, :, None], score[0], score[1])
                for name, v in reader_measures(combined, truth[j], design, order).items():
                    result[f"{mode}/crossfit/{stage}/{calibration}/{test_order}/{name}"] = v
                if mode == "live" and stage == "precue" and calibration == "A4B4":
                    ix = selections[0]
                    old = reader_measures(score[0][:, ix], truth[j][:, ix], design[ix], order)
                    for name, v in old.items():
                        result[f"{mode}/legacy_split/{stage}/{calibration}/{test_order}/{name}"] = v
    return result


def contrasts(result):
    derived = {}
    for cal, order in product(CALIBRATIONS, ORDERS):
        for mode, (early, late) in product(MODES, zip(STAGES, STAGES[1:])):
            for metric in ("current/conflict", "current/earlier_conflict", "heads/mark0/all", "heads/mark1/all",
                           "heads/earlier/all", "heads/latest/all", "paired_switch/conflict"):
                tail = f"{cal}/{order}/{metric}"
                derived[f"{mode}/stage_delta/{late}-minus-{early}/{tail}"] = (
                    result[f"{mode}/crossfit/{late}/{tail}"] - result[f"{mode}/crossfit/{early}/{tail}"])
    for mode, stage, test in product(MODES, STAGES, ORDERS):
        for metric in ("current/conflict", "heads/A/all", "heads/B/all", "heads/mark0/all", "heads/mark1/all",
                       "heads/earlier/all", "heads/latest/all"):
            suffix = f"/{test}/{metric}"
            derived[f"{mode}/both_minus_single/{stage}{suffix}"] = result[f"{mode}/crossfit/{stage}/both{suffix}"] - (
                result[f"{mode}/crossfit/{stage}/A4B4{suffix}"] + result[f"{mode}/crossfit/{stage}/B4A4{suffix}"]) / 2
    for fit, mode, stage in product(("A4B4", "B4A4"), MODES, STAGES):
        opposite = "B4A4" if fit == "A4B4" else "A4B4"
        base = f"{mode}/crossfit/{stage}/{fit}"
        for metric in ("current/conflict", "heads/A/all", "heads/B/all", "heads/mark0/all", "heads/mark1/all",
                       "heads/earlier/all", "heads/latest/all"):
            derived[f"{mode}/cross_order_delta/{stage}/{fit}/{metric}"] = (
                result[f"{base}/{opposite}/{metric}"] - result[f"{base}/{fit}/{metric}"])
    base = "live/legacy_split/precue/A4B4"
    for label in ("A", "B"):
        metric = f"heads/{label}/all"
        derived[f"live/legacy_split_delta/{label}"] = (
            result[f"{base}/B4A4/{metric}"] - result[f"{base}/A4B4/{metric}"])
    return derived


def uncertainty(by_birth):
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(BIRTHS), size=(BOOTSTRAP_N, len(BIRTHS)))
    out = {}
    for key, series in by_birth.items():
        values = np.asarray(series)
        interval = np.quantile(values[draws].mean(axis=1), (.025, .975))
        out[key] = [float(values.mean()), *interval.tolist()]
    return out


def summarize(kind, spec, protocol_sha):
    bank, manifest = {}, {}
    _, design, _ = sites.panel()
    for birth in BIRTHS:
        path = archive_path(kind, birth)
        with np.load(path, allow_pickle=False) as raw:
            sha = spec["checkpoints"][str(birth)]
            if (str(raw["protocol"]), str(raw["checkpoint"])) != (protocol_sha, sha):
                raise ValueError(f"Stale readout {path}")
            np.testing.assert_array_equal(raw["design"], design)
            result = measures(raw, design)
        # Balance by private map must retain chance even on conflict under hidden feedback.
        hidden = [v for k, v in result.items() if k.startswith("hidden/") and not any(
            part in k for part in ("both_forks/", "paired_switch", "current_minus_latest"))]
        np.testing.assert_allclose(hidden, .5, atol=3e-6, rtol=0)
        for key, value in (result | contrasts(result)).items():
            bank.setdefault(key, []).append(value)
        manifest[path.name] = dict(checkpoint_sha256=sha, archive_sha256=digest(path))
    if kind == "credit":
        old = json.loads((sites.EVIDENCE / "site-probe-results.json").read_text(encoding="utf8"))
        for site in ("A", "B"):
            np.testing.assert_allclose(bank[f"live/legacy_split/precue/A4B4/A4B4/heads/{site}/all"],
                                       old["by_birth"][f"credit/live/4/all/{site}"], atol=1e-12, rtol=0)
    store._write_json(EVIDENCE / f"trace-{kind}-results.json", dict(
        protocol_sha256=protocol_sha, births=BIRTHS, archives=manifest,
        goal_only_accuracy=.5, outcomes_per_order=384, conflict_outcomes_per_order=192,
        by_birth=bank, summary=uncertainty(bank),
    ))


def compare():
    a, b = (json.loads((EVIDENCE / f"trace-{kind}-results.json").read_text(encoding="utf8")) for kind in KINDS)
    if a["births"] != b["births"] or a["by_birth"].keys() != b["by_birth"].keys():
        raise ValueError("Cohorts or result metrics do not match")
    delta = {metric: (np.asarray(b["by_birth"][metric]) - a["by_birth"][metric]).tolist()
             for metric in a["by_birth"]}
    store._write_json(EVIDENCE / "trace-motor-minus-credit.json", dict(
        births=BIRTHS, credit_protocol=a["protocol_sha256"], motor_protocol=b["protocol_sha256"],
        by_birth=delta, summary=uncertainty(delta),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=KINDS, default="credit")
    parser.add_argument("--birth", type=int, choices=BIRTHS)
    parser.add_argument("--jobs", type=int, choices=range(1, 4), default=2)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.compare:
        compare()
        return
    if args.worker:
        collect(args.kind, args.birth, args.worker)
        return
    spec, sha = register(args.kind)
    print(f"{args.kind} trace protocol {sha}", flush=True)
    if args.register:
        return
    if args.summarize:
        summarize(args.kind, spec, sha)
        return

    def worker(birth):
        env = os.environ | {"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        subprocess.run([sys.executable, "-m", __spec__.name, "--kind", args.kind,
                        "--birth", str(birth), "--worker", sha], env=env, check=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(worker, (args.birth,) if args.birth else BIRTHS))
    if args.birth is None:
        summarize(args.kind, spec, sha)


if __name__ == "__main__":
    main()
