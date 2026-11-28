"""Audit training and compare frozen affine readouts on conflicting physical returns."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
from itertools import product
import os
import subprocess
import sys

import numpy as np
import torch

from . import delayed_binding_inside as game, delayed_binding_inside_fit as fit
from . import delayed_binding_native_audit as native_audit
from . import delayed_binding_stream_eval as panel
from . import interleave_revisit_train as store


DIR = game.stream.DATA / "inside-eval"
RESULT = fit.EVIDENCE / "inside-results.json"
CELLS = dict(mixed=("natural", None), fixed=("natural", 10), zero=("natural", 0), long=("natural", 48),
             hidden=("hidden", None), off=("off", None))
ROW = ("integrated_right", "selected_query_right", "query", "door", "room", "endpoint", "paid", *game.DIAGNOSTICS)
ORIGINAL_RUN_SOURCE = "7fb0329d1684c450dd396c8006f36631146918da7013c6899b2c2b5fc3694e87"
ORIGINAL_COLLECT_FUNCTION = "c7394c736668272025dfb8839f158808780e199d8aed9381fe2a6b13d6387f40"


def path(birth, kind):
    return DIR / f"{kind}-{birth}.npz"


def audit_training(birth, kind):
    target = fit.path(birth, kind)
    ck = torch.load(target, weights_only=True, map_location="cpu")
    model, head, parent_sha = fit.initialize(birth, kind)
    fit.validate(ck, fit.signature(birth, kind, parent_sha), fit.state_digest(model.state_dict()),
                 fit.state_digest(head.state_dict()))
    assert ck["step"] == fit.STEPS
    equal = native_audit.assert_bits
    for name, value in head.inherited.state_dict().items():
        equal(value, ck["head"]["inherited." + name])
    for name, value in model.named_buffers():
        equal(value, ck["body"][name])
    live = dict(model.named_parameters())
    changed = {name: int((param != ck["body"][name]).sum()) for name, param in live.items()}
    if kind == "body":
        assert all(changed[k] > 0 for k in ("weight", "return_weight", *fit.native.PLASTIC_PARAMETERS))
        assert (ck["logs"][:, 4] > 0).any()
    else:
        assert not any(changed.values())
        assert (ck["logs"][:, 4] == 0).all()
    assert torch.isfinite(ck["logs"]).all() and torch.isfinite(ck["logits"]).all()
    replay, route, logits = fit.update(model, head, fit.new_optimizer(model, head, kind),
                                       *fit.sample(birth, 1), kind)
    for name, value in (("logs", replay), ("routes", route), ("logits", logits)):
        equal(ck[name][0], value)
    optimizer = fit.new_optimizer(model, head, kind)
    optimizer.load_state_dict(ck["optimizer"])
    assert game.sites.previous.optimizer_digest(optimizer) == ck["optimizer_sha256"]
    assert all(s["step"].item() == fit.STEPS for s in optimizer.state.values())
    all_lags = []
    for step, route in enumerate(ck["routes"], 1):
        scene, order, tape, lags = fit.sample(birth, step)
        all_lags.append(lags)
        site, query, door, room, end, paid = route.long().unbind(2)
        equal(site, order)
        equal(site.sum(0), torch.full((fit.BATCH,), 3))
        logits = ck["logits"][step - 1]
        query_draw, door_draw = tape.unbind(2)
        q, _, qlp = game.stream.old.port.pick(logits[:, :, 0], query_draw, 0.)
        d, _, dlp = game.stream.old.port.pick(logits[:, :, 1], door_draw, fit.EXPLORATION)
        equal(query, q)
        equal(door, d)
        equal(room, door ^ scene.room_flip)
        best = scene.best.T.gather(0, site)
        equal(end, torch.where(door == best, scene.goals.argmax(1), scene.goals.argmin(1)))
        equal(paid, 2 * (door == best).long() - 1)
        equal(paid.float(), scene.goals.T.gather(0, end))
        returns = paid.float().flip((0,)).cumsum(0).flip((0,))
        advantage = (returns - returns.mean(1, keepdim=True)) * (fit.BATCH / (fit.BATCH - 1))
        policy = -((qlp + dlp) * advantage).mean()
        torch.testing.assert_close(policy, ck["logs"][step - 1, 1], atol=1e-7, rtol=1e-5)
    lags = np.array(all_lags).reshape(-1, 4, 6)
    np.testing.assert_array_equal(np.sort(lags, axis=1), np.broadcast_to(np.array(game.stream.LAGS)[None, :, None],
                                                                       lags.shape))
    return dict(checkpoint=fit.digest(target), body_changed=changed, training_seconds=ck["seconds"],
                initial_body=ck["body_initial_sha256"], initial_head=ck["head_initial_sha256"],
                optimizer_sha256=ck["optimizer_sha256"], visits=fit.STEPS * fit.BATCH * 6,
                extra_ticks=int(lags.sum()) * fit.BATCH,
                last64=ck["logs"][-64:].mean(0).tolist())


@torch.inference_mode()
def collect(birth, kind):
    model, head, sha = fit.load(birth, kind)
    full, table, draws, timing = panel.panel(birth)
    np.testing.assert_array_equal(np.sort(timing, axis=-1), np.broadcast_to(game.stream.LAGS, timing.shape))
    chunks = {}
    prefixes = {seq[:r] for seq in panel.SHORT for r in range(1, 7)}

    def save(key, rows, values):
        if key not in chunks:
            chunks[key] = np.empty((len(table), len(ROW)), dtype=np.float32)
        chunks[key][rows] = values.numpy()

    for group in np.unique(table[:, -1]):
        rows = np.flatnonzero(table[:, -1] == group)
        scene = full.select(rows)
        count = len(scene)
        sites = [torch.full((count,), s, dtype=torch.long) for s in (0, 1)]
        for cell, (mode, fixed) in CELLS.items():
            def walk(past, state, memory):
                for s, site in enumerate(sites):
                    seq = past + (s,)
                    if seq not in prefixes:
                        continue
                    seen = past.count(s)
                    lag = int(timing[s, seen, group]) if fixed is None else fixed
                    tape = draws[s, seen, rows]
                    result = game.visit(model, head, state, memory, scene, site, tape, lag,
                                        mode=mode, integrate=True)
                    receipt = result.receipt
                    native_audit.assert_bits(receipt.door, (tape[:, 1] < result.probability).long())
                    native_audit.assert_bits(receipt.room, receipt.door ^ scene.room_flip)
                    native_audit.assert_bits(receipt.paid, 2 * (receipt.door == scene.best[:, s]).float() - 1)
                    native_audit.assert_bits(receipt.paid, scene.goals.gather(1, receipt.endpoint[:, None]).squeeze(1))
                    values = torch.column_stack((result.integrated, result.probability, result.query.side,
                                                 receipt.door, receipt.room, receipt.endpoint, receipt.paid,
                                                 result.diagnostic))
                    save(f"{cell}/{panel.word(seq)}", rows, values)
                    walk(seq, result.state, result.memory)

            walk((), model.start(count), head.start(count))
    for seq in prefixes:
        for cell in ("hidden", "mixed") if seq.count(seq[-1]) == 1 else ("hidden",):
            actual = chunks[f"{cell}/{panel.word(seq)}"][:, :4].reshape(6, 2, 2, 2, 2, 4, 4)
            best_dim = 1 + seq[-1]
            np.testing.assert_allclose(np.take(actual, 0, axis=best_dim), np.take(actual, 1, axis=best_dim),
                                       rtol=0, atol=4e-6)
    DIR.mkdir(parents=True, exist_ok=True)
    store._write_raw(path(birth, kind), **chunks, design=table, draws=draws.numpy(), timing=timing,
                     checkpoint=sha, protocol=fit.digest(fit.PROTOCOL), source=fit.digest(__file__),
                     panel_source=fit.digest(panel.__file__))


def measure(birth, kind):
    measured = defaultdict(list)
    source_hashes = {fit.digest(__file__)}
    # The original collection finished before a naming conflict in the summary was corrected.
    # Admit its files only while the actual collector is byte-identical to the one that ran.
    if hashlib.sha256(inspect.getsource(collect).encode()).hexdigest() == ORIGINAL_COLLECT_FUNCTION:
        source_hashes.add(ORIGINAL_RUN_SOURCE)
    with np.load(path(birth, kind)) as archive:
        _, table, draws, timing = panel.panel(birth)
        for key, value in (("design", table), ("draws", draws), ("timing", timing)):
            np.testing.assert_array_equal(archive[key], np.asarray(value))
        assert str(archive["checkpoint"]) == fit.digest(fit.path(birth, kind))
        assert str(archive["protocol"]) == fit.digest(fit.PROTOCOL)
        assert str(archive["source"]) in source_hashes
        assert str(archive["panel_source"]) == fit.digest(panel.__file__)
        best = table[:, 1:3]
        conflict = best[:, 0] != best[:, 1]
        for cell, order in product(CELLS, panel.SHORT):
            for t, place in enumerate(order):
                row = archive[f"{cell}/{panel.word(order[:t+1])}"]
                wins = (row[:, 6] + 1) / 2
                expected = np.where(best[:, place], row[:, 0], 1 - row[:, 0])
                seen = order[:t].count(place)
                mixed_lag = timing[place, seen, table[:, -1]] if cell == "mixed" else None
                if not seen:
                    measured[f"{cell}/unseen"].append(expected)
                elif order[t - 1] != place:
                    measured[f"{cell}/conflict_expected"].append(expected[conflict])
                    measured[f"{cell}/conflict_actual"].append(wins[conflict])
                    measured[f"{cell}/agreement_expected"].append(expected[~conflict])
                for sign, select in (("positive", wins > 0), ("negative", wins == 0)):
                    for k, label in enumerate(game.DIAGNOSTICS, 7):
                        measured[f"{cell}/{sign}/{label}"].append(row[select, k])
                        if mixed_lag is not None:
                            for lag in game.stream.LAGS:
                                measured[f"{cell}/{lag}/{sign}/{label}"].append(row[select & (mixed_lag == lag), k])
    return {key: float(np.concatenate(value).mean()) for key, value in measured.items()}


def summarize():
    training, statistics, hashes, collection_sources = {}, {}, {}, {}
    selected = np.random.default_rng(94714613).integers(len(fit.BIRTHS), size=(20000, len(fit.BIRTHS)))
    for kind in game.KINDS:
        values = []
        for birth in fit.BIRTHS:
            audit = training[f"{kind}/{birth}"] = audit_training(birth, kind)
            values.append(measure(birth, kind))
            raw = path(birth, kind)
            hashes[raw.name] = fit.digest(raw)
            with np.load(raw) as archive:
                collection_sources[raw.name] = str(archive["source"])
            print("verified", kind, birth, audit["checkpoint"], flush=True)
        for metric in values[0]:
            statistics[f"{kind}/{metric}"] = [b[metric] for b in values]
    for birth in fit.BIRTHS:
        a, b = (training[f"{kind}/{birth}"] for kind in game.KINDS)
        for key in ("initial_body", "initial_head", "visits", "extra_ticks"):
            assert a[key] == b[key]
        x, y = (torch.load(fit.path(birth, kind), weights_only=True, map_location="cpu") for kind in game.KINDS)
        for key in ("logits", "routes"):
            native_audit.assert_bits(x[key][0], y[key][0])
    for key, a in list(statistics.items()):
        if key.startswith("body/"):
            metric = key.removeprefix("body/")
            statistics[f"body-readout/{metric}"] = (np.array(a) - statistics[f"readout/{metric}"]).tolist()
    for kind, cell in product(game.KINDS, CELLS):
        if cell != "mixed":
            for metric in ("conflict_expected", "conflict_actual"):
                a, b = (np.array(statistics[f"{kind}/{c}/{metric}"]) for c in ("mixed", cell))
                statistics[f"{kind}/mixed-{cell}/{metric}"] = (a - b).tolist()
    summary = {k: [float(np.mean(v)), *np.quantile(np.array(v)[selected].mean(1), (.025, .975)).tolist()]
               for k, v in statistics.items()}
    store._write_json(RESULT, dict(summary=summary, by_birth=statistics, training_audit=training, archives=hashes,
                                   archive_collection_sources=collection_sources,
                                   columns=ROW, evaluation_source_sha256=fit.digest(__file__),
                                   evaluation_panel_source_sha256=fit.digest(panel.__file__),
                                   protocol_sha256=fit.digest(fit.PROTOCOL)))


def run_all(jobs):
    fit.register()
    env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

    def run(case):
        birth, kind = case
        if path(birth, kind).is_file():
            try:
                measure(birth, kind)
                return
            except (AssertionError, OSError, EOFError, KeyError, ValueError):
                pass
        subprocess.run((sys.executable, "-B", "-m", __spec__.name, kind, str(birth)),
                       env=env, cwd=fit.native.ROOT, check=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(run, product(fit.BIRTHS, game.KINDS)))
    game.sites.previous.base.prior_fit.configure("cpu")
    summarize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", nargs="?", choices=game.KINDS)
    parser.add_argument("birth", nargs="?", type=int, choices=fit.BIRTHS)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4))
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.jobs:
        run_all(args.jobs)
    elif args.summarize:
        game.sites.previous.base.prior_fit.configure("cpu")
        summarize()
    elif args.kind and args.birth:
        game.sites.previous.base.prior_fit.configure("cpu")
        collect(args.birth, args.kind)
        print(args.kind, args.birth, "evaluated", flush=True)
    else:
        parser.error("Use --jobs N, --summarize, or specify kind and birth")
