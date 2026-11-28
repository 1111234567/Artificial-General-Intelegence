"""Locate changing fast-weight readability and test a same-route read-current transplant."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import demand_recall_capacity as capacity
from . import demand_recall_delay as delay
from . import demand_recall_eval as ev
from . import demand_recall_eval_report as report
from . import demand_recall_fit as fit
from . import demand_recall_model as recall
from . import double_visit_world as world
from . import interleave_revisit_train as storage


PLAN = fit.EVIDENCE / "retention-plan.md"
DATA = fit.FIT_ROOT / "retention"
COUNTS = (0, 6, 48)
BIRTHS = fit.BIRTHS
CONDITION = "active"


def provenance():
    names = (Path(__file__), PLAN, fit.EVIDENCE / "capacity-results.json", fit.EVIDENCE / "delay-results.json",
             *(Path(module.__file__) for module in (capacity, delay, ev, report, fit, recall, world)))
    return {path.relative_to(fit.ROOT).as_posix(): fit.digest(path) for path in names}


def raw_path(birth):
    return DATA / f"{CONDITION}-{birth}.npz"


def ridge(matrix, target, development, *, transfer_from=None):
    if transfer_from is None:
        return capacity.previous.ridge_readout((matrix,), target, development)
    # One fit uses only the zero-delay rows. The other rows only receive its frozen coefficients.
    paired = np.concatenate((transfer_from, matrix))
    training_rows = np.concatenate((development, np.zeros_like(development)))
    return capacity.previous.ridge_readout((paired,), np.concatenate((target, target)), training_rows)[len(matrix):]


def sample_matrix(model, design):
    n = world.REGION
    tape = design["tape"]
    arrays = {count: [] for count in COUNTS}
    for start in range(0, tape.shape[1], capacity.BATCH):
        block = tape[:, start:start + capacity.BATCH]
        state = capacity.previous.progress(model, model.start(block.shape[1]), block)
        zero = world.senses(state)
        last = 0
        for count in COUNTS:
            state = model.advance(state, zero, count - last)
            arrays[count].append(state.fast[:, :n, :n].numpy())
            last = count
    return {count: np.concatenate(blocks) for count, blocks in arrays.items()}


def graft_current(model, support, baseline, delayed):
    source = torch.from_numpy(baseline["natural/current"])
    tape = torch.from_numpy(np.stack([ev.draws(seed, support.group)[:, 0] for seed in ev.SEEDS]))
    saved = {}
    for start in range(0, len(support.episode), ev.BATCH):
        part = slice(start, start + ev.BATCH)
        scene = support.episode[part]
        history = world.history(model, scene)
        waiting = model.advance(history, world.senses(history), COUNTS[-1])
        prepared = world.prepare(model, scene, shared=waiting)
        natural = ev.run_pair(model, prepared)
        for side, result in enumerate(natural):
            np.testing.assert_array_equal(result.read.current.numpy(), delayed["48/natural/current"][part, side])
        currents = source[part].unbind(1)
        transplanted = ev.run_pair(model, prepared, currents=currents)
        for own, modified, current in zip(natural, transplanted, currents, strict=True):
            ev.verify_pre_read(own, modified, recall.READ_TICK)
            torch.testing.assert_close(modified.read.current, current, rtol=0, atol=0)
        recorded = ev.record_routes(model, scene, transplanted, ev.motor_p(model, prepared), tape[:, part])
        np.testing.assert_array_equal(recorded["query_p"], delayed["48/natural/query_p"][part])
        for key, value in recorded.items():
            saved.setdefault(f"graft/{key}", []).append(value)
    return {key: np.concatenate(values) for key, values in saved.items()}


@torch.inference_mode()
def collect(birth, design, support):
    model, _, checkpoint = fit.load_final(birth, CONDITION)
    states = sample_matrix(model, design)
    development = np.isin(design["map_id"], capacity.SPLITS["even_calibration"])
    target = design["after_second"]
    mask = model.mask[:world.REGION, :world.REGION].numpy()
    scores = {}
    for count, matrix in states.items():
        current = matrix[:, mask]
        scores[f"{count}/recalibrated"] = ridge(current, target, development)
        if count:
            scores[f"{count}/zero_head"] = ridge(current, target, development, transfer_from=states[0][:, mask])

    anchors = (capacity.path_for(CONDITION, birth), ev.raw_path(CONDITION, birth), delay.raw_path(CONDITION, birth))
    with np.load(anchors[0], allow_pickle=False) as raw:
        if str(raw["checkpoint"]) != checkpoint:
            raise AssertionError("Capacity anchor used another frozen birth")
        np.testing.assert_array_equal(raw["early/state/matrix"], states[0])
        np.testing.assert_array_equal(raw["early/score/fast_block"], scores["0/recalibrated"])
    with np.load(anchors[1], allow_pickle=False) as baseline, np.load(anchors[2], allow_pickle=False) as delayed:
        if str(baseline["checkpoint"]) != checkpoint or str(delayed["checkpoint"]) != checkpoint:
            raise AssertionError("Delay anchors used another frozen birth")
        transplanted = graft_current(model, support, baseline, delayed)
    storage._write_raw(raw_path(birth), **{f"matrix/{key}": value for key, value in states.items()},
                       **{f"score/{key}": value for key, value in scores.items()}, **transplanted,
                       map_id=design["map_id"], critical_pair=design["pairs"], checkpoint=checkpoint, birth=birth,
                       source=fit.digest(__file__), plan=fit.digest(PLAN), anchor_sha256=[fit.digest(p) for p in anchors])
    print(birth, "matched capacity at zero wait and read-current anchors at 48 ticks", flush=True)


def score_graft(routes, support, tapes, mode):
    measured, _, _ = report.estimate(routes, mode, support, tapes)
    paired = measured["pairs"]["first_only_changes"]["natural"]
    return {"paired_both": paired["both"], "direction": paired["direction"], "paired_paid": paired["paid"],
            "all_paid": measured["rows"]["all"]["pay"], "overwrite_opposes": measured["rows"]["obsolete_first_opposes"]["correct"]}


def summarize(design, support):
    odd_maps = capacity.SPLITS["odd_heldout"]
    tapes = [ev.draws(seed, support.group) for seed in ev.SEEDS]
    counts, grafts, metadata = {}, [], {}
    for birth in BIRTHS:
        path = raw_path(birth)
        anchors = (capacity.path_for(CONDITION, birth), ev.raw_path(CONDITION, birth), delay.raw_path(CONDITION, birth))
        with np.load(path, allow_pickle=False) as data, np.load(anchors[2], allow_pickle=False) as delayed:
            if (int(data["birth"]) != birth or str(data["checkpoint"]) != fit.digest(fit.destination(birth, CONDITION))
                    or str(data["source"]) != fit.digest(__file__) or str(data["plan"]) != fit.digest(PLAN)
                    or list(data["anchor_sha256"]) != [fit.digest(p) for p in anchors]):
                raise ValueError(f"Incompatible retention archive {path}")
            np.testing.assert_array_equal(data["map_id"], design["map_id"])
            np.testing.assert_array_equal(data["critical_pair"], design["pairs"])
            metadata[str(birth)] = dict(raw=fit.digest(path), checkpoint=str(data["checkpoint"]),
                                        anchor=data["anchor_sha256"].tolist())
            for key in data.files:
                if key.startswith("score/"):
                    group = key.removeprefix("score/")
                    scored = capacity.early_counts(data[key], design)
                    counts.setdefault(group, []).append({metric: [cells[idx] for idx in odd_maps]
                                                         for metric, cells in scored.items()})
            restored = score_graft(data, support, tapes, "graft")
            own = score_graft({key.removeprefix("48/"): delayed[key] for key in delayed.files if key.startswith("48/natural/")},
                              support, tapes, "natural")
            grafts.append(dict(graft=restored, own=own, diff={key: restored[key] - own[key] for key in own}))

    frequency = {name: {key: np.asarray([birth[key] for birth in entries]) for key in entries[0]} for name, entries in counts.items()}
    values = {name: {key: table[..., 0] / table[..., 1] for key, table in entries.items()} for name, entries in frequency.items()}
    contrasts = [(f"{wait}/recalibrated", "0/recalibrated") for wait in COUNTS[1:]]
    contrasts += [(f"{wait}/recalibrated", f"{wait}/zero_head") for wait in COUNTS[1:]]
    readout = capacity.stats.summarize(values, len(odd_maps), BIRTHS, capacity.BOOTSTRAP_SEED, contrasts)
    bootstrap = np.random.default_rng(report.BOOT_SEED).integers(len(BIRTHS), size=(report.BOOT_REPS, len(BIRTHS)))
    graft_summary = {category: {metric: report.point_interval([entry[category][metric] for entry in grafts], bootstrap)
                                for metric in grafts[0][category]} for category in grafts[0]}
    storage._write_json(fit.EVIDENCE / "retention-results.json",
                        dict(source_sha256=provenance(), freezes=metadata, waits=COUNTS, births=BIRTHS, maps=odd_maps,
                             matrix_readability=readout, matrix_counts=counts, current_transplant=graft_summary,
                             current_transplant_by_birth=grafts))
    for group, result in readout.items():
        print(group, {key: result[key] for key in ("first", "last", "paired_first")}, flush=True)
    print("same-scene current transplant", graft_summary, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    fit.parent_fit.prior_fit.configure("cpu")
    design = capacity.previous.layout()
    support = ev.panel()
    if not args.summarize:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            futures = [executor.submit(collect, birth, design, support) for birth in BIRTHS]
            for future in futures:
                future.result()
    summarize(design, support)


if __name__ == "__main__":
    main()
