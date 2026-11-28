"""Read frozen pre-goal fast weights after blank waits in matched births."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from . import demand_recall_capacity as capacity
from . import demand_recall_fit as mother
from . import demand_recall_model as recall
from . import demand_recall_retention as sealed
from . import double_visit_world as world
from . import interleave_revisit_train as storage


EVIDENCE = mother.ROOT / "docs/evidence/wait-curriculum-20261120"
DATA = mother.ROOT / "data/wait-curriculum-20261120/memory"
PLAN = EVIDENCE / "memory-plan.md"
PROTOCOL = EVIDENCE / "memory-protocol.json"
BIRTHS = mother.BIRTHS
CONDITIONS = ("active", "wide", "narrow")
WAITS = (0, 6, 12, 24, 36, 48, 96)
POOLED = WAITS[:-1]
HEADS = ("recalibrated", "zero_head", "pooled")
METRICS = ("first", "last", "paired_first", "overwrite_latest", "overwrite_obsolete")
EVEN = capacity.SPLITS["even_calibration"]
ODD = capacity.SPLITS["odd_heldout"]
REPS = 3500
BOOTSTRAP_SEED = capacity.BOOTSTRAP_SEED


def register():
    files = (
        Path(__file__), PLAN, mother.PROTOCOL, mother.EVIDENCE / "retention-results.json",
        *(Path(module.__file__) for module in (mother, capacity, sealed, recall, world, capacity.previous,
                                                capacity.stats, storage)),
    )
    protocol = dict(
        births=BIRTHS, conditions=CONDITIONS, waits=WAITS, pooled_fit_waits=POOLED,
        matrix_timing="after both native inspections, before goal", history_ticks=world.HISTORY_TICKS,
        even_calibration=EVEN, odd_test=ODD, heads=HEADS, metrics=METRICS,
        ridge=capacity.previous.RIDGE, bootstrap_reps=REPS, bootstrap_seed=BOOTSTRAP_SEED,
        sha256={path.relative_to(mother.ROOT).as_posix(): mother.digest(path) for path in files},
    )
    text = json.dumps(protocol, indent=2) + "\n"
    if PROTOCOL.exists():
        if PROTOCOL.read_text(encoding="utf8") != text:
            raise ValueError(f"Current inputs differ from the frozen protocol {PROTOCOL}")
    else:
        storage._write_json(PROTOCOL, protocol)
    return mother.digest(PROTOCOL)


def fit_module(condition):
    if condition == "active":
        return mother
    return import_module(".wait_curriculum_fit", __package__)


def raw_path(condition, birth):
    return DATA / f"{condition}-{birth}.npz"


def matrices(model, design):
    n = world.REGION
    batches = {wait: [] for wait in WAITS}
    scenes = design["scenes"]
    for start in range(0, len(scenes), capacity.BATCH):
        rows = slice(start, start + capacity.BATCH)
        state, receipt = world.history(model, scenes[rows], return_receipts=True)
        torch.testing.assert_close(receipt.inputs, design["tape"][:, rows], rtol=0, atol=0)
        zero = world.senses(state)
        if torch.count_nonzero(zero):
            raise AssertionError("Wait input is not blank")
        last = 0
        for wait in WAITS:
            state = model.advance(state, zero, wait - last)
            batches[wait].append(state.fast[:, :n, :n].numpy())
            last = wait
    return {wait: np.concatenate(parts) for wait, parts in batches.items()}


def readouts(matrices_by_wait, mask, design):
    target = design["after_second"]
    development = np.isin(design["map_id"], EVEN)
    features = {wait: matrix[:, mask] for wait, matrix in matrices_by_wait.items()}
    scores = {}
    for wait, feature in features.items():
        own = sealed.ridge(feature, target, development)
        zero = own if wait == 0 else sealed.ridge(feature, target, development, transfer_from=features[0])
        scores[f"{wait}/recalibrated"] = own
        scores[f"{wait}/zero_head"] = zero

    x = np.concatenate([features[wait] for wait in WAITS])
    target_over_waits = np.tile(target, (len(WAITS), 1))
    fit_rows = np.concatenate([development & (wait in POOLED) for wait in WAITS])
    pooled = capacity.previous.ridge_readout((x,), target_over_waits, fit_rows)
    for wait, score in zip(WAITS, np.split(pooled, len(WAITS)), strict=True):
        scores[f"{wait}/pooled"] = score
    return scores


def verify_mother(birth, checkpoint, design, state, scores):
    anchors = (capacity.path_for("active", birth), sealed.raw_path(birth))
    with np.load(anchors[0], allow_pickle=False) as archive:
        if str(archive["checkpoint"]) != checkpoint:
            raise AssertionError("Mother uses a different checkpoint from the capacity archive")
        np.testing.assert_array_equal(archive["early/state/matrix"], state[0])
        np.testing.assert_array_equal(archive["early/score/fast_block"], scores["0/recalibrated"])

    with np.load(anchors[1], allow_pickle=False) as archive:
        if str(archive["checkpoint"]) != checkpoint:
            raise AssertionError("Mother uses a different checkpoint from the retention archive")
        np.testing.assert_array_equal(archive["map_id"], design["map_id"])
        np.testing.assert_array_equal(archive["critical_pair"], design["pairs"])
        for wait in sealed.COUNTS:
            np.testing.assert_array_equal(archive[f"matrix/{wait}"], state[wait])
            np.testing.assert_array_equal(archive[f"score/{wait}/recalibrated"], scores[f"{wait}/recalibrated"])
            if wait:
                np.testing.assert_array_equal(archive[f"score/{wait}/zero_head"], scores[f"{wait}/zero_head"])
    return [mother.digest(path) for path in anchors]


@torch.inference_mode()
def collect(condition, birth, design, protocol):
    fit = fit_module(condition)
    model, _, checkpoint = fit.load_final(birth, condition)
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise AssertionError("Memory readout must use a frozen evaluation body")
    state = matrices(model, design)
    n = world.REGION
    mask = model.mask[:n, :n].numpy()
    if any(not np.isfinite(matrix).all() or matrix[:, ~mask].any() for matrix in state.values()):
        raise AssertionError("Invalid or off-mask fast weight")
    scores = readouts(state, mask, design)
    anchors = verify_mother(birth, checkpoint, design, state, scores) if condition == "active" else []
    storage._write_raw(raw_path(condition, birth), birth=birth, condition=condition, checkpoint=checkpoint,
                       registration=protocol, loader_sha256=mother.digest(fit.__file__), anchor_sha256=anchors,
                       fast_mask=mask, map_id=design["map_id"], critical_pair=design["pairs"],
                       **{f"matrix/{key}": value for key, value in state.items()},
                       **{f"score/{key}": value for key, value in scores.items()})
    print(condition, birth, "recorded frozen matrices" if not anchors else "matched all sealed mother matrices and scores",
          flush=True)


def contrasts(conditions):
    pairs = []
    for wait in WAITS:
        if set(conditions) == set(CONDITIONS):
            pairs.extend((f"{wait}/{a}/recalibrated", f"{wait}/{b}/recalibrated")
                         for a, b in (("wide", "narrow"), ("wide", "active"), ("narrow", "active")))
        if wait:
            pairs.extend((f"{wait}/{group}/recalibrated", f"{wait}/{group}/zero_head") for group in conditions)
    for wait in (48, 96):
        pairs.extend((f"{wait}/{group}/recalibrated", f"0/{group}/recalibrated") for group in conditions)
    return pairs


def birth_bootstrap(values, indices):
    result = {}
    for group, metrics in values.items():
        result[group] = {}
        for metric, scores in metrics.items():
            by_birth = scores.mean(1)
            ci95 = np.quantile(by_birth[indices].mean(1), (.025, .975))
            result[group][metric] = dict(mean=by_birth.mean().item(), ci95=ci95.tolist(), by_birth=by_birth.tolist())
    return result


def summarize(conditions, design, protocol):
    counts, provenance = {}, {}
    for condition, birth in product(conditions, BIRTHS):
        path = raw_path(condition, birth)
        fit = fit_module(condition)
        with np.load(path, allow_pickle=False) as raw:
            if (int(raw["birth"]) != birth or str(raw["condition"]) != condition
                    or str(raw["checkpoint"]) != mother.digest(fit.destination(birth, condition))
                    or str(raw["registration"]) != protocol or str(raw["loader_sha256"]) != mother.digest(fit.__file__)):
                raise ValueError(f"Incompatible memory archive {path}")
            np.testing.assert_array_equal(raw["map_id"], design["map_id"])
            np.testing.assert_array_equal(raw["critical_pair"], design["pairs"])
            provenance[f"{condition}/{birth}"] = dict(raw=mother.digest(path), checkpoint=str(raw["checkpoint"]),
                                                        sealed_anchors=raw["anchor_sha256"].tolist())
            for wait, head in product(WAITS, HEADS):
                cells = capacity.early_counts(raw[f"score/{wait}/{head}"], design)
                counts.setdefault(f"{wait}/{condition}/{head}", []).append(
                    {metric: [cells[metric][i] for i in ODD] for metric in METRICS})

    values = {}
    for key, rows in counts.items():
        values[key] = {}
        for metric in METRICS:
            table = np.array([row[metric] for row in rows])
            if not np.all(table[..., 1] == table[0, 0, 1]) or table[0, 0, 1] == 0:
                raise AssertionError("Each odd graph and birth must contribute the same number of cases")
            values[key][metric] = table[..., 0] / table[..., 1]

    pairs = contrasts(conditions)
    compared = {f"{a} minus {b}": {metric: values[a][metric] - values[b][metric] for metric in METRICS}
                for a, b in pairs}
    for wait in (48, 96):
        if set(conditions) == set(CONDITIONS):
            key = f"{wait}/wide minus narrow change from 0"
            compared[key] = {metric: (compared[f"{wait}/wide/recalibrated minus 0/wide/recalibrated"][metric]
                                      - compared[f"{wait}/narrow/recalibrated minus 0/narrow/recalibrated"][metric])
                             for metric in METRICS}

    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(len(BIRTHS), size=(REPS, len(BIRTHS)))
    joined = values | compared
    primary = birth_bootstrap(joined, indices)
    crossed = capacity.stats.summarize(joined, len(ODD), BIRTHS, BOOTSTRAP_SEED)
    if "active" in conditions:
        saved = json.loads((mother.EVIDENCE / "retention-results.json").read_text(encoding="utf8"))
        for wait in sealed.COUNTS:
            for head in HEADS[:2] if wait else HEADS[:1]:
                for metric in METRICS:
                    expected = saved["matrix_readability"][f"{wait}/{head}"][metric]
                    np.testing.assert_equal(crossed[f"{wait}/active/{head}"][metric], expected)

    result = dict(births=BIRTHS, conditions=conditions, waits=WAITS, even_maps=EVEN, odd_maps=ODD,
                  archive_sha256=provenance, registration_sha256=protocol, by_birth_and_map_counts=counts,
                  birth_bootstrap=primary, crossed_bootstrap=crossed)
    complete = tuple(conditions) == CONDITIONS
    name = "memory-results.json" if complete else "memory-" + "-".join(conditions) + "-results.json"
    storage._write_json(EVIDENCE / name, result)
    for condition, wait in product(conditions, WAITS):
        print(condition, wait, {head: round(primary[f"{wait}/{condition}/{head}"]["paired_first"]["mean"], 4)
                                for head in HEADS}, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=CONDITIONS)
    parser.add_argument("--jobs", type=int, default=4)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--summarize", action="store_true")
    action.add_argument("--collect-only", action="store_true")
    action.add_argument("--register", action="store_true")
    args = parser.parse_args()
    protocol = register()
    if args.register:
        print(protocol)
        return
    mother.parent_fit.prior_fit.configure("cpu")
    conditions = tuple(condition for condition in CONDITIONS if condition in args.conditions)
    design = capacity.previous.layout()
    if not args.summarize:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            pending = [pool.submit(collect, condition, birth, design, protocol)
                       for condition, birth in product(conditions, BIRTHS)]
            for future in pending:
                future.result()
    if not args.collect_only:
        summarize(conditions, design, protocol)


if __name__ == "__main__":
    main()
