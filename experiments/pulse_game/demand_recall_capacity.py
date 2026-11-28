"""Measure held-out capacity of the native fast block and its learned query offline."""

from argparse import ArgumentParser
from dataclasses import fields
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import demand_recall_fit as fit
from . import demand_recall_model as recall
from . import double_visit_memory_probe as previous
from . import double_visit_world as world
from . import interleave_revisit_train as storage
from . import noon_market_stats as stats


PLAN = fit.EVIDENCE / "capacity-plan.md"
DATA = fit.FIT_ROOT / "capacity"
CONDITIONS = ("active", "native_ref")
N = world.REGION
BATCH = 144
RIDGE = .01
KEY_SEED, BOOTSTRAP_SEED = 91813001, 91813037
KEY_STARTS, KEY_STEPS, KEY_LR = 4, 400, .03
SPLITS = {"even_calibration": world.EVEN_MAP_IDS,
          "odd_heldout": tuple(i for i in range(len(world.OLD_MAPS)) if i not in world.EVEN_MAP_IDS)}
EARLY = ("activity", "fast_block", "full", "room_key")
LATE = ("address", "response", "address_and_response", "current", "native")


def layout():
    before_goal = previous.layout()
    scenes, _, map_ids = world.panel()
    keys, index = np.unique(previous.episode_keys(scenes), axis=0, return_inverse=True)
    np.testing.assert_array_equal(keys, previous.episode_keys(before_goal["scenes"]))
    np.testing.assert_array_equal(map_ids, before_goal["map_id"][index])
    np.testing.assert_array_equal(scenes.door_rooms, before_goal["maps"][index])
    np.testing.assert_array_equal(scenes.inspected_rooms, before_goal["rooms"][index])
    targets = np.take_along_axis(before_goal["after_second"][index], scenes.door_rooms.numpy(), axis=1)
    np.testing.assert_array_equal(targets, world.oracle(scenes).endpoints)
    return before_goal, dict(scenes=scenes, history_index=index, map_id=map_ids.numpy(), target=targets,
                             pairs=world.first_observation_pairs(scenes).numpy())


@torch.no_grad()
def capture(model, early, late):
    tape = early["tape"]
    blocks = []
    for start in range(0, tape.shape[1], BATCH):
        block = tape[:, start:start + BATCH]
        blocks.append(previous.progress(model, model.start(block.shape[1]), block))
    state = world.State(*(torch.cat([getattr(block, field.name) for block in blocks]) for field in fields(world.State)))
    sampled = np.arange(0, len(early["scenes"]), len(early["scenes"]) // 12)
    direct = world.history(model, early["scenes"][sampled])
    for field in fields(world.State):
        torch.testing.assert_close(getattr(state, field.name)[sampled], getattr(direct, field.name), rtol=2e-5, atol=2e-6)
    active, pending = previous.fast_mask(model), model.mask[:N, :N]
    raw = dict(zip(previous.BLOCKS, previous.blocks(state, active, pending), strict=True))
    raw.update(matrix=state.fast[:, :N, :N].numpy(), fast_mask=active.numpy(), pending_mask=pending.numpy())

    output = {}
    scenes = late["scenes"]
    for start in range(0, len(scenes), BATCH):
        batch = slice(start, start + BATCH)
        index = late["history_index"][batch]
        prefix = world.State(*(getattr(state, field.name)[index] for field in fields(world.State)))
        prepared = world.prepare(model, scenes[batch], shared=prefix)
        side = torch.zeros(len(index), dtype=torch.long)
        branches = tuple(recall.try_side(model, prepared, side + value) for value in (0, 1))
        for branch in branches:
            if model.source == "live":
                torch.testing.assert_close(branch.read.matrix, branch.states[recall.READ_TICK - 2].fast[:, :N, :N],
                                           rtol=0, atol=0)
        samples = {name: torch.stack([getattr(branch.read, name) for branch in branches], dim=1)
                   for name in ("address", "response", "current", "gate")}
        samples["native"] = torch.stack([branch.endpoint_logits for branch in branches], dim=1)
        samples["try_right"] = model.logit(prepared).sigmoid()
        for name, value in samples.items():
            output.setdefault(name, []).append(value.numpy())
    return raw, {name: np.concatenate(values) for name, values in output.items()}


def one_multiply(matrix, targets, development):
    """Calibrate two fixed keys and a shared three-class linear head on even maps."""
    rng = torch.Generator().manual_seed(KEY_SEED)
    seen = torch.from_numpy(matrix[development]).double()
    scale = seen.square().mean().sqrt().clamp_min(1e-12)
    seen /= scale
    target = F.one_hot(torch.from_numpy(targets[development]), num_classes=3).double().unsqueeze(1)
    key = torch.randn((KEY_STARTS, 2, N), dtype=seen.dtype, generator=rng, requires_grad=True)
    weight = torch.nn.Parameter(.1 * torch.randn((KEY_STARTS, 3, N), dtype=seen.dtype, generator=rng))
    bias = torch.zeros((KEY_STARTS, 3), dtype=seen.dtype, requires_grad=True)
    optimizer = torch.optim.Adam((key, weight, bias), lr=KEY_LR, foreach=False, fused=False)

    def cross_entropy():
        response = torch.einsum("bij,srj->bsri", seen, F.normalize(key, dim=2))
        prediction = torch.einsum("bsri,sci->bsrc", response, weight) + bias[None, :, None]
        return -(prediction.log_softmax(-1) * target).sum(-1).mean((0, 2))

    for _ in range(KEY_STEPS):
        loss = cross_entropy() + RIDGE * weight.square().mean((1, 2))
        optimizer.zero_grad(set_to_none=True)
        loss.sum().backward()
        optimizer.step()
    with torch.no_grad():
        ce = cross_entropy()
        losses = ce + RIDGE * weight.square().mean((1, 2))
        best = losses.argmin().item()
        keys = F.normalize(key[best], dim=1)
        reader = weight[best] / scale
        response = torch.from_numpy(matrix).double() @ keys.T
        logits = response.transpose(1, 2) @ reader.T + bias[best]
        metadata = dict(room_keys=keys.numpy(), room_key_weight=reader.numpy(), room_key_bias=bias[best].numpy(),
                        room_key_calibration_rms=scale.numpy(), room_key_ce=ce.numpy(),
                        room_key_penalized_loss=losses.numpy(), room_key_selected=best)
    return logits.numpy(), metadata


def early_scores(raw, design):
    development = np.isin(design["map_id"], SPLITS["even_calibration"])
    goals = design["after_second"]
    features = {"activity": (raw["h"][:, :N],),
                "fast_block": (raw["matrix"][:, raw["pending_mask"]],),
                "full": tuple(raw[name] for name in previous.BLOCKS)}
    result = {name: previous.ridge_readout(values, goals, development) for name, values in features.items()}
    result["room_key"], key_metadata = one_multiply(raw["matrix"], goals, development)
    return result, key_metadata


def late_ridge(blocks, target, development):
    features = []
    for block in blocks:
        entries = torch.from_numpy(block.reshape(-1, block.shape[-1])).double()
        center = entries[development].mean(0)
        entries = entries - center
        scale = entries[development].square().sum(1).mean().sqrt().clamp_min(1e-12)
        features.append(entries / scale)
    features = torch.cat(features, dim=1)
    x = features[development]
    y = F.one_hot(torch.from_numpy(target.ravel()[development]), num_classes=3).double()
    average = y.mean(0)
    gram = x.T @ x
    gram.diagonal().add_(len(x) * RIDGE)
    coefficients = torch.linalg.solve(gram, x.T @ (y - average))
    return (features @ coefficients + average).reshape(*target.shape, 3).numpy()


def late_scores(raw, design):
    development = np.isin(design["map_id"], SPLITS["even_calibration"]).repeat(2)
    features = {name: (raw[name],) for name in ("address", "response", "current")}
    features["address_and_response"] = raw["address"], raw["response"]
    scores = {name: late_ridge(blocks, design["target"], development) for name, blocks in features.items()}
    return scores | {"native": raw["native"]}


def count_by_map(value, selected, maps):
    return {int(idx): [float(value[selected & (maps == idx)].sum()), int((selected & (maps == idx)).sum())]
            for idx in np.unique(maps)}


def early_counts(score, design):
    prediction = score.argmax(-1)
    correct = prediction == design["after_second"]
    maps = design["map_id"]
    early, late = design["rooms"].T
    rows = np.arange(len(maps))
    separate = early != late
    overwritten = ~separate & (design["observed"][:, 0] != design["observed"][:, 1])
    old = design["prior"][rows, late]
    old_distinct = overwritten & (old != design["observed"][:, 1])
    first_correct, last_correct = correct[rows, early], correct[rows, late]
    by_case = dict(first=(first_correct, separate), last=(last_correct, separate),
                   both_rooms=(correct.all(1), separate), all=(correct.all(1), np.ones(len(rows), dtype=bool)),
                   overwrite_latest=(last_correct, overwritten),
                   overwrite_obsolete=(prediction[rows, late] == design["observed"][:, 0], overwritten),
                   overwrite_old=(prediction[rows, late] == old, old_distinct),
                   overwrite_other=(correct[rows, 1 - late], overwritten),
                   overwrite_both=(correct.all(1), overwritten))
    counts = {name: count_by_map(value, mask, maps) for name, (value, mask) in by_case.items()}
    pairs = design["pairs"]
    selected = np.ones(len(pairs), dtype=bool)
    counts["paired_first"] = count_by_map(first_correct[pairs].all(1), selected, maps[pairs[:, 0]])
    counts["paired_all"] = count_by_map(correct[pairs].all(axis=(1, 2)), selected, maps[pairs[:, 0]])
    return counts


def late_counts(score, query_p, design):
    correct = score.argmax(-1) == design["target"]
    maps = design["map_id"]
    scenes = design["scenes"]
    first, last = scenes.inspected_rooms.numpy().T
    first_door = (scenes.door_rooms[:, 0].numpy() != first).astype(int)
    rows = np.arange(len(first))
    first_correct = correct[rows, first_door]
    last_correct = correct[rows, 1 - first_door]
    selected = first != last
    expected = (1 - query_p) * correct[:, 0] + query_p * correct[:, 1]
    pairs = design["pairs"]
    return dict(first=count_by_map(first_correct, selected, maps), last=count_by_map(last_correct, selected, maps),
                natural=count_by_map(expected, np.ones(len(rows), dtype=bool), maps),
                natural_two_rooms=count_by_map(expected, selected, maps),
                paired_first=count_by_map(first_correct[pairs].all(1), np.ones(len(pairs), dtype=bool), maps[pairs[:, 0]]))


def source_hashes():
    sources = (Path(__file__), PLAN, Path(previous.__file__), Path(recall.__file__), Path(fit.__file__),
               Path(world.__file__), Path(stats.__file__), Path(__file__).with_name("interleave_capacity_report.py"),
               fit.PROTOCOL)
    return {path.relative_to(fit.ROOT).as_posix(): fit.digest(path) for path in sources}


def path_for(condition, birth):
    return DATA / f"{condition}-{birth}.npz"


def develop(model, early, late):
    raw_early, raw_late = capture(model, early, late)
    scores_early, key_metadata = early_scores(raw_early, early)
    scores_late = late_scores(raw_late, late)
    return ({f"early/state/{key}": value for key, value in raw_early.items()}
            | {f"late/read/{key}": value for key, value in raw_late.items()}
            | {f"early/score/{key}": value for key, value in scores_early.items()}
            | {f"late/score/{key}": value for key, value in scores_late.items()}
            | key_metadata)


def collect(condition, birth, early, late):
    model, metadata, checkpoint = fit.load_final(birth, condition)
    archive = develop(model, early, late)
    hashes = source_hashes()
    storage._write_raw(path_for(condition, birth), **archive, checkpoint=checkpoint,
                       state_sha256=metadata["state_sha256"], condition=condition, birth=birth,
                       source_names=list(hashes), source_sha256=list(hashes.values()))
    print(condition, birth, "capacity recorded", flush=True)


def summarize(early, late):
    sources = source_hashes()
    checkpoints, archives, keys, dimensions, series = {}, {}, {}, {}, {}
    storage._write_raw(DATA / "layout.npz",
                       **{f"early/{k}": value for k, value in early.items() if k != "scenes"},
                       **{f"late/{k}": value for k, value in late.items() if k != "scenes"})
    for condition, birth in product(CONDITIONS, fit.BIRTHS):
        path = path_for(condition, birth)
        with np.load(path, allow_pickle=False) as data:
            checkpoint = fit.digest(fit.destination(birth, condition))
            if (str(data["checkpoint"]) != checkpoint or list(data["source_names"]) != list(sources)
                    or list(data["source_sha256"]) != list(sources.values())
                    or str(data["condition"]) != condition or int(data["birth"]) != birth):
                raise ValueError(f"Stale archive {path}")
            archives[path.name], checkpoints[path.name] = fit.digest(path), checkpoint
            keys[path.name] = dict(cross_entropy=data["room_key_ce"].tolist(), objective=data["room_key_penalized_loss"].tolist(),
                                   selected=int(data["room_key_selected"]))
            dimensions[path.name] = {name: int(data[f"early/state/{name}"].shape[1]) for name in previous.BLOCKS}
            dimensions[path.name]["fast_block"] = int(data["early/state/pending_mask"].sum())
            for tag in EARLY:
                counts = early_counts(data[f"early/score/{tag}"], early)
                series.setdefault(f"{condition}/early/{tag}", []).append(counts)
            for tag in LATE:
                counts = late_counts(data[f"late/score/{tag}"], data["late/read/try_right"], late)
                series.setdefault(f"{condition}/late/{tag}", []).append(counts)

    contrasts = [(f"active/{time}/{tag}", f"native_ref/{time}/{tag}")
                 for time, tags in (("early", EARLY), ("late", LATE)) for tag in tags]
    for name in CONDITIONS:
        contrasts.extend([(f"{name}/early/full", f"{name}/early/fast_block"),
                          (f"{name}/early/fast_block", f"{name}/early/activity"),
                          (f"{name}/early/fast_block", f"{name}/early/room_key"),
                          (f"{name}/late/response", f"{name}/late/address"),
                          (f"{name}/late/address_and_response", f"{name}/late/address")])
    split = {}
    for split_name, maps in SPLITS.items():
        values, counts = {}, {}
        for group, births in series.items():
            values[group], counts[group] = {}, {}
            for metric in births[0]:
                cells = np.asarray([[birth[metric][idx] for idx in maps] for birth in births])
                if not np.all(cells[:, :, 1] == cells[0, 0, 1]):
                    raise AssertionError("Unequal fixed support across birth and map")
                counts[group][metric] = cells.tolist()
                values[group][metric] = cells[:, :, 0] / cells[:, :, 1]
        split[split_name] = dict(old_map_ids=maps, results=stats.summarize(values, len(maps), fit.BIRTHS,
                                                                       BOOTSTRAP_SEED, contrasts), counts=counts)
    archives["layout.npz"] = fit.digest(DATA / "layout.npz")
    report = dict(births=fit.BIRTHS, sources_sha256=sources, raw_sha256=archives, checkpoints_sha256=checkpoints,
                  ridge=RIDGE, key_training=dict(seed=KEY_SEED, starts=KEY_STARTS, steps=KEY_STEPS, lr=KEY_LR),
                  bootstrap_seed=BOOTSTRAP_SEED, dimensions=dimensions, key_selection=keys, splits=split)
    storage._write_json(fit.EVIDENCE / "capacity-results.json", report)
    for group, values in split["odd_heldout"]["results"].items():
        print(group, [round(100 * values[key]["mean"], 2) for key in ("first", "last", "paired_first")], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--collect", choices=CONDITIONS)
    parser.add_argument("--birth", type=int, choices=fit.BIRTHS, action="append")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    fit.parent_fit.prior_fit.configure("cpu")
    early, late = layout()
    if args.smoke:
        model = fit.initial_model(fit.BIRTHS[0], "active").eval().requires_grad_(False)
        saved = develop(model, early, late)
        print({key: value.shape for key, value in saved.items() if "/score/" in key}, flush=True)
    elif args.collect:
        for birth in args.birth or fit.BIRTHS:
            collect(args.collect, birth, early, late)
    elif args.summarize:
        summarize(early, late)
    else:
        parser.error("Use --collect or --summarize")


if __name__ == "__main__":
    main()
