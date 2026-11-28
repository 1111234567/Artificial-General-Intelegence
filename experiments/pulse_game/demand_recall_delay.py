"""Test frozen double-visit bodies across blank waits before the late goal."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from itertools import product
from pathlib import Path

import numpy as np
import torch

from . import demand_recall_eval as ev
from . import demand_recall_eval_report as report
from . import demand_recall_fit as fit
from . import demand_recall_model as recall
from . import double_visit_world as world
from . import interleave_revisit_train as storage


DELAYS = (0, 6, 24, 48)
CONDITIONS = ("active", "static")
PLAN = fit.EVIDENCE / "delay-plan.md"
DATA = fit.FIT_ROOT / "delay"
N = world.REGION


def modes(condition):
    return ("natural", "off") if condition == "active" else ("natural",)


def source_hashes():
    names = (PLAN, Path(__file__), fit.PROTOCOL, *(Path(module.__file__) for module in (ev, report, recall, fit, world)))
    hashes = {path.relative_to(fit.ROOT).as_posix(): fit.digest(path) for path in names}
    return hashes | {"frozen_evaluation": ev.fingerprint(recall.__file__, fit.__file__)}


def raw_path(condition, birth):
    return DATA / f"{condition}-{birth}.npz"


def branches(model, scene, prepared, tape, condition):
    request = ev.motor_p(model, prepared)
    natural = ev.run_pair(model, prepared)
    result = {"natural": ev.record_routes(model, scene, natural, request, tape, audit_native=prepared)}
    if condition == "active":
        off = ev.run_pair(model, prepared, mode="off")
        for normal, cut in zip(natural, off, strict=True):
            ev.verify_pre_read(normal, cut, recall.READ_TICK)
            if torch.count_nonzero(cut.read.current):
                raise AssertionError("Read cut added a dedicated current")
        result["off"] = ev.record_routes(model, scene, off, request, tape)
    return result


@torch.inference_mode()
def collect(condition, birth, support):
    model, _, checkpoint = fit.load_final(birth, condition)
    tape = torch.from_numpy(np.stack([ev.draws(seed, support.group)[:, 0] for seed in ev.SEEDS]))
    by_condition = {}

    def add(key, value):
        by_condition.setdefault(key, []).append(value)

    for start in range(0, len(support.episode), ev.BATCH):
        block = slice(start, start + ev.BATCH)
        scene = support.episode[block]
        history, receipt = world.history(model, scene, return_receipts=True)
        if len(receipt.inputs) != world.HISTORY_TICKS or receipt.inputs[:, :, world.GOAL_PORT:].any():
            raise AssertionError("Wait must follow both observations and precede the goals")
        state = history
        zero = world.senses(state)
        last = 0
        for count in DELAYS:
            state = model.advance(state, zero, count - last)
            last = count
            for field in fields(state):
                now, anchor = getattr(state, field.name), getattr(history, field.name)
                if field.name == "fast":
                    now, anchor = now[:, :N, :N], anchor[:, :N, :N]
                add(f"{count}/drift/{field.name}", (now - anchor).flatten(1).norm(dim=1).numpy())
            prepared = world.prepare(model, scene, shared=state)
            values = branches(model, scene, prepared, tape[:, block], condition)
            for mode, result in values.items():
                for key, value in result.items():
                    add(f"{count}/{mode}/{key}", value)

    packed = {key: np.concatenate(value) for key, value in by_condition.items()}
    original = ev.raw_path(condition, birth)
    with np.load(original, allow_pickle=False) as baseline:
        if str(baseline["checkpoint"]) != checkpoint:
            raise AssertionError("Zero-delay control has a different frozen body")
        for mode in modes(condition):
            for key, value in packed.items():
                if key.startswith(f"0/{mode}/"):
                    np.testing.assert_array_equal(value, baseline[key.removeprefix("0/")], err_msg=key)
    storage._write_raw(raw_path(condition, birth), **packed, condition=condition, birth=birth, checkpoint=checkpoint,
                       anchor_sha256=fit.digest(original), source_sha256=fit.digest(__file__),
                       plan_sha256=fit.digest(PLAN), delays=DELAYS)
    print(condition, birth, "zero-delay route arrays matched exactly", flush=True)


def measure(data, delay, mode, support, tapes):
    prefix = f"{delay}/"
    slice_data = {key.removeprefix(prefix): data[key] for key in data.files if key.startswith(prefix)}
    measured, _, _ = report.estimate(slice_data, mode, support, tapes)
    paired = measured["pairs"]["first_only_changes"]
    rows = measured["rows"]
    selection = {
        "paired_both": paired["natural"]["both"], "paired_neither": paired["natural"]["neither"],
        "paired_paid": paired["natural"]["paid"], "all_paid": rows["all"]["pay"],
        "changed_but_keep": rows["retain_changed"]["correct"], "overwrite_best": rows["overwrite_strict"]["correct"],
        "overwrite_opposes": rows["obsolete_first_opposes"]["correct"],
    }
    e = support.episode
    actual = e.observed_endpoints.numpy()
    replaced = e.inspected_rooms[:, 0].eq(e.inspected_rooms[:, 1]).numpy() & (actual[:, 0] != actual[:, 1])
    route = (e.door_rooms[:, 1] == e.inspected_rooms[:, 1]).numpy().astype(int)
    index = np.arange(len(e))
    reported = slice_data[mode + "/exit"].argmax(2)[index, route]
    selection["overwrite_latest"] = (reported[replaced] == actual[replaced, 1]).mean().item()
    selection["overwrite_obsolete"] = (reported[replaced] == actual[replaced, 0]).mean().item()
    pairs = support.pairs["first_only_changes"]
    wanted = slice_data[mode + "/physical/paid"].argmax(1)
    walked = slice_data[mode + "/sample/door"]
    for i, seed in enumerate(ev.SEEDS):
        selection[f"paired_both_{seed}"] = (walked[:, i][pairs] == wanted[pairs]).all(1).mean().item()
        selection[f"paired_simulated_both_{seed}"] = paired[str(seed)]["both"]
        selection[f"paid_{seed}"] = slice_data[mode + "/sample/paid"][:, i].mean().item()
    return selection


def summarize(support):
    tapes = [ev.draws(seed, support.group) for seed in ev.SEEDS]
    values, drifts, hashes = {}, {}, {}
    for condition, birth in product(CONDITIONS, fit.BIRTHS):
        path = raw_path(condition, birth)
        with np.load(path, allow_pickle=False) as data:
            hashes[path.name] = {"raw": fit.digest(path), "anchor": str(data["anchor_sha256"]),
                                 "body": str(data["checkpoint"])}
            if (str(data["anchor_sha256"]) != fit.digest(ev.raw_path(condition, birth))
                    or str(data["checkpoint"]) != fit.digest(fit.destination(birth, condition))
                    or str(data["source_sha256"]) != fit.digest(__file__)
                    or str(data["plan_sha256"]) != fit.digest(PLAN)
                    or int(data["birth"]) != birth or str(data["condition"]) != condition):
                raise ValueError(f"Incompatible delay result in {path}")
            np.testing.assert_array_equal(data["delays"], DELAYS)
            for delay in DELAYS:
                for mode in modes(condition):
                    key = f"{delay}/{condition}/{mode}"
                    metrics = measure(data, delay, mode, support, tapes)
                    values.setdefault(key, []).append(metrics)
                for field in fields(world.State):
                    values_drift = data[f"{delay}/drift/{field.name}"]
                    drifts.setdefault(f"{delay}/{condition}/{field.name}", []).append(values_drift.mean().item())

    bootstrap = np.random.default_rng(report.BOOT_SEED).integers(len(fit.BIRTHS),
                                                                size=(report.BOOT_REPS, len(fit.BIRTHS)))
    summary = {name: {key: report.point_interval([entry[key] for entry in entries], bootstrap) for key in entries[0]}
               for name, entries in values.items()}
    pairs = {f"{delay}/read_cut": (f"{delay}/active/natural", f"{delay}/active/off") for delay in DELAYS}
    pairs.update({f"{delay}/static_control": (f"{delay}/active/natural", f"{delay}/static/natural") for delay in DELAYS})
    pairs.update({f"{delay}/natural_minus_zero": (f"{delay}/active/natural", "0/active/natural") for delay in DELAYS[1:]})
    difference = {}
    for key, (a, b) in pairs.items():
        contrast = [{name: one[name] - two[name] for name in one} for one, two in zip(values[a], values[b], strict=True)]
        difference[key] = {name: report.point_interval([row[name] for row in contrast], bootstrap) for name in contrast[0]}
    payload = dict(delays=DELAYS, births=fit.BIRTHS, pair_count=len(support.pairs["first_only_changes"]),
                   world_count=len(support.episode), seeds=ev.SEEDS, source=source_hashes(), archives=hashes,
                   by_birth=values, summary=summary, contrasts=difference, waiting_drift_by_birth=drifts)
    storage._write_json(fit.EVIDENCE / "delay-results.json", payload)
    for delay in DELAYS:
        for suffix in ("active/natural", "active/off", "static/natural"):
            key = f"{delay}/{suffix}"
            print(key, {metric: [round(x, 4) for x in summary[key][metric]]
                        for metric in ("paired_both", "all_paid", "overwrite_opposes")}, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    fit.parent_fit.prior_fit.configure("cpu")
    support = ev.panel()
    if not args.summarize:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            futures = [executor.submit(collect, condition, birth, support)
                       for condition, birth in product(CONDITIONS, fit.BIRTHS)]
            for future in futures:
                future.result()
    summarize(support)


if __name__ == "__main__":
    main()
