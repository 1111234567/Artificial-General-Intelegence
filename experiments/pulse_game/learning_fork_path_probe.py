"""Measure read geometry and actual closed-loop reversal across the exact replay."""

import argparse
from dataclasses import replace
import os
import time

import numpy as np
import torch

from . import cross_write_replica_eval as published_eval
from . import cross_write_replica_geometry as published_geometry
from . import learning_fork_path as paths


ticks = published_geometry.ticks
physics = ticks.evaluation
old_panel = published_eval.original
store, digest = paths.store, paths.DIGEST
REGISTRATION = paths.EVIDENCE / "path-probe-protocol.json"
GEOMETRY_RESULTS = paths.EVIDENCE / "path-geometry.json"
BEHAVIOR_RESULTS = paths.EVIDENCE / "path-reversal.json"
PRIMARY_TAPE = {"joint": 34701, "separate": 34702}
THRESHOLD = 0.15
CONFIRMATIONS = 3
ROWS = 768
MILESTONES = (0, 45, 90, 135, 180, 225, 270)
HISTORY = physics.archive(ticks.KIND, paths.BIRTH)
OLD_TICKS = ticks.raw_path(paths.BIRTH)


def window_path(kind):
    return paths.EVIDENCE / f"path-window-{kind}.json"


def register():
    _, replay = paths.register()
    spec = dict(
        source=digest(__file__), plan=digest(paths.PLAN), replay=replay,
        old_trace=digest(HISTORY), old_ticks=digest(OLD_TICKS),
        old_geometry=digest(paths.practice.EVIDENCE / "replica-geometry.json"),
        old_closed_loop=digest(published_eval.REPORT),
        dependencies={module.__name__: digest(module.__file__) for module in
                      (published_geometry, published_eval, ticks, physics, old_panel)},
        primary_tape=PRIMARY_TAPE, threshold=THRESHOLD, confirmations=CONFIRMATIONS,
        geometric_rows=ROWS, reversal_milestones=list(MILESTONES),
        design="Full registered 732 matched replay and closed-loop panels",
    )
    if not REGISTRATION.is_file():
        store._write_json(REGISTRATION, spec)
    if paths.read_json(REGISTRATION) != spec:
        raise ValueError("Path-probe registration differs from the current inputs")
    return digest(REGISTRATION)


def geometry_inputs():
    scene, table, _, _ = physics.panel(paths.BIRTH)
    shown = physics.visual_map(paths.BIRTH, table)
    masks = [(table[:, 1] != table[:, 2]) & (shown[:, site] != table[:, 1 + site]) for site in (0, 1)]
    bit = 1 << np.arange(10, dtype=np.uint16)
    histories = {}
    with np.load(HISTORY, allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["table"], table)
        np.testing.assert_array_equal(raw["visual_map"], shown)
        for timing in physics.NEAR:
            codes = raw["sensors/" + timing]
            for order in physics.ORDERS[:2]:
                histories[timing, order] = [
                    torch.from_numpy(((codes[physics.PREFIX_INDEX[order[:index + 1]]][..., None] & bit) != 0)
                                      .astype(np.float32)) for index in range(5)
                ]
    return histories, scene, masks


def geometry_rows(model, head, inputs):
    values = published_geometry.read_angles(model, head, *inputs)
    if values.shape != (ROWS,) or not np.isfinite(values).all() or np.max(np.abs(values)) > 1 + 1e-12:
        raise ValueError("Invalid matched effective-read cosines")
    return values


def geometry_summary(values):
    return dict(absolute_cosine=np.abs(values).mean().item(), signed_cosine=values.mean().item(), rows=len(values))


def geometry(model, head, inputs):
    return geometry_summary(geometry_rows(model, head, inputs))


def select_window(kind, by_lane, last_step):
    source = PRIMARY_TAPE[kind]
    other = next(tape for tape in paths.TAPES if tape != source)
    strong, weak = by_lane[f"{kind}/{source}"], by_lane[f"{kind}/{other}"]
    birth = strong["0"]["absolute_cosine"]
    np.testing.assert_allclose(birth, weak["0"]["absolute_cosine"], atol=0, rtol=0)
    trend, candidates = [], []
    for step in range(paths.STRIDE, last_step + 1, paths.STRIDE):
        abs_source, abs_other = (lane[str(step)]["absolute_cosine"] for lane in (strong, weak))
        gap, fall = abs_other - abs_source, birth - abs_source
        trend.append(dict(step=step, source=abs_source, other=abs_other, gap=gap, fall=fall,
                          meets=gap >= THRESHOLD and fall >= THRESHOLD))
        if len(trend) < CONFIRMATIONS:
            continue
        recent = trend[-CONFIRMATIONS:]
        if all(point["meets"] for point in recent):
            begin = recent[0]["step"] - paths.STRIDE
            return dict(kind=kind, selected=True, source_tape=source, other_tape=other, checkpoint_step=begin,
                        lo=begin + 1, hi=step, checked_from=0, checked_through=step, birth_abs_cos=birth,
                        consecutive=recent, discovery=trend)
        candidates.append((min(min(point["gap"], point["fall"]) for point in recent), -step))
    if last_step < paths.STEPS[-1]:
        return None
    weakest, last = max(candidates)
    end = -last
    begin = end - CONFIRMATIONS * paths.STRIDE
    return dict(kind=kind, selected=False, source_tape=source, other_tape=other,
                checkpoint_step=None, lo=None, hi=None, checked_from=0, checked_through=last_step,
                birth_abs_cos=birth, discovery=trend,
                exploratory=dict(checkpoint_step=begin, lo=begin + 1, hi=end, weakest_gap_or_fall=weakest,
                                 rule="Maximize the smallest of gap and fall across three snapshots, earliest tie"))


def publish_window(result, registration):
    path = window_path(result["kind"])
    content = dict(protocol=registration, **result)
    if not path.is_file():
        store._write_json(path, content)
        print("Window", result["kind"], result["checkpoint_step"], result["lo"], result["hi"], flush=True)
    if paths.read_json(path) != content:
        raise ValueError(f"Saved selection differs for {result['kind']}")


def verified_checkpoint(model, head, tape, kind, step):
    path = paths.checkpoint_path(tape, kind, step)
    while not path.is_file():
        time.sleep(1)
    saved = paths.load_saved(tape, kind, step)
    head.load_state_dict(saved["head"], strict=True)
    return digest(path)


def collect_geometry(registration):
    spec, _ = paths.register()
    model, head = paths.replica.start(spec)
    head.eval().requires_grad_(False)
    inputs = geometry_inputs()
    parent = geometry_rows(model, head, inputs)
    with np.load(OLD_TICKS, allow_pickle=False) as old:
        left, right = old["old_reader"], old["other_reader"]
        expected = (left * right).sum(1) / (np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1))
        np.testing.assert_allclose(parent, expected, atol=3e-6, rtol=0)
    terminals = paths.read_json(paths.practice.EVIDENCE / "replica-geometry.json")["rows"]
    by_lane = {f"{kind}/{tape}": {} for kind in paths.KINDS for tape in paths.TAPES}
    raw = {name: [] for name in by_lane}
    windows = {}
    for step in paths.STEPS:
        for kind in paths.KINDS:
            for tape in paths.TAPES:
                name = f"{kind}/{tape}"
                checkpoint = verified_checkpoint(model, head, tape, kind, step)
                values = geometry_rows(model, head, inputs)
                raw[name].append(values)
                result = dict(checkpoint=checkpoint, **geometry_summary(values))
                if step == 0:
                    np.testing.assert_array_equal(values, parent)
                if step == paths.STEPS[-1]:
                    np.testing.assert_allclose(result["absolute_cosine"], terminals[name]["absolute_cos"], atol=3e-6, rtol=0)
                by_lane[name][str(step)] = result
            if kind not in windows:
                choice = select_window(kind, by_lane, step)
                if choice is not None:
                    publish_window(choice, registration)
                    windows[kind] = choice
    archive = paths.DIR / "geometry.npz"
    store._write_raw(archive, **{name: np.stack(values) for name, values in raw.items()},
                     steps=np.asarray(paths.STEPS), protocol=registration)
    store._write_json(GEOMETRY_RESULTS, dict(protocol=registration, archive=digest(archive), by_lane=by_lane,
                                            parent=geometry_summary(parent)))


@torch.inference_mode()
def reversal(model, head):
    """Probe both sites from the same state immediately before and after a private reversal receipt."""
    scene, table, draws, _ = old_panel.panel(paths.BIRTH)
    n = len(scene)
    identity = [torch.full((n,), site, dtype=torch.long) for site in (0, 1)]
    initial = (model.start(n), *head.start(n))
    totals = {"before": {}, "after": {}}
    count = 0

    def visit(source, world, site, index, time):
        placement = np.broadcast_to(time, (n, 2)).copy()
        state, trace, memory, row, codes = physics.actual_visit(
            model, head, *source, world, identity[site], draws[site, index], scene.best, placement, 16)
        grading = table.copy()
        grading[:, 1:3] = world.best.numpy()
        physics.verify_route(grading, scene.best.numpy(), site, draws[site, index].numpy(),
                             placement, 16, False, row, codes)
        return (state, trace, memory), row

    for time in old_panel.TIMES.values():
        for first in (0, 1):
            absent = 1 - first
            state = initial
            for index, site in enumerate((first, absent, first, absent)):
                state, _ = visit(state, scene, site, index // 2, time)
            updated = scene.best.clone()
            updated[:, first] ^= 1
            changed = replace(scene, best=updated)
            next_state, before_local = visit(state, changed, first, 2, time)
            _, before_old = visit(state, changed, absent, 3, time)
            _, after_local = visit(next_state, changed, first, 3, time)
            _, after_old = visit(next_state, changed, absent, 3, time)
            local_target, old_target = changed.best.numpy()[:, [first, absent]].T
            mask = local_target != old_target
            count += int(mask.sum())
            for label, local, old in (("before", before_local, before_old), ("after", after_local, after_old)):
                p_local, sample_local = published_eval.site_scores(local, local_target)
                p_old, sample_old = published_eval.site_scores(old, old_target)
                for name, value in (("current", p_local), ("old", p_old), ("both", p_local * p_old),
                                    ("sample_current", sample_local), ("sample_old", sample_old),
                                    ("sample_both", sample_local & sample_old)):
                    totals[label].setdefault(name, []).append(float(value[mask].mean()))
    return dict(rows=count, **{label: {name: float(np.mean(values)) for name, values in metrics.items()}
                              for label, metrics in totals.items()})


def collect_behavior(registration):
    spec, _ = paths.register()
    model, head = paths.replica.start(spec)
    head.eval().requires_grad_(False)
    published = paths.read_json(published_eval.REPORT)
    primary = published["results"][published_eval.PRIMARY]
    by_lane = {}
    for kind in paths.KINDS:
        choice = paths.read_json(window_path(kind))
        checkpoints = set(MILESTONES)
        if choice["selected"]:
            checkpoints.update((choice["checkpoint_step"], *(point["step"] for point in choice["consecutive"])))
        for tape in paths.TAPES:
            result = {}
            for step in sorted(checkpoints):
                checkpoint = verified_checkpoint(model, head, tape, kind, step)
                measured = reversal(model, head)
                if step == 270:
                    expected = primary[kind]["values"][published["tapes"].index(tape)]
                    np.testing.assert_allclose(measured["after"]["both"], expected, atol=2e-7, rtol=0)
                if step == 0:
                    expected = published["reference"]["parent"]["score"][published_eval.PRIMARY]
                    np.testing.assert_allclose(measured["after"]["both"], expected, atol=2e-7, rtol=0)
                result[str(step)] = dict(checkpoint=checkpoint, **measured)
            by_lane[f"{kind}/{tape}"] = result
    store._write_json(BEHAVIOR_RESULTS, dict(protocol=registration, by_lane=by_lane))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("geometry", "reversal", "all"), default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    registration = register()
    if args.phase in ("geometry", "all"):
        collect_geometry(registration)
    if args.phase in ("reversal", "all"):
        collect_behavior(registration)


if __name__ == "__main__":
    main()
