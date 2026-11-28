"""Evaluate both sites before and after an actual private reversal receipt."""

from dataclasses import replace

import numpy as np
import torch

from . import learning_fork_path as paths, learning_fork_path_probe as probe


REGISTRATION = paths.EVIDENCE / "path-reversal-protocol.json"
RESULTS = paths.EVIDENCE / "path-reversal.json"
FRESH_DRAW_SEED = 5621531


def register():
    spec = dict(
        geometry_protocol=probe.register(), source=paths.DIGEST(__file__),
        windows={kind: paths.DIGEST(probe.window_path(kind)) for kind in paths.KINDS},
        fresh_draw_seed=FRESH_DRAW_SEED, timings=probe.old_panel.TIMES,
        before_local="Matched after-probe draws; retain the receipt's original separate draw",
        verification="Each actual visit is checked against its scene, draws and physical pulse tape",
    )
    if not REGISTRATION.is_file():
        paths.store._write_json(REGISTRATION, spec)
    saved = paths.read_json(REGISTRATION)
    spec["timings"] = {name: list(ticks) for name, ticks in spec["timings"].items()}
    if saved != spec:
        raise ValueError("Closed-loop registration differs from the current inputs")
    return paths.DIGEST(REGISTRATION)


def behavior_panel(*, fresh=False):
    scene, table, draws, _ = probe.old_panel.panel(paths.BIRTH)
    if fresh:
        _, group = np.unique(table[:, [0, 3, 4, 5]], axis=0, return_inverse=True)
        rng = np.random.default_rng([FRESH_DRAW_SEED, paths.BIRTH])
        draws = torch.from_numpy(rng.random((2, 6, int(group.max()) + 1, 2), dtype=np.float32)[:, :, group])
    return scene, table, draws


@torch.inference_mode()
def reversal(model, head, panel=None):
    """Probe both sites from matched draws at a common state before and after the receipt."""
    scene, table, draws = behavior_panel() if panel is None else panel
    n = len(scene)
    identities = tuple(torch.full((n,), site, dtype=torch.long) for site in (0, 1))
    initial = (model.start(n), *head.start(n))
    totals = {"before": {}, "after": {}}
    before_receipt = []
    count = 0

    def visit(source, terrain, site, index, time):
        placement = np.broadcast_to(time, (n, 2)).copy()
        state, trace, memory, row, codes = probe.physics.actual_visit(
            model, head, *source, terrain, identities[site], draws[site, index], scene.best, placement, 16,
            hidden=False)
        grading = table.copy()
        grading[:, 1:3] = terrain.best.numpy()
        probe.physics.verify_route(grading, scene.best.numpy(), site, draws[site, index].numpy(),
                                   placement, 16, False, row, codes)
        return (state, trace, memory), row

    for time in probe.old_panel.TIMES.values():
        for first in (0, 1):
            absent = 1 - first
            stable = initial
            for index, site in enumerate((first, absent, first, absent)):
                stable, _ = visit(stable, scene, site, index // 2, time)
            flipped = scene.best.clone()
            flipped[:, first] ^= 1
            changed = replace(scene, best=flipped)
            updated, receipt = visit(stable, changed, first, 2, time)
            local, old = changed.best.numpy()[:, [first, absent]].T
            mask = local != old
            count += int(mask.sum())
            p_receipt, sample_receipt = probe.published_eval.site_scores(receipt, local)
            before_receipt.append([p_receipt[mask].mean(), sample_receipt[mask].mean()])
            for label, source in (("before", stable), ("after", updated)):
                _, current_route = visit(source, changed, first, 3, time)
                _, untouched_route = visit(source, changed, absent, 3, time)
                p_local, sample_local = probe.published_eval.site_scores(current_route, local)
                p_old, sample_old = probe.published_eval.site_scores(untouched_route, old)
                measures = dict(current=p_local, old=p_old, both=p_local * p_old,
                                sample_current=sample_local, sample_old=sample_old,
                                sample_both=sample_local & sample_old)
                for name, value in measures.items():
                    totals[label].setdefault(name, []).append(float(value[mask].mean()))
    receipt_rate, receipt_sample = np.mean(before_receipt, axis=0).tolist()
    return dict(rows=count, audited_route_rows=4 * 9 * n,
                receipt=dict(current=receipt_rate, sample_current=receipt_sample),
                **{label: {name: float(np.mean(values)) for name, values in metrics.items()}
                   for label, metrics in totals.items()})


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    registration = register()
    spec, _ = paths.register()
    model, head = paths.replica.start(spec)
    head.eval().requires_grad_(False)
    published = paths.read_json(probe.published_eval.REPORT)
    primary_name = probe.published_eval.PRIMARY
    primary = published["results"][primary_name]
    old, fresh = behavior_panel(), behavior_panel(fresh=True)
    by_lane, fresh_by_lane = {}, {}
    parent_measure = {}
    for kind in paths.KINDS:
        choice = paths.read_json(probe.window_path(kind))
        checkpoints = set(probe.MILESTONES)
        if choice["selected"]:
            checkpoints.update((choice["checkpoint_step"], *(point["step"] for point in choice["consecutive"])))
        for tape in paths.TAPES:
            name = f"{kind}/{tape}"
            by_lane[name], fresh_by_lane[name] = {}, {}
            for step in sorted(checkpoints):
                checkpoint = probe.verified_checkpoint(model, head, tape, kind, step)
                if step != 0 or not parent_measure:
                    measured, measured_fresh = reversal(model, head, old), reversal(model, head, fresh)
                else:
                    measured, measured_fresh = parent_measure["old"], parent_measure["fresh"]
                if step == paths.STEPS[-1]:
                    expected = primary[kind]["values"][published["tapes"].index(tape)]
                    np.testing.assert_allclose(measured["after"]["both"], expected, atol=2e-7, rtol=0)
                if step == 0:
                    parent_measure = dict(old=measured, fresh=measured_fresh)
                    expected = published["reference"]["parent"]["score"][primary_name]
                    np.testing.assert_allclose(measured["after"]["both"], expected, atol=2e-7, rtol=0)
                by_lane[name][str(step)] = dict(checkpoint=checkpoint, **measured)
                fresh_by_lane[name][str(step)] = dict(checkpoint=checkpoint, **measured_fresh)
            print(name, "closed-loop checkpoints", sorted(checkpoints), flush=True)
    paths.store._write_json(RESULTS, dict(protocol=registration, by_lane=by_lane, fresh_by_lane=fresh_by_lane))


if __name__ == "__main__":
    main()
