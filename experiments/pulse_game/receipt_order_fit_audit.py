"""Verify the continuation checkpoints, event assignments and sampled payout ledgers."""

from hashlib import sha256
from itertools import product

import numpy as np
import torch

from . import interleave_revisit_train as store
from . import receipt_order_fit as fit
from . import receipt_order_world as world


def _update_hash(hasher, *tensors):
    for tensor in tensors:
        hasher.update(tensor.contiguous().numpy().tobytes())


def audit_case(birth, kind, loader=None, checkpoint=None, initializer=fit.start):
    """Audit a fitted case using its original parent and continuation checkpoint."""
    _, head, sha = fit.load_final(birth, kind) if loader is None else loader(birth)
    ck = torch.load(checkpoint or fit.path(birth, kind), weights_only=True, map_location="cpu")
    logs = np.asarray(ck["log"])
    assert logs.shape == (fit.STEPS, 4) and len(ck["ledger"]) == fit.STEPS
    if kind.endswith("guided"):
        np.testing.assert_array_less(logs[:, 1], logs[:, 2])
    else:
        np.testing.assert_array_equal(logs[:, 1], logs[:, 2])

    scene_hash = sha256()
    assignment_hash = sha256()
    ticks = np.empty((fit.STEPS, world.VISITS, 2), dtype=np.int64)
    # Counts indexed by sampled door, then by the current inversion assignment.
    inversion_by_door = torch.zeros((2, 2), dtype=torch.long)
    # Counts indexed by true taste sign, then by visible endpoint valence.
    taste_by_display = torch.zeros((2, 2), dtype=torch.long)
    for step, visited in enumerate(ck["ledger"], 1):
        assert visited.shape == (world.VISITS, fit.BATCH, len(fit.LEDGER_FIELDS))
        assert visited.dtype == torch.int8
        scene, order, tape, assigned = world.episodes(birth, step, fit.BATCH)
        _update_hash(scene_hash, scene.goals, scene.best, scene.site_flip, scene.room_flip, order, tape)
        _update_hash(assignment_hash, assigned)
        site, door, room, endpoint, displayed, paid, e, r, inverted = visited.long().unbind(dim=-1)
        expected_e, expected_r = world.starts(birth, step, kind)
        expected_inversions = torch.zeros_like(assigned) if kind.endswith("true") else assigned
        torch.testing.assert_close(site, order, rtol=0, atol=0)
        torch.testing.assert_close(room, door ^ scene.room_flip, rtol=0, atol=0)
        torch.testing.assert_close(paid, (2 * (door == scene.best.T.gather(0, site)).long()) - 1, rtol=0, atol=0)
        torch.testing.assert_close(paid.float(), scene.goals.T.gather(0, endpoint), rtol=0, atol=0)
        torch.testing.assert_close(inverted, expected_inversions.long(), rtol=0, atol=0)
        inversion_count = 0 if kind.endswith("true") else fit.BATCH // 4
        torch.testing.assert_close(inverted.sum(1), torch.full((world.VISITS,), inversion_count), rtol=0, atol=0)
        display_pay = scene.goals.T.gather(0, displayed)
        torch.testing.assert_close(display_pay, (paid * (1 - 2 * inverted)).float(), rtol=0, atol=0)
        np.testing.assert_array_equal(e.numpy(), np.broadcast_to(expected_e[:, None], e.shape))
        np.testing.assert_array_equal(r.numpy(), np.broadcast_to(expected_r[:, None], r.shape))
        np.testing.assert_allclose(logs[step - 1, 0], paid.float().mean().item(), rtol=0, atol=0)
        ticks[step - 1, :, 0], ticks[step - 1, :, 1] = expected_e, expected_r
        inversion_by_door += torch.bincount((2 * door + inverted).flatten(), minlength=4).reshape(2, 2)
        taste_by_display += torch.bincount((2 * (paid > 0) + (display_pay > 0)).flatten(), minlength=4).reshape(2, 2)

    timing = np.stack([((ticks[..., 0] == e) & (ticks[..., 1] == r)).sum(axis=0)
                       for e, r in world.TIMES], axis=1).reshape(world.VISITS, len(world.STARTS), len(world.STARTS))
    if kind.startswith("together"):
        np.testing.assert_array_equal(ticks[..., 0], ticks[..., 1])
        expected = np.eye(len(world.STARTS), dtype=int) * (fit.STEPS // len(world.STARTS))
    else:
        expected = np.full((len(world.STARTS), len(world.STARTS)), fit.STEPS // len(world.TIMES))
    np.testing.assert_array_equal(timing, np.broadcast_to(expected, timing.shape))
    # The nine-update balance must hold locally throughout optimization.
    for block in ticks.reshape((-1, len(world.TIMES), world.VISITS, 2)):
        for visit in range(world.VISITS):
            _, counts = np.unique(block[:, visit], axis=0, return_counts=True)
            expected_counts = np.full(3, 3) if kind.startswith("together") else np.ones(9, dtype=int)
            np.testing.assert_array_equal(counts, expected_counts)
    controller = {n: v for n, v in head.named_parameters() if not n.startswith("inherited.")}
    parent_controller = {n: v for n, v in initializer(birth)[1].named_parameters() if not n.startswith("inherited.")}
    assert controller.keys() == parent_controller.keys()
    assert any(not torch.equal(v, parent_controller[n]) for n, v in controller.items())
    evidence = dict(protocol=ck["protocol"], checkpoint=sha, frozen_body=ck["frozen_body"],
                    paired_world_order_uniforms=scene_hash.hexdigest(), paired_inversion_draw=assignment_hash.hexdigest(),
                    controller_parameters=sum(v.numel() for v in controller.values()),
                    genuine_receipts=fit.STEPS * world.VISITS * fit.BATCH, route_ticks=world.ROUTE_TICKS,
                    timing_updates_by_visit=timing.tolist(), endpoint_updates_by_visit=timing.sum(2).tolist(),
                    taste_updates_by_visit=timing.sum(1).tolist(), inversion_by_sampled_door=inversion_by_door.tolist(),
                    taste_by_displayed_valence=taste_by_display.tolist(),
                    mean_true_pay=float(logs[:, 0].mean()), last45_true_pay=float(logs[-fit.INTERVAL:, 0].mean()))
    return evidence, ticks


def audit():
    torch.set_num_threads(1)
    cases, ticks_by_case = {}, {}
    for birth, kind in product(fit.BIRTHS, fit.KINDS):
        cases[f"{kind}/{birth}"], ticks_by_case[birth, kind] = audit_case(birth, kind)
    for birth in fit.BIRTHS:
        paired = [cases[f"{kind}/{birth}"] for kind in fit.KINDS]
        for field in ("frozen_body", "paired_world_order_uniforms", "paired_inversion_draw", "controller_parameters"):
            assert len({case[field] for case in paired}) == 1
        reference = ticks_by_case[birth, "together_true"]
        for kind in fit.KINDS:
            np.testing.assert_array_equal(reference[..., 1], ticks_by_case[birth, kind][..., 1])
        np.testing.assert_array_equal(ticks_by_case[birth, "together_true"], ticks_by_case[birth, "together_mixed"])
        for kind in ("independent_mixed", "independent_mixed_guided"):
            np.testing.assert_array_equal(ticks_by_case[birth, "independent_true"], ticks_by_case[birth, kind])
    store._write_json(fit.EVIDENCE / "fit-audit.json", dict(source=fit.digest(__file__), cases=cases))


if __name__ == "__main__":
    audit()
