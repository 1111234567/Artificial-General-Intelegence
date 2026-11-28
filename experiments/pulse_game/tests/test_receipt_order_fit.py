from dataclasses import fields
from unittest.mock import patch

import numpy as np
import torch

from experiments.pulse_game import receipt_order_fit as fit
from experiments.pulse_game import receipt_order_world as world


def test_joint_clock_and_inversion_masks_are_balanced_by_visit():
    for block in (0, 1, 39):
        crossed = [world.starts(731, 9 * block + slot, "independent_mixed") for slot in range(1, 10)]
        tied = [world.starts(731, 9 * block + slot, "together_mixed") for slot in range(1, 10)]
        np.testing.assert_array_equal(np.asarray(crossed)[:, 1], np.asarray(tied)[:, 1])
        for visit in range(world.VISITS):
            assert sorted((e[visit], r[visit]) for e, r in crossed) == list(world.TIMES)
            assert sorted((e[visit], r[visit]) for e, r in tied) == sorted([(t, t) for t in world.STARTS] * 3)
    _, order, _, inversion = world.episodes(731, 7, 48)
    torch.testing.assert_close(inversion.sum(1), torch.full((6,), 12))
    torch.testing.assert_close(order.sum(0), torch.full((48,), 3))


def test_inversion_changes_only_display_and_event_order_leaves_real_receipt_fixed():
    model = world.sites.body.RecallGraph(731).eval().requires_grad_(False)
    scene, order, _, invert = world.episodes(731, 43, 8)
    state = model.start(8)
    door = torch.arange(8) % 2
    sense = world.sites.world
    true, want = world.route_tape(state, scene, order[0], door, 6, 6)
    mixed, actual = world.route_tape(state, scene, order[0], door, 6, 6, invert[0])
    for key in ("door", "room", "endpoint", "paid"):
        torch.testing.assert_close(getattr(want, key), getattr(actual, key), rtol=0, atol=0)
    other_columns = [0, 1, 2, 3, 7, 8, 9]
    torch.testing.assert_close(mixed[..., other_columns], true[..., other_columns], rtol=0, atol=0)
    display_pay = scene.goals.gather(1, actual.displayed_endpoint[:, None]).flatten()
    torch.testing.assert_close(display_pay, actual.paid * (1 - 2 * invert[0].long()), rtol=0, atol=0)
    reversed_order, _ = world.route_tape(state, scene, order[0], door, 12, 0, invert[0])
    torch.testing.assert_close(mixed[:6], reversed_order[:6], rtol=0, atol=0)
    torch.testing.assert_close(mixed[12:14, :, sense.REWARD_PORTS], reversed_order[6:8, :, sense.REWARD_PORTS])
    torch.testing.assert_close(mixed[12:14, :, sense.ENDPOINT_PORTS], reversed_order[18:20, :, sense.ENDPOINT_PORTS])
    assert len(true) == len(mixed) == len(reversed_order) == 22
    hidden, _ = world.route_tape(state, scene, order[0], door, None, None, window=32)
    assert len(hidden) == 38 and not hidden[6:].any()


def test_return_only_visit_advances_body_and_never_calls_inherited_teacher_key():
    model = world.sites.body.RecallGraph(731).eval().requires_grad_(False)
    inherited = world.stream.old.port.MotorPort("plastic", 0, 731)
    head = world.stream.Stream(731, "sense_guided", inherited)
    scene, order, tape, invert = world.episodes(731, 43, 4)
    state = model.start(4)
    trace, memory = head.start(4)
    args = (model, head, state, trace, memory, scene, order[0], tape[0], 12, 0, invert[0])
    with torch.no_grad(), patch.object(inherited, "key", side_effect=AssertionError("teacher called")):
        final, _, _, receipt, _, _, auxiliary, _ = world.visit(*args)
        _, _, trial, _, _ = world.stream.prepare(model, state, scene, order[0], tape[0])
        physical, _ = world.route_tape(trial.final, scene, order[0], receipt.door, 12, 0, invert[0])
        expected = trial.final
        for pulse in physical:
            expected, _ = model.tick(expected, pulse)
        for field in fields(final):
            torch.testing.assert_close(getattr(final, field.name), getattr(expected, field.name), rtol=0, atol=0)
        assert auxiliary is None
    assert world.visit(*args, teach=True)[6] is not None


def test_update_changes_only_existing_controller_and_uses_paid_paths():
    model = world.sites.body.RecallGraph(731).eval().requires_grad_(False)
    inherited = world.stream.old.port.MotorPort("plastic", 0, 731)
    head = world.stream.Stream(731, "sense_guided", inherited)
    scene, order, tape, masks = world.episodes(731, 43, 8)
    e, r = world.starts(731, 43, "independent_mixed")
    body_before = fit.state_digest(model.state_dict())
    inherited_before = fit.state_digest(inherited.state_dict())
    trace_before = fit.state_digest(head.trace.state_dict())
    log, ledger = fit.update(model, head, fit.new_optimizer(head), scene, order, tape, e, r, masks)
    assert fit.state_digest(model.state_dict()) == body_before
    assert fit.state_digest(inherited.state_dict()) == inherited_before
    assert fit.state_digest(head.trace.state_dict()) != trace_before
    site, door, _, _, displayed, paid, *_ = ledger.long().unbind(-1)
    assert log[1] == log[2]
    assert log[0] == paid.float().mean().item()
    torch.testing.assert_close(paid, 2 * (door == scene.best.T.gather(0, site)).long() - 1)
    torch.testing.assert_close(scene.goals.T.gather(0, displayed), (paid * (1 - 2 * masks.long())).float())
