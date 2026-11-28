"""Check that physical prefixes flow into the same B history without a reset."""

import numpy as np
import torch

from experiments.pulse_game import demand_recall_eval as panel
from experiments.pulse_game import demand_recall_model as circuit
from experiments.pulse_game import double_visit_world as world
from experiments.pulse_game import reroute_eval
from experiments.pulse_game import running_start_eval as ev


@torch.inference_mode()
def test_a_receipt_updates_full_body_before_identical_b_history():
    torch.set_num_threads(1)
    model = circuit.RecallGraph(731)
    a = world.scenes(36, 4)
    b = world.scenes(94, 4)
    draws = torch.full((4, 2), .4)
    a_state, audit = ev.prefix_a(model, a, draws)

    actual = {key: state for key, state, _, _ in ev.B_states(model, b, a_state)}
    _, history = world.history(model, b, return_receipts=True)
    empty_start = model.start(len(b))
    empty = model.advance(empty_start, world.senses(empty_start), len(audit["inputs"]))
    assert reroute_eval.equal_state(actual["blank45"], ev.apply_history(model, empty, history.inputs))
    assert reroute_eval.equal_state(actual["after_a"], ev.apply_history(model, a_state, history.inputs))
    assert not reroute_eval.equal_state(actual["after_a"], actual["blank45"])


def test_a_inputs_and_b_draws_are_paired_with_each_history_alternative():
    support = panel.panel()
    a, groups, draws = ev.prefix_tape(support)
    b_draws = ev.tapes(ev.B_SEEDS, support.group)
    assert len(a) == 48 and len(draws) == len(a)
    for ids in support.pairs.values():
        left, right = ids.T
        np.testing.assert_array_equal(groups[left], groups[right])
        np.testing.assert_array_equal(b_draws[:, left], b_draws[:, right])


@torch.inference_mode()
def test_omission_in_critical_b_pairs_equalizes_external_inputs():
    torch.set_num_threads(1)
    support = panel.panel()
    ids = support.pairs["first_only_changes"]
    side_by_side = support.episode[ids.ravel()]
    model = circuit.RecallGraph(731)
    _, full = world.history(model, side_by_side, return_receipts=True)
    _, omitted = world.history(model, side_by_side, omit_first=True, return_receipts=True)

    paired_pulses = omitted.inputs.reshape(world.HISTORY_TICKS, len(ids), 2, -1)
    torch.testing.assert_close(paired_pulses[:, :, 0], paired_pulses[:, :, 1], rtol=0., atol=0.)
    manual = full.inputs.clone()
    manual[ev.FIRST_REVISION:ev.SECOND_REVISION].zero_()
    torch.testing.assert_close(manual, omitted.inputs, rtol=0., atol=0.)
    correct = world.oracle(side_by_side).payoffs.argmax(1).reshape(-1, 2)
    assert correct[:, 0].ne(correct[:, 1]).all()
