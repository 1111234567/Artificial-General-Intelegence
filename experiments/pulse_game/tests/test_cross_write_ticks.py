import numpy as np
import pytest

from experiments.pulse_game import cross_write_ticks as ticks
from experiments.pulse_game import cross_write_ticks_report as report


def test_noncommuting_natural_writes_match_effective_query_logit_and_telescope():
    keys = np.array([[1, 0], [1, 1], [1, -2]], dtype=float)
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    gate, value = np.array([.4, .8, .6]), np.array([1.3, -2.1, .2])
    w = ticks.Writes(keys[:, None], gate[:, None], value[:, None])
    memory0 = np.array([[.6, -1.2]])
    increments, memory1 = ticks.forward_increments(w, memory0)
    np.testing.assert_allclose(increments.sum(axis=0), memory1 - memory0, atol=1e-14)
    reader, offset = ticks.effective_read(w)

    operators = np.eye(2) - gate[:, None, None] * keys[:, :, None] * keys[:, None, :]
    product = operators[2] @ operators[1] @ operators[0]
    np.testing.assert_allclose(reader[0], keys[-1] @ product, atol=1e-14)
    for memory in (memory0, memory1):
        _, final = ticks.forward_increments(w, memory)
        np.testing.assert_allclose((memory * reader).sum(1) + offset, final @ keys[-1], atol=1e-14)

    native_logits = np.array([-3., 6.])
    observed = [(memory * reader).sum() + offset + native_logits for memory in (memory0, memory1)]
    for sign in (-1, 1):
        contributions = sign * (increments * reader).sum(-1)
        np.testing.assert_allclose(contributions.sum(), sign * (observed[1] - observed[0]), atol=1e-14)


@pytest.mark.parametrize("timing, first, last", [
    ("near_visual_first", "visual", "reward"),
    ("near_reward_first", "reward", "visual"),
])
def test_phases_preserve_natural_tick_and_event_order(timing, first, last):
    labels = ticks.phases(*ticks.evaluation.HELD_OUT[timing])
    assert len(labels) == 37
    assert labels[15:18] == ("door", "room", "room")
    assert labels[23:25] == (first, first)
    assert labels[31:33] == (last, last)
    assert set(labels) == set(ticks.PHASES)


def test_other_draws_preserve_pairing_over_truth_and_use_distinct_stream():
    _, table, canonical, _ = ticks.evaluation.panel(732)
    draws = ticks.other_draws(table, 732).numpy()
    for assignment in np.unique(table[:, [0, 3, 4, 5]], axis=0):
        mask = np.all(table[:, [0, 3, 4, 5]] == assignment, axis=1)
        np.testing.assert_array_equal(draws[mask], np.broadcast_to(draws[mask][0], (4, 2)))
    assert not np.array_equal(draws, canonical[0, 0].numpy())


def test_joint_probabilities_and_sampled_transitions_use_same_row():
    rows = dict(old_hit=np.array([[.8, .1], [.3, .9]]), other_hit=np.array([[.5, .8], [.8, .4]]),
                old_sample_hit=np.array([[True, False], [False, True]]),
                other_sample_hit=np.array([[True, True], [True, True]]))
    result = report.observations(rows)
    np.testing.assert_allclose(result["expected"]["both"], [.32, .22], atol=1e-14)
    assert result["sampled_pattern_transitions"][3][1] == 1
    assert result["sampled_pattern_transitions"][1][3] == 1
    assert result["paired_both_gains"] == result["paired_both_losses"] == 1
