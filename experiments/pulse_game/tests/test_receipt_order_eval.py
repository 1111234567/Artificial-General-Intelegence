from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.pulse_game import receipt_order_eval as evaluation
from experiments.pulse_game import receipt_order_world as fit_world


def test_panel_pairs_truth_without_leaking_it_into_draws_timing_or_the_visual_map():
    _, table, draws, timing = evaluation.panel(evaluation.BIRTHS[0])
    assert table.shape == (384, 6)
    visual = evaluation.visual_map(evaluation.BIRTHS[0], table)
    for members in np.unique(table[:, [0, 3, 4, 5]], axis=0):
        group = np.all(table[:, [0, 3, 4, 5]] == members, axis=1)
        np.testing.assert_array_equal(table[group, 1:3], np.array(tuple(product((0, 1), repeat=2))))
        np.testing.assert_array_equal(visual[group], np.broadcast_to(visual[group][0], (4, 2)))
        active_draws = draws[:, :, group].numpy()
        np.testing.assert_array_equal(active_draws, np.broadcast_to(active_draws[:, :, :1], active_draws.shape))
    assert len({evaluation.design_hash(birth) for birth in evaluation.BIRTHS}) == len(evaluation.BIRTHS)
    for name, (window, starts) in timing.items():
        assert starts.min() >= 0 and starts.max() + 2 <= window
        if name.startswith("seen"):
            ranks, counts = np.unique(starts.reshape(-1, 2), return_counts=True, axis=0)
            assert len(ranks) == (9 if name == "seen_independent" else 3)
            np.testing.assert_array_equal(counts, np.full_like(counts, 2 * 3 * 384 // len(ranks)))
    np.testing.assert_array_equal(np.unique(visual, return_counts=True, axis=0)[1], np.full(4, 96))


@pytest.mark.parametrize("timing_name,hidden", [("seen_together", False), ("seen_independent", False),
                                                ("near_reward_first", False), ("long_visual_first", False),
                                                ("near_visual_first", True)])
def test_independent_route_audit_rebuilds_emitted_endpoint_and_reward(timing_name, hidden):
    birth = evaluation.BIRTHS[0]
    scene, table, draws, timing = evaluation.panel(birth)
    shown = evaluation.visual_map(birth, table)
    state = SimpleNamespace(h=torch.zeros(len(scene), 40))
    site = torch.zeros(len(scene), dtype=torch.long)
    window, starts = timing[timing_name]
    placement = starts[0, 0]
    pair = draws[0, 0]
    probability = torch.full_like(pair[:, 0], .5)
    query, door = (pair < .5).long().T
    tape, room, endpoint, paid = evaluation.route_inputs(
        state, scene, site, door, torch.from_numpy(shown), placement, window, hidden=hidden,
    )
    rows = torch.column_stack((probability, probability, probability, query, door, room, endpoint, paid)).numpy()
    codes = tape.numpy().astype(np.uint16) @ (1 << np.arange(evaluation.WORLD.PORTS, dtype=np.uint16))
    evaluation.verify_route(table, shown, 0, pair.numpy(), placement, window, hidden, rows, codes)
    # A signed payoff inferred from the displayed endpoint fails even with the same physical route.
    broken = rows.copy()
    broken[:, -1] = scene.goals.gather(1, endpoint[:, None]).flatten().numpy()
    with pytest.raises(AssertionError):
        evaluation.verify_route(table, shown, 0, pair.numpy(), placement, window, hidden, broken, codes)
    codes[-1, 0] ^= 1 << 9
    with pytest.raises(AssertionError):
        evaluation.verify_route(table, shown, 0, pair.numpy(), placement, window, hidden, rows, codes)


def test_frozen_panel_pulses_match_training_world_for_equal_physical_receipts():
    birth = evaluation.BIRTHS[0]
    scene, table, draws, _ = evaluation.panel(birth)
    shown = torch.as_tensor(evaluation.visual_map(birth, table))
    state = SimpleNamespace(h=torch.zeros(len(scene), 40))
    site = torch.ones(len(scene), dtype=torch.long)
    door = (draws[1, 0, :, 1] < .5).long()
    invert = shown[:, 1] != scene.best[:, 1]
    for e, r in ((6, 6), (0, 12), (12, 0)):
        pulses, receipt = fit_world.route_tape(state, scene, site, door, e, r, invert)
        tape, room, endpoint, paid = evaluation.route_inputs(state, scene, site, door, shown, (e, r), 16)
        for actual, expected in ((tape, pulses), (room, receipt.room),
                                 (endpoint, receipt.displayed_endpoint), (paid, receipt.paid)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
