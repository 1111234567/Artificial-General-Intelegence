import torch

from experiments.pulse_game import two_site_order_fork as fork


def test_window_requires_confirmation_against_both_other_paths():
    rows = {0: [0., 0., 0.], 16: [.4, .02, .4], 32: [.41, .02, .04]}
    assert fork.choose_window(rows) is None
    rows[48] = [.38, .1, .19]
    assert fork.choose_window(rows) == (16, 32, "two_consecutive")


def test_fallback_chooses_earliest_maximum_with_room_to_continue():
    rows = {i: [0., 0., 0.] for i in range(0, 385, 16)}
    rows[64] = rows[176] = [.2, 0., 0.]
    rows[384] = [.6, 0., 0.]
    assert fork.choose_window(rows) == (48, 64, "largest_single_gap")


def test_terminal_branches_and_bitwise_moment_checks():
    first, second, third = fork.SEEDS
    assert fork.checkpoints(96, first, second, False) == [112, 144, 384]
    assert fork.checkpoints(96, second, second, True) == [112, 144, 384]
    assert fork.checkpoints(96, first, first, False) == fork.checkpoints(96, third, first, False) == [112, 144]
    assert fork.checkpoints(352, first, first, True) == [368, 384]
    assert not fork.exact({"v": [torch.tensor([-0.])]}, {"v": [torch.tensor([0.])]})
