import numpy as np
import pytest
import torch

from experiments.pulse_game.two_site_bonus_reward import training_rewards
from experiments.pulse_game.two_site_bonus_reward_audit import audit_four_cells


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_bonus_stays_on_new_visit_and_preserves_every_physical_receipt(dtype):
    paid = torch.tensor([[1., -1., 1., 1.], [1., -1., -1., 1.]], dtype=dtype)
    physical = paid.clone()
    old, new = np.array([1, 0]), np.array([3, 2])
    assert training_rewards(paid, old, new, "per_visit") is paid
    linear = training_rewards(paid, old, new, "linear_bonus")
    joint = training_rewards(paid, old, new, "joint_bonus")
    torch.testing.assert_close(linear, paid.new_tensor([[1., -1., 1., 1.5], [1., -1., -.5, 1.]]), atol=0, rtol=0)
    assert torch.equal(joint, paid)
    assert torch.equal(paid, physical)


@pytest.mark.parametrize("objective", ("linear_bonus", "joint_bonus"))
@pytest.mark.parametrize("old,new", (([0], [0]), ([-1], [1]), ([1], [0]), ([0], [3]), ([0, 0], [1, 1])))
def test_only_one_valid_ordered_pair_is_allowed_per_life(objective, old, new):
    with pytest.raises(ValueError, match="one ordered old/new pair"):
        training_rewards(torch.tensor([[1., -1., 1.]]), old, new, objective)


def test_four_cell_contrasts_and_activation_counts():
    audit = audit_four_cells()
    assert audit["joint_minus_linear_by_cell"] == {"neither_correct": 0., "new_only": -.5,
                                                    "old_only": -.5, "both_correct": 0.}
    assert audit["conditional_new_hit_contrast"]["joint_bonus"] == {
        "new_wrong_to_right_given_old_wrong": 2., "new_wrong_to_right_given_old_right": 3.,
    }
    assert [value["nonzero_bonus_count"] for value in audit["objectives"].values()] == [0, 3, 1]
