from types import SimpleNamespace

import numpy as np
import torch

from experiments.pulse_game import two_site_benchmark as bench
from experiments.pulse_game import two_site_settled_loss as settled
from experiments.pulse_game.two_site_pair_reward import training_rewards
from experiments.pulse_game.two_site_settled_diagnostic import enumeration


def test_correction_starts_after_failed_old_and_ends_at_new_with_original_baseline():
    paid = torch.tensor([[-1., -1., 1., -1., 1., 1.],
                         [-1., 1., 1., -1., -1., 1.],
                         [1., 1., -1., -1., -1., -1.],
                         [-1., 1., 1., 1., 1., -1.]], dtype=torch.float64)
    old = np.array([1, 0, 1, 0])
    new = np.array([4, 1, 4, 4])
    outer = training_rewards(paid, old, new, "joint")
    paid_before, outer_before = paid.clone(), outer.clone()
    advantages, mask = settled.settled_advantages(paid, outer, old, new)
    expected_mask = torch.tensor([[False, False, True, True, True, False],
                                  [False, True, False, False, False, False],
                                  [False, False, False, False, False, False],
                                  [False, True, True, True, True, False]])
    assert torch.equal(mask, expected_mask)

    returns = torch.stack([outer[:, t:].sum(1) for t in range(outer.shape[1])], dim=1)
    all_rows = torch.arange(len(paid))
    expected_base = torch.stack([returns[row] - returns[all_rows != row].mean(0) for row in all_rows])
    source_base = settled.joint_advantages(outer)
    torch.testing.assert_close(source_base, expected_base, rtol=0., atol=1e-14)
    assert torch.equal(advantages[~mask], source_base[~mask])
    torch.testing.assert_close(advantages[mask], expected_base[mask] + 2, rtol=0., atol=1e-14)
    assert torch.equal(paid, paid_before)
    assert torch.equal(outer, outer_before)

    logp = torch.linspace(-2.1, -0.1, paid.numel(), dtype=paid.dtype).reshape(paid.shape).requires_grad_()
    logp_before = logp.detach().clone()
    baseline = bench.policy_loss(SimpleNamespace(paid=outer, logp=logp))
    uncorrected = -(logp * source_base).mean()
    adjusted, returned_mask = settled.settled_policy_loss(SimpleNamespace(paid=paid, logp=logp), outer, old, new)
    baseline_grad, = torch.autograd.grad(baseline, logp)
    uncorrected_grad, = torch.autograd.grad(uncorrected, logp)
    adjusted_grad, = torch.autograd.grad(adjusted, logp)
    assert torch.equal(uncorrected, baseline)
    assert torch.equal(uncorrected_grad, baseline_grad)
    assert torch.equal(logp, logp_before)
    assert torch.equal(returned_mask, mask)
    assert torch.equal(adjusted_grad[~mask], baseline_grad[~mask])
    torch.testing.assert_close(adjusted_grad[mask] - baseline_grad[mask], paid.new_full((int(mask.sum()),), -2 / paid.numel()),
                               rtol=0., atol=1e-14)


def test_unadjusted_gradient_matches_original_policy_loss_for_correct_old_rows():
    paid = torch.tensor([[-1., 1., -1., 1.], [1., -1., -1., -1.]], dtype=torch.float64)
    old, new = [1, 0], [3, 2]
    outer = training_rewards(paid, old, new, "joint")
    parameters = torch.tensor([.5, -.2], dtype=paid.dtype, requires_grad=True)
    features = torch.arange(paid.numel(), dtype=paid.dtype).reshape(paid.shape) / paid.numel()
    logp = torch.nn.functional.logsigmoid(parameters[0] + parameters[1] * features)
    baseline = bench.policy_loss(SimpleNamespace(paid=outer, logp=logp))
    adjusted, mask = settled.settled_policy_loss(SimpleNamespace(paid=paid, logp=logp), outer, old, new)
    expected, = torch.autograd.grad(baseline, parameters, retain_graph=True)
    actual, = torch.autograd.grad(adjusted, parameters)
    assert not mask.any()
    assert baseline.item() == adjusted.item()
    assert torch.equal(actual, expected)


def test_exhaustive_on_policy_gradient_with_memory_and_mixed_batch():
    report = enumeration()
    assert report["probability_right_max"] - report["probability_right_min"] > .25
    assert report["single"]["path_combinations"] == 32
    assert report["mixed"]["path_combinations"] == 1024
    assert report["mixed"]["combinations_by_failed_old_rows"] == {0: 256, 1: 512, 2: 256}
    for results in (report["single"], report["mixed"]):
        assert any(abs(component) > .01 for component in results["negative_joint_objective_gradient"])
        assert results["max_abs_difference_between_estimators"] < 1e-14
