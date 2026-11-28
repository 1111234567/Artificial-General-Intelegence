import numpy as np
import pytest
import torch

from experiments.pulse_game import learning_fork_experience as ledger
from experiments.pulse_game import learning_fork_experience_fork as experiment


@pytest.mark.parametrize("kind", ("joint", "separate"))
def test_credit_interventions_decompose_exact_original_returns(kind):
    rng = np.random.default_rng(121)
    paid = torch.tensor(rng.choice((-1., 1.), size=(6, 48)), dtype=torch.float32)
    args = (paid, kind)
    full = experiment.credit_advantage(*args, "full", paid)
    prefix_scores = experiment.credit_advantage(*args, "prefix_scores", paid)
    terminal_scores = experiment.credit_advantage(*args, "terminal_scores", paid)
    prefix_payoff = experiment.credit_advantage(*args, "prefix_payoff", paid)
    terminal_payoff = experiment.credit_advantage(*args, "terminal_payoff", paid)

    torch.testing.assert_close(prefix_scores + terminal_scores, full, atol=0, rtol=0)
    torch.testing.assert_close(prefix_payoff + terminal_payoff, full, atol=5e-7, rtol=1e-6)
    assert prefix_scores[4:].count_nonzero() == terminal_scores[:4].count_nonzero() == 0
    assert prefix_payoff[4:].count_nonzero() == 0
    torch.testing.assert_close(terminal_payoff[0], terminal_payoff[3])
    assert experiment.credit_advantage(*args, "zero_scores", paid).count_nonzero() == 0


def test_terminal_shuffle_preserves_group_pair_distribution_and_prefix():
    rng = np.random.default_rng(151)
    paid = torch.tensor(rng.choice((-1., 1.), size=(6, 48)), dtype=torch.float32)
    batch = {key: rng.integers(0, 2, size=48).astype(bool)
             for key in ("new_conflict", "changed", "active_first")}
    shuffled = experiment.shuffle_terminal(paid, batch, 34701, 6)
    torch.testing.assert_close(shuffled, experiment.shuffle_terminal(paid, batch, 34701, 6))
    torch.testing.assert_close(shuffled[:4], paid[:4])
    assert not torch.equal(shuffled[-2:], paid[-2:])
    labels = batch["new_conflict"] + 2 * batch["changed"] + 4 * batch["active_first"]
    for group in np.unique(labels):
        original = sorted(map(tuple, paid[-2:, labels == group].T.tolist()))
        intervention = sorted(map(tuple, shuffled[-2:, labels == group].T.tolist()))
        assert original == intervention


def test_terminal_class_recovers_same_doors_under_unchanged_and_reversed_grading():
    terminal = torch.tensor([[True, True, False, False], [True, False, True, False]])
    active_first = torch.tensor([True, False, False, True])
    changed_site, other_site = ledger.role_values(terminal, active_first)
    assert changed_site.tolist() == [True, False, True, False]
    assert other_site.tolist() == [True, True, False, False]
    assert (changed_site.long() + 2 * other_site.long()).tolist() == [3, 2, 1, 0]
