"""Keep physical receipts at each visit and book a bonus on the registered return."""

import torch

from .two_site_pair_reward import PairPlan


OBJECTIVES = ("per_visit", "linear_bonus", "joint_bonus")


def training_rewards(paid, old, new, objective):
    """Return the outer reward ledger without changing the physical receipts."""
    if objective == "per_visit":
        return paid
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown training reward objective: {objective}")

    if paid.ndim != 2 or not paid.is_floating_point():
        raise ValueError("Expected a floating-point matrix of physical visit receipts")
    rows = torch.arange(len(paid), device=paid.device)
    old = torch.as_tensor(old, dtype=torch.long, device=paid.device)
    new = torch.as_tensor(new, dtype=torch.long, device=paid.device)
    if old.shape != rows.shape or new.shape != rows.shape or not torch.all((0 <= old) & (old < new) & (new < paid.shape[1])):
        raise ValueError("Expected one ordered old/new pair per life")

    old_hit, new_hit = paid[rows, old] > 0, paid[rows, new] > 0
    if objective == "linear_bonus":
        bonus = 0.5 * (old_hit.to(paid.dtype) + new_hit.to(paid.dtype))
    else:
        bonus = (old_hit & new_hit).to(paid.dtype)
    rewards = paid.clone()
    rewards[rows, new] += bonus
    return rewards
