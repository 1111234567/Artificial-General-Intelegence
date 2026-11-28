"""Use past physical failures as a baseline for joint pair credit."""

import torch


def joint_advantages(outer):
    """Mirror the native return-to-go and leave-one-life-out baseline."""
    returns = outer.flip((1,)).cumsum(1).flip((1,))
    count = len(returns)
    if count > 1:
        returns = (returns - returns.mean(0)) * (count / (count - 1))
    return returns


def settled_advantages(paid, outer, old, new):
    """Correct a life's own advantage after its actual old decision failed."""
    advantages = joint_advantages(outer)
    rows = torch.arange(len(paid), device=paid.device)
    old = torch.as_tensor(old, dtype=torch.long, device=paid.device)
    new = torch.as_tensor(new, dtype=torch.long, device=paid.device)
    visits = torch.arange(paid.shape[1], device=paid.device)
    failed_old = paid[rows, old] < 0
    correction = failed_old[:, None] & (old[:, None] < visits) & (visits <= new[:, None])
    # Once old has failed, the pair's -2 is known before each of these actions.
    # Its score contribution has zero conditional expectation. Keep the original
    # leave-one-life-out baseline, which uses the unmodified joint return ledger.
    return torch.where(correction, advantages + 2, advantages), correction


def settled_policy_loss(run, outer, old, new):
    """Use the original rollout and joint ledger with settled-failure correction."""
    advantages, correction = settled_advantages(run.paid, outer, old, new)
    return -(run.logp * advantages).mean(), correction
