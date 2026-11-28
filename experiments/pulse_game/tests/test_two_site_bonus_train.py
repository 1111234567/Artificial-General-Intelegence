from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.pulse_game import two_site_bonus_train as study
from experiments.pulse_game import two_site_bonus_training_audit as audit


@dataclass
class Receipts:
    paid: torch.Tensor
    logp: torch.Tensor
    ticks_per_life: int


@pytest.mark.parametrize(("objective", "total", "odd_total", "counts", "dose"), [
    ("linear_bonus", 2.0, -0.5, {"-1": 3, "-0.5": 1, "1": 4, "1.5": 1}, {"0": 1, "0.5": 2}),
    ("joint_bonus", 1.0, -1.0, {"-1": 4, "1": 5}, {"0": 3}),
])
def test_training_ledger_records_each_fraction_and_accumulates_counts(objective, total, odd_total, counts, dose):
    paid = torch.tensor([[-1., -1., 1.], [-1., 1., 1.], [1., -1., 1.]])
    old, new = np.zeros(3, dtype=np.int64), np.ones(3, dtype=np.int64)
    ledger = study.reward.training_rewards(paid, old, new, objective)
    batch = study.batch_counts(Receipts(paid, paid, 11), ledger, old, new)
    assert batch["physical_reward_sum"] == 1
    assert batch["outer_reward_sum"] == total
    assert batch["outer_reward_counts"] == counts
    assert batch["bonus_counts"] == dose
    audit.check_counts(batch, objective)

    paid[1, 1] = -1
    ledger = study.reward.training_rewards(paid, old, new, objective)
    odd = study.batch_counts(Receipts(paid, paid, 11), ledger, old, new)
    assert odd["outer_reward_sum"] == odd_total
    audit.check_counts(odd, objective)

    aggregated = study.empty_counts()
    study.original.add_counts(aggregated, batch)
    study.original.add_counts(aggregated, odd)
    assert aggregated["outer_reward_sum"] == batch["outer_reward_sum"] + odd["outer_reward_sum"]
    assert aggregated["pair_outcomes"]["old_only"] == 2
    assert aggregated["outer_reward_counts"]["1"] == counts["1"] + 4
    audit.check_counts(aggregated, objective)


def test_midpoint_resume_and_missing_receipt_recovery(tmp_path, monkeypatch):
    study_steps, midpoint = 4, 2
    monkeypatch.setattr(study, "STEPS", study_steps)
    monkeypatch.setattr(study, "MIDPOINT", midpoint)
    monkeypatch.setattr(study, "CHECKPOINT_STEPS", {"initial.pt": 0, "step2.pt": midpoint, "final.pt": study_steps})
    budget = dict(updates=study_steps, lives=8, visits=24, body_ticks=88, lives_by_scenario={"truthful": 4, "other": 4})
    monkeypatch.setattr(study.original, "expected_budget", lambda _: budget)
    dataset = SimpleNamespace(manifest_sha256="synthetic")

    def indices(_batch):
        return np.array([0, 0]), np.array([1, 2])

    monkeypatch.setattr(study.reward, "PairPlan", lambda _: SimpleNamespace(sha256="synthetic-pairs", indices=indices))
    batches = [dict(case_id=np.array([2 * i, 2 * i + 1]), site=np.array([[0, 1, 1], [0, 0, 1]]),
                    window=4, scenario=("truthful", "other")[i % 2], i=i) for i in range(study_steps)]
    monkeypatch.setattr(study.original, "train_batches", lambda _dataset, _seed: iter(batches))

    def start(_condition):
        model, head = (torch.nn.Linear(1, 1, bias=False) for _ in range(2))
        model.requires_grad_(False)
        head.inherited = torch.nn.Identity()
        model.weight.fill_(0.)
        with torch.no_grad():
            head.weight.fill_(0.25)
        digest = study.bench.fit.state_digest
        source = dict(frozen_body_sha256=digest(model.state_dict()),
                      frozen_inherited_sha256=digest(head.inherited.state_dict()),
                      initial_head_sha256=digest(head.state_dict()))
        live = [head.weight]
        return model, head, live, torch.optim.Adam(live, lr=study.original.LR), source

    monkeypatch.setattr(study.original, "start", start)
    stop = False

    def rollout(_model, head, batch, *, exploration):
        assert exploration == study.original.EXPLORATION
        if stop and batch["i"] == midpoint:
            raise RuntimeError("stopped after midpoint")
        paid = torch.tensor([[-1., 1., -1.], [1., 1., 1.]])
        logits = head.weight * torch.arange(1., 7.).reshape(2, 3)
        return Receipts(paid, torch.nn.functional.logsigmoid(logits), 11)

    monkeypatch.setattr(study.bench, "run_lives", rollout)
    condition = study.conditions()[0]
    full = study.train(dataset, tmp_path / "full", condition)
    interrupted = tmp_path / "interrupted"
    stop = True
    with pytest.raises(RuntimeError, match="stopped after midpoint"):
        study.train(dataset, interrupted, condition)
    assert set(path.name for path in interrupted.iterdir()) == {"initial.pt", "step2.pt"}
    stop = False
    resumed = study.train(dataset, interrupted, condition)
    for key in ("training", "head_sha256", "optimizer_sha256"):
        assert resumed[key] == full[key]
    assert resumed["training"]["bonus_counts"] == {"0.5": 4, "1": 4}

    (interrupted / "run.json").unlink()
    stop = True
    assert study.train(dataset, interrupted, condition) == resumed
