from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments.pulse_game import two_site_benchmark as bench
from experiments.pulse_game import two_site_data as data
from experiments.pulse_game.two_site_pair_reward import PairPlan, audit, training_rewards
from .test_two_site_benchmark import networks


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("two-site-pair-credit") / "tiny"
    data.build(root, profile="tiny")
    return data.Dataset(root)


def test_one_native_pair_per_life_with_the_same_indices_across_all_matched_cases(dataset):
    plan = PairPlan(dataset)
    expected = {}
    for batch in dataset.batches("train", 17, scenarios="reversal_truthful"):
        for family, site, best in zip(batch["family_id"], batch["site"], batch["best"], strict=True):
            target = np.flatnonzero(best[0] != best[-1]).item()
            local = np.flatnonzero(site == target)
            receipt = next(t for t in local if best[t, target] != best[0, target])
            old = np.flatnonzero((site != target) & (np.arange(len(site)) > receipt))[0]
            new = local[local > old][0]
            assert expected.setdefault(family, (old, new)) == (old, new)

    counts = Counter()
    for batch in dataset.batches("train", 19, shuffle_seed=203):
        original = {key: value.copy() for key, value in batch.items() if isinstance(value, np.ndarray)}
        old, new = plan.indices(batch)
        assert old.dtype == new.dtype == np.int64
        for field, values in original.items():
            np.testing.assert_array_equal(batch[field], values)
        for family, left, right in zip(batch["family_id"], old, new, strict=True):
            assert expected[family] == (left, right)
            counts[family] += 1
    assert counts == dict.fromkeys(expected, 16)


def test_plan_rejects_held_out_cases_and_edited_train_routes(dataset):
    plan = PairPlan(dataset)
    train = next(dataset.batches("train", 3))
    for split in ("validation", "extension"):
        held_out = next(dataset.batches(split, 3))
        with pytest.raises(ValueError, match="native training case"):
            plan.indices(dict(held_out, family_id=train["family_id"], scenario=train["scenario"]))
    with pytest.raises(ValueError, match="original training itinerary"):
        plan.indices(dict(train, site=1 - train["site"]))


def test_audit_keeps_all_map_relationships_and_checks_the_held_out_partitions(dataset):
    report = audit(dataset)
    assert all(report["checks"].values())
    assert report["pair_plan_sha256"] == PairPlan(dataset).sha256
    assert report["training"]["lives"] == report["training"]["pairs"] == dataset.manifest["splits"]["train"]["lives"]
    for panel in report["training"]["scenarios"].values():
        half = panel["lives"] // 2
        assert panel["pair_door_relationship"] == {"same": half, "different": half}
        assert sum(panel["old_to_new_visits"].values()) == panel["lives"]
    for split, partition in report["held_out"].items():
        assert partition == {"lives_checked": dataset.manifest["splits"][split]["lives"], "pairs": 0}


def test_reward_ledgers_use_only_each_lifes_two_sampled_payments_at_the_new_visit():
    paid = torch.tensor([[-1., 1., -1., 1.], [1., 1., -1., 1.], [-1., 1., -1., 1.], [-1., -1., 1., -1.]])
    old, new = np.array([1, 0, 2, 0]), np.array([3, 2, 3, 1])
    snapshot = paid.clone()
    delayed = torch.tensor([[-1., 0., -1., 2.], [0., 1., 0., 1.], [-1., 1., 0., 0.], [0., -2., 1., -1.]])
    joint = torch.tensor([[-1., 0., -1., 2.], [0., 1., -2., 1.], [-1., 1., 0., -2.], [0., -2., 1., -1.]])
    assert training_rewards(paid, old, new, "per_visit") is paid
    torch.testing.assert_close(training_rewards(paid, old, new, "delayed_sum"), delayed, rtol=0, atol=0)
    torch.testing.assert_close(training_rewards(paid, old, new, "joint"), joint, rtol=0, atol=0)
    assert torch.equal(paid, snapshot)
    with pytest.raises(ValueError, match="ordered old/new pair"):
        training_rewards(paid, new, old, "joint")


def test_per_visit_reuses_exact_native_loss_and_parameter_gradients(dataset):
    batch = next(dataset.batches("train", 3, scenarios="reversal_stale"))
    old, new = PairPlan(dataset).indices(batch)
    model, head = networks()
    run = bench.run_lives(model, head, batch, exploration=.12)
    native = bench.policy_loss(run)
    per_visit = bench.policy_loss(replace(run, paid=training_rewards(run.paid, old, new, "per_visit")))
    parameters = [parameter for parameter in head.parameters() if parameter.requires_grad]
    reference = torch.autograd.grad(native, parameters, retain_graph=True, allow_unused=True)
    observed = torch.autograd.grad(per_visit, parameters, allow_unused=True)
    assert torch.equal(native, per_visit)
    assert any(gradient is not None and gradient.any() for gradient in reference)
    for actual, expected in zip(observed, reference, strict=True):
        assert actual is None if expected is None else torch.equal(actual, expected)
