from collections import Counter
import json

import numpy as np
import pytest

from experiments.pulse_game import two_site_data as data
from experiments.pulse_game.two_site_env import TwoSiteEnv
from experiments.pulse_game.two_site_return_schedule import ReturnSchedule, audit


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("two-site-return") / "tiny"
    data.build(root, profile="tiny")
    return data.Dataset(root)


def changed_example(dataset, schedule):
    for batch in dataset.batches("train", 25, shuffle_seed=299, scenarios="reversal_stale"):
        edited = schedule.apply(batch)
        changed = np.flatnonzero(np.any(batch["site"] != edited["site"], axis=1))
        if len(changed):
            return batch, edited, int(changed[0])
    pytest.fail("Tiny corpus contains no route to move forward")


def test_one_earliest_return_swap_per_family_across_a_shuffled_training_epoch(dataset):
    schedule = ReturnSchedule(dataset)
    original = {}
    for batch in dataset.batches("train", 17, scenarios="reversal_truthful"):
        for family, site, best in zip(batch["family_id"], batch["site"], batch["best"], strict=True):
            flip_tick, target = np.argwhere(best[1:] != best[:-1])[0]
            target_visits = np.flatnonzero(site == target)
            receipt = target_visits[target_visits > flip_tick][0]
            other = np.flatnonzero(site != target)
            source = other[other > receipt][0]
            route = site.copy()
            route[[receipt + 1, source]] = site[[source, receipt + 1]]
            original[family] = route

    seen = Counter()
    changed = Counter()
    for batch in dataset.batches("train", 31, shuffle_seed=202, scenarios=None):
        site = batch["site"].copy()
        edited = schedule.apply(batch)
        np.testing.assert_array_equal(batch["site"], site)
        for field, values in batch.items():
            if field != "site":
                assert edited[field] is values
        for family, before, after in zip(batch["family_id"], site, edited["site"], strict=True):
            np.testing.assert_array_equal(after, original[family])
            seen[family] += 1
            changed[np.count_nonzero(before != after)] += 1

    assert len(seen) == dataset.manifest["splits"]["train"]["families"]
    assert set(seen.values()) == {16}
    assert set(changed) == {0, 2}


def test_actual_receipts_and_uniform_draws_agree_through_first_changed_receipt(dataset):
    batch, edited, row = changed_example(dataset, ReturnSchedule(dataset))
    receipt = int(np.flatnonzero(batch["site"][row] != edited["site"][row])[0]) - 1
    native_env, edited_env = TwoSiteEnv(batch, row), TwoSiteEnv(edited, row)
    np.testing.assert_array_equal(native_env.reset(), edited_env.reset())
    for visit in range(receipt + 1):
        assert native_env.sample_query(0.36) == edited_env.sample_query(0.36)
        original, adjusted = native_env.step_probability(0.64), edited_env.step_probability(0.64)
        np.testing.assert_array_equal(original.feedback, adjusted.feedback)
        assert original.reward == adjusted.reward
        assert np.array_equal(original.next_prompt, adjusted.next_prompt) == (visit < receipt)


def test_held_out_cases_are_excluded_even_if_their_family_key_matches(dataset):
    schedule = ReturnSchedule(dataset)
    train, _, row = changed_example(dataset, schedule)
    for split in ("validation", "extension"):
        batch = next(dataset.batches(split, 6))
        assert schedule.apply(batch) is batch
        same_family = {**batch, "family_id": np.full_like(batch["family_id"], train["family_id"][row])}
        assert schedule.apply(same_family) is same_family


def test_tiny_audit_preserves_budget_and_excludes_split_collisions(dataset):
    report = audit(dataset)
    json.dumps(report, allow_nan=False)
    assert report["status"] == "passed"
    assert report["source_manifest_sha256"] == dataset.manifest_sha256
    assert all(report["checks"].values())
    train = report["training"]
    assert train["edited_lives"] == 16 * train["edited_families"]
    assert train["decisions"] == 12 * dataset.manifest["splits"]["train"]["lives"]
    for result in train["scenarios"].values():
        assert result["budget_before"] == result["budget_after"]
        assert result["return_delay_visits_after"] == {1: result["budget_after"]["lives"]}
    for intersections in report["overlap"]["between_split_intersections"].values():
        assert all(count == 0 for count in intersections.values())
