from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.pulse_game import two_site_benchmark as benchmark
from experiments.pulse_game import two_site_paired_effect as paired
from experiments.pulse_game.tests.test_two_site_benchmark import data, networks


def test_bootstrap_recomputes_the_pooled_denominator_within_length_strata():
    short = np.array([[2, 1, 2, 0], [4, 2, 0, 4]])
    long = np.array([[8, 1, 4, 6], [6, 1, 6, 3]])
    exact_differences = []
    for i, j, k, m in product(range(2), repeat=4):
        observations, _, trained, reference = short[i] + short[j] + long[k] + long[m]
        exact_differences.append((trained - reference) / observations)
    strata = [np.repeat(rows[:, None, :], len(paired.METRICS), axis=1) for rows in (short, long)]
    strata[0][1, 2] = 0
    strata[1][:, 2] = 0
    strata[0][:, 5] = strata[1][:, 5] = 0

    metrics = paired.summarize_families(strata, draws=4000)
    actual = metrics["all.actual"]
    assert actual["observations"] == 20
    assert actual["trained"] == 12 / 20
    assert actual["reference"] == 13 / 20
    assert actual["difference"] == -1 / 20
    assert actual["ci95"] == [min(exact_differences), max(exact_differences)]
    assert actual["bootstrap_draws_valid"] == 4000
    sparse = metrics["misleading_conflict_return.expected"]
    assert sparse["families"] == 1 and sparse["ci95"] is None
    assert 0 < sparse["bootstrap_draws_valid"] < 4000
    empty = metrics["dual_probe.opposite_best_doors.both_sites_expected"]
    assert empty["observations"] == empty["bootstrap_draws_valid"] == 0
    assert empty["trained"] is empty["reference"] is empty["difference"] is empty["ci95"] is None


def test_endpoints_and_denominators_match_the_benchmark(monkeypatch):
    first = data()
    first["best"][1, :2] = [1, 1]
    first["best"][1, 2:] = [1, 0]
    first["visual_best"][:] = [0, 0]
    second = dict(first, scenario="paired", case_id=first["case_id"] + 2, draws=1 - first["draws"])
    dataset = SimpleNamespace(manifest_sha256="test", batches=lambda *_, **__: iter((first, second)))
    trained, reference = (networks() for _ in range(2))
    with torch.no_grad():
        trained[1].direction.bias.add_(1.)
    for controller in (trained, reference):
        for net in controller:
            net.eval().requires_grad_(False)

    # Each arm sees the same batch object and mask before advancing to the next paired batch.
    calls = []
    run_lives = benchmark.run_lives

    def record(model, head, batch, **kwargs):
        calls.append((id(model), id(batch), id(kwargs["dual_mask"])))
        return run_lives(model, head, batch, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(benchmark, "run_lives", record)
        result = paired.evaluate(dataset, "extension", trained, reference, batch_size=2, draws=100)
    assert [row[:2] for row in calls] == [(id(model), id(batch)) for batch in (first, second)
                                         for model in (trained[0], reference[0])]
    assert calls[0][2] == calls[1][2] and calls[2][2] == calls[3][2]
    assert result["bootstrap"]["families_by_life_length"] == {"4": 2}
    assert result["scenarios"] == ["mixed", "paired"]
    for arm, controller in (("trained", trained), ("reference", reference)):
        baseline = benchmark.evaluate(dataset, "extension", *controller, batch_size=2, dual_probe=True)
        for name, score in result["metrics"].items():
            parts = name.split(".")
            if parts[0] == "dual_probe":
                cell = baseline["dual_probe"]["true_map_agreement"][parts[1]]
                count = cell["snapshots"]
            else:
                cell = baseline["overall"][parts[0]]
                count = cell["visits"]
            assert score["observations"] == count
            assert score["lives"] == cell["lives"]
            assert score["families"] == cell["families"]
            assert score[arm] == pytest.approx(cell[parts[-1]])
