from collections import Counter
import json

import numpy as np

from experiments.pulse_game.reporting import two_site_return as study


def test_physical_indices_look_forward_from_real_receipt(monkeypatch):
    site = np.array([[0, 0, 1, 0, 1], [1, 1, 1, 1, 0], [1, 0, 1, 0, 1]])
    best = np.zeros((3, 5, 2), dtype=int)
    best[:2, :, 1] = 1
    eligible = np.zeros_like(site, dtype=bool)
    eligible[:, 1] = True
    monkeypatch.setattr(study.bench, "metric_masks", lambda batch, dual: {"dual_probe": eligible.copy()})
    indices = study.physical_indices({"site": site, "best": best})
    assert indices == [(0, 1, 2, 3), (1, 3, 4, None)]
    assert json.loads(json.dumps(Counter(gap for _, gap, _, _ in indices))) == {"1": 1, "3": 1}


def test_success_counts_preserve_birth_and_start_threshold():
    def measure(score):
        return dict.fromkeys(("both", "new", "old", "all_actual", "misleading_return",
                              "actual_old_return", "actual_new_revisit"), score)

    def row(b, start, native, immediate):
        return dict(birth=b, start=measure(start), arms={"native": {"validation": measure(native)},
                                                        "immediate": {"validation": measure(immediate)}})
    rows = [row(733,.95,.99,.91), row(733,.95,.96,.95),
            row(736,.04,.05,.65), row(736,.04,.50,.03)]
    result = study.aggregate(rows, "validation")
    assert result["arms"]["immediate"]["above_half"] == 3
    assert result["arms"]["native"]["above_half"] == 2
    assert result["arms"]["immediate"]["all_orders_above_half"] == 1
    assert result["arms"]["immediate"]["newly_above_half"] == 1
    assert result["arms"]["native"]["newly_above_half"] == 0
    assert result["arms"]["immediate"]["below_start_paths"] == 2
