import numpy as np
import pytest

from experiments.pulse_game import learning_fork_swap as swap


def test_adjacent_controls_never_overlap_and_keep_the_selected_dose():
    assert swap.windows(6, 20) == {"selected": [6, 20], "earlier": None, "later": [21, 35]}
    assert swap.windows(106, 120) == {"selected": [106, 120], "earlier": [91, 105], "later": [121, 135]}
    assert swap.windows(256, 270)["later"] is None
    assert swap.windows(16, 30)["earlier"] == [1, 15]
    with pytest.raises(ValueError):
        swap.windows(0, 14)


def test_each_receiver_has_both_block_and_tail_combinations_for_selected_window():
    cases = list(swap.cases("joint", swap.windows(6, 20)))
    assert len(cases) == 6
    for receiver in swap.paths.TAPES:
        own_cases = [case for case in cases if case.receiver == receiver]
        selected = [case for case in own_cases if case.window == "selected"]
        assert {case.block_tape for case in selected} == set(swap.paths.TAPES)
        assert all(set(case.tails) == set(swap.paths.TAPES) for case in selected)
        late, = [case for case in own_cases if case.window == "later"]
        assert late.block_tape != receiver
        assert late.tails == (receiver,)


def test_training_calls_original_update_with_absolute_step_and_tape(monkeypatch):
    observed = []

    def update(model, head, optimizer, tape, step, kind):
        observed.append((model, head, optimizer, tape, step, kind))
        return (tape, step), step / 10

    audited = []
    monkeypatch.setattr(swap.practice, "update", update)
    monkeypatch.setattr(swap, "check_training_route", lambda tape, step, raw: audited.append((tape, step, raw)))
    case = swap.Case("separate", 34701, "selected", 106, 108, 34702)
    ledger, logs = swap.train_updates(1, 2, 3, case, case.block_tape, case.lo, case.hi)
    assert observed == [(1, 2, 3, 34702, step, "separate") for step in (106, 107, 108)]
    assert ledger == [(34702, step) for step in (106, 107, 108)]
    assert audited == [(34702, step, (34702, step)) for step in (106, 107, 108)]
    np.testing.assert_allclose(logs, (10.6, 10.7, 10.8))


def test_gap_fraction_has_an_explicit_denominator_and_is_signed():
    base = dict.fromkeys(swap.METRICS, 0.9)
    donor = dict.fromkeys(swap.METRICS, 0.2)
    actual = dict.fromkeys(swap.METRICS, 0.55)
    donor["both"] = 0.875
    result = swap.contrast(actual, base, donor, floor=0.05)
    assert result["absolute_cosine"]["original_gap"] == pytest.approx(-0.7)
    assert result["absolute_cosine"]["fraction"] == pytest.approx(0.5)
    assert result["both"]["fraction"] is None
