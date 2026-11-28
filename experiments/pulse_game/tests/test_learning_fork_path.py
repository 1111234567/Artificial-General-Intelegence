"""Regression tests for the replay audit and window's inclusive update bounds."""

import pytest
import torch

from experiments.pulse_game import learning_fork_path as paths
from experiments.pulse_game import learning_fork_path_probe as probe


def geometry_lanes(kind, strong, weak):
    source = probe.PRIMARY_TAPE[kind]
    other = next(tape for tape in paths.TAPES if tape != source)
    return {
        f"{kind}/{tape}": {
            str(5 * index): {"absolute_cosine": value}
            for index, value in enumerate(values)
        } for tape, values in ((source, strong), (other, weak))
    }


def test_select_first_consecutive_windows_and_inclusive_steps():
    lanes = geometry_lanes("joint", (0.99, 0.70, 0.90, 0.60, 0.69, 0.70, 0.50),
                          (0.99,) * 7)
    assert probe.select_window("joint", lanes, 20) is None
    choice = probe.select_window("joint", lanes, 30)
    assert choice["selected"]
    assert choice["checkpoint_step"] == 10
    assert (choice["lo"], choice["hi"], choice["checked_through"]) == (11, 25, 25)
    assert [row["step"] for row in choice["consecutive"]] == [15, 20, 25]


def test_window_requires_gap_and_fall_from_birth():
    lanes = geometry_lanes("separate", (0.70, 0.69, 0.60, 0.44, 0.42, 0.41),
                          (0.70, 0.95, 0.90, 0.56, 0.80, 0.80))
    assert probe.select_window("separate", lanes, 25) is None


def test_no_eligible_window_keeps_exploratory_bounds_separate():
    size = len(paths.STEPS)
    lanes = geometry_lanes("joint", (0.99,) * size, (0.99,) * size)
    choice = probe.select_window("joint", lanes, paths.STEPS[-1])
    assert not choice["selected"]
    assert choice["checkpoint_step"] is None
    assert (choice["lo"], choice["hi"]) == (None, None)
    assert (choice["exploratory"]["lo"], choice["exploratory"]["hi"]) == (1, 15)


def test_exact_audit_detects_dtype_and_scalar_changes():
    saved = {"tensor": torch.tensor([1, 2]), "scalar": 1.0}
    paths.assert_exact(saved, {"tensor": saved["tensor"].clone(), "scalar": 1.0}, "state")
    with pytest.raises(ValueError, match="state/tensor"):
        paths.assert_exact({"tensor": saved["tensor"].float(), "scalar": 1.0}, saved, "state")
    with pytest.raises(ValueError, match="state/scalar"):
        paths.assert_exact({"tensor": saved["tensor"], "scalar": 1.0 + 1e-15}, saved, "state")
