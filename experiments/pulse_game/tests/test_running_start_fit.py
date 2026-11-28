from unittest.mock import patch

import pytest
import torch

from experiments.pulse_game import running_start_fit as fit


@pytest.mark.parametrize("birth", fit.BIRTHS)
def test_course_waits_match_per_update(birth):
    placed, late = (fit.schedule(birth, condition) for condition in fit.CONDITIONS)
    assert placed.shape == late.shape == (512, 2)
    assert torch.equal(placed[:, 0], late[:, 0])
    assert late[:, 1].eq(2).all()
    delays = (0, 6, 24, 48)
    expected = sorted((delay, slot) for delay in delays for slot in range(3))
    for block in placed[:504].reshape(42, 12, 2):
        assert sorted(map(tuple, block.tolist())) == expected
    assert [(placed[:, 0] == delay).sum() for delay in delays] == [128] * 4


@pytest.mark.parametrize(("slot", "after"), (("pre", 0), ("between", 18), ("post", 24)))
def test_history_inserts_gap_at_physical_boundary(slot, after):
    model = fit.recall.RecallGraph(731, source="live")
    scene = fit.world.scenes(7, 3)
    tick = model.tick

    def pulses(delay):
        tape = []

        def capture(state, pulse, **kwargs):
            tape.append(pulse)
            return tick(state, pulse, **kwargs)

        with torch.no_grad(), patch.object(model, "tick", new=capture):
            fit.history(model, scene, delay, slot)
        return torch.stack(tape)

    native, delayed = pulses(0), pulses(6)
    assert len(delayed) == len(native) + 6
    assert not delayed[after:after + 6].count_nonzero()
    assert torch.equal(torch.cat((delayed[:after], delayed[after + 6:])), native)
