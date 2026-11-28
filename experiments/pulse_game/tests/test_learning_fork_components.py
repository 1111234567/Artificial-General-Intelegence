import pytest

from experiments.pulse_game import learning_fork_components as components


def test_cell_routes_coherent_groups_at_the_same_absolute_step(monkeypatch):
    called = []

    def episode(tape, step):
        called.append((tape, step))
        return tuple((tape, i) for i in range(7))

    monkeypatch.setattr(components.practice, "episode", episode)
    case = components.Case("separate", 34702, 106, 120, 34701, 34702, (0, 1, 0))
    assert case.name == "separate-34702-010"
    assert not case.diagonal
    assert components.component_episode(case.tapes, case.receiver, 106) == (
        (34701, 0), (34701, 1), (34701, 2), (34701, 3), (34702, 4), (34701, 5), (34701, 6),
    )
    assert set(called) == {(34701, 106), (34702, 106)}
    assert len(called) == 2


def test_update_binding_executes_the_original_code_without_replacing_global_episode():
    original = components.practice.update
    observed = []

    def episode(tape, step):
        observed.append((tape, step))
        raise LookupError("bound episode consumed")

    update = components.bound_update(episode)
    assert update.__code__ is original.__code__
    assert original.__globals__["episode"] is components.practice.episode
    with pytest.raises(LookupError, match="bound episode consumed"):
        update(None, None, None, 34701, 20, "joint")
    assert observed == [(34701, 20)]


def test_factorial_uses_high_minus_low_and_unscaled_interactions():
    responses = {(w, d, t): 100 + 3*w + 5*d - 2*t + 7*w*d + 10*w*t - 4*d*t + 8*w*d*t
                 for w, d, t in components.CELLS}
    result = components.factorial(responses)
    assert result["world"] == {
        "average": 13.5,
        "conditional": {"uniforms=0,timing=0": 3, "uniforms=0,timing=1": 13,
                        "uniforms=1,timing=0": 10, "uniforms=1,timing=1": 28},
    }
    assert result["world*uniforms"] == {"average": 11, "conditional": {"timing=0": 7, "timing=1": 15}}
    assert result["world*uniforms*timing"] == {"average": 8, "conditional": {"all": 8}}
    responses.pop((1, 1, 1))
    with pytest.raises(ValueError, match="All eight"):
        components.factorial(responses)
