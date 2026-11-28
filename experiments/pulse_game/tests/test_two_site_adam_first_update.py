import math

import pytest
import torch

from experiments.pulse_game import two_site_adam_first_update as first


def test_cpu_adam_recurrence_and_optimizer_parity_for_mixed_moments():
    parameter = torch.nn.Parameter(torch.tensor([.3, -.2, 0.]))
    optimizer = torch.optim.Adam([parameter], lr=.012)
    m = torch.tensor([.015, -.003, .0002])
    v = torch.tensor([.0005, .0012, 0.])
    step = torch.tensor(192.)
    optimizer.state[parameter] = dict(exp_avg=torch.zeros_like(m), exp_avg_sq=torch.zeros_like(v), step=step)
    state = optimizer.state_dict()
    weights = [parameter.detach().clone()]
    gradient = torch.tensor([-.02, .04, .00001])
    options = optimizer.param_groups[0]
    parity = {"parameter": 0}
    updated, delta = first.verified_update(weights, [gradient], [dict(exp_avg=m)], [dict(exp_avg_sq=v)],
                                          state, options, ["parameter"], parity)

    m_after = .9 * m.double() + .1 * gradient.double()
    v_after = .999 * v.double() + .001 * gradient.double().square()
    expected = -.012 * (m_after / (1 - .9 ** 193)) / ((v_after / (1 - .999 ** 193)).sqrt() + 1e-8)
    torch.testing.assert_close(updated[0], (weights[0].double() + expected).float(), rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(delta, expected, rtol=1e-6, atol=2e-8)
    assert parity == {"parameter": 1}
    assert optimizer.state[parameter]["step"].item() == 192
    assert torch.equal(parameter.detach(), weights[0])


def test_update_geometry_keeps_direction_and_length_separate():
    before = torch.tensor([1., 0.], dtype=torch.float64)
    after = torch.tensor([0., -2.], dtype=torch.float64)
    geometry = first.update_geometry(before, after)
    assert geometry == pytest.approx(dict(angle_degrees=90., length_ratio=2., difference_l2=math.sqrt(5.)))
