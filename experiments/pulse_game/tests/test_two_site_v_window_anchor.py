from types import SimpleNamespace

import pytest
import torch

from experiments.pulse_game import two_site_v_window_anchor as anchor


def test_shadow_uses_receiver_clipped_gradients_for_every_step():
    parameter = torch.nn.Parameter(torch.tensor([1., -2., .5]))
    mirror = torch.nn.Parameter(parameter.detach().clone())
    optimizer = torch.optim.Adam([parameter], lr=.012)
    mirror_optimizer = torch.optim.Adam([mirror], lr=.012)
    for model, adam in ((parameter, optimizer), (mirror, mirror_optimizer)):
        model.grad = torch.zeros_like(model)
        adam.step()
    mirror_optimizer.state[mirror]["exp_avg_sq"].copy_(torch.tensor([.1, .02, .5]))
    native = anchor.second_moments(optimizer.state_dict())
    shadow = anchor.second_moments(mirror_optimizer.state_dict())
    state = SimpleNamespace(optimizer=optimizer, step=1)

    for raw in (torch.tensor([2., 0., 5.]), torch.tensor([0., .1, .2]), -torch.ones(3)):
        parameter.grad = raw.clone()
        torch.nn.utils.clip_grad_norm_([parameter], 2., error_if_nonfinite=True)
        mirror.grad = parameter.grad.clone()
        optimizer.step()
        mirror_optimizer.step()
        state.step += 1
        digest = anchor.advance_shadows(state, native, shadow)
        assert digest == anchor.bench.fit.state_digest({"0": mirror.grad})
        assert anchor.fork.exact(shadow, anchor.second_moments(mirror_optimizer.state_dict()))
        assert not anchor.fork.exact(shadow, native)
        assert not anchor.replay.tensor_bit_equal(parameter, mirror)

    parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    state.step += 1
    with pytest.raises(ValueError, match="Same-initialization shadow differs"):
        anchor.advance_shadows(state, shadow, native)
