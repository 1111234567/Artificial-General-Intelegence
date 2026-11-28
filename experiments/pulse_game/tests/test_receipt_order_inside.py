import torch

from experiments.pulse_game import receipt_order_inside as game, receipt_order_inside_fit as fit


def test_native_body_tastes_the_actual_payout_after_reversed_endpoint(monkeypatch):
    torch.set_num_threads(1)
    model, head, _ = fit.initialize(fit.BIRTHS[0])
    scene, order, draws, _, _, _ = fit.sample(fit.BIRTHS[0], 1, "independent_mixed")
    scene = scene.select(slice(0, 4))
    site, draws = order[0, :4], draws[0, :4]
    tick = model.tick
    seen = []

    def record(state, pulse, *args, **kwargs):
        seen.append(pulse)
        return tick(state, pulse, *args, **kwargs)

    monkeypatch.setattr(model, "tick", record)
    result = game.visit(model, head, model.start(len(scene)), head.start(len(scene)), scene, site, draws,
                        endpoint_start=2, taste_start=10, invert=True, teach=True)
    physical = torch.stack(seen[-game.world.ROUTE_TICKS:])
    e = game.world.ROUTE_PREFIX + 2
    r = game.world.ROUTE_PREFIX + 10
    assert not physical[e:e + 2, :, 8:10].any()
    assert not physical[r:r + 2, :, :8].any()
    torch.testing.assert_close(physical[e:e + 2, :, 4:7].argmax(-1),
                               result.receipt.displayed_endpoint.expand(2, -1))
    assert (result.receipt.displayed_endpoint != result.receipt.endpoint).all()
    torch.testing.assert_close(physical[r:r + 2, :, 8] - physical[r:r + 2, :, 9],
                               result.receipt.paid.expand(2, -1))
    for gradient in torch.autograd.grad(result.auxiliary, (model.weight, head.affine.weight)):
        assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient)
    assert len(result.gate) == game.world.ROUTE_TICKS
    assert result.memory.shape == (len(scene), 2)
