import torch

from experiments.pulse_game import delayed_binding_inside as game
from experiments.pulse_game import delayed_binding_inside_fit as fit
from experiments.pulse_game.delayed_binding_native_audit import assert_bits


def test_head_reads_current_activity_and_only_taste_affects_writes_directly():
    model, head, _ = fit.initialize(fit.BIRTHS[0], "readout")
    assert head.affine.weight.shape == (4, model.width)
    assert sum(p.numel() for p in head.parameters() if p.requires_grad) == 164
    rng = torch.Generator().manual_seed(94714615)
    h = torch.randn((6, 3, model.width), generator=rng)
    x = torch.zeros(6, 3, game.sites.world.PORTS)
    other = x.clone()
    other[..., :8] = torch.randn(other[..., :8].shape, generator=rng)
    m = head.start(3)
    baseline = head.run(m, x, h)
    other_sense = head.run(m, other, h)
    for a, b in zip(baseline, other_sense, strict=True):
        assert_bits(a, b)
    other[-1, :, 8] = 1.
    taste = head.run(m, other, h)
    assert not torch.equal(taste[0], baseline[0])
    for a, b in zip(baseline[1:], taste[1:], strict=True):
        assert_bits(a, b)


def test_body_continuation_differentiates_real_native_query_and_retains_the_same_forward():
    torch.set_num_threads(1)
    birth = fit.BIRTHS[0]
    scene, order, tape, lags = fit.sample(birth, 1, pilot=True)
    index = slice(0, 4)
    scene, site, tape = scene.select(index), order[0, index], tape[0, index]
    outputs = {}
    for kind in game.KINDS:
        model, head, _ = fit.initialize(birth, kind)
        outputs[kind] = game.visit(model, head, model.start(len(scene)), head.start(len(scene)), scene,
                                   site, tape, lags[0], exploration=fit.EXPLORATION, teach=True)
        query = outputs[kind].query.loglikelihood
        assert query.requires_grad == (kind == "body")
        if kind == "body":
            gradient = torch.autograd.grad(query.sum(), model.weight)[0]
            assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0
    for field in ("action_logit", "probability", "logp", "memory", "auxiliary"):
        assert_bits(getattr(outputs["readout"], field), getattr(outputs["body"], field))
