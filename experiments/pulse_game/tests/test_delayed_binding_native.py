from dataclasses import fields
from unittest.mock import patch

import torch

from experiments.pulse_game import delayed_binding_native as fit
from experiments.pulse_game import delayed_binding_native_audit as audit
from experiments.pulse_game import motor_binding_native as previous


def test_paired_delays_balance_each_rank_every_four_updates():
    for birth in fit.BIRTHS:
        for start in range(1, fit.STEPS + 1, 4):
            steps = range(start, start + 4)
            variable = [fit.schedule(birth, step, "variable") for step in steps]
            fixed = [fit.schedule(birth, step, "fixed") for step in steps]
            for values, control in zip(zip(*variable), zip(*fixed), strict=True):
                assert sorted(values) == list(fit.LEVELS)
                assert sum(values) == sum(control) == 4 * fit.FIXED


@torch.inference_mode()
def test_delay_inserts_only_blank_ticks_before_receipt_and_runs_full_local_rule():
    torch.set_num_threads(1)
    model, _, _ = fit.credit.load(fit.BIRTHS[0])
    scene, _, order, draws = fit.sample(fit.BIRTHS[0], 1)
    site = order[0]
    ready = fit.sites.prepare(model, model.start(len(scene)), scene, site)
    query = fit.sites.world.select(model, ready, draws[0, :, 0], fit.EXPLORATION)
    trial = fit.sites.body.try_side(model, ready, query.side)
    action = fit.sites.world.select(model, trial.final, draws[0, :, 1], fit.EXPLORATION)
    tick = model.tick

    def record(extra):
        inputs, states = [], []

        def capture(state, pulse):
            inputs.append(pulse.clone())
            updated, feedback = tick(state, pulse)
            states.append(updated)
            return updated, feedback

        with patch.object(model, "tick", side_effect=capture):
            last, receipt = fit.physical(trial.final, scene, site, action.side, model, extra=extra)
        assert last is states[-1]
        return torch.stack(inputs), states, receipt

    original, states, outcome = record(0)
    extra = 12
    delayed, evolved, paid_later = record(extra)
    assert original.shape == (8, len(scene), fit.sites.world.PORTS)
    assert delayed.shape[0] == original.shape[0] + extra
    audit.assert_bits(original[:6], delayed[:6])
    audit.assert_bits(original[6:], delayed[6 + extra:])
    assert torch.count_nonzero(delayed[6:6 + extra]) == 0
    for field in fields(outcome):
        audit.assert_bits(getattr(outcome, field.name), getattr(paid_later, field.name))
    for field in fields(evolved[0]):
        natural = getattr(states[5], field.name)
        before = getattr(evolved[5], field.name)
        after = getattr(evolved[5 + extra], field.name)
        audit.assert_bits(natural, before)
        assert not torch.equal(before, after)
    assert audit.audit_zero_anchor(model, fit.BIRTHS[0]) == 2 * fit.BATCH * fit.VISITS


def test_zero_delay_outer_update_equal_to_native_curriculum_and_positive_replay_gradients():
    torch.set_num_threads(1)
    birth = fit.BIRTHS[0]
    model, _ = fit.initialize(birth)
    reference, _, _ = previous.initialize(birth, "whole")
    scene, _, order, draws = fit.sample(birth, 1, pilot=True)
    optimizer = fit.sites.previous.new_optimizer(model)
    expected = previous.update(reference, fit.sites.previous.new_optimizer(reference), scene, order, draws)
    anchor = fit.update(model, optimizer, scene, order, draws, (0,) * fit.VISITS)
    for key, value in zip(("curve", "routes", "logits"), expected, strict=True):
        audit.assert_bits(anchor[key], value)
    assert fit.state_digest(model.state_dict()) == fit.state_digest(reference.state_dict())

    scene, worlds, order, draws = fit.sample(birth, 1)
    delays = fit.schedule(birth, 1, "variable")
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    result = fit.update(model, optimizer, scene, order, draws, delays)
    gradients = dict(zip(before, result["gradients"].tolist(), strict=True))
    for name in ("weight", *fit.PLASTIC_PARAMETERS):
        assert gradients[name] > 0
        assert not torch.equal(before[name], model.get_parameter(name))
    ledger = dict(result, worlds=worlds, draws=draws, delays=torch.tensor(delays, dtype=torch.int8))
    assert audit.audit_update(birth, "variable", 1, {key: value[None] for key, value in ledger.items()}) == fit.BATCH * 4


def test_next_native_motor_retains_gradient_across_delayed_receipt():
    torch.set_num_threads(1)
    model, _, _ = fit.credit.load(fit.BIRTHS[0])
    index = slice(0, 4)
    scene, _, order, draws = fit.sample(fit.BIRTHS[0], 1)
    scene, site, draws = scene.select(index), order[0, index], draws[0, index]
    ready = fit.sites.prepare(model, model.start(len(scene)), scene, site)
    query = fit.sites.world.select(model, ready, draws[:, 0], fit.EXPLORATION)
    trial = fit.sites.body.try_side(model, ready, query.side)
    action = fit.sites.world.select(model, trial.final, draws[:, 1], fit.EXPLORATION)
    early = trial.final
    prior_tensors = tuple(getattr(early, item.name).requires_grad_() for item in fields(early))
    state, _ = fit.physical(early, scene, site, action.side, model, extra=12)
    prepared = fit.sites.prepare(model, state, scene, site)
    gradients = torch.autograd.grad(model.logit(prepared).sum(), prior_tensors)
    for gradient in gradients:
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) > 0
