from unittest.mock import patch

import torch

from experiments.pulse_game import motor_binding_native as fit, motor_binding_native_audit as audit


def test_new_training_tape_is_balanced_and_reproducible():
    birth = fit.BIRTHS[0]
    _, world, order, draws = fit.sample(birth, 1)
    _, paired_world, paired_order, paired_draws = fit.sample(birth, 1)
    _, _, _, pilot_draws = fit.sample(birth, 1, pilot=True)
    _, _, old_draws = fit.sites.train_sample(birth, 1, fit.BATCH)
    assert torch.equal(world, paired_world)
    assert torch.equal(order, paired_order)
    assert torch.equal(draws, paired_draws)
    assert not torch.equal(draws, pilot_draws)
    assert not torch.equal(draws, old_draws)
    assert (order.sum(0) == 3).all()


def test_motor_step_keeps_every_other_coordinate_and_matches_physical_ledger():
    torch.set_num_threads(1)
    birth = fit.BIRTHS[0]
    motor, allow, _ = fit.initialize(birth, "motor")
    whole, _, _ = fit.initialize(birth, "whole")
    initial = fit.state_digest(motor.state_dict())
    fixed = fit.fixed_digest(motor.state_dict(), allow)
    assert initial == fit.state_digest(whole.state_dict())
    assert fit.MOTOR == fit.sites.world.SHADOW_MOTOR
    assert torch.equal(allow["weight"][fit.MOTOR], motor.mask[fit.MOTOR])
    assert not allow["weight"][:fit.MOTOR.start].any()
    assert not allow["weight"][fit.MOTOR.stop:].any()
    assert allow["bias"].nonzero().flatten().tolist() == [10, 11]

    scene, worlds, order, draws = fit.sample(birth, 1, pilot=True)
    motor_opt = fit.sites.previous.new_optimizer(motor)
    curve, routes, logits = fit.update(motor, motor_opt, scene, order, draws, allow)
    _, whole_routes, whole_logits = fit.update(whole, fit.sites.previous.new_optimizer(whole), scene, order, draws)
    assert torch.equal(routes, whole_routes) and torch.equal(logits, whole_logits)
    fit.verify_optimizer_mask(motor, motor_opt, allow)
    assert fit.state_digest(motor.state_dict()) != initial
    assert fit.fixed_digest(motor.state_dict(), allow) == fixed
    assert fit.fixed_digest(whole.state_dict(), allow) != fixed

    ledger = {name: x.unsqueeze(0) for name, x in dict(curve=curve, routes=routes, logits=logits,
                                                       worlds=worlds, draws=draws).items()}
    # Use the separate smoke episode while exercising the same audit as the formal histories.
    with patch.object(fit, "sample", return_value=(scene, worlds, order, draws)):
        assert audit.audit_update(birth, 1, ledger) == 4 * fit.BATCH


@torch.inference_mode()
def test_original_intra_weight_directly_drives_corresponding_replica_motor():
    model, allow, _ = fit.initialize(fit.BIRTHS[0], "motor")
    mother = model.start(1)
    receiver, sender = allow["weight"][:, :fit.REGION].nonzero()[0].tolist()
    shadow_receiver, shadow_sender = receiver + fit.REGION, sender + fit.REGION
    mother.h[0, sender] = mother.h[0, shadow_sender] = .125
    blank = fit.sites.world.senses(mother)
    prior, _ = model.tick(mother, blank)
    model.weight[receiver, sender] += .25
    shifted, _ = model.tick(mother, blank)
    assert (prior.h != shifted.h).nonzero().tolist() == [[0, receiver], [0, shadow_receiver]]
