from dataclasses import fields

import torch

from experiments.pulse_game import motor_binding_activity as activity, motor_binding_port as port


def test_zero_static_readout_reproduces_query_action_and_entire_next_state():
    model = port.sites.body.RecallGraph(731).eval()
    scene, seq, tape = port.sample_body(731, 17, 8)
    with torch.no_grad():
        state = model.start(len(scene))
        head = port.MotorPort("state", port.features(state).shape[1], 731)
        next_state, _, receipt, _, probability = port.visit(model, head, state, torch.zeros(8, 2), scene,
                                                            seq[0], tape[0], integrate=True)
        ref, out, _, _ = port.sites.visit(model, state, scene, seq[0], tape[0])
        torch.testing.assert_close(probability, port.sites.probe(model, state, scene, seq[0]), atol=2e-7, rtol=0)
        for field in fields(ref):
            torch.testing.assert_close(getattr(next_state, field.name), getattr(ref, field.name), atol=0, rtol=0)
        for field in fields(receipt):
            torch.testing.assert_close(getattr(receipt, field.name), getattr(out, field.name), atol=0, rtol=0)


def test_key_and_receipt_write_receive_gradient_only_from_a_later_use():
    head = port.MotorPort("plastic", 0, 732)
    mem = torch.zeros(4, 2)
    pulse = torch.eye(2).repeat(2, 1)
    key = head.key(pulse)
    initial = head.logit(None, torch.zeros(4), key, mem)
    assert initial.count_nonzero() == 0
    actions = torch.tensor([0, 0, 1, 1])
    tastes = torch.tensor([-1., 1., 1., -1.])
    updated = head.write(mem, key, actions, tastes)
    assert head.write(mem, key, actions, tastes, off=True) is mem
    head.logit(None, torch.zeros(4), head.key(pulse.flip(1)), updated).square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
               for p in (head.value_in, head.value_out, head.key_map, head.rate))
    shared = port.MotorPort("pooled", 0, 732)
    torch.testing.assert_close(shared.key(pulse), shared.key(pulse.flip(1)), atol=0, rtol=0)


def test_without_observing_the_private_b_outcome_endogenous_ports_cannot_use_it():
    model = port.sites.body.RecallGraph(731).eval()
    game = port.sites.make_game([[2, 0, 0, 0, 1], [2, 0, 1, 0, 1]])
    with torch.no_grad():
        for kind in activity.KINDS:
            head = activity.ActivityPort(731, kind)
            st, mem = model.start(2), torch.zeros(2, 2)
            for _ in range(3):
                st, mem, receipt, _, right = activity.visit(model, head, st, mem, game, torch.ones(2, dtype=torch.long),
                                                            torch.full((2, 2), .37), hidden=True, integrate=True)
                assert receipt.paid[0] == -receipt.paid[1]
                torch.testing.assert_close(right[0], right[1], atol=0, rtol=0)
                torch.testing.assert_close(mem[0], mem[1], atol=0, rtol=0)
