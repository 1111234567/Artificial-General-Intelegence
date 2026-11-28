from dataclasses import fields
from unittest.mock import patch

import torch

from experiments.pulse_game import demand_recall_model, running_start_sites as sites


def test_only_the_return_receipt_contains_the_private_rule():
    # Same goals, flags and choice. B left is good in one world, right in the other.
    game = sites.make_game([[0, 0, 0, 0, 0], [0, 0, 1, 0, 0]])
    model = demand_recall_model.RecallGraph(731)
    place = torch.ones(2, dtype=torch.long)
    draws = torch.full((2, 2), 0.37)
    for hide in (False, True):
        original = model.advance
        sensory = []

        def record(state, pulse, ticks):
            sensory.extend([pulse.detach()] * ticks)
            return original(state, pulse, ticks)

        with torch.inference_mode(), patch.object(model, "advance", side_effect=record):
            initial = model.start(2)
            assert torch.equal(sites.probe(model, initial, game, place)[:1],
                               sites.probe(model, initial, game, place)[1:])
            sensory.clear()
            state, outcome, _, _ = sites.visit(model, initial, game, place, draws, hide=hide)
        assert outcome.door[0] == outcome.door[1]
        assert outcome.paid[0] == -outcome.paid[1]
        assert outcome.endpoint[0] != outcome.endpoint[1]
        tape = torch.stack(sensory)
        assert len(tape) == sites.ROUND_TICKS - sites.world.TRIAL_TICKS
        torch.testing.assert_close(tape[:-2, 0], tape[:-2, 1], rtol=0, atol=0)
        if hide:
            torch.testing.assert_close(tape[-2:, 0], tape[-2:, 1], rtol=0, atol=0)
            for field in fields(state):
                values = getattr(state, field.name)
                torch.testing.assert_close(values[0], values[1], rtol=0, atol=0)
        else:
            assert not torch.equal(tape[-2:, 0], tape[-2:, 1])


def test_panel_has_private_mapping_pairs_with_the_same_action_uniforms():
    _, _, draws = sites.panel()
    tape = draws.reshape(2, 8, 6, 2, 2, 2, 2, 4, 2)
    for axis in (3, 4):
        torch.testing.assert_close(tape.select(axis, 0), tape.select(axis, 1), atol=0, rtol=0)
    scene, order, _ = sites.train_sample(731, 114, 32)
    assert len(scene) == 32 and (order.sum(0) == 3).all()
