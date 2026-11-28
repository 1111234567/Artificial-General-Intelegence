"""Verify that the single local read has a causal and clock-matched boundary."""

from dataclasses import fields
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from experiments.pulse_game import demand_recall_model as recall
from experiments.pulse_game import double_visit_world as world


BIRTH = 731
N = world.REGION


def assert_same_state(actual, expected):
    for field in fields(world.State):
        assert torch.equal(getattr(actual, field.name), getattr(expected, field.name)), field.name


def assert_same_trial(actual, expected):
    assert len(actual.states) == len(expected.states) == world.TRIAL_TICKS
    for left, right in zip(actual.states, expected.states, strict=True):
        assert_same_state(left, right)
    for name in ("pulse", "returns", "forecast", "mid", "endpoint_logits"):
        assert torch.equal(getattr(actual, name), getattr(expected, name)), name


def paired_episode():
    panel, _, _ = world.panel()
    pairs = world.first_observation_pairs(panel)
    odd = pairs[world.heldout_map(panel)[pairs[:, 0]]]
    episode = panel[odd[::12].flatten()]
    query = (episode.door_rooms[:, 0] != episode.inspected_rooms[:, 0]).long()
    swap = torch.arange(len(episode)) ^ 1
    assert torch.equal(query, query[swap])
    return episode, query, swap


@pytest.mark.parametrize("source", recall.SOURCES)
@torch.no_grad()
def test_identical_birth_interface_preserves_the_native_episode(source):
    torch.set_num_threads(1)
    native = world.DoubleVisitGraph(BIRTH)
    body = recall.RecallGraph(BIRTH, source)
    expected_birth = native.weight[:, :N] * native.mask[:N, :N]
    native.weight.add_(0.125)
    assert body.inherit(native) is body
    assert torch.equal(body.birth_matrix, expected_birth)
    assert body.state_dict().keys() - native.state_dict().keys() == recall.READER_STATE_KEYS
    assert sum(parameter.numel() for parameter in body.parameters()) == 3883

    episode, side, _ = paired_episode()
    ready = world.prepare(body, episode)
    assert_same_state(ready, world.prepare(native, episode))
    before = {field.name: getattr(ready, field.name).clone() for field in fields(world.State)}
    trial = recall.try_side(body, ready, side)
    assert not trial.read.current.any()
    assert_same_trial(trial, world.try_side(native, ready, side))
    for name, expected in before.items():
        assert torch.equal(getattr(ready, name), expected)


@torch.no_grad()
def test_interventions_only_replace_the_declared_input_to_one_primary_tick():
    torch.set_num_threads(1)
    body = recall.RecallGraph(BIRTH)
    body.recall_output.copy_(torch.eye(N))
    body.recall_gate[0, 0] = 1.
    episode, query, swap = paired_episode()
    ready = world.prepare(body, episode)
    natural = recall.try_side(body, ready, query)
    opposite = recall.try_side(body, ready, 1 - query)
    start = natural.states[recall.READ_TICK - 2]
    assert torch.equal(natural.read.matrix, start.fast[:, :N, :N])
    expected_address = F.linear(start.h[:, :N], body.recall_address).tanh()
    assert torch.equal(natural.read.address, expected_address)
    assert torch.equal(natural.read.gate, start.h[:, :1].sigmoid())
    assert not torch.equal(natural.read.address, opposite.read.address)
    assert not torch.equal(natural.read.matrix, natural.read.matrix[swap])

    with patch.object(body, "tick", wraps=body.tick) as ticks:
        donor = recall.try_side(body, ready, query, mode="donor", donor_fast=natural.read.matrix[swap])
    assert len(ticks.call_args_list) == world.TRIAL_TICKS
    assert all(not call.args[1].any() for call in ticks.call_args_list)
    replaced = [i + 1 for i, call in enumerate(ticks.call_args_list) if "feedback_override" in call.kwargs]
    assert replaced == [recall.READ_TICK]
    assert_same_state(ticks.call_args_list[recall.READ_TICK - 1].args[0], start)
    assert torch.equal(donor.read.address, natural.read.address)
    assert torch.equal(donor.read.gate, natural.read.gate)
    expected_response = torch.bmm(natural.read.matrix[swap], expected_address.unsqueeze(2)).squeeze(2)
    assert torch.equal(donor.read.response, expected_response)
    assert torch.equal(donor.read.current, expected_response * donor.read.gate)
    assert torch.equal(donor.returns[:recall.READ_TICK], natural.returns[:recall.READ_TICK])
    assert not torch.equal(donor.read.current, natural.read.current)
    donor_tick, natural_tick = donor.states[recall.READ_TICK - 1], natural.states[recall.READ_TICK - 1]
    assert torch.equal(donor_tick.fast[:, :N, :N], natural_tick.fast[:, :N, :N])
    assert torch.equal(donor_tick.h[:, N:], natural_tick.h[:, N:])
    assert torch.equal(donor_tick.trace, natural_tick.trace)

    wrong = recall.try_side(body, ready, query, mode="wrong_address", address_override=opposite.read.address)
    assert torch.equal(wrong.read.matrix, natural.read.matrix)
    assert torch.equal(wrong.read.gate, natural.read.gate)
    assert torch.equal(wrong.read.address, opposite.read.address)
    assert not torch.equal(wrong.read.current, natural.read.current)
    override = recall.try_side(body, ready, query, mode="current", current_override=donor.read.current)
    assert torch.equal(override.read.matrix, natural.read.matrix)
    assert torch.equal(override.read.address, natural.read.address)
    assert_same_trial(override, donor)

    feedback_free_read = recall.try_side(body, ready, query, mode="off")
    assert not feedback_free_read.read.current.any()
    assert_same_trial(feedback_free_read, world.try_side(body, ready, query))
    assert_same_trial(recall.try_side(body, ready, query, mode="self"), natural)
    assert_same_trial(recall.try_side(body, ready, query, mode="donor", donor_fast=natural.read.matrix), natural)
    assert_same_trial(recall.try_side(body, ready, query, mode="current", current_override=natural.read.current), natural)

    draws = torch.linspace(0., 1., len(episode))
    choice = world.select(body, donor.final, draws, exploration=0.)
    outcome = world.settle(body, donor.final, episode, choice)
    truth = world.oracle(episode)
    for label, routes in zip((outcome.room, outcome.endpoint, outcome.paid),
                             (truth.rooms, truth.endpoints, truth.payoffs), strict=True):
        assert torch.equal(label, routes.gather(1, choice.side[:, None]).flatten())


def test_static_and_disabled_read_keep_their_matched_gradient_interfaces():
    torch.set_num_threads(1)
    live = recall.RecallGraph(BIRTH, "live")
    static = recall.RecallGraph(BIRTH, "static")
    disabled = recall.RecallGraph(BIRTH, "none")
    with torch.no_grad():
        live.recall_output.copy_(torch.eye(N))
        static.load_state_dict(live.state_dict(), strict=True)
        disabled.load_state_dict(live.state_dict(), strict=True)
    episode, side, _ = paired_episode()
    ready = world.prepare(live, episode)
    natural_live = recall.try_side(live, ready, side)
    natural_static = recall.try_side(static, ready, side)
    natural_disabled = recall.try_side(disabled, ready, side)
    assert torch.equal(natural_live.read.address, natural_static.read.address)
    assert torch.equal(natural_live.read.gate, natural_static.read.gate)
    assert torch.equal(natural_static.read.matrix, static.birth_matrix.expand(len(side), -1, -1))
    assert not torch.equal(natural_live.read.matrix, natural_static.read.matrix)
    assert_same_trial(natural_disabled, world.try_side(disabled, ready, side))
    for body, trial in ((live, natural_live), (static, natural_static), (disabled, natural_disabled)):
        parameters = tuple(getattr(body, name) for name in sorted(recall.READER_STATE_KEYS - {"birth_matrix"}))
        gradients = torch.autograd.grad(trial.forecast.sum(), parameters, retain_graph=True)
        assert all(bool(gradient.any()) == (body is not disabled) for gradient in gradients)
