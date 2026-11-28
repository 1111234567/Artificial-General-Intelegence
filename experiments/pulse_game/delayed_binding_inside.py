"""Read delayed write signals directly from the original body, without another recurrence."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from . import delayed_binding_stream as stream
from .fork_lesson_whatif import probability as right_probability


sites = stream.sites
KINDS = ("readout", "body")
DIAGNOSTICS = ("read_key", "receipt_key", "receipt_door_hit", "receipt_door_projection",
               "idle_gate", "receipt_gate", "idle_write_strength", "receipt_write_strength")


class Head(nn.Module):
    def __init__(self, birth, width, inherited):
        super().__init__()
        self.inherited = inherited.eval().requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(94714609 + birth)
            self.affine = nn.Linear(width, 4)
            with torch.no_grad():
                self.affine.bias[3] = -4.

    def start(self, count):
        return self.affine.weight.new_zeros(count, 2)

    def run(self, memory, x, h, *, off=False):
        raw = self.affine(h)
        key = F.normalize(raw[..., :2], dim=-1, eps=1e-5)
        door = raw[..., 2].tanh()
        gate = raw[..., 3]
        strength = self.inherited.rate.sigmoid() * gate.sigmoid()
        # Only the value transform sees raw signed taste. Its estimated door comes from current h.
        taste = x[..., 8] - x[..., 9]
        event = torch.stack((door, taste), -1)
        value = torch.tanh(F.linear(event, self.inherited.value_in, self.inherited.value_bias))
        value = value @ self.inherited.value_out
        updated = memory if off else stream.compose_writes(memory, key, strength, value)
        return updated, key, door, gate, strength


class Visit(NamedTuple):
    state: object
    memory: torch.Tensor
    receipt: object
    query: object
    action_logit: torch.Tensor
    probability: torch.Tensor
    logp: torch.Tensor
    integrated: torch.Tensor | None
    auxiliary: torch.Tensor | None
    diagnostic: torch.Tensor


def visit(model, head, state, memory, scene, site, draws, lag, *, exploration=0., mode="natural",
          integrate=False, teach=False):
    ready, query, trial, x, h = stream.prepare(model, state, scene, site, draws)
    off = mode == "off"
    m_choice, read_key, _, pre_gate, pre_strength = head.run(memory, x, h, off=off)
    logits = head.inherited.native_gain * model.logit(trial.final) + (read_key[-1] * m_choice).sum(1)
    door, probability, logp = stream.old.port.pick(logits, draws[:, 1], exploration)
    exact = None
    if integrate:
        alternative = sites.body.try_side(model, ready, 1 - query.side)
        other_h = torch.cat((h[:-sites.world.TRIAL_TICKS], alternative.activities))
        other_m, other_key, *_ = head.run(memory, x, other_h, off=off)
        alt_logit = head.inherited.native_gain * model.logit(alternative.final) + (other_key[-1] * other_m).sum(1)
        alt_probability = right_probability(alt_logit, exploration)
        weight = torch.where(query.side.bool(), query.probability, 1 - query.probability)
        exact = weight * probability + (1 - weight) * alt_probability
    final, x_post, h_post, receipt = stream.route(model, trial.final, scene, site, door, lag, mode == "hidden")
    updated, last_key, last_door, post_gate, post_strength = head.run(m_choice, x_post, h_post, off=off)

    # Physical cue, action, and receipt targets are observed outside the deployed update.
    target_key = head.inherited.key(x[0, :, sites.world.ROOM_PORTS])
    target_door = door.float() * 2 - 1
    idle_gate = torch.cat((pre_gate, post_gate[:-2]))
    read_match = (read_key[-1] * target_key).sum(-1)
    write_match = (last_key[-2:] * target_key).sum(-1)
    auxiliary = None
    if teach:
        cue_loss = (1 - read_match).mean()
        write_loss = (1 - write_match).mean()
        door_loss = (last_door[-2:] - target_door).square().mean()
        gate_loss = .5 * (F.softplus(idle_gate).mean() + F.softplus(-post_gate[-2:]).mean())
        auxiliary = .5 * (cue_loss + write_loss) + door_loss + gate_loss
    with torch.no_grad():
        idle_strength = torch.cat((pre_strength, post_strength[:-2]))
        diagnostic = torch.column_stack((
            read_match, write_match.mean(0), (last_door[-2:].sign() == target_door).float().mean(0),
            (last_door[-2:] * target_door).mean(0), idle_gate.sigmoid().mean(0),
            post_gate[-2:].sigmoid().mean(0), idle_strength.mean(0), post_strength[-2:].mean(0),
        ))
    return Visit(final, updated, receipt, query, logits, probability, query.loglikelihood + logp,
                 exact, auxiliary, diagnostic)
