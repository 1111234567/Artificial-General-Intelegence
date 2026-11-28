"""Use the inherited native graph and affine write readout on split physical receipts."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from . import delayed_binding_inside as inside
from . import receipt_order_world as world


stream, sites = inside.stream, inside.sites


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
    gate: torch.Tensor


def visit(model, head, state, memory, scene, site, draws, endpoint_start, taste_start, invert,
          *, exploration=0., integrate=False, teach=False):
    ready, query, trial, x, h = stream.prepare(model, state, scene, site, draws)
    chosen_memory, key, _, pre_gate, _ = head.run(memory, x, h)
    logits = head.inherited.native_gain * model.logit(trial.final) + (key[-1] * chosen_memory).sum(1)
    door, probability, logp = stream.old.port.pick(logits, draws[:, 1], exploration)
    exact = None
    if integrate:
        other = sites.body.try_side(model, ready, 1 - query.side)
        other_h = torch.cat((h[:-sites.world.TRIAL_TICKS], other.activities))
        other_m, other_key, *_ = head.run(memory, x, other_h)
        alt_logit = head.inherited.native_gain * model.logit(other.final) + (other_key[-1] * other_m).sum(1)
        alt_probability = inside.right_probability(alt_logit, exploration)
        weight = torch.where(query.side.bool(), query.probability, 1 - query.probability)
        exact = weight * probability + (1 - weight) * alt_probability

    pulses, receipt = world.route_tape(trial.final, scene, site, door, endpoint_start, taste_start, invert)
    # A receipt indication is a physical port pattern. The native state and write rule see only the pulses.
    state = trial.final
    activities = []
    for pulse in pulses:
        state, _ = model.tick(state, pulse)
        activities.append(state.h)
    after, write_key, estimated_door, post_gate, _ = head.run(chosen_memory, pulses, torch.stack(activities))

    target_key = head.inherited.key(x[0, :, sites.world.ROOM_PORTS])
    target_door = 2 * door.float() - 1
    taste = (pulses[..., 8] - pulses[..., 9]).ne(0)
    read_key_dot = (key[-1] * target_key).sum(-1)
    write_key_dot = (write_key * target_key).sum(-1)
    auxiliary = None
    if teach:
        cue_loss = (1 - read_key_dot).mean()
        write_loss = (1 - write_key_dot[taste]).mean()
        door_error = (estimated_door - target_door).square()
        door_loss = door_error[taste].mean()
        idle_gate = torch.cat((F.softplus(pre_gate).flatten(), F.softplus(post_gate)[~taste]))
        gate_loss = .5 * (idle_gate.mean() + F.softplus(-post_gate[taste]).mean())
        auxiliary = .5 * (cue_loss + write_loss) + door_loss + gate_loss
    with torch.no_grad():
        has_taste = taste.sum(0).clamp_min(1)
        door_hit = estimated_door.sign() == target_door
        diagnostic = torch.column_stack((read_key_dot, (write_key_dot * taste).sum(0) / has_taste,
                                         (door_hit * taste).sum(0) / has_taste,
                                         pre_gate.sigmoid().mean(0)))
    return Visit(state, after, receipt, query, logits, probability, query.loglikelihood + logp,
                 exact, auxiliary, diagnostic, post_gate.detach().sigmoid())
