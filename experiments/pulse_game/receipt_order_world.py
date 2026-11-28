"""Two events on a fixed-length continuation of the original visited route."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
from torch.nn import functional as F

from . import delayed_binding_stream as stream


sites = stream.sites
DATA = sites.ROOT / "data/receipt-order-20261121"
EVIDENCE = sites.ROOT / "docs/evidence/receipt-order-20261121"
KINDS = ("together_true", "together_mixed", "independent_true", "independent_mixed", "independent_mixed_guided")
VISITS = 6
ROUTE_PREFIX = 1 + 2 + 3
WINDOW = 16
PULSE_TICKS = 2
STARTS = (0, 6, 12)
ROUTE_TICKS = ROUTE_PREFIX + WINDOW
TIMES = tuple(product(STARTS, repeat=2))


@dataclass(frozen=True)
class Receipt:
    door: torch.Tensor
    room: torch.Tensor
    endpoint: torch.Tensor
    displayed_endpoint: torch.Tensor
    paid: torch.Tensor


def starts(birth, step, kind):
    """Cross the two event clocks once per nine updates for each visit position."""
    if kind not in KINDS:
        raise ValueError(kind)
    block, slot = divmod(step - 1, len(TIMES))
    rng = np.random.default_rng([94720341, birth, block])
    independently, taste = np.asarray([TIMES[rng.permutation(len(TIMES))[slot]] for _ in range(VISITS)]).T
    endpoint = taste if kind.startswith("together") else independently
    return endpoint, taste


def episodes(birth, step, batch):
    """Pair worlds, door/query uniforms, and a fresh balanced assignment for all arms."""
    if batch % 4:
        raise ValueError("A fit batch must have a multiple of four lives")
    rng = np.random.default_rng([94720371, birth, step])
    scene = sites.make_game(rng.integers([6, 2, 2, 2, 2], size=(batch, 5)))
    order = torch.from_numpy((rng.random((VISITS, batch)).argsort(0) >= VISITS // 2).astype(np.int64))
    tape = torch.from_numpy(rng.random((VISITS, batch, 2), dtype=np.float32))
    rng = np.random.default_rng([94720381, birth, step])
    invert = torch.from_numpy(rng.random((VISITS, batch)).argsort(1) < batch // 4)
    return scene, order, tape, invert


def route_tape(state, scene, site, door, endpoint_start, taste_start, invert=False, *, window=WINDOW):
    """Construct physical inputs and the true receipt for the actually chosen door.

    Start offsets are zero-based within the window following the six route ticks.
    Inversion changes only the displayed endpoint; the taste always encodes paid.
    """
    for start in (endpoint_start, taste_start):
        if start is not None and not 0 <= start <= window - PULSE_TICKS:
            raise ValueError("Event starts must keep both pulse ticks inside the route window")
    room = door ^ scene.room_flip
    best = scene.best.gather(1, site[:, None]).squeeze(1)
    high, low = scene.goals.argmax(1), scene.goals.argmin(1)
    good = door == best
    endpoint = torch.where(good, high, low)
    displayed = torch.where(good ^ invert, high, low)
    paid = scene.goals.gather(1, endpoint[:, None]).squeeze(1)
    sense = sites.world.senses
    pulses = sense(state).repeat(ROUTE_PREFIX + window, 1, 1)
    pulses[0] = sense(state, door=door)
    pulses[1:3] = sense(state, room=room)
    if endpoint_start is not None:
        e = ROUTE_PREFIX + endpoint_start
        pulses[e:e + PULSE_TICKS] += sense(state, room=room, endpoint=displayed)
    if taste_start is not None:
        r = ROUTE_PREFIX + taste_start
        pulses[r:r + PULSE_TICKS] += sense(state, paid=paid)
    return pulses, Receipt(door, room, endpoint, displayed, paid)


def visit(model, head, state, trace, memory, scene, site, tape, endpoint_start, taste_start, invert=False, *,
          exploration=0., integrate=False, teach=False):
    """Advance the same sensory controller and body through an actual sampled route."""
    with torch.no_grad():
        ready, query, trial, x, h = stream.prepare(model, state, scene, site, tape)
    z_choice, m_choice, (key, _, gates_before) = head.run(trace, memory, x, h)
    contribution = (key[-1] * m_choice).sum(1)
    logits = head.inherited.native_gain * model.logit(trial.final) + contribution
    door, probability, logp = stream.old.port.pick(logits, tape[:, 1], exploration)
    exact = None
    if integrate:
        with torch.no_grad():
            other = sites.body.try_side(model, ready, 1 - query.side)
        alternative = (head.inherited.native_gain * model.logit(other.final) + contribution).sigmoid()
        selected = torch.where(query.side.bool(), query.probability, 1 - query.probability)
        exact = selected * probability + (1 - selected) * alternative
    with torch.no_grad():
        x_post, receipt = route_tape(trial.final, scene, site, door, endpoint_start, taste_start, invert)
        final = trial.final
        for pulse in x_post:
            final, _ = model.tick(final, pulse)
    # The inherited controller consumes sensory inputs, so no body-activity tape is needed.
    z, m, (post_keys, post_directions, post_gates) = head.run(z_choice, m_choice, x_post, None)
    auxiliary = None
    if teach:
        r = ROUTE_PREFIX + taste_start
        taste = slice(r, r + PULSE_TICKS)
        off_taste = torch.cat((gates_before, post_gates[:r], post_gates[r + PULSE_TICKS:]))
        cue = head.inherited.key(x[0, :, sites.world.ROOM_PORTS])
        target_door = 2 * door.float() - 1
        cue_loss = (1 - (key[-1] * cue).sum(-1)).mean()
        write_loss = (1 - (post_keys[taste] * cue).sum(-1)).mean()
        action_loss = (post_directions[taste] - target_door).square().mean()
        gate_loss = .5 * (F.softplus(off_taste).mean() + F.softplus(-post_gates[taste]).mean())
        auxiliary = .5 * (cue_loss + write_loss) + action_loss + gate_loss
    return final, z, m, receipt, logp, exact, auxiliary, None
