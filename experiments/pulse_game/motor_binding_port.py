"""Frozen original body with a sensory-conditioned motor reader or two plastic motor coefficients."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import running_start_sites as sites
from . import running_start_credit as parent
from .fork_lesson_whatif import pick


DATA = sites.ROOT / "data/motor-binding-20261121"
EVIDENCE = sites.ROOT / "docs/evidence/motor-binding-20261121"
KINDS = ("state", "plastic", "pooled")
PLAN = EVIDENCE / "port-plan.md"


def features(state):
    return torch.cat([F.normalize(x.flatten(1), dim=1) for x in (state.h, state.trace, state.fast, state.candidate)], dim=1)


class MotorPort(nn.Module):
    def __init__(self, kind, width, birth):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        rng = torch.Generator().manual_seed(6127943 + birth)
        self.key_map = nn.Parameter(torch.randn(2, 2, generator=rng) * 0.4)
        self.native_gain = nn.Parameter(torch.ones(()))
        if kind == "state":
            self.reader = nn.Parameter(torch.zeros(2, width))
            self.bias = nn.Parameter(torch.zeros(2))
        else:
            self.value_in = nn.Parameter(torch.randn(6, 2, generator=rng) * .4)
            self.value_bias = nn.Parameter(torch.randn(6, generator=rng) * .2)
            self.value_out = nn.Parameter(torch.randn(6, generator=rng) * .2)
            self.rate = nn.Parameter(torch.zeros(()))

    def key(self, sensory_mark):
        pulse = sensory_mark
        if self.kind == "pooled":
            pulse = torch.full_like(sensory_mark, .5)
        return F.normalize(pulse @ self.key_map, dim=1)

    def logit(self, state, native, key, memory):
        if self.kind == "state":
            memory = F.linear(features(state), self.reader, self.bias)
        return self.native_gain * native + (key * memory).sum(1)

    def write(self, memory, key, physical_door, taste, *, off=False):
        if self.kind == "state" or off:
            return memory
        event = torch.stack((2 * physical_door.float() - 1, taste), dim=1)
        value = torch.tanh(F.linear(event, self.value_in, self.value_bias)) @ self.value_out
        error = value - (key * memory).sum(1)
        return memory + self.rate.sigmoid() * key * error[:, None]


def marker(state, game, site):
    return sites.world.senses(state, room=site ^ game.site_flip)[:, sites.world.ROOM_PORTS]


def sample_body(birth, step, count):
    rng = np.random.default_rng([77109123, birth, step])
    table = rng.integers([6, 2, 2, 2, 2], size=(count, 5))
    ranks = rng.random((6, count)).argsort(axis=0)
    order = torch.from_numpy((ranks >= 3).astype(np.int64))
    draws = torch.from_numpy(rng.random((6, count, 2), dtype=np.float32))
    return sites.make_game(table), order, draws


def visit(model, head, state, memory, game, site, draws, exploration=0., *, mode="natural",
          integrate=False):
    """One real route. Forced query branches in evaluation contribute only to the exact current probability."""
    with torch.no_grad():
        pulse = marker(state, game, site)
        ready = sites.prepare(model, state, game, site)
        query = sites.world.select(model, ready, draws[:, 0], 0.)
        trial = sites.body.try_side(model, ready, query.side)
        native = model.logit(trial.final)
    key = head.key(pulse)
    logit = head.logit(state, native, key, memory)
    choice, probability, logp = pick(logit, draws[:, 1], exploration)
    exact = None
    if integrate:
        with torch.no_grad():
            other = sites.body.try_side(model, ready, 1 - query.side)
            alternative = head.logit(state, model.logit(other.final), key, memory).sigmoid()
            p_selected = torch.where(query.side.bool(), query.probability, 1 - query.probability)
            exact = p_selected * probability + (1 - p_selected) * alternative
    with torch.no_grad():
        final, receipt = sites.physical(trial.final, game, site, choice, model, hide=mode == "hidden")
    write_key = head.key(pulse.flip(1)) if mode == "swap_write" else key
    taste = torch.zeros_like(receipt.paid) if mode == "hidden" else receipt.paid
    memory = head.write(memory, write_key, receipt.door, taste, off=mode == "off")
    return final, memory, receipt, logp, exact
