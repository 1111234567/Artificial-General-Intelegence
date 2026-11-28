"""Two marked places with independent hidden door outcomes and continuous neural state."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch

from . import demand_recall_eval as evaluation, demand_recall_model as body
from . import double_visit_world as world
from . import wait_curriculum_fit as previous


ROOT = previous.ROOT
DATA = ROOT / "data/running-start-20261121"
EVIDENCE = ROOT / "docs/evidence/running-start-20261121"
PLAN = EVIDENCE / "two-site-plan.md"
SITE_TICKS = 2
ROUND_TICKS = SITE_TICKS + world.GOAL_TICKS + world.PREPARATION_TICKS + world.TRIAL_TICKS + world.COMMIT_TICKS


@dataclass
class Game:
    goals: torch.Tensor
    best: torch.Tensor
    site_flip: torch.Tensor
    room_flip: torch.Tensor

    def __len__(self):
        return len(self.goals)

    def select(self, idx):
        return Game(self.goals[idx], self.best[idx], self.site_flip[idx], self.room_flip[idx])


def make_game(table):
    goal, a, b, site_flip, room_flip = torch.tensor(table, dtype=torch.long).T
    return Game(torch.tensor(world.GOAL_ORDERS, dtype=torch.float32)[goal], torch.stack((a, b), 1),
                site_flip, room_flip)


def panel():
    rows = list(product(range(6), range(2), range(2), range(2), range(2), range(4)))
    table = np.array(rows)
    # The two latent door assignments never affect how uniforms are drawn.
    _, group = np.unique(table[:, [0, 3, 4, 5]], axis=0, return_inverse=True)
    rng = np.random.default_rng(91403171)
    draws = rng.random((2, 8, int(group.max()) + 1, 2), dtype=np.float32)
    return make_game(table[:, :5]), table, torch.from_numpy(draws[:, :, group])


def train_sample(birth, step, count):
    rng = np.random.default_rng([91403203, birth, step])
    table = rng.integers([6, 2, 2, 2, 2], size=(count, 5))
    order = np.take_along_axis(np.repeat([[0, 0, 0, 1, 1, 1]], count, axis=0),
                               rng.random((count, 6)).argsort(1), axis=1)
    draws = rng.random((6, count, 2), dtype=np.float32)
    return make_game(table), torch.tensor(order.T), torch.from_numpy(draws)


def prepare(model, state, game, site):
    mark = site ^ game.site_flip
    state = model.advance(state, world.senses(state, room=mark), SITE_TICKS)
    state = model.advance(state, world.senses(state, goal=game.goals), world.GOAL_TICKS)
    return model.advance(state, world.senses(state), world.PREPARATION_TICKS)


def physical(state, game, site, action, model, *, hide=False):
    """Only the chosen route generates sensory input, including its two end ticks."""
    room = action ^ game.room_flip
    best = game.best.gather(1, site[:, None]).squeeze(1)
    endpoint = torch.where(action == best, game.goals.argmax(1), game.goals.argmin(1))
    paid = game.goals.gather(1, endpoint[:, None]).squeeze(1)
    state = model.advance(state, world.senses(state, door=action), 1)
    state = model.advance(state, world.senses(state, room=room), 2)
    state = model.advance(state, world.senses(state), 3)
    last = world.senses(state, room=room) if hide else world.senses(state, room=room, endpoint=endpoint, paid=paid)
    state = model.advance(state, last, 2)
    return state, world.Outcome(action, room, endpoint, paid)


def visit(model, state, game, site, draws, exploration=0., *, hide=False):
    ready = prepare(model, state, game, site)
    query = world.select(model, ready, draws[:, 0], exploration)
    trial = body.try_side(model, ready, query.side)
    action = world.select(model, trial.final, draws[:, 1], exploration)
    state, receipt = physical(trial.final, game, site, action.side, model, hide=hide)
    return state, receipt, query, action


def probe(model, state, game, site):
    """Integrate the current query and door; this read-only fork does not touch the lived stream."""
    ready = prepare(model, state, game, site)
    query_right = evaluation.motor_p(model, ready)
    left, right = evaluation.run_pair(model, ready)
    action_left = evaluation.motor_p(model, left.final)
    action_right = evaluation.motor_p(model, right.final)
    return (1 - query_right) * action_left + query_right * action_right
