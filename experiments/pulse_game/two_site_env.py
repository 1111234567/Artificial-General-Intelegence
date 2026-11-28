"""NumPy-only, one-life interface to the published two-site closed-loop cases."""

from dataclasses import dataclass
from itertools import permutations
from operator import index

import numpy as np


GOALS = np.array(list(permutations((-1, 0, 1))), dtype=np.float32)
PORTS = 10
PROMPT_TICKS = 15
ROUTE_PREFIX_TICKS = 6


@dataclass(frozen=True)
class Transition:
    """The post-action sensory stream, its booked return, and the following prompt if any."""

    feedback: np.ndarray
    reward: int
    next_prompt: np.ndarray | None


class TwoSiteEnv:
    """Replay one exogenous plan with any policy. Model state belongs to the caller."""

    def __init__(self, batch, row=0):
        row = index(row)
        if not 0 <= row < len(batch["case_id"]):
            raise IndexError("Episode row is outside the batch")
        self._site = np.array(batch["site"][row], copy=True)
        self._best = np.array(batch["best"][row], copy=True)
        self._shown = np.array(batch["visual_best"][row], copy=True)
        self._starts = np.array(batch["starts"][row], copy=True)
        self._draws = np.array(batch["draws"][row], copy=True)
        self._window = index(batch["window"])
        goal = index(batch["goal"][row])
        self._site_flip = index(batch["site_flip"][row])
        self._room_flip = index(batch["room_flip"][row])
        if not 0 <= goal < len(GOALS):
            raise ValueError("Invalid goal order")
        if self._window < 2 or self._site.ndim != 1 or len(self._site) == 0:
            raise ValueError("Invalid visit horizon or receipt window")
        if any(a.shape != (len(self._site), 2) for a in (self._best, self._shown, self._starts, self._draws)):
            raise ValueError("Incorrect per-visit table shape")
        if self._site_flip not in (0, 1) or self._room_flip not in (0, 1):
            raise ValueError("Invalid site or room flip")
        for a in (self._site, self._best, self._shown):
            if a.dtype.kind not in "uib" or not np.isin(a, (0, 1)).all():
                raise ValueError("Sites and doors must be binary")
        if self._starts.dtype.kind not in "iu" or np.any(self._starts < 0) or np.any(self._starts > self._window - 2):
            raise ValueError("Receipt packet extends beyond the route")
        if not np.all(np.isfinite(self._draws) & (self._draws >= 0) & (self._draws < 1)):
            raise ValueError("Invalid action sampling tape")
        self._goal = GOALS[goal]
        self._visit = None

    def _prompt(self):
        pulse = np.zeros((PROMPT_TICKS, PORTS), dtype=np.float32)
        visible = int(self._site[self._visit]) ^ self._site_flip
        pulse[:2, 2 + visible] = 1
        pulse[2:5, 4:7] = self._goal
        pulse[2:5, 7] = 1
        return pulse

    def reset(self):
        """Start this life at its first visit; keep caller-side neural state throughout the life."""
        self._visit = 0
        return self._prompt()

    def _ready(self):
        if self._visit is None:
            raise RuntimeError("Call reset() before choosing the first door")
        if self._visit == len(self._site):
            raise RuntimeError("The life has ended")

    def _draw(self, probability, slot):
        self._ready()
        p = float(probability)
        if not 0 <= p <= 1:
            raise ValueError("Probability must be in [0,1]")
        return int(self._draws[self._visit, slot] < p)

    def sample_query(self, probability_right):
        """Optional internal trial at the end of prompt tick 8, using the shared query uniform."""
        return self._draw(probability_right, 0)

    def step_probability(self, probability_right):
        """Sample a door with the shared motor uniform and settle that door."""
        return self.step(self._draw(probability_right, 1))

    def step(self, door):
        """Choose 0 (left) or 1 (right); the returned reward is already encoded in feedback."""
        self._ready()
        door = index(door)
        if door not in (0, 1):
            raise ValueError("Door must be 0 or 1")
        visit = self._visit
        site = int(self._site[visit])
        room = door ^ self._room_flip
        reward = 1 if door == self._best[visit, site] else -1
        endpoint = int(self._goal.argmax() if door == self._shown[visit, site] else self._goal.argmin())
        e, r = (ROUTE_PREFIX_TICKS + int(t) for t in self._starts[visit])
        pulse = np.zeros((ROUTE_PREFIX_TICKS + self._window, PORTS), dtype=np.float32)
        pulse[0, door] = 1
        pulse[1:3, 2 + room] = 1
        pulse[e:e+2, 2 + room] = 1
        pulse[e:e+2, 4 + endpoint] = 1
        pulse[r:r+2, 8 if reward > 0 else 9] = 1
        self._visit += 1
        next_prompt = self._prompt() if self._visit < len(self._site) else None
        return Transition(pulse, reward, next_prompt)
