"""Continuous non-resetting compositional causal world (`CompositionalCausalWorld`).

Design principles:
- Continuous unbroken stream of `T_life` ticks with zero hidden-state resets
  and zero phase/era boundary cues exposed to the agent.
- Multiple compositional causal rules `(perm_op, polarity_sign)` strictly split
  between development (`5101..5105`) and held-out evaluation (`5201..5220`).
- Active probing: ambiguous surface cues heavily penalize blind commits, while
  the Probe action physically transforms the next observation `x_{t+1}` to
  expose the trial polarity and a rule-dependent physical echo.
- Dual symmetry: built-in `permute_ports` and `permute_actions` transform
  sensory ports and action channels simultaneously, plus each `world_seed`
  samples its own physical port and action layout so port indices cannot be
  memorized across worlds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

PORT_DIM: int = 12
ACTION_DIM: int = 5
CANONICAL_PROBE_ACTION: int = 4

DEV_WORLD_SEEDS: tuple[int, ...] = (5101, 5102, 5103, 5104, 5105)
EVAL_WORLD_SEEDS: tuple[int, ...] = tuple(range(5201, 5221))

# Compositional causal rule space: (swap_s, swap_p, rot, sign)
# 2 * 2 * 4 * 2 = 32 distinct compositional rules split strictly 16/16 by parity
_COMPOSITIONAL_RULES: tuple[tuple[int, int, int, int], ...] = tuple(
    (ss, sp, rot, sgn)
    for ss in (0, 1)
    for sp in (0, 1)
    for rot in range(4)
    for sgn in (1, -1)
)

DEV_NOVEL_RULES: tuple[tuple[int, int, int, int], ...] = tuple(
    r for r in _COMPOSITIONAL_RULES if (r[0] + r[1] + r[2] + (0 if r[3] == 1 else 1)) % 2 == 0
)
EVAL_UNSEEN_RULES: tuple[tuple[int, int, int, int], ...] = tuple(
    r for r in _COMPOSITIONAL_RULES if (r[0] + r[1] + r[2] + (0 if r[3] == 1 else 1)) % 2 == 1
)


@dataclass(frozen=True)
class WorldConfig:
    """Configuration for `CompositionalCausalWorld`."""

    port_dim: int = PORT_DIM
    action_dim: int = ACTION_DIM
    era_lengths: tuple[int, int, int, int] = (140, 100, 100, 60)
    ambiguous_prob: float = 0.45
    noise_std: float = 0.025
    probe_reward: float = -0.05
    double_probe_penalty: float = -0.30
    hit_reward: float = 1.0
    blind_miss_penalty: float = -1.25
    clear_miss_penalty: float = -0.80

    @property
    def total_ticks(self) -> int:
        return int(sum(self.era_lengths))


def _check_world_seed_split(seed: int, split: str) -> None:
    if split == "dev" and seed in EVAL_WORLD_SEEDS:
        raise ValueError(f"Seed {seed} belongs to held-out EVAL_WORLD_SEEDS and cannot be used in dev mode")


def _sample_era_rules(world_seed: int, split: str) -> tuple[tuple[int, int, int, int], ...]:
    """Deterministically sample (Era0, Era1_novel, Era2_sign_inv, Era3_revisit)."""
    import random

    _check_world_seed_split(world_seed, split)
    rng = random.Random(int(world_seed) * 1009 + (17 if split == "dev" else 53))
    base_pool = DEV_NOVEL_RULES
    novel_pool = DEV_NOVEL_RULES if split == "dev" else EVAL_UNSEEN_RULES

    r0 = base_pool[rng.randrange(len(base_pool))]
    cand1 = [r for r in novel_pool if r != r0]
    r1 = cand1[rng.randrange(len(cand1))]
    # Era 2: unseen variant with opposite sign polarity from Era 1
    cand2 = [r for r in novel_pool if r[3] == -r1[3] and r != r0]
    if not cand2:
        cand2 = [r for r in novel_pool if r != r1 and r != r0]
    r2 = cand2[rng.randrange(len(cand2))]
    # Era 3: surprise revisit back to Era 0
    return (r0, r1, r2, r0)


class CompositionalCausalWorld:
    """Batched continuous-stream compositional causal world on CPU or CUDA."""

    def __init__(
        self,
        world_seeds: list[int] | tuple[int, ...] | int,
        *,
        split: str = "eval",
        config: WorldConfig | None = None,
        device: torch.device | str = "cpu",
        randomize_layout_per_seed: bool = True,
    ) -> None:
        if isinstance(world_seeds, int):
            seeds = [int(world_seeds)]
        else:
            seeds = [int(s) for s in world_seeds]
        if not seeds:
            raise ValueError("world_seeds must be non-empty")
        if split not in ("dev", "eval"):
            raise ValueError(f"Unknown split {split!r}")
        for s in seeds:
            _check_world_seed_split(s, split)

        self.seeds = tuple(seeds)
        self.batch_size = len(seeds)
        self.split = split
        self.config = config or WorldConfig()
        self.device = torch.device(device)
        self.port_dim = self.config.port_dim
        self.action_dim = self.config.action_dim

        # Era timeline boundaries (never shown to the agent!)
        l0, l1, l2, l3 = self.config.era_lengths
        self.era_bounds = (0, l0, l0 + l1, l0 + l1 + l2, l0 + l1 + l2 + l3)
        self.total_ticks = self.config.total_ticks

        # Sample rules per world seed
        era_rules = [_sample_era_rules(s, split) for s in seeds]
        swap_s_tbl = torch.zeros((self.batch_size, 4), dtype=torch.long, device=self.device)
        swap_p_tbl = torch.zeros((self.batch_size, 4), dtype=torch.long, device=self.device)
        rot_tbl = torch.zeros((self.batch_size, 4), dtype=torch.long, device=self.device)
        sign_tbl = torch.zeros((self.batch_size, 4), dtype=torch.long, device=self.device)
        for b_idx, er in enumerate(era_rules):
            for e_idx, (ss, sp, rot, sgn) in enumerate(er):
                swap_s_tbl[b_idx, e_idx] = int(ss)
                swap_p_tbl[b_idx, e_idx] = int(sp)
                rot_tbl[b_idx, e_idx] = int(rot)
                sign_tbl[b_idx, e_idx] = int(sgn)
        self.era_rules = era_rules
        self._swap_s_tbl = swap_s_tbl
        self._swap_p_tbl = swap_p_tbl
        self._rot_tbl = rot_tbl
        self._sign_tbl = sign_tbl

        # World-specific port and action permutations so no port/action index is fixed globally
        self.port_perm = torch.arange(self.port_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        self.action_perm = torch.arange(self.action_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        if randomize_layout_per_seed:
            for b_idx, s in enumerate(seeds):
                g = torch.Generator(device="cpu").manual_seed(int(s) * 7919 + 31)
                self.port_perm[b_idx] = torch.randperm(self.port_dim, generator=g).to(self.device)
                self.action_perm[b_idx] = torch.randperm(self.action_dim, generator=g).to(self.device)
        self._inv_port_perm = torch.argsort(self.port_perm, dim=1)
        self._inv_action_perm = torch.argsort(self.action_perm, dim=1)

        # Pre-generate deterministic trial stream randomness per world seed on CPU -> device
        max_steps = self.total_ticks + 4
        s_init = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        s_jump = torch.zeros((self.batch_size, max_steps), dtype=torch.bool, device=self.device)
        s_rand = torch.zeros((self.batch_size, max_steps), dtype=torch.long, device=self.device)
        p_stream = torch.zeros((self.batch_size, max_steps), dtype=torch.long, device=self.device)
        ambig_stream = torch.zeros((self.batch_size, max_steps), dtype=torch.bool, device=self.device)
        noise_stream = torch.zeros((self.batch_size, max_steps, self.port_dim), dtype=torch.float32, device=self.device)
        for b_idx, s in enumerate(seeds):
            g = torch.Generator(device="cpu").manual_seed(int(s) * 131071 + 7)
            s_init[b_idx] = int(torch.randint(0, 2, (1,), generator=g).item())
            s_jump[b_idx] = (torch.rand((max_steps,), generator=g) < 0.25).to(self.device)
            s_rand[b_idx] = torch.randint(0, 2, (max_steps,), generator=g).to(self.device)
            p_stream[b_idx] = torch.randint(0, 2, (max_steps,), generator=g).to(self.device)
            ambig_stream[b_idx] = (torch.rand((max_steps,), generator=g) < self.config.ambiguous_prob).to(self.device)
            noise_stream[b_idx] = (torch.randn((max_steps, self.port_dim), generator=g) * self.config.noise_std).to(self.device)

        self._s_init = s_init
        self._s_jump = s_jump
        self._s_rand = s_rand
        self._p_stream = p_stream
        self._ambig_stream = ambig_stream
        self._noise_stream = noise_stream

        # Internal episode state
        self.t = 0
        self.trial_idx = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self.stimulus = s_init.clone()
        self.polarity = p_stream[:, 0].clone()
        self.ambiguous = ambig_stream[:, 0].clone()
        self.probed = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)

    def clone_with_permutations(
        self,
        *,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
    ) -> "CompositionalCausalWorld":
        """Return a fresh reset copy with extra port and/or action permutations composed."""
        cloned = CompositionalCausalWorld(
            self.seeds,
            split=self.split,
            config=self.config,
            device=self.device,
            randomize_layout_per_seed=False,
        )
        cloned.port_perm = self.port_perm.clone()
        cloned.action_perm = self.action_perm.clone()
        if port_perm is not None:
            pp = port_perm.to(device=self.device, dtype=torch.long)
            if pp.ndim == 1:
                cloned.port_perm = cloned.port_perm[:, pp]
            else:
                cloned.port_perm = torch.gather(cloned.port_perm, 1, pp)
        if action_perm is not None:
            ap = action_perm.to(device=self.device, dtype=torch.long)
            if ap.ndim == 1:
                cloned.action_perm = cloned.action_perm[:, ap]
            else:
                cloned.action_perm = torch.gather(cloned.action_perm, 1, ap)
        cloned._inv_port_perm = torch.argsort(cloned.port_perm, dim=1)
        cloned._inv_action_perm = torch.argsort(cloned.action_perm, dim=1)
        cloned.reset()
        return cloned

    def permute_ports(self, port_perm: torch.Tensor) -> "CompositionalCausalWorld":
        """Apply a sensory port permutation and return the permuted world."""
        return self.clone_with_permutations(port_perm=port_perm)

    def permute_actions(self, action_perm: torch.Tensor) -> "CompositionalCausalWorld":
        """Apply a motor action-channel permutation and return the permuted world."""
        return self.clone_with_permutations(action_perm=action_perm)

    def reset(self) -> torch.Tensor:
        """Reset world to tick 0 and return initial observation `(B, P)`."""
        self.t = 0
        self.trial_idx.zero_()
        self.stimulus = self._s_init.clone()
        self.polarity = self._p_stream[:, 0].clone()
        self.ambiguous = self._ambig_stream[:, 0].clone()
        self.probed.zero_()
        return self._render_obs()

    def current_era(self, tick: int | None = None) -> int:
        t = self.t if tick is None else int(tick)
        _, b1, b2, b3, _ = self.era_bounds
        if t < b1:
            return 0
        if t < b2:
            return 1
        if t < b3:
            return 2
        return 3

    def _canonical_echo_idx(self, era: int) -> tuple[torch.Tensor, torch.Tensor]:
        b_idx = torch.arange(self.batch_size, device=self.device)
        ss = self._swap_s_tbl[b_idx, era]
        sp = self._swap_p_tbl[b_idx, era]
        rot = self._rot_tbl[b_idx, era]
        sgn = self._sign_tbl[b_idx, era]
        s_eff = self.stimulus ^ ss
        p_eff = self.polarity ^ sp
        echo_idx = (2 * s_eff + p_eff + rot) % 4
        return echo_idx, sgn

    def _canonical_target_commit(self, era: int) -> torch.Tensor:
        echo_idx, sgn = self._canonical_echo_idx(era)
        shift = torch.where(sgn > 0, 0, 2)
        return (echo_idx + shift) % 4

    def _render_obs(self) -> torch.Tensor:
        """Render canonical observation then permute sensory ports into agent layout."""
        era = self.current_era()
        b_idx = torch.arange(self.batch_size, device=self.device)
        canon = torch.zeros((self.batch_size, self.port_dim), dtype=torch.float32, device=self.device)

        # Ports 0..3: orthogonal 2-bit stimulus representation (s=0 -> [1,1,0,0], s=1 -> [0,0,1,1])
        is_s1 = self.stimulus == 1
        canon[:, 0] = torch.where(is_s1, 0.0, 1.0)
        canon[:, 1] = torch.where(is_s1, 0.0, 1.0)
        canon[:, 2] = torch.where(is_s1, 1.0, 0.0)
        canon[:, 3] = torch.where(is_s1, 1.0, 0.0)

        # Ports 4..5: polarity clue (masked at [0.5, 0.5] if ambiguous and unprobed)
        revealed = (~self.ambiguous) | self.probed
        pol_oh = torch.zeros((self.batch_size, 2), dtype=torch.float32, device=self.device)
        pol_oh[b_idx, self.polarity] = 1.0
        canon[:, 4:6] = torch.where(revealed.unsqueeze(1), pol_oh, torch.full_like(pol_oh, 0.5))

        # Ports 6..9: physical probe sensor (active only after Probe)
        echo_idx, sgn_int = self._canonical_echo_idx(era)
        sgn = sgn_int.to(torch.float32)
        echo = torch.zeros((self.batch_size, 4), dtype=torch.float32, device=self.device)
        echo[b_idx, echo_idx] = sgn
        canon[:, 6:10] = torch.where(self.probed.unsqueeze(1), echo, torch.zeros_like(echo))

        # Ports 10..11: mechanical probe state [1, 0] unprobed vs [0, 1] probed
        canon[:, 10] = torch.where(self.probed, 0.0, 1.0)
        canon[:, 11] = torch.where(self.probed, 1.0, 0.0)

        # Apply canonical noise and permute ports into each world's sensory layout
        # Note: applying noise in canonical space before port_perm ensures dual_perm
        # matches to floating-point precision (< 1e-6) on the same seed.
        canon = canon + self._noise_stream[:, self.t]
        return torch.gather(canon, 1, self.port_perm)

    @torch.no_grad()
    def step(self, agent_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Advance continuous world by 1 tick given agent action `(B,)`."""
        act = agent_action.to(device=self.device, dtype=torch.long)
        b_idx = torch.arange(self.batch_size, device=self.device)
        canon_act = torch.gather(self.action_perm, 1, act.unsqueeze(1)).squeeze(1)

        era = self.current_era()
        target_commit = self._canonical_target_commit(era)

        is_probe = canon_act == CANONICAL_PROBE_ACTION
        was_probed = self.probed.clone()
        was_ambig = self.ambiguous.clone()

        # Commit outcomes
        is_hit = (~is_probe) & (canon_act == target_commit)
        is_blind_miss = (~is_probe) & (~is_hit) & was_ambig & (~was_probed)
        commit_rew = torch.where(
            is_hit,
            torch.full((self.batch_size,), self.config.hit_reward, device=self.device),
            torch.where(
                is_blind_miss,
                torch.full((self.batch_size,), self.config.blind_miss_penalty, device=self.device),
                torch.full((self.batch_size,), self.config.clear_miss_penalty, device=self.device),
            ),
        )
        probe_rew = torch.where(
            was_probed,
            torch.full((self.batch_size,), self.config.double_probe_penalty, device=self.device),
            torch.full((self.batch_size,), self.config.probe_reward, device=self.device),
        )
        reward = torch.where(is_probe, probe_rew, commit_rew)

        # State transition: valid first Probe keeps stimulus/polarity & flips probed=True;
        # Commit (or invalid double-Probe) completes trial and steps to next stimulus.
        advance_trial = (~is_probe) | was_probed
        self.t += 1
        step_idx = min(self.t, self.total_ticks)

        next_stim_det = (self.stimulus + 1) % 2
        next_stim_rand = self._s_rand[:, step_idx]
        next_stim_new = torch.where(self._s_jump[:, step_idx], next_stim_rand, next_stim_det)
        self.stimulus = torch.where(advance_trial, next_stim_new, self.stimulus)

        self.trial_idx = self.trial_idx + advance_trial.long()
        t_idx = self.trial_idx.clamp(max=self._p_stream.shape[1] - 1)
        next_pol = self._p_stream[b_idx, t_idx]
        next_amb = self._ambig_stream[b_idx, t_idx]
        self.polarity = torch.where(advance_trial, next_pol, self.polarity)
        self.ambiguous = torch.where(advance_trial, next_amb, self.ambiguous)
        self.probed = torch.where(advance_trial, torch.zeros_like(self.probed), torch.ones_like(self.probed))

        next_obs = self._render_obs()
        info = {
            "era": era,
            "tick": self.t - 1,
            "is_probe": is_probe,
            "was_probed": was_probed,
            "was_ambig": was_ambig,
            "is_commit": ~is_probe,
            "is_hit": is_hit,
            "target_action_agent": torch.gather(self._inv_action_perm, 1, target_commit.unsqueeze(1)).squeeze(1),
            "probe_action_agent": torch.gather(
                self._inv_action_perm,
                1,
                torch.full((self.batch_size, 1), CANONICAL_PROBE_ACTION, dtype=torch.long, device=self.device),
            ).squeeze(1),
        }
        return next_obs, reward, info
