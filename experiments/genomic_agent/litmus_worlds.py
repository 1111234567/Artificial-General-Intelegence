"""Litmus causal worlds (`TemporalXORDistractorWorld` & `SubspaceDriftWorld`) + Oracle calibration.

Mirror A (`TemporalXORDistractorWorld`):
  - `CUE1` (antipodal `±1` on ports 0..1) -> `d in {1,2}` equal-norm distractor ticks
    (antipodal `±1` on ports 2..3) -> `CUE2` (antipodal `±1` on SAME ports 0..1) ->
    `READY` (ports 4..5), rewarded on era-mapped target action for `c1 * c2` (temporal XOR).
  - By odd symmetry, diagonal no-recurrence (`NoRec_8_diag`) has exact 50.0% XOR ceiling.

Mirror B (`SubspaceDriftWorld`):
  - High-dimensional equal-amplitude (`±1`) Rademacher sea (`P=32` by default) where
    only 2 unknown ports `(p_a, p_b)` carry nonlinear XOR/hybrid reward signal, rotating
    across continuous eras `r0 -> r1 -> r0`.
  - Compresses SNR for frozen random projections (`ReadoutOnly`) while remaining near
    100% solvable once internal `I<-S` weights prune noisy ports and isolate `(p_a, p_b)`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import random
from typing import Any

import numpy as np
import torch

from experiments.genomic_agent.v3_organism import _first_k_commit_hits
from experiments.genomic_agent.world import DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS, _check_world_seed_split

PHASE_CUE1: int = 0
PHASE_DIST: int = 1
PHASE_CUE2: int = 2
PHASE_READY: int = 3

# 12 ordered pairs `(a_pos, a_neg)` from {0, 1, 2, 3}, strictly partitioned 6/6 into dev & eval.
_ALL_XOR_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (a0, a1) for a0 in range(4) for a1 in range(4) if a0 != a1
)
DEV_XOR_PAIRS: tuple[tuple[int, int], ...] = tuple(
    p for p in _ALL_XOR_PAIRS if (p[0] + p[1] + (1 if p[0] > p[1] else 0)) % 2 == 0
)
EVAL_XOR_PAIRS: tuple[tuple[int, int], ...] = tuple(
    p for p in _ALL_XOR_PAIRS if (p[0] + p[1] + (1 if p[0] > p[1] else 0)) % 2 == 1
)

# 6 permutations of 3 actions, split 3/3 by parity into dev & eval for `xor3_hybrid`.
_PERMS_3: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (1, 2, 0),
    (2, 0, 1),
    (0, 2, 1),
    (2, 1, 0),
    (1, 0, 2),
)
DEV_PERMS_3: tuple[tuple[int, int, int], ...] = _PERMS_3[:3]
EVAL_PERMS_3: tuple[tuple[int, int, int], ...] = _PERMS_3[3:]


@dataclass(frozen=True)
class TemporalXORDistractorConfig:
    """Configuration for Mirror A (`TemporalXORDistractorWorld`)."""

    port_dim: int = 12
    action_dim: int = 4
    era_lengths: tuple[int, int, int] = (240, 240, 240)
    delay_choices: tuple[int, ...] = (1, 2)
    noise_std: float = 0.02
    hit_reward: float = 1.0
    miss_penalty: float = -1.0
    reward_offset: float = 0.0

    @property
    def total_ticks(self) -> int:
        return int(sum(self.era_lengths))


@dataclass(frozen=True)
class SubspaceDriftConfig:
    """Configuration for Mirror B (`SubspaceDriftWorld`)."""

    port_dim: int = 32
    action_dim: int = 3
    era_lengths: tuple[int, int, int] = (300, 300, 300)
    task_mode: str = "xor3_hybrid"  # "xor3_hybrid" (A=3) | "xor2_4act" (A=4)
    noise_std: float = 0.02
    hit_reward: float = 1.0
    miss_penalty: float = -1.0
    reward_offset: float = 0.0

    @property
    def total_ticks(self) -> int:
        return int(sum(self.era_lengths))


def _sample_xor_era_rules(world_seed: int, split: str) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    _check_world_seed_split(world_seed, split)
    rng = random.Random(int(world_seed) * 1009 + (37 if split == "dev" else 83))
    r0 = DEV_XOR_PAIRS[rng.randrange(len(DEV_XOR_PAIRS))]
    pool1 = DEV_XOR_PAIRS if split == "dev" else EVAL_XOR_PAIRS
    cand1 = [r for r in pool1 if r != r0]
    r1 = cand1[rng.randrange(len(cand1))]
    return (r0, r1, r0)


class TemporalXORDistractorWorld:
    """Mirror A: Continuous 3-era temporal XOR across equal-norm distractors."""

    def __init__(
        self,
        world_seeds: list[int] | tuple[int, ...] | int,
        *,
        split: str = "eval",
        config: TemporalXORDistractorConfig | None = None,
        device: torch.device | str = "cpu",
        randomize_layout_per_seed: bool = True,
    ) -> None:
        seeds = [int(world_seeds)] if isinstance(world_seeds, int) else [int(s) for s in world_seeds]
        if not seeds:
            raise ValueError("world_seeds must be non-empty")
        if split not in ("dev", "eval"):
            raise ValueError(f"Unknown split {split!r}")
        for s in seeds:
            _check_world_seed_split(s, split)

        self.seeds = tuple(seeds)
        self.batch_size = len(seeds)
        self.split = split
        self.config = config or TemporalXORDistractorConfig()
        self.device = torch.device(device)
        self.port_dim = int(self.config.port_dim)
        self.action_dim = int(self.config.action_dim)
        if self.port_dim < 6 or self.action_dim != 4:
            raise ValueError(f"TemporalXORDistractorWorld expects port_dim>=6, action_dim==4")

        l0, l1, l2 = self.config.era_lengths
        self.era_bounds = (0, l0, l0 + l1, l0 + l1 + l2)
        self.total_ticks = int(self.config.total_ticks)

        era_rules = [_sample_xor_era_rules(s, split) for s in seeds]
        self.era_rules = era_rules
        # Target action lookup table: (B, 3 eras, 2 classes: 0 -> XOR=-1, 1 -> XOR=+1)
        target_tbl = torch.zeros((self.batch_size, 3, 2), dtype=torch.long, device=self.device)
        for b_idx, er in enumerate(era_rules):
            for e_idx, (a_pos, a_neg) in enumerate(er):
                target_tbl[b_idx, e_idx, 1] = int(a_pos)
                target_tbl[b_idx, e_idx, 0] = int(a_neg)
        self._target_tbl = target_tbl

        self.port_perm = torch.arange(self.port_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        self.action_perm = torch.arange(self.action_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        if randomize_layout_per_seed:
            for b_idx, s in enumerate(seeds):
                g = torch.Generator(device="cpu").manual_seed(int(s) * 7919 + 43)
                self.port_perm[b_idx] = torch.randperm(self.port_dim, generator=g).to(self.device)
                self.action_perm[b_idx] = torch.randperm(self.action_dim, generator=g).to(self.device)

        max_steps = self.total_ticks + 8
        c1_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32, device=self.device)
        c2_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32, device=self.device)
        d_s = torch.zeros((self.batch_size, max_steps), dtype=torch.long, device=self.device)
        dist_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32, device=self.device)
        noise_s = torch.zeros((self.batch_size, max_steps, self.port_dim), dtype=torch.float32, device=self.device)
        d_choices = tuple(int(c) for c in self.config.delay_choices)
        for b_idx, s in enumerate(seeds):
            g = torch.Generator(device="cpu").manual_seed(int(s) * 131071 + 19)
            b1 = torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1
            b2 = torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1
            bd = torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1
            c_idx = torch.randint(0, len(d_choices), (max_steps,), generator=g)
            c1_s[b_idx] = b1.to(dtype=torch.float32, device=self.device)
            c2_s[b_idx] = b2.to(dtype=torch.float32, device=self.device)
            dist_s[b_idx] = bd.to(dtype=torch.float32, device=self.device)
            d_s[b_idx] = torch.tensor([d_choices[int(i)] for i in c_idx], dtype=torch.long, device=self.device)
            noise_s[b_idx] = (torch.randn((max_steps, self.port_dim), generator=g) * self.config.noise_std).to(self.device)

        self._c1_stream = c1_s
        self._c2_stream = c2_s
        self._delay_stream = d_s
        self._dist_stream = dist_s
        self._noise_stream = noise_s

        self.t = 0
        self.trial_idx = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self.phase = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self.wait_rem = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self.c1 = self._c1_stream[:, 0].clone()
        self.c2 = self._c2_stream[:, 0].clone()

    def clone_with_permutations(
        self,
        *,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
    ) -> "TemporalXORDistractorWorld":
        cloned = TemporalXORDistractorWorld(
            self.seeds, split=self.split, config=self.config, device=self.device, randomize_layout_per_seed=False
        )
        cloned.port_perm = self.port_perm.clone()
        cloned.action_perm = self.action_perm.clone()
        if port_perm is not None:
            pp = port_perm.to(device=self.device, dtype=torch.long)
            cloned.port_perm = cloned.port_perm[:, pp] if pp.ndim == 1 else torch.gather(cloned.port_perm, 1, pp)
        if action_perm is not None:
            ap = action_perm.to(device=self.device, dtype=torch.long)
            cloned.action_perm = cloned.action_perm[:, ap] if ap.ndim == 1 else torch.gather(cloned.action_perm, 1, ap)
        cloned.reset()
        return cloned

    def current_era(self, tick: int | None = None) -> int:
        t = self.t if tick is None else int(tick)
        _, b1, b2, _ = self.era_bounds
        if t < b1:
            return 0
        if t < b2:
            return 1
        return 2

    def reset(self) -> torch.Tensor:
        self.t = 0
        self.trial_idx.zero_()
        self.phase.fill_(PHASE_CUE1)
        self.wait_rem.zero_()
        self.c1 = self._c1_stream[:, 0].clone()
        self.c2 = self._c2_stream[:, 0].clone()
        return self._render_obs()

    def _render_obs(self) -> torch.Tensor:
        canon = torch.zeros((self.batch_size, self.port_dim), dtype=torch.float32, device=self.device)
        is_c1 = self.phase == PHASE_CUE1
        is_dist = self.phase == PHASE_DIST
        is_c2 = self.phase == PHASE_CUE2
        is_ready = self.phase == PHASE_READY

        d_val = self._dist_stream[:, min(self.t, self.total_ticks)]
        cue_sig = torch.where(is_c1, self.c1, torch.where(is_c2, self.c2, 0.0))
        canon[:, 0] = cue_sig
        canon[:, 1] = -cue_sig

        dist_sig = torch.where(is_dist, d_val, 0.0)
        canon[:, 2] = dist_sig
        canon[:, 3] = -dist_sig

        rdy_sig = torch.where(is_ready, 1.0, 0.0)
        canon[:, 4] = rdy_sig
        canon[:, 5] = -rdy_sig

        canon = canon + self._noise_stream[:, min(self.t, self.total_ticks)]
        return torch.gather(canon, 1, self.port_perm)

    @torch.no_grad()
    def step(self, agent_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        act = agent_action.to(device=self.device, dtype=torch.long)
        b_idx = torch.arange(self.batch_size, device=self.device)
        canon_act = torch.gather(self.action_perm, 1, act.unsqueeze(1)).squeeze(1)

        era = self.current_era()
        was_c1 = self.phase == PHASE_CUE1
        was_dist = self.phase == PHASE_DIST
        was_c2 = self.phase == PHASE_CUE2
        was_ready = self.phase == PHASE_READY

        xor_cls = ((self.c1 * self.c2) > 0.0).long()  # 1 if c1==c2, 0 if c1!=c2
        target = self._target_tbl[b_idx, era, xor_cls]
        is_hit = was_ready & (canon_act == target)

        reward = torch.full((self.batch_size,), float(self.config.reward_offset), dtype=torch.float32, device=self.device)
        reward = torch.where(was_ready & is_hit, float(self.config.hit_reward + self.config.reward_offset), reward)
        reward = torch.where(was_ready & (~is_hit), float(self.config.miss_penalty + self.config.reward_offset), reward)

        enter_cue2 = was_dist & (self.wait_rem <= 1)
        dec_dist = was_dist & (self.wait_rem > 1)
        t_cur = self.trial_idx.clamp(max=self._delay_stream.shape[1] - 1)
        d_ticks = self._delay_stream[b_idx, t_cur]

        next_phase = torch.zeros_like(self.phase)
        next_phase = torch.where(was_c1 | dec_dist, torch.full_like(next_phase, PHASE_DIST), next_phase)
        next_phase = torch.where(enter_cue2, torch.full_like(next_phase, PHASE_CUE2), next_phase)
        next_phase = torch.where(was_c2, torch.full_like(next_phase, PHASE_READY), next_phase)
        next_phase = torch.where(was_ready, torch.full_like(next_phase, PHASE_CUE1), next_phase)

        next_wait_rem = torch.zeros_like(self.wait_rem)
        next_wait_rem = torch.where(was_c1, d_ticks, next_wait_rem)
        next_wait_rem = torch.where(dec_dist, self.wait_rem - 1, next_wait_rem)

        self.t += 1
        self.trial_idx = self.trial_idx + was_ready.long()
        nt = self.trial_idx.clamp(max=self._c1_stream.shape[1] - 1)
        self.c1 = torch.where(was_ready, self._c1_stream[b_idx, nt], self.c1)
        self.c2 = torch.where(was_ready, self._c2_stream[b_idx, nt], self.c2)
        self.phase = next_phase
        self.wait_rem = next_wait_rem

        next_obs = self._render_obs()
        zeros_b = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
        info = {
            "era": era,
            "tick": self.t - 1,
            "is_commit": was_ready,
            "is_hit": is_hit,
            "is_ready": was_ready,
            "is_probe": zeros_b,
            "was_probed": zeros_b,
            "was_ambig": zeros_b,
        }
        return next_obs, reward, info

    def compute_per_world_metrics(self, records: dict[str, Any]) -> list[dict[str, float]]:
        rewards = records["reward"].detach().cpu().numpy()
        is_commit = records["is_commit"].detach().cpu().numpy()
        is_hit = records["is_hit"].detach().cpu().numpy()
        t_total, b_size = rewards.shape
        _, b1, b2, _ = self.era_bounds

        per_world: list[dict[str, float]] = []
        for b in range(b_size):
            cm_all = is_commit[:, b]
            ht_all = is_hit[:, b]
            commit_acc = float(ht_all[cm_all].mean()) if int(cm_all.sum()) > 0 else 0.0

            cm_post = is_commit[b1:t_total, b]
            ht_post = is_hit[b1:t_total, b]
            post_acc = float(ht_post[cm_post].mean()) if int(cm_post.sum()) > 0 else 0.0

            e0_cm = is_commit[max(0, b1 - 80) : b1, b]
            e0_ht = is_hit[max(0, b1 - 80) : b1, b]
            e0_acc = float(e0_ht[e0_cm].mean()) if int(e0_cm.sum()) > 0 else 0.0

            e1_cm = is_commit[max(b1, b2 - 80) : b2, b]
            e1_ht = is_hit[max(b1, b2 - 80) : b2, b]
            e1_acc = float(e1_ht[e1_cm].mean()) if int(e1_cm.sum()) > 0 else 0.0

            rev4 = _first_k_commit_hits(cm_all, ht_all, b2, t_total, 4)
            per_world.append(
                {
                    "overall_return": float(rewards[:, b].mean()),
                    "commit_acc": commit_acc,
                    "era0_late_acc": e0_acc,
                    "era1_late_acc": e1_acc,
                    "post_switch_acc": post_acc,
                    "post_switch_return": float(rewards[b1:b2, b].mean()),
                    "revisit_first4_acc": float(sum(rev4) / float(max(1, len(rev4)))),
                }
            )
        return per_world


def _sample_subspace_rules(
    world_seed: int, split: str, port_dim: int, task_mode: str
) -> tuple[tuple[tuple[int, int], tuple[int, ...]], ...]:
    """Sample `(r0, r1, r0)` with disjoint causal port pairs & dev/eval separated mappings."""
    _check_world_seed_split(world_seed, split)
    rng = random.Random(int(world_seed) * 1013 + (47 if split == "dev" else 97))
    ports = list(range(port_dim))
    rng.shuffle(ports)
    pair0 = (ports[0], ports[1])
    pair1 = (ports[2], ports[3])

    if task_mode == "xor3_hybrid":
        p0 = DEV_PERMS_3[rng.randrange(len(DEV_PERMS_3))]
        pool1 = DEV_PERMS_3 if split == "dev" else EVAL_PERMS_3
        cands1 = [p for p in pool1 if p != p0]
        p1 = cands1[rng.randrange(len(cands1))]
        return ((pair0, p0), (pair1, p1), (pair0, p0))
    if task_mode == "xor2_4act":
        m0 = DEV_XOR_PAIRS[rng.randrange(len(DEV_XOR_PAIRS))]
        pool1 = DEV_XOR_PAIRS if split == "dev" else EVAL_XOR_PAIRS
        cands1 = [p for p in pool1 if p != m0]
        m1 = cands1[rng.randrange(len(cands1))]
        return ((pair0, m0), (pair1, m1), (pair0, m0))
    raise ValueError(f"Unknown SubspaceDriftConfig.task_mode: {task_mode!r}")


class SubspaceDriftWorld:
    """Mirror B: High-dimensional equal-amplitude Rademacher sea with drifting 2D causal subspace."""

    def __init__(
        self,
        world_seeds: list[int] | tuple[int, ...] | int,
        *,
        split: str = "eval",
        config: SubspaceDriftConfig | None = None,
        device: torch.device | str = "cpu",
        randomize_layout_per_seed: bool = True,
    ) -> None:
        seeds = [int(world_seeds)] if isinstance(world_seeds, int) else [int(s) for s in world_seeds]
        if not seeds:
            raise ValueError("world_seeds must be non-empty")
        if split not in ("dev", "eval"):
            raise ValueError(f"Unknown split {split!r}")
        for s in seeds:
            _check_world_seed_split(s, split)

        self.seeds = tuple(seeds)
        self.batch_size = len(seeds)
        self.split = split
        self.config = config or SubspaceDriftConfig()
        self.device = torch.device(device)
        self.port_dim = int(self.config.port_dim)
        self.action_dim = int(self.config.action_dim)
        self.task_mode = str(self.config.task_mode)
        if self.task_mode == "xor3_hybrid" and self.action_dim != 3:
            raise ValueError(f"task_mode='xor3_hybrid' requires action_dim==3, got {self.action_dim}")
        if self.task_mode == "xor2_4act" and self.action_dim != 4:
            raise ValueError(f"task_mode='xor2_4act' requires action_dim==4, got {self.action_dim}")
        if self.port_dim < 4:
            raise ValueError(f"SubspaceDriftWorld requires port_dim>=4, got {self.port_dim}")

        l0, l1, l2 = self.config.era_lengths
        self.era_bounds = (0, l0, l0 + l1, l0 + l1 + l2)
        self.total_ticks = int(self.config.total_ticks)

        era_rules = [_sample_subspace_rules(s, split, self.port_dim, self.task_mode) for s in seeds]
        self.era_rules = era_rules
        n_cls = 3 if self.task_mode == "xor3_hybrid" else 2
        ports_tbl = torch.zeros((self.batch_size, 3, 2), dtype=torch.long, device=self.device)
        act_tbl = torch.zeros((self.batch_size, 3, n_cls), dtype=torch.long, device=self.device)
        for b_idx, er in enumerate(era_rules):
            for e_idx, (pair, amap) in enumerate(er):
                ports_tbl[b_idx, e_idx, 0] = int(pair[0])
                ports_tbl[b_idx, e_idx, 1] = int(pair[1])
                for c_idx, act_id in enumerate(amap):
                    act_tbl[b_idx, e_idx, c_idx] = int(act_id)
        self._ports_tbl = ports_tbl
        self._act_tbl = act_tbl

        self.port_perm = torch.arange(self.port_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        self.action_perm = torch.arange(self.action_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        if randomize_layout_per_seed:
            for b_idx, s in enumerate(seeds):
                g = torch.Generator(device="cpu").manual_seed(int(s) * 8191 + 59)
                self.port_perm[b_idx] = torch.randperm(self.port_dim, generator=g).to(self.device)
                self.action_perm[b_idx] = torch.randperm(self.action_dim, generator=g).to(self.device)

        max_steps = self.total_ticks + 4
        rad_s = torch.zeros((self.batch_size, max_steps, self.port_dim), dtype=torch.float32, device=self.device)
        ca_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32, device=self.device)
        cb_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32, device=self.device)
        noise_s = torch.zeros((self.batch_size, max_steps, self.port_dim), dtype=torch.float32, device=self.device)
        for b_idx, s in enumerate(seeds):
            g = torch.Generator(device="cpu").manual_seed(int(s) * 163841 + 29)
            rn = torch.randint(0, 2, (max_steps, self.port_dim), generator=g) * 2 - 1
            ca = torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1
            cb = torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1
            rad_s[b_idx] = rn.to(dtype=torch.float32, device=self.device)
            ca_s[b_idx] = ca.to(dtype=torch.float32, device=self.device)
            cb_s[b_idx] = cb.to(dtype=torch.float32, device=self.device)
            noise_s[b_idx] = (torch.randn((max_steps, self.port_dim), generator=g) * self.config.noise_std).to(self.device)

        self._rad_stream = rad_s
        self._ca_stream = ca_s
        self._cb_stream = cb_s
        self._noise_stream = noise_s
        self.t = 0

    def clone_with_permutations(
        self,
        *,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
    ) -> "SubspaceDriftWorld":
        cloned = SubspaceDriftWorld(
            self.seeds, split=self.split, config=self.config, device=self.device, randomize_layout_per_seed=False
        )
        cloned.port_perm = self.port_perm.clone()
        cloned.action_perm = self.action_perm.clone()
        if port_perm is not None:
            pp = port_perm.to(device=self.device, dtype=torch.long)
            cloned.port_perm = cloned.port_perm[:, pp] if pp.ndim == 1 else torch.gather(cloned.port_perm, 1, pp)
        if action_perm is not None:
            ap = action_perm.to(device=self.device, dtype=torch.long)
            cloned.action_perm = cloned.action_perm[:, ap] if ap.ndim == 1 else torch.gather(cloned.action_perm, 1, ap)
        cloned.reset()
        return cloned

    def current_era(self, tick: int | None = None) -> int:
        t = self.t if tick is None else int(tick)
        _, b1, b2, _ = self.era_bounds
        if t < b1:
            return 0
        if t < b2:
            return 1
        return 2

    def reset(self) -> torch.Tensor:
        self.t = 0
        return self._render_obs()

    def _render_obs(self) -> torch.Tensor:
        t_idx = min(self.t, self.total_ticks)
        era = self.current_era(t_idx)
        b_idx = torch.arange(self.batch_size, device=self.device)
        canon = self._rad_stream[:, t_idx].clone()
        pa = self._ports_tbl[:, era, 0]
        pb = self._ports_tbl[:, era, 1]
        canon[b_idx, pa] = self._ca_stream[:, t_idx]
        canon[b_idx, pb] = self._cb_stream[:, t_idx]
        canon = canon + self._noise_stream[:, t_idx]
        return torch.gather(canon, 1, self.port_perm)

    @torch.no_grad()
    def step(self, agent_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        act = agent_action.to(device=self.device, dtype=torch.long)
        b_idx = torch.arange(self.batch_size, device=self.device)
        canon_act = torch.gather(self.action_perm, 1, act.unsqueeze(1)).squeeze(1)

        t_idx = min(self.t, self.total_ticks)
        era = self.current_era(t_idx)
        ca = self._ca_stream[:, t_idx]
        cb = self._cb_stream[:, t_idx]
        if self.task_mode == "xor3_hybrid":
            same = (ca * cb) > 0.0
            pos_neg = (ca > 0.0) & (cb < 0.0)
            cls_idx = torch.where(same, 0, torch.where(pos_neg, 1, 2))
        else:
            # xor2_4act: class 0 -> XOR=+1, class 1 -> XOR=-1
            cls_idx = torch.where((ca * cb) > 0.0, 0, 1)

        target = self._act_tbl[b_idx, era, cls_idx]
        is_hit = canon_act == target
        reward = torch.where(
            is_hit,
            torch.full((self.batch_size,), float(self.config.hit_reward + self.config.reward_offset), dtype=torch.float32, device=self.device),
            torch.full((self.batch_size,), float(self.config.miss_penalty + self.config.reward_offset), dtype=torch.float32, device=self.device),
        )

        self.t += 1
        next_obs = self._render_obs()
        ones_b = torch.ones((self.batch_size,), dtype=torch.bool, device=self.device)
        zeros_b = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
        info = {
            "era": era,
            "tick": self.t - 1,
            "is_commit": ones_b,
            "is_hit": is_hit,
            "is_ready": ones_b,
            "is_probe": zeros_b,
            "was_probed": zeros_b,
            "was_ambig": zeros_b,
        }
        return next_obs, reward, info

    def compute_per_world_metrics(self, records: dict[str, Any]) -> list[dict[str, float]]:
        rewards = records["reward"].detach().cpu().numpy()
        is_commit = records["is_commit"].detach().cpu().numpy()
        is_hit = records["is_hit"].detach().cpu().numpy()
        t_total, b_size = rewards.shape
        _, b1, b2, _ = self.era_bounds

        per_world: list[dict[str, float]] = []
        for b in range(b_size):
            e0_acc = float(is_hit[max(0, b1 - 100) : b1, b].mean())
            e1_acc = float(is_hit[max(b1, b2 - 100) : b2, b].mean())
            post_acc = float(is_hit[b1:t_total, b].mean())
            rev4 = _first_k_commit_hits(is_commit[:, b], is_hit[:, b], b2, t_total, 4)
            per_world.append(
                {
                    "overall_return": float(rewards[:, b].mean()),
                    "commit_acc": float(is_hit[:, b].mean()),
                    "era0_late_acc": e0_acc,
                    "era1_late_acc": e1_acc,
                    "post_switch_acc": post_acc,
                    "post_switch_return": float(rewards[b1:b2, b].mean()),
                    "revisit_first4_acc": float(sum(rev4) / float(max(1, len(rev4)))),
                }
            )
        return per_world


def _fit_ridge_eval(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray, n_cls: int
) -> tuple[float, float]:
    """Closed-form Ridge linear readout ceiling (`best lam` over {1e-3, 1e-1, 1.0, 10.0})."""
    xb_tr = np.concatenate([x_tr, np.ones((x_tr.shape[0], 1), dtype=np.float64)], axis=1)
    xb_te = np.concatenate([x_te, np.ones((x_te.shape[0], 1), dtype=np.float64)], axis=1)
    y_oh = np.eye(n_cls, dtype=np.float64)[y_tr]
    xtx = xb_tr.T @ xb_tr
    xty = xb_tr.T @ y_oh
    eye = np.eye(xb_tr.shape[1], dtype=np.float64)
    eye[-1, -1] = 0.0  # Unregularized bias intercept
    best_acc = 0.0
    best_lam = 1.0
    for lam in (1e-3, 1e-1, 1.0, 10.0):
        w = np.linalg.solve(xtx + lam * eye, xty)
        pred = np.argmax(xb_te @ w, axis=1)
        acc = float((pred == y_te).mean())
        if acc > best_acc:
            best_acc = acc
            best_lam = lam
    return best_acc, best_lam


def calibrate_oracles() -> dict[str, Any]:
    """Calibrate exact permutation checks & Ridge linear Oracle ceilings on Mirror A & B."""
    results: dict[str, Any] = {}

    # 0. Exact 0.0 permutation equivariance verification on both worlds
    for name, w_cls, cfg_obj in (
        ("MirrorA", TemporalXORDistractorWorld, TemporalXORDistractorConfig()),
        ("MirrorB_xor3", SubspaceDriftWorld, SubspaceDriftConfig(port_dim=32, action_dim=3, task_mode="xor3_hybrid")),
        ("MirrorB_xor2", SubspaceDriftWorld, SubspaceDriftConfig(port_dim=32, action_dim=4, task_mode="xor2_4act")),
    ):
        g = torch.Generator(device="cpu").manual_seed(123)
        pp = torch.randperm(cfg_obj.port_dim, generator=g)
        ap = torch.randperm(cfg_obj.action_dim, generator=g)
        w0 = w_cls(list(DEV_WORLD_SEEDS), split="dev", config=cfg_obj, device="cpu")
        w1 = w0.clone_with_permutations(port_perm=pp, action_perm=ap)
        x0, x1 = w0.reset(), w1.reset()
        max_obs_diff = 0.0
        max_rew_diff = 0.0
        for t in range(40):
            max_obs_diff = max(max_obs_diff, float((x1 - x0[:, pp]).abs().max().item()))
            act0 = torch.randint(0, cfg_obj.action_dim, (len(DEV_WORLD_SEEDS),), generator=g)
            # In world.step: canon_act = gather(action_perm, act). Since w1.action_perm = w0.action_perm[:, ap],
            # choosing act1 = inv_ap[act0] gives w1.action_perm[act1] == w0.action_perm[ap[inv_ap[act0]]] == w0.action_perm[act0]
            inv_ap = torch.argsort(ap)
            act1 = inv_ap[act0]
            x0, r0, _ = w0.step(act0)
            x1, r1, _ = w1.step(act1)
            max_rew_diff = max(max_rew_diff, float((r1 - r0).abs().max().item()))
        assert max_obs_diff == 0.0 and max_rew_diff == 0.0, f"{name} perm fail: {max_obs_diff}, {max_rew_diff}"
    results["world_perm_max_diff"] = 0.0

    # 1. Mirror A Oracle calibration (`n_train=4000`, `n_test=2000` single-era trials)
    print("=== Mirror A (`TemporalXORDistractorWorld`) Oracle Ceiling Calibration ===")
    rng = np.random.default_rng(2026)
    n_tr, n_te = 4000, 2000
    n_tot = n_tr + n_te
    p_dim_a = 12
    c1 = rng.choice([-1.0, 1.0], size=n_tot)
    c2 = rng.choice([-1.0, 1.0], size=n_tot)
    d1 = rng.choice([-1.0, 1.0], size=n_tot)
    d2 = rng.choice([-1.0, 1.0], size=n_tot)
    n_dist = rng.choice([1, 2], size=n_tot)
    y_xor = ((c1 * c2) > 0.0).astype(np.int64)

    def _build_trial_seq(idx_slice: slice) -> tuple[list[np.ndarray], np.ndarray]:
        seqs: list[np.ndarray] = []
        max_len = 5
        sub_n = idx_slice.stop - idx_slice.start
        arr = np.zeros((sub_n, max_len, p_dim_a), dtype=np.float64)
        for k, i in enumerate(range(idx_slice.start, idx_slice.stop)):
            t_i = 0
            arr[k, t_i, 0], arr[k, t_i, 1] = c1[i], -c1[i]
            t_i += 1
            arr[k, t_i, 2], arr[k, t_i, 3] = d1[i], -d1[i]
            t_i += 1
            if n_dist[i] == 2:
                arr[k, t_i, 2], arr[k, t_i, 3] = d2[i], -d2[i]
                t_i += 1
            arr[k, t_i, 0], arr[k, t_i, 1] = c2[i], -c2[i]
            t_i += 1
            arr[k, t_i, 4], arr[k, t_i, 5] = 1.0, -1.0
        arr += rng.normal(0.0, 0.02, size=arr.shape)
        return arr, n_dist[idx_slice] + 3

    x_seq, seq_lens = _build_trial_seq(slice(0, n_tot))

    def _eval_norec(n_neu: int, w_a: float, w_c: float, is_scale: float, use_ema: bool) -> float:
        w_is = rng.normal(0.0, is_scale / math.sqrt(p_dim_a), size=(n_neu, p_dim_a))
        h = np.zeros((n_tot, n_neu), dtype=np.float64)
        he = np.zeros((n_tot, n_neu), dtype=np.float64)
        feats = np.zeros((n_tot, n_neu), dtype=np.float64)
        for step in range(5):
            s = x_seq[:, step, :] @ w_is.T
            alpha = 1.0 / (1.0 + np.exp(-(w_a + w_c * np.abs(s))))
            h = (1.0 - alpha) * h + alpha * np.tanh(s)
            if use_ema:
                he = 0.93 * he + 0.07 * h
                hc = h - he
            else:
                hc = h
            done = (seq_lens - 1) == step
            feats[done] = hc[done]
        acc, _ = _fit_ridge_eval(feats[:n_tr], y_xor[:n_tr], feats[n_tr:], y_xor[n_tr:], 2)
        return acc

    best_nr64 = 0.0
    best_nr512 = 0.0
    for use_ema in (False, True):
        for w_a, w_c in ((-5.0, 3.8), (-2.0, 1.5), (0.0, 0.0)):
            for is_sc in (1.0, 2.7):
                a64 = _eval_norec(64, w_a, w_c, is_sc, use_ema)
                best_nr64 = max(best_nr64, a64)
    best_nr512 = max(
        _eval_norec(512, -5.0, 3.8, 2.7, True),
        _eval_norec(512, -2.0, 1.5, 2.0, False),
    )

    best_rec64 = 0.0
    for alpha in (0.3, 0.5, 0.7):
        w_is = rng.normal(0.0, 1.8 / math.sqrt(p_dim_a), size=(64, p_dim_a))
        w_ii = rng.normal(0.0, 1.5 / math.sqrt(64), size=(64, 64))
        b_vec = rng.normal(0.0, 0.8, size=(64,))
        h = np.zeros((n_tot, 64), dtype=np.float64)
        feats = np.zeros((n_tot, 64), dtype=np.float64)
        for step in range(5):
            u = x_seq[:, step, :] @ w_is.T + h @ w_ii.T + b_vec[None, :]
            h = (1.0 - alpha) * h + alpha * np.tanh(u)
            done = (seq_lens - 1) == step
            feats[done] = h[done]
        acc_r, _ = _fit_ridge_eval(feats[:n_tr], y_xor[:n_tr], feats[n_tr:], y_xor[n_tr:], 2)
        best_rec64 = max(best_rec64, acc_r)

    print(f"  NoRec_8_diag max Ridge ceiling (N=64, grid):  {best_nr64:.4f}")
    print(f"  NoRec_8_diag max Ridge ceiling (N=512):       {best_nr512:.4f}")
    print(f"  Leaky W_II + b + tanh Ridge ceiling (N=64):   {best_rec64:.4f}")
    results["mirror_a"] = {
        "norec_N64_max": round(best_nr64, 4),
        "norec_N512_max": round(best_nr512, 4),
        "leaky_rec_N64_max": round(best_rec64, 4),
    }

    # 2. Mirror B Oracle calibration across P in {16, 24, 32} and modes xor3_hybrid / xor2_4act
    print("\n=== Mirror B (`SubspaceDriftWorld`) Oracle Ceiling Calibration (N=64) ===")
    mirror_b_res: dict[str, Any] = {}
    for p_dim_b in (16, 24, 32):
        for mode, n_cls in (("xor3_hybrid", 3), ("xor2_4act", 2)):
            n_tot_b = 5000
            xb = rng.choice([-1.0, 1.0], size=(n_tot_b, p_dim_b)).astype(np.float64)
            ca, cb = xb[:, 0].copy(), xb[:, 1].copy()
            xb += rng.normal(0.0, 0.02, size=xb.shape)
            if mode == "xor3_hybrid":
                yb = np.where((ca * cb) > 0.0, 0, np.where((ca > 0.0) & (cb < 0.0), 1, 2))
            else:
                yb = np.where((ca * cb) > 0.0, 0, 1)

            def _frozen_best(tr_sz: int) -> float:
                top_acc = 0.0
                for seed_rep in range(3):
                    for is_sc in (0.4, 1.0, 1.8, 2.7):
                        w_is = rng.normal(0.0, is_sc / math.sqrt(p_dim_b), size=(64, p_dim_b))
                        b_vec = rng.normal(0.0, 0.5, size=(64,))
                        feat = np.tanh(xb @ w_is.T + b_vec[None, :])
                        acc, _ = _fit_ridge_eval(feat[:tr_sz], yb[:tr_sz], feat[4000:], yb[4000:], n_cls)
                        top_acc = max(top_acc, acc)
                return top_acc

            ro_300 = _frozen_best(300)
            ro_4000 = _frozen_best(4000)

            w_sub = np.zeros((64, p_dim_b), dtype=np.float64)
            w_sub[:, :2] = rng.normal(0.0, 1.5 / math.sqrt(2.0), size=(64, 2))
            b_sub = rng.normal(0.0, 0.8, size=(64,))
            feat_sub = np.tanh(xb @ w_sub.T + b_sub[None, :])
            sub_300, _ = _fit_ridge_eval(feat_sub[:300], yb[:300], feat_sub[4000:], yb[4000:], n_cls)

            key = f"P{p_dim_b}_{mode}"
            mirror_b_res[key] = {
                "frozen_RO_n300": round(ro_300, 4),
                "frozen_RO_n4000": round(ro_4000, 4),
                "adapted_W_IS_n300": round(sub_300, 4),
                "headroom_n300": round(sub_300 - ro_300, 4),
            }
            print(
                f"  P={p_dim_b:2d} {mode:11s} (A={n_cls}): "
                f"Frozen RO (n=300)={ro_300:.4f}, (n=4000)={ro_4000:.4f} | "
                f"Adapted-W_IS Oracle (n=300)={sub_300:.4f} | Headroom={sub_300 - ro_300:+.4f}"
            )
    results["mirror_b"] = mirror_b_res
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Litmus worlds & Ridge Oracle ceiling calibration.")
    parser.add_argument("--calibrate-oracles", action="store_true", help="Verify world perms & measure Ridge Oracle ceilings.")
    args = parser.parse_args()
    if args.calibrate_oracles:
        res = calibrate_oracles()
        assert res["mirror_a"]["norec_N64_max"] < 0.56 and res["mirror_a"]["leaky_rec_N64_max"] >= 0.85


if __name__ == "__main__":
    main()
