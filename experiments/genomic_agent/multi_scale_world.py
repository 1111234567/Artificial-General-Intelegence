"""Continuous non-resetting multi-timescale delayed causal world (`MultiScaleCausalWorld`).

Tests two simultaneous demands that homogeneous fixed-timescale networks struggle to satisfy
at the same time:
1. Fast-vs-slow working memory within trials: Cue (`stimulus` + `polarity` or `[0.5, 0.5]`
   if ambiguous; optional `Probe -> Echo`) is followed by a 2-tick sensory blackout with
   distractor fluctuations before the `READY` commit tick, then must reset cleanly for the
   next trial without proactive interference.
2. Long-horizon multi-rule retention without task IDs:
   5 unbroken eras `r0 (Era 0) -> r1 unseen (Era 1) -> r2 sign-inverted unseen (Era 2) ->
   surprise revisit r0 (Era 3) -> surprise revisit r1 (Era 4)`.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

import torch

from .world import (
    ACTION_DIM,
    CANONICAL_PROBE_ACTION,
    DEV_NOVEL_RULES,
    EVAL_UNSEEN_RULES,
    PORT_DIM,
    _check_world_seed_split,
)

PHASE_CUE: int = 0
PHASE_ECHO: int = 1
PHASE_WAIT: int = 2
PHASE_READY: int = 3


@dataclass(frozen=True)
class MultiScaleWorldConfig:
    """Configuration for `MultiScaleCausalWorld`."""

    port_dim: int = PORT_DIM
    action_dim: int = ACTION_DIM
    era_lengths: tuple[int, int, int, int, int] = (220, 190, 190, 120, 120)
    delay_ticks: int = 2
    delay_choices: tuple[int, ...] | None = None
    ambiguous_prob: float = 0.45
    noise_std: float = 0.025
    distractor_std: float = 0.03
    probe_reward: float = -0.04
    premature_wait_penalty: float = 0.0
    stall_ready_penalty: float = -1.45
    hit_reward: float = 1.0
    blind_miss_penalty: float = -1.25
    clear_miss_penalty: float = -0.80

    @property
    def total_ticks(self) -> int:
        return int(sum(self.era_lengths))


def _sample_five_era_rules(world_seed: int, split: str) -> tuple[tuple[int, int, int, int], ...]:
    """Sample `(r0, r1, r2, r0, r1)` strictly respecting dev/eval rule parity."""
    _check_world_seed_split(world_seed, split)
    rng = random.Random(int(world_seed) * 1009 + (19 if split == "dev" else 61))
    base_pool = DEV_NOVEL_RULES
    novel_pool = DEV_NOVEL_RULES if split == "dev" else EVAL_UNSEEN_RULES

    r0 = base_pool[rng.randrange(len(base_pool))]
    cand1 = [r for r in novel_pool if r != r0]
    r1 = cand1[rng.randrange(len(cand1))]
    cand2 = [r for r in novel_pool if r[3] == -r1[3] and r != r0 and r != r1]
    if not cand2:
        cand2 = [r for r in novel_pool if r != r1 and r != r0]
    r2 = cand2[rng.randrange(len(cand2))]
    return (r0, r1, r2, r0, r1)


class MultiScaleCausalWorld:
    """Batched 5-era delayed compositional world on CPU or CUDA."""

    def __init__(
        self,
        world_seeds: list[int] | tuple[int, ...] | int,
        *,
        split: str = "eval",
        config: MultiScaleWorldConfig | None = None,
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
        self.config = config or MultiScaleWorldConfig()
        self.device = torch.device(device)
        self.port_dim = self.config.port_dim
        self.action_dim = self.config.action_dim

        l0, l1, l2, l3, l4 = self.config.era_lengths
        self.era_bounds = (0, l0, l0 + l1, l0 + l1 + l2, l0 + l1 + l2 + l3, l0 + l1 + l2 + l3 + l4)
        self.total_ticks = self.config.total_ticks

        era_rules = [_sample_five_era_rules(s, split) for s in seeds]
        swap_s_tbl = torch.zeros((self.batch_size, 5), dtype=torch.long, device=self.device)
        swap_p_tbl = torch.zeros((self.batch_size, 5), dtype=torch.long, device=self.device)
        rot_tbl = torch.zeros((self.batch_size, 5), dtype=torch.long, device=self.device)
        sign_tbl = torch.zeros((self.batch_size, 5), dtype=torch.long, device=self.device)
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

        self.port_perm = torch.arange(self.port_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        self.action_perm = torch.arange(self.action_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        if randomize_layout_per_seed:
            for b_idx, s in enumerate(seeds):
                g = torch.Generator(device="cpu").manual_seed(int(s) * 7919 + 41)
                self.port_perm[b_idx] = torch.randperm(self.port_dim, generator=g).to(self.device)
                self.action_perm[b_idx] = torch.randperm(self.action_dim, generator=g).to(self.device)
        self._inv_port_perm = torch.argsort(self.port_perm, dim=1)
        self._inv_action_perm = torch.argsort(self.action_perm, dim=1)

        max_steps = self.total_ticks + 4
        s_init = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        s_jump = torch.zeros((self.batch_size, max_steps), dtype=torch.bool, device=self.device)
        s_rand = torch.zeros((self.batch_size, max_steps), dtype=torch.long, device=self.device)
        p_stream = torch.zeros((self.batch_size, max_steps), dtype=torch.long, device=self.device)
        ambig_stream = torch.zeros((self.batch_size, max_steps), dtype=torch.bool, device=self.device)
        noise_stream = torch.zeros((self.batch_size, max_steps, self.port_dim), dtype=torch.float32, device=self.device)
        dist_stream = torch.zeros((self.batch_size, max_steps, self.port_dim), dtype=torch.float32, device=self.device)
        for b_idx, s in enumerate(seeds):
            g = torch.Generator(device="cpu").manual_seed(int(s) * 131071 + 11)
            s_init[b_idx] = int(torch.randint(0, 2, (1,), generator=g).item())
            s_jump[b_idx] = (torch.rand((max_steps,), generator=g) < 0.25).to(self.device)
            s_rand[b_idx] = torch.randint(0, 2, (max_steps,), generator=g).to(self.device)
            p_stream[b_idx] = torch.randint(0, 2, (max_steps,), generator=g).to(self.device)
            ambig_stream[b_idx] = (torch.rand((max_steps,), generator=g) < self.config.ambiguous_prob).to(self.device)
            noise_stream[b_idx] = (torch.randn((max_steps, self.port_dim), generator=g) * self.config.noise_std).to(self.device)
            dist_stream[b_idx] = (torch.randn((max_steps, self.port_dim), generator=g) * self.config.distractor_std).to(self.device)

        self._s_init = s_init
        self._s_jump = s_jump
        self._s_rand = s_rand
        self._p_stream = p_stream
        self._ambig_stream = ambig_stream
        self._noise_stream = noise_stream
        self._dist_stream = dist_stream
        delay_stream = torch.full((self.batch_size, max_steps), int(self.config.delay_ticks), dtype=torch.long, device=self.device)
        if self.config.delay_choices is not None:
            choices = tuple(int(c) for c in self.config.delay_choices)
            for b_idx, s in enumerate(seeds):
                gd = torch.Generator(device="cpu").manual_seed(int(s) * 262139 + 29)
                c_idx = torch.randint(0, len(choices), (max_steps,), generator=gd)
                delay_stream[b_idx] = torch.tensor([choices[int(i)] for i in c_idx], dtype=torch.long, device=self.device)
        self._delay_stream = delay_stream

        self.t = 0
        self.trial_idx = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self.stimulus = s_init.clone()
        self.polarity = p_stream[:, 0].clone()
        self.ambiguous = ambig_stream[:, 0].clone()
        self.probed = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
        self.phase = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self.wait_rem = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)

    def clone_with_permutations(
        self,
        *,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
    ) -> "MultiScaleCausalWorld":
        cloned = MultiScaleCausalWorld(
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
            cloned.port_perm = cloned.port_perm[:, pp] if pp.ndim == 1 else torch.gather(cloned.port_perm, 1, pp)
        if action_perm is not None:
            ap = action_perm.to(device=self.device, dtype=torch.long)
            cloned.action_perm = cloned.action_perm[:, ap] if ap.ndim == 1 else torch.gather(cloned.action_perm, 1, ap)
        cloned._inv_port_perm = torch.argsort(cloned.port_perm, dim=1)
        cloned._inv_action_perm = torch.argsort(cloned.action_perm, dim=1)
        cloned.reset()
        return cloned

    def is_ready_phase(self) -> torch.Tensor:
        return self.phase == PHASE_READY

    def reset(self) -> torch.Tensor:
        self.t = 0
        self.trial_idx.zero_()
        self.stimulus = self._s_init.clone()
        self.polarity = self._p_stream[:, 0].clone()
        self.ambiguous = self._ambig_stream[:, 0].clone()
        self.probed.zero_()
        self.phase.fill_(PHASE_CUE)
        self.wait_rem.zero_()
        return self._render_obs()

    def current_era(self, tick: int | None = None) -> int:
        t = self.t if tick is None else int(tick)
        _, b1, b2, b3, b4, _ = self.era_bounds
        if t < b1:
            return 0
        if t < b2:
            return 1
        if t < b3:
            return 2
        if t < b4:
            return 3
        return 4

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
        era = self.current_era()
        b_idx = torch.arange(self.batch_size, device=self.device)
        canon = torch.zeros((self.batch_size, self.port_dim), dtype=torch.float32, device=self.device)

        is_cue = self.phase == PHASE_CUE
        is_echo = self.phase == PHASE_ECHO
        is_wait = self.phase == PHASE_WAIT
        is_ready = self.phase == PHASE_READY
        show_stim = is_cue | is_echo

        # Ports 0..3: stimulus (active in CUE and ECHO, blacked out in WAIT and READY)
        is_s1 = self.stimulus == 1
        stim_vec = torch.zeros((self.batch_size, 4), dtype=torch.float32, device=self.device)
        stim_vec[:, 0] = torch.where(is_s1, 0.0, 1.0)
        stim_vec[:, 1] = torch.where(is_s1, 0.0, 1.0)
        stim_vec[:, 2] = torch.where(is_s1, 1.0, 0.0)
        stim_vec[:, 3] = torch.where(is_s1, 1.0, 0.0)
        canon[:, 0:4] = torch.where(show_stim.unsqueeze(1), stim_vec, torch.zeros_like(stim_vec))

        # Ports 4..5: polarity clue (only during CUE/ECHO, else [0.5, 0.5] neutral blackout)
        revealed = show_stim & ((~self.ambiguous) | self.probed)
        pol_oh = torch.zeros((self.batch_size, 2), dtype=torch.float32, device=self.device)
        pol_oh[b_idx, self.polarity] = 1.0
        canon[:, 4:6] = torch.where(revealed.unsqueeze(1), pol_oh, torch.full_like(pol_oh, 0.5))

        # Ports 6..9: physical probe echo (ONLY visible on ECHO tick!)
        echo_idx, sgn_int = self._canonical_echo_idx(era)
        echo = torch.zeros((self.batch_size, 4), dtype=torch.float32, device=self.device)
        echo[b_idx, echo_idx] = sgn_int.to(torch.float32)
        canon[:, 6:10] = torch.where(is_echo.unsqueeze(1), echo, torch.zeros_like(echo))

        # Ports 10..11: mechanical phase state [CUE=1,0], [ECHO=0.7,0.7], [WAIT=0,0], [READY=0,1]
        canon[:, 10] = torch.where(is_cue, 1.0, torch.where(is_echo, 0.7, 0.0))
        canon[:, 11] = torch.where(is_ready, 1.0, torch.where(is_echo, 0.7, 0.0))

        # Distractor noise on sensory content ports during WAIT/READY blackout (never on phase flags)
        noise = self._noise_stream[:, self.t]
        dist = self._dist_stream[:, self.t].clone()
        dist[:, 10:12] = 0.0
        canon = canon + torch.where((is_wait | is_ready).unsqueeze(1), dist, noise)
        return torch.gather(canon, 1, self.port_perm)

    @torch.no_grad()
    def step(self, agent_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        act = agent_action.to(device=self.device, dtype=torch.long)
        b_idx = torch.arange(self.batch_size, device=self.device)
        canon_act = torch.gather(self.action_perm, 1, act.unsqueeze(1)).squeeze(1)

        era = self.current_era()
        target_commit = self._canonical_target_commit(era)

        was_cue = self.phase == PHASE_CUE
        was_echo = self.phase == PHASE_ECHO
        was_wait = self.phase == PHASE_WAIT
        was_ready = self.phase == PHASE_READY
        was_probed = self.probed.clone()
        was_ambig = self.ambiguous.clone()

        is_probe_act = canon_act == CANONICAL_PROBE_ACTION
        trigger_probe = was_cue & is_probe_act
        skip_probe = was_cue & (~is_probe_act)

        # Commit scoring ONLY at PHASE_READY!
        is_hit = was_ready & (~is_probe_act) & (canon_act == target_commit)
        is_blind_miss = was_ready & (~is_probe_act) & (~is_hit) & was_ambig & (~was_probed)
        ready_rew = torch.where(
            is_probe_act,
            torch.full((self.batch_size,), self.config.stall_ready_penalty, device=self.device),
            torch.where(
                is_hit,
                torch.full((self.batch_size,), self.config.hit_reward, device=self.device),
                torch.where(
                    is_blind_miss,
                    torch.full((self.batch_size,), self.config.blind_miss_penalty, device=self.device),
                    torch.full((self.batch_size,), self.config.clear_miss_penalty, device=self.device),
                ),
            ),
        )
        wait_rew = torch.where(
            is_probe_act,
            torch.zeros((self.batch_size,), device=self.device),
            torch.full((self.batch_size,), self.config.premature_wait_penalty, device=self.device),
        )
        cue_rew = torch.where(
            trigger_probe,
            torch.full((self.batch_size,), self.config.probe_reward, device=self.device),
            torch.zeros((self.batch_size,), device=self.device),
        )
        reward = torch.where(was_ready, ready_rew, torch.where(was_wait, wait_rew, cue_rew))

        # State transitions
        enter_wait = skip_probe | was_echo
        dec_wait = was_wait & (self.wait_rem > 1)
        enter_ready = was_wait & (self.wait_rem <= 1)
        advance_trial = was_ready

        t_cur = self.trial_idx.clamp(max=self._delay_stream.shape[1] - 1)
        d_ticks = self._delay_stream[b_idx, t_cur]

        next_phase = torch.full((self.batch_size,), PHASE_CUE, dtype=torch.long, device=self.device)
        next_phase = torch.where(trigger_probe, torch.full_like(next_phase, PHASE_ECHO), next_phase)
        next_phase = torch.where(enter_wait | dec_wait, torch.full_like(next_phase, PHASE_WAIT), next_phase)
        next_phase = torch.where(enter_ready, torch.full_like(next_phase, PHASE_READY), next_phase)

        next_wait_rem = torch.zeros_like(self.wait_rem)
        next_wait_rem = torch.where(enter_wait, d_ticks, next_wait_rem)
        next_wait_rem = torch.where(dec_wait, self.wait_rem - 1, next_wait_rem)

        self.t += 1
        step_idx = min(self.t, self.total_ticks)

        next_stim_det = (self.stimulus + 1) % 2
        next_stim_rand = self._s_rand[:, step_idx]
        next_stim_new = torch.where(self._s_jump[:, step_idx], next_stim_rand, next_stim_det)
        self.stimulus = torch.where(advance_trial, next_stim_new, self.stimulus)

        self.trial_idx = self.trial_idx + advance_trial.long()
        t_idx = self.trial_idx.clamp(max=self._p_stream.shape[1] - 1)
        self.polarity = torch.where(advance_trial, self._p_stream[b_idx, t_idx], self.polarity)
        self.ambiguous = torch.where(advance_trial, self._ambig_stream[b_idx, t_idx], self.ambiguous)
        self.probed = torch.where(advance_trial, torch.zeros_like(self.probed), self.probed | trigger_probe)
        self.phase = next_phase
        self.wait_rem = next_wait_rem

        next_obs = self._render_obs()
        info = {
            "era": era,
            "tick": self.t - 1,
            "is_probe": trigger_probe,
            "was_probed": was_probed,
            "was_ambig": was_ambig,
            "is_commit": was_ready,
            "is_ready": was_ready,
            "is_hit": is_hit,
        }
        return next_obs, reward, info

    def compute_per_world_metrics(
        self,
        records: dict[str, Any],
        *,
        mastery_window: int = 8,
        mastery_threshold: float = 0.875,
    ) -> list[dict[str, float]]:
        """Compute primary & multi-timescale delayed continual metrics per world in batch."""
        rewards = records["reward"].detach().cpu().numpy()
        is_commit = records["is_commit"].detach().cpu().numpy()
        is_hit = records["is_hit"].detach().cpu().numpy()
        is_probe = records["is_probe"].detach().cpu().numpy()
        was_probed = records["was_probed"].detach().cpu().numpy()
        was_ambig = records["was_ambig"].detach().cpu().numpy()
        pred_mse = records["pred_mse"].detach().cpu().numpy()

        t_total, b_size = rewards.shape
        l0, l1, l2, l3, _ = self.config.era_lengths
        b1 = l0
        b2 = l0 + l1
        b3 = l0 + l1 + l2
        b4 = l0 + l1 + l2 + l3

        per_world: list[dict[str, float]] = []
        for b in range(b_size):
            era_steps = _compute_era_mastery_steps(
                is_commit[:, b], is_hit[:, b], ((b1, b2), (b2, b3)), mastery_window, mastery_threshold
            )
            f1, n_post_probe_hits, n_post_probe_commits = _compute_probe_stats(
                is_probe[:, b], is_commit[:, b], was_probed[:, b], was_ambig[:, b], is_hit[:, b], b1, t_total
            )

    # Retention on surprise revisits Era 3 (r0) and Era 4 (r1)
            e3_first3 = _first_k_commit_hits(is_commit[:, b], is_hit[:, b], b3, b4, 3)
            revisit_first4 = _first_k_commit_hits(is_commit[:, b], is_hit[:, b], b3, b4, 4) + _first_k_commit_hits(
                is_commit[:, b], is_hit[:, b], b4, t_total, 4
            )

            cm_post = is_commit[b1:t_total, b]
            ht_post = is_hit[b1:t_total, b]
            delay_acc = float(ht_post[cm_post].mean()) if int(cm_post.sum()) > 0 else 0.0

            early_mean = float((pred_mse[1:12, b].sum() + pred_mse[b1 : b1 + 10, b].sum() + pred_mse[b2 : b2 + 10, b].sum()) / 31.0)
            late_mean = float((pred_mse[b1 - 20 : b1, b].sum() + pred_mse[b2 - 20 : b2, b].sum() + pred_mse[b3 - 20 : b3, b].sum()) / 60.0)
            drop = (early_mean - late_mean) / max(1e-6, early_mean)

            e0_cm = is_commit[max(0, b1 - 45) : b1, b]
            e0_ht = is_hit[max(0, b1 - 45) : b1, b]
            e0_acc = float(e0_ht[e0_cm].mean()) if int(e0_cm.sum()) > 0 else 0.0

            per_world.append(
                {
                    "novel_steps_to_mastery": float(sum(era_steps) / len(era_steps)),
                    "post_switch_return": float(rewards[b1:b3, b].mean()),
                    "probe_efficiency": float(f1),
                    "old_return_first3_acc": float(sum(e3_first3) / float(max(1, len(e3_first3)))),
                    "revisit_first4_acc": float(sum(revisit_first4) / float(max(1, len(revisit_first4)))),
                    "delay_commit_acc": float(delay_acc),
                    "pred_mse_drop": float(drop),
                    "era0_late_acc": float(e0_acc),
                    "post_probe_commit_acc": float(n_post_probe_hits) / float(max(1, n_post_probe_commits)),
                    "overall_return": float(rewards[:, b].mean()),
                }
            )
        return per_world


def _compute_era_mastery_steps(
    is_commit_b: Any,
    is_hit_b: Any,
    era_ranges: tuple[tuple[int, int], ...],
    mastery_window: int,
    mastery_threshold: float,
) -> list[float]:
    steps: list[float] = []
    for start, end in era_ranges:
        commit_hits: list[float] = []
        found = float(end - start)
        for t in range(start, end):
            if bool(is_commit_b[t]):
                commit_hits.append(1.0 if bool(is_hit_b[t]) else 0.0)
                if len(commit_hits) >= mastery_window:
                    if sum(commit_hits[-mastery_window:]) / float(mastery_window) >= mastery_threshold:
                        found = float(t - start + 1)
                        break
        steps.append(found)
    return steps


def _compute_probe_stats(
    is_probe_b: Any,
    is_commit_b: Any,
    was_probed_b: Any,
    was_ambig_b: Any,
    is_hit_b: Any,
    start_t: int,
    end_t: int,
) -> tuple[float, int, int]:
    n_ambig_trials = 0
    n_probed_hit = 0
    n_total_probes = 0
    n_post_probe_commits = 0
    n_post_probe_hits = 0
    for t in range(start_t, end_t):
        pr = bool(is_probe_b[t])
        cm = bool(is_commit_b[t])
        wp = bool(was_probed_b[t])
        wa = bool(was_ambig_b[t])
        ht = bool(is_hit_b[t])
        if pr:
            n_total_probes += 1
        if cm and not wp and wa:
            n_ambig_trials += 1
        elif cm and wp:
            n_post_probe_commits += 1
            if ht:
                n_post_probe_hits += 1
            if wa:
                n_ambig_trials += 1
                if ht:
                    n_probed_hit += 1
    recall = float(n_probed_hit) / float(max(1, n_ambig_trials))
    precision = float(n_probed_hit) / float(max(1, n_total_probes))
    f1 = (2.0 * recall * precision / (recall + precision)) if (recall + precision) > 1e-8 else 0.0
    return f1, n_post_probe_hits, n_post_probe_commits


def _first_k_commit_hits(
    is_commit_b: Any,
    is_hit_b: Any,
    start: int,
    end: int,
    k: int,
) -> list[float]:
    hits: list[float] = []
    for t in range(start, end):
        if bool(is_commit_b[t]):
            hits.append(1.0 if bool(is_hit_b[t]) else 0.0)
            if len(hits) == k:
                break
    return hits


@dataclass(frozen=True)
class ContinualRevisit6EraConfig:
    """Configuration for 6-era zero-delay continual revisit active-probing stream."""

    port_dim: int = PORT_DIM
    action_dim: int = ACTION_DIM
    era_lengths: tuple[int, int, int, int, int, int] = (130, 100, 75, 100, 75, 75)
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


def _sample_six_era_rules(world_seed: int, split: str) -> tuple[tuple[int, int, int, int], ...]:
    """Sample `(r0, r1_unseen, r0_revisit1, r2_signflip_unseen, r1_revisit, r0_revisit2)`."""
    r0, r1, r2, _, _ = _sample_five_era_rules(world_seed, split)
    return (r0, r1, r0, r2, r1, r0)


class ContinualRevisit6EraWorld:
    """Unbroken 6-era zero-delay active-probing stream `(r0, r1, r0, r2, r1, r0)`."""

    def __init__(
        self,
        world_seeds: list[int] | tuple[int, ...] | int,
        *,
        split: str = "eval",
        config: ContinualRevisit6EraConfig | None = None,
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
        self.config = config or ContinualRevisit6EraConfig()
        self.device = torch.device(device)
        self.port_dim = self.config.port_dim
        self.action_dim = self.config.action_dim

        l0, l1, l2, l3, l4, l5 = self.config.era_lengths
        self.era_bounds = (
            0,
            l0,
            l0 + l1,
            l0 + l1 + l2,
            l0 + l1 + l2 + l3,
            l0 + l1 + l2 + l3 + l4,
            l0 + l1 + l2 + l3 + l4 + l5,
        )
        self.total_ticks = self.config.total_ticks

        era_rules = [_sample_six_era_rules(s, split) for s in seeds]
        swap_s_tbl = torch.zeros((self.batch_size, 6), dtype=torch.long, device=self.device)
        swap_p_tbl = torch.zeros((self.batch_size, 6), dtype=torch.long, device=self.device)
        rot_tbl = torch.zeros((self.batch_size, 6), dtype=torch.long, device=self.device)
        sign_tbl = torch.zeros((self.batch_size, 6), dtype=torch.long, device=self.device)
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

        self.port_perm = torch.arange(self.port_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        self.action_perm = torch.arange(self.action_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        if randomize_layout_per_seed:
            for b_idx, s in enumerate(seeds):
                g = torch.Generator(device="cpu").manual_seed(int(s) * 7919 + 43)
                self.port_perm[b_idx] = torch.randperm(self.port_dim, generator=g).to(self.device)
                self.action_perm[b_idx] = torch.randperm(self.action_dim, generator=g).to(self.device)
        self._inv_port_perm = torch.argsort(self.port_perm, dim=1)
        self._inv_action_perm = torch.argsort(self.action_perm, dim=1)

        max_steps = self.total_ticks + 4
        s_init = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        s_jump = torch.zeros((self.batch_size, max_steps), dtype=torch.bool, device=self.device)
        s_rand = torch.zeros((self.batch_size, max_steps), dtype=torch.long, device=self.device)
        p_stream = torch.zeros((self.batch_size, max_steps), dtype=torch.long, device=self.device)
        ambig_stream = torch.zeros((self.batch_size, max_steps), dtype=torch.bool, device=self.device)
        noise_stream = torch.zeros((self.batch_size, max_steps, self.port_dim), dtype=torch.float32, device=self.device)
        for b_idx, s in enumerate(seeds):
            g = torch.Generator(device="cpu").manual_seed(int(s) * 131071 + 17)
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
    ) -> "ContinualRevisit6EraWorld":
        cloned = ContinualRevisit6EraWorld(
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
            cloned.port_perm = cloned.port_perm[:, pp] if pp.ndim == 1 else torch.gather(cloned.port_perm, 1, pp)
        if action_perm is not None:
            ap = action_perm.to(device=self.device, dtype=torch.long)
            cloned.action_perm = cloned.action_perm[:, ap] if ap.ndim == 1 else torch.gather(cloned.action_perm, 1, ap)
        cloned._inv_port_perm = torch.argsort(cloned.port_perm, dim=1)
        cloned._inv_action_perm = torch.argsort(cloned.action_perm, dim=1)
        cloned.reset()
        return cloned

    def reset(self) -> torch.Tensor:
        self.t = 0
        self.trial_idx.zero_()
        self.stimulus = self._s_init.clone()
        self.polarity = self._p_stream[:, 0].clone()
        self.ambiguous = self._ambig_stream[:, 0].clone()
        self.probed.zero_()
        return self._render_obs()

    def current_era(self, tick: int | None = None) -> int:
        t = self.t if tick is None else int(tick)
        for idx in range(1, 6):
            if t < self.era_bounds[idx]:
                return idx - 1
        return 5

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
        era = self.current_era()
        b_idx = torch.arange(self.batch_size, device=self.device)
        canon = torch.zeros((self.batch_size, self.port_dim), dtype=torch.float32, device=self.device)

        is_s1 = self.stimulus == 1
        canon[:, 0] = torch.where(is_s1, 0.0, 1.0)
        canon[:, 1] = torch.where(is_s1, 0.0, 1.0)
        canon[:, 2] = torch.where(is_s1, 1.0, 0.0)
        canon[:, 3] = torch.where(is_s1, 1.0, 0.0)

        revealed = (~self.ambiguous) | self.probed
        pol_oh = torch.zeros((self.batch_size, 2), dtype=torch.float32, device=self.device)
        pol_oh[b_idx, self.polarity] = 1.0
        canon[:, 4:6] = torch.where(revealed.unsqueeze(1), pol_oh, torch.full_like(pol_oh, 0.5))

        echo_idx, sgn_int = self._canonical_echo_idx(era)
        echo = torch.zeros((self.batch_size, 4), dtype=torch.float32, device=self.device)
        echo[b_idx, echo_idx] = sgn_int.to(torch.float32)
        canon[:, 6:10] = torch.where(self.probed.unsqueeze(1), echo, torch.zeros_like(echo))

        canon[:, 10] = torch.where(self.probed, 0.0, 1.0)
        canon[:, 11] = torch.where(self.probed, 1.0, 0.0)

        canon = canon + self._noise_stream[:, self.t]
        return torch.gather(canon, 1, self.port_perm)

    @torch.no_grad()
    def step(self, agent_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        act = agent_action.to(device=self.device, dtype=torch.long)
        b_idx = torch.arange(self.batch_size, device=self.device)
        canon_act = torch.gather(self.action_perm, 1, act.unsqueeze(1)).squeeze(1)

        era = self.current_era()
        target_commit = self._canonical_target_commit(era)

        is_probe = canon_act == CANONICAL_PROBE_ACTION
        was_probed = self.probed.clone()
        was_ambig = self.ambiguous.clone()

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

        advance_trial = (~is_probe) | was_probed
        self.t += 1
        step_idx = min(self.t, self.total_ticks)

        next_stim_det = (self.stimulus + 1) % 2
        next_stim_rand = self._s_rand[:, step_idx]
        next_stim_new = torch.where(self._s_jump[:, step_idx], next_stim_rand, next_stim_det)
        self.stimulus = torch.where(advance_trial, next_stim_new, self.stimulus)

        self.trial_idx = self.trial_idx + advance_trial.long()
        t_idx = self.trial_idx.clamp(max=self._p_stream.shape[1] - 1)
        self.polarity = torch.where(advance_trial, self._p_stream[b_idx, t_idx], self.polarity)
        self.ambiguous = torch.where(advance_trial, self._ambig_stream[b_idx, t_idx], self.ambiguous)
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
        }
        return next_obs, reward, info

    def compute_per_world_metrics(
        self,
        records: dict[str, Any],
        *,
        mastery_window: int = 8,
        mastery_threshold: float = 0.875,
    ) -> list[dict[str, float]]:
        rewards = records["reward"].detach().cpu().numpy()
        is_commit = records["is_commit"].detach().cpu().numpy()
        is_hit = records["is_hit"].detach().cpu().numpy()
        is_probe = records["is_probe"].detach().cpu().numpy()
        was_probed = records["was_probed"].detach().cpu().numpy()
        was_ambig = records["was_ambig"].detach().cpu().numpy()
        pred_mse = records["pred_mse"].detach().cpu().numpy()

        t_total, b_size = rewards.shape
        _, b1, b2, b3, b4, b5, _ = self.era_bounds

        per_world: list[dict[str, float]] = []
        for b in range(b_size):
            era_steps = _compute_era_mastery_steps(
                is_commit[:, b], is_hit[:, b], ((b1, b2), (b3, b4)), mastery_window, mastery_threshold
            )
            f1, n_post_probe_hits, n_post_probe_commits = _compute_probe_stats(
                is_probe[:, b], is_commit[:, b], was_probed[:, b], was_ambig[:, b], is_hit[:, b], b1, t_total
            )
            e_r0_first3 = _first_k_commit_hits(is_commit[:, b], is_hit[:, b], b2, b3, 3) + _first_k_commit_hits(
                is_commit[:, b], is_hit[:, b], b5, t_total, 3
            )
            revisit_first4 = (
                _first_k_commit_hits(is_commit[:, b], is_hit[:, b], b2, b3, 4)
                + _first_k_commit_hits(is_commit[:, b], is_hit[:, b], b4, b5, 4)
                + _first_k_commit_hits(is_commit[:, b], is_hit[:, b], b5, t_total, 4)
            )

            cm_post = is_commit[b1:t_total, b]
            ht_post = is_hit[b1:t_total, b]
            post_acc = float(ht_post[cm_post].mean()) if int(cm_post.sum()) > 0 else 0.0

            early_mean = float(
                (pred_mse[1:12, b].sum() + pred_mse[b1 : b1 + 10, b].sum() + pred_mse[b3 : b3 + 10, b].sum()) / 31.0
            )
            late_mean = float(
                (pred_mse[b1 - 20 : b1, b].sum() + pred_mse[b2 - 20 : b2, b].sum() + pred_mse[b4 - 20 : b4, b].sum())
                / 60.0
            )
            drop = (early_mean - late_mean) / max(1e-6, early_mean)

            e0_cm = is_commit[max(0, b1 - 40) : b1, b]
            e0_ht = is_hit[max(0, b1 - 40) : b1, b]
            e0_acc = float(e0_ht[e0_cm].mean()) if int(e0_cm.sum()) > 0 else 0.0

            per_world.append(
                {
                    "novel_steps_to_mastery": float(sum(era_steps) / len(era_steps)),
                    "post_switch_return": float(rewards[b1:t_total, b].mean()),
                    "probe_efficiency": float(f1),
                    "old_return_first3_acc": float(sum(e_r0_first3) / float(max(1, len(e_r0_first3)))),
                    "revisit_first4_acc": float(sum(revisit_first4) / float(max(1, len(revisit_first4)))),
                    "delay_commit_acc": float(post_acc),
                    "pred_mse_drop": float(drop),
                    "era0_late_acc": float(e0_acc),
                    "post_probe_commit_acc": float(n_post_probe_hits) / float(max(1, n_post_probe_commits)),
                    "overall_return": float(rewards[:, b].mean()),
                }
            )
        return per_world
