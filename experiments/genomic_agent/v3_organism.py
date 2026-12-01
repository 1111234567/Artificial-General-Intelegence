"""Unified `(P+N+A)` graph dynamics, shunting E/I microsteps, and `MixedHorizonRevisitWorld` (`genomic-agent-v3`).

Dismantles crutches C2 and C3 on top of `v3_genome.py` (C1):
- Zero `outcome_clear_gate`: trial residual activity is cleared endogenously via 2-microstep
  GABAergic shunting inhibition (`tau_eff = tau_step / (1 + shunt_gain * relu(-z_thr))`).
- Single `(B, V, V)` unified directed graph (`V = P + N + A = 81`, `6,332` synapse slots):
  sensory prediction becomes top-down inhibition `I->S` & `M->S`, and every directed edge
  shares one unified single-trace local update equation without block-specific code paths.
- Adult structural turnover: prunes lowest-utility active `I->I` edges and sprouts new `I->I`
  synapses every `turnover_period` ticks strictly under `torch.no_grad()`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F

from .multi_scale_world import (
    PHASE_CUE,
    PHASE_ECHO,
    PHASE_READY,
    PHASE_WAIT,
    _BaseMultiEraCausalWorld,
    _compute_era_mastery_steps,
    _compute_probe_stats,
    _first_k_commit_hits,
    _sample_six_era_rules,
)
from .organism import _smooth_saturate, _v, sample_gumbel_stream
from .v3_genome import (
    BLK_I_TO_I,
    BLK_I_TO_M,
    BLK_I_TO_S,
    BLK_M_TO_I,
    BLK_M_TO_S,
    BLK_S_TO_I,
    V3DevelopedOrganism,
    V3GenomeType,
    V3GenomicConfig,
    build_v3_graph_geometry,
    develop_v3_organism,
    sample_v3_birth_draws,
)
from .world import ACTION_DIM, CANONICAL_PROBE_ACTION, PORT_DIM


@dataclass(frozen=True)
class MixedHorizonRevisitConfig:
    """Configuration for 6-era mixed-horizon continual revisit world (`delay_choices=(0,1,2,4)`)."""

    port_dim: int = PORT_DIM
    action_dim: int = ACTION_DIM
    era_lengths: tuple[int, int, int, int, int, int] = (180, 150, 95, 150, 95, 95)
    delay_choices: tuple[int, ...] = (0, 1, 2, 4)
    ambiguous_prob: float = 0.45
    noise_std: float = 0.025
    distractor_std: float = 0.03
    probe_reward: float = -0.045
    premature_wait_penalty: float = 0.0
    stall_ready_penalty: float = -1.45
    hit_reward: float = 1.0
    blind_miss_penalty: float = -1.25
    clear_miss_penalty: float = -0.80

    @property
    def total_ticks(self) -> int:
        return int(sum(self.era_lengths))


class MixedHorizonRevisitWorld(_BaseMultiEraCausalWorld):
    """6-era continuous stream `(r0, r1, r0, r2, r1, r0)` interleaving zero-delay & blackout trials."""

    def __init__(
        self,
        world_seeds: list[int] | tuple[int, ...] | int,
        *,
        split: str = "eval",
        config: MixedHorizonRevisitConfig | None = None,
        device: torch.device | str = "cpu",
        randomize_layout_per_seed: bool = True,
    ) -> None:
        cfg = config or MixedHorizonRevisitConfig()
        self._init_common(
            world_seeds,
            split=split,
            config=cfg,
            device=device,
            randomize_layout_per_seed=randomize_layout_per_seed,
            rule_sampler=_sample_six_era_rules,
            num_eras=6,
            layout_seed_offset=67,
            stream_seed_offset=23,
            distractor_std=cfg.distractor_std,
        )
        max_steps = self.total_ticks + 4
        choices = tuple(int(c) for c in self.config.delay_choices)
        delay_stream = torch.zeros((self.batch_size, max_steps), dtype=torch.long, device=self.device)
        for b_idx, s in enumerate(self.seeds):
            gd = torch.Generator(device="cpu").manual_seed(int(s) * 262147 + 47)
            c_idx = torch.randint(0, len(choices), (max_steps,), generator=gd)
            delay_stream[b_idx] = torch.tensor([choices[int(i)] for i in c_idx], dtype=torch.long, device=self.device)
        self._delay_stream = delay_stream
        self.phase = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self.wait_rem = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)

    def clone_with_permutations(
        self,
        *,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
    ) -> "MixedHorizonRevisitWorld":
        cloned = MixedHorizonRevisitWorld(
            self.seeds,
            split=self.split,
            config=self.config,
            device=self.device,
            randomize_layout_per_seed=False,
        )
        return self._clone_permutations_into(cloned, port_perm=port_perm, action_perm=action_perm)

    def is_ready_phase(self) -> torch.Tensor:
        """Return mask for ticks entering decision immediately after a blackout wait (`PHASE_READY`)."""
        return self.phase == PHASE_READY

    def reset(self) -> torch.Tensor:
        self._reset_common()
        self.phase.fill_(PHASE_CUE)
        self.wait_rem.zero_()
        return self._render_obs()

    def _current_trial_delay(self) -> torch.Tensor:
        b_idx = torch.arange(self.batch_size, device=self.device)
        t_cur = self.trial_idx.clamp(max=self._delay_stream.shape[1] - 1)
        return self._delay_stream[b_idx, t_cur]

    def _render_obs(self) -> torch.Tensor:
        era = self.current_era()
        b_idx = torch.arange(self.batch_size, device=self.device)
        canon = torch.zeros((self.batch_size, self.port_dim), dtype=torch.float32, device=self.device)

        is_cue = self.phase == PHASE_CUE
        is_echo = self.phase == PHASE_ECHO
        is_wait = self.phase == PHASE_WAIT
        is_ready = self.phase == PHASE_READY
        show_stim = is_cue | is_echo
        d_trial = self._current_trial_delay()
        is_zero_delay = d_trial == 0

        is_s1 = self.stimulus == 1
        stim_vec = torch.zeros((self.batch_size, 4), dtype=torch.float32, device=self.device)
        stim_vec[:, 0] = torch.where(is_s1, 0.0, 1.0)
        stim_vec[:, 1] = torch.where(is_s1, 0.0, 1.0)
        stim_vec[:, 2] = torch.where(is_s1, 1.0, 0.0)
        stim_vec[:, 3] = torch.where(is_s1, 1.0, 0.0)
        canon[:, 0:4] = torch.where(show_stim.unsqueeze(1), stim_vec, torch.zeros_like(stim_vec))

        revealed = show_stim & ((~self.ambiguous) | self.probed)
        pol_oh = torch.zeros((self.batch_size, 2), dtype=torch.float32, device=self.device)
        pol_oh[b_idx, self.polarity] = 1.0
        canon[:, 4:6] = torch.where(revealed.unsqueeze(1), pol_oh, torch.full_like(pol_oh, 0.5))

        echo_idx, sgn_int = self._canonical_echo_idx(era)
        echo = torch.zeros((self.batch_size, 4), dtype=torch.float32, device=self.device)
        echo[b_idx, echo_idx] = sgn_int.to(torch.float32)
        canon[:, 6:10] = torch.where(is_echo.unsqueeze(1), echo, torch.zeros_like(echo))

        # Port 10: stimulus present (cue/echo); Port 11: action commit window open
        canon[:, 10] = torch.where(is_cue, 1.0, torch.where(is_echo, 0.7, 0.0))
        commit_open_zero = (is_cue | is_echo) & is_zero_delay
        canon[:, 11] = torch.where(
            is_ready | commit_open_zero,
            1.0,
            torch.where(is_echo, 0.7, 0.0),
        )

        noise = self._noise_stream[:, self.t]
        assert self._dist_stream is not None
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
        d_ticks = self._current_trial_delay()
        is_zero_d = d_ticks == 0

        was_cue = self.phase == PHASE_CUE
        was_echo = self.phase == PHASE_ECHO
        was_wait = self.phase == PHASE_WAIT
        was_ready = self.phase == PHASE_READY
        was_probed = self.probed.clone()
        was_ambig = self.ambiguous.clone()

        is_probe_act = canon_act == CANONICAL_PROBE_ACTION
        trigger_probe = was_cue & is_probe_act
        zero_commit_cue = was_cue & is_zero_d & (~is_probe_act)
        zero_commit_echo = was_echo & is_zero_d
        is_commit_tick = was_ready | zero_commit_cue | zero_commit_echo

        is_hit = is_commit_tick & (~is_probe_act) & (canon_act == target_commit)
        is_blind_miss = is_commit_tick & (~is_probe_act) & (~is_hit) & was_ambig & (~was_probed)
        commit_rew = torch.where(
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
        reward = torch.where(is_commit_tick, commit_rew, torch.where(was_wait, wait_rew, cue_rew))

        enter_wait = (~is_zero_d) & ((was_cue & (~is_probe_act)) | was_echo)
        dec_wait = was_wait & (self.wait_rem > 1)
        enter_ready = was_wait & (self.wait_rem <= 1)
        advance_trial = is_commit_tick

        next_phase = torch.full((self.batch_size,), PHASE_CUE, dtype=torch.long, device=self.device)
        next_phase = torch.where(trigger_probe, torch.full_like(next_phase, PHASE_ECHO), next_phase)
        next_phase = torch.where(enter_wait | dec_wait, torch.full_like(next_phase, PHASE_WAIT), next_phase)
        next_phase = torch.where(enter_ready, torch.full_like(next_phase, PHASE_READY), next_phase)

        next_wait_rem = torch.zeros_like(self.wait_rem)
        next_wait_rem = torch.where(enter_wait, d_ticks, next_wait_rem)
        next_wait_rem = torch.where(dec_wait, self.wait_rem - 1, next_wait_rem)

        self._advance_trial_streams(advance_trial, b_idx)
        self.probed = torch.where(advance_trial, torch.zeros_like(self.probed), self.probed | trigger_probe)
        self.phase = next_phase
        self.wait_rem = next_wait_rem

        next_obs = self._render_obs()
        info = {
            "era": era,
            "tick": self.t - 1,
            "delay_len": d_ticks,
            "is_probe": trigger_probe,
            "was_probed": was_probed,
            "was_ambig": was_ambig,
            "is_commit": is_commit_tick,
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
        rewards = records["reward"].detach().cpu().numpy()
        is_commit = records["is_commit"].detach().cpu().numpy()
        is_hit = records["is_hit"].detach().cpu().numpy()
        is_probe = records["is_probe"].detach().cpu().numpy()
        was_probed = records["was_probed"].detach().cpu().numpy()
        was_ambig = records["was_ambig"].detach().cpu().numpy()
        pred_mse = records["pred_mse"].detach().cpu().numpy()
        delay_len = records["delay_len"].detach().cpu().numpy()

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
            dl_post = delay_len[b1:t_total, b]
            delay_acc = float(ht_post[cm_post].mean()) if int(cm_post.sum()) > 0 else 0.0
            cm_z0 = cm_post & (dl_post == 0)
            cm_dl = cm_post & (dl_post >= 2)
            z0_acc = float(ht_post[cm_z0].mean()) if int(cm_z0.sum()) > 0 else 0.0
            long_acc = float(ht_post[cm_dl].mean()) if int(cm_dl.sum()) > 0 else 0.0

            early_mean = float(
                (pred_mse[1:12, b].sum() + pred_mse[b1 : b1 + 10, b].sum() + pred_mse[b3 : b3 + 10, b].sum()) / 31.0
            )
            late_mean = float(
                (pred_mse[b1 - 20 : b1, b].sum() + pred_mse[b2 - 20 : b2, b].sum() + pred_mse[b4 - 20 : b4, b].sum())
                / 60.0
            )
            drop = (early_mean - late_mean) / max(1e-6, early_mean)

            e0_cm = is_commit[max(0, b1 - 45) : b1, b]
            e0_ht = is_hit[max(0, b1 - 45) : b1, b]
            e0_acc = float(e0_ht[e0_cm].mean()) if int(e0_cm.sum()) > 0 else 0.0

            per_world.append(
                {
                    "novel_steps_to_mastery": float(sum(era_steps) / len(era_steps)),
                    "post_switch_return": float(rewards[b1:t_total, b].mean()),
                    "probe_efficiency": float(f1),
                    "old_return_first3_acc": float(sum(e_r0_first3) / float(max(1, len(e_r0_first3)))),
                    "revisit_first4_acc": float(sum(revisit_first4) / float(max(1, len(revisit_first4)))),
                    "delay_commit_acc": float(delay_acc),
                    "zero_delay_commit_acc": float(z0_acc),
                    "long_delay_commit_acc": float(long_acc),
                    "pred_mse_drop": float(drop),
                    "era0_late_acc": float(e0_acc),
                    "post_probe_commit_acc": float(n_post_probe_hits) / float(max(1, n_post_probe_commits)),
                    "overall_return": float(rewards[:, b].mean()),
                }
            )
        return per_world


@dataclass
class V3OrganismState:
    """Mutable unified-graph neural, neuromodulatory, synaptic, and structural state."""

    h: torch.Tensor
    h_avg: torch.Tensor
    b_homeo: torch.Tensor
    m: torch.Tensor
    r_avg: torch.Tensor
    err_ema: torch.Tensor
    err_var_ema: torch.Tensor
    h_rew_avg: torch.Tensor
    h_rew_var: torch.Tensor
    prev_read_feat: torch.Tensor
    active_mask: torch.Tensor
    W_init: torch.Tensor
    W_delta: torch.Tensor
    E_trace: torch.Tensor
    U_struct: torch.Tensor
    prev_x_pred: torch.Tensor
    prev_h: torch.Tensor
    prev_action_onehot: torch.Tensor
    prev_logits: torch.Tensor
    t_step: int = 0
    turnover_events: int = 0

    def detach(self) -> "V3OrganismState":
        return V3OrganismState(
            h=self.h.detach(),
            h_avg=self.h_avg.detach(),
            b_homeo=self.b_homeo.detach(),
            m=self.m.detach(),
            r_avg=self.r_avg.detach(),
            err_ema=self.err_ema.detach(),
            err_var_ema=self.err_var_ema.detach(),
            h_rew_avg=self.h_rew_avg.detach(),
            h_rew_var=self.h_rew_var.detach(),
            prev_read_feat=self.prev_read_feat.detach(),
            active_mask=self.active_mask.detach(),
            W_init=self.W_init.detach(),
            W_delta=self.W_delta.detach(),
            E_trace=self.E_trace.detach(),
            U_struct=self.U_struct.detach(),
            prev_x_pred=self.prev_x_pred.detach(),
            prev_h=self.prev_h.detach(),
            prev_action_onehot=self.prev_action_onehot.detach(),
            prev_logits=self.prev_logits.detach(),
            t_step=self.t_step,
            turnover_events=self.turnover_events,
        )


def init_v3_state(org: V3DevelopedOrganism, batch_size: int) -> V3OrganismState:
    """Initialize newborn unified-graph state with zero plastic deltas."""
    dev = org.W_init.device
    p = org.config.port_dim
    n = org.num_neurons
    a = org.config.action_dim
    v = p + n + a
    b = int(batch_size)
    bat = org.is_batched

    act_m = _v(org.active_mask_init, bat).expand(b, v, v).clone()
    w_init_b = _v(org.W_init, bat).expand(b, v, v).clone()

    return V3OrganismState(
        h=torch.zeros((b, n), dtype=torch.float32, device=dev),
        h_avg=torch.zeros((b, n), dtype=torch.float32, device=dev),
        b_homeo=torch.zeros((b, n), dtype=torch.float32, device=dev),
        m=torch.zeros((b, org.config.mod_dim), dtype=torch.float32, device=dev),
        r_avg=torch.zeros((b, 1), dtype=torch.float32, device=dev),
        err_ema=torch.zeros((b, 1), dtype=torch.float32, device=dev),
        err_var_ema=torch.full((b, p), 0.10, dtype=torch.float32, device=dev),
        h_rew_avg=torch.zeros((b, n), dtype=torch.float32, device=dev),
        h_rew_var=torch.full((b, n), 0.04, dtype=torch.float32, device=dev),
        prev_read_feat=torch.zeros((b, n), dtype=torch.float32, device=dev),
        active_mask=act_m,
        W_init=w_init_b,
        W_delta=torch.zeros((b, v, v), dtype=torch.float32, device=dev),
        E_trace=torch.zeros((b, v, v), dtype=torch.float32, device=dev),
        U_struct=torch.zeros((b, n, n), dtype=torch.float32, device=dev),
        prev_x_pred=torch.zeros((b, p), dtype=torch.float32, device=dev),
        prev_h=torch.zeros((b, n), dtype=torch.float32, device=dev),
        prev_action_onehot=torch.zeros((b, a), dtype=torch.float32, device=dev),
        prev_logits=torch.zeros((b, a), dtype=torch.float32, device=dev),
        t_step=0,
        turnover_events=0,
    )


def _apply_v3_homo_mod_mlp(
    org: V3DevelopedOrganism,
    h_new: torch.Tensor,
    prev_reward: torch.Tensor,
    rpe: torch.Tensor,
) -> torch.Tensor:
    b = int(h_new.shape[0])
    bat = org.is_batched
    h_mean = h_new.mean(dim=-1, keepdim=True)
    h_std = torch.sqrt(torch.mean((h_new - h_mean) ** 2, dim=-1, keepdim=True) + 1e-6)
    h_abs_mean = h_new.abs().mean(dim=-1, keepdim=True)
    feat = torch.cat([h_mean, h_std, h_abs_mean, prev_reward.unsqueeze(-1), rpe], dim=-1)  # (B, 5)
    w1 = _v(org.homo_mod_w1, bat).expand(b, -1, -1)
    b1 = _v(org.homo_mod_b1, bat).expand(b, -1)
    w2 = _v(org.homo_mod_w2, bat).expand(b, -1, -1)
    b2 = _v(org.homo_mod_b2, bat).expand(b, -1)
    hid = torch.tanh(torch.bmm(w1, feat.unsqueeze(-1)).squeeze(-1) + b1)
    out = torch.bmm(w2, hid.unsqueeze(-1)).squeeze(-1) + b2
    gain = _v(org.homo_mod_rule_gain, bat).reshape(-1, 1).expand(b, 1)
    return gain * out


def _apply_v3_homo_edge_mlp(
    org: V3DevelopedOrganism,
    e_trace: torch.Tensor,
    outer: torch.Tensor,
    w_delta: torch.Tensor,
    pre_denom: torch.Tensor,
    m_new: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, v, _ = w_delta.shape
    bat = org.is_batched
    inv_d = 1.0 / pre_denom
    m0 = m_new[:, 0, None, None].expand(b, v, v)
    m1 = m_new[:, 1, None, None].expand(b, v, v)
    m2 = m_new[:, 2, None, None].expand(b, v, v)
    feat = torch.stack([e_trace, outer, w_delta, inv_d, m0, m1, m2], dim=-1).view(b, v * v, 7)
    w1 = _v(org.homo_edge_w1, bat).expand(b, -1, -1).transpose(1, 2)
    b1 = _v(org.homo_edge_b1, bat).expand(b, -1).unsqueeze(1)
    w2 = _v(org.homo_edge_w2, bat).expand(b, -1, -1).transpose(1, 2)
    b2 = _v(org.homo_edge_b2, bat).expand(b, -1).unsqueeze(1)
    hid = torch.tanh(torch.bmm(feat, w1) + b1)
    out = (torch.bmm(hid, w2) + b2).view(b, v, v, 2)
    return out[:, :, :, 0], out[:, :, :, 1]


@torch.no_grad()
def _apply_adult_structural_turnover(
    org: V3DevelopedOrganism,
    active_mask: torch.Tensor,
    w_init: torch.Tensor,
    w_delta: torch.Tensor,
    e_trace: torch.Tensor,
    u_struct: torch.Tensor,
    t_step: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Prune lowest-utility `I->I` edges and sprout new off-diagonal `I->I` edges keeping edge count."""
    b, v, _ = active_mask.shape
    p = org.config.port_dim
    n = org.num_neurons
    i_sl = slice(p, p + n)
    bat = org.is_batched

    rate_b = _v(org.struct_turnover_rate, bat).reshape(-1).expand(b)
    if float(rate_b.max().item()) <= 1e-6:
        return active_mask, w_init, w_delta, e_trace, u_struct, 0

    dev = active_mask.device
    ii_mask = active_mask[:, i_sl, i_sl] > 0.5  # (B, N, N)
    eye_zero = torch.ones((n, n), dtype=torch.bool, device=dev)
    eye_zero.fill_diagonal_(False)

    act_3d = ii_mask & eye_zero.unsqueeze(0)
    inact_3d = (~ii_mask) & eye_zero.unsqueeze(0)
    act_flat = act_3d.reshape(b, n * n)
    inact_flat = inact_3d.reshape(b, n * n)
    n_act = act_flat.sum(dim=-1)
    n_inact = inact_flat.sum(dim=-1)

    k_raw = torch.round(rate_b * n_act.to(torch.float32)).to(torch.long)
    k_turn = torch.where(rate_b > 1e-6, k_raw.clamp(min=1), torch.zeros_like(k_raw))
    k_turn = torch.minimum(torch.minimum(k_turn, n_act), n_inact)
    k_max = int(k_turn.max().item())
    if k_max <= 0:
        return active_mask, w_init, w_delta, e_trace, u_struct, 0

    # Sample fresh newborn structural draws purely from `(birth_seed, t_step)` so S/M dual_perm invariant
    g = torch.Generator(device="cpu").manual_seed(int(org.birth_seed) * 1009 + int(t_step) * 313 + 7)
    u_rand = torch.rand((n, n), generator=g, dtype=torch.float32).to(dev)
    z_rand = torch.randn((n, n), generator=g, dtype=torch.float32).to(dev)

    p_conn_ii = _v(org.conn_prob, bat)[:, i_sl, i_sl].expand(b, n, n)
    init_std_ii = _v(org.init_std, bat)[:, i_sl, i_sl].expand(b, n, n)
    ei_ii = _v(org.ei_sign, bat)[:, i_sl].expand(b, n)
    mag_ii = _v(org.init_mag, bat)[:, i_sl].expand(b, n)
    exp_fan_in = p_conn_ii.sum(dim=-1, keepdim=True).clamp(min=1.0).sqrt()
    signed_mag = (mag_ii * ei_ii).unsqueeze(1).expand(b, n, n)

    u_score = torch.where(act_flat, u_struct.reshape(b, n * n), torch.full((b, n * n), 1e9, device=dev))
    _, top_prune_idx = torch.topk(u_score, k=k_max, dim=-1, largest=False)
    valid_k = torch.arange(k_max, device=dev).unsqueeze(0) < k_turn.unsqueeze(1)
    prune_flat = torch.zeros((b, n * n), dtype=torch.bool, device=dev)
    prune_flat.scatter_(1, top_prune_idx, valid_k)
    prune_3d = prune_flat.view(b, n, n) & act_3d

    sprout_score = torch.where(
        inact_flat,
        (p_conn_ii * (0.3 + u_struct) * (0.5 + 0.5 * u_rand)).reshape(b, n * n),
        torch.full((b, n * n), -1.0, device=dev),
    )
    _, top_sprout_idx = torch.topk(sprout_score, k=k_max, dim=-1, largest=True)
    sprout_flat = torch.zeros((b, n * n), dtype=torch.bool, device=dev)
    sprout_flat.scatter_(1, top_sprout_idx, valid_k)
    sprout_3d = sprout_flat.view(b, n, n) & inact_3d

    mean_u = (u_struct * act_3d.to(torch.float32)).sum(dim=(1, 2), keepdim=True) / n_act.view(b, 1, 1).clamp(min=1).to(
        torch.float32
    )
    sprout_w_all = ((mag_ii.unsqueeze(1) + z_rand.abs().unsqueeze(0) * init_std_ii * 0.6) * ei_ii.unsqueeze(1)) / exp_fan_in

    new_mask = active_mask.clone()
    new_w_init = w_init.clone()
    new_w_delta = w_delta.clone()
    new_e = e_trace.clone()

    turn_any = prune_3d | sprout_3d
    new_mask[:, i_sl, i_sl] = torch.where(
        prune_3d,
        torch.zeros_like(u_struct),
        torch.where(sprout_3d, torch.ones_like(u_struct), active_mask[:, i_sl, i_sl]),
    )
    new_w_init[:, i_sl, i_sl] = torch.where(
        prune_3d,
        torch.zeros_like(u_struct),
        torch.where(sprout_3d, sprout_w_all, w_init[:, i_sl, i_sl]),
    )
    new_w_delta[:, i_sl, i_sl] = torch.where(turn_any, torch.zeros_like(u_struct), w_delta[:, i_sl, i_sl])
    new_e[:, i_sl, i_sl] = torch.where(turn_any, torch.zeros_like(u_struct), e_trace[:, i_sl, i_sl])
    new_u = torch.where(
        prune_3d,
        torch.zeros_like(u_struct),
        torch.where(sprout_3d, mean_u.expand(b, n, n), u_struct),
    )

    return new_mask, new_w_init, new_w_delta, new_e, new_u, 1


def step_v3_organism(
    org: V3DevelopedOrganism,
    state: V3OrganismState,
    x_t: torch.Tensor,
    prev_reward: torch.Tensor,
    *,
    plastic: bool = True,
    use_world_pred: bool = True,
    enable_turnover: bool = True,
    gumbel_noise: torch.Tensor | None = None,
    pred_err_override: torch.Tensor | None = None,
    deterministic: bool = False,
    detach_pred_from_h: bool = True,
    lesion_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, V3OrganismState, dict[str, torch.Tensor]]:
    """Advance unified-graph `v3` organism 1 tick (zero `outcome_clear_gate`, single edge equation)."""
    b = int(x_t.shape[0])
    p = org.config.port_dim
    n = org.num_neurons
    a = org.config.action_dim
    s_sl = slice(0, p)
    i_sl = slice(p, p + n)
    m_sl = slice(p + n, p + n + a)
    bat = org.is_batched

    # 1. Top-down sensory prediction error + immediate neuromodulatory pulse for E/I reset
    if use_world_pred and state.t_step > 0:
        pred_err = pred_err_override if pred_err_override is not None else (x_t - state.prev_x_pred)
        pe2 = pred_err * pred_err
        pred_mse_t = torch.mean(pe2.to(torch.float64), dim=-1).to(x_t.dtype)
        norm_surp = F.relu(pe2 / (state.err_var_ema + 0.02) - 1.0).to(torch.float64).mean(dim=-1, keepdim=True).to(x_t.dtype)
        err_var_ema_new = 0.92 * state.err_var_ema + 0.08 * pe2
        err_norm = torch.sqrt(pred_mse_t.unsqueeze(-1) + 1e-8) * _v(org.pred_err_scale, bat)
        err_ema_new = 0.88 * state.err_ema + 0.12 * err_norm
        surprise_signal = err_norm + 0.6 * norm_surp + 1.2 * F.relu(err_norm - state.err_ema)
    else:
        pred_err = torch.zeros_like(x_t)
        pred_mse_t = torch.zeros((b,), dtype=x_t.dtype, device=x_t.device)
        err_norm = torch.zeros((b, 1), dtype=x_t.dtype, device=x_t.device)
        err_ema_new = state.err_ema
        err_var_ema_new = state.err_var_ema
        surprise_signal = err_norm

    ev_any = (prev_reward.abs() > 0.005).to(x_t.dtype).unsqueeze(-1)
    rew_col = prev_reward.unsqueeze(-1)
    m_alpha = _v(org.mod_alpha, bat)
    rpe_in = rew_col - state.r_avg
    m_emit_i = _v(org.mod_emit_proj, bat)[:, i_sl, :]
    m_pop_prev = torch.bmm(state.h.unsqueeze(1), m_emit_i.expand(b, -1, -1)).squeeze(1) / math.sqrt(float(n))
    rew_vec_3 = torch.cat([rew_col, rew_col, rew_col.abs()], dim=-1)
    rpe_sal = rew_col.abs() * rpe_in.abs()
    rpe_vec_3 = torch.cat([rpe_in, rpe_in, rpe_sal], dim=-1)
    m_soma_drive = (
        m_pop_prev
        + rew_vec_3 * _v(org.mod_from_reward, bat)
        + rpe_vec_3 * _v(org.mod_from_rpe, bat)
        + surprise_signal * _v(org.mod_from_surprise, bat)
        + _v(org.mod_bias, bat)
    )
    m_soma = (1.0 - m_alpha) * state.m + m_alpha * torch.tanh(m_soma_drive)

    # 2. Three-phase cortical gamma E/I cycle (no outcome_clear_gate crutch C2)
    w_eff_cur = state.W_init + state.W_delta
    i_sens = torch.bmm(w_eff_cur[:, i_sl, s_sl].to(torch.float64), x_t.to(torch.float64).unsqueeze(-1)).squeeze(-1).to(x_t.dtype)
    i_eff = torch.bmm(w_eff_cur[:, i_sl, m_sl].to(torch.float64), state.prev_action_onehot.to(torch.float64).unsqueeze(-1)).squeeze(-1).to(x_t.dtype)
    i_surprise = surprise_signal * _v(org.surprise_drive_gate, bat)[:, i_sl]
    mod_mem_i = _v(org.mod_mem_gain, bat)[:, i_sl, :].expand(b, -1, -1).transpose(-1, -2)
    i_mod = torch.bmm(m_soma.unsqueeze(1), mod_mem_i).squeeze(1)
    bias_i = _v(org.intrinsic_bias, bat)[:, i_sl] + state.b_homeo

    tau_i = _v(org.tau, bat)[:, i_sl]
    gain_i = _v(org.gain, bat)[:, i_sl]
    shunt_i = _v(org.shunt_gain, bat)[:, i_sl]
    lat_inh = _v(org.lat_inh_gain, bat)
    lat_std = _v(org.lat_std_gain, bat)
    ei_i = _v(org.ei_sign, bat)[:, i_sl]
    p_exc = 0.5 * (1.0 + ei_i).unsqueeze(1)
    w_ii_raw = w_eff_cur[:, i_sl, i_sl]
    w_rec_ii = p_exc * F.relu(w_ii_raw) - (1.0 - p_exc) * F.relu(-w_ii_raw)

    # Phase 1: Single-soma fast-RC phasic interneuron recruitment above rheobase (slow cells cannot fire fast reset)
    fast_rc = (1.0 - tau_i) * (1.0 - tau_i)
    d_phasic = gain_i * (i_mod + i_surprise - _v(org.shunt_rheobase, bat))
    h_phasic = fast_rc * torch.tanh(F.relu(d_phasic))
    if lesion_mask is not None:
        h_phasic = h_phasic * lesion_mask

    # Phase 2: Pure recurrent GABAergic shunting conductance + mild local refractory leak (zero excitatory cancellation)
    g_gaba = torch.bmm(F.relu(-w_rec_ii), h_phasic.unsqueeze(-1)).squeeze(-1)
    shunt = shunt_i * (g_gaba + 0.04 * h_phasic)
    h_carried = (tau_i / (1.0 + shunt)) * state.h
    if lesion_mask is not None:
        h_carried = h_carried * lesion_mask

    # Phase 3: Clean bottom-up sensory + efference + arousal + recurrent somatic integration
    i_rec = torch.bmm(w_rec_ii, h_carried.unsqueeze(-1)).squeeze(-1)
    drive = gain_i * (i_rec + i_sens + i_eff + 0.35 * (i_mod + i_surprise) + bias_i)
    d_mean = drive.mean(dim=-1, keepdim=True)
    d_std = torch.sqrt(torch.mean((drive - d_mean) ** 2, dim=-1, keepdim=True) + 1e-6)
    z_thr = drive - lat_inh * F.relu(d_mean) - lat_std * d_std
    write_gain = 0.55 + 0.45 * (1.0 - tau_i)
    h_new = _smooth_saturate(h_carried + write_gain * torch.tanh(F.relu(z_thr)), core=1.2)
    if lesion_mask is not None:
        h_new = h_new * lesion_mask

    h_avg_new = 0.95 * state.h_avg + 0.05 * h_new
    b_homeo_new = _smooth_saturate(
        state.b_homeo + _v(org.homeo_rate, bat)[:, i_sl] * (_v(org.homeo_target, bat)[:, i_sl] - h_avg_new),
        core=1.5,
    )

    dh_prev = state.prev_h - state.h_rew_avg
    h_rew_avg_new = (1.0 - 0.08 * ev_any) * state.h_rew_avg + 0.08 * ev_any * state.prev_h
    h_rew_var_new = (1.0 - 0.08 * ev_any) * state.h_rew_var + 0.08 * ev_any * (dh_prev * dh_prev)
    dh_cur = h_new - h_rew_avg_new
    var_pop = h_rew_var_new.mean(dim=-1, keepdim=True)
    denom = torch.sqrt(float(n) * (0.25 * h_rew_var_new + 0.75 * var_pop) + 1e-2)
    z_cur = 0.70 * torch.tanh(dh_cur / denom)
    read_feat_cur = z_cur + (0.30 / math.sqrt(float(n))) * h_new

    # 3. Complete 3D neuromodulator update (with TD V_next estimate from I->M and arousal ch2)
    v_next_est = torch.bmm(w_eff_cur[:, m_sl, i_sl], read_feat_cur.unsqueeze(-1)).squeeze(-1).max(dim=-1).values
    td_col = (prev_reward + _v(org.td_gamma, bat).squeeze(-1) * v_next_est).unsqueeze(-1)
    rpe = td_col - state.r_avg
    r_avg_decay = _v(org.reward_pred_decay, bat) * ev_any
    r_avg_new = (1.0 - r_avg_decay) * state.r_avg + r_avg_decay * rew_col
    m_pop = torch.bmm(h_new.unsqueeze(1), m_emit_i.expand(b, -1, -1)).squeeze(1) / math.sqrt(float(n))
    m_drive = (
        m_pop
        + torch.cat([td_col, td_col, rew_col.abs()], dim=-1) * _v(org.mod_from_reward, bat)
        + torch.cat([rpe, rpe, rpe_sal], dim=-1) * _v(org.mod_from_rpe, bat)
        + surprise_signal * _v(org.mod_from_surprise, bat)
        + _v(org.mod_bias, bat)
    )
    if org.homo_mod_w1 is not None:
        m_drive = m_drive + _apply_v3_homo_mod_mlp(org, h_new, prev_reward, rpe)
    m_new = (1.0 - m_alpha) * state.m + m_alpha * torch.tanh(m_drive)

    # 4. Single unified (B, V, V) edge plasticity rule across all 6,332 graph slots
    act_ii = state.active_mask[:, i_sl, i_sl] > 0.5
    u_active = (w_rec_ii * (state.h + h_phasic).unsqueeze(1)).abs() + 0.35 * state.W_delta[:, i_sl, i_sl].abs()
    u_cand = (h_new.unsqueeze(2) * (h_phasic + state.prev_h).unsqueeze(1)).abs()
    u_struct_new = 0.98 * state.U_struct + 0.02 * torch.where(act_ii, u_active, u_cand)
    active_mask_new = state.active_mask
    w_init_new = state.W_init
    turnover_delta = 0

    if plastic and state.t_step > 0:
        sig_pre_raw = torch.cat([x_t, state.prev_h, state.prev_action_onehot], dim=-1)  # (B, V)
        sig_pre_std = torch.cat([x_t, state.prev_read_feat, state.prev_action_onehot], dim=-1)
        sig_post = torch.cat([pred_err, h_new, state.prev_action_onehot], dim=-1)

        g_std = _v(org.post_std_pre, bat).unsqueeze(-1)  # (1 or B, V, 1)
        pre_for_v = (1.0 - g_std) * sig_pre_raw.unsqueeze(1) + g_std * sig_pre_std.unsqueeze(1)  # (B, V, V)

        raw_h_norm = (state.prev_h * state.prev_h).sum(dim=-1, keepdim=True).clamp(min=1.0)
        std_h_norm = (state.prev_read_feat * state.prev_read_feat).sum(dim=-1, keepdim=True).clamp(min=0.25)
        i_norm_v = (1.0 - _v(org.post_std_pre, bat)) * raw_h_norm + _v(org.post_std_pre, bat) * std_h_norm  # (B, V)
        src_ones = torch.ones((b, 1, p), dtype=x_t.dtype, device=x_t.device).expand(b, s_sl.stop + n + a, p)
        src_ones_m = torch.ones((b, 1, a), dtype=x_t.dtype, device=x_t.device).expand(b, s_sl.stop + n + a, a)
        src_i_blk = i_norm_v.unsqueeze(-1).expand(b, -1, n)
        src_norm_mat = torch.cat([src_ones, src_i_blk, src_ones_m], dim=-1)  # (B, V, V)
        g_norm = _v(org.post_norm_pre, bat).unsqueeze(-1)
        pre_denom = 1.0 + g_norm * (src_norm_mat - 1.0)

        em_node = _v(org.post_elig_mode, bat).unsqueeze(-1)
        outer = sig_post.unsqueeze(2) * pre_for_v - em_node * _v(org.hebb_thresh, bat).unsqueeze(-1)
        lam = _v(org.elig_lambda, bat)
        elig_in_gain = 1.0 - em_node * lam
        e_trace_new = (lam * state.E_trace + elig_in_gain * outer) * active_mask_new

        pms = _v(org.post_mod_scale, bat)  # (1 or B, V, 3)
        emg = _v(org.edge_mod_gain, bat)   # (1 or B, V, V, 3)
        m_weighted = m_new.unsqueeze(1) * pms  # (B, V, 3)
        if emg.shape[0] == 1 and b > 1:
            mod_dot = torch.einsum("bvk,vuk->bvu", m_weighted, emg[0])
        else:
            mod_dot = torch.einsum("bvk,bvuk->bvu", m_weighted, emg)

        prev_v_chosen = (state.prev_logits * state.prev_action_onehot).to(torch.float64).sum(dim=-1, keepdim=True).to(x_t.dtype)
        peg = _v(org.post_ev_gate, bat).unsqueeze(-1)
        damp_term = peg * _v(org.act_val_damp, bat).unsqueeze(-1) * prev_v_chosen.unsqueeze(-1)
        mod_raw = mod_dot - damp_term
        mod_eff = em_node * torch.tanh(mod_raw) + (1.0 - em_node) * mod_raw
        ev_factor = 1.0 - peg * (1.0 - ev_any.unsqueeze(-1))
        mod_gated = ev_factor * mod_eff

        ctg = _v(org.const_teach_gain, bat)
        drive_factor = ctg + (1.0 - (ctg / 1.25).clamp(0.0, 1.0)) * mod_gated

        bgm = _v(org.burst_gate_mix, bat)
        plast_act = bgm * ev_any.unsqueeze(-1) + (1.0 - bgm)
        ed_logit = _v(org.edge_decay_logit, bat)
        ed_base = _v(org.edge_decay, bat)

        if org.homo_edge_w1 is not None:
            rg_edge = _v(org.homo_edge_rule_gain, bat).reshape(-1, 1, 1).expand(b, 1, 1)
            eo_drive, eo_dec = _apply_v3_homo_edge_mlp(org, e_trace_new, outer, state.W_delta, pre_denom, m_new)
            drive_factor = drive_factor + ev_factor * rg_edge * eo_drive
            ed_eff_base = 0.55 + 0.449 * torch.sigmoid(ed_logit + rg_edge * eo_dec)
        else:
            ed_eff_base = ed_base

        decay_eff = 1.0 - plast_act * (1.0 - ed_eff_base)
        lr_eff = (_v(org.node_lr_scale, bat).unsqueeze(-1) * _v(org.edge_lr, bat)) / pre_denom
        w_delta_new = (
            _smooth_saturate(
                decay_eff * state.W_delta
                + lr_eff * drive_factor * e_trace_new
                - _v(org.oja_decay, bat) * (sig_post * sig_post).unsqueeze(2) * state.W_delta
            )
            * active_mask_new
        )

        # Structural rewiring only in gradient-free adult/SNES execution (never breaks chunk autograd)
        if (
            enable_turnover
            and (not torch.is_grad_enabled())
            and org.config.turnover_period > 0
            and (state.t_step % org.config.turnover_period == 0)
        ):
            active_mask_new, w_init_new, w_delta_new, e_trace_new, u_struct_new, turnover_delta = (
                _apply_adult_structural_turnover(
                    org,
                    active_mask_new,
                    w_init_new,
                    w_delta_new,
                    e_trace_new,
                    u_struct_new,
                    state.t_step,
                )
            )
    else:
        e_trace_new = state.E_trace
        w_delta_new = state.W_delta

    # 5. Policy readout & top-down next-step sensory prediction on unified graph
    w_eff_new = w_init_new + w_delta_new
    logits = torch.bmm(w_eff_new[:, m_sl, i_sl], read_feat_cur.unsqueeze(-1)).squeeze(-1)
    scaled_logits = logits / _v(org.action_temp, bat)
    pi = F.softmax(scaled_logits, dim=-1)
    log_pi = F.log_softmax(scaled_logits, dim=-1)

    if deterministic:
        action = torch.argmax(scaled_logits, dim=-1)
    elif gumbel_noise is not None:
        action = torch.argmax(log_pi + gumbel_noise, dim=-1)
    else:
        u = torch.rand_like(pi).clamp_(1e-6, 1.0 - 1e-6)
        g = -torch.log(-torch.log(u))
        action = torch.argmax(log_pi + g, dim=-1)

    action_onehot = F.one_hot(action, num_classes=a).to(torch.float32)
    if use_world_pred:
        h_pred_in = h_new.detach() if detach_pred_from_h else h_new
        x_hat_next = (
            torch.bmm(w_eff_new[:, s_sl, i_sl], h_pred_in.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(w_eff_new[:, s_sl, m_sl].to(torch.float64), action_onehot.to(torch.float64).unsqueeze(-1)).squeeze(-1).to(x_t.dtype)
        )
    else:
        x_hat_next = torch.zeros_like(x_t)

    next_state = V3OrganismState(
        h=h_new,
        h_avg=h_avg_new,
        b_homeo=b_homeo_new,
        m=m_new,
        r_avg=r_avg_new,
        err_ema=err_ema_new,
        err_var_ema=err_var_ema_new,
        h_rew_avg=h_rew_avg_new,
        h_rew_var=h_rew_var_new,
        prev_read_feat=read_feat_cur,
        active_mask=active_mask_new,
        W_init=w_init_new,
        W_delta=w_delta_new,
        E_trace=e_trace_new,
        U_struct=u_struct_new,
        prev_x_pred=x_hat_next,
        prev_h=h_new,
        prev_action_onehot=action_onehot,
        prev_logits=logits,
        t_step=state.t_step + 1,
        turnover_events=state.turnover_events + turnover_delta,
    )
    aux = {
        "pred_mse_t": pred_mse_t,
        "logits": logits,
        "shunt_mean": shunt.mean(),
    }
    return action, pi, log_pi, x_hat_next, next_state, aux


def compute_v3_per_world_metrics(world: Any, records: dict[str, Any]) -> list[dict[str, float]]:
    """Compute metrics cleanly across `MixedHorizonRevisitWorld`, `MultiScaleCausalWorld`, and `CompositionalCausalWorld`."""
    if hasattr(world, "compute_per_world_metrics"):
        rows = world.compute_per_world_metrics(records)
        for r in rows:
            r.setdefault("zero_delay_commit_acc", r.get("post_probe_commit_acc", 0.0))
            r.setdefault("long_delay_commit_acc", r.get("delay_commit_acc", 0.0))
        return rows
    from .v2_organism import compute_v2_per_world_metrics

    rows = compute_v2_per_world_metrics(world, records)
    for r in rows:
        r.setdefault("zero_delay_commit_acc", r["post_probe_commit_acc"])
        r.setdefault("long_delay_commit_acc", r["delay_commit_acc"])
    return rows


def run_v3_embryonic_rollout(
    genome: V3GenomeType,
    world: Any,
    *,
    birth_seed: int,
    trunc_len: int = 50,
    use_world_pred: bool = True,
    plastic: bool = True,
    gumbel_stream: torch.Tensor | None = None,
    gamma: float = 0.80,
    on_chunk_loss: Any = None,
    detach_pred_from_h: bool = True,
) -> tuple[list[torch.Tensor], dict[str, float]]:
    """Run differentiable truncated Meta-TBPTT on development seeds (`5101..5105`)."""
    dev = next(genome.parameters()).device
    draws = sample_v3_birth_draws(
        genome.config.num_neurons,
        world.port_dim,
        world.action_dim,
        birth_seed=birth_seed,
        device=dev,
    )
    org = develop_v3_organism(genome, birth_seed=birth_seed, device=dev, straight_through=True, birth_draws=draws)
    b_size = world.batch_size
    state = init_v3_state(org, b_size)
    x_t = world.reset().to(dev)
    prev_reward = torch.zeros((b_size,), dtype=torch.float32, device=dev)

    t_total = world.total_ticks
    if gumbel_stream is None:
        gumbel_stream = sample_gumbel_stream(t_total, b_size, world.action_dim, seed=birth_seed + 101, device=dev)

    all_rewards: list[torch.Tensor] = []
    all_pred_mses: list[torch.Tensor] = []
    rec_eras: list[int] = []
    rec_is_commit: list[torch.Tensor] = []
    rec_is_hit: list[torch.Tensor] = []
    rec_is_probe: list[torch.Tensor] = []
    rec_was_probed: list[torch.Tensor] = []
    rec_was_ambig: list[torch.Tensor] = []
    rec_is_ready: list[torch.Tensor] = []
    rec_delay_len: list[torch.Tensor] = []

    chunk_losses: list[torch.Tensor] = []
    chunk_log_pis: list[torch.Tensor] = []
    chunk_entropies: list[torch.Tensor] = []
    chunk_pred_mses: list[torch.Tensor] = []
    chunk_rewards: list[torch.Tensor] = []

    for t in range(t_total):
        action, pi, log_pi, x_hat_next, state, aux = step_v3_organism(
            org,
            state,
            x_t,
            prev_reward,
            plastic=plastic,
            use_world_pred=use_world_pred,
            enable_turnover=False,
            gumbel_noise=gumbel_stream[t],
            detach_pred_from_h=detach_pred_from_h,
        )
        next_x, reward, info = world.step(action)
        step_pred_mse = (
            torch.mean((x_hat_next - next_x) ** 2, dim=-1)
            if use_world_pred
            else torch.zeros((b_size,), dtype=torch.float32, device=dev)
        )
        chosen_log_pi = torch.gather(log_pi, 1, action.unsqueeze(1)).squeeze(1)
        entropy = -(pi * log_pi).sum(dim=-1)

        all_rewards.append(reward)
        all_pred_mses.append(aux["pred_mse_t"].detach())
        rec_eras.append(info["era"])
        rec_is_commit.append(info["is_commit"])
        rec_is_hit.append(info["is_hit"])
        rec_is_probe.append(info["is_probe"])
        rec_was_probed.append(info["was_probed"])
        rec_was_ambig.append(info["was_ambig"])
        rec_is_ready.append(info.get("is_ready", info["is_commit"]))
        rec_delay_len.append(info.get("delay_len", torch.zeros_like(action)))

        chunk_log_pis.append(chosen_log_pi)
        chunk_entropies.append(entropy)
        chunk_pred_mses.append(step_pred_mse)
        chunk_rewards.append(reward)

        x_t = next_x
        prev_reward = reward

        if len(chunk_rewards) == trunc_len or t == t_total - 1:
            c_len = len(chunk_rewards)
            rets: list[torch.Tensor] = [torch.zeros_like(chunk_rewards[0])] * c_len
            running = torch.zeros_like(chunk_rewards[0])
            for idx in range(c_len - 1, -1, -1):
                running = chunk_rewards[idx] + gamma * running
                rets[idx] = running
            ret_mat = torch.stack(rets, dim=0)
            n_w = len(world.seeds)
            if b_size > n_w and b_size % n_w == 0 and len(set(world.seeds)) < b_size:
                reps = b_size // n_w
                ret_3d = ret_mat.view(c_len, reps, n_w)
                baseline = ((ret_3d.sum(dim=1, keepdim=True) - ret_3d) / float(max(1, reps - 1))).view(c_len, b_size)
            elif b_size > 1:
                baseline = (ret_mat.sum(dim=1, keepdim=True) - ret_mat) / float(b_size - 1)
            else:
                baseline = ret_mat.mean(dim=1, keepdim=True)

            adv = (ret_mat - baseline).detach()
            loss_pg = -(adv * torch.stack(chunk_log_pis, dim=0)).mean()
            loss_pred = torch.stack(chunk_pred_mses, dim=0).mean()
            loss_ent = -0.012 * torch.stack(chunk_entropies, dim=0).mean()
            chunk_loss = loss_pg + (0.02 * loss_pred if use_world_pred else 0.0) + loss_ent
            if on_chunk_loss is not None:
                on_chunk_loss(chunk_loss)
            else:
                chunk_losses.append(chunk_loss)

            state = state.detach()
            org = develop_v3_organism(genome, birth_seed=birth_seed, device=dev, straight_through=True, birth_draws=draws)
            chunk_log_pis.clear()
            chunk_entropies.clear()
            chunk_pred_mses.clear()
            chunk_rewards.clear()

    records = {
        "era": rec_eras,
        "reward": torch.stack(all_rewards, dim=0),
        "is_commit": torch.stack(rec_is_commit, dim=0),
        "is_hit": torch.stack(rec_is_hit, dim=0),
        "is_probe": torch.stack(rec_is_probe, dim=0),
        "was_probed": torch.stack(rec_was_probed, dim=0),
        "was_ambig": torch.stack(rec_was_ambig, dim=0),
        "is_ready": torch.stack(rec_is_ready, dim=0),
        "delay_len": torch.stack(rec_delay_len, dim=0),
        "pred_mse": torch.stack(all_pred_mses, dim=0),
    }
    rows = compute_v3_per_world_metrics(world, records)
    keys = list(rows[0].keys())
    metrics = {k: float(sum(r[k] for r in rows) / float(len(rows))) for k in keys}
    metrics["pred_mse_mean"] = float(records["pred_mse"][1:].mean().item())
    return chunk_losses, metrics


@torch.no_grad()
def run_v3_adult_life(
    org: V3DevelopedOrganism,
    world: Any,
    *,
    plastic: bool = True,
    use_world_pred: bool = True,
    enable_turnover: bool = True,
    shuffle_feedback: bool = False,
    zero_h_on_delay: bool = False,
    lesion_mask: torch.Tensor | None = None,
    gumbel_stream: torch.Tensor | None = None,
    deterministic: bool = False,
    feedback_seed: int = 999,
) -> dict[str, Any]:
    """Run strictly gradient-free adult evaluation (`torch.no_grad()`)."""
    dev = world.device
    b_size = world.batch_size
    t_total = world.total_ticks
    state = init_v3_state(org, b_size)
    x_t = world.reset().to(dev)
    prev_reward = torch.zeros((b_size,), dtype=torch.float32, device=dev)

    if gumbel_stream is None and not deterministic:
        gumbel_stream = sample_gumbel_stream(
            t_total,
            b_size,
            world.action_dim,
            seed=org.birth_seed + 777,
            device=dev,
        )

    shuf_rng = torch.Generator(device="cpu").manual_seed(int(feedback_seed) * 65537 + 11)
    if shuffle_feedback:
        shuf_rew_signs = (torch.randint(0, 2, (t_total, b_size), generator=shuf_rng) * 2 - 1).to(
            device=dev, dtype=torch.float32
        )
        shuf_err_perms = torch.stack(
            [torch.randperm(world.port_dim, generator=shuf_rng) for _ in range(t_total)], dim=0
        ).to(dev)
    else:
        shuf_rew_signs = None
        shuf_err_perms = None

    keep_mask = None
    if lesion_mask is not None:
        keep_mask = lesion_mask.to(device=dev, dtype=torch.float32)
        if keep_mask.ndim == 1:
            keep_mask = keep_mask.unsqueeze(0)

    rec_eras: list[int] = []
    rec_rewards: list[torch.Tensor] = []
    rec_is_commit: list[torch.Tensor] = []
    rec_is_hit: list[torch.Tensor] = []
    rec_is_probe: list[torch.Tensor] = []
    rec_was_probed: list[torch.Tensor] = []
    rec_was_ambig: list[torch.Tensor] = []
    rec_is_ready: list[torch.Tensor] = []
    rec_delay_len: list[torch.Tensor] = []
    rec_pred_mse: list[torch.Tensor] = []
    rec_logits: list[torch.Tensor] = []

    for t in range(t_total):
        if zero_h_on_delay and hasattr(world, "is_ready_phase"):
            ready_now = world.is_ready_phase().to(dev)
            if bool(ready_now.any().item()):
                state.h = torch.where(ready_now.unsqueeze(-1), torch.zeros_like(state.h), state.h)

        if keep_mask is not None:
            state.h = state.h * keep_mask

        r_in = prev_reward * shuf_rew_signs[t] if (shuffle_feedback and shuf_rew_signs is not None) else prev_reward
        if shuffle_feedback and shuf_err_perms is not None and state.t_step > 0:
            raw_err = x_t - state.prev_x_pred
            err_override = raw_err[:, shuf_err_perms[t]]
        else:
            err_override = None

        g_t = None if (deterministic or gumbel_stream is None) else gumbel_stream[t]
        action, _, _, _, state, aux = step_v3_organism(
            org,
            state,
            x_t,
            r_in,
            plastic=plastic,
            use_world_pred=use_world_pred,
            enable_turnover=enable_turnover,
            gumbel_noise=g_t,
            pred_err_override=err_override,
            deterministic=deterministic,
            lesion_mask=keep_mask,
        )
        if keep_mask is not None:
            state.h = state.h * keep_mask

        next_x, reward, info = world.step(action)
        rec_eras.append(info["era"])
        rec_rewards.append(reward)
        rec_is_commit.append(info["is_commit"])
        rec_is_hit.append(info["is_hit"])
        rec_is_probe.append(info["is_probe"])
        rec_was_probed.append(info["was_probed"])
        rec_was_ambig.append(info["was_ambig"])
        rec_is_ready.append(info.get("is_ready", info["is_commit"]))
        rec_delay_len.append(info.get("delay_len", torch.zeros_like(action)))
        rec_pred_mse.append(aux["pred_mse_t"])
        rec_logits.append(aux["logits"])

        x_t = next_x
        prev_reward = reward

    records = {
        "era": rec_eras,
        "reward": torch.stack(rec_rewards, dim=0),
        "is_commit": torch.stack(rec_is_commit, dim=0),
        "is_hit": torch.stack(rec_is_hit, dim=0),
        "is_probe": torch.stack(rec_is_probe, dim=0),
        "was_probed": torch.stack(rec_was_probed, dim=0),
        "was_ambig": torch.stack(rec_was_ambig, dim=0),
        "is_ready": torch.stack(rec_is_ready, dim=0),
        "delay_len": torch.stack(rec_delay_len, dim=0),
        "pred_mse": torch.stack(rec_pred_mse, dim=0),
    }
    per_world = compute_v3_per_world_metrics(world, records)
    keys = list(per_world[0].keys())
    metrics = {k: float(sum(r[k] for r in per_world) / float(len(per_world))) for k in keys}
    return {
        "metrics": metrics,
        "per_world_metrics": per_world,
        "final_state": state,
        "logits_trace": torch.stack(rec_logits, dim=0),
        "turnover_events": int(state.turnover_events),
    }


def build_v3_handcrafted_baseline(
    *,
    num_neurons: int = 64,
    port_dim: int = 12,
    action_dim: int = 5,
    birth_seed: int = 0,
    device: torch.device | str = "cpu",
) -> V3DevelopedOrganism:
    """Traditional homogeneous 3-factor baseline (`0` genome params) on unified `(P+N+A)` graph."""
    dev = torch.device(device)
    cfg = V3GenomicConfig(num_neurons=num_neurons, port_dim=port_dim, action_dim=action_dim)
    v = port_dim + num_neurons + action_dim
    geom = build_v3_graph_geometry(num_neurons, port_dim, action_dim, device=dev)
    draws = sample_v3_birth_draws(num_neurons, port_dim, action_dim, birth_seed=birth_seed, device=dev)
    s_sl, i_sl, m_sl = geom["S"], geom["I"], geom["M"]
    valid = geom["valid_mask"]
    ii_zero = geom["ii_self_zero"]

    is_ii = torch.zeros((v, v), dtype=torch.bool, device=dev)
    is_ii[i_sl, i_sl] = True
    ii_mask = (draws.u_conn < 0.30).to(torch.float32) * ii_zero
    active_mask = torch.where(is_ii, ii_mask, valid)

    bids = geom["block_ids"]
    init_std = torch.full((v, v), 0.15, dtype=torch.float32, device=dev)
    init_std[bids == BLK_S_TO_I] = 1.8
    init_std[bids == BLK_I_TO_I] = 0.28
    init_std[bids == BLK_I_TO_S] = 0.15
    init_std[bids == BLK_M_TO_I] = 0.35
    init_std[bids == BLK_M_TO_S] = 0.05
    init_std[bids == BLK_I_TO_M] = 0.04

    fan = torch.where(is_ii, 0.30 * ii_zero, valid).sum(dim=1, keepdim=True).clamp(min=1.0).sqrt()
    w_init = (draws.z_graph * init_std / fan) * active_mask

    ei_vec = torch.ones((v,), dtype=torch.float32, device=dev)
    ei_vec[port_dim + num_neurons // 2 : port_dim + num_neurons] = -1.0

    post_ev_gate = torch.zeros((v,), dtype=torch.float32, device=dev); post_ev_gate[m_sl] = 1.0
    post_std_pre = torch.zeros((v,), dtype=torch.float32, device=dev); post_std_pre[m_sl] = 1.0
    post_norm_pre = torch.ones((v,), dtype=torch.float32, device=dev); post_norm_pre[i_sl] = 0.0
    post_elig_mode = torch.zeros((v,), dtype=torch.float32, device=dev); post_elig_mode[i_sl] = 1.0

    edge_decay = torch.full((v, v), 0.96, dtype=torch.float32, device=dev)
    edge_decay[bids == BLK_I_TO_S] = 0.995
    edge_decay[bids == BLK_M_TO_S] = 0.995
    edge_decay[bids == BLK_S_TO_I] = 0.98
    edge_decay[bids == BLK_I_TO_M] = 0.985

    edge_lr = torch.full((v, v), 0.04, dtype=torch.float32, device=dev)
    edge_lr[bids == BLK_S_TO_I] = 0.02
    edge_lr[bids == BLK_I_TO_S] = 0.35
    edge_lr[bids == BLK_M_TO_S] = 0.30
    edge_lr[bids == BLK_M_TO_I] = 0.0
    edge_lr[bids == BLK_I_TO_M] = 0.70

    elig_lambda = torch.full((v, v), 0.60, dtype=torch.float32, device=dev)
    elig_lambda[bids == BLK_I_TO_S] = 0.0
    elig_lambda[bids == BLK_M_TO_S] = 0.0
    elig_lambda[bids == BLK_S_TO_I] = 0.0
    elig_lambda[bids == BLK_I_TO_M] = 0.25

    const_teach = torch.zeros((v, v), dtype=torch.float32, device=dev)
    const_teach[bids == BLK_S_TO_I] = 1.0
    const_teach[bids == BLK_I_TO_S] = 1.0
    const_teach[bids == BLK_M_TO_S] = 1.0

    burst_mix = torch.zeros((v, v), dtype=torch.float32, device=dev)
    burst_mix[bids == BLK_I_TO_M] = 1.0
    burst_mix[bids == BLK_I_TO_I] = 0.25

    edge_mg = torch.zeros((v, v, 3), dtype=torch.float32, device=dev)
    edge_mg[bids == BLK_I_TO_I, 0] = 0.65
    edge_mg[bids == BLK_I_TO_M, 0] = 0.90

    oja_decay = torch.zeros((v, v), dtype=torch.float32, device=dev)
    oja_decay[bids == BLK_I_TO_I] = 0.015
    oja_decay[bids == BLK_S_TO_I] = 0.02

    def ones_v(val: float) -> torch.Tensor:
        return torch.full((v,), val, dtype=torch.float32, device=dev)

    return V3DevelopedOrganism(
        config=cfg,
        num_neurons=num_neurons,
        birth_seed=int(birth_seed),
        arch_name="handcrafted_baseline",
        valid_mask=valid,
        ii_self_zero=ii_zero,
        active_mask_init=active_mask,
        W_init=w_init,
        tau=ones_v(0.45),
        ei_sign=ei_vec,
        homeo_target=ones_v(0.0),
        homeo_rate=ones_v(0.015),
        intrinsic_bias=ones_v(0.0),
        gain=ones_v(1.2),
        shunt_gain=ones_v(0.0),
        surprise_drive_gate=ones_v(0.0),
        init_mag=ones_v(0.0),
        node_lr_scale=ones_v(1.0),
        mod_emit_proj=torch.zeros((v, 3), dtype=torch.float32, device=dev),
        mod_mem_gain=torch.zeros((v, 3), dtype=torch.float32, device=dev),
        post_mod_scale=torch.ones((v, 3), dtype=torch.float32, device=dev),
        post_ev_gate=post_ev_gate,
        post_std_pre=post_std_pre,
        post_norm_pre=post_norm_pre,
        post_elig_mode=post_elig_mode,
        conn_prob=torch.full((v, v), 0.30, dtype=torch.float32, device=dev),
        init_std=init_std,
        elig_lambda=elig_lambda,
        edge_decay_logit=torch.full((v, v), 2.5, dtype=torch.float32, device=dev),
        edge_decay=edge_decay,
        edge_lr=edge_lr,
        oja_decay=oja_decay,
        const_teach_gain=const_teach,
        burst_gate_mix=burst_mix,
        edge_mod_gain=edge_mg,
        mod_alpha=torch.tensor([0.85, 0.50, 0.30], dtype=torch.float32, device=dev),
        mod_from_reward=torch.tensor([1.2, 0.0, 0.0], dtype=torch.float32, device=dev),
        mod_from_rpe=torch.tensor([0.6, 0.0, 0.0], dtype=torch.float32, device=dev),
        mod_from_surprise=torch.tensor([0.0, 0.4, 0.0], dtype=torch.float32, device=dev),
        mod_bias=torch.zeros((3,), dtype=torch.float32, device=dev),
        reward_pred_decay=torch.tensor([0.12], dtype=torch.float32, device=dev),
        td_gamma=torch.tensor([0.25], dtype=torch.float32, device=dev),
        action_temp=torch.tensor([0.14], dtype=torch.float32, device=dev),
        act_val_damp=torch.tensor([0.6], dtype=torch.float32, device=dev),
        pred_err_scale=torch.tensor([1.0], dtype=torch.float32, device=dev),
        lat_inh_gain=torch.tensor([1.0], dtype=torch.float32, device=dev),
        lat_std_gain=torch.tensor([0.9], dtype=torch.float32, device=dev),
        hebb_thresh=torch.tensor([0.0], dtype=torch.float32, device=dev),
        shunt_rheobase=torch.tensor([0.55], dtype=torch.float32, device=dev),
        struct_turnover_rate=torch.tensor([0.0], dtype=torch.float32, device=dev),
    )
