"""Clean-sheet 4-equation `(P+N+A)` graph dynamics and `MixedHorizonRevisitWorld` (`genomic-agent-v3`).

Equations 2–4 implemented in differentiable PyTorch (`step_v3_organism`, `280 / 280`
nonzero gradients in `run_v3_embryonic_rollout`), TorchScript CPU fallback
(`_jit_v3_step_core`), and the fused NVRTC CUDA kernel (`v3_cuda_kernel.py` in
`run_v3_adult_life`, exact `< 1e-5` parity):
- Equation 2: True single-pass continuous autonomous RC conductance ODE (`K=12`, `dt=1/K`,
  zero shadow rewind, zero multi-phase cutoff gap) with zero resting leak (`relu` AMPA),
  real interneuron Hill-2 GABA shunting (`W_I @ h^2`), and nonnegative homeostasis (`h_tilde`).
- Equation 3: Precision-weighted sensory surprise, causal online TD(0) self-prediction error
  using pure synaptic `Q_a = (W_MI @ h_tilde)_a` plus action-invariant scalar baseline `v_0`
  (zero external action bandit, zero running reward-mean drift), zero-prewired 3D neuromodulator
  ODE with continuous GPCR desensitization, and LC-NE adaptive exploration temperature `T(t)`.
- Equation 4: Single unified 3-factor synaptic plasticity rule shared across all `6,332`
  graph edges using birth-fixed `1 / block_fan_in` scaling (0.00% lesion rescaling).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional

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
from .v3_cuda_kernel import nvrtc_step_v3_batch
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
    reward_offset: float = 0.0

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
        reward = torch.where(is_commit_tick, commit_rew, torch.where(was_wait, wait_rew, cue_rew)) + float(
            self.config.reward_offset
        )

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
    """Mutable unified-graph neural, neuromodulatory, & synaptic state (14 clean tensors/ints)."""

    h: torch.Tensor
    h_avg: torch.Tensor
    b_homeo: torch.Tensor
    m: torch.Tensor
    m_bar: torch.Tensor
    v_0: torch.Tensor
    err_var_ema: torch.Tensor
    W_delta: torch.Tensor
    E_trace: torch.Tensor
    prev_x_pred: torch.Tensor
    prev_h_tilde: torch.Tensor
    prev_action_onehot: torch.Tensor
    prev_v: torch.Tensor
    t_step: int = 0

    def detach(self) -> "V3OrganismState":
        return V3OrganismState(
            h=self.h.detach(),
            h_avg=self.h_avg.detach(),
            b_homeo=self.b_homeo.detach(),
            m=self.m.detach(),
            m_bar=self.m_bar.detach(),
            v_0=self.v_0.detach(),
            err_var_ema=self.err_var_ema.detach(),
            W_delta=self.W_delta.detach(),
            E_trace=self.E_trace.detach(),
            prev_x_pred=self.prev_x_pred.detach(),
            prev_h_tilde=self.prev_h_tilde.detach(),
            prev_action_onehot=self.prev_action_onehot.detach(),
            prev_v=self.prev_v.detach(),
            t_step=self.t_step,
        )


def init_v3_state(org: V3DevelopedOrganism, batch_size: int) -> V3OrganismState:
    """Initialize newborn unified-graph state with zero plastic deltas."""
    dev = org.W_init.device
    p = org.config.port_dim
    n = org.num_neurons
    a = org.config.action_dim
    v = p + n + a
    b = int(batch_size)

    return V3OrganismState(
        h=torch.zeros((b, n), dtype=torch.float32, device=dev),
        h_avg=torch.zeros((b, n), dtype=torch.float32, device=dev),
        b_homeo=torch.zeros((b, n), dtype=torch.float32, device=dev),
        m=torch.zeros((b, org.config.mod_dim), dtype=torch.float32, device=dev),
        m_bar=torch.zeros((b, org.config.mod_dim), dtype=torch.float32, device=dev),
        v_0=torch.zeros((b, 1), dtype=torch.float32, device=dev),
        err_var_ema=torch.full((b, p), 0.10, dtype=torch.float32, device=dev),
        W_delta=torch.zeros((b, v, v), dtype=torch.float32, device=dev),
        E_trace=torch.zeros((b, v, v), dtype=torch.float32, device=dev),
        prev_x_pred=torch.zeros((b, p), dtype=torch.float32, device=dev),
        prev_h_tilde=torch.zeros((b, n), dtype=torch.float32, device=dev),
        prev_action_onehot=torch.zeros((b, a), dtype=torch.float32, device=dev),
        prev_v=torch.zeros((b, 1), dtype=torch.float32, device=dev),
        t_step=0,
    )


def _apply_v3_homo_mod_mlp(
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    gain: torch.Tensor,
    h_k: torch.Tensor,
    delta_t: torch.Tensor,
    surprise_t: torch.Tensor,
) -> torch.Tensor:
    h_mean = h_k.mean(dim=-1, keepdim=True)
    h_std = torch.sqrt(torch.mean((h_k - h_mean) ** 2, dim=-1, keepdim=True) + 1e-6)
    h_abs = h_k.abs().mean(dim=-1, keepdim=True)
    feat = torch.cat([h_mean, h_std, h_abs, delta_t, surprise_t], dim=-1)  # (B, 5)
    hid = torch.tanh(torch.bmm(w1, feat.unsqueeze(-1)).squeeze(-1) + b1)
    out = torch.bmm(w2, hid.unsqueeze(-1)).squeeze(-1) + b2
    return gain.reshape(-1, 1) * out


def _apply_v3_homo_edge_mlp(
    w1_t: torch.Tensor,
    b1_exp: torch.Tensor,
    w2_t: torch.Tensor,
    b2_exp: torch.Tensor,
    e_trace: torch.Tensor,
    outer: torch.Tensor,
    w_delta: torch.Tensor,
    inv_fan_bvv: torch.Tensor,
    m_k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, v, _ = w_delta.shape
    m0 = m_k[:, 0, None, None].expand(b, v, v)
    m1 = m_k[:, 1, None, None].expand(b, v, v)
    m2 = m_k[:, 2, None, None].expand(b, v, v)
    feat = torch.stack([e_trace, outer, w_delta, inv_fan_bvv, m0, m1, m2], dim=-1).view(b, v * v, 7)
    hid = torch.tanh(torch.bmm(feat, w1_t) + b1_exp)
    out = (torch.bmm(hid, w2_t) + b2_exp).view(b, v, v, 2)
    return out[:, :, :, 0], out[:, :, :, 1]


@torch.jit.script
def _jit_v3_step_core(
    x_t: torch.Tensor,
    prev_reward: torch.Tensor,
    t_step: int,
    k_substeps: int,
    h: torch.Tensor,
    h_avg: torch.Tensor,
    b_homeo: torch.Tensor,
    m: torch.Tensor,
    m_bar: torch.Tensor,
    v_0: torch.Tensor,
    err_var_ema: torch.Tensor,
    W_delta: torch.Tensor,
    E_trace: torch.Tensor,
    prev_x_pred: torch.Tensor,
    prev_h_tilde: torch.Tensor,
    prev_action_onehot: torch.Tensor,
    prev_v: torch.Tensor,
    W_init: torch.Tensor,
    w_eff_cur: torch.Tensor,
    struct_mask: torch.Tensor,
    axon_mask: torch.Tensor,
    inv_fan: torch.Tensor,
    r_mem: torch.Tensor,
    p_exc: torch.Tensor,
    p_inh: torch.Tensor,
    homeo_target: torch.Tensor,
    homeo_rate: torch.Tensor,
    base_drive: torch.Tensor,
    exc_gain: torch.Tensor,
    ampa_max: torch.Tensor,
    shunt_gain: torch.Tensor,
    mod_emit_i: torch.Tensor,
    mod_rec_i_t: torch.Tensor,
    elig_lambda: torch.Tensor,
    one_m_lam: torch.Tensor,
    decay_loss_logit: torch.Tensor,
    decay_loss: torch.Tensor,
    eta_base: torch.Tensor,
    oja_decay: torch.Tensor,
    b_plast: torch.Tensor,
    emg_flat: torch.Tensor,
    dk_m: torch.Tensor,
    dk_mb: torch.Tensor,
    mod_proj: torch.Tensor,
    mod_bias: torch.Tensor,
    gamma: torch.Tensor,
    v_base_lr: torch.Tensor,
    h_avg_rate: torch.Tensor,
    action_temp: torch.Tensor,
    temp_mod_w: torch.Tensor,
    surp_scale: torch.Tensor,
    surp_var_rate: torch.Tensor,
    homo_mod_w1: Optional[torch.Tensor],
    homo_mod_b1: Optional[torch.Tensor],
    homo_mod_w2: Optional[torch.Tensor],
    homo_mod_b2: Optional[torch.Tensor],
    homo_mod_rule_gain: Optional[torch.Tensor],
    homo_edge_w1_t: Optional[torch.Tensor],
    homo_edge_b1_exp: Optional[torch.Tensor],
    homo_edge_w2_t: Optional[torch.Tensor],
    homo_edge_b2_exp: Optional[torch.Tensor],
    homo_edge_rule_gain: Optional[torch.Tensor],
    gumbel_noise: Optional[torch.Tensor],
    pred_err_override: Optional[torch.Tensor],
    lesion_mask: Optional[torch.Tensor],
    plastic: bool,
    use_world_pred: bool,
    deterministic: bool,
) -> tuple[
    torch.Tensor,  # action
    torch.Tensor,  # pred_mse_t
    torch.Tensor,  # logits
    torch.Tensor,  # h_new
    torch.Tensor,  # h_avg_new
    torch.Tensor,  # b_homeo_new
    torch.Tensor,  # m_k
    torch.Tensor,  # mb_k
    torch.Tensor,  # v_0_new
    torch.Tensor,  # err_var_ema_new
    torch.Tensor,  # W_delta_new
    torch.Tensor,  # w_eff_new
    torch.Tensor,  # E_trace_new
    torch.Tensor,  # x_hat_next
    torch.Tensor,  # h_tilde_new
    torch.Tensor,  # action_onehot
    torch.Tensor,  # v_new
    torch.Tensor,  # shunt_accum
]:
    b = x_t.shape[0]
    p = x_t.shape[1]
    n = h.shape[1]
    a = prev_action_onehot.shape[1]
    v_tot = p + n + a
    i_end = p + n
    inv_sqrt_n = 1.0 / math.sqrt(float(n))
    k_eff = max(1, k_substeps)
    dt = 1.0 / float(k_eff)

    # Equation 3a: Precision-weighted sensory surprise (sorted FP32 reduction -> exact perm equivariance)
    if use_world_pred and t_step > 0:
        pred_err = pred_err_override if pred_err_override is not None else (x_t - prev_x_pred)
        pe2 = pred_err * pred_err
        pred_mse_t = torch.sort(pe2, dim=-1).values.mean(dim=-1)
        surp_raw = torch.sort(pe2 / (err_var_ema + 0.02), dim=-1).values.mean(dim=-1, keepdim=True)
        surprise_t = torch.tanh(0.4 * surp_scale * surp_raw)
        err_var_ema_new = (1.0 - surp_var_rate) * err_var_ema + surp_var_rate * pe2
    else:
        pred_err = torch.zeros_like(x_t)
        pred_mse_t = torch.zeros((b,), dtype=x_t.dtype, device=x_t.device)
        surprise_t = torch.zeros((b, 1), dtype=x_t.dtype, device=x_t.device)
        err_var_ema_new = err_var_ema

    w_is = w_eff_cur[:, p:i_end, :p]
    w_im = w_eff_cur[:, p:i_end, i_end:]
    w_ii = w_eff_cur[:, p:i_end, p:i_end]
    w_mi = w_eff_cur[:, i_end:, p:i_end]

    w_e = p_exc.unsqueeze(1) * F.relu(w_ii)
    w_i = p_inh.unsqueeze(1) * F.relu(-w_ii)

    i_ext = (
        torch.sort(w_is * x_t.unsqueeze(1), dim=-1).values.sum(dim=-1)
        + torch.sort(w_im * prev_action_onehot.unsqueeze(1), dim=-1).values.sum(dim=-1)
        + base_drive
        + b_homeo
    )

    # Equations 2 & 3b-c: True single-pass continuous autonomous ODE (uniform dt = 1/K, zero rewind/cutoffs)
    h_k = h * lesion_mask if lesion_mask is not None else h
    m_k = m
    mb_k = m_bar
    shunt_accum = torch.zeros_like(h_k)
    z_b1 = torch.zeros((b, 1), dtype=x_t.dtype, device=x_t.device)
    delta_last = z_b1

    for _ in range(k_eff):
        ht_k = (h_k - h_avg) * lesion_mask if lesion_mask is not None else (h_k - h_avg)
        q_k = (w_mi * ht_k.unsqueeze(1)).sum(dim=-1)
        q_val_k = 2.0 * torch.tanh(0.5 * q_k)
        t_k = action_temp * torch.exp(0.8 * torch.tanh((m_k * temp_mod_w).sum(dim=-1, keepdim=True)))
        z_k = q_k / t_k
        ex_k = torch.exp(z_k - z_k.amax(dim=-1, keepdim=True))
        pi_k = ex_k / torch.sort(ex_k, dim=-1).values.sum(dim=-1, keepdim=True)
        v_rel_k = torch.sort(pi_k * q_val_k, dim=-1).values.sum(dim=-1, keepdim=True)
        v_k = v_rel_k + v_0

        if t_step > 0:
            delta_k = (prev_reward.unsqueeze(-1) + gamma * v_k - prev_v).clamp(-3.0, 3.0)
            dmag_k = torch.sqrt(delta_k * delta_k + 0.01) - 0.1
            dv_k = v_k - prev_v
        else:
            delta_k = z_b1
            dmag_k = z_b1
            dv_k = z_b1
        delta_last = delta_k
        v_scaled_k = 3.0 * torch.tanh(v_rel_k / 3.0)
        phi_eval = torch.cat([delta_k, dmag_k, v_scaled_k, dv_k, surprise_t], dim=-1)

        m_pop = torch.bmm(h_k.unsqueeze(1), mod_emit_i).squeeze(1) * inv_sqrt_n
        m_drv = m_pop + torch.bmm(mod_proj, phi_eval.unsqueeze(-1)).squeeze(-1) + mod_bias
        if (
            homo_mod_w1 is not None
            and homo_mod_b1 is not None
            and homo_mod_w2 is not None
            and homo_mod_b2 is not None
            and homo_mod_rule_gain is not None
        ):
            hm_m = h_k.mean(dim=-1, keepdim=True)
            hm_s = torch.sqrt(torch.mean((h_k - hm_m) ** 2, dim=-1, keepdim=True) + 1e-6)
            hm_a = h_k.abs().mean(dim=-1, keepdim=True)
            hm_in = torch.cat([hm_m, hm_s, hm_a, delta_k, surprise_t], dim=-1)
            hm_hid = torch.tanh(torch.bmm(homo_mod_w1, hm_in.unsqueeze(-1)).squeeze(-1) + homo_mod_b1)
            hm_out = torch.bmm(homo_mod_w2, hm_hid.unsqueeze(-1)).squeeze(-1) + homo_mod_b2
            m_drv = m_drv + homo_mod_rule_gain.reshape(-1, 1) * hm_out

        m_k = dk_m * m_k + (1.0 - dk_m) * torch.tanh(m_drv)
        dm_k = m_k - mb_k
        mb_k = dk_mb * mb_k + (1.0 - dk_mb) * m_k

        i_mod = torch.bmm(dm_k.unsqueeze(1), mod_rec_i_t).squeeze(1)
        i_exc = i_ext + torch.bmm(w_e, h_k.unsqueeze(-1)).squeeze(-1) + i_mod
        i_inh = torch.bmm(w_i, h_k.unsqueeze(-1)).squeeze(-1)

        g_e = ampa_max * torch.tanh(F.relu(exc_gain * (i_exc - i_inh)))
        g_shunt = shunt_gain * torch.bmm(w_i, (h_k * h_k).unsqueeze(-1)).squeeze(-1)
        shunt_accum = shunt_accum + g_shunt * dt

        r_tot = (r_mem + g_e + g_shunt).clamp(min=1e-4)
        dk_h = torch.exp((-dt * r_tot).clamp(min=-25.0))
        h_k = dk_h * h_k + (g_e / r_tot) * (1.0 - dk_h)
        if lesion_mask is not None:
            h_k = h_k * lesion_mask

    h_new = h_k
    h_avg_new = (1.0 - h_avg_rate) * h_avg + h_avg_rate * h_new
    bh_raw = b_homeo + homeo_rate * (homeo_target - h_avg_new)
    bh_abs = bh_raw.abs()
    b_homeo_new = torch.where(
        bh_abs > 1.5,
        torch.sign(bh_raw) * (1.5 + torch.tanh(F.relu(bh_abs - 1.5))),
        bh_raw,
    )
    h_tilde_new = (h_new - h_avg_new) * lesion_mask if lesion_mask is not None else (h_new - h_avg_new)

    # Equation 4: Single unified birth-fixed 1/fan-in 3-factor plasticity law + scalar v_0 baseline
    if plastic and t_step > 0:
        r_pre = torch.cat([x_t, prev_h_tilde, prev_action_onehot], dim=-1)
        psi_post = torch.cat([pred_err, h_tilde_new, prev_action_onehot], dim=-1)
        outer = psi_post.unsqueeze(2) * r_pre.unsqueeze(1)
        e_trace_new = (elig_lambda * E_trace + one_m_lam * outer) * struct_mask

        mod_dot = (
            emg_flat[:, :, 0] * m_k[:, 0:1]
            + emg_flat[:, :, 1] * m_k[:, 1:2]
            + emg_flat[:, :, 2] * m_k[:, 2:3]
        ).view(b, v_tot, v_tot)
        mu = b_plast + mod_dot
        if (
            homo_edge_w1_t is not None
            and homo_edge_b1_exp is not None
            and homo_edge_w2_t is not None
            and homo_edge_b2_exp is not None
            and homo_edge_rule_gain is not None
        ):
            m0 = m_k[:, 0, None, None].expand(b, v_tot, v_tot)
            m1 = m_k[:, 1, None, None].expand(b, v_tot, v_tot)
            m2 = m_k[:, 2, None, None].expand(b, v_tot, v_tot)
            ef = torch.stack([e_trace_new, outer, W_delta, inv_fan, m0, m1, m2], dim=-1).view(b, v_tot * v_tot, 7)
            eh = torch.tanh(torch.bmm(ef, homo_edge_w1_t) + homo_edge_b1_exp)
            eo = (torch.bmm(eh, homo_edge_w2_t) + homo_edge_b2_exp).view(b, v_tot, v_tot, 2)
            rg_edge = homo_edge_rule_gain.reshape(-1, 1, 1)
            mu = mu + rg_edge * eo[:, :, :, 0]
            decay_loss_eff = 0.001 + 0.449 * torch.sigmoid(decay_loss_logit + rg_edge * eo[:, :, :, 1])
        else:
            decay_loss_eff = decay_loss

        mu_abs = torch.sqrt(mu * mu + 1e-4) - 1e-2
        ret_eff = torch.exp((-mu_abs * (decay_loss_eff + oja_decay * (psi_post * psi_post).unsqueeze(2))).clamp(min=-25.0))
        wd_raw = ret_eff * W_delta + eta_base * mu * e_trace_new
        wd_abs = wd_raw.abs()
        w_delta_new = torch.where(
            wd_abs > 2.0,
            torch.sign(wd_raw) * (2.0 + torch.tanh(F.relu(wd_abs - 2.0))),
            wd_raw,
        ) * struct_mask
        w_eff_new = (W_init + w_delta_new) * axon_mask

        v0_raw = v_0 + v_base_lr * delta_last
        v0_abs = v0_raw.abs()
        v_0_new = torch.where(
            v0_abs > 2.5,
            torch.sign(v0_raw) * (2.5 + torch.tanh(F.relu(v0_abs - 2.5))),
            v0_raw,
        )
    else:
        e_trace_new = E_trace
        w_delta_new = W_delta
        w_eff_new = w_eff_cur
        v_0_new = v_0

    # Equation 3d: Pure synaptic policy readout on updated W_eff, LC-NE adaptive temperature, & world prediction
    logits = (w_eff_new[:, i_end:, p:i_end] * h_tilde_new.unsqueeze(1)).sum(dim=-1)
    t_cur = action_temp * torch.exp(0.8 * torch.tanh((m_k * temp_mod_w).sum(dim=-1, keepdim=True)))
    scaled_logits = logits / t_cur
    shifted_s = scaled_logits - scaled_logits.amax(dim=-1, keepdim=True)
    ex_s = torch.exp(shifted_s)
    denom_s = torch.sort(ex_s, dim=-1).values.sum(dim=-1, keepdim=True)
    pi = ex_s / denom_s
    log_pi = shifted_s - torch.log(denom_s)
    q_val_new = 2.0 * torch.tanh(0.5 * logits)
    v_new = torch.sort(pi * q_val_new, dim=-1).values.sum(dim=-1, keepdim=True) + v_0_new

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
        x_hat_next = (
            (w_eff_new[:, :p, p:i_end] * h_tilde_new.unsqueeze(1)).sum(dim=-1)
            + torch.sort(w_eff_new[:, :p, i_end:] * action_onehot.unsqueeze(1), dim=-1).values.sum(dim=-1)
        )
    else:
        x_hat_next = torch.zeros_like(x_t)

    return (
        action,
        pred_mse_t,
        logits,
        h_new,
        h_avg_new,
        b_homeo_new,
        m_k,
        mb_k,
        v_0_new,
        err_var_ema_new,
        w_delta_new,
        w_eff_new,
        e_trace_new,
        x_hat_next,
        h_tilde_new,
        action_onehot,
        v_new,
        shunt_accum,
    )


def _expand_org_tensors(org: V3DevelopedOrganism, b: int) -> dict[str, Any]:
    """Prepare uniform `(B, ...)` tensors from single or batched `V3DevelopedOrganism`."""
    p = org.config.port_dim
    n = org.num_neurons
    a = org.config.action_dim
    v_tot = p + n + a
    i_sl = slice(p, p + n)
    bat = org.is_batched
    k_eff = max(1, int(org.config.ei_microsteps))
    dt = 1.0 / float(k_eff)

    ei_i = _v(org.ei_sign, bat)[:, i_sl].expand(b, n)
    p_exc = 0.5 * (1.0 + ei_i)
    p_inh = 1.0 - p_exc
    tau_i = _v(org.tau, bat)[:, i_sl].expand(b, n)
    r_mem = -torch.log(tau_i.clamp(min=1e-4, max=0.995))

    w_init = _v(org.W_init, bat).expand(b, v_tot, v_tot)
    axon_mask = _v(org.axon_mask, bat).expand(b, v_tot, v_tot)
    inv_fan = 1.0 / _v(org.block_fan_in, bat).expand(b, v_tot, v_tot).clamp(min=1.0)
    elig_lambda = _v(org.elig_lambda, bat).expand(b, v_tot, v_tot)
    edge_lr = _v(org.edge_lr, bat).expand(b, v_tot, v_tot)
    node_lr_scale = _v(org.node_lr_scale, bat).expand(b, v_tot)
    emg_b = _v(org.edge_mod_gain, bat).expand(b, v_tot, v_tot, 3)

    if org.homo_mod_w1 is not None and org.homo_edge_w1 is not None:
        hm_w1 = _v(org.homo_mod_w1, bat).expand(b, -1, -1)
        hm_b1 = _v(org.homo_mod_b1, bat).expand(b, -1)
        hm_w2 = _v(org.homo_mod_w2, bat).expand(b, -1, -1)
        hm_b2 = _v(org.homo_mod_b2, bat).expand(b, -1)
        hm_rg = _v(org.homo_mod_rule_gain, bat).reshape(-1, 1).expand(b, 1)
        he_w1 = _v(org.homo_edge_w1, bat).expand(b, -1, -1)
        he_b1 = _v(org.homo_edge_b1, bat).expand(b, -1)
        he_w2 = _v(org.homo_edge_w2, bat).expand(b, -1, -1)
        he_b2 = _v(org.homo_edge_b2, bat).expand(b, -1)
        he_w1_t = he_w1.transpose(1, 2).contiguous()
        he_b1_exp = he_b1.unsqueeze(1).contiguous()
        he_w2_t = he_w2.transpose(1, 2).contiguous()
        he_b2_exp = he_b2.unsqueeze(1).contiguous()
        he_rg = _v(org.homo_edge_rule_gain, bat).reshape(-1, 1, 1).expand(b, 1, 1)
    else:
        hm_w1 = hm_b1 = hm_w2 = hm_b2 = hm_rg = None
        he_w1 = he_b1 = he_w2 = he_b2 = None
        he_w1_t = he_b1_exp = he_w2_t = he_b2_exp = he_rg = None

    mod_emit_i = _v(org.mod_emit_proj, bat)[:, i_sl, :].expand(b, n, 3)
    mod_rec_i = _v(org.mod_rec_gain, bat)[:, i_sl, :].expand(b, n, 3)
    mod_rate_b = _v(org.mod_rate, bat).expand(b, 3)
    mod_desens_b = _v(org.mod_desens_rate, bat).expand(b, 1)

    return {
        "W_init": w_init,
        "w_eff_init": w_init * axon_mask,
        "struct_mask": _v(org.struct_mask, bat).expand(b, v_tot, v_tot),
        "axon_mask": axon_mask,
        "inv_fan": inv_fan,
        "r_mem": r_mem,
        "p_exc": p_exc,
        "p_inh": p_inh,
        "homeo_target": _v(org.homeo_target, bat)[:, i_sl].expand(b, n),
        "homeo_rate": _v(org.homeo_rate, bat)[:, i_sl].expand(b, n),
        "base_drive": _v(org.base_drive, bat)[:, i_sl].expand(b, n),
        "exc_gain": _v(org.exc_gain, bat)[:, i_sl].expand(b, n),
        "ampa_max": _v(org.ampa_max, bat)[:, i_sl].expand(b, n),
        "shunt_gain": _v(org.shunt_gain, bat)[:, i_sl].expand(b, n),
        "mod_emit_i": mod_emit_i,
        "mod_rec_i": mod_rec_i,
        "mod_rec_i_t": mod_rec_i.transpose(-1, -2).contiguous(),
        "elig_lambda": elig_lambda,
        "one_m_lam": 1.0 - elig_lambda,
        "decay_loss_logit": _v(org.decay_loss_logit, bat).expand(b, v_tot, v_tot),
        "decay_loss": _v(org.decay_loss, bat).expand(b, v_tot, v_tot),
        "eta_base": node_lr_scale.unsqueeze(-1) * edge_lr * inv_fan,
        "oja_decay": _v(org.oja_decay, bat).expand(b, v_tot, v_tot),
        "b_plast": _v(org.b_plast, bat).expand(b, v_tot, v_tot),
        "edge_mod_gain": emg_b,
        "emg_flat": emg_b.reshape(b, v_tot * v_tot, 3),
        "mod_rate": mod_rate_b,
        "dk_m": torch.exp((-mod_rate_b * dt).clamp(min=-25.0)),
        "dk_mb": torch.exp((-mod_desens_b * dt).clamp(min=-25.0)),
        "mod_proj": _v(org.mod_proj, bat).expand(b, 3, 5),
        "mod_bias": _v(org.mod_bias, bat).expand(b, 3),
        "gamma": _v(org.gamma, bat).expand(b, 1),
        "v_base_lr": _v(org.v_base_lr, bat).expand(b, 1),
        "h_avg_rate": _v(org.h_avg_rate, bat).expand(b, 1),
        "action_temp": _v(org.action_temp, bat).expand(b, 1),
        "temp_mod_w": _v(org.temp_mod_w, bat).expand(b, 3),
        "mod_desens_rate": mod_desens_b,
        "surp_scale": _v(org.surp_scale, bat).expand(b, 1),
        "surp_var_rate": _v(org.surp_var_rate, bat).expand(b, 1),
        "homo_mod_w1": hm_w1,
        "homo_mod_b1": hm_b1,
        "homo_mod_w2": hm_w2,
        "homo_mod_b2": hm_b2,
        "homo_mod_rule_gain": hm_rg,
        "homo_edge_w1": he_w1,
        "homo_edge_b1": he_b1,
        "homo_edge_w2": he_w2,
        "homo_edge_b2": he_b2,
        "homo_edge_w1_t": he_w1_t,
        "homo_edge_b1_exp": he_b1_exp,
        "homo_edge_w2_t": he_w2_t,
        "homo_edge_b2_exp": he_b2_exp,
        "homo_edge_rule_gain": he_rg,
    }


def step_v3_organism(
    org: V3DevelopedOrganism,
    state: V3OrganismState,
    x_t: torch.Tensor,
    prev_reward: torch.Tensor,
    *,
    plastic: bool = True,
    use_world_pred: bool = True,
    gumbel_noise: torch.Tensor | None = None,
    pred_err_override: torch.Tensor | None = None,
    deterministic: bool = False,
    lesion_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, V3OrganismState, dict[str, torch.Tensor]]:
    """Differentiable 1-tick step in pure PyTorch matching `_jit_v3_step_core` & NVRTC identically."""
    b = int(x_t.shape[0])
    p = org.config.port_dim
    n = org.num_neurons
    a = org.config.action_dim
    v_tot = p + n + a
    s_sl = slice(0, p)
    i_sl = slice(p, p + n)
    m_sl = slice(p + n, v_tot)
    bat = org.is_batched
    inv_sqrt_n = 1.0 / math.sqrt(float(n))
    k_substeps = max(1, int(org.config.ei_microsteps))
    dt = 1.0 / float(k_substeps)

    # Equation 3a: Precision-weighted sensory surprise (sorted FP32 reduction -> exact perm equivariance)
    if use_world_pred and state.t_step > 0:
        pred_err = pred_err_override if pred_err_override is not None else (x_t - state.prev_x_pred)
        pe2 = pred_err * pred_err
        pred_mse_t = torch.sort(pe2, dim=-1).values.mean(dim=-1)
        surp_raw = torch.sort(pe2 / (state.err_var_ema + 0.02), dim=-1).values.mean(dim=-1, keepdim=True)
        surprise_t = torch.tanh(0.4 * _v(org.surp_scale, bat) * surp_raw)
        sv_rate = _v(org.surp_var_rate, bat)
        err_var_ema_new = (1.0 - sv_rate) * state.err_var_ema + sv_rate * pe2
    else:
        pred_err = torch.zeros_like(x_t)
        pred_mse_t = torch.zeros((b,), dtype=x_t.dtype, device=x_t.device)
        surprise_t = torch.zeros((b, 1), dtype=x_t.dtype, device=x_t.device)
        err_var_ema_new = state.err_var_ema

    w_init_b = _v(org.W_init, bat)
    axon_b = _v(org.axon_mask, bat)
    struct_b = _v(org.struct_mask, bat)
    inv_fan_b = 1.0 / _v(org.block_fan_in, bat).clamp(min=1.0)

    w_eff_cur = (w_init_b + state.W_delta) * axon_b
    w_is = w_eff_cur[:, i_sl, s_sl]
    w_im = w_eff_cur[:, i_sl, m_sl]
    w_ii = w_eff_cur[:, i_sl, i_sl]
    w_mi = w_eff_cur[:, m_sl, i_sl]

    ei_i = _v(org.ei_sign, bat)[:, i_sl]
    p_exc = 0.5 * (1.0 + ei_i)
    p_inh = 1.0 - p_exc
    w_e = p_exc.unsqueeze(1) * F.relu(w_ii)
    w_i = p_inh.unsqueeze(1) * F.relu(-w_ii)

    tau_i = _v(org.tau, bat)[:, i_sl]
    r_mem = -torch.log(tau_i.clamp(min=1e-4, max=0.995))
    exc_gain_i = _v(org.exc_gain, bat)[:, i_sl]
    ampa_max_i = _v(org.ampa_max, bat)[:, i_sl]
    shunt_gain_i = _v(org.shunt_gain, bat)[:, i_sl]
    base_drive_i = _v(org.base_drive, bat)[:, i_sl]

    i_ext = (
        torch.sort(w_is * x_t.unsqueeze(1), dim=-1).values.sum(dim=-1)
        + torch.sort(w_im * state.prev_action_onehot.unsqueeze(1), dim=-1).values.sum(dim=-1)
        + base_drive_i
        + state.b_homeo
    )

    m_rate = _v(org.mod_rate, bat)
    m_des_rate = _v(org.mod_desens_rate, bat)
    dk_m = torch.exp((-m_rate * dt).clamp(min=-25.0))
    dk_mb = torch.exp((-m_des_rate * dt).clamp(min=-25.0))
    mod_emit_i = _v(org.mod_emit_proj, bat)[:, i_sl, :].expand(b, -1, -1)
    mod_rec_i_t = _v(org.mod_rec_gain, bat)[:, i_sl, :].expand(b, -1, -1).transpose(-1, -2)
    mod_proj_b = _v(org.mod_proj, bat).expand(b, -1, -1)
    mod_bias_b = _v(org.mod_bias, bat)
    gamma_b = _v(org.gamma, bat)
    v_base_lr_b = _v(org.v_base_lr, bat)
    h_avg_rate_b = _v(org.h_avg_rate, bat)
    act_t = _v(org.action_temp, bat)
    t_mod_w = _v(org.temp_mod_w, bat)

    if org.homo_mod_w1 is not None:
        hm_w1 = _v(org.homo_mod_w1, bat).expand(b, -1, -1)
        hm_b1 = _v(org.homo_mod_b1, bat).expand(b, -1)
        hm_w2 = _v(org.homo_mod_w2, bat).expand(b, -1, -1)
        hm_b2 = _v(org.homo_mod_b2, bat).expand(b, -1)
        hm_rg = _v(org.homo_mod_rule_gain, bat).reshape(-1, 1).expand(b, 1)
    else:
        hm_w1 = hm_b1 = hm_w2 = hm_b2 = hm_rg = None

    # Equations 2 & 3b-c: True single-pass continuous autonomous ODE (uniform dt = 1/K, zero rewind/cutoffs)
    h_k = state.h * lesion_mask if lesion_mask is not None else state.h
    m_k = state.m
    mb_k = state.m_bar
    shunt_accum = torch.zeros_like(h_k)
    z_b1 = torch.zeros((b, 1), dtype=x_t.dtype, device=x_t.device)
    delta_last = z_b1

    w_eb = w_e.expand(b, -1, -1)
    w_ib = w_i.expand(b, -1, -1)
    w_mib = w_mi.expand(b, -1, -1)

    for _ in range(k_substeps):
        ht_k = (h_k - state.h_avg) * lesion_mask if lesion_mask is not None else (h_k - state.h_avg)
        q_k = (w_mib * ht_k.unsqueeze(1)).sum(dim=-1)
        q_val_k = 2.0 * torch.tanh(0.5 * q_k)
        t_k = act_t * torch.exp(0.8 * torch.tanh((m_k * t_mod_w).sum(dim=-1, keepdim=True)))
        z_k = q_k / t_k
        ex_k = torch.exp(z_k - z_k.amax(dim=-1, keepdim=True))
        pi_k = ex_k / torch.sort(ex_k, dim=-1).values.sum(dim=-1, keepdim=True)
        v_rel_k = torch.sort(pi_k * q_val_k, dim=-1).values.sum(dim=-1, keepdim=True)
        v_k = v_rel_k + state.v_0

        if state.t_step > 0:
            delta_k = (prev_reward.unsqueeze(-1) + gamma_b * v_k - state.prev_v).clamp(-3.0, 3.0)
            dmag_k = torch.sqrt(delta_k * delta_k + 0.01) - 0.1
            dv_k = v_k - state.prev_v
        else:
            delta_k = z_b1
            dmag_k = z_b1
            dv_k = z_b1
        delta_last = delta_k
        v_scaled_k = 3.0 * torch.tanh(v_rel_k / 3.0)
        phi_eval = torch.cat([delta_k, dmag_k, v_scaled_k, dv_k, surprise_t], dim=-1)

        m_pop = torch.bmm(h_k.unsqueeze(1), mod_emit_i).squeeze(1) * inv_sqrt_n
        m_drv = m_pop + torch.bmm(mod_proj_b, phi_eval.unsqueeze(-1)).squeeze(-1) + mod_bias_b
        if hm_w1 is not None and hm_b1 is not None and hm_w2 is not None and hm_b2 is not None and hm_rg is not None:
            m_drv = m_drv + _apply_v3_homo_mod_mlp(hm_w1, hm_b1, hm_w2, hm_b2, hm_rg, h_k, delta_k, surprise_t)

        m_k = dk_m * m_k + (1.0 - dk_m) * torch.tanh(m_drv)
        dm_k = m_k - mb_k
        mb_k = dk_mb * mb_k + (1.0 - dk_mb) * m_k

        i_mod = torch.bmm(dm_k.unsqueeze(1), mod_rec_i_t).squeeze(1)
        i_exc = i_ext + torch.bmm(w_eb, h_k.unsqueeze(-1)).squeeze(-1) + i_mod
        i_inh = torch.bmm(w_ib, h_k.unsqueeze(-1)).squeeze(-1)

        g_e = ampa_max_i * torch.tanh(F.relu(exc_gain_i * (i_exc - i_inh)))
        g_shunt = shunt_gain_i * torch.bmm(w_ib, (h_k * h_k).unsqueeze(-1)).squeeze(-1)
        shunt_accum = shunt_accum + g_shunt * dt

        r_tot = (r_mem + g_e + g_shunt).clamp(min=1e-4)
        dk_h = torch.exp((-dt * r_tot).clamp(min=-25.0))
        h_k = dk_h * h_k + (g_e / r_tot) * (1.0 - dk_h)
        if lesion_mask is not None:
            h_k = h_k * lesion_mask

    h_new = h_k
    h_avg_new = (1.0 - h_avg_rate_b) * state.h_avg + h_avg_rate_b * h_new
    b_homeo_new = _smooth_saturate(
        state.b_homeo + _v(org.homeo_rate, bat)[:, i_sl] * (_v(org.homeo_target, bat)[:, i_sl] - h_avg_new),
        core=1.5,
    )
    h_tilde_new = (h_new - h_avg_new) * lesion_mask if lesion_mask is not None else (h_new - h_avg_new)

    # Equation 4: Single unified birth-fixed 1/fan-in 3-factor plasticity law + scalar v_0 baseline
    if plastic and state.t_step > 0:
        inv_fan_bvv = inv_fan_b.expand(b, v_tot, v_tot)
        r_pre = torch.cat([x_t, state.prev_h_tilde, state.prev_action_onehot], dim=-1)
        psi_post = torch.cat([pred_err, h_tilde_new, state.prev_action_onehot], dim=-1)
        outer = psi_post.unsqueeze(2) * r_pre.unsqueeze(1)
        lam = _v(org.elig_lambda, bat)
        e_trace_new = (lam * state.E_trace + (1.0 - lam) * outer) * struct_b

        emg = _v(org.edge_mod_gain, bat).expand(b, v_tot, v_tot, 3).reshape(b, v_tot * v_tot, 3)
        mod_dot = (
            emg[:, :, 0] * m_k[:, 0:1]
            + emg[:, :, 1] * m_k[:, 1:2]
            + emg[:, :, 2] * m_k[:, 2:3]
        ).view(b, v_tot, v_tot)
        mu = _v(org.b_plast, bat) + mod_dot

        if org.homo_edge_w1 is not None:
            rg_edge = _v(org.homo_edge_rule_gain, bat).reshape(-1, 1, 1).expand(b, 1, 1)
            eo_mu, eo_dec = _apply_v3_homo_edge_mlp(
                _v(org.homo_edge_w1, bat).expand(b, -1, -1).transpose(1, 2),
                _v(org.homo_edge_b1, bat).expand(b, -1).unsqueeze(1),
                _v(org.homo_edge_w2, bat).expand(b, -1, -1).transpose(1, 2),
                _v(org.homo_edge_b2, bat).expand(b, -1).unsqueeze(1),
                e_trace_new,
                outer,
                state.W_delta,
                inv_fan_bvv,
                m_k,
            )
            mu = mu + rg_edge * eo_mu
            decay_loss_eff = 0.001 + 0.449 * torch.sigmoid(_v(org.decay_loss_logit, bat) + rg_edge * eo_dec)
        else:
            decay_loss_eff = _v(org.decay_loss, bat)

        mu_abs = torch.sqrt(mu * mu + 1e-4) - 1e-2
        ret_eff = torch.exp(
            (-mu_abs * (decay_loss_eff + _v(org.oja_decay, bat) * (psi_post * psi_post).unsqueeze(2))).clamp(min=-25.0)
        )
        eta_base = _v(org.node_lr_scale, bat).unsqueeze(-1) * _v(org.edge_lr, bat) * inv_fan_b
        w_delta_new = _smooth_saturate(ret_eff * state.W_delta + eta_base * mu * e_trace_new, core=2.0) * struct_b
        v_0_new = _smooth_saturate(state.v_0 + v_base_lr_b * delta_last, core=2.5)
    else:
        e_trace_new = state.E_trace
        w_delta_new = state.W_delta
        v_0_new = state.v_0

    # Equation 3d: Pure synaptic action readout, LC-NE adaptive temperature, & top-down next-step sensory prediction
    w_eff_new = (w_init_b + w_delta_new) * axon_b
    logits = (w_eff_new[:, m_sl, i_sl].expand(b, -1, -1) * h_tilde_new.unsqueeze(1)).sum(dim=-1)
    t_cur = act_t * torch.exp(0.8 * torch.tanh((m_k * t_mod_w).sum(dim=-1, keepdim=True)))
    scaled_logits = logits / t_cur
    shifted_s = scaled_logits - scaled_logits.amax(dim=-1, keepdim=True)
    ex_s = torch.exp(shifted_s)
    denom_s = torch.sort(ex_s, dim=-1).values.sum(dim=-1, keepdim=True)
    pi = ex_s / denom_s
    log_pi = shifted_s - torch.log(denom_s)
    q_val_new = 2.0 * torch.tanh(0.5 * logits)
    v_new = torch.sort(pi * q_val_new, dim=-1).values.sum(dim=-1, keepdim=True) + v_0_new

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
        x_hat_next = (
            (w_eff_new[:, s_sl, i_sl].expand(b, -1, -1) * h_tilde_new.unsqueeze(1)).sum(dim=-1)
            + torch.sort(w_eff_new[:, s_sl, m_sl].expand(b, -1, -1) * action_onehot.unsqueeze(1), dim=-1).values.sum(dim=-1)
        )
    else:
        x_hat_next = torch.zeros_like(x_t)

    next_state = V3OrganismState(
        h=h_new,
        h_avg=h_avg_new,
        b_homeo=b_homeo_new,
        m=m_k,
        m_bar=mb_k,
        v_0=v_0_new,
        err_var_ema=err_var_ema_new,
        W_delta=w_delta_new,
        E_trace=e_trace_new,
        prev_x_pred=x_hat_next,
        prev_h_tilde=h_tilde_new,
        prev_action_onehot=action_onehot,
        prev_v=v_new,
        t_step=state.t_step + 1,
    )
    logits_mean_post = logits.mean(dim=-1, keepdim=True)
    v_logits_orth = logits_mean_post + (logits - logits_mean_post).detach()
    pi_orth = F.softmax(v_logits_orth / t_cur.detach(), dim=-1)
    v_est_orth = torch.sort(pi_orth * (2.0 * torch.tanh(0.5 * v_logits_orth)), dim=-1).values.sum(dim=-1) + v_0_new.squeeze(-1)
    aux = {
        "pred_mse_t": pred_mse_t,
        "logits": logits,
        "shunt_mean": shunt_accum.mean(),
        "v_est_orth": v_est_orth,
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
) -> tuple[list[torch.Tensor], dict[str, float]]:
    """Run differentiable truncated Meta-TBPTT on development seeds (`5101..5105`, all 280 params)."""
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
    chunk_v_ests: list[torch.Tensor] = []
    seed_t = torch.tensor(world.seeds, dtype=torch.long, device=dev)
    same_seed_mask = (seed_t.unsqueeze(1) == seed_t.unsqueeze(0)) & (~torch.eye(b_size, dtype=torch.bool, device=dev))
    same_seed_cnt = same_seed_mask.sum(dim=1)
    has_per_seed_loo = bool((same_seed_cnt > 0).all().item())
    same_seed_w = same_seed_mask.to(torch.float32).T / same_seed_cnt.to(torch.float32).clamp(min=1.0).unsqueeze(0)

    for t in range(t_total):
        action, pi, log_pi, x_hat_next, state, aux = step_v3_organism(
            org,
            state,
            x_t,
            prev_reward,
            plastic=plastic,
            use_world_pred=use_world_pred,
            gumbel_noise=gumbel_stream[t],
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
        chunk_v_ests.append(aux["v_est_orth"])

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
            if has_per_seed_loo:
                baseline = torch.matmul(ret_mat, same_seed_w)
            elif b_size > 1:
                baseline = (ret_mat.sum(dim=1, keepdim=True) - ret_mat) / float(b_size - 1)
            else:
                baseline = ret_mat.mean(dim=1, keepdim=True)

            gamma_val = float(org.gamma.detach().reshape(-1)[0].item())
            val_targs: list[torch.Tensor] = [torch.zeros_like(chunk_rewards[0])] * c_len
            running_v = torch.zeros_like(chunk_rewards[0]) if t == t_total - 1 else chunk_v_ests[-1].detach()
            for idx in range(c_len - 1, -1, -1):
                running_v = chunk_rewards[idx] + gamma_val * running_v
                val_targs[idx] = running_v.clamp(-2.5, 2.5)
            loss_val = F.smooth_l1_loss(torch.stack(chunk_v_ests, dim=0), torch.stack(val_targs, dim=0).detach())

            adv = (ret_mat - baseline).detach()
            loss_pg = -(adv * torch.stack(chunk_log_pis, dim=0)).mean()
            loss_pred = torch.stack(chunk_pred_mses, dim=0).mean()
            loss_ent = -0.012 * torch.stack(chunk_entropies, dim=0).mean()
            chunk_loss = loss_pg + (0.02 * loss_pred if use_world_pred else 0.0) + 0.03 * loss_val + loss_ent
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
            chunk_v_ests.clear()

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
    shuffle_feedback: bool = False,
    zero_h_on_delay: bool = False,
    lesion_mask: torch.Tensor | None = None,
    gumbel_stream: torch.Tensor | None = None,
    deterministic: bool = False,
    feedback_seed: int = 999,
    reward_offset: float = 0.0,
    use_nvrtc: bool = True,
) -> dict[str, Any]:
    """Run strictly gradient-free adult evaluation (`torch.no_grad()`, NVRTC CUDA kernel or TorchScript fallback)."""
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

    world_offset = float(getattr(getattr(world, "config", None), "reward_offset", 0.0))
    if float(reward_offset) != 0.0 and world_offset != 0.0:
        raise ValueError(
            f"Conflicting reward_offset: world.config.reward_offset={world_offset} and reward_offset={reward_offset}"
        )

    keep_mask = None
    if lesion_mask is not None:
        keep_mask = lesion_mask.to(device=dev, dtype=torch.float32)
        if keep_mask.ndim == 1:
            keep_mask = keep_mask.unsqueeze(0)

    exp = _expand_org_tensors(org, b_size)
    k_substeps = max(1, int(org.config.ei_microsteps))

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

    use_cuda_fused = bool(
        use_nvrtc
        and dev.type == "cuda"
        and world.port_dim <= 32
        and org.num_neurons <= 128
        and world.action_dim <= 16
    )

    if use_cuda_fused:
        keep_mask_b = keep_mask.expand(b_size, org.num_neurons).contiguous() if keep_mask is not None else None
        state_bufs = {
            "h": state.h.contiguous(),
            "h_avg": state.h_avg.contiguous(),
            "b_homeo": state.b_homeo.contiguous(),
            "m": state.m.contiguous(),
            "m_bar": state.m_bar.contiguous(),
            "v_0": state.v_0.reshape(b_size).contiguous(),
            "err_var_ema": state.err_var_ema.contiguous(),
            "W_delta": state.W_delta.contiguous(),
            "W_eff": exp["w_eff_init"].clone().contiguous(),
            "E_trace": state.E_trace.contiguous(),
            "prev_x_pred": state.prev_x_pred.contiguous(),
            "prev_h_tilde": state.prev_h_tilde.contiguous(),
            "prev_action_onehot": state.prev_action_onehot.contiguous(),
            "prev_v": state.prev_v.reshape(b_size).contiguous(),
        }
        param_bufs: dict[str, torch.Tensor] = {
            "W_init": exp["W_init"].contiguous(),
            "struct_mask": exp["struct_mask"].contiguous(),
            "axon_mask": exp["axon_mask"].contiguous(),
            "inv_fan": exp["inv_fan"].contiguous(),
            "r_mem": exp["r_mem"].contiguous(),
            "p_exc": exp["p_exc"].contiguous(),
            "p_inh": exp["p_inh"].contiguous(),
            "homeo_target": exp["homeo_target"].contiguous(),
            "homeo_rate": exp["homeo_rate"].contiguous(),
            "base_drive": exp["base_drive"].contiguous(),
            "exc_gain": exp["exc_gain"].contiguous(),
            "ampa_max": exp["ampa_max"].contiguous(),
            "shunt_gain": exp["shunt_gain"].contiguous(),
            "mod_emit_i": exp["mod_emit_i"].contiguous(),
            "mod_rec_i": exp["mod_rec_i"].contiguous(),
            "elig_lambda": exp["elig_lambda"].contiguous(),
            "decay_loss_logit": exp["decay_loss_logit"].contiguous(),
            "decay_loss": exp["decay_loss"].contiguous(),
            "eta_base": exp["eta_base"].contiguous(),
            "oja_decay": exp["oja_decay"].contiguous(),
            "b_plast": exp["b_plast"].contiguous(),
            "edge_mod_gain": exp["edge_mod_gain"].contiguous(),
            "mod_rate": exp["mod_rate"].contiguous(),
            "mod_proj": exp["mod_proj"].contiguous(),
            "mod_bias": exp["mod_bias"].contiguous(),
            "gamma": exp["gamma"].reshape(b_size).contiguous(),
            "v_base_lr": exp["v_base_lr"].reshape(b_size).contiguous(),
            "h_avg_rate": exp["h_avg_rate"].reshape(b_size).contiguous(),
            "action_temp": exp["action_temp"].reshape(b_size).contiguous(),
            "temp_mod_w": exp["temp_mod_w"].contiguous(),
            "mod_desens_rate": exp["mod_desens_rate"].reshape(b_size).contiguous(),
            "surp_scale": exp["surp_scale"].reshape(b_size).contiguous(),
            "surp_var_rate": exp["surp_var_rate"].reshape(b_size).contiguous(),
        }
        if exp["homo_mod_w1"] is not None:
            param_bufs.update(
                {
                    "hm_w1": exp["homo_mod_w1"].contiguous(),
                    "hm_b1": exp["homo_mod_b1"].contiguous(),
                    "hm_w2": exp["homo_mod_w2"].contiguous(),
                    "hm_b2": exp["homo_mod_b2"].contiguous(),
                    "hm_rg": exp["homo_mod_rule_gain"].reshape(b_size).contiguous(),
                    "he_w1": exp["homo_edge_w1"].contiguous(),
                    "he_b1": exp["homo_edge_b1"].contiguous(),
                    "he_w2": exp["homo_edge_w2"].contiguous(),
                    "he_b2": exp["homo_edge_b2"].contiguous(),
                    "he_rg": exp["homo_edge_rule_gain"].reshape(b_size).contiguous(),
                }
            )
        out_bufs = {
            "action": torch.empty((b_size,), dtype=torch.long, device=dev),
            "pred_mse": torch.empty((b_size,), dtype=torch.float32, device=dev),
            "logits": torch.empty((b_size, world.action_dim), dtype=torch.float32, device=dev),
            "shunt_mean": torch.empty((b_size,), dtype=torch.float32, device=dev),
        }

        for t in range(t_total):
            if zero_h_on_delay and hasattr(world, "is_ready_phase"):
                ready_now = world.is_ready_phase().to(dev)
                if bool(ready_now.any().item()):
                    state_bufs["h"][ready_now] = 0.0
            if keep_mask_b is not None:
                state_bufs["h"].mul_(keep_mask_b)

            r_in = prev_reward * shuf_rew_signs[t] if (shuffle_feedback and shuf_rew_signs is not None) else prev_reward
            if reward_offset != 0.0 and t > 0:
                r_in = r_in + float(reward_offset)
            if shuffle_feedback and shuf_err_perms is not None and t > 0:
                raw_err = x_t - state_bufs["prev_x_pred"]
                err_override: Optional[torch.Tensor] = raw_err[:, shuf_err_perms[t]].contiguous()
            else:
                err_override = None

            g_t: Optional[torch.Tensor] = (
                None if (deterministic or gumbel_stream is None) else gumbel_stream[t].contiguous()
            )
            nvrtc_step_v3_batch(
                b_size=b_size,
                port_dim=world.port_dim,
                num_neurons=org.num_neurons,
                action_dim=world.action_dim,
                t_step=t,
                k_substeps=k_substeps,
                plastic=plastic,
                use_world_pred=use_world_pred,
                deterministic=deterministic,
                x_t=x_t.contiguous(),
                prev_reward=r_in.contiguous(),
                gumbel_noise=g_t,
                pred_err_override=err_override,
                lesion_mask=keep_mask_b,
                state_bufs=state_bufs,
                param_bufs=param_bufs,
                out_bufs=out_bufs,
            )
            if keep_mask_b is not None:
                state_bufs["h"].mul_(keep_mask_b)

            action = out_bufs["action"].clone()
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
            rec_pred_mse.append(out_bufs["pred_mse"].clone())
            rec_logits.append(out_bufs["logits"].clone())
            x_t = next_x
            prev_reward = reward

        final_state = V3OrganismState(
            h=state_bufs["h"],
            h_avg=state_bufs["h_avg"],
            b_homeo=state_bufs["b_homeo"],
            m=state_bufs["m"],
            m_bar=state_bufs["m_bar"],
            v_0=state_bufs["v_0"].reshape(b_size, 1),
            err_var_ema=state_bufs["err_var_ema"],
            W_delta=state_bufs["W_delta"],
            E_trace=state_bufs["E_trace"],
            prev_x_pred=state_bufs["prev_x_pred"],
            prev_h_tilde=state_bufs["prev_h_tilde"],
            prev_action_onehot=state_bufs["prev_action_onehot"],
            prev_v=state_bufs["prev_v"].reshape(b_size, 1),
            t_step=t_total,
        )
    else:
        h = state.h
        h_avg = state.h_avg
        b_homeo = state.b_homeo
        m = state.m
        m_bar = state.m_bar
        v_0 = state.v_0
        err_var_ema = state.err_var_ema
        w_delta = state.W_delta
        w_eff_cur = exp["w_eff_init"]
        e_trace = state.E_trace
        prev_x_pred = state.prev_x_pred
        prev_h_tilde = state.prev_h_tilde
        prev_action_onehot = state.prev_action_onehot
        prev_v = state.prev_v

        for t in range(t_total):
            if zero_h_on_delay and hasattr(world, "is_ready_phase"):
                ready_now = world.is_ready_phase().to(dev)
                if bool(ready_now.any().item()):
                    h = torch.where(ready_now.unsqueeze(-1), torch.zeros_like(h), h)

            if keep_mask is not None:
                h = h * keep_mask

            r_in = prev_reward * shuf_rew_signs[t] if (shuffle_feedback and shuf_rew_signs is not None) else prev_reward
            if reward_offset != 0.0 and t > 0:
                r_in = r_in + float(reward_offset)
            if shuffle_feedback and shuf_err_perms is not None and t > 0:
                raw_err = x_t - prev_x_pred
                err_override_j: Optional[torch.Tensor] = raw_err[:, shuf_err_perms[t]]
            else:
                err_override_j = None

            g_t_j: Optional[torch.Tensor] = None if (deterministic or gumbel_stream is None) else gumbel_stream[t]

            (
                action,
                pred_mse_t,
                logits,
                h,
                h_avg,
                b_homeo,
                m,
                m_bar,
                v_0,
                err_var_ema,
                w_delta,
                w_eff_cur,
                e_trace,
                prev_x_pred,
                prev_h_tilde,
                prev_action_onehot,
                prev_v,
                _,
            ) = _jit_v3_step_core(
                x_t,
                r_in,
                t,
                k_substeps,
                h,
                h_avg,
                b_homeo,
                m,
                m_bar,
                v_0,
                err_var_ema,
                w_delta,
                e_trace,
                prev_x_pred,
                prev_h_tilde,
                prev_action_onehot,
                prev_v,
                exp["W_init"],
                w_eff_cur,
                exp["struct_mask"],
                exp["axon_mask"],
                exp["inv_fan"],
                exp["r_mem"],
                exp["p_exc"],
                exp["p_inh"],
                exp["homeo_target"],
                exp["homeo_rate"],
                exp["base_drive"],
                exp["exc_gain"],
                exp["ampa_max"],
                exp["shunt_gain"],
                exp["mod_emit_i"],
                exp["mod_rec_i_t"],
                exp["elig_lambda"],
                exp["one_m_lam"],
                exp["decay_loss_logit"],
                exp["decay_loss"],
                exp["eta_base"],
                exp["oja_decay"],
                exp["b_plast"],
                exp["emg_flat"],
                exp["dk_m"],
                exp["dk_mb"],
                exp["mod_proj"],
                exp["mod_bias"],
                exp["gamma"],
                exp["v_base_lr"],
                exp["h_avg_rate"],
                exp["action_temp"],
                exp["temp_mod_w"],
                exp["surp_scale"],
                exp["surp_var_rate"],
                exp["homo_mod_w1"],
                exp["homo_mod_b1"],
                exp["homo_mod_w2"],
                exp["homo_mod_b2"],
                exp["homo_mod_rule_gain"],
                exp["homo_edge_w1_t"],
                exp["homo_edge_b1_exp"],
                exp["homo_edge_w2_t"],
                exp["homo_edge_b2_exp"],
                exp["homo_edge_rule_gain"],
                g_t_j,
                err_override_j,
                keep_mask,
                plastic,
                use_world_pred,
                deterministic,
            )
            if keep_mask is not None:
                h = h * keep_mask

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
            rec_pred_mse.append(pred_mse_t)
            rec_logits.append(logits)

            x_t = next_x
            prev_reward = reward

        final_state = V3OrganismState(
            h=h,
            h_avg=h_avg,
            b_homeo=b_homeo,
            m=m,
            m_bar=m_bar,
            v_0=v_0,
            err_var_ema=err_var_ema,
            W_delta=w_delta,
            E_trace=e_trace,
            prev_x_pred=prev_x_pred,
            prev_h_tilde=prev_h_tilde,
            prev_action_onehot=prev_action_onehot,
            prev_v=prev_v,
            t_step=t_total,
        )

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
        "final_state": final_state,
        "logits_trace": torch.stack(rec_logits, dim=0),
    }


def build_v3_handcrafted_baseline(
    *,
    num_neurons: int = 64,
    port_dim: int = 12,
    action_dim: int = 5,
    birth_seed: int = 0,
    device: torch.device | str = "cpu",
) -> V3DevelopedOrganism:
    """Traditional homogeneous 3-factor baseline (`0` genome params) on clean 4-equation unified graph."""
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
    struct_mask = torch.where(is_ii, ii_mask, valid)

    bids = geom["block_ids"]
    init_std = torch.full((v, v), 0.15, dtype=torch.float32, device=dev)
    init_std[bids == BLK_S_TO_I] = 0.75
    init_std[bids == BLK_I_TO_I] = 0.20
    init_std[bids == BLK_I_TO_S] = 0.15
    init_std[bids == BLK_M_TO_I] = 0.20
    init_std[bids == BLK_M_TO_S] = 0.05
    init_std[bids == BLK_I_TO_M] = 0.03

    ei_vec = torch.ones((v,), dtype=torch.float32, device=dev)
    ei_vec[port_dim + num_neurons // 2 : port_dim + num_neurons] = -1.0
    p_exc_cell = 0.5 * (1.0 + ei_vec[i_sl])
    efferent_mask = torch.ones((v, v), dtype=torch.float32, device=dev)
    efferent_mask[m_sl, i_sl] = p_exc_cell.unsqueeze(0).expand(action_dim, num_neurons)
    efferent_mask[s_sl, i_sl] = p_exc_cell.unsqueeze(0).expand(port_dim, num_neurons)
    axon_mask = valid * efferent_mask

    eff_conn = torch.where(is_ii, 0.30 * ii_zero, axon_mask)
    fan_s = eff_conn[:, s_sl].sum(dim=1, keepdim=True).clamp(min=1.0).expand(v, port_dim)
    fan_i = eff_conn[:, i_sl].sum(dim=1, keepdim=True).clamp(min=1.0).expand(v, num_neurons)
    fan_m = eff_conn[:, m_sl].sum(dim=1, keepdim=True).clamp(min=1.0).expand(v, action_dim)
    block_fan_in = torch.cat([fan_s, fan_i, fan_m], dim=1)

    w_init = (draws.z_graph * init_std / block_fan_in.sqrt()) * struct_mask

    decay_loss = torch.full((v, v), 0.04, dtype=torch.float32, device=dev)
    decay_loss[bids == BLK_I_TO_S] = 0.01
    decay_loss[bids == BLK_M_TO_S] = 0.01
    decay_loss[bids == BLK_S_TO_I] = 0.02
    decay_loss[bids == BLK_I_TO_M] = 0.015

    edge_lr = torch.full((v, v), 0.5, dtype=torch.float32, device=dev)
    edge_lr[bids == BLK_S_TO_I] = 0.25
    edge_lr[bids == BLK_I_TO_S] = 4.0
    edge_lr[bids == BLK_M_TO_S] = 2.0
    edge_lr[bids == BLK_M_TO_I] = 0.0
    edge_lr[bids == BLK_I_TO_M] = 24.0

    elig_lambda = torch.full((v, v), 0.50, dtype=torch.float32, device=dev)
    elig_lambda[bids == BLK_I_TO_S] = 0.0
    elig_lambda[bids == BLK_M_TO_S] = 0.0
    elig_lambda[bids == BLK_S_TO_I] = 0.0
    elig_lambda[bids == BLK_I_TO_M] = 0.0

    b_plast = torch.zeros((v, v), dtype=torch.float32, device=dev)
    b_plast[bids == BLK_I_TO_S] = 1.0
    b_plast[bids == BLK_M_TO_S] = 1.0

    edge_mg = torch.zeros((v, v, 3), dtype=torch.float32, device=dev)
    edge_mg[bids == BLK_I_TO_I, 0] = 0.80
    edge_mg[bids == BLK_I_TO_M, 0] = 1.40

    oja_decay = torch.zeros((v, v), dtype=torch.float32, device=dev)
    oja_decay[bids == BLK_I_TO_I] = 0.02
    oja_decay[bids == BLK_S_TO_I] = 0.02
    oja_decay[bids == BLK_I_TO_M] = 0.02

    def ones_v(val: float) -> torch.Tensor:
        return torch.full((v,), val, dtype=torch.float32, device=dev)

    mod_proj = torch.zeros((3, 5), dtype=torch.float32, device=dev)
    mod_proj[0, 0] = 1.5
    mod_proj[1, 4] = 0.8

    return V3DevelopedOrganism(
        config=cfg,
        num_neurons=num_neurons,
        birth_seed=int(birth_seed),
        arch_name="handcrafted_baseline",
        valid_mask=valid,
        ii_self_zero=ii_zero,
        struct_mask=struct_mask,
        axon_mask=axon_mask,
        block_fan_in=block_fan_in,
        W_init=w_init,
        tau=ones_v(0.55),
        ei_sign=ei_vec,
        homeo_target=ones_v(0.05),
        homeo_rate=ones_v(0.01),
        base_drive=ones_v(-0.20),
        exc_gain=ones_v(1.5),
        ampa_max=ones_v(4.0),
        shunt_gain=ones_v(0.0),
        node_lr_scale=ones_v(1.0),
        mod_emit_proj=torch.zeros((v, 3), dtype=torch.float32, device=dev),
        mod_rec_gain=torch.zeros((v, 3), dtype=torch.float32, device=dev),
        conn_prob=torch.full((v, v), 0.30, dtype=torch.float32, device=dev),
        init_std=init_std,
        elig_lambda=elig_lambda,
        decay_loss_logit=torch.full((v, v), -2.4, dtype=torch.float32, device=dev),
        decay_loss=decay_loss,
        edge_lr=edge_lr,
        oja_decay=oja_decay,
        b_plast=b_plast,
        edge_mod_gain=edge_mg,
        mod_rate=torch.tensor([16.0, 10.0, 18.0], dtype=torch.float32, device=dev),
        mod_proj=mod_proj,
        mod_bias=torch.zeros((3,), dtype=torch.float32, device=dev),
        gamma=torch.tensor([0.90], dtype=torch.float32, device=dev),
        v_base_lr=torch.tensor([0.02], dtype=torch.float32, device=dev),
        h_avg_rate=torch.tensor([0.05], dtype=torch.float32, device=dev),
        action_temp=torch.tensor([0.14], dtype=torch.float32, device=dev),
        temp_mod_w=torch.zeros((3,), dtype=torch.float32, device=dev),
        mod_desens_rate=torch.tensor([7.0], dtype=torch.float32, device=dev),
        surp_scale=torch.tensor([1.0], dtype=torch.float32, device=dev),
        surp_var_rate=torch.tensor([0.08], dtype=torch.float32, device=dev),
    )
