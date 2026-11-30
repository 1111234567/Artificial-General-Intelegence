"""Developed organism dynamics, local 3-factor/type-specific plasticity, and adult blind rollout.

Strict constraints enforced:
- Adult evaluation (`run_adult_life`) runs strictly inside `with torch.no_grad():`
  and never calls `Tensor.backward`.
- All plasticity updates are local in time and space (no backprop, no task/era labels).
- Supports `plastic=False` (`genomic_frozen_plasticity`), `use_world_pred=False`
  (`genomic_no_world_pred`), `shuffle_feedback=True` (negative control), and
  exact dual permutation equivariance (`< 1e-5`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F

from .genome import DevelopedOrganism, DevelopmentalGenome, GenomicConfig, develop_organism
from .world import CompositionalCausalWorld


def _smooth_saturate(w: torch.Tensor, core: float = 2.5) -> torch.Tensor:
    """Identity on [-core, +core] with smooth C1 saturation beyond core."""
    aw = w.abs()
    over = F.relu(aw - core)
    return torch.where(aw > core, torch.sign(w) * (core + torch.tanh(over)), w)


@dataclass
class OrganismState:
    """Mutable in-life neural, neuromodulatory, and synaptic state for a batch `B`."""

    h: torch.Tensor
    h_avg: torch.Tensor
    b_homeo: torch.Tensor
    m: torch.Tensor
    r_avg: torch.Tensor
    W_rec_fast: torch.Tensor
    W_rec_slow: torch.Tensor
    E_rec: torch.Tensor
    W_in_delta: torch.Tensor
    W_pred_delta: torch.Tensor
    W_pred_act: torch.Tensor
    W_act_fast: torch.Tensor
    W_act_slow: torch.Tensor
    E_act: torch.Tensor
    prev_x_pred: torch.Tensor
    prev_h: torch.Tensor
    prev_action_onehot: torch.Tensor
    prev_action_residual: torch.Tensor
    prev_logits: torch.Tensor
    t_step: int = 0

    def detach(self) -> "OrganismState":
        """Detach all tensors at truncated meta-TBPTT boundaries while keeping values continuous."""
        return OrganismState(
            h=self.h.detach(),
            h_avg=self.h_avg.detach(),
            b_homeo=self.b_homeo.detach(),
            m=self.m.detach(),
            r_avg=self.r_avg.detach(),
            W_rec_fast=self.W_rec_fast.detach(),
            W_rec_slow=self.W_rec_slow.detach(),
            E_rec=self.E_rec.detach(),
            W_in_delta=self.W_in_delta.detach(),
            W_pred_delta=self.W_pred_delta.detach(),
            W_pred_act=self.W_pred_act.detach(),
            W_act_fast=self.W_act_fast.detach(),
            W_act_slow=self.W_act_slow.detach(),
            E_act=self.E_act.detach(),
            prev_x_pred=self.prev_x_pred.detach(),
            prev_h=self.prev_h.detach(),
            prev_action_onehot=self.prev_action_onehot.detach(),
            prev_action_residual=self.prev_action_residual.detach(),
            prev_logits=self.prev_logits.detach(),
            t_step=self.t_step,
        )


def _v(t: torch.Tensor, batched: bool) -> torch.Tensor:
    """Ensure leading batch dimension for single or population-batched `DevelopedOrganism` fields."""
    return t if batched else t.unsqueeze(0)


def init_organism_state(org: DevelopedOrganism, batch_size: int) -> OrganismState:
    """Create initial zero-plastic-delta state for a newborn organism."""
    dev = org.W_rec_init.device
    n = org.config.num_neurons
    p = org.config.port_dim
    a = org.config.action_dim
    m_dim = org.config.mod_dim
    b = int(batch_size)
    return OrganismState(
        h=torch.zeros((b, n), dtype=torch.float32, device=dev),
        h_avg=torch.zeros((b, n), dtype=torch.float32, device=dev),
        b_homeo=torch.zeros((b, n), dtype=torch.float32, device=dev),
        m=torch.zeros((b, m_dim), dtype=torch.float32, device=dev),
        r_avg=torch.zeros((b, 1), dtype=torch.float32, device=dev),
        W_rec_fast=torch.zeros((b, n, n), dtype=torch.float32, device=dev),
        W_rec_slow=torch.zeros((b, n, n), dtype=torch.float32, device=dev),
        E_rec=torch.zeros((b, n, n), dtype=torch.float32, device=dev),
        W_in_delta=torch.zeros((b, n, p), dtype=torch.float32, device=dev),
        W_pred_delta=torch.zeros((b, p, n), dtype=torch.float32, device=dev),
        W_pred_act=_v(org.W_pred_act_init, org.is_batched).expand(b, -1, -1).clone(),
        W_act_fast=torch.zeros((b, a, n), dtype=torch.float32, device=dev),
        W_act_slow=torch.zeros((b, a, n), dtype=torch.float32, device=dev),
        E_act=torch.zeros((b, a, n), dtype=torch.float32, device=dev),
        prev_x_pred=torch.zeros((b, p), dtype=torch.float32, device=dev),
        prev_h=torch.zeros((b, n), dtype=torch.float32, device=dev),
        prev_action_onehot=torch.zeros((b, a), dtype=torch.float32, device=dev),
        prev_action_residual=torch.zeros((b, a), dtype=torch.float32, device=dev),
        prev_logits=torch.zeros((b, a), dtype=torch.float32, device=dev),
        t_step=0,
    )


def permute_organism_state(
    state: OrganismState,
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> OrganismState:
    """Permute sensory/action tensors inside `OrganismState` for mid-life equivariance."""
    w_in = state.W_in_delta
    w_pred = state.W_pred_delta
    w_pa = state.W_pred_act
    pxp = state.prev_x_pred
    w_af = state.W_act_fast
    w_as = state.W_act_slow
    e_act = state.E_act
    pao = state.prev_action_onehot
    par = state.prev_action_residual
    plog = state.prev_logits

    if port_perm is not None:
        pp = port_perm.to(device=w_in.device, dtype=torch.long)
        w_in = w_in[:, :, pp]
        w_pred = w_pred[:, pp, :]
        w_pa = w_pa[:, pp, :]
        pxp = pxp[:, pp]
    if action_perm is not None:
        ap = action_perm.to(device=w_af.device, dtype=torch.long)
        w_pa = w_pa[:, :, ap]
        w_af = w_af[:, ap, :]
        w_as = w_as[:, ap, :]
        e_act = e_act[:, ap, :]
        pao = pao[:, ap]
        par = par[:, ap]
        plog = plog[:, ap]

    return OrganismState(
        h=state.h.clone(),
        h_avg=state.h_avg.clone(),
        b_homeo=state.b_homeo.clone(),
        m=state.m.clone(),
        r_avg=state.r_avg.clone(),
        W_rec_fast=state.W_rec_fast.clone(),
        W_rec_slow=state.W_rec_slow.clone(),
        E_rec=state.E_rec.clone(),
        W_in_delta=w_in.clone(),
        W_pred_delta=w_pred.clone(),
        W_pred_act=w_pa.clone(),
        W_act_fast=w_af.clone(),
        W_act_slow=w_as.clone(),
        E_act=e_act.clone(),
        prev_x_pred=pxp.clone(),
        prev_h=state.prev_h.clone(),
        prev_action_onehot=pao.clone(),
        prev_action_residual=par.clone(),
        prev_logits=plog.clone(),
        t_step=state.t_step,
    )


def step_organism(
    org: DevelopedOrganism,
    state: OrganismState,
    x_t: torch.Tensor,
    prev_reward: torch.Tensor,
    *,
    plastic: bool = True,
    use_world_pred: bool = True,
    gumbel_noise: torch.Tensor | None = None,
    pred_err_override: torch.Tensor | None = None,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, OrganismState, dict[str, torch.Tensor]]:
    """Advance organism one tick without autograd inside plasticity."""
    b = int(x_t.shape[0])
    n = org.config.num_neurons
    a = org.config.action_dim
    bat = org.is_batched

    # 1. Sensory prediction error from t-1 -> t
    if use_world_pred and state.t_step > 0:
        if pred_err_override is not None:
            pred_err = pred_err_override
        else:
            pred_err = x_t - state.prev_x_pred
        pred_mse_t = torch.mean(pred_err * pred_err, dim=-1)
        err_norm = torch.sqrt(pred_mse_t.unsqueeze(-1) + 1e-8) * org.pred_err_scale
    else:
        pred_err = torch.zeros_like(x_t)
        pred_mse_t = torch.zeros((b,), dtype=x_t.dtype, device=x_t.device)
        err_norm = torch.zeros((b, 1), dtype=x_t.dtype, device=x_t.device)

    # 2. Somatic integration across heterogeneous cell timescales tau_i
    w_in_eff = _v(org.W_in_init, bat) + state.W_in_delta
    i_sens = torch.bmm(w_in_eff, x_t.unsqueeze(-1)).squeeze(-1)
    if use_world_pred and state.t_step > 0:
        i_err = torch.bmm(_v(org.W_err_init, bat).expand(b, -1, -1), pred_err.unsqueeze(-1)).squeeze(-1)
    else:
        i_err = torch.zeros((b, n), dtype=x_t.dtype, device=x_t.device)
    i_eff = torch.bmm(_v(org.W_eff_init, bat).expand(b, -1, -1), state.prev_action_onehot.unsqueeze(-1)).squeeze(-1)
    i_rew = prev_reward.unsqueeze(-1) * _v(org.reward_gate, bat)
    i_mod = torch.bmm(state.m.unsqueeze(1), _v(org.mod_mem_gain, bat).expand(b, -1, -1).transpose(-1, -2)).squeeze(1)

    ff = _v(org.fast_frac, bat)
    w_rec_eff = _v(org.W_rec_init, bat) + ff * state.W_rec_fast + (1.0 - ff) * state.W_rec_slow
    i_rec = torch.bmm(w_rec_eff, state.h.unsqueeze(-1)).squeeze(-1)

    drive = _v(org.gain, bat) * (
        i_rec + i_sens + i_err + i_eff + i_rew + i_mod + _v(org.intrinsic_bias, bat) + state.b_homeo
    )
    drive_mean = drive.mean(dim=-1, keepdim=True)
    drive_std = torch.sqrt(torch.mean((drive - drive_mean) ** 2, dim=-1, keepdim=True) + 1e-6)
    z_thr = drive - org.lat_inh_gain * drive_mean - org.lat_std_gain * drive_std
    tau = _v(org.tau, bat)
    h_new = tau * state.h + (1.0 - tau) * torch.tanh(F.relu(z_thr))
    h_avg_new = 0.95 * state.h_avg + 0.05 * h_new
    b_homeo_new = _smooth_saturate(
        state.b_homeo + _v(org.homeo_rate, bat) * (_v(org.homeo_target, bat) - h_avg_new),
        core=1.5,
    )

    # 3. 2D neuromodulator broadcast m_t emitted by cell population + feedback
    w_act_cur = _v(org.W_act_init, bat) + state.W_act_fast + state.W_act_slow
    v_next_est = torch.bmm(w_act_cur, h_new.unsqueeze(-1)).squeeze(-1).max(dim=-1).values
    td_col = (prev_reward + org.td_gamma.squeeze(-1) * v_next_est).unsqueeze(-1)
    rew_col = prev_reward.unsqueeze(-1)
    rpe = td_col - state.r_avg
    r_avg_new = (1.0 - org.reward_pred_decay) * state.r_avg + org.reward_pred_decay * rew_col
    m_pop = torch.bmm(h_new.unsqueeze(1), _v(org.mod_emit_proj, bat).expand(b, -1, -1)).squeeze(1) / math.sqrt(float(n))
    m_drive = (
        m_pop
        + td_col * _v(org.mod_from_reward, bat)
        + rpe * _v(org.mod_from_rpe, bat)
        + err_norm * _v(org.mod_from_pred_err, bat)
        + _v(org.mod_bias, bat)
    )
    m_alpha = _v(org.mod_alpha, bat)
    m_new = (1.0 - m_alpha) * state.m + m_alpha * torch.tanh(m_drive)

    # 4. Local type-specific synaptic self-modification (never uses autograd)
    if plastic and state.t_step > 0:
        hebb = h_new.unsqueeze(2) * state.h.unsqueeze(1) - _v(org.act_thresh_ab, bat)
        lam = _v(org.elig_lambda, bat)
        mask_b = _v(org.mask, bat)
        e_rec_new = (lam * state.E_rec + (1.0 - lam) * hebb) * mask_b

        mgf = _v(org.mod_gain_fast, bat)
        mgs = _v(org.mod_gain_slow, bat)
        mod_f = m_new[:, 0, None, None] * mgf[:, :, :, 0] + m_new[:, 1, None, None] * mgf[:, :, :, 1]
        mod_s = m_new[:, 0, None, None] * mgs[:, :, :, 0] + m_new[:, 1, None, None] * mgs[:, :, :, 1]
        oja_term = _v(org.oja_decay, bat) * (h_new * h_new).unsqueeze(2)
        w_rec_fast_new = (
            _smooth_saturate(
                _v(org.fast_decay, bat) * state.W_rec_fast
                + _v(org.lr_fast, bat) * torch.tanh(mod_f) * e_rec_new
                - oja_term * state.W_rec_fast
            )
            * mask_b
        )
        w_rec_slow_new = (
            _smooth_saturate(
                _v(org.slow_decay, bat) * state.W_rec_slow
                + _v(org.lr_slow, bat) * torch.tanh(mod_s) * e_rec_new
                - 0.25 * oja_term * state.W_rec_slow
            )
            * mask_b
        )

        # Motor readout error-corrective 3-factor local update
        act_lam = _v(org.act_elig_decay, bat).unsqueeze(1)
        e_act_new = act_lam * state.E_act + state.prev_action_onehot.unsqueeze(2) * state.prev_h.unsqueeze(1)
        prev_h_norm = (state.prev_h * state.prev_h).sum(dim=-1, keepdim=True).clamp(min=1.0)
        prev_v_chosen = (state.prev_logits * state.prev_action_onehot).sum(dim=-1, keepdim=True)
        mod_act_f = (
            torch.bmm(m_new.unsqueeze(1), _v(org.act_mod_fast, bat).expand(b, -1, -1).transpose(-1, -2)).squeeze(1)
            - org.act_val_damp * prev_v_chosen
        )
        mod_act_s = (
            torch.bmm(m_new.unsqueeze(1), _v(org.act_mod_slow, bat).expand(b, -1, -1).transpose(-1, -2)).squeeze(1)
            - org.act_val_damp * prev_v_chosen
        )
        w_act_fast_new = _smooth_saturate(
            _v(org.act_fast_decay, bat).unsqueeze(1) * state.W_act_fast
            + ((_v(org.act_lr_fast, bat) * mod_act_f) / prev_h_norm).unsqueeze(1) * e_act_new
        )
        w_act_slow_new = _smooth_saturate(
            _v(org.act_slow_decay, bat).unsqueeze(1) * state.W_act_slow
            + ((_v(org.act_lr_slow, bat) * mod_act_s) / prev_h_norm).unsqueeze(1) * e_act_new
        )

        # Sensory input Oja/Hebbian update
        w_in_delta_new = _smooth_saturate(
            _v(org.in_decay, bat).unsqueeze(-1) * state.W_in_delta
            + _v(org.in_lr, bat).unsqueeze(-1)
            * (h_new.unsqueeze(2) * x_t.unsqueeze(1) - (h_new * h_new).unsqueeze(2) * state.W_in_delta)
        )

        # Local normalized delta rule on next-step sensory predictor
        if use_world_pred:
            w_pred_delta_new = _smooth_saturate(
                _v(org.pred_decay, bat).unsqueeze(-1) * state.W_pred_delta
                + (pred_err.unsqueeze(2) * state.prev_h.unsqueeze(1))
                * (_v(org.pred_lr, bat).unsqueeze(1) / prev_h_norm.unsqueeze(1))
            )
            w_pred_act_new = _smooth_saturate(
                _v(org.pred_act_decay, bat).unsqueeze(-1) * state.W_pred_act
                + _v(org.pred_act_lr, bat).unsqueeze(-1)
                * (pred_err.unsqueeze(2) * state.prev_action_onehot.unsqueeze(1))
            )
        else:
            w_pred_delta_new = state.W_pred_delta
            w_pred_act_new = state.W_pred_act
    else:
        e_rec_new = state.E_rec
        w_rec_fast_new = state.W_rec_fast
        w_rec_slow_new = state.W_rec_slow
        e_act_new = state.E_act
        w_act_fast_new = state.W_act_fast
        w_act_slow_new = state.W_act_slow
        w_in_delta_new = state.W_in_delta
        w_pred_delta_new = state.W_pred_delta
        w_pred_act_new = state.W_pred_act

    # 5. Action logits, selection, and next-step sensory prediction x_hat_{t+1}
    w_act_eff = _v(org.W_act_init, bat) + w_act_fast_new + w_act_slow_new
    logits = torch.bmm(w_act_eff, h_new.unsqueeze(-1)).squeeze(-1)
    scaled_logits = logits / org.action_temp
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
    action_residual = action_onehot - pi

    if use_world_pred:
        w_pred_eff = _v(org.W_pred_init, bat) + w_pred_delta_new
        x_hat_next = (
            torch.bmm(w_pred_eff, h_new.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(w_pred_act_new, action_onehot.unsqueeze(-1)).squeeze(-1)
        )
    else:
        x_hat_next = torch.zeros_like(x_t)

    next_state = OrganismState(
        h=h_new,
        h_avg=h_avg_new,
        b_homeo=b_homeo_new,
        m=m_new,
        r_avg=r_avg_new,
        W_rec_fast=w_rec_fast_new,
        W_rec_slow=w_rec_slow_new,
        E_rec=e_rec_new,
        W_in_delta=w_in_delta_new,
        W_pred_delta=w_pred_delta_new,
        W_pred_act=w_pred_act_new,
        W_act_fast=w_act_fast_new,
        W_act_slow=w_act_slow_new,
        E_act=e_act_new,
        prev_x_pred=x_hat_next,
        prev_h=h_new,
        prev_action_onehot=action_onehot,
        prev_action_residual=action_residual,
        prev_logits=logits,
        t_step=state.t_step + 1,
    )
    aux = {
        "pred_mse_t": pred_mse_t,
        "logits": logits,
        "fast_delta_amp": (w_rec_fast_new - state.W_rec_fast).abs().mean(dim=(0, 2)),
        "slow_delta_amp": (w_rec_slow_new - state.W_rec_slow).abs().mean(dim=(0, 2)),
    }
    return action, pi, log_pi, x_hat_next, next_state, aux


class HandcraftedLocalOrganism:
    """Traditional fixed-hyperparameter 3-factor local plasticity baseline (no genome differentiation)."""

    def __init__(self, *, num_neurons: int = 64, port_dim: int = 12, action_dim: int = 5) -> None:
        self.cfg = GenomicConfig(
            num_types=1,
            num_neurons=num_neurons,
            port_dim=port_dim,
            action_dim=action_dim,
            mod_dim=2,
        )

    @torch.no_grad()
    def develop(self, birth_seed: int, *, device: torch.device | str = "cpu") -> DevelopedOrganism:
        """Instantiate an organism with fixed textbook 3-factor local plasticity scalars."""
        dev = torch.device(device)
        n = self.cfg.num_neurons
        p = self.cfg.port_dim
        a = self.cfg.action_dim
        g = torch.Generator(device="cpu").manual_seed(int(birth_seed) * 104729 + 13)

        u_conn = torch.rand((n, n), generator=g, dtype=torch.float32).to(dev)
        z_rec = torch.randn((n, n), generator=g, dtype=torch.float32).to(dev)
        z_in = torch.randn((n, p), generator=g, dtype=torch.float32).to(dev)
        z_err = torch.randn((n, p), generator=g, dtype=torch.float32).to(dev)
        z_pred = torch.randn((p, n), generator=g, dtype=torch.float32).to(dev)
        z_act = torch.randn((a, n), generator=g, dtype=torch.float32).to(dev)
        z_eff = torch.randn((n, a), generator=g, dtype=torch.float32).to(dev)
        z_pa = torch.randn((p, a), generator=g, dtype=torch.float32).to(dev)

        eye_zero = 1.0 - torch.eye(n, device=dev, dtype=torch.float32)
        mask = (u_conn < 0.25).to(torch.float32) * eye_zero
        ei_vec = torch.ones((n,), dtype=torch.float32, device=dev)
        ei_vec[n // 2 :] = -1.0
        w_rec_init = (z_rec * (0.25 / math.sqrt(0.25 * n)) + 0.04 * ei_vec.unsqueeze(0)) * mask

        w_in_init = z_in * (2.0 / math.sqrt(p))
        w_err_init = z_err * (0.40 / math.sqrt(p))
        w_pred_init = z_pred * (0.15 / math.sqrt(n))
        w_act_init = z_act * (0.04 / math.sqrt(n))
        w_eff_init = z_eff * (0.35 / math.sqrt(a))
        w_pa_init = z_pa * (0.05 / math.sqrt(a))

        type_counts = torch.tensor([n], dtype=torch.long, device=dev)
        type_idx = torch.zeros((n,), dtype=torch.long, device=dev)

        def ones_n(val: float) -> torch.Tensor:
            return torch.full((n,), val, dtype=torch.float32, device=dev)

        def ones_nn(val: float) -> torch.Tensor:
            return torch.full((n, n), val, dtype=torch.float32, device=dev)

        mod_gain_f = torch.zeros((n, n, 2), dtype=torch.float32, device=dev)
        mod_gain_f[:, :, 0] = 1.0
        mod_gain_s = torch.zeros((n, n, 2), dtype=torch.float32, device=dev)
        mod_gain_s[:, :, 0] = 0.4
        act_mod_f = torch.zeros((n, 2), dtype=torch.float32, device=dev)
        act_mod_f[:, 0] = 1.0
        act_mod_s = torch.zeros((n, 2), dtype=torch.float32, device=dev)
        act_mod_s[:, 0] = 0.4

        return DevelopedOrganism(
            config=self.cfg,
            birth_seed=int(birth_seed),
            type_counts=type_counts,
            type_idx=type_idx,
            mask=mask,
            W_rec_init=w_rec_init,
            W_in_init=w_in_init,
            W_err_init=w_err_init,
            W_pred_init=w_pred_init,
            W_act_init=w_act_init,
            W_eff_init=w_eff_init,
            W_pred_act_init=w_pa_init,
            tau=ones_n(0.45),
            ei_sign=ei_vec,
            homeo_target=ones_n(0.0),
            homeo_rate=ones_n(0.01),
            intrinsic_bias=ones_n(0.0),
            gain=ones_n(1.2),
            mod_emit_proj=torch.zeros((n, 2), dtype=torch.float32, device=dev),
            mod_mem_gain=torch.zeros((n, 2), dtype=torch.float32, device=dev),
            sensory_read_gate=ones_n(1.0),
            err_read_gate=ones_n(0.5),
            pred_write_gate=ones_n(1.0),
            motor_read_gate=ones_n(1.0),
            efference_gate=ones_n(1.0),
            reward_gate=ones_n(0.2),
            in_lr=ones_n(0.02),
            in_decay=torch.tensor([0.98], dtype=torch.float32, device=dev),
            pred_lr=ones_n(0.35),
            pred_decay=torch.tensor([0.995], dtype=torch.float32, device=dev),
            act_lr_fast=ones_n(0.75),
            act_lr_slow=ones_n(0.12),
            act_elig_decay=ones_n(0.25),
            act_fast_decay=ones_n(0.985),
            act_slow_decay=ones_n(0.998),
            act_mod_fast=act_mod_f,
            act_mod_slow=act_mod_s,
            fast_frac=ones_nn(0.60),
            elig_lambda=ones_nn(0.65),
            fast_decay=ones_nn(0.90),
            slow_decay=ones_nn(0.995),
            lr_fast=ones_nn(0.03),
            lr_slow=ones_nn(0.005),
            mod_gain_fast=mod_gain_f,
            mod_gain_slow=mod_gain_s,
            act_thresh_ab=ones_nn(0.0),
            oja_decay=ones_nn(0.01),
            mod_alpha=torch.tensor([0.88, 0.50], dtype=torch.float32, device=dev),
            mod_from_reward=torch.tensor([1.2, 0.0], dtype=torch.float32, device=dev),
            mod_from_rpe=torch.tensor([0.6, 0.0], dtype=torch.float32, device=dev),
            mod_from_pred_err=torch.tensor([0.0, 0.0], dtype=torch.float32, device=dev),
            mod_bias=torch.zeros((2,), dtype=torch.float32, device=dev),
            reward_pred_decay=torch.tensor([0.12], dtype=torch.float32, device=dev),
            action_temp=torch.tensor([0.14], dtype=torch.float32, device=dev),
            pred_act_lr=torch.tensor([0.30], dtype=torch.float32, device=dev),
            pred_act_decay=torch.tensor([0.995], dtype=torch.float32, device=dev),
            pred_err_scale=torch.tensor([1.0], dtype=torch.float32, device=dev),
            lat_inh_gain=torch.tensor([1.0], dtype=torch.float32, device=dev),
            lat_std_gain=torch.tensor([0.9], dtype=torch.float32, device=dev),
            act_val_damp=torch.tensor([0.6], dtype=torch.float32, device=dev),
            td_gamma=torch.tensor([0.25], dtype=torch.float32, device=dev),
        )


def build_handcrafted_baseline(
    *,
    num_neurons: int = 64,
    port_dim: int = 12,
    action_dim: int = 5,
) -> HandcraftedLocalOrganism:
    """Factory for the fixed-hyperparameter 3-factor local plasticity baseline."""
    return HandcraftedLocalOrganism(num_neurons=num_neurons, port_dim=port_dim, action_dim=action_dim)


def sample_gumbel_stream(
    total_ticks: int,
    batch_size: int,
    action_dim: int,
    *,
    seed: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Generate deterministic `(T, B, A)` Gumbel noise stream for reproducible equivariant rollouts."""
    g = torch.Generator(device="cpu").manual_seed(int(seed) * 49999 + 19)
    u = torch.rand((total_ticks, batch_size, action_dim), generator=g, dtype=torch.float32).clamp_(1e-6, 1.0 - 1e-6)
    return (-torch.log(-torch.log(u))).to(device=device)


def compute_per_world_metrics(
    world: CompositionalCausalWorld,
    records: dict[str, Any],
    *,
    mastery_window: int = 8,
    mastery_threshold: float = 0.875,
) -> list[dict[str, float]]:
    """Compute primary & auxiliary continual-learning metrics per world in batch `(B,)`."""
    rewards = records["reward"].detach().cpu().numpy()
    is_commit = records["is_commit"].detach().cpu().numpy()
    is_hit = records["is_hit"].detach().cpu().numpy()
    is_probe = records["is_probe"].detach().cpu().numpy()
    was_probed = records["was_probed"].detach().cpu().numpy()
    was_ambig = records["was_ambig"].detach().cpu().numpy()
    pred_mse = records["pred_mse"].detach().cpu().numpy()

    t_total, b_size = rewards.shape
    l0, l1, l2, _ = world.config.era_lengths
    b1 = l0
    b2 = l0 + l1
    b3 = l0 + l1 + l2

    per_world: list[dict[str, float]] = []
    for b in range(b_size):
        era_steps: list[float] = []
        for start, end in ((b1, b2), (b2, b3)):
            era_len = end - start
            commit_hits: list[float] = []
            commit_ticks: list[int] = []
            found = float(era_len)
            for t in range(start, end):
                if bool(is_commit[t, b]):
                    commit_hits.append(1.0 if bool(is_hit[t, b]) else 0.0)
                    commit_ticks.append(t - start + 1)
                    if len(commit_hits) >= mastery_window:
                        win = sum(commit_hits[-mastery_window:]) / float(mastery_window)
                        if win >= mastery_threshold:
                            found = float(commit_ticks[-1])
                            break
            era_steps.append(found)

        n_ambig_trials = 0
        n_probed_hit = 0
        n_total_probes = 0
        n_post_probe_commits = 0
        n_post_probe_hits = 0
        for t in range(b1, t_total):
            pr = bool(is_probe[t, b])
            cm = bool(is_commit[t, b])
            wp = bool(was_probed[t, b])
            wa = bool(was_ambig[t, b])
            ht = bool(is_hit[t, b])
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

        first3_hits: list[float] = []
        for t in range(b3, t_total):
            if bool(is_commit[t, b]):
                first3_hits.append(1.0 if bool(is_hit[t, b]) else 0.0)
                if len(first3_hits) == 3:
                    break

        early_mean = float(
            (
                pred_mse[1:12, b].sum()
                + pred_mse[b1 : b1 + 10, b].sum()
                + pred_mse[b2 : b2 + 10, b].sum()
            )
            / float(11 + 10 + 10)
        )
        late_mean = float(
            (
                pred_mse[b1 - 20 : b1, b].sum()
                + pred_mse[b2 - 20 : b2, b].sum()
                + pred_mse[b3 - 20 : b3, b].sum()
            )
            / float(60)
        )
        drop = (early_mean - late_mean) / max(1e-6, early_mean)

        era0_mask = is_commit[max(0, b1 - 40) : b1, b]
        era0_hits = is_hit[max(0, b1 - 40) : b1, b]
        n_e0 = int(era0_mask.sum())
        era0_acc = float(era0_hits[era0_mask].mean()) if n_e0 > 0 else 0.0

        per_world.append(
            {
                "novel_steps_to_mastery": float(sum(era_steps) / len(era_steps)),
                "post_switch_return": float(rewards[b1:b3, b].mean()),
                "probe_efficiency": float(f1),
                "old_return_first3_acc": float(sum(first3_hits) / float(max(1, len(first3_hits)))),
                "pred_mse_drop": float(drop),
                "era0_late_acc": float(era0_acc),
                "post_probe_commit_acc": float(n_post_probe_hits) / float(max(1, n_post_probe_commits)),
                "overall_return": float(rewards[:, b].mean()),
            }
        )
    return per_world


def compute_life_metrics(
    world: CompositionalCausalWorld,
    records: dict[str, Any],
    *,
    mastery_window: int = 8,
    mastery_threshold: float = 0.875,
) -> dict[str, float]:
    """Compute batch-mean primary & auxiliary continual-learning metrics."""
    rows = compute_per_world_metrics(
        world,
        records,
        mastery_window=mastery_window,
        mastery_threshold=mastery_threshold,
    )
    keys = list(rows[0].keys())
    return {k: float(sum(r[k] for r in rows) / float(len(rows))) for k in keys}


def run_embryonic_rollout(
    genome: DevelopmentalGenome,
    world: CompositionalCausalWorld,
    *,
    birth_seed: int,
    trunc_len: int = 36,
    use_world_pred: bool = True,
    plastic: bool = True,
    gumbel_stream: torch.Tensor | None = None,
    gamma: float = 0.75,
    on_chunk_loss: Any = None,
) -> tuple[list[torch.Tensor], dict[str, float]]:
    """Run differentiable truncated-BPTT rollout over an unbroken continuous life.

    Note: World actions remain discrete; gradients flow through next-step sensory
    prediction MSE, advantage-weighted REINFORCE returns, and in-life local plasticity.
    Returns per-chunk scalar losses for step-by-step Meta-TBPTT backward inside `evolve.py`.
    """
    dev = next(genome.parameters()).device
    org = develop_organism(genome, birth_seed=birth_seed, device=dev, straight_through_mask=True)
    b_size = world.batch_size
    state = init_organism_state(org, b_size)
    x_t = world.reset().to(dev)
    prev_reward = torch.zeros((b_size,), dtype=torch.float32, device=dev)

    t_total = world.total_ticks
    if gumbel_stream is None:
        gumbel_stream = sample_gumbel_stream(t_total, b_size, world.action_dim, seed=birth_seed + 101, device=dev)

    all_rewards: list[torch.Tensor] = []
    all_log_pis: list[torch.Tensor] = []
    all_entropies: list[torch.Tensor] = []
    all_pred_mses: list[torch.Tensor] = []
    rec_eras: list[int] = []
    rec_is_commit: list[torch.Tensor] = []
    rec_is_hit: list[torch.Tensor] = []
    rec_is_probe: list[torch.Tensor] = []
    rec_was_probed: list[torch.Tensor] = []
    rec_was_ambig: list[torch.Tensor] = []

    chunk_losses: list[torch.Tensor] = []
    chunk_log_pis: list[torch.Tensor] = []
    chunk_entropies: list[torch.Tensor] = []
    chunk_pred_mses: list[torch.Tensor] = []
    chunk_rewards: list[torch.Tensor] = []

    for t in range(t_total):
        action, pi, log_pi, x_hat_next, state, aux = step_organism(
            org,
            state,
            x_t,
            prev_reward,
            plastic=plastic,
            use_world_pred=use_world_pred,
            gumbel_noise=gumbel_stream[t],
        )
        next_x, reward, info = world.step(action)

        # Pathwise differentiable next-step sensory prediction loss
        if use_world_pred:
            step_pred_mse = torch.mean((x_hat_next - next_x) ** 2, dim=-1)
        else:
            step_pred_mse = torch.zeros((b_size,), dtype=torch.float32, device=dev)

        chosen_log_pi = torch.gather(log_pi, 1, action.unsqueeze(1)).squeeze(1)
        entropy = -(pi * log_pi).sum(dim=-1)

        all_rewards.append(reward)
        all_log_pis.append(chosen_log_pi)
        all_entropies.append(entropy)
        all_pred_mses.append(aux["pred_mse_t"].detach())
        rec_eras.append(info["era"])
        rec_is_commit.append(info["is_commit"])
        rec_is_hit.append(info["is_hit"])
        rec_is_probe.append(info["is_probe"])
        rec_was_probed.append(info["was_probed"])
        rec_was_ambig.append(info["was_ambig"])

        chunk_log_pis.append(chosen_log_pi)
        chunk_entropies.append(entropy)
        chunk_pred_mses.append(step_pred_mse)
        chunk_rewards.append(reward)

        x_t = next_x
        prev_reward = reward

        if len(chunk_rewards) == trunc_len or t == t_total - 1:
            c_len = len(chunk_rewards)
            # Compute discounted empirical returns within chunk + leave-one-out batch baseline
            rets: list[torch.Tensor] = [torch.zeros_like(chunk_rewards[0])] * c_len
            running = torch.zeros_like(chunk_rewards[0])
            for idx in range(c_len - 1, -1, -1):
                running = chunk_rewards[idx] + gamma * running
                rets[idx] = running
            ret_mat = torch.stack(rets, dim=0)  # (c_len, B)
            n_w = len(world.seeds)
            # If world batch repeats the same seed list multiple times, use per-seed leave-one-out baseline
            if b_size > n_w and b_size % n_w == 0 and len(set(world.seeds)) < b_size:
                reps = b_size // n_w
                # Check periodic seed layout [s0..s_{k-1}] * reps
                ret_3d = ret_mat.view(c_len, reps, n_w)
                baseline = ((ret_3d.sum(dim=1, keepdim=True) - ret_3d) / float(max(1, reps - 1))).view(c_len, b_size)
            elif b_size > 1:
                baseline = (ret_mat.sum(dim=1, keepdim=True) - ret_mat) / float(b_size - 1)
            else:
                baseline = ret_mat.mean(dim=1, keepdim=True)
            adv = (ret_mat - baseline).detach()
            lp_mat = torch.stack(chunk_log_pis, dim=0)
            ent_mat = torch.stack(chunk_entropies, dim=0)
            pm_mat = torch.stack(chunk_pred_mses, dim=0)

            loss_pg = -(adv * lp_mat).mean()
            loss_pred = pm_mat.mean()
            loss_ent = -0.015 * ent_mat.mean()
            chunk_loss = loss_pg + (0.025 * loss_pred if use_world_pred else 0.0) + loss_ent
            if on_chunk_loss is not None:
                on_chunk_loss(chunk_loss)
            else:
                chunk_losses.append(chunk_loss)

            state = state.detach()
            # Re-develop static init views without detaching genome gradients across chunks
            org = develop_organism(genome, birth_seed=birth_seed, device=dev, straight_through_mask=True)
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
        "pred_mse": torch.stack(all_pred_mses, dim=0),
    }
    metrics = compute_life_metrics(world, records)
    metrics["pred_mse_mean"] = float(records["pred_mse"][1:].mean().item())
    return chunk_losses, metrics


@torch.no_grad()
def run_adult_life(
    org: DevelopedOrganism,
    world: CompositionalCausalWorld,
    *,
    plastic: bool = True,
    use_world_pred: bool = True,
    shuffle_feedback: bool = False,
    gumbel_stream: torch.Tensor | None = None,
    deterministic: bool = False,
    feedback_seed: int = 999,
) -> dict[str, Any]:
    """Run strictly gradient-free adult life (`torch.no_grad()`) and return metrics + traces."""
    dev = world.device
    b_size = world.batch_size
    t_total = world.total_ticks
    state = init_organism_state(org, b_size)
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

    # Pre-generate feedback scrambling schedule for negative control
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

    rec_eras: list[int] = []
    rec_rewards: list[torch.Tensor] = []
    rec_is_commit: list[torch.Tensor] = []
    rec_is_hit: list[torch.Tensor] = []
    rec_is_probe: list[torch.Tensor] = []
    rec_was_probed: list[torch.Tensor] = []
    rec_was_ambig: list[torch.Tensor] = []
    rec_pred_mse: list[torch.Tensor] = []
    rec_logits: list[torch.Tensor] = []

    fast_amp_accum = torch.zeros((org.config.num_neurons,), dtype=torch.float32, device=dev)
    slow_amp_accum = torch.zeros((org.config.num_neurons,), dtype=torch.float32, device=dev)

    for t in range(t_total):
        r_in = prev_reward * shuf_rew_signs[t] if (shuffle_feedback and shuf_rew_signs is not None) else prev_reward
        if shuffle_feedback and shuf_err_perms is not None and state.t_step > 0:
            raw_err = x_t - state.prev_x_pred
            err_override = raw_err[:, shuf_err_perms[t]]
        else:
            err_override = None

        g_t = None if (deterministic or gumbel_stream is None) else gumbel_stream[t]
        action, _, _, _, state, aux = step_organism(
            org,
            state,
            x_t,
            r_in,
            plastic=plastic,
            use_world_pred=use_world_pred,
            gumbel_noise=g_t,
            pred_err_override=err_override,
            deterministic=deterministic,
        )
        next_x, reward, info = world.step(action)

        fast_amp_accum += aux["fast_delta_amp"]
        slow_amp_accum += aux["slow_delta_amp"]

        rec_eras.append(info["era"])
        rec_rewards.append(reward)
        rec_is_commit.append(info["is_commit"])
        rec_is_hit.append(info["is_hit"])
        rec_is_probe.append(info["is_probe"])
        rec_was_probed.append(info["was_probed"])
        rec_was_ambig.append(info["was_ambig"])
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
        "pred_mse": torch.stack(rec_pred_mse, dim=0),
    }
    per_world = compute_per_world_metrics(world, records)
    keys = list(per_world[0].keys())
    metrics = {k: float(sum(r[k] for r in per_world) / float(len(per_world))) for k in keys}
    return {
        "metrics": metrics,
        "per_world_metrics": per_world,
        "final_state": state,
        "logits_trace": torch.stack(rec_logits, dim=0),
        "plastic_stats": {
            "fast_norm_per_neuron": fast_amp_accum / float(max(1, t_total - 1)),
            "slow_norm_per_neuron": slow_amp_accum / float(max(1, t_total - 1)),
        },
    }
