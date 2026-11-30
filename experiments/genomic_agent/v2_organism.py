"""Single-trace, zero-scrambling v2 sparse recurrent graph dynamics & blind adult eval (`genomic-agent-v2`).

Every adult organism runs the same `64`-neuron sparse recurrent graph with `6,332` single-trace
local plastic synapses (including the `homo_rich_rule` baseline, whose extra `213` genome
parameters only parameterize its local per-synapse update formula). Key fixes over `v1`:
1. Single-trace local synaptic weights (`W_rec_delta`, `W_act_delta`) — removes the hidden
   hand-coded fast+slow split that let `K=1` get dual-timescale memory without specialization.
2. Port-invariant prediction surprise (`err_norm` + surprise novelty EMA) replaces the raw
   random-projection `W_err_init @ pred_err` injection that polluted somatic action drive.
3. Supports `CompositionalCausalWorld`, `MultiScaleCausalWorld`, and `ContinualRevisit6EraWorld`
   (including `zero_h_on_delay` working-memory knockout and cell-group lesion hooks).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F

from .iso_genome import (
    V2DevelopedOrganism,
    V2GenomeType,
    V2GenomicConfig,
    develop_v2_organism,
    sample_birth_draws,
)
from .organism import _smooth_saturate, _v, sample_gumbel_stream


@dataclass
class V2OrganismState:
    """Mutable in-life neural, neuromodulatory, and single-trace synaptic state."""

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
    W_rec_delta: torch.Tensor
    E_rec: torch.Tensor
    W_in_delta: torch.Tensor
    W_pred_delta: torch.Tensor
    W_pred_act: torch.Tensor
    W_act_delta: torch.Tensor
    E_act: torch.Tensor
    prev_x_pred: torch.Tensor
    prev_h: torch.Tensor
    prev_action_onehot: torch.Tensor
    prev_logits: torch.Tensor
    t_step: int = 0

    def detach(self) -> "V2OrganismState":
        return V2OrganismState(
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
            W_rec_delta=self.W_rec_delta.detach(),
            E_rec=self.E_rec.detach(),
            W_in_delta=self.W_in_delta.detach(),
            W_pred_delta=self.W_pred_delta.detach(),
            W_pred_act=self.W_pred_act.detach(),
            W_act_delta=self.W_act_delta.detach(),
            E_act=self.E_act.detach(),
            prev_x_pred=self.prev_x_pred.detach(),
            prev_h=self.prev_h.detach(),
            prev_action_onehot=self.prev_action_onehot.detach(),
            prev_logits=self.prev_logits.detach(),
            t_step=self.t_step,
        )


def init_v2_state(org: V2DevelopedOrganism, batch_size: int) -> V2OrganismState:
    """Initialize zero-plastic-delta state for a newborn `V2DevelopedOrganism`."""
    dev = org.W_rec_init.device
    n = org.num_neurons
    p = org.config.port_dim
    a = org.config.action_dim
    m_dim = org.config.mod_dim
    b = int(batch_size)
    return V2OrganismState(
        h=torch.zeros((b, n), dtype=torch.float32, device=dev),
        h_avg=torch.zeros((b, n), dtype=torch.float32, device=dev),
        b_homeo=torch.zeros((b, n), dtype=torch.float32, device=dev),
        m=torch.zeros((b, m_dim), dtype=torch.float32, device=dev),
        r_avg=torch.zeros((b, 1), dtype=torch.float32, device=dev),
        err_ema=torch.zeros((b, 1), dtype=torch.float32, device=dev),
        err_var_ema=torch.full((b, p), 0.10, dtype=torch.float32, device=dev),
        h_rew_avg=torch.zeros((b, n), dtype=torch.float32, device=dev),
        h_rew_var=torch.full((b, n), 0.04, dtype=torch.float32, device=dev),
        prev_read_feat=torch.zeros((b, n), dtype=torch.float32, device=dev),
        W_rec_delta=torch.zeros((b, n, n), dtype=torch.float32, device=dev),
        E_rec=torch.zeros((b, n, n), dtype=torch.float32, device=dev),
        W_in_delta=torch.zeros((b, n, p), dtype=torch.float32, device=dev),
        W_pred_delta=torch.zeros((b, p, n), dtype=torch.float32, device=dev),
        W_pred_act=_v(org.W_pred_act_init, org.is_batched).expand(b, -1, -1).clone(),
        W_act_delta=torch.zeros((b, a, n), dtype=torch.float32, device=dev),
        E_act=torch.zeros((b, a, n), dtype=torch.float32, device=dev),
        prev_x_pred=torch.zeros((b, p), dtype=torch.float32, device=dev),
        prev_h=torch.zeros((b, n), dtype=torch.float32, device=dev),
        prev_action_onehot=torch.zeros((b, a), dtype=torch.float32, device=dev),
        prev_logits=torch.zeros((b, a), dtype=torch.float32, device=dev),
        t_step=0,
    )


def permute_v2_state(
    state: V2OrganismState,
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> V2OrganismState:
    """Permute port-indexed and action-indexed tensors inside `V2OrganismState`."""
    w_in = state.W_in_delta
    w_pred = state.W_pred_delta
    w_pa = state.W_pred_act
    pxp = state.prev_x_pred
    ev_ema = state.err_var_ema
    w_act = state.W_act_delta
    e_act = state.E_act
    pao = state.prev_action_onehot
    plog = state.prev_logits

    if port_perm is not None:
        pp = port_perm.to(device=w_in.device, dtype=torch.long)
        w_in = w_in[:, :, pp]
        w_pred = w_pred[:, pp, :]
        w_pa = w_pa[:, pp, :]
        pxp = pxp[:, pp]
        ev_ema = ev_ema[:, pp]
    if action_perm is not None:
        ap = action_perm.to(device=w_act.device, dtype=torch.long)
        w_pa = w_pa[:, :, ap]
        w_act = w_act[:, ap, :]
        e_act = e_act[:, ap, :]
        pao = pao[:, ap]
        plog = plog[:, ap]

    return V2OrganismState(
        h=state.h.clone(),
        h_avg=state.h_avg.clone(),
        b_homeo=state.b_homeo.clone(),
        m=state.m.clone(),
        r_avg=state.r_avg.clone(),
        err_ema=state.err_ema.clone(),
        err_var_ema=ev_ema.clone(),
        h_rew_avg=state.h_rew_avg.clone(),
        h_rew_var=state.h_rew_var.clone(),
        prev_read_feat=state.prev_read_feat.clone(),
        W_rec_delta=state.W_rec_delta.clone(),
        E_rec=state.E_rec.clone(),
        W_in_delta=w_in.clone(),
        W_pred_delta=w_pred.clone(),
        W_pred_act=w_pa.clone(),
        W_act_delta=w_act.clone(),
        E_act=e_act.clone(),
        prev_x_pred=pxp.clone(),
        prev_h=state.prev_h.clone(),
        prev_action_onehot=pao.clone(),
        prev_logits=plog.clone(),
        t_step=state.t_step,
    )


def _apply_homo_mod_mlp(
    org: V2DevelopedOrganism,
    h_new: torch.Tensor,
    prev_reward: torch.Tensor,
    rpe: torch.Tensor,
    err_norm: torch.Tensor,
) -> torch.Tensor:
    b = int(h_new.shape[0])
    bat = org.is_batched
    h_mean = h_new.mean(dim=-1, keepdim=True)
    h_std = torch.sqrt(torch.mean((h_new - h_mean) ** 2, dim=-1, keepdim=True) + 1e-6)
    feat = torch.cat([h_mean, h_std, prev_reward.unsqueeze(-1), rpe, err_norm], dim=-1)  # (B, 5)
    w1 = _v(org.homo_mod_w1, bat).expand(b, -1, -1)
    b1 = _v(org.homo_mod_b1, bat).expand(b, -1)
    w2 = _v(org.homo_mod_w2, bat).expand(b, -1, -1)
    b2 = _v(org.homo_mod_b2, bat).expand(b, -1)
    hid = torch.tanh(torch.bmm(w1, feat.unsqueeze(-1)).squeeze(-1) + b1)
    out = torch.bmm(w2, hid.unsqueeze(-1)).squeeze(-1) + b2
    gain = _v(org.homo_rule_gain, bat).expand(b, 1)
    return gain * out


def step_v2_organism(
    org: V2DevelopedOrganism,
    state: V2OrganismState,
    x_t: torch.Tensor,
    prev_reward: torch.Tensor,
    *,
    plastic: bool = True,
    use_world_pred: bool = True,
    gumbel_noise: torch.Tensor | None = None,
    pred_err_override: torch.Tensor | None = None,
    deterministic: bool = False,
    detach_pred_from_h: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, V2OrganismState, dict[str, torch.Tensor]]:
    """Advance v2 organism 1 tick using single-trace local plasticity (zero autograd in eval)."""
    b = int(x_t.shape[0])
    n = org.num_neurons
    a = org.config.action_dim
    bat = org.is_batched

    # 1. Precision-weighted port-invariant sensory prediction surprise
    if use_world_pred and state.t_step > 0:
        pred_err = pred_err_override if pred_err_override is not None else (x_t - state.prev_x_pred)
        pe2 = pred_err * pred_err
        pred_mse_t = torch.mean(pe2, dim=-1)
        norm_surp = F.relu(pe2 / (state.err_var_ema + 0.02) - 1.0).mean(dim=-1, keepdim=True)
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

    # 2. Outcome-gated memory clearance + decoupled plateau write gain
    ev_salience = torch.sigmoid((prev_reward.abs() - 0.12) * 20.0).unsqueeze(-1)
    h_carried = state.h * (1.0 - ev_salience * _v(org.outcome_clear_gate, bat))

    w_in_eff = _v(org.W_in_init, bat) + state.W_in_delta
    i_sens = torch.bmm(w_in_eff, x_t.unsqueeze(-1)).squeeze(-1)
    i_surprise = surprise_signal * _v(org.surprise_drive_gate, bat)
    i_eff = torch.bmm(_v(org.W_eff_init, bat).expand(b, -1, -1), state.prev_action_onehot.unsqueeze(-1)).squeeze(-1)
    i_mod = torch.bmm(state.m.unsqueeze(1), _v(org.mod_mem_gain, bat).expand(b, -1, -1).transpose(-1, -2)).squeeze(1)

    w_rec_eff = _v(org.W_rec_init, bat) + state.W_rec_delta
    i_rec = torch.bmm(w_rec_eff, h_carried.unsqueeze(-1)).squeeze(-1)

    drive = _v(org.gain, bat) * (
        i_rec + i_sens + i_surprise + i_eff + i_mod + _v(org.intrinsic_bias, bat) + state.b_homeo
    )
    drive_mean = drive.mean(dim=-1, keepdim=True)
    drive_std = torch.sqrt(torch.mean((drive - drive_mean) ** 2, dim=-1, keepdim=True) + 1e-6)
    z_thr = drive - _v(org.lat_inh_gain, bat) * drive_mean - _v(org.lat_std_gain, bat) * drive_std
    tau = _v(org.tau, bat)
    write_gain = 0.55 + 0.45 * (1.0 - tau)
    h_new = _smooth_saturate(tau * h_carried + write_gain * torch.tanh(F.relu(z_thr)), core=1.2)
    h_avg_new = 0.95 * state.h_avg + 0.05 * h_new
    b_homeo_new = _smooth_saturate(
        state.b_homeo + _v(org.homeo_rate, bat) * (_v(org.homeo_target, bat) - h_avg_new),
        core=1.5,
    )

    # Event-gated reward-moment baseline & per-neuron standardized readout feature
    ev_any = (prev_reward.abs() > 0.005).to(x_t.dtype).unsqueeze(-1)
    dh_prev = state.prev_h - state.h_rew_avg
    h_rew_avg_new = (1.0 - 0.08 * ev_any) * state.h_rew_avg + 0.08 * ev_any * state.prev_h
    h_rew_var_new = (1.0 - 0.08 * ev_any) * state.h_rew_var + 0.08 * ev_any * (dh_prev * dh_prev)

    dh_cur = h_new - h_rew_avg_new
    z_cur = 0.70 * torch.tanh(dh_cur / torch.sqrt(float(n) * h_rew_var_new + 1e-3))
    read_feat_cur = z_cur + (0.30 / math.sqrt(float(n))) * h_new

    # 3. 3D neuromodulator broadcast m_t
    w_act_cur = _v(org.W_act_init, bat) + state.W_act_delta
    v_next_est = torch.bmm(w_act_cur, read_feat_cur.unsqueeze(-1)).squeeze(-1).max(dim=-1).values
    td_col = (prev_reward + _v(org.td_gamma, bat).squeeze(-1) * v_next_est).unsqueeze(-1)
    rew_col = prev_reward.unsqueeze(-1)
    rpe = td_col - state.r_avg
    r_avg_decay = _v(org.reward_pred_decay, bat) * ev_any
    r_avg_new = (1.0 - r_avg_decay) * state.r_avg + r_avg_decay * rew_col
    m_pop = torch.bmm(h_new.unsqueeze(1), _v(org.mod_emit_proj, bat).expand(b, -1, -1)).squeeze(1) / math.sqrt(float(n))
    m_drive = (
        m_pop
        + td_col * _v(org.mod_from_reward, bat)
        + rpe * _v(org.mod_from_rpe, bat)
        + surprise_signal * _v(org.mod_from_surprise, bat)
        + _v(org.mod_bias, bat)
    )
    if org.homo_mod_w1 is not None:
        m_drive = m_drive + _apply_homo_mod_mlp(org, h_new, prev_reward, rpe, err_norm)
    m_alpha = _v(org.mod_alpha, bat)
    m_new = (1.0 - m_alpha) * state.m + m_alpha * torch.tanh(m_drive)

    # 4. Single-trace local plasticity (identical equation form; homo uses universal MLPs)
    if plastic and state.t_step > 0:
        hebb_prod = h_new.unsqueeze(2) * h_carried.unsqueeze(1)
        hebb = hebb_prod - _v(org.act_thresh_ab, bat).unsqueeze(-1)
        lam = _v(org.elig_lambda, bat)
        mask_b = _v(org.mask, bat)
        e_rec_new = (lam * state.E_rec + (1.0 - lam) * hebb) * mask_b

        rmg = _v(org.rec_mod_gain, bat)
        mod_rec = (
            m_new[:, 0, None, None] * rmg[:, :, :, 0]
            + m_new[:, 1, None, None] * rmg[:, :, :, 1]
            + m_new[:, 2, None, None] * rmg[:, :, :, 2]
        )
        oja_term = _v(org.oja_decay, bat) * (h_new * h_new).unsqueeze(2)

        if org.homo_rec_w1 is not None:
            m0 = m_new[:, 0, None, None].expand(b, n, n)
            m1 = m_new[:, 1, None, None].expand(b, n, n)
            m2 = m_new[:, 2, None, None].expand(b, n, n)
            rec_feat = torch.stack([e_rec_new, hebb_prod, state.W_rec_delta, m0, m1, m2], dim=-1).view(b, n * n, 6)
            rw1 = _v(org.homo_rec_w1, bat).expand(b, -1, -1).transpose(1, 2)
            rb1 = _v(org.homo_rec_b1, bat).expand(b, -1).unsqueeze(1)
            rw2 = _v(org.homo_rec_w2, bat).expand(b, -1, -1).transpose(1, 2)
            rb2 = _v(org.homo_rec_b2, bat).expand(b, -1).unsqueeze(1)
            rh = torch.tanh(torch.bmm(rec_feat, rw1) + rb1)
            ro = (torch.bmm(rh, rw2) + rb2).view(b, n, n, 2)
            rg = _v(org.homo_rule_gain, bat).unsqueeze(-1).expand(b, 1, 1)
            rec_drive = torch.tanh(mod_rec) * e_rec_new + rg * ro[:, :, :, 0]
            rec_decay_eff = 0.55 + 0.449 * torch.sigmoid(_v(org.rec_decay_logit, bat) + rg * ro[:, :, :, 1])
        else:
            rec_drive = torch.tanh(mod_rec) * e_rec_new
            rec_decay_eff = _v(org.rec_decay, bat)

        w_rec_delta_new = (
            _smooth_saturate(
                rec_decay_eff * state.W_rec_delta
                + _v(org.rec_lr, bat) * rec_drive
                - oja_term * state.W_rec_delta
            )
            * mask_b
        )

        # Event-gated single-trace motor readout update on standardized read features
        act_lam = _v(org.act_elig_decay, bat).unsqueeze(1)
        e_act_new = act_lam * state.E_act + state.prev_action_onehot.unsqueeze(2) * state.prev_read_feat.unsqueeze(1)
        prev_h_norm = (state.prev_h * state.prev_h).sum(dim=-1, keepdim=True).clamp(min=1.0)
        prev_f_norm = (state.prev_read_feat * state.prev_read_feat).sum(dim=-1, keepdim=True).clamp(min=0.25)
        prev_v_chosen = (state.prev_logits * state.prev_action_onehot).sum(dim=-1, keepdim=True)
        mod_act = ev_any * (
            torch.bmm(m_new.unsqueeze(1), _v(org.act_mod_gain, bat).expand(b, -1, -1).transpose(-1, -2)).squeeze(1)
            - _v(org.act_val_damp, bat) * prev_v_chosen
        )
        if org.homo_act_w1 is not None:
            pf_exp = state.prev_read_feat.unsqueeze(1).expand(b, a, n)
            pv_exp = prev_v_chosen.unsqueeze(-1).expand(b, a, n)
            am0 = m_new[:, 0, None, None].expand(b, a, n)
            am1 = m_new[:, 1, None, None].expand(b, a, n)
            am2 = m_new[:, 2, None, None].expand(b, a, n)
            act_feat = torch.stack(
                [e_act_new, state.W_act_delta, pv_exp, pf_exp, am0, am1, am2],
                dim=-1,
            ).view(b, a * n, 7)
            aw1 = _v(org.homo_act_w1, bat).expand(b, -1, -1).transpose(1, 2)
            ab1 = _v(org.homo_act_b1, bat).expand(b, -1).unsqueeze(1)
            aw2 = _v(org.homo_act_w2, bat).expand(b, -1, -1).transpose(1, 2)
            ab2 = _v(org.homo_act_b2, bat).expand(b, -1).unsqueeze(1)
            ah = torch.tanh(torch.bmm(act_feat, aw1) + ab1)
            ao = (torch.bmm(ah, aw2) + ab2).view(b, a, n, 2)
            rg = _v(org.homo_rule_gain, bat).unsqueeze(-1).expand(b, 1, 1)
            act_drive = mod_act.unsqueeze(1) * e_act_new + ev_any.unsqueeze(1) * rg * ao[:, :, :, 0]
            base_act_decay = _v(org.act_decay, bat).unsqueeze(1)
            base_logit = torch.logit(((base_act_decay - 0.55) / 0.449).clamp(1e-4, 1.0 - 1e-4))
            act_decay_raw = 0.55 + 0.449 * torch.sigmoid(base_logit + rg * ao[:, :, :, 1])
            act_decay_eff = 1.0 - ev_any.unsqueeze(1) * (1.0 - act_decay_raw)
        else:
            act_drive = mod_act.unsqueeze(1) * e_act_new
            act_decay_eff = 1.0 - ev_any.unsqueeze(1) * (1.0 - _v(org.act_decay, bat).unsqueeze(1))

        w_act_delta_new = _smooth_saturate(
            act_decay_eff * state.W_act_delta
            + ((_v(org.act_lr, bat)) / prev_f_norm).unsqueeze(1) * act_drive
        )

        # Sensory input Oja update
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
        w_rec_delta_new = state.W_rec_delta
        e_act_new = state.E_act
        w_act_delta_new = state.W_act_delta
        w_in_delta_new = state.W_in_delta
        w_pred_delta_new = state.W_pred_delta
        w_pred_act_new = state.W_pred_act

    # 5. Policy logits (via standardized read features) & next-step sensory prediction x_hat_{t+1}
    w_act_eff = _v(org.W_act_init, bat) + w_act_delta_new
    logits = torch.bmm(w_act_eff, read_feat_cur.unsqueeze(-1)).squeeze(-1)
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
        w_pred_eff = _v(org.W_pred_init, bat) + w_pred_delta_new
        h_pred_in = h_new.detach() if detach_pred_from_h else h_new
        x_hat_next = (
            torch.bmm(w_pred_eff, h_pred_in.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(w_pred_act_new, action_onehot.unsqueeze(-1)).squeeze(-1)
        )
    else:
        x_hat_next = torch.zeros_like(x_t)

    next_state = V2OrganismState(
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
        W_rec_delta=w_rec_delta_new,
        E_rec=e_rec_new,
        W_in_delta=w_in_delta_new,
        W_pred_delta=w_pred_delta_new,
        W_pred_act=w_pred_act_new,
        W_act_delta=w_act_delta_new,
        E_act=e_act_new,
        prev_x_pred=x_hat_next,
        prev_h=h_new,
        prev_action_onehot=action_onehot,
        prev_logits=logits,
        t_step=state.t_step + 1,
    )
    aux = {
        "pred_mse_t": pred_mse_t,
        "logits": logits,
        "rec_delta_amp": (w_rec_delta_new - state.W_rec_delta).abs().mean(dim=(0, 2)),
    }
    return action, pi, log_pi, x_hat_next, next_state, aux


def compute_v2_per_world_metrics(world: Any, records: dict[str, Any]) -> list[dict[str, float]]:
    """Unified metrics computation supporting both `CompositionalCausalWorld` and `MultiScaleCausalWorld`."""
    if hasattr(world, "compute_per_world_metrics"):
        return world.compute_per_world_metrics(records)
    from .organism import compute_per_world_metrics

    rows = compute_per_world_metrics(world, records)
    for row in rows:
        row.setdefault("delay_commit_acc", row["post_probe_commit_acc"])
        row.setdefault("revisit_first4_acc", row["old_return_first3_acc"])
    return rows


def run_v2_embryonic_rollout(
    genome: V2GenomeType,
    world: Any,
    *,
    birth_seed: int,
    trunc_len: int = 50,
    use_world_pred: bool = True,
    plastic: bool = True,
    gumbel_stream: torch.Tensor | None = None,
    gamma: float = 0.80,
    on_chunk_loss: Any = None,
    detach_pred_from_h: bool = False,
) -> tuple[list[torch.Tensor], dict[str, float]]:
    """Run differentiable Meta-TBPTT over a continuous life."""
    dev = next(genome.parameters()).device
    birth_draws = sample_birth_draws(
        genome.config.num_neurons,
        world.port_dim,
        world.action_dim,
        birth_seed=birth_seed,
        device=dev,
    )
    org = develop_v2_organism(genome, birth_seed=birth_seed, device=dev, straight_through=True, birth_draws=birth_draws)
    b_size = world.batch_size
    state = init_v2_state(org, b_size)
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

    chunk_losses: list[torch.Tensor] = []
    chunk_log_pis: list[torch.Tensor] = []
    chunk_entropies: list[torch.Tensor] = []
    chunk_pred_mses: list[torch.Tensor] = []
    chunk_rewards: list[torch.Tensor] = []

    for t in range(t_total):
        action, pi, log_pi, x_hat_next, state, aux = step_v2_organism(
            org,
            state,
            x_t,
            prev_reward,
            plastic=plastic,
            use_world_pred=use_world_pred,
            gumbel_noise=gumbel_stream[t],
            detach_pred_from_h=detach_pred_from_h,
        )
        next_x, reward, info = world.step(action)

        if use_world_pred:
            step_pred_mse = torch.mean((x_hat_next - next_x) ** 2, dim=-1)
        else:
            step_pred_mse = torch.zeros((b_size,), dtype=torch.float32, device=dev)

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
            lp_mat = torch.stack(chunk_log_pis, dim=0)
            ent_mat = torch.stack(chunk_entropies, dim=0)
            pm_mat = torch.stack(chunk_pred_mses, dim=0)

            loss_pg = -(adv * lp_mat).mean()
            loss_pred = pm_mat.mean()
            loss_ent = -0.015 * ent_mat.mean()
            chunk_loss = loss_pg + (0.02 * loss_pred if use_world_pred else 0.0) + loss_ent
            if on_chunk_loss is not None:
                on_chunk_loss(chunk_loss)
            else:
                chunk_losses.append(chunk_loss)

            state = state.detach()
            org = develop_v2_organism(genome, birth_seed=birth_seed, device=dev, straight_through=True, birth_draws=birth_draws)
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
        "pred_mse": torch.stack(all_pred_mses, dim=0),
    }
    rows = compute_v2_per_world_metrics(world, records)
    keys = list(rows[0].keys())
    metrics = {k: float(sum(r[k] for r in rows) / float(len(rows))) for k in keys}
    metrics["pred_mse_mean"] = float(records["pred_mse"][1:].mean().item())
    return chunk_losses, metrics


@torch.no_grad()
def run_v2_adult_life(
    org: V2DevelopedOrganism,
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
) -> dict[str, Any]:
    """Run strictly gradient-free adult evaluation (`torch.no_grad()`)."""
    dev = world.device
    b_size = world.batch_size
    t_total = world.total_ticks
    state = init_v2_state(org, b_size)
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
        keep_mask = lesion_mask.to(device=dev, dtype=torch.float32).unsqueeze(0)  # (1, N)

    rec_eras: list[int] = []
    rec_rewards: list[torch.Tensor] = []
    rec_is_commit: list[torch.Tensor] = []
    rec_is_hit: list[torch.Tensor] = []
    rec_is_probe: list[torch.Tensor] = []
    rec_was_probed: list[torch.Tensor] = []
    rec_was_ambig: list[torch.Tensor] = []
    rec_is_ready: list[torch.Tensor] = []
    rec_pred_mse: list[torch.Tensor] = []
    rec_logits: list[torch.Tensor] = []

    rec_amp_accum = torch.zeros((org.num_neurons,), dtype=torch.float32, device=dev)

    for t in range(t_total):
        # Optional causal intervention: zero somatic `h` right as READY / WAIT enters decision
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
        action, _, _, _, state, aux = step_v2_organism(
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
        if keep_mask is not None:
            state.h = state.h * keep_mask

        next_x, reward, info = world.step(action)
        rec_amp_accum += aux["rec_delta_amp"]

        rec_eras.append(info["era"])
        rec_rewards.append(reward)
        rec_is_commit.append(info["is_commit"])
        rec_is_hit.append(info["is_hit"])
        rec_is_probe.append(info["is_probe"])
        rec_was_probed.append(info["was_probed"])
        rec_was_ambig.append(info["was_ambig"])
        rec_is_ready.append(info.get("is_ready", info["is_commit"]))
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
        "pred_mse": torch.stack(rec_pred_mse, dim=0),
    }
    per_world = compute_v2_per_world_metrics(world, records)
    keys = list(per_world[0].keys())
    metrics = {k: float(sum(r[k] for r in per_world) / float(len(per_world))) for k in keys}
    return {
        "metrics": metrics,
        "per_world_metrics": per_world,
        "final_state": state,
        "logits_trace": torch.stack(rec_logits, dim=0),
        "plastic_stats": {
            "rec_norm_per_neuron": rec_amp_accum / float(max(1, t_total - 1)),
        },
    }


def build_v2_handcrafted_baseline(
    *,
    num_neurons: int = 64,
    port_dim: int = 12,
    action_dim: int = 5,
    birth_seed: int = 0,
    device: torch.device | str = "cpu",
) -> V2DevelopedOrganism:
    """Traditional single-trace fixed-hyperparameter 3-factor baseline (`0` genome params)."""
    dev = torch.device(device)
    cfg = V2GenomicConfig(scale_tier="base", num_neurons=num_neurons, port_dim=port_dim, action_dim=action_dim)
    g = torch.Generator(device="cpu").manual_seed(int(birth_seed) * 104729 + 19)

    u_conn = torch.rand((num_neurons, num_neurons), generator=g, dtype=torch.float32).to(dev)
    z_rec = torch.randn((num_neurons, num_neurons), generator=g, dtype=torch.float32).to(dev)
    z_in = torch.randn((num_neurons, port_dim), generator=g, dtype=torch.float32).to(dev)
    z_pred = torch.randn((port_dim, num_neurons), generator=g, dtype=torch.float32).to(dev)
    z_act = torch.randn((action_dim, num_neurons), generator=g, dtype=torch.float32).to(dev)
    z_eff = torch.randn((num_neurons, action_dim), generator=g, dtype=torch.float32).to(dev)
    z_pa = torch.randn((port_dim, action_dim), generator=g, dtype=torch.float32).to(dev)

    eye_zero = 1.0 - torch.eye(num_neurons, device=dev, dtype=torch.float32)
    mask = (u_conn < 0.30).to(torch.float32) * eye_zero
    ei_vec = torch.ones((num_neurons,), dtype=torch.float32, device=dev)
    ei_vec[num_neurons // 2 :] = -1.0
    w_rec_init = (z_rec * (0.28 / math.sqrt(0.30 * num_neurons))) * mask

    def ones_n(val: float) -> torch.Tensor:
        return torch.full((num_neurons,), val, dtype=torch.float32, device=dev)

    def ones_nn(val: float) -> torch.Tensor:
        return torch.full((num_neurons, num_neurons), val, dtype=torch.float32, device=dev)

    rec_mg = torch.zeros((num_neurons, num_neurons, 3), dtype=torch.float32, device=dev)
    rec_mg[:, :, 0] = 0.65
    act_mg = torch.zeros((num_neurons, 3), dtype=torch.float32, device=dev)
    act_mg[:, 0] = 0.90

    return V2DevelopedOrganism(
        config=cfg,
        num_neurons=num_neurons,
        birth_seed=int(birth_seed),
        arch_name="handcrafted_baseline",
        mask=mask,
        W_rec_init=w_rec_init,
        W_in_init=z_in * (1.8 / math.sqrt(port_dim)),
        W_pred_init=z_pred * (0.15 / math.sqrt(num_neurons)),
        W_act_init=z_act * (0.04 / math.sqrt(num_neurons)),
        W_eff_init=z_eff * (0.35 / math.sqrt(action_dim)),
        W_pred_act_init=z_pa * (0.05 / math.sqrt(action_dim)),
        tau=ones_n(0.45),
        ei_sign=ei_vec,
        homeo_target=ones_n(0.0),
        homeo_rate=ones_n(0.015),
        intrinsic_bias=ones_n(0.0),
        gain=ones_n(1.2),
        sensory_read_gate=ones_n(1.0),
        surprise_drive_gate=ones_n(0.0),
        pred_write_gate=ones_n(1.0),
        motor_read_gate=ones_n(1.0),
        efference_gate=ones_n(1.0),
        outcome_clear_gate=ones_n(0.5),
        in_lr=ones_n(0.02),
        pred_lr=ones_n(0.35),
        act_lr=ones_n(0.70),
        act_elig_decay=ones_n(0.25),
        act_decay=ones_n(0.985),
        mod_emit_proj=torch.zeros((num_neurons, 3), dtype=torch.float32, device=dev),
        mod_mem_gain=torch.zeros((num_neurons, 3), dtype=torch.float32, device=dev),
        act_mod_gain=act_mg,
        elig_lambda=ones_nn(0.65),
        rec_decay_logit=ones_nn(2.2),
        rec_decay=ones_nn(0.95),
        rec_lr=ones_nn(0.04),
        oja_decay=ones_nn(0.015),
        rec_mod_gain=rec_mg,
        mod_alpha=torch.tensor([0.85, 0.50, 0.30], dtype=torch.float32, device=dev),
        mod_from_reward=torch.tensor([1.2, 0.0, 0.0], dtype=torch.float32, device=dev),
        mod_from_rpe=torch.tensor([0.6, 0.0, 0.0], dtype=torch.float32, device=dev),
        mod_from_surprise=torch.tensor([0.0, 0.4, 0.0], dtype=torch.float32, device=dev),
        mod_bias=torch.zeros((3,), dtype=torch.float32, device=dev),
        reward_pred_decay=torch.tensor([0.12], dtype=torch.float32, device=dev),
        action_temp=torch.tensor([0.14], dtype=torch.float32, device=dev),
        in_decay=torch.tensor([0.98], dtype=torch.float32, device=dev),
        pred_decay=torch.tensor([0.995], dtype=torch.float32, device=dev),
        pred_act_lr=torch.tensor([0.30], dtype=torch.float32, device=dev),
        pred_act_decay=torch.tensor([0.995], dtype=torch.float32, device=dev),
        pred_err_scale=torch.tensor([1.0], dtype=torch.float32, device=dev),
        lat_inh_gain=torch.tensor([1.0], dtype=torch.float32, device=dev),
        lat_std_gain=torch.tensor([0.9], dtype=torch.float32, device=dev),
        act_val_damp=torch.tensor([0.6], dtype=torch.float32, device=dev),
        td_gamma=torch.tensor([0.25], dtype=torch.float32, device=dev),
        act_thresh_ab=torch.tensor([0.0], dtype=torch.float32, device=dev),
    )
