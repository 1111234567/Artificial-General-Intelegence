"""Unified modular dual-compartment continual organism & BPTT baselines (`continual-standard-v1`).

All 8 arms share the exact same task-blind sparse sensory expansion (`W_rf`, `M=192`),
`4x16=64` block-modular leaky soma + cross-block bridge (`W_loc`, `W_cross`, `U_h`),
salience-gated slow apical dendrite (`U_d`, `tau_d=0.03`, `kappa_d=0.90`), and single
shared output head (`W_out`, `b_out`). Forward dynamics are identical between the
backprop-free $O(1)$-in-$T$ diagonal-eligibility JIT rollout and the BPTT reference.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

CB_N_BLOCKS = 4
CB_BLOCK_SIZE = 16
CB_H_DIM = CB_N_BLOCKS * CB_BLOCK_SIZE  # 64
CB_D_CROSS = 8
CB_M_FEAT = 192
CB_TAU_D = 0.03
CB_KAPPA_D = 0.90


def _cap_sym_eigs(cov: torch.Tensor, max_eig: float) -> torch.Tensor:
    if cov.device.type == "cuda" and int(cov.shape[-1]) <= 65:
        c_cpu = cov.detach().cpu()
        sym = 0.5 * (c_cpu + c_cpu.transpose(-1, -2))
        evals, evecs = torch.linalg.eigh(sym)
        evals = evals.clamp(min=0.0, max=float(max_eig))
        return ((evecs * evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)).to(cov.device)
    sym = 0.5 * (cov + cov.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sym)
    evals = evals.clamp(min=0.0, max=float(max_eig))
    return (evecs * evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)


def _make_orth_proj(cov: torch.Tensor, beta: float) -> torch.Tensor:
    d = int(cov.shape[-1])
    eye = torch.eye(d, device=cov.device, dtype=cov.dtype)
    if cov.ndim == 3:
        eye = eye.unsqueeze(0).expand(cov.shape[0], d, d)
    return torch.linalg.solve(eye + float(beta) * cov, eye)


def init_organism_weights(
    seed: int,
    *,
    port_dim: int,
    stim_steps: int,
    n_classes: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Initialize unified `N=64` soma + apical dendrite continual organism."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    w_rf = (torch.randn((CB_M_FEAT, port_dim + stim_steps), generator=gen, dtype=dtype) * (0.95 / math.sqrt(port_dim + stim_steps))).to(dev)
    b_rf = torch.full((CB_M_FEAT,), -0.15, device=dev, dtype=dtype)
    phase_bank = (torch.eye(stim_steps, device=dev, dtype=dtype) * 0.45)

    w_loc = torch.empty((CB_N_BLOCKS, CB_BLOCK_SIZE, CB_BLOCK_SIZE), device=dev, dtype=dtype)
    for b in range(CB_N_BLOCKS):
        q, _ = torch.linalg.qr(torch.randn((CB_BLOCK_SIZE, CB_BLOCK_SIZE), generator=gen, dtype=dtype))
        w_loc[b] = (0.34 * q).to(dev)

    idx_rows = []
    for nid in range(CB_H_DIM):
        mb = nid // CB_BLOCK_SIZE
        cands = [j for j in range(CB_H_DIM) if (j // CB_BLOCK_SIZE) != mb]
        perm = torch.randperm(len(cands), generator=gen)[:CB_D_CROSS]
        idx_rows.append(torch.tensor([cands[int(i)] for i in perm], dtype=torch.long))
    idx_cross = torch.stack(idx_rows, dim=0).to(dev)
    w_cross = (torch.randn((CB_H_DIM, CB_D_CROSS), generator=gen, dtype=dtype) * (0.22 / math.sqrt(CB_D_CROSS))).to(dev)

    u_h = (torch.randn((CB_H_DIM, CB_M_FEAT), generator=gen, dtype=dtype) * (0.55 / math.sqrt(CB_M_FEAT))).to(dev)
    b_h = torch.zeros((CB_H_DIM,), device=dev, dtype=dtype)
    u_d = (torch.randn((CB_H_DIM, CB_M_FEAT), generator=gen, dtype=dtype) * (0.75 / math.sqrt(CB_M_FEAT))).to(dev)
    b_d = torch.zeros((CB_H_DIM,), device=dev, dtype=dtype)
    w_out = (torch.randn((n_classes, CB_H_DIM * 2), generator=gen, dtype=dtype) * (0.12 / math.sqrt(CB_H_DIM * 2))).to(dev)
    b_out = torch.zeros((n_classes,), device=dev, dtype=dtype)
    tau_h = torch.linspace(0.32, 0.72, CB_H_DIM, dtype=dtype).to(dev)
    b_wm = torch.zeros((CB_H_DIM * 2, n_classes), device=dev, dtype=dtype)

    return {
        "W_rf": w_rf,
        "b_rf": b_rf,
        "phase_bank": phase_bank,
        "W_loc": w_loc,
        "W_cross": w_cross,
        "idx_cross": idx_cross,
        "U_h": u_h,
        "b_h": b_h,
        "U_d": u_d,
        "b_d": b_d,
        "W_out": w_out,
        "b_out": b_out,
        "tau_h": tau_h,
        "B_wm": b_wm,
    }


def permute_organism_weights(
    weights: dict[str, torch.Tensor],
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Permute sensory input ports and output action channels preserving dynamics."""
    out = {k: v.clone() for k, v in weights.items()}
    if port_perm is not None:
        pp = port_perm.to(device=out["W_rf"].device, dtype=torch.long)
        p_dim = int(pp.numel())
        out["W_rf"][:, :p_dim] = out["W_rf"][:, :p_dim][:, pp]
    if action_perm is not None:
        ap = action_perm.to(device=out["W_out"].device, dtype=torch.long)
        out["W_out"] = out["W_out"][ap]
        out["b_out"] = out["b_out"][ap]
        out["B_wm"] = out["B_wm"][:, ap]
    return out


def _precompute_feedforward(
    xb: torch.Tensor,
    noise: torch.Tensor,
    phase_bank: torch.Tensor,
    w_rf: torch.Tensor,
    b_rf: torch.Tensor,
    u_h: torch.Tensor,
    b_h: torch.Tensor,
    u_d: torch.Tensor,
    b_d: torch.Tensor,
    use_dend: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch-precompute stimulus+delay cortical features and dendritic gating across all steps."""
    bsz, t_stim, p_dim = xb.shape
    t_delay = int(noise.shape[1])
    x_all = torch.cat((xb, noise), dim=1) if t_delay > 0 else xb
    if t_delay > 0:
        zero_tail = torch.zeros((t_delay, int(phase_bank.shape[1])), device=xb.device, dtype=xb.dtype)
        ph_all = torch.cat((phase_bank, zero_tail), dim=0)
    else:
        ph_all = phase_bank
    ph_exp = ph_all.unsqueeze(0).expand(bsz, -1, -1)
    mt_all = F.relu(F.linear(torch.cat((x_all, ph_exp), dim=-1), w_rf, b_rf))
    uh_all = F.linear(mt_all, u_h, b_h)
    if use_dend:
        inv_sqrt_p = 1.0 / math.sqrt(float(p_dim))
        sal_all = torch.sigmoid(14.0 * (x_all.norm(2, dim=-1, keepdim=True) * inv_sqrt_p - 0.18))
        g_all = 0.22 * sal_all
        ud_th_all = torch.tanh(F.linear(mt_all, u_d, b_d))
    else:
        empty = torch.empty((0,), device=xb.device, dtype=xb.dtype)
        g_all, ud_th_all = empty, empty
    return mt_all, uh_all, g_all, ud_th_all, x_all


def _rollout_train_core(
    xb: torch.Tensor,
    noise: torch.Tensor,
    phase_bank: torch.Tensor,
    w_rf: torch.Tensor,
    b_rf: torch.Tensor,
    w_loc: torch.Tensor,
    w_cross: torch.Tensor,
    idx_cross: torch.Tensor,
    u_h: torch.Tensor,
    b_h: torch.Tensor,
    u_d: torch.Tensor,
    b_d: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    tau_h: torch.Tensor,
    use_dend: bool,
    *,
    conj_alpha: float = 0.0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Backprop-free forward rollout updating O(1)-in-T diagonal eligibility traces in-place."""
    bsz, t_stim, _p_dim = xb.shape
    t_delay = int(noise.shape[1])
    t_tot = t_stim + t_delay
    h_dim = int(u_h.shape[0])
    m_dim = int(u_h.shape[1])
    n_blk = int(w_loc.shape[0])
    blk_sz = int(w_loc.shape[1])
    d_cross = int(w_cross.shape[1])

    mt_all, uh_all, g_all, ud_th_all, _ = _precompute_feedforward(
        xb, noise, phase_bank, w_rf, b_rf, u_h, b_h, u_d, b_d, use_dend
    )

    h = torch.zeros((bsz, h_dim), device=xb.device, dtype=xb.dtype)
    d = torch.zeros((bsz, h_dim), device=xb.device, dtype=xb.dtype)
    e_uh = torch.zeros((bsz, h_dim, m_dim), device=xb.device, dtype=xb.dtype)
    e_ud = torch.zeros((bsz, h_dim, m_dim), device=xb.device, dtype=xb.dtype)
    e_bh = torch.zeros((bsz, h_dim), device=xb.device, dtype=xb.dtype)
    e_bd = torch.zeros((bsz, h_dim), device=xb.device, dtype=xb.dtype)
    e_wloc = torch.zeros((bsz, n_blk, blk_sz, blk_sz), device=xb.device, dtype=xb.dtype)
    e_wcross = torch.zeros((bsz, h_dim, d_cross), device=xb.device, dtype=xb.dtype)

    diag_w = torch.diagonal(w_loc, 0, -2, -1).reshape(h_dim)
    w_loc_t = w_loc.transpose(-1, -2)

    for t in range(t_tot):
        mt = mt_all[:, t, :]
        h_prev = h
        rl = torch.matmul(h_prev.view(bsz, n_blk, 1, blk_sz), w_loc_t).squeeze(-2).reshape(bsz, h_dim)
        rc = (w_cross.unsqueeze(0) * h_prev[:, idx_cross]).sum(dim=-1)
        pre = rl + rc + uh_all[:, t, :]
        if use_dend:
            pre = pre + d * CB_KAPPA_D
        th = torch.tanh(pre)
        phi_p = (1.0 - th * th) * tau_h
        dec_h = (1.0 - tau_h) + phi_p * diag_w
        h = (1.0 - tau_h) * h_prev + tau_h * th

        e_uh.mul_(dec_h.unsqueeze(-1)).addcmul_(phi_p.unsqueeze(-1), mt.unsqueeze(1))
        e_bh.mul_(dec_h).add_(phi_p)
        e_wloc.mul_(dec_h.view(bsz, n_blk, blk_sz, 1)).addcmul_(
            phi_p.view(bsz, n_blk, blk_sz, 1), h_prev.view(bsz, n_blk, 1, blk_sz)
        )
        e_wcross.mul_(dec_h.unsqueeze(-1)).addcmul_(phi_p.unsqueeze(-1), h_prev[:, idx_cross])

        if use_dend:
            g = g_all[:, t, :]
            ud_th = ud_th_all[:, t, :]
            keep_d = (1.0 - CB_TAU_D) * (1.0 - g)
            d = keep_d * d + g * ud_th
            phi_d = g * (1.0 - ud_th * ud_th)
            e_ud.mul_(keep_d.unsqueeze(-1)).addcmul_(phi_d.unsqueeze(-1), mt.unsqueeze(1))
            e_bd.mul_(keep_d).add_(phi_d)

    if not use_dend:
        z_final = torch.cat((h, torch.zeros_like(h)), dim=-1)
    elif conj_alpha != 0.0:
        z_final = torch.cat((h, d + float(conj_alpha) * (h * d)), dim=-1)
    else:
        z_final = torch.cat((h, d), dim=-1)
    logits = F.linear(z_final, w_out, b_out)
    return logits, z_final, h, e_uh, e_ud, e_bh, e_bd, e_wloc, e_wcross


def jit_local_rollout_train(
    xb: torch.Tensor,
    noise: torch.Tensor,
    phase_bank: torch.Tensor,
    w_rf: torch.Tensor,
    b_rf: torch.Tensor,
    w_loc: torch.Tensor,
    w_cross: torch.Tensor,
    idx_cross: torch.Tensor,
    u_h: torch.Tensor,
    b_h: torch.Tensor,
    u_d: torch.Tensor,
    b_d: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    tau_h: torch.Tensor,
    use_dend: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Backprop-free forward rollout updating O(1)-in-T diagonal eligibility traces in-place."""
    return _rollout_train_core(
        xb, noise, phase_bank, w_rf, b_rf, w_loc, w_cross, idx_cross,
        u_h, b_h, u_d, b_d, w_out, b_out, tau_h, use_dend, conj_alpha=0.0,
    )


def pou_conj_rollout_train(
    xb: torch.Tensor,
    noise: torch.Tensor,
    phase_bank: torch.Tensor,
    w_rf: torch.Tensor,
    b_rf: torch.Tensor,
    w_loc: torch.Tensor,
    w_cross: torch.Tensor,
    idx_cross: torch.Tensor,
    u_h: torch.Tensor,
    b_h: torch.Tensor,
    u_d: torch.Tensor,
    b_d: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    tau_h: torch.Tensor,
    use_dend: bool,
    *,
    conj_alpha: float = 0.55,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Conjunctive soma-dendrite training rollout `[h, d + alpha*(h*d)]` returning `d` for local chain rule."""
    logits, z_final, h, e_uh, e_ud, e_bh, e_bd, e_wloc, e_wcross = _rollout_train_core(
        xb, noise, phase_bank, w_rf, b_rf, w_loc, w_cross, idx_cross,
        u_h, b_h, u_d, b_d, w_out, b_out, tau_h, use_dend, conj_alpha=conj_alpha,
    )
    # Recover raw d from z_final[:, 64:] = d * (1 + alpha * h) when use_dend else zeros
    if use_dend and conj_alpha != 0.0:
        d_raw = z_final[:, int(h.shape[1]) :] / (1.0 + float(conj_alpha) * h)
    elif use_dend:
        d_raw = z_final[:, int(h.shape[1]) :]
    else:
        d_raw = torch.zeros_like(h)
    return logits, z_final, h, d_raw, e_uh, e_ud, e_bh, e_bd, e_wloc, e_wcross


def _rollout_eval_core(
    xb: torch.Tensor,
    noise: torch.Tensor,
    phase_bank: torch.Tensor,
    w_rf: torch.Tensor,
    b_rf: torch.Tensor,
    w_loc: torch.Tensor,
    w_cross: torch.Tensor,
    idx_cross: torch.Tensor,
    u_h: torch.Tensor,
    b_h: torch.Tensor,
    u_d: torch.Tensor,
    b_d: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    tau_h: torch.Tensor,
    use_dend: bool,
    *,
    need_traj: bool = False,
    conj_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared differentiable/no-grad forward rollout over batched sensory projections."""
    bsz, t_stim, _p_dim = xb.shape
    t_delay = int(noise.shape[1])
    t_tot = t_stim + t_delay
    h_dim = int(u_h.shape[0])
    n_blk = int(w_loc.shape[0])
    blk_sz = int(w_loc.shape[1])

    mt_all, uh_all, g_all, ud_th_all, _ = _precompute_feedforward(
        xb, noise, phase_bank, w_rf, b_rf, u_h, b_h, u_d, b_d, use_dend
    )

    h = torch.zeros((bsz, h_dim), device=xb.device, dtype=xb.dtype)
    d = torch.zeros((bsz, h_dim), device=xb.device, dtype=xb.dtype)
    w_loc_t = w_loc.transpose(-1, -2)
    h_list: list[torch.Tensor] = []

    for t in range(t_tot):
        rl = torch.matmul(h.view(bsz, n_blk, 1, blk_sz), w_loc_t).squeeze(-2).reshape(bsz, h_dim)
        rc = (w_cross.unsqueeze(0) * h[:, idx_cross]).sum(dim=-1)
        pre = rl + rc + uh_all[:, t, :]
        if use_dend:
            pre = pre + d * CB_KAPPA_D
        h = (1.0 - tau_h) * h + tau_h * torch.tanh(pre)
        if need_traj:
            h_list.append(h)
        if use_dend:
            g = g_all[:, t, :]
            d = (1.0 - CB_TAU_D) * (1.0 - g) * d + g * ud_th_all[:, t, :]

    if not use_dend:
        z_final = torch.cat((h, torch.zeros_like(h)), dim=-1)
    elif conj_alpha != 0.0:
        z_final = torch.cat((h, d + float(conj_alpha) * (h * d)), dim=-1)
    else:
        z_final = torch.cat((h, d), dim=-1)
    logits = F.linear(z_final, w_out, b_out)
    h_out = torch.cat(h_list, dim=0) if need_traj else h
    m_stim = mt_all[:, :t_stim, :].reshape(-1, int(mt_all.shape[-1]))
    return logits, z_final, h_out, m_stim


def jit_local_eval_rollout(
    xb: torch.Tensor,
    noise: torch.Tensor,
    phase_bank: torch.Tensor,
    w_rf: torch.Tensor,
    b_rf: torch.Tensor,
    w_loc: torch.Tensor,
    w_cross: torch.Tensor,
    idx_cross: torch.Tensor,
    u_h: torch.Tensor,
    b_h: torch.Tensor,
    u_d: torch.Tensor,
    b_d: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    tau_h: torch.Tensor,
    use_dend: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast inference forward pass with zero eligibility trace overhead."""
    logits, z_final, h, _m_stim = _rollout_eval_core(
        xb, noise, phase_bank, w_rf, b_rf, w_loc, w_cross, idx_cross,
        u_h, b_h, u_d, b_d, w_out, b_out, tau_h, use_dend, need_traj=False,
    )
    return logits, z_final, h


def pou_conj_eval_rollout(
    xb: torch.Tensor,
    noise: torch.Tensor,
    phase_bank: torch.Tensor,
    w_rf: torch.Tensor,
    b_rf: torch.Tensor,
    w_loc: torch.Tensor,
    w_cross: torch.Tensor,
    idx_cross: torch.Tensor,
    u_h: torch.Tensor,
    b_h: torch.Tensor,
    u_d: torch.Tensor,
    b_d: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    tau_h: torch.Tensor,
    use_dend: bool,
    *,
    conj_alpha: float = 0.55,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inference forward pass for zero-extra-parameter conjunctive soma-dendrite readout."""
    logits, z_final, h, _m_stim = _rollout_eval_core(
        xb, noise, phase_bank, w_rf, b_rf, w_loc, w_cross, idx_cross,
        u_h, b_h, u_d, b_d, w_out, b_out, tau_h, use_dend, need_traj=False, conj_alpha=conj_alpha,
    )
    return logits, z_final, h


def local_eval_with_traj(
    xb: torch.Tensor,
    noise: torch.Tensor,
    weights: dict[str, torch.Tensor],
    *,
    use_dend: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect final readout state plus full-trajectory `h_traj` and stimulus `m_stim` covariances."""
    return _rollout_eval_core(
        xb,
        noise,
        weights["phase_bank"],
        weights["W_rf"],
        weights["b_rf"],
        weights["W_loc"],
        weights["W_cross"],
        weights["idx_cross"],
        weights["U_h"],
        weights["b_h"],
        weights["U_d"],
        weights["b_d"],
        weights["W_out"],
        weights["b_out"],
        weights["tau_h"],
        use_dend,
        need_traj=True,
    )


def pou_eval_with_traj(
    xb: torch.Tensor,
    noise: torch.Tensor,
    weights: dict[str, torch.Tensor],
    *,
    use_dend: bool,
    conj_alpha: float = 0.55,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect conjunctive readout state `[h, d + alpha*(h*d)]` plus `h_traj` and `m_stim` covariances."""
    return _rollout_eval_core(
        xb,
        noise,
        weights["phase_bank"],
        weights["W_rf"],
        weights["b_rf"],
        weights["W_loc"],
        weights["W_cross"],
        weights["idx_cross"],
        weights["U_h"],
        weights["b_h"],
        weights["U_d"],
        weights["b_d"],
        weights["W_out"],
        weights["b_out"],
        weights["tau_h"],
        use_dend,
        need_traj=True,
        conj_alpha=conj_alpha,
    )


def reference_local_rollout_train(
    xb: torch.Tensor,
    noise: torch.Tensor,
    weights: dict[str, torch.Tensor],
    *,
    use_dend: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Uncompiled pure-Python step-by-step reference matching `jit_local_rollout_train`."""
    bsz, t_stim, p_dim = xb.shape
    t_delay = int(noise.shape[1])
    h_dim = int(weights["U_h"].shape[0])
    m_dim = int(weights["U_h"].shape[1])
    w_loc = weights["W_loc"]
    n_blk, blk_sz, _ = w_loc.shape
    w_cross = weights["W_cross"]
    idx_cross = weights["idx_cross"]
    d_cross = int(w_cross.shape[1])

    h = torch.zeros((bsz, h_dim), device=xb.device, dtype=xb.dtype)
    d = torch.zeros((bsz, h_dim), device=xb.device, dtype=xb.dtype)
    e_uh = torch.zeros((bsz, h_dim, m_dim), device=xb.device, dtype=xb.dtype)
    e_ud = torch.zeros((bsz, h_dim, m_dim), device=xb.device, dtype=xb.dtype)
    e_bh = torch.zeros((bsz, h_dim), device=xb.device, dtype=xb.dtype)
    e_bd = torch.zeros((bsz, h_dim), device=xb.device, dtype=xb.dtype)
    e_wloc = torch.zeros((bsz, n_blk, blk_sz, blk_sz), device=xb.device, dtype=xb.dtype)
    e_wcross = torch.zeros((bsz, h_dim, d_cross), device=xb.device, dtype=xb.dtype)

    diag_w = torch.diagonal(w_loc, 0, -2, -1).reshape(h_dim)
    tau_h = weights["tau_h"]
    inv_sqrt_p = 1.0 / math.sqrt(float(p_dim))
    zero_ph = torch.zeros((bsz, int(weights["phase_bank"].shape[1])), device=xb.device, dtype=xb.dtype)

    for t in range(t_stim + t_delay):
        if t < t_stim:
            xt = xb[:, t, :]
            ph = weights["phase_bank"][t].unsqueeze(0).expand(bsz, -1)
        else:
            xt = noise[:, t - t_stim, :]
            ph = zero_ph
        mt = F.relu(F.linear(torch.cat((xt, ph), dim=-1), weights["W_rf"], weights["b_rf"]))
        h_prev = h
        rl = torch.matmul(h_prev.view(bsz, n_blk, 1, blk_sz), w_loc.transpose(-1, -2)).squeeze(-2).reshape(bsz, h_dim)
        rc = (w_cross.unsqueeze(0) * h_prev[:, idx_cross]).sum(dim=-1)
        pre = rl + rc + F.linear(mt, weights["U_h"], weights["b_h"]) + (d * CB_KAPPA_D if use_dend else 0.0)
        th = torch.tanh(pre)
        phi_p = (1.0 - th * th) * tau_h
        dec_h = (1.0 - tau_h) + phi_p * diag_w
        h = (1.0 - tau_h) * h_prev + tau_h * th
        e_uh = dec_h.unsqueeze(-1) * e_uh + phi_p.unsqueeze(-1) * mt.unsqueeze(1)
        e_bh = dec_h * e_bh + phi_p
        e_wloc = dec_h.view(bsz, n_blk, blk_sz, 1) * e_wloc + phi_p.view(bsz, n_blk, blk_sz, 1) * h_prev.view(bsz, n_blk, 1, blk_sz)
        e_wcross = dec_h.unsqueeze(-1) * e_wcross + phi_p.unsqueeze(-1) * h_prev[:, idx_cross]
        if use_dend:
            sal = torch.sigmoid(14.0 * (xt.norm(2, dim=-1, keepdim=True) * inv_sqrt_p - 0.18))
            ud_th = torch.tanh(F.linear(mt, weights["U_d"], weights["b_d"]))
            g = 0.22 * sal
            keep_d = (1.0 - CB_TAU_D) * (1.0 - g)
            d = keep_d * d + g * ud_th
            phi_d = g * (1.0 - ud_th * ud_th)
            e_ud = keep_d.unsqueeze(-1) * e_ud + phi_d.unsqueeze(-1) * mt.unsqueeze(1)
            e_bd = keep_d * e_bd + phi_d

    z_final = torch.cat((h, d if use_dend else torch.zeros_like(h)), dim=-1)
    logits = F.linear(z_final, weights["W_out"], weights["b_out"])
    return logits, z_final, h, e_uh, e_ud, e_bh, e_bd, e_wloc, e_wcross


class DualCompartmentBPTTModel(nn.Module):
    """Differentiable PyTorch BPTT wrapper matching exact rollout dynamics."""

    def __init__(self, weights: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.register_buffer("W_rf", weights["W_rf"].clone())
        self.register_buffer("b_rf", weights["b_rf"].clone())
        self.register_buffer("phase_bank", weights["phase_bank"].clone())
        self.register_buffer("idx_cross", weights["idx_cross"].clone())
        self.register_buffer("tau_h", weights["tau_h"].clone())

        self.W_loc = nn.Parameter(weights["W_loc"].clone())
        self.W_cross = nn.Parameter(weights["W_cross"].clone())
        self.U_h = nn.Parameter(weights["U_h"].clone())
        self.b_h = nn.Parameter(weights["b_h"].clone())
        self.U_d = nn.Parameter(weights["U_d"].clone())
        self.b_d = nn.Parameter(weights["b_d"].clone())
        self.W_out = nn.Parameter(weights["W_out"].clone())
        self.b_out = nn.Parameter(weights["b_out"].clone())

    def forward(self, xb: torch.Tensor, noise: torch.Tensor, *, use_dend: bool = True) -> torch.Tensor:
        logits, _z_final, _h, _m_stim = _rollout_eval_core(
            xb,
            noise,
            self.phase_bank,
            self.W_rf,
            self.b_rf,
            self.W_loc,
            self.W_cross,
            self.idx_cross,
            self.U_h,
            self.b_h,
            self.U_d,
            self.b_d,
            self.W_out,
            self.b_out,
            self.tau_h,
            use_dend,
            need_traj=False,
        )
        return logits


@torch.no_grad()
def akrout_weight_mirror_probe(
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    b_wm: torch.Tensor,
    rng: torch.Generator,
    *,
    n_sweeps: int,
    eta_wm: float = 0.10,
    sigma: float = 0.25,
) -> None:
    """Update local feedback matrix `B_wm` purely from zero-mean forward output differences."""
    in_dim = int(w_out.shape[1])
    z0 = torch.zeros((1, in_dim), device=w_out.device, dtype=w_out.dtype)
    y0 = F.linear(z0, w_out, b_out)
    inv_norm = 1.0 / (sigma * sigma * 64.0)
    for _ in range(int(n_sweeps)):
        xi = torch.randn((64, in_dim), generator=rng, device=w_out.device, dtype=w_out.dtype) * sigma
        dy = F.linear(xi, w_out, b_out) - y0
        b_wm.mul_(1.0 - eta_wm).add_(xi.t() @ dy, alpha=eta_wm * inv_norm)


def build_orth_projectors(
    cov_m: torch.Tensor,
    cov_h: torch.Tensor,
    cov_z: torch.Tensor,
    idx_cross: torch.Tensor,
    *,
    beta_orth: float,
    max_eig: float | None,
) -> dict[str, torch.Tensor]:
    """Compute pre/post-Adam orthogonal projectors for feature, block, cross, and readout subspaces."""
    if max_eig is not None:
        cm = _cap_sym_eigs(cov_m, max_eig)
        ch = _cap_sym_eigs(cov_h, max_eig)
        cz = _cap_sym_eigs(cov_z, max_eig)
    else:
        cm, ch, cz = cov_m, cov_h, cov_z

    p_m = _make_orth_proj(cm, beta_orth)
    p_z = _make_orth_proj(cz, beta_orth)

    ch_blocks = torch.stack(
        [
            ch[b * CB_BLOCK_SIZE : (b + 1) * CB_BLOCK_SIZE, b * CB_BLOCK_SIZE : (b + 1) * CB_BLOCK_SIZE]
            for b in range(CB_N_BLOCKS)
        ],
        dim=0,
    )
    p_loc = _make_orth_proj(ch_blocks, beta_orth)

    rows = idx_cross.unsqueeze(2).expand(-1, CB_D_CROSS, CB_D_CROSS)
    cols = idx_cross.unsqueeze(1).expand(-1, CB_D_CROSS, CB_D_CROSS)
    ch_cross = ch[rows, cols]
    p_cross = _make_orth_proj(ch_cross, beta_orth)
    return {"cm": cm, "ch": ch, "cz": cz, "P_m": p_m, "P_z": p_z, "P_loc": p_loc, "P_cross": p_cross}


def _cap_eigs_f64(cov: torch.Tensor, max_eig: float) -> torch.Tensor:
    """FP64-safe symmetric eigenvalue cap avoiding MKL syevd degeneracy failures."""
    c64 = cov.to(torch.float64)
    sym = 0.5 * (c64 + c64.t())
    evals, evecs = torch.linalg.eigh(sym)
    evals_clamped = evals.clamp(min=0.0, max=float(max_eig))
    recon = (evecs * evals_clamped.unsqueeze(0)) @ evecs.t()
    return (0.5 * (recon + recon.t())).to(cov.dtype)


def build_hier_orth_projectors(
    cov_m: torch.Tensor,
    cov_h: torch.Tensor,
    cov_z: torch.Tensor,
    idx_cross: torch.Tensor,
    *,
    beta_orth: float,
    max_eig: float | None,
) -> dict[str, torch.Tensor]:
    """Hierarchical orth projectors: keep readout `P_z` at `beta_orth` and soften hidden `beta_m = max(1.5, 0.40 * beta_z)`."""
    if max_eig is not None:
        cm = _cap_eigs_f64(cov_m, max_eig)
        ch = _cap_eigs_f64(cov_h, max_eig)
        cz = _cap_eigs_f64(cov_z, max_eig)
    else:
        cm, ch, cz = cov_m, cov_h, cov_z

    beta_z = float(beta_orth)
    beta_m = max(1.5, 0.40 * beta_z)

    p_m = _make_orth_proj(cm, beta_m)
    p_z = _make_orth_proj(cz, beta_z)

    ch_blocks = torch.stack(
        [
            ch[b * CB_BLOCK_SIZE : (b + 1) * CB_BLOCK_SIZE, b * CB_BLOCK_SIZE : (b + 1) * CB_BLOCK_SIZE]
            for b in range(CB_N_BLOCKS)
        ],
        dim=0,
    )
    p_loc = _make_orth_proj(ch_blocks, beta_m)

    rows = idx_cross.unsqueeze(2).expand(-1, CB_D_CROSS, CB_D_CROSS)
    cols = idx_cross.unsqueeze(1).expand(-1, CB_D_CROSS, CB_D_CROSS)
    ch_cross = ch[rows, cols]
    p_cross = _make_orth_proj(ch_cross, beta_m)
    return {"cm": cm, "ch": ch, "cz": cz, "P_m": p_m, "P_z": p_z, "P_loc": p_loc, "P_cross": p_cross}
