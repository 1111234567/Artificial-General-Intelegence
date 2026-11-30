"""V6 selective branch unlocking on `TransferA8World` (`self-evolving-v6`).

Tests whether partition-of-unity apical routing combined with external-reward-surprise
isolated recruitment solves the V5 `A=8` shared-manifold negative-transfer deadlock
without introducing any new benchmark world, `era_id` input, port hard-slicing, or
backpropagation (`torch.no_grad()` throughout).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.continual_benchmark.stats import (
    benjamini_hochberg_adjust,
    bootstrap_ci95,
    exact_paired_sign_perm_pvalue,
    holm_bonferroni_adjust,
    paired_cohens_dz,
)
from experiments.pulse_game.self_evolving_v5_transfer_scale import (
    V5_P2_A8_METRICS,
    V5_P2_BLOCKS_A8,
    V5_P2_ETA_WM,
    V5_P2_GAIN,
    V5_P2_LOGIT_CAP,
    V5_P2_N_ACTIONS_A8,
    V5_P2_PORTS_A8,
    V5_P2_SLOW_CAP,
    V5_P2_VISITS_A8,
    V5_P2_WM_NOISE_STD,
    TransferA8World,
    _step_modular_rec_batch,
    run_v5_p2_a8_arm,
)
from experiments.pulse_game.v4_core import (
    V4_BLOCK_SIZE,
    V4_D_CROSS,
    V4_H_DIM,
    V4_N_BLOCKS,
    _make_orth_proj,
    adaptive_mean_relu_key,
)

V6_A8_DEV_SEEDS: tuple[int, ...] = (4551, 4552, 4553, 4554, 4555)
V6_A8_EVAL_SEEDS: tuple[int, ...] = tuple(range(4601, 4621))

V6_A8_ARMS: tuple[str, ...] = (
    "pou_related",
    "pou_unrelated",
    "pou_cold",
    "pou_no_surprise",
    "pou_no_orth",
    "pou_dual_perm",
    "pou_shuffled_reward",
    "v5_a8_mirror_related",
)

V6_A8_METRICS: tuple[str, ...] = V5_P2_A8_METRICS
V6_A8_PRIMARY_METRIC = "era1_ep_to_70"

_TRAINABLE_KEYS: tuple[str, ...] = ("W_loc", "W_cross", "U_h", "b_h", "U_d", "b_d", "W_out", "b_a")
_PARAM_COUNT_KEYS: tuple[str, ...] = (*_TRAINABLE_KEYS, "B_eff")


def _safe_cap_eigs(cov: torch.Tensor, max_eig: float) -> torch.Tensor:
    """Symmetrize covariance in FP64 and clamp spectrum smoothly to `[0, max_eig]`."""
    c64 = cov.to(torch.float64)
    sym = 0.5 * (c64 + c64.t())
    evals, evecs = torch.linalg.eigh(sym)
    evals_clamped = evals.clamp(min=0.0, max=float(max_eig))
    recon = (evecs * evals_clamped.unsqueeze(0)) @ evecs.t()
    return (0.5 * (recon + recon.t())).to(cov.dtype)


def init_v6_pou_a8(
    seed: int,
    *,
    ports: int = V5_P2_PORTS_A8,
    action_dim: int = V5_P2_N_ACTIONS_A8,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Initialize PoU apical-gated organism (`N=64` soma + 64 gating units, 128-D readout)."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    w_loc = torch.empty((V4_N_BLOCKS, V4_BLOCK_SIZE, V4_BLOCK_SIZE), device=dev, dtype=dtype)
    for b in range(V4_N_BLOCKS):
        q, _ = torch.linalg.qr(torch.randn((V4_BLOCK_SIZE, V4_BLOCK_SIZE), generator=gen, dtype=dtype))
        w_loc[b] = (0.34 * q).to(dev)

    idx_rows: list[torch.Tensor] = []
    for nid in range(V4_H_DIM):
        mb = nid // V4_BLOCK_SIZE
        cands = [j for j in range(V4_H_DIM) if (j // V4_BLOCK_SIZE) != mb]
        perm = torch.randperm(len(cands), generator=gen)[:V4_D_CROSS]
        idx_rows.append(torch.tensor([cands[int(i)] for i in perm], dtype=torch.long))
    idx_cross = torch.stack(idx_rows, dim=0).to(dev)
    w_cross = (torch.randn((V4_H_DIM, V4_D_CROSS), generator=gen, dtype=dtype) * (0.22 / math.sqrt(V4_D_CROSS))).to(dev)

    q_u, _ = torch.linalg.qr(torch.randn((V4_H_DIM, V4_H_DIM), generator=gen, dtype=dtype))
    u_h = (0.18 * q_u[:, :ports]).to(dev)
    b_h = torch.zeros((V4_H_DIM,), device=dev, dtype=dtype)

    q_d, _ = torch.linalg.qr(torch.randn((V4_H_DIM, V4_H_DIM), generator=gen, dtype=dtype))
    u_d = (0.12 * q_d[:, :ports]).to(dev)
    b_d = torch.full((V4_H_DIM,), -1.15, device=dev, dtype=dtype)

    w_out = (torch.randn((action_dim, V4_H_DIM * 2), generator=gen, dtype=dtype) * 0.04).to(dev)
    b_a = torch.zeros((action_dim,), device=dev, dtype=dtype)
    tau_h = torch.linspace(0.45, 0.78, V4_H_DIM, dtype=dtype).to(dev)
    b_eff = torch.zeros((V4_H_DIM * 2, action_dim), device=dev, dtype=dtype)

    return {
        "W_loc": w_loc,
        "idx_cross": idx_cross,
        "W_cross": w_cross,
        "U_h": u_h,
        "b_h": b_h,
        "U_d": u_d,
        "b_d": b_d,
        "W_out": w_out,
        "b_a": b_a,
        "tau_h": tau_h,
        "B_eff": b_eff,
    }


def permute_v6_pou_params(
    params: dict[str, torch.Tensor],
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Permute physical sensory columns (`U_h`, `U_d`) and output rows (`W_out`, `b_a`, `B_eff`)."""
    out = {k: v.clone() for k, v in params.items()}
    if port_perm is not None:
        pp = port_perm.to(device=out["U_h"].device, dtype=torch.long)
        out["U_h"] = out["U_h"][:, pp]
        out["U_d"] = out["U_d"][:, pp]
    if action_perm is not None:
        ap = action_perm.to(device=out["W_out"].device, dtype=torch.long)
        out["W_out"] = out["W_out"][ap]
        out["b_a"] = out["b_a"][ap]
        out["B_eff"] = out["B_eff"][:, ap]
    return out


def count_v6_pou_params(params: dict[str, torch.Tensor]) -> int:
    """Return exact trainable + local-mirror parameter count."""
    return int(sum(params[k].numel() for k in _PARAM_COUNT_KEYS))


@torch.no_grad()
def mirror_probe_v6(
    params: dict[str, torch.Tensor],
    mirror_rng: torch.Generator,
    *,
    n_sweeps: int = 8,
    sigma: float = V5_P2_WM_NOISE_STD,
    eta_wm: float = V5_P2_ETA_WM,
    batch_probes: int = 24,
    forward_fn: Any = None,
) -> None:
    """Update feedback matrix `B_eff` (`128 x A`) purely via zero-mean forward output differences."""
    w_out = params["W_out"]
    b_a = params["b_a"]
    b_eff = params["B_eff"]
    in_dim = int(b_eff.shape[0])
    probe_fn = (lambda z: F.linear(z, w_out, b_a)) if forward_fn is None else forward_fn
    z0 = torch.zeros((1, in_dim), device=b_eff.device, dtype=b_eff.dtype)
    y0 = probe_fn(z0)
    inv_norm = 1.0 / (float(sigma) * float(sigma) * float(batch_probes))
    for _ in range(int(n_sweeps)):
        xi = torch.randn((int(batch_probes), in_dim), generator=mirror_rng, device=b_eff.device, dtype=b_eff.dtype) * float(
            sigma
        )
        dy = probe_fn(xi) - y0
        b_eff.mul_(1.0 - float(eta_wm)).add_(xi.t() @ dy, alpha=float(eta_wm) * inv_norm)


def _make_pou_projectors(
    cov_x: torch.Tensor,
    cov_h: torch.Tensor,
    cov_z: torch.Tensor,
    idx_cross: torch.Tensor,
) -> dict[str, torch.Tensor]:
    p_x_uh = _make_orth_proj(cov_x, 2.0)
    p_x_ud = _make_orth_proj(cov_x, 48.0)
    p_z = _make_orth_proj(cov_z, 48.0)

    ch_blocks = torch.stack(
        [
            cov_h[b * V4_BLOCK_SIZE : (b + 1) * V4_BLOCK_SIZE, b * V4_BLOCK_SIZE : (b + 1) * V4_BLOCK_SIZE]
            for b in range(V4_N_BLOCKS)
        ],
        dim=0,
    )
    p_h_loc = _make_orth_proj(ch_blocks, 3.5)

    rows = idx_cross.unsqueeze(2).expand(-1, V4_D_CROSS, V4_D_CROSS)
    cols = idx_cross.unsqueeze(1).expand(-1, V4_D_CROSS, V4_D_CROSS)
    p_h_cross = _make_orth_proj(cov_h[rows, cols], 3.5)
    return {
        "p_x_uh": p_x_uh,
        "p_x_ud": p_x_ud,
        "p_z": p_z,
        "p_h_loc": p_h_loc,
        "p_h_cross": p_h_cross,
    }


def _apply_pou_adam_step(
    grads: dict[str, torch.Tensor],
    params: dict[str, torch.Tensor],
    m_buf: dict[str, torch.Tensor],
    v_buf: dict[str, torch.Tensor],
    projectors: dict[str, torch.Tensor] | None,
    *,
    adam_t: int,
    use_orth: bool,
    has_consolidated_prior: bool,
    surp_boost: float,
) -> None:
    bc1 = 1.0 - 0.9**adam_t
    bc2 = 1.0 - 0.999**adam_t

    def _step_param(key: str, g_in: torch.Tensor, lr: float, proj_fn: Any = None) -> None:
        g = proj_fn(g_in) if (use_orth and proj_fn is not None) else g_in
        m_buf[key].mul_(0.9).add_(g, alpha=0.1)
        v_buf[key].mul_(0.999).addcmul_(g, g, value=0.001)
        d_step = (m_buf[key] / bc1) / ((v_buf[key] / bc2).sqrt() + 1e-8)
        if use_orth and proj_fn is not None:
            d_step = proj_fn(d_step)
        params[key].add_(-float(lr) * d_step)

    p_uh = (lambda g: g @ projectors["p_x_uh"]) if projectors is not None else None
    p_ud = (lambda g: g @ projectors["p_x_ud"]) if projectors is not None else None
    p_loc = (lambda g: torch.bmm(g, projectors["p_h_loc"])) if projectors is not None else None

    _step_param("U_h", grads["U_h"], 0.016, p_uh)
    _step_param("b_h", grads["b_h"], 0.010, None)
    _step_param("W_loc", grads["W_loc"], 0.012, p_loc)
    _step_param("W_cross", grads["W_cross"], 0.012, None)
    _step_param("U_d", grads["U_d"], 0.036 * float(surp_boost), p_ud)
    if not (use_orth and has_consolidated_prior):
        _step_param("b_d", grads["b_d"], 0.006, None)

    g_wb = torch.cat((grads["W_out"], grads["b_a"].unsqueeze(1)), dim=1)
    if use_orth and projectors is not None:
        g_wb = g_wb @ projectors["p_z"]
    m_w = torch.cat((m_buf["W_out"], m_buf["b_a"].unsqueeze(1)), dim=1)
    v_w = torch.cat((v_buf["W_out"], v_buf["b_a"].unsqueeze(1)), dim=1)
    m_w.mul_(0.9).add_(g_wb, alpha=0.1)
    v_w.mul_(0.999).addcmul_(g_wb, g_wb, value=0.001)
    m_buf["W_out"].copy_(m_w[:, :-1])
    m_buf["b_a"].copy_(m_w[:, -1])
    v_buf["W_out"].copy_(v_w[:, :-1])
    v_buf["b_a"].copy_(v_w[:, -1])
    d_wb = (m_w / bc1) / ((v_w / bc2).sqrt() + 1e-8)
    if use_orth and projectors is not None:
        d_wb = d_wb @ projectors["p_z"]
    params["W_out"][:, :V4_H_DIM].add_(-0.024 * d_wb[:, :V4_H_DIM])
    params["W_out"][:, V4_H_DIM:].add_(-(0.032 * float(surp_boost)) * d_wb[:, V4_H_DIM:-1])
    params["b_a"].add_(-0.024 * d_wb[:, -1])

    params["W_out"].clamp_(-3.5, 3.5)
    params["b_a"].clamp_(-3.0, 3.0)
    params["U_h"].clamp_(-2.5, 2.5)
    params["U_d"].clamp_(-3.2, 3.2)
    params["b_d"].clamp_(-1.5, -0.75)


@torch.no_grad()
def _run_pou_phase(
    world: TransferA8World,
    params: dict[str, torch.Tensor],
    h: torch.Tensor,
    z_ema: torch.Tensor,
    f_mat: torch.Tensor,
    m_buf: dict[str, torch.Tensor],
    v_buf: dict[str, torch.Tensor],
    cov_x: torch.Tensor,
    cov_h: torch.Tensor,
    cov_z: torch.Tensor,
    projectors: dict[str, torch.Tensor],
    *,
    regime: str,
    n_blocks: int,
    visits: int,
    life_rng: torch.Generator,
    mirror_rng: torch.Generator,
    adam_t: int,
    r_base: float,
    r_prev: float,
    surprise_ema: float,
    has_consolidated_prior: bool,
    use_surprise: bool,
    use_orth: bool,
    shuffled: bool,
) -> dict[str, Any]:
    dev = params["U_h"].device
    pp = world.port_perm
    ap = world.action_perm
    inv_act = torch.argsort(ap)
    p23_phys = int((pp == (V5_P2_PORTS_A8 - 1)).nonzero(as_tuple=True)[0][0].item())

    block_accs: list[float] = []
    roll_acc: list[float] = []
    ep_to_70 = float(n_blocks * visits)
    reached_70 = False

    for blk in range(n_blocks):
        batch = world.sample_batch(regime, visits, life_rng, unique_only=False, shuffled=shuffled)
        x_phys_all = batch["x_raw"][:, pp]
        tgt_all = batch["tgt"]
        draws = batch["draws"]
        shuf_r = batch["shuf_r"]

        g_wloc = torch.zeros_like(params["W_loc"])
        g_wcross = torch.zeros_like(params["W_cross"])
        g_uh = torch.zeros_like(params["U_h"])
        g_bh = torch.zeros_like(params["b_h"])
        g_ud = torch.zeros_like(params["U_d"])
        g_bd = torch.zeros_like(params["b_d"])
        g_wout = torch.zeros_like(params["W_out"])
        g_ba = torch.zeros_like(params["b_a"])

        xh_hit: list[torch.Tensor] = []
        hh_hit: list[torch.Tensor] = []
        zh_hit: list[torch.Tensor] = []
        hits = 0
        blk_surprise = 0.0

        for v in range(visits):
            surp_level = min(1.0, surprise_ema / 0.24) if (use_surprise and has_consolidated_prior) else 0.0
            eps_explore = 0.05 + 0.22 * surp_level
            gain_eff = V5_P2_GAIN * (1.0 - 0.32 * surp_level)

            x_vec = x_phys_all[v].clone()
            x_vec[p23_phys] = r_prev

            ux = params["U_h"] @ x_vec
            h_mid = _step_modular_rec_batch(params, h.unsqueeze(0), ux.unsqueeze(0)).squeeze(0)
            h_dec = _step_modular_rec_batch(params, h_mid.unsqueeze(0), ux.unsqueeze(0)).squeeze(0)
            h.copy_(0.20 * h_dec)

            g_raw = 2.5 * (params["U_d"] @ x_vec + params["b_d"])
            g_ctx = torch.sigmoid(g_raw)
            dg_ctx = 2.5 * g_ctx * (1.0 - g_ctx)
            z_dec = torch.cat((h_dec * (1.0 - g_ctx), h_dec * g_ctx), dim=0)

            if adam_t == 0 and blk == 0 and v == 0:
                z_ema.copy_(z_dec)
            else:
                z_ema.mul_(0.85).add_(z_dec, alpha=0.15)
            kn = adaptive_mean_relu_key(z_dec, z_ema)

            raw_slow = params["W_out"] @ z_dec + params["b_a"]
            slow_phys = V5_P2_SLOW_CAP * torch.tanh(raw_slow / V5_P2_SLOW_CAP)
            slow_p = torch.softmax(V5_P2_LOGIT_CAP * torch.tanh((V5_P2_GAIN * slow_phys) / V5_P2_LOGIT_CAP), dim=-1)

            fk = f_mat @ kn
            logits_phys = slow_phys + fk
            log_ord = logits_phys[inv_act]
            p_raw = torch.softmax(V5_P2_LOGIT_CAP * torch.tanh((gain_eff * log_ord) / V5_P2_LOGIT_CAP), dim=-1)
            p_log = (1.0 - eps_explore) * p_raw + (eps_explore / float(V5_P2_N_ACTIONS_A8))
            cdf = torch.cumsum(p_log, dim=-1)
            a_log = int((float(draws[v].item()) >= cdf[:-1]).sum().item())
            a_phys = int(inv_act[a_log].item())

            hit = a_log == int(tgt_all[v].item())
            hits += int(hit)
            r_ext = float(shuf_r[v].item()) if shuffled else (1.0 if hit else -0.35)

            p_slow_chosen = float(slow_p[a_phys].item())
            r_slow_exp = p_slow_chosen * 1.0 + (1.0 - p_slow_chosen) * (-0.35)
            neg_surp = max(0.0, r_slow_exp - r_ext)
            blk_surprise += neg_surp
            surprise_ema = 0.86 * surprise_ema + 0.14 * neg_surp

            adv = r_ext - r_base
            r_base = 0.92 * r_base + 0.08 * r_ext
            r_prev = r_ext

            onehot_phys = torch.zeros_like(slow_p)
            onehot_phys[a_phys] = 1.0
            delta_m = adv * (onehot_phys - slow_p)
            delta_m = delta_m - delta_m.mean()
            sat = torch.clamp(2.4 - torch.sign(delta_m) * raw_slow, min=0.0, max=2.4) / 2.4
            m_step = delta_m * sat

            g_wout.add_(-torch.outer(m_step, z_dec))
            g_ba.add_(-m_step)

            e_z = params["B_eff"] @ m_step
            e_z0, e_z1 = e_z[:V4_H_DIM], e_z[V4_H_DIM:]
            e_h = (e_z0 * (1.0 - g_ctx) + e_z1 * g_ctx) * (1.0 - h_dec * h_dec)
            e_d = (e_z1 - e_z0) * h_dec * dg_ctx

            g_uh.add_(-torch.outer(e_h, x_vec))
            g_bh.add_(-e_h)
            g_ud.add_(-torch.outer(e_d, x_vec))
            g_bd.add_(-0.10 * e_d)

            eh_blk = e_h.reshape(V4_N_BLOCKS, V4_BLOCK_SIZE, 1)
            hm_blk = h_mid.reshape(V4_N_BLOCKS, 1, V4_BLOCK_SIZE)
            g_wloc.add_(-0.35 * torch.bmm(eh_blk, hm_blk))
            g_wcross.add_(-0.35 * e_h.unsqueeze(1) * h_mid[params["idx_cross"]])

            r_fast = (r_ext - 0.90 * neg_surp) if (use_surprise and has_consolidated_prior) else r_ext
            tgt_f = torch.zeros_like(slow_p)
            tgt_f[a_phys] = r_fast
            tgt_f = tgt_f - (r_fast / float(V5_P2_N_ACTIONS_A8))
            g_f = (0.68 + 0.35 * surp_level) * abs(r_fast) / max(1.0, float((kn * kn).sum().item()))
            f_mat.mul_(0.94).add_(torch.outer(2.2 * tgt_f - fk, kn), alpha=min(1.15, g_f)).clamp_(-3.0, 3.0)

            if hit:
                xh_hit.append(x_vec)
                hh_hit.append(h_dec)
                zh_hit.append(z_dec)

        acc_blk = float(hits) / float(visits)
        block_accs.append(acc_blk)
        roll_acc.append(acc_blk)
        if (not reached_70) and len(roll_acc) >= 3 and float(np.mean(roll_acc[-3:])) >= 0.70:
            reached_70 = True
            ep_to_70 = float((blk + 1) * visits)

        mean_surp = blk_surprise / float(visits)
        surp_boost = (1.0 + 2.6 * min(1.0, surprise_ema / 0.25)) if (use_surprise and has_consolidated_prior) else 1.0
        if use_surprise and has_consolidated_prior and mean_surp > 0.20:
            v_buf["U_d"].mul_(0.82)
            v_buf["W_out"][:, V4_H_DIM:].mul_(0.82)

        inv_v = 1.0 / float(visits)
        grads = {
            "W_loc": g_wloc * inv_v,
            "W_cross": g_wcross * inv_v,
            "U_h": g_uh * inv_v,
            "b_h": g_bh * inv_v,
            "U_d": g_ud * inv_v,
            "b_d": g_bd * inv_v,
            "W_out": g_wout * inv_v,
            "b_a": g_ba * inv_v,
        }

        adam_t += 1
        _apply_pou_adam_step(
            grads,
            params,
            m_buf,
            v_buf,
            projectors,
            adam_t=adam_t,
            use_orth=use_orth,
            has_consolidated_prior=has_consolidated_prior,
            surp_boost=surp_boost,
        )
        mirror_probe_v6(params, mirror_rng, n_sweeps=4)

        if use_orth and (not shuffled) and acc_blk >= 0.55 and len(xh_hit) > 0:
            has_consolidated_prior = True
            xm = torch.stack(xh_hit, dim=0)
            hm = torch.stack(hh_hit, dim=0)
            zm = torch.stack(zh_hit, dim=0)
            z_aug = torch.cat((zm, torch.ones((zm.shape[0], 1), device=dev, dtype=params["U_h"].dtype)), dim=1)
            k_inv = 1.0 / float(len(xh_hit))
            cov_x = _safe_cap_eigs(0.998 * cov_x + 0.025 * (xm.t() @ xm) * k_inv, 2.5)
            cov_h = _safe_cap_eigs(0.998 * cov_h + 0.022 * (hm.t() @ hm) * k_inv, 2.5)
            cov_z = _safe_cap_eigs(0.998 * cov_z + 0.030 * (z_aug.t() @ z_aug) * k_inv, 3.0)
            projectors = _make_pou_projectors(cov_x, cov_h, cov_z, params["idx_cross"])

    early_acc = float(np.mean(block_accs[:12])) if block_accs else 0.0
    return {
        "early_acc": early_acc,
        "ep_to_70": ep_to_70,
        "adam_t": adam_t,
        "r_base": r_base,
        "r_prev": r_prev,
        "surprise_ema": surprise_ema,
        "has_consolidated_prior": has_consolidated_prior,
        "cov_x": cov_x,
        "cov_h": cov_h,
        "cov_z": cov_z,
        "projectors": projectors,
    }


@torch.no_grad()
def _eval_pou_regime(
    world: TransferA8World,
    params: dict[str, torch.Tensor],
    regime: str,
    eval_rng: torch.Generator,
    *,
    unique_only: bool = False,
    n_visits: int = 256,
    use_fast: bool = True,
) -> float:
    dev = params["U_h"].device
    pp = world.port_perm
    ap = world.action_perm
    inv_act = torch.argsort(ap)
    p23_phys = int((pp == (V5_P2_PORTS_A8 - 1)).nonzero(as_tuple=True)[0][0].item())

    batch = world.sample_batch(regime, n_visits, eval_rng, unique_only=unique_only, shuffled=False)
    x_phys_all = batch["x_raw"][:, pp]
    tgt_all = batch["tgt"]
    draws = batch["draws"]

    f_mat = torch.zeros((V5_P2_N_ACTIONS_A8, V4_H_DIM * 2), device=dev, dtype=params["U_h"].dtype)
    h = torch.zeros((V4_H_DIM,), device=dev, dtype=params["U_h"].dtype)
    z_ema = torch.zeros((V4_H_DIM * 2,), device=dev, dtype=params["U_h"].dtype)
    r_prev = 0.0
    hits = 0

    for v in range(n_visits):
        x_vec = x_phys_all[v].clone()
        x_vec[p23_phys] = r_prev

        ux = params["U_h"] @ x_vec
        h_mid = _step_modular_rec_batch(params, h.unsqueeze(0), ux.unsqueeze(0)).squeeze(0)
        h_dec = _step_modular_rec_batch(params, h_mid.unsqueeze(0), ux.unsqueeze(0)).squeeze(0)
        h.copy_(0.20 * h_dec)

        g_ctx = torch.sigmoid(2.5 * (params["U_d"] @ x_vec + params["b_d"]))
        z_dec = torch.cat((h_dec * (1.0 - g_ctx), h_dec * g_ctx), dim=0)
        if v == 0:
            z_ema.copy_(z_dec)
        else:
            z_ema.mul_(0.85).add_(z_dec, alpha=0.15)
        kn = adaptive_mean_relu_key(z_dec, z_ema)

        slow_phys = V5_P2_SLOW_CAP * torch.tanh((params["W_out"] @ z_dec + params["b_a"]) / V5_P2_SLOW_CAP)
        fk = (f_mat @ kn) if use_fast else torch.zeros_like(slow_phys)

        log_ord = (slow_phys + fk)[inv_act]
        p_log = torch.softmax(V5_P2_LOGIT_CAP * torch.tanh((V5_P2_GAIN * log_ord) / V5_P2_LOGIT_CAP), dim=-1)
        cdf = torch.cumsum(p_log, dim=-1)
        a_log = int((float(draws[v].item()) >= cdf[:-1]).sum().item())
        a_phys = int(inv_act[a_log].item())

        hit = a_log == int(tgt_all[v].item())
        hits += int(hit)
        r_prev = 1.0 if hit else -0.35

        if use_fast:
            tgt_f = torch.zeros_like(p_log)
            tgt_f[a_phys] = r_prev
            tgt_f = tgt_f - (r_prev / float(V5_P2_N_ACTIONS_A8))
            g_f = 0.65 * abs(r_prev) / max(1.0, float((kn * kn).sum().item()))
            f_mat.mul_(0.94).add_(torch.outer(2.0 * tgt_f - fk, kn), alpha=g_f).clamp_(-2.5, 2.5)

    return float(hits) / float(n_visits)


def run_v6_a8_arm(
    arm: str,
    seed: int,
    *,
    variant: str = "standard",
    era_blocks: int = V5_P2_BLOCKS_A8,
    device_choice: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Run one `P=24, A=8` selective-unlocking arm or V5 baseline on `TransferA8World`."""
    if arm not in V6_A8_ARMS:
        raise ValueError(f"Unknown V6 A8 arm {arm!r}")
    if arm == "v5_a8_mirror_related":
        return run_v5_p2_a8_arm("v5_a8_mirror_related", seed, variant=variant, era_blocks=era_blocks, device_choice=device_choice)

    t0 = time.perf_counter()
    dev = torch.device("cuda" if (device_choice == "cuda" and torch.cuda.is_available()) else "cpu")

    dual_perm = arm == "pou_dual_perm"
    use_prior = arm != "pou_cold"
    e0_regime = "e0_unrelated" if arm == "pou_unrelated" else "e0_related"
    use_surprise = arm != "pou_no_surprise"
    use_orth = arm != "pou_no_orth"
    shuffled = arm == "pou_shuffled_reward"

    world = TransferA8World(
        variant=variant,
        seed=8100 + int(seed),
        permute_ports=dual_perm,
        permute_actions=dual_perm,
        device=dev,
    )
    params = init_v6_pou_a8(seed, ports=V5_P2_PORTS_A8, action_dim=V5_P2_N_ACTIONS_A8, device=dev, dtype=dtype)
    mirror_rng = torch.Generator(device=dev).manual_seed(46000 + int(seed))
    mirror_probe_v6(params, mirror_rng, n_sweeps=32)

    if dual_perm:
        params = permute_v6_pou_params(params, port_perm=world.port_perm, action_perm=world.action_perm)

    m_buf = {k: torch.zeros_like(params[k]) for k in _TRAINABLE_KEYS}
    v_buf = {k: torch.zeros_like(params[k]) for k in _TRAINABLE_KEYS}
    h = torch.zeros((V4_H_DIM,), device=dev, dtype=dtype)
    z_ema = torch.zeros((V4_H_DIM * 2,), device=dev, dtype=dtype)
    f_mat = torch.zeros((V5_P2_N_ACTIONS_A8, V4_H_DIM * 2), device=dev, dtype=dtype)
    cov_x = torch.zeros((V5_P2_PORTS_A8, V5_P2_PORTS_A8), device=dev, dtype=dtype)
    cov_h = torch.zeros((V4_H_DIM, V4_H_DIM), device=dev, dtype=dtype)
    cov_z = torch.zeros((V4_H_DIM * 2 + 1, V4_H_DIM * 2 + 1), device=dev, dtype=dtype)
    projectors = _make_pou_projectors(cov_x, cov_h, cov_z, params["idx_cross"])

    life_rng = torch.Generator(device=dev).manual_seed(36000 + int(seed))
    eval_rng = torch.Generator(device=dev).manual_seed(76000 + int(seed))

    adam_t = 0
    r_base = 0.0
    r_prev = 0.0
    surprise_ema = 0.0
    has_consolidated_prior = False
    visits_executed = 0

    if use_prior:
        st0 = _run_pou_phase(
            world, params, h, z_ema, f_mat, m_buf, v_buf, cov_x, cov_h, cov_z, projectors,
            regime=e0_regime, n_blocks=era_blocks, visits=V5_P2_VISITS_A8,
            life_rng=life_rng, mirror_rng=mirror_rng,
            adam_t=adam_t, r_base=r_base, r_prev=r_prev, surprise_ema=surprise_ema,
            has_consolidated_prior=has_consolidated_prior,
            use_surprise=use_surprise, use_orth=use_orth, shuffled=shuffled,
        )
        visits_executed += era_blocks * V5_P2_VISITS_A8
        adam_t = int(st0["adam_t"])
        r_base = float(st0["r_base"])
        r_prev = float(st0["r_prev"])
        surprise_ema = float(st0["surprise_ema"])
        has_consolidated_prior = bool(st0["has_consolidated_prior"])
        cov_x, cov_h, cov_z = st0["cov_x"], st0["cov_h"], st0["cov_z"]
        projectors = st0["projectors"]

    st1 = _run_pou_phase(
        world, params, h, z_ema, f_mat, m_buf, v_buf, cov_x, cov_h, cov_z, projectors,
        regime="e1_target", n_blocks=era_blocks, visits=V5_P2_VISITS_A8,
        life_rng=life_rng, mirror_rng=mirror_rng,
        adam_t=adam_t, r_base=r_base, r_prev=r_prev, surprise_ema=surprise_ema,
        has_consolidated_prior=has_consolidated_prior,
        use_surprise=use_surprise, use_orth=use_orth, shuffled=shuffled,
    )
    visits_executed += era_blocks * V5_P2_VISITS_A8
    cov_h = st1["cov_h"]

    eval_n = 256
    era1_final_acc = _eval_pou_regime(world, params, "e1_target", eval_rng, unique_only=False, n_visits=eval_n, use_fast=True)
    zf_era1_acc = _eval_pou_regime(world, params, "e1_target", eval_rng, unique_only=False, n_visits=eval_n, use_fast=False)
    ret_era0_unique_acc = _eval_pou_regime(world, params, "e0_related", eval_rng, unique_only=True, n_visits=eval_n, use_fast=True)
    zf_era0_unique_acc = _eval_pou_regime(world, params, "e0_related", eval_rng, unique_only=True, n_visits=eval_n, use_fast=False)

    cos_wm_align = float(
        F.cosine_similarity(params["B_eff"].reshape(-1), params["W_out"].t().reshape(-1), dim=0).item()
    )
    post_life_cov_h = float(torch.trace(cov_h).item())

    return {
        "arm": arm,
        "variant": variant,
        "seed": int(seed),
        "param_count": count_v6_pou_params(params),
        "visits_executed": visits_executed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "era1_early_acc": round(float(st1["early_acc"]), 4),
        "era1_ep_to_70": round(float(st1["ep_to_70"]), 1),
        "era1_final_acc": round(float(era1_final_acc), 4),
        "ret_era0_unique_acc": round(float(ret_era0_unique_acc), 4),
        "zF_era1_acc": round(float(zf_era1_acc), 4),
        "zF_era0_unique_acc": round(float(zf_era0_unique_acc), 4),
        "cos_wm_align": round(cos_wm_align, 4),
        "post_life_cov_h": round(post_life_cov_h, 4),
    }


def _summarize_a8_variant(runs: list[dict[str, Any]], *, baseline_arm: str = "pou_related") -> dict[str, Any]:
    """Summarize one `TransferA8World` variant under `continual-stats-v1` (lower-is-better `era1_ep_to_70`)."""
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)

    summary_ci95: dict[str, dict[str, Any]] = {}
    for arm, rows in by_arm.items():
        n = len(rows)
        arm_stats: dict[str, Any] = {"n": n, "param_count": int(rows[0]["param_count"])}
        for m in V6_A8_METRICS:
            vals = np.asarray([float(r[m]) for r in rows], dtype=np.float64)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
            ci_h = float(2.093024 * std / math.sqrt(n)) if n == 20 else (float(2.776445 * std / math.sqrt(n)) if n == 5 else (float(1.96 * std / math.sqrt(n)) if n > 1 else 0.0))
            b_lo, b_hi = bootstrap_ci95(vals)
            arm_stats[m] = {
                "mean": round(mean, 4),
                "std": round(std, 4),
                "ci95_half": round(ci_h, 4),
                "boot_ci95_low": round(b_lo, 4),
                "boot_ci95_high": round(b_hi, 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            }
        summary_ci95[arm] = arm_stats

    paired_vs_baseline: dict[str, dict[str, Any]] = {}
    raw_primary: dict[str, float] = {}
    raw_matrix: dict[tuple[str, str], float] = {}

    if baseline_arm in by_arm:
        base_by_seed = {int(r["seed"]): r for r in by_arm[baseline_arm]}
        for arm, rows in by_arm.items():
            if arm == baseline_arm:
                continue
            by_seed = {int(r["seed"]): r for r in rows}
            shared = sorted(set(base_by_seed) & set(by_seed))
            if not shared:
                continue
            pair_entry: dict[str, Any] = {"m": len(shared), "baseline": baseline_arm}
            for m in V6_A8_METRICS:
                diffs = np.asarray([float(by_seed[s][m]) - float(base_by_seed[s][m]) for s in shared], dtype=np.float64)
                b_lo, b_hi = bootstrap_ci95(diffs)
                pval = exact_paired_sign_perm_pvalue(diffs)
                raw_matrix[(arm, m)] = pval
                if m == V6_A8_PRIMARY_METRIC:
                    raw_primary[arm] = pval
                pair_entry[m] = {
                    "diff_mean": round(float(np.mean(diffs)), 4),
                    "boot_diff_ci95_low": round(b_lo, 4),
                    "boot_diff_ci95_high": round(b_hi, 4),
                    "cohens_dz": round(paired_cohens_dz(diffs), 4),
                    "p_exact": round(pval, 6),
                }
            paired_vs_baseline[arm] = pair_entry

        holm = holm_bonferroni_adjust(raw_primary)
        bh = benjamini_hochberg_adjust(raw_matrix)
        for arm, pair_entry in paired_vs_baseline.items():
            if V6_A8_PRIMARY_METRIC in pair_entry and arm in holm:
                pair_entry[V6_A8_PRIMARY_METRIC]["p_holm_primary"] = round(holm[arm], 6)
            for m in V6_A8_METRICS:
                if (arm, m) in bh:
                    pair_entry[m]["q_bh_track"] = round(bh[(arm, m)], 6)

    # Anti-spin checks with lower_is_better primary mastery (`era1_ep_to_70`)
    ablation_beats_primary: list[str] = []
    if baseline_arm in summary_ci95:
        base_ep = float(summary_ci95[baseline_arm][V6_A8_PRIMARY_METRIC]["mean"])
        for arm in ("pou_no_surprise", "pou_no_orth", "pou_cold", "pou_unrelated"):
            if arm in paired_vs_baseline and V6_A8_PRIMARY_METRIC in paired_vs_baseline[arm]:
                arm_ep = float(summary_ci95[arm][V6_A8_PRIMARY_METRIC]["mean"])
                p_holm = float(paired_vs_baseline[arm][V6_A8_PRIMARY_METRIC].get("p_holm_primary", 1.0))
                if arm_ep < base_ep and p_holm < 0.05:
                    ablation_beats_primary.append(arm)

    plasticity_stability_tradeoff = False
    if "pou_no_orth" in paired_vs_baseline:
        no_orth = paired_vs_baseline["pou_no_orth"]
        if (
            no_orth["era1_ep_to_70"]["diff_mean"] < 0.0
            and no_orth["era1_ep_to_70"]["p_exact"] < 0.05
            and no_orth["ret_era0_unique_acc"]["diff_mean"] < 0.0
        ):
            plasticity_stability_tradeoff = True

    def _beats(ctrl: str) -> bool:
        return (
            ctrl in paired_vs_baseline
            and float(summary_ci95[baseline_arm][V6_A8_PRIMARY_METRIC]["mean"]) < float(summary_ci95[ctrl][V6_A8_PRIMARY_METRIC]["mean"])
            and float(paired_vs_baseline[ctrl][V6_A8_PRIMARY_METRIC].get("p_holm_primary", 1.0)) < 0.05
        )

    return {
        "protocol_version": "continual-stats-v1",
        "primary_metric": V6_A8_PRIMARY_METRIC,
        "lower_is_better": True,
        "summary_ci95": summary_ci95,
        "paired_vs_baseline": paired_vs_baseline,
        "audit_flags": {
            "ablation_beats_primary": sorted(ablation_beats_primary),
            "plasticity_stability_tradeoff": plasticity_stability_tradeoff,
            "positive_transfer_vs_cold_holm": _beats("pou_cold"),
            "positive_transfer_vs_unrelated_holm": _beats("pou_unrelated"),
            "beats_v5_mirror_related_holm": _beats("v5_a8_mirror_related"),
        },
    }


def summarize_v6_a8_runs(runs: list[dict[str, Any]], *, baseline_arm: str = "pou_related") -> dict[str, Any]:
    """Summarize all variants in `TransferA8World` runs."""
    by_var: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_var.setdefault(str(r["variant"]), []).append(r)
    return {var: _summarize_a8_variant(rows, baseline_arm=baseline_arm) for var, rows in by_var.items()}


def _worker_init() -> None:
    torch.set_num_threads(1)


def _worker_run(task: tuple[str, str, int, int, str]) -> dict[str, Any]:
    variant, arm, seed, era_blocks, device_choice = task
    return run_v6_a8_arm(arm, seed, variant=variant, era_blocks=era_blocks, device_choice=device_choice)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run V6 selective branch unlocking on `TransferA8World` (`n=20` held-out seeds).")
    p.add_argument("--variants", default="standard,holdout")
    p.add_argument("--arms", default=",".join(V6_A8_ARMS))
    p.add_argument("--seeds", default=",".join(str(s) for s in V6_A8_EVAL_SEEDS))
    p.add_argument("--era-blocks", type=int, default=V5_P2_BLOCKS_A8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", default="")
    args = p.parse_args(argv)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.output and (set(V6_A8_DEV_SEEDS) & set(seeds)):
        raise ValueError("Cannot mix dev seeds into formal output evaluation")

    tasks = [(v, a, s, int(args.era_blocks), str(args.device)) for v in variants for a in arms for s in seeds]
    runs: list[dict[str, Any]] = []
    if int(args.workers) > 1 and args.device == "cpu":
        with ProcessPoolExecutor(max_workers=int(args.workers), initializer=_worker_init) as ex:
            for r in ex.map(_worker_run, tasks):
                runs.append(r)
                print(
                    f"[{r['variant']:8s} {r['arm']:20s} s={r['seed']}] ep70={r['era1_ep_to_70']:6.1f} "
                    f"early={r['era1_early_acc']:.4f} e1_fin={r['era1_final_acc']:.4f} "
                    f"ret_u={r['ret_era0_unique_acc']:.4f} zF_u={r['zF_era0_unique_acc']:.4f} ({r['elapsed_s']:.2f}s)",
                    flush=True,
                )
    else:
        for t in tasks:
            r = _worker_run(t)
            runs.append(r)
            print(
                f"[{r['variant']:8s} {r['arm']:20s} s={r['seed']}] ep70={r['era1_ep_to_70']:6.1f} "
                f"early={r['era1_early_acc']:.4f} e1_fin={r['era1_final_acc']:.4f} "
                f"ret_u={r['ret_era0_unique_acc']:.4f} zF_u={r['zF_era0_unique_acc']:.4f} ({r['elapsed_s']:.2f}s)",
                flush=True,
            )

    var_rank = {v: i for i, v in enumerate(variants)}
    arm_rank = {a: i for i, a in enumerate(arms)}
    seed_rank = {s: i for i, s in enumerate(seeds)}
    runs.sort(key=lambda r: (var_rank[r["variant"]], arm_rank[r["arm"]], seed_rank[int(r["seed"])]))

    payload = {
        "protocol_version": "continual-stats-v1",
        "experiment": "self-evolving-v6-selective-unlock",
        "dev_seeds": list(V6_A8_DEV_SEEDS),
        "eval_seeds": seeds,
        "summary": summarize_v6_a8_runs(runs),
        "runs": runs,
    }
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
