"""Pillar V5-2 (`self-evolving-v5`): Local Akrout et al. (2019) weight mirroring for A=8 transfer & 2D O(2) control.

Directly tests `agi.md`'s open transfer/retention criterion using one modular `N=64 (4x16)`
organism equipped with purely local backprop-free Akrout et al. (2019) weight mirroring (`B_eff`),
plus orthogonal subspace consolidation (`cov_x / cov_h`) and fast-weight working memory:
1. Sub-suite `v5_p2_a8` (`P=24, A=8`): compares relevant shared-manifold prior experience against
   an EQUAL-EXPERIENCE (`1,600` Era-0 visits) orthogonal unrelated prior and cold-start controls
   on learning speed, final mastery, and backward retention of Era-0 unique rules without replay.
2. Sub-suite `v5_p2_cont2d` (`P=20, 2D S^1`): continuous 2D motor control across 4 unlabeled eras
   (base, rotation, 180-deg opposition, delayed vector composition) verified under exact
   simultaneous 20-port permutation and continuous O(2) orthogonal matrix equivariance.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .self_evolving_online import compute_ci95_and_paired_stats
from .v4_core import (
    V4_BLOCK_SIZE,
    V4_D_CROSS,
    V4_H_DIM,
    V4_N_BLOCKS,
    _cap_sym_eigs,
    adaptive_mean_relu_key,
    compute_v4_orth_projectors,
)

V5_P2_N_ACTIONS_A8 = 8
V5_P2_P_EXT_A8 = 22
V5_P2_PORTS_A8 = 24
V5_P2_BLOCKS_A8 = 80
V5_P2_VISITS_A8 = 20

V5_P2_PORTS_2D = 20
V5_P2_P_EXT_2D = 18
V5_P2_BLOCKS_2D = (36, 36, 36, 40)
V5_P2_VISITS_2D = 20

V5_P2_SLOW_CAP = 2.2
V5_P2_GAIN = 2.4
V5_P2_LOGIT_CAP = 6.0
V5_P2_ETA_WM = 0.25
V5_P2_WM_NOISE_STD = 0.25
V5_P2_DECAY_GAMMA = 0.996

V5_P2_A8_ARMS = (
    "v5_a8_mirror_related",
    "v5_a8_mirror_unrelated_prior",
    "v5_a8_mirror_cold",
    "v5_a8_reinforce_only",
    "v5_a8_random_dfa",
    "v5_a8_no_orth",
    "v5_a8_dual_perm",
    "v5_a8_shuffled_reward",
)

V5_P2_2D_ARMS = (
    "v5_2d_mirror_orth",
    "v5_2d_no_mirror",
    "v5_2d_no_fast",
    "v5_2d_no_orth",
    "v5_2d_dual_o2_perm",
    "v5_2d_shuffled_reward",
)

V5_P2_A8_METRICS = (
    "era1_early_acc",
    "era1_ep_to_70",
    "era1_final_acc",
    "ret_era0_unique_acc",
    "zF_era1_acc",
    "zF_era0_unique_acc",
    "cos_wm_align",
    "post_life_cov_h",
)

V5_P2_2D_METRICS = (
    "ret_all4_cos",
    "ret_e0_base_cos",
    "ret_e1_rot_cos",
    "ret_e2_opp_cos",
    "ret_e3_delay_cos",
    "adapt16_all4_cos",
    "adapt16_e3_delay_cos",
    "zh_e3_delay_cos",
    "cos_wm_align",
    "post_life_cov_h",
)


def init_p2_organism(
    seed: int,
    *,
    ports: int,
    action_dim: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Initialize modular `4x16` organism for arbitrary `ports` and `action_dim` (`8` or `2`)."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    w_loc = torch.empty((V4_N_BLOCKS, V4_BLOCK_SIZE, V4_BLOCK_SIZE), device=dev, dtype=dtype)
    for b in range(V4_N_BLOCKS):
        q, _ = torch.linalg.qr(torch.randn((V4_BLOCK_SIZE, V4_BLOCK_SIZE), generator=gen, dtype=dtype))
        w_loc[b] = 0.34 * q.to(dev)

    idx_rows = []
    for n_idx in range(V4_H_DIM):
        mb = n_idx // V4_BLOCK_SIZE
        cands = [j for j in range(V4_H_DIM) if (j // V4_BLOCK_SIZE) != mb]
        perm = torch.randperm(len(cands), generator=gen)[:V4_D_CROSS]
        idx_rows.append(torch.tensor([cands[int(i)] for i in perm], dtype=torch.long))
    idx_cross = torch.stack(idx_rows, dim=0).to(dev)
    w_cross = (torch.randn((V4_H_DIM, V4_D_CROSS), generator=gen, dtype=dtype) / math.sqrt(float(V4_D_CROSS)) * 0.22).to(dev)

    q_u, _ = torch.linalg.qr(torch.randn((V4_H_DIM, max(V4_H_DIM, ports)), generator=gen, dtype=dtype))
    u_h = (0.42 * q_u[:, :ports]).to(dev)
    b_h = torch.zeros((V4_H_DIM,), device=dev, dtype=dtype)
    w_ah = (torch.randn((action_dim, V4_H_DIM), generator=gen, dtype=dtype) * 0.04).to(dev)
    b_a = torch.zeros((action_dim,), device=dev, dtype=dtype)
    tau_h = torch.linspace(0.45, 0.78, V4_H_DIM, dtype=dtype).to(dev)

    # Local feedback matrix B_eff: initialized zero when using weight-mirroring (learned solely from
    # black-box forward diffs), or random Gaussian for `random_dfa` ablation.
    b_eff = torch.zeros((V4_H_DIM, action_dim), device=dev, dtype=dtype)
    return {
        "W_loc": w_loc,
        "W_cross": w_cross,
        "idx_cross": idx_cross,
        "U_h": u_h,
        "b_h": b_h,
        "W_ah": w_ah,
        "b_a": b_a,
        "tau_h": tau_h,
        "B_eff": b_eff,
    }


def permute_p2_params(
    params: dict[str, torch.Tensor],
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    action_o2: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Permute sensory ports and either permute discrete actions or rotate/reflect 2D O(2) outputs."""
    out = {k: v.clone() for k, v in params.items()}
    dev = out["U_h"].device
    dt = out["W_ah"].dtype
    if port_perm is not None:
        pp = port_perm.to(device=dev, dtype=torch.long)
        out["U_h"] = out["U_h"][:, pp]
    if action_perm is not None:
        ap = action_perm.to(device=dev, dtype=torch.long)
        out["W_ah"] = out["W_ah"][ap]
        out["b_a"] = out["b_a"][ap]
        out["B_eff"] = out["B_eff"][:, ap]
    if action_o2 is not None:
        q2 = action_o2.to(device=dev, dtype=dt)
        out["W_ah"] = q2 @ out["W_ah"]
        out["b_a"] = q2 @ out["b_a"]
        out["B_eff"] = out["B_eff"] @ q2.t()
    return out


def count_p2_params(params: dict[str, torch.Tensor]) -> int:
    """Count total trainable parameters (excluding fixed topology `idx_cross` & `tau_h`)."""
    keys = ("W_loc", "W_cross", "U_h", "b_h", "W_ah", "b_a", "B_eff")
    return sum(int(params[k].numel()) for k in keys if k in params)


@torch.no_grad()
def local_weight_mirror_update(
    params: dict[str, torch.Tensor],
    mirror_rng: torch.Generator,
    *,
    n_sweeps: int = 8,
    sigma: float = V5_P2_WM_NOISE_STD,
    eta_wm: float = V5_P2_ETA_WM,
    forward_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> None:
    """Backprop-free Akrout et al. (2019) weight-mirroring feedback alignment from forward output differences only.

    Samples zero-mean endogenous hidden probes `xi_h`, evaluates ONLY forward motor outputs
    `y(xi_h) - y(0)` without touching `W_ah.T` or autograd, and applies anti-decaying
    Hebbian outer correlation to `B_eff (H, A)`.
    """
    dev = params["W_ah"].device
    dt = params["W_ah"].dtype
    h_zero = torch.zeros((1, V4_H_DIM), device=dev, dtype=dt)

    def _default_forward(h_mat: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(h_mat, params["W_ah"], params["b_a"])

    probe_fn = _default_forward if forward_fn is None else forward_fn
    y_base = probe_fn(h_zero)
    rng_dev = mirror_rng.device
    for _ in range(int(n_sweeps)):
        xi_h = torch.randn((16, V4_H_DIM), device=rng_dev, generator=mirror_rng, dtype=dt).to(dev) * float(sigma)
        zeta_a = probe_fn(xi_h) - y_base
        corr = (xi_h.transpose(0, 1) @ zeta_a) / (float(sigma) * float(sigma) * float(xi_h.shape[0]))
        params["B_eff"].mul_(1.0 - float(eta_wm)).add_(corr, alpha=float(eta_wm))


def init_p2_adam(params: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    keys = ("W_loc", "W_cross", "U_h", "b_h", "W_ah", "b_a")
    m = {k: torch.zeros_like(params[k]) for k in keys}
    v = {k: torch.zeros_like(params[k]) for k in keys}
    return m, v


def _apply_p2_orth_adam(
    grads: dict[str, torch.Tensor],
    params: dict[str, torch.Tensor],
    m_buf: dict[str, torch.Tensor],
    v_buf: dict[str, torch.Tensor],
    projectors: dict[str, torch.Tensor],
    *,
    adam_t: int,
    use_orth: bool,
    lr_hid: float,
    lr_act: float,
) -> None:
    bc1 = 1.0 - 0.9 ** adam_t
    bc2 = 1.0 - 0.999 ** adam_t

    def _adam_step(key: str, raw_g: torch.Tensor, lr: float, proj_fn) -> None:
        g = proj_fn(raw_g) if use_orth else raw_g
        m_buf[key].mul_(0.9).add_(g, alpha=0.1)
        v_buf[key].mul_(0.999).addcmul_(g, g, value=0.001)
        delta = (m_buf[key] / bc1) / ((v_buf[key] / bc2).sqrt() + 1e-8)
        if use_orth:
            delta = proj_fn(delta)
        params[key].add_(-lr * delta)

    p_x = projectors["p_x"]
    p_loc = projectors["p_loc"]
    p_cross = projectors["p_cross"]
    p_read = projectors["p_readout"]

    def _proj_ux_bh(t_in: torch.Tensor, pair: bool = False):
        if pair:
            gw, gb = t_in
            aug = torch.cat([gw @ p_x, gb.unsqueeze(1)], dim=1)
            return aug[:, :-1], aug[:, -1]
        return t_in @ p_x

    # Pre + post projection on U_h via p_x
    g_uh = grads["U_h"]
    if use_orth:
        g_uh = g_uh @ p_x
    m_buf["U_h"].mul_(0.9).add_(g_uh, alpha=0.1)
    v_buf["U_h"].mul_(0.999).addcmul_(g_uh, g_uh, value=0.001)
    d_uh = (m_buf["U_h"] / bc1) / ((v_buf["U_h"] / bc2).sqrt() + 1e-8)
    if use_orth:
        d_uh = d_uh @ p_x
    params["U_h"].add_(-lr_hid * d_uh)

    # b_h plain Adam (protected jointly via p_loc / p_readout on bias cols)
    g_bh = grads["b_h"]
    m_buf["b_h"].mul_(0.9).add_(g_bh, alpha=0.1)
    v_buf["b_h"].mul_(0.999).addcmul_(g_bh, g_bh, value=0.001)
    d_bh = (m_buf["b_h"] / bc1) / ((v_buf["b_h"] / bc2).sqrt() + 1e-8)
    params["b_h"].add_(-lr_hid * d_bh)

    # W_loc projected inside affine block space (p_loc[:, :16, :16])
    p_loc_w = p_loc[:, :V4_BLOCK_SIZE, :V4_BLOCK_SIZE]
    _adam_step("W_loc", grads["W_loc"], lr_hid, lambda g: torch.bmm(g, p_loc_w))

    # W_cross projected via p_cross
    _adam_step("W_cross", grads["W_cross"], lr_hid, lambda g: torch.bmm(g.unsqueeze(1), p_cross).squeeze(1))

    # W_ah & b_a projected jointly via p_readout.
    # For 2D O(2) motor control (action_dim == 2), use isotropic norm-squared Adam denominators
    # and radial norm bounds across the 2D vector axis so arbitrary O(2) rotations remain exact.
    g_wah, g_ba = grads["W_ah"], grads["b_a"]
    o2_motor = int(params["W_ah"].shape[0]) == 2
    if use_orth:
        g_aug = torch.cat([g_wah, g_ba.unsqueeze(1)], dim=1) @ p_read
        g_wah, g_ba = g_aug[:, :-1], g_aug[:, -1]
    g_wah_sq = g_wah.pow(2).mean(dim=0, keepdim=True).expand_as(g_wah) if o2_motor else (g_wah * g_wah)
    g_ba_sq = g_ba.pow(2).mean().expand_as(g_ba) if o2_motor else (g_ba * g_ba)
    m_buf["W_ah"].mul_(0.9).add_(g_wah, alpha=0.1)
    v_buf["W_ah"].mul_(0.999).add_(g_wah_sq, alpha=0.001)
    m_buf["b_a"].mul_(0.9).add_(g_ba, alpha=0.1)
    v_buf["b_a"].mul_(0.999).add_(g_ba_sq, alpha=0.001)
    d_wah = (m_buf["W_ah"] / bc1) / ((v_buf["W_ah"] / bc2).sqrt() + 1e-8)
    d_ba = (m_buf["b_a"] / bc1) / ((v_buf["b_a"] / bc2).sqrt() + 1e-8)
    if use_orth:
        d_aug = torch.cat([d_wah, d_ba.unsqueeze(1)], dim=1) @ p_read
        d_wah, d_ba = d_aug[:, :-1], d_aug[:, -1]
    params["W_ah"].add_(-lr_act * d_wah)
    params["b_a"].add_(-lr_act * d_ba)

    # Keep weights well-scaled without breaking O(2) equivariance on 2D motor outputs
    params["W_loc"].clamp_(-1.6, 1.6)
    params["W_cross"].clamp_(-1.6, 1.6)
    params["U_h"].clamp_(-2.5, 2.5)
    if o2_motor:
        params["W_ah"].div_(torch.clamp_min(params["W_ah"].norm(dim=0, keepdim=True) / 3.5, 1.0))
        b_scale = torch.clamp_min(params["b_a"].norm() / 3.0, 1.0)
        params["b_a"].div_(b_scale)
    else:
        params["W_ah"].clamp_(-3.5, 3.5)
        params["b_a"].clamp_(-3.0, 3.0)


def _acc_orth_covs(
    cov_x: torch.Tensor,
    cov_h: torch.Tensor,
    x_obs: torch.Tensor,
    h_obs: torch.Tensor,
    projectors: dict[str, torch.Tensor],
    idx_cross: torch.Tensor,
    *,
    decay_gamma: float,
    x_rate: float = 0.04,
    h_rate: float = 0.025,
    max_eig_x: float = 3.0,
    max_eig_h: float = 4.0,
    beta_x: float = 60.0,
    beta_h: float = 30.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    cov_x = cov_x * float(decay_gamma) + float(x_rate) * ((x_obs.t() @ x_obs) / float(max(1, x_obs.shape[0])))
    ones = torch.ones((h_obs.shape[0], 1), device=h_obs.device, dtype=h_obs.dtype)
    h_aug = torch.cat([h_obs, ones], dim=1)
    cov_h = cov_h * float(decay_gamma) + float(h_rate) * ((h_aug.t() @ h_aug) / float(max(1, h_obs.shape[0])))
    cov_x = _cap_sym_eigs(cov_x, max_eig_x)
    cov_h = _cap_sym_eigs(cov_h, max_eig_h)
    projs = compute_v4_orth_projectors(
        cov_x,
        cov_h,
        idx_cross,
        max_eig_x=max_eig_x,
        max_eig_h=max_eig_h,
        beta_x=beta_x,
        beta_h=beta_h,
    )
    return cov_x, cov_h, projs


# ==============================================================================
# Sub-suite 2A: A=8 Forward Transfer + Backward Unique-Rule Retention
# ==============================================================================


class TransferA8World:
    """`P=24, A=8` world measuring transfer vs equal-experience unrelated prior + unique retention."""

    def __init__(
        self,
        *,
        variant: str = "standard",
        seed: int = 4601,
        permute_ports: bool = False,
        permute_actions: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        if variant not in ("standard", "holdout"):
            raise ValueError(f"Unsupported variant {variant!r}")
        self.variant = str(variant)
        self.seed = int(seed)
        self.device = torch.device(device)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + (92929 if self.variant == "holdout" else 0))

        q_mat, _ = torch.linalg.qr(torch.randn((V5_P2_P_EXT_A8, V5_P2_P_EXT_A8), generator=gen, dtype=torch.float32))
        q_mat = q_mat.to(self.device)
        # Disjoint sensory subspaces:
        #   - u_shared (4, 22): shared nonlinear latent parity basis used by `related` prior AND target Era 1
        #   - u_ctx0 (22,), u_ctx1 (22,), u_ctx_uniq (22,): regime/context tags
        #   - u_unrel (4, 22), u_ctx_unrel (22,): orthogonal unrelated prior subspace
        #   - u_nuis (10, 22): high-variance nuisance distractor subspace requiring B_eff alignment to filter out
        self.u_shared = q_mat[0:4].contiguous()
        self.u_ctx0 = q_mat[4].contiguous()
        self.u_ctx1 = q_mat[5].contiguous()
        self.u_ctx_uniq = q_mat[6].contiguous()
        self.u_unrel = q_mat[7:11].contiguous()
        self.u_ctx_unrel = q_mat[11].contiguous()
        self.u_nuis = q_mat[12:22].contiguous()

        self.nuis_std = 0.75 if self.variant == "standard" else 0.88
        self.noise_std = 0.08 if self.variant == "standard" else 0.11

        # 8 parity corners on 4D latent space: (s0, s1, s2, s0*s1*s2)
        corners = (
            torch.tensor(
                [
                    [-1.0, -1.0, -1.0, -1.0],
                    [-1.0, -1.0, 1.0, 1.0],
                    [-1.0, 1.0, -1.0, 1.0],
                    [-1.0, 1.0, 1.0, -1.0],
                    [1.0, -1.0, -1.0, 1.0],
                    [1.0, -1.0, 1.0, -1.0],
                    [1.0, 1.0, -1.0, -1.0],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                device=self.device,
                dtype=torch.float32,
            )
            * 1.15
        )
        # Era 0 related stimuli (0..3 unique rules, 4..7 shared latent concepts)
        self.e0_rel_vecs = corners @ self.u_shared
        self.e0_rel_vecs[:4] += 1.85 * self.u_ctx_uniq.unsqueeze(0)
        self.e0_rel_vecs[4:] += 1.50 * self.u_ctx0.unsqueeze(0)

        # Equal-experience unrelated prior stimuli on completely orthogonal 4D subspace
        self.e0_unrel_vecs = (corners @ self.u_unrel) + 1.50 * self.u_ctx_unrel.unsqueeze(0)

        # Target Era 1 stimuli reuse the SAME 8 latent parity corners on u_shared with new tag u_ctx1
        self.e1_vecs = (corners @ self.u_shared) + 2.15 * self.u_ctx1.unsqueeze(0)

        if self.variant == "standard":
            self.tgt_e0_rel = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], device=self.device, dtype=torch.long)
            self.tgt_e0_unrel = torch.tensor([3, 6, 1, 4, 7, 0, 5, 2], device=self.device, dtype=torch.long)
            self.tgt_e1 = torch.tensor([2, 3, 0, 1, 4, 5, 6, 7], device=self.device, dtype=torch.long)
        else:
            self.tgt_e0_rel = torch.tensor([5, 2, 7, 0, 3, 6, 1, 4], device=self.device, dtype=torch.long)
            self.tgt_e0_unrel = torch.tensor([1, 4, 3, 7, 2, 0, 6, 5], device=self.device, dtype=torch.long)
            self.tgt_e1 = torch.tensor([7, 0, 5, 2, 3, 6, 1, 4], device=self.device, dtype=torch.long)

        perm_rng = torch.Generator(device="cpu").manual_seed(self.seed + 51515)
        self.port_perm = (
            torch.randperm(V5_P2_PORTS_A8, generator=perm_rng).to(self.device)
            if permute_ports
            else torch.arange(V5_P2_PORTS_A8, device=self.device, dtype=torch.long)
        )
        self.action_perm = (
            torch.randperm(V5_P2_N_ACTIONS_A8, generator=perm_rng).to(self.device)
            if permute_actions
            else torch.arange(V5_P2_N_ACTIONS_A8, device=self.device, dtype=torch.long)
        )

    def sample_batch(
        self,
        regime: str,
        visits: int,
        rng: torch.Generator,
        *,
        unique_only: bool = False,
        shuffled: bool = False,
    ) -> dict[str, torch.Tensor]:
        dev = self.device
        rng_dev = rng.device
        hi = 4 if (regime == "e0_related" and unique_only) else 8
        idx = torch.randint(0, hi, (visits,), device=rng_dev, generator=rng, dtype=torch.long).to(dev)
        z_nuis = torch.randn((visits, 10), device=rng_dev, generator=rng, dtype=torch.float32).to(dev) * self.nuis_std
        noise = (z_nuis @ self.u_nuis) + (
            torch.randn((visits, V5_P2_P_EXT_A8), device=rng_dev, generator=rng, dtype=torch.float32).to(dev) * self.noise_std
        )
        if regime == "e0_related":
            x_ext = self.e0_rel_vecs[idx] + noise
            tgt = self.tgt_e0_rel[idx]
        elif regime == "e0_unrelated":
            x_ext = self.e0_unrel_vecs[idx] + noise
            tgt = self.tgt_e0_unrel[idx]
        elif regime == "e1_target":
            x_ext = self.e1_vecs[idx] + noise
            tgt = self.tgt_e1[idx]
        else:
            raise ValueError(f"Unknown regime {regime!r}")

        x_full = torch.zeros((visits, V5_P2_PORTS_A8), device=dev, dtype=torch.float32)
        x_full[:, :V5_P2_P_EXT_A8] = x_ext
        x_full[:, 22] = 1.0
        shuf_r = (
            (2.0 * torch.randint(0, 2, (visits,), device=rng_dev, generator=rng, dtype=torch.long).to(dev).to(torch.float32) - 1.0)
            if shuffled
            else None
        )
        draws = torch.rand((visits,), device=rng_dev, generator=rng, dtype=torch.float32).to(dev)
        return {"x_raw": x_full, "tgt": tgt, "draws": draws, "shuf_r": shuf_r}


def _step_modular_rec_batch(params: dict[str, torch.Tensor], h: torch.Tensor, ux: torch.Tensor) -> torch.Tensor:
    lives = int(h.shape[0])
    hb = h.reshape(lives, V4_N_BLOCKS, V4_BLOCK_SIZE)
    rl = torch.einsum("bij,lbj->lbi", params["W_loc"], hb).reshape(lives, V4_H_DIM)
    rc = (params["W_cross"].unsqueeze(0) * h[:, params["idx_cross"]]).sum(dim=-1)
    pre = rl + rc + params["b_h"].unsqueeze(0) + ux
    tau = params["tau_h"].unsqueeze(0)
    return (1.0 - tau) * h + tau * torch.tanh(pre)


@torch.no_grad()
def _run_a8_phase(
    world: TransferA8World,
    params: dict[str, torch.Tensor],
    h: torch.Tensor,
    h_ema: torch.Tensor,
    f_mat: torch.Tensor,
    m_buf: dict[str, torch.Tensor],
    v_buf: dict[str, torch.Tensor],
    projectors: dict[str, torch.Tensor],
    cov_x: torch.Tensor,
    cov_h: torch.Tensor,
    *,
    regime: str,
    n_blocks: int,
    visits: int,
    life_rng: torch.Generator,
    mirror_rng: torch.Generator,
    adam_t: int,
    r_base: float,
    r_prev: float,
    credit_mode: str,
    use_orth: bool,
    shuffled: bool,
) -> dict[str, Any]:
    dev = world.device
    pp = world.port_perm
    ap = world.action_perm
    inv_act = torch.argsort(ap)
    p23_phys = int((pp == (V5_P2_PORTS_A8 - 1)).nonzero(as_tuple=False).item())

    block_accs: list[float] = []
    ep_to_70 = int(n_blocks * visits)
    reached_70 = False

    # Warm mirror matrix purely from black-box endogenous probes before experience begins
    if credit_mode == "mirror" and adam_t == 0:
        local_weight_mirror_update(params, mirror_rng, n_sweeps=24)

    roll_acc = []
    for blk in range(int(n_blocks)):
        batch = world.sample_batch(regime, visits, life_rng, shuffled=shuffled)
        x_phys_all = batch["x_raw"][:, pp]
        tgt_all = batch["tgt"]
        draws = batch["draws"]
        shuf_r = batch["shuf_r"]

        g_wloc = torch.zeros_like(params["W_loc"])
        g_wcross = torch.zeros_like(params["W_cross"])
        g_uh = torch.zeros_like(params["U_h"])
        g_bh = torch.zeros_like(params["b_h"])
        g_wah = torch.zeros_like(params["W_ah"])
        g_ba = torch.zeros_like(params["b_a"])

        xh_hit = []
        hh_hit = []
        hits = 0

        for v in range(visits):
            x_vec = x_phys_all[v].clone()
            x_vec[p23_phys] = r_prev
            ux = params["U_h"] @ x_vec

            # Recurrent settling across 2 ticks
            h_prev = h.clone()
            h_mid = _step_modular_rec_batch(params, h_prev.unsqueeze(0), ux.unsqueeze(0)).squeeze(0)
            h_dec = _step_modular_rec_batch(params, h_mid.unsqueeze(0), ux.unsqueeze(0)).squeeze(0)
            h.copy_(0.20 * h_dec)  # continuous bounded residual trace across organism lifetime
            if adam_t == 0 and blk == 0 and v == 0:
                h_ema.copy_(h_dec)
            else:
                h_ema.mul_(0.85).add_(h_dec, alpha=0.15)

            kn = adaptive_mean_relu_key(h_dec, h_ema)
            raw_slow = params["W_ah"] @ h_dec + params["b_a"]
            slow_phys = V5_P2_SLOW_CAP * torch.tanh(raw_slow / V5_P2_SLOW_CAP)
            fk = f_mat @ kn
            logits_phys = slow_phys + fk
            log_ord = logits_phys[inv_act]
            p_log = torch.softmax(V5_P2_LOGIT_CAP * torch.tanh((V5_P2_GAIN * log_ord) / V5_P2_LOGIT_CAP), dim=-1)
            p_log = 0.95 * p_log + (0.05 / float(V5_P2_N_ACTIONS_A8))
            cdf = torch.cumsum(p_log, dim=-1)
            a_log = int((float(draws[v].item()) >= cdf[:-1]).sum().item())
            a_phys = int(inv_act[a_log].item())

            hit = 1 if a_log == int(tgt_all[v].item()) else 0
            hits += hit
            r_ext = float(shuf_r[v].item()) if shuf_r is not None else (1.0 if hit else -0.35)
            adv = r_ext - r_base
            r_base = 0.92 * r_base + 0.08 * r_ext
            r_prev = r_ext

            slow_p = torch.softmax(V5_P2_LOGIT_CAP * torch.tanh((V5_P2_GAIN * slow_phys) / V5_P2_LOGIT_CAP), dim=-1)
            onehot_phys = torch.zeros_like(slow_p)
            onehot_phys[a_phys] = 1.0
            delta_m = adv * (onehot_phys - slow_p)
            delta_m = delta_m - delta_m.mean()
            sat = torch.clamp(2.4 - torch.sign(delta_m) * raw_slow, min=0.0, max=2.4) / 2.4
            m_step = delta_m * sat

            # Slow readout ascent via gradient-descent sign convention (-g_wah added)
            g_wah.add_(-torch.outer(m_step, h_dec))
            g_ba.add_(-m_step)

            # Hidden representation credit: Weight Mirroring (`B_eff`), Fixed Random DFA, or Scalar baseline
            if credit_mode in ("mirror", "random_dfa"):
                e_h = (params["B_eff"] @ m_step) * (1.0 - h_dec * h_dec)
                # Local 3-factor Hebbian gradient using mirrored hidden credit e_h & pre-synaptic activity
                g_uh.add_(-torch.outer(e_h, x_vec))
                g_bh.add_(-e_h)
                eh_blk = e_h.reshape(V4_N_BLOCKS, V4_BLOCK_SIZE, 1)
                hm_blk = h_mid.reshape(V4_N_BLOCKS, 1, V4_BLOCK_SIZE)
                g_wloc.add_(-0.35 * torch.bmm(eh_blk, hm_blk))
                g_wcross.add_(-0.35 * e_h.unsqueeze(1) * h_mid[params["idx_cross"]])
            elif credit_mode == "reinforce_only":
                # Pure scalar global signal scaled weakly without B_eff vector credit
                e_scalar = adv * 0.05 * torch.tanh(h_dec)
                g_uh.add_(-torch.outer(e_scalar, x_vec))

            # Fast episodic working memory trace
            tgt_f = torch.zeros_like(slow_p)
            tgt_f[a_phys] = r_ext
            tgt_f = tgt_f - (r_ext / float(V5_P2_N_ACTIONS_A8))
            g_f = 0.65 * abs(r_ext) / max(1.0, float((kn * kn).sum().item()))
            f_mat.mul_(0.94).add_(torch.outer(2.0 * tgt_f - fk, kn), alpha=g_f).clamp_(-2.5, 2.5)

            if hit:
                xh_hit.append(x_vec)
                hh_hit.append(h_dec)

        acc_blk = float(hits) / float(visits)
        block_accs.append(acc_blk)
        roll_acc.append(acc_blk)
        if not reached_70 and len(roll_acc) >= 3 and float(np.mean(roll_acc[-3:])) >= 0.70:
            reached_70 = True
            ep_to_70 = (blk + 1) * visits

        inv_v = 1.0 / float(visits)
        grads = {
            "W_loc": g_wloc * inv_v,
            "W_cross": g_wcross * inv_v,
            "U_h": g_uh * inv_v,
            "b_h": g_bh * inv_v,
            "W_ah": g_wah * inv_v,
            "b_a": g_ba * inv_v,
        }
        adam_t += 1
        _apply_p2_orth_adam(
            grads,
            params,
            m_buf,
            v_buf,
            projectors,
            adam_t=adam_t,
            use_orth=use_orth,
            lr_hid=0.015,
            lr_act=0.028,
        )

        # Online black-box Akrout et al. (2019) weight-mirroring update after W_ah step (no autograd, no W_ah.T access)
        if credit_mode == "mirror":
            local_weight_mirror_update(params, mirror_rng, n_sweeps=4)

        if use_orth and (not shuffled) and acc_blk >= 0.55 and len(xh_hit) > 0:
            x_mat = torch.stack(xh_hit, dim=0)
            h_mat = torch.stack(hh_hit, dim=0)
            cov_x, cov_h, projectors = _acc_orth_covs(
                cov_x,
                cov_h,
                x_mat,
                h_mat,
                projectors,
                params["idx_cross"],
                decay_gamma=0.992,
                x_rate=0.012,
                h_rate=0.022,
                max_eig_x=1.2,
                max_eig_h=1.8,
                beta_x=1.2,
                beta_h=2.8,
            )

    early_acc = float(np.mean(block_accs[:12])) if len(block_accs) >= 12 else float(np.mean(block_accs))
    return {
        "adam_t": adam_t,
        "r_base": r_base,
        "r_prev": r_prev,
        "cov_x": cov_x,
        "cov_h": cov_h,
        "projectors": projectors,
        "early_acc": early_acc,
        "ep_to_70": ep_to_70,
    }


@torch.no_grad()
def _eval_a8_regime(
    world: TransferA8World,
    params: dict[str, torch.Tensor],
    regime: str,
    eval_rng: torch.Generator,
    *,
    unique_only: bool = False,
    n_visits: int = 256,
    use_fast: bool = True,
) -> float:
    dev = world.device
    pp = world.port_perm
    ap = world.action_perm
    inv_act = torch.argsort(ap)
    p23_phys = int((pp == (V5_P2_PORTS_A8 - 1)).nonzero(as_tuple=False).item())

    batch = world.sample_batch(regime, n_visits, eval_rng, unique_only=unique_only, shuffled=False)
    x_phys_all = batch["x_raw"][:, pp]
    tgt_all = batch["tgt"]
    draws = batch["draws"]

    f_mat = torch.zeros((V5_P2_N_ACTIONS_A8, V4_H_DIM), device=dev, dtype=torch.float32)
    h = torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32)
    h_ema = torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32)
    r_prev = 0.0
    hits = 0

    for v in range(n_visits):
        x_vec = x_phys_all[v].clone()
        x_vec[p23_phys] = r_prev
        ux = params["U_h"] @ x_vec
        h_mid = _step_modular_rec_batch(params, h.unsqueeze(0), ux.unsqueeze(0)).squeeze(0)
        h_dec = _step_modular_rec_batch(params, h_mid.unsqueeze(0), ux.unsqueeze(0)).squeeze(0)
        h.copy_(0.20 * h_dec)
        if v == 0:
            h_ema.copy_(h_dec)
        else:
            h_ema.mul_(0.85).add_(h_dec, alpha=0.15)
        kn = adaptive_mean_relu_key(h_dec, h_ema)
        slow_phys = V5_P2_SLOW_CAP * torch.tanh((params["W_ah"] @ h_dec + params["b_a"]) / V5_P2_SLOW_CAP)
        fk = (f_mat @ kn) if use_fast else torch.zeros_like(slow_phys)
        log_ord = (slow_phys + fk)[inv_act]
        p_log = torch.softmax(V5_P2_LOGIT_CAP * torch.tanh((V5_P2_GAIN * log_ord) / V5_P2_LOGIT_CAP), dim=-1)
        cdf = torch.cumsum(p_log, dim=-1)
        a_log = int((float(draws[v].item()) >= cdf[:-1]).sum().item())
        a_phys = int(inv_act[a_log].item())
        hit = 1 if a_log == int(tgt_all[v].item()) else 0
        hits += hit
        r_ext = 1.0 if hit else -0.35
        r_prev = r_ext
        if use_fast:
            slow_p = torch.softmax(V5_P2_LOGIT_CAP * torch.tanh((V5_P2_GAIN * slow_phys) / V5_P2_LOGIT_CAP), dim=-1)
            tgt_f = torch.zeros_like(slow_p)
            tgt_f[a_phys] = r_ext
            tgt_f = tgt_f - (r_ext / float(V5_P2_N_ACTIONS_A8))
            g_f = 0.65 * abs(r_ext) / max(1.0, float((kn * kn).sum().item()))
            f_mat.mul_(0.94).add_(torch.outer(2.0 * tgt_f - fk, kn), alpha=g_f).clamp_(-2.5, 2.5)

    return float(hits) / float(n_visits)


def run_v5_p2_a8_arm(
    arm: str,
    seed: int,
    *,
    variant: str = "standard",
    era_blocks: int = V5_P2_BLOCKS_A8,
    device_choice: str = "auto",
) -> dict[str, Any]:
    """Run one `P=24, A=8` forward-transfer and unique-prior retention arm."""
    if arm not in V5_P2_A8_ARMS:
        raise ValueError(f"Unknown V5 P2 A8 arm {arm!r}")
    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    prior_mode = "related"
    credit_mode = "mirror"
    use_orth = True
    perm_p = False
    perm_a = False
    shuffled = False

    if arm == "v5_a8_mirror_unrelated_prior":
        prior_mode = "unrelated"
    elif arm == "v5_a8_mirror_cold":
        prior_mode = "cold"
    elif arm == "v5_a8_reinforce_only":
        credit_mode = "reinforce_only"
    elif arm == "v5_a8_random_dfa":
        credit_mode = "random_dfa"
    elif arm == "v5_a8_no_orth":
        use_orth = False
    elif arm == "v5_a8_dual_perm":
        perm_p = True
        perm_a = True
    elif arm == "v5_a8_shuffled_reward":
        shuffled = True

    world = TransferA8World(
        variant=variant,
        seed=8100 + int(seed),
        permute_ports=perm_p,
        permute_actions=perm_a,
        device=dev,
    )
    params = init_p2_organism(int(seed), ports=V5_P2_PORTS_A8, action_dim=V5_P2_N_ACTIONS_A8, device=dev)
    params["U_h"].mul_(0.40)
    if credit_mode == "random_dfa":
        g_b = torch.Generator(device="cpu").manual_seed(91000 + int(seed))
        b_rand = (torch.randn((V4_H_DIM, V5_P2_N_ACTIONS_A8), generator=g_b) * 0.05).to(dev)
        params["B_eff"] = b_rand
    if perm_p or perm_a:
        params = permute_p2_params(params, port_perm=world.port_perm, action_perm=world.action_perm)

    m_buf, v_buf = init_p2_adam(params)
    cov_x = torch.zeros((V5_P2_PORTS_A8, V5_P2_PORTS_A8), device=dev, dtype=torch.float32)
    cov_h = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)
    projs = compute_v4_orth_projectors(
        cov_x, cov_h, params["idx_cross"], max_eig_x=1.2, max_eig_h=1.8, beta_x=1.2, beta_h=2.8
    )

    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    life_rng = torch.Generator(device=rng_dev).manual_seed(36000 + int(seed))
    mirror_rng = torch.Generator(device=rng_dev).manual_seed(46000 + int(seed))
    eval_rng = torch.Generator(device=rng_dev).manual_seed(76000 + int(seed))

    f_mat = torch.zeros((V5_P2_N_ACTIONS_A8, V4_H_DIM), device=dev, dtype=torch.float32)
    h = torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32)
    h_ema = torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32)
    adam_t = 0
    r_base = 0.0
    r_prev = 0.0
    visits_exec = 0
    t0 = time.perf_counter()

    if prior_mode != "cold":
        regime0 = "e0_related" if prior_mode == "related" else "e0_unrelated"
        out0 = _run_a8_phase(
            world,
            params,
            h,
            h_ema,
            f_mat,
            m_buf,
            v_buf,
            projs,
            cov_x,
            cov_h,
            regime=regime0,
            n_blocks=era_blocks,
            visits=V5_P2_VISITS_A8,
            life_rng=life_rng,
            mirror_rng=mirror_rng,
            adam_t=adam_t,
            r_base=r_base,
            r_prev=r_prev,
            credit_mode=credit_mode,
            use_orth=use_orth,
            shuffled=shuffled,
        )
        adam_t = out0["adam_t"]
        r_base = out0["r_base"]
        r_prev = out0["r_prev"]
        cov_x = out0["cov_x"]
        cov_h = out0["cov_h"]
        projs = out0["projectors"]
        visits_exec += int(era_blocks) * V5_P2_VISITS_A8

    out1 = _run_a8_phase(
        world,
        params,
        h,
        h_ema,
        f_mat,
        m_buf,
        v_buf,
        projs,
        cov_x,
        cov_h,
        regime="e1_target",
        n_blocks=era_blocks,
        visits=V5_P2_VISITS_A8,
        life_rng=life_rng,
        mirror_rng=mirror_rng,
        adam_t=adam_t,
        r_base=r_base,
        r_prev=r_prev,
        credit_mode=credit_mode,
        use_orth=use_orth,
        shuffled=shuffled,
    )
    cov_x = out1["cov_x"]
    cov_h = out1["cov_h"]
    visits_exec += int(era_blocks) * V5_P2_VISITS_A8

    e1_final = _eval_a8_regime(world, params, "e1_target", eval_rng, use_fast=True)
    zf_e1 = _eval_a8_regime(world, params, "e1_target", eval_rng, use_fast=False)
    if prior_mode == "related":
        ret_e0_uniq = _eval_a8_regime(world, params, "e0_related", eval_rng, unique_only=True, use_fast=True)
        zf_e0_uniq = _eval_a8_regime(world, params, "e0_related", eval_rng, unique_only=True, use_fast=False)
    elif prior_mode == "unrelated":
        ret_e0_uniq = _eval_a8_regime(world, params, "e0_unrelated", eval_rng, unique_only=False, use_fast=True)
        zf_e0_uniq = _eval_a8_regime(world, params, "e0_unrelated", eval_rng, unique_only=False, use_fast=False)
    else:
        ret_e0_uniq = 0.125
        zf_e0_uniq = 0.125

    cos_wm = float(
        torch.nn.functional.cosine_similarity(params["B_eff"].reshape(-1), params["W_ah"].transpose(0, 1).reshape(-1), dim=0).item()
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    return {
        "arm": arm,
        "variant": variant,
        "seed": int(seed),
        "param_count": count_p2_params(params),
        "visits_executed": visits_exec,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "era1_early_acc": round(float(out1["early_acc"]), 4),
        "era1_ep_to_70": float(out1["ep_to_70"]),
        "era1_final_acc": round(float(e1_final), 4),
        "ret_era0_unique_acc": round(float(ret_e0_uniq), 4),
        "zF_era1_acc": round(float(zf_e1), 4),
        "zF_era0_unique_acc": round(float(zf_e0_uniq), 4),
        "cos_wm_align": round(cos_wm, 4),
        "post_life_cov_h": round(float(cov_h.trace().item()), 4),
    }


# ==============================================================================
# Sub-suite 2B: Continuous 2D (S^1) O(2)-Equivariant Motor Control
# ==============================================================================


class Cont2DWorld:
    """4-era continuous 2D (`S^1`) control world with O(2) rotational/reflectional equivariance."""

    def __init__(
        self,
        *,
        variant: str = "standard",
        seed: int = 4601,
        permute_ports: bool = False,
        o2_transform: bool = False,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if variant not in ("standard", "holdout"):
            raise ValueError(f"Unsupported variant {variant!r}")
        self.variant = str(variant)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.dtype = dtype
        gen = torch.Generator(device="cpu").manual_seed(self.seed + (94949 if self.variant == "holdout" else 0))

        q_mat, _ = torch.linalg.qr(torch.randn((V5_P2_P_EXT_2D, V5_P2_P_EXT_2D), generator=gen, dtype=self.dtype))
        q_mat = q_mat.to(self.device)
        self.u_cue = q_mat[0:4].contiguous()
        self.u_ctx = q_mat[4:8].contiguous()  # 0:base, 1:rot, 2:opp, 3:shift_sign
        self.u_shift = q_mat[8:10].contiguous()  # 0:-90deg, 1:+90deg
        self.u_nuis = q_mat[10:18].contiguous()  # 8D distractor subspace requiring B_eff credit alignment

        self.amp = 2.15 if self.variant == "standard" else 2.25
        self.nuis_std = 0.55 if self.variant == "standard" else 0.68
        self.noise_std = 0.09 if self.variant == "standard" else 0.12
        self.delay_ticks = 3 if self.variant == "standard" else 5
        self.rot_rad = (0.5 * math.pi) if self.variant == "standard" else (2.0 * math.pi / 3.0)
        self.base_angles = torch.tensor(
            [0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], device=self.device, dtype=self.dtype
        ) + (0.0 if self.variant == "standard" else 0.35)

        perm_rng = torch.Generator(device="cpu").manual_seed(self.seed + 52525)
        self.port_perm = (
            torch.randperm(V5_P2_PORTS_2D, generator=perm_rng).to(self.device)
            if permute_ports
            else torch.arange(V5_P2_PORTS_2D, device=self.device, dtype=torch.long)
        )
        if o2_transform:
            q2, _ = torch.linalg.qr(torch.randn((2, 2), generator=perm_rng, dtype=self.dtype))
            self.action_o2 = q2.to(self.device)
        else:
            self.action_o2 = torch.eye(2, device=self.device, dtype=self.dtype)

    def sample_episodes(
        self,
        era_id: int,
        visits: int,
        rng: torch.Generator,
        *,
        shuffled: bool = False,
    ) -> dict[str, torch.Tensor]:
        dev = self.device
        dt = self.dtype
        rng_dev = rng.device
        cue_idx = torch.randint(0, 4, (visits,), device=rng_dev, generator=rng, dtype=torch.long).to(dev)
        z_nuis = torch.randn((visits, 8), device=rng_dev, generator=rng, dtype=dt).to(dev) * self.nuis_std
        noise0 = (z_nuis @ self.u_nuis) + (
            torch.randn((visits, V5_P2_P_EXT_2D), device=rng_dev, generator=rng, dtype=dt).to(dev) * self.noise_std
        )
        theta = self.base_angles[cue_idx].clone()

        if era_id == 0:
            x0 = self.amp * self.u_cue[cue_idx] + 2.35 * self.u_ctx[0].unsqueeze(0) + noise0
            x1 = torch.zeros_like(x0)
        elif era_id == 1:
            x0 = self.amp * self.u_cue[cue_idx] + 2.35 * self.u_ctx[1].unsqueeze(0) + noise0
            x1 = torch.zeros_like(x0)
            theta = theta + self.rot_rad
        elif era_id == 2:
            x0 = self.amp * self.u_cue[cue_idx] + 2.35 * self.u_ctx[2].unsqueeze(0) + noise0
            x1 = torch.zeros_like(x0)
            theta = theta + math.pi
        else:
            s_idx = torch.randint(0, 2, (visits,), device=rng_dev, generator=rng, dtype=torch.long).to(dev)
            noise1 = torch.randn((visits, V5_P2_P_EXT_2D), device=rng_dev, generator=rng, dtype=dt).to(dev) * self.noise_std
            x0 = self.amp * self.u_cue[cue_idx] + 2.35 * self.u_ctx[3].unsqueeze(0) + noise0
            x1 = self.amp * self.u_shift[s_idx] + 1.40 * self.u_ctx[3].unsqueeze(0) + noise1
            shift_rad = torch.where(s_idx == 0, -0.5 * math.pi, 0.5 * math.pi)
            theta = theta + shift_rad

        tgt_vec = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)  # (visits, 2)
        eps_2d = torch.randn((visits, 2), device=rng_dev, generator=rng, dtype=dt).to(dev) * 0.2475
        shuf_r = (
            (2.0 * torch.randint(0, 2, (visits,), device=rng_dev, generator=rng, dtype=torch.long).to(dev).to(dt) - 1.0)
            if shuffled
            else None
        )
        return {"x0": x0, "x1": x1, "tgt_vec": tgt_vec, "eps_2d": eps_2d, "shuf_r": shuf_r}


def _squash_o2(v: torch.Tensor, cap: float) -> torch.Tensor:
    """Isotropic radial tanh squashing preserving exact O(2) orthogonal equivariance."""
    norm = v.norm().clamp_min(1e-8)
    return v * ((float(cap) * torch.tanh(norm / float(cap))) / norm)


def _phi_coinc(pre: torch.Tensor) -> torch.Tensor:
    """Bounded dendritic coincidence activation enabling conjunctive cue*context routing."""
    return torch.tanh(0.70 * pre + 0.65 * pre * torch.sigmoid(1.6 * pre))


def _phi_coinc_grad(pre: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(1.6 * pre)
    d_inner = 0.70 + 0.65 * (s + 1.6 * pre * s * (1.0 - s))
    return (1.0 - act * act) * d_inner


def _step_2d_rec(params: dict[str, torch.Tensor], h: torch.Tensor, ux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h_b = h.unsqueeze(0)
    hb = h_b.reshape(1, V4_N_BLOCKS, V4_BLOCK_SIZE)
    rl = torch.einsum("bij,lbj->lbi", params["W_loc"], hb).reshape(1, V4_H_DIM)
    rc = (params["W_cross"].unsqueeze(0) * h_b[:, params["idx_cross"]]).sum(dim=-1)
    pre = rl + rc + ux.unsqueeze(0) + params["b_h"].unsqueeze(0)
    act = _phi_coinc(pre)
    tau = params["tau_h"].unsqueeze(0)
    h_next = (1.0 - tau) * h_b + tau * act
    return h_next.squeeze(0), pre.squeeze(0), act.squeeze(0)


@torch.no_grad()
def _run_2d_episode_visit(
    params: dict[str, torch.Tensor],
    h: torch.Tensor,
    h_ema: torch.Tensor,
    f_mat: torch.Tensor,
    x0_phys: torch.Tensor,
    x1_phys: torch.Tensor,
    *,
    is_delay_era: bool,
    delay_ticks: int,
    zero_h_step: bool,
    use_fast: bool,
    eps_vec: torch.Tensor | None,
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
    torch.Tensor,
]:
    h = h * 0.08
    ux0 = params["U_h"] @ x0_phys
    h, _, _ = _step_2d_rec(params, h, ux0)
    h, pre0, act0 = _step_2d_rec(params, h, ux0)
    h0 = h.clone()
    if is_delay_era:
        ux_zero = torch.zeros_like(ux0)
        for _ in range(int(delay_ticks)):
            h, _, _ = _step_2d_rec(params, h, ux_zero)
        if zero_h_step:
            h.zero_()
        h_pre_x1 = h.clone()
        ux1 = params["U_h"] @ x1_phys
        h, _, _ = _step_2d_rec(params, h, ux1)
        h, pre1, act1 = _step_2d_rec(params, h, ux1)
    else:
        h_pre_x1 = h0
        pre1, act1 = pre0, act0
    h_dec = h.clone()
    h_ema_next = 0.85 * h_ema + 0.15 * h_dec
    kn = adaptive_mean_relu_key(h_dec, h_ema_next)
    raw_slow = params["W_ah"] @ h_dec + params["b_a"]
    slow_vec = _squash_o2(raw_slow, 2.4)
    fk = (f_mat @ kn) if use_fast else torch.zeros_like(slow_vec)
    mu_raw = slow_vec + 0.50 * fk
    if eps_vec is not None:
        mu_unit = mu_raw / torch.sqrt(mu_raw.pow(2).sum() + 0.04)
        a_cand = mu_unit + eps_vec
        a_exec = a_cand / torch.sqrt(a_cand.pow(2).sum() + 0.0025)
    else:
        base_vec = mu_raw if use_fast else slow_vec
        a_exec = base_vec / torch.sqrt(base_vec.pow(2).sum() + 0.0025)
    return h_dec, h0, h_pre_x1, pre0, act0, pre1, act1, h_ema_next, kn, raw_slow, a_exec


def run_v5_p2_2d_arm(
    arm: str,
    seed: int,
    *,
    variant: str = "standard",
    era_blocks: tuple[int, ...] = V5_P2_BLOCKS_2D,
    device_choice: str = "auto",
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Run one 4-era continuous 2D (`S^1`) control arm."""
    if arm not in V5_P2_2D_ARMS:
        raise ValueError(f"Unknown V5 P2 2D arm {arm!r}")
    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    use_mirror = arm != "v5_2d_no_mirror"
    use_fast = arm != "v5_2d_no_fast"
    use_orth = arm != "v5_2d_no_orth"
    perm_p = arm == "v5_2d_dual_o2_perm"
    use_o2 = arm == "v5_2d_dual_o2_perm"
    shuffled = arm == "v5_2d_shuffled_reward"

    world = Cont2DWorld(
        variant=variant,
        seed=8200 + int(seed),
        permute_ports=perm_p,
        o2_transform=use_o2,
        device=dev,
        dtype=dtype,
    )
    params = init_p2_organism(int(seed), ports=V5_P2_PORTS_2D, action_dim=2, device=dev, dtype=dtype)
    params["tau_h"] = torch.linspace(0.08, 0.52, V4_H_DIM, device=dev, dtype=dtype)
    params["U_h"].mul_(2.4)
    if perm_p or use_o2:
        params = permute_p2_params(params, port_perm=world.port_perm, action_o2=world.action_o2)

    m_buf, v_buf = init_p2_adam(params)
    cov_x = torch.zeros((V5_P2_PORTS_2D, V5_P2_PORTS_2D), device=dev, dtype=dtype)
    cov_h = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=dtype)
    projs = compute_v4_orth_projectors(
        cov_x, cov_h, params["idx_cross"], max_eig_x=3.0, max_eig_h=4.0, beta_x=8.0, beta_h=120.0
    )

    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    life_rng = torch.Generator(device=rng_dev).manual_seed(37000 + int(seed))
    mirror_rng = torch.Generator(device=rng_dev).manual_seed(47000 + int(seed))
    eval_rng = torch.Generator(device=rng_dev).manual_seed(77000 + int(seed))

    pp = world.port_perm
    q2 = world.action_o2
    p18_phys = int((pp == 18).nonzero(as_tuple=False).item())
    p19_phys = int((pp == 19).nonzero(as_tuple=False).item())

    if use_mirror:
        local_weight_mirror_update(params, mirror_rng, n_sweeps=24)

    f_mat = torch.zeros((2, V4_H_DIM), device=dev, dtype=dtype)
    h = torch.zeros((V4_H_DIM,), device=dev, dtype=dtype)
    h_ema = torch.zeros((V4_H_DIM,), device=dev, dtype=dtype)
    adam_t = 0
    r_base = 0.0
    r_prev = 0.0
    visits_exec = 0
    t0 = time.perf_counter()

    for era_id, n_blk in enumerate(era_blocks):
        is_del = era_id == 3
        for blk in range(int(n_blk)):
            ep = world.sample_episodes(era_id, V5_P2_VISITS_2D, life_rng, shuffled=shuffled)
            g_wloc = torch.zeros_like(params["W_loc"])
            g_wcross = torch.zeros_like(params["W_cross"])
            g_uh = torch.zeros_like(params["U_h"])
            g_bh = torch.zeros_like(params["b_h"])
            g_wah = torch.zeros_like(params["W_ah"])
            g_ba = torch.zeros_like(params["b_a"])
            x_hist, h_hist, cos_blk = [], [], []

            for v in range(V5_P2_VISITS_2D):
                x0_r = torch.zeros((V5_P2_PORTS_2D,), device=dev, dtype=dtype)
                x0_r[:V5_P2_P_EXT_2D] = ep["x0"][v]
                x0_p = x0_r[pp]
                x0_p[p18_phys] = 1.0
                x0_p[p19_phys] = r_prev

                x1_r = torch.zeros((V5_P2_PORTS_2D,), device=dev, dtype=dtype)
                x1_r[:V5_P2_P_EXT_2D] = ep["x1"][v]
                x1_p = x1_r[pp]
                x1_p[p18_phys] = 1.0

                eps_phys = q2 @ ep["eps_2d"][v]
                h_dec, h0, h_pre_x1, pre0, act0, pre1, act1, h_ema_n, kn, raw_s, a_ex = _run_2d_episode_visit(
                    params,
                    h,
                    h_ema,
                    f_mat,
                    x0_p,
                    x1_p,
                    is_delay_era=is_del,
                    delay_ticks=world.delay_ticks,
                    zero_h_step=False,
                    use_fast=use_fast,
                    eps_vec=eps_phys,
                )
                h.copy_(h_dec)
                h_ema.copy_(h_dec if (era_id == 0 and blk == 0 and v == 0) else h_ema_n)

                tgt_phys = q2 @ ep["tgt_vec"][v]
                cos_r = float((a_ex * tgt_phys).sum().item())
                cos_blk.append(cos_r)
                r_ext = float(ep["shuf_r"][v].item()) if ep["shuf_r"] is not None else cos_r
                adv = r_ext - r_base
                r_base = 0.92 * r_base + 0.08 * r_ext
                r_prev = r_ext

                # O(2)-equivariant isotropic associative + REINFORCE motor error using ONLY scalar `r_ext`
                slow_vec = _squash_o2(raw_s, 2.4)
                slow_dir = slow_vec / torch.sqrt(slow_vec.pow(2).sum() + 0.04)
                delta_m = 0.65 * (1.8 * r_ext * a_ex - slow_vec) + 0.35 * adv * (a_ex - slow_dir)
                proj_s = (delta_m * raw_s).sum() / delta_m.norm().clamp_min(1e-6)
                sat = torch.clamp(2.4 - proj_s, min=0.0, max=2.4) / 2.4
                m_step = delta_m * sat
                g_wah.add_(-torch.outer(m_step, h_dec))
                g_ba.add_(-m_step)

                if use_mirror:
                    e_h = (params["B_eff"] @ m_step) * _phi_coinc_grad(pre1, act1)
                    g_uh.add_(-torch.outer(e_h, x1_p if is_del else x0_p))
                    g_bh.add_(-0.25 * e_h)
                    eh_blk = e_h.reshape(V4_N_BLOCKS, V4_BLOCK_SIZE, 1)
                    h_blk = h_pre_x1.reshape(V4_N_BLOCKS, 1, V4_BLOCK_SIZE)
                    g_wloc.add_(-0.45 * torch.bmm(eh_blk, h_blk))
                    g_wcross.add_(-0.45 * e_h.unsqueeze(1) * h_pre_x1[params["idx_cross"]])
                    if is_del:
                        e_h0 = 0.95 * (params["B_eff"] @ m_step) * _phi_coinc_grad(pre0, act0)
                        g_uh.add_(-torch.outer(e_h0, x0_p))
                else:
                    e_s = adv * 0.05 * torch.tanh(h_dec)
                    g_uh.add_(-torch.outer(e_s, x0_p))

                if use_fast:
                    g_f = 0.65 * abs(r_ext) / max(1.0, float((kn * kn).sum().item()))
                    fk = f_mat @ kn
                    f_mat.mul_(0.93).add_(torch.outer(1.8 * r_ext * a_ex - fk, kn), alpha=g_f)
                    f_mat.div_(torch.clamp_min(f_mat.norm(dim=0, keepdim=True) / 2.5, 1.0))

                if cos_r > 0.50 and (not shuffled):
                    x_hist.append(x0_p)
                    h_hist.append(h_dec)
                    if is_del:
                        x_hist.append(x1_p)
                        h_hist.append(h0)
                visits_exec += 1

            inv_v = 1.0 / float(V5_P2_VISITS_2D)
            grads = {
                "W_loc": g_wloc * inv_v,
                "W_cross": g_wcross * inv_v,
                "U_h": g_uh * inv_v,
                "b_h": g_bh * inv_v,
                "W_ah": g_wah * inv_v,
                "b_a": g_ba * inv_v,
            }
            adam_t += 1
            _apply_p2_orth_adam(grads, params, m_buf, v_buf, projs, adam_t=adam_t, use_orth=use_orth, lr_hid=0.014, lr_act=0.025)
            if use_mirror:
                local_weight_mirror_update(params, mirror_rng, n_sweeps=4)
            cos_gate = max(0.0, min(1.0, (float(np.mean(cos_blk)) - 0.40) / 0.25))
            if use_orth and (not shuffled) and cos_gate > 0.0 and len(h_hist) > 0:
                cov_x, cov_h, projs = _acc_orth_covs(
                    cov_x,
                    cov_h,
                    torch.stack(x_hist, dim=0),
                    torch.stack(h_hist, dim=0),
                    projs,
                    params["idx_cross"],
                    decay_gamma=0.998,
                    x_rate=0.005 * cos_gate,
                    h_rate=0.040 * cos_gate,
                    max_eig_x=3.0,
                    max_eig_h=4.0,
                    beta_x=8.0,
                    beta_h=120.0,
                )

    @torch.no_grad()
    def _eval_2d(era_id: int, *, n_visits: int = 64, use_fast_ev: bool = False, zero_h_step: bool = False) -> float:
        ep = world.sample_episodes(era_id, int(n_visits), eval_rng, shuffled=False)
        h_e = torch.zeros((V4_H_DIM,), device=dev, dtype=dtype)
        h_ema_e = torch.zeros((V4_H_DIM,), device=dev, dtype=dtype)
        f_e = torch.zeros((2, V4_H_DIM), device=dev, dtype=dtype)
        r_p = 0.0
        cos_sum = 0.0
        is_d = era_id == 3
        for v in range(int(n_visits)):
            x0_r = torch.zeros((V5_P2_PORTS_2D,), device=dev, dtype=dtype)
            x0_r[:V5_P2_P_EXT_2D] = ep["x0"][v]
            x0_p = x0_r[pp]
            x0_p[p18_phys] = 1.0
            x0_p[p19_phys] = r_p
            x1_r = torch.zeros((V5_P2_PORTS_2D,), device=dev, dtype=dtype)
            x1_r[:V5_P2_P_EXT_2D] = ep["x1"][v]
            x1_p = x1_r[pp]
            x1_p[p18_phys] = 1.0
            h_dec, _, _, _, _, _, _, h_ema_n, kn, _, a_ex = _run_2d_episode_visit(
                params,
                h_e,
                h_ema_e,
                f_e,
                x0_p,
                x1_p,
                is_delay_era=is_d,
                delay_ticks=world.delay_ticks,
                zero_h_step=zero_h_step,
                use_fast=use_fast_ev,
                eps_vec=None,
            )
            h_e.copy_(h_dec)
            h_ema_e.copy_(h_dec if v == 0 else h_ema_n)
            tgt_phys = q2 @ ep["tgt_vec"][v]
            cos_r = float((a_ex * tgt_phys).sum().item())
            cos_sum += cos_r
            if use_fast_ev:
                r_p = cos_r
                g_f = 0.65 * abs(cos_r) / max(1.0, float((kn * kn).sum().item()))
                fk = f_e @ kn
                f_e.mul_(0.93).add_(torch.outer(1.8 * cos_r * a_ex - fk, kn), alpha=g_f)
                f_e.div_(torch.clamp_min(f_e.norm(dim=0, keepdim=True) / 2.5, 1.0))
        return cos_sum / float(n_visits)

    # Zero-leak pure frozen slow evaluation (zero test-time reward feedback!)
    c0 = _eval_2d(0, n_visits=64, use_fast_ev=False)
    c1 = _eval_2d(1, n_visits=64, use_fast_ev=False)
    c2 = _eval_2d(2, n_visits=64, use_fast_ev=False)
    c3 = _eval_2d(3, n_visits=64, use_fast_ev=False)
    zh3 = _eval_2d(3, n_visits=64, use_fast_ev=False, zero_h_step=True)
    # Short 16-visit few-shot fast working-memory adaptation check
    a16_0 = _eval_2d(0, n_visits=16, use_fast_ev=use_fast)
    a16_1 = _eval_2d(1, n_visits=16, use_fast_ev=use_fast)
    a16_2 = _eval_2d(2, n_visits=16, use_fast_ev=use_fast)
    a16_3 = _eval_2d(3, n_visits=16, use_fast_ev=use_fast)
    cos_wm = float(
        torch.nn.functional.cosine_similarity(params["B_eff"].reshape(-1), params["W_ah"].transpose(0, 1).reshape(-1), dim=0).item()
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    return {
        "arm": arm,
        "variant": variant,
        "seed": int(seed),
        "param_count": count_p2_params(params),
        "visits_executed": visits_exec,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ret_all4_cos": round(0.25 * (c0 + c1 + c2 + c3), 4),
        "ret_e0_base_cos": round(c0, 4),
        "ret_e1_rot_cos": round(c1, 4),
        "ret_e2_opp_cos": round(c2, 4),
        "ret_e3_delay_cos": round(c3, 4),
        "adapt16_all4_cos": round(0.25 * (a16_0 + a16_1 + a16_2 + a16_3), 4),
        "adapt16_e3_delay_cos": round(a16_3, 4),
        "zh_e3_delay_cos": round(zh3, 4),
        "cos_wm_align": round(cos_wm, 4),
        "post_life_cov_h": round(float(cov_h.trace().item()), 4),
    }


def summarize_v5_p2_a8_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    stats = compute_ci95_and_paired_stats(runs, baseline_arm="v5_a8_mirror_related", fields=V5_P2_A8_METRICS)
    summary: dict[str, Any] = {}
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)
    for arm, rows in by_arm.items():
        summary[arm] = {
            "n": len(rows),
            "param_count": rows[0]["param_count"],
            **{f: round(float(np.mean([r[f] for r in rows])), 4) for f in V5_P2_A8_METRICS},
        }
    return {"summary": summary, **stats}


def summarize_v5_p2_2d_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    stats = compute_ci95_and_paired_stats(runs, baseline_arm="v5_2d_mirror_orth", fields=V5_P2_2D_METRICS)
    summary: dict[str, Any] = {}
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)
    for arm, rows in by_arm.items():
        summary[arm] = {
            "n": len(rows),
            "param_count": rows[0]["param_count"],
            **{f: round(float(np.mean([r[f] for r in rows])), 4) for f in V5_P2_2D_METRICS},
        }
    return {"summary": summary, **stats}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pillar V5-2: local Akrout et al. (2019) weight mirroring A=8 transfer & 2D O(2) control.")
    parser.add_argument("--task", choices=("a8", "cont2d"), default="a8")
    parser.add_argument("--variant", choices=("standard", "holdout"), default="standard")
    parser.add_argument("--seeds", type=str, default="4001,4002")
    parser.add_argument("--arms", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.task == "a8":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(V5_P2_A8_ARMS)
        runs = [run_v5_p2_a8_arm(arm, s, variant=args.variant, device_choice=args.device) for arm in arms for s in seeds]
        payload = {"task": "a8", "variant": args.variant, **summarize_v5_p2_a8_runs(runs), "runs": runs}
    else:
        arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else list(V5_P2_2D_ARMS)
        runs = [run_v5_p2_2d_arm(arm, s, variant=args.variant, device_choice=args.device) for arm in arms for s in seeds]
        payload = {"task": "cont2d", "variant": args.variant, **summarize_v5_p2_2d_runs(runs), "runs": runs}

    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": payload["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
