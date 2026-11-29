"""Wave B2 (`self-evolving-v4`): Fixed-capacity 20-era continual compression on `K=1` continuous-time organism.

Runs a single unbroken `K=1` modular (`N=64 = 4x16`, `P=20`, `A=4`, `3,140` params) continuous-time
organism across `20` sequential unlabeled eras (exceeding the `P_ext = 18` physical stimulus span
by Era 8), testing whether spectral denoising + rank-budgeted covariance reclamation + modular
capacity routing preserve both early and late eras without replay buffers or task IDs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .self_evolving_online import compute_ci95_and_paired_stats
from .v4_core import (
    V4_ACTION_DIM,
    V4_BLOCK_SIZE,
    V4_D_CROSS,
    V4_H_DIM,
    V4_LOGIT_CAP,
    V4_N_BLOCKS,
    V4_P_EXT,
    V4_PORTS,
    _cap_sym_eigs,
    adaptive_mean_relu_key,
    apply_v4_modular_orth_adam_step,
    compute_v4_compressed_projectors,
    count_v4_params,
    denoise_block_cov,
    init_v4_adam_state,
    init_v4_organism,
    zero_sum_fast_eff_target,
    zero_sum_softmax_motor_grad,
)

V4_B2_N_ERAS = 20
V4_B2_BLOCK_VISITS = 24
V4_B2_SEM_BLOCKS = 28
V4_B2_DYN_BLOCKS = 28
V4_B2_DELAY_BLOCKS = 44

V4_B2_ARMS = (
    "v4_b2_compress_orth",
    "v4_b2_static_orth",
    "v4_b2_uniform_decay_orth",
    "v4_b2_diag_ewc",
    "v4_b2_no_mod_route",
    "v4_b2_no_orth",
    "v4_b2_dual_perm",
    "v4_b2_shuffled_reward",
)

V4_B2_METRICS = (
    "ret_all20_mean",
    "ret_early10_mean",
    "ret_late10_mean",
    "ret_worst_era",
    "ret_worst_sem_era",
    "ret_sem12_mean",
    "ret_delay4_mean",
    "ret_dyn4_mean",
    "opp_dyn4_mean",
    "zF_all20_mean",
    "zF_sem12_mean",
    "zF_delay4_mean",
    "zhd_delay4_mean",
    "zF_dyn4_mean",
    "cos_kn_dyn4",
    "eff_rank_x_mean",
    "eff_rank_h_full",
    "free_cap_loc_min",
)

# Frozen baseline constants (frozen via `--mode dev-tune` on `standard` dev seeds 4001, 4002:
# decay_gamma=0.996 score=1.0745, ewc_lambda=1.0 ewc_gamma=0.99 score=0.8560)
FROZEN_DECAY_GAMMA = 0.996
FROZEN_EWC_LAMBDA = 1.0
FROZEN_EWC_GAMMA = 0.99

V4_B2_GAIN = 2.5
V4_B2_FIXED_ALPHA_F = 0.88
V4_B2_FIXED_ETA_F = 2.8


class Compress20EraWorld:
    """20-era continuous-time unlabeled POMDP over-completing `P_ext = 18` after Era 8."""

    def __init__(
        self,
        *,
        variant: str = "standard",
        seed: int = 4201,
        permute_ports: bool = False,
        permute_actions: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        if variant not in ("standard", "holdout"):
            raise ValueError(f"Unsupported variant {variant!r}; expected 'standard' or 'holdout'")
        self.variant = str(variant)
        self.seed = int(seed)
        self.device = torch.device(device)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + (66666 if self.variant == "holdout" else 0))

        q_mat, _ = torch.linalg.qr(torch.randn((V4_P_EXT, V4_P_EXT), generator=gen, dtype=torch.float32))
        self.q = q_mat.to(self.device)

        if self.variant == "standard":
            self.delay_eras = (3, 8, 13, 17)
            self.dyn_eras = (5, 10, 15, 19)
            self.gap_min, self.gap_max = 1, 4
            self.s1_ticks, self.delay_ticks, self.s2_ticks = 2, 2, 2
            self.flip_period = 12
            self.amp = 2.15
            self.noise_std = 0.10
            self.k_sparse_late = 3
            self.max_cos_late = 0.42
        else:
            self.delay_eras = (2, 7, 12, 18)
            self.dyn_eras = (4, 9, 14, 19)
            self.gap_min, self.gap_max = 1, 7
            self.s1_ticks, self.delay_ticks, self.s2_ticks = 2, 3, 2
            self.flip_period = 9
            self.amp = 2.05
            self.noise_std = 0.14
            self.k_sparse_late = 4
            self.max_cos_late = 0.48

        self.sem_eras = tuple(e for e in range(V4_B2_N_ERAS) if e not in self.delay_eras and e not in self.dyn_eras)
        self.era_types = tuple(
            ("delay" if e in self.delay_eras else ("dyn" if e in self.dyn_eras else "sem")) for e in range(V4_B2_N_ERAS)
        )
        self.era_blocks = tuple(
            V4_B2_DELAY_BLOCKS if t == "delay" else (V4_B2_DYN_BLOCKS if t == "dyn" else V4_B2_SEM_BLOCKS)
            for t in self.era_types
        )

        # Cycle across all 6 unordered pairs of {0, 1, 2, 3} with seed-specific order (reversed in holdout)
        base_pairs = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
        pair_order = torch.randperm(len(base_pairs), generator=gen).tolist()
        shuffled_pairs = [base_pairs[i] for i in pair_order]
        act_pairs_cpu = []
        for e in range(V4_B2_N_ERAS):
            a, b = shuffled_pairs[(e + (e // 6)) % len(shuffled_pairs)]
            act_pairs_cpu.append((b, a) if self.variant == "holdout" else (a, b))
        self.act_pairs = torch.tensor(act_pairs_cpu, dtype=torch.long, device=self.device)
        self.delay_par = torch.randint(0, 2, (V4_B2_N_ERAS,), generator=gen, dtype=torch.long).to(self.device)
        self.dyn_init_phase = torch.randint(0, 2, (V4_B2_N_ERAS,), generator=gen, dtype=torch.long).to(self.device)

        # Build context feature pairs: Eras 0..8 span full R^18; Eras 9..19 lie in R^18 span as bounded sparse combos
        u_ctx_cpu = torch.zeros((V4_B2_N_ERAS, 2, V4_P_EXT), dtype=torch.float32)
        prev_vecs: list[torch.Tensor] = []
        for e in range(9):
            v0 = q_mat[2 * e]
            v1 = q_mat[2 * e + 1]
            u_ctx_cpu[e, 0] = v0
            u_ctx_cpu[e, 1] = v1
            prev_vecs.extend([v0, v1])

        def _sample_sparse_unit(k_sp: int) -> torch.Tensor:
            idx = torch.randperm(V4_P_EXT, generator=gen)[:k_sp]
            sgn = (2 * torch.randint(0, 2, (k_sp,), generator=gen) - 1).to(torch.float32)
            v = (q_mat[idx] * sgn.unsqueeze(-1)).sum(dim=0)
            return v / v.norm().clamp_min(1e-8)

        for e in range(9, V4_B2_N_ERAS):
            prev_mat = torch.stack(prev_vecs, dim=0)
            thresh = float(self.max_cos_late)
            attempts = 0
            while True:
                if attempts > 0 and attempts % 500 == 0:
                    thresh += 0.02
                attempts += 1
                v0 = _sample_sparse_unit(self.k_sparse_late)
                v1 = _sample_sparse_unit(self.k_sparse_late)
                if abs(float((v0 * v1).sum().item())) > 0.15:
                    continue
                c0 = float((prev_mat @ v0).abs().max().item())
                c1 = float((prev_mat @ v1).abs().max().item())
                if c0 <= thresh and c1 <= thresh:
                    u_ctx_cpu[e, 0] = v0
                    u_ctx_cpu[e, 1] = v1
                    prev_vecs.extend([v0, v1])
                    break

        self.u_ctx = u_ctx_cpu.to(self.device)

        if permute_ports:
            self.port_perm = torch.randperm(V4_PORTS, generator=gen, dtype=torch.long).to(self.device)
        else:
            self.port_perm = torch.arange(V4_PORTS, device=self.device, dtype=torch.long)

        if permute_actions:
            self.action_perm = torch.randperm(V4_ACTION_DIM, generator=gen, dtype=torch.long).to(self.device)
        else:
            self.action_perm = torch.arange(V4_ACTION_DIM, device=self.device, dtype=torch.long)

    def _draw_bits(self, rng: torch.Generator, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randint(0, 2, shape, device=rng.device, generator=rng, dtype=torch.long).to(self.device)

    def _draw_uniform(self, rng: torch.Generator, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, device=rng.device, generator=rng, dtype=torch.float32).to(self.device)

    def _draw_normal(self, rng: torch.Generator, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, device=rng.device, generator=rng, dtype=torch.float32).to(self.device)

    def _draw_gaps(self, rng: torch.Generator, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randint(
            self.gap_min, self.gap_max + 1, shape, device=rng.device, generator=rng, dtype=torch.int32
        ).to(self.device)

    def sample_episodes(
        self,
        era_id: int,
        lives: int,
        visits: int,
        rng: torch.Generator,
        *,
        shuffled: bool = False,
    ) -> dict[str, Any]:
        """Sample `(lives, visits)` continuous-time episodes for `era_id`."""
        dev = self.device
        era_type = self.era_types[era_id]
        gap_ticks = self._draw_gaps(rng, (lives, visits))
        c2 = self._draw_bits(rng, (lives, visits))
        draws = self._draw_uniform(rng, (lives, visits))
        noise2 = self._draw_normal(rng, (lives, visits, V4_P_EXT)) * self.noise_std

        pair = self.act_pairs[era_id]
        is_opp = torch.zeros((lives, visits), device=dev, dtype=torch.int32)

        if era_type == "delay":
            c1 = self._draw_bits(rng, (lives, visits))
            noise1 = self._draw_normal(rng, (lives, visits, V4_P_EXT)) * self.noise_std
            x1_ext = (self.amp * 1.08) * self.u_ctx[era_id, c1] + noise1
            x2_ext = (self.amp * 0.65) * self.u_ctx[era_id, c2] + noise2
            par = int(self.delay_par[era_id].item())
            logic_idx = c1 ^ par
            tgt = pair[logic_idx]
            ctx_id = 2 * c1 + c2
        else:
            x1_ext = torch.zeros((lives, visits, V4_P_EXT), device=dev, dtype=torch.float32)
            x2_ext = self.amp * self.u_ctx[era_id, c2] + noise2
            if era_type == "dyn":
                base_map = self._draw_bits(rng, (lives, 2))
                init_map = base_map.clone()
                logic_idx = torch.empty((lives, visits), device=dev, dtype=torch.long)
                row_idx = torch.arange(lives, device=dev)
                for v in range(visits):
                    if v > 0 and (v % self.flip_period) == 0:
                        flip_ctx = (v // self.flip_period - 1) % 2
                        base_map[:, flip_ctx] = 1 - base_map[:, flip_ctx]
                    cv = c2[:, v]
                    lv = base_map[row_idx, cv]
                    logic_idx[:, v] = lv
                    is_opp[:, v] = (lv != init_map[row_idx, cv]).to(torch.int32)
            else:
                logic_idx = c2
            tgt = pair[logic_idx]
            ctx_id = c2

        shuf_r = (2 * self._draw_bits(rng, (lives, visits)).to(torch.float32) - 1.0) if shuffled else None
        return {
            "x1_ext": x1_ext,
            "x2_ext": x2_ext,
            "tgt": tgt,
            "is_opp": is_opp,
            "ctx_id": ctx_id,
            "gap_ticks": gap_ticks,
            "draws": draws,
            "shuf_r": shuf_r,
        }


def init_v4_compress_state(device: torch.device | str = "cpu") -> dict[str, Any]:
    """Initialize unbroken `K=1` persistent state across all 20 continuous-time eras."""
    dev = torch.device(device)
    return {
        "h": torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32),
        "h_ema": torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32),
        "F": torch.zeros((V4_ACTION_DIM, V4_H_DIM), device=dev, dtype=torch.float32),
        # [r_base, slow_r_base, r_ext_ema, slow_r_ema, shock_ema]
        "scalars": torch.zeros((5,), device=dev, dtype=torch.float32),
        "init_flag": torch.zeros((1,), device=dev, dtype=torch.int32),
    }


def _recurrent_step_single(
    params: dict[str, torch.Tensor],
    h: torch.Tensor,
    ux: torch.Tensor | None,
    noise: torch.Tensor | None,
) -> torch.Tensor:
    hb = h.reshape(V4_N_BLOCKS, V4_BLOCK_SIZE)
    rl = torch.bmm(params["W_loc"], hb.unsqueeze(-1)).squeeze(-1).reshape(V4_H_DIM)
    rc = (params["W_cross"] * h[params["idx_cross"]]).sum(dim=-1)
    pre = rl + rc + params["b_h"]
    if ux is not None:
        pre = pre + ux
    if noise is not None:
        pre = pre + noise
    tau = params["tau_h"]
    return (1.0 - tau) * h + tau * torch.tanh(pre)


def _sample_action_single(
    logits_phys: torch.Tensor,
    inv_act: torch.Tensor,
    draw_u: float,
    eps_exp: float = 0.0,
) -> tuple[int, int, torch.Tensor]:
    log_ordered = logits_phys[inv_act]
    probs_log = torch.softmax(V4_LOGIT_CAP * torch.tanh((V4_B2_GAIN * log_ordered) / V4_LOGIT_CAP), dim=-1)
    if float(eps_exp) > 0.0:
        probs_log = (1.0 - float(eps_exp)) * probs_log + (float(eps_exp) / float(V4_ACTION_DIM))
    cdf = torch.cumsum(probs_log, dim=-1)
    a_log = int((draw_u >= cdf[:-1]).sum().item())
    a_phys = int(inv_act[a_log].item())
    probs_phys = torch.zeros_like(probs_log)
    probs_phys[inv_act] = probs_log
    return a_log, a_phys, probs_phys


@torch.no_grad()
def eager_v4_compress_train_block(
    params: dict[str, torch.Tensor],
    state: dict[str, Any],
    *,
    x1_ext: torch.Tensor,
    x2_ext: torch.Tensor,
    tgt: torch.Tensor,
    gap_ticks: torch.Tensor,
    draws: torch.Tensor,
    shuf_r: torch.Tensor | None,
    xi1: torch.Tensor | None,
    xi2: torch.Tensor | None,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    s1_ticks: int = 2,
    delay_ticks: int = 2,
    s2_ticks: int = 2,
    sigma_eff: float = 0.20,
    use_meta_plasticity: bool = True,
    fixed_alpha_f: float = V4_B2_FIXED_ALPHA_F,
    fixed_eta_f: float = V4_B2_FIXED_ETA_F,
    use_slow: bool = True,
    use_fast: bool = True,
) -> dict[str, torch.Tensor]:
    """Execute one unbroken `24`-visit continuous-time Wave B2 training block on `K=1`."""
    dev = params["W_loc"].device
    v_n = int(tgt.shape[0])
    pp = port_perm.to(device=dev, dtype=torch.long) if port_perm is not None else torch.arange(V4_PORTS, device=dev)
    ap = action_perm.to(device=dev, dtype=torch.long) if action_perm is not None else torch.arange(V4_ACTION_DIM, device=dev)
    inv_act = torch.argsort(ap)

    w_loc = params["W_loc"]
    idx_cross = params["idx_cross"]
    u_h = params["U_h"]
    w_ah = params["W_ah"]
    b_a = params["b_a"]

    h = state["h"]
    h_ema = state["h_ema"]
    f_mat = state["F"]
    scalars = state["scalars"]
    r_base = float(scalars[0].item())
    slow_r_base = float(scalars[1].item())
    r_ext_ema = float(scalars[2].item())
    slow_r_ema = float(scalars[3].item())
    shock_ema = float(scalars[4].item())
    init_flag = int(state["init_flag"][0].item())

    g_wloc = torch.zeros_like(w_loc)
    g_wcross = torch.zeros_like(params["W_cross"])
    g_uh = torch.zeros_like(u_h)
    g_bh = torch.zeros_like(params["b_h"])
    g_wah = torch.zeros_like(w_ah)
    g_ba = torch.zeros_like(b_a)
    cov_x = torch.zeros((V4_PORTS, V4_PORTS), device=dev, dtype=torch.float32)
    cov_h = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)
    cov_h_dec = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)

    ep_hits = 0.0
    ep_slow_r = 0.0
    ones1 = torch.ones((1,), device=dev, dtype=torch.float32)

    def _acc_cov_h(target: torch.Tensor, h_vec: torch.Tensor) -> None:
        aug = torch.cat([h_vec, ones1])
        target.add_(torch.outer(aug, aug))

    def _acc_reinforce(
        v_noise: torch.Tensor,
        sc: float,
        h_sum_v: torch.Tensor,
        x_vec: torch.Tensor | None,
        n_ticks: int,
    ) -> None:
        vn_blk = v_noise.reshape(V4_N_BLOCKS, V4_BLOCK_SIZE, 1)
        hs_blk = h_sum_v.reshape(V4_N_BLOCKS, 1, V4_BLOCK_SIZE)
        g_wloc.add_(sc * torch.bmm(vn_blk, hs_blk))
        g_bh.add_(sc * float(n_ticks) * v_noise)
        if x_vec is not None:
            g_uh.add_(sc * float(n_ticks) * torch.outer(v_noise, x_vec))

    for v in range(v_n):
        # 1. Inter-visit continuous gap (NO h reset, NO covariance accumulation)
        gt = int(gap_ticks[v].item())
        for _ in range(gt):
            h.copy_(_recurrent_step_single(params, h, None, None))

        x1_raw = torch.zeros((V4_PORTS,), device=dev, dtype=torch.float32)
        x1_raw[:V4_P_EXT] = x1_ext[v]
        x1 = x1_raw[pp]
        cov_x.add_(float(s1_ticks) * torch.outer(x1, x1))
        ux1 = u_h @ x1

        v_n1 = xi1[v] if (use_slow and xi1 is not None and sigma_eff > 1e-4) else torch.zeros_like(h)
        v_n2 = xi2[v] if (use_slow and xi2 is not None and sigma_eff > 1e-4) else torch.zeros_like(h)

        # 2. Stage 1 stimulus ticks
        h_sum1 = torch.zeros_like(h)
        h_cross1 = torch.zeros_like(params["W_cross"])
        for _ in range(s1_ticks):
            hp = h.clone()
            _acc_cov_h(cov_h, hp)
            h_sum1.add_(hp)
            h_cross1.add_(hp[idx_cross])
            h.copy_(_recurrent_step_single(params, hp, ux1, v_n1))

        # 3. Delay ticks between Stage 1 and Stage 2 (noise v_n1 carried across delay)
        h_delay_sum1 = torch.zeros_like(h)
        h_delay_cross1 = torch.zeros_like(params["W_cross"])
        for _ in range(delay_ticks):
            hp = h.clone()
            _acc_cov_h(cov_h, hp)
            h_delay_sum1.add_(hp)
            h_delay_cross1.add_(hp[idx_cross])
            h.copy_(_recurrent_step_single(params, hp, None, v_n1))

        # 4. Stage 2 stimulus ticks
        x2_raw = torch.zeros((V4_PORTS,), device=dev, dtype=torch.float32)
        x2_raw[:V4_P_EXT] = x2_ext[v]
        x2 = x2_raw[pp]
        cov_x.add_(float(s2_ticks) * torch.outer(x2, x2))
        ux2 = u_h @ x2

        h_sum2 = torch.zeros_like(h)
        h_cross2 = torch.zeros_like(params["W_cross"])
        for _ in range(s2_ticks):
            hp = h.clone()
            _acc_cov_h(cov_h, hp)
            h_sum2.add_(hp)
            h_cross2.add_(hp[idx_cross])
            h.copy_(_recurrent_step_single(params, hp, ux2, v_n2))
        h_dec = h.clone()
        _acc_cov_h(cov_h, h_dec)
        _acc_cov_h(cov_h_dec, h_dec)

        # 5. Decision & readouts
        if init_flag == 0:
            h_ema.copy_(h_dec)
        else:
            h_ema.mul_(0.82).add_(h_dec, alpha=0.18)
        kn = adaptive_mean_relu_key(h_dec, h_ema)
        slow_phys = w_ah @ h_dec + b_a
        fast_phys = (f_mat @ kn) if use_fast else torch.zeros_like(slow_phys)
        logits_tot = slow_phys + fast_phys
        eps_exp = 0.06 if shock_ema > 0.45 else 0.0
        a_log, a_phys, probs_phys = _sample_action_single(logits_tot, inv_act, float(draws[v].item()), eps_exp=eps_exp)

        hit = 1.0 if a_log == int(tgt[v].item()) else 0.0
        ep_hits += hit
        r_ext = float(shuf_r[v].item()) if shuf_r is not None else (2.0 * hit - 1.0)

        slow_log = slow_phys[inv_act]
        slow_act = int(torch.argmax(slow_log).item())
        r_slow = r_ext if (slow_act == a_log) else -r_ext
        ep_slow_r += r_slow

        adv_tot = r_ext - r_base
        adv_slow = r_slow - slow_r_base
        r_base = 0.94 * r_base + 0.06 * r_ext
        slow_r_base = 0.94 * slow_r_base + 0.06 * r_slow
        r_ext_ema = 0.96 * r_ext_ema + 0.04 * r_ext
        slow_r_ema = 0.975 * slow_r_ema + 0.025 * r_slow

        slow_p = torch.softmax(V4_LOGIT_CAP * torch.tanh((V4_B2_GAIN * slow_phys) / V4_LOGIT_CAP), dim=-1)
        p_slow_ch = float(slow_p[a_phys].item())
        s_slow = r_ext * (2.0 * p_slow_ch - 1.0)
        u_v = max(0.0, min(1.40, 0.85 - s_slow))
        if init_flag == 0:
            shock_ema = u_v
            init_flag = 1
        else:
            shock_ema = 0.85 * shock_ema + 0.15 * u_v

        if use_meta_plasticity:
            alpha_f_eff = max(0.78, min(0.85, 0.85 - 0.05 * shock_ema))
            eta_f_eff = max(0.30, min(3.20, 0.30 + 4.8 * max(0.0, shock_ema - 0.28)))
        else:
            alpha_f_eff = float(fixed_alpha_f)
            eta_f_eff = float(fixed_eta_f)

        # 6. Local node-perturbation & motor updates
        if use_slow:
            if sigma_eff > 1e-4:
                inv_sig = 1.0 / (2.5 * sigma_eff * sigma_eff)
                sc = (0.5 * adv_tot + 0.5 * adv_slow) * inv_sig
                _acc_reinforce(v_n1, sc, h_sum1 + h_delay_sum1, x1, s1_ticks)
                g_bh.add_(sc * float(delay_ticks) * v_n1)
                g_wcross.add_(sc * v_n1.unsqueeze(1) * (h_cross1 + h_delay_cross1))

                _acc_reinforce(v_n2, sc, h_sum2, x2, s2_ticks)
                g_wcross.add_(sc * v_n2.unsqueeze(1) * h_cross2)

            m = zero_sum_softmax_motor_grad(r_ext, a_phys, slow_p, neg_uniform_mix=0.25)
            g_wah.add_(torch.outer(m, h_dec))
            g_ba.add_(m)

        if use_fast:
            fk = f_mat @ kn
            eff = zero_sum_fast_eff_target(r_ext, a_phys, probs_phys, neg_uniform_mix=0.25)
            f_mat.mul_(alpha_f_eff).add_(torch.outer(eta_f_eff * eff - fk, kn), alpha=0.85)

            if use_slow and r_ext > 0.0 and r_ext_ema > 0.50 and slow_r_ema > 0.15:
                fk_now = f_mat @ kn
                room = torch.clamp(2.2 - torch.sign(fk_now) * slow_phys, min=0.0, max=2.5) / 2.5
                f2s = torch.clamp(fk_now, min=-2.0, max=2.0) * room
                g_wah.add_(0.75 * torch.outer(f2s, h_dec))
                g_ba.add_(0.75 * f2s)

    if use_fast:
        f_mat.mul_(0.85)

    scalars[0] = r_base
    scalars[1] = slow_r_base
    scalars[2] = r_ext_ema
    scalars[3] = slow_r_ema
    scalars[4] = shock_ema
    state["init_flag"][0] = init_flag

    inv_v = 1.0 / float(v_n)
    return {
        "g_W_loc": g_wloc * inv_v,
        "g_W_cross": g_wcross * inv_v,
        "g_U_h": g_uh * inv_v,
        "g_b_h": g_bh * inv_v,
        "g_W_ah": g_wah * inv_v,
        "g_b_a": g_ba * inv_v,
        "cov_x": cov_x,
        "cov_h": cov_h,
        "cov_h_dec": cov_h_dec,
        "ep_hits": torch.tensor(ep_hits, device=dev, dtype=torch.float32),
        "ep_slow_r": torch.tensor(ep_slow_r, device=dev, dtype=torch.float32),
    }


@torch.no_grad()
def eager_v4_compress_eval_batch(
    params: dict[str, torch.Tensor],
    *,
    x1_ext: torch.Tensor,
    x2_ext: torch.Tensor,
    tgt: torch.Tensor,
    is_opp: torch.Tensor,
    gap_ticks: torch.Tensor,
    draws: torch.Tensor,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    s1_ticks: int = 2,
    delay_ticks: int = 2,
    s2_ticks: int = 2,
    use_meta_plasticity: bool = True,
    fixed_alpha_f: float = V4_B2_FIXED_ALPHA_F,
    fixed_eta_f: float = V4_B2_FIXED_ETA_F,
    use_fast: bool = True,
    ablate: str | None = None,
    ctx_id: torch.Tensor | None = None,
) -> dict[str, float]:
    """Evaluate `params` across `(lives, visits)` continuous-time episodes with causal ablations."""
    if ablate not in (None, "zero_F", "zero_h_delay"):
        raise ValueError(f"Unsupported ablation {ablate!r}")
    dev = params["W_loc"].device
    lives, visits = int(tgt.shape[0]), int(tgt.shape[1])
    pp = port_perm.to(device=dev, dtype=torch.long) if port_perm is not None else torch.arange(V4_PORTS, device=dev)
    ap = action_perm.to(device=dev, dtype=torch.long) if action_perm is not None else torch.arange(V4_ACTION_DIM, device=dev)
    inv_act = torch.argsort(ap)
    fast_active = bool(use_fast and ablate != "zero_F")

    w_loc = params["W_loc"]
    w_cross = params["W_cross"]
    idx_cross = params["idx_cross"]
    u_h = params["U_h"]
    b_h = params["b_h"]
    w_ah = params["W_ah"]
    b_a = params["b_a"]
    tau_h = params["tau_h"]

    h = torch.zeros((lives, V4_H_DIM), device=dev, dtype=torch.float32)
    h_ema = torch.zeros((lives, V4_H_DIM), device=dev, dtype=torch.float32)
    f_mat = torch.zeros((lives, V4_ACTION_DIM, V4_H_DIM), device=dev, dtype=torch.float32)
    shock_ema = torch.zeros((lives,), device=dev, dtype=torch.float32)

    acc_sum = 0.0
    opp_hits = 0.0
    opp_cnt = 0.0
    kn_hist: list[torch.Tensor] = []

    def _batch_step(h_cur: torch.Tensor, ux_b: torch.Tensor | None) -> torch.Tensor:
        hb = h_cur.reshape(lives, V4_N_BLOCKS, V4_BLOCK_SIZE)
        rl = torch.einsum("bij,lbj->lbi", w_loc, hb).reshape(lives, V4_H_DIM)
        rc = (w_cross.unsqueeze(0) * h_cur[:, idx_cross]).sum(dim=-1)
        pre = rl + rc + b_h.unsqueeze(0)
        if ux_b is not None:
            pre = pre + ux_b
        return (1.0 - tau_h.unsqueeze(0)) * h_cur + tau_h.unsqueeze(0) * torch.tanh(pre)

    max_gap = int(gap_ticks.max().item()) if gap_ticks.numel() > 0 else 0
    for v in range(visits):
        for tk in range(max_gap):
            active = (tk < gap_ticks[:, v]).unsqueeze(-1)
            h_next = _batch_step(h, None)
            h = torch.where(active, h_next, h)

        x1_raw = torch.zeros((lives, V4_PORTS), device=dev, dtype=torch.float32)
        x1_raw[:, :V4_P_EXT] = x1_ext[:, v]
        x1 = x1_raw[:, pp]
        ux1 = x1 @ u_h.transpose(0, 1)
        for _ in range(s1_ticks):
            h = _batch_step(h, ux1)

        for _ in range(delay_ticks):
            if ablate == "zero_h_delay":
                h.zero_()
            else:
                h = _batch_step(h, None)
        if ablate == "zero_h_delay":
            h.zero_()

        x2_raw = torch.zeros((lives, V4_PORTS), device=dev, dtype=torch.float32)
        x2_raw[:, :V4_P_EXT] = x2_ext[:, v]
        x2 = x2_raw[:, pp]
        ux2 = x2 @ u_h.transpose(0, 1)
        for _ in range(s2_ticks):
            h = _batch_step(h, ux2)

        h_ema = h.clone() if v == 0 else (0.82 * h_ema + 0.18 * h)
        kn = adaptive_mean_relu_key(h, h_ema)
        if v >= 4:
            kn_hist.append(kn[0].clone())
        slow = h @ w_ah.transpose(0, 1) + b_a.unsqueeze(0)
        fast = torch.einsum("lah,lh->la", f_mat, kn) if fast_active else torch.zeros_like(slow)
        logits_log = (slow + fast)[:, inv_act]
        p_log = torch.softmax(V4_LOGIT_CAP * torch.tanh((V4_B2_GAIN * logits_log) / V4_LOGIT_CAP), dim=-1)
        cdf = torch.cumsum(p_log, dim=-1)
        a_log = (draws[:, v].unsqueeze(-1) >= cdf[:, :-1]).sum(dim=-1)
        a_phys = inv_act[a_log]

        hit = (a_log == tgt[:, v]).to(torch.float32)
        acc_sum += float(hit.sum().item())
        opp_m = is_opp[:, v].to(torch.float32)
        opp_hits += float((hit * opp_m).sum().item())
        opp_cnt += float(opp_m.sum().item())

        r_ext = 2.0 * hit - 1.0
        p_phys = torch.zeros_like(p_log)
        p_phys[:, inv_act] = p_log
        pslow_phys = torch.softmax(V4_LOGIT_CAP * torch.tanh((V4_B2_GAIN * slow) / V4_LOGIT_CAP), dim=-1)
        p_slow_ch = pslow_phys[torch.arange(lives, device=dev), a_phys]
        s_slow = r_ext * (2.0 * p_slow_ch - 1.0)
        u_v = torch.clamp(0.85 - s_slow, min=0.0, max=1.40)
        shock_ema = u_v if v == 0 else (0.85 * shock_ema + 0.15 * u_v)

        if fast_active:
            if use_meta_plasticity:
                alpha_f = torch.clamp(0.85 - 0.05 * shock_ema, min=0.78, max=0.85).view(lives, 1, 1)
                eta_f = torch.clamp(0.30 + 4.8 * torch.clamp(shock_ema - 0.28, min=0.0), min=0.30, max=3.20).view(lives, 1)
            else:
                alpha_f = torch.full((lives, 1, 1), float(fixed_alpha_f), device=dev)
                eta_f = torch.full((lives, 1), float(fixed_eta_f), device=dev)
            fk = torch.einsum("lah,lh->la", f_mat, kn)
            eff = zero_sum_fast_eff_target(r_ext, a_phys, p_phys, neg_uniform_mix=0.20)
            f_mat = f_mat * alpha_f + 0.85 * (eta_f * eff - fk).unsqueeze(-1) * kn.unsqueeze(-2)

    cos_kn = 0.0
    if len(kn_hist) >= 2:
        kstack = torch.stack(kn_hist, dim=0)
        sims = (kstack @ kstack.transpose(0, 1)).clamp(-1.0, 1.0)
        if ctx_id is not None and int(ctx_id.shape[1]) >= visits:
            c0 = ctx_id[0, 4:visits]
            diff_mask = c0.unsqueeze(1) != c0.unsqueeze(0)
            mask = diff_mask.to(torch.float32) if bool(diff_mask.any().item()) else (1.0 - torch.eye(kstack.shape[0], device=dev))
        else:
            mask = 1.0 - torch.eye(kstack.shape[0], device=dev)
        cos_kn = float((sims.abs() * mask).sum().item() / mask.sum().clamp_min(1.0).item())

    denom = float(lives * visits)
    return {
        "acc": acc_sum / denom,
        "opp_acc": opp_hits / max(1.0, opp_cnt),
        "cos_kn": cos_kn,
    }


def _evaluate_v4_b2(
    world: Compress20EraWorld,
    params: dict[str, torch.Tensor],
    *,
    runner: Any | None,
    use_fast: bool,
    eval_rng: torch.Generator,
    n_eps: int = 64,
    visits: int = V4_B2_BLOCK_VISITS,
) -> dict[str, Any]:
    def _eval_one(era_id: int, ablate: str | None) -> dict[str, float]:
        ep = world.sample_episodes(era_id, n_eps, visits, eval_rng, shuffled=False)
        kw = {
            "x1_ext": ep["x1_ext"],
            "x2_ext": ep["x2_ext"],
            "tgt": ep["tgt"],
            "is_opp": ep["is_opp"],
            "gap_ticks": ep["gap_ticks"],
            "draws": ep["draws"],
            "port_perm": world.port_perm,
            "action_perm": world.action_perm,
            "s1_ticks": world.s1_ticks,
            "delay_ticks": world.delay_ticks,
            "s2_ticks": world.s2_ticks,
            "use_meta_plasticity": True,
            "use_fast": use_fast,
            "ablate": ablate,
            "ctx_id": ep["ctx_id"],
        }
        return runner.eval_batch(params, **kw) if runner is not None else eager_v4_compress_eval_batch(params, **kw)

    r_norm = [_eval_one(e, None) for e in range(V4_B2_N_ERAS)]
    r_zf = [_eval_one(e, "zero_F") for e in range(V4_B2_N_ERAS)]
    r_zhd = {e: _eval_one(e, "zero_h_delay") for e in world.delay_eras}

    accs = [r["acc"] for r in r_norm]
    zf_accs = [r["acc"] for r in r_zf]
    sem_accs = [accs[e] for e in world.sem_eras]
    delay_accs = [accs[e] for e in world.delay_eras]
    dyn_accs = [accs[e] for e in world.dyn_eras]
    opp_dyns = [r_norm[e]["opp_acc"] for e in world.dyn_eras]
    cos_dyns = [r_norm[e]["cos_kn"] for e in world.dyn_eras]

    return {
        "ret_all20_mean": round(float(np.mean(accs)), 4),
        "ret_early10_mean": round(float(np.mean(accs[:10])), 4),
        "ret_late10_mean": round(float(np.mean(accs[10:])), 4),
        "ret_worst_era": round(float(min(accs)), 4),
        "ret_worst_sem_era": round(float(min(sem_accs)), 4),
        "ret_sem12_mean": round(float(np.mean(sem_accs)), 4),
        "ret_delay4_mean": round(float(np.mean(delay_accs)), 4),
        "ret_dyn4_mean": round(float(np.mean(dyn_accs)), 4),
        "opp_dyn4_mean": round(float(np.mean(opp_dyns)), 4),
        "zF_all20_mean": round(float(np.mean(zf_accs)), 4),
        "zF_sem12_mean": round(float(np.mean([zf_accs[e] for e in world.sem_eras])), 4),
        "zF_delay4_mean": round(float(np.mean([zf_accs[e] for e in world.delay_eras])), 4),
        "zhd_delay4_mean": round(float(np.mean([r_zhd[e]["acc"] for e in world.delay_eras])), 4),
        "zF_dyn4_mean": round(float(np.mean([zf_accs[e] for e in world.dyn_eras])), 4),
        "cos_kn_dyn4": round(float(np.mean(cos_dyns)), 4),
        "per_era_acc": [round(a, 4) for a in accs],
    }


def _extract_diag_subblocks(cov_h_full: torch.Tensor) -> torch.Tensor:
    blocks = []
    for mb in range(V4_N_BLOCKS):
        s0 = mb * V4_BLOCK_SIZE
        idx = list(range(s0, s0 + V4_BLOCK_SIZE)) + [V4_H_DIM]
        blocks.append(cov_h_full[idx][:, idx])
    return torch.stack(blocks, dim=0)


def run_v4_b2_single_life(
    *,
    arm: str = "v4_b2_compress_orth",
    seed: int = 4201,
    variant: str = "standard",
    block_visits: int = V4_B2_BLOCK_VISITS,
    use_orth: bool = True,
    use_compress: bool = True,
    use_mod_route: bool = True,
    use_ewc: bool = False,
    decay_gamma: float = 1.0,
    ewc_lambda: float = FROZEN_EWC_LAMBDA,
    ewc_gamma: float = FROZEN_EWC_GAMMA,
    use_fast: bool = True,
    use_slow: bool = True,
    permute_ports: bool = False,
    permute_actions: bool = False,
    shuffled_reward: bool = False,
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Run one unbroken `K=1` continuous-time 20-era life for Wave B2."""
    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    runner = None
    if backend in ("auto", "fused") and dev.type == "cuda":
        try:
            from .self_evolving_v4_compress_cuda import FusedV4CompressRunner, cuda_v4_compress_available

            if cuda_v4_compress_available(dev):
                runner = FusedV4CompressRunner(dev)
        except Exception:
            runner = None
    if backend == "fused" and runner is None:
        raise RuntimeError("Fused CUDA V4 compress backend requested but unavailable")

    world = Compress20EraWorld(
        variant=variant,
        seed=7000 + int(seed),
        permute_ports=permute_ports,
        permute_actions=permute_actions,
        device=dev,
    )
    params = init_v4_organism(int(seed), device=dev)
    state = init_v4_compress_state(device=dev)
    m_buf, v_buf = init_v4_adam_state(device=dev)
    adam_t = 0

    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    life_rng = torch.Generator(device=rng_dev).manual_seed(12000 + int(seed))
    eval_rng = torch.Generator(device=rng_dev).manual_seed(82000 + int(seed))

    cov_x_mod = torch.zeros((V4_N_BLOCKS, V4_PORTS, V4_PORTS), device=dev, dtype=torch.float32)
    cov_h_loc = torch.zeros((V4_N_BLOCKS, V4_BLOCK_SIZE + 1, V4_BLOCK_SIZE + 1), device=dev, dtype=torch.float32)
    cov_h_full = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)
    cov_x_global = torch.zeros((V4_PORTS, V4_PORTS), device=dev, dtype=torch.float32)

    if use_compress:
        proj_kw = {"k_keep_x": None, "k_keep_loc": 10, "k_keep_full": 36, "floor_frac": 0.0, "beta_x": 100.0, "beta_h": 45.0}
    else:
        proj_kw = {"k_keep_x": None, "k_keep_loc": None, "k_keep_full": None, "floor_frac": 0.0, "beta_x": 100.0, "beta_h": 45.0}

    projectors = compute_v4_compressed_projectors(cov_x_mod, cov_h_loc, cov_h_full, params["idx_cross"], **proj_kw)
    mod_gate_ema = torch.full((V4_N_BLOCKS,), 0.25, device=dev, dtype=torch.float32)

    ewc_keys = ("W_loc", "W_cross", "U_h", "b_h", "W_ah", "b_a")
    if use_ewc:
        omega = {k: torch.zeros_like(params[k]) for k in ewc_keys}
        theta_star = {k: params[k].clone() for k in ewc_keys}
    else:
        omega = None
        theta_star = None

    visits_executed = 0
    era_end: dict[int, float] = {}
    t0 = time.perf_counter()

    for era_id, n_blk in enumerate(world.era_blocks):
        era_acc = []
        for blk_idx in range(int(n_blk)):
            ep = world.sample_episodes(era_id, 1, block_visits, life_rng, shuffled=shuffled_reward)
            slow_r_ema = float(state["scalars"][3].item())
            sigma_eff = 0.20 * max(0.0, min(1.0, 1.0 - max(0.0, slow_r_ema) / 0.72)) if use_slow else 0.0
            xi1 = (
                torch.randn((block_visits, V4_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32).to(dev)
                * sigma_eff
            )
            xi2 = (
                torch.randn((block_visits, V4_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32).to(dev)
                * sigma_eff
            )
            kw = {
                "x1_ext": ep["x1_ext"][0],
                "x2_ext": ep["x2_ext"][0],
                "tgt": ep["tgt"][0],
                "gap_ticks": ep["gap_ticks"][0],
                "draws": ep["draws"][0],
                "shuf_r": ep["shuf_r"][0] if ep["shuf_r"] is not None else None,
                "xi1": xi1,
                "xi2": xi2,
                "port_perm": world.port_perm,
                "action_perm": world.action_perm,
                "s1_ticks": world.s1_ticks,
                "delay_ticks": world.delay_ticks,
                "s2_ticks": world.s2_ticks,
                "sigma_eff": sigma_eff,
                "use_meta_plasticity": True,
                "use_slow": use_slow,
                "use_fast": use_fast,
            }
            res = (
                runner.train_block(params, state, **kw)
                if runner is not None
                else eager_v4_compress_train_block(params, state, **kw)
            )
            visits_executed += block_visits
            era_acc.append(float(res["ep_hits"].item()) / float(block_visits))

            if use_slow:
                adam_t += 1
                mod_w = None
                ewc_pen = (
                    {k: -float(ewc_lambda) * omega[k] * (params[k] - theta_star[k]) for k in ewc_keys}
                    if (use_ewc and omega is not None and theta_star is not None)
                    else None
                )
                step_info = apply_v4_modular_orth_adam_step(
                    res,
                    params,
                    m_buf,
                    v_buf,
                    projectors,
                    adam_t=adam_t,
                    use_orth=use_orth,
                    mod_weights=mod_w,
                    ewc_penalty=ewc_pen,
                )
                if use_mod_route and float(state["scalars"][3].item()) < 0.60:
                    mod_aff = step_info["mod_aff"]
                    aff_z = (mod_aff - mod_aff.mean()) / (mod_aff.std(unbiased=False) + 1e-4)
                    route_z = 6.0 * projectors["free_cap_mod"] + 1.2 * aff_z
                    mod_gate_ema = 0.75 * mod_gate_ema + 0.25 * torch.softmax(route_z, dim=0)

            slow_r_ema = float(state["scalars"][3].item())
            ep_slow = float(res["ep_slow_r"].item()) / float(block_visits)
            is_consolidated = bool(slow_r_ema > 0.60 and ep_slow > 0.55)

            if use_ewc and omega is not None and theta_star is not None and is_consolidated:
                for k in ewc_keys:
                    gk = res[f"g_{k}"]
                    omega[k] = (omega[k] * float(ewc_gamma) + gk * gk).clamp_max(50.0)
                    theta_star[k] = 0.85 * theta_star[k] + 0.15 * params[k]

            decayed_now = False
            if use_orth and decay_gamma < 1.0:
                cov_x_global.mul_(float(decay_gamma))
                cov_h_full.mul_(float(decay_gamma))
                decayed_now = True

            if use_orth and is_consolidated:
                x_denom = float(block_visits * world.s2_ticks)
                tot_ticks = float(block_visits * (world.s1_ticks + world.delay_ticks + world.s2_ticks + 1))
                cov_x_norm = res["cov_x"] / max(1.0, x_denom)
                cov_h_norm = res["cov_h"] / max(1.0, tot_ticks)
                cov_h_dec_norm = res["cov_h_dec"] / float(block_visits)

                if use_compress:
                    dx = denoise_block_cov(cov_x_norm, max_rank=3, rel_floor=0.06)
                    dh = denoise_block_cov(cov_h_norm, max_rank=3, rel_floor=0.06)
                    dh_dec = denoise_block_cov(cov_h_dec_norm, max_rank=3, rel_floor=0.06)
                else:
                    dx = cov_x_norm
                    dh = cov_h_norm
                    dh_dec = cov_h_dec_norm

                if use_mod_route:
                    w_raw = mod_gate_ema * mod_gate_ema
                    w_cons = 0.15 + 0.85 * (w_raw / w_raw.max().clamp_min(1e-6))
                    cov_x_mod = cov_x_mod + 0.045 * w_cons.view(V4_N_BLOCKS, 1, 1) * dx.unsqueeze(0)
                    dh_sub = _extract_diag_subblocks(dh)
                    cov_h_loc = cov_h_loc + 0.025 * w_cons.view(V4_N_BLOCKS, 1, 1) * dh_sub
                    cov_h_full = cov_h_full + 0.022 * (0.5 * dh + 0.5 * dh_dec)
                    projectors = compute_v4_compressed_projectors(
                        cov_x_mod, cov_h_loc, cov_h_full, params["idx_cross"], **proj_kw
                    )
                    cov_x_mod = projectors["cov_x_mod_c"]
                    cov_h_loc = projectors["cov_h_loc_c"]
                    cov_h_full = projectors["cov_h_full_c"]
                else:
                    cov_x_global = cov_x_global + 0.045 * dx
                    cov_h_full = cov_h_full + 0.022 * (0.5 * dh + 0.5 * dh_dec)
                    cov_x_mod = cov_x_global.unsqueeze(0).expand(V4_N_BLOCKS, V4_PORTS, V4_PORTS).clone()
                    cov_h_loc = _extract_diag_subblocks(cov_h_full)
                    projectors = compute_v4_compressed_projectors(
                        cov_x_mod, cov_h_loc, cov_h_full, params["idx_cross"], **proj_kw
                    )
                    cov_x_global = projectors["cov_x_mod_c"][0]
                    cov_h_full = projectors["cov_h_full_c"]
            elif decayed_now and (blk_idx % 4 == 3 or blk_idx == int(n_blk) - 1):
                cov_x_mod = cov_x_global.unsqueeze(0).expand(V4_N_BLOCKS, V4_PORTS, V4_PORTS).clone()
                cov_h_loc = _extract_diag_subblocks(cov_h_full)
                projectors = compute_v4_compressed_projectors(
                    cov_x_mod, cov_h_loc, cov_h_full, params["idx_cross"], **proj_kw
                )

        era_end[era_id] = round(float(np.mean(era_acc[-min(4, len(era_acc)) :])), 4)

    ev = _evaluate_v4_b2(
        world,
        params,
        runner=runner,
        use_fast=use_fast,
        eval_rng=eval_rng,
        n_eps=64,
        visits=block_visits,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = round(time.perf_counter() - t0, 2)

    if use_orth:
        eff_rank_x_mean = round(float(projectors["eff_rank_x_mean"]), 4)
        eff_rank_h_full = round(float(projectors["eff_rank_h_full"]), 4)
        free_cap_loc_min = round(float(projectors["free_cap_loc"].min().item()), 4)
    else:
        eff_rank_x_mean = 0.0
        eff_rank_h_full = 0.0
        free_cap_loc_min = 1.0

    return {
        "arm": arm,
        "variant": variant,
        "seed": int(seed),
        "clone_count": 1,
        "param_count": count_v4_params(params),
        "visits_executed": visits_executed,
        "elapsed_s": elapsed_s,
        "backend": "fused_cuda" if runner is not None else "eager",
        "eff_rank_x_mean": eff_rank_x_mean,
        "eff_rank_h_full": eff_rank_h_full,
        "free_cap_loc_min": free_cap_loc_min,
        "mod_gate_end": [round(float(x), 4) for x in mod_gate_ema.tolist()],
        "era_end": era_end,
        **ev,
    }


def run_v4_b2_arm(
    arm: str,
    seed: int,
    *,
    variant: str = "standard",
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Dispatch one arm name in `V4_B2_ARMS`."""
    if arm not in V4_B2_ARMS:
        raise ValueError(f"Unknown V4 B2 arm {arm!r}")
    cfg: dict[str, Any] = {
        "arm": arm,
        "seed": int(seed),
        "variant": variant,
        "device_choice": device_choice,
        "backend": backend,
        "use_orth": True,
        "use_compress": True,
        "use_mod_route": True,
        "use_ewc": False,
        "decay_gamma": 1.0,
        "permute_ports": False,
        "permute_actions": False,
        "shuffled_reward": False,
    }
    if arm == "v4_b2_static_orth":
        cfg["use_compress"] = False
        cfg["use_mod_route"] = False
    elif arm == "v4_b2_uniform_decay_orth":
        cfg["use_compress"] = False
        cfg["use_mod_route"] = False
        cfg["decay_gamma"] = FROZEN_DECAY_GAMMA
    elif arm == "v4_b2_diag_ewc":
        cfg["use_orth"] = False
        cfg["use_compress"] = False
        cfg["use_mod_route"] = False
        cfg["use_ewc"] = True
    elif arm == "v4_b2_no_mod_route":
        cfg["use_mod_route"] = False
    elif arm == "v4_b2_no_orth":
        cfg["use_orth"] = False
        cfg["use_compress"] = False
        cfg["use_mod_route"] = False
    elif arm == "v4_b2_dual_perm":
        cfg["permute_ports"] = True
        cfg["permute_actions"] = True
    elif arm == "v4_b2_shuffled_reward":
        cfg["shuffled_reward"] = True
    return run_v4_b2_single_life(**cfg)


def summarize_v4_b2_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize Wave B2 runs with 95% Student-t CIs and exact sign-permutation tests vs `v4_b2_compress_orth`."""
    stats = compute_ci95_and_paired_stats(runs, baseline_arm="v4_b2_compress_orth", fields=V4_B2_METRICS)
    summary: dict[str, Any] = {}
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)
    for arm, rows in by_arm.items():
        summary[arm] = {
            "n": len(rows),
            "param_count": rows[0]["param_count"],
            "visits_mean": round(float(np.mean([r["visits_executed"] for r in rows])), 1),
            **{f: round(float(np.mean([r[f] for r in rows])), 4) for f in V4_B2_METRICS},
        }
    return {"summary": summary, **stats}


def _run_dev_tune(seeds: tuple[int, ...] = (4001, 4002), device_choice: str = "auto") -> dict[str, Any]:
    """Grid-search fair decay and EWC baselines on `standard` dev seeds before freezing."""
    decay_results = []
    for gamma in (0.985, 0.992, 0.996, 0.9985, 0.9995):
        rows = [
            run_v4_b2_single_life(
                arm="v4_b2_uniform_decay_orth",
                seed=s,
                variant="standard",
                use_orth=True,
                use_compress=False,
                use_mod_route=False,
                decay_gamma=gamma,
                device_choice=device_choice,
            )
            for s in seeds
        ]
        score = float(np.mean([r["ret_all20_mean"] + 0.5 * r["ret_worst_sem_era"] for r in rows]))
        decay_results.append({
            "decay_gamma": gamma,
            "score": round(score, 4),
            "ret_all20_mean": round(float(np.mean([r["ret_all20_mean"] for r in rows])), 4),
            "ret_worst_sem_era": round(float(np.mean([r["ret_worst_sem_era"] for r in rows])), 4),
            "ret_early10_mean": round(float(np.mean([r["ret_early10_mean"] for r in rows])), 4),
            "ret_late10_mean": round(float(np.mean([r["ret_late10_mean"] for r in rows])), 4),
        })
    decay_results.sort(key=lambda d: d["score"], reverse=True)

    ewc_results = []
    for lam in (0.2, 1.0, 4.0):
        for gam in (0.99, 0.998, 1.0):
            rows = [
                run_v4_b2_single_life(
                    arm="v4_b2_diag_ewc",
                    seed=s,
                    variant="standard",
                    use_orth=False,
                    use_compress=False,
                    use_mod_route=False,
                    use_ewc=True,
                    ewc_lambda=lam,
                    ewc_gamma=gam,
                    device_choice=device_choice,
                )
                for s in seeds
            ]
            score = float(np.mean([r["ret_all20_mean"] + 0.5 * r["ret_worst_sem_era"] for r in rows]))
            ewc_results.append({
                "ewc_lambda": lam,
                "ewc_gamma": gam,
                "score": round(score, 4),
                "ret_all20_mean": round(float(np.mean([r["ret_all20_mean"] for r in rows])), 4),
                "ret_worst_sem_era": round(float(np.mean([r["ret_worst_sem_era"] for r in rows])), 4),
                "ret_early10_mean": round(float(np.mean([r["ret_early10_mean"] for r in rows])), 4),
                "ret_late10_mean": round(float(np.mean([r["ret_late10_mean"] for r in rows])), 4),
            })
    ewc_results.sort(key=lambda d: d["score"], reverse=True)

    return {
        "best_decay": decay_results[0],
        "decay_grid": decay_results,
        "best_ewc": ewc_results[0],
        "ewc_grid": ewc_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave B2 V4 20-era continual compression benchmark.")
    parser.add_argument("--mode", choices=("dev-check", "dev-tune", "run-suite"), default="dev-check")
    parser.add_argument("--variant", choices=("standard", "holdout"), default="standard")
    parser.add_argument("--seeds", type=str, default="4001,4002")
    parser.add_argument("--arms", type=str, default=",".join(V4_B2_ARMS))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--backend", choices=("auto", "eager", "fused"), default="auto")
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.mode == "dev-tune":
        out = _run_dev_tune(tuple(seeds), device_choice=args.device)
        print(json.dumps(out, indent=2))
        return 0

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    runs = [run_v4_b2_arm(arm, seed, variant=args.variant, device_choice=args.device, backend=args.backend) for arm in arms for seed in seeds]
    payload = {"variant": args.variant, **summarize_v4_b2_runs(runs), "runs": runs}
    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": payload["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
