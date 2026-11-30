"""V3 Pillar 4 (`v3_online`): Single-organism unbroken-life online evolution & fast-to-slow consolidation.

Eliminates outer population cloning (`K = 64/256` parallel clones) while staying 100% free of
backprop/BPTT, offline replay, task/era IDs, and hardcoded sensory/motor ports:
1. Fast motor efference `F (A, H_DIM)` with homeostatic mean-subtracted sparse ReLU keys.
2. Local 3-factor motor efference + margin-capped fast-to-slow distillation on motor rows `(W_ah, b_a)`,
   paired with competence-annealed local somatic node perturbation on hidden recurrent units `(W_hh, U_h, b_h)`
   and per-synapse local Adam.
3. Slow-agreement-gated, replay-free orthogonal subspace projection (`cov_x`, `cov_h`) protecting past
   consolidated slow skills across 5 unlabeled overlapping eras (including mid-life reversal & delayed XOR).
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

from .self_evolving_cuda import (
    FusedOnlineSingleLifeRunner,
    cuda_online_available,
)

ONLINE_H_DIM = 30
ONLINE_PORTS = 16
ONLINE_P_EXT = 14
ONLINE_ACTION_DIM = 2
ONLINE_BLOCK_VISITS = 16
ONLINE_STEPS_PER_ERA = 320
ONLINE_LOGIT_CAP = 6.0
ONLINE_EPS = 1e-4

DEFAULT_ONLINE_ARMS = (
    "online_single_life_orth",
    "online_single_life_dual_perm",
    "online_no_orth",
    "online_fast_only",
    "online_no_fast",
    "online_shuffled_reward",
    "outer_clone_64_orth_eq",
)

DEFAULT_ONLINE_FAIR_ARMS = (
    "online_single_life_orth",
    "online_single_life_dual_perm",
    "outer_clone_baldwinian_k8_eq",
    "outer_clone_baldwinian_k16_eq",
    "outer_clone_tuned_es_k16_eq",
    "outer_clone_64_orth_eq",
)

# Tuned ES K=16 defaults (selected on independent dev seeds 9001, 9002; frozen before 9101..9110 eval)
DEFAULT_TUNED_ES_SIGMA = 0.04
DEFAULT_TUNED_ES_LR = 0.12

_T_CRIT_975: dict[int, float] = {
    1: 12.706205, 2: 4.302653, 3: 3.182446, 4: 2.776445, 5: 2.570582,
    6: 2.446912, 7: 2.364624, 8: 2.306004, 9: 2.262157, 10: 2.228139,
    11: 2.200985, 12: 2.178813, 13: 2.160369, 14: 2.144787, 15: 2.131450,
    16: 2.119905, 17: 2.109816, 18: 2.100922, 19: 2.093024, 20: 2.085963,
    24: 2.063899, 29: 2.045230,
}


def _t_crit_95(n: int) -> float:
    if n <= 1:
        return 0.0
    df = n - 1
    if df in _T_CRIT_975:
        return _T_CRIT_975[df]
    return 1.959964 if df > 60 else 2.021075


def exact_sign_permutation_pvalue(diffs: list[float]) -> float:
    """Exact two-sided paired sign-permutation p-value (exact 2^m enumeration for m <= 12)."""
    m = len(diffs)
    if m == 0:
        return 1.0
    obs = abs(sum(diffs) / float(m))
    if obs <= 1e-12:
        return 1.0
    if m <= 12:
        arr = np.asarray(diffs, dtype=np.float64)
        total = 1 << m
        ge = 0
        for mask in range(total):
            sgn = np.array([1.0 if ((mask >> i) & 1) else -1.0 for i in range(m)], dtype=np.float64)
            if abs(float(np.mean(arr * sgn))) >= obs - 1e-12:
                ge += 1
        return float(ge / total)
    rng = np.random.default_rng(20261129)
    arr = np.asarray(diffs, dtype=np.float64)
    n_perm = 10000
    signs = rng.choice((-1.0, 1.0), size=(n_perm, m))
    stats = np.abs(np.mean(signs * arr[None, :], axis=1))
    return float((np.sum(stats >= obs - 1e-12) + 1) / (n_perm + 1))


def holm_bonferroni_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down family-wise error rate adjustment across compared arms."""
    if not pvals:
        return {}
    ordered = sorted(pvals.items(), key=lambda kv: (float(kv[1]), str(kv[0])))
    k = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (arm, raw_p) in enumerate(ordered):
        step_p = min(1.0, max(0.0, float(raw_p)) * float(k - idx))
        running_max = max(running_max, step_p)
        adjusted[str(arm)] = min(1.0, running_max)
    return adjusted


def compute_ci95_and_paired_stats(
    runs: list[dict[str, Any]],
    *,
    baseline_arm: str = "online_single_life_orth",
    fields: tuple[str, ...] = (
        "zs_all5_mean", "zs_sem3_mean", "zs_dyn2_mean",
        "zF_sem3_mean", "zF_e0_sem", "zF_e2_xor", "zF_e4_sem_conflict", "zhd_e2_xor",
    ),
) -> dict[str, Any]:
    """Compute per-arm mean, std, 95% Student-t CI half-width, and exact paired tests vs `baseline_arm`."""
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)

    summary_ci95: dict[str, dict[str, Any]] = {}
    for arm, rows in by_arm.items():
        n = len(rows)
        t_val = _t_crit_95(n)
        arm_stats: dict[str, Any] = {"n": n}
        for f in fields:
            vals = np.asarray([float(r[f]) for r in rows], dtype=np.float64)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if n > 1 else 0.0
            ci_h = float(t_val * std / math.sqrt(n)) if n > 1 else 0.0
            arm_stats[f] = {
                "mean": round(mean, 4),
                "std": round(std, 4),
                "ci95_half": round(ci_h, 4),
                "min": round(float(np.min(vals)), 4),
                "max": round(float(np.max(vals)), 4),
            }
        summary_ci95[arm] = arm_stats

    paired_vs_baseline: dict[str, dict[str, Any]] = {}
    if baseline_arm in by_arm:
        base_by_seed = {int(r["seed"]): r for r in by_arm[baseline_arm]}
        raw_pvals_by_field: dict[str, dict[str, float]] = {f: {} for f in fields}
        for arm, rows in by_arm.items():
            if arm == baseline_arm:
                continue
            by_seed = {int(r["seed"]): r for r in rows}
            shared_seeds = sorted(set(base_by_seed) & set(by_seed))
            if not shared_seeds:
                continue
            arm_pair: dict[str, Any] = {"m": len(shared_seeds), "baseline": baseline_arm}
            t_val = _t_crit_95(len(shared_seeds))
            for f in fields:
                diffs = [float(by_seed[s][f]) - float(base_by_seed[s][f]) for s in shared_seeds]
                arr = np.asarray(diffs, dtype=np.float64)
                d_mean = float(np.mean(arr))
                d_std = float(np.std(arr, ddof=1)) if len(diffs) > 1 else 0.0
                d_ci = float(t_val * d_std / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
                pval = exact_sign_permutation_pvalue(diffs)
                raw_pvals_by_field[f][arm] = pval
                arm_pair[f] = {
                    "diff_mean": round(d_mean, 4),
                    "diff_ci95_half": round(d_ci, 4),
                    "p_exact": round(pval, 5),
                }
            paired_vs_baseline[arm] = arm_pair
        for f, arm_pvals in raw_pvals_by_field.items():
            adj_map = holm_bonferroni_adjust(arm_pvals)
            for arm, adj_p in adj_map.items():
                paired_vs_baseline[arm][f]["p_holm_vs_arms"] = round(adj_p, 5)

    return {"summary_ci95": summary_ci95, "paired_vs_baseline": paired_vs_baseline}


def _cap_sym_eigs(cov: torch.Tensor, max_eig: float) -> torch.Tensor:
    sym = 0.5 * (cov + cov.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(sym)
    evals = evals.clamp(min=0.0, max=float(max_eig))
    return (evecs * evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)


def _make_orth_proj(cov: torch.Tensor, beta: float) -> torch.Tensor:
    d = int(cov.shape[-1])
    eye = torch.eye(d, device=cov.device, dtype=cov.dtype)
    return torch.linalg.solve(eye + float(beta) * cov, eye)


def adaptive_mean_relu_key(v: torch.Tensor, v_ema: torch.Tensor) -> torch.Tensor:
    """Port- and neuron-permutation equivariant centered ReLU key normalized to unit sphere."""
    dv = v - v_ema
    dvc = dv - dv.mean(dim=-1, keepdim=True)
    a = torch.relu(dvc)
    return a * torch.rsqrt((a * a).sum(dim=-1, keepdim=True) + ONLINE_EPS)


def count_online_params(params: dict[str, torch.Tensor]) -> int:
    """Count trainable slow synaptic + timescale parameters of one online organism."""
    return int(
        params["W_hh"].numel()
        + params["U_h"].numel()
        + params["b_h"].numel()
        + params["W_ah"].numel()
        + params["b_a"].numel()
        + params["tau_h"].numel()
    )


def init_online_organism(seed: int, *, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    """Initialize a single unbroken organism (`K = 1`) with heterogeneous timescales."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    h_dim = ONLINE_H_DIM
    p_dim = ONLINE_PORTS
    a_dim = ONLINE_ACTION_DIM

    w_hh = (torch.randn((h_dim, h_dim), generator=gen, dtype=torch.float32) * (0.75 / math.sqrt(h_dim))).to(dev)
    u_h = (torch.randn((h_dim, p_dim), generator=gen, dtype=torch.float32) * (1.35 / math.sqrt(p_dim))).to(dev)
    b_h = (torch.randn((h_dim,), generator=gen, dtype=torch.float32) * 0.45).to(dev)
    w_ah = (torch.randn((a_dim, h_dim), generator=gen, dtype=torch.float32) * (0.10 / math.sqrt(h_dim))).to(dev)
    b_a = torch.zeros((a_dim,), device=dev, dtype=torch.float32)
    tau_h = (0.22 + 0.50 * torch.rand((h_dim,), generator=gen, dtype=torch.float32)).to(dev)
    return {"W_hh": w_hh, "U_h": u_h, "b_h": b_h, "W_ah": w_ah, "b_a": b_a, "tau_h": tau_h}


def permute_online_params(
    params: dict[str, torch.Tensor],
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Permute input ports and/or motor rows for exact sensory+motor equivariance checks."""
    out = {k: v.clone() for k, v in params.items()}
    dev = out["W_hh"].device
    if port_perm is not None:
        pp = port_perm.to(device=dev, dtype=torch.long)
        out["U_h"] = out["U_h"][..., pp]
    if action_perm is not None:
        ap = action_perm.to(device=dev, dtype=torch.long)
        out["W_ah"] = out["W_ah"][..., ap, :]
        out["b_a"] = out["b_a"][..., ap]
    return out


class OnlineContinualWorld:
    """Five unlabeled overlapping eras: semantic A -> dyn rev B -> delayed XOR C -> dyn rev D -> conflicting E."""

    def __init__(
        self,
        *,
        seed: int = 7001,
        permute_ports: bool = False,
        permute_actions: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        rng = np.random.default_rng(int(seed))
        q, _ = np.linalg.qr(rng.normal(size=(ONLINE_P_EXT, ONLINE_P_EXT)).astype(np.float32))
        basis = torch.tensor((q * 1.6).T, device=self.device, dtype=torch.float32)

        # era_cues[era_id, stage (0 or 1), ctx (0 or 1), P_EXT]
        cues = torch.zeros((5, 2, 2, ONLINE_P_EXT), device=self.device, dtype=torch.float32)
        cues[0, 0, 0] = 0.85 * basis[11] + 0.52 * basis[0]
        cues[0, 0, 1] = -0.85 * basis[11] + 0.52 * basis[1]
        cues[1, 0, 0] = basis[2]
        cues[1, 0, 1] = basis[3]
        cues[2, 0, 0] = basis[4]
        cues[2, 0, 1] = basis[5]
        cues[2, 1, 0] = basis[6]
        cues[2, 1, 1] = basis[7]
        cues[3, 0, 0] = 0.60 * basis[11] + 0.80 * basis[8]
        cues[3, 0, 1] = -0.60 * basis[11] + 0.80 * basis[0]
        cues[4, 0, 0] = 0.85 * basis[11] + 0.52 * basis[9]
        cues[4, 0, 1] = -0.85 * basis[11] + 0.52 * basis[10]
        self.era_cues = cues

        self.port_perm = (
            torch.tensor(rng.permutation(ONLINE_PORTS), device=self.device, dtype=torch.long)
            if permute_ports
            else torch.arange(ONLINE_PORTS, device=self.device, dtype=torch.long)
        )
        self.action_perm = (
            torch.tensor(rng.permutation(ONLINE_ACTION_DIM), device=self.device, dtype=torch.long)
            if permute_actions
            else torch.arange(ONLINE_ACTION_DIM, device=self.device, dtype=torch.long)
        )

    @torch.no_grad()
    def sample_block(
        self,
        era_id: int,
        lives: int,
        visits: int,
        gen: torch.Generator,
        *,
        shuffled: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        dev = gen.device
        tgt_dyn = torch.randint(0, 2, (lives, 2), device=dev, generator=gen, dtype=torch.int32)
        flip_v = visits // 2
        v_grid = torch.arange(visits, device=dev, dtype=torch.int32).unsqueeze(0)
        flip_mask = v_grid >= flip_v

        tgt_d = tgt_dyn.unsqueeze(1).expand(lives, visits, 2).clone()
        if era_id in (1, 3):
            tgt_d[:, :, 0] = torch.where(flip_mask, 1 - tgt_d[:, :, 0], tgt_d[:, :, 0])

        ctx = torch.randint(0, 2, (lives, visits), device=dev, generator=gen, dtype=torch.int32)
        c2 = torch.randint(0, 2, (lives, visits), device=dev, generator=gen, dtype=torch.int32)

        x1_ext = self.era_cues[era_id, 0][ctx.to(device=self.device, dtype=torch.long)]
        x2_ext = self.era_cues[era_id, 1][c2.to(device=self.device, dtype=torch.long)]

        if era_id == 0:
            tgt = ctx
            is_opp = torch.ones((lives, visits), device=dev, dtype=torch.int32)
        elif era_id in (1, 3):
            tgt = tgt_d.gather(2, ctx.unsqueeze(-1).long()).squeeze(-1).to(torch.int32)
            is_opp = ((v_grid >= 2) & (tgt_d[:, :, 0] != tgt_d[:, :, 1])).to(torch.int32)
        elif era_id == 2:
            tgt = ctx ^ c2
            is_opp = torch.ones((lives, visits), device=dev, dtype=torch.int32)
        else:
            tgt = 1 - ctx
            is_opp = torch.ones((lives, visits), device=dev, dtype=torch.int32)

        draws = torch.rand((lives, visits), device=dev, generator=gen, dtype=torch.float32)
        shuf_r = (
            (2.0 * torch.randint(0, 2, (lives, visits), device=dev, generator=gen, dtype=torch.float32) - 1.0).to(self.device)
            if shuffled
            else None
        )
        return {
            "x1_ext": x1_ext,
            "x2_ext": x2_ext,
            "tgt": tgt.to(self.device),
            "is_opp": is_opp.to(self.device),
            "draws": draws.to(self.device),
            "shuf_r": shuf_r,
        }


@torch.no_grad()
def eager_online_train_block(
    params: dict[str, torch.Tensor],
    state_h: torch.Tensor,
    state_h_ema: torch.Tensor,
    state_f: torch.Tensor,
    state_scalars: torch.Tensor,
    *,
    x1_ext: torch.Tensor,
    x2_ext: torch.Tensor,
    tgt: torch.Tensor,
    draws: torch.Tensor,
    shuf_r: torch.Tensor | None,
    xi1: torch.Tensor,
    xi2: torch.Tensor,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    sigma_eff: float = 0.20,
    eta_f: float = 3.2,
    gain: float = 2.5,
    use_slow: bool = True,
    use_fast: bool = True,
) -> dict[str, torch.Tensor]:
    """Exact eager reference for `fused_online_block_train` across one block of `V` visits (`K = 1`)."""
    dev = params["W_hh"].device
    v_n = int(tgt.shape[0])
    w_hh, u_h, b_h, w_ah, b_a, tau_h = (
        params["W_hh"], params["U_h"], params["b_h"], params["W_ah"], params["b_a"], params["tau_h"]
    )
    pp = port_perm.to(device=dev, dtype=torch.long) if port_perm is not None else torch.arange(ONLINE_PORTS, device=dev)
    ap = action_perm.to(device=dev, dtype=torch.long) if action_perm is not None else torch.arange(ONLINE_ACTION_DIM, device=dev)
    inv_act = torch.argsort(ap)

    g_wh = torch.zeros_like(w_hh)
    g_uh = torch.zeros_like(u_h)
    g_bh = torch.zeros_like(b_h)
    g_wa = torch.zeros_like(w_ah)
    g_ba = torch.zeros_like(b_a)
    cov_x = torch.zeros((ONLINE_PORTS, ONLINE_PORTS), device=dev, dtype=torch.float32)
    cov_h = torch.zeros((ONLINE_H_DIM + 1, ONLINE_H_DIM + 1), device=dev, dtype=torch.float32)

    r_base = float(state_scalars[0].item())
    slow_r_base = float(state_scalars[1].item())
    r_ema = float(state_scalars[2].item())
    slow_r_ema = float(state_scalars[3].item())
    ep_r_sum = 0.0
    ep_slow_r_sum = 0.0
    ep_hits = 0.0

    for v in range(v_n):
        x1_raw = torch.zeros((ONLINE_PORTS,), device=dev, dtype=torch.float32)
        x2_raw = torch.zeros((ONLINE_PORTS,), device=dev, dtype=torch.float32)
        x1_raw[:ONLINE_P_EXT] = x1_ext[v]
        x2_raw[:ONLINE_P_EXT] = x2_ext[v]
        x1 = x1_raw[pp]
        x2 = x2_raw[pp]
        cov_x.add_(2.0 * (torch.outer(x1, x1) + torch.outer(x2, x2)))

        v_noise1 = xi1[v] if (use_slow and sigma_eff > 1e-4) else torch.zeros_like(state_h)
        v_noise2 = xi2[v] if (use_slow and sigma_eff > 1e-4) else torch.zeros_like(state_h)
        h_sum1 = torch.zeros_like(state_h)
        h_sum2 = torch.zeros_like(state_h)

        for tk in range(5):
            hp = state_h.clone()
            hp_aug = torch.cat([hp, torch.ones(1, device=dev, dtype=torch.float32)])
            cov_h.add_(torch.outer(hp_aug, hp_aug))
            if tk < 3:
                h_sum1.add_(hp)
            else:
                h_sum2.add_(hp)
            pre = w_hh @ hp + b_h + (v_noise1 if tk < 3 else v_noise2)
            if tk < 2:
                pre = pre + u_h @ x1
            elif tk >= 3:
                pre = pre + u_h @ x2
            state_h.copy_((1.0 - tau_h) * hp + tau_h * torch.tanh(pre))

        hdec_aug = torch.cat([state_h, torch.ones(1, device=dev, dtype=torch.float32)])
        cov_h.add_(torch.outer(hdec_aug, hdec_aug))

        state_h_ema.mul_(0.85).add_(state_h, alpha=0.15)
        kn = adaptive_mean_relu_key(state_h, state_h_ema)
        slow_phys = w_ah @ state_h + b_a
        fast_phys = (state_f @ kn) if use_fast else torch.zeros((ONLINE_ACTION_DIM,), device=dev, dtype=torch.float32)
        slow_log = slow_phys[inv_act]
        a_log = slow_log + fast_phys[inv_act]
        lg0 = ONLINE_LOGIT_CAP * math.tanh((gain * float(a_log[0].item())) / ONLINE_LOGIT_CAP)
        lg1 = ONLINE_LOGIT_CAP * math.tanh((gain * float(a_log[1].item())) / ONLINE_LOGIT_CAP)
        p1 = 1.0 / (1.0 + math.exp(-(lg1 - lg0)))
        act = 1 if float(draws[v].item()) < p1 else 0
        phys_act = int(inv_act[act].item())
        slow_act = 1 if float(slow_log[1].item()) > float(slow_log[0].item()) else 0
        hit = 1.0 if act == int(tgt[v].item()) else 0.0
        ep_hits += hit
        r = float(shuf_r[v].item()) if shuf_r is not None else (2.0 * hit - 1.0)
        r_slow = r if (slow_act == act) else -r
        ep_r_sum += r
        ep_slow_r_sum += r_slow
        adv_tot = r - r_base
        adv_slow = r_slow - slow_r_base
        r_base = 0.94 * r_base + 0.06 * r
        slow_r_base = 0.94 * slow_r_base + 0.06 * r_slow
        r_ema = 0.98 * r_ema + 0.02 * r
        slow_r_ema = 0.985 * slow_r_ema + 0.015 * r_slow

        eff_phys = torch.tensor(
            [1.0 if phys_act == 0 else -1.0, 1.0 if phys_act == 1 else -1.0], device=dev, dtype=torch.float32
        )
        if use_slow:
            if sigma_eff > 1e-4:
                sc = (0.5 * adv_tot + 0.5 * adv_slow) / (2.5 * sigma_eff * sigma_eff)
                g_wh.add_(sc * (torch.outer(v_noise1, h_sum1) + torch.outer(v_noise2, h_sum2)))
                g_uh.add_(sc * (torch.outer(v_noise1, 2.0 * x1) + torch.outer(v_noise2, 2.0 * x2)))
                g_bh.add_(sc * (3.0 * v_noise1 + 2.0 * v_noise2))

            slow_diff = max(-8.0, min(8.0, gain * float((slow_log[1] - slow_log[0]).item())))
            slow_p1 = 1.0 / (1.0 + math.exp(-slow_diff))
            spc = slow_p1 if act == 1 else (1.0 - slow_p1)
            m_vec = 2.0 * ((1.0 - spc) if r > 0.0 else (-spc)) * eff_phys
            g_wa.add_(torch.outer(m_vec, state_h))
            g_ba.add_(m_vec)

        if use_fast:
            fk = state_f @ kn
            state_f.mul_(0.96).add_(torch.outer(eta_f * r * eff_phys - fk, kn), alpha=0.85)
            if use_slow and r > 0.0 and r_ema > 0.25:
                fk_now = state_f @ kn
                margin_room = torch.clamp(2.2 - torch.sign(fk_now) * slow_phys, min=0.0, max=2.5) / 2.5
                f2s = torch.clamp(fk_now, min=-2.0, max=2.0) * margin_room
                g_wa.add_(0.8 * torch.outer(f2s, state_h))
                g_ba.add_(0.8 * f2s)

        state_h.mul_(0.05)

    if use_fast:
        state_f.mul_(0.85)
    state_scalars[0] = r_base
    state_scalars[1] = slow_r_base
    state_scalars[2] = r_ema
    state_scalars[3] = slow_r_ema

    inv_v = 1.0 / float(v_n)
    return {
        "g_Wh": g_wh * inv_v,
        "g_Uh": g_uh * inv_v,
        "g_bh": g_bh * inv_v,
        "g_Wa": g_wa * inv_v,
        "g_ba": g_ba * inv_v,
        "cov_x": cov_x,
        "cov_h": cov_h,
        "ep_r_sum": torch.tensor(ep_r_sum, device=dev, dtype=torch.float32),
        "ep_slow_r_sum": torch.tensor(ep_slow_r_sum, device=dev, dtype=torch.float32),
        "ep_hits": torch.tensor(ep_hits, device=dev, dtype=torch.float32),
    }


@torch.no_grad()
def eager_online_eval_batch(
    params_k: dict[str, torch.Tensor],
    *,
    x1_ext: torch.Tensor,
    x2_ext: torch.Tensor,
    tgt: torch.Tensor,
    is_opp: torch.Tensor,
    draws: torch.Tensor,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    eta_f: float = 3.2,
    gain: float = 2.5,
    use_fast: bool = True,
    ablate: str | None = None,
    collect_cov: bool = False,
) -> dict[str, torch.Tensor]:
    """Exact eager reference for `fused_online_eval_batch` across `K` candidates and `L` lives."""
    if ablate not in (None, "zero_F", "zero_h_delay"):
        raise ValueError(f"Unsupported ablation {ablate!r}")
    dev = params_k["W_hh"].device
    w_hh, u_h, b_h, w_ah, b_a, tau_h = (
        params_k["W_hh"], params_k["U_h"], params_k["b_h"], params_k["W_ah"], params_k["b_a"], params_k["tau_h"]
    )
    k_pop = int(w_hh.shape[0])
    lives, visits = int(tgt.shape[0]), int(tgt.shape[1])
    pp = port_perm.to(device=dev, dtype=torch.long) if port_perm is not None else torch.arange(ONLINE_PORTS, device=dev)
    ap = action_perm.to(device=dev, dtype=torch.long) if action_perm is not None else torch.arange(ONLINE_ACTION_DIM, device=dev)
    inv_act = torch.argsort(ap)
    fast_active = use_fast and (ablate != "zero_F")

    h_e = torch.zeros((k_pop, lives, ONLINE_H_DIM), device=dev, dtype=torch.float32)
    h_ema_e = torch.zeros((k_pop, lives, ONLINE_H_DIM), device=dev, dtype=torch.float32)
    f_e = torch.zeros((k_pop, lives, ONLINE_ACTION_DIM, ONLINE_H_DIM), device=dev, dtype=torch.float32)

    acc_sum = torch.zeros((k_pop,), device=dev, dtype=torch.float32)
    opp_hits = torch.zeros((k_pop,), device=dev, dtype=torch.float32)
    opp_cnt = torch.zeros((k_pop,), device=dev, dtype=torch.float32)
    slow_r_sum = torch.zeros((k_pop,), device=dev, dtype=torch.float32)
    cov_x_out = torch.zeros((ONLINE_PORTS, ONLINE_PORTS), device=dev, dtype=torch.float32) if collect_cov else None
    cov_h_out = torch.zeros((ONLINE_H_DIM + 1, ONLINE_H_DIM + 1), device=dev, dtype=torch.float32) if collect_cov else None

    for v in range(visits):
        x1_raw = torch.zeros((lives, ONLINE_PORTS), device=dev, dtype=torch.float32)
        x2_raw = torch.zeros((lives, ONLINE_PORTS), device=dev, dtype=torch.float32)
        x1_raw[:, :ONLINE_P_EXT] = x1_ext[:, v]
        x2_raw[:, :ONLINE_P_EXT] = x2_ext[:, v]
        x1 = x1_raw[:, pp]
        x2 = x2_raw[:, pp]
        if collect_cov:
            cov_x_out.add_(2.0 * (torch.einsum("lp,lq->pq", x1, x1) + torch.einsum("lp,lq->pq", x2, x2)))

        ux1 = torch.einsum("khp,lp->klh", u_h, x1)
        ux2 = torch.einsum("khp,lp->klh", u_h, x2)
        for tk in range(5):
            if ablate == "zero_h_delay" and tk == 3:
                h_e.zero_()
            if collect_cov:
                h0_aug = torch.cat([h_e[0], torch.ones((lives, 1), device=dev, dtype=torch.float32)], dim=-1)
                cov_h_out.add_(torch.einsum("li,lj->ij", h0_aug, h0_aug))
            pre = torch.einsum("khj,klj->klh", w_hh, h_e) + b_h.unsqueeze(1)
            if tk < 2:
                pre = pre + ux1
            elif tk >= 3:
                pre = pre + ux2
            h_e = (1.0 - tau_h.unsqueeze(1)) * h_e + tau_h.unsqueeze(1) * torch.tanh(pre)

        if collect_cov:
            hdec_aug = torch.cat([h_e[0], torch.ones((lives, 1), device=dev, dtype=torch.float32)], dim=-1)
            cov_h_out.add_(torch.einsum("li,lj->ij", hdec_aug, hdec_aug))

        h_ema_e = 0.85 * h_ema_e + 0.15 * h_e
        kn = adaptive_mean_relu_key(h_e, h_ema_e)
        slow_phys = torch.einsum("kah,klh->kla", w_ah, h_e) + b_a.unsqueeze(1)
        fast_phys = torch.einsum("klah,klh->kla", f_e, kn) if fast_active else torch.zeros_like(slow_phys)
        slow_log = slow_phys[:, :, inv_act]
        a_log = slow_log + fast_phys[:, :, inv_act]
        lg0 = ONLINE_LOGIT_CAP * torch.tanh((gain * a_log[:, :, 0]) / ONLINE_LOGIT_CAP)
        lg1 = ONLINE_LOGIT_CAP * torch.tanh((gain * a_log[:, :, 1]) / ONLINE_LOGIT_CAP)
        p1 = torch.sigmoid(lg1 - lg0)
        act = (draws[:, v].unsqueeze(0) < p1).long()
        phys_act = inv_act[act]
        slow_act = (slow_log[:, :, 1] > slow_log[:, :, 0]).long()
        hit = (act == tgt[:, v].unsqueeze(0).long()).to(torch.float32)
        acc_sum.add_(hit.sum(dim=1))

        opp_m = is_opp[:, v].to(torch.float32)
        opp_hits.add_((hit * opp_m.unsqueeze(0)).sum(dim=1))
        opp_cnt.add_(opp_m.sum())

        r = 2.0 * hit - 1.0
        r_slow = torch.where(slow_act == act, r, -r)
        slow_r_sum.add_(r_slow.sum(dim=1))

        if fast_active:
            eff_phys = torch.stack([(phys_act == 0).float() * 2.0 - 1.0, (phys_act == 1).float() * 2.0 - 1.0], dim=-1)
            fk = torch.einsum("klah,klh->kla", f_e, kn)
            f_e = f_e * 0.96 + 0.85 * (eta_f * r.unsqueeze(-1) * eff_phys - fk).unsqueeze(-1) * kn.unsqueeze(-2)
        h_e = h_e * 0.05

    fnorm = f_e.norm(dim=(-1, -2)).mean(dim=1) if fast_active else torch.zeros((k_pop,), device=dev, dtype=torch.float32)
    denom = float(lives * visits)
    out = {
        "acc": acc_sum / denom,
        "opp_acc": opp_hits / opp_cnt.clamp_min(1.0),
        "slow_r": slow_r_sum / denom,
        "mean_F_norm": fnorm,
    }
    if collect_cov:
        out["cov_x"] = cov_x_out
        out["cov_h"] = cov_h_out
    return out


def _apply_adam_orth_step(
    grads: dict[str, torch.Tensor],
    params: dict[str, torch.Tensor],
    m_buf: dict[str, torch.Tensor],
    v_buf: dict[str, torch.Tensor],
    *,
    p_x: torch.Tensor,
    p_h: torch.Tensor,
    adam_t: int,
    use_orth: bool,
    lr_hid: float = 0.0075,
    lr_act: float = 0.030,
) -> None:
    """Apply pre+post orthogonal projection and per-synapse local Adam directly in-place on `K = 1`."""
    g_wh = grads["g_Wh"]
    g_uh = grads["g_Uh"]
    g_bh = grads["g_bh"]
    g_wa = grads["g_Wa"]
    g_ba = grads["g_ba"]
    if use_orth:
        g_uh = g_uh @ p_x
        g_whb = torch.cat([g_wh, g_bh.unsqueeze(1)], dim=1) @ p_h
        g_wh, g_bh = g_whb[:, :ONLINE_H_DIM], g_whb[:, ONLINE_H_DIM]
        g_wab = torch.cat([g_wa, g_ba.unsqueeze(1)], dim=1) @ p_h
        g_wa, g_ba = g_wab[:, :ONLINE_H_DIM], g_wab[:, ONLINE_H_DIM]

    bc1 = 1.0 - 0.9 ** adam_t
    bc2 = 1.0 - 0.999 ** adam_t
    deltas: dict[str, torch.Tensor] = {}
    for key, g, lr in (
        ("W_hh", g_wh, lr_hid),
        ("U_h", g_uh, lr_hid),
        ("b_h", g_bh, lr_hid),
        ("W_ah", g_wa, lr_act),
        ("b_a", g_ba, lr_act),
    ):
        m_buf[key].mul_(0.9).add_(g, alpha=0.1)
        v_buf[key].mul_(0.999).addcmul_(g, g, value=0.001)
        deltas[key] = lr * (m_buf[key] / bc1) / ((v_buf[key] / bc2).sqrt() + 1e-6)

    d_wh, d_uh, d_bh = deltas["W_hh"], deltas["U_h"], deltas["b_h"]
    d_wa, d_ba = deltas["W_ah"], deltas["b_a"]
    if use_orth:
        d_uh = d_uh @ p_x
        d_whb = torch.cat([d_wh, d_bh.unsqueeze(1)], dim=1) @ p_h
        d_wh, d_bh = d_whb[:, :ONLINE_H_DIM], d_whb[:, ONLINE_H_DIM]
        d_wab = torch.cat([d_wa, d_ba.unsqueeze(1)], dim=1) @ p_h
        d_wa, d_ba = d_wab[:, :ONLINE_H_DIM], d_wab[:, ONLINE_H_DIM]

    params["W_hh"].add_(d_wh).clamp_(-2.5, 2.5)
    params["U_h"].add_(d_uh).clamp_(-2.5, 2.5)
    params["b_h"].add_(d_bh).clamp_(-2.0, 2.0)
    params["W_ah"].add_(d_wa).clamp_(-3.5, 3.5)
    params["b_a"].add_(d_ba).clamp_(-2.5, 2.5)


def _evaluate_all_eras(
    world: OnlineContinualWorld,
    params: dict[str, torch.Tensor],
    *,
    runner: FusedOnlineSingleLifeRunner | None,
    use_fast: bool,
    eval_rng: torch.Generator,
    n_eps: int = 128,
    block_visits: int = ONLINE_BLOCK_VISITS,
) -> dict[str, float]:
    params_k = {k: v.unsqueeze(0) for k, v in params.items()}

    def _run_one(era_id: int, ablate: str | None) -> dict[str, float]:
        blk = world.sample_block(era_id, n_eps, block_visits, eval_rng, shuffled=False)
        if runner is not None:
            res = runner.eval_batch(
                params_k,
                x1_ext=blk["x1_ext"],
                x2_ext=blk["x2_ext"],
                tgt=blk["tgt"],
                is_opp=blk["is_opp"],
                draws=blk["draws"],
                port_perm=world.port_perm,
                action_perm=world.action_perm,
                use_fast=use_fast,
                ablate=ablate,
                collect_cov=False,
            )
        else:
            res = eager_online_eval_batch(
                params_k,
                x1_ext=blk["x1_ext"],
                x2_ext=blk["x2_ext"],
                tgt=blk["tgt"],
                is_opp=blk["is_opp"],
                draws=blk["draws"],
                port_perm=world.port_perm,
                action_perm=world.action_perm,
                use_fast=use_fast,
                ablate=ablate,
                collect_cov=False,
            )
        return {k: float(v[0].item()) for k, v in res.items()}

    zs = [_run_one(eid, None) for eid in range(5)]
    zf = [_run_one(eid, "zero_F") for eid in range(5)]
    zhd_e2 = _run_one(2, "zero_h_delay")["acc"]

    zs_e0, zs_e1_opp, zs_e2, zs_e3_opp, zs_e4 = (
        zs[0]["acc"], zs[1]["opp_acc"], zs[2]["acc"], zs[3]["opp_acc"], zs[4]["acc"]
    )
    zF_e0, zF_e1_opp, zF_e2, zF_e3_opp, zF_e4 = (
        zf[0]["acc"], zf[1]["opp_acc"], zf[2]["acc"], zf[3]["opp_acc"], zf[4]["acc"]
    )
    return {
        "zs_e0_sem": round(zs_e0, 4),
        "zs_e1_dyn_opp": round(zs_e1_opp, 4),
        "zs_e2_xor": round(zs_e2, 4),
        "zs_e3_dyn_opp": round(zs_e3_opp, 4),
        "zs_e4_sem_conflict": round(zs_e4, 4),
        "zs_sem3_mean": round((zs_e0 + zs_e2 + zs_e4) / 3.0, 4),
        "zs_dyn2_mean": round(0.5 * (zs_e1_opp + zs_e3_opp), 4),
        "zs_all5_mean": round((zs_e0 + zs_e1_opp + zs_e2 + zs_e3_opp + zs_e4) / 5.0, 4),
        "zF_e0_sem": round(zF_e0, 4),
        "zF_e1_dyn_opp": round(zF_e1_opp, 4),
        "zF_e2_xor": round(zF_e2, 4),
        "zF_e3_dyn_opp": round(zF_e3_opp, 4),
        "zF_e4_sem_conflict": round(zF_e4, 4),
        "zF_sem3_mean": round((zF_e0 + zF_e2 + zF_e4) / 3.0, 4),
        "zhd_e2_xor": round(zhd_e2, 4),
        "eval_F_norm_mean": round(float(np.mean([r["mean_F_norm"] for r in zs])), 4),
    }


def run_online_single_life(
    *,
    arm: str = "online_single_life_orth",
    seed: int = 9101,
    steps_per_era: int = ONLINE_STEPS_PER_ERA,
    block_visits: int = ONLINE_BLOCK_VISITS,
    use_slow: bool = True,
    use_orth: bool = True,
    use_fast: bool = True,
    permute_ports: bool = False,
    permute_actions: bool = False,
    shuffled_eras: tuple[int, ...] = (),
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Run one single-organism (`K = 1`) unbroken 5-era life with zero outer cloning."""
    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    use_fused = (
        backend in ("auto", "fused")
        and dev.type == "cuda"
        and cuda_online_available(dev, ONLINE_H_DIM, ONLINE_PORTS, ONLINE_ACTION_DIM)
    )
    if backend == "fused" and not use_fused:
        raise RuntimeError("Fused CUDA online backend requested but unavailable")

    world = OnlineContinualWorld(
        seed=7000 + int(seed), permute_ports=permute_ports, permute_actions=permute_actions, device=dev
    )
    params = init_online_organism(int(seed), device=dev)
    runner = FusedOnlineSingleLifeRunner(ONLINE_H_DIM, ONLINE_PORTS, ONLINE_ACTION_DIM, dev) if use_fused else None

    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    life_rng = torch.Generator(device=rng_dev).manual_seed(11000 + int(seed))
    eval_rng = torch.Generator(device=rng_dev).manual_seed(81000 + int(seed))

    m_buf = {k: torch.zeros_like(params[k]) for k in ("W_hh", "U_h", "b_h", "W_ah", "b_a")}
    v_buf = {k: torch.zeros_like(params[k]) for k in ("W_hh", "U_h", "b_h", "W_ah", "b_a")}
    adam_t = 0

    state_h = torch.zeros((ONLINE_H_DIM,), device=dev, dtype=torch.float32)
    state_h_ema = torch.zeros((ONLINE_H_DIM,), device=dev, dtype=torch.float32)
    state_f = torch.zeros((ONLINE_ACTION_DIM, ONLINE_H_DIM), device=dev, dtype=torch.float32)
    state_scalars = torch.zeros((4,), device=dev, dtype=torch.float32)

    cov_x = torch.zeros((ONLINE_PORTS, ONLINE_PORTS), device=dev, dtype=torch.float32)
    cov_h = torch.zeros((ONLINE_H_DIM + 1, ONLINE_H_DIM + 1), device=dev, dtype=torch.float32)
    p_x = torch.eye(ONLINE_PORTS, device=dev, dtype=torch.float32)
    p_h = torch.eye(ONLINE_H_DIM + 1, device=dev, dtype=torch.float32)

    era_end: dict[int, float] = {}
    pre_real_tr = (0.0, 0.0)
    visits_executed = 0
    t0 = time.perf_counter()

    for era_id in range(5):
        if era_id == 2:
            pre_real_tr = (round(float(torch.trace(cov_x).item()), 4), round(float(torch.trace(cov_h).item()), 4))
        shuf = era_id in shuffled_eras
        era_hits: list[float] = []
        for _ep in range(steps_per_era):
            blk = world.sample_block(era_id, 1, block_visits, life_rng, shuffled=shuf)
            x1_e = blk["x1_ext"].squeeze(0)
            x2_e = blk["x2_ext"].squeeze(0)
            tgt_e = blk["tgt"].squeeze(0)
            draws_e = blk["draws"].squeeze(0)
            shuf_e = blk["shuf_r"].squeeze(0) if blk["shuf_r"] is not None else None

            slow_r_ema = float(state_scalars[3].item())
            sigma_eff = 0.20 * max(0.0, min(1.0, 1.0 - max(0.0, slow_r_ema) / 0.70)) if use_slow else 0.0
            xi1 = (
                (torch.randn((block_visits, ONLINE_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32) * sigma_eff).to(dev)
                if sigma_eff > 1e-4
                else torch.zeros((block_visits, ONLINE_H_DIM), device=dev, dtype=torch.float32)
            )
            xi2 = (
                (torch.randn((block_visits, ONLINE_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32) * sigma_eff).to(dev)
                if sigma_eff > 1e-4
                else torch.zeros((block_visits, ONLINE_H_DIM), device=dev, dtype=torch.float32)
            )

            if runner is not None:
                res = runner.train_block(
                    params,
                    state_h,
                    state_h_ema,
                    state_f,
                    state_scalars,
                    x1_ext=x1_e,
                    x2_ext=x2_e,
                    tgt=tgt_e,
                    draws=draws_e,
                    shuf_r=shuf_e,
                    xi1=xi1,
                    xi2=xi2,
                    port_perm=world.port_perm,
                    action_perm=world.action_perm,
                    sigma_eff=sigma_eff,
                    use_slow=use_slow,
                    use_fast=use_fast,
                )
            else:
                res = eager_online_train_block(
                    params,
                    state_h,
                    state_h_ema,
                    state_f,
                    state_scalars,
                    x1_ext=x1_e,
                    x2_ext=x2_e,
                    tgt=tgt_e,
                    draws=draws_e,
                    shuf_r=shuf_e,
                    xi1=xi1,
                    xi2=xi2,
                    port_perm=world.port_perm,
                    action_perm=world.action_perm,
                    sigma_eff=sigma_eff,
                    use_slow=use_slow,
                    use_fast=use_fast,
                )

            visits_executed += block_visits
            era_hits.append(float(res["ep_hits"].item()) / float(block_visits))

            if use_slow:
                adam_t += 1
                _apply_adam_orth_step(res, params, m_buf, v_buf, p_x=p_x, p_h=p_h, adam_t=adam_t, use_orth=use_orth)

            slow_r_ema_after = float(state_scalars[3].item())
            ep_slow_mean = float(res["ep_slow_r_sum"].item()) / float(block_visits)
            if use_orth and slow_r_ema_after > 0.65 and ep_slow_mean > 0.60:
                cov_x = _cap_sym_eigs(cov_x + 0.05 * (res["cov_x"] / float(block_visits * 2)), 4.0)
                cov_h = _cap_sym_eigs(cov_h + 0.05 * (res["cov_h"] / float(block_visits * 6)), 8.0)
                p_x = _make_orth_proj(cov_x, 160.0)
                p_h = _make_orth_proj(cov_h, 160.0)

        era_end[era_id] = round(float(np.mean(era_hits[-min(25, len(era_hits)) :])), 4)

    ev = _evaluate_all_eras(world, params, runner=runner, use_fast=use_fast, eval_rng=eval_rng, block_visits=block_visits)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = round(time.perf_counter() - t0, 2)

    return {
        "arm": arm,
        "seed": seed,
        "clone_count": 1,
        "use_slow": use_slow,
        "use_orth": use_orth,
        "use_fast": use_fast,
        "permute_ports": permute_ports,
        "permute_actions": permute_actions,
        "param_count": count_online_params(params),
        "visits_executed": visits_executed,
        "elapsed_s": elapsed_s,
        "end_e0": era_end[0],
        "end_e1": era_end[1],
        "end_e2": era_end[2],
        "end_e3": era_end[3],
        "end_e4": era_end[4],
        "cov_x_trace": round(float(torch.trace(cov_x).item()), 4),
        "cov_h_trace": round(float(torch.trace(cov_h).item()), 4),
        "pre_real_cov_x_trace": pre_real_tr[0],
        "pre_real_cov_h_trace": pre_real_tr[1],
        **ev,
    }


def run_outer_clone_64_equal_budget(
    *,
    arm: str = "outer_clone_64_orth_eq",
    seed: int = 9101,
    steps_per_era: int = ONLINE_STEPS_PER_ERA,
    block_visits: int = ONLINE_BLOCK_VISITS,
    clone_count: int = 64,
    sigma_clone: float = 0.08,
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Equal-visit-budget `K = 64` (1+63) outer cloning baseline with identical `orth_subspace` protection."""
    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    use_fused = (
        backend in ("auto", "fused")
        and dev.type == "cuda"
        and cuda_online_available(dev, ONLINE_H_DIM, ONLINE_PORTS, ONLINE_ACTION_DIM)
    )
    if backend == "fused" and not use_fused:
        raise RuntimeError("Fused CUDA online backend requested but unavailable")

    world = OnlineContinualWorld(seed=7000 + int(seed), device=dev)
    elite = init_online_organism(int(seed), device=dev)
    runner = FusedOnlineSingleLifeRunner(ONLINE_H_DIM, ONLINE_PORTS, ONLINE_ACTION_DIM, dev) if use_fused else None

    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    life_rng = torch.Generator(device=rng_dev).manual_seed(11000 + int(seed))
    eval_rng = torch.Generator(device=rng_dev).manual_seed(81000 + int(seed))

    cov_x = torch.zeros((ONLINE_PORTS, ONLINE_PORTS), device=dev, dtype=torch.float32)
    cov_h = torch.zeros((ONLINE_H_DIM + 1, ONLINE_H_DIM + 1), device=dev, dtype=torch.float32)
    p_x = torch.eye(ONLINE_PORTS, device=dev, dtype=torch.float32)
    p_h = torch.eye(ONLINE_H_DIM + 1, device=dev, dtype=torch.float32)

    gens_per_era = max(1, int(steps_per_era) // int(clone_count))
    slow_r_ema = 0.0
    era_end: dict[int, float] = {}
    pre_real_tr = (0.0, 0.0)
    visits_executed = 0
    t0 = time.perf_counter()

    for era_id in range(5):
        if era_id == 2:
            pre_real_tr = (round(float(torch.trace(cov_x).item()), 4), round(float(torch.trace(cov_h).item()), 4))
        last_acc = 0.5
        for _g in range(gens_per_era):
            blk = world.sample_block(era_id, 1, block_visits, life_rng, shuffled=False)
            cands = {
                k: v.unsqueeze(0).expand(clone_count, *v.shape).clone()
                for k, v in elite.items()
            }
            if clone_count > 1:
                d_wh = (
                    torch.randn((clone_count - 1, ONLINE_H_DIM, ONLINE_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32)
                    * sigma_clone
                ).to(dev)
                d_uh = (
                    torch.randn((clone_count - 1, ONLINE_H_DIM, ONLINE_PORTS), device=rng_dev, generator=life_rng, dtype=torch.float32)
                    * sigma_clone
                ).to(dev)
                d_bh = (
                    torch.randn((clone_count - 1, ONLINE_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32)
                    * sigma_clone
                ).to(dev)
                d_wa = (
                    torch.randn((clone_count - 1, ONLINE_ACTION_DIM, ONLINE_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32)
                    * sigma_clone
                ).to(dev)
                d_ba = (
                    torch.randn((clone_count - 1, ONLINE_ACTION_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32)
                    * sigma_clone
                ).to(dev)

                d_uh = d_uh @ p_x
                d_whb = torch.cat([d_wh, d_bh.unsqueeze(-1)], dim=-1) @ p_h
                d_wh, d_bh = d_whb[:, :, :ONLINE_H_DIM], d_whb[:, :, ONLINE_H_DIM]
                d_wab = torch.cat([d_wa, d_ba.unsqueeze(-1)], dim=-1) @ p_h
                d_wa, d_ba = d_wab[:, :, :ONLINE_H_DIM], d_wab[:, :, ONLINE_H_DIM]

                cands["W_hh"][1:].add_(d_wh).clamp_(-2.5, 2.5)
                cands["U_h"][1:].add_(d_uh).clamp_(-2.5, 2.5)
                cands["b_h"][1:].add_(d_bh).clamp_(-2.0, 2.0)
                cands["W_ah"][1:].add_(d_wa).clamp_(-3.5, 3.5)
                cands["b_a"][1:].add_(d_ba).clamp_(-2.5, 2.5)

            if runner is not None:
                res = runner.eval_batch(
                    cands,
                    x1_ext=blk["x1_ext"],
                    x2_ext=blk["x2_ext"],
                    tgt=blk["tgt"],
                    is_opp=blk["is_opp"],
                    draws=blk["draws"],
                    port_perm=world.port_perm,
                    action_perm=world.action_perm,
                    use_fast=True,
                    ablate=None,
                    collect_cov=True,
                )
            else:
                res = eager_online_eval_batch(
                    cands,
                    x1_ext=blk["x1_ext"],
                    x2_ext=blk["x2_ext"],
                    tgt=blk["tgt"],
                    is_opp=blk["is_opp"],
                    draws=blk["draws"],
                    port_perm=world.port_perm,
                    action_perm=world.action_perm,
                    use_fast=True,
                    ablate=None,
                    collect_cov=True,
                )

            visits_executed += clone_count * block_visits
            best_k = int(torch.argmax(res["acc"]).item())
            last_acc = float(res["acc"][best_k].item())
            for k in ("W_hh", "U_h", "b_h", "W_ah", "b_a"):
                elite[k].copy_(cands[k][best_k])

            ep_slow_mean = float(res["slow_r"][0].item())
            slow_r_ema = 0.85 * slow_r_ema + 0.15 * ep_slow_mean
            if slow_r_ema > 0.65 and ep_slow_mean > 0.60:
                cov_x = _cap_sym_eigs(cov_x + 0.05 * (res["cov_x"] / float(block_visits * 2)), 4.0)
                cov_h = _cap_sym_eigs(cov_h + 0.05 * (res["cov_h"] / float(block_visits * 6)), 8.0)
                p_x = _make_orth_proj(cov_x, 160.0)
                p_h = _make_orth_proj(cov_h, 160.0)

        era_end[era_id] = round(last_acc, 4)

    ev = _evaluate_all_eras(world, elite, runner=runner, use_fast=True, eval_rng=eval_rng, block_visits=block_visits)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = round(time.perf_counter() - t0, 2)

    return {
        "arm": arm,
        "seed": seed,
        "clone_count": clone_count,
        "use_slow": True,
        "use_orth": True,
        "use_fast": True,
        "permute_ports": False,
        "permute_actions": False,
        "param_count": count_online_params(elite),
        "visits_executed": visits_executed,
        "elapsed_s": elapsed_s,
        "end_e0": era_end[0],
        "end_e1": era_end[1],
        "end_e2": era_end[2],
        "end_e3": era_end[3],
        "end_e4": era_end[4],
        "cov_x_trace": round(float(torch.trace(cov_x).item()), 4),
        "cov_h_trace": round(float(torch.trace(cov_h).item()), 4),
        "pre_real_cov_x_trace": pre_real_tr[0],
        "pre_real_cov_h_trace": pre_real_tr[1],
        **ev,
    }


def _build_online_arm_spec(arm: str) -> dict[str, Any]:
    if arm == "online_single_life_orth":
        return {"use_slow": True, "use_orth": True, "use_fast": True, "permute_ports": False, "permute_actions": False, "shuffled_eras": ()}
    if arm == "online_single_life_dual_perm":
        return {"use_slow": True, "use_orth": True, "use_fast": True, "permute_ports": True, "permute_actions": True, "shuffled_eras": ()}
    if arm == "online_no_orth":
        return {"use_slow": True, "use_orth": False, "use_fast": True, "permute_ports": False, "permute_actions": False, "shuffled_eras": ()}
    if arm == "online_fast_only":
        return {"use_slow": False, "use_orth": False, "use_fast": True, "permute_ports": False, "permute_actions": False, "shuffled_eras": ()}
    if arm == "online_no_fast":
        return {"use_slow": True, "use_orth": True, "use_fast": False, "permute_ports": False, "permute_actions": False, "shuffled_eras": ()}
    if arm == "online_shuffled_reward":
        return {"use_slow": True, "use_orth": True, "use_fast": True, "permute_ports": False, "permute_actions": False, "shuffled_eras": (0, 1)}
    raise ValueError(f"Unknown online arm {arm!r}")


def _split_equal_budget_schedule(steps_per_era: int, clone_count: int) -> tuple[int, int]:
    """Split `steps_per_era` blocks evenly across `clone_count * local_blocks * gens_per_era`."""
    if steps_per_era <= 0 or clone_count <= 0:
        raise ValueError("steps_per_era and clone_count must be positive")
    if steps_per_era % clone_count != 0:
        raise ValueError(f"steps_per_era ({steps_per_era}) must be divisible by clone_count ({clone_count}) for exact visit parity")
    blocks_per_clone = steps_per_era // clone_count
    target_local = 4 if clone_count <= 8 else (2 if clone_count <= 16 else 1)
    local_blocks = target_local if (blocks_per_clone >= target_local and blocks_per_clone % target_local == 0) else 1
    gens_per_era = blocks_per_clone // local_blocks
    return local_blocks, gens_per_era


def run_outer_clone_baldwinian_equal_budget(
    *,
    arm: str = "outer_clone_baldwinian_k8_eq",
    seed: int = 9101,
    steps_per_era: int = ONLINE_STEPS_PER_ERA,
    block_visits: int = ONLINE_BLOCK_VISITS,
    clone_count: int = 8,
    sigma_clone: float = 0.015,
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Fair Baldwinian multi-clone baseline: `K` clones EACH run full local plasticity + Adam + orth consolidation.

    Strictly matches `K=1` total visits (`5 * steps_per_era * block_visits = 25,600`), selects winners
    using ONLY within-generation training block performance (zero validation peeking), and projects
    clone exploration perturbations through `(p_x, p_h)` orthogonal subspaces.
    """
    local_blocks, gens_per_era = _split_equal_budget_schedule(int(steps_per_era), int(clone_count))
    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    use_fused = (
        backend in ("auto", "fused")
        and dev.type == "cuda"
        and cuda_online_available(dev, ONLINE_H_DIM, ONLINE_PORTS, ONLINE_ACTION_DIM)
    )
    if backend == "fused" and not use_fused:
        raise RuntimeError("Fused CUDA online backend requested but unavailable")

    world = OnlineContinualWorld(seed=7000 + int(seed), device=dev)
    elite_params = init_online_organism(int(seed), device=dev)
    runner = FusedOnlineSingleLifeRunner(ONLINE_H_DIM, ONLINE_PORTS, ONLINE_ACTION_DIM, dev) if use_fused else None

    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    life_rng = torch.Generator(device=rng_dev).manual_seed(11000 + int(seed))
    eval_rng = torch.Generator(device=rng_dev).manual_seed(81000 + int(seed))

    elite_m = {k: torch.zeros_like(elite_params[k]) for k in ("W_hh", "U_h", "b_h", "W_ah", "b_a")}
    elite_v = {k: torch.zeros_like(elite_params[k]) for k in ("W_hh", "U_h", "b_h", "W_ah", "b_a")}
    adam_t = 0
    elite_h = torch.zeros((ONLINE_H_DIM,), device=dev, dtype=torch.float32)
    elite_h_ema = torch.zeros((ONLINE_H_DIM,), device=dev, dtype=torch.float32)
    elite_f = torch.zeros((ONLINE_ACTION_DIM, ONLINE_H_DIM), device=dev, dtype=torch.float32)
    elite_scalars = torch.zeros((4,), device=dev, dtype=torch.float32)
    elite_cov_x = torch.zeros((ONLINE_PORTS, ONLINE_PORTS), device=dev, dtype=torch.float32)
    elite_cov_h = torch.zeros((ONLINE_H_DIM + 1, ONLINE_H_DIM + 1), device=dev, dtype=torch.float32)
    elite_px = torch.eye(ONLINE_PORTS, device=dev, dtype=torch.float32)
    elite_ph = torch.eye(ONLINE_H_DIM + 1, device=dev, dtype=torch.float32)

    era_end: dict[int, float] = {}
    pre_real_tr = (0.0, 0.0)
    visits_executed = 0
    t0 = time.perf_counter()

    for era_id in range(5):
        if era_id == 2:
            pre_real_tr = (round(float(torch.trace(elite_cov_x).item()), 4), round(float(torch.trace(elite_cov_h).item()), 4))
        last_acc = 0.5
        for _g in range(gens_per_era):
            shared_blks = [world.sample_block(era_id, 1, block_visits, life_rng, shuffled=False) for _ in range(local_blocks)]
            cand_states: list[dict[str, Any]] = []
            cand_scores: list[float] = []
            cand_hits: list[float] = []

            for k_idx in range(clone_count):
                p_k = {k: v.clone() for k, v in elite_params.items()}
                if k_idx > 0 and sigma_clone > 0.0:
                    d_wh = (torch.randn((ONLINE_H_DIM, ONLINE_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32) * sigma_clone).to(dev)
                    d_uh = (torch.randn((ONLINE_H_DIM, ONLINE_PORTS), device=rng_dev, generator=life_rng, dtype=torch.float32) * sigma_clone).to(dev)
                    d_bh = (torch.randn((ONLINE_H_DIM,), device=rng_dev, generator=life_rng, dtype=torch.float32) * sigma_clone).to(dev)
                    d_wa = (torch.randn((ONLINE_ACTION_DIM, ONLINE_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32) * sigma_clone).to(dev)
                    d_ba = (torch.randn((ONLINE_ACTION_DIM,), device=rng_dev, generator=life_rng, dtype=torch.float32) * sigma_clone).to(dev)
                    d_uh = d_uh @ elite_px
                    d_whb = torch.cat([d_wh, d_bh.unsqueeze(1)], dim=1) @ elite_ph
                    d_wh, d_bh = d_whb[:, :ONLINE_H_DIM], d_whb[:, ONLINE_H_DIM]
                    d_wab = torch.cat([d_wa, d_ba.unsqueeze(1)], dim=1) @ elite_ph
                    d_wa, d_ba = d_wab[:, :ONLINE_H_DIM], d_wab[:, ONLINE_H_DIM]
                    p_k["W_hh"].add_(d_wh).clamp_(-2.5, 2.5)
                    p_k["U_h"].add_(d_uh).clamp_(-2.5, 2.5)
                    p_k["b_h"].add_(d_bh).clamp_(-2.0, 2.0)
                    p_k["W_ah"].add_(d_wa).clamp_(-3.5, 3.5)
                    p_k["b_a"].add_(d_ba).clamp_(-2.5, 2.5)

                m_k = {k: v.clone() for k, v in elite_m.items()}
                v_k = {k: v.clone() for k, v in elite_v.items()}
                h_k = elite_h.clone()
                h_ema_k = elite_h_ema.clone()
                f_k = elite_f.clone()
                sc_k = elite_scalars.clone()
                cx_k = elite_cov_x.clone()
                ch_k = elite_cov_h.clone()
                px_k = elite_px.clone()
                ph_k = elite_ph.clone()
                at_k = adam_t

                score_sum = 0.0
                last_hit = 0.5
                for b_idx in range(local_blocks):
                    blk = shared_blks[b_idx]
                    slow_r_ema = float(sc_k[3].item())
                    sigma_eff = 0.20 * max(0.0, min(1.0, 1.0 - max(0.0, slow_r_ema) / 0.70))
                    xi1 = (
                        (torch.randn((block_visits, ONLINE_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32) * sigma_eff).to(dev)
                        if sigma_eff > 1e-4
                        else torch.zeros((block_visits, ONLINE_H_DIM), device=dev, dtype=torch.float32)
                    )
                    xi2 = (
                        (torch.randn((block_visits, ONLINE_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32) * sigma_eff).to(dev)
                        if sigma_eff > 1e-4
                        else torch.zeros((block_visits, ONLINE_H_DIM), device=dev, dtype=torch.float32)
                    )
                    if runner is not None:
                        res = runner.train_block(
                            p_k, h_k, h_ema_k, f_k, sc_k,
                            x1_ext=blk["x1_ext"].squeeze(0), x2_ext=blk["x2_ext"].squeeze(0),
                            tgt=blk["tgt"].squeeze(0), draws=blk["draws"].squeeze(0), shuf_r=None,
                            xi1=xi1, xi2=xi2, port_perm=world.port_perm, action_perm=world.action_perm,
                            sigma_eff=sigma_eff, use_slow=True, use_fast=True,
                        )
                    else:
                        res = eager_online_train_block(
                            p_k, h_k, h_ema_k, f_k, sc_k,
                            x1_ext=blk["x1_ext"].squeeze(0), x2_ext=blk["x2_ext"].squeeze(0),
                            tgt=blk["tgt"].squeeze(0), draws=blk["draws"].squeeze(0), shuf_r=None,
                            xi1=xi1, xi2=xi2, port_perm=world.port_perm, action_perm=world.action_perm,
                            sigma_eff=sigma_eff, use_slow=True, use_fast=True,
                        )
                    visits_executed += block_visits
                    at_k += 1
                    _apply_adam_orth_step(res, p_k, m_k, v_k, p_x=px_k, p_h=ph_k, adam_t=at_k, use_orth=True)

                    slow_r_ema_after = float(sc_k[3].item())
                    ep_slow_mean = float(res["ep_slow_r_sum"].item()) / float(block_visits)
                    if slow_r_ema_after > 0.65 and ep_slow_mean > 0.60:
                        cx_k = _cap_sym_eigs(cx_k + 0.05 * (res["cov_x"] / float(block_visits * 2)), 4.0)
                        ch_k = _cap_sym_eigs(ch_k + 0.05 * (res["cov_h"] / float(block_visits * 6)), 8.0)
                        px_k = _make_orth_proj(cx_k, 160.0)
                        ph_k = _make_orth_proj(ch_k, 160.0)

                    last_hit = float(res["ep_hits"].item()) / float(block_visits)
                    score_sum += last_hit + 0.25 * ep_slow_mean

                cand_scores.append(score_sum / float(local_blocks))
                cand_hits.append(last_hit)
                cand_states.append({
                    "params": p_k, "m": m_k, "v": v_k, "adam_t": at_k,
                    "h": h_k, "h_ema": h_ema_k, "f": f_k, "sc": sc_k,
                    "cx": cx_k, "ch": ch_k, "px": px_k, "ph": ph_k,
                })

            best_k = int(np.argmax(cand_scores))
            win = cand_states[best_k]
            elite_params = win["params"]
            elite_m = win["m"]
            elite_v = win["v"]
            adam_t = win["adam_t"]
            elite_h = win["h"]
            elite_h_ema = win["h_ema"]
            elite_f = win["f"]
            elite_scalars = win["sc"]
            elite_cov_x = win["cx"]
            elite_cov_h = win["ch"]
            elite_px = win["px"]
            elite_ph = win["ph"]
            last_acc = cand_hits[best_k]

        era_end[era_id] = round(last_acc, 4)

    ev = _evaluate_all_eras(world, elite_params, runner=runner, use_fast=True, eval_rng=eval_rng, block_visits=block_visits)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "arm": arm,
        "seed": seed,
        "clone_count": clone_count,
        "use_slow": True,
        "use_orth": True,
        "use_fast": True,
        "permute_ports": False,
        "permute_actions": False,
        "param_count": count_online_params(elite_params),
        "visits_executed": visits_executed,
        "elapsed_s": elapsed_s,
        "end_e0": era_end[0],
        "end_e1": era_end[1],
        "end_e2": era_end[2],
        "end_e3": era_end[3],
        "end_e4": era_end[4],
        "cov_x_trace": round(float(torch.trace(elite_cov_x).item()), 4),
        "cov_h_trace": round(float(torch.trace(elite_cov_h).item()), 4),
        "pre_real_cov_x_trace": pre_real_tr[0],
        "pre_real_cov_h_trace": pre_real_tr[1],
        **ev,
    }


def run_outer_clone_tuned_es_k16_eq(
    *,
    arm: str = "outer_clone_tuned_es_k16_eq",
    seed: int = 9101,
    steps_per_era: int = ONLINE_STEPS_PER_ERA,
    block_visits: int = ONLINE_BLOCK_VISITS,
    clone_count: int = 16,
    sigma_es: float = DEFAULT_TUNED_ES_SIGMA,
    lr_es: float = DEFAULT_TUNED_ES_LR,
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Fair black-box outer ES baseline: `K = 16` antithetic NES (`4x` more generations than `K=64`), Adam + `orth_subspace`."""
    if clone_count % 2 != 0 or clone_count < 4:
        raise ValueError(f"clone_count must be even >= 4 for antithetic NES, got {clone_count}")
    if steps_per_era % clone_count != 0:
        raise ValueError(f"steps_per_era ({steps_per_era}) must be divisible by clone_count ({clone_count})")

    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    use_fused = (
        backend in ("auto", "fused")
        and dev.type == "cuda"
        and cuda_online_available(dev, ONLINE_H_DIM, ONLINE_PORTS, ONLINE_ACTION_DIM)
    )
    if backend == "fused" and not use_fused:
        raise RuntimeError("Fused CUDA online backend requested but unavailable")

    world = OnlineContinualWorld(seed=7000 + int(seed), device=dev)
    center = init_online_organism(int(seed), device=dev)
    runner = FusedOnlineSingleLifeRunner(ONLINE_H_DIM, ONLINE_PORTS, ONLINE_ACTION_DIM, dev) if use_fused else None

    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    life_rng = torch.Generator(device=rng_dev).manual_seed(11000 + int(seed))
    eval_rng = torch.Generator(device=rng_dev).manual_seed(81000 + int(seed))

    m_es = {k: torch.zeros_like(center[k]) for k in ("W_hh", "U_h", "b_h", "W_ah", "b_a")}
    v_es = {k: torch.zeros_like(center[k]) for k in ("W_hh", "U_h", "b_h", "W_ah", "b_a")}
    adam_t = 0
    cov_x = torch.zeros((ONLINE_PORTS, ONLINE_PORTS), device=dev, dtype=torch.float32)
    cov_h = torch.zeros((ONLINE_H_DIM + 1, ONLINE_H_DIM + 1), device=dev, dtype=torch.float32)
    p_x = torch.eye(ONLINE_PORTS, device=dev, dtype=torch.float32)
    p_h = torch.eye(ONLINE_H_DIM + 1, device=dev, dtype=torch.float32)

    gens_per_era = steps_per_era // clone_count
    half_k = clone_count // 2
    slow_r_ema = 0.0
    era_end: dict[int, float] = {}
    pre_real_tr = (0.0, 0.0)
    visits_executed = 0
    t0 = time.perf_counter()

    for era_id in range(5):
        if era_id == 2:
            pre_real_tr = (round(float(torch.trace(cov_x).item()), 4), round(float(torch.trace(cov_h).item()), 4))
        last_acc = 0.5
        for _g in range(gens_per_era):
            blk = world.sample_block(era_id, 1, block_visits, life_rng, shuffled=False)
            e_wh = (torch.randn((half_k, ONLINE_H_DIM, ONLINE_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32)).to(dev)
            e_uh = (torch.randn((half_k, ONLINE_H_DIM, ONLINE_PORTS), device=rng_dev, generator=life_rng, dtype=torch.float32)).to(dev)
            e_bh = (torch.randn((half_k, ONLINE_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32)).to(dev)
            e_wa = (torch.randn((half_k, ONLINE_ACTION_DIM, ONLINE_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32)).to(dev)
            e_ba = (torch.randn((half_k, ONLINE_ACTION_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32)).to(dev)

            eps = {
                "W_hh": torch.cat([e_wh, -e_wh], dim=0),
                "U_h": torch.cat([e_uh, -e_uh], dim=0) @ p_x,
                "b_h": torch.cat([e_bh, -e_bh], dim=0),
                "W_ah": torch.cat([e_wa, -e_wa], dim=0),
                "b_a": torch.cat([e_ba, -e_ba], dim=0),
            }
            whb = torch.cat([eps["W_hh"], eps["b_h"].unsqueeze(-1)], dim=-1) @ p_h
            eps["W_hh"], eps["b_h"] = whb[:, :, :ONLINE_H_DIM], whb[:, :, ONLINE_H_DIM]
            wab = torch.cat([eps["W_ah"], eps["b_a"].unsqueeze(-1)], dim=-1) @ p_h
            eps["W_ah"], eps["b_a"] = wab[:, :, :ONLINE_H_DIM], wab[:, :, ONLINE_H_DIM]

            cands = {
                k: (center[k].unsqueeze(0).expand(clone_count, *center[k].shape).clone() + sigma_es * eps[k] if k in eps else center[k].unsqueeze(0).expand(clone_count, *center[k].shape).clone())
                for k in center
            }
            cands["W_hh"].clamp_(-2.5, 2.5)
            cands["U_h"].clamp_(-2.5, 2.5)
            cands["b_h"].clamp_(-2.0, 2.0)
            cands["W_ah"].clamp_(-3.5, 3.5)
            cands["b_a"].clamp_(-2.5, 2.5)

            if runner is not None:
                res = runner.eval_batch(
                    cands, x1_ext=blk["x1_ext"], x2_ext=blk["x2_ext"], tgt=blk["tgt"], is_opp=blk["is_opp"],
                    draws=blk["draws"], port_perm=world.port_perm, action_perm=world.action_perm,
                    use_fast=True, ablate=None, collect_cov=True,
                )
            else:
                res = eager_online_eval_batch(
                    cands, x1_ext=blk["x1_ext"], x2_ext=blk["x2_ext"], tgt=blk["tgt"], is_opp=blk["is_opp"],
                    draws=blk["draws"], port_perm=world.port_perm, action_perm=world.action_perm,
                    use_fast=True, ablate=None, collect_cov=True,
                )

            visits_executed += clone_count * block_visits
            fit = (res["acc"] + 0.15 * res["slow_r"]).detach().cpu().numpy()
            ranks = np.empty_like(fit)
            order = np.argsort(fit)
            ranks[order] = np.linspace(-0.5, 0.5, clone_count)
            w_fit = torch.tensor(ranks, device=dev, dtype=torch.float32)

            adam_t += 1
            grads = {
                key: torch.einsum("k,k...->...", w_fit, eps[key]) / (float(clone_count) * float(sigma_es))
                for key in ("W_hh", "U_h", "b_h", "W_ah", "b_a")
            }
            _apply_adam_orth_step(
                {"g_Wh": grads["W_hh"], "g_Uh": grads["U_h"], "g_bh": grads["b_h"], "g_Wa": grads["W_ah"], "g_ba": grads["b_a"]},
                center, m_es, v_es, p_x=p_x, p_h=p_h, adam_t=adam_t, use_orth=True, lr_hid=lr_es, lr_act=lr_es,
            )

            best_k = int(np.argmax(fit))
            last_acc = float(res["acc"][best_k].item())
            ep_slow_mean = float(res["slow_r"][best_k].item())
            slow_r_ema = 0.85 * slow_r_ema + 0.15 * ep_slow_mean
            if slow_r_ema > 0.65 and ep_slow_mean > 0.60:
                cov_x = _cap_sym_eigs(cov_x + 0.05 * (res["cov_x"] / float(block_visits * 2)), 4.0)
                cov_h = _cap_sym_eigs(cov_h + 0.05 * (res["cov_h"] / float(block_visits * 6)), 8.0)
                p_x = _make_orth_proj(cov_x, 160.0)
                p_h = _make_orth_proj(cov_h, 160.0)

        era_end[era_id] = round(last_acc, 4)

    ev = _evaluate_all_eras(world, center, runner=runner, use_fast=True, eval_rng=eval_rng, block_visits=block_visits)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "arm": arm,
        "seed": seed,
        "clone_count": clone_count,
        "use_slow": True,
        "use_orth": True,
        "use_fast": True,
        "permute_ports": False,
        "permute_actions": False,
        "param_count": count_online_params(center),
        "visits_executed": visits_executed,
        "elapsed_s": elapsed_s,
        "end_e0": era_end[0],
        "end_e1": era_end[1],
        "end_e2": era_end[2],
        "end_e3": era_end[3],
        "end_e4": era_end[4],
        "cov_x_trace": round(float(torch.trace(cov_x).item()), 4),
        "cov_h_trace": round(float(torch.trace(cov_h).item()), 4),
        "pre_real_cov_x_trace": pre_real_tr[0],
        "pre_real_cov_h_trace": pre_real_tr[1],
        **ev,
    }


def run_online_arm(
    arm: str,
    seed: int,
    *,
    steps_per_era: int = ONLINE_STEPS_PER_ERA,
    block_visits: int = ONLINE_BLOCK_VISITS,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    if arm == "outer_clone_64_orth_eq":
        return run_outer_clone_64_equal_budget(
            arm=arm,
            seed=seed,
            steps_per_era=steps_per_era,
            block_visits=block_visits,
            device_choice=str(device),
        )
    if arm == "outer_clone_baldwinian_k8_eq":
        return run_outer_clone_baldwinian_equal_budget(
            arm=arm,
            seed=seed,
            steps_per_era=steps_per_era,
            block_visits=block_visits,
            clone_count=8,
            device_choice=str(device),
        )
    if arm == "outer_clone_baldwinian_k16_eq":
        return run_outer_clone_baldwinian_equal_budget(
            arm=arm,
            seed=seed,
            steps_per_era=steps_per_era,
            block_visits=block_visits,
            clone_count=16,
            device_choice=str(device),
        )
    if arm == "outer_clone_tuned_es_k16_eq":
        return run_outer_clone_tuned_es_k16_eq(
            arm=arm,
            seed=seed,
            steps_per_era=steps_per_era,
            block_visits=block_visits,
            clone_count=16,
            device_choice=str(device),
        )
    spec = _build_online_arm_spec(arm)
    return run_online_single_life(
        arm=arm,
        seed=seed,
        steps_per_era=steps_per_era,
        block_visits=block_visits,
        device_choice=str(device),
        **spec,
    )


def summarize_online_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    fields = (
        "elapsed_s", "clone_count", "visits_executed", "param_count",
        "cov_x_trace", "cov_h_trace", "pre_real_cov_x_trace", "pre_real_cov_h_trace",
        "zs_e0_sem", "zs_e1_dyn_opp", "zs_e2_xor", "zs_e3_dyn_opp", "zs_e4_sem_conflict",
        "zs_sem3_mean", "zs_dyn2_mean", "zs_all5_mean",
        "zF_e0_sem", "zF_e1_dyn_opp", "zF_e2_xor", "zF_e3_dyn_opp", "zF_e4_sem_conflict",
        "zF_sem3_mean", "zhd_e2_xor", "eval_F_norm_mean",
    )
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)
    summary: dict[str, dict[str, Any]] = {}
    for arm, rows in by_arm.items():
        summary[arm] = {"n": len(rows), **{k: round(float(np.mean([float(r[k]) for r in rows])), 4) for k in fields}}
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="V3 Pillar 4: Single-life unbroken online evolution & consolidation suite")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run-suite")
    pr.add_argument("--arms", default=",".join(DEFAULT_ONLINE_ARMS))
    pr.add_argument("--seeds", default="9101,9102,9103,9104,9105")
    pr.add_argument("--steps-per-era", type=int, default=ONLINE_STEPS_PER_ERA)
    pr.add_argument("--block-visits", type=int, default=ONLINE_BLOCK_VISITS)
    pr.add_argument("--device", default="cuda")
    pr.add_argument("--output", default="")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "run-suite":
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        runs = [
            run_online_arm(
                arm, s, steps_per_era=args.steps_per_era, block_visits=args.block_visits, device=args.device
            )
            for arm in arms
            for s in seeds
        ]
        doc = {"suite": "v3_online", "summary": summarize_online_runs(runs), "runs": runs}
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(doc["summary"], indent=2))


if __name__ == "__main__":
    main()
