"""Wave B3 (`self-evolving-v4`): Compositional OOD & H=3 delayed-credit sequence learning on `K=1`.

Runs a single unbroken `K=1` continuous-time modular organism (`N=64 = 4x16`, `P=20`, `A=4`,
`3,204` params) across 4 unlabeled eras with B2-inherited smooth exponential decay orthogonal
subspace consolidation (`decay_gamma = 0.998`):
  - Era 0 (`H=1`, 32x24 visits): primitive A (`c0 -> pi_0(c0)` on orthogonal sensory basis `Q[0:4]`)
  - Era 1 (`H=1`, 32x24 visits): primitive B (`c1 -> pi_1(c1)` on orthogonal sensory basis `Q[4:8]`)
  - Era 2 (`H=2`, 144x48 visits): zero-reward intermediate step + delayed cross-step composition on
    balanced 24/32 `(c0, m, c1)` triples (`x0 = e2_p0_amp*u_p0[c0] + e2_op_amp*u_op[m]`,
    `x1 = e2_c1_amp*v_c1[c1]` with non-antipodal orthogonal basis on `q[16:18]`, `tgt0 = pi_0(c0)`,
    `tgt1 = e2_pair[compose(c1, m)]`), strictly zero-shot evaluated (`zero_F` and `zero_F_h_step`)
    on the 8 unseen `(c0, m, c1)` triples with zero marginal shortcut between `c0` and `tgt1`
  - Era 3 (`H=3`, 52x48 visits): dynamic 3-step reversal chains with zero intermediate reward and
    terminal return (`+1.0` exact, `-(miss_frac)^2` otherwise), solved via exact rank-H selective
    subspace damping `(E_f, C_k)` without materializing `(64, 64)` matrices and `slow_p`-routed
    efference under soft-bounded slow logits (`SLOW_CAP = 2.1`)
"""

from __future__ import annotations

import argparse
import json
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
    apply_v4_orth_adam_step,
    compute_v4_orth_projectors,
    count_v4_params,
    init_v4_adam_state,
    init_v4_organism,
    zero_sum_fast_eff_target,
    zero_sum_reinforce_motor_grad,
)

V4_B3_N_ERAS = 4
V4_B3_MAX_H = 3
V4_B3_ERA_BLOCKS = (32, 32, 144, 52)
V4_B3_ERA_VISITS = (24, 24, 48, 48)
V4_B3_EVAL_VISITS = (24, 24, 24, 60)
V4_B3_DECAY_GAMMA = 0.998

V4_B3_GAIN = 2.5
V4_B3_SLOW_CAP = 2.1
V4_B3_ELIG_GAMMA = 0.92
V4_B3_FIXED_GATE_F = 1.35
V4_B3_FIXED_ETA_F = 2.80

V4_B3_ARMS = (
    "v4_b3_multi_step_orth",
    "v4_b3_single_step_elig",
    "v4_b3_no_fast",
    "v4_b3_no_orth",
    "v4_b3_static_orth",
    "v4_b3_fixed_plasticity",
    "v4_b3_dual_perm",
    "v4_b3_shuffled_reward",
)

V4_B3_METRICS = (
    "ret_all4_score",
    "ret_e0_primA",
    "ret_e1_primB",
    "ret_e2_id24_exact",
    "ood_e2_unseen8_exact",
    "ood_e2_unseen8_s0",
    "ood_e2_unseen8_s1",
    "ood_e2_zhs_exact",
    "ood_e2_zhs_s1",
    "ret_e3_h3_exact",
    "ret_e3_h3_opp",
    "ret_e3_h3_step0",
    "ret_e3_h3_zF_opp",
    "ret_e3_h3_zhs_exact",
    "zF_prim_mean",
    "cos_kn_e3",
    "post_life_cov_x",
    "post_life_cov_h",
)

_HET_PATTERNS_H3 = (
    (0, 1, 0),
    (1, 0, 1),
    (0, 0, 1),
    (1, 1, 0),
    (0, 1, 1),
    (1, 0, 0),
)


class CompositionalSeqWorld:
    """4-era unlabeled compositional & delayed-sequence POMDP world."""

    def __init__(
        self,
        *,
        variant: str = "standard",
        seed: int = 4301,
        permute_ports: bool = False,
        permute_actions: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        if variant not in ("standard", "holdout"):
            raise ValueError(f"Unsupported variant {variant!r}; expected 'standard' or 'holdout'")
        self.variant = str(variant)
        self.seed = int(seed)
        self.device = torch.device(device)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + (77777 if self.variant == "holdout" else 0))

        q_mat, _ = torch.linalg.qr(torch.randn((V4_P_EXT, V4_P_EXT), generator=gen, dtype=torch.float32))
        self.q = q_mat.to(self.device)
        self.u_p0 = self.q[0:4].contiguous()
        self.u_p1 = self.q[4:8].contiguous()
        self.u_dyn = self.q[8:14].reshape(2, 3, V4_P_EXT).contiguous()
        self.u_op = self.q[14:16].contiguous()
        c20, s20 = 0.9396926, 0.3420201  # cos(20 deg), sin(20 deg)
        self.v_c1 = torch.stack(
            [
                self.q[16],
                self.q[17],
                c20 * self.q[16] - s20 * self.q[17],
                -s20 * self.q[16] + c20 * self.q[17],
            ],
            dim=0,
        ).contiguous()

        self.pi_0 = torch.randperm(V4_ACTION_DIM, generator=gen, dtype=torch.long).to(self.device)
        self.pi_1 = torch.randperm(V4_ACTION_DIM, generator=gen, dtype=torch.long).to(self.device)
        self.e2_pair = torch.randperm(V4_ACTION_DIM, generator=gen, dtype=torch.long)[:2].to(self.device)

        e3_pairs = []
        e3_tpls = []
        for _ in range(2):
            p = torch.randperm(V4_ACTION_DIM, generator=gen, dtype=torch.long)[:2]
            e3_pairs.append(p)
            pat_idx = int(torch.randint(0, len(_HET_PATTERNS_H3), (1,), generator=gen).item())
            e3_tpls.append(list(_HET_PATTERNS_H3[pat_idx]))
        self.e3_pairs = torch.stack(e3_pairs, dim=0).to(self.device)
        self.e3_templates = torch.tensor(e3_tpls, dtype=torch.long, device=self.device)

        if self.variant == "standard":
            self.gap_min, self.gap_max = 1, 4
            self.s_ticks = 2
            self.delay_ticks = 1
            self.e3_flip_period = 20
            self.amp = 2.15
            self.e2_p0_amp = 1.95
            self.e2_op_amp = 2.25
            self.e2_c1_amp = 2.15
            self.noise_std = 0.10
            self.e2_ood_rule = "diag"
            ood_triples = [(c0, m, c0) for c0 in range(4) for m in range(2)]
            id_triples = [(c0, m, c1) for c0 in range(4) for c1 in range(4) if c0 != c1 for m in range(2)]
        else:
            self.gap_min, self.gap_max = 1, 7
            self.s_ticks = 2
            self.delay_ticks = 2
            self.e3_flip_period = 16
            self.amp = 2.00
            self.e2_p0_amp = 1.85
            self.e2_op_amp = 2.15
            self.e2_c1_amp = 2.05
            self.noise_std = 0.14
            self.e2_ood_rule = "antidiag"
            ood_triples = [(c0, m, 3 - c0) for c0 in range(4) for m in range(2)]
            id_triples = [(c0, m, c1) for c0 in range(4) for c1 in range(4) if (c0 + c1) != 3 for m in range(2)]

        self.e2_ood_triples = torch.tensor(ood_triples, dtype=torch.long, device=self.device)
        self.e2_id_triples = torch.tensor(id_triples, dtype=torch.long, device=self.device)

        self.era_horizons = (1, 1, 2, 3)
        self.era_blocks = V4_B3_ERA_BLOCKS
        self.era_visits = V4_B3_ERA_VISITS

        if permute_ports:
            self.port_perm = torch.randperm(V4_PORTS, generator=gen, dtype=torch.long).to(self.device)
        else:
            self.port_perm = torch.arange(V4_PORTS, device=self.device, dtype=torch.long)

        if permute_actions:
            self.action_perm = torch.randperm(V4_ACTION_DIM, generator=gen, dtype=torch.long).to(self.device)
        else:
            self.action_perm = torch.arange(V4_ACTION_DIM, device=self.device, dtype=torch.long)

    def _draw_int(self, rng: torch.Generator, low: int, high: int, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randint(low, high, shape, device=rng.device, generator=rng, dtype=torch.long).to(self.device)

    def _draw_uniform(self, rng: torch.Generator, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, device=rng.device, generator=rng, dtype=torch.float32).to(self.device)

    def _draw_normal(self, rng: torch.Generator, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, device=rng.device, generator=rng, dtype=torch.float32).to(self.device)

    def _compose_step1_target(self, c1: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        bit = (c1 & 1) ^ m
        if self.variant != "standard":
            bit = 1 - bit
        return self.e2_pair[bit]

    @torch.no_grad()
    def sample_episodes(
        self,
        era_id: int,
        lives: int,
        visits: int,
        rng: torch.Generator,
        *,
        split: str = "train",
        shuffled: bool = False,
    ) -> dict[str, Any]:
        """Sample `(lives, visits)` compositional/sequential episodes for `era_id`."""
        if split not in ("train", "id", "ood"):
            raise ValueError(f"Unsupported split {split!r}")
        dev = self.device
        h_steps = self.era_horizons[era_id]
        gap_ticks = self._draw_int(rng, self.gap_min, self.gap_max + 1, (lives, visits)).to(torch.int32)
        draws = self._draw_uniform(rng, (lives, visits, h_steps))
        noise = self._draw_normal(rng, (lives, visits, h_steps, V4_P_EXT)) * self.noise_std
        is_opp = torch.zeros((lives, visits), device=dev, dtype=torch.int32)
        ctx_step_id = torch.zeros((lives, visits, h_steps), device=dev, dtype=torch.long)

        if era_id == 0:
            c0 = self._draw_int(rng, 0, 4, (lives, visits))
            x_ext = self.amp * self.u_p0[c0].unsqueeze(2) + noise
            tgt = self.pi_0[c0].unsqueeze(2)
            ctx_step_id[:, :, 0] = c0
        elif era_id == 1:
            c1 = self._draw_int(rng, 0, 4, (lives, visits))
            x_ext = self.amp * self.u_p1[c1].unsqueeze(2) + noise
            tgt = self.pi_1[c1].unsqueeze(2)
            ctx_step_id[:, :, 0] = 4 + c1
        elif era_id == 2:
            pool = self.e2_ood_triples if split == "ood" else self.e2_id_triples
            p_idx = self._draw_int(rng, 0, int(pool.shape[0]), (lives, visits))
            tri = pool[p_idx]  # (lives, visits, 3) -> (c0, m, c1)
            c0 = tri[:, :, 0]
            m = tri[:, :, 1]
            c1 = tri[:, :, 2]
            x0 = self.e2_p0_amp * self.u_p0[c0] + self.e2_op_amp * self.u_op[m]
            x1 = self.e2_c1_amp * self.v_c1[c1]
            x_ext = torch.stack([x0, x1], dim=2) + noise
            t0 = self.pi_0[c0]
            t1 = self._compose_step1_target(c1, m)
            tgt = torch.stack([t0, t1], dim=2)
            ctx_step_id[:, :, 0] = 8 + 4 * m + c0
            ctx_step_id[:, :, 1] = 16 + 4 * m + c1
        else:
            c_seq = self._draw_int(rng, 0, 2, (lives, visits))
            x_ext = self.amp * self.u_dyn[c_seq] + noise
            init_flip = self._draw_int(rng, 0, 2, (lives, 2))
            cur_flip = init_flip.clone()
            tgt = torch.empty((lives, visits, 3), device=dev, dtype=torch.long)
            row_idx = torch.arange(lives, device=dev)
            for v in range(visits):
                if v > 0 and (v % self.e3_flip_period) == 0:
                    flip_ctx = (v // self.e3_flip_period - 1) % 2
                    cur_flip[:, flip_ctx] = 1 - cur_flip[:, flip_ctx]
                cv = c_seq[:, v]
                fv = cur_flip[row_idx, cv]
                is_opp[:, v] = (fv != init_flip[row_idx, cv]).to(torch.int32)
                base_bits = self.e3_templates[cv]
                eff_bits = torch.where(fv.unsqueeze(1) == 1, 1 - base_bits, base_bits)
                pair_v = self.e3_pairs[cv]
                tgt[:, v, :] = torch.gather(pair_v, 1, eff_bits)
                for s in range(3):
                    ctx_step_id[:, v, s] = 24 + 3 * cv + s

        shuf_r = (
            (2.0 * self._draw_int(rng, 0, 2, (lives, visits)).to(torch.float32) - 1.0)
            if shuffled
            else None
        )
        return {
            "x_ext": x_ext,
            "tgt": tgt,
            "is_opp": is_opp,
            "ctx_step_id": ctx_step_id,
            "gap_ticks": gap_ticks,
            "draws": draws,
            "shuf_r": shuf_r,
        }


def init_v4_seq_state(device: torch.device | str = "cpu") -> dict[str, Any]:
    """Initialize unbroken `K=1` persistent state for Wave B3."""
    dev = torch.device(device)
    return {
        "h": torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32),
        "h_ema": torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32),
        "F": torch.zeros((V4_ACTION_DIM, V4_H_DIM), device=dev, dtype=torch.float32),
        # [r_base, slow_r_base, r_ext_ema, slow_r_ema, shock_ema, r_fast_base]
        "scalars": torch.zeros((6,), device=dev, dtype=torch.float32),
        "r_prev": torch.zeros((1,), device=dev, dtype=torch.float32),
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
    probs_log = torch.softmax(V4_LOGIT_CAP * torch.tanh((V4_B3_GAIN * log_ordered) / V4_LOGIT_CAP), dim=-1)
    if float(eps_exp) > 0.0:
        probs_log = (1.0 - float(eps_exp)) * probs_log + (float(eps_exp) / float(V4_ACTION_DIM))
    cdf = torch.cumsum(probs_log, dim=-1)
    a_log = int((draw_u >= cdf[:-1]).sum().item())
    a_phys = int(inv_act[a_log].item())
    probs_phys = torch.zeros_like(probs_log)
    probs_phys[inv_act] = probs_log
    return a_log, a_phys, probs_phys


@torch.no_grad()
def eager_v4_seq_train_block(
    params: dict[str, torch.Tensor],
    state: dict[str, Any],
    *,
    x_ext: torch.Tensor,
    tgt: torch.Tensor,
    gap_ticks: torch.Tensor,
    draws: torch.Tensor,
    shuf_r: torch.Tensor | None,
    xi: torch.Tensor | None,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    s_ticks: int = 2,
    delay_ticks: int = 1,
    sigma_eff: float = 0.16,
    trace_mode: str = "multi_step",
    elig_gamma: float = V4_B3_ELIG_GAMMA,
    use_meta_plasticity: bool = True,
    fixed_gate_f: float = V4_B3_FIXED_GATE_F,
    fixed_eta_f: float = V4_B3_FIXED_ETA_F,
    use_slow: bool = True,
    use_fast: bool = True,
) -> dict[str, torch.Tensor]:
    """Execute one unbroken `v_n`-visit continuous-time Wave B3 training block with H-step trace."""
    if trace_mode not in ("multi_step", "single_step"):
        raise ValueError(f"Unsupported trace_mode {trace_mode!r}")
    dev = params["W_loc"].device
    v_n, h_steps = int(tgt.shape[0]), int(tgt.shape[1])
    if h_steps < 1 or h_steps > V4_B3_MAX_H:
        raise ValueError(f"h_steps must be in [1, {V4_B3_MAX_H}], got {h_steps}")

    pp = port_perm.to(device=dev, dtype=torch.long) if port_perm is not None else torch.arange(V4_PORTS, device=dev)
    ap = action_perm.to(device=dev, dtype=torch.long) if action_perm is not None else torch.arange(V4_ACTION_DIM, device=dev)
    inv_act = torch.argsort(ap)
    p19_phys = int((pp == (V4_PORTS - 1)).nonzero(as_tuple=False).item())
    p18_phys = int((pp == (V4_PORTS - 2)).nonzero(as_tuple=False).item())
    multi_step = trace_mode == "multi_step"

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
    r_fast_base = float(scalars[5].item())
    r_ext_prev = float(state["r_prev"][0].item())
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
    ep_ext_sum = 0.0
    ones1 = torch.ones((1,), device=dev, dtype=torch.float32)

    def _acc_cov_h(target: torch.Tensor, h_vec: torch.Tensor) -> None:
        aug = torch.cat([h_vec, ones1])
        target.add_(torch.outer(aug, aug))

    for v in range(v_n):
        gt = int(gap_ticks[v].item())
        ux_gap = u_h[:, p19_phys] * r_ext_prev if abs(r_ext_prev) > 0.0 else None
        for _ in range(gt):
            h.copy_(_recurrent_step_single(params, h, ux_gap, None))

        h_sums: list[torch.Tensor] = []
        h_cross_sums: list[torch.Tensor] = []
        h_decs: list[torch.Tensor] = []
        vns: list[torch.Tensor] = []
        xs: list[torch.Tensor] = []
        kns: list[torch.Tensor] = []
        fks: list[torch.Tensor] = []
        slow_phys_list: list[torch.Tensor] = []
        slow_ps: list[torch.Tensor] = []
        a_logs: list[int] = []
        a_physs: list[int] = []
        slow_acts: list[int] = []

        eps_exp = 0.06 if shock_ema > 0.40 else 0.0

        for s in range(h_steps):
            if s > 0:
                vn_prev = vns[s - 1]
                for _ in range(delay_ticks):
                    hp = h.clone()
                    _acc_cov_h(cov_h, hp)
                    h_sums[s - 1].add_(hp)
                    h_cross_sums[s - 1].add_(hp[idx_cross])
                    h.copy_(_recurrent_step_single(params, hp, None, vn_prev))

            x_raw = torch.zeros((V4_PORTS,), device=dev, dtype=torch.float32)
            x_raw[:V4_P_EXT] = x_ext[v, s]
            x_vec = x_raw[pp]
            x_vec[p18_phys] = 1.0
            if s == 0:
                x_vec[p19_phys] = r_ext_prev
            cov_x.add_(float(s_ticks) * torch.outer(x_vec, x_vec))
            ux = u_h @ x_vec

            vn = (
                xi[v, s]
                if (use_slow and xi is not None and sigma_eff > 1e-4)
                else torch.zeros_like(h)
            )
            h_sum = torch.zeros_like(h)
            h_csum = torch.zeros_like(params["W_cross"])
            for _ in range(s_ticks):
                hp = h.clone()
                _acc_cov_h(cov_h, hp)
                h_sum.add_(hp)
                h_csum.add_(hp[idx_cross])
                h.copy_(_recurrent_step_single(params, hp, ux, vn))

            h_dec = h.clone()
            _acc_cov_h(cov_h, h_dec)
            _acc_cov_h(cov_h_dec, h_dec)

            if init_flag == 0 and s == 0:
                h_ema.copy_(h_dec)
            else:
                h_ema.mul_(0.82).add_(h_dec, alpha=0.18)
            kn = adaptive_mean_relu_key(h_dec, h_ema)
            raw_slow = w_ah @ h_dec + b_a
            slow_phys = V4_B3_SLOW_CAP * torch.tanh(raw_slow / V4_B3_SLOW_CAP)
            fk = (f_mat @ kn) if use_fast else torch.zeros_like(slow_phys)
            logits_tot = slow_phys + fk
            a_log, a_phys, _ = _sample_action_single(
                logits_tot, inv_act, float(draws[v, s].item()), eps_exp=eps_exp
            )

            slow_p = torch.softmax(V4_LOGIT_CAP * torch.tanh((V4_B3_GAIN * slow_phys) / V4_LOGIT_CAP), dim=-1)
            slow_log = slow_phys[inv_act]
            slow_act = int(torch.argmax(slow_log).item())

            h_sums.append(h_sum)
            h_cross_sums.append(h_csum)
            h_decs.append(h_dec)
            vns.append(vn)
            xs.append(x_vec)
            kns.append(kn)
            fks.append(fk)
            slow_phys_list.append(slow_phys)
            slow_ps.append(slow_p)
            a_logs.append(a_log)
            a_physs.append(a_phys)
            slow_acts.append(slow_act)

        hits = sum(1 for s in range(h_steps) if a_logs[s] == int(tgt[v, s].item()))
        exact = 1.0 if hits == h_steps else 0.0
        ep_hits += exact
        frac = float(hits) / float(h_steps)
        miss_frac = float(h_steps - hits) / float(h_steps)
        if shuf_r is not None:
            r_lin = float(shuf_r[v].item())
            r_term = float(shuf_r[v].item())
        else:
            r_lin = 2.0 * frac - 1.0
            r_term = 1.0 if hits == h_steps else -(miss_frac * miss_frac)
        ep_ext_sum += r_term

        match_cnt = sum(1 for s in range(h_steps) if slow_acts[s] == a_logs[s])
        if match_cnt == h_steps:
            r_slow = r_term
        elif r_term > 0.0:
            r_slow = -r_term * (1.0 - 2.0 * (float(match_cnt) / float(h_steps)))
        else:
            r_slow = r_term * (float(match_cnt) / float(h_steps))
        ep_slow_r += r_slow

        adv_tot = r_lin - r_base
        adv_slow = r_slow - slow_r_base
        m_sig = adv_tot

        r_base = 0.94 * r_base + 0.06 * r_lin
        slow_r_base = 0.94 * slow_r_base + 0.06 * r_slow
        r_fast_base = 0.85 * r_fast_base + 0.15 * r_term
        r_ext_ema = 0.96 * r_ext_ema + 0.04 * r_term
        slow_r_ema = 0.975 * slow_r_ema + 0.025 * r_slow
        r_ext_prev = r_term

        p_slow_chain = sum(float(slow_ps[s][a_physs[s]].item()) for s in range(h_steps)) / float(h_steps)
        s_slow = r_term * (2.0 * p_slow_chain - 1.0)
        u_v = max(0.0, min(1.40, 0.85 - s_slow))
        if init_flag == 0:
            shock_ema = u_v
            init_flag = 1
        else:
            shock_ema = 0.85 * shock_ema + 0.15 * u_v

        if use_meta_plasticity:
            gate_eff = max(0.70, min(1.65, 0.70 + 1.40 * max(0.0, shock_ema - 0.25)))
            eta_f_eff = max(0.50, min(3.20, 0.50 + 4.50 * max(0.0, shock_ema - 0.25)))
        else:
            gate_eff = float(fixed_gate_f)
            eta_f_eff = float(fixed_eta_f)

        k_start = 0 if multi_step else (h_steps - 1)
        if use_slow:
            inv_sig = 1.0 / (2.5 * sigma_eff * sigma_eff) if sigma_eff > 1e-4 else 0.0
            sc_base = (0.5 * adv_tot + 0.5 * adv_slow) * inv_sig
            for s in range(k_start, h_steps):
                w_el = float(elig_gamma) ** float(h_steps - 1 - s)
                if sigma_eff > 1e-4:
                    sc = w_el * sc_base
                    vn = vns[s]
                    vn_blk = vn.reshape(V4_N_BLOCKS, V4_BLOCK_SIZE, 1)
                    hs_blk = h_sums[s].reshape(V4_N_BLOCKS, 1, V4_BLOCK_SIZE)
                    g_wloc.add_(sc * torch.bmm(vn_blk, hs_blk))
                    g_wcross.add_(sc * vn.unsqueeze(1) * h_cross_sums[s])
                    extra_d = delay_ticks if (s < h_steps - 1) else 0
                    g_bh.add_(sc * float(s_ticks + extra_d) * vn)
                    g_uh.add_(sc * float(s_ticks) * torch.outer(vn, xs[s]))

                p_grad = 0.85 * slow_ps[s] + 0.15 * (1.0 / float(V4_ACTION_DIM))
                m_dir = zero_sum_reinforce_motor_grad(m_sig, a_physs[s], p_grad)
                g_wah.add_(w_el * torch.outer(m_dir, h_decs[s]))
                g_ba.add_(w_el * m_dir)

        if use_fast:
            sgn_r = 1.0 if r_term > 0.0 else (-1.0 if r_term < 0.0 else 0.0)
            tr_ck = 0.0
            e_use = torch.zeros_like(f_mat)
            fc_k = torch.zeros_like(f_mat)
            for s in range(k_start, h_steps):
                w_el = float(elig_gamma) ** float(h_steps - 1 - s)
                tr_ck += w_el * float((kns[s] * kns[s]).sum().item())
                eff_s = zero_sum_fast_eff_target(sgn_r, a_physs[s], slow_ps[s], neg_uniform_mix=0.02)
                e_use.add_(w_el * torch.outer(eff_s, kns[s]))
                fc_k.add_(w_el * torch.outer(fks[s], kns[s]))
            g_eff = min(0.92, gate_eff * abs(r_term) / max(1.0, tr_ck))
            f_mat.mul_(0.96).add_(eta_f_eff * e_use - fc_k, alpha=g_eff).clamp_(-3.5, 3.5)

            if (
                use_slow
                and hits == h_steps
                and shuf_r is None
                and r_ext_ema > 0.40
                and slow_r_ema > 0.35
                and slow_r_base > 0.35
            ):
                for s in range(k_start, h_steps):
                    w_el = float(elig_gamma) ** float(h_steps - 1 - s)
                    fk_now = f_mat @ kns[s]
                    room = torch.clamp(2.2 - torch.sign(fk_now) * slow_phys_list[s], min=0.0, max=2.4) / 2.4
                    f2s = torch.clamp(fk_now, min=-2.0, max=2.0) * room
                    g_wah.add_(0.50 * w_el * torch.outer(f2s, h_decs[s]))
                    g_ba.add_(0.50 * w_el * f2s)

    if use_fast:
        f_mat.mul_(0.90)

    scalars[0] = r_base
    scalars[1] = slow_r_base
    scalars[2] = r_ext_ema
    scalars[3] = slow_r_ema
    scalars[4] = shock_ema
    scalars[5] = r_fast_base
    state["r_prev"][0] = r_ext_prev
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
        "ep_ext_r": torch.tensor(ep_ext_sum, device=dev, dtype=torch.float32),
    }


@torch.no_grad()
def eager_v4_seq_eval_batch(
    params: dict[str, torch.Tensor],
    *,
    x_ext: torch.Tensor,
    tgt: torch.Tensor,
    is_opp: torch.Tensor,
    gap_ticks: torch.Tensor,
    draws: torch.Tensor,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    s_ticks: int = 2,
    delay_ticks: int = 1,
    trace_mode: str = "multi_step",
    elig_gamma: float = V4_B3_ELIG_GAMMA,
    use_meta_plasticity: bool = True,
    fixed_gate_f: float = V4_B3_FIXED_GATE_F,
    fixed_eta_f: float = V4_B3_FIXED_ETA_F,
    use_fast: bool = True,
    ablate: str | None = None,
    ctx_step_id: torch.Tensor | None = None,
) -> dict[str, float]:
    """Evaluate `params` across `(lives, visits, H)` episodes with causal ablations."""
    if trace_mode not in ("multi_step", "single_step"):
        raise ValueError(f"Unsupported trace_mode {trace_mode!r}")
    if ablate not in (None, "zero_F", "zero_h_step", "zero_F_h_step"):
        raise ValueError(f"Unsupported ablation {ablate!r}")
    dev = params["W_loc"].device
    lives, visits, h_steps = int(tgt.shape[0]), int(tgt.shape[1]), int(tgt.shape[2])
    pp = port_perm.to(device=dev, dtype=torch.long) if port_perm is not None else torch.arange(V4_PORTS, device=dev)
    ap = action_perm.to(device=dev, dtype=torch.long) if action_perm is not None else torch.arange(V4_ACTION_DIM, device=dev)
    inv_act = torch.argsort(ap)
    p19_phys = int((pp == (V4_PORTS - 1)).nonzero(as_tuple=False).item())
    p18_phys = int((pp == (V4_PORTS - 2)).nonzero(as_tuple=False).item())
    fast_active = bool(use_fast and ablate not in ("zero_F", "zero_F_h_step"))
    zero_hs = ablate in ("zero_h_step", "zero_F_h_step")
    multi_step = trace_mode == "multi_step"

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
    r_ext_prev = torch.zeros((lives,), device=dev, dtype=torch.float32)
    row_l = torch.arange(lives, device=dev)

    exact_sum = 0.0
    step0_sum = 0.0
    step1_sum = 0.0
    opp_hits = 0.0
    opp_cnt = 0.0
    kn_hist: list[torch.Tensor] = []
    cid_hist: list[int] = []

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
        ux_gap = torch.outer(r_ext_prev, u_h[:, p19_phys])
        for tk in range(max_gap):
            active = tk < gap_ticks[:, v]
            if bool(active.any().item()):
                h_next = _batch_step(h, ux_gap)
                h = torch.where(active.unsqueeze(-1), h_next, h)

        kns_v: list[torch.Tensor] = []
        a_log_v: list[torch.Tensor] = []
        a_phys_v: list[torch.Tensor] = []
        slow_ps_v: list[torch.Tensor] = []

        for s in range(h_steps):
            if s > 0:
                for _ in range(delay_ticks):
                    h = _batch_step(h, None)
                if zero_hs:
                    h.zero_()

            x_raw = torch.zeros((lives, V4_PORTS), device=dev, dtype=torch.float32)
            x_raw[:, :V4_P_EXT] = x_ext[:, v, s, :]
            x_phys = x_raw[:, pp]
            x_phys[:, p18_phys] = 1.0
            if s == 0:
                x_phys[:, p19_phys] = r_ext_prev
            ux = x_phys @ u_h.transpose(0, 1)
            for _ in range(s_ticks):
                h = _batch_step(h, ux)

            if v == 0 and s == 0:
                h_ema.copy_(h)
            else:
                h_ema.mul_(0.82).add_(h, alpha=0.18)

            kn = adaptive_mean_relu_key(h, h_ema)
            if v >= 4:
                kn_hist.append(kn[0].clone())
                if ctx_step_id is not None:
                    cid_hist.append(int(ctx_step_id[0, v, s].item()))

            raw_slow = h @ w_ah.transpose(0, 1) + b_a.unsqueeze(0)
            slow = V4_B3_SLOW_CAP * torch.tanh(raw_slow / V4_B3_SLOW_CAP)
            fast = torch.einsum("lah,lh->la", f_mat, kn) if fast_active else torch.zeros_like(slow)
            logits_phys = slow + fast
            log_ord = logits_phys[:, inv_act]
            p_log = torch.softmax(V4_LOGIT_CAP * torch.tanh((V4_B3_GAIN * log_ord) / V4_LOGIT_CAP), dim=-1)
            cdf = torch.cumsum(p_log, dim=-1)
            a_log = (draws[:, v, s].unsqueeze(-1) >= cdf[:, :-1]).sum(dim=-1).to(torch.long)
            a_phys = inv_act[a_log]
            slow_p = torch.softmax(V4_LOGIT_CAP * torch.tanh((V4_B3_GAIN * slow) / V4_LOGIT_CAP), dim=-1)

            kns_v.append(kn)
            a_log_v.append(a_log)
            a_phys_v.append(a_phys)
            slow_ps_v.append(slow_p)

        hits = torch.zeros((lives,), device=dev, dtype=torch.float32)
        for s in range(h_steps):
            h_s = (a_log_v[s] == tgt[:, v, s]).to(torch.float32)
            hits = hits + h_s
            if s == 0:
                step0_sum += float(h_s.sum().item())
            elif s == 1:
                step1_sum += float(h_s.sum().item())
        exact = (hits == float(h_steps)).to(torch.float32)
        exact_sum += float(exact.sum().item())
        opp_m = is_opp[:, v].to(torch.float32)
        opp_hits += float((exact * opp_m).sum().item())
        opp_cnt += float(opp_m.sum().item())

        miss_frac = (float(h_steps) - hits) / float(h_steps)
        r_term = torch.where(hits == float(h_steps), torch.ones_like(hits), -(miss_frac * miss_frac))
        r_ext_prev = r_term

        p_slow_ch = torch.zeros((lives,), device=dev, dtype=torch.float32)
        for s in range(h_steps):
            p_slow_ch = p_slow_ch + slow_ps_v[s][row_l, a_phys_v[s]]
        p_slow_ch = p_slow_ch / float(h_steps)
        s_slow = r_term * (2.0 * p_slow_ch - 1.0)
        u_v = torch.clamp(0.85 - s_slow, min=0.0, max=1.40)
        shock_ema = u_v if v == 0 else (0.85 * shock_ema + 0.15 * u_v)

        if fast_active:
            if use_meta_plasticity:
                gate_eff = torch.clamp(0.70 + 1.40 * torch.clamp(shock_ema - 0.25, min=0.0), min=0.70, max=1.65)
                eta_f_eff = torch.clamp(0.50 + 4.50 * torch.clamp(shock_ema - 0.25, min=0.0), min=0.50, max=3.20)
            else:
                gate_eff = torch.full((lives,), float(fixed_gate_f), device=dev)
                eta_f_eff = torch.full((lives,), float(fixed_eta_f), device=dev)
            sgn_r = torch.sign(r_term)
            k_start = 0 if multi_step else (h_steps - 1)
            tr_ck = torch.zeros((lives,), device=dev, dtype=torch.float32)
            e_use = torch.zeros_like(f_mat)
            fc_k = torch.zeros_like(f_mat)
            for s in range(k_start, h_steps):
                w_el = float(elig_gamma) ** float(h_steps - 1 - s)
                kn_s = kns_v[s]
                tr_ck = tr_ck + w_el * (kn_s * kn_s).sum(dim=-1)
                eff_s = zero_sum_fast_eff_target(sgn_r, a_phys_v[s], slow_ps_v[s], neg_uniform_mix=0.02)
                fk_s = torch.einsum("lah,lh->la", f_mat, kn_s)
                e_use = e_use + w_el * eff_s.unsqueeze(-1) * kn_s.unsqueeze(-2)
                fc_k = fc_k + w_el * fk_s.unsqueeze(-1) * kn_s.unsqueeze(-2)
            g_eff = torch.clamp(gate_eff * r_term.abs() / tr_ck.clamp_min(1.0), max=0.92).view(lives, 1, 1)
            f_mat = torch.clamp(
                0.96 * f_mat + g_eff * (eta_f_eff.view(lives, 1, 1) * e_use - fc_k),
                min=-3.5,
                max=3.5,
            )

    cos_kn = 0.0
    if len(kn_hist) >= 2:
        kstack = torch.stack(kn_hist, dim=0)
        sims = (kstack @ kstack.transpose(0, 1)).clamp(-1.0, 1.0)
        if len(cid_hist) == len(kn_hist):
            c_t = torch.tensor(cid_hist, device=dev, dtype=torch.long)
            diff_mask = c_t.unsqueeze(1) != c_t.unsqueeze(0)
            mask = diff_mask.to(torch.float32) if bool(diff_mask.any().item()) else (1.0 - torch.eye(kstack.shape[0], device=dev))
        else:
            mask = 1.0 - torch.eye(kstack.shape[0], device=dev)
        cos_kn = float((sims.abs() * mask).sum().item() / mask.sum().clamp_min(1.0).item())

    denom = float(lives * visits)
    return {
        "exact_acc": exact_sum / denom,
        "step0_acc": step0_sum / denom,
        "step1_acc": (step1_sum / denom) if h_steps >= 2 else 0.0,
        "opp_acc": opp_hits / max(1.0, opp_cnt),
        "cos_kn": cos_kn,
    }


def _evaluate_v4_b3(
    world: CompositionalSeqWorld,
    params: dict[str, torch.Tensor],
    *,
    runner: Any | None,
    trace_mode: str,
    use_meta_plasticity: bool,
    use_fast: bool,
    eval_rng: torch.Generator,
    n_eps: int = 64,
    eval_visits: tuple[int, ...] = V4_B3_EVAL_VISITS,
) -> dict[str, Any]:
    def _eval_one(
        era_id: int,
        *,
        split: str = "id",
        ablate: str | None = None,
    ) -> dict[str, float]:
        visits = int(eval_visits[era_id])
        ep = world.sample_episodes(era_id, n_eps, visits, eval_rng, split=split, shuffled=False)
        kw = {
            "x_ext": ep["x_ext"],
            "tgt": ep["tgt"],
            "is_opp": ep["is_opp"],
            "gap_ticks": ep["gap_ticks"],
            "draws": ep["draws"],
            "port_perm": world.port_perm,
            "action_perm": world.action_perm,
            "s_ticks": world.s_ticks,
            "delay_ticks": world.delay_ticks,
            "trace_mode": trace_mode,
            "use_meta_plasticity": use_meta_plasticity,
            "use_fast": use_fast,
            "ablate": ablate,
            "ctx_step_id": ep["ctx_step_id"],
        }
        return runner.eval_batch(params, **kw) if runner is not None else eager_v4_seq_eval_batch(params, **kw)

    r_e0 = _eval_one(0)
    r_e1 = _eval_one(1)
    r_e0_zf = _eval_one(0, ablate="zero_F")
    r_e1_zf = _eval_one(1, ablate="zero_F")

    r_e2_id = _eval_one(2, split="id", ablate="zero_F")
    r_e2_ood = _eval_one(2, split="ood", ablate="zero_F")
    r_e2_zhs = _eval_one(2, split="ood", ablate="zero_F_h_step")

    r_e3 = _eval_one(3)
    r_e3_zf = _eval_one(3, ablate="zero_F")
    r_e3_zhs = _eval_one(3, ablate="zero_h_step")

    all4 = 0.25 * (r_e0["exact_acc"] + r_e1["exact_acc"] + r_e2_ood["exact_acc"] + r_e3["exact_acc"])
    return {
        "ret_all4_score": round(float(all4), 4),
        "ret_e0_primA": round(float(r_e0["exact_acc"]), 4),
        "ret_e1_primB": round(float(r_e1["exact_acc"]), 4),
        "ret_e2_id24_exact": round(float(r_e2_id["exact_acc"]), 4),
        "ood_e2_unseen8_exact": round(float(r_e2_ood["exact_acc"]), 4),
        "ood_e2_unseen8_s0": round(float(r_e2_ood["step0_acc"]), 4),
        "ood_e2_unseen8_s1": round(float(r_e2_ood["step1_acc"]), 4),
        "ood_e2_zhs_exact": round(float(r_e2_zhs["exact_acc"]), 4),
        "ood_e2_zhs_s1": round(float(r_e2_zhs["step1_acc"]), 4),
        "ret_e3_h3_exact": round(float(r_e3["exact_acc"]), 4),
        "ret_e3_h3_opp": round(float(r_e3["opp_acc"]), 4),
        "ret_e3_h3_step0": round(float(r_e3["step0_acc"]), 4),
        "ret_e3_h3_zF_opp": round(float(r_e3_zf["opp_acc"]), 4),
        "ret_e3_h3_zhs_exact": round(float(r_e3_zhs["exact_acc"]), 4),
        "zF_prim_mean": round(0.5 * float(r_e0_zf["exact_acc"] + r_e1_zf["exact_acc"]), 4),
        "cos_kn_e3": round(float(r_e3["cos_kn"]), 4),
    }


def run_v4_b3_single_life(
    *,
    arm: str = "v4_b3_multi_step_orth",
    seed: int = 4301,
    variant: str = "standard",
    era_blocks: tuple[int, ...] = V4_B3_ERA_BLOCKS,
    era_visits: tuple[int, ...] = V4_B3_ERA_VISITS,
    trace_mode: str = "multi_step",
    use_orth: bool = True,
    decay_gamma: float = V4_B3_DECAY_GAMMA,
    use_meta_plasticity: bool = True,
    use_fast: bool = True,
    use_slow: bool = True,
    permute_ports: bool = False,
    permute_actions: bool = False,
    shuffled_reward: bool = False,
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Run one unbroken `K=1` continuous-time 4-era compositional sequence life."""
    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    runner = None
    if backend in ("auto", "fused") and dev.type == "cuda":
        try:
            from .self_evolving_v4_seq_cuda import FusedV4SeqRunner, cuda_v4_seq_available

            if cuda_v4_seq_available(dev):
                runner = FusedV4SeqRunner(dev)
        except Exception:
            runner = None
    if backend == "fused" and runner is None:
        raise RuntimeError("Fused CUDA V4 seq backend requested but unavailable")

    world = CompositionalSeqWorld(
        variant=variant,
        seed=7000 + int(seed),
        permute_ports=permute_ports,
        permute_actions=permute_actions,
        device=dev,
    )
    params = init_v4_organism(int(seed), device=dev)
    state = init_v4_seq_state(device=dev)
    m_buf, v_buf = init_v4_adam_state(device=dev)
    adam_t = 0

    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    life_rng = torch.Generator(device=rng_dev).manual_seed(14000 + int(seed))
    eval_rng = torch.Generator(device=rng_dev).manual_seed(84000 + int(seed))

    cov_x = torch.zeros((V4_PORTS, V4_PORTS), device=dev, dtype=torch.float32)
    cov_h = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)
    proj_kw = {"max_eig_x": 3.0, "max_eig_h": 4.0, "beta_x": 95.0, "beta_h": 50.0}
    projectors = compute_v4_orth_projectors(cov_x, cov_h, params["idx_cross"], **proj_kw)

    visits_executed = 0
    era_end: dict[int, float] = {}
    t0 = time.perf_counter()

    for era_id, n_blk in enumerate(era_blocks):
        h_steps = world.era_horizons[era_id]
        block_visits = int(era_visits[era_id])
        era_acc = []
        for blk_idx in range(int(n_blk)):
            ep = world.sample_episodes(era_id, 1, block_visits, life_rng, split="train", shuffled=shuffled_reward)
            slow_r_ema = float(state["scalars"][3].item())
            sigma_eff = 0.16 * max(0.0, min(1.0, 1.0 - max(0.0, slow_r_ema) / 0.72)) if use_slow else 0.0
            xi = (
                torch.randn((block_visits, h_steps, V4_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32).to(dev)
                * sigma_eff
            )
            kw = {
                "x_ext": ep["x_ext"][0],
                "tgt": ep["tgt"][0],
                "gap_ticks": ep["gap_ticks"][0],
                "draws": ep["draws"][0],
                "shuf_r": ep["shuf_r"][0] if ep["shuf_r"] is not None else None,
                "xi": xi,
                "port_perm": world.port_perm,
                "action_perm": world.action_perm,
                "s_ticks": world.s_ticks,
                "delay_ticks": world.delay_ticks,
                "sigma_eff": sigma_eff,
                "trace_mode": trace_mode,
                "use_meta_plasticity": use_meta_plasticity,
                "use_slow": use_slow,
                "use_fast": use_fast,
            }
            res = (
                runner.train_block(params, state, **kw)
                if runner is not None
                else eager_v4_seq_train_block(params, state, **kw)
            )
            visits_executed += block_visits
            era_acc.append(float(res["ep_hits"].item()) / float(block_visits))

            if use_slow:
                adam_t += 1
                apply_v4_orth_adam_step(
                    res,
                    params,
                    m_buf,
                    v_buf,
                    projectors,
                    adam_t=adam_t,
                    use_orth=use_orth,
                    lr_hid=0.010,
                    lr_act=0.025,
                )

            r_ext_ema = float(state["scalars"][2].item())
            slow_r_ema = float(state["scalars"][3].item())
            ep_slow = float(res["ep_slow_r"].item()) / float(block_visits)
            ep_ext = float(res["ep_ext_r"].item()) / float(block_visits)
            is_consolidated = bool(r_ext_ema > 0.45 and slow_r_ema > 0.50 and ep_slow > 0.48 and ep_ext > 0.45)

            decayed_now = False
            if use_orth and decay_gamma < 1.0:
                cov_x.mul_(float(decay_gamma))
                cov_h.mul_(float(decay_gamma))
                decayed_now = True

            if use_orth and is_consolidated:
                x_denom = float(block_visits * h_steps * world.s_ticks)
                tot_ticks = float(
                    block_visits * (h_steps * world.s_ticks + max(0, h_steps - 1) * world.delay_ticks + h_steps)
                )
                cov_x = cov_x + 0.045 * (res["cov_x"] / max(1.0, x_denom))
                cov_h = cov_h + 0.022 * (
                    0.5 * (res["cov_h"] / max(1.0, tot_ticks))
                    + 0.5 * (res["cov_h_dec"] / float(block_visits * h_steps))
                )
                cov_x = _cap_sym_eigs(cov_x, proj_kw["max_eig_x"])
                cov_h = _cap_sym_eigs(cov_h, proj_kw["max_eig_h"])
                projectors = compute_v4_orth_projectors(cov_x, cov_h, params["idx_cross"], **proj_kw)
            elif use_orth and decayed_now and (blk_idx % 4 == 3 or blk_idx == int(n_blk) - 1):
                projectors = compute_v4_orth_projectors(cov_x, cov_h, params["idx_cross"], **proj_kw)

        era_end[era_id] = round(float(np.mean(era_acc[-min(4, len(era_acc)) :])), 4)

    ev = _evaluate_v4_b3(
        world,
        params,
        runner=runner,
        trace_mode=trace_mode,
        use_meta_plasticity=use_meta_plasticity,
        use_fast=use_fast,
        eval_rng=eval_rng,
        n_eps=64,
        eval_visits=V4_B3_EVAL_VISITS,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = round(time.perf_counter() - t0, 2)

    return {
        "arm": arm,
        "variant": variant,
        "seed": int(seed),
        "clone_count": 1,
        "param_count": count_v4_params(params),
        "visits_executed": visits_executed,
        "elapsed_s": elapsed_s,
        "backend": "fused_cuda" if runner is not None else "eager",
        "post_life_cov_x": round(float(cov_x.trace().item()), 4),
        "post_life_cov_h": round(float(cov_h.trace().item()), 4),
        "era_end": era_end,
        **ev,
    }


def run_v4_b3_arm(
    arm: str,
    seed: int,
    *,
    variant: str = "standard",
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Dispatch one arm name in `V4_B3_ARMS`."""
    if arm not in V4_B3_ARMS:
        raise ValueError(f"Unknown V4 B3 arm {arm!r}")
    cfg: dict[str, Any] = {
        "arm": arm,
        "seed": int(seed),
        "variant": variant,
        "device_choice": device_choice,
        "backend": backend,
        "trace_mode": "multi_step",
        "use_orth": True,
        "decay_gamma": V4_B3_DECAY_GAMMA,
        "use_meta_plasticity": True,
        "use_fast": True,
        "permute_ports": False,
        "permute_actions": False,
        "shuffled_reward": False,
    }
    if arm == "v4_b3_single_step_elig":
        cfg["trace_mode"] = "single_step"
    elif arm == "v4_b3_no_fast":
        cfg["use_fast"] = False
    elif arm == "v4_b3_no_orth":
        cfg["use_orth"] = False
    elif arm == "v4_b3_static_orth":
        cfg["decay_gamma"] = 1.0
    elif arm == "v4_b3_fixed_plasticity":
        cfg["use_meta_plasticity"] = False
    elif arm == "v4_b3_dual_perm":
        cfg["permute_ports"] = True
        cfg["permute_actions"] = True
    elif arm == "v4_b3_shuffled_reward":
        cfg["shuffled_reward"] = True
    return run_v4_b3_single_life(**cfg)


def summarize_v4_b3_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize Wave B3 runs with 95% Student-t CIs and exact sign-permutation tests vs `v4_b3_multi_step_orth`."""
    stats = compute_ci95_and_paired_stats(runs, baseline_arm="v4_b3_multi_step_orth", fields=V4_B3_METRICS)
    summary: dict[str, Any] = {}
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)
    for arm, rows in by_arm.items():
        summary[arm] = {
            "n": len(rows),
            "param_count": rows[0]["param_count"],
            "visits_mean": round(float(np.mean([r["visits_executed"] for r in rows])), 1),
            **{f: round(float(np.mean([r[f] for r in rows])), 4) for f in V4_B3_METRICS},
        }
    return {"summary": summary, **stats}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave B3 V4 compositional sequence learning benchmark.")
    parser.add_argument("--mode", choices=("dev-check", "run-suite"), default="dev-check")
    parser.add_argument("--variant", choices=("standard", "holdout"), default="standard")
    parser.add_argument("--seeds", type=str, default="4001,4002")
    parser.add_argument("--arms", type=str, default=",".join(V4_B3_ARMS))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--backend", choices=("auto", "eager", "fused"), default="auto")
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    runs = [run_v4_b3_arm(arm, seed, variant=args.variant, device_choice=args.device, backend=args.backend) for arm in arms for seed in seeds]
    payload = {"variant": args.variant, **summarize_v4_b3_runs(runs), "runs": runs}
    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": payload["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
