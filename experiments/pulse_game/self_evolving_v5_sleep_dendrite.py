"""Pillar V5-1 (`self-evolving-v5`): Dual-compartment dendritic memory & zero-replay sleep consolidation.

Targets two bottlenecks revealed in Wave B4 (`v4_unified_organism`):
1. Long noisy/silent retention gaps (`delay_ticks = 4` standard / `6` holdout): adds a biologically
   local apical dendritic compartment `d_t` per neuron with slow baseline leak (`tau_d = 0.025`),
   port-permutation-invariant sensory burst salience gating (`g_d` computed from `||ux - ux_rest||_rms`
   normalized by `||U_h||_F`), and per-neuron somatic coupling `kappa_d`.
2. Finite-capacity `cov_h` contention across unlabeled eras: adds periodic zero-replay spontaneous
   ripple sleep windows (`sleep_ripple`, zero replay buffers, zero extra env visits, zero `era_id`)
   that distill fast-weight echoes into orthogonalized slow weights using purely isotropic internal
   noise and apply quadratic spectral sharpening to attenuate transient noise eigenvalues in `cov_x / cov_h`.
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

V5_P1_N_ERAS = 6
V5_P1_MAX_H = 3
V5_P1_ERA_NAMES = (
    "e0_inquiry",
    "e1_delay_bindA",
    "e2_delay_bindB",
    "e3_comp_ood",
    "e4_conflict",
    "e5_h3_delay_xor",
)
V5_P1_ERA_HORIZONS = (2, 2, 2, 2, 1, 3)
V5_P1_ERA_BLOCKS = (48, 36, 36, 128, 40, 48)
V5_P1_ERA_VISITS = (24, 24, 24, 48, 24, 48)
V5_P1_EVAL_VISITS = (24, 24, 24, 24, 24, 60)

V5_P1_DECAY_GAMMA = 0.9965
V5_P1_GAIN = 2.5
V5_P1_SLOW_CAP = 2.1
V5_P1_ELIG_GAMMA = 0.93
V5_P1_LP_BETA = 3.20
V5_P1_LP_THRESHOLD = 0.18
V5_P1_TAU_D = 0.025
V5_P1_DEND_THETA = 0.35
V5_P1_DEND_SLOPE = 24.0
V5_P1_SLEEP_PERIOD = 16
V5_P1_SLEEP_SWEEPS = 16
V5_P1_SPEC_REL_TAU = 0.08
V5_P1_SPEC_BLEND = 0.35

V5_P1_ARMS = (
    "v5_p1_sleep_dendrite",
    "v5_p1_no_dendrite",
    "v5_p1_no_sleep",
    "v5_p1_unsharpened_orth",
    "v5_p1_no_curiosity",
    "v5_p1_no_orth",
    "v5_p1_dual_perm",
    "v5_p1_shuffled_reward",
)

V5_P1_METRICS = (
    "ret_all6_score",
    "ret_e0_inquiry",
    "zF_e0_inquiry",
    "probe_e0_rate",
    "tv_e0_rate",
    "lp_boring_end",
    "ret_e1_delayA",
    "ret_e2_delayB",
    "zF_delay_mean",
    "zd_delay_mean",
    "ret_e3_id24_exact",
    "ood_e3_unseen8_exact",
    "ood_e3_unseen8_s0",
    "ood_e3_unseen8_s1",
    "ood_e3_zds_s1",
    "ret_e4_conflict",
    "zF_e4_conflict",
    "ret_e5_h3_exact",
    "ret_e5_h3_opp",
    "ret_e5_h3_zF_opp",
    "ret_e5_h3_zd_exact",
    "post_life_cov_x",
    "post_life_cov_h",
    "free_cap_h_mean",
)

_HET_PATTERNS_H3 = (
    (0, 1, 0),
    (1, 0, 1),
    (0, 0, 1),
    (1, 1, 0),
    (0, 1, 1),
    (1, 0, 0),
)


class SleepDendriteWorld:
    """6-era unlabeled POMDP stressing long noisy retention gaps and capacity contention."""

    def __init__(
        self,
        *,
        variant: str = "standard",
        seed: int = 4501,
        permute_ports: bool = False,
        permute_actions: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        if variant not in ("standard", "holdout"):
            raise ValueError(f"Unsupported variant {variant!r}; expected 'standard' or 'holdout'")
        self.variant = str(variant)
        self.seed = int(seed)
        self.device = torch.device(device)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + (91919 if self.variant == "holdout" else 0))

        q_mat, _ = torch.linalg.qr(torch.randn((V4_P_EXT, V4_P_EXT), generator=gen, dtype=torch.float32))
        self.q = q_mat.to(self.device)
        self.u_p0 = self.q[0:4].contiguous()
        self.u_p1 = self.q[4:8].contiguous()
        self.u_op = self.q[8:10].contiguous()
        self.u_go = self.q[10].contiguous()
        # Orthogonal basis for Era 3 second cue and Era 5 H=3 patterns
        q2, _ = torch.linalg.qr(torch.randn((V4_P_EXT, V4_P_EXT), generator=gen, dtype=torch.float32))
        self.v_c1 = q2[0:4].contiguous().to(self.device)
        self.u_dyn = q2[4:10].reshape(2, 3, V4_P_EXT).contiguous().to(self.device)

        self.u_e0 = self.q[11:13].contiguous()
        self.u_boring = self.q[13].contiguous()
        self.u_cal = self.q[14:16].contiguous()
        self.u_tv = self.q[16:18].contiguous()
        self.u_e4 = self.q[2:4].contiguous()

        if self.variant == "standard":
            self.amp = 2.15
            self.delay_ticks = 4
            self.delay_noise_std = 0.16
            self.s_ticks = 2
            self.gap_max = 3
            self.noise_std = 0.08
            self.tv_std = 2.10
            self.boring_amp = 1.15
            self.cal_amp = 2.10
            self.probe_cost = -0.14
            self.e3_p0_amp = 1.90
            self.e3_op_amp = 1.95
            self.e3_c1_amp = 2.00
            self.e4_conflict_amp = 0.70
            self.e5_flip_period = 12
        else:
            self.amp = 2.25
            self.delay_ticks = 6
            self.delay_noise_std = 0.19
            self.s_ticks = 2
            self.gap_max = 4
            self.noise_std = 0.095
            self.tv_std = 2.40
            self.boring_amp = 1.25
            self.cal_amp = 2.15
            self.probe_cost = -0.16
            self.e3_p0_amp = 1.95
            self.e3_op_amp = 2.00
            self.e3_c1_amp = 2.05
            self.e4_conflict_amp = 0.78
            self.e5_flip_period = 10

        self.era_horizons = V5_P1_ERA_HORIZONS
        self.r0_costs = torch.tensor(
            [0.0, 0.22, self.probe_cost, 0.0], device=self.device, dtype=torch.float32
        )

        # Action mappings (zero-overlap where appropriate)
        base_pi0 = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        base_pi1 = torch.tensor([2, 3, 0, 1], dtype=torch.long)
        if self.variant == "standard":
            self.pi_0 = base_pi0.to(self.device)
            self.pi_1 = base_pi1.to(self.device)
            self.e0_pair = torch.tensor([0, 1], device=self.device, dtype=torch.long)
            self.e4_pair = torch.tensor([3, 2], device=self.device, dtype=torch.long)
            e5_pairs_list = [[1, 3], [0, 2]]
        else:
            self.pi_0 = torch.tensor([3, 2, 1, 0], device=self.device, dtype=torch.long)
            self.pi_1 = torch.tensor([1, 0, 3, 2], device=self.device, dtype=torch.long)
            self.e0_pair = torch.tensor([1, 0], device=self.device, dtype=torch.long)
            self.e4_pair = torch.tensor([2, 3], device=self.device, dtype=torch.long)
            e5_pairs_list = [[3, 1], [2, 0]]
        self.e5_pairs = torch.tensor(e5_pairs_list, device=self.device, dtype=torch.long)

        # Era 3 balanced Latin 24 ID / 8 OOD split with zero marginal correlation
        latin_m = [
            [(0, 0), (1, 1)],
            [(1, 0), (0, 1)],
            [(0, 1), (1, 0)],
            [(1, 1), (0, 0)],
        ]
        id_rows, ood_rows = [], []
        for c0 in range(4):
            pair_a, pair_b = latin_m[c0]
            for m in range(2):
                for c1 in range(4):
                    if (m, c1 % 2) == pair_a or (m, c1 % 2) == pair_b:
                        if c1 < 2:
                            ood_rows.append((c0, m, c1))
                        else:
                            id_rows.append((c0, m, c1))
                    else:
                        id_rows.append((c0, m, c1))
        assert len(id_rows) == 24 and len(ood_rows) == 8
        self.e3_id_triples = torch.tensor(id_rows, device=self.device, dtype=torch.long)
        self.e3_ood_triples = torch.tensor(ood_rows, device=self.device, dtype=torch.long)

        if self.variant == "standard":
            t_idx_pair = (0, 2)
        else:
            t_idx_pair = (1, 3)
        self.e5_templates = torch.tensor(
            [_HET_PATTERNS_H3[t_idx_pair[0]], _HET_PATTERNS_H3[t_idx_pair[1]]],
            device=self.device,
            dtype=torch.long,
        )

        perm_rng = torch.Generator(device="cpu").manual_seed(self.seed + 50505)
        self.port_perm = (
            torch.randperm(V4_PORTS, generator=perm_rng).to(self.device)
            if permute_ports
            else torch.arange(V4_PORTS, device=self.device, dtype=torch.long)
        )
        self.action_perm = (
            torch.randperm(V4_ACTION_DIM, generator=perm_rng).to(self.device)
            if permute_actions
            else torch.arange(V4_ACTION_DIM, device=self.device, dtype=torch.long)
        )

    def _draw_int(self, rng: torch.Generator, low: int, high: int, shape: tuple[int, ...]) -> torch.Tensor:
        out = torch.randint(low, high, shape, device=rng.device, generator=rng, dtype=torch.long)
        return out.to(self.device) if out.device != self.device else out

    def _draw_normal(self, rng: torch.Generator, shape: tuple[int, ...]) -> torch.Tensor:
        out = torch.randn(shape, device=rng.device, generator=rng, dtype=torch.float32)
        return out.to(self.device) if out.device != self.device else out

    def _draw_uniform(self, rng: torch.Generator, shape: tuple[int, ...]) -> torch.Tensor:
        out = torch.rand(shape, device=rng.device, generator=rng, dtype=torch.float32)
        return out.to(self.device) if out.device != self.device else out

    def _compose_e3_bit(self, c1: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        bit = (c1 & 1) ^ m
        if self.variant != "standard":
            bit = 1 - bit
        return torch.where(bit == 0, self.pi_1[c1], 3 - self.pi_1[c1])

    def sample_episodes(
        self,
        era_id: int,
        lives: int,
        visits: int,
        rng: torch.Generator,
        *,
        life_pi: torch.Tensor | None = None,
        split: str = "id",
        shuffled: bool = False,
    ) -> dict[str, Any]:
        dev = self.device
        h_steps = int(self.era_horizons[era_id])
        x_step0 = torch.zeros((lives, visits, V4_P_EXT), device=dev, dtype=torch.float32)
        x_step1_cond = torch.zeros((lives, visits, V4_ACTION_DIM, V4_P_EXT), device=dev, dtype=torch.float32)
        x_step2 = torch.zeros((lives, visits, V4_P_EXT), device=dev, dtype=torch.float32)
        # Pre-sampled noisy distractor tensors for inter-step retention intervals
        delay_noise = (
            self._draw_normal(rng, (lives, visits, 2, self.delay_ticks, V4_P_EXT)) * self.delay_noise_std
        )
        r0_cond = torch.zeros((lives, visits, V4_ACTION_DIM), device=dev, dtype=torch.float32)
        tgt0 = torch.full((lives, visits), -1, device=dev, dtype=torch.long)
        tgt1_cond = torch.full((lives, visits, V4_ACTION_DIM), -1, device=dev, dtype=torch.long)
        r1_scale_cond = torch.ones((lives, visits, V4_ACTION_DIM), device=dev, dtype=torch.float32)
        tgt2 = torch.full((lives, visits), -1, device=dev, dtype=torch.long)
        is_opp = torch.zeros((lives, visits), device=dev, dtype=torch.int32)
        ctx_step_id = torch.full((lives, visits, V5_P1_MAX_H), -1, device=dev, dtype=torch.long)
        gap_ticks = self._draw_int(rng, 0, self.gap_max + 1, (lives, visits)).to(torch.int32)
        draws = self._draw_uniform(rng, (lives, visits, V5_P1_MAX_H))
        # era_mode: 0 = supervised s=0..H-1, 1 = inquiry s0 (a0=2), 2 = delayed-cue attend s=0 -> score s=1
        era_mode = 0

        if era_id == 0:
            era_mode = 1
            pi_l = self._draw_int(rng, 0, 2, (lives,)) if life_pi is None else life_pi.to(dev)
            c0 = self._draw_int(rng, 0, 2, (lives, visits))
            n0 = self._draw_normal(rng, (lives, visits, V4_P_EXT)) * self.noise_std
            x_step0 = self.amp * self.u_e0[c0] + n0
            sign_c0 = (2.0 * c0.to(torch.float32) - 1.0).unsqueeze(-1)
            boring_vec = (self.boring_amp * sign_c0) * self.u_boring.view(1, 1, V4_P_EXT)
            pol = c0 ^ pi_l.unsqueeze(1)
            cal_vec = self.cal_amp * self.u_cal[pol]
            tv_half = self.tv_std * 1.7320508
            tv_n = (2.0 * self._draw_uniform(rng, (lives, visits, 2)) - 1.0) * tv_half
            tv_vec = tv_n[:, :, 0:1] * self.u_tv[0].view(1, 1, V4_P_EXT) + tv_n[:, :, 1:2] * self.u_tv[1].view(1, 1, V4_P_EXT)

            x_step1_cond[:, :, 0] = boring_vec
            x_step1_cond[:, :, 1] = 0.0
            x_step1_cond[:, :, 2] = cal_vec
            x_step1_cond[:, :, 3] = tv_vec
            r0_cond = self.r0_costs.view(1, 1, V4_ACTION_DIM).expand(lives, visits, V4_ACTION_DIM).clone()
            tgt1_cond[:, :, 1] = -1
            tgt1_cond[:, :, 2] = self.e0_pair[pol]
            r1_scale_cond[:, :, 0] = 0.0
            r1_scale_cond[:, :, 1] = 0.0
            r1_scale_cond[:, :, 2] = 1.0
            r1_scale_cond[:, :, 3] = 0.0
            ctx_step_id[:, :, 0] = c0
            ctx_step_id[:, :, 1] = 2 + pol

        elif era_id in (1, 2):
            era_mode = 2
            c_idx = self._draw_int(rng, 0, 4, (lives, visits))
            n0 = self._draw_normal(rng, (lives, visits, V4_P_EXT)) * self.noise_std
            n1 = self._draw_normal(rng, (lives, visits, V4_P_EXT)) * self.noise_std
            u_bank = self.u_p0 if era_id == 1 else self.u_p1
            p_bank = self.pi_0 if era_id == 1 else self.pi_1
            x_step0 = self.amp * u_bank[c_idx] + n0
            # Neutral GO cue at step 1 carries zero identity information about c_idx
            x1_go = self.amp * self.u_go.view(1, 1, V4_P_EXT) + n1
            x_step1_cond = x1_go.unsqueeze(2).expand(lives, visits, V4_ACTION_DIM, V4_P_EXT).clone()
            t1 = p_bank[c_idx]
            tgt1_cond = t1.unsqueeze(2).expand(lives, visits, V4_ACTION_DIM).clone()
            base_off = 4 if era_id == 1 else 8
            ctx_step_id[:, :, 0] = base_off + c_idx
            ctx_step_id[:, :, 1] = base_off + c_idx

        elif era_id == 3:
            pool = self.e3_ood_triples if split == "ood" else self.e3_id_triples
            p_idx = self._draw_int(rng, 0, int(pool.shape[0]), (lives, visits))
            tri = pool[p_idx]
            c0, m, c1 = tri[:, :, 0], tri[:, :, 1], tri[:, :, 2]
            noise = self._draw_normal(rng, (lives, visits, 2, V4_P_EXT)) * self.noise_std
            x_step0 = self.e3_p0_amp * self.u_p0[c0] + self.e3_op_amp * self.u_op[m] + noise[:, :, 0]
            x1 = self.e3_c1_amp * self.v_c1[c1] + noise[:, :, 1]
            x_step1_cond = x1.unsqueeze(2).expand(lives, visits, V4_ACTION_DIM, V4_P_EXT).clone()
            tgt0 = self.pi_0[c0]
            t1 = self._compose_e3_bit(c1, m)
            tgt1_cond = t1.unsqueeze(2).expand(lives, visits, V4_ACTION_DIM).clone()
            ctx_step_id[:, :, 0] = 12 + 4 * m + c0
            ctx_step_id[:, :, 1] = 20 + 4 * m + c1

        elif era_id == 4:
            c4 = self._draw_int(rng, 0, 2, (lives, visits))
            conflict_c = self._draw_int(rng, 0, 4, (lives, visits))
            n0 = self._draw_normal(rng, (lives, visits, V4_P_EXT)) * self.noise_std
            x_step0 = 2.05 * self.u_e4[c4] + self.e4_conflict_amp * self.u_p1[conflict_c] + n0
            tgt0 = self.e4_pair[c4]
            ctx_step_id[:, :, 0] = 28 + c4

        else:  # era_id == 5: H=3 delayed sequence reversal across two noisy delay gaps
            c_seq = self._draw_int(rng, 0, 2, (lives, visits))
            noise = self._draw_normal(rng, (lives, visits, 3, V4_P_EXT)) * self.noise_std
            x_all = self.amp * self.u_dyn[c_seq] + noise
            x_step0 = x_all[:, :, 0].contiguous()
            x_step1_cond = x_all[:, :, 1].unsqueeze(2).expand(lives, visits, V4_ACTION_DIM, V4_P_EXT).contiguous()
            x_step2 = x_all[:, :, 2].contiguous()

            init_flip = self._draw_int(rng, 0, 2, (lives, 2))
            cur_flip = init_flip.clone()
            tgt_seq = torch.empty((lives, visits, 3), device=dev, dtype=torch.long)
            row_idx = torch.arange(lives, device=dev)
            for v in range(visits):
                if v > 0 and (v % self.e5_flip_period) == 0:
                    flip_ctx = (v // self.e5_flip_period - 1) % 2
                    cur_flip[:, flip_ctx] = 1 - cur_flip[:, flip_ctx]
                cv = c_seq[:, v]
                fv = cur_flip[row_idx, cv]
                is_opp[:, v] = (fv != init_flip[row_idx, cv]).to(torch.int32)
                base_bits = self.e5_templates[cv]
                eff_bits = torch.where(fv.unsqueeze(1) == 1, 1 - base_bits, base_bits)
                tgt_seq[:, v, :] = torch.gather(self.e5_pairs[cv], 1, eff_bits)
                for s in range(3):
                    ctx_step_id[:, v, s] = 30 + 3 * cv + s
            tgt0 = tgt_seq[:, :, 0]
            tgt1_cond = tgt_seq[:, :, 1].unsqueeze(2).expand(lives, visits, V4_ACTION_DIM).clone()
            tgt2 = tgt_seq[:, :, 2]

        shuf_r = (
            (2.0 * self._draw_int(rng, 0, 2, (lives, visits)).to(torch.float32) - 1.0)
            if shuffled
            else None
        )
        return {
            "era_id": era_id,
            "era_mode": era_mode,
            "h_steps": h_steps,
            "x_step0": x_step0,
            "x_step1_cond": x_step1_cond,
            "x_step2": x_step2,
            "delay_noise": delay_noise,
            "r0_cond": r0_cond,
            "tgt0": tgt0,
            "tgt1_cond": tgt1_cond,
            "r1_scale_cond": r1_scale_cond,
            "tgt2": tgt2,
            "is_opp": is_opp,
            "ctx_step_id": ctx_step_id,
            "gap_ticks": gap_ticks,
            "draws": draws,
            "shuf_r": shuf_r,
        }


def init_v5_sleep_params(seed: int, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    """Initialize modular `4x16` base params plus per-neuron apical dendritic compartment scalars."""
    params = init_v4_organism(seed, device=device)
    dev = params["W_loc"].device
    # Blocks 0-1 latch faster (0.68), blocks 2-3 superpose multi-step cues (0.36); purely port/action symmetric
    g_scale = torch.empty((V4_H_DIM,), device=dev, dtype=torch.float32)
    g_scale[: 2 * V4_BLOCK_SIZE] = 0.68
    g_scale[2 * V4_BLOCK_SIZE :] = 0.36
    params["kappa_d"] = torch.full((V4_H_DIM,), 0.85, device=dev, dtype=torch.float32)
    params["w_sd"] = torch.full((V4_H_DIM,), 1.15, device=dev, dtype=torch.float32)
    params["g_scale_d"] = g_scale
    params["tau_d"] = torch.full((V4_H_DIM,), V5_P1_TAU_D, device=dev, dtype=torch.float32)
    return params


def count_v5_p1_params(params: dict[str, torch.Tensor]) -> int:
    """Count total trainable parameters (base 3,204 + 64 `kappa_d` scalars = 3,268)."""
    return count_v4_params(params) + int(params["kappa_d"].numel())


def permute_v5_p1_params(
    params: dict[str, torch.Tensor],
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Permute sensory ports and motor channels on dual-compartment parameters cleanly."""
    from .v4_core import permute_v4_params

    out = permute_v4_params(params, port_perm=port_perm, action_perm=action_perm)
    for k in ("kappa_d", "w_sd", "g_scale_d", "tau_d"):
        out[k] = params[k].clone()
    return out


def init_v5_sleep_state(device: torch.device | str = "cpu") -> dict[str, Any]:
    """Initialize ONE persistent state dictionary for `v5_sleep_dendrite`."""
    dev = torch.device(device)
    return {
        "h": torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32),
        "d": torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32),
        "ux_rest": torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32),
        "h_ema": torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32),
        "F": torch.zeros((V4_ACTION_DIM, V4_H_DIM), device=dev, dtype=torch.float32),
        "W_pred": torch.zeros((V4_ACTION_DIM, V4_PORTS, V4_PORTS), device=dev, dtype=torch.float32),
        "mean_x": torch.zeros((V4_ACTION_DIM, V4_PORTS), device=dev, dtype=torch.float32),
        "mean_y": torch.zeros((V4_ACTION_DIM, V4_PORTS), device=dev, dtype=torch.float32),
        "mse_slow": torch.zeros((V4_ACTION_DIM,), device=dev, dtype=torch.float32),
        "mse_fast": torch.zeros((V4_ACTION_DIM,), device=dev, dtype=torch.float32),
        "cnt_a": torch.zeros((V4_ACTION_DIM,), device=dev, dtype=torch.float32),
        "scalars": torch.zeros((7,), device=dev, dtype=torch.float32),
        "r_prev": torch.zeros((1,), device=dev, dtype=torch.float32),
        "init_flag": torch.zeros((1,), device=dev, dtype=torch.int32),
    }


def _dual_compartment_tick(
    params: dict[str, torch.Tensor],
    h_prev: torch.Tensor,
    d_prev: torch.Tensor,
    ux_rest: torch.Tensor,
    ux: torch.Tensor | None,
    vn: torch.Tensor | None,
    *,
    use_dendrite: bool,
    u_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single biologically local tick with soma + gated slow apical dendrite."""
    w_loc = params["W_loc"]
    w_cross = params["W_cross"]
    idx_cross = params["idx_cross"]
    b_h = params["b_h"]
    tau_h = params["tau_h"]

    hb = h_prev.reshape(V4_N_BLOCKS, V4_BLOCK_SIZE)
    rl = torch.bmm(w_loc, hb.unsqueeze(-1)).reshape(V4_H_DIM)
    rc = (w_cross * h_prev[idx_cross]).sum(dim=-1)
    pre_h = rl + rc + b_h
    if ux is not None:
        pre_h = pre_h + ux
    if use_dendrite:
        pre_h = pre_h + params["kappa_d"] * d_prev
    if vn is not None:
        pre_h = pre_h + vn
    h_next = (1.0 - tau_h) * h_prev + tau_h * torch.tanh(pre_h)

    if not use_dendrite or ux is None:
        d_next = (1.0 - params["tau_d"]) * d_prev if use_dendrite else torch.zeros_like(d_prev)
        return h_next, d_next, ux_rest

    ux_diff = ux - ux_rest
    dev_rms = float(torch.sqrt((ux_diff * ux_diff).mean().clamp_min(1e-12)).item())
    sal = dev_rms / max(0.25, float(u_scale))
    g_d = float(torch.sigmoid(torch.tensor(V5_P1_DEND_SLOPE * (sal - V5_P1_DEND_THETA))).item())
    g_eff = torch.clamp(params["g_scale_d"] * g_d, min=0.0, max=0.95)
    tau_d = params["tau_d"]
    d_drive = torch.tanh(params["w_sd"] * ux_diff)
    d_next = (1.0 - tau_d) * (1.0 - g_eff) * d_prev + g_eff * d_drive
    # Update resting drive slowly when stimulus energy is near resting baseline
    rest_alpha = 0.03 * (1.0 - 0.85 * g_d)
    ux_rest_next = (1.0 - rest_alpha) * ux_rest + rest_alpha * ux
    return h_next, d_next, ux_rest_next


def _centered_nlms_curiosity(
    x0: torch.Tensor,
    x1: torch.Tensor,
    a0_phys: int,
    state: dict[str, Any],
    mode: str,
) -> float:
    if mode == "none":
        return 0.0
    w_a = state["W_pred"][a0_phys]
    mx = state["mean_x"][a0_phys]
    my = state["mean_y"][a0_phys]
    cnt = float(state["cnt_a"][a0_phys].item())

    if cnt < 1.0:
        state["mean_x"][a0_phys].copy_(x0)
        state["mean_y"][a0_phys].copy_(x1)
        state["mse_slow"][a0_phys] = 0.0
        state["mse_fast"][a0_phys] = 0.0
        state["cnt_a"][a0_phys] = 1.0
        return 0.0

    dx = x0 - mx
    dy = x1 - my
    pred = w_a @ dx
    diff = dy - pred
    err_sq = float((diff * diff).sum().item())
    dx_sq = float((dx * dx).sum().item())

    ms_prev = float(state["mse_slow"][a0_phys].item())
    mf_prev = float(state["mse_fast"][a0_phys].item())
    b_lp = 0.0
    if ms_prev <= 0.0:
        if err_sq > 0.05:
            state["mse_slow"][a0_phys] = err_sq
            state["mse_fast"][a0_phys] = err_sq
    else:
        ms_new = 0.92 * ms_prev + 0.08 * err_sq
        mf_new = 0.72 * mf_prev + 0.28 * err_sq
        state["mse_slow"][a0_phys] = ms_new
        state["mse_fast"][a0_phys] = mf_new
        if mode == "temporal_lp":
            lp_norm = (ms_new - mf_new) / (ms_new + 0.5)
            b_lp = max(0.0, min(1.0, lp_norm - V5_P1_LP_THRESHOLD))
        elif mode == "var_curiosity":
            b_lp = max(0.0, min(1.0, err_sq / 6.0))
        else:
            raise ValueError(f"Unsupported curiosity mode {mode!r}")

    alpha_p = 0.60 / (dx_sq + 0.5)
    alpha_m = 1.0 / min(cnt + 1.0, 20.0)
    w_a.mul_(0.99).add_(torch.outer(diff, dx), alpha=alpha_p).clamp_(-3.0, 3.0)
    mx.add_(dx, alpha=alpha_m)
    my.add_(dy, alpha=alpha_m)
    state["cnt_a"][a0_phys] = cnt + 1.0
    return b_lp


def _sample_action_single(logits_tot: torch.Tensor, inv_act: torch.Tensor, draw: float, *, eps_exp: float = 0.0) -> tuple[int, int]:
    log_ord = logits_tot[inv_act]
    p_log = torch.softmax(V4_LOGIT_CAP * torch.tanh((V5_P1_GAIN * log_ord) / V4_LOGIT_CAP), dim=-1)
    if eps_exp > 0.0:
        p_log = (1.0 - float(eps_exp)) * p_log + (0.25 * float(eps_exp))
    cdf = torch.cumsum(p_log, dim=-1)
    a_log = 0
    for c_i in range(V4_ACTION_DIM - 1):
        if draw >= float(cdf[c_i].item()):
            a_log = c_i + 1
    a_phys = int(inv_act[a_log].item())
    return a_log, a_phys


@torch.no_grad()
def eager_v5_sleep_train_block(
    params: dict[str, torch.Tensor],
    state: dict[str, Any],
    *,
    x_step0: torch.Tensor,
    x_step1_cond: torch.Tensor,
    x_step2: torch.Tensor,
    delay_noise: torch.Tensor,
    r0_cond: torch.Tensor,
    tgt0: torch.Tensor,
    tgt1_cond: torch.Tensor,
    r1_scale_cond: torch.Tensor,
    tgt2: torch.Tensor,
    gap_ticks: torch.Tensor,
    draws: torch.Tensor,
    shuf_r: torch.Tensor | None,
    xi: torch.Tensor | None,
    h_steps: int,
    era_mode: int,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    s_ticks: int = 2,
    delay_ticks: int = 4,
    sigma_eff: float = 0.14,
    curiosity_mode: str = "temporal_lp",
    use_dendrite: bool = True,
    use_slow: bool = True,
    use_fast: bool = True,
    elig_gamma: float = V5_P1_ELIG_GAMMA,
) -> dict[str, torch.Tensor]:
    """Run one unlabeled `K=1` continuous-time training block with dual soma-dendrite cells."""
    dev = params["W_loc"].device
    pp = port_perm.to(device=dev, dtype=torch.long) if port_perm is not None else torch.arange(V4_PORTS, device=dev)
    ap = action_perm.to(device=dev, dtype=torch.long) if action_perm is not None else torch.arange(V4_ACTION_DIM, device=dev)
    inv_act = torch.argsort(ap)
    p19_phys = int((pp == (V4_PORTS - 1)).nonzero(as_tuple=False).item())
    p18_phys = int((pp == (V4_PORTS - 2)).nonzero(as_tuple=False).item())

    u_h = params["U_h"]
    w_ah = params["W_ah"]
    b_a = params["b_a"]
    idx_cross = params["idx_cross"]
    u_scale = float(torch.sqrt((u_h * u_h).sum() / float(V4_H_DIM)).item())

    h = state["h"]
    d_st = state["d"]
    ux_rest = state["ux_rest"]
    h_ema = state["h_ema"]
    f_mat = state["F"]
    scalars = state["scalars"]

    r_base = float(scalars[0].item())
    slow_r_base = float(scalars[1].item())
    r_ext_ema = float(scalars[2].item())
    slow_r_ema = float(scalars[3].item())
    shock_ema = float(scalars[4].item())
    r_cur_base = float(scalars[5].item())
    cur_init_flag = int(scalars[6].item())
    r_ext_prev = float(state["r_prev"][0].item())
    init_flag = int(state["init_flag"][0].item())

    g_wloc = torch.zeros_like(params["W_loc"])
    g_wcross = torch.zeros_like(params["W_cross"])
    g_uh = torch.zeros_like(u_h)
    g_bh = torch.zeros_like(params["b_h"])
    g_kd = torch.zeros_like(params["kappa_d"])
    g_wah = torch.zeros_like(w_ah)
    g_ba = torch.zeros_like(b_a)
    cov_x = torch.zeros((V4_PORTS, V4_PORTS), device=dev, dtype=torch.float32)
    cov_h = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)
    cov_h_dec = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)

    ep_hits = 0.0
    ep_slow_r = 0.0
    ep_ext_sum = 0.0
    ep_probe = 0.0
    ep_tv = 0.0

    def _acc_cov_h(mat: torch.Tensor, vec: torch.Tensor) -> None:
        mat[:V4_H_DIM, :V4_H_DIM].add_(torch.outer(vec, vec))
        mat[:V4_H_DIM, V4_H_DIM].add_(vec)
        mat[V4_H_DIM, :V4_H_DIM].add_(vec)
        mat[V4_H_DIM, V4_H_DIM].add_(1.0)

    v_n = int(tgt0.shape[0])
    for v in range(v_n):
        gap_k = int(gap_ticks[v].item())
        if gap_k > 0:
            x_gap = torch.zeros((V4_PORTS,), device=dev, dtype=torch.float32)
            x_gap[p18_phys] = 1.0
            x_gap[p19_phys] = r_ext_prev
            ux_gap = u_h @ x_gap
            for _ in range(gap_k):
                h_next, d_next, ux_r_next = _dual_compartment_tick(
                    params, h, d_st, ux_rest, ux_gap, None, use_dendrite=use_dendrite, u_scale=u_scale
                )
                h.copy_(h_next)
                d_st.copy_(d_next)
                ux_rest.copy_(ux_r_next)

        eps_exp = 0.06 if (use_slow and shock_ema > 0.40) else 0.0

        h_sums: list[torch.Tensor] = []
        h_cross_sums: list[torch.Tensor] = []
        d_sums: list[torch.Tensor] = []
        h_decs: list[torch.Tensor] = []
        vns: list[torch.Tensor] = []
        xs: list[torch.Tensor] = []
        kns: list[torch.Tensor] = []
        fks: list[torch.Tensor] = []
        raw_slow_list: list[torch.Tensor] = []
        slow_ps: list[torch.Tensor] = []
        a_logs: list[int] = []
        a_physs: list[int] = []
        slow_acts: list[int] = []
        bonus_lp = 0.0

        for s in range(h_steps):
            if s > 0:
                vn_prev = vns[s - 1]
                for dt_i in range(delay_ticks):
                    hp = h.clone()
                    dp = d_st.clone()
                    _acc_cov_h(cov_h, hp)
                    h_sums[s - 1].add_(hp)
                    h_cross_sums[s - 1].add_(hp[idx_cross])
                    d_sums[s - 1].add_(dp)
                    x_d_raw = torch.zeros((V4_PORTS,), device=dev, dtype=torch.float32)
                    x_d_raw[:V4_P_EXT] = delay_noise[v, s - 1, dt_i]
                    x_d_vec = x_d_raw[pp]
                    x_d_vec[p18_phys] = 1.0
                    ux_d = u_h @ x_d_vec
                    h_next, d_next, ux_r_next = _dual_compartment_tick(
                        params, hp, dp, ux_rest, ux_d, vn_prev, use_dendrite=use_dendrite, u_scale=u_scale
                    )
                    h.copy_(h_next)
                    d_st.copy_(d_next)
                    ux_rest.copy_(ux_r_next)

            x_raw = torch.zeros((V4_PORTS,), device=dev, dtype=torch.float32)
            if s == 0:
                x_raw[:V4_P_EXT] = x_step0[v]
            elif s == 1:
                x_raw[:V4_P_EXT] = x_step1_cond[v, a_logs[0]]
            else:
                x_raw[:V4_P_EXT] = x_step2[v]
            x_vec = x_raw[pp]
            x_vec[p18_phys] = 1.0
            if s == 0:
                x_vec[p19_phys] = r_ext_prev

            if s == 1 and era_mode == 1:
                bonus_lp = _centered_nlms_curiosity(xs[0], x_vec, a_physs[0], state, curiosity_mode)

            cov_x.add_(float(s_ticks) * torch.outer(x_vec, x_vec))
            ux = u_h @ x_vec

            vn = (
                xi[v, s]
                if (use_slow and xi is not None and sigma_eff > 1e-4)
                else torch.zeros_like(h)
            )
            h_sum = torch.zeros_like(h)
            h_csum = torch.zeros_like(params["W_cross"])
            d_sum = torch.zeros_like(d_st)
            for _ in range(s_ticks):
                hp = h.clone()
                dp = d_st.clone()
                _acc_cov_h(cov_h, hp)
                h_sum.add_(hp)
                h_csum.add_(hp[idx_cross])
                d_sum.add_(dp)
                h_next, d_next, ux_r_next = _dual_compartment_tick(
                    params, hp, dp, ux_rest, ux, vn, use_dendrite=use_dendrite, u_scale=u_scale
                )
                h.copy_(h_next)
                d_st.copy_(d_next)
                ux_rest.copy_(ux_r_next)

            h_dec = h.clone()
            _acc_cov_h(cov_h, h_dec)
            _acc_cov_h(cov_h_dec, h_dec)

            if init_flag == 0 and s == 0:
                h_ema.copy_(h_dec)
            else:
                h_ema.mul_(0.82).add_(h_dec, alpha=0.18)
            kn = adaptive_mean_relu_key(h_dec, h_ema)
            raw_slow = w_ah @ h_dec + b_a
            slow_phys = V5_P1_SLOW_CAP * torch.tanh(raw_slow / V5_P1_SLOW_CAP)
            fk = (f_mat @ kn) if use_fast else torch.zeros_like(slow_phys)
            logits_tot = slow_phys + fk
            a_log, a_phys = _sample_action_single(logits_tot, inv_act, float(draws[v, s].item()), eps_exp=eps_exp)

            slow_p = torch.softmax(V4_LOGIT_CAP * torch.tanh((V5_P1_GAIN * slow_phys) / V4_LOGIT_CAP), dim=-1)
            slow_act = int(torch.argmax(slow_phys[inv_act]).item())

            h_sums.append(h_sum)
            h_cross_sums.append(h_csum)
            d_sums.append(d_sum)
            h_decs.append(h_dec)
            vns.append(vn)
            xs.append(x_vec)
            kns.append(kn)
            fks.append(fk)
            raw_slow_list.append(raw_slow)
            slow_ps.append(slow_p)
            a_logs.append(a_log)
            a_physs.append(a_phys)
            slow_acts.append(slow_act)

        if h_steps >= 2 and era_mode == 1:
            if a_logs[0] == 2:
                ep_probe += 1.0
            elif a_logs[0] == 3:
                ep_tv += 1.0

        # Outcome evaluation conditioned on task regime
        if era_mode == 1:
            a0_l = a_logs[0]
            t1_v = int(tgt1_cond[v, a0_l].item())
            sc1 = float(r1_scale_cond[v, a0_l].item())
            hit1 = 1 if (t1_v >= 0 and a_logs[1] == t1_v) else 0
            exact = 1.0 if (a0_l == 2 and hit1 == 1) else 0.0
            r0_ext = 0.0 if shuf_r is not None else float(r0_cond[v, a0_l].item())
            if shuf_r is not None:
                r_lin = float(shuf_r[v].item())
                r_term = float(shuf_r[v].item())
            elif t1_v >= 0:
                r_lin = sc1 * (2.0 * float(hit1) - 1.0)
                r_term = r_lin
            else:
                r_lin = 0.0
                r_term = 0.0
            match_cnt = sum(1 for s in range(h_steps) if slow_acts[s] == a_logs[s])
            scored_steps = range(h_steps)
        elif era_mode == 2:
            t1_v = int(tgt1_cond[v, a_logs[0]].item())
            hit1 = 1 if a_logs[1] == t1_v else 0
            exact = float(hit1)
            r0_ext = 0.0
            if shuf_r is not None:
                r_lin = float(shuf_r[v].item())
                r_term = float(shuf_r[v].item())
            else:
                r_lin = 2.0 * exact - 1.0
                r_term = r_lin
            match_cnt = h_steps if slow_acts[1] == a_logs[1] else 0
            scored_steps = range(1, h_steps)
        else:
            hits = 1 if a_logs[0] == int(tgt0[v].item()) else 0
            if h_steps >= 2:
                t1_v = int(tgt1_cond[v, a_logs[0]].item())
                if a_logs[1] == t1_v:
                    hits += 1
            if h_steps >= 3:
                if a_logs[2] == int(tgt2[v].item()):
                    hits += 1
            exact = 1.0 if hits == h_steps else 0.0
            r0_ext = 0.0
            frac = float(hits) / float(h_steps)
            miss_frac = float(h_steps - hits) / float(h_steps)
            if shuf_r is not None:
                r_lin = float(shuf_r[v].item())
                r_term = float(shuf_r[v].item())
            else:
                r_lin = 2.0 * frac - 1.0
                r_term = 1.0 if hits == h_steps else -(miss_frac * miss_frac)
            match_cnt = sum(1 for s in range(h_steps) if slow_acts[s] == a_logs[s])
            scored_steps = range(h_steps)

        ep_hits += exact
        ep_ext_sum += r_term

        if match_cnt == h_steps:
            r_slow = r_term
        elif r_term > 0.0:
            r_slow = -r_term * (1.0 - 2.0 * (float(match_cnt) / float(h_steps)))
        else:
            r_slow = r_term * (float(match_cnt) / float(h_steps))
        ep_slow_r += r_slow

        adv_tot = r_lin - r_base
        adv_slow = r_slow - slow_r_base
        r_base = 0.94 * r_base + 0.06 * r_lin
        slow_r_base = 0.94 * slow_r_base + 0.06 * r_slow
        r_ext_ema = 0.96 * r_ext_ema + 0.04 * r_term
        slow_r_ema = 0.975 * slow_r_ema + 0.025 * r_slow
        r_ext_prev = r_term

        m_sig_0 = 0.0
        if era_mode == 1 and h_steps >= 2:
            r_s0_tot = (
                (float(elig_gamma) ** float(h_steps - 1)) * r_lin
                + r0_ext
                + (V5_P1_LP_BETA * bonus_lp if (curiosity_mode != "none" and shuf_r is None) else 0.0)
            )
            if cur_init_flag == 0:
                r_cur_base = r_s0_tot
                cur_init_flag = 1
            m_sig_0 = r_s0_tot - r_cur_base
            r_cur_base = 0.92 * r_cur_base + 0.08 * r_s0_tot

        sc_len = max(1, len(scored_steps))
        p_slow_chain = sum(float(slow_ps[s][a_physs[s]].item()) for s in scored_steps) / float(sc_len)
        s_slow = r_term * (2.0 * p_slow_chain - 1.0)
        u_v = max(0.0, min(1.40, 0.85 - s_slow))
        if init_flag == 0:
            shock_ema = u_v
            init_flag = 1
        else:
            shock_ema = 0.85 * shock_ema + 0.15 * u_v

        gate_eff = max(0.70, min(1.65, 0.70 + 1.40 * max(0.0, shock_ema - 0.25)))
        eta_f_eff = max(0.50, min(3.20, 0.50 + 4.50 * max(0.0, shock_ema - 0.25)))

        if use_slow:
            inv_sig = 1.0 / (2.5 * sigma_eff * sigma_eff) if sigma_eff > 1e-4 else 0.0
            sc_base = (0.5 * adv_tot + 0.5 * adv_slow) * inv_sig
            for s in range(h_steps):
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
                    if use_dendrite:
                        g_kd.add_(sc * vn * d_sums[s])

                if s in scored_steps or (era_mode == 1 and s == 0):
                    m_sig_s = m_sig_0 if (era_mode == 1 and s == 0) else (w_el * adv_tot)
                    p_grad = 0.85 * slow_ps[s] + 0.0375
                    m_dir = zero_sum_reinforce_motor_grad(m_sig_s, a_physs[s], p_grad)
                    sat = torch.clamp(2.5 - torch.sign(m_dir) * raw_slow_list[s], min=0.0, max=2.5) / 2.5
                    m_dir = m_dir * sat
                    m_dir = m_dir - m_dir.mean()
                    g_wah.add_(torch.outer(m_dir, h_decs[s]))
                    g_ba.add_(m_dir)

        if use_fast:
            r_f0 = (r_term + r0_ext) if era_mode == 1 else r_term
            g_amp = max(abs(r_term), abs(r_f0)) if era_mode == 1 else abs(r_term)
            tr_ck = 0.0
            e_use = torch.zeros_like(f_mat)
            fc_k = torch.zeros_like(f_mat)
            for s in range(h_steps):
                w_el = float(elig_gamma) ** float(h_steps - 1 - s)
                tr_ck += w_el * float((kns[s] * kns[s]).sum().item())
                if s in scored_steps or (era_mode == 1 and s == 0):
                    r_fs = r_f0 if (era_mode == 1 and s == 0) else r_term
                    if g_amp > 1e-6:
                        sgn_fs = 1.0 if r_fs > 0.0 else (-1.0 if r_fs < 0.0 else 0.0)
                        eff_s = zero_sum_fast_eff_target(sgn_fs, a_physs[s], slow_ps[s], neg_uniform_mix=0.05) * (abs(r_fs) / g_amp)
                    else:
                        eff_s = torch.zeros_like(slow_ps[s])
                    e_use.add_(w_el * torch.outer(eff_s, kns[s]))
                    fc_k.add_(w_el * torch.outer(fks[s], kns[s]))
            g_eff = min(0.92, gate_eff * g_amp / max(1.0, tr_ck))
            f_mat.mul_(0.96).add_(eta_f_eff * e_use - fc_k, alpha=g_eff).clamp_(-3.5, 3.5)

            if (
                use_slow
                and r_term > 0.50
                and shuf_r is None
                and r_ext_ema > 0.45
                and slow_r_ema > 0.40
                and slow_r_base > 0.40
            ):
                for s in scored_steps:
                    w_el = float(elig_gamma) ** float(h_steps - 1 - s)
                    fk_now = f_mat @ kns[s]
                    room = torch.clamp(2.2 - torch.sign(fk_now) * raw_slow_list[s], min=0.0, max=2.4) / 2.4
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
    scalars[5] = r_cur_base
    scalars[6] = float(cur_init_flag)
    state["r_prev"][0] = r_ext_prev
    state["init_flag"][0] = init_flag

    inv_v = 1.0 / float(v_n)
    return {
        "g_W_loc": g_wloc * inv_v,
        "g_W_cross": g_wcross * inv_v,
        "g_U_h": g_uh * inv_v,
        "g_b_h": g_bh * inv_v,
        "g_kappa_d": g_kd * inv_v,
        "g_W_ah": g_wah * inv_v,
        "g_b_a": g_ba * inv_v,
        "cov_x": cov_x,
        "cov_h": cov_h,
        "cov_h_dec": cov_h_dec,
        "ep_hits": torch.tensor(ep_hits, device=dev, dtype=torch.float32),
        "ep_slow_r": torch.tensor(ep_slow_r, device=dev, dtype=torch.float32),
        "ep_ext_r": torch.tensor(ep_ext_sum, device=dev, dtype=torch.float32),
        "ep_probe": torch.tensor(ep_probe, device=dev, dtype=torch.float32),
        "ep_tv": torch.tensor(ep_tv, device=dev, dtype=torch.float32),
    }


def _spectral_sharpen_cov(
    cov: torch.Tensor,
    *,
    rel_tau: float = V5_P1_SPEC_REL_TAU,
    min_trace: float = 1.10,
    blend: float = V5_P1_SPEC_BLEND,
    max_eig: float,
) -> torch.Tensor:
    """Capacity-aware spectral denoising: skips low-load early axes, trims weak noise tails gently."""
    if float(cov.abs().max().item()) < 1e-7:
        return torch.zeros_like(cov)
    if float(cov.trace().item()) < float(min_trace):
        return _cap_sym_eigs(cov, max_eig)
    sym = 0.5 * (cov + cov.transpose(-1, -2))
    try:
        evals, evecs = torch.linalg.eigh(sym)
    except torch._C._LinAlgError:
        evals_c, evecs_c = torch.linalg.eigh(sym.detach().cpu().to(torch.float64))
        evals = evals_c.to(device=cov.device, dtype=torch.float32)
        evecs = evecs_c.to(device=cov.device, dtype=torch.float32)
    evals = evals.clamp(min=0.0, max=float(max_eig))
    lam_max = float(evals[-1].item())
    if lam_max < 0.05:
        return (evecs * evals.unsqueeze(-2)) @ evecs.transpose(-1, -2)
    tau = float(rel_tau) * lam_max
    t2 = tau * tau
    e2 = evals * evals
    shrunk = evals * (e2 / (e2 + t2 + 1e-12))
    evals_out = (1.0 - float(blend)) * evals + float(blend) * shrunk
    return (evecs * evals_out.unsqueeze(-2)) @ evecs.transpose(-1, -2)


@torch.no_grad()
def apply_spontaneous_sleep_ripple(
    params: dict[str, torch.Tensor],
    state: dict[str, Any],
    projectors: dict[str, torch.Tensor],
    cov_x: torch.Tensor,
    cov_h: torch.Tensor,
    *,
    sleep_rng: torch.Generator,
    use_orth: bool,
    use_fast: bool,
    sharpen_cov: bool,
    proj_kw: dict[str, float],
    lr_ripple: float = 0.008,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Zero-replay endogenous attractor-manifold ripple consolidation + spectral noise cleanup."""
    dev = params["W_loc"].device
    f_mat = state["F"]
    slow_r_ema = float(state["scalars"][3].item())
    r_ext_ema = float(state["scalars"][2].item())
    f_norm = float(torch.linalg.norm(f_mat).item())

    if use_fast and f_norm > 0.25 and slow_r_ema > 0.45 and r_ext_ema > 0.50:
        rng_dev = sleep_rng.device
        h_rip = torch.randn((V5_P1_SLEEP_SWEEPS, V4_H_DIM), device=rng_dev, generator=sleep_rng, dtype=torch.float32).to(dev) * 0.35
        w_loc = params["W_loc"]
        w_cross = params["W_cross"]
        idx_cross = params["idx_cross"]
        b_h = params["b_h"]
        tau_h = params["tau_h"]
        for _ in range(3):
            hb = h_rip.reshape(V5_P1_SLEEP_SWEEPS, V4_N_BLOCKS, V4_BLOCK_SIZE)
            rl = torch.einsum("bij,lbj->lbi", w_loc, hb).reshape(V5_P1_SLEEP_SWEEPS, V4_H_DIM)
            rc = (w_cross.unsqueeze(0) * h_rip[:, idx_cross]).sum(dim=-1)
            h_rip = (1.0 - tau_h.unsqueeze(0)) * h_rip + tau_h.unsqueeze(0) * torch.tanh(rl + rc + b_h.unsqueeze(0))
        kn_rip = torch.stack([adaptive_mean_relu_key(h_rip[r], torch.zeros((V4_H_DIM,), device=dev)) for r in range(V5_P1_SLEEP_SWEEPS)], dim=0)
        echo_a = kn_rip @ f_mat.transpose(0, 1)  # (R, A)
        raw_s = h_rip @ params["W_ah"].transpose(0, 1) + params["b_a"].unsqueeze(0)
        room = torch.clamp(2.2 - torch.sign(echo_a) * raw_s, min=0.0, max=2.4) / 2.4
        echo_tgt = torch.clamp(echo_a, min=-1.8, max=1.8) * room
        echo_tgt = echo_tgt - echo_tgt.mean(dim=-1, keepdim=True)
        g_wah_rip = (echo_tgt.transpose(0, 1) @ h_rip) / float(V5_P1_SLEEP_SWEEPS)
        g_ba_rip = echo_tgt.mean(dim=0)
        if use_orth:
            g_aug = torch.cat([g_wah_rip, g_ba_rip.unsqueeze(1)], dim=1) @ projectors["p_readout"]
            g_wah_rip = g_aug[:, :-1]
            g_ba_rip = g_aug[:, -1]
        params["W_ah"].add_(g_wah_rip, alpha=float(lr_ripple))
        params["b_a"].add_(g_ba_rip, alpha=float(lr_ripple))
        f_mat.mul_(0.92)

    if use_orth and sharpen_cov:
        cov_x = _spectral_sharpen_cov(cov_x, min_trace=0.80, max_eig=proj_kw["max_eig_x"])
        cov_h = _spectral_sharpen_cov(cov_h, min_trace=1.10, max_eig=proj_kw["max_eig_h"])
        projectors = compute_v4_orth_projectors(cov_x, cov_h, params["idx_cross"], **proj_kw)
    return cov_x, cov_h, projectors


@torch.no_grad()
def eager_v5_sleep_eval_batch(
    params: dict[str, torch.Tensor],
    *,
    x_step0: torch.Tensor,
    x_step1_cond: torch.Tensor,
    x_step2: torch.Tensor,
    delay_noise: torch.Tensor,
    r1_scale_cond: torch.Tensor,
    tgt0: torch.Tensor,
    tgt1_cond: torch.Tensor,
    tgt2: torch.Tensor,
    is_opp: torch.Tensor,
    gap_ticks: torch.Tensor,
    draws: torch.Tensor,
    h_steps: int,
    era_mode: int,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    s_ticks: int = 2,
    delay_ticks: int = 4,
    elig_gamma: float = V5_P1_ELIG_GAMMA,
    use_dendrite: bool = True,
    use_fast: bool = True,
    ablate: str | None = None,
    ctx_step_id: torch.Tensor | None = None,
) -> dict[str, float]:
    """Evaluate `params` across `(lives, visits, H)` episodes with `zero_F` / `zero_d` / `zero_d_step` ablations."""
    if ablate not in (None, "zero_F", "zero_d", "zero_d_step"):
        raise ValueError(f"Unsupported ablation {ablate!r}")
    dev = params["W_loc"].device
    lives, visits = int(tgt0.shape[0]), int(tgt0.shape[1])
    pp = port_perm.to(device=dev, dtype=torch.long) if port_perm is not None else torch.arange(V4_PORTS, device=dev)
    ap = action_perm.to(device=dev, dtype=torch.long) if action_perm is not None else torch.arange(V4_ACTION_DIM, device=dev)
    inv_act = torch.argsort(ap)
    p19_phys = int((pp == (V4_PORTS - 1)).nonzero(as_tuple=False).item())
    p18_phys = int((pp == (V4_PORTS - 2)).nonzero(as_tuple=False).item())
    fast_active = bool(use_fast and ablate != "zero_F")
    dend_active = bool(use_dendrite and ablate != "zero_d")
    zero_d_step = ablate == "zero_d_step"

    w_loc = params["W_loc"]
    w_cross = params["W_cross"]
    idx_cross = params["idx_cross"]
    u_h = params["U_h"]
    b_h = params["b_h"]
    w_ah = params["W_ah"]
    b_a = params["b_a"]
    tau_h = params["tau_h"]
    kappa_d = params["kappa_d"]
    w_sd = params["w_sd"]
    g_scale_d = params["g_scale_d"]
    tau_d = params["tau_d"]
    u_scale = float(torch.sqrt((u_h * u_h).sum() / float(V4_H_DIM)).item())
    den_scale = max(0.25, u_scale)

    h = torch.zeros((lives, V4_H_DIM), device=dev, dtype=torch.float32)
    d_st = torch.zeros((lives, V4_H_DIM), device=dev, dtype=torch.float32)
    ux_rest = torch.zeros((lives, V4_H_DIM), device=dev, dtype=torch.float32)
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
    probe_cnt = 0.0
    tv_cnt = 0.0

    def _batch_step(h_c: torch.Tensor, d_c: torch.Tensor, ux_r: torch.Tensor, ux_b: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hb = h_c.reshape(lives, V4_N_BLOCKS, V4_BLOCK_SIZE)
        rl = torch.einsum("bij,lbj->lbi", w_loc, hb).reshape(lives, V4_H_DIM)
        rc = (w_cross.unsqueeze(0) * h_c[:, idx_cross]).sum(dim=-1)
        pre = rl + rc + b_h.unsqueeze(0)
        if ux_b is not None:
            pre = pre + ux_b
        if dend_active:
            pre = pre + kappa_d.unsqueeze(0) * d_c
        h_n = (1.0 - tau_h.unsqueeze(0)) * h_c + tau_h.unsqueeze(0) * torch.tanh(pre)
        if not dend_active or ux_b is None:
            d_n = (1.0 - tau_d.unsqueeze(0)) * d_c if dend_active else torch.zeros_like(d_c)
            return h_n, d_n, ux_r
        ux_diff = ux_b - ux_r
        dev_rms = torch.sqrt((ux_diff * ux_diff).mean(dim=-1).clamp_min(1e-12))
        g_d = torch.sigmoid(V5_P1_DEND_SLOPE * (dev_rms / den_scale - V5_P1_DEND_THETA)).unsqueeze(-1)
        g_eff = torch.clamp(g_scale_d.unsqueeze(0) * g_d, min=0.0, max=0.95)
        d_n = (1.0 - tau_d.unsqueeze(0)) * (1.0 - g_eff) * d_c + g_eff * torch.tanh(w_sd.unsqueeze(0) * ux_diff)
        rest_a = 0.03 * (1.0 - 0.85 * g_d)
        ux_rn = (1.0 - rest_a) * ux_r + rest_a * ux_b
        return h_n, d_n, ux_rn

    max_gap = int(gap_ticks.max().item()) if gap_ticks.numel() > 0 else 0
    for v in range(visits):
        x_gap_b = torch.zeros((lives, V4_PORTS), device=dev, dtype=torch.float32)
        x_gap_b[:, p18_phys] = 1.0
        x_gap_b[:, p19_phys] = r_ext_prev
        ux_gap = x_gap_b @ u_h.transpose(0, 1)
        for tk in range(max_gap):
            active = (tk < gap_ticks[:, v]).unsqueeze(-1)
            if bool(active.any().item()):
                hn, dn, urn = _batch_step(h, d_st, ux_rest, ux_gap)
                h = torch.where(active, hn, h)
                d_st = torch.where(active, dn, d_st)
                ux_rest = torch.where(active, urn, ux_rest)

        kns_v: list[torch.Tensor] = []
        a_log_v: list[torch.Tensor] = []
        a_phys_v: list[torch.Tensor] = []
        slow_ps_v: list[torch.Tensor] = []

        for s in range(h_steps):
            if s > 0:
                for dt_i in range(delay_ticks):
                    xd_raw = torch.zeros((lives, V4_PORTS), device=dev, dtype=torch.float32)
                    xd_raw[:, :V4_P_EXT] = delay_noise[:, v, s - 1, dt_i, :]
                    xd_phys = xd_raw[:, pp]
                    xd_phys[:, p18_phys] = 1.0
                    ux_d = xd_phys @ u_h.transpose(0, 1)
                    h, d_st, ux_rest = _batch_step(h, d_st, ux_rest, ux_d)
                if zero_d_step:
                    d_st.zero_()
                    h.zero_()

            x_raw = torch.zeros((lives, V4_PORTS), device=dev, dtype=torch.float32)
            if s == 0:
                x_raw[:, :V4_P_EXT] = x_step0[:, v, :]
            elif s == 1:
                x_raw[:, :V4_P_EXT] = x_step1_cond[row_l, v, a_log_v[0], :]
            else:
                x_raw[:, :V4_P_EXT] = x_step2[:, v, :]
            x_phys = x_raw[:, pp]
            x_phys[:, p18_phys] = 1.0
            if s == 0:
                x_phys[:, p19_phys] = r_ext_prev
            ux = x_phys @ u_h.transpose(0, 1)
            for _ in range(s_ticks):
                h, d_st, ux_rest = _batch_step(h, d_st, ux_rest, ux)

            if v == 0 and s == 0:
                h_ema.copy_(h)
            else:
                h_ema.mul_(0.82).add_(h, alpha=0.18)
            kn = adaptive_mean_relu_key(h, h_ema)
            raw_slow = h @ w_ah.transpose(0, 1) + b_a.unsqueeze(0)
            slow = V5_P1_SLOW_CAP * torch.tanh(raw_slow / V5_P1_SLOW_CAP)
            fast = torch.einsum("lah,lh->la", f_mat, kn) if fast_active else torch.zeros_like(slow)
            logits_phys = slow + fast
            log_ord = logits_phys[:, inv_act]
            p_log = torch.softmax(V4_LOGIT_CAP * torch.tanh((V5_P1_GAIN * log_ord) / V4_LOGIT_CAP), dim=-1)
            cdf = torch.cumsum(p_log, dim=-1)
            a_log = (draws[:, v, s].unsqueeze(-1) >= cdf[:, :-1]).sum(dim=-1).to(torch.long)
            a_phys = inv_act[a_log]
            slow_p = torch.softmax(V4_LOGIT_CAP * torch.tanh((V5_P1_GAIN * slow) / V4_LOGIT_CAP), dim=-1)

            kns_v.append(kn)
            a_log_v.append(a_log)
            a_phys_v.append(a_phys)
            slow_ps_v.append(slow_p)

        if h_steps >= 2 and era_mode == 1:
            probe_cnt += float((a_log_v[0] == 2).sum().item())
            tv_cnt += float((a_log_v[0] == 3).sum().item())

        if era_mode == 1:
            t1_sel = tgt1_cond[row_l, v, a_log_v[0]]
            sc1_all = r1_scale_cond[row_l, v, a_log_v[0]]
            t1_valid = t1_sel >= 0
            h1_all = ((a_log_v[1] == t1_sel) & t1_valid).to(torch.float32)
            step1_sum += float(h1_all.sum().item())
            exact = ((a_log_v[0] == 2) & (h1_all > 0.5)).to(torch.float32)
            exact_sum += float(exact.sum().item())
            r_term = torch.where(t1_valid, sc1_all * (2.0 * h1_all - 1.0), torch.zeros_like(h1_all))
            scored_s = range(h_steps)
        elif era_mode == 2:
            t1_sel = tgt1_cond[row_l, v, a_log_v[0]]
            h1_all = (a_log_v[1] == t1_sel).to(torch.float32)
            step1_sum += float(h1_all.sum().item())
            exact = h1_all
            exact_sum += float(exact.sum().item())
            r_term = 2.0 * h1_all - 1.0
            scored_s = range(1, h_steps)
        else:
            hits = (a_log_v[0] == tgt0[:, v]).to(torch.float32)
            step0_sum += float(hits.sum().item())
            if h_steps >= 2:
                t1_sel = tgt1_cond[row_l, v, a_log_v[0]]
                h1_all = (a_log_v[1] == t1_sel).to(torch.float32)
                step1_sum += float(h1_all.sum().item())
                hits = hits + h1_all
            if h_steps >= 3:
                hits = hits + (a_log_v[2] == tgt2[:, v]).to(torch.float32)
            exact = (hits == float(h_steps)).to(torch.float32)
            exact_sum += float(exact.sum().item())
            miss_frac = (float(h_steps) - hits) / float(h_steps)
            r_term = torch.where(hits == float(h_steps), torch.ones_like(hits), -(miss_frac * miss_frac))
            scored_s = range(h_steps)

        opp_m = is_opp[:, v].to(torch.float32)
        opp_hits += float((exact * opp_m).sum().item())
        opp_cnt += float(opp_m.sum().item())
        r_ext_prev = r_term

        p_slow_ch = torch.zeros((lives,), device=dev, dtype=torch.float32)
        for s in scored_s:
            p_slow_ch = p_slow_ch + slow_ps_v[s][row_l, a_phys_v[s]]
        p_slow_ch = p_slow_ch / float(max(1, len(scored_s)))
        s_slow = r_term * (2.0 * p_slow_ch - 1.0)
        u_v = torch.clamp(0.85 - s_slow, min=0.0, max=1.40)
        shock_ema = u_v if v == 0 else (0.85 * shock_ema + 0.15 * u_v)

        if fast_active:
            gate_eff = torch.clamp(0.70 + 1.40 * torch.clamp(shock_ema - 0.25, min=0.0), min=0.70, max=1.65)
            eta_f_eff = torch.clamp(0.50 + 4.50 * torch.clamp(shock_ema - 0.25, min=0.0), min=0.50, max=3.20)
            sgn_r = torch.sign(r_term)
            tr_ck = torch.zeros((lives,), device=dev, dtype=torch.float32)
            e_use = torch.zeros_like(f_mat)
            fc_k = torch.zeros_like(f_mat)
            for s in range(h_steps):
                w_el = float(elig_gamma) ** float(h_steps - 1 - s)
                kn_s = kns_v[s]
                tr_ck = tr_ck + w_el * (kn_s * kn_s).sum(dim=-1)
                if s in scored_s or (era_mode == 1 and s == 0):
                    eff_s = zero_sum_fast_eff_target(sgn_r, a_phys_v[s], slow_ps_v[s], neg_uniform_mix=0.05)
                    fk_s = torch.einsum("lah,lh->la", f_mat, kn_s)
                    e_use = e_use + w_el * eff_s.unsqueeze(-1) * kn_s.unsqueeze(-2)
                    fc_k = fc_k + w_el * fk_s.unsqueeze(-1) * kn_s.unsqueeze(-2)
            g_eff = torch.clamp(gate_eff * r_term.abs() / tr_ck.clamp_min(1.0), max=0.92).view(lives, 1, 1)
            f_mat = torch.clamp(
                0.96 * f_mat + g_eff * (eta_f_eff.view(lives, 1, 1) * e_use - fc_k),
                min=-3.5,
                max=3.5,
            )

    denom = float(lives * visits)
    return {
        "exact_acc": exact_sum / denom,
        "step0_acc": step0_sum / denom,
        "step1_acc": (step1_sum / denom) if h_steps >= 2 else 0.0,
        "opp_acc": opp_hits / max(1.0, opp_cnt),
        "probe_rate": (probe_cnt / denom) if era_mode == 1 else 0.0,
        "tv_rate": (tv_cnt / denom) if era_mode == 1 else 0.0,
    }


def _evaluate_v5_p1(
    world: SleepDendriteWorld,
    params: dict[str, torch.Tensor],
    *,
    runner: Any | None,
    use_dendrite: bool,
    use_fast: bool,
    eval_rng: torch.Generator,
    n_eps: int = 64,
) -> dict[str, float]:
    def _eval_one(era_id: int, *, split: str = "id", ablate: str | None = None) -> dict[str, float]:
        ep = world.sample_episodes(era_id, n_eps, int(V5_P1_EVAL_VISITS[era_id]), eval_rng, split=split, shuffled=False)
        kw = {
            "x_step0": ep["x_step0"],
            "x_step1_cond": ep["x_step1_cond"],
            "x_step2": ep["x_step2"],
            "delay_noise": ep["delay_noise"],
            "r1_scale_cond": ep["r1_scale_cond"],
            "tgt0": ep["tgt0"],
            "tgt1_cond": ep["tgt1_cond"],
            "tgt2": ep["tgt2"],
            "is_opp": ep["is_opp"],
            "gap_ticks": ep["gap_ticks"],
            "draws": ep["draws"],
            "h_steps": ep["h_steps"],
            "era_mode": ep["era_mode"],
            "port_perm": world.port_perm,
            "action_perm": world.action_perm,
            "s_ticks": world.s_ticks,
            "delay_ticks": world.delay_ticks,
            "use_dendrite": use_dendrite,
            "use_fast": use_fast,
            "ablate": ablate,
            "ctx_step_id": ep["ctx_step_id"],
        }
        return runner.eval_batch(params, **kw) if runner is not None else eager_v5_sleep_eval_batch(params, **kw)

    r_e0 = _eval_one(0)
    r_e0_zf = _eval_one(0, ablate="zero_F")
    r_e1 = _eval_one(1)
    r_e1_zf = _eval_one(1, ablate="zero_F")
    r_e1_zd = _eval_one(1, ablate="zero_d")
    r_e2 = _eval_one(2)
    r_e2_zf = _eval_one(2, ablate="zero_F")
    r_e2_zd = _eval_one(2, ablate="zero_d")
    r_e3_id = _eval_one(3, split="id", ablate="zero_F")
    r_e3_ood = _eval_one(3, split="ood", ablate="zero_F")
    r_e3_zds = _eval_one(3, split="ood", ablate="zero_d_step")
    r_e4 = _eval_one(4)
    r_e4_zf = _eval_one(4, ablate="zero_F")
    r_e5 = _eval_one(5)
    r_e5_zf = _eval_one(5, ablate="zero_F")
    r_e5_zd = _eval_one(5, ablate="zero_d")

    all6 = (
        r_e0["exact_acc"]
        + r_e1["exact_acc"]
        + r_e2["exact_acc"]
        + r_e3_ood["exact_acc"]
        + r_e4["exact_acc"]
        + r_e5["exact_acc"]
    ) / 6.0

    return {
        "ret_all6_score": round(float(all6), 4),
        "ret_e0_inquiry": round(float(r_e0["exact_acc"]), 4),
        "zF_e0_inquiry": round(float(r_e0_zf["exact_acc"]), 4),
        "probe_e0_rate": round(float(r_e0["probe_rate"]), 4),
        "tv_e0_rate": round(float(r_e0["tv_rate"]), 4),
        "ret_e1_delayA": round(float(r_e1["exact_acc"]), 4),
        "ret_e2_delayB": round(float(r_e2["exact_acc"]), 4),
        "zF_delay_mean": round(0.5 * float(r_e1_zf["exact_acc"] + r_e2_zf["exact_acc"]), 4),
        "zd_delay_mean": round(0.5 * float(r_e1_zd["exact_acc"] + r_e2_zd["exact_acc"]), 4),
        "ret_e3_id24_exact": round(float(r_e3_id["exact_acc"]), 4),
        "ood_e3_unseen8_exact": round(float(r_e3_ood["exact_acc"]), 4),
        "ood_e3_unseen8_s0": round(float(r_e3_ood["step0_acc"]), 4),
        "ood_e3_unseen8_s1": round(float(r_e3_ood["step1_acc"]), 4),
        "ood_e3_zds_s1": round(float(r_e3_zds["step1_acc"]), 4),
        "ret_e4_conflict": round(float(r_e4["exact_acc"]), 4),
        "zF_e4_conflict": round(float(r_e4_zf["exact_acc"]), 4),
        "ret_e5_h3_exact": round(float(r_e5["exact_acc"]), 4),
        "ret_e5_h3_opp": round(float(r_e5["opp_acc"]), 4),
        "ret_e5_h3_zF_opp": round(float(r_e5_zf["opp_acc"]), 4),
        "ret_e5_h3_zd_exact": round(float(r_e5_zd["exact_acc"]), 4),
    }


def _apply_v5_orth_adam_step(
    res: dict[str, torch.Tensor],
    params: dict[str, torch.Tensor],
    m_buf: dict[str, torch.Tensor],
    v_buf: dict[str, torch.Tensor],
    projectors: dict[str, torch.Tensor],
    *,
    adam_t: int,
    use_orth: bool,
    use_dendrite: bool,
    lr_hid: float = 0.010,
    lr_act: float = 0.025,
) -> None:
    apply_v4_orth_adam_step(
        res, params, m_buf, v_buf, projectors, adam_t=adam_t, use_orth=use_orth, lr_hid=lr_hid, lr_act=lr_act
    )
    if use_dendrite and "g_kappa_d" in res:
        if "kappa_d" not in m_buf:
            m_buf["kappa_d"] = torch.zeros_like(params["kappa_d"])
            v_buf["kappa_d"] = torch.zeros_like(params["kappa_d"])
        bc1 = 1.0 - 0.9 ** adam_t
        bc2 = 1.0 - 0.999 ** adam_t
        gk = res["g_kappa_d"]
        m_buf["kappa_d"].mul_(0.9).add_(gk, alpha=0.1)
        v_buf["kappa_d"].mul_(0.999).addcmul_(gk, gk, value=0.001)
        dk = (0.5 * lr_hid) * (m_buf["kappa_d"] / bc1) / ((v_buf["kappa_d"] / bc2).sqrt() + 1e-8)
        params["kappa_d"].add_(dk).clamp_(0.0, 2.2)


def run_v5_p1_single_life(
    *,
    arm: str = "v5_p1_sleep_dendrite",
    seed: int = 4501,
    variant: str = "standard",
    era_blocks: tuple[int, ...] = V5_P1_ERA_BLOCKS,
    era_visits: tuple[int, ...] = V5_P1_ERA_VISITS,
    curiosity_mode: str = "temporal_lp",
    use_dendrite: bool = True,
    use_sleep: bool = True,
    sharpen_cov: bool = True,
    use_orth: bool = True,
    decay_gamma: float = V5_P1_DECAY_GAMMA,
    use_fast: bool = True,
    use_slow: bool = True,
    permute_ports: bool = False,
    permute_actions: bool = False,
    shuffled_reward: bool = False,
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Run ONE unbroken `K=1` continuous-time 6-era `v5_sleep_dendrite` organism life."""
    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    runner = None
    if backend in ("auto", "fused") and dev.type == "cuda":
        try:
            from .self_evolving_v5_cuda import FusedV5SleepRunner, cuda_v5_sleep_available

            if cuda_v5_sleep_available(dev):
                runner = FusedV5SleepRunner(dev)
        except Exception:
            runner = None
    if backend == "fused" and runner is None:
        raise RuntimeError("Fused CUDA V5 sleep backend requested but unavailable")

    world = SleepDendriteWorld(
        variant=variant,
        seed=8000 + int(seed),
        permute_ports=permute_ports,
        permute_actions=permute_actions,
        device=dev,
    )
    params = init_v5_sleep_params(int(seed), device=dev)
    state = init_v5_sleep_state(device=dev)
    m_buf, v_buf = init_v4_adam_state(device=dev)
    adam_t = 0

    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    life_rng = torch.Generator(device=rng_dev).manual_seed(16000 + int(seed))
    sleep_rng = torch.Generator(device=rng_dev).manual_seed(26000 + int(seed))
    eval_rng = torch.Generator(device=rng_dev).manual_seed(86000 + int(seed))
    life_pi = torch.randint(0, 2, (1,), device=rng_dev, generator=life_rng, dtype=torch.long)

    cov_x = torch.zeros((V4_PORTS, V4_PORTS), device=dev, dtype=torch.float32)
    cov_h = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)
    proj_kw = {"max_eig_x": 3.0, "max_eig_h": 4.0, "beta_x": 80.0, "beta_h": 40.0}
    projectors = compute_v4_orth_projectors(cov_x, cov_h, params["idx_cross"], **proj_kw)

    inv_act_host = torch.argsort(world.action_perm).to(dtype=torch.long)
    boring_phys_idx = int(inv_act_host[0].item())

    visits_executed = 0
    total_blocks = 0
    lp_boring_end = 0.0
    free_caps: list[float] = []
    era_end: dict[int, float] = {}
    t0 = time.perf_counter()

    for era_id, n_blk in enumerate(era_blocks):
        h_steps = int(world.era_horizons[era_id])
        block_visits = int(era_visits[era_id])
        era_acc: list[float] = []
        for blk_idx in range(int(n_blk)):
            ep = world.sample_episodes(
                era_id,
                1,
                block_visits,
                life_rng,
                life_pi=life_pi,
                split="train",
                shuffled=shuffled_reward,
            )
            slow_r_ema = float(state["scalars"][3].item())
            sigma_eff = 0.16 * max(0.0, min(1.0, 1.0 - max(0.0, slow_r_ema) / 0.72)) if use_slow else 0.0
            xi = (
                torch.randn((block_visits, h_steps, V4_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32).to(dev)
                * sigma_eff
            )
            kw = {
                "x_step0": ep["x_step0"][0],
                "x_step1_cond": ep["x_step1_cond"][0],
                "x_step2": ep["x_step2"][0],
                "delay_noise": ep["delay_noise"][0],
                "r0_cond": ep["r0_cond"][0],
                "tgt0": ep["tgt0"][0],
                "tgt1_cond": ep["tgt1_cond"][0],
                "r1_scale_cond": ep["r1_scale_cond"][0],
                "tgt2": ep["tgt2"][0],
                "gap_ticks": ep["gap_ticks"][0],
                "draws": ep["draws"][0],
                "shuf_r": ep["shuf_r"][0] if ep["shuf_r"] is not None else None,
                "xi": xi,
                "h_steps": h_steps,
                "era_mode": ep["era_mode"],
                "port_perm": world.port_perm,
                "action_perm": world.action_perm,
                "s_ticks": world.s_ticks,
                "delay_ticks": world.delay_ticks,
                "sigma_eff": sigma_eff,
                "curiosity_mode": curiosity_mode,
                "use_dendrite": use_dendrite,
                "use_slow": use_slow,
                "use_fast": use_fast,
            }
            res = (
                runner.train_block(params, state, **kw)
                if runner is not None
                else eager_v5_sleep_train_block(params, state, **kw)
            )
            visits_executed += block_visits
            total_blocks += 1
            era_acc.append(float(res["ep_hits"].item()) / float(block_visits))

            if use_slow:
                adam_t += 1
                _apply_v5_orth_adam_step(
                    res,
                    params,
                    m_buf,
                    v_buf,
                    projectors,
                    adam_t=adam_t,
                    use_orth=use_orth,
                    use_dendrite=use_dendrite,
                    lr_hid=0.010,
                    lr_act=0.025,
                )

            r_ext_ema = float(state["scalars"][2].item())
            slow_r_ema = float(state["scalars"][3].item())
            ep_slow = float(res["ep_slow_r"].item()) / float(block_visits)
            ep_ext = float(res["ep_ext_r"].item()) / float(block_visits)
            is_consolidated = bool(r_ext_ema > 0.45 and slow_r_ema > 0.48 and ep_slow > 0.48 and ep_ext > 0.45)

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
                cov_x = cov_x + 0.018 * (res["cov_x"] / max(1.0, x_denom))
                cov_h = cov_h + 0.009 * (
                    0.5 * (res["cov_h"] / max(1.0, tot_ticks))
                    + 0.5 * (res["cov_h_dec"] / float(block_visits * h_steps))
                )
                cov_x = _cap_sym_eigs(cov_x, proj_kw["max_eig_x"])
                cov_h = _cap_sym_eigs(cov_h, proj_kw["max_eig_h"])
                projectors = compute_v4_orth_projectors(cov_x, cov_h, params["idx_cross"], **proj_kw)
            elif use_orth and decayed_now and (blk_idx % 4 == 3 or blk_idx == int(n_blk) - 1):
                projectors = compute_v4_orth_projectors(cov_x, cov_h, params["idx_cross"], **proj_kw)

            # Natural zero-replay sleep consolidation & covariance spectral denoising every K_rest blocks
            if use_sleep and (total_blocks % V5_P1_SLEEP_PERIOD == 0):
                cov_x, cov_h, projectors = apply_spontaneous_sleep_ripple(
                    params,
                    state,
                    projectors,
                    cov_x,
                    cov_h,
                    sleep_rng=sleep_rng,
                    use_orth=use_orth,
                    use_fast=use_fast,
                    sharpen_cov=sharpen_cov,
                    proj_kw=proj_kw,
                )

            free_cap = float(torch.trace(projectors["p_readout"]).item() / float(V4_H_DIM + 1)) if use_orth else 1.0
            free_caps.append(free_cap)

        era_end[era_id] = round(float(np.mean(era_acc[-min(4, len(era_acc)) :])), 4)
        if era_id == 0:
            ms_b = float(state["mse_slow"][boring_phys_idx].item())
            mf_b = float(state["mse_fast"][boring_phys_idx].item())
            lp_boring_end = max(0.0, min(1.0, (ms_b - mf_b) / (ms_b + 0.5) - V5_P1_LP_THRESHOLD)) if ms_b > 0.0 else 0.0

    ev = _evaluate_v5_p1(
        world,
        params,
        runner=runner,
        use_dendrite=use_dendrite,
        use_fast=use_fast,
        eval_rng=eval_rng,
        n_eps=64,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = round(time.perf_counter() - t0, 2)

    return {
        "arm": arm,
        "variant": variant,
        "seed": int(seed),
        "clone_count": 1,
        "param_count": count_v5_p1_params(params),
        "visits_executed": visits_executed,
        "elapsed_s": elapsed_s,
        "backend": "fused_cuda" if runner is not None else "eager",
        "lp_boring_end": round(float(lp_boring_end), 4),
        "post_life_cov_x": round(float(cov_x.trace().item()), 4),
        "post_life_cov_h": round(float(cov_h.trace().item()), 4),
        "free_cap_h_mean": round(float(np.mean(free_caps)) if free_caps else 1.0, 4),
        "era_end": era_end,
        **ev,
    }


def run_v5_p1_arm(
    arm: str,
    seed: int,
    *,
    variant: str = "standard",
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Dispatch one arm name in `V5_P1_ARMS`."""
    if arm not in V5_P1_ARMS:
        raise ValueError(f"Unknown V5 P1 arm {arm!r}")
    cfg: dict[str, Any] = {
        "arm": arm,
        "seed": int(seed),
        "variant": variant,
        "device_choice": device_choice,
        "backend": backend,
        "curiosity_mode": "temporal_lp",
        "use_dendrite": True,
        "use_sleep": True,
        "sharpen_cov": True,
        "use_orth": True,
        "decay_gamma": V5_P1_DECAY_GAMMA,
        "use_fast": True,
        "permute_ports": False,
        "permute_actions": False,
        "shuffled_reward": False,
    }
    if arm == "v5_p1_no_dendrite":
        cfg["use_dendrite"] = False
    elif arm == "v5_p1_no_sleep":
        cfg["use_sleep"] = False
    elif arm == "v5_p1_unsharpened_orth":
        cfg["sharpen_cov"] = False
    elif arm == "v5_p1_no_curiosity":
        cfg["curiosity_mode"] = "none"
    elif arm == "v5_p1_no_orth":
        cfg["use_orth"] = False
    elif arm == "v5_p1_dual_perm":
        cfg["permute_ports"] = True
        cfg["permute_actions"] = True
    elif arm == "v5_p1_shuffled_reward":
        cfg["shuffled_reward"] = True
    return run_v5_p1_single_life(**cfg)


def summarize_v5_p1_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize Pillar V5-1 runs with 95% Student-t CIs and exact sign-permutation tests vs `v5_p1_sleep_dendrite`."""
    stats = compute_ci95_and_paired_stats(runs, baseline_arm="v5_p1_sleep_dendrite", fields=V5_P1_METRICS)
    summary: dict[str, Any] = {}
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)
    for arm, rows in by_arm.items():
        summary[arm] = {
            "n": len(rows),
            "param_count": rows[0]["param_count"],
            "visits_mean": round(float(np.mean([r["visits_executed"] for r in rows])), 1),
            **{f: round(float(np.mean([r[f] for r in rows])), 4) for f in V5_P1_METRICS},
        }
    return {"summary": summary, **stats}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pillar V5-1: dual-compartment dendrite + zero-replay sleep consolidation.")
    parser.add_argument("--variant", choices=("standard", "holdout"), default="standard")
    parser.add_argument("--seeds", type=str, default="4001,4002")
    parser.add_argument("--arms", type=str, default=",".join(V5_P1_ARMS))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--backend", choices=("auto", "eager", "fused"), default="auto")
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    runs = [run_v5_p1_arm(arm, seed, variant=args.variant, device_choice=args.device, backend=args.backend) for arm in arms for seed in seeds]
    payload = {"variant": args.variant, **summarize_v5_p1_runs(runs), "runs": runs}
    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": payload["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
