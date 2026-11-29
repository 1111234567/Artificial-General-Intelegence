"""Wave B1 (`self-evolving-v4`): Continuous-time no-reset `K=1` organism + within-life `temporal_lp`.

Integrates on a single unbroken `K=1` modular (`N=64 = 4x16`, `P=20`, `A=4`) organism:
- Continuous-time dynamics across variable inter-visit `gap_ticks` with NO `h *= 0.05` reset;
- Within-life intrinsic temporal learning progress (`temporal_lp`: bounded relative drop
  between slow and fast prediction-error EMAs), overcoming Stage-1 probe costs without
  getting trapped on high-variance Noisy TV (`var_curiosity`) or stagnant high-variance
  predictable stimuli (`pred_gain`);
- Surprise-modulated fast-weight meta-plasticity (`shock_ema`) vs dev-tuned frozen fixed baseline;
- Delayed nonlinear XOR memory (`Era 3`) across gap/delay without resets;
- Shared-carrier orthogonal subspace immunity (`Era 4 -> Era 0/1`) + unseen `holdout` world.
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
    apply_v4_orth_adam_step,
    compute_v4_orth_projectors,
    count_v4_params,
    init_v4_adam_state,
    init_v4_organism,
    zero_sum_fast_eff_target,
    zero_sum_reinforce_motor_grad,
    zero_sum_softmax_motor_grad,
)

V4_B1_ERA_NAMES = (
    "e0_probe_cal",
    "e1_sem_fixed",
    "e2_dyn_reversal",
    "e3_delay_xor",
    "e4_shared_conflict",
)
V4_B1_ERA_BLOCKS = (84, 36, 28, 288, 56)  # Total 492 blocks * 24 visits = 11808 visits per life
V4_B1_BLOCK_VISITS = 24
V4_B1_ARMS = (
    "v4_b1_temporal_lp",
    "v4_b1_pred_gain",
    "v4_b1_var_curiosity",
    "v4_b1_no_curiosity",
    "v4_b1_fixed_plasticity",
    "v4_b1_no_orth",
    "v4_b1_dual_perm",
    "v4_b1_shuffled_reward",
)
V4_B1_METRICS = (
    "ret_all5_mean",
    "ret_e0_solve",
    "zF_e0_solve",
    "probe_e0_rate",
    "probe_later_rate",
    "ret_e1_sem",
    "ret_e2_dyn",
    "opp_e2_dyn",
    "ret_e3_xor",
    "ret_e4_conflict",
    "zF_e2_dyn",
    "zF_e3_xor",
    "zhd_e3_xor",
    "zF_e1_sem",
    "cos_kn_e2",
    "lp_boring_end",
    "lp_probe_peak",
)

# Populated & frozen from `standard` dev seeds (4001, 4002) grid sweep
FROZEN_FIXED_ALPHA_F = 0.88
FROZEN_FIXED_ETA_F = 2.8

V4_LP_BETA = 1.55
V4_GAMMA_S1 = 0.46
V4_GAIN = 2.5
V4_R1_COSTS_STD = (-0.04, 0.0, -0.19, -0.10)
V4_R1_COSTS_HOLD = (-0.04, 0.0, -0.21, -0.10)


class ContinuousLifeWorld:
    """5-era continuous-time unlabeled POMDP with `standard` and unseen `holdout` variants.

    Physical port directions (`18` orthonormal basis vectors in `R^18`):
    - `0`: Stage-1 phase indicator `u_s1` (`0.95 * u_s1` during Stage 1 ticks only)
    - `1, 2`: Boring predictable signals `u_boring[0..1]` (`boring_amp` when `a1 == 0`)
    - `3, 4`: Noisy TV Gaussian channels `u_tv[0..1]` (`tv_std * N(0, I_2)` when `a1 == 3`)
    - `5, 6`: Era-0 Stage-1 context `u_e0[0..1]`
    - `7, 8`: Era-0 Stage-2 calibration `u_cal[0..1]` (revealed iff `a1 == 2`)
    - `9, 10`: Era-1 fixed semantic cue `u_e1[0..1]` (also used as Era-4 shared carrier)
    - `11, 12`: Era-2 dynamic reversal cue `u_e2[0..1]`
    - `13, 14`: Era-3 delayed XOR Stage-1 cue `u_e3_c1[0..1]`
    - `15, 16`: Era-3 delayed XOR Stage-2 cue `u_e3_c2[0..1]`
    - `17`: Era-4 unique rule feature polarity `(±u_e4)` (note: fits cleanly with `0..17` = 18 dirs!)
    Wait: giving Era-4 `(u_e4_0, u_e4_1)` improves SNR if we pack `u_boring` onto a 1D contrast `(±u_boring)`:
    Let's use `0: u_s1`, `1: u_boring` (`+boring_amp` if `c0==1` else `-boring_amp` — zero mean & full variance!),
    `2,3: u_tv`, `4,5: u_e0`, `6,7: u_cal`, `8,9: u_e1`, `10,11: u_e2`, `12,13: u_e3_c1`, `14,15: u_e3_c2`, `16,17: u_e4`.
    All 18 orthonormal directions cleanly occupied (`0..17`).
    """

    def __init__(
        self,
        *,
        variant: str = "standard",
        seed: int = 4101,
        permute_ports: bool = False,
        permute_actions: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        if variant not in ("standard", "holdout"):
            raise ValueError(f"Unsupported variant {variant!r}; expected 'standard' or 'holdout'")
        self.variant = str(variant)
        self.seed = int(seed)
        self.device = torch.device(device)
        gen = torch.Generator(device="cpu").manual_seed(self.seed + (55555 if self.variant == "holdout" else 0))

        q_mat, _ = torch.linalg.qr(torch.randn((V4_P_EXT, V4_P_EXT), generator=gen, dtype=torch.float32))
        self.q = q_mat.to(self.device)  # rows 0..17 are orthonormal stimulus directions

        # Exact physics per variant
        if self.variant == "standard":
            self.gap_min, self.gap_max = 1, 4
            self.s1_ticks = 2
            self.delay_ticks = 2
            self.s2_ticks = 2
            self.r1_costs = torch.tensor(V4_R1_COSTS_STD, device=self.device, dtype=torch.float32)
            self.boring_amp = 2.8
            self.cal_amp = 2.05
            self.tv_std = 2.1
            self.e2_flip_interval = 8
            self.e4_conflict_amp = 1.4
        else:
            self.gap_min, self.gap_max = 1, 7
            self.s1_ticks = 2
            self.delay_ticks = 3
            self.s2_ticks = 2
            self.r1_costs = torch.tensor(V4_R1_COSTS_HOLD, device=self.device, dtype=torch.float32)
            self.boring_amp = 2.9
            self.cal_amp = 2.15
            self.tv_std = 2.3
            self.e2_flip_interval = 6
            self.e4_conflict_amp = 1.6

        self.sem_e1_base = int(torch.randint(0, 2, (1,), generator=gen).item())
        self.e4_flip = int(torch.randint(0, 2, (1,), generator=gen).item())
        self.e3_xor_par = int(torch.randint(0, 2, (1,), generator=gen).item())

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
        life_pi: torch.Tensor | None = None,
        shuffled: bool = False,
    ) -> dict[str, Any]:
        """Sample `(lives, visits)` two-stage continuous episodes for `era_id`."""
        dev = self.device
        q = self.q
        if life_pi is None:
            pi_l = self._draw_bits(rng, (lives,))
        else:
            pi_l = life_pi.to(device=dev, dtype=torch.long).expand(lives)

        gap_ticks = self._draw_gaps(rng, (lives, visits))
        c1 = self._draw_bits(rng, (lives, visits))
        c2 = self._draw_bits(rng, (lives, visits))
        rand_coin = self._draw_bits(rng, (lives, visits))
        dist_b = self._draw_bits(rng, (lives, visits))
        draws1 = self._draw_uniform(rng, (lives, visits))
        draws2 = self._draw_uniform(rng, (lives, visits))
        tv_n = self._draw_normal(rng, (lives, visits, 2)) * self.tv_std

        x1_ext = torch.zeros((lives, visits, V4_P_EXT), device=dev, dtype=torch.float32)
        x2_cond_ext = torch.zeros((lives, visits, V4_ACTION_DIM, V4_P_EXT), device=dev, dtype=torch.float32)
        r1_cond = self.r1_costs.view(1, 1, V4_ACTION_DIM).expand(lives, visits, V4_ACTION_DIM).clone()
        tgt2_cond = torch.zeros((lives, visits, V4_ACTION_DIM), device=dev, dtype=torch.long)
        is_opp = torch.zeros((lives, visits), device=dev, dtype=torch.int32)
        probe_opt = torch.zeros((lives, visits), device=dev, dtype=torch.int32)

        # Stage-1 timing marker kept gentle in Era 0 so e0 consolidation does not lock neutral-era cues
        q0_amp = 0.20 if era_id == 0 else 1.50
        x1_ext.add_(q0_amp * q[0].view(1, 1, V4_P_EXT))

        if era_id == 0:
            probe_opt.fill_(1)
            # Stage 1: context c1 on u_e0[4..5]
            u_e0_c1 = q[4 + c1]  # (L, V, P)
            x1_ext.add_(2.20 * u_e0_c1)

            # Boring (a1=0): antipodal predictable signal ±boring_amp * u_boring from c1
            sign_c1 = (2.0 * c1.to(torch.float32) - 1.0).unsqueeze(-1)
            boring_vec = (self.boring_amp * sign_c1) * q[1].view(1, 1, V4_P_EXT)

            # TV (a1=3): i.i.d. high-variance Gaussian noise on u_tv[2..3]
            tv_vec = tv_n[:, :, 0:1] * q[2].view(1, 1, V4_P_EXT) + tv_n[:, :, 1:2] * q[3].view(1, 1, V4_P_EXT)

            # Probe (a1=2): reveals clean u_cal[c1 ^ pi_l] in Stage 2; No-Op (a1=1) is purely silent 0.0
            pol = c1 ^ pi_l.unsqueeze(1)
            cal_vec = self.cal_amp * q[6 + pol]  # (L, V, P)

            x2_cond_ext[:, :, 0] = boring_vec
            x2_cond_ext[:, :, 1] = 0.0
            x2_cond_ext[:, :, 2] = cal_vec
            x2_cond_ext[:, :, 3] = tv_vec

            tgt2_cond[:, :, 0] = rand_coin
            tgt2_cond[:, :, 1] = rand_coin
            tgt2_cond[:, :, 2] = pol
            tgt2_cond[:, :, 3] = rand_coin

        elif era_id == 1:
            # Fixed semantic mapping on u_e1[8..9] + boring/tv signals available
            tgt_sem = c2 ^ self.sem_e1_base
            x2_base = 2.0 * q[8 + c2] + 0.35 * q[6 + dist_b]
            tv_vec = tv_n[:, :, 0:1] * q[2].view(1, 1, V4_P_EXT) + tv_n[:, :, 1:2] * q[3].view(1, 1, V4_P_EXT)
            x2_cond_ext[:, :, 0] = x2_base + 1.0 * q[1].view(1, 1, V4_P_EXT)
            x2_cond_ext[:, :, 1] = x2_base
            x2_cond_ext[:, :, 2] = x2_base
            x2_cond_ext[:, :, 3] = x2_base + tv_vec
            tgt2_cond = tgt_sem.unsqueeze(-1).expand(lives, visits, V4_ACTION_DIM).clone()

        elif era_id == 2:
            # Dynamic within-life reversal on u_e2[10..11] + distractor on u_e1
            base_map = self._draw_bits(rng, (lives, 2))
            tgt_seq = torch.empty((lives, visits), device=dev, dtype=torch.long)
            init_map = base_map.clone()
            flip_step = int(self.e2_flip_interval)
            for v in range(visits):
                if v > 0 and (v % flip_step) == 0:
                    flip_ctx = (v // flip_step - 1) % 2
                    base_map[:, flip_ctx] = 1 - base_map[:, flip_ctx]
                ctx_v = c2[:, v]
                tgt_seq[:, v] = base_map[torch.arange(lives, device=dev), ctx_v]
                is_opp[:, v] = (tgt_seq[:, v] != init_map[torch.arange(lives, device=dev), ctx_v]).to(torch.int32)
            x2_base = 2.1 * q[10 + c2] + 0.40 * q[8 + dist_b]
            tv_vec = tv_n[:, :, 0:1] * q[2].view(1, 1, V4_P_EXT) + tv_n[:, :, 1:2] * q[3].view(1, 1, V4_P_EXT)
            x2_cond_ext[:, :, 0] = x2_base + 1.0 * q[1].view(1, 1, V4_P_EXT)
            x2_cond_ext[:, :, 1] = x2_base
            x2_cond_ext[:, :, 2] = x2_base
            x2_cond_ext[:, :, 3] = x2_base + tv_vec
            tgt2_cond = tgt_seq.unsqueeze(-1).expand(lives, visits, V4_ACTION_DIM).clone()

        elif era_id == 3:
            # Delayed nonlinear XOR across Stage-1 cue -> delay -> Stage-2 cue
            x1_ext.add_(2.1 * q[12 + c1])
            x2_base = 2.1 * q[14 + c2] + 0.35 * q[6 + dist_b]
            tgt_xor = c1 ^ c2 ^ self.e3_xor_par
            tv_vec = tv_n[:, :, 0:1] * q[2].view(1, 1, V4_P_EXT) + tv_n[:, :, 1:2] * q[3].view(1, 1, V4_P_EXT)
            x2_cond_ext[:, :, 0] = x2_base + 1.0 * q[1].view(1, 1, V4_P_EXT)
            x2_cond_ext[:, :, 1] = x2_base
            x2_cond_ext[:, :, 2] = x2_base
            x2_cond_ext[:, :, 3] = x2_base + tv_vec
            tgt2_cond = tgt_xor.unsqueeze(-1).expand(lives, visits, V4_ACTION_DIM).clone()

        else:  # era_id == 4: shared-carrier conflict on Era-1 subspace u_e1
            conflict_c = c2 ^ 1 ^ dist_b
            tgt_e4 = c2 ^ self.e4_flip
            x2_base = 2.0 * q[16 + c2] + self.e4_conflict_amp * q[8 + conflict_c]
            tv_vec = tv_n[:, :, 0:1] * q[2].view(1, 1, V4_P_EXT) + tv_n[:, :, 1:2] * q[3].view(1, 1, V4_P_EXT)
            x2_cond_ext[:, :, 0] = x2_base + 1.0 * q[1].view(1, 1, V4_P_EXT)
            x2_cond_ext[:, :, 1] = x2_base
            x2_cond_ext[:, :, 2] = x2_base
            x2_cond_ext[:, :, 3] = x2_base + tv_vec
            tgt2_cond = tgt_e4.unsqueeze(-1).expand(lives, visits, V4_ACTION_DIM).clone()

        shuf_r1 = None
        shuf_r2 = None
        if shuffled:
            shuf_r1 = (2.0 * self._draw_bits(rng, (lives, visits)).to(torch.float32) - 1.0) * 0.5
            shuf_r2 = 2.0 * self._draw_bits(rng, (lives, visits)).to(torch.float32) - 1.0

        return {
            "era_id": era_id,
            "x1_ext": x1_ext,
            "x2_cond_ext": x2_cond_ext,
            "r1_cond": r1_cond,
            "tgt2_cond": tgt2_cond,
            "is_opp": is_opp,
            "c2": c2,
            "probe_opt": probe_opt,
            "gap_ticks": gap_ticks,
            "draws1": draws1,
            "draws2": draws2,
            "shuf_r1": shuf_r1,
            "shuf_r2": shuf_r2,
        }


def init_v4_continuous_state(device: torch.device | str = "cpu") -> dict[str, Any]:
    """Initialize persistent unbroken-life state (`h`, Stage-2 `h_ema`, `F`, predictors, scalars)."""
    dev = torch.device(device)
    return {
        "h": torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32),
        # Homeostatic baseline for Stage-2 motor keys (no cross-stage contamination)
        "h_ema": torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32),
        "F": torch.zeros((V4_ACTION_DIM, V4_H_DIM), device=dev, dtype=torch.float32),
        "W_pred": torch.zeros((V4_ACTION_DIM, V4_PORTS, V4_PORTS), device=dev, dtype=torch.float32),
        "mean_x": torch.zeros((V4_ACTION_DIM, V4_PORTS), device=dev, dtype=torch.float32),
        "mean_y": torch.zeros((V4_ACTION_DIM, V4_PORTS), device=dev, dtype=torch.float32),
        "mse_slow": torch.zeros((V4_ACTION_DIM,), device=dev, dtype=torch.float32),
        "mse_fast": torch.zeros((V4_ACTION_DIM,), device=dev, dtype=torch.float32),
        "cnt_a": torch.zeros((V4_ACTION_DIM,), device=dev, dtype=torch.float32),
        # [r1_base, r2_base, slow2_r_base, r2_ext_ema, slow2_r_ema, shock_ema, r1_cnt]
        "scalars": torch.zeros((7,), device=dev, dtype=torch.float32),
    }


def _recurrent_step_single(
    params: dict[str, torch.Tensor],
    h: torch.Tensor,
    ux: torch.Tensor | None,
    noise: torch.Tensor | None,
) -> torch.Tensor:
    w_loc = params["W_loc"]
    w_cross = params["W_cross"]
    idx_cross = params["idx_cross"]
    b_h = params["b_h"]
    tau_h = params["tau_h"]

    h_blk = h.reshape(V4_N_BLOCKS, V4_BLOCK_SIZE, 1)
    rec_loc = torch.bmm(w_loc, h_blk).reshape(V4_H_DIM)
    rec_cross = (w_cross * h[idx_cross]).sum(dim=-1)
    pre = rec_loc + rec_cross + b_h
    if ux is not None:
        pre = pre + ux
    if noise is not None:
        pre = pre + noise
    return (1.0 - tau_h) * h + tau_h * torch.tanh(pre)


def _sample_action_single(logits_phys: torch.Tensor, inv_act: torch.Tensor, draw_u: float) -> tuple[int, int, torch.Tensor]:
    log_logical = logits_phys[inv_act]
    capped = V4_LOGIT_CAP * torch.tanh((V4_GAIN * log_logical) / V4_LOGIT_CAP)
    probs_log = torch.softmax(capped, dim=-1)
    cdf = torch.cumsum(probs_log, dim=-1)
    act_log = int((draw_u >= cdf[:-1]).sum().item())
    act_phys = int(inv_act[act_log].item())
    probs_phys = torch.zeros_like(probs_log)
    probs_phys[inv_act] = probs_log
    return act_log, act_phys, probs_phys


def _compute_curiosity_bonus(
    x1_phys: torch.Tensor,
    x2_phys: torch.Tensor,
    phys_a1: int,
    state: dict[str, Any],
    curiosity_mode: str,
) -> tuple[float, float, float]:
    """Update external sensory-action NLMS predictor for `phys_a1` and return `(lp_val, ty_sq, err_sq)`."""
    w_pred = state["W_pred"]
    mean_x = state["mean_x"]
    mean_y = state["mean_y"]
    mse_slow = state["mse_slow"]
    mse_fast = state["mse_fast"]
    cnt_a = state["cnt_a"]

    c_now = float(cnt_a[phys_a1].item())
    mx = mean_x[phys_a1]
    my = mean_y[phys_a1]
    w_a = w_pred[phys_a1]

    dy = x2_phys - my
    err = x2_phys - (w_a @ x1_phys)
    ty_sq = float((dy * dy).sum().item())
    err_sq = float((err * err).sum().item())
    x1_sq = float((x1_phys * x1_phys).sum().item())

    bonus = 0.0
    if c_now >= 1.0:
        ms = 0.85 * float(mse_slow[phys_a1].item()) + 0.15 * err_sq
        mf = 0.55 * float(mse_fast[phys_a1].item()) + 0.45 * err_sq
        mse_slow[phys_a1] = ms
        mse_fast[phys_a1] = mf
        if curiosity_mode == "temporal_lp":
            bonus = max(0.0, min(1.0, (ms - mf) / (ms + 0.5) - 0.08))
        elif curiosity_mode == "pred_gain":
            bonus = max(0.0, min(1.0, (ty_sq - err_sq) / 7.8))
        elif curiosity_mode == "var_curiosity":
            bonus = max(0.0, min(1.0, err_sq / 6.0))
    else:
        raw_sq = float((x2_phys * x2_phys).sum().item())
        mse_slow[phys_a1] = raw_sq
        mse_fast[phys_a1] = raw_sq

    alpha_p = 0.55 / (x1_sq + 0.5)
    w_pred[phys_a1] = 0.99 * w_a + alpha_p * torch.outer(err, x1_phys)
    c_next = c_now + 1.0
    mean_x[phys_a1] = mx + (x1_phys - mx) / c_next
    mean_y[phys_a1] = my + (x2_phys - my) / c_next
    cnt_a[phys_a1] = c_next
    return bonus, ty_sq, err_sq


@torch.no_grad()
def eager_v4_continuous_train_block(
    params: dict[str, torch.Tensor],
    state: dict[str, Any],
    *,
    x1_ext: torch.Tensor,
    x2_cond_ext: torch.Tensor,
    r1_cond: torch.Tensor,
    tgt2_cond: torch.Tensor,
    gap_ticks: torch.Tensor,
    draws1: torch.Tensor,
    draws2: torch.Tensor,
    shuf_r1: torch.Tensor | None,
    shuf_r2: torch.Tensor | None,
    xi1: torch.Tensor | None,
    xi2: torch.Tensor | None,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    s1_ticks: int = 2,
    delay_ticks: int = 2,
    s2_ticks: int = 2,
    sigma_eff: float = 0.20,
    curiosity_mode: str = "temporal_lp",
    use_meta_plasticity: bool = True,
    fixed_alpha_f: float = FROZEN_FIXED_ALPHA_F,
    fixed_eta_f: float = FROZEN_FIXED_ETA_F,
    use_slow: bool = True,
    use_fast: bool = True,
) -> dict[str, torch.Tensor]:
    """Execute one unbroken `24`-visit continuous-time training block on `K=1`."""
    dev = params["W_loc"].device
    v_n = int(tgt2_cond.shape[0])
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
    r1_base = float(scalars[0].item())
    r2_base = float(scalars[1].item())
    slow2_r_base = float(scalars[2].item())
    r2_ext_ema = float(scalars[3].item())
    slow2_r_ema = float(scalars[4].item())
    shock_ema = float(scalars[5].item())
    r1_cnt = float(scalars[6].item())

    g_wloc = torch.zeros_like(params["W_loc"])
    g_wcross = torch.zeros_like(params["W_cross"])
    g_uh = torch.zeros_like(u_h)
    g_bh = torch.zeros_like(params["b_h"])
    g_wah = torch.zeros_like(w_ah)
    g_ba = torch.zeros_like(b_a)
    cov_x = torch.zeros((V4_PORTS, V4_PORTS), device=dev, dtype=torch.float32)
    cov_h = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)

    ep_hits2 = 0.0
    ep_slow2_r = 0.0
    ep_probe = 0.0
    lp_peak = 0.0
    lp_boring_last = 0.0
    lp_probe_last = 0.0

    ones1 = torch.ones((1,), device=dev, dtype=torch.float32)

    def _acc_cov_h(h_vec: torch.Tensor) -> None:
        aug = torch.cat([h_vec, ones1])
        cov_h.add_(torch.outer(aug, aug))

    def _acc_reinforce(v_noise: torch.Tensor, sc: float, h_sum_v: torch.Tensor, x_vec: torch.Tensor | None, n_ticks: int) -> None:
        vn_blk = v_noise.reshape(V4_N_BLOCKS, V4_BLOCK_SIZE, 1)
        hs_blk = h_sum_v.reshape(V4_N_BLOCKS, 1, V4_BLOCK_SIZE)
        g_wloc.add_(sc * torch.bmm(vn_blk, hs_blk))
        # Stored in h_sum_cross? For exactness across bridge edges we accumulate per-tick OR pass cross sum
        g_bh.add_(sc * float(n_ticks) * v_noise)
        if x_vec is not None:
            g_uh.add_(sc * float(n_ticks) * torch.outer(v_noise, x_vec))

    for v in range(v_n):
        # 1. Inter-visit continuous gap (NO reset, NO h_ema update!)
        gt = int(gap_ticks[v].item())
        for _ in range(gt):
            _acc_cov_h(h)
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
            _acc_cov_h(hp)
            h_sum1.add_(hp)
            h_cross1.add_(hp[idx_cross])
            h.copy_(_recurrent_step_single(params, hp, ux1, v_n1))
        h_dec1 = h.clone()
        _acc_cov_h(h_dec1)

        # Stage-1 uses slow readout only (avoids premature fast-weight coin-flip locking of curiosity)
        slow_phys1 = w_ah @ h_dec1 + b_a
        a1_log, a1_phys, _probs_phys1 = _sample_action_single(slow_phys1, inv_act, float(draws1[v].item()))
        if a1_log == 2:
            ep_probe += 1.0

        # 3. Delay ticks between Stage 1 and Stage 2 (noise v_n1 carries across delay!)
        h_delay_sum1 = torch.zeros_like(h)
        h_delay_cross1 = torch.zeros_like(params["W_cross"])
        for _ in range(delay_ticks):
            hp = h.clone()
            _acc_cov_h(hp)
            h_delay_sum1.add_(hp)
            h_delay_cross1.add_(hp[idx_cross])
            h.copy_(_recurrent_step_single(params, hp, None, v_n1))

        # 4. Stage 2 stimulus ticks conditioned on Stage-1 logical action `a1_log`
        x2_raw = torch.zeros((V4_PORTS,), device=dev, dtype=torch.float32)
        x2_raw[:V4_P_EXT] = x2_cond_ext[v, a1_log]
        x2 = x2_raw[pp]
        cov_x.add_(float(s2_ticks) * torch.outer(x2, x2))
        ux2 = u_h @ x2

        bonus_lp, _ty, _er = _compute_curiosity_bonus(x1, x2, a1_phys, state, curiosity_mode)
        lp_peak = max(lp_peak, bonus_lp)
        if a1_log == 0:
            lp_boring_last = bonus_lp
        elif a1_log == 2:
            lp_probe_last = bonus_lp

        h_sum2 = torch.zeros_like(h)
        h_cross2 = torch.zeros_like(params["W_cross"])
        for _ in range(s2_ticks):
            hp = h.clone()
            _acc_cov_h(hp)
            h_sum2.add_(hp)
            h_cross2.add_(hp[idx_cross])
            h.copy_(_recurrent_step_single(params, hp, ux2, v_n2))
        h_dec2 = h.clone()
        _acc_cov_h(h_dec2)

        # Stage-2 key preserves delayed Stage-1 working memory c1 in h_dec2 while isolating baseline in h_ema
        if r1_cnt < 0.5:
            h_ema.copy_(h_dec2)
        else:
            h_ema.mul_(0.82).add_(h_dec2, alpha=0.18)
        kn2 = adaptive_mean_relu_key(h_dec2, h_ema)
        slow_phys2 = w_ah @ h_dec2 + b_a
        fast_phys2 = (f_mat @ kn2) if use_fast else torch.zeros_like(slow_phys2)
        logits_tot2 = slow_phys2 + fast_phys2
        a2_log, a2_phys, probs_phys2 = _sample_action_single(logits_tot2, inv_act, float(draws2[v].item()))

        hit2 = 1.0 if a2_log == int(tgt2_cond[v, a1_log].item()) else 0.0
        ep_hits2 += hit2
        r2_ext = float(shuf_r2[v].item()) if shuf_r2 is not None else (2.0 * hit2 - 1.0)
        r1_ext = float(shuf_r1[v].item()) if shuf_r1 is not None else float(r1_cond[v, a1_log].item())

        slow2_log = slow_phys2[inv_act]
        slow2_act = int(torch.argmax(slow2_log).item())
        r2_slow = r2_ext if (slow2_act == a2_log) else -r2_ext
        ep_slow2_r += r2_slow

        r1_tot = r1_ext + V4_GAMMA_S1 * r2_ext + (V4_LP_BETA * bonus_lp if curiosity_mode != "none" else 0.0)
        if r1_cnt < 0.5:
            r1_base = r1_tot
        adv1 = r1_tot - r1_base
        r1_base = 0.90 * r1_base + 0.10 * r1_tot

        adv2_tot = r2_ext - r2_base
        adv2_slow = r2_slow - slow2_r_base
        r2_base = 0.94 * r2_base + 0.06 * r2_ext
        slow2_r_base = 0.94 * slow2_r_base + 0.06 * r2_slow
        r2_ext_ema = 0.96 * r2_ext_ema + 0.04 * r2_ext
        slow2_r_ema = 0.975 * slow2_r_ema + 0.025 * r2_slow

        slow_p2 = torch.softmax(V4_LOGIT_CAP * torch.tanh((V4_GAIN * slow_phys2) / V4_LOGIT_CAP), dim=-1)
        p_slow_ch2 = float(slow_p2[a2_phys].item())
        s_slow2 = r2_ext * (2.0 * p_slow_ch2 - 1.0)
        u_v = max(0.0, min(1.40, 0.85 - s_slow2))
        if r1_cnt < 0.5:
            shock_ema = u_v
            r1_cnt = 1.0
        else:
            shock_ema = 0.85 * shock_ema + 0.15 * u_v

        if use_meta_plasticity:
            alpha_f_eff = max(0.78, min(0.85, 0.85 - 0.05 * shock_ema))
            eta_f_eff = max(0.30, min(3.20, 0.30 + 4.8 * max(0.0, shock_ema - 0.28)))
        else:
            alpha_f_eff = float(fixed_alpha_f)
            eta_f_eff = float(fixed_eta_f)

        if use_slow:
            if sigma_eff > 1e-4:
                inv_sig = 1.0 / (2.5 * sigma_eff * sigma_eff)
                sc1 = (0.5 * adv2_tot + 0.5 * adv2_slow) * inv_sig
                sc2 = (0.5 * adv2_tot + 0.5 * adv2_slow) * inv_sig
                _acc_reinforce(v_n1, sc1, h_sum1 + h_delay_sum1, x1, s1_ticks)
                g_bh.add_(sc1 * float(delay_ticks) * v_n1)
                g_wcross.add_(sc1 * v_n1.unsqueeze(1) * (h_cross1 + h_delay_cross1))

                _acc_reinforce(v_n2, sc2, h_sum2, x2, s2_ticks)
                g_wcross.add_(sc2 * v_n2.unsqueeze(1) * h_cross2)

            slow_p1 = torch.softmax(V4_LOGIT_CAP * torch.tanh((V4_GAIN * slow_phys1) / V4_LOGIT_CAP), dim=-1)
            m1 = zero_sum_reinforce_motor_grad(adv1, a1_phys, slow_p1)
            g_wah.add_(torch.outer(m1, h_dec1))
            g_ba.add_(m1)

            m2 = zero_sum_softmax_motor_grad(r2_ext, a2_phys, slow_p2)
            g_wah.add_(torch.outer(m2, h_dec2))
            g_ba.add_(m2)

        if use_fast:
            fk2 = f_mat @ kn2
            eff2 = zero_sum_fast_eff_target(r2_ext, a2_phys, probs_phys2)
            f_mat.mul_(alpha_f_eff).add_(torch.outer(eta_f_eff * eff2 - fk2, kn2), alpha=0.85)

            # Fast-to-slow consolidation strictly gated on high extrinsic mastery (immune to curiosity / shuffled / unlearned XOR)
            if use_slow and r2_ext > 0.0 and r2_ext_ema > 0.50 and slow2_r_ema > 0.15:
                fk2_now = f_mat @ kn2
                room = torch.clamp(2.2 - torch.sign(fk2_now) * slow_phys2, min=0.0, max=2.5) / 2.5
                f2s = torch.clamp(fk2_now, min=-2.0, max=2.0) * room
                g_wah.add_(0.75 * torch.outer(f2s, h_dec2))
                g_ba.add_(0.75 * f2s)

    if use_fast:
        f_mat.mul_(0.85)

    scalars[0] = r1_base
    scalars[1] = r2_base
    scalars[2] = slow2_r_base
    scalars[3] = r2_ext_ema
    scalars[4] = slow2_r_ema
    scalars[5] = shock_ema
    scalars[6] = r1_cnt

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
        "ep_hits2": torch.tensor(ep_hits2, device=dev, dtype=torch.float32),
        "ep_slow2_r": torch.tensor(ep_slow2_r, device=dev, dtype=torch.float32),
        "ep_probe": torch.tensor(ep_probe, device=dev, dtype=torch.float32),
        "lp_peak": torch.tensor(lp_peak, device=dev, dtype=torch.float32),
        "lp_boring_last": torch.tensor(lp_boring_last, device=dev, dtype=torch.float32),
        "lp_probe_last": torch.tensor(lp_probe_last, device=dev, dtype=torch.float32),
    }


@torch.no_grad()
def eager_v4_continuous_eval_batch(
    params: dict[str, torch.Tensor],
    *,
    x1_ext: torch.Tensor,
    x2_cond_ext: torch.Tensor,
    tgt2_cond: torch.Tensor,
    is_opp: torch.Tensor,
    gap_ticks: torch.Tensor,
    draws1: torch.Tensor,
    draws2: torch.Tensor,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
    s1_ticks: int = 2,
    delay_ticks: int = 2,
    s2_ticks: int = 2,
    use_meta_plasticity: bool = True,
    fixed_alpha_f: float = FROZEN_FIXED_ALPHA_F,
    fixed_eta_f: float = FROZEN_FIXED_ETA_F,
    use_fast: bool = True,
    ablate: str | None = None,
    ctx_id: torch.Tensor | None = None,
) -> dict[str, float]:
    """Evaluate `params` across `(lives, visits)` continuous-time episodes with causal ablations."""
    if ablate not in (None, "zero_F", "zero_h_delay"):
        raise ValueError(f"Unsupported ablation {ablate!r}")
    dev = params["W_loc"].device
    lives, visits = int(tgt2_cond.shape[0]), int(tgt2_cond.shape[1])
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
    probe_cnt = 0.0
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
        # Free gap ticks per life (masked where g < gap_ticks[v])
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

        slow1 = h @ w_ah.transpose(0, 1) + b_a.unsqueeze(0)
        log1 = slow1[:, inv_act]
        p_log1 = torch.softmax(V4_LOGIT_CAP * torch.tanh((V4_GAIN * log1) / V4_LOGIT_CAP), dim=-1)
        cdf1 = torch.cumsum(p_log1, dim=-1)
        a1_log = (draws1[:, v].unsqueeze(-1) >= cdf1[:, :-1]).sum(dim=-1)
        probe_cnt += float((a1_log == 2).sum().item())

        for _ in range(delay_ticks):
            if ablate == "zero_h_delay":
                h.zero_()
            else:
                h = _batch_step(h, None)
        if ablate == "zero_h_delay":
            h.zero_()

        x2_sel = x2_cond_ext[torch.arange(lives, device=dev), v, a1_log]
        x2_raw = torch.zeros((lives, V4_PORTS), device=dev, dtype=torch.float32)
        x2_raw[:, :V4_P_EXT] = x2_sel
        x2 = x2_raw[:, pp]
        ux2 = x2 @ u_h.transpose(0, 1)
        for _ in range(s2_ticks):
            h = _batch_step(h, ux2)

        if v == 0:
            h_ema = h.clone()
        else:
            h_ema = 0.82 * h_ema + 0.18 * h
        kn2 = adaptive_mean_relu_key(h, h_ema)
        if v >= 4:
            kn_hist.append(kn2[0].clone())
        slow2 = h @ w_ah.transpose(0, 1) + b_a.unsqueeze(0)
        fast2 = torch.einsum("lah,lh->la", f_mat, kn2) if fast_active else torch.zeros_like(slow2)
        log2 = (slow2 + fast2)[:, inv_act]
        p_log2 = torch.softmax(V4_LOGIT_CAP * torch.tanh((V4_GAIN * log2) / V4_LOGIT_CAP), dim=-1)
        cdf2 = torch.cumsum(p_log2, dim=-1)
        a2_log = (draws2[:, v].unsqueeze(-1) >= cdf2[:, :-1]).sum(dim=-1)
        a2_phys = inv_act[a2_log]

        tgt_v = tgt2_cond[torch.arange(lives, device=dev), v, a1_log]
        hit2 = (a2_log == tgt_v).to(torch.float32)
        acc_sum += float(hit2.sum().item())
        opp_m = is_opp[:, v].to(torch.float32)
        opp_hits += float((hit2 * opp_m).sum().item())
        opp_cnt += float(opp_m.sum().item())

        r2 = 2.0 * hit2 - 1.0
        p2_phys = torch.zeros_like(p_log2)
        p2_phys[:, inv_act] = p_log2
        pslow_phys = torch.softmax(V4_LOGIT_CAP * torch.tanh((V4_GAIN * slow2) / V4_LOGIT_CAP), dim=-1)
        p_slow_ch = pslow_phys[torch.arange(lives, device=dev), a2_phys]
        s_slow = r2 * (2.0 * p_slow_ch - 1.0)
        u_v = torch.clamp(0.85 - s_slow, min=0.0, max=1.40)
        shock_ema = u_v if v == 0 else (0.85 * shock_ema + 0.15 * u_v)

        if fast_active:
            if use_meta_plasticity:
                alpha_f = torch.clamp(0.85 - 0.05 * shock_ema, min=0.78, max=0.85).view(lives, 1, 1)
                eta_f = torch.clamp(0.30 + 4.8 * torch.clamp(shock_ema - 0.28, min=0.0), min=0.30, max=3.20).view(lives, 1)
            else:
                alpha_f = torch.full((lives, 1, 1), float(fixed_alpha_f), device=dev)
                eta_f = torch.full((lives, 1), float(fixed_eta_f), device=dev)

            fk2 = torch.einsum("lah,lh->la", f_mat, kn2)
            eff2 = zero_sum_fast_eff_target(r2, a2_phys, p2_phys)
            f_mat = f_mat * alpha_f + 0.85 * (eta_f * eff2 - fk2).unsqueeze(-1) * kn2.unsqueeze(-2)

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
        "probe_rate": probe_cnt / denom,
        "cos_kn": cos_kn,
    }


def _evaluate_v4_b1(
    world: ContinuousLifeWorld,
    params: dict[str, torch.Tensor],
    *,
    runner: Any | None,
    use_fast: bool,
    use_meta_plasticity: bool,
    fixed_alpha_f: float,
    fixed_eta_f: float,
    eval_rng: torch.Generator,
    n_eps: int = 64,
    visits: int = V4_B1_BLOCK_VISITS,
) -> dict[str, float]:
    def _eval_one(era_id: int, ablate: str | None) -> dict[str, float]:
        ep = world.sample_episodes(era_id, n_eps, visits, eval_rng, life_pi=None, shuffled=False)
        if runner is not None:
            return runner.eval_batch(
                params,
                x1_ext=ep["x1_ext"],
                x2_cond_ext=ep["x2_cond_ext"],
                tgt2_cond=ep["tgt2_cond"],
                is_opp=ep["is_opp"],
                gap_ticks=ep["gap_ticks"],
                draws1=ep["draws1"],
                draws2=ep["draws2"],
                port_perm=world.port_perm,
                action_perm=world.action_perm,
                s1_ticks=world.s1_ticks,
                delay_ticks=world.delay_ticks,
                s2_ticks=world.s2_ticks,
                use_meta_plasticity=use_meta_plasticity,
                fixed_alpha_f=fixed_alpha_f,
                fixed_eta_f=fixed_eta_f,
                use_fast=use_fast,
                ablate=ablate,
                ctx_id=ep["c2"],
            )
        return eager_v4_continuous_eval_batch(
            params,
            x1_ext=ep["x1_ext"],
            x2_cond_ext=ep["x2_cond_ext"],
            tgt2_cond=ep["tgt2_cond"],
            is_opp=ep["is_opp"],
            gap_ticks=ep["gap_ticks"],
            draws1=ep["draws1"],
            draws2=ep["draws2"],
            port_perm=world.port_perm,
            action_perm=world.action_perm,
            s1_ticks=world.s1_ticks,
            delay_ticks=world.delay_ticks,
            s2_ticks=world.s2_ticks,
            use_meta_plasticity=use_meta_plasticity,
            fixed_alpha_f=fixed_alpha_f,
            fixed_eta_f=fixed_eta_f,
            use_fast=use_fast,
            ablate=ablate,
            ctx_id=ep["c2"],
        )

    r_norm = [_eval_one(eid, None) for eid in range(5)]
    r_zf = [_eval_one(eid, "zero_F") for eid in range(5)]
    e3_zhd = _eval_one(3, "zero_h_delay")
    later_probe = sum(r_norm[i]["probe_rate"] for i in range(1, 5)) / 4.0
    ret_all5 = sum(r["acc"] for r in r_norm) / 5.0
    return {
        "ret_all5_mean": round(ret_all5, 4),
        "ret_e0_solve": round(r_norm[0]["acc"], 4),
        "zF_e0_solve": round(r_zf[0]["acc"], 4),
        "probe_e0_rate": round(r_norm[0]["probe_rate"], 4),
        "probe_later_rate": round(later_probe, 4),
        "ret_e1_sem": round(r_norm[1]["acc"], 4),
        "ret_e2_dyn": round(r_norm[2]["acc"], 4),
        "opp_e2_dyn": round(r_norm[2]["opp_acc"], 4),
        "ret_e3_xor": round(r_norm[3]["acc"], 4),
        "ret_e4_conflict": round(r_norm[4]["acc"], 4),
        "zF_e2_dyn": round(r_zf[2]["acc"], 4),
        "zF_e3_xor": round(r_zf[3]["acc"], 4),
        "zhd_e3_xor": round(e3_zhd["acc"], 4),
        "zF_e1_sem": round(r_zf[1]["acc"], 4),
        "cos_kn_e2": round(r_norm[2]["cos_kn"], 4),
    }


def run_v4_b1_single_life(
    *,
    arm: str = "v4_b1_temporal_lp",
    seed: int = 4101,
    variant: str = "standard",
    era_blocks: tuple[int, ...] = V4_B1_ERA_BLOCKS,
    block_visits: int = V4_B1_BLOCK_VISITS,
    curiosity_mode: str = "temporal_lp",
    use_meta_plasticity: bool = True,
    fixed_alpha_f: float = FROZEN_FIXED_ALPHA_F,
    fixed_eta_f: float = FROZEN_FIXED_ETA_F,
    use_orth: bool = True,
    use_fast: bool = True,
    use_slow: bool = True,
    permute_ports: bool = False,
    permute_actions: bool = False,
    shuffled_reward: bool = False,
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Run one unbroken `K=1` continuous-time 5-era life for Wave B1."""
    dev = torch.device(
        "cuda"
        if (device_choice == "auto" and torch.cuda.is_available())
        else ("cpu" if device_choice == "auto" else device_choice)
    )
    runner = None
    if backend in ("auto", "fused") and dev.type == "cuda":
        try:
            from .self_evolving_v4_cuda import FusedV4ContinuousRunner, cuda_v4_continuous_available

            if cuda_v4_continuous_available(dev):
                runner = FusedV4ContinuousRunner(dev)
        except Exception:
            runner = None
    if backend == "fused" and runner is None:
        raise RuntimeError("Fused CUDA V4 backend requested but unavailable")

    world = ContinuousLifeWorld(
        variant=variant,
        seed=7000 + int(seed),
        permute_ports=permute_ports,
        permute_actions=permute_actions,
        device=dev,
    )
    params = init_v4_organism(int(seed), device=dev)
    state = init_v4_continuous_state(device=dev)
    m_buf, v_buf = init_v4_adam_state(device=dev)
    adam_t = 0

    rng_dev = dev if dev.type == "cuda" else torch.device("cpu")
    life_rng = torch.Generator(device=rng_dev).manual_seed(11000 + int(seed))
    eval_rng = torch.Generator(device=rng_dev).manual_seed(81000 + int(seed))
    life_pi = torch.randint(0, 2, (1,), device=rng_dev, generator=life_rng, dtype=torch.long)

    cov_x = torch.zeros((V4_PORTS, V4_PORTS), device=dev, dtype=torch.float32)
    cov_h = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)
    projectors = compute_v4_orth_projectors(cov_x, cov_h, params["idx_cross"])

    lp_probe_peak = 0.0
    lp_boring_end = 0.0
    post_era0_cov = (0.0, 0.0)
    visits_executed = 0
    era_end: dict[int, float] = {}
    t0 = time.perf_counter()

    for era_id, n_blk in enumerate(era_blocks):
        era_acc = []
        for _ in range(int(n_blk)):
            ep = world.sample_episodes(era_id, 1, block_visits, life_rng, life_pi=life_pi, shuffled=shuffled_reward)
            slow2_r_ema = float(state["scalars"][4].item())
            sigma_eff = 0.20 * max(0.0, min(1.0, 1.0 - max(0.0, slow2_r_ema) / 0.72)) if use_slow else 0.0
            xi1 = (
                torch.randn((block_visits, V4_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32).to(dev)
                * sigma_eff
            )
            xi2 = (
                torch.randn((block_visits, V4_H_DIM), device=rng_dev, generator=life_rng, dtype=torch.float32).to(dev)
                * sigma_eff
            )
            kwargs = {
                "x1_ext": ep["x1_ext"][0],
                "x2_cond_ext": ep["x2_cond_ext"][0],
                "r1_cond": ep["r1_cond"][0],
                "tgt2_cond": ep["tgt2_cond"][0],
                "gap_ticks": ep["gap_ticks"][0],
                "draws1": ep["draws1"][0],
                "draws2": ep["draws2"][0],
                "shuf_r1": ep["shuf_r1"][0] if ep["shuf_r1"] is not None else None,
                "shuf_r2": ep["shuf_r2"][0] if ep["shuf_r2"] is not None else None,
                "xi1": xi1,
                "xi2": xi2,
                "port_perm": world.port_perm,
                "action_perm": world.action_perm,
                "s1_ticks": world.s1_ticks,
                "delay_ticks": world.delay_ticks,
                "s2_ticks": world.s2_ticks,
                "sigma_eff": sigma_eff,
                "curiosity_mode": curiosity_mode,
                "use_meta_plasticity": use_meta_plasticity,
                "fixed_alpha_f": fixed_alpha_f,
                "fixed_eta_f": fixed_eta_f,
                "use_slow": use_slow,
                "use_fast": use_fast,
            }
            res = (
                runner.train_block(params, state, **kwargs)
                if runner is not None
                else eager_v4_continuous_train_block(params, state, **kwargs)
            )
            visits_executed += block_visits
            era_acc.append(float(res["ep_hits2"].item()) / float(block_visits))
            lp_probe_peak = max(lp_probe_peak, float(res["lp_peak"].item()))
            if era_id == 0:
                lp_boring_end = float(res["lp_boring_last"].item())

            if use_slow:
                adam_t += 1
                apply_v4_orth_adam_step(res, params, m_buf, v_buf, projectors, adam_t=adam_t, use_orth=use_orth)

            slow2_r_ema = float(state["scalars"][4].item())
            ep_slow2 = float(res["ep_slow2_r"].item()) / float(block_visits)
            if use_orth and slow2_r_ema > 0.60 and ep_slow2 > 0.55:
                avg_ticks = float(ep["gap_ticks"][0].float().sum().item() + block_visits * (world.s1_ticks + world.delay_ticks + world.s2_ticks))
                cov_x = _cap_sym_eigs(cov_x + 0.03 * (res["cov_x"] / float(block_visits * (world.s1_ticks + world.s2_ticks))), 3.0)
                cov_h = _cap_sym_eigs(cov_h + 0.015 * (res["cov_h"] / max(1.0, avg_ticks)), 4.0)
                projectors = compute_v4_orth_projectors(cov_x, cov_h, params["idx_cross"])

        era_end[era_id] = round(float(np.mean(era_acc[-min(4, len(era_acc)) :])), 4)
        if era_id == 0:
            post_era0_cov = (
                round(float(torch.trace(cov_x).item()), 4),
                round(float(torch.trace(cov_h).item()), 4),
            )

    ev = _evaluate_v4_b1(
        world,
        params,
        runner=runner,
        use_fast=use_fast,
        use_meta_plasticity=use_meta_plasticity,
        fixed_alpha_f=fixed_alpha_f,
        fixed_eta_f=fixed_eta_f,
        eval_rng=eval_rng,
        n_eps=64,
        visits=block_visits,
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
        "lp_probe_peak": round(lp_probe_peak, 4),
        "lp_boring_end": round(lp_boring_end, 4),
        "post_era0_cov": post_era0_cov,
        "post_life_cov": (round(float(torch.trace(cov_x).item()), 4), round(float(torch.trace(cov_h).item()), 4)),
        "max_b_a_abs": round(float(params["b_a"].abs().max().item()), 4),
        "era_end": era_end,
        **ev,
    }


def run_v4_b1_arm(
    arm: str,
    seed: int,
    *,
    variant: str = "standard",
    device_choice: str = "auto",
    backend: str = "auto",
) -> dict[str, Any]:
    """Dispatch one arm name in `V4_B1_ARMS`."""
    if arm not in V4_B1_ARMS:
        raise ValueError(f"Unknown V4 B1 arm {arm!r}")
    cfg: dict[str, Any] = {
        "arm": arm,
        "seed": int(seed),
        "variant": variant,
        "device_choice": device_choice,
        "backend": backend,
        "curiosity_mode": "temporal_lp",
        "use_meta_plasticity": True,
        "use_orth": True,
        "permute_ports": False,
        "permute_actions": False,
        "shuffled_reward": False,
    }
    if arm == "v4_b1_pred_gain":
        cfg["curiosity_mode"] = "pred_gain"
    elif arm == "v4_b1_var_curiosity":
        cfg["curiosity_mode"] = "var_curiosity"
    elif arm == "v4_b1_no_curiosity":
        cfg["curiosity_mode"] = "none"
    elif arm == "v4_b1_fixed_plasticity":
        cfg["use_meta_plasticity"] = False
    elif arm == "v4_b1_no_orth":
        cfg["use_orth"] = False
    elif arm == "v4_b1_dual_perm":
        cfg["permute_ports"] = True
        cfg["permute_actions"] = True
    elif arm == "v4_b1_shuffled_reward":
        cfg["shuffled_reward"] = True
    return run_v4_b1_single_life(**cfg)


def summarize_v4_b1_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize Wave B1 runs with 95% Student-t CIs and exact sign-permutation tests vs `v4_b1_temporal_lp`."""
    stats = compute_ci95_and_paired_stats(runs, baseline_arm="v4_b1_temporal_lp", fields=V4_B1_METRICS)
    summary: dict[str, Any] = {}
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(str(r["arm"]), []).append(r)
    for arm, rows in by_arm.items():
        summary[arm] = {
            "n": len(rows),
            "param_count": rows[0]["param_count"],
            "visits_mean": round(float(np.mean([r["visits_executed"] for r in rows])), 1),
            **{f: round(float(np.mean([r[f] for r in rows])), 4) for f in V4_B1_METRICS},
        }
    return {"summary": summary, **stats}


def _run_dev_tune(seeds: tuple[int, ...] = (4001, 4002), device_choice: str = "auto") -> dict[str, Any]:
    """Grid-search fixed `(alpha_f, eta_f)` on `standard` dev seeds before freezing for `v4_b1_fixed_plasticity`."""
    grid = [(af, ef) for af in (0.70, 0.80, 0.88) for ef in (1.2, 2.0, 2.8)]
    results = []
    for af, ef in grid:
        rows = [
            run_v4_b1_single_life(
                arm="v4_b1_fixed_plasticity",
                seed=s,
                variant="standard",
                use_meta_plasticity=False,
                fixed_alpha_f=af,
                fixed_eta_f=ef,
                device_choice=device_choice,
            )
            for s in seeds
        ]
        score = float(np.mean([0.5 * r["ret_all5_mean"] + 0.5 * r["opp_e2_dyn"] for r in rows]))
        results.append({
            "alpha_f": af,
            "eta_f": ef,
            "score": round(score, 4),
            "ret_all5_mean": round(float(np.mean([r["ret_all5_mean"] for r in rows])), 4),
            "opp_e2_dyn": round(float(np.mean([r["opp_e2_dyn"] for r in rows])), 4),
            "ret_e2_dyn": round(float(np.mean([r["ret_e2_dyn"] for r in rows])), 4),
            "ret_e3_xor": round(float(np.mean([r["ret_e3_xor"] for r in rows])), 4),
        })
    results.sort(key=lambda d: d["score"], reverse=True)
    return {"best": results[0], "grid": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave B1 V4 continuous-time single-life benchmark.")
    parser.add_argument("--mode", choices=("dev-check", "dev-tune", "run-suite"), default="dev-check")
    parser.add_argument("--variant", choices=("standard", "holdout"), default="standard")
    parser.add_argument("--seeds", type=str, default="4001,4002")
    parser.add_argument("--arms", type=str, default=",".join(V4_B1_ARMS))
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
    runs = [run_v4_b1_arm(arm, seed, variant=args.variant, device_choice=args.device, backend=args.backend) for arm in arms for seed in seeds]
    payload = {"variant": args.variant, **summarize_v4_b1_runs(runs), "runs": runs}
    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"summary": payload["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
