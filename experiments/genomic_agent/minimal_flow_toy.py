"""Zero-Patch 3-Equation Conserved Spatial Flow + Multi-Nuclei + Field-Driven Plasticity Toy Verification.

Tests the exact stripped-down 3-equation physics without legacy patches (`rho_0`, `gamma_inh`,
`W_CAP` hard clip, `h_ema`, `sigma_0 * eps`, `K_TARGET`, artificial boundary pumps, or trial
clock resets):
  1. Single coordinate-free spatial geometry `[0, 1]_x x S^1` (2D) or `[0, 1]_x x T^2` (3D)
     with dual symmetric Gaussian kernels `K_syn` (`l_syn`) and `K_fl` (`l_field > l_syn`)
     interpolated smoothly from `G = 3` symmetrically initialized spatial Gaussian nuclei +
     background `g = 0` (`mu_g`, `sigma_g`, `w_mix_g`, and 8 physics params
     `(lam_u, lam_e, nu, eta_w, eta_rho, l_syn, l_field, w_scale)` plus global `z_init_std`).
  2. Eq 1 (Flow-Driven Unified PosTanh Forward, zero motor privilege):
       alpha_{j->i} = 1 + v_hat_i . u_{j->i}  (or 1.0 when use_fluid=False)
       W_{ij} = w_scale_i * tanh(z_{ij})
       u_i(t) = (1 - lam_u_i) u_i(t-1) + lam_u_i * rho_i * sum_j K_syn_hat[i,j] alpha_{j->i} W_{ij} h_j(t-1)
       h_i(t) = max(0, tanh(u_i(t)))
  3. Eq 2 (Conserved Spatial Flow Field with repulsive pressure, exact positivity & sum rho == N_tis):
       f_i = h_i(t) * sum_j K_syn_hat[i,j] * alpha_{j->i} * |W_{ij}| * h_j(t-1) * u_{j->i}
       v_i(t) = (1 - nu_i) * sum_k K_fl_tilde[i,k] v_k(t-1) + f_i - grad_l(log rho_i)
         where -grad_l(log rho_i) = sum_k K_fl_tilde[i,k] * (log rho_i - log rho_k) * u_{i->k}
       gate_i = -max(0, -tanh(u_i)) if dam_only else tanh(u_i)
       P_{j->i} = softmax_i(log K_fl[j,i] + v_hat_j(t) . u_{j->i} + gate_i)
       rho_adv[i] = sum_j P_{j->i} rho_j(t-1)
       m_i(t) = (1 - lam_e_i) m_i(t-1) + lam_e_i h_i(t)
       On delayed global reward r(t) != 0: delta = r(t) - r_bar; rho(t) = N_tis * softmax(log rho_adv + eta_rho * delta * m)
  4. Eq 3 (Field-Driven Local Tide / Spatial Gradient Plasticity):
       UseFluid: dlog_rho = log rho - log rho_adv; g_field = dlog_rho - sum_k K_fl_tilde[i,k] * dlog_rho_k
       NoFluid (l_field -> inf, rho == 1 limit): raw_lr = eta_rho * delta * m; g_field = raw_lr - mean(raw_lr)
       q_{ij}(t) = alpha_{j->i} * src_prev[j]
       c_{ij}(t) = (1 - lam_e_i) c_{ij}(t-1) + lam_e_i q_{ij}(t)
       e_{ij}(t) = (1 - lam_e_i) e_{ij}(t-1) + lam_e_i c_{ij}(t)
       On delayed global reward r(t) != 0: z_{ij}(t) = z_{ij}(t-1) + eta_w_i * g_field_i * e_{ij}(t)
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from experiments.continual_benchmark.stats import holm_bonferroni_adjust
from experiments.genomic_agent.minimal_ablation_study import (
    _paired_comparison,
    _save_json_atomic,
    _summarize_vector,
)
from experiments.genomic_agent.minimal_cuda_kernel import get_minimal_nvrtc_backend
from experiments.genomic_agent.spatial_local_kernel import _broadcast_vec

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "minimal-flow-toy"
DEFAULT_OUT_PATH = DATA_DIR / "minimal_flow_toy_results.json"

DEV_TOY_SEEDS: tuple[int, ...] = (101, 102, 103, 104)
EVAL_TOY_SEEDS: tuple[int, ...] = tuple(range(201, 213))

PORT_DIM: int = 4
ACTION_DIM: int = 4
N_MID: int = 48
N_TIS: int = N_MID + ACTION_DIM  # 52
N_SRC: int = PORT_DIM + N_TIS    # 56
N_NUCLEI: int = 3

TRIALS_PER_ERA: int = 150
N_ERAS: int = 3
D_TRIAL: int = 6
N_TRIALS_TOTAL: int = TRIALS_PER_ERA * N_ERAS  # 450
T_TOTAL: int = N_TRIALS_TOTAL * D_TRIAL        # 2700
BPTT_BOOT_TRIALS: int = 40

DEFAULT_INIT_POP: int = 64
DEFAULT_POP_PAIRS: int = 16  # (1 + 2*16) * 2 birth_reps * 4 dev_worlds = 264
DEFAULT_BIRTH_REPS: int = 2
DEFAULT_EVO_GENS: int = 40
DEFAULT_EVAL_REPS: int = 2

_ALL_PERMS_4: tuple[tuple[int, int, int, int], ...] = tuple(itertools.permutations(range(4)))
DEV_PERMS_4: tuple[tuple[int, int, int, int], ...] = tuple(
    p for p in _ALL_PERMS_4 if sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j]) % 2 == 0
)
EVAL_PERMS_4: tuple[tuple[int, int, int, int], ...] = tuple(
    p for p in _ALL_PERMS_4 if sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j]) % 2 == 1
)


@dataclass(frozen=True)
class ToyArmSpec:
    name: str
    space_dim: int
    n_nuclei: int
    use_fluid: bool
    dam_only: bool = False
    bptt_boot: bool = False
    base_arm: str | None = None

    @property
    def dim(self) -> int:
        # 1 global z_init_std + 8 bg physics + n_nuclei * (space_dim mu + 1 sigma + 1 mix + 8 physics)
        return 1 + 8 + self.n_nuclei * (self.space_dim + 10)


ARMS: tuple[ToyArmSpec, ...] = (
    ToyArmSpec("MultiNuclei_3D_Fluid_Full", space_dim=3, n_nuclei=N_NUCLEI, use_fluid=True, dam_only=False, bptt_boot=False),
    ToyArmSpec("MultiNuclei_3D_Fluid_Dam", space_dim=3, n_nuclei=N_NUCLEI, use_fluid=True, dam_only=True, bptt_boot=False),
    ToyArmSpec("MultiNuclei_2D_Fluid_Dam", space_dim=2, n_nuclei=N_NUCLEI, use_fluid=True, dam_only=True, bptt_boot=False),
    ToyArmSpec("Uniform_3D_Fluid_Dam", space_dim=3, n_nuclei=0, use_fluid=True, dam_only=True, bptt_boot=False),
    ToyArmSpec("MultiNuclei_3D_NoFluid", space_dim=3, n_nuclei=N_NUCLEI, use_fluid=False, dam_only=False, bptt_boot=False),
    ToyArmSpec(
        "MultiNuclei_3D_Fluid_Full_BPTTBoot",
        space_dim=3,
        n_nuclei=N_NUCLEI,
        use_fluid=True,
        dam_only=False,
        bptt_boot=True,
        base_arm="MultiNuclei_3D_Fluid_Full",
    ),
    ToyArmSpec(
        "MultiNuclei_3D_Fluid_Dam_BPTTBoot",
        space_dim=3,
        n_nuclei=N_NUCLEI,
        use_fluid=True,
        dam_only=True,
        bptt_boot=True,
        base_arm="MultiNuclei_3D_Fluid_Dam",
    ),
    ToyArmSpec(
        "Uniform_3D_Fluid_Dam_BPTTBoot",
        space_dim=3,
        n_nuclei=0,
        use_fluid=True,
        dam_only=True,
        bptt_boot=True,
        base_arm="Uniform_3D_Fluid_Dam",
    ),
    ToyArmSpec(
        "MultiNuclei_3D_NoFluid_BPTTBoot",
        space_dim=3,
        n_nuclei=N_NUCLEI,
        use_fluid=False,
        dam_only=False,
        bptt_boot=True,
        base_arm="MultiNuclei_3D_NoFluid",
    ),
)
ARM_BY_NAME: dict[str, ToyArmSpec] = {a.name: a for a in ARMS}
EVOLVED_ARMS: tuple[ToyArmSpec, ...] = tuple(a for a in ARMS if not a.bptt_boot)
BOOT_ARMS: tuple[ToyArmSpec, ...] = tuple(a for a in ARMS if a.bptt_boot)

PAIRED_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("MultiNuclei_3D_Fluid_Full", "MultiNuclei_3D_NoFluid"),
    ("MultiNuclei_3D_Fluid_Dam", "MultiNuclei_3D_NoFluid"),
    ("MultiNuclei_3D_Fluid_Dam", "MultiNuclei_3D_Fluid_Full"),
    ("MultiNuclei_3D_Fluid_Dam", "Uniform_3D_Fluid_Dam"),
    ("MultiNuclei_3D_Fluid_Dam", "MultiNuclei_2D_Fluid_Dam"),
    ("MultiNuclei_3D_Fluid_Full_BPTTBoot", "MultiNuclei_3D_Fluid_Full"),
    ("MultiNuclei_3D_Fluid_Dam_BPTTBoot", "MultiNuclei_3D_Fluid_Dam"),
    ("MultiNuclei_3D_Fluid_Dam_BPTTBoot", "Uniform_3D_Fluid_Dam_BPTTBoot"),
    ("MultiNuclei_3D_Fluid_Dam_BPTTBoot", "MultiNuclei_3D_NoFluid_BPTTBoot"),
    ("MultiNuclei_3D_Fluid_Dam_BPTTBoot", "MultiNuclei_3D_Fluid_Full_BPTTBoot"),
)


def _logit(p: float) -> float:
    pc = min(0.9999, max(0.0001, float(p)))
    return math.log(pc / (1.0 - pc))


def _sorted_sum_last(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] == 0:
        return torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
    vals = torch.sort(x, dim=-1).values
    acc = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
    for idx in range(int(vals.shape[-1])):
        acc = acc + vals[..., idx]
    return acc


def _wrap_diff(pos_to: torch.Tensor, pos_from: torch.Tensor) -> torch.Tensor:
    d = pos_to - pos_from
    trans = d[..., 1:]
    trans = trans - torch.round(trans)
    return torch.cat([d[..., :1], trans], dim=-1)


def _reflect_x(x: torch.Tensor) -> torch.Tensor:
    rem = torch.remainder(x, 2.0)
    return torch.where(rem > 1.0, 2.0 - rem, rem)


# =============================================================================
# 1. DelayedVetoRevisitWorld (Explicit Positive + Veto Logic & Delayed Reward)
# =============================================================================

class DelayedVetoRevisitWorld:
    """3-era revisit task with explicit inhibitory veto cue and 1-tick delayed global reward.

    Canonical ports `[A, B, I_veto, Distractor]` (randomly permuted per world):
      - `type 0 (Pos_A)`:  `[1, 0, 0, Bern(0.5)]` -> `pi[0]`
      - `type 1 (Veto_A)`: `[1, 0, 1, Bern(0.5)]` -> `pi[1]`  (`I=1` must veto `A`'s default `pi[0]`)
      - `type 2 (Pos_B)`:  `[0, 1, 0, Bern(0.5)]` -> `pi[2]`
      - `type 3 (Veto_B)`: `[0, 1, 1, Bern(0.5)]` -> `pi[3]`  (`I=1` must veto `B`'s default `pi[2]`)

    Continuous 6-tick trial schedule (`D_TRIAL = 6`):
      - tau = 0, 1: sensory stimulus ON (`r_t = 0.0`)
      - tau = 2, 3: propagation / delay (`x_t = 0`, `r_t = 0.0`)
      - tau = 4:    action readout `argmax_m u_M(t)` (`x_t = 0`, world latches pending reward)
      - tau = 5:    delayed global scalar reward `r_t in {+1, -1}` (`x_t = 0`)
    """

    def __init__(
        self,
        world_seeds: list[int] | tuple[int, ...] | int,
        *,
        split: str,
        device: torch.device | str = "cpu",
        randomize_layout_per_seed: bool = True,
    ) -> None:
        seeds = [int(world_seeds)] if isinstance(world_seeds, int) else [int(s) for s in world_seeds]
        if split not in ("dev", "eval"):
            raise ValueError(f"Unknown split {split!r}")
        for s in seeds:
            if split == "dev" and s in EVAL_TOY_SEEDS:
                raise ValueError(f"Seed {s} is reserved for held-out EVAL_TOY_SEEDS")
        self.seeds = tuple(seeds)
        self.split = split
        self.b_unit = len(seeds)
        self.device = torch.device(device)

        self.port_dim = PORT_DIM
        self.action_dim = ACTION_DIM
        self.n_eras = N_ERAS
        self.trials_per_era = TRIALS_PER_ERA
        self.d_trial = D_TRIAL
        self.n_trials = N_TRIALS_TOTAL
        self.total_ticks = T_TOTAL
        self.era_trial_bounds = (0, TRIALS_PER_ERA, 2 * TRIALS_PER_ERA, 3 * TRIALS_PER_ERA)

        self.port_perm = torch.arange(PORT_DIM, dtype=torch.long, device=self.device)[None, :].expand(self.b_unit, -1).clone()
        self.action_perm = torch.arange(ACTION_DIM, dtype=torch.long, device=self.device)[None, :].expand(self.b_unit, -1).clone()
        if randomize_layout_per_seed:
            for w_idx, s in enumerate(seeds):
                g_l = torch.Generator(device="cpu").manual_seed(int(s) * 9781 + 73)
                self.port_perm[w_idx] = torch.randperm(PORT_DIM, generator=g_l).to(self.device)
                self.action_perm[w_idx] = torch.randperm(ACTION_DIM, generator=g_l).to(self.device)

        self._trial_types_cpu = torch.zeros((self.n_trials, self.b_unit), dtype=torch.long)
        self._canon_cue_cpu = torch.zeros((self.n_trials, self.b_unit, PORT_DIM), dtype=torch.float32)
        self._canon_tgt_cpu = torch.zeros((self.n_trials, self.b_unit), dtype=torch.long)

        for w_idx, s in enumerate(seeds):
            rng = random.Random(int(s) * 31337 + (41 if split == "dev" else 89))
            r0 = DEV_PERMS_4[rng.randrange(len(DEV_PERMS_4))]
            pool1 = DEV_PERMS_4 if split == "dev" else EVAL_PERMS_4
            cands1 = [p for p in pool1 if all(a != b for a, b in zip(p, r0))]
            r1 = cands1[rng.randrange(len(cands1))]
            rules = (r0, r1, r0)

            for e_idx in range(N_ERAS):
                t_seq = [0, 1, 2, 3] * (TRIALS_PER_ERA // 4)
                rem = TRIALS_PER_ERA - len(t_seq)
                if rem == 2:
                    t_seq.extend([0, 1] if (e_idx + s) % 2 == 0 else [2, 3])
                elif rem > 0:
                    t_seq.extend(list(range(rem)))
                rng.shuffle(t_seq)

                for local_k, t_cls in enumerate(t_seq):
                    k = e_idx * TRIALS_PER_ERA + local_k
                    self._trial_types_cpu[k, w_idx] = t_cls
                    self._canon_tgt_cpu[k, w_idx] = rules[e_idx][t_cls]
                    cue = [0.0, 0.0, 0.0, float(rng.randint(0, 1))]
                    if t_cls in (0, 1):
                        cue[0] = 1.0
                    else:
                        cue[1] = 1.0
                    if t_cls in (1, 3):
                        cue[2] = 1.0
                    self._canon_cue_cpu[k, w_idx] = torch.tensor(cue, dtype=torch.float32)

        self._rebuild_tick_streams()

    def _rebuild_tick_streams(self) -> None:
        obs_ticks = torch.zeros((self.total_ticks, self.b_unit, PORT_DIM), dtype=torch.float32, device=self.device)
        eval_mask = torch.zeros((self.total_ticks, self.b_unit), dtype=torch.uint8, device=self.device)
        rew_mask = torch.zeros((self.total_ticks, self.b_unit), dtype=torch.uint8, device=self.device)
        tgt_ticks = torch.zeros((self.total_ticks, self.b_unit), dtype=torch.int32, device=self.device)
        type_ticks = torch.zeros((self.total_ticks, self.b_unit), dtype=torch.int32, device=self.device)

        canon_dev = self._canon_cue_cpu.to(self.device)  # (K, W, P)
        canon_tgt_dev = self._canon_tgt_cpu.to(self.device)  # (K, W)
        types_dev = self._trial_types_cpu.to(self.device).to(torch.int32)

        pp_exp = self.port_perm[None, :, :].expand(self.n_trials, self.b_unit, PORT_DIM)
        phys_cue = torch.gather(canon_dev, 2, pp_exp)  # (K, W, P)

        # Physical target action index m where action_perm[w, m] == canon_tgt
        phys_tgt = torch.zeros((self.n_trials, self.b_unit), dtype=torch.int32, device=self.device)
        for w_idx in range(self.b_unit):
            inv_ap = torch.argsort(self.action_perm[w_idx]).to(torch.int32)
            phys_tgt[:, w_idx] = inv_ap[canon_tgt_dev[:, w_idx]]

        for tau in (0, 1):
            obs_ticks[tau :: D_TRIAL] = phys_cue
        eval_mask[4 :: D_TRIAL] = 1
        rew_mask[5 :: D_TRIAL] = 1
        tgt_ticks[4 :: D_TRIAL] = phys_tgt
        type_ticks[4 :: D_TRIAL] = types_dev

        self.obs_unit = obs_ticks.contiguous()
        self.eval_mask_unit = eval_mask.contiguous()
        self.rew_mask_unit = rew_mask.contiguous()
        self.tgt_unit = tgt_ticks.contiguous()
        self.type_unit = type_ticks.contiguous()

    def clone_with_permutations(
        self,
        *,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
    ) -> "DelayedVetoRevisitWorld":
        cloned = DelayedVetoRevisitWorld(
            self.seeds, split=self.split, device=self.device, randomize_layout_per_seed=False
        )
        cloned._trial_types_cpu = self._trial_types_cpu.clone()
        cloned._canon_cue_cpu = self._canon_cue_cpu.clone()
        cloned._canon_tgt_cpu = self._canon_tgt_cpu.clone()
        cloned.port_perm = self.port_perm.clone()
        cloned.action_perm = self.action_perm.clone()
        if port_perm is not None:
            pp = port_perm.to(device=self.device, dtype=torch.long)
            cloned.port_perm = cloned.port_perm[:, pp] if pp.ndim == 1 else torch.gather(cloned.port_perm, 1, pp)
        if action_perm is not None:
            ap = action_perm.to(device=self.device, dtype=torch.long)
            cloned.action_perm = cloned.action_perm[:, ap] if ap.ndim == 1 else torch.gather(cloned.action_perm, 1, ap)
        cloned._rebuild_tick_streams()
        return cloned

    def compute_metrics(
        self,
        *,
        rec_hit: torch.Tensor,
        k_start_trial: int = 0,
    ) -> list[dict[str, float]]:
        """Compute overall, era, revisit, and Pos-vs-Veto metrics per org."""
        hits_all = rec_hit[4 :: D_TRIAL].detach().cpu().numpy().astype(np.float64)  # (450, B)
        types_all = self._trial_types_cpu.numpy()  # (450, b_unit)
        n_tr, b_sz = hits_all.shape
        out: list[dict[str, float]] = []
        _, b1, b2, b3 = self.era_trial_bounds
        for b in range(b_sz):
            w_idx = b % self.b_unit
            hb = hits_all[:, b]
            tb = types_all[:, w_idx]
            sl_post = slice(k_start_trial, n_tr)
            pos_mask = (tb == 0) | (tb == 2)
            veto_mask = (tb == 1) | (tb == 3)

            def _mean_sl(arr: np.ndarray) -> float:
                return float(np.mean(arr)) if arr.size > 0 else float("nan")

            e0_late = hb[max(b1 - 50, k_start_trial) : b1]
            e1_late = hb[b2 - 50 : b2]
            e2_late = hb[b3 - 50 : b3]
            rev_slice = hb[b2:]
            out.append(
                {
                    "overall_acc": _mean_sl(hb[sl_post]),
                    "era0_late_acc": _mean_sl(e0_late),
                    "era1_late_acc": _mean_sl(e1_late),
                    "era2_late_acc": _mean_sl(e2_late),
                    "rev4": _mean_sl(rev_slice[:4]),
                    "rev8": _mean_sl(rev_slice[:8]),
                    "pos_acc_all": _mean_sl(hb[sl_post][pos_mask[sl_post]]),
                    "veto_acc_all": _mean_sl(hb[sl_post][veto_mask[sl_post]]),
                    "pos_acc_e0_late": _mean_sl(hb[b1 - 50 : b1][pos_mask[b1 - 50 : b1]]),
                    "veto_acc_e0_late": _mean_sl(hb[b1 - 50 : b1][veto_mask[b1 - 50 : b1]]),
                    "pos_acc_e1_late": _mean_sl(hb[b2 - 50 : b2][pos_mask[b2 - 50 : b2]]),
                    "veto_acc_e1_late": _mean_sl(hb[b2 - 50 : b2][veto_mask[b2 - 50 : b2]]),
                    "pos_acc_e2_late": _mean_sl(hb[b3 - 50 : b3][pos_mask[b3 - 50 : b3]]),
                    "veto_acc_e2_late": _mean_sl(hb[b3 - 50 : b3][veto_mask[b3 - 50 : b3]]),
                }
            )
        return out


class _ToyWorldRegistry:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._cache: dict[str, DelayedVetoRevisitWorld] = {}

    def get(self, split: str) -> DelayedVetoRevisitWorld:
        if split not in self._cache:
            seeds = DEV_TOY_SEEDS if split == "dev" else EVAL_TOY_SEEDS
            self._cache[split] = DelayedVetoRevisitWorld(seeds, split=split, device=self.device)
        return self._cache[split]


# =============================================================================
# 2. Multi-Nuclei + Background Genome Decoding & Symmetric Dual Kernels
# =============================================================================

def _decode_8_block(raw_8: torch.Tensor) -> dict[str, torch.Tensor]:
    l_syn = 0.08 + 0.22 * torch.sigmoid(raw_8[..., 5])
    l_field = l_syn + 0.02 + 0.38 * torch.sigmoid(raw_8[..., 6])
    return {
        "lam_u": 0.05 + 0.90 * torch.sigmoid(raw_8[..., 0]),
        "lam_e": 0.05 + 0.65 * torch.sigmoid(raw_8[..., 1]),
        "nu": 0.05 + 0.75 * torch.sigmoid(raw_8[..., 2]),
        "eta_w": 0.02 * torch.pow(125.0, torch.sigmoid(raw_8[..., 3])),
        "eta_rho": 0.02 * torch.pow(125.0, torch.sigmoid(raw_8[..., 4])),
        "l_syn": l_syn,
        "l_field": l_field,
        "w_scale": 0.5 + 4.5 * torch.sigmoid(raw_8[..., 7]),
    }


def make_toy_init_center(spec: ToyArmSpec) -> torch.Tensor:
    z_std_raw = _logit((0.50 - 0.10) / 1.40)  # z_init_std ~ 0.50
    base_phys: list[float] = [
        _logit((0.65 - 0.05) / 0.90),                    # lam_u ~ 0.65
        _logit((0.28 - 0.05) / 0.65),                    # lam_e ~ 0.28 (peak ~ 2.57 ticks)
        _logit((0.30 - 0.05) / 0.75),                    # nu ~ 0.30
        _logit(math.log(0.50 / 0.02) / math.log(125.0)), # eta_w ~ 0.50
        _logit(math.log(0.80 / 0.02) / math.log(125.0)), # eta_rho ~ 0.80
        _logit((0.19 - 0.08) / 0.22),                    # l_syn ~ 0.19
        _logit((0.35 - 0.19 - 0.02) / 0.38),             # l_field ~ 0.35 (> l_syn strictly)
        _logit((3.00 - 0.50) / 4.50),                    # w_scale ~ 3.00
    ]
    vals: list[float] = [z_std_raw] + list(base_phys)
    for _ in range(spec.n_nuclei):
        vals.extend([0.0] * spec.space_dim)            # symmetric mu_g = 0.5 (zero hand-placed prior)
        vals.append(_logit((0.20 - 0.08) / 0.37))        # sigma_g ~ 0.20
        vals.append(0.0)                                 # mix logit ~ 0.0 (w_g ~ 1.0)
        vals.extend(base_phys)
    out = torch.tensor(vals, dtype=torch.float32)
    assert out.numel() == spec.dim, f"{spec.name}: {out.numel()} != {spec.dim}"
    return out


def decode_toy_genome(spec: ToyArmSpec, raw_g: torch.Tensor) -> dict[str, Any]:
    if int(raw_g.shape[-1]) != spec.dim:
        raise ValueError(f"{spec.name} expects dim={spec.dim}, got {raw_g.shape[-1]}")
    z_init_std = 0.10 + 1.40 * torch.sigmoid(raw_g[..., 0])
    bg = _decode_8_block(raw_g[..., 1:9])
    bg["w_mix"] = torch.ones_like(raw_g[..., 0])

    nuclei: list[dict[str, torch.Tensor]] = []
    stride = spec.space_dim + 10
    off = 9
    for _ in range(spec.n_nuclei):
        blk = raw_g[..., off : off + stride]
        off += stride
        mu = torch.sigmoid(blk[..., : spec.space_dim])
        sigma = 0.08 + 0.37 * torch.sigmoid(blk[..., spec.space_dim])
        w_mix = torch.exp(torch.clamp(blk[..., spec.space_dim + 1], -4.0, 4.0))
        phys = _decode_8_block(blk[..., spec.space_dim + 2 :])
        phys["mu"] = mu
        phys["sigma"] = sigma
        phys["w_mix"] = w_mix
        nuclei.append(phys)
    return {"z_init_std": z_init_std, "bg": bg, "nuclei": nuclei}


def summarize_decoded_nuclei(spec: ToyArmSpec, raw_g: torch.Tensor) -> dict[str, Any]:
    dec = decode_toy_genome(spec, raw_g[None, :] if raw_g.ndim == 1 else raw_g)
    bg_out = {k: round(float(v.mean().item()), 4) for k, v in dec["bg"].items()}
    nuc_list = []
    for g_idx, nd in enumerate(dec["nuclei"]):
        mu_vals = [round(float(x), 4) for x in nd["mu"].mean(dim=0).tolist()]
        entry = {
            "id": g_idx + 1,
            "mu": mu_vals,
            "sigma": round(float(nd["sigma"].mean().item()), 4),
            "w_mix": round(float(nd["w_mix"].mean().item()), 4),
        }
        for pk in ("lam_u", "lam_e", "nu", "eta_w", "eta_rho", "l_syn", "l_field", "w_scale"):
            entry[pk] = round(float(nd[pk].mean().item()), 4)
        nuc_list.append(entry)
    nuc_list.sort(key=lambda r: r["mu"][0])
    return {
        "z_init_std": round(float(dec["z_init_std"].mean().item()), 4),
        "bg": bg_out,
        "nuclei_sorted_x": nuc_list,
    }


def default_boundary_coords(port_dim: int, action_dim: int, space_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if space_dim == 2:
        pos_s = torch.stack([torch.zeros(port_dim), (torch.arange(port_dim, dtype=torch.float32) + 0.5) / float(port_dim)], dim=-1)
        pos_m = torch.stack([torch.ones(action_dim), (torch.arange(action_dim, dtype=torch.float32) + 0.5) / float(action_dim)], dim=-1)
    elif space_dim == 3:
        gs = int(math.ceil(math.sqrt(port_dim)))
        gm = int(math.ceil(math.sqrt(action_dim)))
        pos_s = torch.tensor([[0.0, (p // gs + 0.5) / float(gs), (p % gs + 0.5) / float(gs)] for p in range(port_dim)], dtype=torch.float32)
        pos_m = torch.tensor([[1.0, (m // gm + 0.5) / float(gm), (m % gm + 0.5) / float(gm)] for m in range(action_dim)], dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported space_dim={space_dim}")
    return pos_s.to(device), pos_m.to(device)


def init_toy_batch(
    spec: ToyArmSpec,
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    device: torch.device,
    port_coords_override: torch.Tensor | None = None,
    motor_coords_override: torch.Tensor | None = None,
    compact_only: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build `(state_bufs, param_bufs)` from Multi-Nuclei + background spatial field."""
    b_size = int(raw_genomes.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")

    dec = decode_toy_genome(spec, raw_genomes.to(device=device, dtype=torch.float32))
    sd = int(spec.space_dim)

    uniq_map: dict[int, int] = {}
    uniq_seeds: list[int] = []
    sidx_list: list[int] = []
    for rs in birth_seeds:
        sk = int(rs)
        if sk not in uniq_map:
            uniq_map[sk] = len(uniq_seeds)
            uniq_seeds.append(sk)
        sidx_list.append(uniq_map[sk])

    ucomp_l, unif_l, rnorm_l, zw_l = [], [], [], []
    for sk in uniq_seeds:
        gen = torch.Generator(device="cpu").manual_seed(sk)
        ucomp_l.append(torch.rand((N_MID,), generator=gen, dtype=torch.float32))
        unif_l.append(torch.rand((N_MID, sd), generator=gen, dtype=torch.float32))
        rnorm_l.append(torch.randn((N_MID, max(1, N_NUCLEI), sd), generator=gen, dtype=torch.float32))
        zw_l.append(torch.randn((N_TIS, N_SRC), generator=gen, dtype=torch.float32))

    sidx_dev = torch.tensor(sidx_list, dtype=torch.long, device=device)
    u_comp = torch.stack(ucomp_l, dim=0).to(device)[sidx_dev]       # (B, N_mid)
    u_unif = torch.stack(unif_l, dim=0).to(device)[sidx_dev]       # (B, N_mid, sd)
    r_norm = torch.stack(rnorm_l, dim=0).to(device)[sidx_dev]      # (B, N_mid, maxG, sd)
    z_rows = torch.stack(zw_l, dim=0).to(device)[sidx_dev] * dec["z_init_std"][:, None, None]  # (B, N_tis, N_src)

    non_self = torch.ones((N_TIS, N_SRC), dtype=torch.bool, device=device)
    ti = torch.arange(N_TIS, dtype=torch.long, device=device)
    non_self[ti, PORT_DIM + ti] = False
    z_rows = torch.where(non_self[None, :, :], z_rows, 0.0).contiguous()

    # Birth coordinates from w_0 * Uniform + sum_g w_g * Normal(mu_g, sigma_g^2)
    if spec.n_nuclei == 0:
        pos_mid = u_unif
    else:
        w_all = [dec["bg"]["w_mix"]] + [nd["w_mix"] for nd in dec["nuclei"]]
        w_stack = torch.stack(w_all, dim=-1)  # (B, 1+G)
        w_cdf = torch.cumsum(w_stack / w_stack.sum(dim=-1, keepdim=True), dim=-1)  # (B, 1+G)
        comp = (u_comp.unsqueeze(-1) >= w_cdf[:, None, :-1]).sum(dim=-1).clamp(0, spec.n_nuclei)

        pos_mid = u_unif.clone()
        for g_idx, nd in enumerate(dec["nuclei"], start=1):
            mask_g = (comp == g_idx).unsqueeze(-1)  # (B, N_mid, 1)
            raw_p = nd["mu"][:, None, :] + nd["sigma"][:, None, None] * r_norm[:, :, g_idx - 1, :]
            cand_x = _reflect_x(raw_p[..., :1])
            cand_tr = torch.remainder(raw_p[..., 1:], 1.0)
            cand_p = torch.cat([cand_x, cand_tr], dim=-1)
            pos_mid = torch.where(mask_g, cand_p, pos_mid)

    ps_base, pm_base = default_boundary_coords(PORT_DIM, ACTION_DIM, sd, device)
    pos_s = ps_base[None, :, :].expand(b_size, PORT_DIM, sd).contiguous() if port_coords_override is None else port_coords_override.to(device).contiguous()
    pos_m = pm_base[None, :, :].expand(b_size, ACTION_DIM, sd).contiguous() if motor_coords_override is None else motor_coords_override.to(device).contiguous()

    pos_tis = torch.cat([pos_mid, pos_m], dim=1).contiguous()   # (B, N_tis, sd)
    pos_src = torch.cat([pos_s, pos_tis], dim=1).contiguous()   # (B, N_src, sd)

    # Smooth spatial interpolation for ALL nodes (S uses spatial coords at x=0, M uses coords at x=1)
    param_keys = ("lam_u", "lam_e", "nu", "eta_w", "eta_rho", "l_syn", "l_field", "w_scale")
    bg_w = dec["bg"]["w_mix"][:, None].expand(b_size, N_SRC)
    weights_src = [bg_w]
    for nd in dec["nuclei"]:
        d_src_g = _wrap_diff(pos_src, nd["mu"][:, None, :])
        d2_src_g = (d_src_g * d_src_g).sum(dim=-1)
        sig2 = (nd["sigma"] * nd["sigma"])[:, None]
        a_g = nd["w_mix"][:, None] * torch.exp(-d2_src_g / (2.0 * sig2))
        weights_src.append(a_g)

    w_src_mat = torch.stack(weights_src, dim=-1)  # (B, N_src, 1+G)
    w_src_sum = w_src_mat.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    pi_src = w_src_mat / w_src_sum

    interp_src: dict[str, torch.Tensor] = {}
    for pk in param_keys:
        vals_g = [dec["bg"][pk]] + [nd[pk] for nd in dec["nuclei"]]
        v_stack = torch.stack(vals_g, dim=-1)  # (B, 1+G)
        interp_src[pk] = (pi_src * v_stack[:, None, :]).sum(dim=-1).contiguous()

    l_syn_src = interp_src["l_syn"]
    l_syn_tis = l_syn_src[:, PORT_DIM:].contiguous()
    l_fl_src = interp_src["l_field"]
    l_fl_tis = l_fl_src[:, PORT_DIM:].contiguous()

    lam_u_tis = interp_src["lam_u"][:, PORT_DIM:].contiguous()
    lam_e_tis = interp_src["lam_e"][:, PORT_DIM:].contiguous()
    nu_tis = interp_src["nu"][:, PORT_DIM:].contiguous()
    eta_w_tis = interp_src["eta_w"][:, PORT_DIM:].contiguous()
    eta_rho_tis = interp_src["eta_rho"][:, PORT_DIM:].contiguous()
    w_scale_tis = interp_src["w_scale"][:, PORT_DIM:].contiguous()

    lam_e_mean = (
        (lam_e_tis[:, :N_MID].sum(dim=-1) + _sorted_sum_last(lam_e_tis[:, N_MID:])) / float(N_TIS)
    ).contiguous()

    # Dual symmetric kernels with exact S/M sorted normalization
    d_ts = _wrap_diff(pos_tis[:, :, None, :], pos_src[:, None, :, :])  # (B, N_tis, N_src, sd): j -> i
    d2_ts = (d_ts * d_ts).sum(dim=-1)
    l2_syn_pair = (l_syn_tis[:, :, None] * l_syn_src[:, None, :]).clamp_min(1e-8)
    k_syn_raw = torch.where(non_self[None, :, :], torch.exp(-d2_ts / (2.0 * l2_syn_pair)), 0.0)
    k_syn_sq = k_syn_raw * k_syn_raw
    k_syn_sq_sum = (
        (_sorted_sum_last(k_syn_sq[:, :, :PORT_DIM]) + k_syn_sq[:, :, PORT_DIM : PORT_DIM + N_MID].sum(dim=-1))
        + _sorted_sum_last(k_syn_sq[:, :, PORT_DIM + N_MID :])
    )
    k_syn_hat = k_syn_raw * torch.rsqrt(k_syn_sq_sum[:, :, None] + 1e-8)
    k_syn_hat_T = k_syn_hat.transpose(1, 2).contiguous()  # (B, N_src, N_tis)

    d_tt = _wrap_diff(pos_tis[:, None, :, :], pos_tis[:, :, None, :])  # (B, N_tis, N_tis, sd): i -> k
    d2_tt = (d_tt * d_tt).sum(dim=-1)
    l2_fl_pair = (l_fl_tis[:, :, None] * l_fl_tis[:, None, :]).clamp_min(1e-8)
    log_k_fl_mat = (-d2_tt / (2.0 * l2_fl_pair)).contiguous()  # symmetric (B, N_tis, N_tis)
    k_fl = torch.exp(log_k_fl_mat)
    k_fl_sum = k_fl[:, :, :N_MID].sum(dim=-1) + _sorted_sum_last(k_fl[:, :, N_MID:])
    k_fl_tilde = k_fl / k_fl_sum[:, :, None].clamp_min(1e-8)
    k_fl_tilde_T = k_fl_tilde.transpose(1, 2).contiguous()  # (B, N_tis, N_tis) -> [k * N_tis + i]

    param_bufs: dict[str, Any] = {
        "space_dim": sd,
        "use_fluid": 1 if spec.use_fluid else 0,
        "dam_only": 1 if spec.dam_only else 0,
        "pos_src": pos_src,
        "lam_u": lam_u_tis,
        "lam_e": lam_e_tis,
        "lam_e_mean": lam_e_mean,
        "nu": nu_tis,
        "eta_w": eta_w_tis,
        "eta_rho": eta_rho_tis,
        "w_scale": w_scale_tis,
        "k_syn_hat_T": k_syn_hat_T,
        "log_k_fl_mat": log_k_fl_mat,
        "k_fl_tilde_T": k_fl_tilde_T,
    }
    if not compact_only:
        param_bufs["k_syn_hat"] = k_syn_hat.contiguous()
        param_bufs["k_fl"] = k_fl.contiguous()
        param_bufs["k_fl_tilde"] = k_fl_tilde.contiguous()
        param_bufs["l_syn_tis"] = l_syn_tis
        param_bufs["l_fl_tis"] = l_fl_tis
        param_bufs["non_self"] = non_self.contiguous()

    z_T = z_rows.transpose(1, 2).contiguous()
    state_bufs: dict[str, Any] = {
        "u": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "h": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "rho": torch.ones((b_size, N_TIS), dtype=torch.float32, device=device),
        "v": torch.zeros((b_size, N_TIS, sd), dtype=torch.float32, device=device),
        "m": torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device),
        "r_bar": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "pending_rew": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "z_T": z_T,
        "c_T": torch.zeros((b_size, N_SRC, N_TIS), dtype=torch.float32, device=device),
        "e_T": torch.zeros((b_size, N_SRC, N_TIS), dtype=torch.float32, device=device),
    }
    if not compact_only:
        state_bufs["z"] = z_rows.clone()
        state_bufs["c"] = torch.zeros((b_size, N_TIS, N_SRC), dtype=torch.float32, device=device)
        state_bufs["e"] = torch.zeros((b_size, N_TIS, N_SRC), dtype=torch.float32, device=device)
    return state_bufs, param_bufs


def permute_toy_batch(
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    dev = state_bufs["h"].device
    pp = torch.arange(PORT_DIM, dtype=torch.long, device=dev) if port_perm is None else port_perm.to(dev, dtype=torch.long)
    ap = torch.arange(ACTION_DIM, dtype=torch.long, device=dev) if action_perm is None else action_perm.to(dev, dtype=torch.long)
    tis_perm = torch.cat([torch.arange(N_MID, dtype=torch.long, device=dev), N_MID + ap], dim=0)
    src_perm = torch.cat([pp, PORT_DIM + tis_perm], dim=0)

    sb_out: dict[str, Any] = {}
    for k, v in state_bufs.items():
        if not isinstance(v, torch.Tensor):
            sb_out[k] = v
        elif k in ("u", "h", "rho", "m"):
            sb_out[k] = v[:, tis_perm].contiguous()
        elif k == "v":
            sb_out[k] = v[:, tis_perm, :].contiguous()
        elif k in ("z_T", "c_T", "e_T"):
            sb_out[k] = v[:, src_perm, :][:, :, tis_perm].contiguous()
        elif k in ("z", "c", "e"):
            sb_out[k] = v[:, tis_perm, :][:, :, src_perm].contiguous()
        else:
            sb_out[k] = v.clone()

    pb_out: dict[str, Any] = {}
    for k, v in param_bufs.items():
        if not isinstance(v, torch.Tensor):
            pb_out[k] = v
        elif k == "pos_src":
            pb_out[k] = v[:, src_perm, :].contiguous()
        elif k in ("lam_u", "lam_e", "nu", "eta_w", "eta_rho", "w_scale"):
            pb_out[k] = v[:, tis_perm].contiguous()
        elif k in ("k_syn_hat_T",):
            pb_out[k] = v[:, src_perm, :][:, :, tis_perm].contiguous()
        elif k in ("k_syn_hat",):
            pb_out[k] = v[:, tis_perm, :][:, :, src_perm].contiguous()
        elif k in ("log_k_fl_mat", "k_fl_tilde_T", "k_fl", "k_fl_tilde"):
            pb_out[k] = v[:, tis_perm, :][:, :, tis_perm].contiguous()
        else:
            pb_out[k] = v.clone()
    return sb_out, pb_out


# =============================================================================
# 3. Exact FP32 PyTorch Reference Step & Developmental BPTT Cold-Start
# =============================================================================

def step_toy_tick_pytorch(
    *,
    x_t: torch.Tensor,            # (B, P)
    eval_mask_t: torch.Tensor,    # (B,) uint8/bool
    rew_mask_t: torch.Tensor,     # (B,) uint8/bool
    tgt_t: torch.Tensor,          # (B,) int32
    shuf_rew_t: torch.Tensor | None,
    plastic: bool,
    omit_sensory: bool,
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    out_bufs: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-FP32 PyTorch reference for one continuous tick of the 3-equation system."""
    b_size = int(x_t.shape[0])
    dev = x_t.device
    sd = int(param_bufs["space_dim"])
    use_fluid = bool(param_bufs["use_fluid"])
    dam_only = bool(param_bufs.get("dam_only", 0))

    pos_src = param_bufs["pos_src"]
    pos_tis = pos_src[:, PORT_DIM:, :]
    lam_u = param_bufs["lam_u"]
    lam_e = param_bufs["lam_e"]
    lam_e_mean = param_bufs["lam_e_mean"]
    nu = param_bufs["nu"]
    eta_w = param_bufs["eta_w"]
    eta_rho = param_bufs["eta_rho"]
    w_scale = param_bufs["w_scale"]
    k_syn_hat = param_bufs["k_syn_hat"]
    log_k_fl = param_bufs["log_k_fl_mat"]
    k_fl_tilde = param_bufs["k_fl_tilde"]
    non_self = param_bufs["non_self"]

    d_ji = _wrap_diff(pos_tis[:, :, None, :], pos_src[:, None, :, :])
    d2_ji = (d_ji * d_ji).sum(dim=-1)
    inv_dji = torch.where((d2_ji > 1e-12) & non_self[None, :, :], torch.rsqrt(d2_ji.clamp_min(1e-12)), 0.0)
    u_ji = d_ji * inv_dji[..., None]  # (B, N_tis, N_src, sd)

    d_ik = _wrap_diff(pos_tis[:, None, :, :], pos_tis[:, :, None, :])  # (B, N_tis, N_tis, sd): i -> k
    d2_ik = (d_ik * d_ik).sum(dim=-1)
    eye_tt = torch.eye(N_TIS, dtype=torch.bool, device=dev)[None, :, :]
    inv_dik = torch.where((d2_ik > 1e-12) & (~eye_tt), torch.rsqrt(d2_ik.clamp_min(1e-12)), 0.0)
    u_ik = d_ik * inv_dik[..., None]
    u_tt_ji = -u_ik  # vector j -> i: (B, N_tis[i], N_tis[j], sd)

    u_mem = state_bufs["u"]
    h = state_bufs["h"]
    rho = state_bufs["rho"]
    vel = state_bufs["v"]
    m_tr = state_bufs["m"]
    r_bar = state_bufs["r_bar"]
    pend_r = state_bufs["pending_rew"]
    rew_sum = state_bufs["reward_sum"]
    z_mat = state_bufs["z"]
    c_mat = state_bufs["c"]
    e_mat = state_bufs["e"]

    x_in = torch.zeros_like(x_t) if omit_sensory else x_t
    src_prev = torch.cat([x_in, h], dim=1)  # (B, N_src)

    def _sum_src(t: torch.Tensor) -> torch.Tensor:
        s_a = _sorted_sum_last(t[..., :PORT_DIM])
        mid_a = t[..., PORT_DIM : PORT_DIM + N_MID].sum(dim=-1)
        m_a = _sorted_sum_last(t[..., PORT_DIM + N_MID :])
        return (s_a + mid_a) + m_a

    def _sum_tis(t: torch.Tensor) -> torch.Tensor:
        return t[..., :N_MID].sum(dim=-1) + _sorted_sum_last(t[..., N_MID:])

    # Consume delayed reward pulse delivered by environment on this tick (r_t != 0 iff rew_mask_t)
    rew_mask_b = rew_mask_t.to(torch.bool)
    r_true = torch.where(rew_mask_b, pend_r, 0.0)
    pend_next = torch.where(rew_mask_b, 0.0, pend_r)
    r_mod = r_true if shuf_rew_t is None else torch.where(rew_mask_b, shuf_rew_t, 0.0)
    if plastic:
        delta = torch.where(rew_mask_b, r_mod - r_bar, 0.0)
        r_bar_upd = torch.where(rew_mask_b, (1.0 - lam_e_mean) * r_bar + lam_e_mean * r_mod, r_bar)
        r_bar.copy_(r_bar_upd)
    else:
        delta = torch.zeros((b_size,), dtype=torch.float32, device=dev)

    # Eq 1: Forward propagation with unidirectional PosTanh and node-scaled tanh(z)
    w_mat = w_scale[:, :, None] * torch.tanh(z_mat)
    if use_fluid:
        v_hat_old = vel / torch.sqrt((vel * vel).sum(dim=-1, keepdim=True) + 1.0)
        alpha = 1.0 + (v_hat_old[:, :, None, :] * u_ji).sum(dim=-1)
        gain = rho
    else:
        alpha = torch.ones((b_size, N_TIS, N_SRC), dtype=torch.float32, device=dev)
        gain = torch.ones((b_size, N_TIS), dtype=torch.float32, device=dev)

    syn_terms = k_syn_hat * alpha * w_mat * src_prev[:, None, :]
    syn = gain * _sum_src(syn_terms)
    u_new = (1.0 - lam_u) * u_mem + lam_u * syn
    tanh_u = torch.tanh(u_new)
    h_new = torch.clamp_min(tanh_u, 0.0)
    u_gate_i = -torch.clamp_min(-tanh_u, 0.0) if dam_only else tanh_u

    # Environment readout on eval tick
    u_out = u_new[:, N_MID:]
    act_cur = torch.argmax(u_out, dim=-1).to(torch.int64)
    eval_b = eval_mask_t.to(torch.bool)
    hit_b = eval_b & (act_cur == tgt_t.to(torch.int64))
    rew_read = torch.where(eval_b, torch.where(hit_b, 1.0, -1.0), 0.0)
    pend_next = torch.where(eval_b, rew_read, pend_next)
    rew_sum.add_(rew_read)
    pend_r.copy_(pend_next)
    out_bufs["logits"].copy_(u_out)
    out_bufs["action"].copy_(act_cur)

    # Eq 2: Conserved spatial flow field (repulsive pressure -grad_l log rho & conserved redistribution)
    m_new = (1.0 - lam_e) * m_tr + lam_e * h_new
    if use_fluid:
        f_terms = (k_syn_hat * alpha * w_mat.abs() * src_prev[:, None, :])[..., None] * u_ji
        f_i = h_new[:, :, None] * torch.stack([_sum_src(f_terms[..., d]) for d in range(sd)], dim=-1)
        log_rho = torch.log(rho + 1e-30)
        # Repulsive pressure: sum_k K_fl_tilde[i,k] (log rho_i - log rho_k) u_{i->k}
        grho_terms = (k_fl_tilde * (log_rho[:, :, None] - log_rho[:, None, :]))[..., None] * u_ik
        rep_press = torch.stack([_sum_tis(grho_terms[..., d]) for d in range(sd)], dim=-1)
        vs_terms = k_fl_tilde[..., None] * vel[:, None, :, :]
        v_smooth = torch.stack([_sum_tis(vs_terms[..., d]) for d in range(sd)], dim=-1)
        v_new = (1.0 - nu[:, :, None]) * v_smooth + f_i + rep_press
        v_hat_new = v_new / torch.sqrt((v_new * v_new).sum(dim=-1, keepdim=True) + 1.0)

        # score[b, i, j] = log_K[j, i] + dot(v_hat_new[j], u_{j->i}) + u_gate[i]
        score = log_k_fl + (v_hat_new[:, None, :, :] * u_tt_ji).sum(dim=-1) + u_gate_i[:, :, None]
        s_max = score.max(dim=1, keepdim=True).values
        exp_sc = torch.exp(score - s_max)
        exp_sc_m_ji = exp_sc[:, N_MID:, :].transpose(1, 2)  # (B, J, A)
        z_j = exp_sc[:, :N_MID, :].sum(dim=1) + _sorted_sum_last(exp_sc_m_ji)  # (B, J)
        rho_div_z = rho / z_j.clamp_min(1e-30)
        adv_terms = exp_sc * rho_div_z[:, None, :]  # (B, I, J)
        rho_adv = _sum_tis(adv_terms)  # (B, I)

        logit_r = torch.log(rho_adv + 1e-30) + eta_rho * delta[:, None] * m_new
        max_lr = logit_r.max(dim=-1, keepdim=True).values
        exp_lr = torch.exp(logit_r - max_lr)
        z_lr = _sum_tis(exp_lr).clamp_min(1e-30)
        rho_red = float(N_TIS) * exp_lr / z_lr[:, None]
        rho_new = torch.where(rew_mask_b[:, None] & plastic, rho_red, rho_adv) if plastic else rho_adv
        if plastic:
            dlog_rho = torch.where(
                rew_mask_b[:, None],
                torch.log(rho_new + 1e-30) - torch.log(rho_adv + 1e-30),
                0.0,
            )
            g_field = torch.where(
                rew_mask_b[:, None],
                dlog_rho - _sum_tis(k_fl_tilde * dlog_rho[:, None, :]),
                0.0,
            )
        else:
            g_field = torch.zeros((b_size, N_TIS), dtype=torch.float32, device=dev)
        m_tr.copy_(m_new)
        vel.copy_(v_new)
        rho.copy_(rho_new)
    else:
        m_tr.copy_(m_new)
        if plastic:
            raw_lr = eta_rho * delta[:, None] * m_new
            mean_lr = _sum_tis(raw_lr) / float(N_TIS)
            g_field = torch.where(rew_mask_b[:, None], raw_lr - mean_lr[:, None], 0.0)
        else:
            g_field = torch.zeros((b_size, N_TIS), dtype=torch.float32, device=dev)

    # Eq 3: Strictly field-driven local tide/gradient plasticity (zero raw delta * tanh(u))
    if plastic:
        q_mat = alpha * src_prev[:, None, :]
        le_3 = lam_e[:, :, None]
        c_new = (1.0 - le_3) * c_mat + le_3 * q_mat
        e_new = (1.0 - le_3) * e_mat + le_3 * c_new
        z_upd = z_mat + (eta_w * g_field)[:, :, None] * e_new
        z_mat.copy_(torch.where(rew_mask_b[:, None, None] & non_self[None, :, :], z_upd, z_mat))
        c_mat.copy_(torch.where(non_self[None, :, :], c_new, c_mat))
        e_mat.copy_(torch.where(non_self[None, :, :], e_new, e_mat))

    u_mem.copy_(u_new)
    h.copy_(h_new)
    return eval_b, hit_b


def run_bptt_cold_start_boot(
    spec: ToyArmSpec,
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    world: DelayedVetoRevisitWorld,
    n_boot_trials: int = BPTT_BOOT_TRIALS,
    n_epochs: int = 25,
    lr: float = 0.10,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Warm up `z_init` (and flow `(rho, v)` when fluid is active) with short autograd BPTT on `0..n_boot_trials-1`."""
    sb, pb = init_toy_batch(spec, raw_genomes=raw_genomes, birth_seeds=birth_seeds, device=device, compact_only=False)
    b_size = int(raw_genomes.shape[0])
    n_tile = b_size // world.b_unit
    sd = int(spec.space_dim)
    use_fluid = bool(spec.use_fluid)
    dam_only = bool(spec.dam_only)

    pos_src = pb["pos_src"]
    pos_tis = pos_src[:, PORT_DIM:, :]
    lam_u = pb["lam_u"]
    nu = pb["nu"]
    w_scale = pb["w_scale"]
    k_syn_hat = pb["k_syn_hat"]
    log_k_fl = pb["log_k_fl_mat"]
    k_fl_tilde = pb["k_fl_tilde"]
    non_self = pb["non_self"][None, :, :].to(torch.float32)

    d_ji = _wrap_diff(pos_tis[:, :, None, :], pos_src[:, None, :, :])
    d2_ji = (d_ji * d_ji).sum(dim=-1)
    inv_dji = torch.where((d2_ji > 1e-12) & (non_self > 0.5), torch.rsqrt(d2_ji.clamp_min(1e-12)), 0.0)
    u_ji = d_ji * inv_dji[..., None]

    d_ik = _wrap_diff(pos_tis[:, None, :, :], pos_tis[:, :, None, :])
    d2_ik = (d_ik * d_ik).sum(dim=-1)
    eye_tt = torch.eye(N_TIS, dtype=torch.bool, device=device)[None, :, :]
    inv_dik = torch.where((d2_ik > 1e-12) & (~eye_tt), torch.rsqrt(d2_ik.clamp_min(1e-12)), 0.0)
    u_tt_ji = -(d_ik * inv_dik[..., None])
    u_ik = d_ik * inv_dik[..., None]

    obs_b = world.obs_unit[: n_boot_trials * D_TRIAL].repeat(1, n_tile, 1)
    tgt_b = world.tgt_unit[4 : n_boot_trials * D_TRIAL : D_TRIAL].to(torch.int64).repeat(1, n_tile)

    z_boot = sb["z"].clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([z_boot], lr=lr)

    for _ in range(int(n_epochs)):
        opt.zero_grad()
        u = torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device)
        h = torch.zeros((b_size, N_TIS), dtype=torch.float32, device=device)
        rho = torch.ones((b_size, N_TIS), dtype=torch.float32, device=device)
        vel = torch.zeros((b_size, N_TIS, sd), dtype=torch.float32, device=device)
        loss = torch.tensor(0.0, dtype=torch.float32, device=device)
        W = w_scale[:, :, None] * torch.tanh(z_boot) * non_self

        for k in range(int(n_boot_trials)):
            u, h, rho, vel = u.detach(), h.detach(), rho.detach(), vel.detach()
            for tau in range(D_TRIAL):
                t_i = k * D_TRIAL + tau
                src = torch.cat([obs_b[t_i], h], dim=1)
                if use_fluid:
                    vh = vel / torch.sqrt((vel * vel).sum(dim=-1, keepdim=True) + 1.0)
                    alpha = 1.0 + (vh[:, :, None, :] * u_ji).sum(dim=-1)
                    gain = rho
                else:
                    alpha = 1.0
                    gain = 1.0
                syn = gain * (k_syn_hat * alpha * W * src[:, None, :]).sum(dim=-1)
                u = (1.0 - lam_u) * u + lam_u * syn
                tanh_u = torch.tanh(u)
                h = torch.clamp_min(tanh_u, 0.0)
                if use_fluid:
                    f_i = h[:, :, None] * ((k_syn_hat * alpha * W.abs() * src[:, None, :])[..., None] * u_ji).sum(dim=2)
                    log_r = torch.log(rho + 1e-30)
                    # Repulsive pressure -grad_l log rho
                    grho = ((k_fl_tilde * (log_r[:, :, None] - log_r[:, None, :]))[..., None] * u_ik).sum(dim=2)
                    vel = (1.0 - nu[:, :, None]) * torch.bmm(k_fl_tilde, vel) + f_i + grho
                    vhn = vel / torch.sqrt((vel * vel).sum(dim=-1, keepdim=True) + 1.0)
                    u_gate = -torch.clamp_min(-tanh_u, 0.0) if dam_only else tanh_u
                    sc = log_k_fl + (vhn[:, None, :, :] * u_tt_ji).sum(dim=-1) + u_gate[:, :, None]
                    P = torch.softmax(sc, dim=1)
                    rho = torch.bmm(P, rho[:, :, None]).squeeze(-1)
                if tau == 4:
                    loss = loss + F.cross_entropy(u[:, N_MID:], tgt_b[k])

        (loss / float(n_boot_trials)).backward()
        opt.step()

    # Preserve warmed-up (z_T, rho, vel) into compact state buffers for continuous zero-BPTT rollout
    sb_clean, pb_clean = init_toy_batch(spec, raw_genomes=raw_genomes, birth_seeds=birth_seeds, device=device, compact_only=True)
    with torch.no_grad():
        z_final = (z_boot.detach() * non_self).contiguous()
        sb_clean["z_T"].copy_(z_final.transpose(1, 2).contiguous())
        if use_fluid:
            sb_clean["rho"].copy_(rho.detach().contiguous())
            sb_clean["v"].copy_(vel.detach().contiguous())
    return sb_clean, pb_clean


# =============================================================================
# 4. Fused NVRTC CUDA Kernel (BLK_T = 64, zero spill, sorted_sum4 on S & M)
# =============================================================================

def _make_toy_flow_kernel_src(space_dim: int, use_fluid: int, dam_only: int) -> str:
    return f"""
#define DIM {int(space_dim)}
#define USE_FLUID {int(use_fluid)}
#define DAM_ONLY {int(dam_only)}
#define P {PORT_DIM}
#define A {ACTION_DIM}
#define N_MID {N_MID}
#define N_TIS {N_TIS}
#define N_SRC {N_SRC}
#define BLK_T 64
""" + r"""
__device__ __forceinline__ float wrap_period(float d) {
    return (d > 0.5f) ? (d - 1.0f) : ((d < -0.5f) ? (d + 1.0f) : d);
}

__device__ __forceinline__ float sorted_sum4(float a, float b, float c, float d) {
    float t;
    if (a > b) { t = a; a = b; b = t; }
    if (c > d) { t = c; c = d; d = t; }
    if (a > c) { t = a; a = c; c = t; }
    if (b > d) { t = b; b = d; d = t; }
    if (b > c) { t = b; b = c; c = t; }
    return ((a + b) + c) + d;
}

extern "C" __global__ __launch_bounds__(BLK_T, 6) void toy_flow_rollout_kernel(
    int B,
    int b_unit,
    int t_start,
    int t_end,
    int plastic,
    int omit_sensory,
    int has_shuffled,
    int record_metrics,
    int collect_diag,
    const float* __restrict__ obs_unit,
    const unsigned char* __restrict__ eval_mask_unit,
    const unsigned char* __restrict__ rew_mask_unit,
    const int* __restrict__ tgt_unit,
    const int* __restrict__ type_unit,
    const float* __restrict__ shuffled_rewards,
    float* __restrict__ u_mem,
    float* __restrict__ h_mem,
    float* __restrict__ rho_mem,
    float* __restrict__ vel_mem,
    float* __restrict__ m_mem,
    float* __restrict__ r_bar_mem,
    float* __restrict__ pend_rew_mem,
    float* __restrict__ reward_sum_mem,
    float* __restrict__ z_T,
    float* __restrict__ c_T,
    float* __restrict__ e_T,
    const float* __restrict__ pos_src_arr,
    const float* __restrict__ lam_u_arr,
    const float* __restrict__ lam_e_arr,
    const float* __restrict__ lam_e_mean_arr,
    const float* __restrict__ nu_arr,
    const float* __restrict__ eta_w_arr,
    const float* __restrict__ eta_rho_arr,
    const float* __restrict__ w_scale_arr,
    const float* __restrict__ k_syn_hat_T,
    const float* __restrict__ log_k_fl_mat,
    const float* __restrict__ k_fl_tilde_T,
    long long* __restrict__ out_action,
    float* __restrict__ out_logits,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht,
    float* __restrict__ diag_inhib_frac_sum,
    float* __restrict__ diag_win_upos_sum,
    float* __restrict__ diag_win_cnt,
    float* __restrict__ diag_inhib_wdelta_sum,
    float* __restrict__ diag_inhib_wdelta_cnt,
    float* __restrict__ diag_mass_drift_max,
    float* __restrict__ diag_min_rho,
    float* __restrict__ diag_vnorm_sum,
    float* __restrict__ diag_vx_sum,
    float* __restrict__ diag_max_abs_z
) {
    int b = (int)blockIdx.x;
    if (b >= B) {
        return;
    }
    int tid = (int)threadIdx.x;
    int w_id = b % b_unit;
    int active_tis = (tid < N_TIS);
    int active_src = (tid < N_SRC);
    int is_out = (tid >= N_MID && tid < N_TIS);

    __shared__ float sh_px[N_SRC];
    __shared__ float sh_py[N_SRC];
#if DIM == 3
    __shared__ float sh_pz[N_SRC];
#endif
    __shared__ float sh_src[N_SRC];
    __shared__ float sh_rho[N_TIS];
    __shared__ float sh_dam[N_TIS];
    __shared__ float sh_out_u[A];
    __shared__ float sh_u_diag[N_TIS];
    __shared__ float sh_wscale[N_TIS];
    __shared__ float sh_logit_r[N_TIS];

#if USE_FLUID
    __shared__ float sh_vx[N_TIS];
    __shared__ float sh_vy[N_TIS];
    __shared__ float sh_vhx[N_TIS];
    __shared__ float sh_vhy[N_TIS];
    __shared__ float sh_vhnx[N_TIS];
    __shared__ float sh_vhny[N_TIS];
#if DIM == 3
    __shared__ float sh_vz[N_TIS];
    __shared__ float sh_vhz[N_TIS];
    __shared__ float sh_vhnz[N_TIS];
#endif
    __shared__ float sh_smax[N_TIS];
    __shared__ float sh_rho_div_z[N_TIS];
    __shared__ float sh_max_lr;
    __shared__ float sh_z_lr;
#endif

    __shared__ float sh_r_bar;
    __shared__ float sh_pend_rew;
    __shared__ float sh_r_sum;
    __shared__ float sh_delta;
    __shared__ float sh_r_true;
    __shared__ int sh_rew_flag;
    __shared__ int sh_eval_flag;
    __shared__ int sh_tgt;
    __shared__ int sh_last_veto_hit;

    float lam_e_mean_b = lam_e_mean_arr[b];
    if (tid == 0) {
        sh_r_bar = r_bar_mem[b];
        sh_pend_rew = pend_rew_mem[b];
        sh_r_sum = reward_sum_mem[b];
        sh_last_veto_hit = 0;
    }

    if (active_src) {
        int pbase = (b * N_SRC + tid) * DIM;
        sh_px[tid] = pos_src_arr[pbase + 0];
        sh_py[tid] = pos_src_arr[pbase + 1];
#if DIM == 3
        sh_pz[tid] = pos_src_arr[pbase + 2];
#endif
    }

    int idx_tis = b * N_TIS + tid;
    float u_i = 0.0f;
    float h_i = 0.0f;
    float rho_i = 1.0f;
    float lam_u_i = 0.5f;
    float lam_e_i = 0.25f;
    float eta_w_i = 0.25f;
    float eta_rho_i = 0.3f;
    float m_i = 0.0f;
    float self_px = 0.0f;
    float self_py = 0.0f;
#if DIM == 3
    float self_pz = 0.0f;
#endif
#if USE_FLUID
    float nu_i = 0.3f;
    float vx_i = 0.0f, vy_i = 0.0f;
#if DIM == 3
    float vz_i = 0.0f;
#endif
#endif

    if (active_tis) {
        u_i = u_mem[idx_tis];
        h_i = h_mem[idx_tis];
        rho_i = rho_mem[idx_tis];
        sh_src[P + tid] = h_i;
        sh_rho[tid] = rho_i;
        lam_u_i = lam_u_arr[idx_tis];
        lam_e_i = lam_e_arr[idx_tis];
        eta_w_i = eta_w_arr[idx_tis];
        eta_rho_i = eta_rho_arr[idx_tis];
        m_i = m_mem[idx_tis];
        sh_wscale[tid] = w_scale_arr[idx_tis];
#if USE_FLUID
        nu_i = nu_arr[idx_tis];
        int vbase = idx_tis * DIM;
        vx_i = vel_mem[vbase + 0];
        vy_i = vel_mem[vbase + 1];
        sh_vx[tid] = vx_i;
        sh_vy[tid] = vy_i;
#if DIM == 3
        vz_i = vel_mem[vbase + 2];
        sh_vz[tid] = vz_i;
        float ivn0 = rsqrtf(vx_i * vx_i + vy_i * vy_i + vz_i * vz_i + 1.0f);
        sh_vhx[tid] = vx_i * ivn0;
        sh_vhy[tid] = vy_i * ivn0;
        sh_vhz[tid] = vz_i * ivn0;
#else
        float ivn0 = rsqrtf(vx_i * vx_i + vy_i * vy_i + 1.0f);
        sh_vhx[tid] = vx_i * ivn0;
        sh_vhy[tid] = vy_i * ivn0;
#endif
#endif
    }
    __syncthreads();

    if (active_tis) {
        self_px = sh_px[P + tid];
        self_py = sh_py[P + tid];
#if DIM == 3
        self_pz = sh_pz[P + tid];
#endif
    }

    float* z_T_b = z_T + (size_t)b * (size_t)N_SRC * (size_t)N_TIS;
    float* c_T_b = c_T + (size_t)b * (size_t)N_SRC * (size_t)N_TIS;
    float* e_T_b = e_T + (size_t)b * (size_t)N_SRC * (size_t)N_TIS;
    const float* ksh_T_b = k_syn_hat_T + (size_t)b * (size_t)N_SRC * (size_t)N_TIS;
    const float* lkfl_b = log_k_fl_mat + (size_t)b * (size_t)N_TIS * (size_t)N_TIS;
    const float* kft_T_b = k_fl_tilde_T + (size_t)b * (size_t)N_TIS * (size_t)N_TIS;

    float d_max_abs_z = 0.0f;
    float d_mass_max = 0.0f;
    float d_min_rho = 1e9f;
    float d_in_sum = 0.0f;
    float d_wup_sum = 0.0f;
    float d_wcnt = 0.0f;
    float d_wd_sum = 0.0f;
    float d_wd_cnt = 0.0f;
    float d_vn_sum = 0.0f;
    float d_vx_sum = 0.0f;

    for (int t_idx = t_start; t_idx < t_end; ++t_idx) {
        if (tid < P) {
            sh_src[tid] = (omit_sensory) ? 0.0f : obs_unit[(t_idx * b_unit + w_id) * P + tid];
        }
        if (tid == 0) {
            int rw_i = t_idx * b_unit + w_id;
            int rf = (int)rew_mask_unit[rw_i];
            int ef = (int)eval_mask_unit[rw_i];
            sh_rew_flag = rf;
            sh_eval_flag = ef;
            sh_tgt = ef ? (int)tgt_unit[rw_i] : 0;
            float rt = 0.0f;
            float d = 0.0f;
            if (rf) {
                rt = sh_pend_rew;
                sh_pend_rew = 0.0f;
                float r_mod = (has_shuffled) ? shuffled_rewards[t_idx * B + b] : rt;
                if (plastic) {
                    d = r_mod - sh_r_bar;
                    sh_r_bar = (1.0f - lam_e_mean_b) * sh_r_bar + lam_e_mean_b * r_mod;
                }
            }
            sh_r_true = rt;
            sh_delta = d;
        }
        __syncthreads();

        // Eq 1: Unified PosTanh forward propagation
        float tanh_u_i = 0.0f;
        float u_new_i = 0.0f;
        float h_new_i = 0.0f;
#if USE_FLUID
        float vhx_old = 0.0f, vhy_old = 0.0f;
#if DIM == 3
        float vhz_old = 0.0f;
#endif
#endif

        if (active_tis) {
#if USE_FLUID
            vhx_old = sh_vhx[tid];
            vhy_old = sh_vhy[tid];
#if DIM == 3
            vhz_old = sh_vhz[tid];
#endif
#endif
            float syn_s0 = 0.0f, syn_s1 = 0.0f, syn_s2 = 0.0f, syn_s3 = 0.0f;
            for (int j = 0; j < P; ++j) {
                float ksh = ksh_T_b[j * N_tis_val() + tid];
                int idx = j * N_TIS + tid;
#if USE_FLUID
                float dx = self_px - sh_px[j];
                float dy = wrap_period(self_py - sh_py[j]);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(self_pz - sh_pz[j]);
                d2 += dz * dz;
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float alpha = 1.0f + ivd * (vhx_old * dx + vhy_old * dy + vhz_old * dz);
#else
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float alpha = 1.0f + ivd * (vhx_old * dx + vhy_old * dy);
#endif
#else
                float alpha = 1.0f;
#endif
                float w_ji = sh_wscale[tid] * tanhf(z_T_b[idx]);
                float term = ksh * alpha * w_ji * sh_src[j];
                if (j == 0) syn_s0 = term;
                else if (j == 1) syn_s1 = term;
                else if (j == 2) syn_s2 = term;
                else syn_s3 = term;
            }
            float syn_s = sorted_sum4(syn_s0, syn_s1, syn_s2, syn_s3);

            float syn_mid = 0.0f;
#pragma unroll 1
            for (int j = P; j < P + N_MID; ++j) {
                int k_idx = j * N_TIS + tid;
                if (j == P + tid) continue;
                float ksh = ksh_T_b[k_idx];
#if USE_FLUID
                float dx = self_px - sh_px[j];
                float dy = wrap_period(self_py - sh_py[j]);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(self_pz - sh_pz[j]);
                d2 += dz * dz;
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float alpha = 1.0f + ivd * (vhx_old * dx + vhy_old * dy + vhz_old * dz);
#else
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float alpha = 1.0f + ivd * (vhx_old * dx + vhy_old * dy);
#endif
#else
                float alpha = 1.0f;
#endif
                float w_ji = sh_wscale[tid] * tanhf(z_T_b[k_idx]);
                syn_mid += ksh * alpha * w_ji * sh_src[j];
            }

            float syn_m0 = 0.0f, syn_m1 = 0.0f, syn_m2 = 0.0f, syn_m3 = 0.0f;
            for (int m = 0; m < A; ++m) {
                int j = P + N_MID + m;
                if (j == P + tid) continue;
                int idx = j * N_TIS + tid;
                float ksh = ksh_T_b[idx];
#if USE_FLUID
                float dx = self_px - sh_px[j];
                float dy = wrap_period(self_py - sh_py[j]);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(self_pz - sh_pz[j]);
                d2 += dz * dz;
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float alpha = 1.0f + ivd * (vhx_old * dx + vhy_old * dy + vhz_old * dz);
#else
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float alpha = 1.0f + ivd * (vhx_old * dx + vhy_old * dy);
#endif
#else
                float alpha = 1.0f;
#endif
                float w_ji = sh_wscale[tid] * tanhf(z_T_b[idx]);
                float term = ksh * alpha * w_ji * sh_src[j];
                if (m == 0) syn_m0 = term;
                else if (m == 1) syn_m1 = term;
                else if (m == 2) syn_m2 = term;
                else syn_m3 = term;
            }
            float syn_m = sorted_sum4(syn_m0, syn_m1, syn_m2, syn_m3);
            float gain_i =
#if USE_FLUID
                rho_i;
#else
                1.0f;
#endif
            float syn_i = gain_i * ((syn_s + syn_mid) + syn_m);
            u_new_i = (1.0f - lam_u_i) * u_i + lam_u_i * syn_i;
            tanh_u_i = tanhf(u_new_i);
            h_new_i = fmaxf(0.0f, tanh_u_i);
#if DAM_ONLY
            sh_dam[tid] = -fmaxf(0.0f, -tanh_u_i);
#else
            sh_dam[tid] = tanh_u_i;
#endif
            sh_u_diag[tid] = u_new_i;
            if (is_out) {
                int m_out = tid - N_MID;
                sh_out_u[m_out] = u_new_i;
                if (t_idx == t_end - 1) {
                    out_logits[b * A + m_out] = u_new_i;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_m = 0;
            float best_sc = sh_out_u[0];
            for (int m = 1; m < A; ++m) {
                float sc = sh_out_u[m];
                if (sc > best_sc) {
                    best_sc = sc;
                    best_m = m;
                }
            }
            if (t_idx == t_end - 1) {
                out_action[b] = (long long)best_m;
            }
            if (sh_eval_flag) {
                int hit_f = (best_m == sh_tgt) ? 1 : 0;
                float rew_e = hit_f ? 1.0f : -1.0f;
                sh_pend_rew = rew_e;
                sh_r_sum += rew_e;
                if (record_metrics) {
                    int ridx = t_idx * B + b;
                    rec_cm[ridx] = 1;
                    rec_ht[ridx] = (unsigned char)hit_f;
                }
                if (collect_diag) {
                    int tp = type_unit[t_idx * b_unit + w_id];
                    sh_last_veto_hit = (hit_f && (tp == 1 || tp == 3)) ? 1 : 0;
                    d_wup_sum += (best_sc > 0.0f) ? 1.0f : 0.0f;
                    d_wcnt += 1.0f;
                    float icnt = 0.0f;
                    for (int j = 0; j < N_TIS; ++j) {
                        if (sh_u_diag[j] < -0.1f) icnt += 1.0f;
                    }
                    d_in_sum += icnt / (float)N_TIS;
                }
            }
        }
        __syncthreads();

        // Eq 2: Conserved spatial flow field
#if USE_FLUID
        float vx_new = 0.0f, vy_new = 0.0f;
#if DIM == 3
        float vz_new = 0.0f;
#endif
        if (active_tis) {
            float fx_s0 = 0.0f, fx_s1 = 0.0f, fx_s2 = 0.0f, fx_s3 = 0.0f;
            float fy_s0 = 0.0f, fy_s1 = 0.0f, fy_s2 = 0.0f, fy_s3 = 0.0f;
#if DIM == 3
            float fz_s0 = 0.0f, fz_s1 = 0.0f, fz_s2 = 0.0f, fz_s3 = 0.0f;
#endif
            for (int j = 0; j < P; ++j) {
                int idx = j * N_TIS + tid;
                float ksh = ksh_T_b[idx];
                float dx = self_px - sh_px[j];
                float dy = wrap_period(self_py - sh_py[j]);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(self_pz - sh_pz[j]);
                d2 += dz * dz;
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float ux = dx * ivd, uy = dy * ivd, uz = dz * ivd;
                float alpha = 1.0f + (vhx_old * ux + vhy_old * uy + vhz_old * uz);
                float mag = ksh * alpha * fabsf(sh_wscale[tid] * tanhf(z_T_b[idx])) * sh_src[j];
                float tx = mag * ux, ty = mag * uy, tz = mag * uz;
                if (j == 0) { fx_s0 = tx; fy_s0 = ty; fz_s0 = tz; }
                else if (j == 1) { fx_s1 = tx; fy_s1 = ty; fz_s1 = tz; }
                else if (j == 2) { fx_s2 = tx; fy_s2 = ty; fz_s2 = tz; }
                else { fx_s3 = tx; fy_s3 = ty; fz_s3 = tz; }
#else
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float ux = dx * ivd, uy = dy * ivd;
                float alpha = 1.0f + (vhx_old * ux + vhy_old * uy);
                float mag = ksh * alpha * fabsf(sh_wscale[tid] * tanhf(z_T_b[idx])) * sh_src[j];
                float tx = mag * ux, ty = mag * uy;
                if (j == 0) { fx_s0 = tx; fy_s0 = ty; }
                else if (j == 1) { fx_s1 = tx; fy_s1 = ty; }
                else if (j == 2) { fx_s2 = tx; fy_s2 = ty; }
                else { fx_s3 = tx; fy_s3 = ty; }
#endif
            }
            float fx_s = sorted_sum4(fx_s0, fx_s1, fx_s2, fx_s3);
            float fy_s = sorted_sum4(fy_s0, fy_s1, fy_s2, fy_s3);
#if DIM == 3
            float fz_s = sorted_sum4(fz_s0, fz_s1, fz_s2, fz_s3);
#endif

            float fx_mid = 0.0f, fy_mid = 0.0f;
#if DIM == 3
            float fz_mid = 0.0f;
#endif
#pragma unroll 1
            for (int j = P; j < P + N_MID; ++j) {
                if (j == P + tid) continue;
                int idx = j * N_TIS + tid;
                float ksh = ksh_T_b[idx];
                float dx = self_px - sh_px[j];
                float dy = wrap_period(self_py - sh_py[j]);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(self_pz - sh_pz[j]);
                d2 += dz * dz;
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float ux = dx * ivd, uy = dy * ivd, uz = dz * ivd;
                float alpha = 1.0f + (vhx_old * ux + vhy_old * uy + vhz_old * uz);
                float mag = ksh * alpha * fabsf(sh_wscale[tid] * tanhf(z_T_b[idx])) * sh_src[j];
                fx_mid += mag * ux;
                fy_mid += mag * uy;
                fz_mid += mag * uz;
#else
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float ux = dx * ivd, uy = dy * ivd;
                float alpha = 1.0f + (vhx_old * ux + vhy_old * uy);
                float mag = ksh * alpha * fabsf(sh_wscale[tid] * tanhf(z_T_b[idx])) * sh_src[j];
                fx_mid += mag * ux;
                fy_mid += mag * uy;
#endif
            }

            float fx_m0 = 0.0f, fx_m1 = 0.0f, fx_m2 = 0.0f, fx_m3 = 0.0f;
            float fy_m0 = 0.0f, fy_m1 = 0.0f, fy_m2 = 0.0f, fy_m3 = 0.0f;
#if DIM == 3
            float fz_m0 = 0.0f, fz_m1 = 0.0f, fz_m2 = 0.0f, fz_m3 = 0.0f;
#endif
            for (int m = 0; m < A; ++m) {
                int j = P + N_MID + m;
                if (j == P + tid) continue;
                int idx = j * N_TIS + tid;
                float ksh = ksh_T_b[idx];
                float dx = self_px - sh_px[j];
                float dy = wrap_period(self_py - sh_py[j]);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(self_pz - sh_pz[j]);
                d2 += dz * dz;
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float ux = dx * ivd, uy = dy * ivd, uz = dz * ivd;
                float alpha = 1.0f + (vhx_old * ux + vhy_old * uy + vhz_old * uz);
                float mag = ksh * alpha * fabsf(sh_wscale[tid] * tanhf(z_T_b[idx])) * sh_src[j];
                float tx = mag * ux, ty = mag * uy, tz = mag * uz;
                if (m == 0) { fx_m0 = tx; fy_m0 = ty; fz_m0 = tz; }
                else if (m == 1) { fx_m1 = tx; fy_m1 = ty; fz_m1 = tz; }
                else if (m == 2) { fx_m2 = tx; fy_m2 = ty; fz_m2 = tz; }
                else { fx_m3 = tx; fy_m3 = ty; fz_m3 = tz; }
#else
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float ux = dx * ivd, uy = dy * ivd;
                float alpha = 1.0f + (vhx_old * ux + vhy_old * uy);
                float mag = ksh * alpha * fabsf(sh_wscale[tid] * tanhf(z_T_b[idx])) * sh_src[j];
                float tx = mag * ux, ty = mag * uy;
                if (m == 0) { fx_m0 = tx; fy_m0 = ty; }
                else if (m == 1) { fx_m1 = tx; fy_m1 = ty; }
                else if (m == 2) { fx_m2 = tx; fy_m2 = ty; }
                else { fx_m3 = tx; fy_m3 = ty; }
#endif
            }
            float fx_i = h_new_i * ((fx_s + fx_mid) + sorted_sum4(fx_m0, fx_m1, fx_m2, fx_m3));
            float fy_i = h_new_i * ((fy_s + fy_mid) + sorted_sum4(fy_m0, fy_m1, fy_m2, fy_m3));
#if DIM == 3
            float fz_i = h_new_i * ((fz_s + fz_mid) + sorted_sum4(fz_m0, fz_m1, fz_m2, fz_m3));
#endif

            // Smooth velocity & pressure gradient grad_l(log rho) over K_fl_tilde
            float log_rho_i = logf(rho_i + 1e-30f);
            float vsx_mid = 0.0f, vsy_mid = 0.0f, grx_mid = 0.0f, gry_mid = 0.0f;
#if DIM == 3
            float vsz_mid = 0.0f, grz_mid = 0.0f;
#endif
#pragma unroll 1
            for (int k = 0; k < N_MID; ++k) {
                float kft = kft_T_b[k * N_TIS + tid];
                vsx_mid += kft * sh_vx[k];
                vsy_mid += kft * sh_vy[k];
#if DIM == 3
                vsz_mid += kft * sh_vz[k];
#endif
                if (k == tid) continue;
                float dx = sh_px[P + k] - self_px;
                float dy = wrap_period(sh_py[P + k] - self_py);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(sh_pz[P + k] - self_pz);
                d2 += dz * dz;
#endif
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float dl = kft * (log_rho_i - logf(sh_rho[k] + 1e-30f)) * ivd;
                grx_mid += dl * dx;
                gry_mid += dl * dy;
#if DIM == 3
                grz_mid += dl * dz;
#endif
            }

            float vsx_m0 = 0.0f, vsx_m1 = 0.0f, vsx_m2 = 0.0f, vsx_m3 = 0.0f;
            float vsy_m0 = 0.0f, vsy_m1 = 0.0f, vsy_m2 = 0.0f, vsy_m3 = 0.0f;
            float grx_m0 = 0.0f, grx_m1 = 0.0f, grx_m2 = 0.0f, grx_m3 = 0.0f;
            float gry_m0 = 0.0f, gry_m1 = 0.0f, gry_m2 = 0.0f, gry_m3 = 0.0f;
#if DIM == 3
            float vsz_m0 = 0.0f, vsz_m1 = 0.0f, vsz_m2 = 0.0f, vsz_m3 = 0.0f;
            float grz_m0 = 0.0f, grz_m1 = 0.0f, grz_m2 = 0.0f, grz_m3 = 0.0f;
#endif
            for (int m = 0; m < A; ++m) {
                int k = N_MID + m;
                float kft = kft_T_b[k * N_TIS + tid];
                float vx_k = kft * sh_vx[k];
                float vy_k = kft * sh_vy[k];
#if DIM == 3
                float vz_k = kft * sh_vz[k];
#endif
                float gx_k = 0.0f, gy_k = 0.0f;
#if DIM == 3
                float gz_k = 0.0f;
#endif
                if (k != tid) {
                    float dx = sh_px[P + k] - self_px;
                    float dy = wrap_period(sh_py[P + k] - self_py);
                    float d2 = dx * dx + dy * dy;
#if DIM == 3
                    float dz = wrap_period(sh_pz[P + k] - self_pz);
                    d2 += dz * dz;
#endif
                    float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                    float dl = kft * (log_rho_i - logf(sh_rho[k] + 1e-30f)) * ivd;
                    gx_k = dl * dx;
                    gy_k = dl * dy;
#if DIM == 3
                    gz_k = dl * dz;
#endif
                }
                if (m == 0) {
                    vsx_m0 = vx_k; vsy_m0 = vy_k; grx_m0 = gx_k; gry_m0 = gy_k;
#if DIM == 3
                    vsz_m0 = vz_k; grz_m0 = gz_k;
#endif
                } else if (m == 1) {
                    vsx_m1 = vx_k; vsy_m1 = vy_k; grx_m1 = gx_k; gry_m1 = gy_k;
#if DIM == 3
                    vsz_m1 = vz_k; grz_m1 = gz_k;
#endif
                } else if (m == 2) {
                    vsx_m2 = vx_k; vsy_m2 = vy_k; grx_m2 = gx_k; gry_m2 = gy_k;
#if DIM == 3
                    vsz_m2 = vz_k; grz_m2 = gz_k;
#endif
                } else {
                    vsx_m3 = vx_k; vsy_m3 = vy_k; grx_m3 = gx_k; gry_m3 = gy_k;
#if DIM == 3
                    vsz_m3 = vz_k; grz_m3 = gz_k;
#endif
                }
            }

            float vsx = vsx_mid + sorted_sum4(vsx_m0, vsx_m1, vsx_m2, vsx_m3);
            float vsy = vsy_mid + sorted_sum4(vsy_m0, vsy_m1, vsy_m2, vsy_m3);
            float grx = grx_mid + sorted_sum4(grx_m0, grx_m1, grx_m2, grx_m3);
            float gry = gry_mid + sorted_sum4(gry_m0, gry_m1, gry_m2, gry_m3);
            vx_new = (1.0f - nu_i) * vsx + fx_i + grx;
            vy_new = (1.0f - nu_i) * vsy + fy_i + gry;
#if DIM == 3
            float vsz = vsz_mid + sorted_sum4(vsz_m0, vsz_m1, vsz_m2, vsz_m3);
            float grz = grz_mid + sorted_sum4(grz_m0, grz_m1, grz_m2, grz_m3);
            vz_new = (1.0f - nu_i) * vsz + fz_i + grz;
            float ivnn = rsqrtf(vx_new * vx_new + vy_new * vy_new + vz_new * vz_new + 1.0f);
            sh_vhnx[tid] = vx_new * ivnn;
            sh_vhny[tid] = vy_new * ivnn;
            sh_vhnz[tid] = vz_new * ivnn;
#else
            float ivnn = rsqrtf(vx_new * vx_new + vy_new * vy_new + 1.0f);
            sh_vhnx[tid] = vx_new * ivnn;
            sh_vhny[tid] = vy_new * ivnn;
#endif
        }
        __syncthreads();

        // Conserved transport Pass 1: sender j = tid computes Z_j across receivers i
        if (active_tis) {
            float vhnx_j = sh_vhnx[tid];
            float vhny_j = sh_vhny[tid];
#if DIM == 3
            float vhnz_j = sh_vhnz[tid];
#endif
            float smax_j = -1e30f;
#pragma unroll 1
            for (int i = 0; i < N_TIS; ++i) {
                float dx = sh_px[P + i] - self_px;
                float dy = wrap_period(sh_py[P + i] - self_py);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(sh_pz[P + i] - self_pz);
                d2 += dz * dz;
                float ivd = (d2 > 1e-12f && i != tid) ? rsqrtf(d2) : 0.0f;
                float dot_ji = ivd * (vhnx_j * dx + vhny_j * dy + vhnz_j * dz);
#else
                float ivd = (d2 > 1e-12f && i != tid) ? rsqrtf(d2) : 0.0f;
                float dot_ji = ivd * (vhnx_j * dx + vhny_j * dy);
#endif
                float sc = lkfl_b[i * N_TIS + tid] + dot_ji + sh_dam[i];
                if (sc > smax_j) smax_j = sc;
            }
            float z_mid = 0.0f;
#pragma unroll 1
            for (int i = 0; i < N_MID; ++i) {
                float dx = sh_px[P + i] - self_px;
                float dy = wrap_period(sh_py[P + i] - self_py);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(sh_pz[P + i] - self_pz);
                d2 += dz * dz;
                float ivd = (d2 > 1e-12f && i != tid) ? rsqrtf(d2) : 0.0f;
                float dot_ji = ivd * (vhnx_j * dx + vhny_j * dy + vhnz_j * dz);
#else
                float ivd = (d2 > 1e-12f && i != tid) ? rsqrtf(d2) : 0.0f;
                float dot_ji = ivd * (vhnx_j * dx + vhny_j * dy);
#endif
                float sc = lkfl_b[i * N_TIS + tid] + dot_ji + sh_dam[i];
                z_mid += expf(sc - smax_j);
            }
            float zm0 = 0.0f, zm1 = 0.0f, zm2 = 0.0f, zm3 = 0.0f;
            for (int m = 0; m < A; ++m) {
                int i = N_MID + m;
                float dx = sh_px[P + i] - self_px;
                float dy = wrap_period(sh_py[P + i] - self_py);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(sh_pz[P + i] - self_pz);
                d2 += dz * dz;
                float ivd = (d2 > 1e-12f && i != tid) ? rsqrtf(d2) : 0.0f;
                float dot_ji = ivd * (vhnx_j * dx + vhny_j * dy + vhnz_j * dz);
#else
                float ivd = (d2 > 1e-12f && i != tid) ? rsqrtf(d2) : 0.0f;
                float dot_ji = ivd * (vhnx_j * dx + vhny_j * dy);
#endif
                float ev = expf((lkfl_b[i * N_TIS + tid] + dot_ji + sh_dam[i]) - smax_j);
                if (m == 0) zm0 = ev;
                else if (m == 1) zm1 = ev;
                else if (m == 2) zm2 = ev;
                else zm3 = ev;
            }
            float Z_j = fmaxf(z_mid + sorted_sum4(zm0, zm1, zm2, zm3), 1e-30f);
            sh_smax[tid] = smax_j;
            sh_rho_div_z[tid] = rho_i / Z_j;
        }
        __syncthreads();

        // Conserved transport Pass 2: receiver i = tid accumulates rho_adv[i]
        float rho_adv_i = 1.0f;
        if (active_tis) {
            float dam_self = sh_dam[tid];
            float ra_mid = 0.0f;
#pragma unroll 1
            for (int j = 0; j < N_MID; ++j) {
                float dx = self_px - sh_px[P + j];
                float dy = wrap_period(self_py - sh_py[P + j]);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(self_pz - sh_pz[P + j]);
                d2 += dz * dz;
                float ivd = (d2 > 1e-12f && j != tid) ? rsqrtf(d2) : 0.0f;
                float dot_ji = ivd * (sh_vhnx[j] * dx + sh_vhny[j] * dy + sh_vhnz[j] * dz);
#else
                float ivd = (d2 > 1e-12f && j != tid) ? rsqrtf(d2) : 0.0f;
                float dot_ji = ivd * (sh_vhnx[j] * dx + sh_vhny[j] * dy);
#endif
                float sc = lkfl_b[j * N_TIS + tid] + dot_ji + dam_self;
                ra_mid += expf(sc - sh_smax[j]) * sh_rho_div_z[j];
            }
            float rm0 = 0.0f, rm1 = 0.0f, rm2 = 0.0f, rm3 = 0.0f;
            for (int m = 0; m < A; ++m) {
                int j = N_MID + m;
                float dx = self_px - sh_px[P + j];
                float dy = wrap_period(self_py - sh_py[P + j]);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(self_pz - sh_pz[P + j]);
                d2 += dz * dz;
                float ivd = (d2 > 1e-12f && j != tid) ? rsqrtf(d2) : 0.0f;
                float dot_ji = ivd * (sh_vhnx[j] * dx + sh_vhny[j] * dy + sh_vhnz[j] * dz);
#else
                float ivd = (d2 > 1e-12f && j != tid) ? rsqrtf(d2) : 0.0f;
                float dot_ji = ivd * (sh_vhnx[j] * dx + sh_vhny[j] * dy);
#endif
                float term = expf((lkfl_b[j * N_TIS + tid] + dot_ji + dam_self) - sh_smax[j]) * sh_rho_div_z[j];
                if (m == 0) rm0 = term;
                else if (m == 1) rm1 = term;
                else if (m == 2) rm2 = term;
                else rm3 = term;
            }
            rho_adv_i = ra_mid + sorted_sum4(rm0, rm1, rm2, rm3);
            m_i = (1.0f - lam_e_i) * m_i + lam_e_i * h_new_i;
            if (plastic && sh_rew_flag) {
                sh_logit_r[tid] = logf(rho_adv_i + 1e-30f) + eta_rho_i * sh_delta * m_i;
            }
        }
        __syncthreads();

        if (plastic && sh_rew_flag && tid == 0) {
            float mlr = -1e30f;
            for (int i = 0; i < N_TIS; ++i) {
                if (sh_logit_r[i] > mlr) mlr = sh_logit_r[i];
            }
            float z_mid = 0.0f;
            for (int i = 0; i < N_MID; ++i) {
                z_mid += expf(sh_logit_r[i] - mlr);
            }
            float zm0 = expf(sh_logit_r[N_MID + 0] - mlr);
            float zm1 = expf(sh_logit_r[N_MID + 1] - mlr);
            float zm2 = expf(sh_logit_r[N_MID + 2] - mlr);
            float zm3 = expf(sh_logit_r[N_MID + 3] - mlr);
            sh_max_lr = mlr;
            sh_z_lr = fmaxf(z_mid + sorted_sum4(zm0, zm1, zm2, zm3), 1e-30f);
        }
        __syncthreads();

        float rho_new_i = rho_adv_i;
        if (plastic && sh_rew_flag && active_tis) {
            rho_new_i = (float)N_TIS * expf(sh_logit_r[tid] - sh_max_lr) / sh_z_lr;
            sh_logit_r[tid] = logf(rho_new_i + 1e-30f) - logf(rho_adv_i + 1e-30f);
        }
#else
        if (active_tis) {
            m_i = (1.0f - lam_e_i) * m_i + lam_e_i * h_new_i;
            if (plastic && sh_rew_flag) {
                sh_logit_r[tid] = eta_rho_i * sh_delta * m_i;
            }
        }
#endif
        __syncthreads();

        // Eq 3: Strictly field-driven local tide / gradient plasticity (zero raw delta * tanh(u))
        float g_field_i = 0.0f;
        if (plastic && sh_rew_flag && active_tis) {
#if USE_FLUID
            float dl_self = sh_logit_r[tid];
            float nb_mid = 0.0f;
#pragma unroll 1
            for (int k = 0; k < N_MID; ++k) {
                nb_mid += kft_T_b[k * N_TIS + tid] * sh_logit_r[k];
            }
            float nb_m0 = kft_T_b[(N_MID + 0) * N_TIS + tid] * sh_logit_r[N_MID + 0];
            float nb_m1 = kft_T_b[(N_MID + 1) * N_TIS + tid] * sh_logit_r[N_MID + 1];
            float nb_m2 = kft_T_b[(N_MID + 2) * N_TIS + tid] * sh_logit_r[N_MID + 2];
            float nb_m3 = kft_T_b[(N_MID + 3) * N_TIS + tid] * sh_logit_r[N_MID + 3];
            float nb_mean = nb_mid + sorted_sum4(nb_m0, nb_m1, nb_m2, nb_m3);
            g_field_i = dl_self - nb_mean;
#else
            float raw_self = sh_logit_r[tid];
            float sum_mid = 0.0f;
#pragma unroll 1
            for (int k = 0; k < N_MID; ++k) {
                sum_mid += sh_logit_r[k];
            }
            float sum_m = sorted_sum4(
                sh_logit_r[N_MID + 0], sh_logit_r[N_MID + 1],
                sh_logit_r[N_MID + 2], sh_logit_r[N_MID + 3]
            );
            g_field_i = raw_self - (sum_mid + sum_m) / (float)N_TIS;
#endif
        }

        if (plastic && active_tis) {
            float le_i = lam_e_i;
            float keep_le = 1.0f - le_i;
            float step_w = eta_w_i * g_field_i;
            int do_upd_z = sh_rew_flag;
            int veto_hit_diag = (collect_diag && do_upd_z && (sh_r_true > 0.5f) && sh_last_veto_hit && (tanh_u_i < -0.05f));
            float wd_sum_i = 0.0f;
            float wd_cnt_i = 0.0f;

#pragma unroll 1
            for (int j = 0; j < N_SRC; ++j) {
                if (j == P + tid) continue;
                int idx = j * N_TIS + tid;
#if USE_FLUID
                float dx = self_px - sh_px[j];
                float dy = wrap_period(self_py - sh_py[j]);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(self_pz - sh_pz[j]);
                d2 += dz * dz;
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float alpha = 1.0f + ivd * (vhx_old * dx + vhy_old * dy + vhz_old * dz);
#else
                float ivd = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float alpha = 1.0f + ivd * (vhx_old * dx + vhy_old * dy);
#endif
#else
                float alpha = 1.0f;
#endif
                float q_ij = alpha * sh_src[j];
                float c_new = keep_le * c_T_b[idx] + le_i * q_ij;
                float e_new = keep_le * e_T_b[idx] + le_i * c_new;
                c_T_b[idx] = c_new;
                e_T_b[idx] = e_new;
                if (do_upd_z) {
                    float z_old = z_T_b[idx];
                    float z_n = z_old + step_w * e_new;
                    z_T_b[idx] = z_n;
                    if (collect_diag) {
                        float az = fabsf(z_n);
                        if (az > d_max_abs_z) d_max_abs_z = az;
                        if (veto_hit_diag && z_old < 0.0f) {
                            wd_sum_i += sh_wscale[tid] * (tanhf(z_n) - tanhf(z_old));
                            wd_cnt_i += 1.0f;
                        }
                    }
                }
            }
            if (collect_diag && veto_hit_diag) {
                sh_u_diag[tid] = wd_sum_i;
                sh_dam[tid] = wd_cnt_i;
            } else if (collect_diag) {
                sh_u_diag[tid] = 0.0f;
                sh_dam[tid] = 0.0f;
            }
        }

        // Sync BEFORE updating shared src/rho/vel for next tick
        __syncthreads();
        if (active_tis) {
            u_i = u_new_i;
            h_i = h_new_i;
            sh_src[P + tid] = h_new_i;
#if USE_FLUID
            rho_i = rho_new_i;
            sh_rho[tid] = rho_new_i;
            vx_i = vx_new;
            vy_i = vy_new;
            sh_vx[tid] = vx_new;
            sh_vy[tid] = vy_new;
            sh_vhx[tid] = sh_vhnx[tid];
            sh_vhy[tid] = sh_vhny[tid];
#if DIM == 3
            vz_i = vz_new;
            sh_vz[tid] = vz_new;
            sh_vhz[tid] = sh_vhnz[tid];
#endif
#endif
        }
        __syncthreads();

        if (collect_diag && tid == 0) {
            if (sh_rew_flag && (sh_r_true > 0.5f) && sh_last_veto_hit) {
                for (int i = 0; i < N_TIS; ++i) {
                    d_wd_sum += sh_u_diag[i];
                    d_wd_cnt += sh_dam[i];
                }
                sh_last_veto_hit = 0;
            }
#if USE_FLUID
            float rm = 0.0f, rmin = 1e9f, vns = 0.0f, vxs = 0.0f;
            for (int i = 0; i < N_TIS; ++i) {
                float rv = sh_rho[i];
                rm += rv;
                if (rv < rmin) rmin = rv;
                float vx_t = sh_vx[i], vy_t = sh_vy[i];
#if DIM == 3
                float vz_t = sh_vz[i];
                vns += sqrtf(vx_t * vx_t + vy_t * vy_t + vz_t * vz_t);
#else
                vns += sqrtf(vx_t * vx_t + vy_t * vy_t);
#endif
                vxs += vx_t;
            }
            float drift = fabsf(rm / (float)N_TIS - 1.0f);
            if (drift > d_mass_max) d_mass_max = drift;
            if (rmin < d_min_rho) d_min_rho = rmin;
            d_vn_sum += vns / (float)N_TIS;
            d_vx_sum += vxs / (float)N_TIS;
#endif
        }
        __syncthreads();
    }

    if (tid == 0) {
        r_bar_mem[b] = sh_r_bar;
        pend_rew_mem[b] = sh_pend_rew;
        reward_sum_mem[b] = sh_r_sum;
        if (collect_diag) {
            diag_inhib_frac_sum[b] += d_in_sum;
            diag_win_upos_sum[b] += d_wup_sum;
            diag_win_cnt[b] += d_wcnt;
            diag_inhib_wdelta_sum[b] += d_wd_sum;
            diag_inhib_wdelta_cnt[b] += d_wd_cnt;
            if (d_mass_max > diag_mass_drift_max[b]) diag_mass_drift_max[b] = d_mass_max;
            if (d_min_rho < diag_min_rho[b]) diag_min_rho[b] = d_min_rho;
            diag_vnorm_sum[b] += d_vn_sum;
            diag_vx_sum[b] += d_vx_sum;
        }
    }
    if (collect_diag && active_tis) {
        sh_rho[tid] = d_max_abs_z;  // reuse shared scratch for warp/block max reduction
    }
    __syncthreads();
    if (collect_diag && tid == 0) {
        float mz = diag_max_abs_z[b];
        for (int i = 0; i < N_TIS; ++i) {
            if (sh_rho[i] > mz) mz = sh_rho[i];
        }
        diag_max_abs_z[b] = mz;
    }

    if (active_tis) {
        u_mem[idx_tis] = u_i;
        h_mem[idx_tis] = h_i;
        m_mem[idx_tis] = m_i;
#if USE_FLUID
        rho_mem[idx_tis] = rho_i;
        int vbase = idx_tis * DIM;
        vel_mem[vbase + 0] = vx_i;
        vel_mem[vbase + 1] = vy_i;
#if DIM == 3
        vel_mem[vbase + 2] = vz_i;
#endif
#endif
    }
}
"""


_TOY_KERNEL_MODULES: dict[tuple[int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}


def _get_toy_rollout_fn(device: torch.device, space_dim: int, use_fluid: bool, dam_only: bool) -> tuple[Any, ctypes.c_void_p]:
    backend = get_minimal_nvrtc_backend()
    dev_idx = 0 if device.index is None else int(device.index)
    uf = 1 if use_fluid else 0
    do = 1 if dam_only else 0
    key = (dev_idx, int(space_dim), uf, do)
    if key not in _TOY_KERNEL_MODULES:
        src_text = _make_toy_flow_kernel_src(space_dim, uf, do).replace("N_tis_val()", "N_TIS")
        src = src_text.encode("ascii")
        unit = f"minimal_flow_toy_d{space_dim}_f{uf}_d{do}.cu".encode("ascii")
        _TOY_KERNEL_MODULES[key] = backend._compile_and_load(dev_idx, src, unit, b"toy_flow_rollout_kernel")
    return backend, _TOY_KERNEL_MODULES[key][1]


def query_toy_kernel_attrs(device: torch.device, *, space_dim: int, use_fluid: bool, dam_only: bool) -> dict[str, int]:
    backend, fn = _get_toy_rollout_fn(device, space_dim, use_fluid, dam_only)
    c_int = ctypes.c_int(0)
    out: dict[str, int] = {}
    for attr_name, attr_id in (("num_regs", 4), ("shared_bytes", 1), ("local_spill_bytes", 3)):
        rc = backend.nvcuda.cuFuncGetAttribute(ctypes.byref(c_int), ctypes.c_int(attr_id), fn)
        out[attr_name] = int(c_int.value) if rc == 0 else -1
    return out


def make_toy_diag_bufs(b_size: int, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "inhib_frac_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "win_upos_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "win_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "inhib_wdelta_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "inhib_wdelta_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "mass_drift_max": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "min_rho": torch.full((b_size,), 1e9, dtype=torch.float32, device=device),
        "vnorm_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "vx_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "max_abs_z": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }


def toy_nvrtc_rollout(
    *,
    b_size: int,
    t_start: int,
    t_end: int,
    plastic: bool = True,
    omit_sensory: bool = False,
    world: DelayedVetoRevisitWorld,
    shuffled_rewards: torch.Tensor | None = None,
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    out_bufs: dict[str, torch.Tensor],
    rec_cm: torch.Tensor | None = None,
    rec_ht: torch.Tensor | None = None,
    diag_bufs: dict[str, torch.Tensor] | None = None,
) -> None:
    dev = world.obs_unit.device
    sd = int(param_bufs["space_dim"])
    use_fluid = bool(param_bufs["use_fluid"])
    dam_only = bool(param_bufs.get("dam_only", 0))
    backend, fn = _get_toy_rollout_fn(dev, sd, use_fluid, dam_only)

    def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(0 if t is None else int(t.data_ptr()))

    obs_u = world.obs_unit.contiguous()
    em_u = world.eval_mask_unit.contiguous()
    rm_u = world.rew_mask_unit.contiguous()
    tgt_u = world.tgt_unit.contiguous()
    tp_u = world.type_unit.contiguous()
    shuf_r = None if shuffled_rewards is None else shuffled_rewards.contiguous()

    rec_m = 1 if (rec_cm is not None and rec_ht is not None) else 0
    col_d = 1 if diag_bufs is not None else 0

    args = [
        ctypes.c_int(int(b_size)),
        ctypes.c_int(int(world.b_unit)),
        ctypes.c_int(int(t_start)),
        ctypes.c_int(int(t_end)),
        ctypes.c_int(1 if plastic else 0),
        ctypes.c_int(1 if omit_sensory else 0),
        ctypes.c_int(1 if shuf_r is not None else 0),
        ctypes.c_int(rec_m),
        ctypes.c_int(col_d),
        _ptr(obs_u),
        _ptr(em_u),
        _ptr(rm_u),
        _ptr(tgt_u),
        _ptr(tp_u),
        _ptr(shuf_r),
        _ptr(state_bufs["u"]),
        _ptr(state_bufs["h"]),
        _ptr(state_bufs["rho"]),
        _ptr(state_bufs["v"]),
        _ptr(state_bufs["m"]),
        _ptr(state_bufs["r_bar"]),
        _ptr(state_bufs["pending_rew"]),
        _ptr(state_bufs["reward_sum"]),
        _ptr(state_bufs["z_T"]),
        _ptr(state_bufs["c_T"]),
        _ptr(state_bufs["e_T"]),
        _ptr(param_bufs["pos_src"]),
        _ptr(param_bufs["lam_u"]),
        _ptr(param_bufs["lam_e"]),
        _ptr(param_bufs["lam_e_mean"]),
        _ptr(param_bufs["nu"]),
        _ptr(param_bufs["eta_w"]),
        _ptr(param_bufs["eta_rho"]),
        _ptr(param_bufs["w_scale"]),
        _ptr(param_bufs["k_syn_hat_T"]),
        _ptr(param_bufs["log_k_fl_mat"]),
        _ptr(param_bufs["k_fl_tilde_T"]),
        _ptr(out_bufs["action"]),
        _ptr(out_bufs["logits"]),
        _ptr(rec_cm),
        _ptr(rec_ht),
        _ptr(None if diag_bufs is None else diag_bufs["inhib_frac_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["win_upos_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["win_cnt"]),
        _ptr(None if diag_bufs is None else diag_bufs["inhib_wdelta_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["inhib_wdelta_cnt"]),
        _ptr(None if diag_bufs is None else diag_bufs["mass_drift_max"]),
        _ptr(None if diag_bufs is None else diag_bufs["min_rho"]),
        _ptr(None if diag_bufs is None else diag_bufs["vnorm_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["vx_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["max_abs_z"]),
    ]
    arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    rc = backend.nvcuda.cuLaunchKernel(fn, int(b_size), 1, 1, 64, 1, 1, 0, stream_ptr, arg_ptrs, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(toy_flow_rollout_kernel) failed: rc={rc}")


# =============================================================================
# 5. Rollout Harness, NES Evolution & Evaluation
# =============================================================================

def _clone_state_bufs(sb: dict[str, Any]) -> dict[str, Any]:
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sb.items()}


def _eval_birth_seeds(train_seed: int, n_reps: int, w_dim: int) -> list[int]:
    b_seeds: list[int] = []
    for rep_idx in range(n_reps):
        for w_idx in range(w_dim):
            b_seeds.append(90_000 + int(train_seed) * 1_000 + rep_idx * 100 + w_idx)
    return b_seeds


def build_eval_boot_buffers(
    spec: ToyArmSpec,
    *,
    genome: torch.Tensor,
    train_seed: int,
    n_reps: int,
    world_eval: DelayedVetoRevisitWorld,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if not spec.bptt_boot:
        return None
    w_dim = world_eval.b_unit
    b_size = n_reps * w_dim
    g_rep = genome[None, :].expand(b_size, spec.dim).contiguous()
    b_seeds = _eval_birth_seeds(train_seed, n_reps, w_dim)
    return run_bptt_cold_start_boot(
        spec, raw_genomes=g_rep, birth_seeds=b_seeds, world=world_eval, device=device
    )


def _rollout_arm(
    spec: ToyArmSpec,
    *,
    raw_genomes: torch.Tensor,
    world: DelayedVetoRevisitWorld,
    n_tile: int,
    birth_seeds: list[int],
    device: torch.device,
    plastic: bool = True,
    omit_sensory: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    record_metrics: bool = False,
    collect_diagnostics: bool = False,
    preboot_buffers: tuple[dict[str, Any], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    b_size = int(raw_genomes.shape[0])
    if b_size != n_tile * world.b_unit or len(birth_seeds) != b_size:
        raise ValueError(f"Batch mismatch: B={b_size}, n_tile*b_unit={n_tile * world.b_unit}, seeds={len(birth_seeds)}")

    if preboot_buffers is not None:
        sb = _clone_state_bufs(preboot_buffers[0])
        pb = preboot_buffers[1]
    elif spec.bptt_boot:
        sb, pb = run_bptt_cold_start_boot(
            spec, raw_genomes=raw_genomes, birth_seeds=birth_seeds, world=world, device=device
        )
    else:
        sb, pb = init_toy_batch(spec, raw_genomes=raw_genomes, birth_seeds=birth_seeds, device=device, compact_only=True)

    ob = {
        "action": torch.zeros((b_size,), dtype=torch.int64, device=device),
        "logits": torch.zeros((b_size, ACTION_DIM), dtype=torch.float32, device=device),
    }
    rec_cm = torch.zeros((T_TOTAL, b_size), dtype=torch.uint8, device=device) if record_metrics else None
    rec_ht = torch.zeros((T_TOTAL, b_size), dtype=torch.uint8, device=device) if record_metrics else None
    diag_bufs = make_toy_diag_bufs(b_size, device) if collect_diagnostics else None

    toy_nvrtc_rollout(
        b_size=b_size,
        t_start=0,
        t_end=T_TOTAL,
        plastic=plastic,
        omit_sensory=omit_sensory,
        world=world,
        shuffled_rewards=shuffled_rewards,
        state_bufs=sb,
        param_bufs=pb,
        out_bufs=ob,
        rec_cm=rec_cm,
        rec_ht=rec_ht,
        diag_bufs=diag_bufs,
    )
    k_start = BPTT_BOOT_TRIALS if spec.bptt_boot else 0
    out: dict[str, Any] = {
        "overall_return_per_org": (sb["reward_sum"] / float(N_TRIALS_TOTAL)).detach().cpu().numpy(),
    }
    if rec_ht is not None:
        out["per_world_metrics"] = world.compute_metrics(rec_hit=rec_ht, k_start_trial=k_start)
    if diag_bufs is not None:
        wcnt = diag_bufs["win_cnt"].clamp_min(1.0)
        wdcnt = diag_bufs["inhib_wdelta_cnt"]
        wd_mean = float("nan") if int((wdcnt > 0).sum().item()) == 0 else float(
            (diag_bufs["inhib_wdelta_sum"][wdcnt > 0] / wdcnt[wdcnt > 0]).mean().item()
        )
        out["diagnostics"] = {
            "inhibited_frac": round(float((diag_bufs["inhib_frac_sum"] / wcnt).mean().item()), 4),
            "winner_u_pos_frac": round(float((diag_bufs["win_upos_sum"] / wcnt).mean().item()), 4),
            "inhib_w_delta_on_veto_hit": round(wd_mean, 6) if math.isfinite(wd_mean) else None,
            "inhib_w_delta_samples": int(wdcnt.sum().item()),
            "max_abs_z": round(float(diag_bufs["max_abs_z"].max().item()), 4),
            "mass_drift_max": round(float(diag_bufs["mass_drift_max"].max().item()), 8),
            "min_rho": round(float(diag_bufs["min_rho"].min().item()), 6) if spec.use_fluid else None,
            "v_norm": round(float((diag_bufs["vnorm_sum"] / float(T_TOTAL)).mean().item()), 4) if spec.use_fluid else 0.0,
            "vx_mean": round(float((diag_bufs["vx_sum"] / float(T_TOTAL)).mean().item()), 4) if spec.use_fluid else 0.0,
        }
    return out


def _eval_cands_dev(
    spec: ToyArmSpec,
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    world_dev: DelayedVetoRevisitWorld,
    device: torch.device,
) -> torch.Tensor:
    n_cands = int(cand_vecs.shape[0])
    n_reps = len(birth_seeds_reps)
    w_dim = world_dev.b_unit
    n_tile = n_cands * n_reps
    g_rep = (
        cand_vecs[:, None, None, :]
        .expand(n_cands, n_reps, w_dim, spec.dim)
        .reshape(n_tile * w_dim, spec.dim)
        .contiguous()
    )
    b_seeds: list[int] = []
    for _ in range(n_cands):
        for bs in birth_seeds_reps:
            for _ in range(w_dim):
                b_seeds.append(int(bs))
    ro = _rollout_arm(spec, raw_genomes=g_rep, world=world_dev, n_tile=n_tile, birth_seeds=b_seeds, device=device)
    rets = torch.from_numpy(ro["overall_return_per_org"]).view(n_cands, n_reps * w_dim)
    return rets.mean(dim=1)


def train_arm_nes(
    spec: ToyArmSpec,
    *,
    train_seed: int,
    world_dev: DelayedVetoRevisitWorld,
    init_pop: int,
    evo_gens: int,
    pop_pairs: int,
    birth_reps: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    t0 = time.perf_counter()
    rng = torch.Generator(device="cpu").manual_seed(20261204 + int(train_seed) * 1009 + sum(ord(c) for c in spec.name))
    base_center = make_toy_init_center(spec)

    z0 = base_center[None, :] + 0.30 * torch.randn((init_pop - 1, spec.dim), generator=rng, dtype=torch.float32)
    init_cands = torch.cat([base_center[None, :], z0], dim=0)
    init_scores = []
    chunk = 1 + 2 * pop_pairs
    for s in range(0, init_pop, chunk):
        e = min(init_pop, s + chunk)
        init_scores.append(
            _eval_cands_dev(
                spec,
                cand_vecs=init_cands[s:e],
                birth_seeds_reps=[5000 + int(train_seed) * 100 + r * 101 for r in range(birth_reps)],
                world_dev=world_dev,
                device=device,
            )
        )
    all_init = torch.cat(init_scores, dim=0)
    best_idx = int(torch.argmax(all_init).item())
    mu = init_cands[best_idx].clone()
    best_center = mu.clone()
    best_score = float(all_init[best_idx].item())
    last_center = mu.clone()
    last_score = best_score
    dev_trace: list[float] = [round(best_score, 4)]

    sigma = torch.full((spec.dim,), 0.28, dtype=torch.float32)
    m_adam = torch.zeros_like(mu)
    v_adam = torch.zeros_like(mu)
    m_sig = torch.zeros_like(mu)
    v_sig = torch.zeros_like(mu)

    n_off = 2 * pop_pairs
    idx_rank = torch.arange(n_off, dtype=torch.float32)
    raw_u = torch.clamp(math.log(n_off / 2.0 + 1.0) - torch.log(idx_rank + 1.0), min=0.0)
    u_weights = raw_u / raw_u.sum() - 1.0 / float(n_off)

    for gen_idx in range(1, evo_gens + 1):
        eps_half = torch.randn((pop_pairs, spec.dim), generator=rng, dtype=torch.float32)
        eps_off = torch.cat([eps_half, -eps_half], dim=0)
        offspring = mu[None, :] + sigma[None, :] * eps_off
        all_cands = torch.cat([mu[None, :], offspring], dim=0)

        b_seeds = [6000 + int(train_seed) * 100 + gen_idx * 17 + r * 101 for r in range(birth_reps)]
        scores = _eval_cands_dev(spec, cand_vecs=all_cands, birth_seeds_reps=b_seeds, world_dev=world_dev, device=device)
        c_score = float(scores[0].item())
        last_center = mu.clone()
        last_score = c_score
        if c_score >= best_score:
            best_score = c_score
            best_center = mu.clone()
        if gen_idx % 10 == 0 or gen_idx == evo_gens:
            dev_trace.append(round(c_score, 4))

        off_scores = scores[1:]
        order = torch.argsort(off_scores, descending=True)
        w_vec = torch.zeros_like(off_scores)
        w_vec[order] = u_weights

        g_mu = sigma * (w_vec[:, None] * eps_off).sum(dim=0)
        g_sig = sigma * (w_vec[:, None] * (eps_off * eps_off - 1.0)).sum(dim=0)

        b1, b2, eps_a = 0.90, 0.99, 1e-8
        m_adam = b1 * m_adam + (1.0 - b1) * g_mu
        v_adam = b2 * v_adam + (1.0 - b2) * (g_mu * g_mu)
        m_hat = m_adam / (1.0 - b1 ** float(gen_idx))
        v_hat = v_adam / (1.0 - b2 ** float(gen_idx))
        mu = mu + 0.09 * (m_hat / (torch.sqrt(v_hat) + eps_a))

        m_sig = b1 * m_sig + (1.0 - b1) * g_sig
        v_sig = b2 * v_sig + (1.0 - b2) * (g_sig * g_sig)
        ms_hat = m_sig / (1.0 - b1 ** float(gen_idx))
        vs_hat = v_sig / (1.0 - b2 ** float(gen_idx))
        sigma = torch.clamp(sigma * torch.exp(0.06 * (ms_hat / (torch.sqrt(vs_hat) + eps_a))), 0.03, 1.25)

    ver_b = [8000 + int(train_seed) * 100 + r * 101 for r in range(birth_reps)]
    ver_scores = _eval_cands_dev(
        spec, cand_vecs=torch.stack([best_center, last_center], dim=0), birth_seeds_reps=ver_b, world_dev=world_dev, device=device
    )
    use_best = float(ver_scores[0].item()) >= float(ver_scores[1].item())
    selected = (best_center if use_best else last_center).detach().cpu()
    elapsed = time.perf_counter() - t0
    return selected, {
        "train_sec": round(elapsed, 2),
        "init_best": round(float(all_init[best_idx].item()), 5),
        "best_center_score": round(best_score, 5),
        "last_center_score": round(last_score, 5),
        "final_dev_score": round(float(ver_scores[0 if use_best else 1].item()), 5),
        "selected_stage": "best" if use_best else "last",
        "dev_trace": dev_trace,
    }


def evaluate_arm_eval_worlds(
    spec: ToyArmSpec,
    *,
    genome: torch.Tensor,
    train_seed: int,
    n_reps: int,
    world_eval: DelayedVetoRevisitWorld,
    device: torch.device,
    plastic: bool = True,
    omit_sensory: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    collect_diagnostics: bool = True,
    preboot_buffers: tuple[dict[str, Any], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    w_dim = world_eval.b_unit
    b_size = n_reps * w_dim
    g_rep = genome[None, :].expand(b_size, spec.dim).contiguous()
    b_seeds = _eval_birth_seeds(train_seed, n_reps, w_dim)
    ro = _rollout_arm(
        spec,
        raw_genomes=g_rep,
        world=world_eval,
        n_tile=n_reps,
        birth_seeds=b_seeds,
        device=device,
        plastic=plastic,
        omit_sensory=omit_sensory,
        shuffled_rewards=shuffled_rewards,
        record_metrics=True,
        collect_diagnostics=collect_diagnostics,
        preboot_buffers=preboot_buffers,
    )
    per_org = ro["per_world_metrics"]
    keys = list(per_org[0].keys())
    per_world: list[dict[str, Any]] = []
    for w_idx, w_seed in enumerate(world_eval.seeds):
        rows = [per_org[rep_idx * w_dim + w_idx] for rep_idx in range(n_reps)]
        row_out: dict[str, Any] = {"world_seed": int(w_seed)}
        for mk in keys:
            vals = [float(r[mk]) for r in rows if math.isfinite(float(r[mk]))]
            row_out[mk] = float(np.mean(vals)) if vals else float("nan")
        per_world.append(row_out)

    seed_mean: dict[str, float] = {}
    for mk in keys:
        vals = [float(r[mk]) for r in per_world if math.isfinite(float(r[mk]))]
        seed_mean[mk] = round(float(np.mean(vals)), 5) if vals else float("nan")

    return {
        "per_world": per_world,
        "seed_mean": seed_mean,
        "diagnostics": ro.get("diagnostics", {}),
    }


# =============================================================================
# 6. Verification Suite (--verify) & Full Experiment (--run)
# =============================================================================

def run_verify(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        raise RuntimeError("--verify requires CUDA")
    out: dict[str, Any] = {}

    # 1. Kernel attributes across all 4 active variants -> must have 0 register spills
    attrs: dict[str, dict[str, int]] = {}
    for tag, sd, uf, do in (
        ("3D_NoFluid", 3, False, False),
        ("3D_Fluid_Full", 3, True, False),
        ("3D_Fluid_Dam", 3, True, True),
        ("2D_Fluid_Dam", 2, True, True),
    ):
        at = query_toy_kernel_attrs(device, space_dim=sd, use_fluid=uf, dam_only=do)
        attrs[tag] = at
        assert at["local_spill_bytes"] == 0, f"{tag} spilled {at['local_spill_bytes']} bytes"
    out["kernel_attrs"] = attrs

    # 1b. Verify symmetric mu == 0.5 at init and strict l_syn < l_field invariant
    geom_checks: dict[str, Any] = {}
    for arm_name in ("MultiNuclei_3D_Fluid_Full", "MultiNuclei_3D_Fluid_Dam", "MultiNuclei_2D_Fluid_Dam", "Uniform_3D_Fluid_Dam"):
        sp = ARM_BY_NAME[arm_name]
        gc = make_toy_init_center(sp)
        dec_c = decode_toy_genome(sp, gc)
        for nd in dec_c["nuclei"]:
            assert float((nd["mu"] - 0.5).abs().max().item()) <= 1e-6, f"{arm_name} mu != 0.5"
        rng_g = torch.Generator(device="cpu").manual_seed(1234 + len(arm_name))
        gp = gc[None, :] + 1.5 * torch.randn((8, sp.dim), generator=rng_g)
        _, pbp = init_toy_batch(sp, raw_genomes=gp, birth_seeds=list(range(8)), device=device, compact_only=False)
        min_dl = float((pbp["l_fl_tis"] - pbp["l_syn_tis"]).min().item())
        assert min_dl > 0.0, f"{arm_name} violated l_syn < l_field: min_diff={min_dl}"
        geom_checks[arm_name] = {"min_l_field_minus_l_syn": round(min_dl, 6)}
    out["genome_invariants"] = geom_checks

    # 2. Pure-FP32 PyTorch vs NVRTC CUDA parity over T=60 and full T=2700 continuous ticks
    w_dev = DelayedVetoRevisitWorld(DEV_TOY_SEEDS[:2], split="dev", device=device)
    parity: dict[str, Any] = {}
    for arm_name in ("MultiNuclei_3D_Fluid_Full", "MultiNuclei_3D_Fluid_Dam", "MultiNuclei_2D_Fluid_Dam", "MultiNuclei_3D_NoFluid"):
        spec = ARM_BY_NAME[arm_name]
        rng = torch.Generator(device="cpu").manual_seed(777)
        g = make_toy_init_center(spec)[None, :] + 0.15 * torch.randn((4, spec.dim), generator=rng)
        b_seeds = [11, 12, 13, 14]

        sb_c60, pb_c60 = init_toy_batch(spec, raw_genomes=g, birth_seeds=b_seeds, device=device, compact_only=True)
        ob_c60 = {"action": torch.zeros((4,), dtype=torch.int64, device=device), "logits": torch.zeros((4, ACTION_DIM), dtype=torch.float32, device=device)}
        rec_cm_c60 = torch.zeros((T_TOTAL, 4), dtype=torch.uint8, device=device)
        rec_ht_c60 = torch.zeros((T_TOTAL, 4), dtype=torch.uint8, device=device)
        toy_nvrtc_rollout(
            b_size=4, t_start=0, t_end=60, plastic=True, omit_sensory=False,
            world=w_dev, state_bufs=sb_c60, param_bufs=pb_c60, out_bufs=ob_c60, rec_cm=rec_cm_c60, rec_ht=rec_ht_c60
        )

        sb_c, pb_c = init_toy_batch(spec, raw_genomes=g, birth_seeds=b_seeds, device=device, compact_only=True)
        ob_c = {"action": torch.zeros((4,), dtype=torch.int64, device=device), "logits": torch.zeros((4, ACTION_DIM), dtype=torch.float32, device=device)}
        rec_cm_c = torch.zeros((T_TOTAL, 4), dtype=torch.uint8, device=device)
        rec_ht_c = torch.zeros((T_TOTAL, 4), dtype=torch.uint8, device=device)
        toy_nvrtc_rollout(
            b_size=4, t_start=0, t_end=T_TOTAL, plastic=True, omit_sensory=False,
            world=w_dev, state_bufs=sb_c, param_bufs=pb_c, out_bufs=ob_c, rec_cm=rec_cm_c, rec_ht=rec_ht_c
        )

        sb_p, pb_p = init_toy_batch(spec, raw_genomes=g, birth_seeds=b_seeds, device=device, compact_only=False)
        ob_p = {"action": torch.zeros((4,), dtype=torch.int64, device=device), "logits": torch.zeros((4, ACTION_DIM), dtype=torch.float32, device=device)}
        rec_ht_p = torch.zeros((T_TOTAL, 4), dtype=torch.uint8, device=device)
        mass_drift_p = 0.0
        min_rho_p = 1e9
        logits_60 = 0.0
        z60_diff = 0.0
        rho_60 = 0.0
        v_60 = 0.0
        hit60_mis = 0
        for t in range(T_TOTAL):
            xt = torch.cat([w_dev.obs_unit[t], w_dev.obs_unit[t]], dim=0)
            em = torch.cat([w_dev.eval_mask_unit[t], w_dev.eval_mask_unit[t]], dim=0)
            rm = torch.cat([w_dev.rew_mask_unit[t], w_dev.rew_mask_unit[t]], dim=0)
            tt = torch.cat([w_dev.tgt_unit[t], w_dev.tgt_unit[t]], dim=0)
            _, hb = step_toy_tick_pytorch(
                x_t=xt, eval_mask_t=em, rew_mask_t=rm, tgt_t=tt, shuf_rew_t=None,
                plastic=True, omit_sensory=False, state_bufs=sb_p, param_bufs=pb_p, out_bufs=ob_p
            )
            rec_ht_p[t] = hb.to(torch.uint8)
            if t == 59:
                logits_60 = float((ob_c60["logits"] - ob_p["logits"]).abs().max().item())
                z60_diff = float((sb_c60["z_T"] - sb_p["z"].transpose(1, 2)).abs().max().item())
                rho_60 = float((sb_c60["rho"] - sb_p["rho"]).abs().max().item())
                v_60 = float((sb_c60["v"] - sb_p["v"]).abs().max().item())
                hit60_mis = int((rec_ht_c60[:60] != rec_ht_p[:60]).sum().item())
                assert torch.allclose(ob_c60["logits"], ob_p["logits"], atol=1e-5, rtol=1e-5)
                assert torch.allclose(sb_c60["v"], sb_p["v"], atol=1e-5, rtol=1e-5)
                assert z60_diff <= 1e-5 and rho_60 <= 1e-5 and hit60_mis == 0
            if spec.use_fluid:
                dr = float((sb_p["rho"].mean(dim=-1) - 1.0).abs().max().item())
                mr = float(sb_p["rho"].min().item())
                if dr > mass_drift_p:
                    mass_drift_p = dr
                if mr < min_rho_p:
                    min_rho_p = mr

        logits_diff = float((ob_c["logits"] - ob_p["logits"]).abs().max().item())
        z_diff = float((sb_c["z_T"] - sb_p["z"].transpose(1, 2)).abs().max().item())
        w_c = pb_c["w_scale"][:, None, :] * torch.tanh(sb_c["z_T"])
        w_p = (pb_p["w_scale"][:, :, None] * torch.tanh(sb_p["z"])).transpose(1, 2)
        w_diff = float((w_c - w_p).abs().max().item())
        rho_diff = float((sb_c["rho"] - sb_p["rho"]).abs().max().item())
        v_diff = float((sb_c["v"] - sb_p["v"]).abs().max().item())
        rew_diff = float((sb_c["reward_sum"] - sb_p["reward_sum"]).abs().max().item())
        hit_mis = int((rec_ht_c != rec_ht_p).sum().item())
        act_mis = int((ob_c["action"] != ob_p["action"]).sum().item())

        assert (
            torch.isfinite(ob_c["logits"]).all()
            and torch.isfinite(sb_c["z_T"]).all()
            and torch.isfinite(sb_c["rho"]).all()
            and torch.isfinite(sb_c["v"]).all()
        )
        if arm_name != "MultiNuclei_3D_Fluid_Full":
            assert logits_diff <= 1e-5 and z_diff <= 2e-4 and rho_diff <= 1e-5 and v_diff <= 1e-5
            assert rew_diff == 0.0 and hit_mis == 0 and act_mis == 0
        if spec.use_fluid:
            assert mass_drift_p <= 1e-5 and min_rho_p > 0.0
        parity[arm_name] = {
            "logits_diff": round(logits_diff, 9),
            "logits60_diff": round(logits_60, 9),
            "hit60_mis": hit60_mis,
            "z_diff": round(z_diff, 9),
            "z60_diff": round(z60_diff, 9),
            "w_diff": round(w_diff, 9),
            "rho_diff": round(rho_diff, 9),
            "v_diff": round(v_diff, 9),
            "v60_diff": round(v_60, 9),
            "rew_diff": rew_diff,
            "hit_mis": hit_mis,
            "act_mis": act_mis,
            "t2700_chaotic_lyapunov": arm_name == "MultiNuclei_3D_Fluid_Full",
            "mass_drift_max": round(mass_drift_p, 8) if spec.use_fluid else 0.0,
            "min_rho": round(min_rho_p, 6) if spec.use_fluid else 1.0,
        }
    out["pytorch_cuda_parity"] = parity

    # 3. Exact 0.0 Dual (Sensory + Motor) Permutation Equivariance on all 4 archetypes
    perm_out: dict[str, float] = {}
    pp = torch.tensor([2, 0, 3, 1], dtype=torch.long, device=device)
    ap = torch.tensor([3, 1, 0, 2], dtype=torch.long, device=device)
    w_perm = w_dev.clone_with_permutations(port_perm=pp, action_perm=ap)
    for arm_name in ("MultiNuclei_3D_Fluid_Full", "MultiNuclei_3D_Fluid_Dam", "MultiNuclei_2D_Fluid_Dam", "MultiNuclei_3D_NoFluid"):
        spec = ARM_BY_NAME[arm_name]
        g = make_toy_init_center(spec)[None, :].expand(4, spec.dim).clone()
        sb1, pb1 = init_toy_batch(spec, raw_genomes=g, birth_seeds=[21, 22, 23, 24], device=device, compact_only=True)
        sb2, pb2 = permute_toy_batch(sb1, pb1, port_perm=pp, action_perm=ap)
        ob1 = {"action": torch.zeros((4,), dtype=torch.int64, device=device), "logits": torch.zeros((4, ACTION_DIM), dtype=torch.float32, device=device)}
        ob2 = {"action": torch.zeros((4,), dtype=torch.int64, device=device), "logits": torch.zeros((4, ACTION_DIM), dtype=torch.float32, device=device)}
        toy_nvrtc_rollout(b_size=4, t_start=0, t_end=T_TOTAL, plastic=True, omit_sensory=False, world=w_dev, state_bufs=sb1, param_bufs=pb1, out_bufs=ob1)
        toy_nvrtc_rollout(b_size=4, t_start=0, t_end=T_TOTAL, plastic=True, omit_sensory=False, world=w_perm, state_bufs=sb2, param_bufs=pb2, out_bufs=ob2)
        d_log = float((ob1["logits"][:, ap] - ob2["logits"]).abs().max().item())
        d_rho = float((sb1["rho"][:, N_MID + ap] - sb2["rho"][:, N_MID:]).abs().max().item())
        d_rew = float((sb1["reward_sum"] - sb2["reward_sum"]).abs().max().item())
        assert d_log == 0.0 and d_rho == 0.0 and d_rew == 0.0, f"{arm_name} perm diff {d_log}/{d_rho}/{d_rew}"
        perm_out[arm_name] = max(d_log, d_rho, d_rew)
    out["dual_perm_max_diff"] = perm_out

    # 4. Omit sensory random baseline + smoke timing at B = 264, T = 2700 + BPTT sanity
    w_full_dev = DelayedVetoRevisitWorld(DEV_TOY_SEEDS, split="dev", device=device)
    smoke_sec: dict[str, float] = {}
    omit_acc: dict[str, float] = {}
    b_smoke = (1 + 2 * DEFAULT_POP_PAIRS) * DEFAULT_BIRTH_REPS * w_full_dev.b_unit
    for spec in EVOLVED_ARMS:
        g_sm = make_toy_init_center(spec)[None, :].expand(b_smoke, spec.dim).clone()
        seeds_sm = [100 + i % 8 for i in range(b_smoke)]
        # warmup
        _rollout_arm(spec, raw_genomes=g_sm, world=w_full_dev, n_tile=b_smoke // 4, birth_seeds=seeds_sm, device=device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _rollout_arm(spec, raw_genomes=g_sm, world=w_full_dev, n_tile=b_smoke // 4, birth_seeds=seeds_sm, device=device)
        torch.cuda.synchronize(device)
        smoke_sec[spec.name] = round(time.perf_counter() - t0, 4)

        g_om = make_toy_init_center(spec)[None, :].expand(8, spec.dim).clone()
        ro_om = _rollout_arm(
            spec, raw_genomes=g_om, world=w_full_dev, n_tile=2, birth_seeds=list(range(8)),
            device=device, omit_sensory=True, record_metrics=True
        )
        omit_acc[spec.name] = round(float(np.mean([m["overall_acc"] for m in ro_om["per_world_metrics"]])), 4)

    # Quick BPTT boot verify on 4 eval worlds x 1 rep (must preserve non-zero v and non-unit rho)
    w_ev_sub = DelayedVetoRevisitWorld(EVAL_TOY_SEEDS[:4], split="eval", device=device)
    sp_boot = ARM_BY_NAME["MultiNuclei_3D_Fluid_Dam_BPTTBoot"]
    g_boot = make_toy_init_center(sp_boot)[None, :].expand(4, sp_boot.dim).clone()
    t_b0 = time.perf_counter()
    boot_sub = run_bptt_cold_start_boot(sp_boot, raw_genomes=g_boot, birth_seeds=[1, 2, 3, 4], world=w_ev_sub, device=device)
    boot_v_absmax = float(boot_sub[0]["v"].abs().max().item())
    boot_rho_dev = float((boot_sub[0]["rho"] - 1.0).abs().max().item())
    assert boot_v_absmax > 1e-4 and boot_rho_dev > 1e-4, f"BPTTBoot failed to preserve flow: v={boot_v_absmax}, rho_dev={boot_rho_dev}"
    ro_boot = _rollout_arm(
        sp_boot,
        raw_genomes=g_boot,
        world=w_ev_sub, n_tile=1, birth_seeds=[1, 2, 3, 4], device=device, record_metrics=True, collect_diagnostics=True,
        preboot_buffers=boot_sub,
    )
    torch.cuda.synchronize(device)
    out["bptt_boot_verify"] = {
        "wall_sec_4eval": round(time.perf_counter() - t_b0, 3),
        "preserved_v_absmax": round(boot_v_absmax, 5),
        "preserved_rho_dev": round(boot_rho_dev, 5),
        "era0_late_acc": round(float(np.mean([m["era0_late_acc"] for m in ro_boot["per_world_metrics"]])), 4),
        "diagnostics": ro_boot["diagnostics"],
    }
    out["omit_sensory_acc"] = omit_acc
    out["smoke_sec_per_gen_B264"] = smoke_sec
    return out


def run_benchmark(device: torch.device, *, out_path: Path, seeds_override: tuple[int, ...] | None = None) -> dict[str, Any]:
    if device.type != "cuda":
        raise RuntimeError("--run requires CUDA")
    t_total_start = time.perf_counter()

    verify_info = run_verify(device)
    smoke_sum = sum(verify_info["smoke_sec_per_gen_B264"].values())
    if seeds_override is not None:
        train_seeds = seeds_override
    else:
        max_arm_s = max(verify_info["smoke_sec_per_gen_B264"].values())
        train_seeds = (0, 1) if max_arm_s <= 0.45 else (0,)
    print(f"[verify OK] smoke per-arm s/gen={verify_info['smoke_sec_per_gen_B264']} -> sum={smoke_sum:.2f}s | train_seeds={train_seeds}")

    reg = _ToyWorldRegistry(device)
    w_dev = reg.get("dev")
    w_eval = reg.get("eval")

    train_logs: dict[str, dict[str, Any]] = {a.name: {} for a in EVOLVED_ARMS}
    trained_genomes: dict[str, dict[int, torch.Tensor]] = {a.name: {} for a in EVOLVED_ARMS}
    decoded_genomes: dict[str, dict[str, Any]] = {a.name: {} for a in EVOLVED_ARMS}

    print(f"\n=== Phase 1: NES Evolution (gens={DEFAULT_EVO_GENS}, B=264, N_mid={N_MID}, T={T_TOTAL}) ===")
    for spec in EVOLVED_ARMS:
        for ts in train_seeds:
            sel_g, tlog = train_arm_nes(
                spec,
                train_seed=ts,
                world_dev=w_dev,
                init_pop=DEFAULT_INIT_POP,
                evo_gens=DEFAULT_EVO_GENS,
                pop_pairs=DEFAULT_POP_PAIRS,
                birth_reps=DEFAULT_BIRTH_REPS,
                device=device,
            )
            trained_genomes[spec.name][ts] = sel_g
            train_logs[spec.name][str(ts)] = tlog
            decoded_genomes[spec.name][str(ts)] = summarize_decoded_nuclei(spec, sel_g)
            print(
                f"  [{spec.name:24s}] seed={ts} ({tlog['train_sec']:5.1f}s, {tlog['selected_stage']:4s}) "
                f"dev={tlog['final_dev_score']:+.4f} trace={tlog['dev_trace']}"
            )

    print(f"\n=== Phase 2: Blind EVAL ({len(EVAL_TOY_SEEDS)} unseen worlds x {DEFAULT_EVAL_REPS} reps) ===")
    eval_per_arm_seed: dict[str, dict[str, Any]] = {a.name: {} for a in ARMS}
    eval_world_vectors: dict[str, dict[str, list[float]]] = {a.name: {} for a in ARMS}
    eval_summary: dict[str, Any] = {}
    causal_controls: dict[str, Any] = {}

    for spec in ARMS:
        boot0: tuple[dict[str, Any], dict[str, Any]] | None = None
        for ts in train_seeds:
            g = trained_genomes[spec.base_arm or spec.name][ts]
            pre_b = None
            if spec.bptt_boot and ts == train_seeds[0]:
                boot0 = build_eval_boot_buffers(
                    spec, genome=g, train_seed=ts, n_reps=DEFAULT_EVAL_REPS, world_eval=w_eval, device=device
                )
                pre_b = boot0
            ev = evaluate_arm_eval_worlds(
                spec, genome=g, train_seed=ts, n_reps=DEFAULT_EVAL_REPS, world_eval=w_eval, device=device,
                collect_diagnostics=True, preboot_buffers=pre_b,
            )
            eval_per_arm_seed[spec.name][str(ts)] = ev
            sm = ev["seed_mean"]
            dg = ev["diagnostics"]
            print(
                f"  [{spec.name:33s}] s={ts}: ov={sm['overall_acc']:.4f} | "
                f"E0={sm['era0_late_acc']:.3f} E1={sm['era1_late_acc']:.3f} E2={sm['era2_late_acc']:.3f} | "
                f"Pos={sm['pos_acc_all']:.3f} Veto={sm['veto_acc_all']:.3f} | "
                f"rev4={sm['rev4']:.3f} rev8={sm['rev8']:.3f} | "
                f"u<0={dg['inhibited_frac']:.2f} vx={dg['vx_mean']:+.3f} dW_veto={dg['inhib_w_delta_on_veto_hit']}"
            )

        # Aggregate world vectors averaged over train_seeds for 12-world paired stats
        metric_keys = list(eval_per_arm_seed[spec.name][str(train_seeds[0])]["seed_mean"].keys())
        world_vecs: dict[str, list[float]] = {mk: [] for mk in metric_keys}
        for w_idx in range(len(EVAL_TOY_SEEDS)):
            for mk in metric_keys:
                vals_s = [float(eval_per_arm_seed[spec.name][str(ts)]["per_world"][w_idx][mk]) for ts in train_seeds]
                world_vecs[mk].append(float(np.mean(vals_s)))
        eval_world_vectors[spec.name] = world_vecs
        eval_summary[spec.name] = {mk: _summarize_vector(world_vecs[mk]) for mk in metric_keys}

        # Causal controls (on seed 0, reusing precomputed boot0 when bptt_boot):
        # omit_sensory, static/no_plasticity, shuffled_rewards
        g0 = trained_genomes[spec.base_arm or spec.name][train_seeds[0]]
        ctrl_omit = evaluate_arm_eval_worlds(
            spec, genome=g0, train_seed=train_seeds[0], n_reps=DEFAULT_EVAL_REPS, world_eval=w_eval, device=device,
            omit_sensory=True, collect_diagnostics=False, preboot_buffers=boot0,
        )
        ctrl_nopl = evaluate_arm_eval_worlds(
            spec, genome=g0, train_seed=train_seeds[0], n_reps=DEFAULT_EVAL_REPS, world_eval=w_eval, device=device,
            plastic=False, collect_diagnostics=False, preboot_buffers=boot0,
        )
        rng_shuf = torch.Generator(device="cpu").manual_seed(9991)
        b_shuf = DEFAULT_EVAL_REPS * w_eval.b_unit
        shuf_r = (torch.randint(0, 2, (T_TOTAL, b_shuf), generator=rng_shuf, dtype=torch.float32) * 2.0 - 1.0).to(device)
        ctrl_shuf = evaluate_arm_eval_worlds(
            spec, genome=g0, train_seed=train_seeds[0], n_reps=DEFAULT_EVAL_REPS, world_eval=w_eval, device=device,
            shuffled_rewards=shuf_r, collect_diagnostics=False, preboot_buffers=boot0,
        )
        causal_controls[spec.name] = {
            "omit_sensory": ctrl_omit["seed_mean"]["overall_acc"],
            "no_plasticity": ctrl_nopl["seed_mean"]["overall_acc"],
            "shuffled_rewards": ctrl_shuf["seed_mean"]["overall_acc"],
        }

    # Paired Holm-corrected contrasts on overall_acc across the 12 blind EVAL worlds
    paired_contrasts: dict[str, Any] = {}
    p_raw_map: dict[str, float] = {}
    for a_name, b_name in PAIRED_CONTRASTS:
        key = f"{a_name}__vs__{b_name}"
        cmp_ov = _paired_comparison(eval_world_vectors[a_name]["overall_acc"], eval_world_vectors[b_name]["overall_acc"])
        cmp_veto = _paired_comparison(eval_world_vectors[a_name]["veto_acc_all"], eval_world_vectors[b_name]["veto_acc_all"])
        cmp_e1 = _paired_comparison(eval_world_vectors[a_name]["era1_late_acc"], eval_world_vectors[b_name]["era1_late_acc"])
        paired_contrasts[key] = {"overall_acc": cmp_ov, "veto_acc_all": cmp_veto, "era1_late_acc": cmp_e1}
        p_raw_map[key] = float(cmp_ov["p_exact"])
    holm_map = holm_bonferroni_adjust(p_raw_map)
    for k, hv in holm_map.items():
        paired_contrasts[k]["overall_acc"]["p_holm"] = round(float(hv), 6)

    result = {
        "protocol": "minimal_flow_toy_v2_field_driven",
        "wall_sec": round(time.perf_counter() - t_total_start, 2),
        "config": {
            "N_mid": N_MID,
            "P": PORT_DIM,
            "A": ACTION_DIM,
            "N_nuclei": N_NUCLEI,
            "D_trial": D_TRIAL,
            "n_trials_total": N_TRIALS_TOTAL,
            "T_total": T_TOTAL,
            "bptt_boot_trials": BPTT_BOOT_TRIALS,
            "train_seeds": list(train_seeds),
            "dev_worlds": list(DEV_TOY_SEEDS),
            "eval_worlds": list(EVAL_TOY_SEEDS),
            "evo_gens": DEFAULT_EVO_GENS,
            "init_pop": DEFAULT_INIT_POP,
            "pop_pairs": DEFAULT_POP_PAIRS,
            "birth_reps": DEFAULT_BIRTH_REPS,
            "eval_reps": DEFAULT_EVAL_REPS,
        },
        "verify": verify_info,
        "train_logs": train_logs,
        "decoded_genomes": decoded_genomes,
        "eval_summary": eval_summary,
        "eval_per_arm_seed": {
            arm: {s: {"seed_mean": v["seed_mean"], "diagnostics": v["diagnostics"]} for s, v in sv.items()}
            for arm, sv in eval_per_arm_seed.items()
        },
        "causal_controls": causal_controls,
        "paired_contrasts": paired_contrasts,
    }
    _save_json_atomic(result, out_path)
    print(f"\nSaved toy results ({result['wall_sec']:.1f}s) -> {out_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Patch 3-Equation Conserved Spatial Flow Toy Verification")
    parser.add_argument("--verify", action="store_true", help="Run NVRTC kernel spill, FP32 parity, perm & smoke verify")
    parser.add_argument("--run", action="store_true", help="Run full 6-arm toy evolution + blind evaluation")
    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_PATH))
    args = parser.parse_args()

    dev = torch.device(args.device)
    if args.verify and not args.run:
        res = run_verify(dev)
        print(json.dumps(res, indent=2))
    elif args.run:
        run_benchmark(dev, out_path=Path(args.out))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
