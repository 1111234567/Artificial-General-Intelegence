"""Controlled benchmark probe for Readout-Free Unified Spatial Tissue (`N_tot = 64`).

Tests whether eliminating the privileged `W_MI` readout layer completely—and replacing it with
one unified spatial local tissue (`I` + boundary `M`), sparse `u_rms_pos` competition, slow
fatigue `theta`, edge-local bias-corrected RMS, and PCG Rademacher node perturbation (`dh`)—
achieves genuine internal causal learning (`SNR > 1.0`, beating `RF_MotorOnly`) and cross-era
memory retention (`rev4`/`rev8`) over longer lifetimes (`T=3600`) and evolution (`evo_gens=75`):
  - `mirror_s`      (`P=16, A=4, T=1080`,  StructuredRevisitWorld, baseline comparison scale)
  - `mirror_s_long` (`P=16, A=4, T=3600`,  StructuredRevisitWorld, 3.3x longer lifetime)
  - `mirror_b4`     (`P=16, A=4, T=3600`,  RotatingSubspace4ClassWorld: 13/16 distractors,
                     4 balanced actions -> blind-exclusion ceiling is strictly 0.25)

Six equal-budget arms (`init_pop=128, evo_gens=75, pop_pairs=16, birth_reps=2, eval_reps=4`):
  1. `RF_Blueprint_NP`        (G=4 blueprint + node perturbation + slow fatigue + edge RMS)
  2. `RF_Blueprint_Hebb`      (G=4 blueprint + pure Hebbian h_i + slow fatigue + edge RMS)
  3. `RF_MotorOnly`           (60 internal neurons frozen lr=0, only 4 motor units plastic)
  4. `RF_Blueprint_NoFatigue` (eta_fat = 0 ablation)
  5. `RF_Uniform_NP`          (space-free uniform topology + node perturbation + edge RMS)
  6. `V2_Full_18`             (1-hop symmetric e-prop + Q-TD + Adam reference ceiling)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from experiments.continual_benchmark.stats import (
    _t_crit_95,
    benjamini_hochberg_adjust,
    holm_bonferroni_adjust,
)
from experiments.genomic_agent.litmus_worlds import _fit_ridge_eval
from experiments.genomic_agent.minimal_ablation_study import (
    _fmt4,
    _paired_comparison,
    _save_ckpt_atomic,
    _save_json_atomic,
    _summarize_vector,
)
from experiments.genomic_agent.minimal_v2_benchmark import (
    ARM_BY_NAME as V2_ARM_BY_NAME,
    V2_W_CAP,
    decode_v2_genome,
    init_benchmark_arm_batch,
    make_arm_init_center as make_v2_init_center,
)
from experiments.genomic_agent.minimal_v2_kernel import minimal_v2_nvrtc_step, permute_v2_state_and_params
from experiments.genomic_agent.organism import sample_gumbel_stream
from experiments.genomic_agent.readout_free_kernel import (
    init_readout_free_batch,
    permute_readout_free_state_and_params,
    readout_free_nvrtc_rollout,
)
from experiments.genomic_agent.spatial_local_kernel import DEFAULT_W_CAP, query_kernel_attributes, unpack_u32_masks
from experiments.genomic_agent.spatial_local_probe import (
    StructuredRevisitConfig,
    StructuredRevisitWorld,
    _get_v2_rollout_fn,
    _sample_structured_rules,
    calibrate_mirror_s_oracle,
    init_v2_compact_batch,
    v2_nvrtc_rollout,
)
from experiments.genomic_agent.v3_organism import _first_k_commit_hits
from experiments.genomic_agent.world import DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS, _check_world_seed_split

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "readout-free-probe"
DEFAULT_OUT_PATH = DATA_DIR / "readout_free_probe_20seed.json"
DEFAULT_CKPT_PATH = DATA_DIR / "readout_free_probe_ckpt.pt"

DEFAULT_TRAIN_SEEDS: tuple[int, ...] = (0, 1)
DEFAULT_NEURONS: int = 64
DEFAULT_INIT_POP: int = 128
DEFAULT_POP_PAIRS: int = 16  # (1 + 2*16) * 2 * 5 = 330 orgs
DEFAULT_BIRTH_REPS: int = 2
DEFAULT_EVO_GENS: int = 75
DEFAULT_EVAL_REPS: int = 4
DEFAULT_K_INNER: int = 2

WORLD_TAGS: tuple[str, ...] = ("mirror_s", "mirror_s_long", "mirror_b4")
SCALE_NEURONS: tuple[int, ...] = (32, 48, 64, 96, 128)
PROBE_METRICS: tuple[str, ...] = (
    "overall_return",
    "commit_acc",
    "era0_late_acc",
    "era1_late_acc",
    "post_switch_acc",
    "post_switch_return",
    "revisit_first4_acc",
    "revisit_first8_acc",
)
SEED_SUMMARY_METRICS: tuple[str, ...] = (
    "overall_return",
    "commit_acc",
    "era0_late_acc",
    "era1_late_acc",
    "post_switch_acc",
    "revisit_first4_acc",
    "revisit_first8_acc",
)
KEY_CONTROL_METRICS: tuple[str, ...] = (
    "overall_return",
    "commit_acc",
    "era0_late_acc",
    "era1_late_acc",
    "post_switch_acc",
)

PAIRED_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("RF_Blueprint_NP", "RF_MotorOnly"),
    ("RF_Blueprint_NP", "RF_Blueprint_Hebb"),
    ("RF_Blueprint_NP", "RF_Blueprint_NoFatigue"),
    ("RF_Blueprint_NP", "RF_Uniform_NP"),
    ("RF_Blueprint_NP", "V2_Full_18"),
    ("RF_Blueprint_Hebb", "RF_MotorOnly"),
    ("RF_Uniform_NP", "RF_MotorOnly"),
    ("V2_Full_18", "RF_MotorOnly"),
)


@dataclass(frozen=True)
class RotatingSubspace4ClassConfig:
    """3-era 4-class rotating XOR world (`mirror_b4`): 3 signal + 13 i.i.d. distractor ports."""

    port_dim: int = 16
    action_dim: int = 4
    era_lengths: tuple[int, int, int] = (1200, 1200, 1200)
    noise_std: float = 0.05
    hit_reward: float = 1.0
    miss_penalty: float = -1.0
    reward_offset: float = 0.0

    @property
    def total_ticks(self) -> int:
        return int(sum(self.era_lengths))


class RotatingSubspace4ClassWorld:
    """3-era rotating 3-port double-XOR 4-class revisit world with 13/16 equal-amplitude distractors."""

    def __init__(
        self,
        world_seeds: list[int] | tuple[int, ...] | int,
        *,
        split: str = "eval",
        config: RotatingSubspace4ClassConfig | None = None,
        device: torch.device | str = "cpu",
        randomize_layout_per_seed: bool = True,
    ) -> None:
        seeds = [int(world_seeds)] if isinstance(world_seeds, int) else [int(s) for s in world_seeds]
        if not seeds:
            raise ValueError("world_seeds must be non-empty")
        if split not in ("dev", "eval"):
            raise ValueError(f"Unknown split {split!r}")
        for s in seeds:
            _check_world_seed_split(s, split)

        self.seeds = tuple(seeds)
        self.batch_size = len(seeds)
        self.split = split
        self.config = config or RotatingSubspace4ClassConfig()
        self.device = torch.device(device)
        self.port_dim = int(self.config.port_dim)
        self.action_dim = int(self.config.action_dim)
        if self.port_dim != 16 or self.action_dim != 4:
            raise ValueError(f"RotatingSubspace4ClassWorld requires P=16, A=4; got P={self.port_dim}, A={self.action_dim}")

        l0, l1, l2 = self.config.era_lengths
        self.era_bounds = (0, l0, l0 + l1, l0 + l1 + l2)
        self.total_ticks = int(self.config.total_ticks)

        era_rules = [_sample_structured_rules(s, split) for s in seeds]
        self.era_rules = era_rules
        act_tbl = torch.zeros((self.batch_size, 3, 4), dtype=torch.long, device=self.device)
        for b_idx, er in enumerate(era_rules):
            for e_idx, amap in enumerate(er):
                for c_idx, act_id in enumerate(amap):
                    act_tbl[b_idx, e_idx, c_idx] = int(act_id)
        self._act_tbl = act_tbl

        # Disjoint 3-port signal triplets per era (era0 == era2 = S0, era1 = S1)
        ports_tbl = torch.zeros((self.batch_size, 3, 3), dtype=torch.long, device=self.device)
        for b_idx, s in enumerate(seeds):
            g_sub = torch.Generator(device="cpu").manual_seed(int(s) * 29989 + (131 if split == "dev" else 271))
            perm_sub = torch.randperm(self.port_dim, generator=g_sub).to(self.device)
            ports_tbl[b_idx, 0] = perm_sub[:3]
            ports_tbl[b_idx, 1] = perm_sub[3:6]
            ports_tbl[b_idx, 2] = perm_sub[:3]
        self._ports_tbl = ports_tbl

        self.port_perm = torch.arange(self.port_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        self.action_perm = torch.arange(self.action_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        if randomize_layout_per_seed:
            for b_idx, s in enumerate(seeds):
                g = torch.Generator(device="cpu").manual_seed(int(s) * 9781 + 73)
                self.port_perm[b_idx] = torch.randperm(self.port_dim, generator=g).to(self.device)
                self.action_perm[b_idx] = torch.randperm(self.action_dim, generator=g).to(self.device)

        max_steps = self.total_ticks + 4
        rad_s = torch.zeros((self.batch_size, max_steps, self.port_dim), dtype=torch.float32, device=self.device)
        noise_s = torch.zeros((self.batch_size, max_steps, self.port_dim), dtype=torch.float32, device=self.device)
        for b_idx, s in enumerate(seeds):
            g = torch.Generator(device="cpu").manual_seed(int(s) * 2147483 + 53)
            rad_s[b_idx] = ((torch.randint(0, 2, (max_steps, self.port_dim), generator=g) * 2 - 1).to(torch.float32)).to(self.device)
            noise_s[b_idx] = (torch.randn((max_steps, self.port_dim), generator=g, dtype=torch.float32) * float(self.config.noise_std)).to(self.device)

        self._rad_stream = rad_s
        self._noise_stream = noise_s
        self.t = 0

    def clone_with_permutations(
        self,
        *,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
    ) -> "RotatingSubspace4ClassWorld":
        cloned = RotatingSubspace4ClassWorld(
            self.seeds, split=self.split, config=self.config, device=self.device, randomize_layout_per_seed=False
        )
        cloned.port_perm = self.port_perm.clone()
        cloned.action_perm = self.action_perm.clone()
        if port_perm is not None:
            pp = port_perm.to(device=self.device, dtype=torch.long)
            cloned.port_perm = cloned.port_perm[:, pp] if pp.ndim == 1 else torch.gather(cloned.port_perm, 1, pp)
        if action_perm is not None:
            ap = action_perm.to(device=self.device, dtype=torch.long)
            cloned.action_perm = cloned.action_perm[:, ap] if ap.ndim == 1 else torch.gather(cloned.action_perm, 1, ap)
        cloned.reset()
        return cloned

    def current_era(self, tick: int | None = None) -> int:
        t = self.t if tick is None else int(tick)
        _, b1, b2, _ = self.era_bounds
        if t < b1:
            return 0
        if t < b2:
            return 1
        return 2

    def reset(self) -> torch.Tensor:
        self.t = 0
        return self._render_obs()

    def _render_obs(self) -> torch.Tensor:
        t_idx = min(self.t, self.total_ticks)
        canon = self._rad_stream[:, t_idx, :] + self._noise_stream[:, t_idx, :]
        return torch.gather(canon, 1, self.port_perm)

    @torch.no_grad()
    def step(self, agent_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        act = agent_action.to(device=self.device, dtype=torch.long)
        b_idx = torch.arange(self.batch_size, device=self.device)
        canon_act = torch.gather(self.action_perm, 1, act.unsqueeze(1)).squeeze(1)

        t_idx = min(self.t, self.total_ticks)
        era = self.current_era(t_idx)
        trip = self._ports_tbl[:, era, :]
        pa = self._rad_stream[b_idx, t_idx, trip[:, 0]]
        pb_val = self._rad_stream[b_idx, t_idx, trip[:, 1]]
        pc = self._rad_stream[b_idx, t_idx, trip[:, 2]]
        bit_a = ((pa * pb_val) > 0.0).long()
        bit_b = ((pb_val * pc) > 0.0).long()
        cls_idx = 2 * bit_a + bit_b

        target = self._act_tbl[b_idx, era, cls_idx]
        is_hit = canon_act == target
        reward = torch.where(
            is_hit,
            torch.full((self.batch_size,), float(self.config.hit_reward + self.config.reward_offset), dtype=torch.float32, device=self.device),
            torch.full((self.batch_size,), float(self.config.miss_penalty + self.config.reward_offset), dtype=torch.float32, device=self.device),
        )

        self.t += 1
        next_obs = self._render_obs()
        ones_b = torch.ones((self.batch_size,), dtype=torch.bool, device=self.device)
        zeros_b = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.device)
        info = {
            "era": era,
            "tick": self.t - 1,
            "is_commit": ones_b,
            "is_hit": is_hit,
            "is_ready": ones_b,
            "is_probe": zeros_b,
            "was_probed": zeros_b,
            "was_ambig": zeros_b,
        }
        return next_obs, reward, info

    def compute_per_world_metrics(self, records: dict[str, Any]) -> list[dict[str, float]]:
        rewards = records["reward"].detach().cpu().numpy()
        is_commit = records["is_commit"].detach().cpu().numpy()
        is_hit = records["is_hit"].detach().cpu().numpy()
        t_total, b_size = rewards.shape
        _, b1, b2, _ = self.era_bounds

        per_world: list[dict[str, float]] = []
        for b in range(b_size):
            e0_acc = float(is_hit[max(0, b1 - 100) : b1, b].mean())
            e1_acc = float(is_hit[max(b1, b2 - 100) : b2, b].mean())
            post_acc = float(is_hit[b1:t_total, b].mean())
            rev4 = _first_k_commit_hits(is_commit[:, b], is_hit[:, b], b2, t_total, 4)
            rev8 = _first_k_commit_hits(is_commit[:, b], is_hit[:, b], b2, t_total, 8)
            per_world.append(
                {
                    "overall_return": float(rewards[:, b].mean()),
                    "commit_acc": float(is_hit[:, b].mean()),
                    "era0_late_acc": e0_acc,
                    "era1_late_acc": e1_acc,
                    "post_switch_acc": post_acc,
                    "post_switch_return": float(rewards[b1:b2, b].mean()),
                    "revisit_first4_acc": float(sum(rev4) / float(max(1, len(rev4)))),
                    "revisit_first8_acc": float(sum(rev8) / float(max(1, len(rev8)))),
                }
            )
        return per_world


def make_probe_world_config(world_tag: str, *, reward_offset: float = 0.0) -> Any:
    if world_tag == "mirror_s":
        return StructuredRevisitConfig(era_lengths=(360, 360, 360), reward_offset=float(reward_offset))
    if world_tag == "mirror_s_long":
        return StructuredRevisitConfig(era_lengths=(1200, 1200, 1200), reward_offset=float(reward_offset))
    if world_tag == "mirror_b4":
        return RotatingSubspace4ClassConfig(era_lengths=(1200, 1200, 1200), reward_offset=float(reward_offset))
    raise ValueError(f"Unknown world_tag {world_tag!r}")


def build_probe_world(
    world_tag: str,
    world_seeds: list[int] | tuple[int, ...],
    *,
    split: str,
    reward_offset: float = 0.0,
    device: torch.device,
) -> Any:
    cfg = make_probe_world_config(world_tag, reward_offset=reward_offset)
    if world_tag in ("mirror_s", "mirror_s_long"):
        return StructuredRevisitWorld(list(world_seeds), split=split, config=cfg, device=device)
    if world_tag == "mirror_b4":
        return RotatingSubspace4ClassWorld(list(world_seeds), split=split, config=cfg, device=device)
    raise ValueError(f"Unknown world_tag {world_tag!r}")


@dataclass(frozen=True)
class RFArmSpec:
    """Model arm spec for readout-free spatial tissue, ablations, and `V2_Full_18` ceiling."""

    name: str
    engine: str  # "rf" | "v2"
    spatial_mode: str  # "blueprint" | "uniform" | "v2"
    dim: int
    use_np: bool = True
    use_rms: bool = True
    frozen_internal: bool = False
    no_fatigue: bool = False
    k_inner: int = DEFAULT_K_INNER
    plastic: bool = True


ARMS: tuple[RFArmSpec, ...] = (
    RFArmSpec("RF_Blueprint_NP", engine="rf", spatial_mode="blueprint", dim=41, use_np=True, use_rms=True),
    RFArmSpec("RF_Blueprint_Hebb", engine="rf", spatial_mode="blueprint", dim=44, use_np=False, use_rms=True),
    RFArmSpec("RF_MotorOnly", engine="rf", spatial_mode="blueprint", dim=41, use_np=True, use_rms=True, frozen_internal=True),
    RFArmSpec("RF_Blueprint_NoFatigue", engine="rf", spatial_mode="blueprint", dim=36, use_np=True, use_rms=True, no_fatigue=True),
    RFArmSpec("RF_Uniform_NP", engine="rf", spatial_mode="uniform", dim=16, use_np=True, use_rms=True),
    RFArmSpec("V2_Full_18", engine="v2", spatial_mode="v2", dim=18, k_inner=1),
)
ARM_ORDER: tuple[str, ...] = tuple(a.name for a in ARMS)
ARM_BY_NAME: dict[str, RFArmSpec] = {a.name: a for a in ARMS}


def make_rf_init_center(spec: RFArmSpec) -> torch.Tensor:
    """Return neutral search origin covering sparse inhibition, slow fatigue & edge-RMS."""
    if spec.engine == "v2":
        return make_v2_init_center(V2_ARM_BY_NAME["V2_Full_18"])

    if spec.spatial_mode == "uniform":
        vec = [
            -0.4,  # p_conn_uniform
            -0.2,  # gamma_inh -> ~1.12 (encourages sparse ~20% regime)
            -0.1,  # is_IS
            -0.4,  # is_II
            -1.5,  # is_IM
            -1.8,  # is_b
            -1.8,  # w_delta_std
            0.0,   # lambda_th -> ~0.00447
            -1.2,  # sigma_xi -> ~0.20
            -0.8,  # v_lr
            -2.2,  # rho_0
            -1.0,  # temp
            1.2,   # beta_2 -> ~0.952
            0.2,   # uniform_alpha
            -1.5,  # uniform_lr_int
            -0.8,  # uniform_eta_fat
        ]
        assert len(vec) == spec.dim
        return torch.tensor(vec, dtype=torch.float32)

    vec = [
        -0.4,  # sigma_s
        -0.4,  # sigma_m
        -0.4,  # r_loc
        -0.6,  # r_comp
        0.0,   # drift_z
        -0.2,  # gamma_inh
        -0.1,  # is_IS
        -0.4,  # is_II
        -1.5,  # is_IM
        -1.8,  # is_b
        -1.8,  # w_delta_std
    ]
    if not spec.no_fatigue:
        vec.append(0.0)   # lambda_th
    if spec.use_np:
        vec.append(-1.2)  # sigma_xi
    vec.extend([
        -0.8,  # v_lr
        -2.2,  # rho_0
        -1.0,  # temp
        1.2,   # beta_2
    ])
    vec.extend([0.0, 0.0, 0.0, 0.0])         # kern_z_logits
    vec.extend([-0.7, -0.7, -0.7, -0.7])     # kern_sigma
    vec.extend([0.0, 0.0, 0.0, 0.0])         # kern_mix_logits
    vec.extend([0.8, 0.3, -0.2, 0.5])        # kern_alpha
    vec.extend([-1.5, -1.5, -1.5, -1.5])     # kern_lr_int
    if not spec.no_fatigue:
        vec.extend([-0.8, -0.8, -0.8, -0.8]) # kern_eta_fat
    if not spec.use_np:
        vec.extend([-1.2, -1.2, -1.2, -1.2]) # kern_c0
    assert len(vec) == spec.dim, f"{spec.name} dim mismatch: {len(vec)} != {spec.dim}"
    return torch.tensor(vec, dtype=torch.float32)


def decode_rf_genome(spec: RFArmSpec, raw_g: torch.Tensor) -> dict[str, Any]:
    """Decode `(..., dim)` probe genomes into physical parameters and field kwargs."""
    if spec.engine == "v2":
        return decode_v2_genome(V2_ARM_BY_NAME["V2_Full_18"], raw_g)
    if int(raw_g.shape[-1]) != spec.dim:
        raise ValueError(f"{spec.name} expects dim={spec.dim}, got {raw_g.shape[-1]}")

    zeros = torch.zeros_like(raw_g[..., 0])
    pos = 0
    if spec.spatial_mode == "uniform":
        p_conn_uniform = 0.05 + 0.90 * torch.sigmoid(raw_g[..., pos]); pos += 1
        gamma_inh = 2.50 * torch.sigmoid(raw_g[..., pos]); pos += 1
        is_is = 3.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        is_ii = 3.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        is_im = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        is_b = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        w_delta_std = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        lambda_th = 0.0002 * torch.pow(500.0, torch.sigmoid(raw_g[..., pos])); pos += 1
        sigma_xi = 0.02 + 0.78 * torch.sigmoid(raw_g[..., pos]); pos += 1
        v_lr = 0.30 * torch.sigmoid(raw_g[..., pos]); pos += 1
        rho_0 = 0.02 * torch.sigmoid(raw_g[..., pos]); pos += 1
        temp = 0.04 + 0.36 * torch.sigmoid(raw_g[..., pos]); pos += 1
        beta_2 = 0.80 + 0.198 * torch.sigmoid(raw_g[..., pos]); pos += 1
        u_alpha = 0.05 + 0.94 * torch.sigmoid(raw_g[..., pos]); pos += 1
        u_lr_int = 1.50 * torch.sigmoid(raw_g[..., pos]); pos += 1
        u_eta_fat = 3.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        assert pos == spec.dim
        return {
            "p_conn_uniform": p_conn_uniform,
            "gamma_inh": gamma_inh,
            "init_std_blocks": torch.stack([is_is, is_ii, is_im], dim=-1),
            "init_std_b": is_b,
            "w_delta_std": w_delta_std,
            "lambda_th": lambda_th,
            "sigma_xi": sigma_xi,
            "v_lr": v_lr,
            "rho_0": rho_0,
            "temp": temp,
            "beta_2": beta_2,
            "field_kwargs": {
                "uniform_alpha": u_alpha,
                "uniform_lr_int": u_lr_int,
                "uniform_eta_fat": u_eta_fat,
                "uniform_c0": torch.zeros_like(u_alpha),
            },
        }

    sigma_s = 0.15 + 1.35 * torch.sigmoid(raw_g[..., pos]); pos += 1
    sigma_m = 0.15 + 1.35 * torch.sigmoid(raw_g[..., pos]); pos += 1
    r_loc = 0.10 + 0.55 * torch.sigmoid(raw_g[..., pos]); pos += 1
    r_comp = 0.10 + 0.45 * torch.sigmoid(raw_g[..., pos]); pos += 1
    drift_z = 0.30 * torch.tanh(0.40 * raw_g[..., pos]); pos += 1
    gamma_inh = 2.50 * torch.sigmoid(raw_g[..., pos]); pos += 1
    is_is = 3.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
    is_ii = 3.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
    is_im = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
    is_b = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
    w_delta_std = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
    if spec.no_fatigue:
        lambda_th = zeros
    else:
        lambda_th = 0.0002 * torch.pow(500.0, torch.sigmoid(raw_g[..., pos])); pos += 1
    if spec.use_np:
        sigma_xi = 0.02 + 0.78 * torch.sigmoid(raw_g[..., pos]); pos += 1
    else:
        sigma_xi = zeros
    v_lr = 0.30 * torch.sigmoid(raw_g[..., pos]); pos += 1
    rho_0 = 0.02 * torch.sigmoid(raw_g[..., pos]); pos += 1
    temp = 0.04 + 0.36 * torch.sigmoid(raw_g[..., pos]); pos += 1
    beta_2 = 0.80 + 0.198 * torch.sigmoid(raw_g[..., pos]); pos += 1

    fkw: dict[str, Any] = {}
    fkw["kern_z_logits"] = raw_g[..., pos : pos + 4]; pos += 4
    fkw["kern_sigma"] = 0.10 + 0.45 * torch.sigmoid(raw_g[..., pos : pos + 4]); pos += 4
    fkw["kern_mix_logits"] = raw_g[..., pos : pos + 4]; pos += 4
    fkw["kern_alpha"] = 0.05 + 0.94 * torch.sigmoid(raw_g[..., pos : pos + 4]); pos += 4
    fkw["kern_lr_int"] = 1.50 * torch.sigmoid(raw_g[..., pos : pos + 4]); pos += 4
    if not spec.no_fatigue:
        fkw["kern_eta_fat"] = 3.00 * torch.sigmoid(raw_g[..., pos : pos + 4]); pos += 4
    if not spec.use_np:
        fkw["kern_c0"] = torch.sigmoid(raw_g[..., pos : pos + 4]); pos += 4

    assert pos == spec.dim, f"{spec.name} decoded {pos} != {spec.dim}"
    return {
        "sigma_s": sigma_s,
        "sigma_m": sigma_m,
        "r_loc": r_loc,
        "r_comp": r_comp,
        "drift_z": drift_z,
        "gamma_inh": gamma_inh,
        "init_std_blocks": torch.stack([is_is, is_ii, is_im], dim=-1),
        "init_std_b": is_b,
        "w_delta_std": w_delta_std,
        "lambda_th": lambda_th,
        "sigma_xi": sigma_xi,
        "v_lr": v_lr,
        "rho_0": rho_0,
        "temp": temp,
        "beta_2": beta_2,
        "field_kwargs": fkw,
    }


def init_rf_arm_batch(
    spec: RFArmSpec,
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    noise_seed: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    b_size = int(raw_genomes.shape[0])
    if spec.engine == "v2":
        return init_v2_compact_batch(
            b_size=b_size, port_dim=port_dim, num_neurons=num_neurons, action_dim=action_dim,
            raw_genomes=raw_genomes, birth_seeds=birth_seeds, device=device,
        )

    dec = decode_rf_genome(spec, raw_genomes.to(device=device, dtype=torch.float32))
    kw: dict[str, Any] = {
        "b_size": b_size,
        "port_dim": port_dim,
        "num_neurons": num_neurons,
        "action_dim": action_dim,
        "spatial_mode": spec.spatial_mode,
        "birth_seeds": birth_seeds,
        "device": device,
        "use_np": spec.use_np,
        "use_rms": spec.use_rms,
        "gamma_inh": dec["gamma_inh"],
        "init_std_blocks": dec["init_std_blocks"],
        "init_std_b": dec["init_std_b"],
        "w_delta_std": dec["w_delta_std"],
        "lambda_th": dec["lambda_th"],
        "sigma_xi": dec["sigma_xi"],
        "v_lr": dec["v_lr"],
        "rho_0": dec["rho_0"],
        "temp": dec["temp"],
        "beta_2": dec["beta_2"],
        "w_cap": DEFAULT_W_CAP,
        "noise_seed": int(noise_seed),
        "k_inner": spec.k_inner,
        "frozen_internal": spec.frozen_internal,
        "no_fatigue": spec.no_fatigue,
        "compact_only": True,
        "field_kwargs": dec["field_kwargs"],
    }
    if spec.spatial_mode == "uniform":
        kw["p_conn_uniform"] = dec["p_conn_uniform"]
    else:
        kw["sigma_s"] = dec["sigma_s"]
        kw["sigma_m"] = dec["sigma_m"]
        kw["r_loc"] = dec["r_loc"]
        kw["r_comp"] = dec["r_comp"]
        kw["drift_z"] = dec["drift_z"]
    return init_readout_free_batch(**kw)


class _PrecomputedRFStream:
    """Action-independent precomputed GPU stream for `mirror_s`, `mirror_s_long`, and `mirror_b4`."""

    def __init__(
        self,
        *,
        world_tag: str,
        split: str,
        reward_offset: float,
        device: torch.device,
    ) -> None:
        self.world_tag = world_tag
        self.split = split
        self.reward_offset = float(reward_offset)
        self.device = device
        self.unit_seeds = list(DEV_WORLD_SEEDS) if split == "dev" else list(EVAL_WORLD_SEEDS)
        self.b_unit = len(self.unit_seeds)

        self.world_ref = build_probe_world(
            world_tag, self.unit_seeds, split=split, reward_offset=float(reward_offset), device=device
        )
        cfg = self.world_ref.config
        self.cfg = cfg
        self.port_dim = int(cfg.port_dim)
        self.action_dim = int(cfg.action_dim)
        self.total_ticks = int(cfg.total_ticks)
        self.r_hit = float(cfg.hit_reward + cfg.reward_offset)
        self.r_miss = float(cfg.miss_penalty + cfg.reward_offset)
        self.r_off = float(cfg.reward_offset)

        obs_u = torch.empty((self.total_ticks, self.b_unit, self.port_dim), dtype=torch.float32, device=device)
        target_u = torch.empty((self.total_ticks, self.b_unit), dtype=torch.long, device=device)
        ready_u = torch.ones((self.total_ticks, self.b_unit), dtype=torch.bool, device=device)
        phase_u = torch.zeros((self.total_ticks, self.b_unit), dtype=torch.long, device=device)

        inv_act_perm = torch.argsort(self.world_ref.action_perm, dim=1)
        b_idx = torch.arange(self.b_unit, device=device)
        dummy_act = torch.zeros((self.b_unit,), dtype=torch.long, device=device)

        x_cur = self.world_ref.reset()
        for t in range(self.total_ticks):
            obs_u[t].copy_(x_cur)
            t_idx = min(self.world_ref.t, self.world_ref.total_ticks)
            era = self.world_ref.current_era(t_idx)
            if world_tag == "mirror_b4":
                trip = self.world_ref._ports_tbl[:, era, :]
                pa = self.world_ref._rad_stream[b_idx, t_idx, trip[:, 0]]
                pb_val = self.world_ref._rad_stream[b_idx, t_idx, trip[:, 1]]
                pc = self.world_ref._rad_stream[b_idx, t_idx, trip[:, 2]]
                cls_idx = 2 * ((pa * pb_val) > 0.0).long() + ((pb_val * pc) > 0.0).long()
            else:
                c1 = self.world_ref._c1_stream[:, t_idx]
                c2 = self.world_ref._c2_stream[:, t_idx]
                c3 = self.world_ref._c3_stream[:, t_idx]
                cls_idx = 2 * ((c1 * c2) > 0.0).long() + ((c2 * c3) > 0.0).long()
            target_canon = self.world_ref._act_tbl[b_idx, era, cls_idx]
            target_u[t].copy_(torch.gather(inv_act_perm, 1, target_canon.unsqueeze(1)).squeeze(1))
            x_cur, _, _ = self.world_ref.step(dummy_act)

        self.obs_unit = obs_u
        self.target_unit = target_u
        self.ready_unit = ready_u
        self.phase_unit = phase_u

        inv_port_perm = torch.argsort(self.world_ref.port_perm, dim=1)
        if world_tag == "mirror_b4":
            self.signal_ports_e0 = torch.gather(inv_port_perm, 1, self.world_ref._ports_tbl[:, 0, :]).contiguous()
            self.signal_ports_e1 = torch.gather(inv_port_perm, 1, self.world_ref._ports_tbl[:, 1, :]).contiguous()
        else:
            canon_sig = torch.arange(12, dtype=torch.long, device=device).unsqueeze(0).expand(self.b_unit, 12)
            sig_mapped = torch.gather(inv_port_perm, 1, canon_sig).contiguous()
            self.signal_ports_e0 = sig_mapped
            self.signal_ports_e1 = sig_mapped
        self._tiled_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def get_tiled(self, n_tile: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nt = int(n_tile)
        if nt not in self._tiled_cache:
            if len(self._tiled_cache) >= 4:
                self._tiled_cache.clear()
            self._tiled_cache[nt] = (
                self.obs_unit.repeat(1, nt, 1).contiguous(),
                self.target_unit.repeat(1, nt).contiguous(),
                self.ready_unit.repeat(1, nt).contiguous(),
                self.phase_unit.repeat(1, nt).contiguous(),
            )
        return self._tiled_cache[nt]


class _RFStreamRegistry:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._streams: dict[tuple[str, str, float], _PrecomputedRFStream] = {}

    def get(self, world_tag: str, split: str, *, reward_offset: float = 0.0) -> _PrecomputedRFStream:
        key = (world_tag, split, float(reward_offset))
        if key not in self._streams:
            self._streams[key] = _PrecomputedRFStream(
                world_tag=world_tag, split=split, reward_offset=float(reward_offset), device=self.device
            )
        return self._streams[key]


def _compute_causal_port_snr_rf(
    *,
    engine: str,
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    sig_ports: torch.Tensor,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
) -> float:
    """Signal-vs-noise port RMS ratio in `W_eff[I<-S]`."""
    n_int = num_neurons - action_dim if engine == "rf" else num_neurons
    w_is = param_bufs["W_init_T"][:, :port_dim, :n_int].transpose(1, 2)  # (B, N_int, P)
    wd_is = state_bufs["W_d_T"][:, :port_dim, :n_int].transpose(1, 2)
    inv_d_is = (
        param_bufs["inv_d_is"][:, None, None]
        if engine == "v2"
        else param_bufs["inv_d_is"][:, :n_int, None]
    )
    w_eff = w_is + wd_is * inv_d_is

    b_sz = int(w_eff.shape[0])
    if engine == "rf":
        valid_is = unpack_u32_masks(param_bufs["valid_is_u32"][:, :n_int, :], port_dim)
    else:
        valid_is = torch.ones((b_sz, n_int, port_dim), dtype=torch.bool, device=w_eff.device)

    sig_mask = torch.zeros((b_sz, port_dim), dtype=torch.bool, device=w_eff.device)
    sig_mask.scatter_(1, sig_ports, True)
    sig_3d = sig_mask[:, None, :] & valid_is
    nos_3d = (~sig_mask)[:, None, :] & valid_is
    sq = w_eff * w_eff
    sig_rms = torch.sqrt((sq * sig_3d).sum(dim=(1, 2)) / sig_3d.sum(dim=(1, 2)).to(torch.float32).clamp_min(1.0))
    nos_rms = torch.sqrt((sq * nos_3d).sum(dim=(1, 2)) / nos_3d.sum(dim=(1, 2)).to(torch.float32).clamp_min(1.0))
    return float((sig_rms / nos_rms.clamp_min(1e-8)).mean().item())


def _rollout_rf_probe(
    *,
    spec: RFArmSpec,
    raw_genomes: torch.Tensor,
    stream: _PrecomputedRFStream,
    n_tile: int,
    birth_seeds: list[int],
    noise_seed: int,
    gumbel_stream: torch.Tensor | None,
    num_neurons: int,
    device: torch.device,
    plastic: bool = True,
    deterministic: bool = False,
    lesion_mask: torch.Tensor | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    record_metrics: bool = False,
    collect_diagnostics: bool = False,
) -> dict[str, Any]:
    p_dim = stream.port_dim
    a_dim = stream.action_dim
    t_total = stream.total_ticks
    b_size = int(raw_genomes.shape[0])
    n_int = (num_neurons - a_dim) if spec.engine == "rf" else num_neurons
    if len(birth_seeds) != b_size or b_size != n_tile * stream.b_unit:
        raise ValueError(f"Batch mismatch: b={b_size}, seeds={len(birth_seeds)}, n_tile*unit={n_tile * stream.b_unit}")

    sb, pb = init_rf_arm_batch(
        spec,
        raw_genomes=raw_genomes,
        birth_seeds=birth_seeds,
        port_dim=p_dim,
        num_neurons=num_neurons,
        action_dim=a_dim,
        noise_seed=noise_seed,
        device=device,
    )
    ob = {
        "action": torch.zeros((b_size,), dtype=torch.int64, device=device),
        "logits": torch.zeros((b_size, a_dim), dtype=torch.float32, device=device),
        "value": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }

    rec_rew = torch.zeros((t_total, b_size), dtype=torch.float32, device=device) if record_metrics else None
    rec_cm = torch.zeros((t_total, b_size), dtype=torch.bool, device=device) if record_metrics else None
    rec_ht = torch.zeros((t_total, b_size), dtype=torch.bool, device=device) if record_metrics else None

    b1_tick = int(stream.cfg.era_lengths[0])
    b2_tick = b1_tick + int(stream.cfg.era_lengths[1])
    n_e0_win = max(1, min(60, b1_tick))
    n_e1_win = max(1, min(60, int(stream.cfg.era_lengths[1])))
    win_e0_start = b1_tick - n_e0_win
    win_e1_start = b2_tick - n_e1_win

    diag_bufs: dict[str, torch.Tensor] | None = None
    if collect_diagnostics:
        diag_bufs = {
            "act_sum": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
            "theta_sum": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
            "h_e0": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
            "h_e1": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
            "unet_m_sum": torch.zeros((b_size, a_dim), dtype=torch.float32, device=device),
        }

    chunks = ((0, b1_tick), (b1_tick, b2_tick), (b2_tick, t_total)) if collect_diagnostics else ((0, t_total),)
    sig_e0 = stream.signal_ports_e0.repeat(n_tile, 1).contiguous() if collect_diagnostics else None
    sig_e1 = stream.signal_ports_e1.repeat(n_tile, 1).contiguous() if collect_diagnostics else None

    snr_e0 = float("nan")
    snr_e1 = float("nan")
    for ch_idx, (ts, te) in enumerate(chunks):
        if ts >= te:
            continue
        if spec.engine == "rf":
            readout_free_nvrtc_rollout(
                b_size=b_size, port_dim=p_dim, num_neurons=num_neurons, action_dim=a_dim,
                t_start=ts, t_end=te, k_inner=spec.k_inner, plastic=plastic,
                use_trace=True, use_delta_fb=True, deterministic=deterministic,
                omit_sensory=omit_sensory, zero_h_wait=False,
                r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
                obs_unit=stream.obs_unit, tgt_unit=stream.target_unit,
                rdy_unit=stream.ready_unit, phs_unit=stream.phase_unit,
                gumbel_unit=gumbel_stream, shuffled_rewards=shuffled_rewards, lesion_mask=lesion_mask,
                state_bufs=sb, param_bufs=pb, out_bufs=ob,
                rec_rew=rec_rew, rec_cm=rec_cm, rec_ht=rec_ht, diag_bufs=diag_bufs,
                win_e0_start=win_e0_start, win_e0_end=b1_tick,
                win_e1_start=win_e1_start, win_e1_end=b2_tick,
            )
        else:
            v2_nvrtc_rollout(
                b_size=b_size, port_dim=p_dim, num_neurons=num_neurons, action_dim=a_dim,
                t_start=ts, t_end=te, plastic=plastic, use_trace=True, use_delta_fb=True,
                use_adapt=True, use_dgate=True, deterministic=deterministic,
                omit_sensory=omit_sensory, zero_h_wait=False,
                r_hit=stream.r_hit, r_miss=stream.r_miss, r_off=stream.r_off,
                obs_unit=stream.obs_unit, tgt_unit=stream.target_unit,
                rdy_unit=stream.ready_unit, phs_unit=stream.phase_unit,
                gumbel_unit=gumbel_stream, shuffled_rewards=shuffled_rewards, lesion_mask=lesion_mask,
                state_bufs=sb, param_bufs=pb, out_bufs=ob,
                rec_rew=rec_rew, rec_cm=rec_cm, rec_ht=rec_ht, diag_bufs=diag_bufs,
                win_e0_start=win_e0_start, win_e0_end=b1_tick,
                win_e1_start=win_e1_start, win_e1_end=b2_tick,
            )
        if collect_diagnostics and len(chunks) == 3:
            if ch_idx == 0 and sig_e0 is not None:
                snr_e0 = _compute_causal_port_snr_rf(
                    engine=spec.engine, state_bufs=sb, param_bufs=pb,
                    sig_ports=sig_e0, port_dim=p_dim, num_neurons=num_neurons, action_dim=a_dim,
                )
            elif ch_idx == 1 and sig_e1 is not None:
                snr_e1 = _compute_causal_port_snr_rf(
                    engine=spec.engine, state_bufs=sb, param_bufs=pb,
                    sig_ports=sig_e1, port_dim=p_dim, num_neurons=num_neurons, action_dim=a_dim,
                )

    out: dict[str, Any] = {
        "overall_return_per_org": (sb["reward_sum"] / float(t_total)).detach().cpu().numpy(),
    }
    if rec_rew is not None and rec_cm is not None and rec_ht is not None:
        base_rows = stream.world_ref.compute_per_world_metrics(
            {"reward": rec_rew, "is_commit": rec_cm, "is_hit": rec_ht}
        )
        out["per_world_metrics"] = base_rows
        out["rewards_tensor"] = rec_rew

    if collect_diagnostics:
        assert diag_bufs is not None
        sat_thresh = 0.99 * (DEFAULT_W_CAP if spec.engine == "rf" else V2_W_CAP)
        if spec.engine == "rf":
            wd_is = sb["W_d_T"][:, :p_dim, :n_int].transpose(1, 2)
            wd_ii = sb["W_d_T"][:, p_dim : p_dim + n_int, :n_int].transpose(1, 2)
            wd_im = sb["W_d_T"][:, p_dim + n_int :, :n_int].transpose(1, 2)
            wd_mi = sb["W_d_T"][:, p_dim : p_dim + n_int, n_int:].transpose(1, 2)
            vis_b = unpack_u32_masks(pb["valid_is_u32"][:, :n_int, :], p_dim)
            vii_b = unpack_u32_masks(pb["valid_ii_u32"][:, :n_int, :], n_int)
            ef_b = pb["exit_flag"][:, :n_int] > 0
            vim_b = ef_b[:, :, None].expand(b_size, n_int, a_dim)
            vmi_b = ef_b[:, None, :].expand(b_size, a_dim, n_int)
        else:
            wd_is = sb["W_d_T"][:, :p_dim, :].transpose(1, 2)
            wd_ii = sb["W_d_T"][:, p_dim : p_dim + num_neurons, :].transpose(1, 2)
            wd_im = sb["W_d_T"][:, p_dim + num_neurons :, :].transpose(1, 2)
            wd_mi = sb["W_d_mi"]
            vis_b = torch.ones((b_size, num_neurons, p_dim), dtype=torch.bool, device=device)
            vii_b = unpack_u32_masks(pb["valid_ii_u32"], num_neurons)
            vim_b = torch.ones((b_size, num_neurons, a_dim), dtype=torch.bool, device=device)
            vmi_b = torch.ones((b_size, a_dim, num_neurons), dtype=torch.bool, device=device)

        def _blk_rms(t_w: torch.Tensor, v_b: torch.Tensor) -> float:
            cnt = float(v_b.sum().item())
            if cnt <= 0.0:
                return 0.0
            return float(torch.sqrt(((t_w ** 2) * v_b.to(torch.float32)).sum() / cnt).item())

        sat_num = float(
            (((wd_is.abs() >= sat_thresh) & vis_b).sum()
             + ((wd_ii.abs() >= sat_thresh) & vii_b).sum()
             + ((wd_im.abs() >= sat_thresh) & vim_b).sum()
             + ((wd_mi.abs() >= sat_thresh) & vmi_b).sum()).item()
        )
        sat_den = max(1.0, float((vis_b.sum() + vii_b.sum() + vim_b.sum() + vmi_b.sum()).item()))

        act0 = (diag_bufs["h_e0"][:, :n_int] / float(n_e0_win)) > 0.02
        act1 = (diag_bufs["h_e1"][:, :n_int] / float(n_e1_win)) > 0.02
        inter_n = (act0 & act1).sum(dim=-1).to(torch.float32)
        union_n = (act0 | act1).sum(dim=-1).to(torch.float32).clamp_min(1.0)
        jacc = float((inter_n / union_n).mean().item())

        act_den = float(t_total * b_size * n_int)
        th_den = float(t_total * b_size * (num_neurons if spec.engine == "rf" else n_int))
        diag = {
            "wd_sat_frac": round(sat_num / sat_den, 6),
            "wd_is_rms": round(_blk_rms(wd_is, vis_b), 5),
            "wd_ii_rms": round(_blk_rms(wd_ii, vii_b), 5),
            "wd_mi_rms": round(_blk_rms(wd_mi, vmi_b), 5),
            "mean_active_frac": round(float(diag_bufs["act_sum"][:, :n_int].sum().item()) / act_den, 5),
            "mean_theta": round(float(diag_bufs["theta_sum"].sum().item()) / th_den, 5),
            "era0_era1_active_jaccard": round(jacc, 5),
            "subspace_snr_era0": round(snr_e0, 5),
            "subspace_snr_era1": round(snr_e1, 5),
        }
        out["diagnostics"] = diag
    return out


def _eval_candidates_on_dev(
    *,
    spec: RFArmSpec,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    noise_seed: int,
    stream_dev: _PrecomputedRFStream,
    gumbel_unit_by_rep: list[torch.Tensor],
    num_neurons: int,
    device: torch.device,
) -> torch.Tensor:
    n_dev = stream_dev.b_unit
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    w_per_cand = n_reps * n_dev
    b_tot = c_tot * w_per_cand

    batched_g = cand_vecs[:, None, :].expand(c_tot, w_per_cand, spec.dim).reshape(b_tot, spec.dim).contiguous()
    b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(c_tot) for bs in birth_seeds_reps for w_idx in range(n_dev)]
    g_unit = torch.cat(gumbel_unit_by_rep, dim=1)

    res = _rollout_rf_probe(
        spec=spec, raw_genomes=batched_g, stream=stream_dev, n_tile=c_tot * n_reps,
        birth_seeds=b_seeds_flat, noise_seed=noise_seed, gumbel_stream=g_unit,
        num_neurons=num_neurons, device=device, plastic=spec.plastic,
    )
    return torch.tensor(res["overall_return_per_org"], dtype=torch.float32).reshape(c_tot, w_per_cand).mean(dim=-1)


def train_rf_arm_seed(
    *,
    world_tag: str,
    spec: RFArmSpec,
    train_seed: int,
    evo_gens: int,
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    num_neurons: int,
    registry: _RFStreamRegistry,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    center_init = make_rf_init_center(spec)
    stream_dev = registry.get(world_tag, "dev", reward_offset=0.0)
    n_dev = stream_dev.b_unit
    n_off = 2 * int(pop_pairs)
    chunk_cands = 1 + n_off

    rng = torch.Generator(device="cpu").manual_seed(15_000 + int(train_seed) * 131 + 7)
    t_start = time.perf_counter()

    init_cands = center_init[None, :] + 0.90 * torch.randn((init_pop, spec.dim), generator=rng, dtype=torch.float32)
    init_cands[0].copy_(center_init)
    init_b_seeds = [5_000 + int(train_seed) * 100 + r * 101 for r in range(birth_reps)]
    g_init_unit = [
        sample_gumbel_stream(
            stream_dev.total_ticks, n_dev, stream_dev.action_dim, seed=30_000 + int(train_seed) * 100 + r, device=device
        )
        for r in range(birth_reps)
    ]
    init_scores = torch.cat(
        [
            _eval_candidates_on_dev(
                spec=spec, cand_vecs=init_cands[st : min(init_pop, st + chunk_cands)],
                birth_seeds_reps=init_b_seeds, noise_seed=40_000 + int(train_seed) * 100,
                stream_dev=stream_dev, gumbel_unit_by_rep=g_init_unit, num_neurons=num_neurons, device=device,
            )
            for st in range(0, init_pop, chunk_cands)
        ],
        dim=0,
    )
    init_best_idx = int(torch.argmax(init_scores).item())
    init_best = init_cands[init_best_idx].clone()

    center = init_best.clone()
    best_vec = init_best.clone()
    mid_vec = init_best.clone()
    best_score = float(init_scores[init_best_idx].item())

    adam_m = torch.zeros_like(center)
    adam_v = torch.zeros_like(center)
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
    dev_curve: list[dict[str, float]] = [
        {"gen": -1, "sigma": 0.90, "lr": 0.0, "center_dev": round(float(init_scores[0].item()), 5), "dev_best": round(best_score, 5)}
    ]

    for gen in range(evo_gens):
        frac = float(gen) / float(max(1, evo_gens - 1))
        sigma = 0.35 + frac * (0.04 - 0.35)
        evo_lr = 0.14 + frac * (0.03 - 0.14)

        z_half = torch.randn((int(pop_pairs), spec.dim), generator=rng, dtype=torch.float32)
        eps = torch.cat([z_half, -z_half], dim=0)
        all_cands = torch.cat([center[None, :], center[None, :] + sigma * eps], dim=0)

        gen_b_seeds = [20_000 + int(train_seed) * 10_000 + (gen + 1) * 29 + r * 101 for r in range(birth_reps)]
        g_gen_unit = [
            sample_gumbel_stream(
                stream_dev.total_ticks, n_dev, stream_dev.action_dim, seed=200_000 + int(train_seed) * 10_000 + gen * 10 + r, device=device
            )
            for r in range(birth_reps)
        ]
        cand_scores = _eval_candidates_on_dev(
            spec=spec, cand_vecs=all_cands, birth_seeds_reps=gen_b_seeds,
            noise_seed=120_000 + int(train_seed) * 10_000 + gen * 17,
            stream_dev=stream_dev, gumbel_unit_by_rep=g_gen_unit, num_neurons=num_neurons, device=device,
        )
        c_score = float(cand_scores[0].item())
        off_scores = cand_scores[1:]
        gen_best_idx = int(torch.argmax(cand_scores).item())
        gen_best_sc = float(cand_scores[gen_best_idx].item())
        if gen_best_sc > best_score:
            best_score = gen_best_sc
            best_vec = all_cands[gen_best_idx].clone()

        order = torch.argsort(off_scores, descending=False)
        ranks = torch.empty_like(off_scores)
        ranks[order] = torch.arange(n_off, dtype=torch.float32)
        util = ranks / float(n_off - 1) - 0.5
        grad = ((util[: int(pop_pairs)] - util[int(pop_pairs) :])[:, None] * z_half).sum(dim=0) / float(n_off * sigma)

        step = gen + 1
        adam_m = beta1 * adam_m + (1.0 - beta1) * (grad - 1e-4 * center)
        adam_v = beta2 * adam_v + (1.0 - beta2) * (grad * grad)
        m_hat = adam_m / (1.0 - beta1**step)
        v_hat = adam_v / (1.0 - beta2**step)
        center = center + evo_lr * m_hat / (torch.sqrt(v_hat) + adam_eps)

        if gen == max(0, evo_gens // 2 - 1):
            mid_vec = center.clone()
        if gen == 0 or (gen + 1) % 15 == 0 or gen == evo_gens - 1:
            dev_curve.append({"gen": int(gen), "sigma": round(sigma, 4), "lr": round(evo_lr, 4), "center_dev": round(c_score, 5), "dev_best": round(gen_best_sc, 5)})

    sel_cands = [("init_best", init_best), ("evo_mid", mid_vec), ("evo_best", best_vec), ("evo_center", center.clone())]
    sel_vecs = torch.stack([v for _, v in sel_cands], dim=0)
    sel_b_seeds = [70_000 + int(train_seed) * 100 + r * 101 for r in range(4)]
    g_sel_unit = [
        sample_gumbel_stream(stream_dev.total_ticks, n_dev, stream_dev.action_dim, seed=75_000 + int(train_seed) * 10 + r, device=device)
        for r in range(4)
    ]
    sel_scores = _eval_candidates_on_dev(
        spec=spec, cand_vecs=sel_vecs, birth_seeds_reps=sel_b_seeds,
        noise_seed=80_000 + int(train_seed) * 100,
        stream_dev=stream_dev, gumbel_unit_by_rep=g_sel_unit, num_neurons=num_neurons, device=device,
    )
    win_idx = int(torch.argmax(sel_scores).item())
    selected_stage, winner_vec = sel_cands[win_idx]
    train_sec = time.perf_counter() - t_start
    return winner_vec.detach().cpu(), {
        "dev_curve": dev_curve,
        "train_sec": round(train_sec, 2),
        "selected_stage": selected_stage,
        "candidate_dev_scores": {name: round(float(sel_scores[i].item()), 5) for i, (name, _) in enumerate(sel_cands)},
        "final_dev_score": round(float(sel_scores[win_idx].item()), 5),
        "final_genome": [round(float(x), 5) for x in winner_vec.tolist()],
    }


def _evaluate_arm_probe(
    *,
    world_tag: str,
    spec: RFArmSpec,
    genome: torch.Tensor,
    train_seed: int,
    num_neurons: int,
    n_reps: int,
    registry: _RFStreamRegistry,
    device: torch.device,
    plastic: bool = True,
    reward_offset: float = 0.0,
    lesion_mask: torch.Tensor | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    collect_diagnostics: bool = False,
) -> tuple[list[dict[str, float]], torch.Tensor, dict[str, float] | None]:
    stream_eval = registry.get(world_tag, "eval", reward_offset=float(reward_offset))
    n_eval = stream_eval.b_unit
    b_eval = n_eval * n_reps
    birth_seeds = [900_000 + 1_000 * int(train_seed) + 10 * w_idx + rep for rep in range(n_reps) for w_idx in range(n_eval)]
    g_eval = sample_gumbel_stream(stream_eval.total_ticks, b_eval, stream_eval.action_dim, seed=950_000 + int(train_seed), device=device)
    res = _rollout_rf_probe(
        spec=spec, raw_genomes=genome[None, :].expand(b_eval, spec.dim).contiguous(),
        stream=stream_eval, n_tile=n_reps, birth_seeds=birth_seeds,
        noise_seed=970_000 + int(train_seed), gumbel_stream=g_eval,
        num_neurons=num_neurons, device=device, plastic=plastic, lesion_mask=lesion_mask,
        shuffled_rewards=shuffled_rewards, omit_sensory=omit_sensory,
        record_metrics=True, collect_diagnostics=collect_diagnostics,
    )
    rows: list[dict[str, Any]] = res["per_world_metrics"]
    per_seed_avg: list[dict[str, float]] = []
    for w_idx in range(n_eval):
        rep_idxs = [rep * n_eval + w_idx for rep in range(n_reps)]
        avg_row: dict[str, float] = {"world_seed": float(stream_eval.unit_seeds[w_idx])}
        for m in PROBE_METRICS:
            vals = [float(rows[ri][m]) for ri in rep_idxs if math.isfinite(float(rows[ri][m]))]
            avg_row[m] = float(np.mean(vals)) if vals else float("nan")
        per_seed_avg.append(avg_row)
    return per_seed_avg, res["rewards_tensor"], res.get("diagnostics")


def _check_dual_perm_live(
    *,
    world_tag: str,
    spec: RFArmSpec,
    genome: torch.Tensor,
    num_neurons: int,
    device: torch.device,
    seed_offset: int = 909,
    n_steps: int = 25,
) -> tuple[float, int]:
    cfg = make_probe_world_config(world_tag)
    p_d, a_d = int(cfg.port_dim), int(cfg.action_dim)
    seeds = list(EVAL_WORLD_SEEDS)[:5]
    b_sz = len(seeds)
    gen_cpu = torch.Generator(device="cpu").manual_seed(int(seed_offset) + 23)
    pp = torch.randperm(p_d, generator=gen_cpu)
    ap = torch.randperm(a_d, generator=gen_cpu)
    ap_dev = ap.to(device)

    raw_g = genome.to(device=device, dtype=torch.float32).unsqueeze(0).expand(b_sz, spec.dim).contiguous()
    if spec.engine == "rf":
        sb_o, pb_o = init_rf_arm_batch(
            spec, raw_genomes=raw_g, birth_seeds=[4_200 + k for k in range(b_sz)],
            port_dim=p_d, num_neurons=num_neurons, action_dim=a_d, noise_seed=seed_offset + 5, device=device,
        )
        sb_p, pb_p = permute_readout_free_state_and_params(sb_o, pb_o, pp, ap, p_d, num_neurons, a_d)
    else:
        sb_o, pb_o = init_benchmark_arm_batch(
            V2_ARM_BY_NAME["V2_Full_18"], raw_genomes=raw_g, birth_seeds=[4_200 + k for k in range(b_sz)],
            port_dim=p_d, num_neurons=num_neurons, action_dim=a_d, device=device,
        )
        sb_p, pb_p = permute_v2_state_and_params(sb_o, pb_o, pp, ap, p_d, num_neurons, a_d)  # type: ignore[arg-type]

    w_o = build_probe_world(world_tag, seeds, split="eval", device=device)
    w_p = w_o.clone_with_permutations(port_perm=pp.to(device), action_perm=ap_dev)
    x_o, x_p = w_o.reset(), w_p.reset()
    g_eq = sample_gumbel_stream(n_steps, b_sz, a_d, seed=seed_offset, device=device)
    g_eq_p = g_eq[:, :, ap_dev].contiguous()
    ob_o = {"action": torch.zeros((b_sz,), dtype=torch.int64, device=device), "logits": torch.zeros((b_sz, a_d), dtype=torch.float32, device=device), "value": torch.zeros((b_sz,), dtype=torch.float32, device=device)}
    ob_p = {k: v.clone() for k, v in ob_o.items()}
    r_o = torch.zeros((b_sz,), dtype=torch.float32, device=device)
    r_p = torch.zeros((b_sz,), dtype=torch.float32, device=device)
    dummy_tgt = torch.zeros((1, b_sz), dtype=torch.long, device=device)
    dummy_rdy = torch.zeros((1, b_sz), dtype=torch.bool, device=device)
    dummy_phs = torch.zeros((1, b_sz), dtype=torch.long, device=device)

    dmax = 0.0
    dmis = 0
    for t in range(n_steps):
        for sb_cur, pb_cur, ob_cur, x_in, r_in, g_in in (
            (sb_o, pb_o, ob_o, x_o, r_o, g_eq[t]),
            (sb_p, pb_p, ob_p, x_p, r_p, g_eq_p[t]),
        ):
            if spec.engine == "rf":
                sb_cur["prev_reward"].copy_(r_in)
                readout_free_nvrtc_rollout(
                    b_size=b_sz, port_dim=p_d, num_neurons=num_neurons, action_dim=a_d,
                    t_start=t, t_end=t + 1, k_inner=spec.k_inner, plastic=spec.plastic,
                    use_trace=True, use_delta_fb=True, deterministic=False,
                    obs_unit=x_in.unsqueeze(0).expand(t + 1, b_sz, p_d),
                    tgt_unit=dummy_tgt.expand(t + 1, b_sz),
                    rdy_unit=dummy_rdy.expand(t + 1, b_sz),
                    phs_unit=dummy_phs.expand(t + 1, b_sz),
                    gumbel_unit=g_in.unsqueeze(0).expand(t + 1, b_sz, a_d),
                    shuffled_rewards=None, lesion_mask=None, state_bufs=sb_cur, param_bufs=pb_cur, out_bufs=ob_cur,
                )
            else:
                minimal_v2_nvrtc_step(
                    b_size=b_sz, port_dim=p_d, num_neurons=num_neurons, action_dim=a_d, t_step=t,
                    plastic=True, use_trace=True, use_delta_fb=True, use_adapt=True, use_dgate=True,
                    deterministic=False, x_t=x_in, prev_reward=r_in, gumbel_noise=g_in, lesion_mask=None,
                    state_bufs=sb_cur, param_bufs=pb_cur, out_bufs=ob_cur,  # type: ignore[arg-type]
                )
        dmax = max(
            dmax,
            float((ob_p["logits"] - ob_o["logits"][:, ap_dev]).abs().max().item()),
            float((ob_p["value"] - ob_o["value"]).abs().max().item()),
        )
        dmis += int((ap_dev[ob_p["action"]] != ob_o["action"]).sum().item())
        x_o, r_o, _ = w_o.step(ob_o["action"])
        x_p, r_p, _ = w_p.step(ob_p["action"])
    return float(dmax), int(dmis)


def calibrate_mirror_b4_oracle() -> dict[str, Any]:
    """Verify permutation exactness and Ridge ceilings on `RotatingSubspace4ClassWorld` (`mirror_b4`)."""
    g = torch.Generator(device="cpu").manual_seed(808)
    pp = torch.randperm(16, generator=g)
    ap = torch.randperm(4, generator=g)
    w0 = RotatingSubspace4ClassWorld(list(DEV_WORLD_SEEDS), split="dev", device="cpu")
    w1 = w0.clone_with_permutations(port_perm=pp, action_perm=ap)
    x0, x1 = w0.reset(), w1.reset()
    inv_ap = torch.argsort(ap)
    max_obs_diff = 0.0
    max_rew_diff = 0.0
    for _ in range(40):
        max_obs_diff = max(max_obs_diff, float((x1 - x0[:, pp]).abs().max().item()))
        act0 = torch.randint(0, 4, (len(DEV_WORLD_SEEDS),), generator=g)
        x0, r0, _ = w0.step(act0)
        x1, r1, _ = w1.step(inv_ap[act0])
        max_rew_diff = max(max_rew_diff, float((r1 - r0).abs().max().item()))
    assert max_obs_diff == 0.0 and max_rew_diff == 0.0

    rng = np.random.default_rng(20261204)
    n_tr, n_te = 4000, 2000
    n_tot = n_tr + n_te
    bits = rng.choice([-1.0, 1.0], size=(n_tot, 16))
    xs = (bits + rng.normal(0.0, 0.05, size=bits.shape)).astype(np.float32)
    y = (2 * ((bits[:, 0] * bits[:, 1]) > 0.0).astype(np.int64) + ((bits[:, 1] * bits[:, 2]) > 0.0).astype(np.int64))

    lin_acc, _ = _fit_ridge_eval(xs[:n_tr], y[:n_tr], xs[n_tr:], y[n_tr:], 4)
    w_rand = rng.normal(0.0, 1.8 / math.sqrt(16.0), size=(64, 16))
    b_rand = rng.normal(0.0, 0.5, size=(64,))
    feat_tanh = np.tanh(xs @ w_rand.T + b_rand[None, :])
    ro64_acc, _ = _fit_ridge_eval(feat_tanh[:n_tr], y[:n_tr], feat_tanh[n_tr:], y[n_tr:], 4)
    feat_quad = np.stack([xs[:, 0] * xs[:, 1], xs[:, 1] * xs[:, 2], xs[:, 0] * xs[:, 2]], axis=1)
    nl_acc, _ = _fit_ridge_eval(feat_quad[:n_tr], y[:n_tr], feat_quad[n_tr:], y[n_tr:], 4)
    assert lin_acc < 0.35 and ro64_acc <= 0.55 and nl_acc > 0.90, (
        f"Bad Mirror B4 calibration: lin={lin_acc}, ro64={ro64_acc}, nl={nl_acc}"
    )
    return {
        "world_perm_max_diff": 0.0,
        "linear_ridge_ceiling": round(float(lin_acc), 4),
        "frozen_ro64_tanh_ceiling": round(float(ro64_acc), 4),
        "nonlinear_oracle_ceiling": round(float(nl_acc), 4),
    }


def _decode_summary_rows(
    arm_name: str, genomes_by_seed: dict[int, torch.Tensor], seed_means: dict[int, dict[str, float]]
) -> list[dict[str, Any]]:
    spec = ARM_BY_NAME[arm_name]
    rows: list[dict[str, Any]] = []
    for s, g in sorted(genomes_by_seed.items()):
        d = decode_rf_genome(spec, g.unsqueeze(0))
        rec: dict[str, Any] = {
            "seed": int(s),
            "overall_return": float(seed_means[s]["overall_return"]),
            "commit_acc": float(seed_means[s]["commit_acc"]),
            "rev4": float(seed_means[s]["revisit_first4_acc"]),
            "rev8": float(seed_means[s]["revisit_first8_acc"]),
        }
        if spec.engine == "v2":
            is_b = d["init_std_blocks"][0].tolist()
            lr_b = d["lr_blocks"][0].tolist()
            rec.update({
                "p_conn": round(float(d["p_conn"][0]), 4),
                "is_IS": round(float(is_b[0]), 4),
                "is_II": round(float(is_b[1]), 4),
                "lr_IS": round(float(lr_b[0]), 4),
                "lr_II": round(float(lr_b[1]), 4),
                "lr_MI": round(float(lr_b[3]), 4),
                "alpha": round(float(d["alpha"][0]), 4),
                "gamma": round(float(d["gamma"][0]), 4),
                "temp": round(float(d["temp"][0]), 4),
            })
        elif spec.spatial_mode == "uniform":
            fkw = d["field_kwargs"]
            rec.update({
                "p_conn": round(float(d["p_conn_uniform"][0]), 4),
                "gamma_inh": round(float(d["gamma_inh"][0]), 4),
                "lambda_th": round(float(d["lambda_th"][0]), 5),
                "sigma_xi": round(float(d["sigma_xi"][0]), 4),
                "beta_2": round(float(d["beta_2"][0]), 4),
                "temp": round(float(d["temp"][0]), 4),
                "alpha": round(float(fkw["uniform_alpha"][0]), 4),
                "lr": round(float(fkw["uniform_lr_int"][0]), 4),
                "eta_fat": round(float(fkw["uniform_eta_fat"][0]), 4),
            })
        else:
            fkw = d["field_kwargs"]
            gaps = torch.softmax(fkw["kern_z_logits"], dim=-1)
            mu_z = 0.08 + 0.84 * (torch.cumsum(gaps, dim=-1) - 0.5 * gaps)
            w_mix = torch.softmax(fkw["kern_mix_logits"], dim=-1)
            rec.update({
                "sigma_s": round(float(d["sigma_s"][0]), 4),
                "sigma_m": round(float(d["sigma_m"][0]), 4),
                "r_loc": round(float(d["r_loc"][0]), 4),
                "r_comp": round(float(d["r_comp"][0]), 4),
                "drift_z": round(float(d["drift_z"][0]), 4),
                "gamma_inh": round(float(d["gamma_inh"][0]), 4),
                "lambda_th": round(float(d["lambda_th"][0]), 5),
                "sigma_xi": round(float(d["sigma_xi"][0]), 4),
                "temp": round(float(d["temp"][0]), 4),
                "beta_2": round(float(d["beta_2"][0]), 4),
                "kern_z": [round(float(x), 3) for x in mu_z[0].tolist()],
                "kern_sigma": [round(float(x), 3) for x in fkw["kern_sigma"][0].tolist()],
                "kern_w": [round(float(x), 3) for x in w_mix[0].tolist()],
                "kern_alpha": [round(float(x), 3) for x in fkw["kern_alpha"][0].tolist()],
                "kern_lr": [round(float(x), 3) for x in fkw["kern_lr_int"][0].tolist()],
            })
            if "kern_eta_fat" in fkw:
                rec["kern_eta_fat"] = [round(float(x), 3) for x in fkw["kern_eta_fat"][0].tolist()]
            if "kern_c0" in fkw:
                rec["kern_c0"] = [round(float(x), 3) for x in fkw["kern_c0"][0].tolist()]
        rows.append(rec)
    return rows


def _aggregate_worlds(
    arm_seed_world_metrics: dict[str, dict[int, list[dict[str, float]]]],
    arm_name: str,
    train_seeds: tuple[int, ...],
    n_eval: int,
) -> dict[str, list[float]]:
    return {
        m: [
            float(
                np.mean(
                    [
                        float(arm_seed_world_metrics[arm_name][s][w_i][m])
                        for s in train_seeds
                        if math.isfinite(float(arm_seed_world_metrics[arm_name][s][w_i][m]))
                    ]
                )
            )
            for w_i in range(n_eval)
        ]
        for m in PROBE_METRICS
    }


def _seed_level_table(
    arm_seed_means: dict[str, dict[int, dict[str, float]]],
    train_seeds: tuple[int, ...],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for nm in ARM_ORDER:
        s_rows = [arm_seed_means[nm][s] for s in train_seeds]
        m_stats: dict[str, Any] = {"n_seeds": len(s_rows)}
        for m in SEED_SUMMARY_METRICS:
            arr = np.asarray([float(r[m]) for r in s_rows], dtype=np.float32)
            sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            ci_h = float(_t_crit_95(int(arr.size)) * sd / math.sqrt(int(arr.size))) if arr.size > 1 else 0.0
            m_stats[m] = {
                "per_seed": [round(float(x), 5) for x in arr.tolist()],
                "mean": round(float(np.mean(arr)), 5),
                "std": round(sd, 5),
                "min": round(float(np.min(arr)), 5),
                "max": round(float(np.max(arr)), 5),
                "t_ci95_half": round(ci_h, 5),
            }
        out[nm] = m_stats
    return out


def _paired_contrasts_table(arm_world_agg: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    tbl: dict[str, Any] = {}
    raw_primary: dict[str, float] = {}
    raw_secondary: dict[tuple[str, str], float] = {}

    for left, right in PAIRED_CONTRASTS:
        key = f"{left}__vs__{right}"
        tbl[key] = {"left": left, "right": right, "metrics": {}}
        for m in PROBE_METRICS:
            comp = _paired_comparison(arm_world_agg[left][m], arm_world_agg[right][m])
            tbl[key]["metrics"][m] = comp
            if m == "overall_return":
                raw_primary[key] = comp["p_exact"]
            else:
                raw_secondary[(key, m)] = comp["p_exact"]

    holm_p = holm_bonferroni_adjust(raw_primary)
    bh_p = benjamini_hochberg_adjust(raw_secondary)
    for key in tbl:
        tbl[key]["metrics"]["overall_return"]["p_holm"] = round(holm_p[key], 6)
        for m in PROBE_METRICS:
            if m != "overall_return":
                tbl[key]["metrics"][m]["p_fdr"] = round(bh_p[(key, m)], 6)
    return tbl


def run_preflight(device: torch.device) -> dict[str, Any]:
    """Oracle checks + bit-exact stream parity + 6-arm dual-perm == 0.0 & smoke throughput."""
    res: dict[str, Any] = {
        "mirror_s_oracle": calibrate_mirror_s_oracle(),
        "mirror_b4_oracle": calibrate_mirror_b4_oracle(),
        "stream_parity": {},
        "smoke": {},
    }
    registry = _RFStreamRegistry(device)

    for w_tag in WORLD_TAGS:
        res["stream_parity"][w_tag] = {}
        for split_name in ("dev", "eval"):
            for r_off in (0.0, -0.05):
                stream = registry.get(w_tag, split_name, reward_offset=r_off)
                w_live = build_probe_world(w_tag, stream.unit_seeds, split=split_name, reward_offset=r_off, device=device)
                x_live = w_live.reset()
                obs_f, tgt_f, rdy_f, _ = stream.get_tiled(1)
                act_rng = torch.Generator(device="cpu").manual_seed(1400 + (1 if split_name == "eval" else 0))
                r_hit_t = torch.full((stream.b_unit,), stream.r_hit, dtype=torch.float32, device=device)
                r_miss_t = torch.full((stream.b_unit,), stream.r_miss, dtype=torch.float32, device=device)
                r_off_t = torch.full((stream.b_unit,), stream.r_off, dtype=torch.float32, device=device)

                max_obs_d = max_rew_d = 0.0
                cm_mis = hm_mis = 0
                for t in range(stream.total_ticks):
                    max_obs_d = max(max_obs_d, float((obs_f[t] - x_live).abs().max().item()))
                    ract = torch.randint(0, stream.action_dim, (stream.b_unit,), generator=act_rng, dtype=torch.long).to(device)
                    x_live, rew_live, info = w_live.step(ract)
                    rdy_t = rdy_f[t]
                    hit_t = rdy_t & (ract == tgt_f[t])
                    rew_p = torch.where(rdy_t, torch.where(hit_t, r_hit_t, r_miss_t), r_off_t)
                    max_rew_d = max(max_rew_d, float((rew_p - rew_live).abs().max().item()))
                    cm_mis += int((rdy_t != info["is_commit"]).sum().item())
                    hm_mis += int((hit_t != info["is_hit"]).sum().item())
                assert max_obs_d == 0.0 and max_rew_d == 0.0 and cm_mis == 0 and hm_mis == 0
                res["stream_parity"][w_tag][f"{split_name}_off{r_off:+.2f}"] = {
                    "obs_diff": max_obs_d, "rew_diff": max_rew_d, "cm_mis": cm_mis, "hm_mis": hm_mis
                }

    gen_cpu = torch.Generator(device="cpu").manual_seed(515)
    stream_b4 = registry.get("mirror_b4", "dev", reward_offset=0.0)
    g_u = [sample_gumbel_stream(stream_b4.total_ticks, stream_b4.b_unit, stream_b4.action_dim, seed=900 + r, device=device) for r in range(2)]
    for spec in ARMS:
        g_center = make_rf_init_center(spec)
        raw_g = g_center + 0.30 * torch.randn((spec.dim,), generator=gen_cpu, dtype=torch.float32)
        dp, dm = _check_dual_perm_live(
            world_tag="mirror_b4", spec=spec, genome=raw_g, num_neurons=DEFAULT_NEURONS, device=device
        )
        assert dp == 0.0 and dm == 0
        cands = g_center[None, :] + 0.35 * torch.randn((33, spec.dim), generator=gen_cpu, dtype=torch.float32)
        cands[0].copy_(g_center)
        _ = _eval_candidates_on_dev(
            spec=spec, cand_vecs=cands, birth_seeds_reps=[101, 202], noise_seed=777,
            stream_dev=stream_b4, gumbel_unit_by_rep=g_u, num_neurons=DEFAULT_NEURONS, device=device,
        )
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        sc = _eval_candidates_on_dev(
            spec=spec, cand_vecs=cands, birth_seeds_reps=[101, 202], noise_seed=777,
            stream_dev=stream_b4, gumbel_unit_by_rep=g_u, num_neurons=DEFAULT_NEURONS, device=device,
        )
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        assert torch.isfinite(sc).all()
        res["smoke"][spec.name] = {
            "dual_perm_mirror_b4": dp,
            "mirror_b4_T3600_sec_per_gen": round(dt, 4),
            "center_score": round(float(sc[0].item()), 5),
            "best_score": round(float(sc.max().item()), 5),
        }

    backend, fn_v2, _ = _get_v2_rollout_fn(device, 16, 64, 4)
    res["v2_kernel_attrs_P16_N64_A4"] = query_kernel_attributes(backend, fn_v2)

    print("READOUT-FREE PROBE PREFLIGHT PASSED:", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    return res


def _print_probe_world_summary(world_tag: str, report: dict[str, Any]) -> None:
    print(f"\n==================== {world_tag.upper()} SUMMARY (EVAL n=20, 2 seeds x 4 reps) ====================", flush=True)
    for arm_name in ARM_ORDER:
        ci = report["eval_summary_ci95"][arm_name]
        diag = report["baseline_diagnostics"][arm_name]
        print(
            f"  {arm_name:<24s} | ret={_fmt4(ci['overall_return']['mean'], signed=True)} (±{ci['overall_return']['t_ci95_half']:.4f}) "
            f"| acc={_fmt4(ci['commit_acc']['mean'])} | e0={_fmt4(ci['era0_late_acc']['mean'])} "
            f"| e1={_fmt4(ci['era1_late_acc']['mean'])} | rev4={_fmt4(ci['revisit_first4_acc']['mean'])} "
            f"| rev8={_fmt4(ci['revisit_first8_acc']['mean'])} | act={diag['mean_active_frac']:.3f} "
            f"| jac={diag['era0_era1_active_jaccard']:.3f} | th={diag['mean_theta']:.3f} "
            f"| SNR={diag['subspace_snr_era0']:.2f}/{diag['subspace_snr_era1']:.2f}x",
            flush=True,
        )

    print(f"\n--- {world_tag.upper()} Key Paired Contrasts (n=20 worlds, exact 2^20 p) ---", flush=True)
    for key, row in report["paired_contrasts"].items():
        r_cmp = row["metrics"]["overall_return"]
        c_cmp = row["metrics"]["commit_acc"]
        rv4 = row["metrics"]["revisit_first4_acc"]
        print(
            f"  {key:<48s} | ret={_fmt4(r_cmp['diff_mean'], signed=True)} (p_holm={r_cmp['p_holm']:.5f}) "
            f"| acc={_fmt4(c_cmp['diff_mean'], signed=True)} | rev4={_fmt4(rv4['diff_mean'], signed=True)} (p={rv4['p_exact']:.5f})",
            flush=True,
        )

    print(f"\n--- {world_tag.upper()} Zero-Shot Width Scaling (`N=32..128` commit_acc / rev4) ---", flush=True)
    for arm_name in ARM_ORDER:
        sc = report["zeroshot_scaling"][arm_name]
        line = " ".join(f"N{n}={sc[str(n)]['commit_acc']['mean']:.4f}({sc[str(n)]['revisit_first4_acc']['mean']:.3f})" for n in SCALE_NEURONS)
        print(f"  {arm_name:<24s} | {line}", flush=True)


def run_probe_world_study(
    *,
    world_tag: str,
    device: torch.device,
    registry: _RFStreamRegistry,
    ckpt_state: dict[str, Any],
    ckpt_save_fn: Any,
    train_seeds: tuple[int, ...],
    evo_gens: int,
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    num_neurons: int,
    n_reps: int,
) -> dict[str, Any]:
    report_key = f"report::{world_tag}"
    if report_key in ckpt_state:
        print(f"\nLoaded complete cached report for {world_tag} from checkpoint.", flush=True)
        _print_probe_world_summary(world_tag, ckpt_state[report_key])
        return ckpt_state[report_key]

    t_world_start = time.perf_counter()
    stream_eval = registry.get(world_tag, "eval", reward_offset=0.0)
    n_eval = stream_eval.b_unit
    b_eval = n_eval * n_reps

    print(f"\n=== Phase 1 ({world_tag}): 6-Arm Equal-Budget SNES (`gens={evo_gens}`, `init={init_pop}`, `N={num_neurons}`) ===", flush=True)
    arm_genomes: dict[str, dict[int, torch.Tensor]] = {a: {} for a in ARM_ORDER}
    train_logs: dict[str, dict[str, Any]] = {a: {} for a in ARM_ORDER}

    for arm_name in ARM_ORDER:
        spec = ARM_BY_NAME[arm_name]
        for s in train_seeds:
            ck_key = f"train::{world_tag}::{arm_name}::s{s}"
            if ck_key in ckpt_state:
                rec = ckpt_state[ck_key]
                g_vec = rec["genome"].clone()
                tlog = rec["tlog"]
                src_tag = "ckpt"
            else:
                g_vec, tlog = train_rf_arm_seed(
                    world_tag=world_tag, spec=spec, train_seed=s, evo_gens=evo_gens,
                    init_pop=init_pop, pop_pairs=pop_pairs, birth_reps=birth_reps,
                    num_neurons=num_neurons, registry=registry, device=device,
                )
                ckpt_state[ck_key] = {"genome": g_vec.detach().cpu(), "tlog": tlog}
                ckpt_save_fn()
                src_tag = f"{tlog['train_sec']:.1f}s"
            arm_genomes[arm_name][s] = g_vec
            train_logs[arm_name][str(s)] = tlog
            print(
                f"  [{world_tag}] {arm_name:<24s} seed={s} ({src_tag}, {tlog['selected_stage']}) dev={tlog['final_dev_score']:+.4f}",
                flush=True,
            )

    print(f"\n=== Phase 2 ({world_tag}): Blind 20-World EVAL Rollouts ===", flush=True)
    eval_world_metrics: dict[str, dict[int, list[dict[str, float]]]] = {a: {} for a in ARM_ORDER}
    eval_seed_means: dict[str, dict[int, dict[str, float]]] = {a: {} for a in ARM_ORDER}
    eval_rewards: dict[str, dict[int, torch.Tensor]] = {a: {} for a in ARM_ORDER}
    diag_by_arm: dict[str, dict[str, float]] = {}

    for arm_name in ARM_ORDER:
        spec = ARM_BY_NAME[arm_name]
        seed_diags: list[dict[str, float]] = []
        for s in train_seeds:
            per_w, rew_t, diag = _evaluate_arm_probe(
                world_tag=world_tag, spec=spec, genome=arm_genomes[arm_name][s],
                train_seed=s, num_neurons=num_neurons, n_reps=n_reps,
                registry=registry, device=device, collect_diagnostics=True,
            )
            assert diag is not None
            seed_diags.append(diag)
            eval_rewards[arm_name][s] = rew_t
            eval_world_metrics[arm_name][s] = per_w
            eval_seed_means[arm_name][s] = {
                m: round(float(np.mean([float(r[m]) for r in per_w if math.isfinite(float(r[m]))])), 5)
                for m in PROBE_METRICS
            }
        diag_keys = list(seed_diags[0].keys())
        diag_by_arm[arm_name] = {k: round(float(np.mean([d[k] for d in seed_diags])), 5) for k in diag_keys}

    eval_world_agg = {a: _aggregate_worlds(eval_world_metrics, a, train_seeds, n_eval) for a in ARM_ORDER}
    eval_summary_ci95 = {a: {m: _summarize_vector(eval_world_agg[a][m]) for m in PROBE_METRICS} for a in ARM_ORDER}
    seed_stats = _seed_level_table(eval_seed_means, train_seeds)
    paired_contrasts = _paired_contrasts_table(eval_world_agg)
    decoded_genomes = {a: _decode_summary_rows(a, arm_genomes[a], eval_seed_means[a]) for a in ARM_ORDER}

    print(f"\n=== Phase 3 ({world_tag}): Live Causal & Invariance Battery ===", flush=True)
    n_int_def = num_neurons - stream_eval.action_dim
    les_mask_rf = torch.ones((b_eval, num_neurons), dtype=torch.float32, device=device)
    les_mask_rf[:, : n_int_def // 4] = 0.0
    les_mask_v2 = torch.ones((b_eval, num_neurons), dtype=torch.float32, device=device)
    les_mask_v2[:, : num_neurons // 4] = 0.0

    ctrl_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("no_plasticity", "intact_minus_ctrl", {"plastic": False}),
        ("shuffled_reward", "intact_minus_ctrl", {"use_shuf": True}),
        ("omit_sensory", "intact_minus_ctrl", {"omit_sensory": True}),
        ("tax_neg005", "ctrl_minus_intact", {"reward_offset": -0.05}),
        ("lesion_25pct", "ctrl_minus_intact", {"use_les25": True}),
    ]

    causal_controls: dict[str, Any] = {}
    for ctrl_name, diff_dir, ckw in ctrl_specs:
        causal_controls[ctrl_name] = {}
        for arm_name in ARM_ORDER:
            spec = ARM_BY_NAME[arm_name]
            per_seed_rows: list[list[dict[str, float]]] = []
            les_use = (les_mask_rf if spec.engine == "rf" else les_mask_v2) if ckw.get("use_les25", False) else None
            for s in train_seeds:
                shuf_r = None
                if ckw.get("use_shuf", False):
                    perm_gen = torch.Generator(device="cpu").manual_seed(700_000 + int(s))
                    t_perm = torch.randperm(stream_eval.total_ticks, generator=perm_gen).to(device)
                    shuf_r = eval_rewards[arm_name][s][t_perm].contiguous()
                rows_c, _, _ = _evaluate_arm_probe(
                    world_tag=world_tag, spec=spec, genome=arm_genomes[arm_name][s],
                    train_seed=s, num_neurons=num_neurons, n_reps=n_reps, registry=registry, device=device,
                    plastic=bool(ckw.get("plastic", True)),
                    reward_offset=float(ckw.get("reward_offset", 0.0)),
                    lesion_mask=les_use,
                    shuffled_rewards=shuf_r,
                    omit_sensory=bool(ckw.get("omit_sensory", False)),
                )
                per_seed_rows.append(rows_c)
            ctrl_agg = {
                m: [
                    float(np.mean([float(per_seed_rows[si][wi][m]) for si in range(len(train_seeds)) if math.isfinite(float(per_seed_rows[si][wi][m]))]))
                    for wi in range(n_eval)
                ]
                for m in KEY_CONTROL_METRICS
            }
            if ctrl_name == "tax_neg005":
                ctrl_agg["adj_overall_return"] = [v + 0.05 for v in ctrl_agg["overall_return"]]
            ctrl_ci95 = {m: _summarize_vector(vals) for m, vals in ctrl_agg.items()}
            paired_diff: dict[str, Any] = {}
            for m in KEY_CONTROL_METRICS:
                if diff_dir == "intact_minus_ctrl":
                    paired_diff[m] = _paired_comparison(eval_world_agg[arm_name][m], ctrl_agg[m])
                else:
                    cmp_vals = ctrl_agg["adj_overall_return"] if (ctrl_name == "tax_neg005" and m == "overall_return") else ctrl_agg[m]
                    paired_diff[m] = _paired_comparison(cmp_vals, eval_world_agg[arm_name][m])
            causal_controls[ctrl_name][arm_name] = {"ci95": ctrl_ci95, "paired_diff_vs_intact": paired_diff}

    dual_perm_trained: dict[str, Any] = {}
    for arm_name in ARM_ORDER:
        dmax, dmis = _check_dual_perm_live(
            world_tag=world_tag, spec=ARM_BY_NAME[arm_name],
            genome=arm_genomes[arm_name][train_seeds[0]], num_neurons=num_neurons, device=device,
        )
        assert dmax == 0.0 and dmis == 0, f"Trained dual perm fail ({world_tag}, {arm_name}): diff={dmax}, mis={dmis}"
        dual_perm_trained[arm_name] = {"max_diff": dmax, "act_mismatches": dmis}
    causal_controls["dual_perm_trained"] = dual_perm_trained

    print(f"\n=== Phase 4 ({world_tag}): Zero-Shot Width Scaling N in {SCALE_NEURONS} ===", flush=True)
    zeroshot_scaling: dict[str, dict[str, Any]] = {a: {} for a in ARM_ORDER}
    for arm_name in ARM_ORDER:
        spec = ARM_BY_NAME[arm_name]
        for n_w in SCALE_NEURONS:
            per_seed_rows = []
            for s in train_seeds:
                rows_n, _, _ = _evaluate_arm_probe(
                    world_tag=world_tag, spec=spec, genome=arm_genomes[arm_name][s],
                    train_seed=s, num_neurons=n_w, n_reps=n_reps, registry=registry, device=device,
                )
                per_seed_rows.append(rows_n)
            sc_agg = {
                m: [
                    float(np.mean([float(per_seed_rows[si][wi][m]) for si in range(len(train_seeds)) if math.isfinite(float(per_seed_rows[si][wi][m]))]))
                    for wi in range(n_eval)
                ]
                for m in ("overall_return", "commit_acc", "era1_late_acc", "revisit_first4_acc", "revisit_first8_acc")
            }
            zeroshot_scaling[arm_name][str(n_w)] = {m: _summarize_vector(vals) for m, vals in sc_agg.items()}

    report = {
        "world_tag": world_tag,
        "world_wall_sec": round(time.perf_counter() - t_world_start, 2),
        "train_logs": train_logs,
        "eval_summary_ci95": eval_summary_ci95,
        "seed_stats": seed_stats,
        "paired_contrasts": paired_contrasts,
        "baseline_diagnostics": diag_by_arm,
        "decoded_genomes": decoded_genomes,
        "causal_controls": causal_controls,
        "zeroshot_scaling": zeroshot_scaling,
        "best_seed_by_arm": {
            a: int(max(train_seeds, key=lambda s: eval_seed_means[a][s]["overall_return"]))
            for a in ARM_ORDER
        },
        "eval_seed_means": {a: {str(s): eval_seed_means[a][s] for s in train_seeds} for a in ARM_ORDER},
    }
    ckpt_state[report_key] = report
    ckpt_save_fn()
    _print_probe_world_summary(world_tag, report)
    return report


def run_cross_world_transfer(
    *,
    reports_by_world: dict[str, dict[str, Any]],
    ckpt_state: dict[str, Any],
    registry: _RFStreamRegistry,
    num_neurons: int,
    n_reps: int,
    device: torch.device,
) -> dict[str, Any]:
    transfer_arms = ("RF_Blueprint_NP", "RF_Blueprint_Hebb", "RF_Uniform_NP", "V2_Full_18")
    trained_worlds = [w for w in WORLD_TAGS if w in reports_by_world]
    if len(trained_worlds) < 2:
        return {}

    print("\n=== Phase 5: Cross-World Zero-Shot Single-Genome Transfer Matrix ===", flush=True)
    xfer: dict[str, Any] = {}
    for arm_name in transfer_arms:
        spec = ARM_BY_NAME[arm_name]
        xfer[arm_name] = {}
        for src_w in trained_worlds:
            best_s = int(reports_by_world[src_w]["best_seed_by_arm"][arm_name])
            rec = ckpt_state[f"train::{src_w}::{arm_name}::s{best_s}"]
            genome = rec["genome"].clone()
            xfer[arm_name][src_w] = {}
            for tgt_w in trained_worlds:
                per_w, _, _ = _evaluate_arm_probe(
                    world_tag=tgt_w, spec=spec, genome=genome, train_seed=best_s,
                    num_neurons=num_neurons, n_reps=n_reps, registry=registry, device=device,
                )
                xfer[arm_name][src_w][tgt_w] = {
                    m: round(float(np.mean([float(r[m]) for r in per_w if math.isfinite(float(r[m]))])), 4)
                    for m in ("overall_return", "commit_acc", "revisit_first4_acc", "revisit_first8_acc")
                }
            row_txt = " ".join(
                f"{tw}={xfer[arm_name][src_w][tw]['commit_acc']:.3f}({xfer[arm_name][src_w][tw]['overall_return']:+.3f})"
                for tw in trained_worlds
            )
            print(f"  {arm_name:<24s} src={src_w:<13s} (s{best_s}) -> {row_txt}", flush=True)
    return xfer


def main() -> None:
    parser = argparse.ArgumentParser(description="Readout-Free Unified Spatial Tissue Probe Benchmark.")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--worlds", type=str, default=",".join(WORLD_TAGS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_TRAIN_SEEDS))
    parser.add_argument("--evo-gens", type=int, default=DEFAULT_EVO_GENS)
    parser.add_argument("--init-pop", type=int, default=DEFAULT_INIT_POP)
    parser.add_argument("--pop-pairs", type=int, default=DEFAULT_POP_PAIRS)
    parser.add_argument("--birth-reps", type=int, default=DEFAULT_BIRTH_REPS)
    parser.add_argument("--eval-reps", type=int, default=DEFAULT_EVAL_REPS)
    parser.add_argument("--neurons", type=int, default=DEFAULT_NEURONS)
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_PATH))
    parser.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT_PATH))
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    dev = torch.device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    if args.preflight:
        run_preflight(dev)
        return

    preflight_res = run_preflight(dev)
    worlds_run = tuple(w.strip() for w in str(args.worlds).split(",") if w.strip())
    for w in worlds_run:
        if w not in WORLD_TAGS:
            raise ValueError(f"Unknown world {w!r}; expected in {WORLD_TAGS}")

    ckpt_path = Path(args.ckpt)
    out_path = Path(args.out)
    ckpt_state: dict[str, Any] = {} if (args.no_resume or not ckpt_path.exists()) else torch.load(ckpt_path, map_location="cpu", weights_only=False)

    def _save_ckpt() -> None:
        _save_ckpt_atomic(ckpt_state, ckpt_path)

    t_all = time.perf_counter()
    registry = _RFStreamRegistry(dev)
    reports_by_world: dict[str, dict[str, Any]] = {}
    for w_tag in worlds_run:
        reports_by_world[w_tag] = run_probe_world_study(
            world_tag=w_tag,
            device=dev,
            registry=registry,
            ckpt_state=ckpt_state,
            ckpt_save_fn=_save_ckpt,
            train_seeds=tuple(int(s) for s in args.seeds),
            evo_gens=int(args.evo_gens),
            init_pop=int(args.init_pop),
            pop_pairs=int(args.pop_pairs),
            birth_reps=int(args.birth_reps),
            num_neurons=int(args.neurons),
            n_reps=int(args.eval_reps),
        )

    xfer = run_cross_world_transfer(
        reports_by_world=reports_by_world,
        ckpt_state=ckpt_state,
        registry=registry,
        num_neurons=int(args.neurons),
        n_reps=int(args.eval_reps),
        device=dev,
    )

    total_wall = round(time.perf_counter() - t_all, 2)
    payload = {
        "protocol": "readout_free_unified_spatial_probe_20seed",
        "config": {
            "worlds": list(worlds_run),
            "arms": list(ARM_ORDER),
            "train_seeds": [int(s) for s in args.seeds],
            "init_pop": int(args.init_pop),
            "evo_gens": int(args.evo_gens),
            "pop_pairs": int(args.pop_pairs),
            "birth_reps": int(args.birth_reps),
            "num_neurons": int(args.neurons),
            "eval_reps": int(args.eval_reps),
            "k_inner_rf": DEFAULT_K_INNER,
            "total_wall_sec": total_wall,
        },
        "preflight": preflight_res,
        "worlds": reports_by_world,
        "cross_world_transfer": xfer,
    }
    _save_json_atomic(payload, out_path)
    print(f"\nSaved readout-free probe results to `{out_path}` ({total_wall:.1f}s total).", flush=True)


if __name__ == "__main__":
    main()
