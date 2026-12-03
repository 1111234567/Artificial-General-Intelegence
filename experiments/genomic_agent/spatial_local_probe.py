"""Controlled probe benchmark comparing Mode B/A spatial Gaussian-field zero-backprop arms.

Tests whether continuous 2D cylindrical coordinates + Gaussian kernel fields + 3-equation
strictly local zero-backprop dynamics (`SpatialB_Blueprint_G4` & `SpatialA_RandPatch_G6`)
unlock functional differentiation, multi-rule retention (`rev4`/`rev8`), and zero-shot
scaling across:
  - `mirror_s`: Newly calibrated `StructuredRevisitWorld` (3 correlated 4-port feature
    groups + 4 noise ports, double-XOR 4-class linear ceiling 25.0%, `r0 -> r1 -> r0`
    full derangement switch).
  - `mirror_a`: `TemporalXORDistractorWorld` (P=12, A=4, T=2160).
  - `mirror_b`: `SubspaceDriftWorld` (P=16, A=4, xor2_4act, T=1800).

Includes all 4 falsification controls (`SpatialB_FrozenInternal`, `SpatialB_NoFatigue`,
`UniformNoSpace_Local`, and `V2_Full_18`), Ridge Oracle verification, bit-exact stream
parity, live causal/invariance battery (`dual_perm == 0.0`, `tax_neg005`, `lesion_25pct`),
`N=32..128` zero-shot scaling, and cross-world single-genome zero-shot transfer.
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

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from experiments.continual_benchmark.stats import (
    _t_crit_95,
    benjamini_hochberg_adjust,
    holm_bonferroni_adjust,
)
from experiments.genomic_agent.litmus_worlds import (
    PHASE_DIST,
    SubspaceDriftConfig,
    SubspaceDriftWorld,
    TemporalXORDistractorConfig,
    TemporalXORDistractorWorld,
    _fit_ridge_eval,
)
from experiments.genomic_agent.minimal_ablation_study import (
    _fmt4,
    _paired_comparison,
    _save_ckpt_atomic,
    _save_json_atomic,
    _summarize_vector,
)
from experiments.genomic_agent.minimal_cuda_kernel import get_minimal_nvrtc_backend
from experiments.genomic_agent.minimal_v2_benchmark import (
    ARM_BY_NAME as V2_ARM_BY_NAME,
    V2_W_CAP,
    _PrecomputedLitmusStream,
    decode_v2_genome,
    init_benchmark_arm_batch,
    make_arm_init_center as make_v2_init_center,
    make_litmus_world_config,
)
from experiments.genomic_agent.minimal_v2_kernel import minimal_v2_nvrtc_step, permute_v2_state_and_params
from experiments.genomic_agent.organism import sample_gumbel_stream
from experiments.genomic_agent.spatial_local_kernel import (
    DEFAULT_W_CAP,
    init_spatial_local_batch,
    pack_u32_masks,
    permute_spatial_state_and_params,
    query_kernel_attributes,
    spatial_local_nvrtc_rollout,
    unpack_u32_masks,
)
from experiments.genomic_agent.v3_organism import _first_k_commit_hits
from experiments.genomic_agent.world import DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS, _check_world_seed_split

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "spatial-local-probe"
DEFAULT_OUT_PATH = DATA_DIR / "spatial_local_probe_20seed.json"
DEFAULT_CKPT_PATH = DATA_DIR / "spatial_local_probe_ckpt.pt"

DEFAULT_TRAIN_SEEDS: tuple[int, ...] = (0, 1)
DEFAULT_NEURONS: int = 64
DEFAULT_INIT_POP: int = 96
DEFAULT_POP_PAIRS: int = 16  # (1 + 2*16) * 2 * 5 = 330 orgs
DEFAULT_BIRTH_REPS: int = 2
DEFAULT_EVO_GENS: int = 45
DEFAULT_EVAL_REPS: int = 4
DEFAULT_K_INNER: int = 2

WORLD_TAGS: tuple[str, ...] = ("mirror_s", "mirror_a", "mirror_b")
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
    ("SpatialB_Blueprint_G4", "SpatialA_RandPatch_G6"),
    ("SpatialB_Blueprint_G4", "SpatialB_FrozenInternal"),
    ("SpatialB_Blueprint_G4", "SpatialB_NoFatigue"),
    ("SpatialB_Blueprint_G4", "UniformNoSpace_Local"),
    ("SpatialB_Blueprint_G4", "V2_Full_18"),
    ("SpatialA_RandPatch_G6", "UniformNoSpace_Local"),
    ("SpatialA_RandPatch_G6", "V2_Full_18"),
    ("UniformNoSpace_Local", "V2_Full_18"),
)

# Strictly partition all 24 permutations of 4 actions into 12/12 by inversion-count parity
_ALL_PERMS_4: tuple[tuple[int, int, int, int], ...] = tuple(itertools.permutations(range(4)))


def _perm_parity(p: tuple[int, ...]) -> int:
    inv = sum(1 for i in range(len(p)) for j in range(i + 1, len(p)) if p[i] > p[j])
    return inv % 2


DEV_PERMS_4: tuple[tuple[int, int, int, int], ...] = tuple(p for p in _ALL_PERMS_4 if _perm_parity(p) == 0)
EVAL_PERMS_4: tuple[tuple[int, int, int, int], ...] = tuple(p for p in _ALL_PERMS_4 if _perm_parity(p) == 1)


@dataclass(frozen=True)
class StructuredRevisitConfig:
    """Configuration for `StructuredRevisitWorld` (`mirror_s`)."""

    port_dim: int = 16
    action_dim: int = 4
    era_lengths: tuple[int, int, int] = (360, 360, 360)
    noise_std: float = 0.05
    hit_reward: float = 1.0
    miss_penalty: float = -1.0
    reward_offset: float = 0.0

    @property
    def total_ticks(self) -> int:
        return int(sum(self.era_lengths))


def _sample_structured_rules(
    world_seed: int, split: str
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[int, int, int, int]]:
    _check_world_seed_split(world_seed, split)
    rng = random.Random(int(world_seed) * 1021 + (41 if split == "dev" else 89))
    r0 = DEV_PERMS_4[rng.randrange(len(DEV_PERMS_4))]
    pool1 = DEV_PERMS_4 if split == "dev" else EVAL_PERMS_4
    cands1 = [p for p in pool1 if all(a != b for a, b in zip(p, r0))]
    assert cands1, "No full derangement available in pool1"
    r1 = cands1[rng.randrange(len(cands1))]
    return (r0, r1, r0)


class StructuredRevisitWorld:
    """3-era structured non-linear revisit world (`mirror_s`): 25% linear ceiling, 4-action derangement."""

    def __init__(
        self,
        world_seeds: list[int] | tuple[int, ...] | int,
        *,
        split: str = "eval",
        config: StructuredRevisitConfig | None = None,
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
        self.config = config or StructuredRevisitConfig()
        self.device = torch.device(device)
        self.port_dim = int(self.config.port_dim)
        self.action_dim = int(self.config.action_dim)
        if self.port_dim != 16 or self.action_dim != 4:
            raise ValueError(f"StructuredRevisitWorld requires P=16, A=4; got P={self.port_dim}, A={self.action_dim}")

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

        self.port_perm = torch.arange(self.port_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        self.action_perm = torch.arange(self.action_dim, dtype=torch.long, device=self.device).unsqueeze(0).expand(self.batch_size, -1).clone()
        if randomize_layout_per_seed:
            for b_idx, s in enumerate(seeds):
                g = torch.Generator(device="cpu").manual_seed(int(s) * 8293 + 61)
                self.port_perm[b_idx] = torch.randperm(self.port_dim, generator=g).to(self.device)
                self.action_perm[b_idx] = torch.randperm(self.action_dim, generator=g).to(self.device)

        max_steps = self.total_ticks + 4
        c1_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32, device=self.device)
        c2_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32, device=self.device)
        c3_s = torch.zeros((self.batch_size, max_steps), dtype=torch.float32, device=self.device)
        dist_rad_s = torch.zeros((self.batch_size, max_steps, 4), dtype=torch.float32, device=self.device)
        noise_s = torch.zeros((self.batch_size, max_steps, self.port_dim), dtype=torch.float32, device=self.device)
        for b_idx, s in enumerate(seeds):
            g = torch.Generator(device="cpu").manual_seed(int(s) * 196613 + 31)
            b1 = (torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1).to(torch.float32)
            b2 = (torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1).to(torch.float32)
            b3 = (torch.randint(0, 2, (max_steps,), generator=g) * 2 - 1).to(torch.float32)
            dr = (torch.randint(0, 2, (max_steps, 4), generator=g) * 2 - 1).to(torch.float32)
            ns = torch.randn((max_steps, self.port_dim), generator=g, dtype=torch.float32) * float(self.config.noise_std)
            c1_s[b_idx] = b1.to(self.device)
            c2_s[b_idx] = b2.to(self.device)
            c3_s[b_idx] = b3.to(self.device)
            dist_rad_s[b_idx] = dr.to(self.device)
            noise_s[b_idx] = ns.to(self.device)

        self._c1_stream = c1_s
        self._c2_stream = c2_s
        self._c3_stream = c3_s
        self._dist_rad_stream = dist_rad_s
        self._noise_stream = noise_s
        self.t = 0

    def clone_with_permutations(
        self,
        *,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
    ) -> "StructuredRevisitWorld":
        cloned = StructuredRevisitWorld(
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
        c1 = self._c1_stream[:, t_idx]
        c2 = self._c2_stream[:, t_idx]
        c3 = self._c3_stream[:, t_idx]
        canon = torch.zeros((self.batch_size, self.port_dim), dtype=torch.float32, device=self.device)
        for grp_off, cv in ((0, c1), (4, c2), (8, c3)):
            canon[:, grp_off + 0] = cv
            canon[:, grp_off + 1] = -cv
            canon[:, grp_off + 2] = cv
            canon[:, grp_off + 3] = -cv
        canon[:, 12:16] = self._dist_rad_stream[:, t_idx]
        canon = canon + self._noise_stream[:, t_idx]
        return torch.gather(canon, 1, self.port_perm)

    @torch.no_grad()
    def step(self, agent_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        act = agent_action.to(device=self.device, dtype=torch.long)
        b_idx = torch.arange(self.batch_size, device=self.device)
        canon_act = torch.gather(self.action_perm, 1, act.unsqueeze(1)).squeeze(1)

        t_idx = min(self.t, self.total_ticks)
        era = self.current_era(t_idx)
        c1 = self._c1_stream[:, t_idx]
        c2 = self._c2_stream[:, t_idx]
        c3 = self._c3_stream[:, t_idx]
        bit_a = ((c1 * c2) > 0.0).long()
        bit_b = ((c2 * c3) > 0.0).long()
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
        return StructuredRevisitConfig(reward_offset=float(reward_offset))
    return make_litmus_world_config(world_tag, reward_offset=float(reward_offset))


def build_probe_world(
    world_tag: str,
    world_seeds: list[int] | tuple[int, ...],
    *,
    split: str,
    reward_offset: float = 0.0,
    device: torch.device,
) -> Any:
    cfg = make_probe_world_config(world_tag, reward_offset=reward_offset)
    if world_tag == "mirror_s":
        return StructuredRevisitWorld(list(world_seeds), split=split, config=cfg, device=device)
    if world_tag == "mirror_a":
        return TemporalXORDistractorWorld(list(world_seeds), split=split, config=cfg, device=device)
    if world_tag == "mirror_b":
        return SubspaceDriftWorld(list(world_seeds), split=split, config=cfg, device=device)
    raise ValueError(f"Unknown world_tag {world_tag!r}")


@dataclass(frozen=True)
class ProbeArmSpec:
    """Benchmark arm spec across Route-B spatial modes, ablations, and `V2_Full_18`."""

    name: str
    engine: str  # "spatial" | "v2"
    spatial_mode: str  # "blueprint" | "randpatch" | "uniform" | "v2"
    dim: int
    k_inner: int = DEFAULT_K_INNER
    frozen_internal: bool = False
    no_fatigue: bool = False
    plastic: bool = True


ARMS: tuple[ProbeArmSpec, ...] = (
    ProbeArmSpec("SpatialB_Blueprint_G4", engine="spatial", spatial_mode="blueprint", dim=41, k_inner=DEFAULT_K_INNER),
    ProbeArmSpec("SpatialA_RandPatch_G6", engine="spatial", spatial_mode="randpatch", dim=25, k_inner=DEFAULT_K_INNER),
    ProbeArmSpec("SpatialB_FrozenInternal", engine="spatial", spatial_mode="blueprint", dim=36, k_inner=DEFAULT_K_INNER, frozen_internal=True),
    ProbeArmSpec("SpatialB_NoFatigue", engine="spatial", spatial_mode="blueprint", dim=36, k_inner=DEFAULT_K_INNER, no_fatigue=True),
    ProbeArmSpec("UniformNoSpace_Local", engine="spatial", spatial_mode="uniform", dim=17, k_inner=DEFAULT_K_INNER),
    ProbeArmSpec("V2_Full_18", engine="v2", spatial_mode="v2", dim=18, k_inner=1),
)
ARM_ORDER: tuple[str, ...] = tuple(a.name for a in ARMS)
ARM_BY_NAME: dict[str, ProbeArmSpec] = {a.name: a for a in ARMS}


def make_probe_init_center(spec: ProbeArmSpec) -> torch.Tensor:
    """Return neutral search origin (`lr_mi == 0.0`, mild diversity across kernels)."""
    if spec.engine == "v2":
        return make_v2_init_center(V2_ARM_BY_NAME["V2_Full_18"])

    if spec.spatial_mode == "uniform":
        vec = [
            -0.4,  # p_conn_uniform
            -0.5,  # gamma_inh
            -0.2,  # is_IS
            -0.5,  # is_II
            -1.5,  # is_IM
            -1.5,  # is_b
            -1.5,  # w_delta_std
            0.0,   # lr_mi (strictly zero-centered)
            -1.0,  # c_0
            -2.0,  # lambda_th
            -0.5,  # gamma
            -1.0,  # v_lr
            -2.0,  # rho_0
            -1.0,  # temp
            0.2,   # uniform_alpha
            -1.5,  # uniform_lr_int
            -1.2,  # uniform_eta_fat
        ]
        assert len(vec) == spec.dim
        return torch.tensor(vec, dtype=torch.float32)

    # Global parameters shared by blueprint & randpatch (17 dims; -lambda_th when no_fatigue)
    vec = [
        -0.5,  # sigma_s
        -0.5,  # sigma_m
        -0.5,  # r_loc
        0.0,   # drift_z
        -0.5,  # gamma_inh
        -0.2,  # is_IS
        -0.5,  # is_II
        -1.5,  # is_IM
        -1.5,  # is_b
        -1.5,  # w_delta_std
        0.0,   # lr_mi (strictly zero-centered)
    ]
    if not spec.frozen_internal:
        vec.append(-1.0)  # c_0
    if not spec.no_fatigue:
        vec.append(-2.0)  # lambda_th
    vec.extend([
        -0.5,  # gamma
        -1.0,  # v_lr
        -2.0,  # rho_0
        -1.0,  # temp
    ])

    if spec.spatial_mode == "randpatch":
        vec.extend([
            -0.5,  # patch_sigma
            -0.8,  # dens_conc
            0.2,   # alpha_mu_logit
            0.0,   # alpha_disp
            -1.5,  # lr_int_mu_logit
            0.0,   # lr_int_disp
            -1.2,  # eta_fat_mu_logit
            0.0,   # eta_fat_disp
        ])
    else:
        # G=4 Ordered Blueprint Gaussian Kernels
        vec.extend([0.0, 0.0, 0.0, 0.0])         # kern_z_logits -> uniform [0.185, 0.395, 0.605, 0.815]
        vec.extend([-0.7, -0.7, -0.7, -0.7])     # kern_sigma -> ~0.25
        vec.extend([0.0, 0.0, 0.0, 0.0])         # kern_mix_logits -> uniform density
        vec.extend([0.8, 0.3, -0.2, 0.5])        # kern_alpha -> mild fast/slow seed diversity
        if not spec.frozen_internal:
            vec.extend([-1.5, -1.5, -1.5, -1.5]) # kern_lr_int -> ~0.27
        if not spec.no_fatigue:
            vec.extend([-1.2, -1.2, -1.2, -1.2]) # kern_eta_fat -> ~0.69
    assert len(vec) == spec.dim, f"{spec.name} dim mismatch: {len(vec)} != {spec.dim}"
    return torch.tensor(vec, dtype=torch.float32)


def decode_probe_genome(spec: ProbeArmSpec, raw_g: torch.Tensor) -> dict[str, Any]:
    """Decode `(..., dim)` probe genomes into physical parameters and field kwargs."""
    if spec.engine == "v2":
        return decode_v2_genome(V2_ARM_BY_NAME["V2_Full_18"], raw_g)
    if int(raw_g.shape[-1]) != spec.dim:
        raise ValueError(f"{spec.name} expects dim={spec.dim}, got {raw_g.shape[-1]}")

    zeros = torch.zeros_like(raw_g[..., 0])
    pos = 0
    if spec.spatial_mode == "uniform":
        p_conn_uniform = 0.05 + 0.90 * torch.sigmoid(raw_g[..., pos]); pos += 1
        gamma_inh = 1.20 * torch.sigmoid(raw_g[..., pos]); pos += 1
        is_is = 3.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        is_ii = 3.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        is_im = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        is_b = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        w_delta_std = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        lr_mi = 3.00 * torch.tanh(0.30 * raw_g[..., pos]); pos += 1
        c_0 = torch.sigmoid(raw_g[..., pos]); pos += 1
        lambda_th = 0.15 * torch.sigmoid(raw_g[..., pos]); pos += 1
        gamma = 0.90 * torch.sigmoid(raw_g[..., pos]); pos += 1
        v_lr = 0.30 * torch.sigmoid(raw_g[..., pos]); pos += 1
        rho_0 = 0.02 * torch.sigmoid(raw_g[..., pos]); pos += 1
        temp = 0.04 + 0.36 * torch.sigmoid(raw_g[..., pos]); pos += 1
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
            "lr_mi": lr_mi,
            "c_0": c_0,
            "lambda_th": lambda_th,
            "gamma": gamma,
            "v_lr": v_lr,
            "rho_0": rho_0,
            "temp": temp,
            "field_kwargs": {
                "uniform_alpha": u_alpha,
                "uniform_lr_int": u_lr_int,
                "uniform_eta_fat": u_eta_fat,
            },
        }

    sigma_s = 0.15 + 1.35 * torch.sigmoid(raw_g[..., pos]); pos += 1
    sigma_m = 0.15 + 1.35 * torch.sigmoid(raw_g[..., pos]); pos += 1
    r_loc = 0.10 + 0.55 * torch.sigmoid(raw_g[..., pos]); pos += 1
    drift_z = 0.30 * torch.tanh(0.40 * raw_g[..., pos]); pos += 1
    gamma_inh = 1.20 * torch.sigmoid(raw_g[..., pos]); pos += 1
    is_is = 3.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
    is_ii = 3.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
    is_im = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
    is_b = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
    w_delta_std = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
    lr_mi = 3.00 * torch.tanh(0.30 * raw_g[..., pos]); pos += 1
    if spec.frozen_internal:
        c_0 = zeros
    else:
        c_0 = torch.sigmoid(raw_g[..., pos]); pos += 1
    if spec.no_fatigue:
        lambda_th = zeros
    else:
        lambda_th = 0.15 * torch.sigmoid(raw_g[..., pos]); pos += 1
    gamma = 0.90 * torch.sigmoid(raw_g[..., pos]); pos += 1
    v_lr = 0.30 * torch.sigmoid(raw_g[..., pos]); pos += 1
    rho_0 = 0.02 * torch.sigmoid(raw_g[..., pos]); pos += 1
    temp = 0.04 + 0.36 * torch.sigmoid(raw_g[..., pos]); pos += 1

    fkw: dict[str, Any] = {}
    if spec.spatial_mode == "randpatch":
        fkw["patch_sigma"] = 0.10 + 0.45 * torch.sigmoid(raw_g[..., pos]); pos += 1
        fkw["dens_conc"] = 4.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        fkw["alpha_mu_logit"] = raw_g[..., pos]; pos += 1
        fkw["alpha_disp"] = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        fkw["lr_int_mu_logit"] = raw_g[..., pos]; pos += 1
        fkw["lr_int_disp"] = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
        fkw["eta_fat_mu_logit"] = raw_g[..., pos]; pos += 1
        fkw["eta_fat_disp"] = 2.00 * torch.sigmoid(raw_g[..., pos]); pos += 1
    else:
        fkw["kern_z_logits"] = raw_g[..., pos : pos + 4]; pos += 4
        fkw["kern_sigma"] = 0.10 + 0.45 * torch.sigmoid(raw_g[..., pos : pos + 4]); pos += 4
        fkw["kern_mix_logits"] = raw_g[..., pos : pos + 4]; pos += 4
        fkw["kern_alpha"] = 0.05 + 0.94 * torch.sigmoid(raw_g[..., pos : pos + 4]); pos += 4
        if not spec.frozen_internal:
            fkw["kern_lr_int"] = 1.50 * torch.sigmoid(raw_g[..., pos : pos + 4]); pos += 4
        if not spec.no_fatigue:
            fkw["kern_eta_fat"] = 3.00 * torch.sigmoid(raw_g[..., pos : pos + 4]); pos += 4

    assert pos == spec.dim, f"{spec.name} decoded {pos} != {spec.dim}"
    return {
        "sigma_s": sigma_s,
        "sigma_m": sigma_m,
        "r_loc": r_loc,
        "drift_z": drift_z,
        "gamma_inh": gamma_inh,
        "init_std_blocks": torch.stack([is_is, is_ii, is_im], dim=-1),
        "init_std_b": is_b,
        "w_delta_std": w_delta_std,
        "lr_mi": lr_mi,
        "c_0": c_0,
        "lambda_th": lambda_th,
        "gamma": gamma,
        "v_lr": v_lr,
        "rho_0": rho_0,
        "temp": temp,
        "field_kwargs": fkw,
    }


def init_v2_compact_batch(
    *,
    b_size: int,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Initialize coalesced `(B, V, N)` + bitmask buffers matching `init_minimal_v2_batch` (`decay_init=False`)."""
    dec = decode_v2_genome(V2_ARM_BY_NAME["V2_Full_18"], raw_genomes.to(device=device, dtype=torch.float32))
    p_conn_v = dec["p_conn"]
    is_blk = dec["init_std_blocks"]
    is_b_v = dec["init_std_b"]
    w_d_std_v = dec["w_delta_std"]
    lr_blk = dec["lr_blocks"]

    v_tot = port_dim + num_neurons + action_dim
    s_sl = slice(0, port_dim)
    i_sl = slice(port_dim, port_dim + num_neurons)
    m_sl = slice(port_dim + num_neurons, v_tot)

    uniq_map: dict[int, int] = {}
    uniq_seeds: list[int] = []
    seed_idx_list: list[int] = []
    for raw_seed in birth_seeds:
        sk = int(raw_seed)
        if sk not in uniq_map:
            uniq_map[sk] = len(uniq_seeds)
            uniq_seeds.append(sk)
        seed_idx_list.append(uniq_map[sk])

    u_l, gw_l, gb_l, gd_l = [], [], [], []
    for sk in uniq_seeds:
        gen = torch.Generator(device="cpu").manual_seed(sk)
        u_l.append(torch.rand((v_tot, v_tot), generator=gen, dtype=torch.float32))
        gw_l.append(torch.randn((v_tot, v_tot), generator=gen, dtype=torch.float32))
        gb_l.append(torch.randn((num_neurons,), generator=gen, dtype=torch.float32))
        gd_l.append(torch.randn((num_neurons,), generator=gen, dtype=torch.float32))

    seed_idx_dev = torch.tensor(seed_idx_list, dtype=torch.long, device=device)
    u_edge = torch.stack(u_l, dim=0).to(device)[seed_idx_dev]
    g_w = torch.stack(gw_l, dim=0).to(device)[seed_idx_dev]
    g_b = torch.stack(gb_l, dim=0).to(device)[seed_idx_dev]
    g_delta = torch.stack(gd_l, dim=0).to(device)[seed_idx_dev]

    valid_ii_bool = u_edge[:, i_sl, i_sl] < p_conn_v[:, None, None]
    valid_ii_f = valid_ii_bool.to(torch.float32)

    deg_is = float(port_dim)
    deg_ii = (p_conn_v * float(num_neurons)).clamp_min(1.0)
    deg_im = float(action_dim)
    deg_mi = float(num_neurons)

    w_init_is = (g_w[:, i_sl, s_sl] * is_blk[:, 0:1, None]) / math.sqrt(deg_is)
    w_init_ii = (g_w[:, i_sl, i_sl] * valid_ii_f * is_blk[:, 1:2, None]) * torch.rsqrt(deg_ii)[:, None, None]
    w_init_im = (g_w[:, i_sl, m_sl] * is_blk[:, 2:3, None]) / math.sqrt(deg_im)
    w_init_T = torch.cat([w_init_is, w_init_ii, w_init_im], dim=2).transpose(1, 2).contiguous()

    param_bufs: dict[str, Any] = {
        "W_init_T": w_init_T,
        "valid_ii_u32": pack_u32_masks(valid_ii_bool, 4),
        "inv_d_is": torch.full((b_size,), 1.0 / deg_is, dtype=torch.float32, device=device),
        "inv_d_ii": (1.0 / deg_ii).contiguous(),
        "inv_d_im": torch.full((b_size,), 1.0 / deg_im, dtype=torch.float32, device=device),
        "inv_d_mi": torch.full((b_size,), 1.0 / deg_mi, dtype=torch.float32, device=device),
        "lr_is": lr_blk[:, 0].contiguous(),
        "lr_ii": lr_blk[:, 1].contiguous(),
        "lr_im": lr_blk[:, 2].contiguous(),
        "lr_mi": lr_blk[:, 3].contiguous(),
        "b_init": (g_b * is_b_v[:, None]).contiguous(),
        "w_delta": (g_delta * w_d_std_v[:, None]).contiguous(),
        "alpha": dec["alpha"].contiguous(),
        "lr_b": dec["lr_b"].contiguous(),
        "v_lr": dec["v_lr"].contiguous(),
        "gamma": dec["gamma"].contiguous(),
        "rho_0": dec["rho_0"].contiguous(),
        "temp": dec["temp"].contiguous(),
        "beta_1": dec["beta_1"].contiguous(),
        "beta_2": dec["beta_2"].contiguous(),
        "w_cap": torch.full((b_size,), float(V2_W_CAP), dtype=torch.float32, device=device),
    }
    state_bufs: dict[str, torch.Tensor] = {
        "h": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "prev_h": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "prev_a": torch.zeros((b_size, action_dim), dtype=torch.float32, device=device),
        "prev_q": torch.zeros((b_size, action_dim), dtype=torch.float32, device=device),
        "prev_delta": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "v_0": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "prev_reward": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "b_d": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "E_b": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "M_b": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "V_b": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "W_d_T": torch.zeros((b_size, v_tot, num_neurons), dtype=torch.float32, device=device),
        "E_T": torch.zeros((b_size, v_tot, num_neurons), dtype=torch.float32, device=device),
        "M_tr_T": torch.zeros((b_size, v_tot, num_neurons), dtype=torch.float32, device=device),
        "V_sq_T": torch.zeros((b_size, v_tot, num_neurons), dtype=torch.float32, device=device),
        "W_d_mi": torch.zeros((b_size, action_dim, num_neurons), dtype=torch.float32, device=device),
        "M_mi": torch.zeros((b_size, action_dim, num_neurons), dtype=torch.float32, device=device),
        "V_mi": torch.zeros((b_size, action_dim, num_neurons), dtype=torch.float32, device=device),
    }
    return state_bufs, param_bufs


def _make_v2_rollout_src(p_cap: int, a_cap: int, w_ii: int, blk_t: int) -> str:
    min_blk = 10 if int(blk_t) <= 64 else 4
    return f"""
#define P_CAP {int(p_cap)}
#define A_CAP {int(a_cap)}
#define W_II {int(w_ii)}
#define BLK_T {int(blk_t)}
#define MIN_BLK {int(min_blk)}
#define MAX_N 128
#define ADAPT_EPS 1e-5f
""" + r"""
__device__ __forceinline__ float sorted_sum(float* vals, int count) {
    for (int i = 1; i < count; ++i) {
        float key = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > key) {
            vals[j + 1] = vals[j];
            --j;
        }
        vals[j + 1] = key;
    }
    float acc = 0.0f;
    for (int i = 0; i < count; ++i) {
        acc += vals[i];
    }
    return acc;
}

__device__ __forceinline__ float clip_f(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}

__device__ __forceinline__ float adapt_step(
    float g, float* mp, float* vp, int use_adapt, float b1, float b2, float ib1, float ib2
) {
    if (!use_adapt) {
        return g;
    }
    float mn = (b1 > 0.0f) ? (b1 * (*mp) + (1.0f - b1) * g) : g;
    float vn = b2 * (*vp) + (1.0f - b2) * (g * g);
    *mp = mn;
    *vp = vn;
    return (mn * ib1) / (sqrtf(vn * ib2) + ADAPT_EPS);
}

extern "C" __global__ void __launch_bounds__(BLK_T, MIN_BLK) v2_rollout_fused_kernel(
    int B,
    int b_unit,
    int g_mod,
    int P,
    int N,
    int A,
    int V,
    int t_start,
    int t_end,
    int plastic,
    int use_trace,
    int use_delta_fb,
    int use_adapt,
    int use_dgate,
    int deterministic,
    int has_gumbel,
    int has_lesion,
    int omit_sensory,
    int zero_h_wait,
    int has_shuffled,
    int record_metrics,
    int collect_diagnostics,
    int win_e0_start,
    int win_e0_end,
    int win_e1_start,
    int win_e1_end,
    float r_hit,
    float r_miss,
    float r_off,
    const float* __restrict__ obs_unit,
    const long long* __restrict__ tgt_unit,
    const unsigned char* __restrict__ rdy_unit,
    const long long* __restrict__ phs_unit,
    const float* __restrict__ gumbel_unit,
    const float* __restrict__ shuffled_rewards,
    const float* __restrict__ lesion_mask,
    float* __restrict__ h,
    float* __restrict__ prev_h,
    float* __restrict__ prev_a,
    float* __restrict__ prev_q,
    float* __restrict__ prev_delta,
    float* __restrict__ v_0,
    float* __restrict__ prev_reward,
    float* __restrict__ reward_sum,
    float* __restrict__ b_d,
    float* __restrict__ E_b,
    float* __restrict__ M_b_arr,
    float* __restrict__ V_b_arr,
    const float* __restrict__ W_init_T,
    float* __restrict__ W_d_T,
    float* __restrict__ E_T,
    float* __restrict__ M_tr_T,
    float* __restrict__ V_sq_T,
    float* __restrict__ W_d_mi,
    float* __restrict__ M_mi,
    float* __restrict__ V_mi,
    const unsigned int* __restrict__ valid_ii_u32,
    const float* __restrict__ inv_d_is_arr,
    const float* __restrict__ inv_d_ii_arr,
    const float* __restrict__ inv_d_im_arr,
    const float* __restrict__ inv_d_mi_arr,
    const float* __restrict__ lr_is_arr,
    const float* __restrict__ lr_ii_arr,
    const float* __restrict__ lr_im_arr,
    const float* __restrict__ lr_mi_arr,
    const float* __restrict__ b_init,
    const float* __restrict__ w_delta,
    const float* __restrict__ alpha_arr,
    const float* __restrict__ lr_b_arr,
    const float* __restrict__ v_lr_arr,
    const float* __restrict__ gamma_arr,
    const float* __restrict__ rho_0_arr,
    const float* __restrict__ temp_arr,
    const float* __restrict__ beta1_arr,
    const float* __restrict__ beta2_arr,
    const float* __restrict__ w_cap_arr,
    long long* __restrict__ out_action,
    float* __restrict__ out_logits,
    float* __restrict__ out_value,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht,
    float* __restrict__ diag_act_sum,
    float* __restrict__ diag_h_e0,
    float* __restrict__ diag_h_e1
) {
    int b = (int)blockIdx.x;
    if (b >= B) {
        return;
    }
    int tid = (int)threadIdx.x;
    int w_id = b % b_unit;
    int g_id = b % g_mod;

    __shared__ float sh_x[P_CAP];
    __shared__ float sh_pa[A_CAP];
    __shared__ float sh_pq[A_CAP];
    __shared__ float sh_ph[MAX_N];
    __shared__ float sh_em[A_CAP];
    __shared__ float sh_q[A_CAP];
    __shared__ float sh_sc[A_CAP];
    __shared__ float sh_prod[A_CAP * MAX_N];
    __shared__ int sh_tgt;
    __shared__ int sh_rdy;
    __shared__ int sh_phs;
    __shared__ int sh_act_cur;
    __shared__ float sh_delta;
    __shared__ float sh_sg;
    __shared__ float sh_keep_w;
    __shared__ float sh_v0_cur;
    __shared__ float sm_last_delta;
    __shared__ float sm_last_r;
    __shared__ float sh_r_sum;

    if (tid == 0) {
        sh_v0_cur = v_0[b];
        sm_last_delta = prev_delta[b];
        sm_last_r = prev_reward[b];
        sh_r_sum = reward_sum[b];
    }
    if (tid < A) {
        sh_pa[tid] = prev_a[b * A + tid];
        sh_pq[tid] = prev_q[b * A + tid];
    }

    int active = (tid < N);
    float lm = 1.0f;
    float h_i = 0.0f;
    float ph_i = 0.0f;
    float bd_i = 0.0f;
    float eb_i = 0.0f;
    float mb_i = 0.0f;
    float vb_i = 0.0f;
    float b_init_i = 0.0f;
    float w_delta_i = 0.0f;
    unsigned int vii[W_II];
    float wd_mi[A_CAP];
    float m_mi[A_CAP];
    float v_mi[A_CAP];

    #pragma unroll
    for (int w = 0; w < W_II; ++w) {
        vii[w] = 0u;
    }
    #pragma unroll
    for (int m = 0; m < A_CAP; ++m) {
        wd_mi[m] = 0.0f;
        m_mi[m] = 0.0f;
        v_mi[m] = 0.0f;
    }

    if (active) {
        int idx_n = b * N + tid;
        if (has_lesion) {
            lm = lesion_mask[idx_n];
        }
        h_i = h[idx_n];
        ph_i = prev_h[idx_n];
        bd_i = b_d[idx_n];
        eb_i = E_b[idx_n];
        mb_i = M_b_arr[idx_n];
        vb_i = V_b_arr[idx_n];
        b_init_i = b_init[idx_n];
        w_delta_i = w_delta[idx_n];
        #pragma unroll
        for (int w = 0; w < W_II; ++w) {
            vii[w] = valid_ii_u32[idx_n * 4 + w];
        }
        #pragma unroll
        for (int m = 0; m < A_CAP; ++m) {
            if (m < A) {
                int mi_idx = (b * A + m) * N + tid;
                wd_mi[m] = W_d_mi[mi_idx];
                m_mi[m] = M_mi[mi_idx];
                v_mi[m] = V_mi[mi_idx];
            }
        }
        sh_ph[tid] = ph_i;
    }

    const float* W_init_T_b = W_init_T + (size_t)b * (size_t)V * (size_t)N;
    float* W_d_T_b = W_d_T + (size_t)b * (size_t)V * (size_t)N;
    float* E_T_b = E_T + (size_t)b * (size_t)V * (size_t)N;
    float* M_tr_T_b = M_tr_T + (size_t)b * (size_t)V * (size_t)N;
    float* V_sq_T_b = V_sq_T + (size_t)b * (size_t)V * (size_t)N;

    float inv_dis_b = inv_d_is_arr[b];
    float inv_dii_b = inv_d_ii_arr[b];
    float inv_dim_b = inv_d_im_arr[b];
    float inv_dmi_b = inv_d_mi_arr[b];
    float lr_is_b = lr_is_arr[b];
    float lr_ii_b = lr_ii_arr[b];
    float lr_im_b = lr_im_arr[b];
    float lr_mi_b = lr_mi_arr[b];
    float alpha_b = alpha_arr[b];
    float lr_b_b = lr_b_arr[b];
    float v_lr_b = v_lr_arr[b];
    float gamma_b = gamma_arr[b];
    float rho0_b = rho_0_arr[b];
    float temp_b = temp_arr[b];
    float beta1_b = beta1_arr[b];
    float beta2_b = beta2_arr[b];
    float w_cap_b = w_cap_arr[b];

    float act_sum_acc = 0.0f;
    float he0_acc = 0.0f;
    float he1_acc = 0.0f;

    __syncthreads();

    for (int t = t_start; t < t_end; ++t) {
        if (tid < P) {
            sh_x[tid] = (omit_sensory) ? 0.0f : obs_unit[(t * b_unit + w_id) * P + tid];
        }
        if (tid == 0) {
            int r_idx = t * b_unit + w_id;
            sh_tgt = (int)tgt_unit[r_idx];
            sh_rdy = (int)rdy_unit[r_idx];
            sh_phs = (zero_h_wait) ? (int)phs_unit[r_idx] : 0;
        }
        __syncthreads();

        if (zero_h_wait && t > 0 && sh_phs == 1 && active) {
            h_i = 0.0f;
            ph_i = 0.0f;
            sh_ph[tid] = 0.0f;
        }
        __syncthreads();

        float dact_i = 0.0f;
        if (active) {
            float s_sum = 0.0f;
            if (!omit_sensory) {
                float vals_s[P_CAP];
                for (int s = 0; s < P; ++s) {
                    int idx = s * N + tid;
                    vals_s[s] = (W_init_T_b[idx] + W_d_T_b[idx] * inv_dis_b) * sh_x[s];
                }
                s_sum = sorted_sum(vals_s, P);
            }
            float i_sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < W_II; ++w) {
                unsigned int msk = vii[w];
                while (msk) {
                    int bit = __ffs((int)msk) - 1;
                    msk &= (msk - 1u);
                    int j = (w << 5) + bit;
                    int idx = (P + j) * N + tid;
                    i_sum += (W_init_T_b[idx] + W_d_T_b[idx] * inv_dii_b) * sh_ph[j];
                }
            }
            float vals_m[A_CAP];
            #pragma unroll
            for (int m = 0; m < A_CAP; ++m) {
                if (m < A) {
                    int idx = (P + N + m) * N + tid;
                    vals_m[m] = (W_init_T_b[idx] + W_d_T_b[idx] * inv_dim_b) * sh_pa[m];
                }
            }
            float m_sum = sorted_sum(vals_m, A);
            float d_fb_b = (use_delta_fb) ? tanhf(sm_last_delta) : 0.0f;
            float u = ((s_sum + i_sum) + m_sum) + w_delta_i * d_fb_b + (b_init_i + bd_i);
            float th = tanhf(u);
            h_i = ((1.0f - alpha_b) * h_i + alpha_b * th) * lm;
            dact_i = (1.0f - th * th) * lm;
        }
        __syncthreads();

        if (t > 0 && plastic) {
            if (active) {
                #pragma unroll
                for (int m = 0; m < A_CAP; ++m) {
                    if (m < A) {
                        sh_prod[m * N + tid] = (wd_mi[m] * inv_dmi_b) * h_i;
                    }
                }
            }
            __syncthreads();

            if (tid < A) {
                float acc = 0.0f;
                const float* rp = sh_prod + tid * N;
                for (int j = 0; j < N; ++j) {
                    acc += rp[j];
                }
                sh_q[tid] = acc;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float delta = 0.0f;
            float sg = 1.0f;
            float keep_w = 1.0f;
            if (t > 0 && plastic) {
                float sc_cur[A_CAP];
                #pragma unroll
                for (int m = 0; m < A_CAP; ++m) {
                    if (m < A) {
                        sc_cur[m] = sh_q[m] / temp_b;
                    }
                }
                float max_s = sc_cur[0];
                for (int m = 1; m < A; ++m) {
                    if (sc_cur[m] > max_s) {
                        max_s = sc_cur[m];
                    }
                }
                float ex_vals[A_CAP];
                float ex_sort[A_CAP];
                #pragma unroll
                for (int m = 0; m < A_CAP; ++m) {
                    if (m < A) {
                        float ev = expf(sc_cur[m] - max_s);
                        ex_vals[m] = ev;
                        ex_sort[m] = ev;
                    }
                }
                float sum_ex = sorted_sum(ex_sort, A);
                float pq_sort[A_CAP];
                float qpa_sort[A_CAP];
                #pragma unroll
                for (int m = 0; m < A_CAP; ++m) {
                    if (m < A) {
                        float pm = ex_vals[m] / sum_ex;
                        pq_sort[m] = pm * sh_q[m];
                        qpa_sort[m] = sh_pa[m] * sh_pq[m];
                    }
                }
                float v_cur = sorted_sum(pq_sort, A) + sh_v0_cur;
                float q_pa = sorted_sum(qpa_sort, A) + sh_v0_cur;

                delta = clip_f(sm_last_r + gamma_b * v_cur - q_pa, -3.0f, 3.0f);
                float d_mag = fabsf(tanhf(delta));
                keep_w = 1.0f - fminf(0.99f, rho0_b * d_mag);
                sg = (use_dgate) ? d_mag : 1.0f;
                sh_v0_cur = clip_f(sh_v0_cur + v_lr_b * delta, -3.0f, 3.0f);
                #pragma unroll
                for (int m = 0; m < A_CAP; ++m) {
                    if (m < A) {
                        sh_em[m] = delta * sh_pa[m];
                    }
                }
            }
            sh_delta = delta;
            sh_sg = sg;
            sh_keep_w = keep_w;
        }
        __syncthreads();

        if (t > 0 && plastic && active) {
            float sg = sh_sg;
            float keep_w = sh_keep_w;
            float inv_bc1 = (use_adapt && beta1_b > 0.0f) ? (1.0f / fmaxf(1e-6f, 1.0f - powf(beta1_b, (float)t))) : 1.0f;
            float inv_bc2 = (use_adapt) ? (1.0f / fmaxf(1e-6f, 1.0f - powf(beta2_b, (float)t))) : 1.0f;

            float vals_fb[A_CAP];
            #pragma unroll
            for (int m = 0; m < A_CAP; ++m) {
                if (m < A) {
                    vals_fb[m] = wd_mi[m] * sh_em[m];
                }
            }
            float mi = sorted_sum(vals_fb, A);

            float step_b = adapt_step(mi * eb_i, &mb_i, &vb_i, use_adapt, beta1_b, beta2_b, inv_bc1, inv_bc2);
            bd_i = clip_f(keep_w * bd_i + (lr_b_b * sg) * step_b, -8.0f, 8.0f) * lm;

            float g_scale_is = lr_is_b * sg;
            for (int s = 0; s < P; ++s) {
                int idx = s * N + tid;
                float st = adapt_step(mi * E_T_b[idx], &M_tr_T_b[idx], &V_sq_T_b[idx], use_adapt, beta1_b, beta2_b, inv_bc1, inv_bc2);
                W_d_T_b[idx] = clip_f(keep_w * W_d_T_b[idx] + g_scale_is * st, -w_cap_b, w_cap_b);
            }
            float g_scale_ii = lr_ii_b * sg;
            #pragma unroll
            for (int w = 0; w < W_II; ++w) {
                unsigned int msk = vii[w];
                while (msk) {
                    int bit = __ffs((int)msk) - 1;
                    msk &= (msk - 1u);
                    int j = (w << 5) + bit;
                    int idx = (P + j) * N + tid;
                    float st = adapt_step(mi * E_T_b[idx], &M_tr_T_b[idx], &V_sq_T_b[idx], use_adapt, beta1_b, beta2_b, inv_bc1, inv_bc2);
                    W_d_T_b[idx] = clip_f(keep_w * W_d_T_b[idx] + g_scale_ii * st, -w_cap_b, w_cap_b);
                }
            }
            float g_scale_im = lr_im_b * sg;
            #pragma unroll
            for (int m = 0; m < A_CAP; ++m) {
                if (m < A) {
                    int idx = (P + N + m) * N + tid;
                    float st = adapt_step(mi * E_T_b[idx], &M_tr_T_b[idx], &V_sq_T_b[idx], use_adapt, beta1_b, beta2_b, inv_bc1, inv_bc2);
                    W_d_T_b[idx] = clip_f(keep_w * W_d_T_b[idx] + g_scale_im * st, -w_cap_b, w_cap_b);
                }
            }
            float g_scale_mi = lr_mi_b * sg;
            #pragma unroll
            for (int m = 0; m < A_CAP; ++m) {
                if (m < A) {
                    float st = adapt_step(sh_em[m] * ph_i, &m_mi[m], &v_mi[m], use_adapt, beta1_b, beta2_b, inv_bc1, inv_bc2);
                    wd_mi[m] = clip_f(keep_w * wd_mi[m] + g_scale_mi * st, -w_cap_b, w_cap_b);
                }
            }
        }
        __syncthreads();

        if (active) {
            #pragma unroll
            for (int m = 0; m < A_CAP; ++m) {
                if (m < A) {
                    sh_prod[m * N + tid] = (wd_mi[m] * inv_dmi_b) * h_i;
                }
            }
        }
        __syncthreads();

        if (tid < A) {
            float acc = 0.0f;
            const float* rp = sh_prod + tid * N;
            for (int j = 0; j < N; ++j) {
                acc += rp[j];
            }
            sh_q[tid] = acc;
            sh_sc[tid] = acc / temp_b;
        }
        __syncthreads();

        if (tid == 0) {
            float max_s = sh_sc[0];
            for (int m = 1; m < A; ++m) {
                if (sh_sc[m] > max_s) {
                    max_s = sh_sc[m];
                }
            }
            float ex_vals[A_CAP];
            float ex_sort[A_CAP];
            #pragma unroll
            for (int m = 0; m < A_CAP; ++m) {
                if (m < A) {
                    float ev = expf(sh_sc[m] - max_s);
                    ex_vals[m] = ev;
                    ex_sort[m] = ev;
                }
            }
            float sum_ex = sorted_sum(ex_sort, A);
            float log_z = max_s + logf(sum_ex);
            float pq_after[A_CAP];
            #pragma unroll
            for (int m = 0; m < A_CAP; ++m) {
                if (m < A) {
                    float pm = ex_vals[m] / sum_ex;
                    pq_after[m] = pm * sh_q[m];
                }
            }
            float v_after = sorted_sum(pq_after, A) + sh_v0_cur;

            int g_off = (t * g_mod + g_id) * A;
            int best_m = 0;
            float best_score = (deterministic || !has_gumbel)
                ? sh_sc[0]
                : ((sh_sc[0] - log_z) + gumbel_unit[g_off + 0]);
            for (int m = 1; m < A; ++m) {
                float sc = (deterministic || !has_gumbel)
                    ? sh_sc[m]
                    : ((sh_sc[m] - log_z) + gumbel_unit[g_off + m]);
                if (sc > best_score) {
                    best_score = sc;
                    best_m = m;
                }
            }
            sh_act_cur = best_m;
            sm_last_delta = sh_delta;

            float rew_t = r_off;
            int hit_flag = 0;
            if (sh_rdy) {
                hit_flag = (best_m == sh_tgt) ? 1 : 0;
                rew_t = hit_flag ? r_hit : r_miss;
            }
            sh_r_sum += rew_t;
            sm_last_r = (has_shuffled) ? shuffled_rewards[t * B + b] : rew_t;
            if (record_metrics) {
                int ridx = t * B + b;
                rec_rew[ridx] = rew_t;
                rec_cm[ridx] = (unsigned char)sh_rdy;
                rec_ht[ridx] = (unsigned char)hit_flag;
            }
            if (t == t_end - 1) {
                out_action[b] = (long long)best_m;
                out_value[b] = v_after;
            }
        }
        __syncthreads();

        if (t == t_end - 1 && tid < A) {
            out_logits[b * A + tid] = sh_q[tid];
        }

        if (active) {
            float keep_tr = (use_trace) ? (1.0f - alpha_b) : 0.0f;
            eb_i = (keep_tr * eb_i + alpha_b * dact_i) * lm;
            for (int s = 0; s < P; ++s) {
                int idx = s * N + tid;
                E_T_b[idx] = keep_tr * E_T_b[idx] + alpha_b * dact_i * sh_x[s];
            }
            #pragma unroll
            for (int w = 0; w < W_II; ++w) {
                unsigned int msk = vii[w];
                while (msk) {
                    int bit = __ffs((int)msk) - 1;
                    msk &= (msk - 1u);
                    int j = (w << 5) + bit;
                    int idx = (P + j) * N + tid;
                    E_T_b[idx] = keep_tr * E_T_b[idx] + alpha_b * dact_i * sh_ph[j];
                }
            }
            #pragma unroll
            for (int m = 0; m < A_CAP; ++m) {
                if (m < A) {
                    int idx = (P + N + m) * N + tid;
                    E_T_b[idx] = keep_tr * E_T_b[idx] + alpha_b * dact_i * sh_pa[m];
                }
            }
            if (collect_diagnostics) {
                if (fabsf(h_i) > 0.02f) {
                    act_sum_acc += 1.0f;
                }
                if (t >= win_e0_start && t < win_e0_end) {
                    he0_acc += fabsf(h_i);
                }
                if (t >= win_e1_start && t < win_e1_end) {
                    he1_acc += fabsf(h_i);
                }
            }
        }
        __syncthreads();
        if (active) {
            ph_i = h_i;
            sh_ph[tid] = h_i;
        }
        if (tid < A) {
            sh_pa[tid] = (tid == sh_act_cur) ? 1.0f : 0.0f;
            sh_pq[tid] = sh_q[tid];
        }
        __syncthreads();
    }

    if (tid == 0) {
        v_0[b] = sh_v0_cur;
        prev_delta[b] = sm_last_delta;
        prev_reward[b] = sm_last_r;
        reward_sum[b] = sh_r_sum;
    }
    if (tid < A) {
        prev_a[b * A + tid] = sh_pa[tid];
        prev_q[b * A + tid] = sh_pq[tid];
    }
    if (active) {
        int idx_n = b * N + tid;
        h[idx_n] = h_i;
        prev_h[idx_n] = ph_i;
        b_d[idx_n] = bd_i;
        E_b[idx_n] = eb_i;
        M_b_arr[idx_n] = mb_i;
        V_b_arr[idx_n] = vb_i;
        #pragma unroll
        for (int m = 0; m < A_CAP; ++m) {
            if (m < A) {
                int mi_idx = (b * A + m) * N + tid;
                W_d_mi[mi_idx] = wd_mi[m];
                M_mi[mi_idx] = m_mi[m];
                V_mi[mi_idx] = v_mi[m];
            }
        }
        if (collect_diagnostics) {
            diag_act_sum[idx_n] += act_sum_acc;
            diag_h_e0[idx_n] += he0_acc;
            diag_h_e1[idx_n] += he1_acc;
        }
    }
}
"""


_V2_ROLLOUT_MODULES: dict[tuple[int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}


def _get_v2_rollout_fn(
    device: torch.device, port_dim: int, num_neurons: int, action_dim: int
) -> tuple[Any, ctypes.c_void_p, int]:
    backend = get_minimal_nvrtc_backend()
    dev_idx = 0 if device.index is None else int(device.index)
    p_cap = 16 if port_dim <= 16 else (32 if port_dim <= 32 else 64)
    a_cap = 4 if action_dim <= 4 else 8
    w_ii = 2 if num_neurons <= 64 else 4
    block_threads = 64 if num_neurons <= 64 else 128
    key = (dev_idx, p_cap, a_cap, w_ii)
    if key not in _V2_ROLLOUT_MODULES:
        src = _make_v2_rollout_src(p_cap, a_cap, w_ii, block_threads).encode("ascii")
        unit = f"v2_rollout_p{p_cap}_a{a_cap}_wi{w_ii}_t{block_threads}.cu".encode("ascii")
        _V2_ROLLOUT_MODULES[key] = backend._compile_and_load(dev_idx, src, unit, b"v2_rollout_fused_kernel")
    return backend, _V2_ROLLOUT_MODULES[key][1], block_threads


def v2_nvrtc_rollout(
    *,
    b_size: int,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    t_start: int,
    t_end: int,
    plastic: bool = True,
    use_trace: bool = True,
    use_delta_fb: bool = True,
    use_adapt: bool = True,
    use_dgate: bool = True,
    deterministic: bool = False,
    omit_sensory: bool = False,
    zero_h_wait: bool = False,
    r_hit: float = 1.0,
    r_miss: float = -1.0,
    r_off: float = 0.0,
    obs_unit: torch.Tensor,
    tgt_unit: torch.Tensor,
    rdy_unit: torch.Tensor,
    phs_unit: torch.Tensor,
    gumbel_unit: torch.Tensor | None,
    shuffled_rewards: torch.Tensor | None,
    lesion_mask: torch.Tensor | None,
    state_bufs: dict[str, torch.Tensor],
    param_bufs: dict[str, Any],
    out_bufs: dict[str, torch.Tensor],
    rec_rew: torch.Tensor | None = None,
    rec_cm: torch.Tensor | None = None,
    rec_ht: torch.Tensor | None = None,
    diag_bufs: dict[str, torch.Tensor] | None = None,
    win_e0_start: int = 0,
    win_e0_end: int = 0,
    win_e1_start: int = 0,
    win_e1_end: int = 0,
) -> None:
    if not deterministic and gumbel_unit is None:
        raise ValueError("gumbel_unit must be provided when deterministic=False")
    dev = obs_unit.device
    b_unit = int(obs_unit.shape[1])
    g_mod = int(gumbel_unit.shape[1]) if gumbel_unit is not None else 1
    v_tot = port_dim + num_neurons + action_dim
    backend, fn, block_threads = _get_v2_rollout_fn(dev, port_dim, num_neurons, action_dim)

    def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(0 if t is None else int(t.data_ptr()))

    obs_unit = obs_unit.contiguous()
    tgt_unit = tgt_unit.contiguous()
    rdy_unit = rdy_unit.contiguous()
    phs_unit = phs_unit.contiguous()
    if gumbel_unit is not None:
        gumbel_unit = gumbel_unit.contiguous()
    if shuffled_rewards is not None:
        shuffled_rewards = shuffled_rewards.contiguous()
    if lesion_mask is not None:
        lesion_mask = lesion_mask.contiguous()

    record_metrics = 1 if (rec_rew is not None and rec_cm is not None and rec_ht is not None) else 0
    collect_diag = 1 if diag_bufs is not None else 0

    args = [
        ctypes.c_int(int(b_size)),
        ctypes.c_int(int(b_unit)),
        ctypes.c_int(int(g_mod)),
        ctypes.c_int(int(port_dim)),
        ctypes.c_int(int(num_neurons)),
        ctypes.c_int(int(action_dim)),
        ctypes.c_int(int(v_tot)),
        ctypes.c_int(int(t_start)),
        ctypes.c_int(int(t_end)),
        ctypes.c_int(1 if plastic else 0),
        ctypes.c_int(1 if use_trace else 0),
        ctypes.c_int(1 if use_delta_fb else 0),
        ctypes.c_int(1 if use_adapt else 0),
        ctypes.c_int(1 if use_dgate else 0),
        ctypes.c_int(1 if deterministic else 0),
        ctypes.c_int(1 if gumbel_unit is not None else 0),
        ctypes.c_int(1 if lesion_mask is not None else 0),
        ctypes.c_int(1 if omit_sensory else 0),
        ctypes.c_int(1 if zero_h_wait else 0),
        ctypes.c_int(1 if shuffled_rewards is not None else 0),
        ctypes.c_int(record_metrics),
        ctypes.c_int(collect_diag),
        ctypes.c_int(int(win_e0_start)),
        ctypes.c_int(int(win_e0_end)),
        ctypes.c_int(int(win_e1_start)),
        ctypes.c_int(int(win_e1_end)),
        ctypes.c_float(float(r_hit)),
        ctypes.c_float(float(r_miss)),
        ctypes.c_float(float(r_off)),
        _ptr(obs_unit),
        _ptr(tgt_unit),
        _ptr(rdy_unit),
        _ptr(phs_unit),
        _ptr(gumbel_unit),
        _ptr(shuffled_rewards),
        _ptr(lesion_mask),
        _ptr(state_bufs["h"]),
        _ptr(state_bufs["prev_h"]),
        _ptr(state_bufs["prev_a"]),
        _ptr(state_bufs["prev_q"]),
        _ptr(state_bufs["prev_delta"]),
        _ptr(state_bufs["v_0"]),
        _ptr(state_bufs["prev_reward"]),
        _ptr(state_bufs["reward_sum"]),
        _ptr(state_bufs["b_d"]),
        _ptr(state_bufs["E_b"]),
        _ptr(state_bufs["M_b"]),
        _ptr(state_bufs["V_b"]),
        _ptr(param_bufs["W_init_T"]),
        _ptr(state_bufs["W_d_T"]),
        _ptr(state_bufs["E_T"]),
        _ptr(state_bufs["M_tr_T"]),
        _ptr(state_bufs["V_sq_T"]),
        _ptr(state_bufs["W_d_mi"]),
        _ptr(state_bufs["M_mi"]),
        _ptr(state_bufs["V_mi"]),
        _ptr(param_bufs["valid_ii_u32"]),
        _ptr(param_bufs["inv_d_is"]),
        _ptr(param_bufs["inv_d_ii"]),
        _ptr(param_bufs["inv_d_im"]),
        _ptr(param_bufs["inv_d_mi"]),
        _ptr(param_bufs["lr_is"]),
        _ptr(param_bufs["lr_ii"]),
        _ptr(param_bufs["lr_im"]),
        _ptr(param_bufs["lr_mi"]),
        _ptr(param_bufs["b_init"]),
        _ptr(param_bufs["w_delta"]),
        _ptr(param_bufs["alpha"]),
        _ptr(param_bufs["lr_b"]),
        _ptr(param_bufs["v_lr"]),
        _ptr(param_bufs["gamma"]),
        _ptr(param_bufs["rho_0"]),
        _ptr(param_bufs["temp"]),
        _ptr(param_bufs["beta_1"]),
        _ptr(param_bufs["beta_2"]),
        _ptr(param_bufs["w_cap"]),
        _ptr(out_bufs["action"]),
        _ptr(out_bufs["logits"]),
        _ptr(out_bufs["value"]),
        _ptr(rec_rew),
        _ptr(rec_cm),
        _ptr(rec_ht),
        _ptr(None if diag_bufs is None else diag_bufs["act_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["h_e0"]),
        _ptr(None if diag_bufs is None else diag_bufs["h_e1"]),
    ]
    arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    rc = backend.nvcuda.cuLaunchKernel(
        fn, int(b_size), 1, 1, block_threads, 1, 1, 0, stream_ptr, arg_ptrs, None
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(v2_rollout_fused_kernel) failed: rc={rc}")


def init_probe_arm_batch(
    spec: ProbeArmSpec,
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    b_size = int(raw_genomes.shape[0])
    if spec.engine == "v2":
        return init_v2_compact_batch(
            b_size=b_size, port_dim=port_dim, num_neurons=num_neurons, action_dim=action_dim,
            raw_genomes=raw_genomes, birth_seeds=birth_seeds, device=device,
        )

    dec = decode_probe_genome(spec, raw_genomes.to(device=device, dtype=torch.float32))
    kw: dict[str, Any] = {
        "b_size": b_size,
        "port_dim": port_dim,
        "num_neurons": num_neurons,
        "action_dim": action_dim,
        "spatial_mode": spec.spatial_mode,
        "birth_seeds": birth_seeds,
        "device": device,
        "gamma_inh": dec["gamma_inh"],
        "init_std_blocks": dec["init_std_blocks"],
        "init_std_b": dec["init_std_b"],
        "w_delta_std": dec["w_delta_std"],
        "lr_mi": dec["lr_mi"],
        "c_0": dec["c_0"],
        "lambda_th": dec["lambda_th"],
        "gamma": dec["gamma"],
        "v_lr": dec["v_lr"],
        "rho_0": dec["rho_0"],
        "temp": dec["temp"],
        "w_cap": DEFAULT_W_CAP,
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
        kw["drift_z"] = dec["drift_z"]
    return init_spatial_local_batch(**kw)


class _PrecomputedProbeStream:
    """Unified precomputed GPU stream supporting `mirror_s`, `mirror_a`, and `mirror_b`."""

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

        if world_tag != "mirror_s":
            base = _PrecomputedLitmusStream(
                world_tag=world_tag, split=split, reward_offset=reward_offset, device=device
            )
            self.world_ref = base.world_ref
            self.cfg = base.cfg
            self.port_dim = base.port_dim
            self.action_dim = base.action_dim
            self.total_ticks = base.total_ticks
            self.r_hit = base.r_hit
            self.r_miss = base.r_miss
            self.r_off = base.r_off
            self.obs_unit = base.obs_unit
            self.target_unit = base.target_unit
            self.ready_unit = base.ready_unit
            self.phase_unit = base.phase_unit
            self.active_agent_ports = base.active_agent_ports
            self._tiled_cache = base._tiled_cache
            self.signal_agent_ports_s = None
            return

        self.world_ref = build_probe_world(
            "mirror_s", self.unit_seeds, split=split, reward_offset=float(reward_offset), device=device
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
        self.active_agent_ports = None

        inv_port_perm = torch.argsort(self.world_ref.port_perm, dim=1)
        canon_sig = torch.arange(12, dtype=torch.long, device=device).unsqueeze(0).expand(self.b_unit, 12)
        self.signal_agent_ports_s = torch.gather(inv_port_perm, 1, canon_sig).contiguous()
        self._tiled_cache = {}

    def get_tiled(self, n_tile: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nt = int(n_tile)
        if nt not in self._tiled_cache:
            if len(self._tiled_cache) >= 4:
                self._tiled_cache.clear()
            obs_f = self.obs_unit.repeat(1, nt, 1).contiguous()
            tgt_f = self.target_unit.repeat(1, nt).contiguous()
            rdy_f = self.ready_unit.repeat(1, nt).contiguous()
            phs_f = self.phase_unit.repeat(1, nt).contiguous()
            self._tiled_cache[nt] = (obs_f, tgt_f, rdy_f, phs_f)
        return self._tiled_cache[nt]


class _ProbeStreamRegistry:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._streams: dict[tuple[str, str, float], _PrecomputedProbeStream] = {}

    def get(self, world_tag: str, split: str, *, reward_offset: float = 0.0) -> _PrecomputedProbeStream:
        key = (world_tag, split, float(reward_offset))
        if key not in self._streams:
            self._streams[key] = _PrecomputedProbeStream(
                world_tag=world_tag, split=split, reward_offset=float(reward_offset), device=self.device
            )
        return self._streams[key]


def _compute_causal_port_snr(
    *,
    engine: str,
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    sig_ports: torch.Tensor,
    port_dim: int,
    num_neurons: int,
) -> float:
    """Signal-vs-noise port RMS ratio in `W_eff[I<-S]` using coalesced `(B, V, N)` buffers."""
    w_is = param_bufs["W_init_T"][:, :port_dim, :].transpose(1, 2)  # (B, N, P)
    wd_is = state_bufs["W_d_T"][:, :port_dim, :].transpose(1, 2)
    inv_d_is = param_bufs["inv_d_is"][:, None, None] if engine == "v2" else param_bufs["inv_d_is"][:, :, None]
    w_eff = w_is + wd_is * inv_d_is

    b_sz = int(w_eff.shape[0])
    if engine == "spatial":
        valid_is = unpack_u32_masks(param_bufs["valid_is_u32"], port_dim)
    else:
        valid_is = torch.ones((b_sz, num_neurons, port_dim), dtype=torch.bool, device=w_eff.device)

    sig_mask = torch.zeros((b_sz, port_dim), dtype=torch.bool, device=w_eff.device)
    sig_mask.scatter_(1, sig_ports, True)
    sig_3d = sig_mask[:, None, :] & valid_is
    nos_3d = (~sig_mask)[:, None, :] & valid_is
    sq = w_eff * w_eff
    sig_rms = torch.sqrt((sq * sig_3d).sum(dim=(1, 2)) / sig_3d.sum(dim=(1, 2)).to(torch.float32).clamp_min(1.0))
    nos_rms = torch.sqrt((sq * nos_3d).sum(dim=(1, 2)) / nos_3d.sum(dim=(1, 2)).to(torch.float32).clamp_min(1.0))
    return float((sig_rms / nos_rms.clamp_min(1e-8)).mean().item())


def _rollout_probe(
    *,
    spec: ProbeArmSpec,
    raw_genomes: torch.Tensor,
    stream: _PrecomputedProbeStream,
    n_tile: int,
    birth_seeds: list[int],
    gumbel_stream: torch.Tensor | None,
    num_neurons: int,
    device: torch.device,
    plastic: bool = True,
    deterministic: bool = False,
    lesion_mask: torch.Tensor | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    zero_h_wait: bool = False,
    record_metrics: bool = False,
    collect_diagnostics: bool = False,
) -> dict[str, Any]:
    p_dim = stream.port_dim
    a_dim = stream.action_dim
    t_total = stream.total_ticks
    b_size = int(raw_genomes.shape[0])
    if len(birth_seeds) != b_size or b_size != n_tile * stream.b_unit:
        raise ValueError(f"Batch mismatch: b={b_size}, seeds={len(birth_seeds)}, n_tile*unit={n_tile * stream.b_unit}")

    sb, pb = init_probe_arm_batch(
        spec,
        raw_genomes=raw_genomes,
        birth_seeds=birth_seeds,
        port_dim=p_dim,
        num_neurons=num_neurons,
        action_dim=a_dim,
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
        }

    sig_e0 = sig_e1 = None
    if collect_diagnostics:
        if stream.world_tag == "mirror_b":
            assert stream.active_agent_ports is not None
            sig_e0 = stream.active_agent_ports[:, 0, :].repeat(n_tile, 1).contiguous()
            sig_e1 = stream.active_agent_ports[:, 1, :].repeat(n_tile, 1).contiguous()
        elif stream.world_tag == "mirror_s":
            assert stream.signal_agent_ports_s is not None
            sig_e0 = stream.signal_agent_ports_s.repeat(n_tile, 1).contiguous()
            sig_e1 = sig_e0

    if collect_diagnostics and stream.world_tag in ("mirror_b", "mirror_s"):
        chunks = ((0, b1_tick), (b1_tick, b2_tick), (b2_tick, t_total))
    else:
        chunks = ((0, t_total),)

    snr_e0 = float("nan")
    snr_e1 = float("nan")
    for ch_idx, (ts, te) in enumerate(chunks):
        if ts >= te:
            continue
        if spec.engine == "spatial":
            spatial_local_nvrtc_rollout(
                b_size=b_size, port_dim=p_dim, num_neurons=num_neurons, action_dim=a_dim,
                t_start=ts, t_end=te, k_inner=spec.k_inner, plastic=plastic,
                use_trace=True, use_delta_fb=True, deterministic=deterministic,
                omit_sensory=omit_sensory, zero_h_wait=zero_h_wait,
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
                omit_sensory=omit_sensory, zero_h_wait=zero_h_wait,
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
                snr_e0 = _compute_causal_port_snr(
                    engine=spec.engine, state_bufs=sb, param_bufs=pb,
                    sig_ports=sig_e0, port_dim=p_dim, num_neurons=num_neurons,
                )
            elif ch_idx == 1 and sig_e1 is not None:
                snr_e1 = _compute_causal_port_snr(
                    engine=spec.engine, state_bufs=sb, param_bufs=pb,
                    sig_ports=sig_e1, port_dim=p_dim, num_neurons=num_neurons,
                )

    out: dict[str, Any] = {
        "overall_return_per_org": (sb["reward_sum"] / float(t_total)).detach().cpu().numpy(),
    }
    if rec_rew is not None and rec_cm is not None and rec_ht is not None:
        base_rows = stream.world_ref.compute_per_world_metrics(
            {"reward": rec_rew, "is_commit": rec_cm, "is_hit": rec_ht}
        )
        cm_np = rec_cm.detach().cpu().numpy()
        ht_np = rec_ht.detach().cpu().numpy()
        for b_idx, row in enumerate(base_rows):
            if "revisit_first8_acc" not in row:
                rev8 = _first_k_commit_hits(cm_np[:, b_idx], ht_np[:, b_idx], b2_tick, t_total, 8)
                row["revisit_first8_acc"] = float(sum(rev8) / float(max(1, len(rev8))))
        out["per_world_metrics"] = base_rows
        out["rewards_tensor"] = rec_rew

    if collect_diagnostics:
        assert diag_bufs is not None
        sat_thresh = 0.99 * (DEFAULT_W_CAP if spec.engine == "spatial" else V2_W_CAP)
        wd_is = sb["W_d_T"][:, :p_dim, :].transpose(1, 2)  # (B, N, P)
        wd_ii = sb["W_d_T"][:, p_dim : p_dim + num_neurons, :].transpose(1, 2)  # (B, N, N)
        wd_im = sb["W_d_T"][:, p_dim + num_neurons :, :].transpose(1, 2)  # (B, N, A)
        wd_mi = sb["W_d_mi"]  # (B, A, N)

        vii_b = unpack_u32_masks(pb["valid_ii_u32"], num_neurons)  # (B, N, N)
        if spec.engine == "spatial":
            vis_b = unpack_u32_masks(pb["valid_is_u32"], p_dim)
            ef_b = pb["exit_flag"] > 0
            vim_b = ef_b[:, :, None].expand(b_size, num_neurons, a_dim)
            vmi_b = ef_b[:, None, :].expand(b_size, a_dim, num_neurons)
        else:
            vis_b = torch.ones((b_size, num_neurons, p_dim), dtype=torch.bool, device=device)
            vim_b = torch.ones((b_size, num_neurons, a_dim), dtype=torch.bool, device=device)
            vmi_b = torch.ones((b_size, a_dim, num_neurons), dtype=torch.bool, device=device)

        def _blk_rms_b(t_w: torch.Tensor, v_b: torch.Tensor) -> float:
            cnt = float(v_b.sum().item())
            if cnt <= 0.0:
                return 0.0
            sq = ((t_w ** 2) * v_b.to(torch.float32)).sum() / cnt
            return float(torch.sqrt(sq).item())

        sat_num = float(
            (((wd_is.abs() >= sat_thresh) & vis_b).sum()
             + ((wd_ii.abs() >= sat_thresh) & vii_b).sum()
             + ((wd_im.abs() >= sat_thresh) & vim_b).sum()
             + ((wd_mi.abs() >= sat_thresh) & vmi_b).sum()).item()
        )
        sat_den = max(1.0, float((vis_b.sum() + vii_b.sum() + vim_b.sum() + vmi_b.sum()).item()))

        act0 = (diag_bufs["h_e0"] / float(n_e0_win)) > 0.05
        act1 = (diag_bufs["h_e1"] / float(n_e1_win)) > 0.05
        inter_n = (act0 & act1).sum(dim=-1).to(torch.float32)
        union_n = (act0 | act1).sum(dim=-1).to(torch.float32).clamp_min(1.0)
        jacc = float((inter_n / union_n).mean().item())

        diag: dict[str, float] = {
            "wd_sat_frac": round(sat_num / sat_den, 6),
            "wd_is_rms": round(_blk_rms_b(wd_is, vis_b), 5),
            "wd_ii_rms": round(_blk_rms_b(wd_ii, vii_b), 5),
            "wd_mi_rms": round(_blk_rms_b(wd_mi, vmi_b), 5),
            "mean_active_frac": round(float(diag_bufs["act_sum"].sum().item()) / float(t_total * b_size * num_neurons), 5),
            "mean_theta": round(float(diag_bufs["theta_sum"].sum().item()) / float(t_total * b_size * num_neurons), 5),
            "era0_era1_active_jaccard": round(jacc, 5),
        }
        if math.isfinite(snr_e0):
            diag["subspace_snr_era0"] = round(snr_e0, 5)
        if math.isfinite(snr_e1):
            diag["subspace_snr_era1"] = round(snr_e1, 5)
        out["diagnostics"] = diag
    return out


def _eval_candidates_on_dev(
    *,
    spec: ProbeArmSpec,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: _PrecomputedProbeStream,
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

    res = _rollout_probe(
        spec=spec, raw_genomes=batched_g, stream=stream_dev, n_tile=c_tot * n_reps,
        birth_seeds=b_seeds_flat, gumbel_stream=g_unit, num_neurons=num_neurons,
        device=device, plastic=spec.plastic,
    )
    return torch.tensor(res["overall_return_per_org"], dtype=torch.float32).reshape(c_tot, w_per_cand).mean(dim=-1)


def train_probe_arm_seed(
    *,
    world_tag: str,
    spec: ProbeArmSpec,
    train_seed: int,
    evo_gens: int,
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    num_neurons: int,
    registry: _ProbeStreamRegistry,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    center_init = make_probe_init_center(spec)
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
                birth_seeds_reps=init_b_seeds, stream_dev=stream_dev,
                gumbel_unit_by_rep=g_init_unit, num_neurons=num_neurons, device=device,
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
    spec: ProbeArmSpec,
    genome: torch.Tensor,
    train_seed: int,
    num_neurons: int,
    n_reps: int,
    registry: _ProbeStreamRegistry,
    device: torch.device,
    plastic: bool = True,
    reward_offset: float = 0.0,
    lesion_mask: torch.Tensor | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    zero_h_wait: bool = False,
    collect_diagnostics: bool = False,
) -> tuple[list[dict[str, float]], torch.Tensor, dict[str, float] | None]:
    stream_eval = registry.get(world_tag, "eval", reward_offset=float(reward_offset))
    n_eval = stream_eval.b_unit
    b_eval = n_eval * n_reps
    birth_seeds = [900_000 + 1_000 * int(train_seed) + 10 * w_idx + rep for rep in range(n_reps) for w_idx in range(n_eval)]
    g_eval = sample_gumbel_stream(stream_eval.total_ticks, b_eval, stream_eval.action_dim, seed=950_000 + int(train_seed), device=device)
    res = _rollout_probe(
        spec=spec, raw_genomes=genome[None, :].expand(b_eval, spec.dim).contiguous(),
        stream=stream_eval, n_tile=n_reps, birth_seeds=birth_seeds, gumbel_stream=g_eval,
        num_neurons=num_neurons, device=device, plastic=plastic, lesion_mask=lesion_mask,
        shuffled_rewards=shuffled_rewards, omit_sensory=omit_sensory, zero_h_wait=zero_h_wait,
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
    spec: ProbeArmSpec,
    genome: torch.Tensor,
    num_neurons: int,
    device: torch.device,
    seed_offset: int = 909,
    n_steps: int = 30,
) -> tuple[float, int]:
    cfg = make_probe_world_config(world_tag)
    p_d, a_d = int(cfg.port_dim), int(cfg.action_dim)
    seeds = list(EVAL_WORLD_SEEDS)[:5]
    b_sz = len(seeds)
    gen_cpu = torch.Generator(device="cpu").manual_seed(int(seed_offset) + (0 if world_tag == "mirror_a" else 17))
    pp = torch.randperm(p_d, generator=gen_cpu)
    ap = torch.randperm(a_d, generator=gen_cpu)
    ap_dev = ap.to(device)

    raw_g = genome.to(device=device, dtype=torch.float32).unsqueeze(0).expand(b_sz, spec.dim).contiguous()
    if spec.engine == "spatial":
        sb_o, pb_o = init_probe_arm_batch(
            spec, raw_genomes=raw_g, birth_seeds=[4_200 + k for k in range(b_sz)],
            port_dim=p_d, num_neurons=num_neurons, action_dim=a_d, device=device,
        )
        sb_p, pb_p = permute_spatial_state_and_params(sb_o, pb_o, pp, ap, p_d, num_neurons, a_d)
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
    ob_o = {
        "action": torch.zeros((b_sz,), dtype=torch.int64, device=device),
        "logits": torch.zeros((b_sz, a_d), dtype=torch.float32, device=device),
        "value": torch.zeros((b_sz,), dtype=torch.float32, device=device),
    }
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
            if spec.engine == "spatial":
                sb_cur["prev_reward"].copy_(r_in)  # type: ignore[union-attr]
                spatial_local_nvrtc_rollout(
                    b_size=b_sz, port_dim=p_d, num_neurons=num_neurons, action_dim=a_d,
                    t_start=t, t_end=t + 1, k_inner=spec.k_inner, plastic=spec.plastic,
                    use_trace=True, use_delta_fb=True, deterministic=False,
                    obs_unit=x_in.unsqueeze(0).expand(t + 1, b_sz, p_d),
                    tgt_unit=dummy_tgt.expand(t + 1, b_sz),
                    rdy_unit=dummy_rdy.expand(t + 1, b_sz),
                    phs_unit=dummy_phs.expand(t + 1, b_sz),
                    gumbel_unit=g_in.unsqueeze(0).expand(t + 1, b_sz, a_d),
                    shuffled_rewards=None, lesion_mask=None,
                    state_bufs=sb_cur, param_bufs=pb_cur, out_bufs=ob_cur,  # type: ignore[arg-type]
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


def _decode_summary_rows(
    arm_name: str, genomes_by_seed: dict[int, torch.Tensor], seed_means: dict[int, dict[str, float]]
) -> list[dict[str, Any]]:
    spec = ARM_BY_NAME[arm_name]
    rows: list[dict[str, Any]] = []
    for s, g in sorted(genomes_by_seed.items()):
        d = decode_probe_genome(spec, g.unsqueeze(0))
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
                "lr_mi": round(float(d["lr_mi"][0]), 4),
                "c_0": round(float(d["c_0"][0]), 4),
                "lambda_th": round(float(d["lambda_th"][0]), 4),
                "alpha": round(float(fkw["uniform_alpha"][0]), 4),
                "lr_int": round(float(fkw["uniform_lr_int"][0]), 4),
                "eta_fat": round(float(fkw["uniform_eta_fat"][0]), 4),
            })
        else:
            fkw = d["field_kwargs"]
            rec.update({
                "sigma_s": round(float(d["sigma_s"][0]), 4),
                "sigma_m": round(float(d["sigma_m"][0]), 4),
                "r_loc": round(float(d["r_loc"][0]), 4),
                "drift_z": round(float(d["drift_z"][0]), 4),
                "gamma_inh": round(float(d["gamma_inh"][0]), 4),
                "lr_mi": round(float(d["lr_mi"][0]), 4),
                "c_0": round(float(d["c_0"][0]), 4),
                "lambda_th": round(float(d["lambda_th"][0]), 4),
                "gamma": round(float(d["gamma"][0]), 4),
                "temp": round(float(d["temp"][0]), 4),
            })
            if spec.spatial_mode == "blueprint":
                gaps = torch.softmax(fkw["kern_z_logits"], dim=-1)
                mu_z = 0.08 + 0.84 * (torch.cumsum(gaps, dim=-1) - 0.5 * gaps)
                w_mix = torch.softmax(fkw["kern_mix_logits"], dim=-1)
                rec["kern_z"] = [round(float(x), 3) for x in mu_z[0].tolist()]
                rec["kern_sigma"] = [round(float(x), 3) for x in fkw["kern_sigma"][0].tolist()]
                rec["kern_w"] = [round(float(x), 3) for x in w_mix[0].tolist()]
                rec["kern_alpha"] = [round(float(x), 3) for x in fkw["kern_alpha"][0].tolist()]
                if "kern_lr_int" in fkw:
                    rec["kern_lr_int"] = [round(float(x), 3) for x in fkw["kern_lr_int"][0].tolist()]
                if "kern_eta_fat" in fkw:
                    rec["kern_eta_fat"] = [round(float(x), 3) for x in fkw["kern_eta_fat"][0].tolist()]
            else:
                rec.update({
                    "patch_sigma": round(float(fkw["patch_sigma"][0]), 4),
                    "dens_conc": round(float(fkw["dens_conc"][0]), 4),
                    "alpha_mu": round(float(0.05 + 0.94 * torch.sigmoid(fkw["alpha_mu_logit"])[0]), 4),
                    "alpha_disp": round(float(fkw["alpha_disp"][0]), 4),
                    "lr_int_mu": round(float(1.50 * torch.sigmoid(fkw["lr_int_mu_logit"])[0]), 4),
                    "eta_fat_mu": round(float(3.00 * torch.sigmoid(fkw["eta_fat_mu_logit"])[0]), 4),
                })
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


def calibrate_mirror_s_oracle() -> dict[str, Any]:
    """Verify permutation exactness and Ridge linear/non-linear ceilings on `StructuredRevisitWorld`."""
    g = torch.Generator(device="cpu").manual_seed(707)
    pp = torch.randperm(16, generator=g)
    ap = torch.randperm(4, generator=g)
    w0 = StructuredRevisitWorld(list(DEV_WORLD_SEEDS), split="dev", device="cpu")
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

    rng = np.random.default_rng(20261203)
    n_tr, n_te = 4000, 2000
    n_tot = n_tr + n_te
    c1 = rng.choice([-1.0, 1.0], size=n_tot)
    c2 = rng.choice([-1.0, 1.0], size=n_tot)
    c3 = rng.choice([-1.0, 1.0], size=n_tot)
    dr = rng.choice([-1.0, 1.0], size=(n_tot, 4))
    xs = np.zeros((n_tot, 16), dtype=np.float32)
    for off, cv in ((0, c1), (4, c2), (8, c3)):
        xs[:, off + 0] = cv
        xs[:, off + 1] = -cv
        xs[:, off + 2] = cv
        xs[:, off + 3] = -cv
    xs[:, 12:16] = dr
    xs = xs + rng.normal(0.0, 0.05, size=xs.shape)
    y = (2 * ((c1 * c2) > 0.0).astype(np.int64) + ((c2 * c3) > 0.0).astype(np.int64))

    lin_acc, _ = _fit_ridge_eval(xs[:n_tr], y[:n_tr], xs[n_tr:], y[n_tr:], 4)
    w_rand = rng.normal(0.0, 1.8 / math.sqrt(16.0), size=(64, 16))
    b_rand = rng.normal(0.0, 0.5, size=(64,))
    feat_tanh = np.tanh(xs @ w_rand.T + b_rand[None, :])
    ro64_acc, _ = _fit_ridge_eval(feat_tanh[:n_tr], y[:n_tr], feat_tanh[n_tr:], y[n_tr:], 4)
    feat_quad = np.stack([xs[:, 0] * xs[:, 4], xs[:, 4] * xs[:, 8], xs[:, 0] * xs[:, 8]], axis=1)
    nl_acc, _ = _fit_ridge_eval(feat_quad[:n_tr], y[:n_tr], feat_quad[n_tr:], y[n_tr:], 4)
    assert lin_acc < 0.35 and nl_acc > 0.90, f"Bad Mirror S Oracle calibration: lin={lin_acc}, nl={nl_acc}"
    return {
        "world_perm_max_diff": 0.0,
        "linear_ridge_ceiling": round(float(lin_acc), 4),
        "frozen_ro64_tanh_ceiling": round(float(ro64_acc), 4),
        "nonlinear_oracle_ceiling": round(float(nl_acc), 4),
    }


def run_preflight(device: torch.device) -> dict[str, Any]:
    """Oracle calibration + bit-exact stream parity + V2 fused parity + 6-arm dual-perm & speed."""
    res: dict[str, Any] = {
        "mirror_s_oracle": calibrate_mirror_s_oracle(),
        "stream_parity": {},
        "v2_rollout_parity": {},
        "smoke": {},
    }
    registry = _ProbeStreamRegistry(device)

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

    # Parity gate: 200-step trajectory equivalence vs minimal_v2_nvrtc_step + full-rollout 3-chunk 0.0 consistency
    gen_cpu = torch.Generator(device="cpu").manual_seed(515)
    v2_spec = ARM_BY_NAME["V2_Full_18"]
    v2_g0 = make_probe_init_center(v2_spec) + 0.40 * torch.randn((v2_spec.dim,), generator=gen_cpu, dtype=torch.float32)
    for w_tag, use_zhw in (("mirror_s", False), ("mirror_a", True)):
        stream_d = registry.get(w_tag, "dev", reward_offset=0.0)
        n_rep = 2
        b_v2 = n_rep * stream_d.b_unit
        p_d, a_d, t_tot = stream_d.port_dim, stream_d.action_dim, stream_d.total_ticks
        t_check = min(200, t_tot)
        b_seeds = [101 + r * 31 + w for r in range(n_rep) for w in range(stream_d.b_unit)]
        raw_g = v2_g0[None, :].expand(b_v2, v2_spec.dim).contiguous()
        g_stream = sample_gumbel_stream(t_tot, b_v2, a_d, seed=911 + (0 if w_tag == "mirror_s" else 7), device=device)

        sb_ref, pb_ref = init_benchmark_arm_batch(
            V2_ARM_BY_NAME["V2_Full_18"], raw_genomes=raw_g, birth_seeds=b_seeds,
            port_dim=p_d, num_neurons=DEFAULT_NEURONS, action_dim=a_d, device=device,
        )
        ob_ref = {
            "action": torch.zeros((b_v2,), dtype=torch.int64, device=device),
            "logits": torch.zeros((b_v2, a_d), dtype=torch.float32, device=device),
            "value": torch.zeros((b_v2,), dtype=torch.float32, device=device),
        }
        obs_full, tgt_full, rdy_full, phs_full = stream_d.get_tiled(n_rep)
        r_hit_t = torch.full((b_v2,), stream_d.r_hit, dtype=torch.float32, device=device)
        r_miss_t = torch.full((b_v2,), stream_d.r_miss, dtype=torch.float32, device=device)
        r_off_t = torch.full((b_v2,), stream_d.r_off, dtype=torch.float32, device=device)
        prev_r_ref = torch.zeros((b_v2,), dtype=torch.float32, device=device)
        rew_sum_ref = torch.zeros((b_v2,), dtype=torch.float32, device=device)

        for t in range(t_check):
            if use_zhw and t > 0:
                kw_m = (phs_full[t] != PHASE_DIST).to(torch.float32)[:, None]
                sb_ref["h"].mul_(kw_m)  # type: ignore[union-attr]
                sb_ref["prev_h"].mul_(kw_m)  # type: ignore[union-attr]
            minimal_v2_nvrtc_step(
                b_size=b_v2, port_dim=p_d, num_neurons=DEFAULT_NEURONS, action_dim=a_d, t_step=t,
                plastic=True, use_trace=True, use_delta_fb=True, use_adapt=True, use_dgate=True,
                deterministic=False, x_t=obs_full[t], prev_reward=prev_r_ref,
                gumbel_noise=g_stream[t], lesion_mask=None, state_bufs=sb_ref, param_bufs=pb_ref, out_bufs=ob_ref,
            )
            rew_t = torch.where(rdy_full[t], torch.where(ob_ref["action"] == tgt_full[t], r_hit_t, r_miss_t), r_off_t)
            rew_sum_ref.add_(rew_t)
            prev_r_ref = rew_t

        sb_f, pb_f = init_probe_arm_batch(
            v2_spec, raw_genomes=raw_g, birth_seeds=b_seeds,
            port_dim=p_d, num_neurons=DEFAULT_NEURONS, action_dim=a_d, device=device,
        )
        ob_f = {
            "action": torch.zeros((b_v2,), dtype=torch.int64, device=device),
            "logits": torch.zeros((b_v2, a_d), dtype=torch.float32, device=device),
            "value": torch.zeros((b_v2,), dtype=torch.float32, device=device),
        }
        v2_nvrtc_rollout(
            b_size=b_v2, port_dim=p_d, num_neurons=DEFAULT_NEURONS, action_dim=a_d,
            t_start=0, t_end=t_check, plastic=True, use_trace=True, use_delta_fb=True,
            use_adapt=True, use_dgate=True, deterministic=False, zero_h_wait=use_zhw,
            r_hit=stream_d.r_hit, r_miss=stream_d.r_miss, r_off=stream_d.r_off,
            obs_unit=stream_d.obs_unit, tgt_unit=stream_d.target_unit,
            rdy_unit=stream_d.ready_unit, phs_unit=stream_d.phase_unit,
            gumbel_unit=g_stream, shuffled_rewards=None, lesion_mask=None,
            state_bufs=sb_f, param_bufs=pb_f, out_bufs=ob_f,
        )
        ret_diff = float(((sb_f["reward_sum"] - rew_sum_ref).abs() / float(t_check)).max().item())
        log_diff = float((ob_f["logits"] - ob_ref["logits"]).abs().max().item())
        val_diff = float((ob_f["value"] - ob_ref["value"]).abs().max().item())
        wd_t_ref = sb_ref["W_d"][:, p_d : p_d + DEFAULT_NEURONS, :].transpose(1, 2)  # type: ignore[index]
        wd_t_diff = float((sb_f["W_d_T"] - wd_t_ref).abs().max().item())
        wd_mi_ref = sb_ref["W_d"][:, p_d + DEFAULT_NEURONS :, p_d : p_d + DEFAULT_NEURONS]  # type: ignore[index]
        wd_mi_diff = float((sb_f["W_d_mi"] - wd_mi_ref).abs().max().item())
        act_mis = int((ob_f["action"] != ob_ref["action"]).sum().item())
        assert (
            ret_diff < 1e-6
            and log_diff < 5e-5
            and val_diff < 5e-5
            and wd_t_diff < 5e-4
            and wd_mi_diff < 5e-4
            and act_mis == 0
        ), (
            f"V2 200-step parity fail ({w_tag}): ret={ret_diff}, log={log_diff}, val={val_diff}, "
            f"wd_t={wd_t_diff}, wd_mi={wd_mi_diff}, mis={act_mis}"
        )

        # Full t_tot 1-chunk vs 3-chunk bit-exact self-consistency
        sb_c1, pb_c1 = init_probe_arm_batch(
            v2_spec, raw_genomes=raw_g, birth_seeds=b_seeds,
            port_dim=p_d, num_neurons=DEFAULT_NEURONS, action_dim=a_d, device=device,
        )
        ob_c1 = {
            "action": torch.zeros((b_v2,), dtype=torch.int64, device=device),
            "logits": torch.zeros((b_v2, a_d), dtype=torch.float32, device=device),
            "value": torch.zeros((b_v2,), dtype=torch.float32, device=device),
        }
        rec_rew_c1 = torch.zeros((t_tot, b_v2), dtype=torch.float32, device=device)
        rec_cm_c1 = torch.zeros((t_tot, b_v2), dtype=torch.bool, device=device)
        rec_ht_c1 = torch.zeros((t_tot, b_v2), dtype=torch.bool, device=device)
        v2_nvrtc_rollout(
            b_size=b_v2, port_dim=p_d, num_neurons=DEFAULT_NEURONS, action_dim=a_d,
            t_start=0, t_end=t_tot, plastic=True, use_trace=True, use_delta_fb=True,
            use_adapt=True, use_dgate=True, deterministic=False, zero_h_wait=use_zhw,
            r_hit=stream_d.r_hit, r_miss=stream_d.r_miss, r_off=stream_d.r_off,
            obs_unit=stream_d.obs_unit, tgt_unit=stream_d.target_unit,
            rdy_unit=stream_d.ready_unit, phs_unit=stream_d.phase_unit,
            gumbel_unit=g_stream, shuffled_rewards=None, lesion_mask=None,
            state_bufs=sb_c1, param_bufs=pb_c1, out_bufs=ob_c1,
            rec_rew=rec_rew_c1, rec_cm=rec_cm_c1, rec_ht=rec_ht_c1,
        )

        sb_c3, pb_c3 = init_probe_arm_batch(
            v2_spec, raw_genomes=raw_g, birth_seeds=b_seeds,
            port_dim=p_d, num_neurons=DEFAULT_NEURONS, action_dim=a_d, device=device,
        )
        ob_c3 = {
            "action": torch.zeros((b_v2,), dtype=torch.int64, device=device),
            "logits": torch.zeros((b_v2, a_d), dtype=torch.float32, device=device),
            "value": torch.zeros((b_v2,), dtype=torch.float32, device=device),
        }
        rec_rew_c3 = torch.zeros((t_tot, b_v2), dtype=torch.float32, device=device)
        rec_cm_c3 = torch.zeros((t_tot, b_v2), dtype=torch.bool, device=device)
        rec_ht_c3 = torch.zeros((t_tot, b_v2), dtype=torch.bool, device=device)
        b1_t = int(stream_d.cfg.era_lengths[0])
        b2_t = b1_t + int(stream_d.cfg.era_lengths[1])
        for ts, te in ((0, b1_t), (b1_t, b2_t), (b2_t, t_tot)):
            v2_nvrtc_rollout(
                b_size=b_v2, port_dim=p_d, num_neurons=DEFAULT_NEURONS, action_dim=a_d,
                t_start=ts, t_end=te, plastic=True, use_trace=True, use_delta_fb=True,
                use_adapt=True, use_dgate=True, deterministic=False, zero_h_wait=use_zhw,
                r_hit=stream_d.r_hit, r_miss=stream_d.r_miss, r_off=stream_d.r_off,
                obs_unit=stream_d.obs_unit, tgt_unit=stream_d.target_unit,
                rdy_unit=stream_d.ready_unit, phs_unit=stream_d.phase_unit,
                gumbel_unit=g_stream, shuffled_rewards=None, lesion_mask=None,
                state_bufs=sb_c3, param_bufs=pb_c3, out_bufs=ob_c3,
                rec_rew=rec_rew_c3, rec_cm=rec_cm_c3, rec_ht=rec_ht_c3,
            )

        chunk_ret_diff = float(((sb_c3["reward_sum"] - sb_c1["reward_sum"]).abs() / float(t_tot)).max().item())
        chunk_log_diff = float((ob_c3["logits"] - ob_c1["logits"]).abs().max().item())
        chunk_val_diff = float((ob_c3["value"] - ob_c1["value"]).abs().max().item())
        chunk_act_mis = int((ob_c3["action"] != ob_c1["action"]).sum().item())
        assert (
            chunk_ret_diff == 0.0
            and chunk_log_diff == 0.0
            and chunk_val_diff == 0.0
            and chunk_act_mis == 0
        ), (
            f"V2 full {t_tot}-tick 3-chunk vs 1-chunk fail ({w_tag}): "
            f"ret={chunk_ret_diff}, log={chunk_log_diff}, val={chunk_val_diff}, mis={chunk_act_mis}"
        )
        res["v2_rollout_parity"][w_tag] = {
            "steps_checked": t_check,
            "return_diff": ret_diff,
            "logits_diff": log_diff,
            "value_diff": val_diff,
            "wd_t_diff": wd_t_diff,
            "wd_mi_diff": wd_mi_diff,
            "action_mismatches": act_mis,
            "full_ticks": t_tot,
            "chunk3_ret_diff": chunk_ret_diff,
            "chunk3_log_diff": chunk_log_diff,
            "chunk3_val_diff": chunk_val_diff,
            "chunk3_act_mis": chunk_act_mis,
        }

    stream_s = registry.get("mirror_s", "dev", reward_offset=0.0)
    g_u = [sample_gumbel_stream(stream_s.total_ticks, stream_s.b_unit, stream_s.action_dim, seed=900 + r, device=device) for r in range(2)]
    for spec in ARMS:
        g_center = make_probe_init_center(spec)
        raw_g = g_center + 0.30 * torch.randn((spec.dim,), generator=gen_cpu, dtype=torch.float32)
        dp_s, dm_s = _check_dual_perm_live(
            world_tag="mirror_s", spec=spec, genome=raw_g, num_neurons=DEFAULT_NEURONS, device=device
        )
        assert dp_s == 0.0 and dm_s == 0
        cands = g_center[None, :] + 0.35 * torch.randn((33, spec.dim), generator=gen_cpu, dtype=torch.float32)
        cands[0].copy_(g_center)
        # Warmup once to exclude one-time NVRTC compile latency
        _ = _eval_candidates_on_dev(
            spec=spec, cand_vecs=cands, birth_seeds_reps=[101, 202],
            stream_dev=stream_s, gumbel_unit_by_rep=g_u, num_neurons=DEFAULT_NEURONS, device=device,
        )
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        sc = _eval_candidates_on_dev(
            spec=spec, cand_vecs=cands, birth_seeds_reps=[101, 202],
            stream_dev=stream_s, gumbel_unit_by_rep=g_u, num_neurons=DEFAULT_NEURONS, device=device,
        )
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        assert torch.isfinite(sc).all()
        res["smoke"][spec.name] = {
            "dual_perm_mirror_s": dp_s,
            "mirror_s_smoke_sec_per_gen": round(dt, 4),
            "center_score": round(float(sc[0].item()), 5),
            "best_score": round(float(sc.max().item()), 5),
        }

    backend, fn_v2, _ = _get_v2_rollout_fn(device, 16, 64, 4)
    res["v2_kernel_attrs_P16_N64_A4"] = query_kernel_attributes(backend, fn_v2)

    print("SPATIAL LOCAL PROBE PREFLIGHT PASSED:", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    return res


def _print_probe_world_summary(world_tag: str, report: dict[str, Any]) -> None:
    print(f"\n==================== {world_tag.upper()} SUMMARY (EVAL n=20, 2 seeds x 4 reps) ====================", flush=True)
    for arm_name in ARM_ORDER:
        ci = report["eval_summary_ci95"][arm_name]
        diag = report["baseline_diagnostics"][arm_name]
        snr_txt = ""
        if "subspace_snr_era1" in diag:
            snr_txt = f" | SNR={diag['subspace_snr_era0']:.2f}/{diag['subspace_snr_era1']:.2f}x"
        print(
            f"  {arm_name:<24s} | ret={_fmt4(ci['overall_return']['mean'], signed=True)} (±{ci['overall_return']['t_ci95_half']:.4f}) "
            f"| acc={_fmt4(ci['commit_acc']['mean'])} | e0={_fmt4(ci['era0_late_acc']['mean'])} "
            f"| e1={_fmt4(ci['era1_late_acc']['mean'])} | rev4={_fmt4(ci['revisit_first4_acc']['mean'])} "
            f"| rev8={_fmt4(ci['revisit_first8_acc']['mean'])} | act={diag['mean_active_frac']:.3f} "
            f"| jac={diag['era0_era1_active_jaccard']:.3f} | th={diag['mean_theta']:.3f}{snr_txt}",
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
    registry: _ProbeStreamRegistry,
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
                g_vec, tlog = train_probe_arm_seed(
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

    # Phase 3: Live Causal & Invariance Battery
    print(f"\n=== Phase 3 ({world_tag}): Live Causal & Invariance Battery ===", flush=True)
    les_mask_25 = torch.ones((b_eval, num_neurons), dtype=torch.float32, device=device)
    les_mask_25[:, : num_neurons // 4] = 0.0

    ctrl_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("no_plasticity", "intact_minus_ctrl", {"plastic": False}),
        ("shuffled_reward", "intact_minus_ctrl", {"use_shuf": True}),
        ("omit_sensory", "intact_minus_ctrl", {"omit_sensory": True}),
    ]
    if world_tag == "mirror_a":
        ctrl_specs.append(("zero_h_wait", "intact_minus_ctrl", {"zero_h_wait": True}))
    ctrl_specs.extend([
        ("tax_neg005", "ctrl_minus_intact", {"reward_offset": -0.05}),
        ("lesion_25pct", "ctrl_minus_intact", {"use_les25": True}),
    ])

    causal_controls: dict[str, Any] = {}
    for ctrl_name, diff_dir, ckw in ctrl_specs:
        causal_controls[ctrl_name] = {}
        for arm_name in ARM_ORDER:
            spec = ARM_BY_NAME[arm_name]
            per_seed_rows: list[list[dict[str, float]]] = []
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
                    lesion_mask=(les_mask_25 if ckw.get("use_les25", False) else None),
                    shuffled_rewards=shuf_r, omit_sensory=bool(ckw.get("omit_sensory", False)),
                    zero_h_wait=bool(ckw.get("zero_h_wait", False)),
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

    # Phase 4: Zero-shot width scaling `N in {32, 48, 64, 96, 128}`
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
    registry: _ProbeStreamRegistry,
    num_neurons: int,
    n_reps: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate best seed genome of key arms zero-shot across ALL trained worlds."""
    transfer_arms = ("SpatialB_Blueprint_G4", "SpatialA_RandPatch_G6", "UniformNoSpace_Local", "V2_Full_18")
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
            print(f"  {arm_name:<24s} src={src_w:<8s} (s{best_s}) -> {row_txt}", flush=True)
    return xfer


def main() -> None:
    parser = argparse.ArgumentParser(description="Route-B Spatial Gaussian-Field Zero-Backprop Probe.")
    parser.add_argument("--preflight", action="store_true", help="Run Oracle calibration, stream parity & 1-gen smoke.")
    parser.add_argument("--worlds", type=str, default="mirror_s,mirror_a,mirror_b")
    parser.add_argument("--evo-gens", type=int, default=DEFAULT_EVO_GENS)
    parser.add_argument("--init-pop", type=int, default=DEFAULT_INIT_POP)
    parser.add_argument("--pop-pairs", type=int, default=DEFAULT_POP_PAIRS)
    parser.add_argument("--birth-reps", type=int, default=DEFAULT_BIRTH_REPS)
    parser.add_argument("--neurons", type=int, default=DEFAULT_NEURONS)
    parser.add_argument("--eval-reps", type=int, default=DEFAULT_EVAL_REPS)
    parser.add_argument("--seeds", type=str, default="0,1")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_PATH))
    parser.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT_PATH))
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    dev = torch.device(args.device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    if args.preflight:
        run_preflight(dev)
        return

    worlds = tuple(w.strip() for w in args.worlds.split(",") if w.strip())
    for w in worlds:
        if w not in WORLD_TAGS:
            raise ValueError(f"Unknown world_tag {w!r}; expected one of {WORLD_TAGS}")
    train_seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())

    ckpt_path = Path(args.ckpt)
    ckpt_state: dict[str, Any] = {}
    if not args.no_resume and ckpt_path.is_file():
        ckpt_state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(f"Resumed checkpoint `{ckpt_path}` ({len(ckpt_state)} entries).", flush=True)

    def _save_ckpt() -> None:
        _save_ckpt_atomic(ckpt_state, ckpt_path)

    registry = _ProbeStreamRegistry(dev)
    t_all = time.perf_counter()
    oracle_res = calibrate_mirror_s_oracle()
    reports: dict[str, Any] = {}
    for w_tag in worlds:
        reports[w_tag] = run_probe_world_study(
            world_tag=w_tag, device=dev, registry=registry, ckpt_state=ckpt_state,
            ckpt_save_fn=_save_ckpt, train_seeds=train_seeds, evo_gens=int(args.evo_gens),
            init_pop=int(args.init_pop), pop_pairs=int(args.pop_pairs), birth_reps=int(args.birth_reps),
            num_neurons=int(args.neurons), n_reps=int(args.eval_reps),
        )

    xfer = run_cross_world_transfer(
        reports_by_world=reports, ckpt_state=ckpt_state, registry=registry,
        num_neurons=int(args.neurons), n_reps=int(args.eval_reps), device=dev,
    )

    out_payload = {
        "protocol": "spatial_local_probe_route_b_v1",
        "config": {
            "worlds": list(worlds),
            "arms": list(ARM_ORDER),
            "train_seeds": list(train_seeds),
            "init_pop": int(args.init_pop),
            "evo_gens": int(args.evo_gens),
            "pop_pairs": int(args.pop_pairs),
            "birth_reps": int(args.birth_reps),
            "num_neurons": int(args.neurons),
            "eval_reps": int(args.eval_reps),
            "k_inner_spatial": DEFAULT_K_INNER,
            "total_wall_sec": round(time.perf_counter() - t_all, 2),
        },
        "mirror_s_oracle": oracle_res,
        "worlds": reports,
        "cross_world_transfer": xfer,
    }
    out_path = Path(args.out)
    _save_json_atomic(out_payload, out_path)
    print(f"\nSaved complete probe results to `{out_path}` ({out_payload['config']['total_wall_sec']:.1f}s total).", flush=True)


if __name__ == "__main__":
    main()
