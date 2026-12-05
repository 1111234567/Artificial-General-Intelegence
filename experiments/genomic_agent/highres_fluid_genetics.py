"""Decoupled 18D 3D Laminar Fluid Genome Decoding + Speciated SHADE Genetics + Dynamic Isolated Dev Worlds.

Strictly builds on the minimal asymmetric 3D laminar fluid physics kernel (`laminar_fluid_kernel.py`),
removing all redundant scalar/symmetric/mean-subtraction machinery (`rho`, `fl_nb`, `adj | adj.T`,
`l_field`, `h_bar`, `lam_bar`, `cov_mix`, `r_floor`, and `0.05` hard clamps) with ZERO artificial genome bounds:
  1. Pure decoding-layer reparameterization (`18D` in 3 physical linkage blocks):
     - Block 0 (`0..6`): `d_ticks, sigma_w0, lam_u, h_target, eta_th_trial, lam_th_trial, l_syn`
     - Block 1 (`7..12`): `headroom, lr_abs, lam_c_trial, lam_e_trial, beta_neg, lam_r`
     - Block 2 (`13..17`): `nu, mu_visc, c_f_pos_ss, c_f_neg_ss, c_alpha` (`beta_neg, c_f_pos_ss, c_f_neg_ss, c_alpha in R`, unconstrained)
  2. Real living-population Speciated SHADE differential genetics (normalized phenotype-space
     speciation, within-species `current-to-pbest/1` with historical archive along coupled ridges,
     3-block chromosome linkage + binomial crossover, adaptive Lehmer-mean `(M_F, M_CR)`, and
     1-on-1 paired same-world survival — completely replacing single-center `sNES + Adam`).
  3. Dynamic isolated training world generator (`split="dev"` refreshed every generation + separate
     static `VAL_DEV_SEEDS` `10_000..10_019` champion selector), strictly disjoint from frozen blind
     `EVAL_WORLD_SEEDS = 5201..5220`, with optional dual-GPU LPT work-stealing via `scripts.scheduler`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import torch

from experiments.continual_benchmark.stats import (
    benjamini_hochberg_adjust,
    holm_bonferroni_adjust,
)
from experiments.genomic_agent.kernel_fluid_kernel import assert_zero_banned_tokens
from experiments.genomic_agent.laminar_fluid_kernel import (
    DEFAULT_N_MID,
    init_laminar_fluid_batch,
    laminar_fluid_rollout,
    permute_laminar_state_and_params,
    query_laminar_kernel_attrs,
    rollout_laminar_pytorch,
)
from experiments.genomic_agent.minimal_ablation_study import (
    _paired_comparison,
    _save_ckpt_atomic,
    _save_json_atomic,
    _summarize_vector,
)
from experiments.genomic_agent.readout_free_probe import (
    RotatingSubspace4ClassConfig,
    RotatingSubspace4ClassWorld,
    _RFStreamRegistry,
    build_probe_world,
)
from experiments.genomic_agent.spatial_local_probe import (
    StructuredRevisitConfig,
    StructuredRevisitWorld,
)
from experiments.genomic_agent.world import DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS, _check_world_seed_split

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "highres-fluid-genetics"
DEFAULT_OUT_PATH = DATA_DIR / "highres_laminar3d_genetics_20seed.json"
DEFAULT_CKPT_PATH = DATA_DIR / "highres_laminar3d_genetics_ckpt.pt"

WORLD_TAGS: tuple[str, ...] = ("mirror_b4", "mirror_s_long")
DEFAULT_TRAIN_SEEDS: tuple[int, ...] = (0, 1)
DEFAULT_N_MID_CFG: int = DEFAULT_N_MID
DEFAULT_NPOP: int = 48
DEFAULT_NDEV: int = 4
DEFAULT_ERA_LEN: int = 2400
DEFAULT_EVO_GENS: int = 80
DEFAULT_EVAL_REPS: int = 4
DEFAULT_CHUNK_TRIALS: int = 600
DEFAULT_MAX_D_TICKS: int = 96  # Pure hardware timeout guard (never bounds genome genes)

GENOME_DIM: int = 18
BLOCK_SLICES: tuple[slice, slice, slice] = (
    slice(0, 7),    # Block 0: Fast Propagation & Homeostasis (d_ticks, sigma_w0, lam_u, h_target, eta_th_trial, lam_th_trial, l_syn)
    slice(7, 13),   # Block 1: Trial-Scale Plasticity & Reward (headroom, lr_abs, lam_c_trial, lam_e_trial, beta_neg, lam_r)
    slice(13, 18),  # Block 2: 3D Laminar Vector Fluid (nu, mu_visc, c_f_pos_ss, c_f_neg_ss, c_alpha)
)

# Strictly disjoint dev seed ranges (all forbidden from touching EVAL=5201..5220)
VAL_DEV_SEEDS: tuple[int, ...] = tuple(range(10_000, 10_020))
DYN_DEV_BASE: int = 20_000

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


def _logit(p: float) -> float:
    pc = min(0.9999, max(0.0001, float(p)))
    return math.log(pc / (1.0 - pc))


def make_decoupled_3d_init_center() -> torch.Tensor:
    """Neutral natural-domain initialization center for 18D decoupled 3D laminar fluid tissue (zero artificial bounds)."""
    vals: list[float] = [
        # Block 0 (0..6): Fast Propagation & Homeostasis
        math.log(20.0),     # 0: d_ticks in Z_{>=1}
        math.log(1.30),     # 1: sigma_w0 = initial weight amplitude
        _logit(0.60),       # 2: lam_u in (0, 1)
        math.log(0.05),     # 3: h_target in (0, +inf)
        math.log(0.035),    # 4: eta_th_trial = D * eta_th
        _logit(0.01),       # 5: lam_th_trial = 1 - (1 - lam_th)^D in (0, 1)
        math.log(0.60),     # 6: l_syn in (0, +inf)
        # Block 1 (7..12): Trial-Scale Plasticity & Reward
        math.log(3.00),     # 7: headroom = (w_scale - sigma_w0) / sigma_w0
        math.log(0.50),     # 8: lr_abs = eta_w * w_scale
        _logit(0.75),       # 9: lam_c_trial = 1 - (1 - lam_c)^D in (0, 1)
        _logit(0.55),       # 10: lam_e_trial = 1 - (1 - lam_e)^D in (0, 1)
        1.0,                # 11: beta_neg in R (inhibited somatic negative-logic trace weight)
        _logit(0.06),       # 12: lam_r in (0, 1)
        # Block 2 (13..17): 3D Laminar Vector Fluid
        _logit(0.35),       # 13: nu in (0, 1)
        _logit(0.50),       # 14: mu_visc in (0, 1) (viscous neighbor mixing vs self inertia)
        1.50,               # 15: c_f_pos_ss in R (+ push, - damp, 0 off)
        0.0,                # 16: c_f_neg_ss in R (+ push, - damp, 0 off)
        0.55,               # 17: c_alpha in R (unconstrained signed directional gating)
    ]
    out = torch.tensor(vals, dtype=torch.float32)
    assert out.numel() == GENOME_DIM
    return out


def decode_decoupled_3d_genome(raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode `(..., 18)` raw genome cleanly into 3D laminar kernel physical parameters without bounds."""
    if int(raw_g.shape[-1]) != GENOME_DIM:
        raise ValueError(f"Expected genome dim={GENOME_DIM}, got {raw_g.shape[-1]}")

    d_ticks_raw = torch.round(torch.exp(raw_g[..., 0])).clamp_min(1.0)
    d_ticks = torch.clamp(d_ticks_raw, max=1e6).to(torch.int32)
    d_f = d_ticks.to(torch.float32)

    sigma_w0 = torch.exp(raw_g[..., 1])
    lam_u = torch.sigmoid(raw_g[..., 2])
    h_target = torch.exp(raw_g[..., 3])
    eta_th_trial = torch.exp(raw_g[..., 4])
    eta_th = eta_th_trial / d_f
    lam_th_trial = torch.sigmoid(raw_g[..., 5])
    lth_c = lam_th_trial.clamp(1e-6, 1.0 - 1e-6)
    lam_th = -torch.expm1(torch.log1p(-lth_c) / d_f)
    l_syn = torch.exp(raw_g[..., 6]).clamp_min(1e-6)

    headroom = torch.exp(raw_g[..., 7]).clamp_min(1e-12)
    w_scale = sigma_w0 * (1.0 + headroom)
    z_init_std = 0.5 * torch.log1p(2.0 / headroom)

    lr_abs = torch.exp(raw_g[..., 8])
    eta_w = lr_abs / w_scale.clamp_min(1e-20)

    lam_c_trial = torch.sigmoid(raw_g[..., 9])
    lc_c = lam_c_trial.clamp(1e-6, 1.0 - 1e-6)
    lam_c = -torch.expm1(torch.log1p(-lc_c) / d_f)

    lam_e_trial = torch.sigmoid(raw_g[..., 10])
    le_c = lam_e_trial.clamp(1e-6, 1.0 - 1e-6)
    lam_e = -torch.expm1(torch.log1p(-le_c) / d_f)

    beta_neg = raw_g[..., 11]
    lam_r = torch.sigmoid(raw_g[..., 12])

    nu = torch.sigmoid(raw_g[..., 13])
    mu_visc = torch.sigmoid(raw_g[..., 14])
    c_f_pos_ss = raw_g[..., 15]
    c_f_pos = c_f_pos_ss * nu
    c_f_neg_ss = raw_g[..., 16]
    c_f_neg = c_f_neg_ss * nu
    c_alpha = raw_g[..., 17]

    return {
        # Exact kernel fields expected by `init_laminar_fluid_batch`
        "z_init_std": z_init_std,
        "lam_u": lam_u,
        "lam_c": lam_c,
        "lam_e": lam_e,
        "eta_w": eta_w,
        "w_scale": w_scale,
        "beta_neg": beta_neg,
        "h_target": h_target,
        "eta_th": eta_th,
        "lam_th": lam_th,
        "l_syn": l_syn,
        "lam_r": lam_r,
        "d_ticks": d_ticks,
        "d_ticks_raw": d_ticks_raw,
        "nu": nu,
        "mu_visc": mu_visc,
        "c_f_pos": c_f_pos,
        "c_f_neg": c_f_neg,
        "c_alpha": c_alpha,
        # Orthogonal decoded coordinates exposed for diagnostics & phenotype speciation
        "sigma_w0": sigma_w0,
        "eta_th_trial": eta_th_trial,
        "lam_th_trial": lam_th_trial,
        "headroom": headroom,
        "lr_abs": lr_abs,
        "lam_c_trial": lam_c_trial,
        "lam_e_trial": lam_e_trial,
        "c_f_pos_ss": c_f_pos_ss,
        "c_f_neg_ss": c_f_neg_ss,
    }


def genome_to_phenotype_vec(raw_g: torch.Tensor) -> torch.Tensor:
    """Map `(..., 18)` raw genomes to a bounded normalized phenotype vector so `sigmoid` saturation never breaks speciation."""
    dec = decode_decoupled_3d_genome(raw_g)
    cols = [
        torch.tanh(0.5 * torch.log(dec["d_ticks"].to(torch.float32))),
        torch.tanh(0.5 * torch.log(dec["sigma_w0"].clamp_min(1e-12))),
        dec["lam_u"],
        torch.tanh(0.5 * torch.log(dec["h_target"].clamp_min(1e-12))),
        torch.tanh(0.5 * torch.log(dec["eta_th_trial"].clamp_min(1e-12))),
        dec["lam_th_trial"],
        torch.tanh(0.5 * torch.log(dec["l_syn"].clamp_min(1e-6))),
        torch.tanh(0.5 * torch.log(dec["headroom"].clamp_min(1e-12))),
        torch.tanh(0.5 * torch.log(dec["lr_abs"].clamp_min(1e-12))),
        dec["lam_c_trial"],
        dec["lam_e_trial"],
        torch.tanh(0.5 * dec["beta_neg"]),
        dec["lam_r"],
        dec["nu"],
        dec["mu_visc"],
        torch.tanh(0.5 * dec["c_f_pos_ss"]),
        torch.tanh(0.5 * dec["c_f_neg_ss"]),
        torch.tanh(0.5 * dec["c_alpha"]),
    ]
    return torch.stack(cols, dim=-1)


@dataclass
class _DynamicStream:
    """Fast vectorized world stream matching `_PrecomputedRFStream` attribute contract."""

    world_tag: str
    split: str
    reward_offset: float
    device: torch.device
    unit_seeds: list[int]
    b_unit: int
    world_ref: Any
    cfg: Any
    port_dim: int
    action_dim: int
    total_ticks: int
    r_hit: float
    r_miss: float
    r_off: float
    obs_unit: torch.Tensor
    target_unit: torch.Tensor
    ready_unit: torch.Tensor


def _assert_disjoint_dev_seeds(world_seeds: list[int] | tuple[int, ...]) -> None:
    eval_set = set(EVAL_WORLD_SEEDS)
    for s in world_seeds:
        if int(s) in eval_set:
            raise ValueError(f"Seed {s} is inside held-out EVAL_WORLD_SEEDS; forbidden for dev training")
        _check_world_seed_split(int(s), "dev")


def dynamic_dev_seeds(train_seed: int, gen_idx: int, n_dev: int) -> list[int]:
    """Generate deterministic `split='dev'` seeds strictly disjoint from `VAL_DEV_SEEDS` and `EVAL_WORLD_SEEDS`."""
    stride = max(32, int(n_dev))
    base = DYN_DEV_BASE + int(train_seed) * 1_000_000 + int(gen_idx) * stride
    seeds = [base + w for w in range(int(n_dev))]
    _assert_disjoint_dev_seeds(seeds)
    val_set = set(VAL_DEV_SEEDS)
    dev_set = set(DEV_WORLD_SEEDS)
    if any(s in val_set or s in dev_set for s in seeds):
        raise AssertionError(f"Dynamic dev seeds overlapped VAL_DEV or DEV_WORLD_SEEDS: {seeds}")
    return seeds


def build_dynamic_dev_stream(
    world_tag: str,
    world_seeds: list[int] | tuple[int, ...],
    *,
    split: str = "dev",
    reward_offset: float = 0.0,
    era_len: int | None = None,
    device: torch.device,
) -> _DynamicStream:
    """Vectorized bit-exact precomputation of `(obs_unit, target_unit, ready_unit)` for arbitrary isolated dev seeds."""
    seeds_l = [int(s) for s in world_seeds]
    if split == "dev":
        _assert_disjoint_dev_seeds(seeds_l)
    if era_len is None:
        w_ref = build_probe_world(world_tag, seeds_l, split=split, reward_offset=float(reward_offset), device=device)
    elif world_tag == "mirror_b4":
        e_l = int(era_len)
        w_ref = RotatingSubspace4ClassWorld(
            seeds_l,
            split=split,
            config=RotatingSubspace4ClassConfig(era_lengths=(e_l, e_l, e_l), reward_offset=float(reward_offset)),
            device=device,
        )
    elif world_tag in ("mirror_s", "mirror_s_long"):
        e_l = int(era_len)
        w_ref = StructuredRevisitWorld(
            seeds_l,
            split=split,
            config=StructuredRevisitConfig(era_lengths=(e_l, e_l, e_l), reward_offset=float(reward_offset)),
            device=device,
        )
    else:
        raise ValueError(f"Unknown world_tag {world_tag!r}")
    cfg = w_ref.config
    b_unit = len(seeds_l)
    p_dim = int(cfg.port_dim)
    a_dim = int(cfg.action_dim)
    tot_t = int(cfg.total_ticks)

    _, b1, b2, _ = w_ref.era_bounds
    t_arange = torch.arange(tot_t, dtype=torch.long, device=device)
    era_t = torch.zeros((tot_t,), dtype=torch.long, device=device)
    era_t = torch.where((t_arange >= b1) & (t_arange < b2), torch.ones_like(era_t), era_t)
    era_t = torch.where(t_arange >= b2, torch.full_like(era_t, 2), era_t)

    b_idx = torch.arange(b_unit, dtype=torch.long, device=device)[:, None]
    if world_tag == "mirror_b4":
        canon = w_ref._rad_stream[:, :tot_t, :] + w_ref._noise_stream[:, :tot_t, :]
        trip = w_ref._ports_tbl[:, era_t, :]  # (B, T, 3)
        t_idx = t_arange[None, :]
        pa = w_ref._rad_stream[b_idx, t_idx, trip[:, :, 0]]
        pb_val = w_ref._rad_stream[b_idx, t_idx, trip[:, :, 1]]
        pc = w_ref._rad_stream[b_idx, t_idx, trip[:, :, 2]]
        cls_idx = 2 * ((pa * pb_val) > 0.0).long() + ((pb_val * pc) > 0.0).long()
    else:
        c1 = w_ref._c1_stream[:, :tot_t]
        c2 = w_ref._c2_stream[:, :tot_t]
        c3 = w_ref._c3_stream[:, :tot_t]
        canon = torch.empty((b_unit, tot_t, p_dim), dtype=torch.float32, device=device)
        for off_c, cv in ((0, c1), (4, c2), (8, c3)):
            canon[:, :, off_c + 0] = cv
            canon[:, :, off_c + 1] = -cv
            canon[:, :, off_c + 2] = cv
            canon[:, :, off_c + 3] = -cv
        canon[:, :, 12:16] = w_ref._dist_rad_stream[:, :tot_t, :]
        canon = canon + w_ref._noise_stream[:, :tot_t, :]
        cls_idx = 2 * ((c1 * c2) > 0.0).long() + ((c2 * c3) > 0.0).long()

    pp_exp = w_ref.port_perm[:, None, :].expand(b_unit, tot_t, p_dim)
    obs_unit = torch.gather(canon, 2, pp_exp).permute(1, 0, 2).contiguous()

    target_canon = w_ref._act_tbl[b_idx, era_t[None, :], cls_idx]  # (B, T)
    inv_act_perm = torch.argsort(w_ref.action_perm, dim=1)
    target_unit = torch.gather(inv_act_perm, 1, target_canon).T.contiguous()
    ready_unit = torch.ones((tot_t, b_unit), dtype=torch.bool, device=device)

    return _DynamicStream(
        world_tag=world_tag,
        split=split,
        reward_offset=float(reward_offset),
        device=device,
        unit_seeds=seeds_l,
        b_unit=b_unit,
        world_ref=w_ref,
        cfg=cfg,
        port_dim=p_dim,
        action_dim=a_dim,
        total_ticks=tot_t,
        r_hit=float(cfg.hit_reward + cfg.reward_offset),
        r_miss=float(cfg.miss_penalty + cfg.reward_offset),
        r_off=float(cfg.reward_offset),
        obs_unit=obs_unit,
        target_unit=target_unit,
        ready_unit=ready_unit,
    )


def init_decoupled_3d_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    n_mid: int,
    action_dim: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    g_dev = raw_genomes.to(device=device, dtype=torch.float32)
    dec = decode_decoupled_3d_genome(g_dev)
    return init_laminar_fluid_batch(
        b_size=int(g_dev.shape[0]),
        space_dim=3,
        port_dim=int(port_dim),
        n_mid=int(n_mid),
        action_dim=int(action_dim),
        birth_seeds=birth_seeds,
        device=device,
        z_init_std=dec["z_init_std"],
        lam_u=dec["lam_u"],
        lam_c=dec["lam_c"],
        lam_e=dec["lam_e"],
        eta_w=dec["eta_w"],
        w_scale=dec["w_scale"],
        beta_neg=dec["beta_neg"],
        h_target=dec["h_target"],
        eta_th=dec["eta_th"],
        lam_th=dec["lam_th"],
        l_syn=dec["l_syn"],
        lam_r=dec["lam_r"],
        nu=dec["nu"],
        mu_visc=dec["mu_visc"],
        c_f_pos=dec["c_f_pos"],
        c_f_neg=dec["c_f_neg"],
        c_alpha=dec["c_alpha"],
        d_ticks=dec["d_ticks"],
        node_param_fn=None,
    )


def _rollout_decoupled(
    *,
    raw_genomes: torch.Tensor,
    stream: Any,
    n_tile: int,
    birth_seeds: list[int],
    n_mid: int,
    chunk_trials: int,
    device: torch.device,
    plastic: bool = True,
    omit_sensory: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    record_metrics: bool = False,
    collect_diagnostics: bool = False,
    override_obs_tgt: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, Any]:
    p_dim = int(stream.port_dim)
    a_dim = int(stream.action_dim)
    k_total = int(stream.total_ticks)
    b_size = int(raw_genomes.shape[0])
    if len(birth_seeds) != b_size or b_size != n_tile * int(stream.b_unit):
        raise ValueError(f"Batch mismatch: b={b_size}, seeds={len(birth_seeds)}, n_tile*unit={n_tile * stream.b_unit}")

    sb, pb = init_decoupled_3d_batch(
        raw_genomes=raw_genomes,
        birth_seeds=birth_seeds,
        port_dim=p_dim,
        n_mid=n_mid,
        action_dim=a_dim,
        device=device,
    )
    obs_u = stream.obs_unit if override_obs_tgt is None else override_obs_tgt[0]
    tgt_u = stream.target_unit if override_obs_tgt is None else override_obs_tgt[1]
    rdy_u = stream.ready_unit if override_obs_tgt is None else override_obs_tgt[2]

    rec_rew = torch.zeros((k_total, b_size), dtype=torch.float32, device=device) if record_metrics else None
    rec_cm = torch.zeros((k_total, b_size), dtype=torch.bool, device=device) if record_metrics else None
    rec_ht = torch.zeros((k_total, b_size), dtype=torch.bool, device=device) if record_metrics else None

    diag_acc = None
    diag_max_w = None
    if collect_diagnostics:
        diag_max_w = sb["W_T"].abs().amax(dim=(1, 2)).contiguous()
        diag_acc = torch.zeros((b_size, 2), dtype=torch.float32, device=device)

    laminar_fluid_rollout(
        b_size=b_size,
        k_start=0,
        k_end=k_total,
        n_ticks_per_trial=None,
        plastic=plastic,
        omit_sensory=omit_sensory,
        r_hit=stream.r_hit,
        r_miss=stream.r_miss,
        r_off=stream.r_off,
        obs_unit=obs_u,
        tgt_unit=tgt_u,
        rdy_unit=rdy_u,
        shuffled_rewards=shuffled_rewards,
        state_bufs=sb,
        param_bufs=pb,
        rec_rew=rec_rew,
        rec_cm=rec_cm,
        rec_ht=rec_ht,
        diag_acc=diag_acc,
        diag_max_w=diag_max_w,
        chunk_trials=chunk_trials,
    )

    out: dict[str, Any] = {
        "overall_return_per_org": (sb["reward_sum"] / float(k_total)).detach().cpu().numpy(),
    }
    if rec_rew is not None and rec_cm is not None and rec_ht is not None:
        out["per_world_metrics"] = stream.world_ref.compute_per_world_metrics(
            {"reward": rec_rew, "is_commit": rec_cm, "is_hit": rec_ht}
        )
        out["rewards_tensor"] = rec_rew

    if collect_diagnostics:
        assert diag_acc is not None and diag_max_w is not None
        ready_per_world = max(1.0, float(rdy_u.to(torch.float32).sum().item()) / float(stream.b_unit))
        d_f32 = pb["d_ticks"].to(torch.float32)
        tot_steps = float(k_total) * d_f32
        w_t = sb["W_T"]
        vel_end_norm = torch.sqrt(
            sb["vel_x"] * sb["vel_x"] + sb["vel_y"] * sb["vel_y"] + sb["vel_z"] * sb["vel_z"]
        )
        out["diagnostics"] = {
            "d_ticks_mean": round(float(d_f32.mean().item()), 2),
            "s_to_m_shortcuts": int(pb["s_to_m_shortcuts"]),
            "dead_motor_frac": round(float(sb["dead_cnt"].mean().item()) / ready_per_world, 5),
            "active_motor_mean": round(float(sb["act_cnt"].mean().item()) / ready_per_world, 5),
            "max_w_abs": round(float(diag_max_w.max().item()), 5),
            "w_rms": round(float((w_t * w_t).mean().sqrt().item()), 5),
            "theta_rms": round(float(sb["theta"].pow(2).mean().sqrt().item()), 5),
            "mean_h_mid": round(float(sb["h"][:, :n_mid].abs().mean().item()), 5),
            "vx_mean": round(float((diag_acc[:, 0] / tot_steps).mean().item()), 5),
            "v_norm": round(float((diag_acc[:, 1] / tot_steps).mean().item()), 5),
            "v_norm_end": round(float(vel_end_norm.mean().item()), 5),
            "v_norm_max": round(float(vel_end_norm.amax().item()), 5),
        }
    return out


def _eval_candidates_with_guard(
    *,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    stream_dev: Any,
    n_mid: int,
    chunk_trials: int,
    max_d_ticks: int,
    device: torch.device,
) -> torch.Tensor:
    """Evaluate candidates sorted by evolved `d_ticks`, marking non-finite or hardware-timeout mutants lethal."""
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    scores = torch.full((c_tot,), -1e6, dtype=torch.float32)

    dec = decode_decoupled_3d_genome(cand_vecs)
    d_cands = dec["d_ticks"]
    d_raw = dec["d_ticks_raw"]
    fin_mask = torch.isfinite(cand_vecs).all(dim=-1)
    for k, v in dec.items():
        if k != "d_ticks":
            fin_mask = fin_mask & torch.isfinite(v)
    valid_mask = fin_mask & (d_raw <= float(max_d_ticks))
    valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return scores

    order_local = torch.argsort(d_cands[valid_idx], descending=True)
    sorted_idx = valid_idx[order_local]
    cand_sorted = cand_vecs[sorted_idx]

    w_per_cand = n_reps * n_dev
    max_cands_launch = max(1, 512 // w_per_cand)

    sub_scores: list[torch.Tensor] = []
    v_tot = int(sorted_idx.numel())
    for st in range(0, v_tot, max_cands_launch):
        c_sub = cand_sorted[st : min(v_tot, st + max_cands_launch)]
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, GENOME_DIM).reshape(b_tot, GENOME_DIM).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in birth_seeds_reps for w_idx in range(n_dev)]
        res = _rollout_decoupled(
            raw_genomes=batched_g,
            stream=stream_dev,
            n_tile=k_c * n_reps,
            birth_seeds=b_seeds_flat,
            n_mid=n_mid,
            chunk_trials=chunk_trials,
            device=device,
            plastic=True,
        )
        raw_ret = torch.tensor(res["overall_return_per_org"], dtype=torch.float32)
        safe_ret = torch.nan_to_num(raw_ret, nan=-1e6, posinf=-1e6, neginf=-1e6)
        sub_scores.append(safe_ret.reshape(k_c, w_per_cand).mean(dim=-1))

    scores[sorted_idx] = torch.cat(sub_scores, dim=0)
    return scores


# ---------------------------------------------------------------------------
# True Speciated SHADE Differential Genetics
# ---------------------------------------------------------------------------

def speciate_population(
    phenos: torch.Tensor,  # (N_pop, D)
    scores: torch.Tensor,  # (N_pop,)
    compat_thresh: float,
) -> tuple[list[list[int]], float]:
    """Group living individuals into phenotype-distance niches using fitness-ordered greedy leaders."""
    n_pop = int(phenos.shape[0])
    order = torch.argsort(scores, descending=True).tolist()
    leaders: list[torch.Tensor] = []
    species: list[list[int]] = []

    for idx in order:
        p = phenos[idx]
        if not leaders:
            leaders.append(p)
            species.append([idx])
            continue
        dists = [float(torch.norm(p - l_vec, p=2).item()) for l_vec in leaders]
        best_s = int(np.argmin(dists))
        if dists[best_s] <= compat_thresh:
            species[best_s].append(idx)
        else:
            leaders.append(p)
            species.append([idx])

    k_sp = len(species)
    new_thresh = float(compat_thresh)
    if k_sp < 3:
        new_thresh = max(0.15, new_thresh * 0.90)
    elif k_sp > 8:
        new_thresh = min(6.0, new_thresh * 1.12)
    return species, new_thresh


def _sample_cauchy_pos(rng: torch.Generator, loc: float, scale: float = 0.1) -> float:
    for _ in range(32):
        u = float(torch.rand((), generator=rng).item())
        val = loc + scale * math.tan(math.pi * (min(0.999, max(0.001, u)) - 0.5))
        if val > 0.0:
            return min(1.0, val)
    return max(0.05, min(1.0, loc))


def _sample_norm_unit(rng: torch.Generator, loc: float, scale: float = 0.1) -> float:
    z = float(torch.randn((), generator=rng).item())
    return max(0.0, min(1.0, loc + scale * z))


def generate_shade_offspring(
    *,
    pop: torch.Tensor,            # (N_pop, D)
    phenos: torch.Tensor,         # (N_pop, D)
    scores: torch.Tensor,         # (N_pop,)
    species: list[list[int]],
    archive: list[tuple[torch.Tensor, torch.Tensor]],  # list of (genome, pheno)
    mem_f: torch.Tensor,          # (H,)
    mem_cr: torch.Tensor,         # (H,)
    compat_thresh: float,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate paired within-species SHADE + 3-block linkage offspring along coupled phenotype niches."""
    n_pop, dim = int(pop.shape[0]), int(pop.shape[1])
    h_sz = int(mem_f.numel())
    offspring = torch.empty_like(pop)
    f_used = torch.empty((n_pop,), dtype=torch.float32)
    cr_used = torch.empty((n_pop,), dtype=torch.float32)

    species_leaders = [phenos[sp[0]] for sp in species]
    elites_pool = [sp[0] for sp in species]

    # Map each individual to its species slot and sorted member list
    ind_to_sp: dict[int, int] = {}
    for s_idx, sp in enumerate(species):
        for i_m in sp:
            ind_to_sp[i_m] = s_idx

    arch_phenos = torch.stack([a[1] for a in archive], dim=0) if archive else None
    arch_genomes = torch.stack([a[0] for a in archive], dim=0) if archive else None

    for i in range(n_pop):
        s_idx = ind_to_sp[i]
        sp = species[s_idx]  # sorted descending by fitness
        r_h = int(torch.randint(0, h_sz, (), generator=rng).item())
        f_i = _sample_cauchy_pos(rng, float(mem_f[r_h].item()), 0.1)
        cr_raw = float(mem_cr[r_h].item())
        cr_i = 0.0 if cr_raw < 0.0 else _sample_norm_unit(rng, cr_raw, 0.1)
        f_used[i] = f_i
        cr_used[i] = cr_i

        # Select in-species pbest from top 35% of this niche
        p_top = max(1, int(math.ceil(0.35 * len(sp))))
        pb_idx = sp[int(torch.randint(0, p_top, (), generator=rng).item())]
        x_i = pop[i]
        x_pbest = pop[pb_idx]

        # Select niche-compatible archive pool
        if arch_phenos is not None and arch_genomes is not None:
            d_arch = torch.norm(arch_phenos - species_leaders[s_idx][None, :], p=2, dim=-1)
            keep_a = torch.nonzero(d_arch <= 1.25 * compat_thresh, as_tuple=False).squeeze(-1)
            arch_sub = arch_genomes[keep_a] if keep_a.numel() > 0 else torch.empty((0, dim), dtype=torch.float32)
        else:
            arch_sub = torch.empty((0, dim), dtype=torch.float32)

        sp_others = [m for m in sp if m != i]
        if len(sp_others) >= 2:
            perm_r = torch.randperm(len(sp_others), generator=rng)
            r1 = pop[sp_others[int(perm_r[0].item())]]
            cands_r2 = [pop[sp_others[k]] for k in range(len(sp_others)) if k != int(perm_r[0].item())]
            for a_row in arch_sub:
                cands_r2.append(a_row)
            r2 = cands_r2[int(torch.randint(0, len(cands_r2), (), generator=rng).item())]
            v_i = x_i + f_i * (x_pbest - x_i) + f_i * (r1 - r2)
        elif len(sp_others) == 1:
            r1 = pop[sp_others[0]]
            if arch_sub.shape[0] > 0:
                r2 = arch_sub[int(torch.randint(0, arch_sub.shape[0], (), generator=rng).item())]
                v_i = x_i + f_i * (x_pbest - x_i) + f_i * (r1 - r2)
            else:
                v_i = x_i + f_i * (x_pbest - x_i) + 0.15 * f_i * torch.randn((dim,), generator=rng, dtype=torch.float32)
        else:
            # Singleton species: preserve peak & explore local curvature + cross-archive vector if available
            other_all = [j for j in range(n_pop) if j != i]
            if len(other_all) >= 2 and float(torch.rand((), generator=rng).item()) < 0.25:
                o1, o2 = torch.randperm(len(other_all), generator=rng)[:2].tolist()
                v_i = x_i + 0.35 * f_i * (pop[other_all[o1]] - pop[other_all[o2]])
            else:
                v_i = x_i + 0.20 * torch.randn((dim,), generator=rng, dtype=torch.float32)
                f_used[i] = -1.0  # pure isotropic probe did not apply differential factor F

        # 40% physical 3-block chromosome linkage crossover; 60% standard SHADE binomial crossover
        u_i = x_i.clone()
        if float(torch.rand((), generator=rng).item()) < 0.40:
            other_elites = [el for si_e, el in enumerate(elites_pool) if si_e != s_idx]
            use_migrant = (len(other_elites) > 0) and (float(torch.rand((), generator=rng).item()) < 0.15)
            if use_migrant:
                donor = pop[other_elites[int(torch.randint(0, len(other_elites), (), generator=rng).item())]]
                f_used[i] = -1.0  # inter-species block graft does not use differential step F
            else:
                donor = v_i
            b_keep = int(torch.randint(0, len(BLOCK_SLICES), (), generator=rng).item())
            for b_id, sl in enumerate(BLOCK_SLICES):
                if b_id == b_keep or float(torch.rand((), generator=rng).item()) < cr_i:
                    u_i[sl] = donor[sl]
        else:
            j_rand = int(torch.randint(0, dim, (), generator=rng).item())
            mask = torch.rand((dim,), generator=rng, dtype=torch.float32) < cr_i
            mask[j_rand] = True
            u_i = torch.where(mask, v_i, x_i)

        offspring[i] = u_i

    return offspring, f_used, cr_used


def update_shade_memory(
    *,
    mem_f: torch.Tensor,
    mem_cr: torch.Tensor,
    mem_ptr: int,
    succ_f: list[float],
    impr_f: list[float],
    succ_cr: list[float],
    impr_cr: list[float],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Update SHADE historical `(M_F, M_CR)` via weighted Lehmer mean over winning offspring."""
    if not succ_cr and not succ_f:
        return mem_f, mem_cr, mem_ptr

    mem_f_out = mem_f.clone()
    mem_cr_out = mem_cr.clone()
    h_sz = int(mem_f_out.numel())

    if succ_f:
        wf = np.asarray(impr_f, dtype=np.float32)
        wf_sum = float(wf.sum())
        wf_norm = (wf / wf_sum) if wf_sum > 1e-12 else np.full_like(wf, 1.0 / float(len(wf)))
        f_arr = np.asarray(succ_f, dtype=np.float32)
        m_f_new = float(np.sum(wf_norm * f_arr * f_arr) / max(1e-12, float(np.sum(wf_norm * f_arr))))
        mem_f_out[mem_ptr] = max(0.05, min(1.0, m_f_new))

    if succ_cr:
        wc = np.asarray(impr_cr, dtype=np.float32)
        wc_sum = float(wc.sum())
        wc_norm = (wc / wc_sum) if wc_sum > 1e-12 else np.full_like(wc, 1.0 / float(len(wc)))
        cr_arr = np.asarray(succ_cr, dtype=np.float32)
        if np.all(cr_arr == 0.0):
            mem_cr_out[mem_ptr] = -1.0
        else:
            m_cr_new = float(np.sum(wc_norm * cr_arr * cr_arr) / max(1e-12, float(np.sum(wc_norm * cr_arr))))
            mem_cr_out[mem_ptr] = max(0.0, min(1.0, m_cr_new))

    return mem_f_out, mem_cr_out, (mem_ptr + 1) % h_sz


def apply_shade_selection_step(
    *,
    pop: torch.Tensor,
    offspring: torch.Tensor,
    phenos: torch.Tensor,
    ema_scores: torch.Tensor,
    p_scores: torch.Tensor,
    o_scores: torch.Tensor,
    f_used: torch.Tensor,
    cr_used: torch.Tensor,
    archive: list[tuple[torch.Tensor, torch.Tensor]],
    mem_f: torch.Tensor,
    mem_cr: torch.Tensor,
    mem_ptr: int,
    compat_thresh: float,
    hof: list[tuple[float, torch.Tensor]],
    gen_idx: int,
    rng: torch.Generator,
    pheno_fn: Callable[[torch.Tensor], torch.Tensor] = genome_to_phenotype_vec,
) -> tuple[torch.Tensor, list[list[int]], float, list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor, int, list[tuple[float, torch.Tensor]]]:
    """Execute 1-on-1 paired survival with sentinel-safe EMA, unpoisoned archive, single-pass speciation, and dedup HOF."""
    n_pop, dim = int(pop.shape[0]), int(pop.shape[1])
    succ_f: list[float] = []
    impr_f: list[float] = []
    succ_cr: list[float] = []
    impr_cr: list[float] = []

    for i in range(n_pop):
        ps = float(p_scores[i].item())
        os_v = float(o_scores[i].item())
        prev_ema = float(ema_scores[i].item())
        if os_v >= ps and os_v > -1e5:
            if ps > -1e5:
                archive.append((pop[i].clone(), phenos[i].clone()))
            pop[i] = offspring[i].clone()
            ema_scores[i] = os_v if (ps <= -1e5 or prev_ema <= -1e5) else (0.5 * prev_ema + 0.5 * os_v)
            p_scores[i] = os_v
            if os_v > ps and ps > -1e5:
                gain = os_v - ps
                succ_cr.append(float(cr_used[i].item()))
                impr_cr.append(gain)
                if float(f_used[i].item()) > 0.0:
                    succ_f.append(float(f_used[i].item()))
                    impr_f.append(gain)
        else:
            if ps <= -1e5:
                ema_scores[i] = ps
            elif prev_ema <= -1e5:
                ema_scores[i] = ps
            else:
                ema_scores[i] = 0.7 * prev_ema + 0.3 * ps

    max_arch = 2 * n_pop
    if len(archive) > max_arch:
        keep_idx = torch.randperm(len(archive), generator=rng)[:max_arch].tolist()
        archive = [archive[k] for k in keep_idx]

    mem_f, mem_cr, mem_ptr = update_shade_memory(
        mem_f=mem_f, mem_cr=mem_cr, mem_ptr=mem_ptr,
        succ_f=succ_f, impr_f=impr_f, succ_cr=succ_cr, impr_cr=impr_cr,
    )

    # Periodic lethal-slot recycling BEFORE speciation (prevents double compat_thresh shift in one gen)
    if gen_idx % 8 == 0:
        elite_order = torch.argsort(ema_scores, descending=True).tolist()
        valid_elites = [idx for idx in elite_order if float(ema_scores[idx].item()) > -1e5]
        lethal_slots = [idx for idx in range(n_pop) if float(p_scores[idx].item()) <= -1e5]
        if valid_elites:
            for l_i, slot in enumerate(lethal_slots):
                src_e = pop[valid_elites[l_i % min(4, len(valid_elites))]]
                pop[slot] = src_e + 0.15 * torch.randn((dim,), generator=rng, dtype=torch.float32)
                ema_scores[slot] = -1e6

    new_phenos = pheno_fn(pop)
    species, compat_thresh = speciate_population(new_phenos, ema_scores, compat_thresh)

    # Deduplicated Hall-of-Fame update preserving top 12 distinct elites
    g_best = int(torch.argmax(p_scores).item())
    g_best_sc = float(p_scores[g_best].item())
    if g_best_sc > -1e5:
        cand_vec = pop[g_best].clone()
        merged_idx = -1
        for h_i, (_, h_vec) in enumerate(hof):
            if float(torch.norm(cand_vec - h_vec, p=2).item()) <= 1e-4:
                merged_idx = h_i
                break
        if merged_idx >= 0:
            if g_best_sc > hof[merged_idx][0]:
                hof[merged_idx] = (g_best_sc, cand_vec)
        else:
            hof.append((g_best_sc, cand_vec))
        hof.sort(key=lambda x: x[0], reverse=True)
        hof = hof[:12]

    return new_phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof


def train_speciated_shade_seed(
    *,
    world_tag: str,
    train_seed: int,
    evo_gens: int,
    n_pop: int,
    n_dev: int,
    n_mid: int,
    chunk_trials: int,
    max_d_ticks: int,
    era_len: int = DEFAULT_ERA_LEN,
    val_stream: Any,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run real living-population Speciated SHADE with dynamic isolated dev worlds and static `val_dev` selection."""
    center_init = make_decoupled_3d_init_center()
    rng = torch.Generator(device="cpu").manual_seed(31_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    # Gen 0 living population evaluated on fresh dynamic dev worlds
    pop = center_init[None, :] + 0.45 * torch.randn((n_pop, GENOME_DIM), generator=rng, dtype=torch.float32)
    pop[0].copy_(center_init)
    phenos = genome_to_phenotype_vec(pop)

    seeds_0 = dynamic_dev_seeds(train_seed, 0, n_dev)
    stream_0 = build_dynamic_dev_stream(world_tag, seeds_0, split="dev", era_len=era_len, device=device)
    b_seeds_0 = [6_000 + int(train_seed) * 100]
    scores = _eval_candidates_with_guard(
        cand_vecs=pop,
        birth_seeds_reps=b_seeds_0,
        stream_dev=stream_0,
        n_mid=n_mid,
        chunk_trials=chunk_trials,
        max_d_ticks=max_d_ticks,
        device=device,
    )
    ema_scores = scores.clone()

    compat_thresh = 1.20
    species, compat_thresh = speciate_population(phenos, ema_scores, compat_thresh)
    archive: list[tuple[torch.Tensor, torch.Tensor]] = []
    mem_f = torch.full((6,), 0.50, dtype=torch.float32)
    mem_cr = torch.full((6,), 0.70, dtype=torch.float32)
    mem_ptr = 0

    best_idx_0 = int(torch.argmax(scores).item())
    hof: list[tuple[float, torch.Tensor]] = [(float(scores[best_idx_0].item()), pop[best_idx_0].clone())]
    dev_trace: list[float] = [round(float(scores[best_idx_0].item()), 4)]
    species_counts: list[int] = [len(species)]
    gen_times: list[float] = []

    for gen_idx in range(1, int(evo_gens) + 1):
        tg0 = time.perf_counter()
        offspring, f_used, cr_used = generate_shade_offspring(
            pop=pop,
            phenos=phenos,
            scores=ema_scores,
            species=species,
            archive=archive,
            mem_f=mem_f,
            mem_cr=mem_cr,
            compat_thresh=compat_thresh,
            rng=rng,
        )

        # Fresh isolated dynamic dev worlds this generation: parents + offspring compete 1-on-1 identically!
        w_seeds_g = dynamic_dev_seeds(train_seed, gen_idx, n_dev)
        stream_g = build_dynamic_dev_stream(world_tag, w_seeds_g, split="dev", era_len=era_len, device=device)
        b_seeds_g = [6_000 + int(train_seed) * 100 + gen_idx * 17]
        joint_cands = torch.cat([pop, offspring], dim=0)
        joint_scores = _eval_candidates_with_guard(
            cand_vecs=joint_cands,
            birth_seeds_reps=b_seeds_g,
            stream_dev=stream_g,
            n_mid=n_mid,
            chunk_trials=chunk_trials,
            max_d_ticks=max_d_ticks,
            device=device,
        )
        p_scores = joint_scores[:n_pop]
        o_scores = joint_scores[n_pop:]

        phenos, species, compat_thresh, archive, mem_f, mem_cr, mem_ptr, hof = apply_shade_selection_step(
            pop=pop,
            offspring=offspring,
            phenos=phenos,
            ema_scores=ema_scores,
            p_scores=p_scores,
            o_scores=o_scores,
            f_used=f_used,
            cr_used=cr_used,
            archive=archive,
            mem_f=mem_f,
            mem_cr=mem_cr,
            mem_ptr=mem_ptr,
            compat_thresh=compat_thresh,
            hof=hof,
            gen_idx=gen_idx,
            rng=rng,
            pheno_fn=genome_to_phenotype_vec,
        )

        g_best_sc = float(p_scores.max().item())
        gen_times.append(time.perf_counter() - tg0)
        species_counts.append(len(species))
        if gen_idx % 10 == 0 or gen_idx == int(evo_gens):
            dev_trace.append(round(g_best_sc, 4))

    # Independent champion selection on disjoint static VAL_DEV_SEEDS (10_000..10_019)
    cand_pool: list[torch.Tensor] = [pop[sp[0]] for sp in species[:6] if float(ema_scores[sp[0]].item()) > -1e5]
    cand_pool.extend(g for _, g in hof[:6])
    if not cand_pool:
        cand_pool.append(pop[int(torch.argmax(p_scores).item())])
    # Deduplicate near-identical candidates
    unique_cands: list[torch.Tensor] = []
    for c in cand_pool:
        if all(float(torch.norm(c - u, p=2).item()) > 1e-4 for u in unique_cands):
            unique_cands.append(c)
    cand_stack = torch.stack(unique_cands, dim=0)
    val_b_seeds = [8_000 + int(train_seed) * 100 + r * 101 for r in range(2)]
    val_scores = _eval_candidates_with_guard(
        cand_vecs=cand_stack,
        birth_seeds_reps=val_b_seeds,
        stream_dev=val_stream,
        n_mid=n_mid,
        chunk_trials=chunk_trials,
        max_d_ticks=max_d_ticks,
        device=device,
    )
    win_idx = int(torch.argmax(val_scores).item())
    selected = cand_stack[win_idx].detach().cpu()
    dec_sel = decode_decoupled_3d_genome(selected)
    t_end = time.perf_counter()

    return selected, {
        "train_sec": round(t_end - t_start, 2),
        "mean_sec_per_gen": round(float(np.mean(gen_times)) if gen_times else 0.0, 2),
        "init_best_dyn_dev": round(float(scores[best_idx_0].item()), 5),
        "final_val_dev_score": round(float(val_scores[win_idx].item()), 5),
        "n_val_candidates": len(unique_cands),
        "selected_d_ticks": int(dec_sel["d_ticks"].item()),
        "species_count_range": [int(min(species_counts)), int(max(species_counts))],
        "archive_size": len(archive),
        "final_mem_F": [round(float(x), 4) for x in mem_f.tolist()],
        "final_mem_CR": [round(float(x), 4) for x in mem_cr.tolist()],
        "dyn_dev_trace": dev_trace,
    }


def _evaluate_genome_on_eval(
    *,
    world_tag: str,
    genome: torch.Tensor,
    train_seed: int,
    n_mid: int,
    chunk_trials: int,
    n_reps: int,
    registry: _RFStreamRegistry,
    device: torch.device,
    era_len: int = DEFAULT_ERA_LEN,
    eval_stream_cache: dict[tuple[str, float, int], Any] | None = None,
    plastic: bool = True,
    reward_offset: float = 0.0,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    collect_diagnostics: bool = False,
    random_rewire_seed: int | None = None,
) -> tuple[list[dict[str, float]], torch.Tensor, dict[str, float] | None]:
    cache_key = (str(world_tag), float(reward_offset), int(era_len))
    if eval_stream_cache is not None and cache_key in eval_stream_cache:
        stream_eval = eval_stream_cache[cache_key]
    elif int(era_len) == 1200 and world_tag in ("mirror_s_long", "mirror_b4"):
        stream_eval = registry.get(world_tag, "eval", reward_offset=reward_offset)
        if eval_stream_cache is not None:
            eval_stream_cache[cache_key] = stream_eval
    else:
        stream_eval = build_dynamic_dev_stream(
            world_tag,
            EVAL_WORLD_SEEDS,
            split="eval",
            reward_offset=reward_offset,
            era_len=int(era_len),
            device=device,
        )
        if eval_stream_cache is not None:
            eval_stream_cache[cache_key] = stream_eval
    n_eval = int(stream_eval.b_unit)
    b_eval = n_eval * n_reps
    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_eval, GENOME_DIM).contiguous()
    b_seeds = [100_000 + int(train_seed) * 10_000 + r * 1_000 + w_idx for r in range(n_reps) for w_idx in range(n_eval)]

    override = None
    if random_rewire_seed is not None:
        rw_gen = torch.Generator(device="cpu").manual_seed(int(random_rewire_seed))
        pp = torch.randperm(stream_eval.port_dim, generator=rw_gen).to(device)
        ap = torch.randperm(stream_eval.action_dim, generator=rw_gen).to(device)
        inv_ap = torch.argsort(ap)
        obs_rw = stream_eval.obs_unit[:, :, pp].contiguous()
        tgt_rw = inv_ap[stream_eval.target_unit].contiguous()
        override = (obs_rw, tgt_rw, stream_eval.ready_unit)

    res = _rollout_decoupled(
        raw_genomes=g_batch,
        stream=stream_eval,
        n_tile=n_reps,
        birth_seeds=b_seeds,
        n_mid=n_mid,
        chunk_trials=chunk_trials,
        device=device,
        plastic=plastic,
        omit_sensory=omit_sensory,
        shuffled_rewards=shuffled_rewards,
        record_metrics=True,
        collect_diagnostics=collect_diagnostics,
        override_obs_tgt=override,
    )
    rows = res["per_world_metrics"]
    per_world: list[dict[str, float]] = []
    for wi in range(n_eval):
        rep_rows = [rows[r * n_eval + wi] for r in range(n_reps)]
        per_world.append({m: float(np.mean([float(rr[m]) for rr in rep_rows])) for m in PROBE_METRICS})
    return per_world, res["rewards_tensor"], res.get("diagnostics")


def run_preflight(
    device: torch.device,
    *,
    n_mid: int = DEFAULT_N_MID_CFG,
    n_pop: int = DEFAULT_NPOP,
    n_dev: int = DEFAULT_NDEV,
    evo_gens: int = DEFAULT_EVO_GENS,
    era_len: int = DEFAULT_ERA_LEN,
    chunk_trials: int = DEFAULT_CHUNK_TRIALS,
    max_d_ticks: int = DEFAULT_MAX_D_TICKS,
) -> dict[str, Any]:
    """Verify kernel 0B spill, 18D bijection, CUDA/PyTorch parity with mixed signed knobs, dual_perm == 0.0, omit_sensory ~ 0.25, and 2-gen SHADE smoke."""
    here = Path(__file__).resolve()
    assert_zero_banned_tokens(str(here), is_path=True)
    assert_zero_banned_tokens(str(here.with_name("laminar_fluid_kernel.py")), is_path=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    n_tis_cfg = int(n_mid) + 4
    print(
        f"=== PREFLIGHT: 18D Asymmetric 3D Laminar + Speciated SHADE + Dynamic Dev (N_mid={n_mid}, N_pop={n_pop}, n_dev={n_dev}, era_len={era_len}, T={3*era_len}) ===",
        flush=True,
    )

    # 1. Kernel 0B spill verification across all 4 variants
    attrs: dict[str, dict[str, int]] = {}
    for tag, pl_k, dg_k in (
        ("3D_Laminar_Pl_Fast", True, False),
        ("3D_Laminar_Pl_Diag", True, True),
        ("3D_Laminar_NP_Fast", False, False),
        ("3D_Laminar_NP_Diag", False, True),
    ):
        k_at = query_laminar_kernel_attrs(device, plastic=pl_k, collect_diag=dg_k, n_tis=n_tis_cfg)
        assert k_at["local_spill_bytes"] == 0, f"Spill detected in {tag}: {k_at}"
        attrs[tag] = k_at
        print(
            f"  kernel {tag:<19s}: regs={k_at['num_regs']:2d}, shm={k_at['shared_bytes']:5d}B, "
            f"dyn={k_at['dyn_shared_bytes']:5d}B, bt={k_at['block_threads']}, spill=0B",
            flush=True,
        )

    # 2. Decoding bijection exact verification
    rng = torch.Generator(device="cpu").manual_seed(20261205)
    c0 = make_decoupled_3d_init_center()
    rand_g = c0[None, :] + 1.2 * torch.randn((32, GENOME_DIM), generator=rng, dtype=torch.float32)
    dec_r = decode_decoupled_3d_genome(rand_g)
    d_f = dec_r["d_ticks"].to(torch.float32)
    err_w0 = float((dec_r["w_scale"] * torch.tanh(dec_r["z_init_std"]) - dec_r["sigma_w0"]).abs().max().item())
    err_lr = float((dec_r["eta_w"] * dec_r["w_scale"] - dec_r["lr_abs"]).abs().max().item())
    err_th = float((d_f * dec_r["eta_th"] - dec_r["eta_th_trial"]).abs().max().item())
    lth_err = float(((1.0 - dec_r["lam_th"]).pow(d_f) - (1.0 - dec_r["lam_th_trial"].clamp(1e-6, 1.0 - 1e-6))).abs().max().item())
    lc_err = float(((1.0 - dec_r["lam_c"]).pow(d_f) - (1.0 - dec_r["lam_c_trial"].clamp(1e-6, 1.0 - 1e-6))).abs().max().item())
    le_err = float(((1.0 - dec_r["lam_e"]).pow(d_f) - (1.0 - dec_r["lam_e_trial"].clamp(1e-6, 1.0 - 1e-6))).abs().max().item())
    err_cfp = float((dec_r["c_f_pos"] / dec_r["nu"] - dec_r["c_f_pos_ss"]).abs().max().item())
    err_cfn = float((dec_r["c_f_neg"] / dec_r["nu"] - dec_r["c_f_neg_ss"]).abs().max().item())
    bio_max = max(err_w0, err_lr, err_th, lth_err, lc_err, le_err, err_cfp, err_cfn)
    assert bio_max <= 1e-5, (
        f"Decoding bijection error: w0={err_w0}, lr={err_lr}, th={err_th}, lth={lth_err}, lc={lc_err}, le={le_err}, cfp={err_cfp}, cfn={err_cfn}"
    )
    print(f"  bijection exactness: max_err={bio_max:.2e} PASS", flush=True)

    # 3. Seed disjointness check across dynamic dev, VAL_DEV, and EVAL
    dyn0 = dynamic_dev_seeds(0, 0, n_dev)
    dyn1 = dynamic_dev_seeds(1, evo_gens, n_dev)
    assert set(dyn0).isdisjoint(VAL_DEV_SEEDS) and set(dyn0).isdisjoint(EVAL_WORLD_SEEDS)
    assert set(dyn1).isdisjoint(VAL_DEV_SEEDS) and set(dyn1).isdisjoint(EVAL_WORLD_SEEDS)
    assert set(VAL_DEV_SEEDS).isdisjoint(EVAL_WORLD_SEEDS)

    reg = _RFStreamRegistry(device)
    s_b4_dyn = build_dynamic_dev_stream("mirror_b4", dyn0, split="dev", device=device)
    s_b4_eval = reg.get("mirror_b4", "eval", reward_offset=0.0)

    # 4. PyTorch vs CUDA parity with heterogeneous evolved D & mixed (+ / - / 0) drive, beta_neg, mu_visc, c_alpha
    k_par = 16
    b_par = min(4, n_dev)
    obs_par = s_b4_dyn.obs_unit[:k_par, :b_par].contiguous()
    tgt_par = s_b4_dyn.target_unit[:k_par, :b_par].contiguous()
    rdy_par = s_b4_dyn.ready_unit[:k_par, :b_par].contiguous()
    noise_p = torch.randn((b_par, GENOME_DIM), generator=rng, dtype=torch.float32)
    raw_p = c0[None, :] + 0.25 * noise_p
    raw_p[:, 0] += 0.45 * noise_p[:, 0]
    bneg_mix = torch.tensor([1.0, 0.0, 2.2, -0.5], dtype=torch.float32)[:b_par]
    mu_mix = torch.tensor([0.05, 0.50, 0.95, 0.30], dtype=torch.float32)[:b_par]
    pos_mix = torch.tensor([1.8, -1.5, 0.0, 2.2], dtype=torch.float32)[:b_par]
    neg_mix = torch.tensor([0.0, -1.2, 1.4, -0.8], dtype=torch.float32)[:b_par]
    calp_mix = torch.tensor([0.8, 0.0, -0.9, 1.4], dtype=torch.float32)[:b_par]
    raw_p[:, 11] = bneg_mix
    raw_p[:, 14] = torch.tensor([_logit(float(x)) for x in mu_mix.tolist()], dtype=torch.float32)
    raw_p[:, 15] = pos_mix
    raw_p[:, 16] = neg_mix
    raw_p[:, 17] = calp_mix
    b_seeds_p = [101 + i for i in range(b_par)]

    sb_cu, pb_cu = init_decoupled_3d_batch(
        raw_genomes=raw_p, birth_seeds=b_seeds_p, port_dim=s_b4_dyn.port_dim,
        n_mid=n_mid, action_dim=s_b4_dyn.action_dim, device=device,
    )
    sb_pt, pb_pt = init_decoupled_3d_batch(
        raw_genomes=raw_p, birth_seeds=b_seeds_p, port_dim=s_b4_dyn.port_dim,
        n_mid=n_mid, action_dim=s_b4_dyn.action_dim, device=device,
    )
    assert int(pb_cu["s_to_m_shortcuts"]) == 0
    rr_cu = torch.zeros((k_par, b_par), dtype=torch.float32, device=device)
    rh_cu = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    rr_pt = torch.zeros_like(rr_cu)
    rh_pt = torch.zeros_like(rh_cu)
    da_cu = torch.zeros((b_par, 2), dtype=torch.float32, device=device)
    da_pt = torch.zeros_like(da_cu)
    dw_cu = sb_cu["W_T"].abs().amax(dim=(1, 2)).contiguous()
    dw_pt = dw_cu.clone()

    laminar_fluid_rollout(
        b_size=b_par, k_start=0, k_end=k_par, n_ticks_per_trial=None,
        plastic=True, omit_sensory=False,
        r_hit=s_b4_dyn.r_hit, r_miss=s_b4_dyn.r_miss, r_off=s_b4_dyn.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, shuffled_rewards=None,
        state_bufs=sb_cu, param_bufs=pb_cu, rec_rew=rr_cu, rec_ht=rh_cu,
        diag_acc=da_cu, diag_max_w=dw_cu, chunk_trials=8,
    )
    rollout_laminar_pytorch(
        b_size=b_par, k_start=0, k_end=k_par, n_ticks_per_trial=None,
        plastic=True, omit_sensory=False,
        r_hit=s_b4_dyn.r_hit, r_miss=s_b4_dyn.r_miss, r_off=s_b4_dyn.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, shuffled_rewards=None,
        state_bufs=sb_pt, param_bufs=pb_pt, rec_rew=rr_pt, rec_ht=rh_pt,
        diag_acc=da_pt, diag_max_w=dw_pt,
    )
    p_hit = int((rh_cu ^ rh_pt).sum().item())
    p_w = float((sb_cu["W_T"] - sb_pt["W_T"]).abs().max().item())
    p_vel = max(float((sb_cu[vk] - sb_pt[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
    p_da = float((da_cu - da_pt).abs().max().item())
    p_dw = float((dw_cu - dw_pt).abs().max().item())
    assert p_hit == 0 and p_w <= 1e-4 and p_vel <= 1e-4 and p_da <= 1e-4 and p_dw <= 1e-4, (
        f"Parity fail: hit={p_hit}, w={p_w}, vel={p_vel}, da={p_da}, dw={p_dw}"
    )
    print(
        f"  parity 3D_Laminar (D={pb_cu['d_ticks'].tolist()}, signed c_f=+/-/0): "
        f"hit_diff={p_hit}, w_diff={p_w:.2e}, vel_diff={p_vel:.2e}, diag_acc={p_da:.2e}, max_w={p_dw:.2e} PASS",
        flush=True,
    )

    # 5. Simultaneous dual (S+M) permutation equivariance == 0.0
    pp = torch.randperm(s_b4_dyn.port_dim, generator=rng).to(device)
    ap = torch.randperm(s_b4_dyn.action_dim, generator=rng).to(device)
    inv_ap = torch.argsort(ap)
    sb_a, pb_a = init_decoupled_3d_batch(
        raw_genomes=raw_p, birth_seeds=b_seeds_p, port_dim=s_b4_dyn.port_dim,
        n_mid=n_mid, action_dim=s_b4_dyn.action_dim, device=device,
    )
    sb_b, pb_b = permute_laminar_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)
    rh_a = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
    rh_b = torch.zeros_like(rh_a)
    laminar_fluid_rollout(
        b_size=b_par, k_start=0, k_end=k_par, n_ticks_per_trial=None, plastic=True, omit_sensory=False,
        r_hit=s_b4_dyn.r_hit, r_miss=s_b4_dyn.r_miss, r_off=s_b4_dyn.r_off,
        obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, shuffled_rewards=None,
        state_bufs=sb_a, param_bufs=pb_a, rec_ht=rh_a, chunk_trials=16,
    )
    laminar_fluid_rollout(
        b_size=b_par, k_start=0, k_end=k_par, n_ticks_per_trial=None, plastic=True, omit_sensory=False,
        r_hit=s_b4_dyn.r_hit, r_miss=s_b4_dyn.r_miss, r_off=s_b4_dyn.r_off,
        obs_unit=obs_par[:, :, pp].contiguous(), tgt_unit=inv_ap[tgt_par].contiguous(), rdy_unit=rdy_par,
        shuffled_rewards=None, state_bufs=sb_b, param_bufs=pb_b, rec_ht=rh_b, chunk_trials=16,
    )
    tis_p = torch.cat([torch.arange(n_mid, dtype=torch.long, device=device), n_mid + ap], dim=0)
    dp_hit = int((rh_a ^ rh_b).sum().item())
    dp_w = float((sb_a["W_T"][:, :, tis_p] - sb_b["W_T"]).abs().max().item())
    dp_vel = max(float((sb_a[vk][:, tis_p] - sb_b[vk]).abs().max().item()) for vk in ("vel_x", "vel_y", "vel_z"))
    assert dp_hit == 0 and dp_w == 0.0 and dp_vel == 0.0, f"Dual perm non-zero: hit={dp_hit}, w={dp_w}, vel={dp_vel}"
    print(f"  dual_perm equivariance: hit_diff={dp_hit}, w_diff={dp_w:.2e}, vel_diff={dp_vel:.2e} PASS", flush=True)

    # 6. omit_sensory chance check on mirror_b4 EVAL (b=20)
    b_ev = int(s_b4_eval.b_unit)
    g0_ev = c0[None, :].expand(b_ev, GENOME_DIM).to(device)
    res_om = _rollout_decoupled(
        raw_genomes=g0_ev, stream=s_b4_eval, n_tile=1,
        birth_seeds=[50 + i for i in range(b_ev)],
        n_mid=n_mid, chunk_trials=chunk_trials, device=device, omit_sensory=True, record_metrics=True,
    )
    omit_acc = float(np.mean([r["commit_acc"] for r in res_om["per_world_metrics"]]))
    assert abs(omit_acc - 0.25) <= 0.03, f"omit_sensory drift: {omit_acc}"
    print(f"  omit_sensory check: {omit_acc:.4f} (expected ~0.25) PASS", flush=True)

    # 7. Real 2-gen Speciated SHADE + dynamic world smoke benchmark on mirror_b4
    val_smoke = build_dynamic_dev_stream("mirror_b4", VAL_DEV_SEEDS[:8], split="dev", era_len=era_len, device=device)
    torch.cuda.synchronize(device)
    t_s0 = time.perf_counter()
    _, smoke_log = train_speciated_shade_seed(
        world_tag="mirror_b4",
        train_seed=0,
        evo_gens=2,
        n_pop=n_pop,
        n_dev=n_dev,
        n_mid=n_mid,
        chunk_trials=chunk_trials,
        max_d_ticks=max_d_ticks,
        era_len=era_len,
        val_stream=val_smoke,
        device=device,
    )
    torch.cuda.synchronize(device)
    smoke_wall = time.perf_counter() - t_s0
    s_per_gen = float(smoke_log["mean_sec_per_gen"])
    est_1w_min = (s_per_gen * float(evo_gens + 3) * 2.0 + 45.0) / 60.0
    print(
        f"  SHADE smoke (2 gens, B={2*n_pop*n_dev}, T={3*era_len}): {s_per_gen:.2f} s/gen | "
        f"species={smoke_log['species_count_range']} arch={smoke_log['archive_size']} "
        f"| Est 1-world x 2-seed x {evo_gens}-gen: {est_1w_min:.2f} min",
        flush=True,
    )

    return {
        "zero_banned_hits": True,
        "kernel_attrs": attrs,
        "bijection_max_err": round(bio_max, 9),
        "parity": {
            "hit_diff": p_hit,
            "w_diff": round(p_w, 8),
            "vel_diff": round(p_vel, 8),
            "diag_acc_diff": round(p_da, 8),
            "diag_max_w_diff": round(p_dw, 8),
        },
        "dual_perm_max_diff": {"w_diff": dp_w, "vel_diff": dp_vel},
        "omit_sensory_acc": round(omit_acc, 4),
        "era_len": int(era_len),
        "shade_smoke_sec_per_gen": s_per_gen,
        "shade_smoke_species_range": smoke_log["species_count_range"],
        "est_1world_2seed_min": round(est_1w_min, 2),
        "smoke_total_sec": round(smoke_wall, 2),
    }


def run_world_study(
    *,
    world_tag: str,
    device: torch.device,
    registry: _RFStreamRegistry,
    ckpt_state: dict[str, Any],
    ckpt_save_fn: Callable[[], None],
    train_seeds: tuple[int, ...],
    evo_gens: int,
    n_pop: int,
    n_dev: int,
    n_mid: int,
    chunk_trials: int,
    max_d_ticks: int,
    n_eval_reps: int,
    era_len: int = DEFAULT_ERA_LEN,
) -> dict[str, Any]:
    report_key = f"report::{world_tag}::e{int(era_len)}::18d"
    if report_key in ckpt_state:
        print(f"\nLoaded cached report for {world_tag} (era_len={era_len}, 18D).", flush=True)
        return ckpt_state[report_key]

    t_w0 = time.perf_counter()
    val_stream = build_dynamic_dev_stream(world_tag, VAL_DEV_SEEDS, split="dev", era_len=era_len, device=device)
    eval_stream_cache: dict[tuple[str, float, int], Any] = {}
    stream_eval = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=era_len, device=device)
    eval_stream_cache[(world_tag, 0.0, int(era_len))] = stream_eval
    n_eval = int(stream_eval.b_unit)

    print(
        f"\n=== Phase 1 ({world_tag}): 18D 3D Laminar + Speciated SHADE + Dynamic Dev (gens={evo_gens}, era_len={era_len}, T={3*era_len}, N_pop={n_pop}, n_dev={n_dev}, N_mid={n_mid}) ===",
        flush=True,
    )
    genomes_by_seed: dict[int, torch.Tensor] = {}
    train_logs: dict[str, Any] = {}
    for s in train_seeds:
        ck_key = f"train::{world_tag}::e{int(era_len)}::18d::3D_Laminar_SHADE::s{s}"
        if ck_key in ckpt_state:
            g_vec = ckpt_state[ck_key]["genome"].clone()
            tlog = ckpt_state[ck_key]["tlog"]
            src_tag = "ckpt"
        else:
            g_vec, tlog = train_speciated_shade_seed(
                world_tag=world_tag,
                train_seed=s,
                evo_gens=evo_gens,
                n_pop=n_pop,
                n_dev=n_dev,
                n_mid=n_mid,
                chunk_trials=chunk_trials,
                max_d_ticks=max_d_ticks,
                era_len=era_len,
                val_stream=val_stream,
                device=device,
            )
            ckpt_state[ck_key] = {"genome": g_vec.detach().cpu(), "tlog": tlog}
            ckpt_save_fn()
            src_tag = f"{tlog['train_sec']:.1f}s"
        genomes_by_seed[s] = g_vec
        train_logs[str(s)] = tlog
        print(
            f"  [{world_tag}] seed={s} D={tlog['selected_d_ticks']:2d} ({src_tag}, species={tlog['species_count_range']}) "
            f"val_dev={tlog['final_val_dev_score']:+.4f} dyn_trace={tlog['dyn_dev_trace']}",
            flush=True,
        )

    print(
        f"\n=== Phase 2 ({world_tag}): Blind 20-World EVAL (5201..5220, era_len={era_len}, T={3*era_len}, reps={n_eval_reps}) & Diagnostics ===",
        flush=True,
    )
    eval_world_metrics: dict[int, list[dict[str, float]]] = {}
    eval_seed_means: dict[int, dict[str, float]] = {}
    eval_rewards: dict[int, torch.Tensor] = {}
    seed_diags: list[dict[str, float]] = []

    for s in train_seeds:
        per_w, rew_t, diag = _evaluate_genome_on_eval(
            world_tag=world_tag,
            genome=genomes_by_seed[s],
            train_seed=s,
            n_mid=n_mid,
            chunk_trials=chunk_trials,
            n_reps=n_eval_reps,
            registry=registry,
            device=device,
            era_len=era_len,
            eval_stream_cache=eval_stream_cache,
            collect_diagnostics=True,
        )
        assert diag is not None
        seed_diags.append(diag)
        eval_rewards[s] = rew_t
        eval_world_metrics[s] = per_w
        eval_seed_means[s] = {
            m: round(float(np.mean([float(r[m]) for r in per_w if math.isfinite(float(r[m]))])), 5)
            for m in PROBE_METRICS
        }

    diag_keys = list(seed_diags[0].keys())
    diag_avg = {k: round(float(np.mean([d[k] for d in seed_diags])), 6) for k in diag_keys}
    eval_agg = {
        m: [float(np.mean([float(eval_world_metrics[s][wi][m]) for s in train_seeds])) for wi in range(n_eval)]
        for m in PROBE_METRICS
    }
    eval_summary_ci95 = {m: _summarize_vector(eval_agg[m]) for m in PROBE_METRICS}
    seed_stats = {
        m: {
            "per_seed": [round(float(eval_seed_means[s][m]), 5) for s in train_seeds],
            "mean": round(float(np.mean([eval_seed_means[s][m] for s in train_seeds])), 5),
            "std": round(
                float(np.std([eval_seed_means[s][m] for s in train_seeds], ddof=1)) if len(train_seeds) > 1 else 0.0, 5
            ),
        }
        for m in SEED_SUMMARY_METRICS
    }

    decoded_rows = []
    for s, g_cpu in sorted(genomes_by_seed.items()):
        dec = decode_decoupled_3d_genome(g_cpu)
        row: dict[str, Any] = {
            "seed": int(s),
            "overall_return": eval_seed_means[s]["overall_return"],
            "commit_acc": eval_seed_means[s]["commit_acc"],
            "era0_late_acc": eval_seed_means[s]["era0_late_acc"],
            "era1_late_acc": eval_seed_means[s]["era1_late_acc"],
            "post_switch_acc": eval_seed_means[s]["post_switch_acc"],
            "rev4": eval_seed_means[s]["revisit_first4_acc"],
            "rev8": eval_seed_means[s]["revisit_first8_acc"],
        }
        for pname, pval in dec.items():
            if pname == "d_ticks_raw":
                continue
            row[pname] = int(pval.item()) if pname == "d_ticks" else round(float(pval.item()), 5)
        decoded_rows.append(row)

    print(
        f"  [EVAL {world_tag}] 3D_Laminar_SHADE: ret={eval_summary_ci95['overall_return']['mean']:+.4f} "
        f"acc={eval_summary_ci95['commit_acc']['mean']:.4f} e0={eval_summary_ci95['era0_late_acc']['mean']:.4f} "
        f"e1={eval_summary_ci95['era1_late_acc']['mean']:.4f} rev4={eval_summary_ci95['revisit_first4_acc']['mean']:.4f}",
        flush=True,
    )

    print(f"\n=== Phase 3 ({world_tag}): Causal Controls ===", flush=True)
    ctrl_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("no_plasticity", "intact_minus_ctrl", {"plastic": False}),
        ("shuffled_reward", "intact_minus_ctrl", {"use_shuf": True}),
        ("omit_sensory", "intact_minus_ctrl", {"omit_sensory": True}),
        ("tax_neg005", "ctrl_minus_intact", {"reward_offset": -0.05}),
        ("random_rewire", "ctrl_minus_intact", {"rewire_seed": 9991}),
    ]
    causal_controls: dict[str, Any] = {}
    for ctrl_name, diff_dir, ckw in ctrl_specs:
        per_seed_rows: list[list[dict[str, float]]] = []
        for s in train_seeds:
            shuf_r = None
            if ckw.get("use_shuf", False):
                perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + int(s))
                t_perm = torch.randperm(stream_eval.total_ticks, generator=perm_gen).to(device)
                shuf_r = eval_rewards[s][t_perm].contiguous()
            rows_c, _, _ = _evaluate_genome_on_eval(
                world_tag=world_tag,
                genome=genomes_by_seed[s],
                train_seed=s,
                n_mid=n_mid,
                chunk_trials=chunk_trials,
                n_reps=n_eval_reps,
                registry=registry,
                device=device,
                era_len=era_len,
                eval_stream_cache=eval_stream_cache,
                plastic=bool(ckw.get("plastic", True)),
                reward_offset=float(ckw.get("reward_offset", 0.0)),
                shuffled_rewards=shuf_r,
                omit_sensory=bool(ckw.get("omit_sensory", False)),
                random_rewire_seed=ckw.get("rewire_seed"),
            )
            per_seed_rows.append(rows_c)

        ctrl_agg = {
            m: [float(np.mean([float(per_seed_rows[si][wi][m]) for si in range(len(train_seeds))])) for wi in range(n_eval)]
            for m in KEY_CONTROL_METRICS
        }
        if ctrl_name == "tax_neg005":
            ctrl_agg["adj_overall_return"] = [v + 0.05 for v in ctrl_agg["overall_return"]]
        causal_controls[ctrl_name] = {
            "ci95": {m: _summarize_vector(vals) for m, vals in ctrl_agg.items()},
            "paired_diff_vs_intact": {
                m: (
                    _paired_comparison(eval_agg[m], ctrl_agg[m])
                    if diff_dir == "intact_minus_ctrl"
                    else _paired_comparison(
                        ctrl_agg["adj_overall_return"] if (ctrl_name == "tax_neg005" and m == "overall_return") else ctrl_agg[m],
                        eval_agg[m],
                    )
                )
                for m in KEY_CONTROL_METRICS
            },
        }

    canonical_eval_1200_ci95 = None
    canonical_eval_1200_seed_means = None
    if int(era_len) != 1200:
        canon_world_metrics: dict[int, list[dict[str, float]]] = {}
        canon_seed_means: dict[int, dict[str, float]] = {}
        for s in train_seeds:
            per_w_c, _, _ = _evaluate_genome_on_eval(
                world_tag=world_tag,
                genome=genomes_by_seed[s],
                train_seed=s,
                n_mid=n_mid,
                chunk_trials=chunk_trials,
                n_reps=n_eval_reps,
                registry=registry,
                device=device,
                era_len=1200,
                eval_stream_cache=eval_stream_cache,
                collect_diagnostics=False,
            )
            canon_world_metrics[s] = per_w_c
            canon_seed_means[s] = {
                m: round(float(np.mean([float(r[m]) for r in per_w_c if math.isfinite(float(r[m]))])), 5)
                for m in PROBE_METRICS
            }
        canon_agg = {
            m: [float(np.mean([float(canon_world_metrics[s][wi][m]) for s in train_seeds])) for wi in range(n_eval)]
            for m in PROBE_METRICS
        }
        canonical_eval_1200_ci95 = {m: _summarize_vector(canon_agg[m]) for m in PROBE_METRICS}
        canonical_eval_1200_seed_means = {str(s): canon_seed_means[s] for s in train_seeds}
        print(
            f"  [EVAL-1200 {world_tag}] 3D_Laminar_SHADE: ret={canonical_eval_1200_ci95['overall_return']['mean']:+.4f} "
            f"acc={canonical_eval_1200_ci95['commit_acc']['mean']:.4f} e0={canonical_eval_1200_ci95['era0_late_acc']['mean']:.4f} "
            f"e1={canonical_eval_1200_ci95['era1_late_acc']['mean']:.4f} rev4={canonical_eval_1200_ci95['revisit_first4_acc']['mean']:.4f}",
            flush=True,
        )

    report = {
        "world_tag": world_tag,
        "era_len": int(era_len),
        "total_trials": 3 * int(era_len),
        "world_wall_sec": round(time.perf_counter() - t_w0, 2),
        "train_logs": train_logs,
        "eval_summary_ci95": eval_summary_ci95,
        "seed_stats": seed_stats,
        "baseline_diagnostics": diag_avg,
        "decoded_genomes": decoded_rows,
        "causal_controls": causal_controls,
        "eval_seed_means": {str(s): eval_seed_means[s] for s in train_seeds},
        "canonical_eval_1200_ci95": canonical_eval_1200_ci95,
        "canonical_eval_1200_seed_means": canonical_eval_1200_seed_means,
    }
    ckpt_state[report_key] = report
    ckpt_save_fn()
    return report


def _decoded_row_from_genome(
    genome_cpu: torch.Tensor, *, train_seed: int, seed_mean: dict[str, float]
) -> dict[str, Any]:
    dec = decode_decoupled_3d_genome(genome_cpu)
    row: dict[str, Any] = {
        "seed": int(train_seed),
        "overall_return": float(seed_mean["overall_return"]),
        "commit_acc": float(seed_mean["commit_acc"]),
        "era0_late_acc": float(seed_mean["era0_late_acc"]),
        "era1_late_acc": float(seed_mean["era1_late_acc"]),
        "post_switch_acc": float(seed_mean["post_switch_acc"]),
        "rev4": float(seed_mean["revisit_first4_acc"]),
        "rev8": float(seed_mean["revisit_first8_acc"]),
    }
    for pname, pval in dec.items():
        if pname == "d_ticks_raw":
            continue
        row[pname] = int(pval.item()) if pname == "d_ticks" else round(float(pval.item()), 5)
    return row


def run_single_seed_job(
    *,
    world_tag: str,
    train_seed: int,
    evo_gens: int = DEFAULT_EVO_GENS,
    era_len: int = DEFAULT_ERA_LEN,
    n_pop: int = DEFAULT_NPOP,
    n_dev: int = DEFAULT_NDEV,
    n_mid: int = DEFAULT_N_MID_CFG,
    chunk_trials: int = DEFAULT_CHUNK_TRIALS,
    max_d_ticks: int = DEFAULT_MAX_D_TICKS,
    n_eval_reps: int = DEFAULT_EVAL_REPS,
    device: str = "cuda",
) -> dict[str, Any]:
    """Execute one independent `(world_tag, train_seed)` 18D evolution + blind EVAL + controls job on a worker GPU."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available on worker")
    worker_gpu = str(torch.cuda.get_device_name(dev)) if dev.type == "cuda" else "cpu"

    t_job0 = time.perf_counter()
    registry = _RFStreamRegistry(dev)
    val_stream = build_dynamic_dev_stream(world_tag, VAL_DEV_SEEDS, split="dev", era_len=int(era_len), device=dev)
    eval_stream_cache: dict[tuple[str, float, int], Any] = {}
    stream_eval = build_dynamic_dev_stream(world_tag, EVAL_WORLD_SEEDS, split="eval", era_len=int(era_len), device=dev)
    eval_stream_cache[(world_tag, 0.0, int(era_len))] = stream_eval

    g_vec, tlog = train_speciated_shade_seed(
        world_tag=world_tag,
        train_seed=int(train_seed),
        evo_gens=int(evo_gens),
        n_pop=int(n_pop),
        n_dev=int(n_dev),
        n_mid=int(n_mid),
        chunk_trials=int(chunk_trials),
        max_d_ticks=int(max_d_ticks),
        era_len=int(era_len),
        val_stream=val_stream,
        device=dev,
    )

    per_w, rew_t, diag = _evaluate_genome_on_eval(
        world_tag=world_tag,
        genome=g_vec,
        train_seed=int(train_seed),
        n_mid=int(n_mid),
        chunk_trials=int(chunk_trials),
        n_reps=int(n_eval_reps),
        registry=registry,
        device=dev,
        era_len=int(era_len),
        eval_stream_cache=eval_stream_cache,
        collect_diagnostics=True,
    )
    assert diag is not None
    eval_seed_mean = {
        m: round(float(np.mean([float(r[m]) for r in per_w if math.isfinite(float(r[m]))])), 5)
        for m in PROBE_METRICS
    }
    decoded_row = _decoded_row_from_genome(g_vec.detach().cpu(), train_seed=int(train_seed), seed_mean=eval_seed_mean)

    ctrl_specs: list[tuple[str, dict[str, Any]]] = [
        ("no_plasticity", {"plastic": False}),
        ("shuffled_reward", {"use_shuf": True}),
        ("omit_sensory", {"omit_sensory": True}),
        ("tax_neg005", {"reward_offset": -0.05}),
        ("random_rewire", {"rewire_seed": 9991}),
    ]
    controls_per_world: dict[str, list[dict[str, float]]] = {}
    for ctrl_name, ckw in ctrl_specs:
        shuf_r = None
        if ckw.get("use_shuf", False):
            perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + int(train_seed))
            t_perm = torch.randperm(stream_eval.total_ticks, generator=perm_gen).to(dev)
            shuf_r = rew_t[t_perm].contiguous()
        rows_c, _, _ = _evaluate_genome_on_eval(
            world_tag=world_tag,
            genome=g_vec,
            train_seed=int(train_seed),
            n_mid=int(n_mid),
            chunk_trials=int(chunk_trials),
            n_reps=int(n_eval_reps),
            registry=registry,
            device=dev,
            era_len=int(era_len),
            eval_stream_cache=eval_stream_cache,
            plastic=bool(ckw.get("plastic", True)),
            reward_offset=float(ckw.get("reward_offset", 0.0)),
            shuffled_rewards=shuf_r,
            omit_sensory=bool(ckw.get("omit_sensory", False)),
            random_rewire_seed=ckw.get("rewire_seed"),
        )
        controls_per_world[ctrl_name] = rows_c

    canon1200_per_world = None
    canon1200_seed_mean = None
    if int(era_len) != 1200:
        canon1200_per_world, _, _ = _evaluate_genome_on_eval(
            world_tag=world_tag,
            genome=g_vec,
            train_seed=int(train_seed),
            n_mid=int(n_mid),
            chunk_trials=int(chunk_trials),
            n_reps=int(n_eval_reps),
            registry=registry,
            device=dev,
            era_len=1200,
            eval_stream_cache=eval_stream_cache,
            collect_diagnostics=False,
        )
        canon1200_seed_mean = {
            m: round(float(np.mean([float(r[m]) for r in canon1200_per_world if math.isfinite(float(r[m]))])), 5)
            for m in PROBE_METRICS
        }

    return {
        "world_tag": str(world_tag),
        "train_seed": int(train_seed),
        "era_len": int(era_len),
        "worker_gpu": worker_gpu,
        "job_wall_sec": round(time.perf_counter() - t_job0, 2),
        "genome": [float(x) for x in g_vec.detach().cpu().tolist()],
        "decoded_genome": decoded_row,
        "tlog": tlog,
        "eval_per_world": per_w,
        "eval_seed_mean": eval_seed_mean,
        "diagnostics": diag,
        "canon1200_per_world": canon1200_per_world,
        "canon1200_seed_mean": canon1200_seed_mean,
        "controls_per_world": controls_per_world,
    }


def aggregate_seed_job_results(
    job_results: list[dict[str, Any]],
    *,
    worlds_run: tuple[str, ...] | list[str],
    train_seeds: tuple[int, ...] | list[int],
    era_len: int,
    preflight_res: dict[str, Any],
    sched_stats: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate per-`(world_tag, train_seed)` worker outputs into the exact formal report schema."""
    by_world: dict[str, dict[int, dict[str, Any]]] = {}
    for jr in job_results:
        wt = str(jr["world_tag"])
        ts = int(jr["train_seed"])
        by_world.setdefault(wt, {})[ts] = jr

    ctrl_dirs: tuple[tuple[str, str], ...] = (
        ("no_plasticity", "intact_minus_ctrl"),
        ("shuffled_reward", "intact_minus_ctrl"),
        ("omit_sensory", "intact_minus_ctrl"),
        ("tax_neg005", "ctrl_minus_intact"),
        ("random_rewire", "ctrl_minus_intact"),
    )

    reports_by_world: dict[str, Any] = {}
    for w_tag in worlds_run:
        seed_map = by_world[w_tag]
        seeds_ord = [int(s) for s in train_seeds if int(s) in seed_map]
        n_eval = len(seed_map[seeds_ord[0]]["eval_per_world"])

        train_logs = {str(s): seed_map[s]["tlog"] for s in seeds_ord}
        worker_gpus = {str(s): seed_map[s]["worker_gpu"] for s in seeds_ord}
        eval_seed_means = {s: seed_map[s]["eval_seed_mean"] for s in seeds_ord}
        eval_agg = {
            m: [float(np.mean([float(seed_map[s]["eval_per_world"][wi][m]) for s in seeds_ord])) for wi in range(n_eval)]
            for m in PROBE_METRICS
        }
        eval_summary_ci95 = {m: _summarize_vector(eval_agg[m]) for m in PROBE_METRICS}
        seed_stats = {
            m: {
                "per_seed": [round(float(eval_seed_means[s][m]), 5) for s in seeds_ord],
                "mean": round(float(np.mean([eval_seed_means[s][m] for s in seeds_ord])), 5),
                "std": round(
                    float(np.std([eval_seed_means[s][m] for s in seeds_ord], ddof=1)) if len(seeds_ord) > 1 else 0.0, 5
                ),
            }
            for m in SEED_SUMMARY_METRICS
        }
        diag_keys = list(seed_map[seeds_ord[0]]["diagnostics"].keys())
        diag_avg = {
            k: round(float(np.mean([float(seed_map[s]["diagnostics"][k]) for s in seeds_ord])), 6) for k in diag_keys
        }
        decoded_rows = [seed_map[s]["decoded_genome"] for s in sorted(seeds_ord)]

        causal_controls: dict[str, Any] = {}
        for ctrl_name, diff_dir in ctrl_dirs:
            ctrl_agg = {
                m: [
                    float(np.mean([float(seed_map[s]["controls_per_world"][ctrl_name][wi][m]) for s in seeds_ord]))
                    for wi in range(n_eval)
                ]
                for m in KEY_CONTROL_METRICS
            }
            if ctrl_name == "tax_neg005":
                ctrl_agg["adj_overall_return"] = [v + 0.05 for v in ctrl_agg["overall_return"]]
            causal_controls[ctrl_name] = {
                "ci95": {m: _summarize_vector(vals) for m, vals in ctrl_agg.items()},
                "paired_diff_vs_intact": {
                    m: (
                        _paired_comparison(eval_agg[m], ctrl_agg[m])
                        if diff_dir == "intact_minus_ctrl"
                        else _paired_comparison(
                            ctrl_agg["adj_overall_return"] if (ctrl_name == "tax_neg005" and m == "overall_return") else ctrl_agg[m],
                            eval_agg[m],
                        )
                    )
                    for m in KEY_CONTROL_METRICS
                },
            }

        canonical_eval_1200_ci95 = None
        canonical_eval_1200_seed_means = None
        if int(era_len) != 1200 and all(seed_map[s].get("canon1200_per_world") is not None for s in seeds_ord):
            canon_agg = {
                m: [
                    float(np.mean([float(seed_map[s]["canon1200_per_world"][wi][m]) for s in seeds_ord]))
                    for wi in range(n_eval)
                ]
                for m in PROBE_METRICS
            }
            canonical_eval_1200_ci95 = {m: _summarize_vector(canon_agg[m]) for m in PROBE_METRICS}
            canonical_eval_1200_seed_means = {str(s): seed_map[s]["canon1200_seed_mean"] for s in seeds_ord}

        reports_by_world[w_tag] = {
            "world_tag": w_tag,
            "era_len": int(era_len),
            "total_trials": 3 * int(era_len),
            "world_wall_sec": round(max(float(seed_map[s]["job_wall_sec"]) for s in seeds_ord), 2),
            "worker_gpus": worker_gpus,
            "train_logs": train_logs,
            "eval_summary_ci95": eval_summary_ci95,
            "seed_stats": seed_stats,
            "baseline_diagnostics": diag_avg,
            "decoded_genomes": decoded_rows,
            "causal_controls": causal_controls,
            "eval_seed_means": {str(s): eval_seed_means[s] for s in seeds_ord},
            "canonical_eval_1200_ci95": canonical_eval_1200_ci95,
            "canonical_eval_1200_seed_means": canonical_eval_1200_seed_means,
        }

    return {
        "protocol": "highres_laminar3d_decoupled18d_speciated_shade_dynamic_dev_20seed",
        "cross_protocol_note": "Asymmetric 3D laminar vector fluid (laminar_fluid_kernel TPN=4 18D) + signed (beta_neg, c_f_pos, c_f_neg, c_alpha) + dynamic isolated split='dev' (default era_len=2400, evo_gens=80) + VAL_DEV_SEEDS (10000..10019) selection + dual-track EVAL=5201..5220.",
        "config": config,
        "scheduler_stats": sched_stats,
        "preflight": preflight_res,
        "worlds": reports_by_world,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="18D Asymmetric 3D Laminar Fluid + Speciated SHADE + Dynamic Isolated Dev World Runner.")
    parser.add_argument("--preflight", action="store_true", help="Run verification gates + 2-gen SHADE smoke only.")
    parser.add_argument("--run", action="store_true", help="Run full evolution, static val_dev selection, and blind EVAL.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--workers", choices=("local", "remote", "both"), default="local")
    parser.add_argument("--no-sync", action="store_true")
    parser.add_argument("--worlds", type=str, default=",".join(WORLD_TAGS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_TRAIN_SEEDS))
    parser.add_argument("--evo-gens", type=int, default=DEFAULT_EVO_GENS)
    parser.add_argument("--era-len", type=int, default=DEFAULT_ERA_LEN)
    parser.add_argument("--n-pop", type=int, default=DEFAULT_NPOP)
    parser.add_argument("--n-dev", type=int, default=DEFAULT_NDEV)
    parser.add_argument("--n-mid", type=int, default=DEFAULT_N_MID_CFG)
    parser.add_argument("--chunk-trials", type=int, default=DEFAULT_CHUNK_TRIALS)
    parser.add_argument("--max-d-ticks", type=int, default=DEFAULT_MAX_D_TICKS)
    parser.add_argument("--eval-reps", type=int, default=DEFAULT_EVAL_REPS)
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_PATH))
    parser.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT_PATH))
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    dev = torch.device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    preflight_res = run_preflight(
        dev,
        n_mid=int(args.n_mid),
        n_pop=int(args.n_pop),
        n_dev=int(args.n_dev),
        evo_gens=int(args.evo_gens),
        era_len=int(args.era_len),
        chunk_trials=int(args.chunk_trials),
        max_d_ticks=int(args.max_d_ticks),
    )
    if args.preflight and not args.run:
        return
    if not args.run:
        return

    worlds_run = tuple(w.strip() for w in str(args.worlds).split(",") if w.strip())
    seeds_run = tuple(int(s) for s in args.seeds)
    ckpt_path = Path(args.ckpt)
    out_path = Path(args.out)

    if args.workers in ("both", "remote"):
        from scripts.scheduler import RemoteConfig, _open_selected_workers, run_work_stealing_pool, sync_to_remote

        cfg = RemoteConfig()
        if not args.no_sync:
            sync_to_remote(cfg, verbose=True)

        ckpt_jsonl = out_path.with_suffix(".ckpt.jsonl")
        if args.no_resume and ckpt_jsonl.exists():
            ckpt_jsonl.unlink()

        tasks: list[dict[str, Any]] = []
        for w_tag in worlds_run:
            est_cost = 1.05 if w_tag == "mirror_s_long" else 1.0
            for s in seeds_run:
                tasks.append(
                    {
                        "task_id": f"lam18d:{w_tag}:e{int(args.era_len)}:g{int(args.evo_gens)}:s{s}",
                        "kind": "python_callable",
                        "est_cost": est_cost,
                        "params": {
                            "module": "experiments.genomic_agent.highres_fluid_genetics",
                            "func": "run_single_seed_job",
                            "inject_device": True,
                            "kwargs": {
                                "world_tag": w_tag,
                                "train_seed": int(s),
                                "evo_gens": int(args.evo_gens),
                                "era_len": int(args.era_len),
                                "n_pop": int(args.n_pop),
                                "n_dev": int(args.n_dev),
                                "n_mid": int(args.n_mid),
                                "chunk_trials": int(args.chunk_trials),
                                "max_d_ticks": int(args.max_d_ticks),
                                "n_eval_reps": int(args.eval_reps),
                            },
                        },
                    }
                )

        print(
            f"\n=== Dual-GPU LPT Work-Stealing Dispatch (workers={args.workers}, jobs={len(tasks)}, era_len={args.era_len}, evo_gens={args.evo_gens}) ===",
            flush=True,
        )
        t_all = time.perf_counter()
        workers = _open_selected_workers(cfg, args.workers)
        try:
            pool_out = run_work_stealing_pool(
                tasks,
                workers,
                checkpoint_path=ckpt_jsonl,
                retry_failed=1,
                on_complete=lambda t, wid, dt, r: print(
                    f"  [done {wid:6s} {dt:6.1f}s] {t['task_id']} ({r.get('worker_gpu', wid)}) "
                    f"D={r['decoded_genome']['d_ticks']} val_dev={r['tlog']['final_val_dev_score']:+.4f} "
                    f"acc={r['eval_seed_mean']['commit_acc']:.4f}",
                    flush=True,
                ),
            )
        finally:
            for w in workers:
                w.close()

        total_wall = round(time.perf_counter() - t_all, 2)
        config_doc = {
            "worlds": list(worlds_run),
            "genome_dim": GENOME_DIM,
            "train_seeds": list(seeds_run),
            "evo_gens": int(args.evo_gens),
            "era_len": int(args.era_len),
            "total_trials": 3 * int(args.era_len),
            "n_pop": int(args.n_pop),
            "n_dev_per_gen": int(args.n_dev),
            "n_mid": int(args.n_mid),
            "chunk_trials": int(args.chunk_trials),
            "max_d_ticks_guard": int(args.max_d_ticks),
            "eval_reps": int(args.eval_reps),
            "val_dev_seeds": [VAL_DEV_SEEDS[0], VAL_DEV_SEEDS[-1]],
            "workers": str(args.workers),
            "total_wall_sec": total_wall,
        }
        payload = aggregate_seed_job_results(
            pool_out["results"],
            worlds_run=worlds_run,
            train_seeds=seeds_run,
            era_len=int(args.era_len),
            preflight_res=preflight_res,
            sched_stats=pool_out["scheduler_stats"],
            config=config_doc,
        )
        for w_tag, rep in payload["worlds"].items():
            ci = rep["eval_summary_ci95"]
            print(
                f"  [EVAL {w_tag}] 3D_Laminar_SHADE_18D: ret={ci['overall_return']['mean']:+.4f} "
                f"acc={ci['commit_acc']['mean']:.4f} e0={ci['era0_late_acc']['mean']:.4f} "
                f"e1={ci['era1_late_acc']['mean']:.4f} rev4={ci['revisit_first4_acc']['mean']:.4f}",
                flush=True,
            )
            c1200 = rep.get("canonical_eval_1200_ci95")
            if c1200 is not None:
                print(
                    f"  [EVAL-1200 {w_tag}] 3D_Laminar_SHADE_18D: ret={c1200['overall_return']['mean']:+.4f} "
                    f"acc={c1200['commit_acc']['mean']:.4f} e0={c1200['era0_late_acc']['mean']:.4f} "
                    f"e1={c1200['era1_late_acc']['mean']:.4f} rev4={c1200['revisit_first4_acc']['mean']:.4f}",
                    flush=True,
                )
        _save_json_atomic(payload, out_path)
        print(
            f"\nSaved Dual-GPU 18D SHADE results to `{out_path}` ({total_wall:.1f}s wall, balance={pool_out['scheduler_stats']['balance_efficiency']}).",
            flush=True,
        )
        return

    ckpt_state: dict[str, Any] = {} if (args.no_resume or not ckpt_path.exists()) else torch.load(
        ckpt_path, map_location="cpu", weights_only=False
    )

    def _save_ckpt() -> None:
        _save_ckpt_atomic(ckpt_state, ckpt_path)

    t_all = time.perf_counter()
    registry = _RFStreamRegistry(dev)
    reports_by_world: dict[str, Any] = {}
    for w_tag in worlds_run:
        reports_by_world[w_tag] = run_world_study(
            world_tag=w_tag,
            device=dev,
            registry=registry,
            ckpt_state=ckpt_state,
            ckpt_save_fn=_save_ckpt,
            train_seeds=seeds_run,
            evo_gens=int(args.evo_gens),
            n_pop=int(args.n_pop),
            n_dev=int(args.n_dev),
            n_mid=int(args.n_mid),
            chunk_trials=int(args.chunk_trials),
            max_d_ticks=int(args.max_d_ticks),
            n_eval_reps=int(args.eval_reps),
            era_len=int(args.era_len),
        )

    total_wall = round(time.perf_counter() - t_all, 2)
    payload = {
        "protocol": "highres_laminar3d_decoupled18d_speciated_shade_dynamic_dev_20seed",
        "cross_protocol_note": "Asymmetric 3D laminar vector fluid (laminar_fluid_kernel TPN=4 18D) + signed (beta_neg, c_f_pos, c_f_neg, c_alpha) + dynamic isolated split='dev' (default era_len=2400, evo_gens=80) + VAL_DEV_SEEDS (10000..10019) selection + dual-track EVAL=5201..5220.",
        "config": {
            "worlds": list(worlds_run),
            "genome_dim": GENOME_DIM,
            "train_seeds": list(seeds_run),
            "evo_gens": int(args.evo_gens),
            "era_len": int(args.era_len),
            "total_trials": 3 * int(args.era_len),
            "n_pop": int(args.n_pop),
            "n_dev_per_gen": int(args.n_dev),
            "n_mid": int(args.n_mid),
            "chunk_trials": int(args.chunk_trials),
            "max_d_ticks_guard": int(args.max_d_ticks),
            "eval_reps": int(args.eval_reps),
            "val_dev_seeds": [VAL_DEV_SEEDS[0], VAL_DEV_SEEDS[-1]],
            "workers": str(args.workers),
            "total_wall_sec": total_wall,
        },
        "preflight": preflight_res,
        "worlds": reports_by_world,
    }
    _save_json_atomic(payload, out_path)
    print(f"\nSaved Decoupled-SHADE results to `{out_path}` ({total_wall:.1f}s total).", flush=True)


if __name__ == "__main__":
    main()
