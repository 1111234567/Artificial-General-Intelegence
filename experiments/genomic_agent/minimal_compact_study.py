"""Controlled 5-seed compression study (20 -> 16 -> 15 -> 14 -> 12 -> 9 params).

Tests combining the proven subtraction cuts from `minimal_ablation_study.py`
(`use_elig=False` causal 1-step trace, homogeneous node rule, zero dead
parameters, and optional 0-param fixed readout temperature `T=0.05` / no weight
decay `rho_0=0`) alongside reservoir-only (`ReadoutOnly_12`) and uniform-block
(`Ultra_9_shared`) controls across 5 independent training seeds `{0..4}` on
`DEV_WORLD_SEEDS` with strict blind `n=20` `EVAL_WORLD_SEEDS` evaluation and
a full 9-control live stress & causal battery on every arm.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from experiments.continual_benchmark.stats import (
    _t_crit_95,
    benjamini_hochberg_adjust,
    holm_bonferroni_adjust,
)
from experiments.genomic_agent.minimal_ablation_study import (
    DEFAULT_BIRTH_REPS,
    DEFAULT_EVAL_REPS,
    DEFAULT_INIT_POP,
    DEFAULT_NEURONS,
    DEFAULT_POP_PAIRS,
    N_BOOT_CI,
    STUDY_METRICS,
    ArmSpec,
    _assert_finite_json,
    _fmt4,
    _paired_comparison,
    _permute_state_and_params,
    _save_ckpt_atomic,
    _save_json_atomic,
    _summarize_vector,
    init_minimal_batch,
    make_init_center,
    make_world_config,
    step_minimal_pytorch,
)
from experiments.genomic_agent.minimal_cuda_kernel import minimal_nvrtc_step, minimal_nvrtc_world_step
from experiments.genomic_agent.organism import sample_gumbel_stream
from experiments.genomic_agent.v3_organism import MixedHorizonRevisitWorld, compute_v3_per_world_metrics
from experiments.genomic_agent.v3_run_experiments import HIGHER_IS_BETTER
from experiments.genomic_agent.world import DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "genomic-agent-v3" / "minimal_compact_study_20seed.json"
DEFAULT_CKPT_PATH = REPO_ROOT / "data" / "genomic-agent-v3" / "minimal_compact_ckpt.pt"

COMPACT_TRAIN_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
COMPACT_EVO_GENS: int = 140
KEY_CONTROL_METRICS: tuple[str, ...] = (
    "overall_return",
    "era0_late_acc",
    "delay_commit_acc",
    "long_delay_commit_acc",
    "revisit_first4_acc",
    "probe_efficiency",
)
SEED_SUMMARY_METRICS: tuple[str, ...] = (
    "overall_return",
    "era0_late_acc",
    "delay_commit_acc",
    "long_delay_commit_acc",
    "revisit_first4_acc",
    "probe_efficiency",
    "old_return_first3_acc",
)


@dataclass(frozen=True)
class CompactArmSpec:
    name: str
    dim: int
    mode: str  # "bridge_bilinear" | "block4" | "shared1"
    fixed_temp: float | None = None
    use_decay: bool = True
    readout_only: bool = False
    use_gate: bool = True
    use_elig: bool = False
    use_ema: bool = True
    use_syn_v: bool = True
    single_w: bool = False
    plastic: bool = True


COMPACT_ARMS: tuple[CompactArmSpec, ...] = (
    CompactArmSpec("Combo_homo_noE_20", dim=20, mode="bridge_bilinear"),
    CompactArmSpec("Compact_16", dim=16, mode="block4", fixed_temp=None, use_decay=True),
    CompactArmSpec("Compact_15_fixT", dim=15, mode="block4", fixed_temp=0.05, use_decay=True),
    CompactArmSpec("Compact_14_noDec", dim=14, mode="block4", fixed_temp=0.05, use_decay=False),
    CompactArmSpec("ReadoutOnly_12", dim=12, mode="block4", fixed_temp=0.05, use_decay=True, readout_only=True),
    CompactArmSpec("Ultra_9_shared", dim=9, mode="shared1", fixed_temp=0.05, use_decay=True),
)

COMPACT_ARM_BY_NAME: dict[str, CompactArmSpec] = {a.name: a for a in COMPACT_ARMS}

_BRIDGE_ARMSPEC = ArmSpec(
    "Sub_no_elig20",
    dim=20,
    use_gate=True,
    use_elig=False,
    use_ema=True,
    use_temp=True,
    use_syn_v=True,
    single_w=False,
    collapse_homo=True,
)


def _compact_param_indices(spec: CompactArmSpec) -> dict[str, Any]:
    """Return canonical raw-genome parameter indices for any compact arm."""
    if spec.mode == "bridge_bilinear":
        return {
            "init_std": slice(5, 9),
            "lr": slice(9, 13),
            "gamma": 13,
            "v_lr": 14,
            "rho_0": 15,
            "ema": 18,
            "temp": 19,
        }
    pos = 3
    if spec.mode == "block4":
        init_sl = slice(pos, pos + 4)
        pos += 4
        if spec.readout_only:
            lr_sl = slice(pos, pos + 1)
            pos += 1
        else:
            lr_sl = slice(pos, pos + 4)
            pos += 4
    elif spec.mode == "shared1":
        init_sl = slice(pos, pos + 1)
        pos += 1
        lr_sl = slice(pos, pos + 1)
        pos += 1
    else:
        raise ValueError(f"Unknown compact mode: {spec.mode!r}")

    idx_gamma = pos
    pos += 1
    idx_v_lr = pos
    pos += 1
    idx_rho = pos if spec.use_decay else None
    if spec.use_decay:
        pos += 1
    idx_ema = pos
    pos += 1
    idx_temp = pos if (spec.fixed_temp is None) else None
    if spec.fixed_temp is None:
        pos += 1
    assert pos == spec.dim
    return {
        "w_a": 0,
        "w_c": 1,
        "p_conn": 2,
        "init_std": init_sl,
        "lr": lr_sl,
        "gamma": idx_gamma,
        "v_lr": idx_v_lr,
        "rho_0": idx_rho,
        "ema": idx_ema,
        "temp": idx_temp,
    }


def make_compact_init_center(spec: CompactArmSpec) -> torch.Tensor:
    """Return neutral `__init__` center (`lr` strictly centered at `0.0`)."""
    if spec.mode == "bridge_bilinear":
        return make_init_center(_BRIDGE_ARMSPEC)

    base: list[float] = [
        -1.0,  # w_a
        0.5,   # w_c (sensory amplitude gate slope)
        -0.5,  # p_conn
    ]
    if spec.mode == "block4":
        base.extend([-1.0, -1.0, -1.0, -1.0])  # init_std[IS, II, IM, MI]
        base.extend([0.0] if spec.readout_only else [0.0, 0.0, 0.0, 0.0])  # lr (zero-centered!)
    elif spec.mode == "shared1":
        base.extend([-1.0, 0.0])  # init_std_all, lr_all
    else:
        raise ValueError(f"Unknown compact mode: {spec.mode!r}")

    base.extend([0.8, -1.5])  # gamma, v_lr
    if spec.use_decay:
        base.append(-2.0)  # rho_0
    base.append(-1.5)  # ema
    if spec.fixed_temp is None:
        base.append(-1.2)  # temp
    assert len(base) == spec.dim
    return torch.tensor(base, dtype=torch.float32)


def decode_compact_params(spec: CompactArmSpec, raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode `(B, dim)` compact genomes (`mode in {'block4', 'shared1'}`) into scalars."""
    if raw_g.shape[-1] != spec.dim:
        raise ValueError(f"{spec.name} expects dim={spec.dim}, got {raw_g.shape[-1]}")
    idx = _compact_param_indices(spec)
    init_blocks = 2.80 * torch.sigmoid(raw_g[..., idx["init_std"]])
    if spec.mode == "shared1":
        init_blocks = init_blocks.expand(*raw_g.shape[:-1], 4)

    raw_lr = raw_g[..., idx["lr"]]
    if spec.mode == "shared1":
        lr_raw_blocks = raw_lr.expand(*raw_g.shape[:-1], 4)
    elif spec.readout_only:
        zeros = torch.zeros_like(raw_g[..., 0:1])
        lr_raw_blocks = torch.cat([zeros, zeros, zeros, raw_lr], dim=-1)
    else:
        lr_raw_blocks = raw_lr

    rho_0 = (
        0.25 * torch.sigmoid(raw_g[..., idx["rho_0"]])
        if idx["rho_0"] is not None
        else torch.zeros_like(raw_g[..., 0])
    )
    temp = (
        0.04 + 0.46 * torch.sigmoid(raw_g[..., idx["temp"]])
        if idx["temp"] is not None
        else torch.full_like(raw_g[..., 0], float(spec.fixed_temp))
    )
    return {
        "w_a0": raw_g[..., idx["w_a"]],
        "w_c0": raw_g[..., idx["w_c"]],
        "p_conn": raw_g[..., idx["p_conn"]],
        "init_std_blocks": init_blocks,
        "lr_raw_blocks": lr_raw_blocks,
        "gamma": 0.96 * torch.sigmoid(raw_g[..., idx["gamma"]]),
        "v_lr": 0.40 * torch.sigmoid(raw_g[..., idx["v_lr"]]),
        "rho_0": rho_0,
        "ema_alpha": 0.25 * torch.sigmoid(raw_g[..., idx["ema"]]),
        "temp": temp,
    }


def _sample_crn_birth_draws(
    birth_seeds: list[int],
    *,
    num_neurons: int,
    v_tot: int,
    collapse_homo: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample deduplicated birth noise in identical RNG order across all arms."""
    seed_draws: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    z_list, u_list, gw_list = [], [], []
    for raw_seed in birth_seeds:
        s_key = int(raw_seed)
        if s_key not in seed_draws:
            gen = torch.Generator(device="cpu").manual_seed(s_key)
            zb = torch.randn((num_neurons,), generator=gen, dtype=torch.float32)
            if collapse_homo:
                zb = zb.mean(dim=-1, keepdim=True).expand_as(zb).clone()
            ub = torch.rand((v_tot, v_tot), generator=gen, dtype=torch.float32)
            gwb = torch.randn((v_tot, v_tot), generator=gen, dtype=torch.float32)
            seed_draws[s_key] = (zb, ub, gwb)
        zb, ub, gwb = seed_draws[s_key]
        z_list.append(zb)
        u_list.append(ub)
        gw_list.append(gwb)
    return (
        torch.stack(z_list, dim=0).to(device=device),
        torch.stack(u_list, dim=0).to(device=device),
        torch.stack(gw_list, dim=0).to(device=device),
    )


def init_compact_batch(
    *,
    spec: CompactArmSpec,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor | None], dict[str, torch.Tensor]]:
    """Construct `(state_bufs, param_bufs)` matching `minimal_nvrtc_step` for any compact arm."""
    b_size = int(raw_genomes.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")

    if spec.mode == "bridge_bilinear":
        return init_minimal_batch(
            spec=_BRIDGE_ARMSPEC,
            raw_genomes=raw_genomes,
            birth_seeds=birth_seeds,
            port_dim=port_dim,
            num_neurons=num_neurons,
            action_dim=action_dim,
            device=device,
        )

    v_tot = port_dim + num_neurons + action_dim
    s_sl = slice(0, port_dim)
    i_sl = slice(port_dim, port_dim + num_neurons)
    m_sl = slice(port_dim + num_neurons, v_tot)

    dec = decode_compact_params(spec, raw_genomes.to(device=device, dtype=torch.float32))
    _z_unused, u_edge, g_w = _sample_crn_birth_draws(
        birth_seeds, num_neurons=num_neurons, v_tot=v_tot, collapse_homo=False, device=device
    )

    eye_n = torch.eye(num_neurons, dtype=torch.float32, device=device)
    no_self = (1.0 - eye_n)[None, :, :]
    p_conn_ii = (0.05 + 0.90 * torch.sigmoid(dec["p_conn"])[:, None, None]).expand(
        b_size, num_neurons, num_neurons
    ) * no_self

    valid = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
    valid[:, i_sl, s_sl] = 1.0
    valid[:, i_sl, i_sl] = (u_edge[:, i_sl, i_sl] < p_conn_ii).to(torch.float32) * no_self
    valid[:, i_sl, m_sl] = 1.0
    valid[:, m_sl, i_sl] = 1.0

    exp_deg = torch.ones((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
    exp_deg[:, i_sl, s_sl] = float(port_dim)
    exp_deg[:, i_sl, i_sl] = p_conn_ii.sum(dim=-1, keepdim=True).clamp_min(1.0)
    exp_deg[:, i_sl, m_sl] = float(action_dim)
    exp_deg[:, m_sl, i_sl] = float(num_neurons)

    init_std_mat = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
    lr_raw_mat = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
    block_slices = ((i_sl, s_sl), (i_sl, i_sl), (i_sl, m_sl), (m_sl, i_sl))
    for blk_idx, (r_sl, c_sl) in enumerate(block_slices):
        init_std_mat[:, r_sl, c_sl] = dec["init_std_blocks"][:, blk_idx : blk_idx + 1, None]
        lr_raw_mat[:, r_sl, c_sl] = dec["lr_raw_blocks"][:, blk_idx : blk_idx + 1, None]

    w_init = (g_w * valid * init_std_mat) * torch.rsqrt(exp_deg)
    lr_mat = (20.0 * torch.tanh(0.30 * lr_raw_mat) / exp_deg) * valid
    if spec.readout_only:
        lr_mat[:, i_sl, :] = 0.0

    zeros_b = torch.zeros((b_size,), dtype=torch.float32, device=device)
    param_bufs = {
        "W_init": w_init.contiguous(),
        "valid": valid.contiguous(),
        "lr_mat": lr_mat.contiguous(),
        "z_i": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "w_a0": dec["w_a0"].contiguous(),
        "w_a1": zeros_b.clone(),
        "w_c0": dec["w_c0"].contiguous(),
        "w_c1": zeros_b.clone(),
        "rho_0": dec["rho_0"].contiguous(),
        "gamma": dec["gamma"].contiguous(),
        "v_lr": dec["v_lr"].contiguous(),
        "lam": zeros_b.clone(),
        "ema_alpha": dec["ema_alpha"].contiguous(),
        "temp": dec["temp"].contiguous(),
    }
    state_bufs: dict[str, torch.Tensor | None] = {
        "h": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "h_ema": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "prev_hc": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "prev2_hc": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "prev_x": torch.zeros((b_size, port_dim), dtype=torch.float32, device=device),
        "prev_a": torch.zeros((b_size, action_dim), dtype=torch.float32, device=device),
        "prev2_a": torch.zeros((b_size, action_dim), dtype=torch.float32, device=device),
        "prev_v": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "v_0": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "W_d": torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device),
        "E": None,
    }
    return state_bufs, param_bufs


def _rollout_compact(
    *,
    spec: CompactArmSpec,
    raw_genomes: torch.Tensor,
    worlds: MixedHorizonRevisitWorld,
    birth_seeds: list[int],
    gumbel_stream: torch.Tensor | None,
    num_neurons: int,
    device: torch.device,
    plastic: bool,
    deterministic: bool = False,
    lesion_mask: torch.Tensor | None = None,
    record_metrics: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    zero_h_wait: bool = False,
) -> dict[str, Any]:
    """Run one complete episode with NVRTC kernel (fast NVRTC world for training, ref world for eval)."""
    cfg = worlds.config
    t_total = cfg.total_ticks
    b_size = int(raw_genomes.shape[0])

    sb, pb = init_compact_batch(
        spec=spec,
        raw_genomes=raw_genomes,
        birth_seeds=birth_seeds,
        port_dim=cfg.port_dim,
        num_neurons=num_neurons,
        action_dim=cfg.action_dim,
        device=device,
    )
    ob = {
        "action": torch.zeros((b_size,), dtype=torch.int64, device=device),
        "logits": torch.zeros((b_size, cfg.action_dim), dtype=torch.float32, device=device),
        "value": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }

    records: dict[str, torch.Tensor] | None = None
    if record_metrics:
        records = {
            "reward": torch.zeros((t_total, b_size), dtype=torch.float32, device=device),
            "era": torch.zeros((t_total, b_size), dtype=torch.long, device=device),
            "is_commit": torch.zeros((t_total, b_size), dtype=torch.bool, device=device),
            "is_hit": torch.zeros((t_total, b_size), dtype=torch.bool, device=device),
            "is_probe": torch.zeros((t_total, b_size), dtype=torch.bool, device=device),
            "was_probed": torch.zeros((t_total, b_size), dtype=torch.bool, device=device),
            "was_ambig": torch.zeros((t_total, b_size), dtype=torch.bool, device=device),
            "is_ready": torch.zeros((t_total, b_size), dtype=torch.bool, device=device),
            "delay_len": torch.zeros((t_total, b_size), dtype=torch.long, device=device),
            "pred_mse": torch.zeros((t_total, b_size), dtype=torch.float32, device=device),
        }

    x = worlds.reset()
    prev_reward = torch.zeros((b_size,), dtype=torch.float32, device=device)
    reward_sum = torch.zeros((b_size,), dtype=torch.float32, device=device)
    max_abs_logit = 0.0

    use_fast_world = (
        (not record_metrics)
        and (shuffled_rewards is None)
        and (not zero_h_wait)
        and (device.type == "cuda")
    )
    x_next_buf = torch.empty((b_size, cfg.port_dim), dtype=torch.float32, device=device) if use_fast_world else None
    r_next_buf = torch.empty((b_size,), dtype=torch.float32, device=device) if use_fast_world else None

    for t in range(t_total):
        if zero_h_wait and t > 0:
            wait_mask = (worlds.phase != 2).to(torch.float32)[:, None]
            assert sb["h"] is not None and sb["prev_hc"] is not None
            sb["h"].mul_(wait_mask)
            sb["prev_hc"].mul_(wait_mask)
        x_step = torch.zeros_like(x) if omit_sensory else x
        g_t = None if (deterministic or gumbel_stream is None) else gumbel_stream[t]
        minimal_nvrtc_step(
            b_size=b_size,
            port_dim=cfg.port_dim,
            num_neurons=num_neurons,
            action_dim=cfg.action_dim,
            t_step=t,
            plastic=plastic,
            use_gate=spec.use_gate,
            use_elig=spec.use_elig,
            use_ema=spec.use_ema,
            use_syn_v=spec.use_syn_v,
            single_w=spec.single_w,
            deterministic=deterministic,
            x_t=x_step,
            prev_reward=prev_reward,
            gumbel_noise=g_t,
            lesion_mask=lesion_mask,
            state_bufs=sb,
            param_bufs=pb,
            out_bufs=ob,
        )
        if omit_sensory or lesion_mask is not None:
            max_abs_logit = max(max_abs_logit, float(ob["logits"].abs().max().item()))
        if use_fast_world:
            assert x_next_buf is not None and r_next_buf is not None
            minimal_nvrtc_world_step(worlds, ob["action"], x_next_buf, r_next_buf)
            reward_sum.add_(r_next_buf)
            x, x_next_buf = x_next_buf, x
            prev_reward, r_next_buf = r_next_buf, prev_reward
        else:
            x, env_reward, info = worlds.step(ob["action"])
            reward_sum.add_(env_reward)
            if records is not None:
                records["reward"][t].copy_(env_reward)
                records["era"][t].fill_(int(info["era"]))
                records["is_commit"][t].copy_(info["is_commit"])
                records["is_hit"][t].copy_(info["is_hit"])
                records["is_probe"][t].copy_(info["is_probe"])
                records["was_probed"][t].copy_(info["was_probed"])
                records["was_ambig"][t].copy_(info["was_ambig"])
                records["is_ready"][t].copy_(info["is_ready"])
                records["delay_len"][t].copy_(info["delay_len"])
            prev_reward = shuffled_rewards[t] if shuffled_rewards is not None else env_reward

    out: dict[str, Any] = {
        "overall_return_per_org": (reward_sum / float(t_total)).detach().cpu().numpy(),
        "max_abs_logit": max_abs_logit,
    }
    if records is not None:
        out["per_world_metrics"] = compute_v3_per_world_metrics(worlds, records)
        out["rewards_tensor"] = records["reward"]
    return out


def _eval_compact_on_dev(
    *,
    spec: CompactArmSpec,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    worlds_cache: dict[int, MixedHorizonRevisitWorld],
    gumbel_unit_by_rep: list[torch.Tensor],
    num_neurons: int,
    device: torch.device,
) -> torch.Tensor:
    cfg = make_world_config()
    dev_seeds = list(DEV_WORLD_SEEDS)
    n_dev = len(dev_seeds)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    w_per_cand = n_reps * n_dev
    b_tot = c_tot * w_per_cand

    if b_tot not in worlds_cache:
        worlds_cache[b_tot] = MixedHorizonRevisitWorld(dev_seeds * (c_tot * n_reps), split="dev", config=cfg, device=device)
    worlds = worlds_cache[b_tot]

    batched_genomes = cand_vecs[:, None, :].expand(c_tot, w_per_cand, spec.dim).reshape(b_tot, spec.dim).contiguous()
    b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(c_tot) for bs in birth_seeds_reps for w_idx in range(n_dev)]
    g_unit = torch.cat(gumbel_unit_by_rep, dim=1)
    g_full = g_unit[:, None, :, :].expand(cfg.total_ticks, c_tot, w_per_cand, cfg.action_dim).reshape(
        cfg.total_ticks, b_tot, cfg.action_dim
    ).contiguous()

    res = _rollout_compact(
        spec=spec,
        raw_genomes=batched_genomes,
        worlds=worlds,
        birth_seeds=b_seeds_flat,
        gumbel_stream=g_full,
        num_neurons=num_neurons,
        device=device,
        plastic=spec.plastic,
    )
    return torch.tensor(res["overall_return_per_org"], dtype=torch.float32).reshape(c_tot, w_per_cand).mean(dim=-1)


def train_compact_seed(
    *,
    spec: CompactArmSpec,
    train_seed: int,
    evo_gens: int,
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    num_neurons: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Train one compact arm via CRN Init256 + Antithetic Adam-SNES + strict DEV selection."""
    cfg = make_world_config()
    n_dev = len(DEV_WORLD_SEEDS)
    n_off = 2 * int(pop_pairs)
    chunk_cands = 1 + n_off

    rng = torch.Generator(device="cpu").manual_seed(10_000 + int(train_seed) * 131 + 7)
    worlds_cache: dict[int, MixedHorizonRevisitWorld] = {}
    center_init = make_compact_init_center(spec)

    t_start = time.perf_counter()
    init_cands = center_init[None, :] + 0.90 * torch.randn((init_pop, spec.dim), generator=rng, dtype=torch.float32)
    init_cands[0].copy_(center_init)
    init_b_seeds = [5_000 + int(train_seed) * 100 + r * 101 for r in range(birth_reps)]
    g_init_unit = [
        sample_gumbel_stream(cfg.total_ticks, n_dev, cfg.action_dim, seed=30_000 + int(train_seed) * 100 + r, device=device)
        for r in range(birth_reps)
    ]
    init_scores = torch.cat(
        [
            _eval_compact_on_dev(
                spec=spec,
                cand_vecs=init_cands[st : min(init_pop, st + chunk_cands)],
                birth_seeds_reps=init_b_seeds,
                worlds_cache=worlds_cache,
                gumbel_unit_by_rep=g_init_unit,
                num_neurons=num_neurons,
                device=device,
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
                cfg.total_ticks, n_dev, cfg.action_dim, seed=200_000 + int(train_seed) * 10_000 + gen * 10 + r, device=device
            )
            for r in range(birth_reps)
        ]
        cand_scores = _eval_compact_on_dev(
            spec=spec,
            cand_vecs=all_cands,
            birth_seeds_reps=gen_b_seeds,
            worlds_cache=worlds_cache,
            gumbel_unit_by_rep=g_gen_unit,
            num_neurons=num_neurons,
            device=device,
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
        if gen == 0 or (gen + 1) % 35 == 0 or gen == evo_gens - 1:
            dev_curve.append(
                {"gen": int(gen), "sigma": round(sigma, 4), "lr": round(evo_lr, 4), "center_dev": round(c_score, 5), "dev_best": round(gen_best_sc, 5)}
            )

    sel_cands = [("init_best", init_best), ("evo_mid", mid_vec), ("evo_best", best_vec), ("evo_center", center.clone())]
    sel_vecs = torch.stack([v for _, v in sel_cands], dim=0)
    sel_b_seeds = [70_000 + int(train_seed) * 100 + r * 101 for r in range(4)]
    g_sel_unit = [
        sample_gumbel_stream(cfg.total_ticks, n_dev, cfg.action_dim, seed=75_000 + int(train_seed) * 10 + r, device=device)
        for r in range(4)
    ]
    sel_scores = _eval_compact_on_dev(
        spec=spec,
        cand_vecs=sel_vecs,
        birth_seeds_reps=sel_b_seeds,
        worlds_cache=worlds_cache,
        gumbel_unit_by_rep=g_sel_unit,
        num_neurons=num_neurons,
        device=device,
    )
    win_idx = int(torch.argmax(sel_scores).item())
    selected_stage, winner_vec = sel_cands[win_idx]
    candidate_dev_scores = {name: round(float(sel_scores[i].item()), 5) for i, (name, _) in enumerate(sel_cands)}
    train_sec = time.perf_counter() - t_start
    return winner_vec.detach().cpu(), {
        "dev_curve": dev_curve,
        "train_sec": round(train_sec, 2),
        "selected_stage": selected_stage,
        "candidate_dev_scores": candidate_dev_scores,
        "final_dev_score": round(float(sel_scores[win_idx].item()), 5),
    }


def evaluate_compact_on_eval(
    *,
    spec: CompactArmSpec,
    genome: torch.Tensor,
    train_seed: int,
    num_neurons: int,
    n_reps: int,
    device: torch.device,
    worlds_cache: dict[tuple[float, bool], MixedHorizonRevisitWorld],
    plastic: bool = True,
    reward_offset: float = 0.0,
    silent_miss: bool = False,
    lesion_mask: torch.Tensor | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    zero_h_wait: bool = False,
) -> tuple[list[dict[str, float]], torch.Tensor]:
    """Blind n=20 EVAL_WORLD_SEEDS rollout using unmodified `MixedHorizonRevisitWorld.step()`."""
    base_cfg = make_world_config()
    cfg = dataclasses.replace(
        base_cfg,
        reward_offset=float(reward_offset),
        blind_miss_penalty=(0.0 if silent_miss else base_cfg.blind_miss_penalty),
        clear_miss_penalty=(0.0 if silent_miss else base_cfg.clear_miss_penalty),
    )
    eval_seeds = list(EVAL_WORLD_SEEDS)
    n_eval = len(eval_seeds)
    b_eval = n_eval * n_reps
    w_key = (float(reward_offset), bool(silent_miss))
    if w_key not in worlds_cache:
        worlds_cache[w_key] = MixedHorizonRevisitWorld(eval_seeds * n_reps, split="eval", config=cfg, device=device)
    worlds = worlds_cache[w_key]

    birth_seeds = [
        900_000 + 1_000 * int(train_seed) + 10 * w_idx + rep
        for rep in range(n_reps)
        for w_idx in range(n_eval)
    ]
    g_eval = sample_gumbel_stream(
        cfg.total_ticks, b_eval, cfg.action_dim, seed=950_000 + int(train_seed), device=device
    )
    res = _rollout_compact(
        spec=spec,
        raw_genomes=genome[None, :].expand(b_eval, spec.dim).contiguous(),
        worlds=worlds,
        birth_seeds=birth_seeds,
        gumbel_stream=g_eval,
        num_neurons=num_neurons,
        device=device,
        plastic=plastic,
        lesion_mask=lesion_mask,
        record_metrics=True,
        shuffled_rewards=shuffled_rewards,
        omit_sensory=omit_sensory,
        zero_h_wait=zero_h_wait,
    )
    rows: list[dict[str, Any]] = res["per_world_metrics"]
    per_seed_avg: list[dict[str, float]] = []
    for w_idx in range(n_eval):
        rep_rows = [rows[rep * n_eval + w_idx] for rep in range(n_reps)]
        avg_row: dict[str, float] = {"world_seed": float(eval_seeds[w_idx])}
        for m in STUDY_METRICS:
            vals = [float(r[m]) for r in rep_rows if math.isfinite(float(r[m]))]
            avg_row[m] = float(np.mean(vals)) if vals else float("nan")
        per_seed_avg.append(avg_row)
    return per_seed_avg, res["rewards_tensor"]


def run_verify(device: torch.device, *, total_batch_B: int = 330) -> dict[str, Any]:
    """Verify NVRTC equivalence across all 6 compact arms, dual permutation, tax, lesion & speed."""
    cfg = make_world_config()
    p_dim, a_dim = cfg.port_dim, cfg.action_dim
    n_dev = len(DEV_WORLD_SEEDS)
    results: dict[str, Any] = {}
    gen_cpu = torch.Generator(device="cpu").manual_seed(142)

    # 1. NVRTC vs PyTorch equivalence across ALL 6 compact arms (N in {32, 64, 128} + lesion)
    equiv_cases = [
        ("Combo_homo_noE_20", 32, False),
        ("Compact_16", 64, True),
        ("Compact_15_fixT", 64, False),
        ("Compact_14_noDec", 64, False),
        ("ReadoutOnly_12", 64, False),
        ("Ultra_9_shared", 128, True),
    ]
    max_logit_err = max_val_err = max_w_err = early_max_err = 0.0
    total_act_mismatch = 0
    ro_nonzero_lr = 0.0
    for arm_name, n_neu, with_lesion in equiv_cases:
        spec = COMPACT_ARM_BY_NAME[arm_name]
        b_sz = 4
        raw_g = make_compact_init_center(spec)[None, :] + 0.50 * torch.randn(
            (b_sz, spec.dim), generator=gen_cpu, dtype=torch.float32
        )
        sb_c, pb_c = init_compact_batch(
            spec=spec, raw_genomes=raw_g, birth_seeds=[100 + k for k in range(b_sz)], port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, device=device
        )
        if spec.readout_only:
            ro_nonzero_lr = max(ro_nonzero_lr, float(pb_c["lr_mat"][:, p_dim : p_dim + n_neu, :].abs().max().item()))
        sb_p = {k: (None if v is None else v.clone()) for k, v in sb_c.items()}
        pb_p = {k: v.clone() for k, v in pb_c.items()}
        ob_c = {
            "action": torch.zeros((b_sz,), dtype=torch.int64, device=device),
            "logits": torch.zeros((b_sz, a_dim), dtype=torch.float32, device=device),
            "value": torch.zeros((b_sz,), dtype=torch.float32, device=device),
        }
        ob_p = {k: v.clone() for k, v in ob_c.items()}
        lesion = None
        if with_lesion:
            lesion = torch.ones((b_sz, n_neu), dtype=torch.float32, device=device)
            lesion[:, : n_neu // 4] = 0.0
        gumbels = sample_gumbel_stream(25, b_sz, a_dim, seed=777, device=device)
        prev_r = torch.zeros((b_sz,), dtype=torch.float32, device=device)
        for t in range(25):
            xt = torch.randn((b_sz, p_dim), generator=gen_cpu, dtype=torch.float32).to(device)
            common_kw = dict(
                b_size=b_sz,
                port_dim=p_dim,
                num_neurons=n_neu,
                action_dim=a_dim,
                t_step=t,
                plastic=True,
                use_gate=spec.use_gate,
                use_elig=spec.use_elig,
                use_ema=spec.use_ema,
                use_syn_v=spec.use_syn_v,
                single_w=spec.single_w,
                deterministic=False,
                x_t=xt,
                prev_reward=prev_r,
                gumbel_noise=gumbels[t],
                lesion_mask=lesion,
            )
            minimal_nvrtc_step(**common_kw, state_bufs=sb_c, param_bufs=pb_c, out_bufs=ob_c)
            step_minimal_pytorch(**common_kw, state_bufs=sb_p, param_bufs=pb_p, out_bufs=ob_p)
            d_log = float((ob_c["logits"] - ob_p["logits"]).abs().max().item())
            d_val = float((ob_c["value"] - ob_p["value"]).abs().max().item())
            d_w = float((sb_c["W_d"] - sb_p["W_d"]).abs().max().item())
            max_logit_err = max(max_logit_err, d_log)
            max_val_err = max(max_val_err, d_val)
            max_w_err = max(max_w_err, d_w)
            if t <= 2:
                early_max_err = max(early_max_err, d_log, d_val, d_w)
            total_act_mismatch += int((ob_c["action"] != ob_p["action"]).sum().item())
            prev_r = torch.randn((b_sz,), generator=gen_cpu, dtype=torch.float32).to(device)
    assert ro_nonzero_lr == 0.0, f"ReadoutOnly_12 leaked nonzero internal lr: {ro_nonzero_lr}"
    assert early_max_err < 1e-5, f"Early (t<=2) mismatch exceeded 1e-5: {early_max_err}"
    assert max(max_logit_err, max_val_err) < 1e-4 and max_w_err < 5e-4, (
        f"25-step mismatch: logits={max_logit_err}, val={max_val_err}, W_d={max_w_err}"
    )
    assert total_act_mismatch == 0, f"Action mismatches: {total_act_mismatch}"
    results["readout_only_internal_lr_max"] = ro_nonzero_lr
    results["nvrtc_vs_pytorch"] = {
        "early_3step_max_diff": early_max_err,
        "max_logit_diff": max_logit_err,
        "max_value_diff": max_val_err,
        "max_w_diff": max_w_err,
        "action_mismatches": total_act_mismatch,
    }

    # 2. Exact pure-FP32 dual permutation equivariance (0.0) across compact modes
    port_perm = torch.tensor([7, 0, 11, 2, 9, 4, 1, 10, 3, 6, 8, 5], dtype=torch.long)
    action_perm = torch.tensor([3, 1, 4, 0, 2], dtype=torch.long)
    ap_dev = action_perm.to(device)
    dual_max_by_arm: dict[str, float] = {}
    for arm_name in ("Combo_homo_noE_20", "Compact_15_fixT", "ReadoutOnly_12", "Ultra_9_shared"):
        spec_eq = COMPACT_ARM_BY_NAME[arm_name]
        raw_eq = make_compact_init_center(spec_eq)[None, :] + 0.4 * torch.randn(
            (n_dev, spec_eq.dim), generator=gen_cpu, dtype=torch.float32
        )
        sb_o, pb_o = init_compact_batch(
            spec=spec_eq, raw_genomes=raw_eq, birth_seeds=list(range(200, 200 + n_dev)), port_dim=p_dim, num_neurons=64, action_dim=a_dim, device=device
        )
        sb_p, pb_p = _permute_state_and_params(sb_o, pb_o, port_perm, action_perm, p_dim, 64, a_dim)
        w_o = MixedHorizonRevisitWorld(list(DEV_WORLD_SEEDS), split="dev", config=cfg, device=device)
        w_p = w_o.clone_with_permutations(port_perm=port_perm.to(device), action_perm=action_perm.to(device))
        x_o, x_p = w_o.reset(), w_p.reset()
        g_eq = sample_gumbel_stream(30, n_dev, a_dim, seed=919, device=device)
        g_eq_p = g_eq[:, :, ap_dev].contiguous()
        ob_o = {
            "action": torch.zeros((n_dev,), dtype=torch.int64, device=device),
            "logits": torch.zeros((n_dev, a_dim), dtype=torch.float32, device=device),
            "value": torch.zeros((n_dev,), dtype=torch.float32, device=device),
        }
        ob_p = {k: v.clone() for k, v in ob_o.items()}
        r_o = torch.zeros((n_dev,), dtype=torch.float32, device=device)
        r_p = torch.zeros((n_dev,), dtype=torch.float32, device=device)
        dmax = 0.0
        dmis = 0
        for t in range(30):
            minimal_nvrtc_step(
                b_size=n_dev, port_dim=p_dim, num_neurons=64, action_dim=a_dim, t_step=t,
                plastic=True, use_gate=True, use_elig=False, use_ema=True, use_syn_v=True, single_w=False, deterministic=False,
                x_t=x_o, prev_reward=r_o, gumbel_noise=g_eq[t], lesion_mask=None, state_bufs=sb_o, param_bufs=pb_o, out_bufs=ob_o,
            )
            minimal_nvrtc_step(
                b_size=n_dev, port_dim=p_dim, num_neurons=64, action_dim=a_dim, t_step=t,
                plastic=True, use_gate=True, use_elig=False, use_ema=True, use_syn_v=True, single_w=False, deterministic=False,
                x_t=x_p, prev_reward=r_p, gumbel_noise=g_eq_p[t], lesion_mask=None, state_bufs=sb_p, param_bufs=pb_p, out_bufs=ob_p,
            )
            dmax = max(
                dmax,
                float((ob_p["logits"] - ob_o["logits"][:, ap_dev]).abs().max().item()),
                float((ob_p["value"] - ob_o["value"]).abs().max().item()),
            )
            dmis += int((ap_dev[ob_p["action"]] != ob_o["action"]).sum().item())
            x_o, r_o, _ = w_o.step(ob_o["action"])
            x_p, r_p, _ = w_p.step(ob_p["action"])
        assert dmax == 0.0 and dmis == 0, f"Dual perm drift on {arm_name}: diff={dmax}, mis={dmis}"
        dual_max_by_arm[arm_name] = dmax
    results["dual_perm_max_diff_by_arm"] = dual_max_by_arm

    # 3. Brain-dead & -0.05 tax convergence on Compact_15_fixT and Compact_14_noDec
    max_bd_logits = 0.0
    tax_errs: dict[str, float] = {}
    for arm_name in ("Compact_15_fixT", "Compact_14_noDec"):
        spec_t = COMPACT_ARM_BY_NAME[arm_name]
        idx_map = _compact_param_indices(spec_t)
        rg = make_compact_init_center(spec_t).to(device).unsqueeze(0).expand(2, spec_t.dim).clone()
        rg[:, idx_map["gamma"]] = math.log(5.0)  # gamma = 0.80 -> v_0* = -0.25
        rg[:, idx_map["v_lr"]] = 2.0
        sb_t, pb_t = init_compact_batch(
            spec=spec_t, raw_genomes=rg, birth_seeds=[301, 302], port_dim=p_dim, num_neurons=64, action_dim=a_dim, device=device
        )
        ob_t = {
            "action": torch.zeros((2,), dtype=torch.int64, device=device),
            "logits": torch.zeros((2, a_dim), dtype=torch.float32, device=device),
            "value": torch.zeros((2,), dtype=torch.float32, device=device),
        }
        les_zero = torch.zeros((2, 64), dtype=torch.float32, device=device)
        x_rand = torch.randn((2, p_dim), generator=gen_cpu, dtype=torch.float32).to(device)
        const_r = torch.full((2,), -0.05, dtype=torch.float32, device=device)
        for t in range(cfg.total_ticks):
            minimal_nvrtc_step(
                b_size=2, port_dim=p_dim, num_neurons=64, action_dim=a_dim, t_step=t,
                plastic=True, use_gate=True, use_elig=False, use_ema=True, use_syn_v=True, single_w=False, deterministic=True,
                x_t=x_rand, prev_reward=const_r, gumbel_noise=None, lesion_mask=les_zero, state_bufs=sb_t, param_bufs=pb_t, out_bufs=ob_t,
            )
            max_bd_logits = max(max_bd_logits, float(ob_t["logits"].abs().max().item()))
        assert sb_t["v_0"] is not None
        err = float((sb_t["v_0"] - (-0.25)).abs().max().item())
        assert err < 1e-5, f"-0.05 tax err on {arm_name}: {err}"
        tax_errs[arm_name] = err
    assert max_bd_logits == 0.0, f"Brain-dead leaked logits: {max_bd_logits}"
    results["brain_dead_max_logits"] = max_bd_logits
    results["tax_neg005_errs"] = tax_errs

    # 4. 25% lesion survivor lr shift == 0.00% on Compact_15_fixT
    spec_l = COMPACT_ARM_BY_NAME["Compact_15_fixT"]
    raw_l = make_compact_init_center(spec_l)[None, :] + 0.3 * torch.randn((4, spec_l.dim), generator=gen_cpu, dtype=torch.float32)
    sb_l, pb_l = init_compact_batch(
        spec=spec_l, raw_genomes=raw_l, birth_seeds=[401, 402, 403, 404], port_dim=p_dim, num_neurons=64, action_dim=a_dim, device=device
    )
    lr_before = pb_l["lr_mat"].clone()
    les_25 = torch.ones((4, 64), dtype=torch.float32, device=device)
    les_25[:, :16] = 0.0
    ob_l = {
        "action": torch.zeros((4,), dtype=torch.int64, device=device),
        "logits": torch.zeros((4, a_dim), dtype=torch.float32, device=device),
        "value": torch.zeros((4,), dtype=torch.float32, device=device),
    }
    minimal_nvrtc_step(
        b_size=4, port_dim=p_dim, num_neurons=64, action_dim=a_dim, t_step=0,
        plastic=True, use_gate=True, use_elig=False, use_ema=True, use_syn_v=True, single_w=False, deterministic=True,
        x_t=torch.zeros((4, p_dim), dtype=torch.float32, device=device),
        prev_reward=torch.zeros((4,), dtype=torch.float32, device=device),
        gumbel_noise=None, lesion_mask=les_25, state_bufs=sb_l, param_bufs=pb_l, out_bufs=ob_l,
    )
    lr_shift = float((pb_l["lr_mat"] - lr_before).abs().max().item())
    assert lr_shift == 0.0, f"Survivor lr shifted: {lr_shift}"
    results["lesion_25pct_survivor_lr_shift"] = lr_shift

    # 5. Throughput benchmark (use_elig=False, B=330, T=765, N=64)
    n_rep_w = max(1, int(total_batch_B) // n_dev)
    b_bench = n_rep_w * n_dev
    raw_b = make_compact_init_center(spec_l)[None, :].expand(b_bench, spec_l.dim).contiguous()
    sb_tm, pb_tm = init_compact_batch(
        spec=spec_l, raw_genomes=raw_b, birth_seeds=[5000 + (i % (2 * n_dev)) for i in range(b_bench)],
        port_dim=p_dim, num_neurons=DEFAULT_NEURONS, action_dim=a_dim, device=device,
    )
    ob_tm = {
        "action": torch.zeros((b_bench,), dtype=torch.int64, device=device),
        "logits": torch.zeros((b_bench, a_dim), dtype=torch.float32, device=device),
        "value": torch.zeros((b_bench,), dtype=torch.float32, device=device),
    }
    w_tm = MixedHorizonRevisitWorld(list(DEV_WORLD_SEEDS) * n_rep_w, split="dev", config=cfg, device=device)
    g_tm = sample_gumbel_stream(cfg.total_ticks, n_dev, a_dim, seed=888, device=device)[:, None, :, :].expand(
        cfg.total_ticks, n_rep_w, n_dev, a_dim
    ).reshape(cfg.total_ticks, b_bench, a_dim).contiguous()
    x_next_tm = torch.empty((b_bench, p_dim), dtype=torch.float32, device=device)
    r_next_tm = torch.empty((b_bench,), dtype=torch.float32, device=device)
    for _warm in range(2):
        x_tm = w_tm.reset()
        r_tm = torch.zeros((b_bench,), dtype=torch.float32, device=device)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for t in range(cfg.total_ticks):
            minimal_nvrtc_step(
                b_size=b_bench, port_dim=p_dim, num_neurons=DEFAULT_NEURONS, action_dim=a_dim, t_step=t,
                plastic=True, use_gate=True, use_elig=False, use_ema=True, use_syn_v=True, single_w=False, deterministic=False,
                x_t=x_tm, prev_reward=r_tm, gumbel_noise=g_tm[t], lesion_mask=None, state_bufs=sb_tm, param_bufs=pb_tm, out_bufs=ob_tm,
            )
            minimal_nvrtc_world_step(w_tm, ob_tm["action"], x_next_tm, r_next_tm)
            x_tm, x_next_tm = x_next_tm, x_tm
            r_tm, r_next_tm = r_next_tm, r_tm
        torch.cuda.synchronize(device)
        elapsed_gen = time.perf_counter() - t0
    n_runs = len(COMPACT_ARMS) * len(COMPACT_TRAIN_SEEDS)
    results["timing_benchmark"] = {
        "batch_B": b_bench,
        "ticks_T": cfg.total_ticks,
        "neurons_N": DEFAULT_NEURONS,
        "total_runs": n_runs,
        "sec_per_gen": round(elapsed_gen, 4),
        "est_total_minutes_140gens_30runs": round((elapsed_gen * COMPACT_EVO_GENS * n_runs) / 60.0, 2),
    }
    return results


def _build_seed_level_stats(arm_seed_means: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    """Compute per-arm n=5 seed stats (converged count, median, IQR/min/max) + paired vs refs."""
    summary: dict[str, Any] = {}
    for spec in COMPACT_ARMS:
        nm = spec.name
        s_rows = [arm_seed_means[nm][s] for s in COMPACT_TRAIN_SEEDS]
        n_conv = sum(
            1
            for r in s_rows
            if float(r["overall_return"]) > -0.115 and float(r["era0_late_acc"]) > 0.36
        )
        m_stats: dict[str, Any] = {"n_seeds": len(s_rows), "converged_count": int(n_conv)}
        for m in SEED_SUMMARY_METRICS:
            arr = np.asarray([float(r[m]) for r in s_rows], dtype=np.float64)
            sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            ci_h = float(_t_crit_95(int(arr.size)) * sd / math.sqrt(int(arr.size))) if arr.size > 1 else 0.0
            m_stats[m] = {
                "per_seed": [round(float(x), 5) for x in arr.tolist()],
                "mean": round(float(np.mean(arr)), 5),
                "std": round(sd, 5),
                "median": round(float(np.median(arr)), 5),
                "min": round(float(np.min(arr)), 5),
                "max": round(float(np.max(arr)), 5),
                "t_ci95_half": round(ci_h, 5),
            }
        summary[nm] = m_stats

    paired_seed: dict[str, dict[str, Any]] = {}
    for ref_name in ("Combo_homo_noE_20", "Compact_16"):
        ref_key = f"vs_{ref_name}"
        paired_seed[ref_key] = {}
        for spec in COMPACT_ARMS:
            if spec.name == ref_name:
                continue
            paired_seed[ref_key][spec.name] = {
                m: _paired_comparison(
                    [float(arm_seed_means[spec.name][s][m]) for s in COMPACT_TRAIN_SEEDS],
                    [float(arm_seed_means[ref_name][s][m]) for s in COMPACT_TRAIN_SEEDS],
                )
                for m in SEED_SUMMARY_METRICS
            }
    return {"summary": summary, "paired_seed_n5": paired_seed}


def _paired_world_table(
    arm_world_agg: dict[str, dict[str, list[float]]],
    *,
    ref_arm: str,
) -> dict[str, dict[str, Any]]:
    """Compute n=20 paired tests with Holm-Bonferroni (`overall_return`) & BH-FDR."""
    out_tbl: dict[str, dict[str, Any]] = {}
    raw_primary: dict[str, float] = {}
    raw_secondary: dict[tuple[str, str], float] = {}
    others = [a.name for a in COMPACT_ARMS if a.name != ref_arm]
    for arm_name in others:
        out_tbl[arm_name] = {}
        for m in STUDY_METRICS:
            comp = _paired_comparison(arm_world_agg[arm_name][m], arm_world_agg[ref_arm][m])
            out_tbl[arm_name][m] = comp
            if m == "overall_return":
                raw_primary[arm_name] = comp["p_exact"]
            else:
                raw_secondary[(arm_name, m)] = comp["p_exact"]
    holm_p = holm_bonferroni_adjust(raw_primary)
    bh_p = benjamini_hochberg_adjust(raw_secondary)
    for arm_name in others:
        out_tbl[arm_name]["overall_return"]["p_holm"] = round(holm_p[arm_name], 6)
        for m in STUDY_METRICS:
            if m != "overall_return":
                out_tbl[arm_name][m]["p_fdr"] = round(bh_p[(arm_name, m)], 6)
    return out_tbl


def run_compact_study(
    *,
    device: torch.device,
    evo_gens: int,
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    num_neurons: int,
    n_reps: int,
    out_path: Path,
    verify_res: dict[str, Any],
    ckpt_path: Path | None = DEFAULT_CKPT_PATH,
    resume: bool = True,
) -> dict[str, Any]:
    """Train all 6 compact arms x 5 seeds, evaluate blind n=20 + full live control suite."""
    t_total_start = time.perf_counter()
    eval_seeds = list(EVAL_WORLD_SEEDS)
    n_eval = len(eval_seeds)
    b_eval = n_eval * n_reps
    cfg = make_world_config()
    eval_worlds_cache: dict[tuple[float, bool], MixedHorizonRevisitWorld] = {}

    ckpt_meta = {
        "proto": "minimal_compact_5seed_v1",
        "arms": [(a.name, a.dim) for a in COMPACT_ARMS],
        "train_seeds": list(COMPACT_TRAIN_SEEDS),
        "evo_gens": int(evo_gens),
        "init_pop": int(init_pop),
        "pop_pairs": int(pop_pairs),
        "birth_reps": int(birth_reps),
        "num_neurons": int(num_neurons),
        "n_eval_reps": int(n_reps),
    }
    completed: dict[tuple[str, int], dict[str, Any]] = {}
    if resume and ckpt_path is not None and ckpt_path.is_file():
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if loaded.get("meta") == ckpt_meta:
            completed = loaded.get("completed", {})
            print(f"\nResuming from {ckpt_path} ({len(completed)} runs)", flush=True)
        else:
            print(f"\nIgnoring incompatible ckpt {ckpt_path}", flush=True)

    arm_genomes: dict[str, dict[int, torch.Tensor]] = {}
    arm_eval_rewards: dict[str, dict[int, torch.Tensor]] = {}
    arm_train_logs: dict[str, Any] = {}
    arm_seed_world_metrics: dict[str, dict[int, list[dict[str, float]]]] = {}
    arm_seed_means: dict[str, dict[int, dict[str, Any]]] = {}
    arm_world_agg: dict[str, dict[str, list[float]]] = {}
    arm_summary_ci95: dict[str, dict[str, Any]] = {}
    arm_best_dev_summary: dict[str, Any] = {}

    for spec in COMPACT_ARMS:
        print(f"\n=== Compact Arm: {spec.name} (dim={spec.dim}, mode={spec.mode}) ===", flush=True)
        arm_genomes[spec.name] = {}
        arm_eval_rewards[spec.name] = {}
        arm_train_logs[spec.name] = {}
        arm_seed_world_metrics[spec.name] = {}
        arm_seed_means[spec.name] = {}

        for tr_seed in COMPACT_TRAIN_SEEDS:
            c_key = (spec.name, int(tr_seed))
            if c_key in completed:
                rec = completed[c_key]
                genome = rec["genome"].clone()
                tlog = rec["tlog"]
                per_world = rec["per_world"]
                eval_r = rec["eval_r"].to(device=device)
                tag = "ckpt"
            else:
                genome, tlog = train_compact_seed(
                    spec=spec,
                    train_seed=tr_seed,
                    evo_gens=evo_gens,
                    init_pop=init_pop,
                    pop_pairs=pop_pairs,
                    birth_reps=birth_reps,
                    num_neurons=num_neurons,
                    device=device,
                )
                per_world, eval_r = evaluate_compact_on_eval(
                    spec=spec,
                    genome=genome,
                    train_seed=tr_seed,
                    num_neurons=num_neurons,
                    n_reps=n_reps,
                    device=device,
                    worlds_cache=eval_worlds_cache,
                    plastic=spec.plastic,
                )
                if ckpt_path is not None:
                    completed[c_key] = {
                        "genome": genome.detach().cpu(),
                        "tlog": tlog,
                        "per_world": per_world,
                        "eval_r": eval_r.detach().cpu(),
                    }
                    _save_ckpt_atomic({"meta": ckpt_meta, "completed": completed}, ckpt_path)
                tag = f"{tlog['train_sec']:.1f}s"

            arm_genomes[spec.name][tr_seed] = genome
            arm_eval_rewards[spec.name][tr_seed] = eval_r
            arm_train_logs[spec.name][str(tr_seed)] = {
                **tlog,
                "final_genome": [round(float(x), 5) for x in genome.tolist()],
            }
            arm_seed_world_metrics[spec.name][tr_seed] = per_world
            arm_seed_means[spec.name][tr_seed] = {
                m: round(float(np.mean([float(r[m]) for r in per_world if math.isfinite(float(r[m]))])), 5)
                for m in STUDY_METRICS
            }
            s_m = arm_seed_means[spec.name][tr_seed]
            print(
                f"  seed={tr_seed} [{tlog['selected_stage']}] train={tag} dev={tlog['final_dev_score']:+.4f} | eval20: "
                f"ret={_fmt4(s_m['overall_return'], signed=True)} era0={_fmt4(s_m['era0_late_acc'])} "
                f"delay={_fmt4(s_m['delay_commit_acc'])} long={_fmt4(s_m['long_delay_commit_acc'])} "
                f"rev4={_fmt4(s_m['revisit_first4_acc'])} probe={_fmt4(s_m['probe_efficiency'], signed=True)}",
                flush=True,
            )

        arm_world_agg[spec.name] = {}
        arm_summary_ci95[spec.name] = {}
        for m in STUDY_METRICS:
            w_vals = [
                float(
                    np.mean(
                        [
                            float(arm_seed_world_metrics[spec.name][s][w_i][m])
                            for s in COMPACT_TRAIN_SEEDS
                            if math.isfinite(float(arm_seed_world_metrics[spec.name][s][w_i][m]))
                        ]
                    )
                )
                for w_i in range(n_eval)
            ]
            arm_world_agg[spec.name][m] = w_vals
            arm_summary_ci95[spec.name][m] = _summarize_vector(w_vals)

        best_dev_seed = max(
            COMPACT_TRAIN_SEEDS, key=lambda s: float(arm_train_logs[spec.name][str(s)]["final_dev_score"])
        )
        best_rows = arm_seed_world_metrics[spec.name][best_dev_seed]
        arm_best_dev_summary[spec.name] = {
            "best_dev_seed": int(best_dev_seed),
            "dev_score": arm_train_logs[spec.name][str(best_dev_seed)]["final_dev_score"],
            "metrics_ci95": {m: _summarize_vector([float(r[m]) for r in best_rows]) for m in STUDY_METRICS},
        }

    seed_level_stats = _build_seed_level_stats(arm_seed_means)
    paired_vs_bridge = _paired_world_table(arm_world_agg, ref_arm="Combo_homo_noE_20")
    paired_vs_c16 = _paired_world_table(arm_world_agg, ref_arm="Compact_16")

    # Complete 9-control live stress & causal suite on EVERY arm x 5 seeds
    print("\n=== Complete 9-Control Live Stress & Causal Battery (All 6 Arms x 5 Seeds x 20 Worlds) ===", flush=True)
    les_mask_25 = torch.ones((b_eval, num_neurons), dtype=torch.float32, device=device)
    les_mask_25[:, : num_neurons // 4] = 0.0
    les_mask_zero = torch.zeros((b_eval, num_neurons), dtype=torch.float32, device=device)
    control_specs = (
        ("zero_plasticity", "intact_minus_ctrl", dict(plastic=False)),
        ("shuffle_reward", "intact_minus_ctrl", dict(plastic=True, use_shuf=True)),
        ("zero_sensory", "intact_minus_ctrl", dict(plastic=True, omit_sensory=True)),
        ("zero_h_wait", "intact_minus_ctrl", dict(plastic=True, zero_h_wait=True)),
        ("tax_neg005", "ctrl_minus_intact", dict(plastic=True, reward_offset=-0.05)),
        ("silent_omission_0", "ctrl_minus_intact", dict(plastic=True, silent_miss=True)),
        ("lesion_25pct", "ctrl_minus_intact", dict(plastic=True, use_les25=True)),
        ("zeroshot_scale_N128", "ctrl_minus_intact", dict(plastic=True, num_neurons_override=128)),
    )

    live_controls: dict[str, Any] = {}
    for spec in COMPACT_ARMS:
        nm = spec.name
        arm_cc: dict[str, Any] = {}
        for ctrl_name, diff_dir, ctrl_kw in control_specs:
            per_seed_rows: list[list[dict[str, float]]] = []
            per_seed_means_ctrl: dict[str, Any] = {}
            for tr_seed in COMPACT_TRAIN_SEEDS:
                genome = arm_genomes[nm][tr_seed]
                kw: dict[str, Any] = {
                    "spec": spec,
                    "genome": genome,
                    "train_seed": tr_seed,
                    "num_neurons": int(ctrl_kw.get("num_neurons_override", num_neurons)),
                    "n_reps": n_reps,
                    "device": device,
                    "worlds_cache": eval_worlds_cache,
                    "plastic": bool(ctrl_kw.get("plastic", True)),
                    "reward_offset": float(ctrl_kw.get("reward_offset", 0.0)),
                    "silent_miss": bool(ctrl_kw.get("silent_miss", False)),
                    "omit_sensory": bool(ctrl_kw.get("omit_sensory", False)),
                    "zero_h_wait": bool(ctrl_kw.get("zero_h_wait", False)),
                }
                if ctrl_kw.get("use_les25", False):
                    kw["lesion_mask"] = les_mask_25
                if ctrl_kw.get("use_shuf", False):
                    perm_gen = torch.Generator(device="cpu").manual_seed(700_000 + int(tr_seed))
                    t_perm = torch.randperm(cfg.total_ticks, generator=perm_gen).to(device)
                    kw["shuffled_rewards"] = arm_eval_rewards[nm][tr_seed][t_perm].contiguous()
                rows_c, _ = evaluate_compact_on_eval(**kw)
                per_seed_rows.append(rows_c)
                sm_c = {
                    m: round(float(np.mean([float(r[m]) for r in rows_c if math.isfinite(float(r[m]))])), 5)
                    for m in KEY_CONTROL_METRICS
                }
                if ctrl_name == "tax_neg005":
                    sm_c["adj_overall_return"] = round(sm_c["overall_return"] + 0.05, 5)
                per_seed_means_ctrl[str(tr_seed)] = sm_c

            ctrl_agg: dict[str, list[float]] = {
                m: [
                    float(
                        np.mean(
                            [
                                float(per_seed_rows[s_i][w_i][m])
                                for s_i in range(len(COMPACT_TRAIN_SEEDS))
                                if math.isfinite(float(per_seed_rows[s_i][w_i][m]))
                            ]
                        )
                    )
                    for w_i in range(n_eval)
                ]
                for m in KEY_CONTROL_METRICS
            }
            ctrl_summary = {m: _summarize_vector(ctrl_agg[m]) for m in KEY_CONTROL_METRICS}
            if ctrl_name == "tax_neg005":
                adj_vals = [v + 0.05 for v in ctrl_agg["overall_return"]]
                ctrl_summary["adj_overall_return"] = _summarize_vector(adj_vals)
                diff_dict = {
                    m: _paired_comparison(
                        adj_vals if m == "overall_return" else ctrl_agg[m],
                        arm_world_agg[nm][m],
                    )
                    for m in KEY_CONTROL_METRICS
                }
            elif diff_dir == "intact_minus_ctrl":
                diff_dict = {m: _paired_comparison(arm_world_agg[nm][m], ctrl_agg[m]) for m in KEY_CONTROL_METRICS}
            else:
                diff_dict = {m: _paired_comparison(ctrl_agg[m], arm_world_agg[nm][m]) for m in KEY_CONTROL_METRICS}

            arm_cc[ctrl_name] = {
                "summary": ctrl_summary,
                "seed_means": per_seed_means_ctrl,
                "paired_vs_std": diff_dict,
            }

        # 9) brain_dead (lesion_mask = 0 -> logits == 0.0 strictly)
        bd_max_logits = []
        w_bd = eval_worlds_cache[(0.0, False)]
        for tr_seed in COMPACT_TRAIN_SEEDS:
            bd_res = _rollout_compact(
                spec=spec,
                raw_genomes=arm_genomes[nm][tr_seed][None, :].expand(b_eval, spec.dim).contiguous(),
                worlds=w_bd,
                birth_seeds=[920_000 + tr_seed * 100 + k for k in range(b_eval)],
                gumbel_stream=sample_gumbel_stream(cfg.total_ticks, b_eval, cfg.action_dim, seed=960_000 + tr_seed, device=device),
                num_neurons=num_neurons,
                device=device,
                plastic=True,
                lesion_mask=les_mask_zero,
            )
            bd_max_logits.append(float(bd_res["max_abs_logit"]))
        arm_cc["brain_dead_max_abs_logit"] = float(max(bd_max_logits))
        live_controls[nm] = arm_cc
        print(
            f"  [{nm:17s}] std={_fmt4(arm_summary_ci95[nm]['overall_return']['mean'], signed=True)} | "
            f"zp={_fmt4(arm_cc['zero_plasticity']['summary']['overall_return']['mean'], signed=True)} "
            f"sr={_fmt4(arm_cc['shuffle_reward']['summary']['overall_return']['mean'], signed=True)} "
            f"zs={_fmt4(arm_cc['zero_sensory']['summary']['overall_return']['mean'], signed=True)} "
            f"zhW_e0={_fmt4(arm_cc['zero_h_wait']['summary']['era0_late_acc']['mean'])} "
            f"taxAdj={_fmt4(arm_cc['tax_neg005']['summary']['adj_overall_return']['mean'], signed=True)} "
            f"sil_dl={_fmt4(arm_cc['silent_omission_0']['summary']['delay_commit_acc']['mean'])} "
            f"les25={_fmt4(arm_cc['lesion_25pct']['summary']['overall_return']['mean'], signed=True)} "
            f"N128={_fmt4(arm_cc['zeroshot_scale_N128']['summary']['overall_return']['mean'], signed=True)} "
            f"(pr={_fmt4(arm_cc['zeroshot_scale_N128']['summary']['probe_efficiency']['mean'], signed=True)}) "
            f"bd={arm_cc['brain_dead_max_abs_logit']:.1e}",
            flush=True,
        )

    out = {
        "study": "minimal_compact_compression_5seed_20world_v1",
        "config": {
            "dev_world_seeds": list(DEV_WORLD_SEEDS),
            "eval_world_seeds": eval_seeds,
            "train_seeds": list(COMPACT_TRAIN_SEEDS),
            "evo_gens": int(evo_gens),
            "init_pop": int(init_pop),
            "pop_pairs": int(pop_pairs),
            "birth_reps": int(birth_reps),
            "num_neurons": int(num_neurons),
            "n_eval_reps": int(n_reps),
            "n_boot_ci": N_BOOT_CI,
            "study_metrics": list(STUDY_METRICS),
            "higher_is_better": {k: v for k, v in HIGHER_IS_BETTER.items() if k in STUDY_METRICS},
        },
        "preflight_verify": verify_res,
        "arms": [dataclasses.asdict(a) for a in COMPACT_ARMS],
        "train_logs": arm_train_logs,
        "seed_means": {arm: {str(k): v for k, v in d.items()} for arm, d in arm_seed_means.items()},
        "seed_level_stats": seed_level_stats,
        "summary_ci95": arm_summary_ci95,
        "best_dev_seed_summary_ci95": arm_best_dev_summary,
        "paired_vs_Combo_homo_noE_20": paired_vs_bridge,
        "paired_vs_Compact_16": paired_vs_c16,
        "live_controls_and_stress": live_controls,
        "total_wall_seconds": round(time.perf_counter() - t_total_start, 2),
    }
    _save_json_atomic(out, out_path)
    if ckpt_path is not None and ckpt_path.is_file():
        ckpt_path.unlink(missing_ok=True)
    print(f"\nSaved finite compact study JSON -> {out_path} ({out['total_wall_seconds']:.1f}s)", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="5-seed minimal compact compression & reservoir control study.")
    parser.add_argument("--verify", action="store_true", help="Run NVRTC equivalence, perm, tax, lesion & speed checks.")
    parser.add_argument("--run", action="store_true", help="Run full 6-arm x 5-seed x 20-eval-world study.")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device (default: cuda).")
    parser.add_argument("--evo-gens", type=int, default=COMPACT_EVO_GENS, help="Uniform SNES generations.")
    parser.add_argument("--init-pop", type=int, default=DEFAULT_INIT_POP, help="InitPop random exploration count.")
    parser.add_argument("--pop-pairs", type=int, default=DEFAULT_POP_PAIRS, help="Antithetic pair count.")
    parser.add_argument("--birth-reps", type=int, default=DEFAULT_BIRTH_REPS, help="Birth reps per dev world.")
    parser.add_argument("--neurons", type=int, default=DEFAULT_NEURONS, help="Internal neurons N during training.")
    parser.add_argument("--eval-reps", type=int, default=DEFAULT_EVAL_REPS, help="Birth reps per blind eval world.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output JSON path.")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT_PATH, help="Incremental resume checkpoint path.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing ckpt and train from scratch.")
    args = parser.parse_args()

    if not args.verify and not args.run:
        parser.error("Must pass --verify and/or --run")

    dev = torch.device(args.device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    total_b = (1 + 2 * int(args.pop_pairs)) * int(args.birth_reps) * len(DEV_WORLD_SEEDS)
    verify_res = run_verify(dev, total_batch_B=total_b)
    print("\nCOMPACT PREFLIGHT VERIFY PASSED:")
    print(json.dumps(verify_res, indent=2), flush=True)

    if args.run:
        run_compact_study(
            device=dev,
            evo_gens=args.evo_gens,
            init_pop=args.init_pop,
            pop_pairs=args.pop_pairs,
            birth_reps=args.birth_reps,
            num_neurons=args.neurons,
            n_reps=args.eval_reps,
            out_path=args.out,
            verify_res=verify_res,
            ckpt_path=args.ckpt,
            resume=not args.no_resume,
        )


if __name__ == "__main__":
    main()
