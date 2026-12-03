"""Controlled 5-seed extreme 8-parameter no-recurrence floor study (`NoRec_8_diag`).

Tests whether stripping ALL internal recurrence (`W_init[I<-I] = 0`, `valid[I<-I] = 0`),
ALL action efference (`W_init[I<-M] = 0`, `valid[I<-M] = 0`), initial readout weights
(`W_init[M<-I] = 0`), and ALL internal plasticity (`lr[I<-*] = 0`) down to an 8-parameter
single-node gated memory + linear readout system (`NoRec_8_diag`, fixed `T=0.05`)
matches `ReadoutOnly_12` and `Compact_15_fixT` across:
  1. Primary blind Exp 1 (`MixedHorizonRevisitWorld`, `n=20` EVAL worlds x 4 birth reps x 5 seeds).
  2. Complete 9-control live causal & stress battery.
  3. Full OOD stress triad across all 3 arms:
     - Zero-shot Exp 2 (`MultiScaleCausalWorld`, `delay_choices=(1,2,4)`, `T=840`).
     - 4x long-lifetime (`MixedHorizonRevisitWorld`, `T=3,060`) + end-of-episode `W_d` saturation.
     - Zero-shot scaling curve (`N in {32, 48, 64, 96, 128}`).
"""

from __future__ import annotations

import argparse
import dataclasses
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
    _assert_finite_json,
    _fmt4,
    _paired_comparison,
    _permute_state_and_params,
    _save_ckpt_atomic,
    _save_json_atomic,
    _summarize_vector,
    make_world_config,
    step_minimal_pytorch,
)
from experiments.genomic_agent.minimal_compact_study import (
    COMPACT_ARM_BY_NAME,
    COMPACT_EVO_GENS,
    COMPACT_TRAIN_SEEDS,
    KEY_CONTROL_METRICS,
    SEED_SUMMARY_METRICS,
    _sample_crn_birth_draws,
    init_compact_batch,
)
from experiments.genomic_agent.minimal_cuda_kernel import minimal_nvrtc_step, minimal_nvrtc_world_step
from experiments.genomic_agent.multi_scale_world import MultiScaleCausalWorld, MultiScaleWorldConfig
from experiments.genomic_agent.organism import sample_gumbel_stream
from experiments.genomic_agent.v3_organism import (
    MixedHorizonRevisitConfig,
    MixedHorizonRevisitWorld,
    compute_v3_per_world_metrics,
)
from experiments.genomic_agent.v3_run_experiments import HIGHER_IS_BETTER
from experiments.genomic_agent.world import DEV_WORLD_SEEDS, EVAL_WORLD_SEEDS

REPO_ROOT = Path(__file__).resolve().parents[2]
_EVIDENCE_COMPACT_JSON = REPO_ROOT / "docs" / "evidence" / "minimal-graph-v1" / "minimal_compact_study_20seed.json"
_LEGACY_COMPACT_JSON = REPO_ROOT / "data" / "genomic-agent-v3" / "minimal_compact_study_20seed.json"
COMPACT_JSON_PATH = _EVIDENCE_COMPACT_JSON if _EVIDENCE_COMPACT_JSON.is_file() else _LEGACY_COMPACT_JSON
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "genomic-agent-v3" / "minimal_floor_study_20seed.json"
DEFAULT_CKPT_PATH = REPO_ROOT / "data" / "genomic-agent-v3" / "minimal_floor_ckpt.pt"

FLOOR_ARMS: tuple[str, ...] = ("NoRec_8_diag", "ReadoutOnly_12", "Compact_15_fixT")
NOREC8_DIM: int = 8
NOREC8_FIXED_TEMP: float = 0.05
EXP2_METRICS: tuple[str, ...] = (
    "overall_return",
    "era0_late_acc",
    "delay_commit_acc",
    "revisit_first4_acc",
    "probe_efficiency",
)
LONG4X_ERA_LENGTHS: tuple[int, int, int, int, int, int] = (720, 600, 380, 600, 380, 380)
LONG4X_LATE_START: int = 1700  # Exact start of eras 3..5 (`720 + 600 + 380 = 1700`)
SCALE_NEURONS: tuple[int, ...] = (32, 48, 64, 96, 128)
WD_SAT_THRESHOLD: float = 2.99


def make_norec8_init_center() -> torch.Tensor:
    """Neutral init center matching `make_compact_init_center` (`lr_MI` centered at 0.0)."""
    return torch.tensor(
        [
            -1.0,  # 0: w_a
            0.5,   # 1: w_c
            -1.0,  # 2: init_std_IS
            0.0,   # 3: lr_MI (zero-centered)
            0.8,   # 4: gamma
            -1.5,  # 5: v_lr
            -2.0,  # 6: rho_0
            -1.5,  # 7: ema
        ],
        dtype=torch.float32,
    )


def decode_norec8_params(raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode `(..., 8)` `NoRec_8_diag` genomes into physical scalars (identical bounds to Study 2)."""
    if int(raw_g.shape[-1]) != NOREC8_DIM:
        raise ValueError(f"NoRec_8_diag expects dim={NOREC8_DIM}, got {raw_g.shape[-1]}")
    return {
        "w_a0": raw_g[..., 0],
        "w_c0": raw_g[..., 1],
        "init_std_IS": 2.80 * torch.sigmoid(raw_g[..., 2]),
        "lr_raw_MI": raw_g[..., 3],
        "gamma": 0.96 * torch.sigmoid(raw_g[..., 4]),
        "v_lr": 0.40 * torch.sigmoid(raw_g[..., 5]),
        "rho_0": 0.25 * torch.sigmoid(raw_g[..., 6]),
        "ema_alpha": 0.25 * torch.sigmoid(raw_g[..., 7]),
        "temp": torch.full_like(raw_g[..., 0], NOREC8_FIXED_TEMP),
    }


def init_norec8_batch(
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor | None], dict[str, torch.Tensor]]:
    """Construct strict no-recurrence (`valid` only on `I<-S` & `M<-I`, `W_init[M<-I]=0`) batch."""
    b_size = int(raw_genomes.shape[0])
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")

    v_tot = port_dim + num_neurons + action_dim
    s_sl = slice(0, port_dim)
    i_sl = slice(port_dim, port_dim + num_neurons)
    m_sl = slice(port_dim + num_neurons, v_tot)

    dec = decode_norec8_params(raw_genomes.to(device=device, dtype=torch.float32))
    _z_unused, _u_unused, g_w = _sample_crn_birth_draws(
        birth_seeds, num_neurons=num_neurons, v_tot=v_tot, collapse_homo=False, device=device
    )

    valid = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
    valid[:, i_sl, s_sl] = 1.0
    valid[:, m_sl, i_sl] = 1.0

    rsqrt_s = torch.rsqrt(torch.full((1, 1, 1), float(port_dim), dtype=torch.float32, device=device))
    w_init = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
    w_init[:, i_sl, s_sl] = (g_w[:, i_sl, s_sl] * dec["init_std_IS"][:, None, None]) * rsqrt_s

    lr_mi = (20.0 * torch.tanh(0.30 * dec["lr_raw_MI"]))[:, None, None] / float(num_neurons)
    lr_mat = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
    lr_mat[:, m_sl, i_sl] = lr_mi * valid[:, m_sl, i_sl]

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


def init_arm_batch(
    arm_name: str,
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor | None], dict[str, torch.Tensor]]:
    """Unified state/param dispatcher for `NoRec_8_diag`, `ReadoutOnly_12`, and `Compact_15_fixT`."""
    if arm_name == "NoRec_8_diag":
        return init_norec8_batch(
            raw_genomes=raw_genomes,
            birth_seeds=birth_seeds,
            port_dim=port_dim,
            num_neurons=num_neurons,
            action_dim=action_dim,
            device=device,
        )
    return init_compact_batch(
        spec=COMPACT_ARM_BY_NAME[arm_name],
        raw_genomes=raw_genomes,
        birth_seeds=birth_seeds,
        port_dim=port_dim,
        num_neurons=num_neurons,
        action_dim=action_dim,
        device=device,
    )


def _rollout_arm(
    *,
    arm_name: str,
    raw_genomes: torch.Tensor,
    worlds: Any,
    birth_seeds: list[int],
    gumbel_stream: torch.Tensor | None,
    num_neurons: int,
    device: torch.device,
    plastic: bool = True,
    deterministic: bool = False,
    lesion_mask: torch.Tensor | None = None,
    record_metrics: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    zero_h_wait: bool = False,
    collect_wd_stats: bool = False,
) -> dict[str, Any]:
    """Run one complete episode for any floor-study arm across MixedHorizon or MultiScale worlds."""
    cfg = worlds.config
    t_total = int(worlds.total_ticks)
    b_size = int(raw_genomes.shape[0])

    sb, pb = init_arm_batch(
        arm_name,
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
        isinstance(worlds, MixedHorizonRevisitWorld)
        and (not record_metrics)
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
            use_gate=True,
            use_elig=False,
            use_ema=True,
            use_syn_v=True,
            single_w=False,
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
                if "delay_len" in info:
                    records["delay_len"][t].copy_(info["delay_len"])
            prev_reward = shuffled_rewards[t] if shuffled_rewards is not None else env_reward

    out: dict[str, Any] = {
        "overall_return_per_org": (reward_sum / float(t_total)).detach().cpu().numpy(),
        "max_abs_logit": max_abs_logit,
    }
    if records is not None:
        out["per_world_metrics"] = compute_v3_per_world_metrics(worlds, records)
        out["rewards_tensor"] = records["reward"]
    if collect_wd_stats:
        w_d = sb["W_d"]
        valid = pb["valid"]
        assert w_d is not None
        p_dim = int(cfg.port_dim)
        i_sl = slice(p_dim, p_dim + num_neurons)
        m_sl = slice(p_dim + num_neurons, p_dim + num_neurons + int(cfg.action_dim))

        wd_mi = w_d[:, m_sl, i_sl]
        val_mi = (valid[:, m_sl, i_sl] > 0.0)
        wd_int = w_d[:, i_sl, :]
        val_int = (valid[:, i_sl, :] > 0.0)
        val_all = (valid > 0.0)

        readout_rms = float(torch.sqrt((wd_mi * wd_mi).mean()).item())
        readout_max = float(wd_mi.abs().max().item())
        int_cnt = max(1, int(val_int.sum().item()))
        int_rms = float(torch.sqrt(((wd_int * wd_int) * val_int.to(torch.float32)).sum() / float(int_cnt)).item())
        int_max = float((wd_int.abs() * val_int.to(torch.float32)).max().item()) if int(val_int.sum().item()) > 0 else 0.0
        all_cnt = max(1, int(val_all.sum().item()))
        sat_edges = int(((w_d.abs() >= WD_SAT_THRESHOLD) & val_all).sum().item())
        sat_frac = float(sat_edges) / float(all_cnt)
        mi_sat_frac = float(((wd_mi.abs() >= WD_SAT_THRESHOLD) & val_mi).sum().item()) / float(max(1, int(val_mi.sum().item())))
        max_any_wd = float((w_d.abs() * val_all.to(torch.float32)).max().item())
        out["wd_stats"] = {
            "readout_rms": readout_rms,
            "readout_max": readout_max,
            "internal_rms": int_rms,
            "internal_max": int_max,
            "sat_edge_frac": sat_frac,
            "readout_sat_frac": mi_sat_frac,
            "any_saturated": bool(max_any_wd >= WD_SAT_THRESHOLD),
        }
    return out


def _eval_norec8_on_dev(
    *,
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

    batched_genomes = cand_vecs[:, None, :].expand(c_tot, w_per_cand, NOREC8_DIM).reshape(b_tot, NOREC8_DIM).contiguous()
    b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(c_tot) for bs in birth_seeds_reps for w_idx in range(n_dev)]
    g_unit = torch.cat(gumbel_unit_by_rep, dim=1)
    g_full = g_unit[:, None, :, :].expand(cfg.total_ticks, c_tot, w_per_cand, cfg.action_dim).reshape(
        cfg.total_ticks, b_tot, cfg.action_dim
    ).contiguous()

    res = _rollout_arm(
        arm_name="NoRec_8_diag",
        raw_genomes=batched_genomes,
        worlds=worlds,
        birth_seeds=b_seeds_flat,
        gumbel_stream=g_full,
        num_neurons=num_neurons,
        device=device,
        plastic=True,
    )
    return torch.tensor(res["overall_return_per_org"], dtype=torch.float32).reshape(c_tot, w_per_cand).mean(dim=-1)


def train_norec8_seed(
    *,
    train_seed: int,
    evo_gens: int,
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    num_neurons: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Train `NoRec_8_diag` via identical CRN Init256 + Antithetic Adam-SNES + DEV selection."""
    cfg = make_world_config()
    n_dev = len(DEV_WORLD_SEEDS)
    n_off = 2 * int(pop_pairs)
    chunk_cands = 1 + n_off

    rng = torch.Generator(device="cpu").manual_seed(10_000 + int(train_seed) * 131 + 7)
    worlds_cache: dict[int, MixedHorizonRevisitWorld] = {}
    center_init = make_norec8_init_center()

    t_start = time.perf_counter()
    init_cands = center_init[None, :] + 0.90 * torch.randn((init_pop, NOREC8_DIM), generator=rng, dtype=torch.float32)
    init_cands[0].copy_(center_init)
    init_b_seeds = [5_000 + int(train_seed) * 100 + r * 101 for r in range(birth_reps)]
    g_init_unit = [
        sample_gumbel_stream(cfg.total_ticks, n_dev, cfg.action_dim, seed=30_000 + int(train_seed) * 100 + r, device=device)
        for r in range(birth_reps)
    ]
    init_scores = torch.cat(
        [
            _eval_norec8_on_dev(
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

        z_half = torch.randn((int(pop_pairs), NOREC8_DIM), generator=rng, dtype=torch.float32)
        eps = torch.cat([z_half, -z_half], dim=0)
        all_cands = torch.cat([center[None, :], center[None, :] + sigma * eps], dim=0)

        gen_b_seeds = [20_000 + int(train_seed) * 10_000 + (gen + 1) * 29 + r * 101 for r in range(birth_reps)]
        g_gen_unit = [
            sample_gumbel_stream(
                cfg.total_ticks, n_dev, cfg.action_dim, seed=200_000 + int(train_seed) * 10_000 + gen * 10 + r, device=device
            )
            for r in range(birth_reps)
        ]
        cand_scores = _eval_norec8_on_dev(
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
    sel_scores = _eval_norec8_on_dev(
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


def _evaluate_arm_mixed(
    *,
    arm_name: str,
    genome: torch.Tensor,
    train_seed: int,
    num_neurons: int,
    n_reps: int,
    device: torch.device,
    worlds_cache: dict[tuple[Any, ...], MixedHorizonRevisitWorld],
    config_override: MixedHorizonRevisitConfig | None = None,
    plastic: bool = True,
    reward_offset: float = 0.0,
    silent_miss: bool = False,
    lesion_mask: torch.Tensor | None = None,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    zero_h_wait: bool = False,
    collect_wd_stats: bool = False,
) -> tuple[list[dict[str, float]], torch.Tensor, dict[str, Any] | None]:
    """Blind `n=20` EVAL rollout on `MixedHorizonRevisitWorld` (supports std, controls, 4x, N-sweep)."""
    base_cfg = config_override if config_override is not None else make_world_config()
    cfg = dataclasses.replace(
        base_cfg,
        reward_offset=float(reward_offset),
        blind_miss_penalty=(0.0 if silent_miss else base_cfg.blind_miss_penalty),
        clear_miss_penalty=(0.0 if silent_miss else base_cfg.clear_miss_penalty),
    )
    eval_seeds = list(EVAL_WORLD_SEEDS)
    n_eval = len(eval_seeds)
    b_eval = n_eval * n_reps
    w_key = (cfg.era_lengths, float(cfg.reward_offset), bool(silent_miss))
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
    dim = int(genome.numel())
    res = _rollout_arm(
        arm_name=arm_name,
        raw_genomes=genome[None, :].expand(b_eval, dim).contiguous(),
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
        collect_wd_stats=collect_wd_stats,
    )
    rows: list[dict[str, Any]] = res["per_world_metrics"]
    rew_t = res["rewards_tensor"]  # (T, B)
    late_by_b = rew_t[LONG4X_LATE_START:].mean(dim=0).detach().cpu().numpy() if cfg.total_ticks > LONG4X_LATE_START else None

    per_seed_avg: list[dict[str, float]] = []
    for w_idx in range(n_eval):
        rep_idxs = [rep * n_eval + w_idx for rep in range(n_reps)]
        avg_row: dict[str, float] = {"world_seed": float(eval_seeds[w_idx])}
        for m in STUDY_METRICS:
            vals = [float(rows[ri][m]) for ri in rep_idxs if math.isfinite(float(rows[ri][m]))]
            avg_row[m] = float(np.mean(vals)) if vals else float("nan")
        if late_by_b is not None:
            avg_row["late_half_return"] = float(np.mean([float(late_by_b[ri]) for ri in rep_idxs]))
        per_seed_avg.append(avg_row)
    return per_seed_avg, rew_t, res.get("wd_stats")


def _evaluate_arm_exp2(
    *,
    arm_name: str,
    genome: torch.Tensor,
    train_seed: int,
    num_neurons: int,
    n_reps: int,
    device: torch.device,
    exp2_worlds: MultiScaleCausalWorld | None = None,
) -> tuple[list[dict[str, float]], MultiScaleCausalWorld]:
    """Blind zero-shot Exp 2 rollout on `MultiScaleCausalWorld(delay_choices=(1,2,4))` (`T=840`)."""
    cfg = MultiScaleWorldConfig(delay_choices=(1, 2, 4))
    eval_seeds = list(EVAL_WORLD_SEEDS)
    n_eval = len(eval_seeds)
    b_eval = n_eval * n_reps
    if exp2_worlds is None:
        exp2_worlds = MultiScaleCausalWorld(eval_seeds * n_reps, split="eval", config=cfg, device=device)

    birth_seeds = [
        900_000 + 1_000 * int(train_seed) + 10 * w_idx + rep
        for rep in range(n_reps)
        for w_idx in range(n_eval)
    ]
    g_eval = sample_gumbel_stream(
        cfg.total_ticks, b_eval, cfg.action_dim, seed=950_000 + int(train_seed), device=device
    )
    dim = int(genome.numel())
    res = _rollout_arm(
        arm_name=arm_name,
        raw_genomes=genome[None, :].expand(b_eval, dim).contiguous(),
        worlds=exp2_worlds,
        birth_seeds=birth_seeds,
        gumbel_stream=g_eval,
        num_neurons=num_neurons,
        device=device,
        plastic=True,
        record_metrics=True,
    )
    rows: list[dict[str, Any]] = res["per_world_metrics"]
    per_seed_avg: list[dict[str, float]] = []
    for w_idx in range(n_eval):
        rep_rows = [rows[rep * n_eval + w_idx] for rep in range(n_reps)]
        avg_row: dict[str, float] = {"world_seed": float(eval_seeds[w_idx])}
        for m in EXP2_METRICS:
            vals = [float(r[m]) for r in rep_rows if math.isfinite(float(r[m]))]
            avg_row[m] = float(np.mean(vals)) if vals else float("nan")
        per_seed_avg.append(avg_row)
    return per_seed_avg, exp2_worlds


def _aggregate_worlds(
    arm_seed_world_metrics: dict[str, dict[int, list[dict[str, float]]]],
    arm_name: str,
    metrics: tuple[str, ...],
    n_eval: int,
) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for m in metrics:
        out[m] = [
            float(
                np.mean(
                    [
                        float(arm_seed_world_metrics[arm_name][s][w_i][m])
                        for s in COMPACT_TRAIN_SEEDS
                        if math.isfinite(float(arm_seed_world_metrics[arm_name][s][w_i][m]))
                    ]
                )
            )
            for w_i in range(n_eval)
        ]
    return out


def _seed_level_table(
    arm_seed_means: dict[str, dict[int, dict[str, float]]],
    arms: tuple[str, ...],
    metrics: tuple[str, ...],
    ref_arms: tuple[str, ...] = ("Compact_15_fixT", "ReadoutOnly_12"),
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for nm in arms:
        s_rows = [arm_seed_means[nm][s] for s in COMPACT_TRAIN_SEEDS]
        n_conv = sum(
            1
            for r in s_rows
            if float(r["overall_return"]) > -0.115 and float(r["era0_late_acc"]) > 0.36
        )
        m_stats: dict[str, Any] = {"n_seeds": len(s_rows), "converged_count": int(n_conv)}
        for m in metrics:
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

    paired: dict[str, Any] = {}
    for ref in ref_arms:
        ref_key = f"vs_{ref}"
        paired[ref_key] = {}
        for nm in arms:
            if nm == ref:
                continue
            paired[ref_key][nm] = {
                m: _paired_comparison(
                    [float(arm_seed_means[nm][s][m]) for s in COMPACT_TRAIN_SEEDS],
                    [float(arm_seed_means[ref][s][m]) for s in COMPACT_TRAIN_SEEDS],
                )
                for m in metrics
            }
    return {"summary": summary, "paired_seed_n5": paired}


def _paired_world_table(
    arm_world_agg: dict[str, dict[str, list[float]]],
    *,
    arms: tuple[str, ...],
    ref_arm: str,
    metrics: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    out_tbl: dict[str, dict[str, Any]] = {}
    raw_primary: dict[str, float] = {}
    raw_secondary: dict[tuple[str, str], float] = {}
    others = [a for a in arms if a != ref_arm]
    for arm_name in others:
        out_tbl[arm_name] = {}
        for m in metrics:
            comp = _paired_comparison(arm_world_agg[arm_name][m], arm_world_agg[ref_arm][m])
            out_tbl[arm_name][m] = comp
            if m == "overall_return":
                raw_primary[arm_name] = comp["p_exact"]
            else:
                raw_secondary[(arm_name, m)] = comp["p_exact"]
    holm_p = holm_bonferroni_adjust(raw_primary)
    bh_p = benjamini_hochberg_adjust(raw_secondary) if raw_secondary else {}
    for arm_name in others:
        out_tbl[arm_name]["overall_return"]["p_holm"] = round(holm_p[arm_name], 6)
        for m in metrics:
            if m != "overall_return":
                out_tbl[arm_name][m]["p_fdr"] = round(bh_p[(arm_name, m)], 6)
    return out_tbl


def _load_study2_refs(compact_json: Path) -> tuple[dict[str, dict[int, torch.Tensor]], dict[str, Any]]:
    if not compact_json.is_file():
        raise FileNotFoundError(f"Missing Study 2 JSON: {compact_json}")
    saved = json.loads(compact_json.read_text(encoding="utf-8"))
    ref_genomes: dict[str, dict[int, torch.Tensor]] = {}
    for nm in ("ReadoutOnly_12", "Compact_15_fixT"):
        ref_genomes[nm] = {}
        for s in COMPACT_TRAIN_SEEDS:
            vec = saved["train_logs"][nm][str(s)]["final_genome"]
            ref_genomes[nm][s] = torch.tensor(vec, dtype=torch.float32)
    return ref_genomes, saved


def _decode_norec8_row(seed: int, genome: torch.Tensor, ret_eval: float) -> dict[str, float | int]:
    d = decode_norec8_params(genome)
    w_a = float(d["w_a0"])
    w_c = float(d["w_c0"])
    return {
        "seed": int(seed),
        "overall_return": round(float(ret_eval), 5),
        "w_a": round(w_a, 4),
        "alpha_0": round(float(torch.sigmoid(d["w_a0"])), 5),
        "alpha_at_s1": round(float(torch.sigmoid(d["w_a0"] + d["w_c0"] * 1.0)), 4),
        "alpha_at_s2": round(float(torch.sigmoid(d["w_a0"] + d["w_c0"] * 2.0)), 4),
        "w_c": round(w_c, 4),
        "init_std_IS": round(float(d["init_std_IS"]), 4),
        "lr_MI": round(float(20.0 * math.tanh(0.30 * float(d["lr_raw_MI"]))), 4),
        "gamma": round(float(d["gamma"]), 4),
        "v_lr": round(float(d["v_lr"]), 4),
        "rho_0": round(float(d["rho_0"]), 5),
        "ema_alpha": round(float(d["ema_alpha"]), 5),
        "temp": NOREC8_FIXED_TEMP,
    }


def run_verify(device: torch.device, *, compact_json: Path = COMPACT_JSON_PATH) -> dict[str, Any]:
    """Verify NoRec_8_diag NVRTC equivalence, zero-leakage, dual perm, tax, lesion & Study 2 repro."""
    cfg = make_world_config()
    p_dim, a_dim = cfg.port_dim, cfg.action_dim
    n_dev = len(DEV_WORLD_SEEDS)
    results: dict[str, Any] = {}
    gen_cpu = torch.Generator(device="cpu").manual_seed(242)

    # 1. NVRTC vs PyTorch equivalence across N in {32, 64, 128} + strict zero-leakage check
    max_logit_err = max_val_err = max_w_err = early_max_err = 0.0
    total_act_mismatch = 0
    zero_leak_max = 0.0
    wd_mi_max_nonzero = 0.0
    for n_neu, with_lesion in ((32, False), (64, True), (128, False)):
        b_sz = 4
        v_tot = p_dim + n_neu + a_dim
        i_sl = slice(p_dim, p_dim + n_neu)
        m_sl = slice(p_dim + n_neu, v_tot)

        raw_g = make_norec8_init_center()[None, :] + 0.50 * torch.randn(
            (b_sz, NOREC8_DIM), generator=gen_cpu, dtype=torch.float32
        )
        raw_g[:, 3] = 1.5  # Ensure active lr_MI during plasticity verification
        sb_c, pb_c = init_norec8_batch(
            raw_genomes=raw_g,
            birth_seeds=[100 + k for k in range(b_sz)],
            port_dim=p_dim,
            num_neurons=n_neu,
            action_dim=a_dim,
            device=device,
        )
        zero_leak_max = max(
            zero_leak_max,
            float(pb_c["valid"][:, i_sl, i_sl].abs().max().item()),
            float(pb_c["valid"][:, i_sl, m_sl].abs().max().item()),
            float(pb_c["W_init"][:, i_sl, i_sl].abs().max().item()),
            float(pb_c["W_init"][:, i_sl, m_sl].abs().max().item()),
            float(pb_c["W_init"][:, m_sl, i_sl].abs().max().item()),
            float(pb_c["lr_mat"][:, i_sl, :].abs().max().item()),
        )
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
                use_gate=True,
                use_elig=False,
                use_ema=True,
                use_syn_v=True,
                single_w=False,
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
        assert sb_c["W_d"] is not None
        zero_leak_max = max(zero_leak_max, float(sb_c["W_d"][:, : p_dim + n_neu, :].abs().max().item()))
        wd_mi_max_nonzero = max(wd_mi_max_nonzero, float(sb_c["W_d"][:, m_sl, i_sl].abs().max().item()))

    assert zero_leak_max == 0.0, f"NoRec_8_diag structural zero-leak failed: {zero_leak_max}"
    assert wd_mi_max_nonzero > 1e-4, f"Expected active M<-I plasticity, got {wd_mi_max_nonzero}"
    assert early_max_err < 1e-5, f"Early (t<=2) mismatch exceeded 1e-5: {early_max_err}"
    assert max(max_logit_err, max_val_err) < 1e-4 and max_w_err < 5e-4, (
        f"25-step mismatch: logits={max_logit_err}, val={max_val_err}, W_d={max_w_err}"
    )
    assert total_act_mismatch == 0, f"Action mismatches: {total_act_mismatch}"
    results["zero_leak_max"] = zero_leak_max
    results["readout_wd_max_after_25steps"] = round(wd_mi_max_nonzero, 6)
    results["nvrtc_vs_pytorch"] = {
        "early_3step_max_diff": early_max_err,
        "max_logit_diff": max_logit_err,
        "max_value_diff": max_val_err,
        "max_w_diff": max_w_err,
        "action_mismatches": total_act_mismatch,
    }

    # 2. Pure-FP32 dual permutation equivariance (0.0) on NoRec_8_diag
    port_perm = torch.tensor([7, 0, 11, 2, 9, 4, 1, 10, 3, 6, 8, 5], dtype=torch.long)
    action_perm = torch.tensor([3, 1, 4, 0, 2], dtype=torch.long)
    ap_dev = action_perm.to(device)
    raw_eq = make_norec8_init_center()[None, :] + 0.4 * torch.randn((n_dev, NOREC8_DIM), generator=gen_cpu, dtype=torch.float32)
    sb_o, pb_o = init_norec8_batch(
        raw_genomes=raw_eq, birth_seeds=list(range(200, 200 + n_dev)), port_dim=p_dim, num_neurons=64, action_dim=a_dim, device=device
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
    assert dmax == 0.0 and dmis == 0, f"Dual perm drift on NoRec_8_diag: diff={dmax}, mis={dmis}"
    results["dual_perm_max_diff"] = dmax

    # 3. Brain-dead & -0.05 tax convergence on NoRec_8_diag
    rg_t = make_norec8_init_center().to(device).unsqueeze(0).expand(2, NOREC8_DIM).clone()
    rg_t[:, 4] = math.log(5.0)  # gamma = 0.80 -> v_0* = -0.25
    rg_t[:, 5] = 2.0
    sb_t, pb_t = init_norec8_batch(
        raw_genomes=rg_t, birth_seeds=[301, 302], port_dim=p_dim, num_neurons=64, action_dim=a_dim, device=device
    )
    ob_t = {
        "action": torch.zeros((2,), dtype=torch.int64, device=device),
        "logits": torch.zeros((2, a_dim), dtype=torch.float32, device=device),
        "value": torch.zeros((2,), dtype=torch.float32, device=device),
    }
    les_zero = torch.zeros((2, 64), dtype=torch.float32, device=device)
    x_rand = torch.randn((2, p_dim), generator=gen_cpu, dtype=torch.float32).to(device)
    const_r = torch.full((2,), -0.05, dtype=torch.float32, device=device)
    max_bd = 0.0
    for t in range(cfg.total_ticks):
        minimal_nvrtc_step(
            b_size=2, port_dim=p_dim, num_neurons=64, action_dim=a_dim, t_step=t,
            plastic=True, use_gate=True, use_elig=False, use_ema=True, use_syn_v=True, single_w=False, deterministic=True,
            x_t=x_rand, prev_reward=const_r, gumbel_noise=None, lesion_mask=les_zero, state_bufs=sb_t, param_bufs=pb_t, out_bufs=ob_t,
        )
        max_bd = max(max_bd, float(ob_t["logits"].abs().max().item()))
    assert sb_t["v_0"] is not None
    tax_err = float((sb_t["v_0"] - (-0.25)).abs().max().item())
    assert max_bd == 0.0, f"Brain-dead leaked logits: {max_bd}"
    assert tax_err < 1e-5, f"-0.05 tax err: {tax_err}"
    results["brain_dead_max_logits"] = max_bd
    results["tax_neg005_err"] = tax_err

    # 4. 25% lesion survivor lr_mat shift == 0.0
    raw_l = make_norec8_init_center()[None, :] + 0.3 * torch.randn((4, NOREC8_DIM), generator=gen_cpu, dtype=torch.float32)
    sb_l, pb_l = init_norec8_batch(
        raw_genomes=raw_l, birth_seeds=[401, 402, 403, 404], port_dim=p_dim, num_neurons=64, action_dim=a_dim, device=device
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

    # 5. Reference reproducibility check against Study 2 Compact_15_fixT seed 0 (< 1e-5)
    ref_genomes, saved_s2 = _load_study2_refs(compact_json)
    w_cache: dict[tuple[Any, ...], MixedHorizonRevisitWorld] = {}
    rows_ref, _, _ = _evaluate_arm_mixed(
        arm_name="Compact_15_fixT",
        genome=ref_genomes["Compact_15_fixT"][0],
        train_seed=0,
        num_neurons=DEFAULT_NEURONS,
        n_reps=DEFAULT_EVAL_REPS,
        device=device,
        worlds_cache=w_cache,
    )
    repro_ret = float(np.mean([float(r["overall_return"]) for r in rows_ref]))
    saved_ret = float(saved_s2["seed_means"]["Compact_15_fixT"]["0"]["overall_return"])
    repro_diff = abs(repro_ret - saved_ret)
    assert repro_diff < 1e-5, f"Study 2 Compact_15_fixT seed 0 mismatch: {repro_ret} vs {saved_ret}"
    results["study2_compact15_seed0_repro_diff"] = round(repro_diff, 8)
    return results


def run_floor_study(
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
    compact_json: Path = COMPACT_JSON_PATH,
    ckpt_path: Path | None = DEFAULT_CKPT_PATH,
    resume: bool = True,
) -> dict[str, Any]:
    """Train NoRec_8_diag x 5 seeds and benchmark all 3 arms across Exp 1, 9 controls & OOD triad."""
    t_total_start = time.perf_counter()
    eval_seeds = list(EVAL_WORLD_SEEDS)
    n_eval = len(eval_seeds)
    b_eval = n_eval * n_reps
    cfg = make_world_config()
    ref_genomes, saved_s2 = _load_study2_refs(compact_json)
    worlds_cache: dict[tuple[Any, ...], MixedHorizonRevisitWorld] = {}

    ckpt_meta = {
        "proto": "minimal_floor_5seed_v1",
        "arms": list(FLOOR_ARMS),
        "train_seeds": list(COMPACT_TRAIN_SEEDS),
        "evo_gens": int(evo_gens),
        "init_pop": int(init_pop),
        "pop_pairs": int(pop_pairs),
        "birth_reps": int(birth_reps),
        "num_neurons": int(num_neurons),
        "n_eval_reps": int(n_reps),
    }
    ckpt_state: dict[str, Any] = {}
    if resume and ckpt_path is not None and ckpt_path.is_file():
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if loaded.get("meta") == ckpt_meta:
            ckpt_state = loaded.get("state", {})
            print(f"\nResuming from {ckpt_path} ({len(ckpt_state)} cached items)", flush=True)
        else:
            print(f"\nIgnoring incompatible ckpt {ckpt_path}", flush=True)

    def _ckpt_save() -> None:
        if ckpt_path is not None:
            _save_ckpt_atomic({"meta": ckpt_meta, "state": ckpt_state}, ckpt_path)

    # Phase 1: Train NoRec_8_diag (5 seeds) and evaluate all 3 arms on blind Exp 1 (N=64)
    print("\n=== Phase 1: NoRec_8_diag 5-Seed Training + Blind Exp 1 Eval (N=64) ===", flush=True)
    arm_genomes: dict[str, dict[int, torch.Tensor]] = {
        "NoRec_8_diag": {},
        "ReadoutOnly_12": ref_genomes["ReadoutOnly_12"],
        "Compact_15_fixT": ref_genomes["Compact_15_fixT"],
    }
    exp1_train_logs: dict[int, Any] = {}
    exp1_rewards: dict[str, dict[int, torch.Tensor]] = {a: {} for a in FLOOR_ARMS}
    exp1_world_metrics: dict[str, dict[int, list[dict[str, float]]]] = {a: {} for a in FLOOR_ARMS}
    exp1_seed_means: dict[str, dict[int, dict[str, float]]] = {a: {} for a in FLOOR_ARMS}
    norec_decoded: list[dict[str, float | int]] = []

    for s in COMPACT_TRAIN_SEEDS:
        ck_key = f"norec8_seed_{s}"
        if ck_key in ckpt_state:
            rec = ckpt_state[ck_key]
            g_n8 = rec["genome"].clone()
            tlog = rec["tlog"]
            tag = "ckpt"
        else:
            g_n8, tlog = train_norec8_seed(
                train_seed=s,
                evo_gens=evo_gens,
                init_pop=init_pop,
                pop_pairs=pop_pairs,
                birth_reps=birth_reps,
                num_neurons=num_neurons,
                device=device,
            )
            ckpt_state[ck_key] = {"genome": g_n8.detach().cpu(), "tlog": tlog}
            _ckpt_save()
            tag = f"{tlog['train_sec']:.1f}s"
        arm_genomes["NoRec_8_diag"][s] = g_n8
        exp1_train_logs[s] = {**tlog, "final_genome": [round(float(x), 5) for x in g_n8.tolist()]}

    for arm_name in FLOOR_ARMS:
        print(f"\n--- Exp 1 Blind Eval ({arm_name}, N=64) ---", flush=True)
        for s in COMPACT_TRAIN_SEEDS:
            per_w, rew_t, _ = _evaluate_arm_mixed(
                arm_name=arm_name,
                genome=arm_genomes[arm_name][s],
                train_seed=s,
                num_neurons=num_neurons,
                n_reps=n_reps,
                device=device,
                worlds_cache=worlds_cache,
            )
            exp1_rewards[arm_name][s] = rew_t
            exp1_world_metrics[arm_name][s] = per_w
            sm = {
                m: round(float(np.mean([float(r[m]) for r in per_w if math.isfinite(float(r[m]))])), 5)
                for m in STUDY_METRICS
            }
            exp1_seed_means[arm_name][s] = sm
            extra = f" [{exp1_train_logs[s]['selected_stage']} {exp1_train_logs[s]['train_sec']}s]" if arm_name == "NoRec_8_diag" else ""
            if arm_name == "NoRec_8_diag":
                norec_decoded.append(_decode_norec8_row(s, arm_genomes[arm_name][s], sm["overall_return"]))
            print(
                f"  seed={s}{extra}: ret={_fmt4(sm['overall_return'], signed=True)} "
                f"era0={_fmt4(sm['era0_late_acc'])} delay={_fmt4(sm['delay_commit_acc'])} "
                f"rev4={_fmt4(sm['revisit_first4_acc'])} probe={_fmt4(sm['probe_efficiency'], signed=True)}",
                flush=True,
            )

    exp1_world_agg = {a: _aggregate_worlds(exp1_world_metrics, a, STUDY_METRICS, n_eval) for a in FLOOR_ARMS}
    exp1_summary_ci95 = {a: {m: _summarize_vector(exp1_world_agg[a][m]) for m in STUDY_METRICS} for a in FLOOR_ARMS}
    exp1_seed_stats = _seed_level_table(exp1_seed_means, FLOOR_ARMS, SEED_SUMMARY_METRICS)
    exp1_best_dev = {}
    for arm_name in FLOOR_ARMS:
        tlog_src = exp1_train_logs if arm_name == "NoRec_8_diag" else {s: saved_s2["train_logs"][arm_name][str(s)] for s in COMPACT_TRAIN_SEEDS}
        b_seed = max(COMPACT_TRAIN_SEEDS, key=lambda s: float(tlog_src[s]["final_dev_score"]))
        b_rows = exp1_world_metrics[arm_name][b_seed]
        exp1_best_dev[arm_name] = {
            "best_dev_seed": int(b_seed),
            "dev_score": tlog_src[b_seed]["final_dev_score"],
            "metrics_ci95": {m: _summarize_vector([float(r[m]) for r in b_rows]) for m in STUDY_METRICS},
        }
    exp1_paired_vs_compact15 = _paired_world_table(exp1_world_agg, arms=FLOOR_ARMS, ref_arm="Compact_15_fixT", metrics=STUDY_METRICS)
    exp1_paired_vs_readout12 = _paired_world_table(exp1_world_agg, arms=FLOOR_ARMS, ref_arm="ReadoutOnly_12", metrics=STUDY_METRICS)

    # Phase 2: Complete 9-Control Live Causal & Stress Battery on NoRec_8_diag
    print("\n=== Phase 2: Complete 9-Control Live Causal & Stress Battery (NoRec_8_diag) ===", flush=True)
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
    norec_controls: dict[str, Any] = {}
    for ctrl_name, diff_dir, ctrl_kw in control_specs:
        per_seed_rows: list[list[dict[str, float]]] = []
        per_seed_means_ctrl: dict[str, Any] = {}
        for s in COMPACT_TRAIN_SEEDS:
            kw: dict[str, Any] = {
                "arm_name": "NoRec_8_diag",
                "genome": arm_genomes["NoRec_8_diag"][s],
                "train_seed": s,
                "num_neurons": int(ctrl_kw.get("num_neurons_override", num_neurons)),
                "n_reps": n_reps,
                "device": device,
                "worlds_cache": worlds_cache,
                "plastic": bool(ctrl_kw.get("plastic", True)),
                "reward_offset": float(ctrl_kw.get("reward_offset", 0.0)),
                "silent_miss": bool(ctrl_kw.get("silent_miss", False)),
                "omit_sensory": bool(ctrl_kw.get("omit_sensory", False)),
                "zero_h_wait": bool(ctrl_kw.get("zero_h_wait", False)),
            }
            if ctrl_kw.get("use_les25", False):
                kw["lesion_mask"] = les_mask_25
            if ctrl_kw.get("use_shuf", False):
                perm_gen = torch.Generator(device="cpu").manual_seed(700_000 + int(s))
                t_perm = torch.randperm(cfg.total_ticks, generator=perm_gen).to(device)
                kw["shuffled_rewards"] = exp1_rewards["NoRec_8_diag"][s][t_perm].contiguous()
            rows_c, _, _ = _evaluate_arm_mixed(**kw)
            per_seed_rows.append(rows_c)
            sm_c = {
                m: round(float(np.mean([float(r[m]) for r in rows_c if math.isfinite(float(r[m]))])), 5)
                for m in KEY_CONTROL_METRICS
            }
            if ctrl_name == "tax_neg005":
                sm_c["adj_overall_return"] = round(sm_c["overall_return"] + 0.05, 5)
            per_seed_means_ctrl[str(s)] = sm_c

        ctrl_agg = {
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
                    exp1_world_agg["NoRec_8_diag"][m],
                )
                for m in KEY_CONTROL_METRICS
            }
        elif diff_dir == "intact_minus_ctrl":
            diff_dict = {m: _paired_comparison(exp1_world_agg["NoRec_8_diag"][m], ctrl_agg[m]) for m in KEY_CONTROL_METRICS}
        else:
            diff_dict = {m: _paired_comparison(ctrl_agg[m], exp1_world_agg["NoRec_8_diag"][m]) for m in KEY_CONTROL_METRICS}

        norec_controls[ctrl_name] = {
            "summary": ctrl_summary,
            "seed_means": per_seed_means_ctrl,
            "paired_vs_std": diff_dict,
        }

    bd_max_logits = []
    w_bd = worlds_cache[(cfg.era_lengths, 0.0, False)]
    for s in COMPACT_TRAIN_SEEDS:
        bd_res = _rollout_arm(
            arm_name="NoRec_8_diag",
            raw_genomes=arm_genomes["NoRec_8_diag"][s][None, :].expand(b_eval, NOREC8_DIM).contiguous(),
            worlds=w_bd,
            birth_seeds=[920_000 + s * 100 + k for k in range(b_eval)],
            gumbel_stream=sample_gumbel_stream(cfg.total_ticks, b_eval, cfg.action_dim, seed=960_000 + s, device=device),
            num_neurons=num_neurons,
            device=device,
            plastic=True,
            lesion_mask=les_mask_zero,
        )
        bd_max_logits.append(float(bd_res["max_abs_logit"]))
    norec_controls["brain_dead_max_abs_logit"] = float(max(bd_max_logits))

    live_controls_side_by_side = {
        "NoRec_8_diag": norec_controls,
        "ReadoutOnly_12": saved_s2["live_controls_and_stress"]["ReadoutOnly_12"],
        "Compact_15_fixT": saved_s2["live_controls_and_stress"]["Compact_15_fixT"],
    }
    for nm in FLOOR_ARMS:
        cc = live_controls_side_by_side[nm]
        print(
            f"  [{nm:15s}] std={_fmt4(exp1_summary_ci95[nm]['overall_return']['mean'], signed=True)} | "
            f"zp={_fmt4(cc['zero_plasticity']['summary']['overall_return']['mean'], signed=True)} "
            f"sr={_fmt4(cc['shuffle_reward']['summary']['overall_return']['mean'], signed=True)} "
            f"zs={_fmt4(cc['zero_sensory']['summary']['overall_return']['mean'], signed=True)} "
            f"zhW_e0={_fmt4(cc['zero_h_wait']['summary']['era0_late_acc']['mean'])} "
            f"taxAdj={_fmt4(cc['tax_neg005']['summary']['adj_overall_return']['mean'], signed=True)} "
            f"sil_dl={_fmt4(cc['silent_omission_0']['summary']['delay_commit_acc']['mean'])} "
            f"les25={_fmt4(cc['lesion_25pct']['summary']['overall_return']['mean'], signed=True)} "
            f"N128={_fmt4(cc['zeroshot_scale_N128']['summary']['overall_return']['mean'], signed=True)} "
            f"bd={cc['brain_dead_max_abs_logit']:.1e}",
            flush=True,
        )

    # Phase 3A: Zero-shot Exp 2 (MultiScaleCausalWorld, T=840)
    print("\n=== Phase 3A: Zero-Shot Exp 2 (MultiScaleCausalWorld, delay=(1,2,4), T=840) ===", flush=True)
    exp2_worlds: MultiScaleCausalWorld | None = None
    exp2_world_metrics: dict[str, dict[int, list[dict[str, float]]]] = {a: {} for a in FLOOR_ARMS}
    exp2_seed_means: dict[str, dict[int, dict[str, float]]] = {a: {} for a in FLOOR_ARMS}
    for arm_name in FLOOR_ARMS:
        for s in COMPACT_TRAIN_SEEDS:
            per_w, exp2_worlds = _evaluate_arm_exp2(
                arm_name=arm_name,
                genome=arm_genomes[arm_name][s],
                train_seed=s,
                num_neurons=num_neurons,
                n_reps=n_reps,
                device=device,
                exp2_worlds=exp2_worlds,
            )
            exp2_world_metrics[arm_name][s] = per_w
            exp2_seed_means[arm_name][s] = {
                m: round(float(np.mean([float(r[m]) for r in per_w if math.isfinite(float(r[m]))])), 5)
                for m in EXP2_METRICS
            }
    exp2_world_agg = {a: _aggregate_worlds(exp2_world_metrics, a, EXP2_METRICS, n_eval) for a in FLOOR_ARMS}
    exp2_summary_ci95 = {a: {m: _summarize_vector(exp2_world_agg[a][m]) for m in EXP2_METRICS} for a in FLOOR_ARMS}
    exp2_seed_stats = _seed_level_table(exp2_seed_means, FLOOR_ARMS, EXP2_METRICS)
    exp2_paired_vs_c15 = _paired_world_table(exp2_world_agg, arms=FLOOR_ARMS, ref_arm="Compact_15_fixT", metrics=EXP2_METRICS)
    exp2_paired_vs_ro12 = _paired_world_table(exp2_world_agg, arms=FLOOR_ARMS, ref_arm="ReadoutOnly_12", metrics=EXP2_METRICS)
    for arm_name in FLOOR_ARMS:
        es = exp2_summary_ci95[arm_name]
        print(
            f"  [{arm_name:15s}] ret={_fmt4(es['overall_return']['mean'], signed=True)} "
            f"[{es['overall_return']['boot_ci95_low']:+.4f},{es['overall_return']['boot_ci95_high']:+.4f}] "
            f"era0={_fmt4(es['era0_late_acc']['mean'])} delay={_fmt4(es['delay_commit_acc']['mean'])} "
            f"rev4={_fmt4(es['revisit_first4_acc']['mean'])} probe={_fmt4(es['probe_efficiency']['mean'], signed=True)}",
            flush=True,
        )

    # Phase 3B: 4x Long-Lifetime Stress (T=3,060) + End-of-Episode W_d Saturation
    print("\n=== Phase 3B: 4x Long-Lifetime Stress (T=3,060) + W_d Saturation ===", flush=True)
    long_cfg = dataclasses.replace(cfg, era_lengths=LONG4X_ERA_LENGTHS)
    long_metrics: tuple[str, ...] = (
        "overall_return",
        "late_half_return",
        "era0_late_acc",
        "delay_commit_acc",
        "revisit_first4_acc",
        "probe_efficiency",
    )
    long_world_metrics: dict[str, dict[int, list[dict[str, float]]]] = {a: {} for a in FLOOR_ARMS}
    long_seed_means: dict[str, dict[int, dict[str, float]]] = {a: {} for a in FLOOR_ARMS}
    long_wd_diag: dict[str, Any] = {}
    for arm_name in FLOOR_ARMS:
        wd_rows: list[dict[str, Any]] = []
        for s in COMPACT_TRAIN_SEEDS:
            per_w, _, wd_s = _evaluate_arm_mixed(
                arm_name=arm_name,
                genome=arm_genomes[arm_name][s],
                train_seed=s,
                num_neurons=num_neurons,
                n_reps=n_reps,
                device=device,
                worlds_cache=worlds_cache,
                config_override=long_cfg,
                collect_wd_stats=True,
            )
            assert wd_s is not None
            wd_rows.append({"seed": int(s), **wd_s})
            long_world_metrics[arm_name][s] = per_w
            long_seed_means[arm_name][s] = {
                m: round(float(np.mean([float(r[m]) for r in per_w if math.isfinite(float(r[m]))])), 5)
                for m in long_metrics
            }
        long_wd_diag[arm_name] = {
            "per_seed": wd_rows,
            "sat_seeds": int(sum(1 for r in wd_rows if r["any_saturated"])),
            "mean_readout_rms": round(float(np.mean([r["readout_rms"] for r in wd_rows])), 5),
            "max_readout_abs": round(float(np.max([r["readout_max"] for r in wd_rows])), 5),
            "mean_internal_rms": round(float(np.mean([r["internal_rms"] for r in wd_rows])), 5),
            "max_internal_abs": round(float(np.max([r["internal_max"] for r in wd_rows])), 5),
            "mean_sat_edge_frac": round(float(np.mean([r["sat_edge_frac"] for r in wd_rows])), 6),
            "mean_readout_sat_frac": round(float(np.mean([r["readout_sat_frac"] for r in wd_rows])), 6),
        }
    long_world_agg = {a: _aggregate_worlds(long_world_metrics, a, long_metrics, n_eval) for a in FLOOR_ARMS}
    long_summary_ci95 = {a: {m: _summarize_vector(long_world_agg[a][m]) for m in long_metrics} for a in FLOOR_ARMS}
    long_seed_stats = _seed_level_table(long_seed_means, FLOOR_ARMS, long_metrics)
    long_paired_vs_c15 = _paired_world_table(long_world_agg, arms=FLOOR_ARMS, ref_arm="Compact_15_fixT", metrics=long_metrics)
    long_paired_vs_ro12 = _paired_world_table(long_world_agg, arms=FLOOR_ARMS, ref_arm="ReadoutOnly_12", metrics=long_metrics)
    for arm_name in FLOOR_ARMS:
        ls = long_summary_ci95[arm_name]
        wd = long_wd_diag[arm_name]
        print(
            f"  [{arm_name:15s}] ret={_fmt4(ls['overall_return']['mean'], signed=True)} "
            f"late={_fmt4(ls['late_half_return']['mean'], signed=True)} rev4={_fmt4(ls['revisit_first4_acc']['mean'])} "
            f"| sat_seeds={wd['sat_seeds']}/5 mi_rms={wd['mean_readout_rms']:.3f} int_rms={wd['mean_internal_rms']:.3f} "
            f"max_mi={wd['max_readout_abs']:.3f}",
            flush=True,
        )

    # Phase 3C: Zero-Shot Scaling Curve (N in {32, 48, 64, 96, 128}) on blind Exp 1
    print("\n=== Phase 3C: Zero-Shot Scaling Curve N in {32, 48, 64, 96, 128} ===", flush=True)
    scale_metrics: tuple[str, ...] = ("overall_return", "probe_efficiency")
    scale_by_n: dict[str, Any] = {}
    for n_neu in SCALE_NEURONS:
        if n_neu == num_neurons:
            s_world_metrics = exp1_world_metrics
            s_seed_means = exp1_seed_means
        else:
            s_world_metrics = {a: {} for a in FLOOR_ARMS}
            s_seed_means = {a: {} for a in FLOOR_ARMS}
            for arm_name in FLOOR_ARMS:
                for s in COMPACT_TRAIN_SEEDS:
                    per_w, _, _ = _evaluate_arm_mixed(
                        arm_name=arm_name,
                        genome=arm_genomes[arm_name][s],
                        train_seed=s,
                        num_neurons=n_neu,
                        n_reps=n_reps,
                        device=device,
                        worlds_cache=worlds_cache,
                    )
                    s_world_metrics[arm_name][s] = per_w
                    s_seed_means[arm_name][s] = {
                        m: round(float(np.mean([float(r[m]) for r in per_w if math.isfinite(float(r[m]))])), 5)
                        for m in scale_metrics
                    }
        s_world_agg = {a: _aggregate_worlds(s_world_metrics, a, scale_metrics, n_eval) for a in FLOOR_ARMS}
        s_summary_ci95 = {a: {m: _summarize_vector(s_world_agg[a][m]) for m in scale_metrics} for a in FLOOR_ARMS}
        s_seed_tbl = {
            a: {
                m: {
                    "mean": round(float(np.mean([s_seed_means[a][s][m] for s in COMPACT_TRAIN_SEEDS])), 5),
                    "std": round(float(np.std([s_seed_means[a][s][m] for s in COMPACT_TRAIN_SEEDS], ddof=1)), 5),
                }
                for m in scale_metrics
            }
            for a in FLOOR_ARMS
        }
        p_world_vs_c15 = _paired_world_table(s_world_agg, arms=FLOOR_ARMS, ref_arm="Compact_15_fixT", metrics=scale_metrics)
        p_world_vs_ro12 = _paired_world_table(s_world_agg, arms=FLOOR_ARMS, ref_arm="ReadoutOnly_12", metrics=scale_metrics)
        p_seed_vs_c15 = {
            a: {
                m: _paired_comparison(
                    [s_seed_means[a][s][m] for s in COMPACT_TRAIN_SEEDS],
                    [s_seed_means["Compact_15_fixT"][s][m] for s in COMPACT_TRAIN_SEEDS],
                )
                for m in scale_metrics
            }
            for a in FLOOR_ARMS if a != "Compact_15_fixT"
        }
        scale_by_n[str(n_neu)] = {
            "summary_ci95": s_summary_ci95,
            "seed_n5": s_seed_tbl,
            "paired_world_vs_Compact_15_fixT": p_world_vs_c15,
            "paired_world_vs_ReadoutOnly_12": p_world_vs_ro12,
            "paired_seed_vs_Compact_15_fixT": p_seed_vs_c15,
        }
        line = " | ".join(
            f"{a}={_fmt4(s_summary_ci95[a]['overall_return']['mean'], signed=True)}"
            f"(pr={_fmt4(s_summary_ci95[a]['probe_efficiency']['mean'], signed=True)})"
            for a in FLOOR_ARMS
        )
        print(f"  N={n_neu:3d}: {line}", flush=True)

    out = {
        "study": "minimal_floor_norec8_vs_compact_5seed_20world_v1",
        "config": {
            "arms": list(FLOOR_ARMS),
            "reference_source_json": str(compact_json),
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
            "norec8_fixed_temp": NOREC8_FIXED_TEMP,
            "study_metrics": list(STUDY_METRICS),
            "exp2_metrics": list(EXP2_METRICS),
            "long4x_era_lengths": list(LONG4X_ERA_LENGTHS),
            "scale_neurons": list(SCALE_NEURONS),
            "higher_is_better": {k: v for k, v in HIGHER_IS_BETTER.items() if k in STUDY_METRICS},
        },
        "preflight_verify": verify_res,
        "norec8_train_logs": {str(s): v for s, v in exp1_train_logs.items()},
        "norec8_decoded_params": norec_decoded,
        "exp1_primary": {
            "seed_means": {a: {str(s): v for s, v in d.items()} for a, d in exp1_seed_means.items()},
            "seed_level_stats": exp1_seed_stats,
            "summary_ci95": exp1_summary_ci95,
            "best_dev_seed_summary_ci95": exp1_best_dev,
            "paired_vs_Compact_15_fixT": exp1_paired_vs_compact15,
            "paired_vs_ReadoutOnly_12": exp1_paired_vs_readout12,
        },
        "live_controls_and_stress": live_controls_side_by_side,
        "ood_triad": {
            "zero_shot_exp2_multiscale": {
                "seed_means": {a: {str(s): v for s, v in d.items()} for a, d in exp2_seed_means.items()},
                "seed_level_stats": exp2_seed_stats,
                "summary_ci95": exp2_summary_ci95,
                "paired_vs_Compact_15_fixT": exp2_paired_vs_c15,
                "paired_vs_ReadoutOnly_12": exp2_paired_vs_ro12,
            },
            "long_lifetime_4x_T3060": {
                "seed_means": {a: {str(s): v for s, v in d.items()} for a, d in long_seed_means.items()},
                "seed_level_stats": long_seed_stats,
                "summary_ci95": long_summary_ci95,
                "wd_diagnostics": long_wd_diag,
                "paired_vs_Compact_15_fixT": long_paired_vs_c15,
                "paired_vs_ReadoutOnly_12": long_paired_vs_ro12,
            },
            "zeroshot_scaling_curve": scale_by_n,
        },
        "total_wall_seconds": round(time.perf_counter() - t_total_start, 2),
    }
    _save_json_atomic(out, out_path)
    if ckpt_path is not None and ckpt_path.is_file():
        ckpt_path.unlink(missing_ok=True)
    print(f"\nSaved finite floor study JSON -> {out_path} ({out['total_wall_seconds']:.1f}s)", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="5-seed extreme 8-param NoRec_8_diag floor study vs Study 2 refs.")
    parser.add_argument("--verify", action="store_true", help="Run NVRTC equivalence, zero-leak, perm, tax, lesion & repro checks.")
    parser.add_argument("--run", action="store_true", help="Train NoRec_8_diag x 5 seeds & run full blind Exp 1 + 9-control + OOD triad.")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device (default: cuda).")
    parser.add_argument("--evo-gens", type=int, default=COMPACT_EVO_GENS, help="Uniform SNES generations.")
    parser.add_argument("--init-pop", type=int, default=DEFAULT_INIT_POP, help="InitPop random exploration count.")
    parser.add_argument("--pop-pairs", type=int, default=DEFAULT_POP_PAIRS, help="Antithetic pair count.")
    parser.add_argument("--birth-reps", type=int, default=DEFAULT_BIRTH_REPS, help="Birth reps per dev world.")
    parser.add_argument("--neurons", type=int, default=DEFAULT_NEURONS, help="Internal neurons N during training.")
    parser.add_argument("--eval-reps", type=int, default=DEFAULT_EVAL_REPS, help="Birth reps per blind eval world.")
    parser.add_argument("--compact-json", type=Path, default=COMPACT_JSON_PATH, help="Study 2 JSON with saved ReadoutOnly_12 & Compact_15_fixT genomes.")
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

    verify_res = run_verify(dev, compact_json=args.compact_json)
    print("\nFLOOR PREFLIGHT VERIFY PASSED:")
    print(json.dumps(verify_res, indent=2), flush=True)

    if args.run:
        run_floor_study(
            device=dev,
            evo_gens=args.evo_gens,
            init_pop=args.init_pop,
            pop_pairs=args.pop_pairs,
            birth_reps=args.birth_reps,
            num_neurons=args.neurons,
            n_reps=args.eval_reps,
            out_path=args.out,
            verify_res=verify_res,
            compact_json=args.compact_json,
            ckpt_path=args.ckpt,
            resume=not args.no_resume,
        )


if __name__ == "__main__":
    main()
