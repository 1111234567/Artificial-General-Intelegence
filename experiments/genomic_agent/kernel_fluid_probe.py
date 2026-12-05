"""Stage 1 Controlled 7-Arm Benchmark for Grid-Free Symmetric Metropolis Kernel Fluid Tissue.

7-arm paired design (`N_mid = 64`, `D = 8`, pure `PosTanh`, exact `8D / 17D / 18D` genomes):
  1. `3D_Fluid_LocalHebb`   (`18D`, 3D `[0,1]xT^2`, kernel fluid + flow depth + trial-coherent LocalHebb)
  2. `3D_NoFluid_LocalHebb` (`8D`,  3D `[0,1]xT^2`, zero fluid, strictly active 8D baseline)
  3. `3D_Fluid_CoherentNP`  (`18D`, 3D `[0,1]xT^2`, kernel fluid + flow depth + trial-coherent NP)
  4. `3D_NoFluid_CoherentNP`(`8D`,  3D `[0,1]xT^2`, zero fluid, strictly active 8D baseline)
  5. `3D_Fluid_NoFlowCredit`(`17D`, 3D `[0,1]xT^2`, fluid + depth active, `flow_gate_mix = 0.0` locked)
  6. `2D_Fluid_LocalHebb`   (`18D`, 2D `[0,1]xS^1`, length/degree-matched 2D fluid + LocalHebb)
  7. `2D_Fluid_CoherentNP`  (`18D`, 2D `[0,1]xS^1`, length/degree-matched 2D fluid + CoherentNP)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from experiments.continual_benchmark.stats import (
    benjamini_hochberg_adjust,
    holm_bonferroni_adjust,
)
from experiments.genomic_agent.kernel_fluid_kernel import (
    DEFAULT_N_MID,
    DEFAULT_W_CAP,
    assert_zero_banned_tokens,
    init_kernel_fluid_batch,
    kernel_fluid_nvrtc_rollout,
    make_diag_bufs,
    query_kernel_fluid_attrs,
)
from experiments.genomic_agent.minimal_ablation_study import (
    _paired_comparison,
    _save_ckpt_atomic,
    _save_json_atomic,
    _summarize_vector,
)
from experiments.genomic_agent.readout_free_probe import _RFStreamRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "kernel-fluid-probe"
DEFAULT_OUT_PATH = DATA_DIR / "kernel_fluid_7arm_20seed.json"
DEFAULT_CKPT_PATH = DATA_DIR / "kernel_fluid_7arm_ckpt.pt"

DEFAULT_TRAIN_SEEDS: tuple[int, ...] = (0, 1)
DEFAULT_N_MID_CFG: int = DEFAULT_N_MID
DEFAULT_INIT_POP: int = 96
DEFAULT_POP_PAIRS: int = 16
DEFAULT_BIRTH_REPS: int = 2
DEFAULT_EVO_GENS: int = 60
DEFAULT_EVAL_REPS: int = 4
DEFAULT_D_TICKS: int = 8

WORLD_TAGS: tuple[str, ...] = ("mirror_b4", "mirror_s_long")
SCALE_MIDS: tuple[int, ...] = (32, 48, 64, 96, 128)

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


@dataclass(frozen=True)
class KernelFluidArmSpec:
    name: str
    space_dim: int
    use_fluid: bool
    use_np: bool
    lock_no_flow_credit: bool
    dim: int


ARMS: tuple[KernelFluidArmSpec, ...] = (
    KernelFluidArmSpec("3D_Fluid_LocalHebb", 3, True, False, False, 18),
    KernelFluidArmSpec("3D_NoFluid_LocalHebb", 3, False, False, False, 8),
    KernelFluidArmSpec("3D_Fluid_CoherentNP", 3, True, True, False, 18),
    KernelFluidArmSpec("3D_NoFluid_CoherentNP", 3, False, True, False, 8),
    KernelFluidArmSpec("3D_Fluid_NoFlowCredit", 3, True, False, True, 17),
    KernelFluidArmSpec("2D_Fluid_LocalHebb", 2, True, False, False, 18),
    KernelFluidArmSpec("2D_Fluid_CoherentNP", 2, True, True, False, 18),
)
ARM_BY_NAME: dict[str, KernelFluidArmSpec] = {a.name: a for a in ARMS}
ALL_ORDER: tuple[str, ...] = tuple(a.name for a in ARMS)
SCALE_ARMS: tuple[str, ...] = ALL_ORDER

PAIRED_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("3D_Fluid_LocalHebb", "3D_NoFluid_LocalHebb"),
    ("3D_Fluid_CoherentNP", "3D_NoFluid_CoherentNP"),
    ("3D_Fluid_LocalHebb", "3D_Fluid_NoFlowCredit"),
    ("3D_Fluid_LocalHebb", "2D_Fluid_LocalHebb"),
    ("3D_Fluid_CoherentNP", "2D_Fluid_CoherentNP"),
    ("3D_Fluid_LocalHebb", "3D_Fluid_CoherentNP"),
)


def _logit(p: float) -> float:
    p_c = min(0.9999, max(0.0001, float(p)))
    return math.log(p_c / (1.0 - p_c))


def make_kernel_fluid_init_center(spec: KernelFluidArmSpec) -> torch.Tensor:
    """Neutral search origin matched to `decode_kernel_fluid_genome` (`8D / 17D / 18D`)."""
    vals: list[float] = [
        _logit(0.50),                                          # 0: r_conn_u ~ 0.50
        _logit((1.20 - 0.10) / 2.90),                          # 1: is_w ~ 1.20 (multi-hop signal)
        _logit(0.20 / 0.80),                                   # 2: is_b ~ 0.20
        _logit((0.25 - 0.01) / 0.99),                          # 3: sigma_0 ~ 0.25
        0.0,                                                   # 4: a_0 = 0.0 (alpha ~ 0.525)
        _logit(math.log(0.35 / 0.02) / math.log(175.0)),       # 5: lr_0 ~ 0.35 (log-scale [0.02, 3.50])
        _logit(0.80 / 3.00),                                   # 6: gamma_inh ~ 0.80
        _logit(0.015 / 0.08),                                  # 7: rho_0 ~ 0.015
    ]
    if spec.use_fluid:
        vals.extend(
            [
                _logit((0.20 - 0.05) / 0.45),   # 8: nu ~ 0.20
                _logit(0.25 / 0.50),            # 9: mu_v ~ 0.25
                _logit((0.30 - 0.05) / 0.75),   # 10: c_s ~ 0.30
                _logit(0.30 / 1.50),            # 11: eta_f ~ 0.30
                _logit((0.012 - 0.002) / 0.023),# 12: g_valve ~ 0.012
                0.0,                            # 13: a_rho = 0.0
                0.0,                            # 14: a_omega = 0.0
                0.0,                            # 15: l_rho = 0.0
                0.0,                            # 16: gamma_rho = 0.0
            ]
        )
        if not spec.lock_no_flow_credit:
            vals.append(_logit(0.60))           # 17: flow_gate_mix ~ 0.60

    out = torch.tensor(vals, dtype=torch.float32)
    assert out.numel() == spec.dim, f"{spec.name} init center {out.numel()} != {spec.dim}"
    return out


def decode_kernel_fluid_genome(spec: KernelFluidArmSpec, raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode `(..., dim)` raw genome into kernel-fluid tissue parameters."""
    if int(raw_g.shape[-1]) != spec.dim:
        raise ValueError(f"{spec.name} expects dim={spec.dim}, got {raw_g.shape[-1]}")

    z0 = raw_g[..., 0]
    r_conn_u = torch.sigmoid(z0)
    is_w = 0.10 + 2.90 * torch.sigmoid(raw_g[..., 1])
    is_b = 0.80 * torch.sigmoid(raw_g[..., 2])
    sigma_0 = 0.01 + 0.99 * torch.sigmoid(raw_g[..., 3])
    a_0 = 2.0 * torch.tanh(raw_g[..., 4])
    lr_0 = 0.02 * torch.pow(175.0, torch.sigmoid(raw_g[..., 5]))
    gamma_inh = 3.0 * torch.sigmoid(raw_g[..., 6])
    rho_0 = 0.08 * torch.sigmoid(raw_g[..., 7])

    if spec.use_fluid:
        nu = 0.05 + 0.45 * torch.sigmoid(raw_g[..., 8])
        mu_v = 0.50 * torch.sigmoid(raw_g[..., 9])
        c_s = 0.05 + 0.75 * torch.sigmoid(raw_g[..., 10])
        eta_f = 1.50 * torch.sigmoid(raw_g[..., 11])
        g_valve = 0.002 + 0.023 * torch.sigmoid(raw_g[..., 12])
        a_rho = 3.0 * torch.tanh(raw_g[..., 13])
        a_omega = 3.0 * torch.tanh(raw_g[..., 14])
        l_rho = 2.5 * torch.tanh(raw_g[..., 15])
        gamma_rho = 1.5 * torch.tanh(raw_g[..., 16])
        if spec.lock_no_flow_credit:
            flow_gate_mix = torch.zeros_like(z0)
        else:
            flow_gate_mix = torch.sigmoid(raw_g[..., 17])
    else:
        zeros = torch.zeros_like(z0)
        nu = torch.full_like(z0, 0.20)
        mu_v = torch.full_like(z0, 0.25)
        c_s = torch.full_like(z0, 0.30)
        eta_f = zeros
        g_valve = torch.full_like(z0, 0.012)
        a_rho = zeros
        a_omega = zeros
        l_rho = zeros
        gamma_rho = zeros
        flow_gate_mix = zeros

    return {
        "r_conn_u": r_conn_u,
        "is_w": is_w,
        "is_b": is_b,
        "sigma_0": sigma_0,
        "a_0": a_0,
        "lr_0": lr_0,
        "gamma_inh": gamma_inh,
        "rho_0": rho_0,
        "nu": nu,
        "mu_v": mu_v,
        "c_s": c_s,
        "eta_f": eta_f,
        "g_valve": g_valve,
        "a_rho": a_rho,
        "a_omega": a_omega,
        "l_rho": l_rho,
        "gamma_rho": gamma_rho,
        "flow_gate_mix": flow_gate_mix,
    }


def init_kernel_fluid_arm_batch(
    spec: KernelFluidArmSpec,
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    n_mid: int,
    action_dim: int,
    noise_seed: int,
    device: torch.device,
    compact_only: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    dec = decode_kernel_fluid_genome(spec, raw_genomes.to(device=device, dtype=torch.float32))
    return init_kernel_fluid_batch(
        b_size=int(raw_genomes.shape[0]),
        space_dim=spec.space_dim,
        port_dim=int(port_dim),
        n_mid=int(n_mid),
        action_dim=int(action_dim),
        birth_seeds=birth_seeds,
        device=device,
        use_fluid=spec.use_fluid,
        use_np=spec.use_np,
        r_conn_u=dec["r_conn_u"],
        is_w=dec["is_w"],
        is_b=dec["is_b"],
        sigma_0=dec["sigma_0"],
        a_0=dec["a_0"],
        lr_0=dec["lr_0"],
        gamma_inh=dec["gamma_inh"],
        rho_0=dec["rho_0"],
        nu=dec["nu"],
        mu_v=dec["mu_v"],
        c_s=dec["c_s"],
        eta_f=dec["eta_f"],
        g_valve=dec["g_valve"],
        a_rho=dec["a_rho"],
        a_omega=dec["a_omega"],
        l_rho=dec["l_rho"],
        gamma_rho=dec["gamma_rho"],
        flow_gate_mix=dec["flow_gate_mix"],
        noise_seed=int(noise_seed),
        compact_only=compact_only,
    )


def _compute_port_snr(
    *,
    state_bufs: dict[str, Any],
    sig_ports: torch.Tensor,
    port_dim: int,
    n_mid: int,
) -> float:
    """Signal-vs-distractor port weight RMS ratio in `W[0:n_mid, 0:P]`."""
    w_mid_in = state_bufs["W_T"][:, :port_dim, :n_mid].transpose(1, 2)  # (B, n_mid, P)
    b_sz = int(w_mid_in.shape[0])
    sig_mask = torch.zeros((b_sz, port_dim), dtype=torch.bool, device=w_mid_in.device)
    sig_mask.scatter_(1, sig_ports, True)

    sig_3d = sig_mask[:, None, :]
    nos_3d = (~sig_mask)[:, None, :]
    sq = w_mid_in * w_mid_in
    sig_cnt = float(n_mid * int(sig_ports.shape[1]))
    nos_cnt = float(n_mid * (port_dim - int(sig_ports.shape[1])))
    sig_rms = torch.sqrt((sq * sig_3d).sum(dim=(1, 2)) / max(1.0, sig_cnt))
    nos_rms = torch.sqrt((sq * nos_3d).sum(dim=(1, 2)) / max(1.0, nos_cnt))
    return float((sig_rms / nos_rms.clamp_min(1e-8)).mean().item())


def _rollout_kernel_fluid_probe(
    *,
    spec: KernelFluidArmSpec,
    raw_genomes: torch.Tensor,
    stream: Any,
    n_tile: int,
    birth_seeds: list[int],
    noise_seed: int,
    n_mid: int,
    d_ticks: int,
    device: torch.device,
    plastic: bool = True,
    freeze_mid: bool = False,
    omit_sensory: bool = False,
    deterministic_noise: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    record_metrics: bool = False,
    collect_diagnostics: bool = False,
    override_obs_tgt: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, Any]:
    p_dim = stream.port_dim
    a_dim = stream.action_dim
    k_total = stream.total_ticks
    b_size = int(raw_genomes.shape[0])
    n_tis = int(n_mid) + int(a_dim)
    if len(birth_seeds) != b_size or b_size != n_tile * stream.b_unit:
        raise ValueError(f"Batch mismatch: b={b_size}, seeds={len(birth_seeds)}, n_tile*unit={n_tile * stream.b_unit}")

    sb, pb = init_kernel_fluid_arm_batch(
        spec,
        raw_genomes=raw_genomes,
        birth_seeds=birth_seeds,
        port_dim=p_dim,
        n_mid=n_mid,
        action_dim=a_dim,
        noise_seed=noise_seed,
        device=device,
        compact_only=not collect_diagnostics,
    )
    ob = {
        "action": torch.zeros((b_size,), dtype=torch.int64, device=device),
        "logits": torch.zeros((b_size, a_dim), dtype=torch.float32, device=device),
        "value": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }

    obs_u = stream.obs_unit if override_obs_tgt is None else override_obs_tgt[0]
    tgt_u = stream.target_unit if override_obs_tgt is None else override_obs_tgt[1]
    rdy_u = stream.ready_unit if override_obs_tgt is None else override_obs_tgt[2]

    rec_rew = torch.zeros((k_total, b_size), dtype=torch.float32, device=device) if record_metrics else None
    rec_cm = torch.zeros((k_total, b_size), dtype=torch.bool, device=device) if record_metrics else None
    rec_ht = torch.zeros((k_total, b_size), dtype=torch.bool, device=device) if record_metrics else None

    b1_tick = int(stream.cfg.era_lengths[0])
    b2_tick = b1_tick + int(stream.cfg.era_lengths[1])
    n_e0_win = max(1, min(100, b1_tick))
    n_e1_win = max(1, min(100, int(stream.cfg.era_lengths[1])))
    win_e0_start = b1_tick - n_e0_win
    win_e1_start = b2_tick - n_e1_win

    diag_bufs = make_diag_bufs(b_size, n_tis, device) if collect_diagnostics else None

    chunks = ((0, b1_tick), (b1_tick, b2_tick), (b2_tick, k_total)) if collect_diagnostics else ((0, k_total),)
    sig_e0 = stream.signal_ports_e0.repeat(n_tile, 1).contiguous() if collect_diagnostics else None
    sig_e1 = stream.signal_ports_e1.repeat(n_tile, 1).contiguous() if collect_diagnostics else None

    snr_e0 = float("nan")
    snr_e1 = float("nan")
    for ch_idx, (ks, ke) in enumerate(chunks):
        if ks >= ke:
            continue
        kernel_fluid_nvrtc_rollout(
            b_size=b_size,
            k_start=ks,
            k_end=ke,
            n_ticks_per_trial=d_ticks,
            plastic=plastic,
            freeze_mid=freeze_mid,
            omit_sensory=omit_sensory,
            deterministic_noise=deterministic_noise,
            r_hit=stream.r_hit,
            r_miss=stream.r_miss,
            r_off=stream.r_off,
            obs_unit=obs_u,
            tgt_unit=tgt_u,
            rdy_unit=rdy_u,
            shuffled_rewards=shuffled_rewards,
            state_bufs=sb,
            param_bufs=pb,
            out_bufs=ob,
            rec_rew=rec_rew,
            rec_cm=rec_cm,
            rec_ht=rec_ht,
            diag_bufs=diag_bufs,
            win_e0_start=win_e0_start,
            win_e0_end=b1_tick,
            win_e1_start=win_e1_start,
            win_e1_end=b2_tick,
        )
        if collect_diagnostics and len(chunks) == 3:
            if ch_idx == 0 and sig_e0 is not None:
                snr_e0 = _compute_port_snr(state_bufs=sb, sig_ports=sig_e0, port_dim=p_dim, n_mid=n_mid)
            elif ch_idx == 1 and sig_e1 is not None:
                snr_e1 = _compute_port_snr(state_bufs=sb, sig_ports=sig_e1, port_dim=p_dim, n_mid=n_mid)

    out: dict[str, Any] = {
        "overall_return_per_org": (sb["reward_sum"] / float(k_total)).detach().cpu().numpy(),
    }
    if rec_rew is not None and rec_cm is not None and rec_ht is not None:
        out["per_world_metrics"] = stream.world_ref.compute_per_world_metrics(
            {"reward": rec_rew, "is_commit": rec_cm, "is_hit": rec_ht}
        )
        out["rewards_tensor"] = rec_rew

    if collect_diagnostics:
        assert diag_bufs is not None
        sat_thresh = 0.99 * DEFAULT_W_CAP
        n_src = int(pb["n_src"])
        w_all = sb["W_T"].transpose(1, 2)  # (B, N_tis, N_src)
        val_all = pb["adj_bool"]

        def _reg_rms(r0: int, r1: int, c0: int, c1: int) -> float:
            part_v = val_all[:, r0:r1, c0:c1]
            cnt = float(part_v.sum().item())
            if cnt <= 0.0:
                return 0.0
            part_w = w_all[:, r0:r1, c0:c1]
            return float(torch.sqrt(((part_w * part_w) * part_v.to(torch.float32)).sum() / cnt).item())

        sat_num = float(((w_all.abs() >= sat_thresh) & val_all).sum().item())
        sat_den = max(1.0, float(val_all.sum().item()))

        he0_mid = diag_bufs["h_e0"][:, :n_mid] / float(n_e0_win)
        he1_mid = diag_bufs["h_e1"][:, :n_mid] / float(n_e1_win)
        cos_mid = float(torch.nn.functional.cosine_similarity(he0_mid, he1_mid, dim=-1, eps=1e-8).mean().item())
        ha0_mid = diag_bufs["h_abs_e0"][:, :n_mid] / float(n_e0_win)
        ha1_mid = diag_bufs["h_abs_e1"][:, :n_mid] / float(n_e1_win)
        silent_frac = float((ha0_mid < 0.02).to(torch.float32).mean().item())
        mid_den = float(k_total * b_size * n_mid)

        diag_dict: dict[str, float] = {
            "w_sat_frac": round(sat_num / sat_den, 6),
            "w_in_to_mid_rms": round(_reg_rms(0, n_mid, 0, p_dim), 5),
            "w_mid_rms": round(_reg_rms(0, n_mid, p_dim, p_dim + n_mid), 5),
            "w_out_rms": round(_reg_rms(n_mid, n_tis, 0, n_src), 5),
            "b_rms": round(float(sb["b"].pow(2).mean().sqrt().item()), 5),
            "mean_abs_h_mid": round(float(diag_bufs["h_abs_sum"][:, :n_mid].sum().item()) / mid_den, 5),
            "silent_mid_frac": round(silent_frac, 5),
            "era0_abs_h_mid": round(float(ha0_mid.mean().item()), 5),
            "era1_abs_h_mid": round(float(ha1_mid.mean().item()), 5),
            "era0_era1_signed_cos": round(cos_mid, 5),
            "subspace_snr_era0": round(snr_e0, 5),
            "subspace_snr_era1": round(snr_e1, 5),
        }
        if spec.use_fluid:
            om_sq = float(diag_bufs["omega_sq_sum"].mean().item()) / float(k_total)
            dv_sq = float(diag_bufs["div_sq_sum"].mean().item()) / float(k_total)
            r_rot = om_sq / (om_sq + dv_sq + 1e-12)
            diag_dict.update(
                {
                    "mass_drift_max": float(diag_bufs["mass_drift_max"].max().item()),
                    "min_rho": round(float(diag_bufs["min_rho"].min().item()), 5),
                    "drho_std": round(float(diag_bufs["drho_std_sum"].mean().item()) / float(k_total), 5),
                    "corr_x_drho": round(float(diag_bufs["corr_x_drho_sum"].mean().item()) / float(k_total), 5),
                    "v_norm": round(float(diag_bufs["v_norm_sum"].mean().item()) / float(k_total), 5),
                    "vx_mean": round(float(diag_bufs["vx_mean_sum"].mean().item()) / float(k_total), 5),
                    "r_rot": round(r_rot, 5),
                }
            )
        out["diagnostics"] = diag_dict
    return out


def _eval_candidates_on_dev(
    *,
    spec: KernelFluidArmSpec,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    noise_seed: int,
    stream_dev: Any,
    n_mid: int,
    d_ticks: int,
    device: torch.device,
) -> torch.Tensor:
    """Evaluate candidates in L2-resident sub-batches (`<=170` orgs/launch)."""
    n_dev = stream_dev.b_unit
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    w_per_cand = n_reps * n_dev
    max_cands_launch = max(1, 170 // w_per_cand)

    scores: list[torch.Tensor] = []
    for st in range(0, c_tot, max_cands_launch):
        c_sub = cand_vecs[st : min(c_tot, st + max_cands_launch)]
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, spec.dim).reshape(b_tot, spec.dim).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in birth_seeds_reps for w_idx in range(n_dev)]
        res = _rollout_kernel_fluid_probe(
            spec=spec,
            raw_genomes=batched_g,
            stream=stream_dev,
            n_tile=k_c * n_reps,
            birth_seeds=b_seeds_flat,
            noise_seed=noise_seed,
            n_mid=n_mid,
            d_ticks=d_ticks,
            device=device,
            plastic=True,
        )
        scores.append(torch.tensor(res["overall_return_per_org"], dtype=torch.float32).reshape(k_c, w_per_cand).mean(dim=-1))
    return torch.cat(scores, dim=0)


def train_kernel_fluid_arm_seed(
    *,
    world_tag: str,
    spec: KernelFluidArmSpec,
    train_seed: int,
    evo_gens: int,
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    n_mid: int,
    d_ticks: int,
    registry: _RFStreamRegistry,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    center_init = make_kernel_fluid_init_center(spec)
    stream_dev = registry.get(world_tag, "dev", reward_offset=0.0)
    n_off = 2 * int(pop_pairs)

    rng = torch.Generator(device="cpu").manual_seed(27_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    init_cands = center_init[None, :] + 0.85 * torch.randn((init_pop, spec.dim), generator=rng, dtype=torch.float32)
    init_cands[0].copy_(center_init)
    init_b_seeds = [6_000 + int(train_seed) * 100 + r * 101 for r in range(birth_reps)]
    init_scores = _eval_candidates_on_dev(
        spec=spec,
        cand_vecs=init_cands,
        birth_seeds_reps=init_b_seeds,
        noise_seed=45_000 + int(train_seed) * 100,
        stream_dev=stream_dev,
        n_mid=n_mid,
        d_ticks=d_ticks,
        device=device,
    )
    best_init_idx = int(torch.argmax(init_scores).item())
    best_init_score = float(init_scores[best_init_idx].item())

    mu = init_cands[best_init_idx].clone()
    sigma = torch.full((spec.dim,), 0.45, dtype=torch.float32)
    m_adam = torch.zeros_like(mu)
    v_adam = torch.zeros_like(mu)
    m_sig = torch.zeros_like(mu)
    v_sig = torch.zeros_like(mu)

    idx_rank = torch.arange(n_off, dtype=torch.float32)
    raw_u = torch.clamp(math.log(n_off / 2.0 + 1.0) - torch.log(idx_rank + 1.0), min=0.0)
    u_weights = raw_u / raw_u.sum() - 1.0 / float(n_off)

    best_center = mu.clone()
    best_center_score = best_init_score
    last_center = mu.clone()
    last_center_score = best_init_score
    dev_trace: list[float] = [round(best_init_score, 4)]

    for gen_idx in range(1, evo_gens + 1):
        eps_half = torch.randn((pop_pairs, spec.dim), generator=rng, dtype=torch.float32)
        eps_off = torch.cat([eps_half, -eps_half], dim=0)
        offspring = mu[None, :] + sigma[None, :] * eps_off
        all_cands = torch.cat([mu[None, :], offspring], dim=0)

        b_seeds = [6_000 + int(train_seed) * 100 + gen_idx * 17 + r * 101 for r in range(birth_reps)]
        scores = _eval_candidates_on_dev(
            spec=spec,
            cand_vecs=all_cands,
            birth_seeds_reps=b_seeds,
            noise_seed=45_000 + int(train_seed) * 100 + gen_idx * 23,
            stream_dev=stream_dev,
            n_mid=n_mid,
            d_ticks=d_ticks,
            device=device,
        )
        c_score = float(scores[0].item())
        last_center = mu.clone()
        last_center_score = c_score
        if c_score >= best_center_score:
            best_center_score = c_score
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
        mu = mu + 0.085 * (m_hat / (torch.sqrt(v_hat) + eps_a))

        m_sig = b1 * m_sig + (1.0 - b1) * g_sig
        v_sig = b2 * v_sig + (1.0 - b2) * (g_sig * g_sig)
        ms_hat = m_sig / (1.0 - b1 ** float(gen_idx))
        vs_hat = v_sig / (1.0 - b2 ** float(gen_idx))
        sigma = torch.clamp(sigma * torch.exp(0.055 * (ms_hat / (torch.sqrt(vs_hat) + eps_a))), 0.03, 1.25)

    final_b_seeds = [8_000 + int(train_seed) * 100 + r * 101 for r in range(birth_reps)]
    ver_scores = _eval_candidates_on_dev(
        spec=spec,
        cand_vecs=torch.stack([best_center, last_center], dim=0),
        birth_seeds_reps=final_b_seeds,
        noise_seed=55_000 + int(train_seed) * 100,
        stream_dev=stream_dev,
        n_mid=n_mid,
        d_ticks=d_ticks,
        device=device,
    )
    use_best = float(ver_scores[0].item()) >= float(ver_scores[1].item())
    selected = (best_center if use_best else last_center).detach().cpu()
    t_end = time.perf_counter()
    return selected, {
        "train_sec": round(t_end - t_start, 2),
        "init_best": round(best_init_score, 5),
        "best_center_score": round(best_center_score, 5),
        "last_center_score": round(last_center_score, 5),
        "final_dev_score": round(float(ver_scores[0 if use_best else 1].item()), 5),
        "selected_stage": "best" if use_best else "last",
        "dev_trace": dev_trace,
    }


def _evaluate_arm_probe(
    *,
    world_tag: str,
    spec: KernelFluidArmSpec,
    genome: torch.Tensor,
    train_seed: int,
    n_mid: int,
    d_ticks: int,
    n_reps: int,
    registry: _RFStreamRegistry,
    device: torch.device,
    plastic: bool = True,
    freeze_mid: bool = False,
    reward_offset: float = 0.0,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    deterministic_noise: bool = False,
    collect_diagnostics: bool = False,
    random_rewire_seed: int | None = None,
) -> tuple[list[dict[str, float]], torch.Tensor, dict[str, float] | None]:
    stream_eval = registry.get(world_tag, "eval", reward_offset=reward_offset)
    n_eval = stream_eval.b_unit
    b_eval = n_eval * n_reps
    g_batch = genome.to(device=device, dtype=torch.float32)[None, :].expand(b_eval, spec.dim).contiguous()
    b_seeds = [100_000 + int(train_seed) * 10_000 + r * 1_000 + w_idx for r in range(n_reps) for w_idx in range(n_eval)]
    n_seed = 200_000 + int(train_seed) * 1_000

    override = None
    if random_rewire_seed is not None:
        rw_gen = torch.Generator(device="cpu").manual_seed(int(random_rewire_seed))
        pp = torch.randperm(stream_eval.port_dim, generator=rw_gen).to(device)
        ap = torch.randperm(stream_eval.action_dim, generator=rw_gen).to(device)
        inv_ap = torch.argsort(ap)
        obs_rw = stream_eval.obs_unit[:, :, pp].contiguous()
        tgt_rw = inv_ap[stream_eval.target_unit].contiguous()
        override = (obs_rw, tgt_rw, stream_eval.ready_unit)

    res = _rollout_kernel_fluid_probe(
        spec=spec,
        raw_genomes=g_batch,
        stream=stream_eval,
        n_tile=n_reps,
        birth_seeds=b_seeds,
        noise_seed=n_seed,
        n_mid=n_mid,
        d_ticks=d_ticks,
        device=device,
        plastic=plastic,
        freeze_mid=freeze_mid,
        omit_sensory=omit_sensory,
        deterministic_noise=deterministic_noise,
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


def _aggregate_worlds(
    eval_world_metrics: dict[str, dict[int, list[dict[str, float]]]],
    arm_name: str,
    train_seeds: tuple[int, ...],
    n_eval: int,
) -> dict[str, list[float]]:
    agg: dict[str, list[float]] = {}
    for m in PROBE_METRICS:
        vals: list[float] = []
        for wi in range(n_eval):
            sv = [
                float(eval_world_metrics[arm_name][s][wi][m])
                for s in train_seeds
                if math.isfinite(float(eval_world_metrics[arm_name][s][wi][m]))
            ]
            vals.append(float(np.mean(sv)) if sv else float("nan"))
        agg[m] = vals
    return agg


def _paired_contrasts_table(
    eval_world_agg: dict[str, dict[str, list[float]]], contrasts: tuple[tuple[str, str], ...]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    p_raw: dict[str, float] = {}
    keys: list[str] = []
    for arm_a, arm_b in contrasts:
        if arm_a not in eval_world_agg or arm_b not in eval_world_agg:
            continue
        key = f"{arm_a}__vs__{arm_b}"
        keys.append(key)
        res_m = {m: _paired_comparison(eval_world_agg[arm_a][m], eval_world_agg[arm_b][m]) for m in PROBE_METRICS}
        p_raw[key] = float(res_m["overall_return"]["p_exact"])
        out[key] = {"metrics": res_m}
    if keys:
        p_holm = holm_bonferroni_adjust(p_raw)
        p_fdr = benjamini_hochberg_adjust(p_raw)
        for key in keys:
            out[key]["metrics"]["overall_return"]["p_holm"] = p_holm[key]
            out[key]["metrics"]["overall_return"]["p_fdr"] = p_fdr[key]
    return out


def _decode_summary_rows(
    arm_name: str, genomes_by_seed: dict[int, torch.Tensor], seed_means: dict[int, dict[str, float]]
) -> list[dict[str, Any]]:
    spec = ARM_BY_NAME[arm_name]
    rows: list[dict[str, Any]] = []
    for s, g in sorted(genomes_by_seed.items()):
        dec = decode_kernel_fluid_genome(spec, g.cpu())
        row: dict[str, Any] = {
            "seed": int(s),
            "overall_return": round(seed_means[s]["overall_return"], 5),
            "commit_acc": round(seed_means[s]["commit_acc"], 5),
            "era0_late_acc": round(seed_means[s]["era0_late_acc"], 5),
            "era1_late_acc": round(seed_means[s]["era1_late_acc"], 5),
            "post_switch_acc": round(seed_means[s]["post_switch_acc"], 5),
            "rev4": round(seed_means[s]["revisit_first4_acc"], 5),
            "rev8": round(seed_means[s]["revisit_first8_acc"], 5),
        }
        for pname, pval in dec.items():
            row[pname] = round(float(pval.item()), 4)
        rows.append(row)
    return rows


def run_preflight(
    device: torch.device,
    arms_run: tuple[str, ...] = ALL_ORDER,
    n_mid: int = DEFAULT_N_MID_CFG,
    d_ticks: int = DEFAULT_D_TICKS,
) -> dict[str, Any]:
    """Verify zero banned tokens, zero spills, omit_sensory ~ 0.25, and B=330 s/gen ETA."""
    print(f"=== PREFLIGHT: Kernel Fluid Probe (N_mid={n_mid}, D={d_ticks}) ===", flush=True)
    assert_zero_banned_tokens(__file__, is_path=True)
    kernel_path = Path(__file__).resolve().with_name("kernel_fluid_kernel.py")
    assert_zero_banned_tokens(str(kernel_path), is_path=True)
    print("  ZERO_BANNED_HITS verified on kernel + probe.", flush=True)

    attrs: dict[str, dict[str, int]] = {}
    for tag, sd_k, nw_k, uf_k, un_k in (
        ("3D_W3_Fluid_Hebb", 3, 3, True, False),
        ("3D_W3_Fluid_NP", 3, 3, True, True),
        ("3D_W3_NoFluid_Hebb", 3, 3, False, False),
        ("3D_W3_NoFluid_NP", 3, 3, False, True),
        ("2D_W3_Fluid_Hebb", 2, 3, True, False),
        ("2D_W3_Fluid_NP", 2, 3, True, True),
        ("3D_W4_Fluid_Hebb", 3, 4, True, False),
        ("3D_W5_Fluid_Hebb", 3, 5, True, False),
    ):
        k_at = query_kernel_fluid_attrs(
            device, space_dim=sd_k, n_words=nw_k, action_dim=4, port_dim=16, use_fluid=uf_k, use_np=un_k
        )
        assert k_at["local_spill_bytes"] == 0, f"Spill detected in {tag}: {k_at}"
        attrs[tag] = k_at
    print(f"  Kernel attrs (all local_spill_bytes==0): {attrs}", flush=True)

    reg = _RFStreamRegistry(device)
    s_b4_dev = reg.get("mirror_b4", "dev", reward_offset=0.0)
    s_b4_eval = reg.get("mirror_b4", "eval", reward_offset=0.0)
    b_ev = s_b4_eval.b_unit
    targets = tuple(arms_run) if arms_run else ALL_ORDER
    omit_check: dict[str, float] = {}
    for arm_name in targets:
        spec = ARM_BY_NAME[arm_name]
        g0 = make_kernel_fluid_init_center(spec)[None, :].expand(b_ev, spec.dim).to(device)
        res = _rollout_kernel_fluid_probe(
            spec=spec,
            raw_genomes=g0,
            stream=s_b4_eval,
            n_tile=1,
            birth_seeds=[50 + i for i in range(b_ev)],
            noise_seed=777,
            n_mid=n_mid,
            d_ticks=d_ticks,
            device=device,
            omit_sensory=True,
            record_metrics=True,
            collect_diagnostics=False,
        )
        acc = float(np.mean([r["commit_acc"] for r in res["per_world_metrics"]]))
        omit_check[arm_name] = round(acc, 4)
        assert abs(acc - 0.25) <= 0.025, f"omit_sensory drift for {arm_name}: {acc}"
    print(f"  omit_sensory check: {omit_check} PASS", flush=True)

    rng = torch.Generator(device="cpu").manual_seed(99)
    b_seeds_33 = [7000 + r * 101 for r in range(DEFAULT_BIRTH_REPS)]
    smoke_sec: dict[str, float] = {}
    for arm_name in targets:
        spec = ARM_BY_NAME[arm_name]
        c0 = make_kernel_fluid_init_center(spec)
        cands = c0[None, :] + 0.5 * torch.randn((33, spec.dim), generator=rng, dtype=torch.float32)
        cands[0].copy_(c0)
        _ = _eval_candidates_on_dev(
            spec=spec,
            cand_vecs=cands[:17],
            birth_seeds_reps=b_seeds_33,
            noise_seed=91,
            stream_dev=s_b4_dev,
            n_mid=n_mid,
            d_ticks=d_ticks,
            device=device,
        )
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        sc = _eval_candidates_on_dev(
            spec=spec,
            cand_vecs=cands,
            birth_seeds_reps=b_seeds_33,
            noise_seed=91,
            stream_dev=s_b4_dev,
            n_mid=n_mid,
            d_ticks=d_ticks,
            device=device,
        )
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        smoke_sec[arm_name] = round(dt, 4)
        assert torch.isfinite(sc).all()
        print(f"  smoke {arm_name:<22s} (dim={spec.dim:2d}, D={d_ticks}): {dt:.4f} s/gen | center={float(sc[0]):+.4f}", flush=True)

    sum_s_per_gen = sum(smoke_sec.values())
    est_2w_60g = sum_s_per_gen * 4.0 * 63.0 + 480.0
    print(
        f"  Sum s/gen across {len(targets)} arms (1 seed, 1 world): {sum_s_per_gen:.2f} s/gen | "
        f"Est 2-world x 2-seed x 60-gen wall: {est_2w_60g / 60.0:.1f} min",
        flush=True,
    )
    return {
        "zero_banned_hits": True,
        "kernel_attrs": attrs,
        "omit_sensory_init": omit_check,
        "smoke_sec_per_gen_B330": smoke_sec,
        "sum_sec_per_gen": round(sum_s_per_gen, 2),
        "est_2world_60gen_min": round(est_2w_60g / 60.0, 2),
    }


def run_world_study(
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
    n_mid: int,
    d_ticks: int,
    n_reps: int,
    arms_order: tuple[str, ...] = ALL_ORDER,
) -> dict[str, Any]:
    report_key = f"report::{world_tag}"
    if report_key in ckpt_state:
        print(f"\nLoaded cached report for {world_tag}.", flush=True)
        return ckpt_state[report_key]

    t_w0 = time.perf_counter()
    stream_eval = registry.get(world_tag, "eval", reward_offset=0.0)
    n_eval = stream_eval.b_unit

    print(
        f"\n=== Phase 1 ({world_tag}): Kernel Fluid Evolution (gens={evo_gens}, pairs={pop_pairs}, N_mid={n_mid}, D={d_ticks}) ===",
        flush=True,
    )
    arm_genomes: dict[str, dict[int, torch.Tensor]] = {a: {} for a in arms_order}
    train_logs: dict[str, dict[str, Any]] = {a: {} for a in arms_order}

    for arm_name in arms_order:
        spec = ARM_BY_NAME[arm_name]
        for s in train_seeds:
            ck_key = f"train::{world_tag}::{arm_name}::s{s}"
            if ck_key in ckpt_state:
                g_vec = ckpt_state[ck_key]["genome"].clone()
                tlog = ckpt_state[ck_key]["tlog"]
                src_tag = "ckpt"
            else:
                g_vec, tlog = train_kernel_fluid_arm_seed(
                    world_tag=world_tag,
                    spec=spec,
                    train_seed=s,
                    evo_gens=evo_gens,
                    init_pop=init_pop,
                    pop_pairs=pop_pairs,
                    birth_reps=birth_reps,
                    n_mid=n_mid,
                    d_ticks=d_ticks,
                    registry=registry,
                    device=device,
                )
                ckpt_state[ck_key] = {"genome": g_vec.detach().cpu(), "tlog": tlog}
                ckpt_save_fn()
                src_tag = f"{tlog['train_sec']:.1f}s"
            arm_genomes[arm_name][s] = g_vec
            train_logs[arm_name][str(s)] = tlog
            print(
                f"  [{world_tag}] {arm_name:<22s} {spec.space_dim}D dim={spec.dim:2d} seed={s} "
                f"({src_tag}, {tlog['selected_stage']}) dev={tlog['final_dev_score']:+.4f}",
                flush=True,
            )

    print(f"\n=== Phase 2 ({world_tag}): Blind 20-World EVAL & Diagnostics ===", flush=True)
    eval_world_metrics: dict[str, dict[int, list[dict[str, float]]]] = {a: {} for a in arms_order}
    eval_seed_means: dict[str, dict[int, dict[str, float]]] = {a: {} for a in arms_order}
    eval_rewards: dict[str, dict[int, torch.Tensor]] = {a: {} for a in arms_order}
    diag_by_arm: dict[str, dict[str, float]] = {}

    for arm_name in arms_order:
        spec = ARM_BY_NAME[arm_name]
        seed_diags: list[dict[str, float]] = []
        for s in train_seeds:
            per_w, rew_t, diag = _evaluate_arm_probe(
                world_tag=world_tag,
                spec=spec,
                genome=arm_genomes[arm_name][s],
                train_seed=s,
                n_mid=n_mid,
                d_ticks=d_ticks,
                n_reps=n_reps,
                registry=registry,
                device=device,
                collect_diagnostics=True,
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

    eval_world_agg = {a: _aggregate_worlds(eval_world_metrics, a, train_seeds, n_eval) for a in arms_order}
    eval_summary_ci95 = {a: {m: _summarize_vector(eval_world_agg[a][m]) for m in PROBE_METRICS} for a in arms_order}
    seed_stats = {
        a: {
            m: {
                "per_seed": [round(float(eval_seed_means[a][s][m]), 5) for s in train_seeds],
                "mean": round(float(np.mean([eval_seed_means[a][s][m] for s in train_seeds])), 5),
                "std": round(float(np.std([eval_seed_means[a][s][m] for s in train_seeds], ddof=1)) if len(train_seeds) > 1 else 0.0, 5),
            }
            for m in SEED_SUMMARY_METRICS
        }
        for a in arms_order
    }
    paired_contrasts = _paired_contrasts_table(eval_world_agg, PAIRED_CONTRASTS)
    decoded_genomes = {a: _decode_summary_rows(a, arm_genomes[a], eval_seed_means[a]) for a in arms_order}

    print(f"\n=== Phase 3 ({world_tag}): Causal Controls & Empirical R_rot_rand Baseline ===", flush=True)
    ctrl_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("no_plasticity", "intact_minus_ctrl", {"plastic": False}),
        ("freeze_middle", "intact_minus_ctrl", {"freeze_mid": True}),
        ("shuffled_reward", "intact_minus_ctrl", {"use_shuf": True}),
        ("omit_sensory", "intact_minus_ctrl", {"omit_sensory": True}),
        ("tax_neg005", "ctrl_minus_intact", {"reward_offset": -0.05}),
        ("random_rewire", "ctrl_minus_intact", {"rewire_seed": 9991}),
    ]
    causal_controls: dict[str, Any] = {}
    for ctrl_name, diff_dir, ckw in ctrl_specs:
        causal_controls[ctrl_name] = {}
        is_np_ctrl = (ctrl_name == "no_plasticity")
        for arm_name in arms_order:
            spec = ARM_BY_NAME[arm_name]
            per_seed_rows: list[list[dict[str, float]]] = []
            np_r_rot_vals: list[float] = []
            for s in train_seeds:
                shuf_r = None
                if ckw.get("use_shuf", False):
                    perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + int(s))
                    t_perm = torch.randperm(stream_eval.total_ticks, generator=perm_gen).to(device)
                    shuf_r = eval_rewards[arm_name][s][t_perm].contiguous()
                rows_c, _, diag_c = _evaluate_arm_probe(
                    world_tag=world_tag,
                    spec=spec,
                    genome=arm_genomes[arm_name][s],
                    train_seed=s,
                    n_mid=n_mid,
                    d_ticks=d_ticks,
                    n_reps=n_reps,
                    registry=registry,
                    device=device,
                    plastic=bool(ckw.get("plastic", True)),
                    freeze_mid=bool(ckw.get("freeze_mid", False)),
                    reward_offset=float(ckw.get("reward_offset", 0.0)),
                    shuffled_rewards=shuf_r,
                    omit_sensory=bool(ckw.get("omit_sensory", False)),
                    collect_diagnostics=is_np_ctrl and spec.use_fluid,
                    random_rewire_seed=ckw.get("rewire_seed"),
                )
                per_seed_rows.append(rows_c)
                if is_np_ctrl and spec.use_fluid and diag_c is not None and "r_rot" in diag_c:
                    np_r_rot_vals.append(float(diag_c["r_rot"]))

            if is_np_ctrl and spec.use_fluid and np_r_rot_vals:
                r_rot_rand = round(float(np.mean(np_r_rot_vals)), 5)
                diag_by_arm[arm_name]["r_rot_rand"] = r_rot_rand
                diag_by_arm[arm_name]["delta_r_rot"] = round(float(diag_by_arm[arm_name]["r_rot"]) - r_rot_rand, 5)

            ctrl_agg = {
                m: [float(np.mean([float(per_seed_rows[si][wi][m]) for si in range(len(train_seeds))])) for wi in range(n_eval)]
                for m in KEY_CONTROL_METRICS
            }
            if ctrl_name == "tax_neg005":
                ctrl_agg["adj_overall_return"] = [v + 0.05 for v in ctrl_agg["overall_return"]]
            ctrl_ci95 = {m: _summarize_vector(vals) for m, vals in ctrl_agg.items()}
            paired_diff = {
                m: _paired_comparison(eval_world_agg[arm_name][m], ctrl_agg[m])
                if diff_dir == "intact_minus_ctrl"
                else _paired_comparison(
                    ctrl_agg["adj_overall_return"] if (ctrl_name == "tax_neg005" and m == "overall_return") else ctrl_agg[m],
                    eval_world_agg[arm_name][m],
                )
                for m in KEY_CONTROL_METRICS
            }
            causal_controls[ctrl_name][arm_name] = {"ci95": ctrl_ci95, "paired_diff_vs_intact": paired_diff}

    print(f"\n=== Phase 4 ({world_tag}): Zero-Shot Width Scaling N_mid in {SCALE_MIDS} ===", flush=True)
    scale_arms = [a for a in SCALE_ARMS if a in arms_order]
    zeroshot_scaling: dict[str, dict[str, Any]] = {a: {} for a in scale_arms}
    for arm_name in scale_arms:
        spec = ARM_BY_NAME[arm_name]
        for nm in SCALE_MIDS:
            per_seed_rows = []
            for s in train_seeds:
                rows_n, _, _ = _evaluate_arm_probe(
                    world_tag=world_tag,
                    spec=spec,
                    genome=arm_genomes[arm_name][s],
                    train_seed=s,
                    n_mid=nm,
                    d_ticks=d_ticks,
                    n_reps=n_reps,
                    registry=registry,
                    device=device,
                )
                per_seed_rows.append(rows_n)
            sc_agg = {
                m: [float(np.mean([float(per_seed_rows[si][wi][m]) for si in range(len(train_seeds))])) for wi in range(n_eval)]
                for m in ("overall_return", "commit_acc", "era1_late_acc", "revisit_first4_acc", "revisit_first8_acc")
            }
            zeroshot_scaling[arm_name][str(nm)] = {m: _summarize_vector(vals) for m, vals in sc_agg.items()}

    report = {
        "world_tag": world_tag,
        "world_wall_sec": round(time.perf_counter() - t_w0, 2),
        "train_logs": train_logs,
        "eval_summary_ci95": eval_summary_ci95,
        "seed_stats": seed_stats,
        "paired_contrasts": paired_contrasts,
        "baseline_diagnostics": diag_by_arm,
        "decoded_genomes": decoded_genomes,
        "causal_controls": causal_controls,
        "zeroshot_scaling": zeroshot_scaling,
        "eval_seed_means": {a: {str(s): eval_seed_means[a][s] for s in train_seeds} for a in arms_order},
    }
    ckpt_state[report_key] = report
    ckpt_save_fn()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Kernel Fluid Tissue Probe.")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--worlds", type=str, default=",".join(WORLD_TAGS))
    parser.add_argument("--arms", type=str, default=",".join(ALL_ORDER))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_TRAIN_SEEDS))
    parser.add_argument("--evo-gens", type=int, default=DEFAULT_EVO_GENS)
    parser.add_argument("--init-pop", type=int, default=DEFAULT_INIT_POP)
    parser.add_argument("--pop-pairs", type=int, default=DEFAULT_POP_PAIRS)
    parser.add_argument("--birth-reps", type=int, default=DEFAULT_BIRTH_REPS)
    parser.add_argument("--eval-reps", type=int, default=DEFAULT_EVAL_REPS)
    parser.add_argument("--n-mid", type=int, default=DEFAULT_N_MID_CFG)
    parser.add_argument("--d-ticks", type=int, default=DEFAULT_D_TICKS)
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_PATH))
    parser.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT_PATH))
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    dev = torch.device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    worlds_run = tuple(w.strip() for w in str(args.worlds).split(",") if w.strip())
    arms_run = tuple(a.strip() for a in str(args.arms).split(",") if a.strip())

    preflight_res = run_preflight(dev, arms_run=arms_run, n_mid=int(args.n_mid), d_ticks=int(args.d_ticks))
    if args.preflight and not args.run:
        return

    ckpt_path = Path(args.ckpt)
    out_path = Path(args.out)
    ckpt_state: dict[str, Any] = {} if (args.no_resume or not ckpt_path.exists()) else torch.load(ckpt_path, map_location="cpu", weights_only=False)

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
            train_seeds=tuple(int(s) for s in args.seeds),
            evo_gens=int(args.evo_gens),
            init_pop=int(args.init_pop),
            pop_pairs=int(args.pop_pairs),
            birth_reps=int(args.birth_reps),
            n_mid=int(args.n_mid),
            d_ticks=int(args.d_ticks),
            n_reps=int(args.eval_reps),
            arms_order=arms_run,
        )

    total_wall = round(time.perf_counter() - t_all, 2)
    payload = {
        "protocol": "kernel_fluid_7arm_20seed",
        "config": {
            "worlds": list(worlds_run),
            "arms": list(arms_run),
            "train_seeds": [int(s) for s in args.seeds],
            "init_pop": int(args.init_pop),
            "evo_gens": int(args.evo_gens),
            "pop_pairs": int(args.pop_pairs),
            "birth_reps": int(args.birth_reps),
            "n_mid": int(args.n_mid),
            "d_ticks": int(args.d_ticks),
            "eval_reps": int(args.eval_reps),
            "total_wall_sec": total_wall,
        },
        "preflight": preflight_res,
        "worlds": reports_by_world,
    }
    _save_json_atomic(payload, out_path)
    print(f"\nSaved Kernel Fluid probe results to `{out_path}` ({total_wall:.1f}s total).", flush=True)


if __name__ == "__main__":
    main()
