"""High-Resolution Symmetric Sparse Spatial Fluid 5-Arm Evolutionary Benchmark.

Zero-BPTT, pure-FP32 NVRTC-accelerated benchmark (`N_mid=192`, `K_SYN=32`, `K_FL=32`, unbounded evolved `D >= 1`)
evaluating all-evolved spatial fluid tissue (ZERO artificial upper/lower bounds) on formal continual multi-era worlds
(`mirror_b4` and `mirror_s_long`, `P=16, A=4, T=3600 = 1200+1200+1200`, `DEV=5101..5105`,
blind `EVAL=5201..5220`):

  1. `2D_Fluid_HighRes`    (`space_dim=2`, Fluid, Uniform, Homeostasis, ZeroNoise, `20D`)
  2. `2D_NoFluid_HighRes`  (`space_dim=2`, NoFluid, Uniform, Homeostasis, ZeroNoise, `13D`)
  3. `3D_Fluid_Matched`    (`space_dim=3`, Fluid, Uniform, Homeostasis, ZeroNoise, `20D`)
  4. `2D_Fluid_MultiNuclei`(`space_dim=2`, Fluid, `G=3` Gaussian nuclei fields, ZeroNoise, `56D`)
  5. `2D_Fluid_EvolvedNoise`(`space_dim=2`, Fluid, Uniform, Homeostasis, Evolved PCG Rademacher `sigma_eps+np_mix`, `22D`)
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
from experiments.genomic_agent.highres_fluid_kernel import (
    DEFAULT_N_MID,
    highres_fluid_rollout,
    init_highres_fluid_batch,
    permute_highres_state_and_params,
    query_highres_kernel_attrs,
    rollout_highres_pytorch,
)
from experiments.genomic_agent.kernel_fluid_kernel import _wrap_diff
from experiments.genomic_agent.minimal_ablation_study import (
    _paired_comparison,
    _save_ckpt_atomic,
    _save_json_atomic,
    _summarize_vector,
)
from experiments.genomic_agent.readout_free_probe import _RFStreamRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "highres-fluid-probe"
DEFAULT_OUT_PATH = DATA_DIR / "highres_fluid_20seed.json"
DEFAULT_CKPT_PATH = DATA_DIR / "highres_fluid_unbounded_ckpt.pt"

WORLD_TAGS: tuple[str, ...] = ("mirror_b4", "mirror_s_long")
DEFAULT_N_MID_CFG: int = DEFAULT_N_MID
DEFAULT_TRAIN_SEEDS: tuple[int, ...] = (0, 1)
DEFAULT_INIT_POP: int = 64
DEFAULT_POP_PAIRS: int = 16
DEFAULT_BIRTH_REPS: int = 2
DEFAULT_EVO_GENS: int = 40
DEFAULT_EVAL_REPS: int = 4
DEFAULT_CHUNK_TRIALS: int = 150

NUM_NUCLEI: int = 3
NUCLEUS_MOD_NAMES: tuple[str, ...] = (
    "lam_u",
    "lam_e",
    "eta_w",
    "cov_mix",
    "h_target",
    "eta_th",
    "nu",
    "c_f",
)
NUCLEUS_BASE_IDX: tuple[int, ...] = (1, 2, 5, 4, 7, 8, 14, 15)
NUCLEUS_INIT_CENTERS: tuple[tuple[float, float], ...] = (
    (0.15, 0.20),
    (0.50, 0.50),
    (0.85, 0.80),
)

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
class HighResArmSpec:
    name: str
    space_dim: int
    use_fluid: bool
    multi_nuclei: bool
    use_noise: bool
    dim: int


ARMS: tuple[HighResArmSpec, ...] = (
    HighResArmSpec("2D_Fluid_HighRes", 2, True, False, False, 20),
    HighResArmSpec("2D_NoFluid_HighRes", 2, False, False, False, 13),
    HighResArmSpec("3D_Fluid_Matched", 3, True, False, False, 20),
    HighResArmSpec("2D_Fluid_MultiNuclei", 2, True, True, False, 56),
    HighResArmSpec("2D_Fluid_EvolvedNoise", 2, True, False, True, 22),
)
ARM_BY_NAME: dict[str, HighResArmSpec] = {a.name: a for a in ARMS}
ALL_ORDER: tuple[str, ...] = tuple(a.name for a in ARMS)

PAIRED_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("2D_Fluid_HighRes", "2D_NoFluid_HighRes"),
    ("2D_Fluid_HighRes", "3D_Fluid_Matched"),
    ("2D_Fluid_MultiNuclei", "2D_Fluid_HighRes"),
    ("2D_Fluid_EvolvedNoise", "2D_Fluid_HighRes"),
    ("2D_Fluid_EvolvedNoise", "2D_NoFluid_HighRes"),
)


def _logit(p: float) -> float:
    pc = min(0.9999, max(0.0001, float(p)))
    return math.log(pc / (1.0 - pc))


def make_highres_init_center(spec: HighResArmSpec) -> torch.Tensor:
    """Natural-domain genome origin (`exp` for R+, `sigmoid` for (0,1), identity for R; ZERO artificial bounds)."""
    vals: list[float] = [
        math.log(0.55),                                             # 0: z_init_std in (0, +inf)
        _logit(0.50),                                               # 1: lam_u in (0, 1)
        _logit(0.30),                                               # 2: lam_e in (0, 1)
        _logit(0.008),                                              # 3: lam_bar in (0, 1)
        0.50,                                                       # 4: cov_mix in (-inf, +inf)
        math.log(0.20),                                             # 5: eta_w in (0, +inf)
        math.log(2.50),                                             # 6: w_scale in (0, +inf)
        math.log(0.06),                                             # 7: h_target in (0, +inf)
        math.log(0.006),                                            # 8: eta_th in (0, +inf)
        math.log(0.14),                                             # 9: l_syn in (0, +inf)
        _logit(0.05),                                               # 10: lam_r in (0, 1)
        -0.15,                                                      # 11: r_floor in (-inf, +inf)
        math.log(20.0),                                             # 12: d_ticks in Z_{>=1} (unbounded)
    ]
    if spec.use_fluid:
        vals.extend(
            [
                math.log(0.14),                                     # 13: l_field in (0, +inf)
                _logit(0.28),                                       # 14: nu in (0, 1)
                math.log(0.80),                                     # 15: c_f in (0, +inf)
                math.log(0.80),                                     # 16: c_p in (0, +inf)
                math.log(0.60),                                     # 17: c_dam in (0, +inf)
                math.log(0.60),                                     # 18: c_alpha in (0, +inf)
                math.log(0.60),                                     # 19: c_rho in (0, +inf)
            ]
        )
    if spec.use_noise:
        vals.extend(
            [
                math.log(0.18),                                     # 20: sigma_eps in (0, +inf)
                _logit(0.50),                                       # 21: np_mix in (0, 1)
            ]
        )
    if spec.multi_nuclei:
        for mx, my in NUCLEUS_INIT_CENTERS:
            vals.extend(
                [
                    _logit(mx),                                     # mu_x in (0, 1)
                    float(my),                                      # mu_y on periodic S^1 (unbounded)
                    math.log(0.22),                                 # sigma_g in (0, +inf)
                    math.log(0.35),                                 # w_mix_g in (0, +inf)
                ]
            )
            vals.extend([0.0] * 8)

    out = torch.tensor(vals, dtype=torch.float32)
    assert out.numel() == spec.dim, f"{spec.name} init center {out.numel()} != {spec.dim}"
    return out


def _decode_lam_u(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


def _decode_lam_e(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


def _decode_eta_w(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(x)


def _decode_cov_mix(x: torch.Tensor) -> torch.Tensor:
    return x


def _decode_h_target(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(x)


def _decode_eta_th(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(x)


def _decode_nu(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


def _decode_c_f(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(x)


_MOD_DECODERS: tuple[Callable[[torch.Tensor], torch.Tensor], ...] = (
    _decode_lam_u,
    _decode_lam_e,
    _decode_eta_w,
    _decode_cov_mix,
    _decode_h_target,
    _decode_eta_th,
    _decode_nu,
    _decode_c_f,
)


def decode_highres_genome(spec: HighResArmSpec, raw_g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Decode `(..., dim)` raw genome via pure mathematical domain maps (ZERO artificial bounds)."""
    if int(raw_g.shape[-1]) != spec.dim:
        raise ValueError(f"{spec.name} expects dim={spec.dim}, got {raw_g.shape[-1]}")

    z0 = raw_g[..., 0]
    zeros = torch.zeros_like(z0)
    out: dict[str, torch.Tensor] = {
        "z_init_std": torch.exp(raw_g[..., 0]),
        "lam_u": _decode_lam_u(raw_g[..., 1]),
        "lam_e": _decode_lam_e(raw_g[..., 2]),
        "lam_bar": torch.sigmoid(raw_g[..., 3]),
        "cov_mix": _decode_cov_mix(raw_g[..., 4]),
        "eta_w": _decode_eta_w(raw_g[..., 5]),
        "w_scale": torch.exp(raw_g[..., 6]),
        "h_target": _decode_h_target(raw_g[..., 7]),
        "eta_th": _decode_eta_th(raw_g[..., 8]),
        "l_syn": torch.exp(raw_g[..., 9]).clamp_min(1e-6),
        "lam_r": torch.sigmoid(raw_g[..., 10]),
        "r_floor": raw_g[..., 11],
        "d_ticks": torch.round(torch.exp(raw_g[..., 12])).clamp_min(1.0).to(torch.int32),
    }

    if spec.use_fluid:
        out.update(
            {
                "l_field": torch.exp(raw_g[..., 13]).clamp_min(1e-6),
                "nu": _decode_nu(raw_g[..., 14]),
                "c_f": _decode_c_f(raw_g[..., 15]),
                "c_p": torch.exp(raw_g[..., 16]),
                "c_dam": torch.exp(raw_g[..., 17]),
                "c_alpha": torch.exp(raw_g[..., 18]),
                "c_rho": torch.exp(raw_g[..., 19]),
            }
        )
    else:
        out.update(
            {
                "l_field": torch.full_like(z0, 0.14),
                "nu": torch.full_like(z0, 0.28),
                "c_f": zeros,
                "c_p": zeros,
                "c_dam": zeros,
                "c_alpha": zeros,
                "c_rho": zeros,
            }
        )

    if spec.use_noise:
        out["sigma_eps"] = torch.exp(raw_g[..., 20])
        out["np_mix"] = torch.sigmoid(raw_g[..., 21])
    else:
        out["sigma_eps"] = zeros
        out["np_mix"] = zeros

    return out


def _make_multinuclei_node_fn(raw_g: torch.Tensor) -> Callable[[torch.Tensor], dict[str, torch.Tensor]]:
    """Build unbounded spatial nucleus-field modulation `node_param_fn(pos_tis)` for `(B, 56)` genomes."""
    mu_list: list[torch.Tensor] = []
    sig_list: list[torch.Tensor] = []
    wmix_list: list[torch.Tensor] = []
    off_list: list[torch.Tensor] = []
    for g_idx in range(NUM_NUCLEI):
        off = 20 + 12 * g_idx
        mu_list.append(torch.stack([torch.sigmoid(raw_g[:, off + 0]), torch.remainder(raw_g[:, off + 1], 1.0)], dim=-1))
        sig_list.append(torch.exp(raw_g[:, off + 2]).clamp_min(1e-6))
        wmix_list.append(torch.exp(raw_g[:, off + 3]))
        off_list.append(raw_g[:, off + 4 : off + 12])

    mu_g = torch.stack(mu_list, dim=1)          # (B, G, 2)
    sigma_g = torch.stack(sig_list, dim=1)      # (B, G)
    w_mix_g = torch.stack(wmix_list, dim=1)     # (B, G)
    offsets_g = torch.stack(off_list, dim=1)    # (B, G, 8)
    base_raw = raw_g[:, list(NUCLEUS_BASE_IDX)] # (B, 8)

    def _node_fn(pos_tis: torch.Tensor) -> dict[str, torch.Tensor]:
        d_ng = _wrap_diff(pos_tis[:, :, None, :], mu_g[:, None, :, :])  # (B, N_tis, G, 2)
        d2_ng = (d_ng * d_ng).sum(dim=-1)                               # (B, N_tis, G)
        phi_ng = w_mix_g[:, None, :] * torch.exp(-d2_ng / (2.0 * sigma_g[:, None, :] ** 2))
        delta_raw = torch.einsum("bng,bgk->bnk", phi_ng, offsets_g)     # (B, N_tis, 8)
        eff_raw = base_raw[:, None, :] + delta_raw
        return {
            name: decoder(eff_raw[..., idx])
            for idx, (name, decoder) in enumerate(zip(NUCLEUS_MOD_NAMES, _MOD_DECODERS))
        }

    return _node_fn


def init_highres_arm_batch(
    spec: HighResArmSpec,
    *,
    raw_genomes: torch.Tensor,
    birth_seeds: list[int],
    port_dim: int,
    n_mid: int,
    action_dim: int,
    noise_seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    g_dev = raw_genomes.to(device=device, dtype=torch.float32)
    dec = decode_highres_genome(spec, g_dev)
    node_fn = _make_multinuclei_node_fn(g_dev) if spec.multi_nuclei else None
    return init_highres_fluid_batch(
        b_size=int(g_dev.shape[0]),
        space_dim=spec.space_dim,
        port_dim=int(port_dim),
        n_mid=int(n_mid),
        action_dim=int(action_dim),
        birth_seeds=birth_seeds,
        device=device,
        use_fluid=spec.use_fluid,
        use_noise=spec.use_noise,
        z_init_std=dec["z_init_std"],
        lam_u=dec["lam_u"],
        lam_e=dec["lam_e"],
        lam_bar=dec["lam_bar"],
        cov_mix=dec["cov_mix"],
        eta_w=dec["eta_w"],
        w_scale=dec["w_scale"],
        h_target=dec["h_target"],
        eta_th=dec["eta_th"],
        l_syn=dec["l_syn"],
        lam_r=dec["lam_r"],
        r_floor=dec["r_floor"],
        l_field=dec["l_field"],
        nu=dec["nu"],
        c_f=dec["c_f"],
        c_p=dec["c_p"],
        c_dam=dec["c_dam"],
        c_alpha=dec["c_alpha"],
        c_rho=dec["c_rho"],
        sigma_eps=dec["sigma_eps"],
        np_mix=dec["np_mix"],
        d_ticks=dec["d_ticks"],
        noise_seed=int(noise_seed),
        node_param_fn=node_fn,
    )


def _rollout_highres_probe(
    *,
    spec: HighResArmSpec,
    raw_genomes: torch.Tensor,
    stream: Any,
    n_tile: int,
    birth_seeds: list[int],
    noise_seed: int,
    n_mid: int,
    chunk_trials: int,
    device: torch.device,
    plastic: bool = True,
    omit_sensory: bool = False,
    deterministic_noise: bool = False,
    shuffled_rewards: torch.Tensor | None = None,
    record_metrics: bool = False,
    collect_diagnostics: bool = False,
    override_obs_tgt: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, Any]:
    p_dim = int(stream.port_dim)
    a_dim = int(stream.action_dim)
    k_total = int(stream.total_ticks)
    b_size = int(raw_genomes.shape[0])
    n_tis = int(n_mid) + a_dim
    if len(birth_seeds) != b_size or b_size != n_tile * stream.b_unit:
        raise ValueError(f"Batch mismatch: b={b_size}, seeds={len(birth_seeds)}, n_tile*unit={n_tile * stream.b_unit}")

    sb, pb = init_highres_arm_batch(
        spec,
        raw_genomes=raw_genomes,
        birth_seeds=birth_seeds,
        port_dim=p_dim,
        n_mid=n_mid,
        action_dim=a_dim,
        noise_seed=noise_seed,
        device=device,
    )

    obs_u = stream.obs_unit if override_obs_tgt is None else override_obs_tgt[0]
    tgt_u = stream.target_unit if override_obs_tgt is None else override_obs_tgt[1]
    rdy_u = stream.ready_unit if override_obs_tgt is None else override_obs_tgt[2]

    rec_rew = torch.zeros((k_total, b_size), dtype=torch.float32, device=device) if record_metrics else None
    rec_cm = torch.zeros((k_total, b_size), dtype=torch.bool, device=device) if record_metrics else None
    rec_ht = torch.zeros((k_total, b_size), dtype=torch.bool, device=device) if record_metrics else None

    diag_acc = torch.zeros((b_size, 2), dtype=torch.float64, device=device) if collect_diagnostics else None
    diag_extrema = None
    if collect_diagnostics:
        diag_extrema = torch.zeros((b_size, 3), dtype=torch.float32, device=device)
        diag_extrema[:, 0].fill_(1e9)
        diag_extrema[:, 2] = sb["W_T"].abs().amax(dim=(1, 2))

    highres_fluid_rollout(
        b_size=b_size,
        k_start=0,
        k_end=k_total,
        n_ticks_per_trial=None,
        plastic=plastic,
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
        rec_rew=rec_rew,
        rec_cm=rec_cm,
        rec_ht=rec_ht,
        diag_acc=diag_acc,
        diag_extrema=diag_extrema,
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
        assert diag_acc is not None and diag_extrema is not None
        ready_per_world = max(1.0, float(rdy_u.to(torch.float32).sum().item()) / float(stream.b_unit))
        d_ticks_f64 = pb["d_ticks"].to(torch.float64)
        total_step_ticks_b = float(k_total) * d_ticks_f64
        w_t = sb["W_T"]
        diag_dict: dict[str, float] = {
            "d_ticks_mean": round(float(d_ticks_f64.mean().item()), 2),
            "s_to_m_shortcuts": int(pb["s_to_m_shortcuts"]),
            "dead_motor_frac": round(float(sb["dead_cnt"].mean().item()) / ready_per_world, 5),
            "active_motor_mean": round(float(sb["act_cnt"].mean().item()) / ready_per_world, 5),
            "max_w_abs": round(float(diag_extrema[:, 2].max().item()), 5),
            "w_rms": round(float((w_t * w_t).mean().sqrt().item()), 5),
            "theta_rms": round(float(sb["theta"].pow(2).mean().sqrt().item()), 5),
            "mean_h_mid": round(float(sb["h"][:, :n_mid].abs().mean().item()), 5),
        }
        if spec.use_fluid:
            diag_dict.update(
                {
                    "vx_mean": round(float((diag_acc[:, 0] / total_step_ticks_b).mean().item()), 5),
                    "v_norm": round(float((diag_acc[:, 1] / total_step_ticks_b).mean().item()), 5),
                    "min_rho": round(float(diag_extrema[:, 0].min().item()), 5),
                    "mass_drift_max": float(diag_extrema[:, 1].max().item()),
                }
            )
        out["diagnostics"] = diag_dict
    return out


def _eval_candidates_on_dev(
    *,
    spec: HighResArmSpec,
    cand_vecs: torch.Tensor,
    birth_seeds_reps: list[int],
    noise_seed: int,
    stream_dev: Any,
    n_mid: int,
    chunk_trials: int,
    device: torch.device,
) -> torch.Tensor:
    """Evaluate candidates sorted by evolved `d_ticks` in L2-resident sub-batches (`<=170` orgs/launch)."""
    n_dev = int(stream_dev.b_unit)
    n_reps = len(birth_seeds_reps)
    c_tot = int(cand_vecs.shape[0])
    w_per_cand = n_reps * n_dev
    max_cands_launch = max(1, 170 // w_per_cand)

    d_cands = decode_highres_genome(spec, cand_vecs)["d_ticks"]
    order = torch.argsort(d_cands)
    cand_sorted = cand_vecs[order]

    scores: list[torch.Tensor] = []
    for st in range(0, c_tot, max_cands_launch):
        c_sub = cand_sorted[st : min(c_tot, st + max_cands_launch)]
        k_c = int(c_sub.shape[0])
        b_tot = k_c * w_per_cand
        batched_g = c_sub[:, None, :].expand(k_c, w_per_cand, spec.dim).reshape(b_tot, spec.dim).contiguous()
        b_seeds_flat = [int(bs) * 31 + w_idx for _ in range(k_c) for bs in birth_seeds_reps for w_idx in range(n_dev)]
        res = _rollout_highres_probe(
            spec=spec,
            raw_genomes=batched_g,
            stream=stream_dev,
            n_tile=k_c * n_reps,
            birth_seeds=b_seeds_flat,
            noise_seed=noise_seed,
            n_mid=n_mid,
            chunk_trials=chunk_trials,
            device=device,
            plastic=True,
        )
        raw_ret = torch.tensor(res["overall_return_per_org"], dtype=torch.float32)
        safe_ret = torch.nan_to_num(raw_ret, nan=-1e6, posinf=-1e6, neginf=-1e6)
        scores.append(safe_ret.reshape(k_c, w_per_cand).mean(dim=-1))
    cat_scores = torch.cat(scores, dim=0)
    out = torch.empty_like(cat_scores)
    out[order] = cat_scores
    return out


def train_highres_arm_seed(
    *,
    world_tag: str,
    spec: HighResArmSpec,
    train_seed: int,
    evo_gens: int,
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    n_mid: int,
    chunk_trials: int,
    registry: _RFStreamRegistry,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    center_init = make_highres_init_center(spec)
    stream_dev = registry.get(world_tag, "dev", reward_offset=0.0)
    n_off = 2 * int(pop_pairs)

    rng = torch.Generator(device="cpu").manual_seed(31_000 + int(train_seed) * 131 + 17)
    t_start = time.perf_counter()

    init_cands = center_init[None, :] + 0.45 * torch.randn((init_pop, spec.dim), generator=rng, dtype=torch.float32)
    init_cands[0].copy_(center_init)
    init_b_seeds = [6_000 + int(train_seed) * 100 + r * 101 for r in range(birth_reps)]
    init_scores = _eval_candidates_on_dev(
        spec=spec,
        cand_vecs=init_cands,
        birth_seeds_reps=init_b_seeds,
        noise_seed=45_000 + int(train_seed) * 100,
        stream_dev=stream_dev,
        n_mid=n_mid,
        chunk_trials=chunk_trials,
        device=device,
    )
    best_init_idx = int(torch.argmax(init_scores).item())
    best_init_score = float(init_scores[best_init_idx].item())

    mu = init_cands[best_init_idx].clone()
    sigma = torch.full((spec.dim,), 0.35, dtype=torch.float32)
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
            chunk_trials=chunk_trials,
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
        sigma = torch.clamp(sigma * torch.exp(0.055 * (ms_hat / (torch.sqrt(vs_hat) + eps_a))), 1e-3, 3.0)

    final_b_seeds = [8_000 + int(train_seed) * 100 + r * 101 for r in range(birth_reps)]
    ver_scores = _eval_candidates_on_dev(
        spec=spec,
        cand_vecs=torch.stack([best_center, last_center], dim=0),
        birth_seeds_reps=final_b_seeds,
        noise_seed=55_000 + int(train_seed) * 100,
        stream_dev=stream_dev,
        n_mid=n_mid,
        chunk_trials=chunk_trials,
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
        "selected_d_ticks": int(decode_highres_genome(spec, selected)["d_ticks"].item()),
        "dev_trace": dev_trace,
    }


def _evaluate_arm_probe(
    *,
    world_tag: str,
    spec: HighResArmSpec,
    genome: torch.Tensor,
    train_seed: int,
    n_mid: int,
    chunk_trials: int,
    n_reps: int,
    registry: _RFStreamRegistry,
    device: torch.device,
    plastic: bool = True,
    reward_offset: float = 0.0,
    shuffled_rewards: torch.Tensor | None = None,
    omit_sensory: bool = False,
    deterministic_noise: bool = False,
    collect_diagnostics: bool = False,
    random_rewire_seed: int | None = None,
) -> tuple[list[dict[str, float]], torch.Tensor, dict[str, float] | None]:
    stream_eval = registry.get(world_tag, "eval", reward_offset=reward_offset)
    n_eval = int(stream_eval.b_unit)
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

    res = _rollout_highres_probe(
        spec=spec,
        raw_genomes=g_batch,
        stream=stream_eval,
        n_tile=n_reps,
        birth_seeds=b_seeds,
        noise_seed=n_seed,
        n_mid=n_mid,
        chunk_trials=chunk_trials,
        device=device,
        plastic=plastic,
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
        g_cpu = g.cpu()
        dec = decode_highres_genome(spec, g_cpu)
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
            row[pname] = int(pval.item()) if pname == "d_ticks" else round(float(pval.item()), 5)
        if spec.multi_nuclei:
            nuclei_info: list[dict[str, float]] = []
            for g_idx in range(NUM_NUCLEI):
                off = 20 + 12 * g_idx
                base_raw = g_cpu[list(NUCLEUS_BASE_IDX)]
                w_mix_val = float(torch.exp(g_cpu[off + 3]).item())
                offsets_raw = g_cpu[off + 4 : off + 12]
                nuc_row: dict[str, float] = {
                    "nucleus": g_idx,
                    "mu_x": round(float(torch.sigmoid(g_cpu[off + 0]).item()), 4),
                    "mu_y": round(float(torch.remainder(g_cpu[off + 1], 1.0).item()), 4),
                    "sigma_g": round(float(torch.exp(g_cpu[off + 2]).clamp_min(1e-6).item()), 4),
                    "w_mix_g": round(w_mix_val, 4),
                }
                for m_idx, (m_name, dec_fn) in enumerate(zip(NUCLEUS_MOD_NAMES, _MOD_DECODERS)):
                    nuc_row[f"peak_{m_name}"] = round(float(dec_fn(base_raw[m_idx] + w_mix_val * offsets_raw[m_idx]).item()), 5)
                nuclei_info.append(nuc_row)
            row["nuclei"] = nuclei_info
        rows.append(row)
    return rows


def run_preflight(
    device: torch.device,
    arms_run: tuple[str, ...] = ALL_ORDER,
    n_mid: int = DEFAULT_N_MID_CFG,
    evo_gens: int = DEFAULT_EVO_GENS,
    chunk_trials: int = DEFAULT_CHUNK_TRIALS,
) -> dict[str, Any]:
    """Verify zero spills, heterogeneous-`D` PyTorch parity, dual `(S+M)` equivariance, `omit_sensory ~ 0.25`, and `B=330` ETA."""
    print(f"=== PREFLIGHT: HighRes Sparse Spatial Fluid (N_mid={n_mid}, unbounded evolved D >= 1) ===", flush=True)

    # 1. Check all NVRTC kernel variants for 0B register spill
    attrs: dict[str, dict[str, int]] = {}
    kernel_specs = (
        ("2D_Fluid_Pl", 2, True, True, False),
        ("2D_Fluid_NP", 2, True, False, False),
        ("2D_NoFluid_Pl", 2, False, True, False),
        ("2D_NoFluid_NP", 2, False, False, False),
        ("3D_Fluid_Pl", 3, True, True, False),
        ("3D_Fluid_NP", 3, True, False, False),
        ("2D_FluidNoise_Pl", 2, True, True, True),
        ("2D_FluidNoise_NP", 2, True, False, True),
    )
    for tag, sd_k, uf_k, pl_k, un_k in kernel_specs:
        k_at = query_highres_kernel_attrs(device, space_dim=sd_k, use_fluid=uf_k, plastic=pl_k, use_noise=un_k)
        assert k_at["local_spill_bytes"] == 0, f"Spill detected in {tag}: {k_at}"
        attrs[tag] = k_at
        print(f"  kernel {tag:<18s}: regs={k_at['num_regs']:2d}, shmem={k_at['shared_bytes']:5d}B, spill={k_at['local_spill_bytes']}B", flush=True)

    reg = _RFStreamRegistry(device)
    s_b4_dev = reg.get("mirror_b4", "dev", reward_offset=0.0)
    s_b4_eval = reg.get("mirror_b4", "eval", reward_offset=0.0)
    targets = tuple(arms_run) if arms_run else ALL_ORDER

    # 2. Strict NVRTC vs PyTorch parity on T=16 (~320-600 ticks, 2 chunks), B=4 with heterogeneous unbounded evolved D
    k_par = 16
    b_par = 4
    obs_par = s_b4_dev.obs_unit[:k_par, :b_par].contiguous()
    tgt_par = s_b4_dev.target_unit[:k_par, :b_par].contiguous()
    rdy_par = s_b4_dev.ready_unit[:k_par, :b_par].contiguous()
    par_rng = torch.Generator(device="cpu").manual_seed(202612)
    parity_res: dict[str, dict[str, float]] = {}

    for arm_name in targets:
        spec = ARM_BY_NAME[arm_name]
        c0 = make_highres_init_center(spec)
        noise_p = torch.randn((b_par, spec.dim), generator=par_rng, dtype=torch.float32)
        raw_p = c0[None, :] + 0.08 * noise_p
        raw_p[:, 12] += 0.45 * noise_p[:, 12]  # force heterogeneous per-org d_ticks in batch
        if spec.multi_nuclei:
            raw_p[:, 20:] += 0.35 * noise_p[:, 20:]
        if spec.use_noise:
            raw_p[:, 20:] += 0.25 * noise_p[:, 20:]
        b_seeds_p = [101 + i for i in range(b_par)]

        sb_cu, pb_cu = init_highres_arm_batch(
            spec, raw_genomes=raw_p, birth_seeds=b_seeds_p,
            port_dim=s_b4_dev.port_dim, n_mid=n_mid, action_dim=s_b4_dev.action_dim,
            noise_seed=9191, device=device,
        )
        sb_pt, pb_pt = init_highres_arm_batch(
            spec, raw_genomes=raw_p, birth_seeds=b_seeds_p,
            port_dim=s_b4_dev.port_dim, n_mid=n_mid, action_dim=s_b4_dev.action_dim,
            noise_seed=9191, device=device,
        )
        assert int(pb_cu["s_to_m_shortcuts"]) == 0, f"1-hop S->M shortcuts in {arm_name}: {pb_cu['s_to_m_shortcuts']}"

        rr_cu = torch.zeros((k_par, b_par), dtype=torch.float32, device=device)
        rc_cu = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
        rh_cu = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
        da_cu = torch.zeros((b_par, 2), dtype=torch.float64, device=device)
        de_cu = torch.zeros((b_par, 3), dtype=torch.float32, device=device)
        de_cu[:, 0].fill_(1e9)
        de_cu[:, 2] = sb_cu["W_T"].abs().amax(dim=(1, 2))

        rr_pt = torch.zeros_like(rr_cu)
        rc_pt = torch.zeros_like(rc_cu)
        rh_pt = torch.zeros_like(rh_cu)
        da_pt = torch.zeros_like(da_cu)
        de_pt = de_cu.clone()

        highres_fluid_rollout(
            b_size=b_par, k_start=0, k_end=k_par, n_ticks_per_trial=None,
            plastic=True, omit_sensory=False, deterministic_noise=False,
            r_hit=s_b4_dev.r_hit, r_miss=s_b4_dev.r_miss, r_off=s_b4_dev.r_off,
            obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, shuffled_rewards=None,
            state_bufs=sb_cu, param_bufs=pb_cu, rec_rew=rr_cu, rec_cm=rc_cu, rec_ht=rh_cu,
            diag_acc=da_cu, diag_extrema=de_cu, chunk_trials=8,
        )
        rollout_highres_pytorch(
            b_size=b_par, k_start=0, k_end=k_par, n_ticks_per_trial=None,
            plastic=True, omit_sensory=False, deterministic_noise=False,
            r_hit=s_b4_dev.r_hit, r_miss=s_b4_dev.r_miss, r_off=s_b4_dev.r_off,
            obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, shuffled_rewards=None,
            state_bufs=sb_pt, param_bufs=pb_pt, rec_rew=rr_pt, rec_cm=rc_pt, rec_ht=rh_pt,
            diag_acc=da_pt, diag_extrema=de_pt,
        )

        hit_diff = int((rh_cu ^ rh_pt).sum().item())
        rew_diff = float((rr_cu - rr_pt).abs().max().item())
        w_diff = float((sb_cu["W_T"] - sb_pt["W_T"]).abs().max().item())
        u_diff = float((sb_cu["u"] - sb_pt["u"]).abs().max().item())
        rho_diff = float((sb_cu["rho"] - sb_pt["rho"]).abs().max().item()) if spec.use_fluid else 0.0
        mdrift = float(de_cu[:, 1].max().item()) if spec.use_fluid else 0.0
        d_vals = [int(x) for x in pb_cu["d_ticks"].tolist()]
        assert hit_diff == 0 and rew_diff <= 1e-5 and w_diff <= 1e-4 and u_diff <= 1e-4 and rho_diff <= 1e-4 and mdrift <= 1e-5, (
            f"Parity fail {arm_name}: hit={hit_diff}, rew={rew_diff}, w={w_diff}, u={u_diff}, rho={rho_diff}, mdrift={mdrift}"
        )
        parity_res[arm_name] = {
            "d_ticks_batch": d_vals,
            "hit_diff": hit_diff,
            "rew_diff": round(rew_diff, 8),
            "w_diff": round(w_diff, 8),
            "u_diff": round(u_diff, 8),
            "rho_diff": round(rho_diff, 8),
            "mass_drift_max": float(mdrift),
            "s_to_m_shortcuts": int(pb_cu["s_to_m_shortcuts"]),
        }
        print(
            f"  parity {arm_name:<22s} D={d_vals}: hit_diff={hit_diff} rew={rew_diff:.2e} w={w_diff:.2e} u={u_diff:.2e} rho={rho_diff:.2e} mdrift={mdrift:.2e} PASS",
            flush=True,
        )

    # 3. Simultaneous dual (S+M) permutation equivariance across all 5 arms (heterogeneous D)
    pp = torch.randperm(s_b4_dev.port_dim, generator=par_rng).to(device)
    ap = torch.randperm(s_b4_dev.action_dim, generator=par_rng).to(device)
    inv_ap = torch.argsort(ap)
    obs_perm = obs_par[:, :, pp].contiguous()
    tgt_perm = inv_ap[tgt_par].contiguous()
    equiv_res: dict[str, dict[str, float]] = {}

    for arm_name in targets:
        spec = ARM_BY_NAME[arm_name]
        c0 = make_highres_init_center(spec)
        noise_e = torch.randn((b_par, spec.dim), generator=par_rng, dtype=torch.float32)
        raw_p = c0[None, :] + 0.25 * noise_e
        raw_p[:, 12] += 0.45 * noise_e[:, 12]
        b_seeds_p = [201 + i for i in range(b_par)]
        sb_a, pb_a = init_highres_arm_batch(
            spec, raw_genomes=raw_p, birth_seeds=b_seeds_p,
            port_dim=s_b4_dev.port_dim, n_mid=n_mid, action_dim=s_b4_dev.action_dim,
            noise_seed=9191, device=device,
        )
        sb_p, pb_p = permute_highres_state_and_params(sb_a, pb_a, port_perm=pp, action_perm=ap)

        rr_a = torch.zeros((k_par, b_par), dtype=torch.float32, device=device)
        rh_a = torch.zeros((k_par, b_par), dtype=torch.bool, device=device)
        rr_p = torch.zeros_like(rr_a)
        rh_p = torch.zeros_like(rh_a)

        highres_fluid_rollout(
            b_size=b_par, k_start=0, k_end=k_par, n_ticks_per_trial=None,
            plastic=True, omit_sensory=False, deterministic_noise=False,
            r_hit=s_b4_dev.r_hit, r_miss=s_b4_dev.r_miss, r_off=s_b4_dev.r_off,
            obs_unit=obs_par, tgt_unit=tgt_par, rdy_unit=rdy_par, shuffled_rewards=None,
            state_bufs=sb_a, param_bufs=pb_a, rec_rew=rr_a, rec_ht=rh_a, chunk_trials=16,
        )
        highres_fluid_rollout(
            b_size=b_par, k_start=0, k_end=k_par, n_ticks_per_trial=None,
            plastic=True, omit_sensory=False, deterministic_noise=False,
            r_hit=s_b4_dev.r_hit, r_miss=s_b4_dev.r_miss, r_off=s_b4_dev.r_off,
            obs_unit=obs_perm, tgt_unit=tgt_perm, rdy_unit=rdy_par, shuffled_rewards=None,
            state_bufs=sb_p, param_bufs=pb_p, rec_rew=rr_p, rec_ht=rh_p, chunk_trials=16,
        )
        hit_diff = int((rh_a ^ rh_p).sum().item())
        rew_diff = float((rr_a - rr_p).abs().max().item())
        tis_p = torch.cat([torch.arange(n_mid, dtype=torch.long, device=device), n_mid + ap], dim=0)
        w_diff = float((sb_a["W_T"][:, :, tis_p] - sb_p["W_T"]).abs().max().item())
        assert hit_diff == 0 and rew_diff <= 1e-5 and w_diff <= 1e-4, (
            f"Dual equivariance fail {arm_name}: hit={hit_diff}, rew={rew_diff}, w={w_diff}"
        )
        equiv_res[arm_name] = {"hit_diff": hit_diff, "rew_diff": round(rew_diff, 8), "w_diff": round(w_diff, 8)}
        print(f"  equiv  {arm_name:<22s}: hit_diff={hit_diff} rew={rew_diff:.2e} w={w_diff:.2e} PASS", flush=True)

    # 4. omit_sensory chance check across all 5 arms on mirror_b4 eval (b=20)
    b_ev = int(s_b4_eval.b_unit)
    omit_check: dict[str, float] = {}
    for arm_name in targets:
        spec = ARM_BY_NAME[arm_name]
        g0 = make_highres_init_center(spec)[None, :].expand(b_ev, spec.dim).to(device)
        res = _rollout_highres_probe(
            spec=spec, raw_genomes=g0, stream=s_b4_eval, n_tile=1,
            birth_seeds=[50 + i for i in range(b_ev)], noise_seed=777,
            n_mid=n_mid, chunk_trials=chunk_trials, device=device,
            omit_sensory=True, record_metrics=True, collect_diagnostics=False,
        )
        acc = float(np.mean([r["commit_acc"] for r in res["per_world_metrics"]]))
        omit_check[arm_name] = round(acc, 4)
        assert abs(acc - 0.25) <= 0.03, f"omit_sensory drift for {arm_name}: {acc}"
    print(f"  omit_sensory check: {omit_check} PASS", flush=True)

    # 5. Speed benchmark B=330 (33 cands x 2 reps x 5 dev worlds, T=3600, evolved D)
    b_seeds_33 = [7000 + r * 101 for r in range(DEFAULT_BIRTH_REPS)]
    smoke_sec: dict[str, float] = {}
    for arm_name in targets:
        spec = ARM_BY_NAME[arm_name]
        c0 = make_highres_init_center(spec)
        cands = c0[None, :] + 0.35 * torch.randn((33, spec.dim), generator=par_rng, dtype=torch.float32)
        cands[0].copy_(c0)
        _ = _eval_candidates_on_dev(
            spec=spec, cand_vecs=cands[:17], birth_seeds_reps=b_seeds_33,
            noise_seed=91, stream_dev=s_b4_dev, n_mid=n_mid,
            chunk_trials=chunk_trials, device=device,
        )
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        sc = _eval_candidates_on_dev(
            spec=spec, cand_vecs=cands, birth_seeds_reps=b_seeds_33,
            noise_seed=91, stream_dev=s_b4_dev, n_mid=n_mid,
            chunk_trials=chunk_trials, device=device,
        )
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        smoke_sec[arm_name] = round(dt, 4)
        assert torch.isfinite(sc).all()
        print(f"  smoke  {arm_name:<22s} (dim={spec.dim:2d}): {dt:.4f} s/gen | center={float(sc[0]):+.4f}", flush=True)

    sum_s_per_gen = sum(smoke_sec.values())
    est_2w_sec = sum_s_per_gen * 4.0 * float(evo_gens + 2) + 180.0
    print(
        f"  Sum s/gen across {len(targets)} arms (1 seed, 1 world, init D~22): {sum_s_per_gen:.2f} s/gen | "
        f"Est 2-world x 2-seed x {evo_gens}-gen wall: {est_2w_sec / 60.0:.2f} min",
        flush=True,
    )
    return {
        "kernel_attrs": attrs,
        "pytorch_parity": parity_res,
        "dual_equivariance": equiv_res,
        "omit_sensory_init": omit_check,
        "smoke_sec_per_gen_B330": smoke_sec,
        "sum_sec_per_gen": round(sum_s_per_gen, 2),
        "est_2world_min": round(est_2w_sec / 60.0, 2),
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
    init_pop: int,
    pop_pairs: int,
    birth_reps: int,
    n_mid: int,
    chunk_trials: int,
    n_reps: int,
    arms_order: tuple[str, ...] = ALL_ORDER,
) -> dict[str, Any]:
    report_key = f"report::{world_tag}"
    if report_key in ckpt_state:
        print(f"\nLoaded cached report for {world_tag}.", flush=True)
        return ckpt_state[report_key]

    t_w0 = time.perf_counter()
    stream_eval = registry.get(world_tag, "eval", reward_offset=0.0)
    n_eval = int(stream_eval.b_unit)

    print(
        f"\n=== Phase 1 ({world_tag}): HighRes Fluid Evolution (gens={evo_gens}, pairs={pop_pairs}, N_mid={n_mid}, unbounded evolved D >= 1) ===",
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
                g_vec, tlog = train_highres_arm_seed(
                    world_tag=world_tag,
                    spec=spec,
                    train_seed=s,
                    evo_gens=evo_gens,
                    init_pop=init_pop,
                    pop_pairs=pop_pairs,
                    birth_reps=birth_reps,
                    n_mid=n_mid,
                    chunk_trials=chunk_trials,
                    registry=registry,
                    device=device,
                )
                ckpt_state[ck_key] = {"genome": g_vec.detach().cpu(), "tlog": tlog}
                ckpt_save_fn()
                src_tag = f"{tlog['train_sec']:.1f}s"
            arm_genomes[arm_name][s] = g_vec
            train_logs[arm_name][str(s)] = tlog
            sel_d = int(decode_highres_genome(spec, g_vec)["d_ticks"].item())
            print(
                f"  [{world_tag}] {arm_name:<22s} {spec.space_dim}D dim={spec.dim:2d} seed={s} D={sel_d:2d} "
                f"({src_tag}, {tlog['selected_stage']}) dev={tlog['final_dev_score']:+.4f} trace={tlog['dev_trace']}",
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
                chunk_trials=chunk_trials,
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
        diag_by_arm[arm_name] = {k: round(float(np.mean([d[k] for d in seed_diags])), 6) for k in diag_keys}

    eval_world_agg = {a: _aggregate_worlds(eval_world_metrics, a, train_seeds, n_eval) for a in arms_order}
    eval_summary_ci95 = {a: {m: _summarize_vector(eval_world_agg[a][m]) for m in PROBE_METRICS} for a in arms_order}
    seed_stats = {
        a: {
            m: {
                "per_seed": [round(float(eval_seed_means[a][s][m]), 5) for s in train_seeds],
                "mean": round(float(np.mean([eval_seed_means[a][s][m] for s in train_seeds])), 5),
                "std": round(
                    float(np.std([eval_seed_means[a][s][m] for s in train_seeds], ddof=1)) if len(train_seeds) > 1 else 0.0,
                    5,
                ),
            }
            for m in SEED_SUMMARY_METRICS
        }
        for a in arms_order
    }
    paired_contrasts = _paired_contrasts_table(eval_world_agg, PAIRED_CONTRASTS)
    decoded_genomes = {a: _decode_summary_rows(a, arm_genomes[a], eval_seed_means[a]) for a in arms_order}

    for arm_name in arms_order:
        es = eval_summary_ci95[arm_name]
        print(
            f"  [EVAL {world_tag}] {arm_name:<22s}: ret={es['overall_return']['mean']:+.4f} "
            f"acc={es['commit_acc']['mean']:.4f} e0={es['era0_late_acc']['mean']:.4f} "
            f"e1={es['era1_late_acc']['mean']:.4f} rev4={es['revisit_first4_acc']['mean']:.4f}",
            flush=True,
        )

    print(f"\n=== Phase 3 ({world_tag}): Causal Controls ===", flush=True)
    ctrl_specs: list[tuple[str, str, dict[str, Any]]] = [
        ("no_plasticity", "intact_minus_ctrl", {"plastic": False}),
        ("shuffled_reward", "intact_minus_ctrl", {"use_shuf": True}),
        ("omit_sensory", "intact_minus_ctrl", {"omit_sensory": True}),
        ("random_rewire", "ctrl_minus_intact", {"rewire_seed": 9991}),
    ]
    causal_controls: dict[str, Any] = {}
    for ctrl_name, diff_dir, ckw in ctrl_specs:
        causal_controls[ctrl_name] = {}
        for arm_name in arms_order:
            spec = ARM_BY_NAME[arm_name]
            per_seed_rows: list[list[dict[str, float]]] = []
            for s in train_seeds:
                shuf_r = None
                if ckw.get("use_shuf", False):
                    perm_gen = torch.Generator(device="cpu").manual_seed(800_000 + int(s))
                    t_perm = torch.randperm(stream_eval.total_ticks, generator=perm_gen).to(device)
                    shuf_r = eval_rewards[arm_name][s][t_perm].contiguous()
                rows_c, _, _ = _evaluate_arm_probe(
                    world_tag=world_tag,
                    spec=spec,
                    genome=arm_genomes[arm_name][s],
                    train_seed=s,
                    n_mid=n_mid,
                    chunk_trials=chunk_trials,
                    n_reps=n_reps,
                    registry=registry,
                    device=device,
                    plastic=bool(ckw.get("plastic", True)),
                    shuffled_rewards=shuf_r,
                    omit_sensory=bool(ckw.get("omit_sensory", False)),
                    random_rewire_seed=ckw.get("rewire_seed"),
                )
                per_seed_rows.append(rows_c)

            ctrl_agg = {
                m: [float(np.mean([float(per_seed_rows[si][wi][m]) for si in range(len(train_seeds))])) for wi in range(n_eval)]
                for m in KEY_CONTROL_METRICS
            }
            ctrl_ci95 = {m: _summarize_vector(vals) for m, vals in ctrl_agg.items()}
            paired_diff = {
                m: _paired_comparison(eval_world_agg[arm_name][m], ctrl_agg[m])
                if diff_dir == "intact_minus_ctrl"
                else _paired_comparison(ctrl_agg[m], eval_world_agg[arm_name][m])
                for m in KEY_CONTROL_METRICS
            }
            causal_controls[ctrl_name][arm_name] = {"ci95": ctrl_ci95, "paired_diff_vs_intact": paired_diff}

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
        "eval_seed_means": {a: {str(s): eval_seed_means[a][s] for s in train_seeds} for a in arms_order},
    }
    ckpt_state[report_key] = report
    ckpt_save_fn()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="High-Resolution Symmetric Sparse Fluid 5-Arm Evolutionary Benchmark.")
    parser.add_argument("--preflight-only", action="store_true")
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
    parser.add_argument("--chunk-trials", type=int, default=DEFAULT_CHUNK_TRIALS)
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_PATH))
    parser.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT_PATH))
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    args = parser.parse_args()

    dev = torch.device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    worlds_run = tuple(w.strip() for w in str(args.worlds).split(",") if w.strip())
    arms_run = tuple(a.strip() for a in str(args.arms).split(",") if a.strip())

    preflight_res = run_preflight(
        dev,
        arms_run=arms_run,
        n_mid=int(args.n_mid),
        evo_gens=int(args.evo_gens),
        chunk_trials=int(args.chunk_trials),
    )
    if args.preflight_only:
        return

    ckpt_path = Path(args.ckpt)
    out_path = Path(args.out)
    ckpt_state: dict[str, Any] = {} if (not args.resume or not ckpt_path.exists()) else torch.load(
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
            train_seeds=tuple(int(s) for s in args.seeds),
            evo_gens=int(args.evo_gens),
            init_pop=int(args.init_pop),
            pop_pairs=int(args.pop_pairs),
            birth_reps=int(args.birth_reps),
            n_mid=int(args.n_mid),
            chunk_trials=int(args.chunk_trials),
            n_reps=int(args.eval_reps),
            arms_order=arms_run,
        )

    total_wall = round(time.perf_counter() - t_all, 2)
    payload = {
        "protocol": "highres_fluid_5arm_evolvedD_20seed",
        "config": {
            "worlds": list(worlds_run),
            "arms": list(arms_run),
            "train_seeds": [int(s) for s in args.seeds],
            "init_pop": int(args.init_pop),
            "evo_gens": int(args.evo_gens),
            "pop_pairs": int(args.pop_pairs),
            "birth_reps": int(args.birth_reps),
            "n_mid": int(args.n_mid),
            "d_ticks": "unbounded_evolved_exp_int_ge_1",
            "chunk_trials": int(args.chunk_trials),
            "eval_reps": int(args.eval_reps),
            "total_wall_sec": total_wall,
        },
        "preflight": preflight_res,
        "worlds": reports_by_world,
    }
    _save_json_atomic(payload, out_path)
    print(f"\nSaved HighRes Fluid probe results to `{out_path}` ({total_wall:.1f}s total).", flush=True)


if __name__ == "__main__":
    main()
