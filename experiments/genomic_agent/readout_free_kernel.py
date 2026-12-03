"""Fused pure-FP32 NVRTC & PyTorch kernels for Readout-Free Unified Spatial Tissue.

Eliminates the privileged `W_MI` readout layer completely: all `N_tot = N_int + A` neurons
(internal tissue `0..N_int-1` + boundary motor units `N_int..N_tot-1` at `z = 1.0`) share one
unified coalesced `(B, V, N_tot)` synaptic layout and one unified local plasticity rule:
  - Internal `I`: 2D cylindrical coordinates `(z_i, c_i) in [0, 1] x S^1` with G=4 ordered
    Gaussian blueprint fields `(alpha_n, lr_n, eta_fat_n, c0_n)` or homogeneous uniform tissue.
  - Motor `M`: strictly axisymmetric exit units (`no S->M shortcut`, `M<-I` non-zero Gaussian
    init from exit neurons, lateral `u_rms_pos` competition across `M \\ {m}`, `sorted_sum` for
    exact 0.0 dual permutation equivariance).
  - Sparse positive-half RMS local competition (`u_rms_pos = sqrt(mean_{comp} max(0, u)^2 + 1e-8)`),
    k_inner=2 micro-steps with bit-exact PCG Rademacher local node perturbation (`dh = h_noisy - h_clean`)
    or pure Hebbian (`dh = h`), unified motor policy fluctuation (`dh_m = a_m - pi_m` / `a_m`),
    slow fatigue `theta`, implicit-Euler damping, and edge-local bias-corrected RMS step scaling.
"""

from __future__ import annotations

import ctypes
import math
import time
from typing import Any

import torch

from experiments.genomic_agent.minimal_ablation_study import _sorted_sum_last
from experiments.genomic_agent.minimal_cuda_kernel import get_minimal_nvrtc_backend
from experiments.genomic_agent.organism import sample_gumbel_stream
from experiments.genomic_agent.spatial_local_kernel import (
    DEFAULT_W_CAP,
    MAX_A,
    MAX_N,
    MAX_P,
    _broadcast_vec,
    _cylinder_dist,
    _interleave_perm,
    build_spatial_fields,
    pack_u32_masks,
    query_kernel_attributes,
    unpack_u32_masks,
)

U32_MASK = 0xFFFFFFFF


def rademacher_hash_pytorch(
    noise_seed: int,
    b_size: int,
    t_step: int,
    n_int: int,
    device: torch.device,
) -> torch.Tensor:
    """Bit-exact 32-bit unsigned hash matching CUDA `rademacher_hash` -> float32 in `{-1.0, +1.0}`."""
    s0 = (int(noise_seed) & U32_MASK)
    b_idx = torch.arange(b_size, dtype=torch.int64, device=device)[:, None]
    i_idx = torch.arange(n_int, dtype=torch.int64, device=device)[None, :]
    t_u = int(t_step) & U32_MASK

    h = torch.full((b_size, n_int), (s0 * 747796405 + 2891336453) & U32_MASK, dtype=torch.int64, device=device)
    mix_b = (b_idx * 1664525) & U32_MASK
    mix_t = (t_u * 1013904223) & U32_MASK
    mix_i = (i_idx * 374761393) & U32_MASK
    h = (h ^ mix_b ^ mix_t ^ mix_i) & U32_MASK
    sh = (h >> 28) + 4
    h = (((h >> sh) ^ h) * 277803737) & U32_MASK
    h = ((h >> 22) ^ h) & U32_MASK
    bit = (h >> 31) & 1
    return torch.where(bit > 0, 1.0, -1.0).to(torch.float32)


def _compute_unified_traits(
    *,
    b_size: int,
    n_int: int,
    action_dim: int,
    spatial_mode: str,
    birth_seeds: list[int],
    device: torch.device,
    frozen_internal: bool,
    no_fatigue: bool,
    field_kwargs: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Build `(B, N_tot)` spatially differentiated traits with symmetric motor boundary at `z=1.0`."""
    if spatial_mode not in ("blueprint", "uniform"):
        raise ValueError(f"Unsupported spatial_mode {spatial_mode!r}; expected 'blueprint' or 'uniform'")

    n_tot = n_int + action_dim
    base_fields = build_spatial_fields(
        b_size=b_size,
        num_neurons=n_int,
        spatial_mode=spatial_mode,
        birth_seeds=birth_seeds,
        device=device,
        frozen_internal=False,
        no_fatigue=no_fatigue,
        **{
            k: v
            for k, v in field_kwargs.items()
            if k
            in (
                "kern_z_logits",
                "kern_c_raw",
                "kern_sigma",
                "kern_mix_logits",
                "kern_alpha",
                "kern_lr_int",
                "kern_eta_fat",
                "uniform_alpha",
                "uniform_lr_int",
                "uniform_eta_fat",
            )
        },
    )
    coords_int = base_fields["coords"]  # (B, N_int, 2)
    alpha_int = base_fields["alpha_n"]
    lr_int = base_fields["lr_int_n"]
    fat_int = base_fields["eta_fat_n"]

    if spatial_mode == "uniform":
        c0_v = _broadcast_vec(field_kwargs.get("uniform_c0"), 0.2, b_size, device).clamp(0.0, 1.0)
        alpha_m = alpha_int[:, :1].expand(b_size, action_dim)
        lr_m = lr_int[:, :1].expand(b_size, action_dim)
        fat_m = fat_int[:, :1].expand(b_size, action_dim)
        c0_int = c0_v[:, None].expand(b_size, n_int)
        c0_m = c0_v[:, None].expand(b_size, action_dim)
    else:
        g_cnt = 4
        kz_log = field_kwargs.get("kern_z_logits")
        kz_t = (
            torch.zeros((b_size, g_cnt), dtype=torch.float32, device=device)
            if kz_log is None
            else kz_log.to(device=device, dtype=torch.float32)
        )
        gaps = torch.softmax(kz_t, dim=-1)
        mu_z = 0.08 + 0.84 * (torch.cumsum(gaps, dim=-1) - 0.5 * gaps)

        base_c = (torch.arange(g_cnt, dtype=torch.float32, device=device) / float(g_cnt)).unsqueeze(0)
        kc_raw = field_kwargs.get("kern_c_raw")
        mu_c = (
            base_c.expand(b_size, g_cnt)
            if kc_raw is None
            else torch.remainder(base_c + kc_raw.to(device=device, dtype=torch.float32), 1.0)
        )
        ks = field_kwargs.get("kern_sigma")
        sig_k = (
            torch.full((b_size, g_cnt), 0.25, dtype=torch.float32, device=device)
            if ks is None
            else ks.to(device=device, dtype=torch.float32).clamp(0.10, 0.55)
        )
        kc0 = field_kwargs.get("kern_c0")
        c0_k = (
            torch.full((b_size, g_cnt), 0.2, dtype=torch.float32, device=device)
            if kc0 is None
            else kc0.to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        )
        ka = field_kwargs.get("kern_alpha")
        alpha_k = (
            torch.full((b_size, g_cnt), 0.5, dtype=torch.float32, device=device)
            if ka is None
            else ka.to(device=device, dtype=torch.float32).clamp(0.05, 0.99)
        )
        kl = field_kwargs.get("kern_lr_int")
        lr_k = (
            torch.full((b_size, g_cnt), 0.25, dtype=torch.float32, device=device)
            if kl is None
            else kl.to(device=device, dtype=torch.float32).clamp(0.0, 1.5)
        )
        kf = field_kwargs.get("kern_eta_fat")
        fat_k = (
            torch.zeros((b_size, g_cnt), dtype=torch.float32, device=device)
            if no_fatigue
            else (
                torch.full((b_size, g_cnt), 0.4, dtype=torch.float32, device=device)
                if kf is None
                else kf.to(device=device, dtype=torch.float32).clamp(0.0, 3.0)
            )
        )

        dist_ig = _cylinder_dist(
            coords_int[:, :, 0:1], coords_int[:, :, 1:2], mu_z[:, None, :], mu_c[:, None, :]
        )
        k_ig = torch.exp(-(dist_ig * dist_ig) / (2.0 * sig_k[:, None, :] * sig_k[:, None, :]))
        pi_ig = k_ig / (k_ig.sum(dim=-1, keepdim=True) + 1e-8)
        c0_int = (pi_ig * c0_k[:, None, :]).sum(dim=-1).clamp(0.0, 1.0)

        # Motor boundary traits at z = 1.0 are strictly axisymmetric (permutation-invariant across A)
        dz_m = 1.0 - mu_z
        k_mg = torch.exp(-(dz_m * dz_m) / (2.0 * sig_k * sig_k))
        pi_mg = k_mg / (k_mg.sum(dim=-1, keepdim=True) + 1e-8)
        alpha_m = (pi_mg * alpha_k).sum(dim=-1, keepdim=True).clamp(0.05, 0.99).expand(b_size, action_dim)
        lr_m = (pi_mg * lr_k).sum(dim=-1, keepdim=True).clamp(0.0, 1.5).expand(b_size, action_dim)
        fat_m = (pi_mg * fat_k).sum(dim=-1, keepdim=True).clamp(0.0, 3.0).expand(b_size, action_dim)
        c0_m = (pi_mg * c0_k).sum(dim=-1, keepdim=True).clamp(0.0, 1.0).expand(b_size, action_dim)

    if frozen_internal:
        lr_int = torch.zeros_like(lr_int)
    if no_fatigue:
        fat_int = torch.zeros_like(fat_int)
        fat_m = torch.zeros_like(fat_m)

    m_z = torch.ones((b_size, action_dim), dtype=torch.float32, device=device)
    m_c = ((torch.arange(action_dim, dtype=torch.float32, device=device) + 0.5) / float(action_dim))[None, :].expand(
        b_size, action_dim
    )
    coords_m = torch.stack([m_z, m_c], dim=-1)
    coords_tot = torch.cat([coords_int, coords_m], dim=1).contiguous()

    return {
        "coords": coords_tot,
        "alpha_n": torch.cat([alpha_int, alpha_m], dim=1).contiguous(),
        "lr_n": torch.cat([lr_int, lr_m], dim=1).contiguous(),
        "eta_fat_n": torch.cat([fat_int, fat_m], dim=1).contiguous(),
        "c0_n": torch.cat([c0_int, c0_m], dim=1).contiguous(),
        "_n_tot_check": torch.tensor([n_tot], dtype=torch.int64, device=device),
    }


def init_readout_free_batch(
    *,
    b_size: int,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    spatial_mode: str,
    birth_seeds: list[int],
    device: torch.device,
    use_np: bool = True,
    use_rms: bool = True,
    sigma_s: float | torch.Tensor = 0.55,
    sigma_m: float | torch.Tensor = 0.55,
    r_loc: float | torch.Tensor = 0.30,
    r_comp: float | torch.Tensor = 0.25,
    drift_z: float | torch.Tensor = 0.0,
    p_conn_uniform: float | torch.Tensor = 0.45,
    gamma_inh: float | torch.Tensor = 1.10,
    init_std_blocks: tuple[float, float, float] | torch.Tensor = (1.5, 1.0, 0.3),
    init_std_b: float | torch.Tensor = 0.25,
    w_delta_std: float | torch.Tensor = 0.25,
    lambda_th: float | torch.Tensor = 0.004,
    sigma_xi: float | torch.Tensor = 0.20,
    v_lr: float | torch.Tensor = 0.15,
    rho_0: float | torch.Tensor = 0.001,
    temp: float | torch.Tensor = 0.12,
    beta_2: float | torch.Tensor = 0.96,
    w_cap: float | torch.Tensor = DEFAULT_W_CAP,
    noise_seed: int = 12345,
    k_inner: int = 2,
    frozen_internal: bool = False,
    no_fatigue: bool = False,
    compact_only: bool = False,
    field_kwargs: dict[str, Any] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Construct unified readout-free `(state_bufs, param_bufs)` over `N_tot = num_neurons` neurons."""
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")
    if port_dim <= 0 or port_dim > MAX_P:
        raise ValueError(f"port_dim={port_dim} must be in [1, {MAX_P}]")
    if action_dim <= 0 or action_dim > MAX_A:
        raise ValueError(f"action_dim={action_dim} must be in [1, {MAX_A}]")
    if num_neurons <= action_dim + 4 or num_neurons > MAX_N:
        raise ValueError(f"num_neurons={num_neurons} must be in [{action_dim + 5}, {MAX_N}]")
    if k_inner < 1:
        raise ValueError(f"k_inner={k_inner} must be >= 1")

    n_tot = int(num_neurons)
    n_int = n_tot - int(action_dim)
    v_tot = port_dim + n_tot

    s_sl = slice(0, port_dim)
    i_sl = slice(port_dim, port_dim + n_int)
    m_sl = slice(port_dim + n_int, v_tot)

    fkw = dict(field_kwargs or {})
    traits = _compute_unified_traits(
        b_size=b_size,
        n_int=n_int,
        action_dim=action_dim,
        spatial_mode=spatial_mode,
        birth_seeds=birth_seeds,
        device=device,
        frozen_internal=frozen_internal,
        no_fatigue=no_fatigue,
        field_kwargs=fkw,
    )
    coords_tot = traits["coords"]
    z_int = coords_tot[:, :n_int, 0]
    c_int = coords_tot[:, :n_int, 1]
    alpha_n = traits["alpha_n"]
    lr_n = traits["lr_n"]
    eta_fat_n = traits["eta_fat_n"]
    c0_n = traits["c0_n"]

    alpha_sub_int = (
        alpha_n[:, :n_int].clone()
        if k_inner == 1
        else (1.0 - torch.pow(torch.clamp(1.0 - alpha_n[:, :n_int], min=1e-5), 1.0 / float(k_inner)))
    )
    alpha_sub_n = torch.cat([alpha_sub_int, alpha_n[:, n_int:]], dim=1).contiguous()

    if isinstance(init_std_blocks, torch.Tensor):
        is_blk = init_std_blocks.to(device=device, dtype=torch.float32)
        if is_blk.ndim == 1:
            is_blk = is_blk.unsqueeze(0).expand(b_size, 3)
        is_blk = is_blk.contiguous()
    else:
        is_blk = torch.tensor(init_std_blocks, dtype=torch.float32, device=device).unsqueeze(0).expand(b_size, 3).contiguous()

    uniq_map: dict[int, int] = {}
    uniq_seeds: list[int] = []
    seed_idx_list: list[int] = []
    for raw_seed in birth_seeds:
        sk = int(raw_seed)
        if sk not in uniq_map:
            uniq_map[sk] = len(uniq_seeds)
            uniq_seeds.append(sk)
        seed_idx_list.append(uniq_map[sk])

    u_l, ue_l, gw_l, gb_l, gd_l = [], [], [], [], []
    for sk in uniq_seeds:
        gen = torch.Generator(device="cpu").manual_seed(sk)
        u_l.append(torch.rand((v_tot, v_tot), generator=gen, dtype=torch.float32))
        ue_l.append(torch.rand((n_int,), generator=gen, dtype=torch.float32))
        gw_l.append(torch.randn((v_tot, v_tot), generator=gen, dtype=torch.float32))
        gb_l.append(torch.randn((n_int,), generator=gen, dtype=torch.float32))
        gd_l.append(torch.randn((n_int,), generator=gen, dtype=torch.float32))

    seed_idx_dev = torch.tensor(seed_idx_list, dtype=torch.long, device=device)
    u_edge = torch.stack(u_l, dim=0).to(device)[seed_idx_dev]
    u_exit = torch.stack(ue_l, dim=0).to(device)[seed_idx_dev]
    g_w = torch.stack(gw_l, dim=0).to(device)[seed_idx_dev]
    g_b_int = torch.stack(gb_l, dim=0).to(device)[seed_idx_dev]
    g_delta_int = torch.stack(gd_l, dim=0).to(device)[seed_idx_dev]

    valid_is_bool = torch.zeros((b_size, n_tot, port_dim), dtype=torch.bool, device=device)
    valid_ii_bool = torch.zeros((b_size, n_tot, n_int), dtype=torch.bool, device=device)
    comp_mask_bool = torch.zeros((b_size, n_tot, n_tot), dtype=torch.bool, device=device)

    eye_int = torch.eye(n_int, dtype=torch.bool, device=device)[None, :, :]
    if spatial_mode == "uniform":
        p_u = _broadcast_vec(p_conn_uniform, 0.45, b_size, device).clamp(0.05, 0.95)[:, None, None]
        valid_is_bool[:, :n_int, :] = True
        valid_ii_bool[:, :n_int, :] = u_edge[:, i_sl, i_sl] < p_u
        exit_bool = torch.ones((b_size, n_int), dtype=torch.bool, device=device)
        comp_mask_bool[:, :n_int, :n_int] = ~eye_int
    else:
        sig_s = _broadcast_vec(sigma_s, 0.55, b_size, device).clamp(0.15, 1.50)
        sig_e = _broadcast_vec(sigma_m, 0.55, b_size, device).clamp(0.15, 1.50)
        rl_v = _broadcast_vec(r_loc, 0.30, b_size, device).clamp(0.08, 0.70)
        rc_v = _broadcast_vec(r_comp, 0.25, b_size, device).clamp(0.08, 0.70)
        dz_v = _broadcast_vec(drift_z, 0.0, b_size, device).clamp(-0.35, 0.35)

        p_is = torch.exp(-(z_int * z_int) / (2.0 * sig_s[:, None] * sig_s[:, None]))
        vis_int = u_edge[:, i_sl, s_sl] < p_is[:, :, None]
        has_any_s = vis_int.any(dim=2).any(dim=1)
        if not bool(has_any_s.all()):
            near_s = torch.argmin(z_int, dim=-1)
            for b_i in range(b_size):
                if not bool(has_any_s[b_i]):
                    vis_int[b_i, int(near_s[b_i].item()), :] = True
        valid_is_bool[:, :n_int, :] = vis_int

        dz_exit = 1.0 - z_int
        p_exit = torch.exp(-(dz_exit * dz_exit) / (2.0 * sig_e[:, None] * sig_e[:, None]))
        exit_bool = u_exit < p_exit
        n_floor = max(4, n_int // 8)
        top_exit = torch.topk(z_int, k=n_floor, dim=-1, largest=True).indices
        exit_bool.scatter_(1, top_exit, True)

        dist_drift = _cylinder_dist(
            z_int[:, :, None], c_int[:, :, None], z_int[:, None, :], c_int[:, None, :], drift_z=dz_v[:, None, None]
        )
        p_ii = torch.exp(-(dist_drift * dist_drift) / (2.0 * rl_v[:, None, None] * rl_v[:, None, None]))
        valid_ii_bool[:, :n_int, :] = u_edge[:, i_sl, i_sl] < p_ii

        dist_iso = _cylinder_dist(z_int[:, :, None], c_int[:, :, None], z_int[:, None, :], c_int[:, None, :])
        comp_mask_bool[:, :n_int, :n_int] = (dist_iso <= rc_v[:, None, None]) & (~eye_int)

    # Motor <- Internal connections strictly via exit_bool (no S->M, no M->M weights)
    valid_ii_bool[:, n_int:, :] = exit_bool[:, None, :].expand(b_size, action_dim, n_int)
    eye_m = torch.eye(action_dim, dtype=torch.bool, device=device)[None, :, :]
    comp_mask_bool[:, n_int:, n_int:] = ~eye_m

    exit_f = exit_bool.to(torch.float32)
    exit_tot = torch.zeros((b_size, n_tot), dtype=torch.int32, device=device)
    exit_tot[:, :n_int] = exit_bool.to(torch.int32)

    valid_is_f = valid_is_bool.to(torch.float32)
    valid_ii_f = valid_ii_bool.to(torch.float32)
    valid_im_f = torch.zeros((b_size, n_tot, action_dim), dtype=torch.float32, device=device)
    valid_im_f[:, :n_int, :] = exit_f[:, :, None].expand(b_size, n_int, action_dim)

    deg_is = valid_is_f.sum(dim=-1).clamp_min(1.0)
    deg_ii_row = valid_ii_f[:, :n_int, :].sum(dim=-1).clamp_min(1.0)
    deg_mi = exit_f.sum(dim=-1).clamp_min(1.0)
    deg_ii_all = torch.cat([deg_ii_row, deg_mi[:, None].expand(b_size, action_dim)], dim=1)
    deg_im = torch.where(exit_bool, float(action_dim), 1.0)

    inv_d_is = ((1.0 / deg_is) * valid_is_bool.any(dim=-1).to(torch.float32)).contiguous()
    inv_d_ii = ((1.0 / deg_ii_all) * valid_ii_bool.any(dim=-1).to(torch.float32)).contiguous()
    inv_d_im_int = (1.0 / deg_im) * exit_f
    inv_d_im = torch.cat([inv_d_im_int, torch.zeros((b_size, action_dim), dtype=torch.float32, device=device)], dim=1).contiguous()

    comp_cnt = comp_mask_bool.sum(dim=-1).to(torch.float32)
    inv_comp_cnt = torch.where(comp_cnt > 0.0, 1.0 / comp_cnt.clamp_min(1.0), 0.0).contiguous()

    # Coalesced (B, V, N_tot) weights: non-zero W_init for M<-I (stddev is_ii / sqrt(deg_mi))
    n_sl_rows = slice(port_dim, v_tot)
    w_init_is = (g_w[:, n_sl_rows, s_sl] * valid_is_f * is_blk[:, 0:1, None]) * torch.rsqrt(deg_is)[:, :, None]
    w_init_ii = (g_w[:, n_sl_rows, i_sl] * valid_ii_f * is_blk[:, 1:2, None]) * torch.rsqrt(deg_ii_all)[:, :, None]
    w_init_im = (g_w[:, n_sl_rows, m_sl] * valid_im_f * is_blk[:, 2:3, None]) * torch.rsqrt(
        torch.cat([deg_im, torch.ones((b_size, action_dim), dtype=torch.float32, device=device)], dim=1)
    )[:, :, None]
    w_init_rows = torch.cat([w_init_is, w_init_ii, w_init_im], dim=2)  # (B, N_tot, V)
    w_init_T = w_init_rows.transpose(1, 2).contiguous()  # (B, V, N_tot)

    is_b_v = _broadcast_vec(init_std_b, 0.25, b_size, device)
    w_d_std_v = _broadcast_vec(w_delta_std, 0.25, b_size, device)
    b_init_tot = torch.zeros((b_size, n_tot), dtype=torch.float32, device=device)
    b_init_tot[:, :n_int] = g_b_int * is_b_v[:, None]
    w_delta_tot = torch.zeros((b_size, n_tot), dtype=torch.float32, device=device)
    w_delta_tot[:, :n_int] = g_delta_int * w_d_std_v[:, None]

    param_bufs: dict[str, Any] = {
        "W_init_T": w_init_T,
        "valid_is_u32": pack_u32_masks(valid_is_bool, 2),
        "valid_ii_u32": pack_u32_masks(valid_ii_bool, 4),
        "comp_u32": pack_u32_masks(comp_mask_bool, 4),
        "inv_comp_cnt": inv_comp_cnt,
        "exit_flag": exit_tot,
        "inv_d_is": inv_d_is,
        "inv_d_ii": inv_d_ii,
        "inv_d_im": inv_d_im,
        "coords": coords_tot,
        "b_init": b_init_tot.contiguous(),
        "w_delta": w_delta_tot.contiguous(),
        "alpha_n": alpha_n,
        "alpha_sub_n": alpha_sub_n,
        "lr_n": lr_n,
        "eta_fat_n": eta_fat_n,
        "c0_n": c0_n,
        "gamma_inh": _broadcast_vec(gamma_inh, 1.1, b_size, device).contiguous(),
        "lambda_th": _broadcast_vec(lambda_th, 0.004, b_size, device).contiguous(),
        "sigma_xi": (
            _broadcast_vec(sigma_xi, 0.20, b_size, device).clamp_min(0.0)
            if use_np
            else torch.zeros((b_size,), dtype=torch.float32, device=device)
        ).contiguous(),
        "v_lr": _broadcast_vec(v_lr, 0.15, b_size, device).contiguous(),
        "rho_0": _broadcast_vec(rho_0, 0.001, b_size, device).contiguous(),
        "temp": _broadcast_vec(temp, 0.12, b_size, device).clamp_min(1e-3).contiguous(),
        "beta_2": _broadcast_vec(beta_2, 0.96, b_size, device).clamp(0.5, 0.999).contiguous(),
        "w_cap": _broadcast_vec(w_cap, DEFAULT_W_CAP, b_size, device).contiguous(),
        "use_np": int(1 if use_np else 0),
        "use_rms": int(1 if use_rms else 0),
        "noise_seed": int(noise_seed),
    }

    state_bufs: dict[str, torch.Tensor] = {
        "h": torch.zeros((b_size, n_tot), dtype=torch.float32, device=device),
        "prev_h": torch.zeros((b_size, n_tot), dtype=torch.float32, device=device),
        "theta": torch.zeros((b_size, n_tot), dtype=torch.float32, device=device),
        "e_post": torch.zeros((b_size, n_tot), dtype=torch.float32, device=device),
        "prev_a": torch.zeros((b_size, action_dim), dtype=torch.float32, device=device),
        "prev_delta": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "v_0": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "prev_reward": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "W_d_T": torch.zeros((b_size, v_tot, n_tot), dtype=torch.float32, device=device),
        "E_T": torch.zeros((b_size, v_tot, n_tot), dtype=torch.float32, device=device),
        "V_sq_T": torch.zeros((b_size, v_tot, n_tot), dtype=torch.float32, device=device),
    }

    if not compact_only:
        valid_full = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
        valid_full[:, n_sl_rows, s_sl] = valid_is_f
        valid_full[:, n_sl_rows, i_sl] = valid_ii_f
        valid_full[:, n_sl_rows, m_sl] = valid_im_f

        exp_deg = torch.ones((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
        exp_deg[:, n_sl_rows, s_sl] = deg_is[:, :, None]
        exp_deg[:, n_sl_rows, i_sl] = deg_ii_all[:, :, None]
        exp_deg[:, n_sl_rows, m_sl] = torch.cat([deg_im, torch.ones((b_size, action_dim), dtype=torch.float32, device=device)], dim=1)[:, :, None]
        inv_d = ((1.0 / exp_deg) * valid_full).contiguous()

        w_init_full = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
        w_init_full[:, n_sl_rows, :] = w_init_rows

        comp_w = (comp_mask_bool.to(torch.float32) * inv_comp_cnt[:, :, None]).contiguous()
        param_bufs.update({
            "W_init": w_init_full.contiguous(),
            "valid": valid_full.contiguous(),
            "inv_d": inv_d,
            "comp_w": comp_w,
        })
        state_bufs.update({
            "W_d": torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device),
            "E": torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device),
            "V_sq": torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device),
        })

    return state_bufs, param_bufs


def permute_readout_free_state_and_params(
    state_bufs: dict[str, torch.Tensor],
    param_bufs: dict[str, Any],
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Permute sensory (S) cols and motor (M) rows+cols consistently for exact 0.0 dual-perm."""
    dev = param_bufs["W_init_T"].device
    pp_dev = port_perm.to(dev)
    ap_dev = action_perm.to(dev)
    n_tot = int(num_neurons)
    n_int = n_tot - int(action_dim)
    v_tot = port_dim + n_tot

    n_perm = torch.arange(n_tot, dtype=torch.long, device=dev)
    n_perm[n_int:] = n_int + ap_dev

    v_perm = torch.arange(v_tot, dtype=torch.long, device=dev)
    v_perm[:port_dim] = pp_dev
    v_perm[port_dim + n_int :] = port_dim + n_int + ap_dev

    vis_bool = unpack_u32_masks(param_bufs["valid_is_u32"], port_dim)
    vis_p_u32 = pack_u32_masks(vis_bool[:, n_perm, :][:, :, pp_dev], 2)
    vii_bool = unpack_u32_masks(param_bufs["valid_ii_u32"], n_int)
    vii_p_u32 = pack_u32_masks(vii_bool[:, n_perm, :], 4)
    cmp_bool = unpack_u32_masks(param_bufs["comp_u32"], n_tot)
    cmp_p_u32 = pack_u32_masks(cmp_bool[:, n_perm][:, :, n_perm], 4)

    def _pmat(t: torch.Tensor) -> torch.Tensor:
        return t[:, v_perm][:, :, v_perm].contiguous()

    def _pT(t: torch.Tensor) -> torch.Tensor:
        return t[:, v_perm, :][:, :, n_perm].contiguous()

    new_state: dict[str, torch.Tensor] = {
        "h": state_bufs["h"][:, n_perm].contiguous(),
        "prev_h": state_bufs["prev_h"][:, n_perm].contiguous(),
        "theta": state_bufs["theta"][:, n_perm].contiguous(),
        "e_post": state_bufs["e_post"][:, n_perm].contiguous(),
        "prev_a": state_bufs["prev_a"][:, ap_dev].contiguous(),
        "prev_delta": state_bufs["prev_delta"].clone(),
        "v_0": state_bufs["v_0"].clone(),
        "prev_reward": state_bufs["prev_reward"].clone(),
        "reward_sum": state_bufs["reward_sum"].clone(),
        "W_d_T": _pT(state_bufs["W_d_T"]),
        "E_T": _pT(state_bufs["E_T"]),
        "V_sq_T": _pT(state_bufs["V_sq_T"]),
    }
    if "W_d" in state_bufs:
        new_state["W_d"] = _pmat(state_bufs["W_d"])
        new_state["E"] = _pmat(state_bufs["E"])
        new_state["V_sq"] = _pmat(state_bufs["V_sq"])

    new_param: dict[str, Any] = {
        **param_bufs,
        "W_init_T": _pT(param_bufs["W_init_T"]),
        "valid_is_u32": vis_p_u32,
        "valid_ii_u32": vii_p_u32,
        "comp_u32": cmp_p_u32,
        "inv_comp_cnt": param_bufs["inv_comp_cnt"][:, n_perm].contiguous(),
        "exit_flag": param_bufs["exit_flag"][:, n_perm].contiguous(),
        "inv_d_is": param_bufs["inv_d_is"][:, n_perm].contiguous(),
        "inv_d_ii": param_bufs["inv_d_ii"][:, n_perm].contiguous(),
        "inv_d_im": param_bufs["inv_d_im"][:, n_perm].contiguous(),
        "coords": param_bufs["coords"][:, n_perm, :].contiguous(),
        "b_init": param_bufs["b_init"][:, n_perm].contiguous(),
        "w_delta": param_bufs["w_delta"][:, n_perm].contiguous(),
        "alpha_n": param_bufs["alpha_n"][:, n_perm].contiguous(),
        "alpha_sub_n": param_bufs["alpha_sub_n"][:, n_perm].contiguous(),
        "lr_n": param_bufs["lr_n"][:, n_perm].contiguous(),
        "eta_fat_n": param_bufs["eta_fat_n"][:, n_perm].contiguous(),
        "c0_n": param_bufs["c0_n"][:, n_perm].contiguous(),
    }
    if "W_init" in param_bufs:
        new_param["W_init"] = _pmat(param_bufs["W_init"])
        new_param["valid"] = _pmat(param_bufs["valid"])
        new_param["inv_d"] = _pmat(param_bufs["inv_d"])
        new_param["comp_w"] = param_bufs["comp_w"][:, n_perm][:, :, n_perm].contiguous()
    return new_state, new_param


def step_readout_free_pytorch(
    *,
    b_size: int,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    t_step: int,
    k_inner: int = 2,
    plastic: bool = True,
    use_trace: bool = True,
    use_delta_fb: bool = True,
    deterministic: bool = False,
    omit_sensory: bool = False,
    x_t: torch.Tensor,
    prev_reward: torch.Tensor,
    gumbel_noise: torch.Tensor | None,
    lesion_mask: torch.Tensor | None,
    state_bufs: dict[str, torch.Tensor],
    param_bufs: dict[str, Any],
    out_bufs: dict[str, torch.Tensor],
) -> None:
    """Exact pure-FP32 PyTorch reference matching `readout_free_rollout_fused_kernel`."""
    if not deterministic and gumbel_noise is None:
        raise ValueError("gumbel_noise must be provided when deterministic=False")

    n_tot = int(num_neurons)
    n_int = n_tot - int(action_dim)
    v_tot = port_dim + n_tot
    use_np = bool(param_bufs["use_np"])
    use_rms = bool(param_bufs["use_rms"])
    noise_seed = int(param_bufs["noise_seed"])

    s_sl = slice(0, port_dim)
    i_sl = slice(port_dim, port_dim + n_int)
    m_sl = slice(port_dim + n_int, v_tot)
    n_sl = slice(port_dim, v_tot)

    w_init = param_bufs["W_init"]
    valid = param_bufs["valid"]
    inv_d = param_bufs["inv_d"]
    comp_w = param_bufs["comp_w"]
    alpha_n = param_bufs["alpha_n"]
    alpha_sub_int = param_bufs["alpha_sub_n"][:, :n_int]
    lr_n = param_bufs["lr_n"]
    eta_fat_n = param_bufs["eta_fat_n"]
    c0_n = param_bufs["c0_n"]
    gamma_inh = param_bufs["gamma_inh"]
    lambda_th = param_bufs["lambda_th"]
    sigma_xi = param_bufs["sigma_xi"]
    beta_2 = param_bufs["beta_2"]
    w_cap = param_bufs["w_cap"]

    h = state_bufs["h"]
    prev_h = state_bufs["prev_h"]
    theta = state_bufs["theta"]
    e_post = state_bufs["e_post"]
    prev_a = state_bufs["prev_a"]
    prev_delta = state_bufs["prev_delta"]
    v_0 = state_bufs["v_0"]
    w_d = state_bufs["W_d"]
    e_mat = state_bufs["E"]
    v_sq = state_bufs["V_sq"]

    lm = torch.ones_like(h) if lesion_mask is None else lesion_mask
    lm_int = lm[:, :n_int]
    lm_m = lm[:, n_int:]
    x_in = torch.zeros_like(x_t) if omit_sensory else x_t
    d_fb = torch.tanh(prev_delta)[:, None] if use_delta_fb else torch.zeros((b_size, 1), dtype=torch.float32, device=h.device)
    w_eff = w_init + w_d * inv_d

    # Step 1: Internal integration (k_inner micro-steps)
    s_sum = (
        torch.zeros((b_size, n_int), dtype=torch.float32, device=h.device)
        if omit_sensory
        else _sorted_sum_last(w_eff[:, i_sl, s_sl] * x_in[:, None, :])
    )
    m_sum = _sorted_sum_last(w_eff[:, i_sl, m_sl] * prev_a[:, None, :])
    static_int = param_bufs["w_delta"][:, :n_int] * d_fb + param_bufs["b_init"][:, :n_int]
    xi_int = rademacher_hash_pytorch(noise_seed, b_size, t_step, n_int, h.device) if use_np else torch.zeros((b_size, n_int), dtype=torch.float32, device=h.device)

    h_work = h[:, :n_int].clone()
    h_sub_last = prev_h[:, :n_int].clone()
    dh_acc_int = torch.zeros((b_size, n_int), dtype=torch.float32, device=h.device)
    dh_last_int = torch.zeros((b_size, n_int), dtype=torch.float32, device=h.device)
    comp_ii = comp_w[:, :n_int, :n_int]

    for _ in range(k_inner):
        h_sub_last = h_work.clone()
        i_sum = (w_eff[:, i_sl, i_sl] * h_sub_last[:, None, :]).sum(dim=-1)
        u_int = ((s_sum + i_sum) + m_sum) + static_int
        upos2 = torch.clamp_min(u_int, 0.0) ** 2
        u_rms = torch.sqrt((comp_ii * upos2[:, None, :]).sum(dim=-1) + 1e-8)
        u_net = u_int - gamma_inh[:, None] * u_rms - theta[:, :n_int]
        act_clean = torch.clamp_min(torch.tanh(u_net), 0.0)
        if use_np:
            act_noisy = torch.clamp_min(torch.tanh(u_net + sigma_xi[:, None] * xi_int), 0.0)
            dh_sub = alpha_sub_int * (act_noisy - act_clean) * lm_int
            h_work = ((1.0 - alpha_sub_int) * h_work + alpha_sub_int * act_noisy) * lm_int
            dh_acc_int = dh_acc_int + dh_sub
            dh_last_int = dh_sub
        else:
            h_work = ((1.0 - alpha_sub_int) * h_work + alpha_sub_int * act_clean) * lm_int
            dh_acc_int = h_work
            dh_last_int = h_work

    h_int_new = h_work

    # Step 2: Plasticity update from t-1 reward across ALL N_tot neurons
    if t_step > 0 and plastic:
        delta = torch.clamp(prev_reward - v_0, -3.0, 3.0)
        d_tanh = torch.tanh(delta)
        keep_w = 1.0 - torch.clamp(param_bufs["rho_0"] * torch.abs(d_tanh), max=0.99)
        v_0.copy_(torch.clamp(v_0 + param_bufs["v_lr"] * delta, -3.0, 3.0))

        theta_upd = torch.clamp((1.0 - lambda_th[:, None]) * theta - (eta_fat_n * delta[:, None]) * prev_h, 0.0, 8.0) * lm
        theta.copy_(theta_upd)

        mod_n = d_tanh[:, None] if use_np else (c0_n + d_tanh[:, None])
        keep_inst = 1.0 / (1.0 + 0.25 * lr_n * torch.abs(mod_n) * e_post)
        keep_comb = (keep_w[:, None] * keep_inst)[:, :, None]
        drive_coef = (keep_inst * lr_n)[:, :, None]

        g_mat = mod_n[:, :, None] * e_mat[:, n_sl, :]
        if use_rms:
            inv_bc2 = 1.0 / torch.clamp_min(1.0 - torch.pow(beta_2, float(t_step)), 1e-6)
            b2_3 = beta_2[:, None, None]
            v_upd = b2_3 * v_sq[:, n_sl, :] + (1.0 - b2_3) * (g_mat * g_mat)
            v_sq[:, n_sl, :].copy_(torch.where(valid[:, n_sl, :] > 0.0, v_upd, v_sq[:, n_sl, :]))
            step_mat = g_mat / (torch.sqrt(v_sq[:, n_sl, :] * inv_bc2[:, None, None]) + 1e-4)
        else:
            step_mat = g_mat

        cap_b2 = w_cap[:, None, None]
        wd_upd = torch.clamp(keep_comb * w_d[:, n_sl, :] + drive_coef * step_mat, -cap_b2, cap_b2)
        w_d[:, n_sl, :].copy_(torch.where(valid[:, n_sl, :] > 0.0, wd_upd, w_d[:, n_sl, :]))
    else:
        delta = torch.zeros_like(v_0)

    # Step 3: Motor integration & readout after plasticity update
    w_eff_after = w_init + w_d * inv_d
    u_m = (w_eff_after[:, m_sl, i_sl] * h_int_new[:, None, :]).sum(dim=-1)
    um_pos2 = torch.clamp_min(u_m, 0.0) ** 2
    comp_mm = comp_w[:, n_int:, n_int:]
    u_rms_m = torch.sqrt(_sorted_sum_last(comp_mm * um_pos2[:, None, :]) + 1e-8)
    u_net_m = (u_m - gamma_inh[:, None] * u_rms_m - theta[:, n_int:]) * lm_m
    out_bufs["logits"].copy_(u_net_m)

    scaled = u_net_m / param_bufs["temp"][:, None]
    max_s = scaled.max(dim=-1, keepdim=True).values
    exp_vals = torch.exp(scaled - max_s)
    sum_exp = _sorted_sum_last(exp_vals)
    pi_m = exp_vals / sum_exp[:, None]
    log_z = max_s + torch.log(sum_exp)[:, None]

    scores = scaled if deterministic else ((scaled - log_z) + gumbel_noise)
    action = torch.argmax(scores, dim=-1).to(torch.int64)
    out_bufs["action"].copy_(action)
    out_bufs["value"].copy_(v_0)

    a_new = torch.zeros((b_size, action_dim), dtype=torch.float32, device=h.device)
    a_new.scatter_(1, action[:, None], 1.0)
    dh_m = ((a_new - pi_m) if use_np else a_new) * lm_m
    h_new_tot = torch.cat([h_int_new, a_new * lm_m], dim=1)
    h.copy_(h_new_tot)

    # Step 4: Unified end-of-tick trace update & rotation
    keep_tr = (1.0 - alpha_n) if use_trace else torch.zeros_like(alpha_n)
    dh_post_abs = torch.cat([torch.abs(dh_acc_int), torch.abs(dh_m)], dim=1)
    e_post.copy_((keep_tr * e_post + alpha_n * dh_post_abs) * lm)

    k_tr_int = keep_tr[:, :n_int, None]
    a_int_3 = alpha_n[:, :n_int, None]
    e_is = k_tr_int * e_mat[:, i_sl, s_sl] + a_int_3 * (dh_acc_int[:, :, None] * x_in[:, None, :])
    e_ii = k_tr_int * e_mat[:, i_sl, i_sl] + a_int_3 * (dh_last_int[:, :, None] * h_sub_last[:, None, :])
    e_im = k_tr_int * e_mat[:, i_sl, m_sl] + a_int_3 * (dh_acc_int[:, :, None] * prev_a[:, None, :])

    k_tr_m = keep_tr[:, n_int:, None]
    a_m_3 = alpha_n[:, n_int:, None]
    e_mi = k_tr_m * e_mat[:, m_sl, i_sl] + a_m_3 * (dh_m[:, :, None] * h_int_new[:, None, :])

    e_mat[:, i_sl, s_sl].copy_(e_is * valid[:, i_sl, s_sl])
    e_mat[:, i_sl, i_sl].copy_(e_ii * valid[:, i_sl, i_sl])
    e_mat[:, i_sl, m_sl].copy_(e_im * valid[:, i_sl, m_sl])
    e_mat[:, m_sl, i_sl].copy_(e_mi * valid[:, m_sl, i_sl])

    prev_h.copy_(h_new_tot)
    prev_a.copy_(a_new)
    prev_delta.copy_(delta)


def _make_readout_free_rollout_src(
    p_cap: int, a_cap: int, w_is: int, w_ii: int, blk_t: int
) -> str:
    min_blk = 10 if int(blk_t) <= 64 else 5
    return f"""
#define P_CAP {int(p_cap)}
#define A_CAP {int(a_cap)}
#define W_IS {int(w_is)}
#define W_II {int(w_ii)}
#define BLK_T {int(blk_t)}
#define MIN_BLK {int(min_blk)}
#define MAX_N 128
#define ADAPT_EPS 1e-4f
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

__device__ __forceinline__ float rademacher_hash(unsigned int seed, int b, int t, int tid) {
    unsigned int h = seed * 747796405u + 2891336453u;
    h ^= ((unsigned int)b * 1664525u) ^ ((unsigned int)t * 1013904223u) ^ ((unsigned int)tid * 374761393u);
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return ((h >> 31u) & 1u) ? 1.0f : -1.0f;
}

extern "C" __global__ void __launch_bounds__(BLK_T, MIN_BLK) readout_free_rollout_fused_kernel(
    int B,
    int b_unit,
    int g_mod,
    int P,
    int N_tot,
    int N_int,
    int A,
    int V,
    int t_start,
    int t_end,
    int k_inner,
    int use_np,
    int use_rms,
    int plastic,
    int use_trace,
    int use_delta_fb,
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
    unsigned int noise_seed,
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
    float* __restrict__ theta,
    float* __restrict__ e_post,
    float* __restrict__ prev_a,
    float* __restrict__ prev_delta,
    float* __restrict__ v_0,
    float* __restrict__ prev_reward,
    float* __restrict__ reward_sum,
    const float* __restrict__ W_init_T,
    float* __restrict__ W_d_T,
    float* __restrict__ E_T,
    float* __restrict__ V_sq_T,
    const unsigned int* __restrict__ valid_is_u32,
    const unsigned int* __restrict__ valid_ii_u32,
    const unsigned int* __restrict__ comp_u32,
    const float* __restrict__ inv_comp_cnt,
    const int* __restrict__ exit_flag,
    const float* __restrict__ inv_d_is,
    const float* __restrict__ inv_d_ii,
    const float* __restrict__ inv_d_im,
    const float* __restrict__ b_init,
    const float* __restrict__ w_delta,
    const float* __restrict__ alpha_n,
    const float* __restrict__ alpha_sub_n,
    const float* __restrict__ lr_n,
    const float* __restrict__ eta_fat_n,
    const float* __restrict__ c0_n,
    const float* __restrict__ gamma_inh_arr,
    const float* __restrict__ lambda_th_arr,
    const float* __restrict__ sigma_xi_arr,
    const float* __restrict__ v_lr_arr,
    const float* __restrict__ rho_0_arr,
    const float* __restrict__ temp_arr,
    const float* __restrict__ beta2_arr,
    const float* __restrict__ w_cap_arr,
    long long* __restrict__ out_action,
    float* __restrict__ out_logits,
    float* __restrict__ out_value,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht,
    float* __restrict__ diag_act_sum,
    float* __restrict__ diag_theta_sum,
    float* __restrict__ diag_h_e0,
    float* __restrict__ diag_h_e1,
    float* __restrict__ diag_unet_m_sum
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
    __shared__ float sh_h[MAX_N];
    __shared__ float sm_hsub[MAX_N];
    __shared__ float sh_u[MAX_N];
    __shared__ float sh_unm[A_CAP];
    __shared__ float sh_pi[A_CAP];
    __shared__ float sh_anew[A_CAP];
    __shared__ int sh_tgt;
    __shared__ int sh_rdy;
    __shared__ int sh_phs;
    __shared__ int sh_act_cur;
    __shared__ float sh_delta;
    __shared__ float sh_dtanh;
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
    }

    int active = (tid < N_tot);
    int is_int = (tid < N_int);
    int is_mot = (tid >= N_int && tid < N_tot);
    int mot_m = tid - N_int;

    float lm = 1.0f;
    float h_i = 0.0f;
    float ph_old_i = 0.0f;
    float theta_i = 0.0f;
    float epost_i = 0.0f;
    float a_i = 0.5f;
    float a_sub_i = 0.5f;
    float lr_i = 0.0f;
    float eta_fat_i = 0.0f;
    float c0_i = 0.0f;
    float b_init_i = 0.0f;
    float w_delta_i = 0.0f;
    float inv_dis = 0.0f;
    float inv_dii = 0.0f;
    float inv_dim = 0.0f;
    float inv_cc = 0.0f;
    int exit_i = 0;
    unsigned int vis[W_IS];
    unsigned int vii[W_II];
    unsigned int cmp[W_II];

    #pragma unroll
    for (int w = 0; w < W_IS; ++w) {
        vis[w] = 0u;
    }
    #pragma unroll
    for (int w = 0; w < W_II; ++w) {
        vii[w] = 0u;
        cmp[w] = 0u;
    }

    if (active) {
        int idx_n = b * N_tot + tid;
        if (has_lesion) {
            lm = lesion_mask[idx_n];
        }
        h_i = h[idx_n];
        ph_old_i = prev_h[idx_n];
        theta_i = theta[idx_n];
        epost_i = e_post[idx_n];
        a_i = alpha_n[idx_n];
        a_sub_i = alpha_sub_n[idx_n];
        lr_i = lr_n[idx_n];
        eta_fat_i = eta_fat_n[idx_n];
        c0_i = c0_n[idx_n];
        b_init_i = b_init[idx_n];
        w_delta_i = w_delta[idx_n];
        inv_dis = inv_d_is[idx_n];
        inv_dii = inv_d_ii[idx_n];
        inv_dim = inv_d_im[idx_n];
        inv_cc = inv_comp_cnt[idx_n];
        exit_i = exit_flag[idx_n];

        #pragma unroll
        for (int w = 0; w < W_IS; ++w) {
            vis[w] = valid_is_u32[idx_n * 2 + w];
        }
        #pragma unroll
        for (int w = 0; w < W_II; ++w) {
            vii[w] = valid_ii_u32[idx_n * 4 + w];
            cmp[w] = comp_u32[idx_n * 4 + w];
        }
        sh_h[tid] = h_i;
    }

    const float* W_init_T_b = W_init_T + (size_t)b * (size_t)V * (size_t)N_tot;
    float* W_d_T_b = W_d_T + (size_t)b * (size_t)V * (size_t)N_tot;
    float* E_T_b = E_T + (size_t)b * (size_t)V * (size_t)N_tot;
    float* V_sq_T_b = V_sq_T + (size_t)b * (size_t)V * (size_t)N_tot;

    float gamma_inh_b = gamma_inh_arr[b];
    float lambda_th_b = lambda_th_arr[b];
    float sigma_xi_b = sigma_xi_arr[b];
    float v_lr_b = v_lr_arr[b];
    float rho0_b = rho_0_arr[b];
    float temp_b = temp_arr[b];
    float beta2_b = beta2_arr[b];
    float w_cap_b = w_cap_arr[b];

    float act_sum_acc = 0.0f;
    float th_sum_acc = 0.0f;
    float he0_acc = 0.0f;
    float he1_acc = 0.0f;
    float unm_sum_acc = 0.0f;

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
            ph_old_i = 0.0f;
            sh_h[tid] = 0.0f;
        }
        __syncthreads();

        // Step 1: Internal forward integration (k_inner micro-steps + sparse u_rms_pos competition)
        float s_sum = 0.0f;
        float m_sum = 0.0f;
        float static_drv = 0.0f;
        if (is_int) {
            if (!omit_sensory) {
                float vals_s[P_CAP];
                int cnt_s = 0;
                #pragma unroll
                for (int w = 0; w < W_IS; ++w) {
                    unsigned int msk = vis[w];
                    while (msk) {
                        int bit = __ffs((int)msk) - 1;
                        msk &= (msk - 1u);
                        int s = (w << 5) + bit;
                        int idx = s * N_tot + tid;
                        vals_s[cnt_s++] = (W_init_T_b[idx] + W_d_T_b[idx] * inv_dis) * sh_x[s];
                    }
                }
                if (cnt_s > 0) {
                    s_sum = sorted_sum(vals_s, cnt_s);
                }
            }
            if (exit_i) {
                float vals_m[A_CAP];
                #pragma unroll
                for (int m = 0; m < A_CAP; ++m) {
                    if (m < A) {
                        int idx = (P + N_int + m) * N_tot + tid;
                        vals_m[m] = (W_init_T_b[idx] + W_d_T_b[idx] * inv_dim) * sh_pa[m];
                    }
                }
                m_sum = sorted_sum(vals_m, A);
            }
            float d_fb_b = (use_delta_fb) ? tanhf(sm_last_delta) : 0.0f;
            static_drv = w_delta_i * d_fb_b + b_init_i;
        }

        float xi_i = (is_int && use_np) ? rademacher_hash(noise_seed, b, t, tid) : 0.0f;
        float dh_acc_i = 0.0f;
        float dh_last_i = 0.0f;

        for (int sub = 0; sub < k_inner; ++sub) {
            if (is_int) {
                sm_hsub[tid] = h_i;
            }
            __syncthreads();

            if (is_int) {
                float i_sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < W_II; ++w) {
                    unsigned int msk = vii[w];
                    while (msk) {
                        int bit = __ffs((int)msk) - 1;
                        msk &= (msk - 1u);
                        int j = (w << 5) + bit;
                        int idx = (P + j) * N_tot + tid;
                        i_sum += (W_init_T_b[idx] + W_d_T_b[idx] * inv_dii) * sm_hsub[j];
                    }
                }
                sh_u[tid] = ((s_sum + i_sum) + m_sum) + static_drv;
            }
            __syncthreads();

            if (is_int) {
                float u2_acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < W_II; ++w) {
                    unsigned int msk = cmp[w];
                    while (msk) {
                        int bit = __ffs((int)msk) - 1;
                        msk &= (msk - 1u);
                        float up = fmaxf(0.0f, sh_u[(w << 5) + bit]);
                        u2_acc += up * up;
                    }
                }
                float u_rms = sqrtf(u2_acc * inv_cc + 1e-8f);
                float u_net = sh_u[tid] - gamma_inh_b * u_rms - theta_i;
                float act_clean = fmaxf(0.0f, tanhf(u_net));
                if (use_np) {
                    float act_noisy = fmaxf(0.0f, tanhf(u_net + sigma_xi_b * xi_i));
                    float dh_sub = a_sub_i * (act_noisy - act_clean) * lm;
                    h_i = ((1.0f - a_sub_i) * h_i + a_sub_i * act_noisy) * lm;
                    dh_acc_i += dh_sub;
                    dh_last_i = dh_sub;
                } else {
                    h_i = ((1.0f - a_sub_i) * h_i + a_sub_i * act_clean) * lm;
                    dh_acc_i = h_i;
                    dh_last_i = h_i;
                }
                sh_h[tid] = h_i;
            }
            __syncthreads();
        }

        // Step 2: Scalar baseline RPE & unified local plasticity across ALL N_tot neurons
        if (tid == 0) {
            float delta = 0.0f;
            float dtanh = 0.0f;
            float keep_w = 1.0f;
            if (t > 0 && plastic) {
                delta = clip_f(sm_last_r - sh_v0_cur, -3.0f, 3.0f);
                dtanh = tanhf(delta);
                keep_w = 1.0f - fminf(0.99f, rho0_b * fabsf(dtanh));
                sh_v0_cur = clip_f(sh_v0_cur + v_lr_b * delta, -3.0f, 3.0f);
            }
            sh_delta = delta;
            sh_dtanh = dtanh;
            sh_keep_w = keep_w;
        }
        __syncthreads();

        if (t > 0 && plastic && active) {
            float delta = sh_delta;
            float keep_w = sh_keep_w;
            theta_i = clip_f((1.0f - lambda_th_b) * theta_i - (eta_fat_i * delta) * ph_old_i, 0.0f, 8.0f) * lm;

            float mod_i = (use_np) ? sh_dtanh : (c0_i + sh_dtanh);
            float keep_inst = 1.0f / (1.0f + 0.25f * lr_i * fabsf(mod_i) * epost_i);
            float keep_comb = keep_w * keep_inst;
            float drive_coef = keep_inst * lr_i;
            float inv_bc2 = (use_rms) ? (1.0f / fmaxf(1e-6f, 1.0f - powf(beta2_b, (float)t))) : 1.0f;

            if (lr_i != 0.0f || keep_comb != 1.0f) {
                #pragma unroll
                for (int w = 0; w < W_IS; ++w) {
                    unsigned int msk = vis[w];
                    while (msk) {
                        int bit = __ffs((int)msk) - 1;
                        msk &= (msk - 1u);
                        int s = (w << 5) + bit;
                        int idx = s * N_tot + tid;
                        float g_e = mod_i * E_T_b[idx];
                        float st = g_e;
                        if (use_rms) {
                            float vn = beta2_b * V_sq_T_b[idx] + (1.0f - beta2_b) * (g_e * g_e);
                            V_sq_T_b[idx] = vn;
                            st = g_e / (sqrtf(vn * inv_bc2) + ADAPT_EPS);
                        }
                        W_d_T_b[idx] = clip_f(keep_comb * W_d_T_b[idx] + drive_coef * st, -w_cap_b, w_cap_b);
                    }
                }
                #pragma unroll
                for (int w = 0; w < W_II; ++w) {
                    unsigned int msk = vii[w];
                    while (msk) {
                        int bit = __ffs((int)msk) - 1;
                        msk &= (msk - 1u);
                        int j = (w << 5) + bit;
                        int idx = (P + j) * N_tot + tid;
                        float g_e = mod_i * E_T_b[idx];
                        float st = g_e;
                        if (use_rms) {
                            float vn = beta2_b * V_sq_T_b[idx] + (1.0f - beta2_b) * (g_e * g_e);
                            V_sq_T_b[idx] = vn;
                            st = g_e / (sqrtf(vn * inv_bc2) + ADAPT_EPS);
                        }
                        W_d_T_b[idx] = clip_f(keep_comb * W_d_T_b[idx] + drive_coef * st, -w_cap_b, w_cap_b);
                    }
                }
                if (is_int && exit_i) {
                    #pragma unroll
                    for (int m = 0; m < A_CAP; ++m) {
                        if (m < A) {
                            int idx = (P + N_int + m) * N_tot + tid;
                            float g_e = mod_i * E_T_b[idx];
                            float st = g_e;
                            if (use_rms) {
                                float vn = beta2_b * V_sq_T_b[idx] + (1.0f - beta2_b) * (g_e * g_e);
                                V_sq_T_b[idx] = vn;
                                st = g_e / (sqrtf(vn * inv_bc2) + ADAPT_EPS);
                            }
                            W_d_T_b[idx] = clip_f(keep_comb * W_d_T_b[idx] + drive_coef * st, -w_cap_b, w_cap_b);
                        }
                    }
                }
            }
        }
        __syncthreads();

        // Step 3: Post-update motor boundary integration & action sampling
        if (is_mot) {
            float m_in = 0.0f;
            #pragma unroll
            for (int w = 0; w < W_II; ++w) {
                unsigned int msk = vii[w];
                while (msk) {
                    int bit = __ffs((int)msk) - 1;
                    msk &= (msk - 1u);
                    int j = (w << 5) + bit;
                    int idx = (P + j) * N_tot + tid;
                    m_in += (W_init_T_b[idx] + W_d_T_b[idx] * inv_dii) * sh_h[j];
                }
            }
            sh_u[tid] = m_in;
        }
        __syncthreads();

        if (is_mot) {
            float vals_mc[A_CAP];
            int cnt_mc = 0;
            for (int om = 0; om < A; ++om) {
                if (om != mot_m) {
                    float up = fmaxf(0.0f, sh_u[N_int + om]);
                    vals_mc[cnt_mc++] = up * up;
                }
            }
            float u2_sum = (cnt_mc > 0) ? sorted_sum(vals_mc, cnt_mc) : 0.0f;
            float u_rms_m = sqrtf(u2_sum * inv_cc + 1e-8f);
            float u_net_m = (sh_u[tid] - gamma_inh_b * u_rms_m - theta_i) * lm;
            sh_unm[mot_m] = u_net_m;
            if (collect_diagnostics) {
                unm_sum_acc += fabsf(u_net_m);
            }
            if (t == t_end - 1) {
                out_logits[b * A + mot_m] = u_net_m;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float sc_m[A_CAP];
            #pragma unroll
            for (int m = 0; m < A_CAP; ++m) {
                if (m < A) {
                    sc_m[m] = sh_unm[m] / temp_b;
                }
            }
            float max_s = sc_m[0];
            for (int m = 1; m < A; ++m) {
                if (sc_m[m] > max_s) {
                    max_s = sc_m[m];
                }
            }
            float ex_vals[A_CAP];
            float ex_sort[A_CAP];
            #pragma unroll
            for (int m = 0; m < A_CAP; ++m) {
                if (m < A) {
                    float ev = expf(sc_m[m] - max_s);
                    ex_vals[m] = ev;
                    ex_sort[m] = ev;
                }
            }
            float sum_ex = sorted_sum(ex_sort, A);
            float log_z = max_s + logf(sum_ex);
            int g_off = (t * g_mod + g_id) * A;
            int best_m = 0;
            float best_score = (deterministic || !has_gumbel)
                ? sc_m[0]
                : ((sc_m[0] - log_z) + gumbel_unit[g_off + 0]);
            for (int m = 1; m < A; ++m) {
                float sc = (deterministic || !has_gumbel)
                    ? sc_m[m]
                    : ((sc_m[m] - log_z) + gumbel_unit[g_off + m]);
                if (sc > best_score) {
                    best_score = sc;
                    best_m = m;
                }
            }
            #pragma unroll
            for (int m = 0; m < A_CAP; ++m) {
                if (m < A) {
                    sh_pi[m] = ex_vals[m] / sum_ex;
                    sh_anew[m] = (m == best_m) ? 1.0f : 0.0f;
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
                out_value[b] = sh_v0_cur;
            }
        }
        __syncthreads();

        // Step 4: Unified end-of-tick trace update & rotation
        if (active) {
            if (is_mot) {
                float a_m = sh_anew[mot_m];
                h_i = a_m * lm;
                dh_acc_i = ((use_np) ? (a_m - sh_pi[mot_m]) : a_m) * lm;
            }
            float keep_i = (use_trace) ? (1.0f - a_i) : 0.0f;
            epost_i = (keep_i * epost_i + a_i * fabsf(dh_acc_i)) * lm;

            if (lr_i != 0.0f) {
                #pragma unroll
                for (int w = 0; w < W_IS; ++w) {
                    unsigned int msk = vis[w];
                    while (msk) {
                        int bit = __ffs((int)msk) - 1;
                        msk &= (msk - 1u);
                        int s = (w << 5) + bit;
                        int idx = s * N_tot + tid;
                        E_T_b[idx] = keep_i * E_T_b[idx] + a_i * (dh_acc_i * sh_x[s]);
                    }
                }
                #pragma unroll
                for (int w = 0; w < W_II; ++w) {
                    unsigned int msk = vii[w];
                    while (msk) {
                        int bit = __ffs((int)msk) - 1;
                        msk &= (msk - 1u);
                        int j = (w << 5) + bit;
                        int idx = (P + j) * N_tot + tid;
                        float pre_val = (is_mot) ? sh_h[j] : sm_hsub[j];
                        float post_drv = (is_mot) ? dh_acc_i : dh_last_i;
                        E_T_b[idx] = keep_i * E_T_b[idx] + a_i * (post_drv * pre_val);
                    }
                }
                if (is_int && exit_i) {
                    #pragma unroll
                    for (int m = 0; m < A_CAP; ++m) {
                        if (m < A) {
                            int idx = (P + N_int + m) * N_tot + tid;
                            E_T_b[idx] = keep_i * E_T_b[idx] + a_i * (dh_acc_i * sh_pa[m]);
                        }
                    }
                }
            }
            ph_old_i = h_i;
            if (collect_diagnostics) {
                if (is_int && fabsf(h_i) > 0.02f) {
                    act_sum_acc += 1.0f;
                }
                th_sum_acc += theta_i;
                if (t >= win_e0_start && t < win_e0_end) {
                    he0_acc += fabsf(h_i);
                }
                if (t >= win_e1_start && t < win_e1_end) {
                    he1_acc += fabsf(h_i);
                }
            }
        }
        __syncthreads();
        if (tid < A) {
            sh_pa[tid] = sh_anew[tid];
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
    }
    if (active) {
        int idx_n = b * N_tot + tid;
        h[idx_n] = h_i;
        prev_h[idx_n] = ph_old_i;
        theta[idx_n] = theta_i;
        e_post[idx_n] = epost_i;
        if (collect_diagnostics) {
            diag_act_sum[idx_n] += act_sum_acc;
            diag_theta_sum[idx_n] += th_sum_acc;
            diag_h_e0[idx_n] += he0_acc;
            diag_h_e1[idx_n] += he1_acc;
            if (is_mot && diag_unet_m_sum != nullptr) {
                diag_unet_m_sum[b * A + mot_m] += unm_sum_acc;
            }
        }
    }
}
"""


_RF_ROLLOUT_MODULES: dict[tuple[int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}


def _get_readout_free_rollout_fn(
    device: torch.device, port_dim: int, num_neurons: int, action_dim: int
) -> tuple[Any, ctypes.c_void_p, int]:
    backend = get_minimal_nvrtc_backend()
    dev_idx = 0 if device.index is None else int(device.index)
    p_cap = 16 if port_dim <= 16 else (32 if port_dim <= 32 else 64)
    a_cap = 4 if action_dim <= 4 else 8
    w_is = 1 if p_cap <= 32 else 2
    w_ii = 2 if num_neurons <= 64 else 4
    block_threads = 64 if num_neurons <= 64 else 128
    key = (dev_idx, p_cap, a_cap, w_is, w_ii)
    if key not in _RF_ROLLOUT_MODULES:
        src = _make_readout_free_rollout_src(p_cap, a_cap, w_is, w_ii, block_threads).encode("ascii")
        unit = f"rf_rollout_p{p_cap}_a{a_cap}_wi{w_ii}_t{block_threads}.cu".encode("ascii")
        _RF_ROLLOUT_MODULES[key] = backend._compile_and_load(
            dev_idx, src, unit, b"readout_free_rollout_fused_kernel"
        )
    return backend, _RF_ROLLOUT_MODULES[key][1], block_threads


def readout_free_nvrtc_rollout(
    *,
    b_size: int,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    t_start: int,
    t_end: int,
    k_inner: int = 2,
    plastic: bool = True,
    use_trace: bool = True,
    use_delta_fb: bool = True,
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
    """Launch whole-chunk `[t_start, t_end)` fused NVRTC kernel for readout-free spatial tissue."""
    if not deterministic and gumbel_unit is None:
        raise ValueError("gumbel_unit must be provided when deterministic=False")
    dev = obs_unit.device
    b_unit = int(obs_unit.shape[1])
    g_mod = int(gumbel_unit.shape[1]) if gumbel_unit is not None else 1
    n_tot = int(num_neurons)
    n_int = n_tot - int(action_dim)
    v_tot = port_dim + n_tot
    backend, fn, block_threads = _get_readout_free_rollout_fn(dev, port_dim, n_tot, action_dim)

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
        ctypes.c_int(int(n_tot)),
        ctypes.c_int(int(n_int)),
        ctypes.c_int(int(action_dim)),
        ctypes.c_int(int(v_tot)),
        ctypes.c_int(int(t_start)),
        ctypes.c_int(int(t_end)),
        ctypes.c_int(int(k_inner)),
        ctypes.c_int(int(param_bufs["use_np"])),
        ctypes.c_int(int(param_bufs["use_rms"])),
        ctypes.c_int(1 if plastic else 0),
        ctypes.c_int(1 if use_trace else 0),
        ctypes.c_int(1 if use_delta_fb else 0),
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
        ctypes.c_uint32(int(param_bufs["noise_seed"]) & U32_MASK),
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
        _ptr(state_bufs["theta"]),
        _ptr(state_bufs["e_post"]),
        _ptr(state_bufs["prev_a"]),
        _ptr(state_bufs["prev_delta"]),
        _ptr(state_bufs["v_0"]),
        _ptr(state_bufs["prev_reward"]),
        _ptr(state_bufs["reward_sum"]),
        _ptr(param_bufs["W_init_T"]),
        _ptr(state_bufs["W_d_T"]),
        _ptr(state_bufs["E_T"]),
        _ptr(state_bufs["V_sq_T"]),
        _ptr(param_bufs["valid_is_u32"]),
        _ptr(param_bufs["valid_ii_u32"]),
        _ptr(param_bufs["comp_u32"]),
        _ptr(param_bufs["inv_comp_cnt"]),
        _ptr(param_bufs["exit_flag"]),
        _ptr(param_bufs["inv_d_is"]),
        _ptr(param_bufs["inv_d_ii"]),
        _ptr(param_bufs["inv_d_im"]),
        _ptr(param_bufs["b_init"]),
        _ptr(param_bufs["w_delta"]),
        _ptr(param_bufs["alpha_n"]),
        _ptr(param_bufs["alpha_sub_n"]),
        _ptr(param_bufs["lr_n"]),
        _ptr(param_bufs["eta_fat_n"]),
        _ptr(param_bufs["c0_n"]),
        _ptr(param_bufs["gamma_inh"]),
        _ptr(param_bufs["lambda_th"]),
        _ptr(param_bufs["sigma_xi"]),
        _ptr(param_bufs["v_lr"]),
        _ptr(param_bufs["rho_0"]),
        _ptr(param_bufs["temp"]),
        _ptr(param_bufs["beta_2"]),
        _ptr(param_bufs["w_cap"]),
        _ptr(out_bufs["action"]),
        _ptr(out_bufs["logits"]),
        _ptr(out_bufs["value"]),
        _ptr(rec_rew),
        _ptr(rec_cm),
        _ptr(rec_ht),
        _ptr(None if diag_bufs is None else diag_bufs["act_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["theta_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["h_e0"]),
        _ptr(None if diag_bufs is None else diag_bufs["h_e1"]),
        _ptr(None if diag_bufs is None else diag_bufs.get("unet_m_sum")),
    ]
    arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    rc = backend.nvcuda.cuLaunchKernel(
        fn, int(b_size), 1, 1, block_threads, 1, 1, 0, stream_ptr, arg_ptrs, None
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(readout_free_rollout_fused_kernel) failed: rc={rc}")


def run_verify(device: torch.device) -> dict[str, Any]:
    """Verify PyTorch vs NVRTC rollout parity, 0.0 dual-perm, invariants, muP O(1), and T=3600 speed."""
    import json
    from experiments.genomic_agent.litmus_worlds import (
        SubspaceDriftConfig,
        SubspaceDriftWorld,
    )
    from experiments.genomic_agent.world import DEV_WORLD_SEEDS

    gen_cpu = torch.Generator(device="cpu").manual_seed(404)
    results: dict[str, Any] = {
        "rollout_vs_pytorch": {},
        "dual_perm": {},
        "invariants": {},
        "mup": {},
        "kernel_attrs": {},
        "throughput": {},
    }

    def _fkw(mode: str, b_sz: int) -> dict[str, Any]:
        if mode == "blueprint":
            return {
                "kern_z_logits": torch.tensor([[-0.2, 0.1, 0.0, 0.1]], device=device).expand(b_sz, 4),
                "kern_sigma": torch.full((b_sz, 4), 0.25, device=device),
                "kern_alpha": torch.tensor([[0.90, 0.65, 0.35, 0.70]], device=device).expand(b_sz, 4),
                "kern_lr_int": torch.tensor([[0.45, 0.30, 0.20, 0.25]], device=device).expand(b_sz, 4),
                "kern_eta_fat": torch.tensor([[0.60, 0.80, 0.40, 0.30]], device=device).expand(b_sz, 4),
                "kern_c0": torch.tensor([[0.30, 0.15, 0.10, 0.20]], device=device).expand(b_sz, 4),
            }
        return {"uniform_alpha": 0.55, "uniform_lr_int": 0.35, "uniform_eta_fat": 0.60, "uniform_c0": 0.20}

    cases = (
        ("blueprint_np", "blueprint", True, True, 16, 64, 4, 2, True, True, True, False),
        ("blueprint_hebb", "blueprint", False, True, 16, 64, 4, 2, True, False, False, True),
        ("uniform_np", "uniform", True, True, 12, 128, 4, 2, False, True, False, False),
    )
    for cname, mode, u_np, u_rms, p_d, n_neu, a_d, k_in, use_tr, use_dfb, use_les, use_omit in cases:
        b_sz = 6
        b_unit = 3
        t_tot = 30
        n_int = n_neu - a_d
        n_sl = slice(p_d, p_d + n_neu)

        sb_r1, pb_r1 = init_readout_free_batch(
            b_size=b_sz, port_dim=p_d, num_neurons=n_neu, action_dim=a_d,
            spatial_mode=mode, birth_seeds=[10 + k for k in range(b_sz)], device=device,
            use_np=u_np, use_rms=u_rms, k_inner=k_in, compact_only=False, field_kwargs=_fkw(mode, b_sz),
        )
        sb_r3 = {k: v.clone() for k, v in sb_r1.items()}
        pb_r3 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in pb_r1.items()}
        sb_p = {k: v.clone() for k, v in sb_r1.items()}
        pb_p = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in pb_r1.items()}

        ob_r1 = {"action": torch.zeros((b_sz,), dtype=torch.int64, device=device), "logits": torch.zeros((b_sz, a_d), dtype=torch.float32, device=device), "value": torch.zeros((b_sz,), dtype=torch.float32, device=device)}
        ob_r3 = {k: v.clone() for k, v in ob_r1.items()}
        ob_p = {k: v.clone() for k, v in ob_r1.items()}

        les = None
        if use_les:
            les = torch.ones((b_sz, n_neu), dtype=torch.float32, device=device)
            les[:, : n_int // 4] = 0.0

        obs_unit = torch.randn((t_tot, b_unit, p_d), generator=gen_cpu, dtype=torch.float32).to(device)
        tgt_unit = torch.randint(0, a_d, (t_tot, b_unit), generator=gen_cpu, dtype=torch.long).to(device)
        rdy_unit = (torch.rand((t_tot, b_unit), generator=gen_cpu) > 0.25).to(device)
        phs_unit = torch.zeros((t_tot, b_unit), dtype=torch.long, device=device)
        gumbel_unit = sample_gumbel_stream(t_tot, b_sz, a_d, seed=555 + k_in + (1 if u_np else 0), device=device)
        shuf_rew = torch.randn((t_tot, b_sz), generator=gen_cpu, dtype=torch.float32).to(device) if cname == "blueprint_hebb" else None

        obs_rep = obs_unit.repeat(1, b_sz // b_unit, 1)
        tgt_rep = tgt_unit.repeat(1, b_sz // b_unit)
        rdy_rep = rdy_unit.repeat(1, b_sz // b_unit)

        prev_r_p = torch.zeros((b_sz,), dtype=torch.float32, device=device)
        rew_sum_p = torch.zeros((b_sz,), dtype=torch.float32, device=device)
        for t in range(t_tot):
            step_readout_free_pytorch(
                b_size=b_sz, port_dim=p_d, num_neurons=n_neu, action_dim=a_d,
                t_step=t, k_inner=k_in, plastic=True, use_trace=use_tr, use_delta_fb=use_dfb,
                deterministic=False, omit_sensory=use_omit, x_t=obs_rep[t],
                prev_reward=prev_r_p, gumbel_noise=gumbel_unit[t], lesion_mask=les,
                state_bufs=sb_p, param_bufs=pb_p, out_bufs=ob_p,
            )
            rw_p = torch.where(rdy_rep[t], torch.where(ob_p["action"] == tgt_rep[t], 1.0, -1.0), 0.0)
            rew_sum_p.add_(rw_p)
            prev_r_p = shuf_rew[t] if shuf_rew is not None else rw_p

        rec_rew_r1 = torch.zeros((t_tot, b_sz), dtype=torch.float32, device=device)
        rec_cm_r1 = torch.zeros((t_tot, b_sz), dtype=torch.bool, device=device)
        rec_ht_r1 = torch.zeros((t_tot, b_sz), dtype=torch.bool, device=device)
        diag_r1 = {k: torch.zeros((b_sz, n_neu), dtype=torch.float32, device=device) for k in ("act_sum", "theta_sum", "h_e0", "h_e1")}
        diag_r1["unet_m_sum"] = torch.zeros((b_sz, a_d), dtype=torch.float32, device=device)
        readout_free_nvrtc_rollout(
            b_size=b_sz, port_dim=p_d, num_neurons=n_neu, action_dim=a_d,
            t_start=0, t_end=t_tot, k_inner=k_in, plastic=True, use_trace=use_tr, use_delta_fb=use_dfb,
            deterministic=False, omit_sensory=use_omit, zero_h_wait=False,
            obs_unit=obs_unit, tgt_unit=tgt_unit, rdy_unit=rdy_unit, phs_unit=phs_unit,
            gumbel_unit=gumbel_unit, shuffled_rewards=shuf_rew, lesion_mask=les,
            state_bufs=sb_r1, param_bufs=pb_r1, out_bufs=ob_r1,
            rec_rew=rec_rew_r1, rec_cm=rec_cm_r1, rec_ht=rec_ht_r1, diag_bufs=diag_r1,
            win_e0_start=5, win_e0_end=10, win_e1_start=15, win_e1_end=20,
        )

        rec_rew_r3 = torch.zeros((t_tot, b_sz), dtype=torch.float32, device=device)
        rec_cm_r3 = torch.zeros((t_tot, b_sz), dtype=torch.bool, device=device)
        rec_ht_r3 = torch.zeros((t_tot, b_sz), dtype=torch.bool, device=device)
        diag_r3 = {k: torch.zeros((b_sz, n_neu), dtype=torch.float32, device=device) for k in ("act_sum", "theta_sum", "h_e0", "h_e1")}
        diag_r3["unet_m_sum"] = torch.zeros((b_sz, a_d), dtype=torch.float32, device=device)
        for ts, te in ((0, 10), (10, 20), (20, t_tot)):
            readout_free_nvrtc_rollout(
                b_size=b_sz, port_dim=p_d, num_neurons=n_neu, action_dim=a_d,
                t_start=ts, t_end=te, k_inner=k_in, plastic=True, use_trace=use_tr, use_delta_fb=use_dfb,
                deterministic=False, omit_sensory=use_omit, zero_h_wait=False,
                obs_unit=obs_unit, tgt_unit=tgt_unit, rdy_unit=rdy_unit, phs_unit=phs_unit,
                gumbel_unit=gumbel_unit, shuffled_rewards=shuf_rew, lesion_mask=les,
                state_bufs=sb_r3, param_bufs=pb_r3, out_bufs=ob_r3,
                rec_rew=rec_rew_r3, rec_cm=rec_cm_r3, rec_ht=rec_ht_r3, diag_bufs=diag_r3,
                win_e0_start=5, win_e0_end=10, win_e1_start=15, win_e1_end=20,
            )

        wd_ref_T = sb_p["W_d"][:, n_sl, :].transpose(1, 2)
        chunk_diff = max(
            float((sb_r1["W_d_T"] - sb_r3["W_d_T"]).abs().max().item()),
            float((ob_r1["logits"] - ob_r3["logits"]).abs().max().item()),
            float((rec_rew_r1 - rec_rew_r3).abs().max().item()),
            float((diag_r1["act_sum"] - diag_r3["act_sum"]).abs().max().item()),
        )
        unet_diff = float((ob_r1["logits"] - ob_p["logits"]).abs().max().item())
        val_diff = float((ob_r1["value"] - ob_p["value"]).abs().max().item())
        wd_diff = float((sb_r1["W_d_T"] - wd_ref_T).abs().max().item())
        rew_diff = float((sb_r1["reward_sum"] - rew_sum_p).abs().max().item())
        act_mis = int((ob_r1["action"] != ob_p["action"]).sum().item())

        assert max(unet_diff, val_diff, rew_diff) < 1e-5 and wd_diff < 1e-4 and act_mis == 0 and chunk_diff == 0.0, (
            f"Verify fail ({cname}): u_net={unet_diff}, val={val_diff}, wd={wd_diff}, rew={rew_diff}, mis={act_mis}, chk={chunk_diff}"
        )
        results["rollout_vs_pytorch"][cname] = {
            "u_net_diff": unet_diff,
            "value_diff": val_diff,
            "wd_diff": wd_diff,
            "rew_diff": rew_diff,
            "chunk3_vs_chunk1_diff": chunk_diff,
            "act_mis": act_mis,
        }

    # 2. Exact 0.0 dual permutation equivariance across blueprint_np, blueprint_hebb, uniform_np
    for cname, mode, u_np in (("blueprint_np", "blueprint", True), ("blueprint_hebb", "blueprint", False), ("uniform_np", "uniform", True)):
        p_d, a_d = 16, 4
        pp = torch.randperm(p_d, generator=gen_cpu)
        ap = torch.randperm(a_d, generator=gen_cpu)
        ap_dev = ap.to(device)
        b_sz = len(DEV_WORLD_SEEDS)
        sb_o, pb_o = init_readout_free_batch(
            b_size=b_sz, port_dim=p_d, num_neurons=64, action_dim=a_d,
            spatial_mode=mode, birth_seeds=[100 + k for k in range(b_sz)], device=device,
            use_np=u_np, use_rms=True, k_inner=2, compact_only=True, field_kwargs=_fkw(mode, b_sz),
        )
        sb_p, pb_p = permute_readout_free_state_and_params(sb_o, pb_o, pp, ap, p_d, 64, a_d)
        w_o = SubspaceDriftWorld(
            list(DEV_WORLD_SEEDS), split="dev", config=SubspaceDriftConfig(port_dim=p_d, action_dim=a_d, task_mode="xor2_4act"), device=device
        )
        w_p = w_o.clone_with_permutations(port_perm=pp.to(device), action_perm=ap_dev)
        x_o, x_p = w_o.reset(), w_p.reset()
        g_eq = sample_gumbel_stream(25, b_sz, a_d, seed=909, device=device)
        g_eq_p = g_eq[:, :, ap_dev].contiguous()
        ob_o = {"action": torch.zeros((b_sz,), dtype=torch.int64, device=device), "logits": torch.zeros((b_sz, a_d), dtype=torch.float32, device=device), "value": torch.zeros((b_sz,), dtype=torch.float32, device=device)}
        ob_p = {k: v.clone() for k, v in ob_o.items()}
        r_o = torch.zeros((b_sz,), dtype=torch.float32, device=device)
        r_p = torch.zeros((b_sz,), dtype=torch.float32, device=device)
        d_tgt = torch.zeros((1, b_sz), dtype=torch.long, device=device)
        d_rdy = torch.zeros((1, b_sz), dtype=torch.bool, device=device)
        d_phs = torch.zeros((1, b_sz), dtype=torch.long, device=device)
        dmax = 0.0
        dmis = 0
        for t in range(25):
            sb_o["prev_reward"].copy_(r_o)
            sb_p["prev_reward"].copy_(r_p)
            readout_free_nvrtc_rollout(
                b_size=b_sz, port_dim=p_d, num_neurons=64, action_dim=a_d, t_start=t, t_end=t + 1, k_inner=2,
                plastic=True, use_trace=True, use_delta_fb=True, deterministic=False,
                obs_unit=x_o.unsqueeze(0).expand(t + 1, b_sz, p_d), tgt_unit=d_tgt.expand(t + 1, b_sz),
                rdy_unit=d_rdy.expand(t + 1, b_sz), phs_unit=d_phs.expand(t + 1, b_sz),
                gumbel_unit=g_eq[t : t + 1].expand(t + 1, b_sz, a_d),
                shuffled_rewards=None, lesion_mask=None, state_bufs=sb_o, param_bufs=pb_o, out_bufs=ob_o,
            )
            readout_free_nvrtc_rollout(
                b_size=b_sz, port_dim=p_d, num_neurons=64, action_dim=a_d, t_start=t, t_end=t + 1, k_inner=2,
                plastic=True, use_trace=True, use_delta_fb=True, deterministic=False,
                obs_unit=x_p.unsqueeze(0).expand(t + 1, b_sz, p_d), tgt_unit=d_tgt.expand(t + 1, b_sz),
                rdy_unit=d_rdy.expand(t + 1, b_sz), phs_unit=d_phs.expand(t + 1, b_sz),
                gumbel_unit=g_eq_p[t : t + 1].expand(t + 1, b_sz, a_d),
                shuffled_rewards=None, lesion_mask=None, state_bufs=sb_p, param_bufs=pb_p, out_bufs=ob_p,
            )
            dmax = max(
                dmax,
                float((ob_p["logits"] - ob_o["logits"][:, ap_dev]).abs().max().item()),
                float((ob_p["value"] - ob_o["value"]).abs().max().item()),
            )
            dmis += int((ap_dev[ob_p["action"]] != ob_o["action"]).sum().item())
            x_o, r_o, _ = w_o.step(ob_o["action"])
            x_p, r_p, _ = w_p.step(ob_p["action"])
        assert dmax == 0.0 and dmis == 0, f"Dual perm fail ({cname}): {dmax}, mis={dmis}"
        results["dual_perm"][cname] = {"max_diff": dmax, "act_mismatches": dmis}

    # 3. Invariants: brain_dead (lr=0 & sigma_xi=0 -> zero W_d + full lesion logits==0.0) & tax -0.05 invariance
    for mode in ("blueprint", "uniform"):
        fkw_z = {
            **(_fkw(mode, 2)),
            **({"kern_lr_int": torch.zeros((2, 4), device=device)} if mode == "blueprint" else {"uniform_lr_int": 0.0}),
        }
        sb_bd, pb_bd = init_readout_free_batch(
            b_size=2, port_dim=16, num_neurons=64, action_dim=4, spatial_mode=mode,
            birth_seeds=[301, 302], device=device, use_np=True, sigma_xi=0.0, v_lr=0.2,
            compact_only=True, field_kwargs=fkw_z,
        )
        ob_bd = {"action": torch.zeros((2,), dtype=torch.int64, device=device), "logits": torch.zeros((2, 4), dtype=torch.float32, device=device), "value": torch.zeros((2,), dtype=torch.float32, device=device)}
        les_z = torch.zeros((2, 64), dtype=torch.float32, device=device)
        obs_c = torch.randn((1, 2, 16), generator=gen_cpu, dtype=torch.float32).to(device).expand(120, 2, 16).contiguous()
        tgt_c = torch.zeros((120, 2), dtype=torch.long, device=device)
        rdy_c = torch.ones((120, 2), dtype=torch.bool, device=device)
        phs_c = torch.zeros((120, 2), dtype=torch.long, device=device)
        sb_bd["prev_reward"].fill_(-0.05)
        readout_free_nvrtc_rollout(
            b_size=2, port_dim=16, num_neurons=64, action_dim=4, t_start=0, t_end=120, k_inner=2,
            plastic=True, use_trace=True, use_delta_fb=True, deterministic=True,
            r_hit=-0.05, r_miss=-0.05, r_off=-0.05, obs_unit=obs_c, tgt_unit=tgt_c, rdy_unit=rdy_c,
            phs_unit=phs_c, gumbel_unit=None, shuffled_rewards=None, lesion_mask=les_z,
            state_bufs=sb_bd, param_bufs=pb_bd, out_bufs=ob_bd,
        )
        wd_bd = float(sb_bd["W_d_T"].abs().max().item())
        log_bd = float(ob_bd["logits"].abs().max().item())
        tax_err = float((sb_bd["v_0"] - (-0.05)).abs().max().item())
        assert wd_bd == 0.0 and log_bd == 0.0 and tax_err < 1e-6, f"bd_wd={wd_bd}, log={log_bd}, tax={tax_err}"

        sb_l0, pb_l0 = init_readout_free_batch(
            b_size=4, port_dim=16, num_neurons=64, action_dim=4, spatial_mode=mode,
            birth_seeds=[401, 402, 403, 404], device=device, use_np=True, v_lr=0.1,
            compact_only=True, field_kwargs=_fkw(mode, 4),
        )
        sb_lt = {k: v.clone() for k, v in sb_l0.items()}
        pb_lt = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in pb_l0.items()}
        sb_lt["v_0"].fill_(-0.05)
        ob_l0 = {"action": torch.zeros((4,), dtype=torch.int64, device=device), "logits": torch.zeros((4, 4), dtype=torch.float32, device=device), "value": torch.zeros((4,), dtype=torch.float32, device=device)}
        ob_lt = {k: v.clone() for k, v in ob_l0.items()}
        obs_l = torch.randn((40, 4, 16), generator=gen_cpu, dtype=torch.float32).to(device)
        tgt_l = torch.randint(0, 4, (40, 4), generator=gen_cpu, dtype=torch.long).to(device)
        rdy_l = torch.ones((40, 4), dtype=torch.bool, device=device)
        phs_l = torch.zeros((40, 4), dtype=torch.long, device=device)
        g_l = sample_gumbel_stream(40, 4, 4, seed=616, device=device)
        readout_free_nvrtc_rollout(
            b_size=4, port_dim=16, num_neurons=64, action_dim=4, t_start=0, t_end=40, k_inner=2,
            plastic=True, use_trace=True, use_delta_fb=True, deterministic=False,
            r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=obs_l, tgt_unit=tgt_l, rdy_unit=rdy_l,
            phs_unit=phs_l, gumbel_unit=g_l, shuffled_rewards=None, lesion_mask=None,
            state_bufs=sb_l0, param_bufs=pb_l0, out_bufs=ob_l0,
        )
        readout_free_nvrtc_rollout(
            b_size=4, port_dim=16, num_neurons=64, action_dim=4, t_start=0, t_end=40, k_inner=2,
            plastic=True, use_trace=True, use_delta_fb=True, deterministic=False,
            r_hit=0.95, r_miss=-1.05, r_off=-0.05, obs_unit=obs_l, tgt_unit=tgt_l, rdy_unit=rdy_l,
            phs_unit=phs_l, gumbel_unit=g_l, shuffled_rewards=None, lesion_mask=None,
            state_bufs=sb_lt, param_bufs=pb_lt, out_bufs=ob_lt,
        )
        live_tax = max(
            float((sb_lt["prev_delta"] - sb_l0["prev_delta"]).abs().max().item()),
            float((ob_lt["logits"] - ob_l0["logits"]).abs().max().item()),
        )
        assert live_tax < 1e-5, f"Live tax fail ({mode}): {live_tax}"
        results["invariants"][mode] = {
            "brain_dead_wd": wd_bd,
            "brain_dead_logits": log_bd,
            "tax_err": tax_err,
            "live_tax_diff": live_tax,
            "les25_mean_z": round(float(pb_l0["coords"][0, : 60 // 4, 0].mean().item()), 4),
        }

    # 4. muP scaling across N_tot in (32, 64, 128)
    batch_w = 24
    obs_mu = torch.randn((40, batch_w, 16), generator=gen_cpu, dtype=torch.float32).to(device)
    tgt_mu = torch.randint(0, 4, (40, batch_w), generator=gen_cpu, dtype=torch.long).to(device)
    rdy_mu = torch.ones((40, batch_w), dtype=torch.bool, device=device)
    phs_mu = torch.zeros((40, batch_w), dtype=torch.long, device=device)
    g_mu = sample_gumbel_stream(40, batch_w, 4, seed=818, device=device)
    for cname, mode, u_np in (("blueprint_np", "blueprint", True), ("blueprint_hebb", "blueprint", False), ("uniform_np", "uniform", True)):
        mode_mup: dict[str, dict[str, float]] = {}
        for n_neu in (32, 64, 128):
            n_int = n_neu - 4
            sb_u, pb_u = init_readout_free_batch(
                b_size=batch_w, port_dim=16, num_neurons=n_neu, action_dim=4, spatial_mode=mode,
                birth_seeds=[700 + k for k in range(batch_w)], device=device, use_np=u_np,
                use_rms=True, k_inner=2, compact_only=True, field_kwargs=_fkw(mode, batch_w),
            )
            ob_u = {"action": torch.zeros((batch_w,), dtype=torch.int64, device=device), "logits": torch.zeros((batch_w, 4), dtype=torch.float32, device=device), "value": torch.zeros((batch_w,), dtype=torch.float32, device=device)}
            readout_free_nvrtc_rollout(
                b_size=batch_w, port_dim=16, num_neurons=n_neu, action_dim=4, t_start=0, t_end=40, k_inner=2,
                plastic=True, use_trace=True, use_delta_fb=True, deterministic=False,
                obs_unit=obs_mu, tgt_unit=tgt_mu, rdy_unit=rdy_mu, phs_unit=phs_mu, gumbel_unit=g_mu,
                shuffled_rewards=None, lesion_mask=None, state_bufs=sb_u, param_bufs=pb_u, out_bufs=ob_u,
            )
            vii_T = unpack_u32_masks(pb_u["valid_ii_u32"], n_int).transpose(1, 2).to(torch.float32)
            wd_ii_T = sb_u["W_d_T"][:, 16 : 16 + n_int, :]
            wd_rms = float(torch.sqrt(((wd_ii_T ** 2) * vii_T).sum() / vii_T.sum().clamp_min(1.0)).item())
            mode_mup[str(n_neu)] = {
                "u_rms": round(float(torch.sqrt((ob_u["logits"] ** 2).mean()).item()), 4),
                "h_rms": round(float(torch.sqrt((sb_u["h"][:, :n_int] ** 2).mean()).item()), 4),
                "wd_rms": round(wd_rms, 4),
            }
        for metric in ("u_rms", "h_rms", "wd_rms"):
            vals = [mode_mup[str(n)][metric] for n in (32, 64, 128)]
            ratio = max(vals) / max(1e-6, min(vals))
            assert ratio < 1.25, f"muP width ratio >= 1.25 ({cname}, {metric}): {vals} (ratio={ratio:.3f})"
        results["mup"][cname] = mode_mup

    # 5. Kernel attributes + T=3600 & T=1080 throughput benchmark
    backend, fn_roll64, _ = _get_readout_free_rollout_fn(device, 16, 64, 4)
    results["kernel_attrs"]["P16_N64_A4"] = query_kernel_attributes(backend, fn_roll64)

    for ticks_bench in (1080, 3600):
        b_sz = 330
        obs_b = torch.randn((ticks_bench, 5, 16), generator=gen_cpu, dtype=torch.float32).to(device)
        tgt_b = torch.randint(0, 4, (ticks_bench, 5), generator=gen_cpu, dtype=torch.long).to(device)
        rdy_b = torch.ones((ticks_bench, 5), dtype=torch.bool, device=device)
        phs_b = torch.zeros((ticks_bench, 5), dtype=torch.long, device=device)
        g_b = torch.zeros((ticks_bench, 10, 4), dtype=torch.float32, device=device)
        b_seeds_b = [5000 + (k % 10) for k in range(b_sz)]
        fkw_b = _fkw("blueprint", b_sz)
        ob_t = {"action": torch.zeros((b_sz,), dtype=torch.int64, device=device), "logits": torch.zeros((b_sz, 4), dtype=torch.float32, device=device), "value": torch.zeros((b_sz,), dtype=torch.float32, device=device)}
        dt_init = dt_roll = 0.0
        for _ in range(3):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            sb_t, pb_t = init_readout_free_batch(
                b_size=b_sz, port_dim=16, num_neurons=64, action_dim=4, spatial_mode="blueprint",
                birth_seeds=b_seeds_b, device=device, use_np=True, use_rms=True, k_inner=2,
                compact_only=True, field_kwargs=fkw_b,
            )
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            readout_free_nvrtc_rollout(
                b_size=b_sz, port_dim=16, num_neurons=64, action_dim=4, t_start=0, t_end=ticks_bench,
                k_inner=2, plastic=True, use_trace=True, use_delta_fb=True, deterministic=False,
                obs_unit=obs_b, tgt_unit=tgt_b, rdy_unit=rdy_b, phs_unit=phs_b, gumbel_unit=g_b,
                shuffled_rewards=None, lesion_mask=None, state_bufs=sb_t, param_bufs=pb_t, out_bufs=ob_t,
            )
            torch.cuda.synchronize(device)
            t2 = time.perf_counter()
            dt_init = t1 - t0
            dt_roll = t2 - t1
        tot_s = dt_init + dt_roll
        results["throughput"][f"BlueprintNP_P16_N64_T{ticks_bench}_k2"] = {
            "batch_B": b_sz,
            "ticks_T": ticks_bench,
            "k_inner": 2,
            "init_sec": round(dt_init, 4),
            "rollout_sec": round(dt_roll, 4),
            "total_sec_per_gen": round(tot_s, 4),
        }

    print("READOUT-FREE KERNEL VERIFY PASSED:", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Readout-free unified spatial tissue NVRTC kernel check.")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    if not args.verify:
        parser.error("Must pass --verify")
    dev = torch.device(args.device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    run_verify(dev)


if __name__ == "__main__":
    main()
