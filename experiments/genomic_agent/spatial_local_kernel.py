"""Fused pure-FP32 NVRTC & PyTorch kernels for spatial Gaussian-field zero-backprop local plasticity.

Implements Route-B ("spatial coordinates + Gaussian kernel fields + 3-equation strictly
local zero-backprop dynamics") with both single-step reference ops and a whole-epoch
L2-resident fused rollout kernel (`spatial_local_rollout_fused_kernel`):
  - Unique birth-seed GPU gather + coalesced `(B, V, N)` transposed layout + 32-bit sparse
    edge bitmasks (`__ffs` branch-free traversal) + register-resident per-neuron states.
  - Cylindrical 2D coordinates `(z_i, c_i) in [0, 1] x S^1` with golden-ratio deterministic
    index interleaving (ensuring any contiguous 25% lesion slice is spatially balanced).
  - Three spatial modes under unified local equations:
      * `"blueprint"`: G=4 ordered Gaussian kernels encoded by evolution (stable brain blueprint).
      * `"randpatch"`: G=6 Gaussian patches randomly scattered at birth from statistical genes.
      * `"uniform"`: homogeneous space-free baseline (`I<-S` dense, `M<-I` dense, uniform `I<-I`).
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

MAX_P = 64
MAX_N = 128
MAX_A = 8
MAX_G = 8
DEFAULT_W_CAP = 16.0
PHI_GOLD = 0.6180339887498949


def _interleave_perm(num_neurons: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(num_neurons, dtype=torch.float32, device=device)
    keys = torch.remainder((idx + 0.5) * PHI_GOLD, 1.0)
    return torch.argsort(keys)


def _cylinder_dist(
    z_a: torch.Tensor,
    c_a: torch.Tensor,
    z_b: torch.Tensor,
    c_b: torch.Tensor,
    *,
    drift_z: torch.Tensor | None = None,
) -> torch.Tensor:
    dz = z_a - z_b
    if drift_z is not None:
        dz = dz - drift_z
    dc_raw = torch.abs(c_a - c_b)
    dc = torch.minimum(dc_raw, 1.0 - dc_raw)
    return torch.sqrt(dz * dz + dc * dc + 1e-12)


def _broadcast_vec(val: float | torch.Tensor | None, default: float, b_size: int, device: torch.device) -> torch.Tensor:
    if val is None:
        return torch.full((b_size,), float(default), dtype=torch.float32, device=device)
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=torch.float32)
        return t.expand(b_size).contiguous() if t.ndim == 0 else t.contiguous()
    return torch.full((b_size,), float(val), dtype=torch.float32, device=device)


def pack_u32_masks(mask_bool: torch.Tensor, n_words: int) -> torch.Tensor:
    """Pack `(B, N, K)` boolean masks into `(B, N, n_words)` int32 carrying raw uint32 bits."""
    b_sz, n_neu, k_len = mask_bool.shape
    total_bits = int(n_words) * 32
    if k_len < total_bits:
        pad = torch.zeros((b_sz, n_neu, total_bits - k_len), dtype=torch.bool, device=mask_bool.device)
        padded = torch.cat([mask_bool, pad], dim=-1)
    else:
        padded = mask_bool[:, :, :total_bits]
    words = padded.view(b_sz, n_neu, n_words, 32).to(torch.int64)
    shifts = (1 << torch.arange(32, dtype=torch.int64, device=mask_bool.device)).view(1, 1, 1, 32)
    packed64 = (words * shifts).sum(dim=-1)
    return (packed64 & 0xFFFFFFFF).to(torch.int64).to(torch.int32).contiguous()


def unpack_u32_masks(packed: torch.Tensor, k_len: int) -> torch.Tensor:
    """Unpack `(B, N, n_words)` int32 bitmasks into `(B, N, k_len)` boolean masks."""
    b_sz, n_neu, n_words = packed.shape
    p64 = packed.to(torch.int64) & 0xFFFFFFFF
    bits = ((p64.unsqueeze(-1) >> torch.arange(32, dtype=torch.int64, device=packed.device)) & 1).to(torch.bool)
    return bits.view(b_sz, n_neu, n_words * 32)[:, :, :k_len].contiguous()


def build_spatial_fields(
    *,
    b_size: int,
    num_neurons: int,
    spatial_mode: str,
    birth_seeds: list[int],
    device: torch.device,
    kern_z_logits: torch.Tensor | None = None,
    kern_c_raw: torch.Tensor | None = None,
    kern_sigma: torch.Tensor | None = None,
    kern_mix_logits: torch.Tensor | None = None,
    kern_alpha: torch.Tensor | None = None,
    kern_lr_int: torch.Tensor | None = None,
    kern_eta_fat: torch.Tensor | None = None,
    patch_sigma: float | torch.Tensor | None = None,
    dens_conc: float | torch.Tensor | None = None,
    alpha_mu_logit: float | torch.Tensor | None = None,
    alpha_disp: float | torch.Tensor | None = None,
    lr_int_mu_logit: float | torch.Tensor | None = None,
    lr_int_disp: float | torch.Tensor | None = None,
    eta_fat_mu_logit: float | torch.Tensor | None = None,
    eta_fat_disp: float | torch.Tensor | None = None,
    uniform_alpha: float | torch.Tensor | None = None,
    uniform_lr_int: float | torch.Tensor | None = None,
    uniform_eta_fat: float | torch.Tensor | None = None,
    frozen_internal: bool = False,
    no_fatigue: bool = False,
) -> dict[str, torch.Tensor]:
    """Generate cylindrical coordinates `(z, c)` and per-neuron Gaussian-interpolated traits."""
    if spatial_mode not in ("blueprint", "randpatch", "uniform"):
        raise ValueError(f"Unknown spatial_mode {spatial_mode!r}")

    perm_idx = _interleave_perm(num_neurons, device=device)
    idx_n = torch.arange(num_neurons, dtype=torch.float32, device=device)

    if spatial_mode == "uniform":
        z_raw = (0.02 + 0.96 * ((idx_n + 0.5) / float(num_neurons))).unsqueeze(0).expand(b_size, -1)
        c_raw = torch.remainder((idx_n + 0.5) * PHI_GOLD, 1.0).unsqueeze(0).expand(b_size, -1)
        z_coords = z_raw[:, perm_idx].contiguous()
        c_coords = c_raw[:, perm_idx].contiguous()

        a_v = _broadcast_vec(uniform_alpha, 0.5, b_size, device).clamp(0.05, 0.99)[:, None].expand(b_size, num_neurons)
        lr_v = (
            torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device)
            if frozen_internal
            else _broadcast_vec(uniform_lr_int, 0.3, b_size, device).clamp(0.0, 1.5)[:, None].expand(b_size, num_neurons)
        )
        fat_v = (
            torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device)
            if no_fatigue
            else _broadcast_vec(uniform_eta_fat, 0.4, b_size, device).clamp(0.0, 3.0)[:, None].expand(b_size, num_neurons)
        )
        return {
            "coords": torch.stack([z_coords, c_coords], dim=-1).contiguous(),
            "alpha_n": a_v.contiguous(),
            "lr_int_n": lr_v.contiguous(),
            "eta_fat_n": fat_v.contiguous(),
        }

    if spatial_mode == "blueprint":
        g_cnt = 4
        kz_log = (
            torch.zeros((b_size, g_cnt), dtype=torch.float32, device=device)
            if kern_z_logits is None
            else kern_z_logits.to(device=device, dtype=torch.float32)
        )
        gaps = torch.softmax(kz_log, dim=-1)
        mu_z = 0.08 + 0.84 * (torch.cumsum(gaps, dim=-1) - 0.5 * gaps)

        base_c = (torch.arange(g_cnt, dtype=torch.float32, device=device) / float(g_cnt)).unsqueeze(0)
        mu_c = (
            base_c.expand(b_size, g_cnt)
            if kern_c_raw is None
            else torch.remainder(base_c + kern_c_raw.to(device=device, dtype=torch.float32), 1.0)
        )
        sig_k = (
            torch.full((b_size, g_cnt), 0.25, dtype=torch.float32, device=device)
            if kern_sigma is None
            else kern_sigma.to(device=device, dtype=torch.float32).clamp(0.10, 0.55)
        )
        mix_log = (
            torch.zeros((b_size, g_cnt), dtype=torch.float32, device=device)
            if kern_mix_logits is None
            else kern_mix_logits.to(device=device, dtype=torch.float32)
        )
        alpha_k = (
            torch.full((b_size, g_cnt), 0.5, dtype=torch.float32, device=device)
            if kern_alpha is None
            else kern_alpha.to(device=device, dtype=torch.float32).clamp(0.05, 0.99)
        )
        lr_k = (
            torch.zeros((b_size, g_cnt), dtype=torch.float32, device=device)
            if frozen_internal
            else (
                torch.full((b_size, g_cnt), 0.25, dtype=torch.float32, device=device)
                if kern_lr_int is None
                else kern_lr_int.to(device=device, dtype=torch.float32).clamp(0.0, 1.5)
            )
        )
        fat_k = (
            torch.zeros((b_size, g_cnt), dtype=torch.float32, device=device)
            if no_fatigue
            else (
                torch.full((b_size, g_cnt), 0.4, dtype=torch.float32, device=device)
                if kern_eta_fat is None
                else kern_eta_fat.to(device=device, dtype=torch.float32).clamp(0.0, 3.0)
            )
        )
    else:
        g_cnt = 6
        uniq_map: dict[int, int] = {}
        uniq_list: list[int] = []
        s_idx_list: list[int] = []
        for s_raw in birth_seeds:
            sk = int(s_raw)
            if sk not in uniq_map:
                uniq_map[sk] = len(uniq_list)
                uniq_list.append(sk)
            s_idx_list.append(uniq_map[sk])

        pz_u, pc_u, rw_u, ra_u, rl_u, rf_u = [], [], [], [], [], []
        for sk in uniq_list:
            g = torch.Generator(device="cpu").manual_seed(sk * 7919 + 17)
            pz_u.append(0.05 + 0.90 * torch.rand((g_cnt,), generator=g, dtype=torch.float32))
            pc_u.append(torch.rand((g_cnt,), generator=g, dtype=torch.float32))
            rw_u.append(torch.randn((g_cnt,), generator=g, dtype=torch.float32))
            ra_u.append(torch.randn((g_cnt,), generator=g, dtype=torch.float32))
            rl_u.append(torch.randn((g_cnt,), generator=g, dtype=torch.float32))
            rf_u.append(torch.randn((g_cnt,), generator=g, dtype=torch.float32))

        s_idx_dev = torch.tensor(s_idx_list, dtype=torch.long, device=device)
        mu_z = torch.stack(pz_u, dim=0).to(device)[s_idx_dev]
        mu_c = torch.stack(pc_u, dim=0).to(device)[s_idx_dev]
        rw_t = torch.stack(rw_u, dim=0).to(device)[s_idx_dev]
        ra_t = torch.stack(ra_u, dim=0).to(device)[s_idx_dev]
        rl_t = torch.stack(rl_u, dim=0).to(device)[s_idx_dev]
        rf_t = torch.stack(rf_u, dim=0).to(device)[s_idx_dev]

        p_sig = _broadcast_vec(patch_sigma, 0.22, b_size, device).clamp(0.10, 0.55)
        sig_k = p_sig[:, None].expand(b_size, g_cnt)
        conc = _broadcast_vec(dens_conc, 1.0, b_size, device).clamp_min(0.0)
        mix_log = conc[:, None] * rw_t

        a_mu = _broadcast_vec(alpha_mu_logit, 0.0, b_size, device)[:, None]
        a_sp = _broadcast_vec(alpha_disp, 1.0, b_size, device).clamp_min(0.0)[:, None]
        alpha_k = 0.05 + 0.94 * torch.sigmoid(a_mu + a_sp * ra_t)

        if frozen_internal:
            lr_k = torch.zeros((b_size, g_cnt), dtype=torch.float32, device=device)
        else:
            l_mu = _broadcast_vec(lr_int_mu_logit, -1.5, b_size, device)[:, None]
            l_sp = _broadcast_vec(lr_int_disp, 0.8, b_size, device).clamp_min(0.0)[:, None]
            lr_k = 1.5 * torch.sigmoid(l_mu + l_sp * rl_t)

        if no_fatigue:
            fat_k = torch.zeros((b_size, g_cnt), dtype=torch.float32, device=device)
        else:
            f_mu = _broadcast_vec(eta_fat_mu_logit, -1.5, b_size, device)[:, None]
            f_sp = _broadcast_vec(eta_fat_disp, 0.8, b_size, device).clamp_min(0.0)[:, None]
            fat_k = 3.0 * torch.sigmoid(f_mu + f_sp * rf_t)

    # 15% deterministic Fibonacci background + 85% largest-remainder Gaussian mixture
    n_bg = max(1, int(round(0.15 * num_neurons)))
    n_fg = num_neurons - n_bg
    idx_bg = torch.arange(n_bg, dtype=torch.float32, device=device)
    bg_z = (0.02 + 0.96 * ((idx_bg + 0.5) / float(n_bg))).unsqueeze(0).expand(b_size, n_bg)
    bg_c = torch.remainder((idx_bg + 0.5) * PHI_GOLD, 1.0).unsqueeze(0).expand(b_size, n_bg)

    if n_fg > 0:
        w_mix = torch.softmax(mix_log, dim=-1)
        exact = w_mix * float(n_fg)
        quotas = torch.floor(exact).to(torch.long)
        rem = exact - quotas.to(torch.float32)
        deficit = n_fg - quotas.sum(dim=-1)
        order_rem = torch.argsort(rem, dim=-1, descending=True)
        rank_rem = torch.argsort(order_rem, dim=-1)
        quotas = quotas + (rank_rem < deficit[:, None]).long()

        ends = torch.cumsum(quotas, dim=-1)
        starts = ends - quotas
        slots = torch.arange(n_fg, dtype=torch.long, device=device)[None, :, None]
        slot_mask = (slots >= starts[:, None, :]) & (slots < ends[:, None, :])
        g_of_m = torch.argmax(slot_mask.long(), dim=-1)
        q_of_m = torch.gather(quotas, 1, g_of_m).clamp_min(1)
        k_of_m = slots[:, :, 0] - torch.gather(starts, 1, g_of_m)

        u_k = (k_of_m.to(torch.float32) + 0.5) / q_of_m.to(torch.float32)
        theta_k = 2.0 * math.pi * ((k_of_m.to(torch.float32) + 0.5) * PHI_GOLD + 0.137 * g_of_m.to(torch.float32))
        sig_m = torch.gather(sig_k, 1, g_of_m)
        rad_k = sig_m * torch.sqrt(-2.0 * torch.log(torch.clamp(1.0 - 0.98 * u_k, min=1e-6)))
        mu_z_m = torch.gather(mu_z, 1, g_of_m)
        mu_c_m = torch.gather(mu_c, 1, g_of_m)
        fg_z = torch.clamp(mu_z_m + rad_k * torch.cos(theta_k), 0.02, 0.98)
        fg_c = torch.remainder(mu_c_m + rad_k * torch.sin(theta_k), 1.0)
        z_raw = torch.cat([bg_z, fg_z], dim=1)
        c_raw = torch.cat([bg_c, fg_c], dim=1)
    else:
        z_raw, c_raw = bg_z, bg_c

    z_coords = z_raw[:, perm_idx].contiguous()
    c_coords = c_raw[:, perm_idx].contiguous()

    dist_g = _cylinder_dist(
        z_coords[:, :, None], c_coords[:, :, None], mu_z[:, None, :], mu_c[:, None, :]
    )
    k_ig = torch.exp(-(dist_g * dist_g) / (2.0 * sig_k[:, None, :] * sig_k[:, None, :]))
    pi_ig = k_ig / (k_ig.sum(dim=-1, keepdim=True) + 1e-8)

    alpha_n = (pi_ig * alpha_k[:, None, :]).sum(dim=-1).clamp(0.05, 0.99).contiguous()
    lr_int_n = (pi_ig * lr_k[:, None, :]).sum(dim=-1).clamp(0.0, 1.5).contiguous()
    eta_fat_n = (pi_ig * fat_k[:, None, :]).sum(dim=-1).clamp(0.0, 3.0).contiguous()

    return {
        "coords": torch.stack([z_coords, c_coords], dim=-1).contiguous(),
        "alpha_n": alpha_n,
        "lr_int_n": lr_int_n,
        "eta_fat_n": eta_fat_n,
    }


def init_spatial_local_batch(
    *,
    b_size: int,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    spatial_mode: str,
    birth_seeds: list[int],
    device: torch.device,
    sigma_s: float | torch.Tensor = 0.45,
    sigma_m: float | torch.Tensor = 0.45,
    r_loc: float | torch.Tensor = 0.28,
    drift_z: float | torch.Tensor = 0.0,
    p_conn_uniform: float | torch.Tensor = 0.40,
    gamma_inh: float | torch.Tensor = 0.50,
    init_std_blocks: tuple[float, float, float] | torch.Tensor = (1.5, 1.0, 0.3),
    init_std_b: float | torch.Tensor = 0.3,
    w_delta_std: float | torch.Tensor = 0.3,
    lr_mi: float | torch.Tensor = 0.5,
    c_0: float | torch.Tensor = 0.2,
    lambda_th: float | torch.Tensor = 0.02,
    gamma: float | torch.Tensor = 0.65,
    v_lr: float | torch.Tensor = 0.15,
    rho_0: float | torch.Tensor = 0.002,
    temp: float | torch.Tensor = 0.12,
    w_cap: float | torch.Tensor = DEFAULT_W_CAP,
    k_inner: int = 2,
    frozen_internal: bool = False,
    no_fatigue: bool = False,
    compact_only: bool = False,
    field_kwargs: dict[str, Any] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Construct `(state_bufs, param_bufs)` using unique birth-seed GPU gather + coalesced layout."""
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")
    if port_dim <= 0 or port_dim > MAX_P:
        raise ValueError(f"port_dim={port_dim} must be in [1, {MAX_P}]")
    if num_neurons <= 0 or num_neurons > MAX_N:
        raise ValueError(f"num_neurons={num_neurons} must be in [1, {MAX_N}]")
    if action_dim <= 0 or action_dim > MAX_A:
        raise ValueError(f"action_dim={action_dim} must be in [1, {MAX_A}]")
    if k_inner < 1:
        raise ValueError(f"k_inner={k_inner} must be >= 1")

    fkw = dict(field_kwargs or {})
    fields = build_spatial_fields(
        b_size=b_size,
        num_neurons=num_neurons,
        spatial_mode=spatial_mode,
        birth_seeds=birth_seeds,
        device=device,
        frozen_internal=frozen_internal,
        no_fatigue=no_fatigue,
        **fkw,
    )
    coords = fields["coords"]
    z_coords = coords[:, :, 0]
    c_coords = coords[:, :, 1]
    alpha_n = fields["alpha_n"]
    lr_int_n = fields["lr_int_n"]
    eta_fat_n = fields["eta_fat_n"]
    if k_inner == 1:
        alpha_sub_n = alpha_n.clone()
    else:
        alpha_sub_n = (1.0 - torch.pow(torch.clamp(1.0 - alpha_n, min=1e-5), 1.0 / float(k_inner))).contiguous()

    v_tot = port_dim + num_neurons + action_dim
    s_sl = slice(0, port_dim)
    i_sl = slice(port_dim, port_dim + num_neurons)
    m_sl = slice(port_dim + num_neurons, v_tot)

    if isinstance(init_std_blocks, torch.Tensor):
        is_blk = init_std_blocks.to(device=device, dtype=torch.float32)
        if is_blk.ndim == 1:
            is_blk = is_blk.unsqueeze(0).expand(b_size, 3)
        is_blk = is_blk.contiguous()
    else:
        is_blk = torch.tensor(init_std_blocks, dtype=torch.float32, device=device).unsqueeze(0).expand(b_size, 3).contiguous()

    # Deduplicate CPU RNG generation across unique birth_seeds -> single H2D copy + GPU gather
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
        ue_l.append(torch.rand((num_neurons,), generator=gen, dtype=torch.float32))
        gw_l.append(torch.randn((v_tot, v_tot), generator=gen, dtype=torch.float32))
        gb_l.append(torch.randn((num_neurons,), generator=gen, dtype=torch.float32))
        gd_l.append(torch.randn((num_neurons,), generator=gen, dtype=torch.float32))

    seed_idx_dev = torch.tensor(seed_idx_list, dtype=torch.long, device=device)
    u_edge = torch.stack(u_l, dim=0).to(device)[seed_idx_dev]
    u_exit = torch.stack(ue_l, dim=0).to(device)[seed_idx_dev]
    g_w = torch.stack(gw_l, dim=0).to(device)[seed_idx_dev]
    g_b = torch.stack(gb_l, dim=0).to(device)[seed_idx_dev]
    g_delta = torch.stack(gd_l, dim=0).to(device)[seed_idx_dev]

    if spatial_mode == "uniform":
        p_u = _broadcast_vec(p_conn_uniform, 0.40, b_size, device).clamp(0.05, 0.95)[:, None, None]
        valid_is_bool = torch.ones((b_size, num_neurons, port_dim), dtype=torch.bool, device=device)
        valid_ii_bool = (u_edge[:, i_sl, i_sl] < p_u)
        exit_bool = torch.ones((b_size, num_neurons), dtype=torch.bool, device=device)
        comp_mask_bool = torch.ones((b_size, num_neurons, num_neurons), dtype=torch.bool, device=device)
        comp_cnt = torch.full((b_size, num_neurons), float(num_neurons), dtype=torch.float32, device=device)
        inv_comp_cnt = (1.0 / comp_cnt).contiguous()
        is_uniform_comp = 1
    else:
        sig_s = _broadcast_vec(sigma_s, 0.45, b_size, device).clamp(0.15, 1.50)
        sig_e = _broadcast_vec(sigma_m, 0.45, b_size, device).clamp(0.15, 1.50)
        rl_v = _broadcast_vec(r_loc, 0.28, b_size, device).clamp(0.08, 0.70)
        dz_v = _broadcast_vec(drift_z, 0.0, b_size, device).clamp(-0.35, 0.35)

        p_is = torch.exp(-(z_coords * z_coords) / (2.0 * sig_s[:, None] * sig_s[:, None]))
        valid_is_bool = u_edge[:, i_sl, s_sl] < p_is[:, :, None]
        has_any_s = valid_is_bool.any(dim=2).any(dim=1)
        if not bool(has_any_s.all()):
            near_s = torch.argmin(z_coords, dim=-1)
            for b_i in range(b_size):
                if not bool(has_any_s[b_i]):
                    valid_is_bool[b_i, int(near_s[b_i].item()), :] = True

        dz_exit = 1.0 - z_coords
        p_exit = torch.exp(-(dz_exit * dz_exit) / (2.0 * sig_e[:, None] * sig_e[:, None]))
        exit_bool = u_exit < p_exit
        n_floor = max(4, num_neurons // 8)
        top_exit = torch.topk(z_coords, k=n_floor, dim=-1, largest=True).indices
        exit_bool.scatter_(1, top_exit, True)

        dist_drift = _cylinder_dist(
            z_coords[:, :, None], c_coords[:, :, None],
            z_coords[:, None, :], c_coords[:, None, :],
            drift_z=dz_v[:, None, None],
        )
        p_ii = torch.exp(-(dist_drift * dist_drift) / (2.0 * rl_v[:, None, None] * rl_v[:, None, None]))
        valid_ii_bool = u_edge[:, i_sl, i_sl] < p_ii

        dist_iso = _cylinder_dist(
            z_coords[:, :, None], c_coords[:, :, None],
            z_coords[:, None, :], c_coords[:, None, :],
        )
        eye_bool = torch.eye(num_neurons, dtype=torch.bool, device=device)[None, :, :]
        comp_mask_bool = (dist_iso <= rl_v[:, None, None]) | eye_bool
        comp_cnt = comp_mask_bool.sum(dim=-1).to(torch.float32).clamp_min(1.0)
        inv_comp_cnt = (1.0 / comp_cnt).contiguous()
        is_uniform_comp = 0

    exit_f = exit_bool.to(torch.float32)
    valid_is_f = valid_is_bool.to(torch.float32)
    valid_ii_f = valid_ii_bool.to(torch.float32)
    valid_im_f = exit_f[:, :, None].expand(b_size, num_neurons, action_dim)

    deg_is = valid_is_f.sum(dim=-1).clamp_min(1.0)
    deg_ii = valid_ii_f.sum(dim=-1).clamp_min(1.0)
    deg_im = torch.where(exit_bool, float(action_dim), 1.0)
    deg_mi = exit_f.sum(dim=-1).clamp_min(1.0)

    inv_d_is = ((1.0 / deg_is) * (valid_is_bool.any(dim=-1).to(torch.float32))).contiguous()
    inv_d_ii = ((1.0 / deg_ii) * (valid_ii_bool.any(dim=-1).to(torch.float32))).contiguous()
    inv_d_im = ((1.0 / deg_im) * exit_f).contiguous()
    inv_d_mi = (1.0 / deg_mi).contiguous()

    # Coalesced (B, V, N) incoming weight init layout: W_init_T[:, col, i] = W_init[:, P + i, col]
    w_init_is = (g_w[:, i_sl, s_sl] * valid_is_f * is_blk[:, 0:1, None]) * torch.rsqrt(deg_is)[:, :, None]
    w_init_ii = (g_w[:, i_sl, i_sl] * valid_ii_f * is_blk[:, 1:2, None]) * torch.rsqrt(deg_ii)[:, :, None]
    w_init_im = (g_w[:, i_sl, m_sl] * valid_im_f * is_blk[:, 2:3, None]) * torch.rsqrt(deg_im)[:, :, None]
    w_init_row_i = torch.cat([w_init_is, w_init_ii, w_init_im], dim=2)  # (B, N, V)
    w_init_T = w_init_row_i.transpose(1, 2).contiguous()  # (B, V, N)

    valid_is_u32 = pack_u32_masks(valid_is_bool, 2)
    valid_ii_u32 = pack_u32_masks(valid_ii_bool, 4)
    comp_u32 = pack_u32_masks(comp_mask_bool, 4)
    exit_flag = exit_bool.to(torch.int32).contiguous()

    lr_mi_v = _broadcast_vec(lr_mi, 0.5, b_size, device).contiguous()
    is_b_v = _broadcast_vec(init_std_b, 0.3, b_size, device)
    w_d_std_v = _broadcast_vec(w_delta_std, 0.3, b_size, device)

    param_bufs: dict[str, Any] = {
        "W_init_T": w_init_T,
        "valid_is_u32": valid_is_u32,
        "valid_ii_u32": valid_ii_u32,
        "comp_u32": comp_u32,
        "inv_comp_cnt": inv_comp_cnt,
        "is_uniform_comp": int(is_uniform_comp),
        "exit_flag": exit_flag,
        "inv_d_is": inv_d_is,
        "inv_d_ii": inv_d_ii,
        "inv_d_im": inv_d_im,
        "inv_d_mi": inv_d_mi,
        "lr_mi_arr": lr_mi_v,
        "coords": coords,
        "b_init": (g_b * is_b_v[:, None]).contiguous(),
        "w_delta": (g_delta * w_d_std_v[:, None]).contiguous(),
        "alpha_n": alpha_n,
        "alpha_sub_n": alpha_sub_n,
        "lr_int_n": lr_int_n,
        "eta_fat_n": eta_fat_n,
        "gamma_inh": _broadcast_vec(gamma_inh, 0.5, b_size, device).contiguous(),
        "lambda_th": _broadcast_vec(lambda_th, 0.02, b_size, device).contiguous(),
        "c_0": _broadcast_vec(c_0, 0.2, b_size, device).contiguous(),
        "gamma": _broadcast_vec(gamma, 0.65, b_size, device).contiguous(),
        "v_lr": _broadcast_vec(v_lr, 0.15, b_size, device).contiguous(),
        "rho_0": _broadcast_vec(rho_0, 0.002, b_size, device).contiguous(),
        "temp": _broadcast_vec(temp, 0.12, b_size, device).clamp_min(1e-3).contiguous(),
        "w_cap": _broadcast_vec(w_cap, DEFAULT_W_CAP, b_size, device).contiguous(),
    }

    state_bufs: dict[str, torch.Tensor] = {
        "h": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "prev_h": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "theta": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "e_post": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "prev_a": torch.zeros((b_size, action_dim), dtype=torch.float32, device=device),
        "prev_q": torch.zeros((b_size, action_dim), dtype=torch.float32, device=device),
        "prev_delta": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "v_0": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "prev_reward": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "W_d_T": torch.zeros((b_size, v_tot, num_neurons), dtype=torch.float32, device=device),
        "E_T": torch.zeros((b_size, v_tot, num_neurons), dtype=torch.float32, device=device),
        "W_d_mi": torch.zeros((b_size, action_dim, num_neurons), dtype=torch.float32, device=device),
    }

    if not compact_only:
        valid = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
        valid[:, i_sl, s_sl] = valid_is_f
        valid[:, i_sl, i_sl] = valid_ii_f
        valid[:, i_sl, m_sl] = valid_im_f
        valid[:, m_sl, i_sl] = exit_f[:, None, :]

        exp_deg = torch.ones((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
        exp_deg[:, i_sl, s_sl] = deg_is[:, :, None]
        exp_deg[:, i_sl, i_sl] = deg_ii[:, :, None]
        exp_deg[:, i_sl, m_sl] = deg_im[:, :, None]
        exp_deg[:, m_sl, i_sl] = deg_mi[:, None, None]
        inv_d = ((1.0 / exp_deg) * valid).contiguous()

        w_init = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
        w_init[:, i_sl, :] = w_init_row_i

        lr_mat = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
        lr_mat[:, i_sl, s_sl] = lr_int_n[:, :, None]
        lr_mat[:, i_sl, i_sl] = lr_int_n[:, :, None]
        lr_mat[:, i_sl, m_sl] = lr_int_n[:, :, None]
        lr_mat[:, m_sl, i_sl] = lr_mi_v[:, None, None]
        lr_mat = (lr_mat * valid).contiguous()

        comp_w = (comp_mask_bool.to(torch.float32) * inv_comp_cnt[:, :, None]).contiguous()

        param_bufs.update({
            "W_init": w_init.contiguous(),
            "valid": valid.contiguous(),
            "inv_d": inv_d,
            "lr_mat": lr_mat,
            "comp_w": comp_w,
        })
        state_bufs.update({
            "W_d": torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device),
            "E": torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device),
        })

    return state_bufs, param_bufs


def permute_spatial_state_and_params(
    state_bufs: dict[str, torch.Tensor],
    param_bufs: dict[str, Any],
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Permute sensory (S) and motor (M) graph indices identically across all layouts."""
    dev = param_bufs["W_init_T"].device
    pp_dev = port_perm.to(dev)
    ap_dev = action_perm.to(dev)
    v_tot = port_dim + num_neurons + action_dim
    v_perm = torch.arange(v_tot, dtype=torch.long, device=dev)
    v_perm[:port_dim] = pp_dev
    v_perm[port_dim + num_neurons : port_dim + num_neurons + action_dim] = port_dim + num_neurons + ap_dev

    def _pmat(t: torch.Tensor) -> torch.Tensor:
        return t[:, v_perm][:, :, v_perm].contiguous()

    vis_bool = unpack_u32_masks(param_bufs["valid_is_u32"], port_dim)
    vis_p_u32 = pack_u32_masks(vis_bool[:, :, pp_dev], 2)

    new_state: dict[str, torch.Tensor] = {
        "h": state_bufs["h"].clone(),
        "prev_h": state_bufs["prev_h"].clone(),
        "theta": state_bufs["theta"].clone(),
        "e_post": state_bufs["e_post"].clone(),
        "prev_a": state_bufs["prev_a"][:, ap_dev].contiguous(),
        "prev_q": state_bufs["prev_q"][:, ap_dev].contiguous(),
        "prev_delta": state_bufs["prev_delta"].clone(),
        "v_0": state_bufs["v_0"].clone(),
        "prev_reward": state_bufs["prev_reward"].clone(),
        "reward_sum": state_bufs["reward_sum"].clone(),
        "W_d_T": state_bufs["W_d_T"][:, v_perm, :].contiguous(),
        "E_T": state_bufs["E_T"][:, v_perm, :].contiguous(),
        "W_d_mi": state_bufs["W_d_mi"][:, ap_dev, :].contiguous(),
    }
    if "W_d" in state_bufs:
        new_state["W_d"] = _pmat(state_bufs["W_d"])
        new_state["E"] = _pmat(state_bufs["E"])

    new_param: dict[str, Any] = {
        **param_bufs,
        "W_init_T": param_bufs["W_init_T"][:, v_perm, :].contiguous(),
        "valid_is_u32": vis_p_u32,
        "valid_ii_u32": param_bufs["valid_ii_u32"].clone(),
        "comp_u32": param_bufs["comp_u32"].clone(),
        "inv_comp_cnt": param_bufs["inv_comp_cnt"].clone(),
        "exit_flag": param_bufs["exit_flag"].clone(),
        "coords": param_bufs["coords"].clone(),
        "b_init": param_bufs["b_init"].clone(),
        "w_delta": param_bufs["w_delta"].clone(),
    }
    if "W_init" in param_bufs:
        new_param["W_init"] = _pmat(param_bufs["W_init"])
        new_param["valid"] = _pmat(param_bufs["valid"])
        new_param["inv_d"] = _pmat(param_bufs["inv_d"])
        new_param["lr_mat"] = _pmat(param_bufs["lr_mat"])
        new_param["comp_w"] = param_bufs["comp_w"].clone()
    return new_state, new_param


def step_spatial_local_pytorch(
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
    x_t: torch.Tensor,
    prev_reward: torch.Tensor,
    gumbel_noise: torch.Tensor | None,
    lesion_mask: torch.Tensor | None,
    state_bufs: dict[str, torch.Tensor],
    param_bufs: dict[str, Any],
    out_bufs: dict[str, torch.Tensor],
) -> None:
    """Exact pure-FP32 PyTorch reference for single-step verification."""
    if not deterministic and gumbel_noise is None:
        raise ValueError("gumbel_noise must be provided when deterministic=False")

    s_sl = slice(0, port_dim)
    i_sl = slice(port_dim, port_dim + num_neurons)
    m_sl = slice(port_dim + num_neurons, port_dim + num_neurons + action_dim)

    w_init = param_bufs["W_init"]
    valid = param_bufs["valid"]
    inv_d = param_bufs["inv_d"]
    lr_mat = param_bufs["lr_mat"]
    comp_w = param_bufs["comp_w"]
    alpha_n = param_bufs["alpha_n"]
    alpha_sub_n = param_bufs["alpha_sub_n"]
    lr_int_n = param_bufs["lr_int_n"]
    eta_fat_n = param_bufs["eta_fat_n"]
    gamma_inh = param_bufs["gamma_inh"][:, None]
    lambda_th = param_bufs["lambda_th"][:, None]
    c_0 = param_bufs["c_0"]
    w_cap = param_bufs["w_cap"]

    h = state_bufs["h"]
    prev_h = state_bufs["prev_h"]
    theta = state_bufs["theta"]
    e_post = state_bufs["e_post"]
    prev_a = state_bufs["prev_a"]
    prev_q = state_bufs["prev_q"]
    prev_delta = state_bufs["prev_delta"]
    v_0 = state_bufs["v_0"]
    w_d = state_bufs["W_d"]
    e_mat = state_bufs["E"]

    lm = torch.ones_like(h) if lesion_mask is None else lesion_mask
    d_fb = torch.tanh(prev_delta)[:, None] if use_delta_fb else torch.zeros((b_size, 1), dtype=torch.float32, device=h.device)
    w_eff = w_init + w_d * inv_d

    s_sum = _sorted_sum_last(w_eff[:, i_sl, s_sl] * x_t[:, None, :])
    m_sum = _sorted_sum_last(w_eff[:, i_sl, m_sl] * prev_a[:, None, :])
    static_drive = param_bufs["w_delta"] * d_fb + param_bufs["b_init"]

    h_work = h.clone()
    h_sub_last = prev_h.clone()
    for _ in range(k_inner):
        h_sub_last = h_work.clone()
        i_sum = (w_eff[:, i_sl, i_sl] * h_sub_last[:, None, :]).sum(dim=-1)
        u = ((s_sum + i_sum) + m_sum) + static_drive
        u_bar = (comp_w * u[:, None, :]).sum(dim=-1)
        u_net = u - gamma_inh * u_bar - theta
        act = torch.clamp_min(torch.tanh(u_net), 0.0)
        h_work = ((1.0 - alpha_sub_n) * h_work + alpha_sub_n * act) * lm

    h_new = h_work
    h.copy_(h_new)

    if t_step > 0 and plastic:
        q_cur = (w_eff[:, m_sl, i_sl] * h_new[:, None, :]).sum(dim=-1)
        sc_cur = q_cur / param_bufs["temp"][:, None]
        max_sc = sc_cur.max(dim=-1, keepdim=True).values
        ex_cur = torch.exp(sc_cur - max_sc)
        pi_cur = ex_cur / _sorted_sum_last(ex_cur)[:, None]
        v_cur = _sorted_sum_last(pi_cur * q_cur) + v_0
        q_pa = _sorted_sum_last(prev_a * prev_q) + v_0

        delta = torch.clamp(prev_reward + param_bufs["gamma"] * v_cur - q_pa, -3.0, 3.0)
        keep_w = 1.0 - torch.clamp(param_bufs["rho_0"] * torch.abs(torch.tanh(delta)), max=0.99)
        v_0.copy_(torch.clamp(v_0 + param_bufs["v_lr"] * delta, -3.0, 3.0))

        theta_upd = torch.clamp((1.0 - lambda_th) * theta - (eta_fat_n * delta[:, None]) * prev_h, 0.0, 6.0) * lm
        theta.copy_(theta_upd)

        td_mod = c_0 + torch.tanh(delta)
        step_i = lr_int_n * td_mod[:, None]
        keep_inst_i = 1.0 / (1.0 + 0.25 * torch.abs(step_i) * e_post)
        keep_comb_i = (keep_w[:, None] * keep_inst_i)[:, :, None]
        drive_coef_i = (keep_inst_i * step_i)[:, :, None]
        cap_b2 = w_cap[:, None, None]

        wd_int_upd = torch.clamp(keep_comb_i * w_d[:, i_sl, :] + drive_coef_i * e_mat[:, i_sl, :], -cap_b2, cap_b2)
        wd_mi_upd = torch.clamp(
            keep_w[:, None, None] * w_d[:, m_sl, i_sl]
            + lr_mat[:, m_sl, i_sl] * (delta[:, None, None] * prev_a[:, :, None] * prev_h[:, None, :]),
            -cap_b2,
            cap_b2,
        )
        wd_new = w_d.clone()
        wd_new[:, i_sl, :] = torch.where(valid[:, i_sl, :] > 0.0, wd_int_upd, w_d[:, i_sl, :])
        wd_new[:, m_sl, i_sl] = torch.where(valid[:, m_sl, i_sl] > 0.0, wd_mi_upd, w_d[:, m_sl, i_sl])
        w_d.copy_(wd_new)
    else:
        delta = torch.zeros_like(v_0)

    w_eff_after = w_init + w_d * inv_d
    q_after = (w_eff_after[:, m_sl, i_sl] * h_new[:, None, :]).sum(dim=-1)
    out_bufs["logits"].copy_(q_after)

    scaled = q_after / param_bufs["temp"][:, None]
    max_s = scaled.max(dim=-1, keepdim=True).values
    exp_vals = torch.exp(scaled - max_s)
    sum_exp = _sorted_sum_last(exp_vals)
    pi_after = exp_vals / sum_exp[:, None]
    log_z = max_s + torch.log(sum_exp)[:, None]

    v_after = _sorted_sum_last(pi_after * q_after) + v_0
    scores = scaled if deterministic else ((scaled - log_z) + gumbel_noise)
    action = torch.argmax(scores, dim=-1).to(torch.int64)
    out_bufs["action"].copy_(action)
    out_bufs["value"].copy_(v_after)

    a_new = torch.zeros((b_size, action_dim), dtype=torch.float32, device=h.device)
    a_new.scatter_(1, action[:, None], 1.0)

    keep_tr = (1.0 - alpha_n) if use_trace else torch.zeros_like(alpha_n)
    e_post.copy_((keep_tr * e_post + alpha_n * h_new) * lm)

    keep_tr_m = keep_tr[:, :, None]
    alpha_m = alpha_n[:, :, None]
    e_is = keep_tr_m * e_mat[:, i_sl, s_sl] + alpha_m * (h_new[:, :, None] * x_t[:, None, :])
    e_ii = keep_tr_m * e_mat[:, i_sl, i_sl] + alpha_m * (h_new[:, :, None] * h_sub_last[:, None, :])
    e_im = keep_tr_m * e_mat[:, i_sl, m_sl] + alpha_m * (h_new[:, :, None] * prev_a[:, None, :])

    e_new = e_mat.clone()
    e_new[:, i_sl, s_sl] = e_is * valid[:, i_sl, s_sl]
    e_new[:, i_sl, i_sl] = e_ii * valid[:, i_sl, i_sl]
    e_new[:, i_sl, m_sl] = e_im * valid[:, i_sl, m_sl]
    e_mat.copy_(e_new)

    prev_h.copy_(h_new)
    prev_a.copy_(a_new)
    prev_q.copy_(q_after)
    prev_delta.copy_(delta)


_SPATIAL_STEP_KERNEL_SRC = r"""
#define MAX_P 64
#define MAX_N 128
#define MAX_A 8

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

extern "C" __global__ void spatial_local_step_fused_kernel(
    int B,
    int P,
    int N,
    int A,
    int V,
    int t_step,
    int k_inner,
    int plastic,
    int use_trace,
    int use_delta_fb,
    int deterministic,
    int has_gumbel,
    int has_lesion,
    const float* __restrict__ x_t,
    const float* __restrict__ prev_reward,
    const float* __restrict__ gumbel_noise,
    const float* __restrict__ lesion_mask,
    float* __restrict__ h,
    float* __restrict__ prev_h,
    float* __restrict__ theta,
    float* __restrict__ e_post,
    float* __restrict__ prev_a,
    float* __restrict__ prev_q,
    float* __restrict__ prev_delta,
    float* __restrict__ v_0,
    const float* __restrict__ W_init,
    float* __restrict__ W_d,
    float* __restrict__ E,
    const float* __restrict__ valid,
    const float* __restrict__ inv_d,
    const float* __restrict__ lr_mat,
    const float* __restrict__ comp_w,
    const float* __restrict__ b_init,
    const float* __restrict__ w_delta,
    const float* __restrict__ alpha_n,
    const float* __restrict__ alpha_sub_n,
    const float* __restrict__ lr_int_n,
    const float* __restrict__ eta_fat_n,
    const float* __restrict__ gamma_inh_arr,
    const float* __restrict__ lambda_th_arr,
    const float* __restrict__ c_0_arr,
    const float* __restrict__ gamma_arr,
    const float* __restrict__ v_lr_arr,
    const float* __restrict__ rho_0_arr,
    const float* __restrict__ temp_arr,
    const float* __restrict__ w_cap_arr,
    long long* __restrict__ out_action,
    float* __restrict__ out_logits,
    float* __restrict__ out_value
) {
    int b = (int)blockIdx.x;
    if (b >= B) {
        return;
    }
    int tid = (int)threadIdx.x;

    __shared__ float sh_x[MAX_P];
    __shared__ float sm_pa[MAX_A];
    __shared__ float sm_pq[MAX_A];
    __shared__ float sh_h[MAX_N];
    __shared__ float sm_hsub[MAX_N];
    __shared__ float sm_ph_old[MAX_N];
    __shared__ float sh_u[MAX_N];
    __shared__ float sh_theta[MAX_N];
    __shared__ float sh_s_sum[MAX_N];
    __shared__ float sh_m_sum[MAX_N];
    __shared__ float sh_static[MAX_N];
    __shared__ float sh_q[MAX_A];
    __shared__ float sh_sc[MAX_A];
    __shared__ float sh_a_new[MAX_A];
    __shared__ float sh_delta;
    __shared__ float sh_td_mod;
    __shared__ float sh_keep_w;
    __shared__ float sh_v0_cur;

    if (tid < P) {
        sh_x[tid] = x_t[b * P + tid];
    }
    if (tid < A) {
        sm_pa[tid] = prev_a[b * A + tid];
        sm_pq[tid] = prev_q[b * A + tid];
    }
    for (int i = tid; i < N; i += blockDim.x) {
        sh_h[i] = h[b * N + i];
        sm_ph_old[i] = prev_h[b * N + i];
        sh_theta[i] = theta[b * N + i];
    }
    __syncthreads();

    const float* W_init_b = W_init + (size_t)b * (size_t)V * (size_t)V;
    float* W_d_b = W_d + (size_t)b * (size_t)V * (size_t)V;
    float* E_mat_cur = E + (size_t)b * (size_t)V * (size_t)V;
    const float* valid_b = valid + (size_t)b * (size_t)V * (size_t)V;
    const float* inv_d_b = inv_d + (size_t)b * (size_t)V * (size_t)V;
    const float* lr_mat_b = lr_mat + (size_t)b * (size_t)V * (size_t)V;
    const float* comp_w_b = comp_w + (size_t)b * (size_t)N * (size_t)N;

    float gamma_inh_b = gamma_inh_arr[b];
    float lambda_th_b = lambda_th_arr[b];
    float c0_b = c_0_arr[b];
    float gamma_b = gamma_arr[b];
    float v_lr_b = v_lr_arr[b];
    float rho0_b = rho_0_arr[b];
    float temp_b = temp_arr[b];
    float w_cap_b = w_cap_arr[b];
    float d_fb_b = (use_delta_fb) ? tanhf(prev_delta[b]) : 0.0f;

    for (int i = tid; i < N; i += blockDim.x) {
        int row = P + i;
        float vals_s[MAX_P];
        for (int s = 0; s < P; ++s) {
            int idx = row * V + s;
            float we = W_init_b[idx] + W_d_b[idx] * inv_d_b[idx];
            vals_s[s] = we * sh_x[s];
        }
        sh_s_sum[i] = sorted_sum(vals_s, P);

        float vals_m[MAX_A];
        for (int m = 0; m < A; ++m) {
            int idx = row * V + (P + N + m);
            float we = W_init_b[idx] + W_d_b[idx] * inv_d_b[idx];
            vals_m[m] = we * sm_pa[m];
        }
        sh_m_sum[i] = sorted_sum(vals_m, A);
        sh_static[i] = w_delta[b * N + i] * d_fb_b + b_init[b * N + i];
    }

    for (int sub = 0; sub < k_inner; ++sub) {
        for (int i = tid; i < N; i += blockDim.x) {
            sm_hsub[i] = sh_h[i];
        }
        __syncthreads();

        for (int i = tid; i < N; i += blockDim.x) {
            int row = P + i;
            float i_sum = 0.0f;
            for (int j = 0; j < N; ++j) {
                int idx = row * V + (P + j);
                float we = W_init_b[idx] + W_d_b[idx] * inv_d_b[idx];
                i_sum += we * sm_hsub[j];
            }
            sh_u[i] = ((sh_s_sum[i] + i_sum) + sh_m_sum[i]) + sh_static[i];
        }
        __syncthreads();

        for (int i = tid; i < N; i += blockDim.x) {
            float u_bar = 0.0f;
            const float* cw_row = comp_w_b + i * N;
            for (int j = 0; j < N; ++j) {
                u_bar += cw_row[j] * sh_u[j];
            }
            float u_net = sh_u[i] - gamma_inh_b * u_bar - sh_theta[i];
            float act = fmaxf(0.0f, tanhf(u_net));
            float lm = (has_lesion) ? lesion_mask[b * N + i] : 1.0f;
            float a_sub = alpha_sub_n[b * N + i];
            sh_h[i] = ((1.0f - a_sub) * sh_h[i] + a_sub * act) * lm;
        }
        __syncthreads();
    }

    for (int i = tid; i < N; i += blockDim.x) {
        h[b * N + i] = sh_h[i];
    }

    if (t_step > 0 && plastic && tid < A) {
        int m_row = P + N + tid;
        float acc = 0.0f;
        for (int i = 0; i < N; ++i) {
            int idx = m_row * V + (P + i);
            acc += (W_init_b[idx] + W_d_b[idx] * inv_d_b[idx]) * sh_h[i];
        }
        sh_q[tid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float v0_cur = v_0[b];
        float delta = 0.0f;
        float keep_w = 1.0f;
        float td_mod = 0.0f;
        if (t_step > 0 && plastic) {
            float sc_cur[MAX_A];
            for (int m = 0; m < A; ++m) {
                sc_cur[m] = sh_q[m] / temp_b;
            }
            float max_s = sc_cur[0];
            for (int m = 1; m < A; ++m) {
                if (sc_cur[m] > max_s) {
                    max_s = sc_cur[m];
                }
            }
            float ex_vals[MAX_A];
            float ex_sort[MAX_A];
            for (int m = 0; m < A; ++m) {
                float ev = expf(sc_cur[m] - max_s);
                ex_vals[m] = ev;
                ex_sort[m] = ev;
            }
            float sum_ex = sorted_sum(ex_sort, A);
            float pq_sort[MAX_A];
            float qpa_sort[MAX_A];
            for (int m = 0; m < A; ++m) {
                float pm = ex_vals[m] / sum_ex;
                pq_sort[m] = pm * sh_q[m];
                qpa_sort[m] = sm_pa[m] * sm_pq[m];
            }
            float v_cur = sorted_sum(pq_sort, A) + v0_cur;
            float q_pa = sorted_sum(qpa_sort, A) + v0_cur;

            delta = clip_f(prev_reward[b] + gamma_b * v_cur - q_pa, -3.0f, 3.0f);
            float d_tanh = tanhf(delta);
            keep_w = 1.0f - fminf(0.99f, rho0_b * fabsf(d_tanh));
            td_mod = c0_b + d_tanh;
            v0_cur = clip_f(v0_cur + v_lr_b * delta, -3.0f, 3.0f);
            v_0[b] = v0_cur;
        }
        sh_delta = delta;
        sh_keep_w = keep_w;
        sh_td_mod = td_mod;
        sh_v0_cur = v0_cur;
    }
    __syncthreads();

    if (t_step > 0 && plastic) {
        float delta = sh_delta;
        float keep_w = sh_keep_w;
        float td_mod = sh_td_mod;
        for (int i = tid; i < N; i += blockDim.x) {
            float lm = (has_lesion) ? lesion_mask[b * N + i] : 1.0f;
            float ph_old_i = sm_ph_old[i];
            int idx_n = b * N + i;
            float th_upd = clip_f((1.0f - lambda_th_b) * sh_theta[i] - (eta_fat_n[idx_n] * delta) * ph_old_i, 0.0f, 6.0f) * lm;
            theta[idx_n] = th_upd;

            float step_i = lr_int_n[idx_n] * td_mod;
            float keep_inst = 1.0f / (1.0f + 0.25f * fabsf(step_i) * e_post[idx_n]);
            float keep_comb = keep_w * keep_inst;
            float drive_coef = keep_inst * step_i;

            int row = P + i;
            for (int s = 0; s < P; ++s) {
                int idx = row * V + s;
                if (valid_b[idx] > 0.0f) {
                    W_d_b[idx] = clip_f(keep_comb * W_d_b[idx] + drive_coef * E_mat_cur[idx], -w_cap_b, w_cap_b);
                }
            }
            for (int j = 0; j < N; ++j) {
                int idx = row * V + (P + j);
                if (valid_b[idx] > 0.0f) {
                    W_d_b[idx] = clip_f(keep_comb * W_d_b[idx] + drive_coef * E_mat_cur[idx], -w_cap_b, w_cap_b);
                }
            }
            for (int m = 0; m < A; ++m) {
                int idx = row * V + (P + N + m);
                if (valid_b[idx] > 0.0f) {
                    W_d_b[idx] = clip_f(keep_comb * W_d_b[idx] + drive_coef * E_mat_cur[idx], -w_cap_b, w_cap_b);
                }
            }
            for (int m = 0; m < A; ++m) {
                int idx_mi = (P + N + m) * V + (P + i);
                if (valid_b[idx_mi] > 0.0f) {
                    float g_mi = delta * sm_pa[m] * ph_old_i;
                    W_d_b[idx_mi] = clip_f(keep_w * W_d_b[idx_mi] + lr_mat_b[idx_mi] * g_mi, -w_cap_b, w_cap_b);
                }
            }
        }
    }
    __syncthreads();

    if (tid < A) {
        int m_row = P + N + tid;
        float acc = 0.0f;
        for (int i = 0; i < N; ++i) {
            int idx = m_row * V + (P + i);
            acc += (W_init_b[idx] + W_d_b[idx] * inv_d_b[idx]) * sh_h[i];
        }
        out_logits[b * A + tid] = acc;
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
        float ex_vals[MAX_A];
        float ex_sort[MAX_A];
        for (int m = 0; m < A; ++m) {
            float ev = expf(sh_sc[m] - max_s);
            ex_vals[m] = ev;
            ex_sort[m] = ev;
        }
        float sum_ex = sorted_sum(ex_sort, A);
        float log_z = max_s + logf(sum_ex);
        float pq_after[MAX_A];
        for (int m = 0; m < A; ++m) {
            float pm = ex_vals[m] / sum_ex;
            pq_after[m] = pm * sh_q[m];
        }
        float v_after = sorted_sum(pq_after, A) + sh_v0_cur;

        int best_m = 0;
        float best_score = (deterministic || !has_gumbel)
            ? sh_sc[0]
            : ((sh_sc[0] - log_z) + gumbel_noise[b * A + 0]);
        for (int m = 1; m < A; ++m) {
            float sc = (deterministic || !has_gumbel)
                ? sh_sc[m]
                : ((sh_sc[m] - log_z) + gumbel_noise[b * A + m]);
            if (sc > best_score) {
                best_score = sc;
                best_m = m;
            }
        }
        out_action[b] = (long long)best_m;
        out_value[b] = v_after;
        prev_delta[b] = sh_delta;
        for (int m = 0; m < A; ++m) {
            sh_a_new[m] = (m == best_m) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    for (int i = tid; i < N; i += blockDim.x) {
        int idx_n = b * N + i;
        float lm = (has_lesion) ? lesion_mask[idx_n] : 1.0f;
        float a_i = alpha_n[idx_n];
        float keep_i = (use_trace) ? (1.0f - a_i) : 0.0f;
        float h_now_i = sh_h[i];
        e_post[idx_n] = (keep_i * e_post[idx_n] + a_i * h_now_i) * lm;

        int row = P + i;
        for (int s = 0; s < P; ++s) {
            int idx = row * V + s;
            if (valid_b[idx] > 0.0f) {
                E_mat_cur[idx] = keep_i * E_mat_cur[idx] + a_i * (h_now_i * sh_x[s]);
            }
        }
        for (int j = 0; j < N; ++j) {
            int idx = row * V + (P + j);
            if (valid_b[idx] > 0.0f) {
                E_mat_cur[idx] = keep_i * E_mat_cur[idx] + a_i * (h_now_i * sm_hsub[j]);
            }
        }
        for (int m = 0; m < A; ++m) {
            int idx = row * V + (P + N + m);
            if (valid_b[idx] > 0.0f) {
                E_mat_cur[idx] = keep_i * E_mat_cur[idx] + a_i * (h_now_i * sm_pa[m]);
            }
        }
        prev_h[idx_n] = h_now_i;
    }
    if (tid < A) {
        prev_a[b * A + tid] = sh_a_new[tid];
        prev_q[b * A + tid] = sh_q[tid];
    }
}
"""


def _make_rollout_src(p_cap: int, a_cap: int, w_is: int, w_ii: int, blk_t: int) -> str:
    min_blk = 10 if int(blk_t) <= 64 else 5
    return f"""
#define P_CAP {int(p_cap)}
#define A_CAP {int(a_cap)}
#define W_IS {int(w_is)}
#define W_II {int(w_ii)}
#define BLK_T {int(blk_t)}
#define MIN_BLK {int(min_blk)}
#define MAX_N 128
#define MAX_A 8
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

extern "C" __global__ void __launch_bounds__(BLK_T, MIN_BLK) spatial_local_rollout_fused_kernel(
    int B,
    int b_unit,
    int g_mod,
    int P,
    int N,
    int A,
    int V,
    int t_start,
    int t_end,
    int k_inner,
    int plastic,
    int use_trace,
    int use_delta_fb,
    int deterministic,
    int has_gumbel,
    int has_lesion,
    int omit_sensory,
    int zero_h_wait,
    int has_shuffled,
    int is_uniform_comp,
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
    float* __restrict__ theta,
    float* __restrict__ e_post,
    float* __restrict__ prev_a,
    float* __restrict__ prev_q,
    float* __restrict__ prev_delta,
    float* __restrict__ v_0,
    float* __restrict__ prev_reward,
    float* __restrict__ reward_sum,
    const float* __restrict__ W_init_T,
    float* __restrict__ W_d_T,
    float* __restrict__ E_T,
    float* __restrict__ W_d_mi,
    const unsigned int* __restrict__ valid_is_u32,
    const unsigned int* __restrict__ valid_ii_u32,
    const unsigned int* __restrict__ comp_u32,
    const float* __restrict__ inv_comp_cnt,
    const int* __restrict__ exit_flag,
    const float* __restrict__ inv_d_is,
    const float* __restrict__ inv_d_ii,
    const float* __restrict__ inv_d_im,
    const float* __restrict__ inv_d_mi_arr,
    const float* __restrict__ lr_mi_arr,
    const float* __restrict__ b_init,
    const float* __restrict__ w_delta,
    const float* __restrict__ alpha_n,
    const float* __restrict__ alpha_sub_n,
    const float* __restrict__ lr_int_n,
    const float* __restrict__ eta_fat_n,
    const float* __restrict__ gamma_inh_arr,
    const float* __restrict__ lambda_th_arr,
    const float* __restrict__ c_0_arr,
    const float* __restrict__ gamma_arr,
    const float* __restrict__ v_lr_arr,
    const float* __restrict__ rho_0_arr,
    const float* __restrict__ temp_arr,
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
    __shared__ float sh_h[MAX_N];
    __shared__ float sm_hsub[MAX_N];
    __shared__ float sh_u[MAX_N];
    __shared__ float sh_q[A_CAP];
    __shared__ float sh_sc[A_CAP];
    __shared__ float sh_prod[A_CAP * MAX_N];
    __shared__ int sh_tgt;
    __shared__ int sh_rdy;
    __shared__ int sh_phs;
    __shared__ int sh_act_cur;
    __shared__ float sh_delta;
    __shared__ float sh_td_mod;
    __shared__ float sh_keep_w;
    __shared__ float sh_v0_cur;
    __shared__ float sm_last_delta;
    __shared__ float sm_last_r;
    __shared__ float sh_r_sum;
    __shared__ float sh_u_mean;
    __shared__ float sh_logz;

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

    // Per-neuron register-resident state and topology bitmasks
    int active = (tid < N);
    float lm = 1.0f;
    float h_i = 0.0f;
    float ph_old_i = 0.0f;
    float theta_i = 0.0f;
    float epost_i = 0.0f;
    float a_i = 0.5f;
    float a_sub_i = 0.5f;
    float lr_int_i = 0.0f;
    float eta_fat_i = 0.0f;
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
    float wd_mi[A_CAP];

    #pragma unroll
    for (int w = 0; w < W_IS; ++w) {
        vis[w] = 0u;
    }
    #pragma unroll
    for (int w = 0; w < W_II; ++w) {
        vii[w] = 0u;
        cmp[w] = 0u;
    }
    #pragma unroll
    for (int m = 0; m < A_CAP; ++m) {
        wd_mi[m] = 0.0f;
    }

    if (active) {
        int idx_n = b * N + tid;
        if (has_lesion) {
            lm = lesion_mask[idx_n];
        }
        h_i = h[idx_n];
        ph_old_i = prev_h[idx_n];
        theta_i = theta[idx_n];
        epost_i = e_post[idx_n];
        a_i = alpha_n[idx_n];
        a_sub_i = alpha_sub_n[idx_n];
        lr_int_i = lr_int_n[idx_n];
        eta_fat_i = eta_fat_n[idx_n];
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
        #pragma unroll
        for (int m = 0; m < A_CAP; ++m) {
            if (m < A) {
                wd_mi[m] = W_d_mi[(b * A + m) * N + tid];
            }
        }
        sh_h[tid] = h_i;
    }

    const float* W_init_T_b = W_init_T + (size_t)b * (size_t)V * (size_t)N;
    float* W_d_T_b = W_d_T + (size_t)b * (size_t)V * (size_t)N;
    float* E_T_b = E_T + (size_t)b * (size_t)V * (size_t)N;

    float inv_dmi_b = inv_d_mi_arr[b];
    float lr_mi_b = lr_mi_arr[b];
    float gamma_inh_b = gamma_inh_arr[b];
    float lambda_th_b = lambda_th_arr[b];
    float c0_b = c_0_arr[b];
    float gamma_b = gamma_arr[b];
    float v_lr_b = v_lr_arr[b];
    float rho0_b = rho_0_arr[b];
    float temp_b = temp_arr[b];
    float w_cap_b = w_cap_arr[b];

    float act_sum_acc = 0.0f;
    float th_sum_acc = 0.0f;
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
            ph_old_i = 0.0f;
            sh_h[tid] = 0.0f;
        }
        __syncthreads();

        float s_sum = 0.0f;
        float m_sum = 0.0f;
        float static_drv = 0.0f;
        if (active) {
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
                        int idx = s * N + tid;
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
                        int idx = (P + N + m) * N + tid;
                        vals_m[m] = (W_init_T_b[idx] + W_d_T_b[idx] * inv_dim) * sh_pa[m];
                    }
                }
                m_sum = sorted_sum(vals_m, A);
            }
            float d_fb_b = (use_delta_fb) ? tanhf(sm_last_delta) : 0.0f;
            static_drv = w_delta_i * d_fb_b + b_init_i;
        }

        // Step 1: k_inner micro-steps with sparse bitmask I<-I & local subtractive inhibition
        for (int sub = 0; sub < k_inner; ++sub) {
            if (active) {
                sm_hsub[tid] = h_i;
            }
            __syncthreads();

            if (active) {
                float i_sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < W_II; ++w) {
                    unsigned int msk = vii[w];
                    while (msk) {
                        int bit = __ffs((int)msk) - 1;
                        msk &= (msk - 1u);
                        int j = (w << 5) + bit;
                        int idx = (P + j) * N + tid;
                        i_sum += (W_init_T_b[idx] + W_d_T_b[idx] * inv_dii) * sm_hsub[j];
                    }
                }
                sh_u[tid] = ((s_sum + i_sum) + m_sum) + static_drv;
            }
            __syncthreads();

            float u_bar = 0.0f;
            if (is_uniform_comp) {
                if (tid == 0) {
                    float u_acc = 0.0f;
                    for (int j = 0; j < N; ++j) {
                        u_acc += sh_u[j];
                    }
                    sh_u_mean = u_acc * inv_cc;
                }
                __syncthreads();
                u_bar = sh_u_mean;
            } else if (active) {
                float u_acc = 0.0f;
                #pragma unroll
                for (int w = 0; w < W_II; ++w) {
                    unsigned int msk = cmp[w];
                    while (msk) {
                        int bit = __ffs((int)msk) - 1;
                        msk &= (msk - 1u);
                        u_acc += sh_u[(w << 5) + bit];
                    }
                }
                u_bar = u_acc * inv_cc;
            }

            if (active) {
                float u_net = sh_u[tid] - gamma_inh_b * u_bar - theta_i;
                float act = fmaxf(0.0f, tanhf(u_net));
                h_i = ((1.0f - a_sub_i) * h_i + a_sub_i * act) * lm;
                sh_h[tid] = h_i;
            }
            __syncthreads();
        }

        // Step 2a: Pre-update Q_cur (register-resident wd_mi -> ascending sum)
        if (t > 0 && plastic) {
            if (active) {
                #pragma unroll
                for (int m = 0; m < A_CAP; ++m) {
                    if (m < A) {
                        sh_prod[m * N + tid] = (exit_i) ? ((wd_mi[m] * inv_dmi_b) * h_i) : 0.0f;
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
            float keep_w = 1.0f;
            float td_mod = 0.0f;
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
                float d_tanh = tanhf(delta);
                keep_w = 1.0f - fminf(0.99f, rho0_b * fabsf(d_tanh));
                td_mod = c0_b + d_tanh;
                sh_v0_cur = clip_f(sh_v0_cur + v_lr_b * delta, -3.0f, 3.0f);
            }
            sh_delta = delta;
            sh_keep_w = keep_w;
            sh_td_mod = td_mod;
        }
        __syncthreads();

        // Step 3: Signed fatigue + implicit-Euler bounded Instar/anti-Hebb & local M<-I
        if (t > 0 && plastic && active) {
            float delta = sh_delta;
            float keep_w = sh_keep_w;
            float td_mod = sh_td_mod;
            theta_i = clip_f((1.0f - lambda_th_b) * theta_i - (eta_fat_i * delta) * ph_old_i, 0.0f, 6.0f) * lm;

            float step_i = lr_int_i * td_mod;
            float keep_inst = 1.0f / (1.0f + 0.25f * fabsf(step_i) * epost_i);
            float keep_comb = keep_w * keep_inst;
            float drive_coef = keep_inst * step_i;

            if (lr_int_i != 0.0f || keep_comb != 1.0f) {
                #pragma unroll
                for (int w = 0; w < W_IS; ++w) {
                    unsigned int msk = vis[w];
                    while (msk) {
                        int bit = __ffs((int)msk) - 1;
                        msk &= (msk - 1u);
                        int s = (w << 5) + bit;
                        int idx = s * N + tid;
                        W_d_T_b[idx] = clip_f(keep_comb * W_d_T_b[idx] + drive_coef * E_T_b[idx], -w_cap_b, w_cap_b);
                    }
                }
                #pragma unroll
                for (int w = 0; w < W_II; ++w) {
                    unsigned int msk = vii[w];
                    while (msk) {
                        int bit = __ffs((int)msk) - 1;
                        msk &= (msk - 1u);
                        int j = (w << 5) + bit;
                        int idx = (P + j) * N + tid;
                        W_d_T_b[idx] = clip_f(keep_comb * W_d_T_b[idx] + drive_coef * E_T_b[idx], -w_cap_b, w_cap_b);
                    }
                }
                if (exit_i) {
                    #pragma unroll
                    for (int m = 0; m < A_CAP; ++m) {
                        if (m < A) {
                            int idx = (P + N + m) * N + tid;
                            W_d_T_b[idx] = clip_f(keep_comb * W_d_T_b[idx] + drive_coef * E_T_b[idx], -w_cap_b, w_cap_b);
                        }
                    }
                }
            }
            if (exit_i) {
                #pragma unroll
                for (int m = 0; m < A_CAP; ++m) {
                    if (m < A) {
                        float g_mi = delta * sh_pa[m] * ph_old_i;
                        wd_mi[m] = clip_f(keep_w * wd_mi[m] + lr_mi_b * g_mi, -w_cap_b, w_cap_b);
                    }
                }
            }
        }
        __syncthreads();

        // Step 4: Post-update Q_after, action choice & V_after
        if (active) {
            #pragma unroll
            for (int m = 0; m < A_CAP; ++m) {
                if (m < A) {
                    sh_prod[m * N + tid] = (exit_i) ? ((wd_mi[m] * inv_dmi_b) * h_i) : 0.0f;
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
            sh_logz = log_z;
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

        // Step 5: End-of-tick trace update & rotation (only on active sparse edges)
        if (active) {
            float keep_i = (use_trace) ? (1.0f - a_i) : 0.0f;
            epost_i = (keep_i * epost_i + a_i * h_i) * lm;
            if (lr_int_i != 0.0f) {
                #pragma unroll
                for (int w = 0; w < W_IS; ++w) {
                    unsigned int msk = vis[w];
                    while (msk) {
                        int bit = __ffs((int)msk) - 1;
                        msk &= (msk - 1u);
                        int s = (w << 5) + bit;
                        int idx = s * N + tid;
                        E_T_b[idx] = keep_i * E_T_b[idx] + a_i * (h_i * sh_x[s]);
                    }
                }
                #pragma unroll
                for (int w = 0; w < W_II; ++w) {
                    unsigned int msk = vii[w];
                    while (msk) {
                        int bit = __ffs((int)msk) - 1;
                        msk &= (msk - 1u);
                        int j = (w << 5) + bit;
                        int idx = (P + j) * N + tid;
                        E_T_b[idx] = keep_i * E_T_b[idx] + a_i * (h_i * sm_hsub[j]);
                    }
                }
                if (exit_i) {
                    #pragma unroll
                    for (int m = 0; m < A_CAP; ++m) {
                        if (m < A) {
                            int idx = (P + N + m) * N + tid;
                            E_T_b[idx] = keep_i * E_T_b[idx] + a_i * (h_i * sh_pa[m]);
                        }
                    }
                }
            }
            ph_old_i = h_i;
            if (collect_diagnostics) {
                if (fabsf(h_i) > 0.02f) {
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
        prev_h[idx_n] = ph_old_i;
        theta[idx_n] = theta_i;
        e_post[idx_n] = epost_i;
        #pragma unroll
        for (int m = 0; m < A_CAP; ++m) {
            if (m < A) {
                W_d_mi[(b * A + m) * N + tid] = wd_mi[m];
            }
        }
        if (collect_diagnostics) {
            diag_act_sum[idx_n] += act_sum_acc;
            diag_theta_sum[idx_n] += th_sum_acc;
            diag_h_e0[idx_n] += he0_acc;
            diag_h_e1[idx_n] += he1_acc;
        }
    }
}
"""


_SPATIAL_STEP_MODULES: dict[int, tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
_SPATIAL_ROLLOUT_MODULES: dict[tuple[int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}


def _get_spatial_step_fn(device: torch.device) -> tuple[Any, ctypes.c_void_p]:
    backend = get_minimal_nvrtc_backend()
    dev_idx = 0 if device.index is None else int(device.index)
    if dev_idx not in _SPATIAL_STEP_MODULES:
        src = _SPATIAL_STEP_KERNEL_SRC.encode("ascii")
        _SPATIAL_STEP_MODULES[dev_idx] = backend._compile_and_load(
            dev_idx, src, b"spatial_local_step_fused.cu", b"spatial_local_step_fused_kernel"
        )
    return backend, _SPATIAL_STEP_MODULES[dev_idx][1]


def _get_spatial_rollout_fn(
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
    if key not in _SPATIAL_ROLLOUT_MODULES:
        src = _make_rollout_src(p_cap, a_cap, w_is, w_ii, block_threads).encode("ascii")
        unit = f"spatial_local_rollout_p{p_cap}_a{a_cap}_wi{w_ii}_t{block_threads}.cu".encode("ascii")
        _SPATIAL_ROLLOUT_MODULES[key] = backend._compile_and_load(
            dev_idx, src, unit, b"spatial_local_rollout_fused_kernel"
        )
    return backend, _SPATIAL_ROLLOUT_MODULES[key][1], block_threads


def _sync_step_to_compact(
    state_bufs: dict[str, torch.Tensor], param_bufs: dict[str, Any], port_dim: int, num_neurons: int, action_dim: int
) -> None:
    """Copy step-layout W_d/E to compact transposed buffers if needed."""
    if "W_d" in state_bufs:
        i_sl = slice(port_dim, port_dim + num_neurons)
        m_sl = slice(port_dim + num_neurons, port_dim + num_neurons + action_dim)
        state_bufs["W_d_T"].copy_(state_bufs["W_d"][:, i_sl, :].transpose(1, 2).contiguous())
        state_bufs["E_T"].copy_(state_bufs["E"][:, i_sl, :].transpose(1, 2).contiguous())
        state_bufs["W_d_mi"].copy_(state_bufs["W_d"][:, m_sl, i_sl].contiguous())


def _sync_compact_to_step(
    state_bufs: dict[str, torch.Tensor], port_dim: int, num_neurons: int, action_dim: int
) -> None:
    """Copy compact transposed W_d_T/E_T/W_d_mi back to step-layout W_d/E if step buffers exist."""
    if "W_d" in state_bufs:
        i_sl = slice(port_dim, port_dim + num_neurons)
        m_sl = slice(port_dim + num_neurons, port_dim + num_neurons + action_dim)
        state_bufs["W_d"][:, i_sl, :].copy_(state_bufs["W_d_T"].transpose(1, 2))
        state_bufs["E"][:, i_sl, :].copy_(state_bufs["E_T"].transpose(1, 2))
        state_bufs["W_d"][:, m_sl, i_sl].copy_(state_bufs["W_d_mi"])


def spatial_local_nvrtc_step(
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
    x_t: torch.Tensor,
    prev_reward: torch.Tensor,
    gumbel_noise: torch.Tensor | None,
    lesion_mask: torch.Tensor | None,
    state_bufs: dict[str, torch.Tensor],
    param_bufs: dict[str, Any],
    out_bufs: dict[str, torch.Tensor],
) -> None:
    """Single-step NVRTC kernel retained for unit parity checks."""
    if not deterministic and gumbel_noise is None:
        raise ValueError("gumbel_noise must be provided when deterministic=False")
    dev = x_t.device
    v_tot = port_dim + num_neurons + action_dim
    backend, fn = _get_spatial_step_fn(dev)

    def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(0 if t is None else int(t.data_ptr()))

    x_t = x_t.contiguous()
    prev_reward = prev_reward.contiguous()
    if gumbel_noise is not None:
        gumbel_noise = gumbel_noise.contiguous()
    if lesion_mask is not None:
        lesion_mask = lesion_mask.contiguous()

    args = [
        ctypes.c_int(int(b_size)),
        ctypes.c_int(int(port_dim)),
        ctypes.c_int(int(num_neurons)),
        ctypes.c_int(int(action_dim)),
        ctypes.c_int(int(v_tot)),
        ctypes.c_int(int(t_step)),
        ctypes.c_int(int(k_inner)),
        ctypes.c_int(1 if plastic else 0),
        ctypes.c_int(1 if use_trace else 0),
        ctypes.c_int(1 if use_delta_fb else 0),
        ctypes.c_int(1 if deterministic else 0),
        ctypes.c_int(1 if gumbel_noise is not None else 0),
        ctypes.c_int(1 if lesion_mask is not None else 0),
        _ptr(x_t),
        _ptr(prev_reward),
        _ptr(gumbel_noise),
        _ptr(lesion_mask),
        _ptr(state_bufs["h"]),
        _ptr(state_bufs["prev_h"]),
        _ptr(state_bufs["theta"]),
        _ptr(state_bufs["e_post"]),
        _ptr(state_bufs["prev_a"]),
        _ptr(state_bufs["prev_q"]),
        _ptr(state_bufs["prev_delta"]),
        _ptr(state_bufs["v_0"]),
        _ptr(param_bufs["W_init"]),
        _ptr(state_bufs["W_d"]),
        _ptr(state_bufs["E"]),
        _ptr(param_bufs["valid"]),
        _ptr(param_bufs["inv_d"]),
        _ptr(param_bufs["lr_mat"]),
        _ptr(param_bufs["comp_w"]),
        _ptr(param_bufs["b_init"]),
        _ptr(param_bufs["w_delta"]),
        _ptr(param_bufs["alpha_n"]),
        _ptr(param_bufs["alpha_sub_n"]),
        _ptr(param_bufs["lr_int_n"]),
        _ptr(param_bufs["eta_fat_n"]),
        _ptr(param_bufs["gamma_inh"]),
        _ptr(param_bufs["lambda_th"]),
        _ptr(param_bufs["c_0"]),
        _ptr(param_bufs["gamma"]),
        _ptr(param_bufs["v_lr"]),
        _ptr(param_bufs["rho_0"]),
        _ptr(param_bufs["temp"]),
        _ptr(param_bufs["w_cap"]),
        _ptr(out_bufs["action"]),
        _ptr(out_bufs["logits"]),
        _ptr(out_bufs["value"]),
    ]
    arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    rc = backend.nvcuda.cuLaunchKernel(fn, int(b_size), 1, 1, 128, 1, 1, 0, stream_ptr, arg_ptrs, None)
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(spatial_local_step_fused_kernel) failed: rc={rc}")


def spatial_local_nvrtc_rollout(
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
    """Launch whole-chunk `[t_start, t_end)` fused NVRTC kernel directly over shared stream tensors."""
    if not deterministic and gumbel_unit is None:
        raise ValueError("gumbel_unit must be provided when deterministic=False")
    dev = obs_unit.device
    b_unit = int(obs_unit.shape[1])
    g_mod = int(gumbel_unit.shape[1]) if gumbel_unit is not None else 1
    v_tot = port_dim + num_neurons + action_dim
    backend, fn, block_threads = _get_spatial_rollout_fn(dev, port_dim, num_neurons, action_dim)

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
        ctypes.c_int(int(k_inner)),
        ctypes.c_int(1 if plastic else 0),
        ctypes.c_int(1 if use_trace else 0),
        ctypes.c_int(1 if use_delta_fb else 0),
        ctypes.c_int(1 if deterministic else 0),
        ctypes.c_int(1 if gumbel_unit is not None else 0),
        ctypes.c_int(1 if lesion_mask is not None else 0),
        ctypes.c_int(1 if omit_sensory else 0),
        ctypes.c_int(1 if zero_h_wait else 0),
        ctypes.c_int(1 if shuffled_rewards is not None else 0),
        ctypes.c_int(int(param_bufs["is_uniform_comp"])),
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
        _ptr(state_bufs["theta"]),
        _ptr(state_bufs["e_post"]),
        _ptr(state_bufs["prev_a"]),
        _ptr(state_bufs["prev_q"]),
        _ptr(state_bufs["prev_delta"]),
        _ptr(state_bufs["v_0"]),
        _ptr(state_bufs["prev_reward"]),
        _ptr(state_bufs["reward_sum"]),
        _ptr(param_bufs["W_init_T"]),
        _ptr(state_bufs["W_d_T"]),
        _ptr(state_bufs["E_T"]),
        _ptr(state_bufs["W_d_mi"]),
        _ptr(param_bufs["valid_is_u32"]),
        _ptr(param_bufs["valid_ii_u32"]),
        _ptr(param_bufs["comp_u32"]),
        _ptr(param_bufs["inv_comp_cnt"]),
        _ptr(param_bufs["exit_flag"]),
        _ptr(param_bufs["inv_d_is"]),
        _ptr(param_bufs["inv_d_ii"]),
        _ptr(param_bufs["inv_d_im"]),
        _ptr(param_bufs["inv_d_mi"]),
        _ptr(param_bufs["lr_mi_arr"]),
        _ptr(param_bufs["b_init"]),
        _ptr(param_bufs["w_delta"]),
        _ptr(param_bufs["alpha_n"]),
        _ptr(param_bufs["alpha_sub_n"]),
        _ptr(param_bufs["lr_int_n"]),
        _ptr(param_bufs["eta_fat_n"]),
        _ptr(param_bufs["gamma_inh"]),
        _ptr(param_bufs["lambda_th"]),
        _ptr(param_bufs["c_0"]),
        _ptr(param_bufs["gamma"]),
        _ptr(param_bufs["v_lr"]),
        _ptr(param_bufs["rho_0"]),
        _ptr(param_bufs["temp"]),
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
    ]
    arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    rc = backend.nvcuda.cuLaunchKernel(
        fn, int(b_size), 1, 1, block_threads, 1, 1, 0, stream_ptr, arg_ptrs, None
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(spatial_local_rollout_fused_kernel) failed: rc={rc}")


def query_kernel_attributes(backend: Any, fn: ctypes.c_void_p) -> dict[str, int]:
    """Query CUDA driver kernel attributes (`LOCAL_SIZE_BYTES=3`, `NUM_REGS=4`)."""
    if not hasattr(backend.nvcuda, "cuFuncGetAttribute"):
        return {}
    backend.nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    backend.nvcuda.cuFuncGetAttribute.restype = ctypes.c_int
    out: dict[str, int] = {}
    for attr_name, attr_id in (("local_spill_bytes", 3), ("num_regs", 4), ("shared_bytes", 1)):
        val = ctypes.c_int()
        if backend.nvcuda.cuFuncGetAttribute(ctypes.byref(val), attr_id, fn) == 0:
            out[attr_name] = int(val.value)
    return out


def run_verify(device: torch.device) -> dict[str, Any]:
    """Verify single-step & whole-epoch rollout parity, 0.0 dual-perm, invariants, muP & speed."""
    import json
    from experiments.genomic_agent.litmus_worlds import (
        SubspaceDriftConfig,
        SubspaceDriftWorld,
        TemporalXORDistractorConfig,
        TemporalXORDistractorWorld,
    )
    from experiments.genomic_agent.world import DEV_WORLD_SEEDS

    gen_cpu = torch.Generator(device="cpu").manual_seed(404)
    results: dict[str, Any] = {
        "step_parity": {},
        "rollout_vs_pytorch": {},
        "dual_perm": {},
        "invariants": {},
        "mup": {},
        "kernel_attrs": {},
        "throughput": {},
    }

    def _mode_field_kw(mode: str, b_sz: int) -> dict[str, Any]:
        if mode == "blueprint":
            return {
                "kern_z_logits": torch.tensor([[-0.2, 0.1, 0.0, 0.1]], device=device).expand(b_sz, 4),
                "kern_sigma": torch.full((b_sz, 4), 0.25, device=device),
                "kern_alpha": torch.tensor([[0.90, 0.65, 0.35, 0.70]], device=device).expand(b_sz, 4),
                "kern_lr_int": torch.tensor([[0.45, 0.30, 0.20, 0.15]], device=device).expand(b_sz, 4),
                "kern_eta_fat": torch.tensor([[0.60, 0.80, 0.40, 0.30]], device=device).expand(b_sz, 4),
            }
        if mode == "randpatch":
            return {
                "patch_sigma": 0.24, "dens_conc": 1.2,
                "alpha_mu_logit": 0.1, "alpha_disp": 1.1,
                "lr_int_mu_logit": -0.8, "lr_int_disp": 0.7,
                "eta_fat_mu_logit": -0.7, "eta_fat_disp": 0.7,
            }
        return {"uniform_alpha": 0.55, "uniform_lr_int": 0.35, "uniform_eta_fat": 0.60}

    # 1. Step NVRTC & Rollout NVRTC (1-chunk & 3-chunk) vs PyTorch reference across modes, k_inner, flags
    cases = (
        ("blueprint", 12, 64, 4, 2, True, True, True, True, False),
        ("randpatch", 16, 64, 4, 2, True, True, False, False, True),
        ("uniform", 12, 128, 4, 1, False, False, True, False, False),
    )
    for mode, p_d, n_neu, a_d, k_in, use_tr, use_dfb, use_les, use_zhw, use_omit in cases:
        b_sz = 6
        b_unit = 3
        t_tot = 30
        sb_c, pb_c = init_spatial_local_batch(
            b_size=b_sz, port_dim=p_d, num_neurons=n_neu, action_dim=a_d,
            spatial_mode=mode, birth_seeds=[10 + k for k in range(b_sz)], device=device,
            k_inner=k_in, field_kwargs=_mode_field_kw(mode, b_sz),
        )
        sb_r1 = {k: v.clone() for k, v in sb_c.items()}
        pb_r1 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in pb_c.items()}
        sb_r3 = {k: v.clone() for k, v in sb_c.items()}
        pb_r3 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in pb_c.items()}
        sb_p = {k: v.clone() for k, v in sb_c.items()}
        pb_p = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in pb_c.items()}

        ob_c = {"action": torch.zeros((b_sz,), dtype=torch.int64, device=device), "logits": torch.zeros((b_sz, a_d), dtype=torch.float32, device=device), "value": torch.zeros((b_sz,), dtype=torch.float32, device=device)}
        ob_r1 = {k: v.clone() for k, v in ob_c.items()}
        ob_r3 = {k: v.clone() for k, v in ob_c.items()}
        ob_p = {k: v.clone() for k, v in ob_c.items()}

        les = None
        if use_les:
            les = torch.ones((b_sz, n_neu), dtype=torch.float32, device=device)
            les[:, : n_neu // 4] = 0.0

        obs_unit = torch.randn((t_tot, b_unit, p_d), generator=gen_cpu, dtype=torch.float32).to(device)
        tgt_unit = torch.randint(0, a_d, (t_tot, b_unit), generator=gen_cpu, dtype=torch.long).to(device)
        rdy_unit = (torch.rand((t_tot, b_unit), generator=gen_cpu) > 0.3).to(device)
        phs_unit = torch.randint(0, 4, (t_tot, b_unit), generator=gen_cpu, dtype=torch.long).to(device)
        gumbel_unit = sample_gumbel_stream(t_tot, b_sz, a_d, seed=555 + k_in, device=device)
        shuf_rew = torch.randn((t_tot, b_sz), generator=gen_cpu, dtype=torch.float32).to(device) if mode == "randpatch" else None

        obs_rep = obs_unit.repeat(1, b_sz // b_unit, 1)
        tgt_rep = tgt_unit.repeat(1, b_sz // b_unit)
        rdy_rep = rdy_unit.repeat(1, b_sz // b_unit)
        phs_rep = phs_unit.repeat(1, b_sz // b_unit)

        prev_r_c = torch.zeros((b_sz,), dtype=torch.float32, device=device)
        prev_r_p = torch.zeros((b_sz,), dtype=torch.float32, device=device)
        rew_sum_p = torch.zeros((b_sz,), dtype=torch.float32, device=device)
        rec_rew_p = torch.zeros((t_tot, b_sz), dtype=torch.float32, device=device)
        max_log_step = max_val_step = max_wd_step = 0.0
        act_mis_step = 0

        for t in range(t_tot):
            if use_zhw and t > 0:
                kw_m = (phs_rep[t] != 1).to(torch.float32)[:, None]
                for sbd in (sb_c, sb_p):
                    sbd["h"].mul_(kw_m)
                    sbd["prev_h"].mul_(kw_m)
            xt = torch.zeros((b_sz, p_d), dtype=torch.float32, device=device) if use_omit else obs_rep[t]
            kw = dict(
                b_size=b_sz, port_dim=p_d, num_neurons=n_neu, action_dim=a_d,
                t_step=t, k_inner=k_in, plastic=True, use_trace=use_tr, use_delta_fb=use_dfb,
                deterministic=False, x_t=xt, lesion_mask=les, gumbel_noise=gumbel_unit[t],
            )
            spatial_local_nvrtc_step(**kw, prev_reward=prev_r_c, state_bufs=sb_c, param_bufs=pb_c, out_bufs=ob_c)
            step_spatial_local_pytorch(**kw, prev_reward=prev_r_p, state_bufs=sb_p, param_bufs=pb_p, out_bufs=ob_p)

            max_log_step = max(max_log_step, float((ob_c["logits"] - ob_p["logits"]).abs().max().item()))
            max_val_step = max(max_val_step, float((ob_c["value"] - ob_p["value"]).abs().max().item()))
            max_wd_step = max(max_wd_step, float((sb_c["W_d"] - sb_p["W_d"]).abs().max().item()))
            act_mis_step += int((ob_c["action"] != ob_p["action"]).sum().item())

            rew_t_c = torch.where(rdy_rep[t], torch.where(ob_c["action"] == tgt_rep[t], 1.0, -1.0), 0.0)
            rew_t_p = torch.where(rdy_rep[t], torch.where(ob_p["action"] == tgt_rep[t], 1.0, -1.0), 0.0)
            rew_sum_p.add_(rew_t_p)
            rec_rew_p[t].copy_(rew_t_p)
            prev_r_c = shuf_rew[t] if shuf_rew is not None else rew_t_c
            prev_r_p = shuf_rew[t] if shuf_rew is not None else rew_t_p

        rec_rew_r1 = torch.zeros((t_tot, b_sz), dtype=torch.float32, device=device)
        rec_cm_r1 = torch.zeros((t_tot, b_sz), dtype=torch.bool, device=device)
        rec_ht_r1 = torch.zeros((t_tot, b_sz), dtype=torch.bool, device=device)
        diag_r1 = {k: torch.zeros((b_sz, n_neu), dtype=torch.float32, device=device) for k in ("act_sum", "theta_sum", "h_e0", "h_e1")}
        spatial_local_nvrtc_rollout(
            b_size=b_sz, port_dim=p_d, num_neurons=n_neu, action_dim=a_d,
            t_start=0, t_end=t_tot, k_inner=k_in, plastic=True, use_trace=use_tr, use_delta_fb=use_dfb,
            deterministic=False, omit_sensory=use_omit, zero_h_wait=use_zhw,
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
        for ts, te in ((0, 10), (10, 20), (20, t_tot)):
            spatial_local_nvrtc_rollout(
                b_size=b_sz, port_dim=p_d, num_neurons=n_neu, action_dim=a_d,
                t_start=ts, t_end=te, k_inner=k_in, plastic=True, use_trace=use_tr, use_delta_fb=use_dfb,
                deterministic=False, omit_sensory=use_omit, zero_h_wait=use_zhw,
                obs_unit=obs_unit, tgt_unit=tgt_unit, rdy_unit=rdy_unit, phs_unit=phs_unit,
                gumbel_unit=gumbel_unit, shuffled_rewards=shuf_rew, lesion_mask=les,
                state_bufs=sb_r3, param_bufs=pb_r3, out_bufs=ob_r3,
                rec_rew=rec_rew_r3, rec_cm=rec_cm_r3, rec_ht=rec_ht_r3, diag_bufs=diag_r3,
                win_e0_start=5, win_e0_end=10, win_e1_start=15, win_e1_end=20,
            )

        _sync_compact_to_step(sb_r1, p_d, n_neu, a_d)
        chunk_diff = max(
            float((sb_r1["W_d_T"] - sb_r3["W_d_T"]).abs().max().item()),
            float((sb_r1["W_d_mi"] - sb_r3["W_d_mi"]).abs().max().item()),
            float((ob_r1["logits"] - ob_r3["logits"]).abs().max().item()),
            float((rec_rew_r1 - rec_rew_r3).abs().max().item()),
            float((diag_r1["act_sum"] - diag_r3["act_sum"]).abs().max().item()),
        )
        r_log_d = float((ob_r1["logits"] - ob_p["logits"]).abs().max().item())
        r_val_d = float((ob_r1["value"] - ob_p["value"]).abs().max().item())
        r_wd_d = float((sb_r1["W_d"] - sb_p["W_d"]).abs().max().item())
        r_rew_d = float((sb_r1["reward_sum"] - rew_sum_p).abs().max().item())
        r_act_m = int((ob_r1["action"] != ob_p["action"]).sum().item())

        assert max(max_log_step, max_val_step, max_wd_step) < 1e-5 and act_mis_step == 0
        assert max(r_log_d, r_val_d, r_wd_d, r_rew_d) < 1e-5 and r_act_m == 0 and chunk_diff == 0.0, (
            f"Rollout parity fail ({mode}): log={r_log_d}, val={r_val_d}, wd={r_wd_d}, rew={r_rew_d}, mis={r_act_m}, chunk={chunk_diff}"
        )
        results["step_parity"][f"{mode}_k{k_in}"] = {"max_diff": max(max_log_step, max_val_step, max_wd_step), "act_mis": act_mis_step}
        results["rollout_vs_pytorch"][f"{mode}_k{k_in}"] = {
            "logits_diff": r_log_d, "value_diff": r_val_d, "wd_diff": r_wd_d, "reward_sum_diff": r_rew_d,
            "chunk3_vs_chunk1_diff": chunk_diff, "act_mis": r_act_m,
        }

    # 2. Pure-FP32 dual permutation equivariance == 0.0 using fused rollout
    for mode in ("blueprint", "randpatch", "uniform"):
        results["dual_perm"][mode] = {}
        for w_name, w_cls, w_cfg in (
            ("MirrorA_P12_A4", TemporalXORDistractorWorld, TemporalXORDistractorConfig()),
            ("MirrorB_P16_A4", SubspaceDriftWorld, SubspaceDriftConfig(port_dim=16, action_dim=4, task_mode="xor2_4act")),
        ):
            p_d, a_d = w_cfg.port_dim, w_cfg.action_dim
            pp = torch.randperm(p_d, generator=gen_cpu)
            ap = torch.randperm(a_d, generator=gen_cpu)
            ap_dev = ap.to(device)
            b_sz = len(DEV_WORLD_SEEDS)
            sb_o, pb_o = init_spatial_local_batch(
                b_size=b_sz, port_dim=p_d, num_neurons=64, action_dim=a_d,
                spatial_mode=mode, birth_seeds=[100 + k for k in range(b_sz)], device=device,
                k_inner=2, compact_only=True, field_kwargs=_mode_field_kw(mode, b_sz),
            )
            sb_p, pb_p = permute_spatial_state_and_params(sb_o, pb_o, pp, ap, p_d, 64, a_d)
            w_o = w_cls(list(DEV_WORLD_SEEDS), split="dev", config=w_cfg, device=device)
            w_p = w_o.clone_with_permutations(port_perm=pp.to(device), action_perm=ap_dev)
            x_o, x_p = w_o.reset(), w_p.reset()
            g_eq = sample_gumbel_stream(25, b_sz, a_d, seed=909, device=device)
            g_eq_p = g_eq[:, :, ap_dev].contiguous()
            ob_o = {"action": torch.zeros((b_sz,), dtype=torch.int64, device=device), "logits": torch.zeros((b_sz, a_d), dtype=torch.float32, device=device), "value": torch.zeros((b_sz,), dtype=torch.float32, device=device)}
            ob_p = {k: v.clone() for k, v in ob_o.items()}
            # Step tick-by-tick via rollout(t, t+1) to verify equivariance on live interactive world
            r_o = torch.zeros((b_sz,), dtype=torch.float32, device=device)
            r_p = torch.zeros((b_sz,), dtype=torch.float32, device=device)
            dummy_tgt = torch.zeros((1, b_sz), dtype=torch.long, device=device)
            dummy_rdy = torch.zeros((1, b_sz), dtype=torch.bool, device=device)
            dummy_phs = torch.zeros((1, b_sz), dtype=torch.long, device=device)
            dmax = 0.0
            dmis = 0
            for t in range(25):
                sb_o["prev_reward"].copy_(r_o)
                sb_p["prev_reward"].copy_(r_p)
                spatial_local_nvrtc_rollout(
                    b_size=b_sz, port_dim=p_d, num_neurons=64, action_dim=a_d, t_start=t, t_end=t + 1, k_inner=2,
                    plastic=True, use_trace=True, use_delta_fb=True, deterministic=False,
                    obs_unit=x_o.unsqueeze(0).expand(t + 1, b_sz, p_d), tgt_unit=dummy_tgt.expand(t + 1, b_sz),
                    rdy_unit=dummy_rdy.expand(t + 1, b_sz), phs_unit=dummy_phs.expand(t + 1, b_sz),
                    gumbel_unit=g_eq[t : t + 1].expand(t + 1, b_sz, a_d),
                    shuffled_rewards=None, lesion_mask=None, state_bufs=sb_o, param_bufs=pb_o, out_bufs=ob_o,
                )
                spatial_local_nvrtc_rollout(
                    b_size=b_sz, port_dim=p_d, num_neurons=64, action_dim=a_d, t_start=t, t_end=t + 1, k_inner=2,
                    plastic=True, use_trace=True, use_delta_fb=True, deterministic=False,
                    obs_unit=x_p.unsqueeze(0).expand(t + 1, b_sz, p_d), tgt_unit=dummy_tgt.expand(t + 1, b_sz),
                    rdy_unit=dummy_rdy.expand(t + 1, b_sz), phs_unit=dummy_phs.expand(t + 1, b_sz),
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
            assert dmax == 0.0 and dmis == 0, f"Dual perm fail ({mode}, {w_name}): diff={dmax}, mis={dmis}"
            results["dual_perm"][mode][w_name] = dmax

    # 3. Invariants: brain-dead, tax v_0, live -0.05 invariance, 25% lesion balance & inv_d freeze
    for mode in ("blueprint", "randpatch", "uniform"):
        sb_bd, pb_bd = init_spatial_local_batch(
            b_size=2, port_dim=12, num_neurons=64, action_dim=4,
            spatial_mode=mode, birth_seeds=[301, 302], device=device, k_inner=2,
            gamma=0.80, v_lr=0.2, compact_only=True, field_kwargs=_mode_field_kw(mode, 2),
        )
        ob_bd = {"action": torch.zeros((2,), dtype=torch.int64, device=device), "logits": torch.zeros((2, 4), dtype=torch.float32, device=device), "value": torch.zeros((2,), dtype=torch.float32, device=device)}
        les_z = torch.zeros((2, 64), dtype=torch.float32, device=device)
        obs_c = torch.randn((1, 2, 12), generator=gen_cpu, dtype=torch.float32).to(device).expand(400, 2, 12).contiguous()
        tgt_c = torch.zeros((400, 2), dtype=torch.long, device=device)
        rdy_c = torch.ones((400, 2), dtype=torch.bool, device=device)
        phs_c = torch.zeros((400, 2), dtype=torch.long, device=device)
        sb_bd["prev_reward"].fill_(-0.05)
        spatial_local_nvrtc_rollout(
            b_size=2, port_dim=12, num_neurons=64, action_dim=4, t_start=0, t_end=400, k_inner=2,
            plastic=True, use_trace=True, use_delta_fb=True, deterministic=True,
            r_hit=-0.05, r_miss=-0.05, r_off=-0.05,
            obs_unit=obs_c, tgt_unit=tgt_c, rdy_unit=rdy_c, phs_unit=phs_c, gumbel_unit=None,
            shuffled_rewards=None, lesion_mask=les_z, state_bufs=sb_bd, param_bufs=pb_bd, out_bufs=ob_bd,
        )
        bd_max = float(ob_bd["logits"].abs().max().item())
        tax_err = float((sb_bd["v_0"] - (-0.25)).abs().max().item())
        assert bd_max == 0.0 and tax_err < 1e-5, f"bd={bd_max}, tax={tax_err}"

        sb_l0, pb_l0 = init_spatial_local_batch(
            b_size=4, port_dim=12, num_neurons=64, action_dim=4,
            spatial_mode=mode, birth_seeds=[401, 402, 403, 404], device=device, k_inner=2,
            gamma=0.80, v_lr=0.1, compact_only=True, field_kwargs=_mode_field_kw(mode, 4),
        )
        sb_lt = {k: v.clone() for k, v in sb_l0.items()}
        pb_lt = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in pb_l0.items()}
        sb_lt["v_0"].fill_(-0.25)
        ob_l0 = {"action": torch.zeros((4,), dtype=torch.int64, device=device), "logits": torch.zeros((4, 4), dtype=torch.float32, device=device), "value": torch.zeros((4,), dtype=torch.float32, device=device)}
        ob_lt = {k: v.clone() for k, v in ob_l0.items()}
        obs_l = torch.randn((40, 4, 12), generator=gen_cpu, dtype=torch.float32).to(device)
        tgt_l = torch.randint(0, 4, (40, 4), generator=gen_cpu, dtype=torch.long).to(device)
        rdy_l = torch.ones((40, 4), dtype=torch.bool, device=device)
        phs_l = torch.zeros((40, 4), dtype=torch.long, device=device)
        g_l = sample_gumbel_stream(40, 4, 4, seed=616, device=device)
        spatial_local_nvrtc_rollout(
            b_size=4, port_dim=12, num_neurons=64, action_dim=4, t_start=0, t_end=40, k_inner=2,
            plastic=True, use_trace=True, use_delta_fb=True, deterministic=False,
            r_hit=1.0, r_miss=-1.0, r_off=0.0,
            obs_unit=obs_l, tgt_unit=tgt_l, rdy_unit=rdy_l, phs_unit=phs_l, gumbel_unit=g_l,
            shuffled_rewards=None, lesion_mask=None, state_bufs=sb_l0, param_bufs=pb_l0, out_bufs=ob_l0,
        )
        spatial_local_nvrtc_rollout(
            b_size=4, port_dim=12, num_neurons=64, action_dim=4, t_start=0, t_end=40, k_inner=2,
            plastic=True, use_trace=True, use_delta_fb=True, deterministic=False,
            r_hit=0.95, r_miss=-1.05, r_off=-0.05,
            obs_unit=obs_l, tgt_unit=tgt_l, rdy_unit=rdy_l, phs_unit=phs_l, gumbel_unit=g_l,
            shuffled_rewards=None, lesion_mask=None, state_bufs=sb_lt, param_bufs=pb_lt, out_bufs=ob_lt,
        )
        live_tax_diff = max(
            float((sb_lt["prev_delta"] - sb_l0["prev_delta"]).abs().max().item()),
            float((ob_lt["logits"] - ob_l0["logits"]).abs().max().item()),
        )
        assert live_tax_diff < 1e-5, f"Live tax fail ({mode}): {live_tax_diff}"
        results["invariants"][mode] = {
            "brain_dead": bd_max, "tax_err": tax_err, "live_tax_diff": live_tax_diff,
            "les25_mean_z": round(float(pb_l0["coords"][0, :16, 0].mean().item()), 4),
        }

    # 4. muP N in {32, 64, 128} via compact rollout
    batch_w = 24
    obs_mu = torch.randn((40, batch_w, 16), generator=gen_cpu, dtype=torch.float32).to(device)
    tgt_mu = torch.randint(0, 4, (40, batch_w), generator=gen_cpu, dtype=torch.long).to(device)
    rdy_mu = torch.ones((40, batch_w), dtype=torch.bool, device=device)
    phs_mu = torch.zeros((40, batch_w), dtype=torch.long, device=device)
    g_mu = sample_gumbel_stream(40, batch_w, 4, seed=818, device=device)
    for mode in ("blueprint", "randpatch", "uniform"):
        mode_mup: dict[str, dict[str, float]] = {}
        for n_neu in (32, 64, 128):
            sb_u, pb_u = init_spatial_local_batch(
                b_size=batch_w, port_dim=16, num_neurons=n_neu, action_dim=4,
                spatial_mode=mode, birth_seeds=[700 + k for k in range(batch_w)], device=device,
                k_inner=2, compact_only=True, field_kwargs=_mode_field_kw(mode, batch_w),
            )
            ob_u = {"action": torch.zeros((batch_w,), dtype=torch.int64, device=device), "logits": torch.zeros((batch_w, 4), dtype=torch.float32, device=device), "value": torch.zeros((batch_w,), dtype=torch.float32, device=device)}
            spatial_local_nvrtc_rollout(
                b_size=batch_w, port_dim=16, num_neurons=n_neu, action_dim=4, t_start=0, t_end=40, k_inner=2,
                plastic=True, use_trace=True, use_delta_fb=True, deterministic=False,
                obs_unit=obs_mu, tgt_unit=tgt_mu, rdy_unit=rdy_mu, phs_unit=phs_mu, gumbel_unit=g_mu,
                shuffled_rewards=None, lesion_mask=None, state_bufs=sb_u, param_bufs=pb_u, out_bufs=ob_u,
            )
            vii_b = unpack_u32_masks(pb_u["valid_ii_u32"], n_neu).transpose(1, 2)  # (B, N_j, N_i)
            wd_ii_t = sb_u["W_d_T"][:, 16 : 16 + n_neu, :]
            ef_f = pb_u["exit_flag"].to(torch.float32)
            wd_mi_rms = float(torch.sqrt(((sb_u["W_d_mi"] ** 2) * ef_f[:, None, :]).sum() / (4.0 * ef_f.sum().clamp_min(1.0))).item())
            wd_ii_rms = float(torch.sqrt(((wd_ii_t ** 2) * vii_b.to(torch.float32)).sum() / vii_b.sum().to(torch.float32).clamp_min(1.0)).item())
            mode_mup[str(n_neu)] = {
                "Q_rms": round(float(torch.sqrt((ob_u["logits"] ** 2).mean()).item()), 4),
                "h_rms": round(float(torch.sqrt((sb_u["h"] ** 2).mean()).item()), 4),
                "wd_MI_rms": round(wd_mi_rms, 4),
                "wd_II_rms": round(wd_ii_rms, 4),
            }
        for metric in ("Q_rms", "h_rms", "wd_MI_rms", "wd_II_rms"):
            vals = [mode_mup[str(n)][metric] for n in (32, 64, 128)]
            ratio = max(vals) / max(1e-6, min(vals))
            assert ratio < 1.6, f"muP width ratio fail ({mode}, {metric}): {vals} (ratio={ratio:.2f})"
        results["mup"][mode] = mode_mup

    # 5. Kernel attributes + end-to-end gen throughput benchmark (including init + rollout!)
    backend, fn_roll64, _ = _get_spatial_rollout_fn(device, 16, 64, 4)
    results["kernel_attrs"]["P16_N64_A4"] = query_kernel_attributes(backend, fn_roll64)

    b_sz = 330
    obs_b = torch.randn((1800, 5, 16), generator=gen_cpu, dtype=torch.float32).to(device)
    tgt_b = torch.randint(0, 4, (1800, 5), generator=gen_cpu, dtype=torch.long).to(device)
    rdy_b = torch.ones((1800, 5), dtype=torch.bool, device=device)
    phs_b = torch.zeros((1800, 5), dtype=torch.long, device=device)
    g_b = torch.zeros((1800, 10, 4), dtype=torch.float32, device=device)
    b_seeds_b = [5000 + (k % 10) for k in range(b_sz)]
    fkw_b = _mode_field_kw("blueprint", b_sz)
    ob_t = {"action": torch.zeros((b_sz,), dtype=torch.int64, device=device), "logits": torch.zeros((b_sz, 4), dtype=torch.float32, device=device), "value": torch.zeros((b_sz,), dtype=torch.float32, device=device)}
    dt_init = dt_roll = 0.0
    for _ in range(3):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        sb_t, pb_t = init_spatial_local_batch(
            b_size=b_sz, port_dim=16, num_neurons=64, action_dim=4,
            spatial_mode="blueprint", birth_seeds=b_seeds_b, device=device,
            k_inner=2, compact_only=True, field_kwargs=fkw_b,
        )
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        spatial_local_nvrtc_rollout(
            b_size=b_sz, port_dim=16, num_neurons=64, action_dim=4, t_start=0, t_end=1800, k_inner=2,
            plastic=True, use_trace=True, use_delta_fb=True, deterministic=False,
            obs_unit=obs_b, tgt_unit=tgt_b, rdy_unit=rdy_b, phs_unit=phs_b, gumbel_unit=g_b,
            shuffled_rewards=None, lesion_mask=None, state_bufs=sb_t, param_bufs=pb_t, out_bufs=ob_t,
        )
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        dt_init = t1 - t0
        dt_roll = t2 - t1

    results["throughput"]["Blueprint_P16_N64_T1800_k2"] = {
        "batch_B": b_sz, "ticks_T": 1800, "k_inner": 2,
        "init_sec": round(dt_init, 4), "rollout_sec": round(dt_roll, 4),
        "total_sec_per_gen": round(dt_init + dt_roll, 4),
    }
    print("SPATIAL LOCAL KERNEL VERIFY PASSED:", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Spatial Gaussian-field zero-backprop kernel self-check.")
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
