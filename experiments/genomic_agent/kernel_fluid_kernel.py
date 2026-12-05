"""Fused pure-FP32 NVRTC & PyTorch kernels for Grid-Free Symmetric Metropolis Kernel Fluid Tissue.

Coordinate-free dual-scale spatial architecture (`[0, 1]_x x S^1` 2D or `[0, 1]_x x T^2` 3D):
  - Zero discrete Eulerian grid, zero Adam row-RMS fossil, zero fatigue/shrink fossil,
    zero birth warmup, and zero motor readout privilege:
      * Uniform `[0, 1]^d` interior birth with vertex-transitive `S` (`x=0`) & `M` (`x=1`).
      * Single symmetric Metropolis kernel `w_ij = K_ij / max(d_fl[i], d_fl[j])` governs
        kernel fluid `(rho, v)`, mirror-symmetric suction/return funnels `(w_M, w_S)`,
        and sparse zero-shortcut synaptic connectivity (128/160-bit mask, zero truncation).
      * Coordinate-free flow invariants `(drho_i, omega_i)` sculpt local membrane rate
        `alpha_i` and learning rate `lr_i` across depth and circulation cores.
      * Strictly uniform forward dynamics across `mid` and `M`: bounded neighbor-firing
        mean lateral inhibition + `PosTanh` `max(0, tanh(u_net))`.
      * Trial-coherent Rademacher perturbation (`once per trial`), zero cross-trial trace
        bleed, flow-aligned directional eligibility `g_ij`, and flow-gated channel relaxation.
"""

from __future__ import annotations

import ctypes
import math
import re
import time
from typing import Any

import torch

from experiments.genomic_agent.minimal_cuda_kernel import get_minimal_nvrtc_backend
from experiments.genomic_agent.spatial_local_kernel import _broadcast_vec, pack_u32_masks

U32_MASK = 0xFFFFFFFF
MAX_P = 16
MAX_A = 4
DEFAULT_N_MID = 64
DEFAULT_W_CAP = 4.0
K_TARGET = 15.0
TAU_SLOW = 0.05
V_LR = 0.05
V_EPS = 0.01
ALPHA_MIN = 0.05
G_VALVE_MAX = 0.025
SINK_CAP = 0.45

_BANNED_PARTS = (
    r"0\.00" + "5",
    r"0\.01" + "8",
    "r_" + "avg",
    "h_" + "pre",
    "v_" + "pre",
    "b_" + "m",
    "q_bias_" + "lr",
    "h_norm_" + "eps",
    "inv_norm_" + "bvv",
    r"torch\.float" + "64",
)


def assert_zero_banned_tokens(path_or_src: str, *, is_path: bool = True) -> int:
    """Assert zero occurrences of banned legacy constants, identifiers, or 64-bit float casts."""
    pattern = re.compile("|".join(_BANNED_PARTS))
    text = open(path_or_src, "r", encoding="utf-8").read() if is_path else path_or_src
    hits = pattern.findall(text)
    if hits:
        raise AssertionError(f"Banned tokens detected: {hits}")
    return 0


def n_words_for_src(n_src: int) -> int:
    """Return block thread width word count (`3` <=96, `4` <=128, `5` <=160)."""
    if n_src <= 96:
        return 3
    if n_src <= 128:
        return 4
    if n_src <= 160:
        return 5
    raise ValueError(f"N_src={n_src} exceeds cap 160")


def sorted_sum_last(x: torch.Tensor) -> torch.Tensor:
    """Sort along last dim and sum sequentially in FP32 to match CUDA insertion-sort reduction."""
    if x.shape[-1] == 0:
        return torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
    vals = torch.sort(x, dim=-1).values
    acc = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
    for idx in range(int(vals.shape[-1])):
        acc = acc + vals[..., idx]
    return acc


def default_sensory_coords(port_dim: int, space_dim: int, device: torch.device) -> torch.Tensor:
    """Place `P` sensory ports symmetrically on `x = 0` transverse manifold (`S^1` or `T^2`)."""
    if space_dim == 2:
        y = (torch.arange(port_dim, dtype=torch.float32, device=device) + 0.5) / float(port_dim)
        return torch.stack([torch.zeros_like(y), y], dim=-1)
    if space_dim == 3:
        g = int(math.ceil(math.sqrt(port_dim)))
        coords = []
        for p in range(port_dim):
            iy = p // g
            iz = p % g
            coords.append([0.0, (iy + 0.5) / float(g), (iz + 0.5) / float(g)])
        return torch.tensor(coords, dtype=torch.float32, device=device)
    raise ValueError(f"Unsupported space_dim={space_dim}")


def default_motor_coords(action_dim: int, space_dim: int, device: torch.device) -> torch.Tensor:
    """Place `A` motor ports symmetrically on `x = 1` transverse manifold (`S^1` or `T^2`)."""
    if space_dim == 2:
        y = (torch.arange(action_dim, dtype=torch.float32, device=device) + 0.5) / float(action_dim)
        return torch.stack([torch.ones_like(y), y], dim=-1)
    if space_dim == 3:
        g = int(math.ceil(math.sqrt(action_dim)))
        coords = []
        for m in range(action_dim):
            iy = m // g
            iz = m % g
            coords.append([1.0, (iy + 0.5) / float(g), (iz + 0.5) / float(g)])
        return torch.tensor(coords, dtype=torch.float32, device=device)
    raise ValueError(f"Unsupported space_dim={space_dim}")


def r_conn_from_unit(r_conn_u: float | torch.Tensor, space_dim: int, b_size: int, device: torch.device) -> torch.Tensor:
    """Map dimensionless `r_conn_u in [0, 1]` to MC-calibrated 2D `[0.145, 0.180]` or 3D `[0.210, 0.245]`."""
    u = _broadcast_vec(r_conn_u, 0.5, b_size, device).clamp(0.0, 1.0)
    if space_dim == 2:
        return (0.145 + 0.035 * u).contiguous()
    if space_dim == 3:
        return (0.210 + 0.035 * u).contiguous()
    raise ValueError(f"Unsupported space_dim={space_dim}")


def _wrap_diff(pos_to: torch.Tensor, pos_from: torch.Tensor) -> torch.Tensor:
    """Compute vector `pos_from -> pos_to` with periodic transverse dims `1..dim-1` wrapped in `[-0.5, 0.5]`."""
    d = pos_to - pos_from
    trans = d[..., 1:]
    trans = trans - torch.round(trans)
    return torch.cat([d[..., :1], trans], dim=-1)


def rademacher_trial_pytorch(
    noise_seed: int,
    b_size: int,
    trial_k: int,
    eps_id: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact 32-bit unsigned PCG hash matching CUDA `rademacher_trial` using per-node `eps_id`."""
    dev = eps_id.device
    s0 = int(noise_seed) & U32_MASK
    b_idx = torch.arange(b_size, dtype=torch.int64, device=dev)[:, None]
    k_u = int(trial_k) & U32_MASK
    i_idx = eps_id.to(torch.int64) & U32_MASK

    h = torch.full(
        eps_id.shape,
        (s0 * 747796405 + 2891336453) & U32_MASK,
        dtype=torch.int64,
        device=dev,
    )
    mix_b = (b_idx * 1664525) & U32_MASK
    mix_k = (k_u * 1013904223) & U32_MASK
    mix_i = (i_idx * 374761393) & U32_MASK
    h = (h ^ mix_b ^ mix_k ^ mix_i) & U32_MASK
    sh = (h >> 28) + 4
    h = (((h >> sh) ^ h) * 277803737) & U32_MASK
    h = ((h >> 22) ^ h) & U32_MASK
    bit = (h >> 31) & 1
    return torch.where(bit > 0, 1.0, -1.0).to(torch.float32)


def _compute_kernel_topology_and_funnels(
    *,
    pos_s: torch.Tensor,      # (B, P, D)
    pos_mid: torch.Tensor,    # (B, N_mid, D)
    pos_m: torch.Tensor,      # (B, A, D)
    r_conn: torch.Tensor,     # (B,)
    port_dim: int,
    n_mid: int,
    action_dim: int,
) -> dict[str, torch.Tensor]:
    """Compute Metropolis fluid degree `d_fl`, funnels `(w_S, w_M)`, and edge probs using exact S/M ordering."""
    b_sz = int(pos_mid.shape[0])
    n_tis = n_mid + action_dim
    n_src = port_dim + n_tis
    inv_two_r2 = 1.0 / (2.0 * r_conn * r_conn)  # (B,)

    pos_tis = torch.cat([pos_mid, pos_m], dim=1)  # (B, N_tis, D)
    pos_src = torch.cat([pos_s, pos_tis], dim=1)  # (B, N_src, D)

    # All-pairs tissue distance squared (B, N_tis, N_tis)
    d_tt = _wrap_diff(pos_tis[:, None, :, :], pos_tis[:, :, None, :])
    d2_tt = (d_tt * d_tt).sum(dim=-1)
    k_tt = torch.exp(-d2_tt * inv_two_r2[:, None, None])
    eye_tt = torch.eye(n_tis, dtype=torch.bool, device=pos_tis.device)[None, :, :]
    k_tt = torch.where(eye_tt, 0.0, k_tt)

    # Fluid degree d_fl[i] = sum_{mid, k!=i} K_ik + sorted_sum_{m in M, m!=i} K_im
    d_fl_mid = k_tt[:, :, :n_mid].sum(dim=-1)
    d_fl_mot = sorted_sum_last(k_tt[:, :, n_mid:])
    d_fl = (d_fl_mid + d_fl_mot).clamp_min(1e-8)

    # Pairwise tissue->source K_src (B, N_tis, N_src)
    d_ts = _wrap_diff(pos_tis[:, :, None, :], pos_src[:, None, :, :])
    d2_ts = (d_ts * d_ts).sum(dim=-1)
    k_ts = torch.exp(-d2_ts * inv_two_r2[:, None, None])  # (B, N_tis, N_src)

    # Zero self-loops and zero S->M 1-hop shortcuts in valid edge matrix
    valid_edge = torch.ones((n_tis, n_src), dtype=torch.bool, device=pos_tis.device)
    tis_i = torch.arange(n_tis, dtype=torch.long, device=pos_tis.device)
    valid_edge[tis_i, port_dim + tis_i] = False
    valid_edge[n_mid:, :port_dim] = False
    k_ts_val = torch.where(valid_edge[None, :, :], k_ts, 0.0)

    # d_src[i] = (sorted_sum_S + sum_mid) + sorted_sum_M
    d_src_s = sorted_sum_last(k_ts_val[:, :, :port_dim])
    d_src_mid = k_ts_val[:, :, port_dim : port_dim + n_mid].sum(dim=-1)
    d_src_m = sorted_sum_last(k_ts_val[:, :, port_dim + n_mid :])
    d_src = ((d_src_s + d_src_mid) + d_src_m).clamp_min(1e-8)

    prob_edge = torch.clamp(float(K_TARGET) * k_ts_val / d_src[:, :, None], max=1.0)

    # Sensory funnel w_S over ALL N_tis
    a_s = sorted_sum_last(k_ts[:, :, :port_dim])  # (B, N_tis)
    z_s = (a_s[:, :n_mid].sum(dim=-1) + sorted_sum_last(a_s[:, n_mid:])).clamp_min(1e-8)
    w_s = a_s / z_s[:, None]  # (B, N_tis)

    # Motor funnel w_M[m, i] = K(d_{i, N_mid+m}) / Z_m over ALL N_tis (includes self d=0 -> K=1)
    d_tm = _wrap_diff(pos_tis[:, None, :, :], pos_m[:, :, None, :])  # (B, A, N_tis, D)
    d2_tm = (d_tm * d_tm).sum(dim=-1)
    a_m = torch.exp(-d2_tm * inv_two_r2[:, None, None])  # (B, A, N_tis)
    z_m = (a_m[:, :, :n_mid].sum(dim=-1) + sorted_sum_last(a_m[:, :, n_mid:])).clamp_min(1e-8)  # (B, A)
    w_m = a_m / z_m[:, :, None]  # (B, A, N_tis)

    # Dense fluid weight & mid-mid kernel matrices (coalesced transpose for L2 reads)
    d_max_pair = torch.maximum(d_fl[:, :, None], d_fl[:, None, :]).clamp_min(1e-8)
    w_fl = k_tt / d_max_pair  # (B, N_tis, N_tis), zero on diagonal
    w_fl_T = w_fl.transpose(1, 2).contiguous()
    k_mid_T = k_tt[:, :n_mid, :n_mid].transpose(1, 2).contiguous()

    return {
        "pos_tis": pos_tis.contiguous(),
        "pos_src": pos_src.contiguous(),
        "d_fl": d_fl.contiguous(),
        "w_fl_T": w_fl_T,
        "k_mid_T": k_mid_T,
        "k_ts_val": k_ts_val.contiguous(),
        "valid_edge": valid_edge.contiguous(),
        "prob_edge": prob_edge.contiguous(),
        "w_s": w_s.contiguous(),
        "w_m": w_m.contiguous(),
    }


def init_kernel_fluid_batch(
    *,
    b_size: int,
    space_dim: int,
    port_dim: int,
    n_mid: int,
    action_dim: int,
    birth_seeds: list[int],
    device: torch.device,
    use_fluid: bool = True,
    use_np: bool = False,
    r_conn_u: float | torch.Tensor = 0.5,
    is_w: float | torch.Tensor = 0.45,
    is_b: float | torch.Tensor = 0.25,
    sigma_0: float | torch.Tensor = 0.20,
    a_0: float | torch.Tensor = 0.0,
    lr_0: float | torch.Tensor = 0.25,
    gamma_inh: float | torch.Tensor = 0.80,
    rho_0: float | torch.Tensor = 0.02,
    nu: float | torch.Tensor = 0.20,
    mu_v: float | torch.Tensor = 0.25,
    c_s: float | torch.Tensor = 0.30,
    eta_f: float | torch.Tensor = 0.20,
    g_valve: float | torch.Tensor = 0.012,
    a_rho: float | torch.Tensor = 0.0,
    a_omega: float | torch.Tensor = 0.0,
    l_rho: float | torch.Tensor = 0.0,
    gamma_rho: float | torch.Tensor = 0.0,
    flow_gate_mix: float | torch.Tensor = 0.60,
    w_cap: float | torch.Tensor = DEFAULT_W_CAP,
    noise_seed: int = 12345,
    sensory_coords_override: torch.Tensor | None = None,
    motor_coords_override: torch.Tensor | None = None,
    eps_id_override: torch.Tensor | None = None,
    compact_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize `(state_bufs, param_bufs)` for Grid-Free Symmetric Metropolis Kernel Fluid tissue."""
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")
    if space_dim not in (2, 3):
        raise ValueError(f"space_dim={space_dim} must be 2 or 3")
    if port_dim <= 0 or port_dim > MAX_P:
        raise ValueError(f"port_dim={port_dim} must be in [1, {MAX_P}]")
    if action_dim <= 0 or action_dim > MAX_A:
        raise ValueError(f"action_dim={action_dim} must be in [1, {MAX_A}]")

    p_dim = int(port_dim)
    n_m = int(n_mid)
    a_dim = int(action_dim)
    n_tis = n_m + a_dim
    n_src = p_dim + n_tis
    n_words = n_words_for_src(n_src)

    # Deduplicate per-birth RNG draws cleanly
    uniq_map: dict[int, int] = {}
    uniq_seeds: list[int] = []
    seed_idx_list: list[int] = []
    for rs in birth_seeds:
        sk = int(rs)
        if sk not in uniq_map:
            uniq_map[sk] = len(uniq_seeds)
            uniq_seeds.append(sk)
        seed_idx_list.append(uniq_map[sk])

    pos_mid_l, ue_l, gw_l, gb_l = [], [], [], []
    for sk in uniq_seeds:
        gen = torch.Generator(device="cpu").manual_seed(sk)
        pos_mid_l.append(torch.rand((n_m, space_dim), generator=gen, dtype=torch.float32))
        ue_l.append(torch.rand((n_tis, n_src), generator=gen, dtype=torch.float32))
        gw_l.append(torch.randn((n_tis, n_src), generator=gen, dtype=torch.float32))
        gb_l.append(torch.randn((n_tis,), generator=gen, dtype=torch.float32))

    sidx_dev = torch.tensor(seed_idx_list, dtype=torch.long, device=device)
    pos_mid = torch.stack(pos_mid_l, dim=0).to(device)[sidx_dev]
    u_edge = torch.stack(ue_l, dim=0).to(device)[sidx_dev]
    g_w = torch.stack(gw_l, dim=0).to(device)[sidx_dev]
    g_b = torch.stack(gb_l, dim=0).to(device)[sidx_dev]

    if sensory_coords_override is None:
        sc_base = default_sensory_coords(p_dim, space_dim, device)
    else:
        sc_base = sensory_coords_override.to(device=device, dtype=torch.float32)
    pos_s = sc_base[None, :, :].expand(b_size, p_dim, space_dim).contiguous() if sc_base.ndim == 2 else sc_base.contiguous()

    if motor_coords_override is None:
        mc_base = default_motor_coords(a_dim, space_dim, device)
    else:
        mc_base = motor_coords_override.to(device=device, dtype=torch.float32)
    pos_m = mc_base[None, :, :].expand(b_size, a_dim, space_dim).contiguous() if mc_base.ndim == 2 else mc_base.contiguous()

    if eps_id_override is None:
        eps_id = torch.arange(n_tis, dtype=torch.int32, device=device)[None, :].expand(b_size, n_tis).contiguous()
    else:
        ei = eps_id_override.to(device=device, dtype=torch.int32)
        eps_id = ei[None, :].expand(b_size, n_tis).contiguous() if ei.ndim == 1 else ei.contiguous()

    r_conn = r_conn_from_unit(r_conn_u, space_dim, b_size, device)
    geom = _compute_kernel_topology_and_funnels(
        pos_s=pos_s,
        pos_mid=pos_mid,
        pos_m=pos_m,
        r_conn=r_conn,
        port_dim=p_dim,
        n_mid=n_m,
        action_dim=a_dim,
    )

    valid_edge = geom["valid_edge"]
    k_ts_val = geom["k_ts_val"]
    prob_edge = geom["prob_edge"]
    adj = (u_edge < prob_edge) & valid_edge[None, :, :]

    # Guarantee zero isolated rows and zero dead sensory columns (symmetric under S/M permutation)
    row_deg = adj.sum(dim=-1)
    if (row_deg == 0).any():
        k_masked = torch.where(valid_edge[None, :, :], k_ts_val, -1.0)
        best_col = torch.argmax(k_masked, dim=-1)
        zero_rows = row_deg == 0
        b_zr, r_zr = torch.nonzero(zero_rows, as_tuple=True)
        adj[b_zr, r_zr, best_col[b_zr, r_zr]] = True

    s_out = adj[:, :n_m, :p_dim].sum(dim=1)  # (B, P)
    if (s_out == 0).any():
        best_mid = torch.argmax(k_ts_val[:, :n_m, :p_dim], dim=1)  # (B, P)
        zero_s = s_out == 0
        b_zs, p_zs = torch.nonzero(zero_s, as_tuple=True)
        adj[b_zs, best_mid[b_zs, p_zs], p_zs] = True

    deg = adj.sum(dim=-1).to(torch.float32).clamp_min(1.0)
    inv_d = (1.0 / deg).contiguous()
    is_w_v = _broadcast_vec(is_w, 0.45, b_size, device).clamp(0.05, 4.0)
    is_b_v = _broadcast_vec(is_b, 0.25, b_size, device).clamp(0.0, 2.0)

    w_rows = (g_w * adj.to(torch.float32) * is_w_v[:, None, None] * torch.rsqrt(deg)[:, :, None]).contiguous()
    w_T = w_rows.transpose(1, 2).contiguous()  # (B, N_src, N_tis)
    b_vec = (g_b * is_b_v[:, None]).contiguous()
    adj_mask = pack_u32_masks(adj, n_words).contiguous()

    param_bufs: dict[str, Any] = {
        "space_dim": int(space_dim),
        "port_dim": p_dim,
        "n_mid": n_m,
        "action_dim": a_dim,
        "n_tis": n_tis,
        "n_src": n_src,
        "n_words": n_words,
        "use_fluid": 1 if use_fluid else 0,
        "use_np": 1 if use_np else 0,
        "noise_seed": int(noise_seed) & U32_MASK,
        "tau_slow": float(TAU_SLOW),
        "v_lr": float(V_LR),
        "v_eps": float(V_EPS),
        "alpha_min": float(ALPHA_MIN),
        "sink_cap": float(SINK_CAP),
        "r_conn": r_conn,
        "sigma_0": _broadcast_vec(sigma_0, 0.20, b_size, device).clamp(0.0, 1.5),
        "a_0": _broadcast_vec(a_0, 0.0, b_size, device).clamp(-4.0, 4.0),
        "lr_0": _broadcast_vec(lr_0, 0.25, b_size, device).clamp(0.0, 8.0),
        "gamma_inh": _broadcast_vec(gamma_inh, 0.80, b_size, device).clamp(0.0, 4.0),
        "rho_0": _broadcast_vec(rho_0, 0.02, b_size, device).clamp(0.0, 0.5),
        "nu": _broadcast_vec(nu, 0.20, b_size, device).clamp(0.02, 0.60),
        "mu_v": _broadcast_vec(mu_v, 0.25, b_size, device).clamp(0.0, 0.50),
        "c_s": _broadcast_vec(c_s, 0.30, b_size, device).clamp(0.02, 0.90),
        "eta_f": _broadcast_vec(eta_f, 0.20, b_size, device).clamp(0.0, 1.50),
        "g_valve": _broadcast_vec(g_valve, 0.012, b_size, device).clamp(0.001, G_VALVE_MAX),
        "a_rho": _broadcast_vec(a_rho, 0.0, b_size, device).clamp(-6.0, 6.0),
        "a_omega": _broadcast_vec(a_omega, 0.0, b_size, device).clamp(-6.0, 6.0),
        "l_rho": _broadcast_vec(l_rho, 0.0, b_size, device).clamp(-6.0, 6.0),
        "gamma_rho": _broadcast_vec(gamma_rho, 0.0, b_size, device).clamp(-4.0, 4.0),
        "flow_gate_mix": _broadcast_vec(flow_gate_mix, 0.60, b_size, device).clamp(0.0, 1.0),
        "w_cap": _broadcast_vec(w_cap, DEFAULT_W_CAP, b_size, device).clamp(1.0, 32.0),
        "pos_s": pos_s,
        "pos_tis": geom["pos_tis"],
        "pos_src": geom["pos_src"],
        "d_fl": geom["d_fl"],
        "w_fl_T": geom["w_fl_T"],
        "k_mid_T": geom["k_mid_T"],
        "w_S": geom["w_s"],
        "w_M": geom["w_m"],
        "inv_d": inv_d,
        "adj_mask": adj_mask,
        "eps_id": eps_id,
    }
    if not compact_only:
        param_bufs["adj_bool"] = adj.contiguous()

    state_bufs: dict[str, Any] = {
        "u": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "b": b_vec,
        "h_ema": torch.zeros((b_size, n_src), dtype=torch.float32, device=device),
        "rho": torch.ones((b_size, n_tis), dtype=torch.float32, device=device),
        "v": torch.zeros((b_size, n_tis, space_dim), dtype=torch.float32, device=device),
        "v_0": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "W_T": w_T,
        "E_T": torch.zeros((b_size, n_src, n_tis), dtype=torch.float32, device=device),
    }
    if not compact_only:
        state_bufs["W"] = w_rows.clone()
        state_bufs["E_w"] = torch.zeros((b_size, n_tis, n_src), dtype=torch.float32, device=device)
    return state_bufs, param_bufs


def permute_kernel_fluid_batch(
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return deep-cloned `(state_bufs, param_bufs)` with sensory `S` and motor `M` labels permuted."""
    p_dim = int(param_bufs["port_dim"])
    n_mid = int(param_bufs["n_mid"])
    a_dim = int(param_bufs["action_dim"])
    n_tis = int(param_bufs["n_tis"])
    n_src = int(param_bufs["n_src"])
    n_words = int(param_bufs["n_words"])
    dev = state_bufs["h"].device

    pp = (
        torch.arange(p_dim, dtype=torch.long, device=dev)
        if port_perm is None
        else port_perm.to(device=dev, dtype=torch.long)
    )
    ap = (
        torch.arange(a_dim, dtype=torch.long, device=dev)
        if action_perm is None
        else action_perm.to(device=dev, dtype=torch.long)
    )
    tis_perm = torch.cat([torch.arange(n_mid, dtype=torch.long, device=dev), n_mid + ap], dim=0)
    src_perm = torch.cat([pp, p_dim + tis_perm], dim=0)

    sb_out: dict[str, Any] = {}
    for k, v in state_bufs.items():
        if not isinstance(v, torch.Tensor):
            sb_out[k] = v
            continue
        if k in ("u", "h", "b", "rho"):
            sb_out[k] = v[:, tis_perm].contiguous()
        elif k == "v":
            sb_out[k] = v[:, tis_perm, :].contiguous()
        elif k == "h_ema":
            sb_out[k] = v[:, src_perm].contiguous()
        elif k in ("W_T", "E_T"):
            sb_out[k] = v[:, src_perm, :][:, :, tis_perm].contiguous()
        elif k in ("W", "E_w"):
            sb_out[k] = v[:, tis_perm, :][:, :, src_perm].contiguous()
        else:
            sb_out[k] = v.clone()

    pb_out: dict[str, Any] = {}
    for k, v in param_bufs.items():
        if not isinstance(v, torch.Tensor):
            pb_out[k] = v
            continue
        if k == "pos_s":
            pb_out[k] = v[:, pp, :].contiguous()
        elif k == "pos_tis":
            pb_out[k] = v[:, tis_perm, :].contiguous()
        elif k == "pos_src":
            pb_out[k] = v[:, src_perm, :].contiguous()
        elif k in ("d_fl", "w_S", "inv_d", "eps_id"):
            pb_out[k] = v[:, tis_perm].contiguous()
        elif k == "w_fl_T":
            pb_out[k] = v[:, tis_perm, :][:, :, tis_perm].contiguous()
        elif k == "k_mid_T":
            pb_out[k] = v.clone()
        elif k == "w_M":
            pb_out[k] = v[:, ap, :][:, :, tis_perm].contiguous()
        elif k == "adj_mask":
            from experiments.genomic_agent.spatial_local_kernel import unpack_u32_masks

            adj_u = unpack_u32_masks(v, n_src)[:, tis_perm, :][:, :, src_perm].contiguous()
            pb_out[k] = pack_u32_masks(adj_u, n_words).contiguous()
        elif k == "adj_bool":
            pb_out[k] = v[:, tis_perm, :][:, :, src_perm].contiguous()
        else:
            pb_out[k] = v.clone()
    return sb_out, pb_out


def step_kernel_fluid_trial_pytorch(
    *,
    b_size: int,
    trial_k: int,
    n_ticks_per_trial: int = 8,
    plastic: bool = True,
    freeze_mid: bool = False,
    omit_sensory: bool = False,
    deterministic_noise: bool = False,
    r_hit: float = 1.0,
    r_miss: float = -1.0,
    r_off: float = 0.0,
    x_trial: torch.Tensor,
    tgt_k: torch.Tensor,
    rdy_k: torch.Tensor,
    shuf_r_k: torch.Tensor | None,
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    out_bufs: dict[str, torch.Tensor],
    diag_accum: dict[str, torch.Tensor] | None = None,
    win_e0_start: int = 0,
    win_e0_end: int = 0,
    win_e1_start: int = 0,
    win_e1_end: int = 0,
) -> torch.Tensor:
    """Exact pure-FP32 PyTorch reference for `D` ticks of one stimulus trial."""
    space_dim = int(param_bufs["space_dim"])
    p_dim = int(param_bufs["port_dim"])
    n_mid = int(param_bufs["n_mid"])
    a_dim = int(param_bufs["action_dim"])
    n_tis = int(param_bufs["n_tis"])
    n_src = int(param_bufs["n_src"])
    use_fluid = bool(param_bufs["use_fluid"])
    use_np = bool(param_bufs["use_np"])
    d_ticks = int(n_ticks_per_trial)
    inv_dt_f = 1.0 / float(d_ticks)
    tau_h = float(param_bufs["tau_slow"]) * inv_dt_f
    keep_h = 1.0 - tau_h
    dev = state_bufs["h"].device

    pos_tis = param_bufs["pos_tis"]
    pos_src = param_bufs["pos_src"]
    d_fl = param_bufs["d_fl"]
    r_conn = param_bufs["r_conn"]
    w_s = param_bufs["w_S"]
    w_m = param_bufs["w_M"]
    inv_d = param_bufs["inv_d"]
    adj_bool = param_bufs["adj_bool"]
    eps_id = param_bufs["eps_id"]
    inv_two_r2 = 1.0 / (2.0 * r_conn * r_conn)

    # Precompute static geometry tensors for reference execution
    diff_ij = _wrap_diff(pos_tis[:, None, :, :], pos_tis[:, :, None, :])  # (B, N_tis, N_tis, D): vec(i -> j)
    d2_ij = (diff_ij * diff_ij).sum(dim=-1)
    eye_tt = torch.eye(n_tis, dtype=torch.bool, device=dev)[None, :, :]
    inv_dist_ij = torch.where((d2_ij > 1e-12) & (~eye_tt), torch.rsqrt(d2_ij.clamp_min(1e-12)), 0.0)
    u_ij = diff_ij * inv_dist_ij[..., None]  # (B, N_tis, N_tis, D)
    k_tt = torch.where(eye_tt, 0.0, torch.exp(-d2_ij * inv_two_r2[:, None, None]))
    d_max_pair = torch.maximum(d_fl[:, :, None], d_fl[:, None, :])
    w_ij = k_tt / d_max_pair.clamp_min(1e-8)

    k_mid_only = k_tt[:, :n_mid, :n_mid]
    k_mid_den = k_mid_only.sum(dim=-1).clamp_min(1e-8)  # (B, N_mid)

    # Unit vectors u_{j->i} from source j to tissue i (B, N_tis, N_src, D)
    diff_ji = _wrap_diff(pos_tis[:, :, None, :], pos_src[:, None, :, :])
    d2_ji = (diff_ji * diff_ji).sum(dim=-1)
    tis_i = torch.arange(n_tis, dtype=torch.long, device=dev)
    non_self = torch.ones((n_tis, n_src), dtype=torch.bool, device=dev)
    non_self[tis_i, p_dim + tis_i] = False
    inv_dist_ji = torch.where((d2_ji > 1e-12) & non_self[None, :, :], torch.rsqrt(d2_ji.clamp_min(1e-12)), 0.0)
    u_ji = diff_ji * inv_dist_ji[..., None]  # (B, N_tis, N_src, D)

    sigma_0 = param_bufs["sigma_0"]
    a_0 = param_bufs["a_0"]
    lr_0 = param_bufs["lr_0"]
    gamma_inh = param_bufs["gamma_inh"]
    rho_0 = param_bufs["rho_0"]
    nu = param_bufs["nu"]
    mu_v = param_bufs["mu_v"]
    c_s = param_bufs["c_s"]
    eta_f = param_bufs["eta_f"]
    g_valve = param_bufs["g_valve"]
    a_rho = param_bufs["a_rho"]
    a_omega = param_bufs["a_omega"]
    l_rho = param_bufs["l_rho"]
    gamma_rho = param_bufs["gamma_rho"]
    m_fl = param_bufs["flow_gate_mix"]
    w_cap = param_bufs["w_cap"]

    u_mem = state_bufs["u"]
    h = state_bufs["h"]
    b_vec = state_bufs["b"]
    h_ema = state_bufs["h_ema"]
    rho = state_bufs["rho"]
    vel = state_bufs["v"]
    v_0 = state_bufs["v_0"]
    reward_sum = state_bufs["reward_sum"]
    w_mat = state_bufs["W"]
    e_w = state_bufs["E_w"]

    x_in = torch.zeros((b_size, p_dim), dtype=torch.float32, device=dev) if omit_sensory else x_trial
    if deterministic_noise:
        eps = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
    else:
        eps_raw = rademacher_trial_pytorch(int(param_bufs["noise_seed"]), b_size, int(trial_k), eps_id)
        eps = torch.where(sigma_0[:, None] == 0.0, 0.0, eps_raw)

    e_w.zero_()
    e_b = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)

    pl_row = torch.ones((b_size, n_tis), dtype=torch.bool, device=dev)
    if freeze_mid:
        pl_row[:, :n_mid] = False
    pl_edge = adj_bool & pl_row[:, :, None]

    def _sum_tis_terms(t: torch.Tensor) -> torch.Tensor:
        # Exact split: sequential sum over mid + sorted_sum over M on dim=-1
        mid_acc = t[..., :n_mid].sum(dim=-1)
        mot_acc = sorted_sum_last(t[..., n_mid:])
        return mid_acc + mot_acc

    def _sum_src_terms(t: torch.Tensor) -> torch.Tensor:
        # Exact split: (sorted_sum_S + sum_mid) + sorted_sum_M on dim=-1
        s_acc = sorted_sum_last(t[..., :p_dim])
        mid_acc = t[..., p_dim : p_dim + n_mid].sum(dim=-1)
        m_acc = sorted_sum_last(t[..., p_dim + n_mid :])
        return (s_acc + mid_acc) + m_acc

    d_curl = 1.0 if space_dim == 2 else 3.0
    inv_sqrt_dcurl = 1.0 / math.sqrt(d_curl)
    rew_trial = torch.zeros((b_size,), dtype=torch.float32, device=dev)

    for tau in range(d_ticks):
        is_commit = (tau == d_ticks - 1)
        src_old = torch.cat([x_in, h], dim=1)  # (B, N_src)

        # Step A: Flow invariants & velocity/pressure gradients from (rho_old, v_old)
        if use_fluid:
            drho = rho - 1.0  # (B, N_tis)
            dv_pair = vel[:, None, :, :] - vel[:, :, None, :]  # (B, N_tis, N_tis, D): v_j - v_i
            dv_w = w_ij[..., None] * dv_pair
            gp_w = w_ij[..., None] * (rho[:, None, :] - rho[:, :, None])[..., None] * u_ij
            div_term = w_ij * (dv_pair * u_ij).sum(dim=-1)

            dv_acc = torch.stack([_sum_tis_terms(dv_w[..., d_i]) for d_i in range(space_dim)], dim=-1)
            gp_acc = torch.stack([_sum_tis_terms(gp_w[..., d_i]) for d_i in range(space_dim)], dim=-1)
            div_acc = _sum_tis_terms(div_term)

            if space_dim == 2:
                curl_z_term = w_ij * (u_ij[..., 0] * dv_pair[..., 1] - u_ij[..., 1] * dv_pair[..., 0])
                curl_z = _sum_tis_terms(curl_z_term)
                curl_norm_sq = curl_z * curl_z
            else:
                cx_t = w_ij * (u_ij[..., 1] * dv_pair[..., 2] - u_ij[..., 2] * dv_pair[..., 1])
                cy_t = w_ij * (u_ij[..., 2] * dv_pair[..., 0] - u_ij[..., 0] * dv_pair[..., 2])
                cz_t = w_ij * (u_ij[..., 0] * dv_pair[..., 1] - u_ij[..., 1] * dv_pair[..., 0])
                cx = _sum_tis_terms(cx_t)
                cy = _sum_tis_terms(cy_t)
                cz = _sum_tis_terms(cz_t)
                curl_norm_sq = cx * cx + cy * cy + cz * cz

            omega = torch.sqrt(curl_norm_sq) * inv_sqrt_dcurl
            alpha_i = ALPHA_MIN + (1.0 - ALPHA_MIN) * torch.sigmoid(
                a_0[:, None] + a_rho[:, None] * drho + a_omega[:, None] * omega
            )
        else:
            drho = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
            dv_acc = None
            gp_acc = None
            div_acc = None
            curl_norm_sq = None
            alpha_i = (ALPHA_MIN + (1.0 - ALPHA_MIN) * torch.sigmoid(a_0))[:, None].expand(b_size, n_tis)

        # Step B: Uniform membrane integration
        w_src_terms = w_mat * src_old[:, None, :]
        syn = _sum_src_terms(w_src_terms)
        drive = syn + b_vec + gamma_rho[:, None] * drho + sigma_0[:, None] * eps
        u_cur = (1.0 - alpha_i) * u_mem + alpha_i * drive
        f_lat = torch.clamp_min(torch.tanh(u_cur), 0.0)

        # Step C: Unified bounded firing-mean lateral competition & PosTanh (zero motor privilege)
        lat_mid = (k_mid_only * f_lat[:, None, :n_mid]).sum(dim=-1) / k_mid_den  # (B, N_mid)
        m_flat = f_lat[:, n_mid:]  # (B, A)
        lat_m_list = []
        m_denom = float(max(1, a_dim - 1))
        for m_i in range(a_dim):
            others = torch.cat([m_flat[:, :m_i], m_flat[:, m_i + 1 :]], dim=-1)
            lat_m_list.append(sorted_sum_last(others) / m_denom)
        lat_m = torch.stack(lat_m_list, dim=-1) if a_dim > 1 else torch.zeros_like(m_flat)
        lat_all = torch.cat([lat_mid, lat_m], dim=-1)

        u_net = u_cur - gamma_inh[:, None] * lat_all
        h_new = torch.clamp_min(torch.tanh(u_net), 0.0)

        u_out_m = u_net[:, n_mid:]
        act_cur = torch.argmax(u_out_m, dim=-1).to(torch.int64)

        if is_commit:
            out_bufs["logits"].copy_(u_out_m)
            out_bufs["action"].copy_(act_cur)
            rew_trial = torch.where(
                rdy_k,
                torch.where(act_cur == tgt_k, float(r_hit), float(r_miss)),
                float(r_off),
            )
            reward_sum.add_(rew_trial)
            r_mod = rew_trial if shuf_r_k is None else shuf_r_k
            if plastic:
                delta = torch.clamp(r_mod - v_0, -3.0, 3.0)
                v_0.copy_(torch.clamp(v_0 + V_LR * delta, -4.0, 4.0))
            else:
                delta = torch.zeros_like(v_0)
        else:
            delta = torch.zeros_like(v_0)

        # Step D: 1-Step Symplectic Kernel Fluid
        if use_fluid:
            assert dv_acc is not None and gp_acc is not None
            push_terms = w_src_terms[..., None] * u_ji  # (B, N_tis, N_src, D)
            push_sum = torch.stack([_sum_src_terms(push_terms[..., d_i]) for d_i in range(space_dim)], dim=-1)
            f_push = (h_new * inv_d)[:, :, None] * push_sum

            v_star = (
                (1.0 - nu)[:, None, None] * (vel + mu_v[:, None, None] * dv_acc)
                - c_s[:, None, None] * gp_acc
                + eta_f[:, None, None] * f_push
            )
            v_norm_s = torch.sqrt((v_star * v_star).sum(dim=-1))
            v_new = torch.tanh(v_norm_s)[..., None] * v_star / (v_norm_s[..., None] + 1e-6)

            # Advection + diffusion transfer rates
            dot_out = (v_new[:, :, None, :] * u_ij).sum(dim=-1)  # (B, N_tis, N_tis)
            dot_in = (v_new[:, None, :, :] * (-u_ij)).sum(dim=-1)
            out_terms = rho[:, :, None] * 0.25 * w_ij * (1.0 + torch.tanh(dot_out))
            in_terms = rho[:, None, :] * 0.25 * w_ij * (1.0 + torch.tanh(dot_in))
            out_flux = _sum_tis_terms(out_terms)
            in_flux = _sum_tis_terms(in_terms)

            if is_commit:
                m_prob = torch.zeros_like(u_out_m)
                m_prob.scatter_(1, act_cur[:, None], 1.0)
            else:
                max_um = u_out_m.max(dim=-1, keepdim=True).values
                exp_um = torch.exp(u_out_m - max_um)
                sum_um = sorted_sum_last(exp_um).clamp_min(1e-8)
                m_prob = exp_um / sum_um[:, None]

            s_m = sorted_sum_last(m_prob[:, None, :] * w_m.permute(0, 2, 1))  # (B, N_tis)
            g_eff = torch.clamp(g_valve[:, None] * float(n_tis) * s_m, max=SINK_CAP)
            sink = g_eff * rho
            q_tot = _sum_tis_terms(sink)
            ret = q_tot[:, None] * w_s
            rho_new = rho + in_flux - out_flux - sink + ret
        else:
            v_new = vel
            rho_new = rho

        # Step E: Per-trial trace & h_ema (+ fused Step F on commit)
        if plastic:
            pre_src = src_old - h_ema  # (B, N_src)
            if use_np:
                fp_mid = torch.where(u_net[:, :n_mid] > 0.0, 1.0 - h_new[:, :n_mid] * h_new[:, :n_mid], 0.0)
                fp_all = torch.cat([fp_mid, torch.ones((b_size, a_dim), dtype=torch.float32, device=dev)], dim=-1)
                post = eps * fp_all
            else:
                u_bar_mid = (k_mid_only * u_net[:, None, :n_mid]).sum(dim=-1) / k_mid_den
                u_bar_m = (sorted_sum_last(u_out_m) / float(a_dim))[:, None].expand(b_size, a_dim)
                u_bar = torch.cat([u_bar_mid, u_bar_m], dim=-1)
                post = torch.tanh(u_net - u_bar)

            if use_fluid:
                v_norm_n = torch.sqrt((v_new * v_new).sum(dim=-1))  # (B, N_tis)
                inv_vn = 1.0 / (v_norm_n + V_EPS)
                align = torch.clamp_min((v_new[:, :, None, :] * u_ji).sum(dim=-1) * inv_vn[:, :, None], 0.0)
                g_ij = (1.0 - m_fl)[:, None, None] + m_fl[:, None, None] * align
                g_bi = (1.0 - m_fl)[:, None] + m_fl[:, None] * (v_norm_n * inv_vn)
            else:
                g_ij = torch.ones((b_size, n_tis, n_src), dtype=torch.float32, device=dev)
                g_bi = torch.ones((b_size, n_tis), dtype=torch.float32, device=dev)

            e_b = e_b + inv_dt_f * g_bi * post
            e_w_cur = e_w + inv_dt_f * g_ij * (post[:, :, None] * pre_src[:, None, :])

            if is_commit:
                lr_i = lr_0[:, None] * torch.clamp(1.0 + l_rho[:, None] * drho, 0.1, 3.0) if use_fluid else lr_0[:, None]
                step_i = lr_i * inv_d * delta[:, None]
                keep_b = torch.clamp_min(1.0 - rho_0[:, None] * g_bi, 0.05)
                b_upd = torch.clamp(keep_b * b_vec + step_i * e_b, -w_cap[:, None], w_cap[:, None])
                b_vec.copy_(torch.where(pl_row, b_upd, b_vec))

                keep_w = torch.clamp_min(1.0 - rho_0[:, None, None] * g_ij, 0.05)
                w_upd = torch.clamp(keep_w * w_mat + step_i[:, :, None] * e_w_cur, -w_cap[:, None, None], w_cap[:, None, None])
                w_mat.copy_(torch.where(pl_edge, w_upd, w_mat))
            else:
                e_w.copy_(e_w_cur)

        u_mem.copy_(u_cur)
        h.copy_(h_new)
        if use_fluid:
            vel.copy_(v_new)
            rho.copy_(rho_new)

        src_next = torch.cat([x_in, h], dim=1)
        h_ema.copy_(keep_h * h_ema + tau_h * src_next)

        if diag_accum is not None and is_commit:
            ah = torch.abs(h)
            diag_accum["h_abs_sum"].add_(ah)
            if int(win_e0_start) <= int(trial_k) < int(win_e0_end):
                diag_accum["h_e0"].add_(h)
                diag_accum["h_abs_e0"].add_(ah)
            if int(win_e1_start) <= int(trial_k) < int(win_e1_end):
                diag_accum["h_e1"].add_(h)
                diag_accum["h_abs_e1"].add_(ah)
            if use_fluid:
                assert div_acc is not None and curl_norm_sq is not None
                rho_mean = (rho[:, :n_mid].sum(dim=-1) + sorted_sum_last(rho[:, n_mid:])) / float(n_tis)
                drift = torch.abs(rho_mean - 1.0)
                diag_accum["mass_drift_max"].copy_(torch.maximum(diag_accum["mass_drift_max"], drift))
                min_r = rho.min(dim=-1).values
                diag_accum["min_rho"].copy_(torch.minimum(diag_accum["min_rho"], min_r))

                dr_new = rho - 1.0
                dr_mean = dr_new.mean(dim=-1, keepdim=True)
                dr_std = torch.sqrt(((dr_new - dr_mean) ** 2).mean(dim=-1))
                diag_accum["drho_std_sum"].add_(dr_std)

                x_c = pos_tis[..., 0]
                x_mean = x_c.mean(dim=-1, keepdim=True)
                cov = ((x_c - x_mean) * (dr_new - dr_mean)).mean(dim=-1)
                sx = torch.sqrt(((x_c - x_mean) ** 2).mean(dim=-1)).clamp_min(1e-8)
                corr_x = cov / (sx * dr_std.clamp_min(1e-8))
                diag_accum["corr_x_drho_sum"].add_(corr_x)

                vn = torch.sqrt((vel * vel).sum(dim=-1)).mean(dim=-1)
                diag_accum["v_norm_sum"].add_(vn)
                diag_accum["vx_mean_sum"].add_(vel[..., 0].mean(dim=-1))
                diag_accum["omega_sq_sum"].add_(curl_norm_sq.mean(dim=-1))
                diag_accum["div_sq_sum"].add_((div_acc * div_acc).mean(dim=-1))

    out_bufs["value"].copy_(v_0)
    return rew_trial


def _make_kernel_fluid_rollout_src(
    space_dim: int,
    n_words: int,
    a_cap: int,
    p_cap: int,
    use_fluid: int,
    use_np: int,
) -> str:
    blk_t = int(n_words) * 32
    min_blk = (
        8 if (blk_t == 96 and not use_fluid)
        else (6 if blk_t == 96
        else (6 if (blk_t == 128 and not use_fluid)
        else (4 if blk_t == 128 else (4 if not use_fluid else 3))))
    )
    max_n_src = blk_t
    max_n_tis = blk_t
    return f"""
#define DIM {int(space_dim)}
#define W_CNT {int(n_words)}
#define BLK_T {int(blk_t)}
#define MIN_BLK {int(min_blk)}
#define MAX_N_SRC {int(max_n_src)}
#define MAX_N_TIS {int(max_n_tis)}
#define A_CAP {int(a_cap)}
#define P_CAP {int(p_cap)}
#define USE_FLUID {int(use_fluid)}
#define USE_NP {int(use_np)}
""" + r"""
__device__ __forceinline__ float clip_f(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}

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

__device__ __forceinline__ float sorted_sum_buf(float* vals, int count) {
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

__device__ __forceinline__ float rademacher_trial(unsigned int seed, int b, int k_idx, int eid) {
    unsigned int h = seed * 747796405u + 2891336453u;
    h ^= ((unsigned int)b * 1664525u) ^ ((unsigned int)k_idx * 1013904223u) ^ ((unsigned int)eid * 374761393u);
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return ((h >> 31u) & 1u) ? 1.0f : -1.0f;
}

extern "C" __global__ void __launch_bounds__(BLK_T, MIN_BLK) kernel_fluid_rollout_fused_kernel(
    int B,
    int b_unit,
    int P,
    int N_mid,
    int A,
    int N_tis,
    int N_src,
    int D_ticks,
    int k_start,
    int k_end,
    int plastic,
    int freeze_mid,
    int omit_sensory,
    int det_noise,
    int has_shuffled,
    int record_metrics,
    int collect_diagnostics,
    int win_e0_start,
    int win_e0_end,
    int win_e1_start,
    int win_e1_end,
    unsigned int noise_seed,
    float tau_slow,
    float v_lr,
    float v_eps,
    float alpha_min,
    float sink_cap,
    float r_hit,
    float r_miss,
    float r_off,
    const float* __restrict__ obs_unit,
    const long long* __restrict__ tgt_unit,
    const unsigned char* __restrict__ rdy_unit,
    const float* __restrict__ shuffled_rewards,
    float* __restrict__ u_mem,
    float* __restrict__ h,
    float* __restrict__ b_vec,
    float* __restrict__ h_ema,
    float* __restrict__ rho,
    float* __restrict__ vel,
    float* __restrict__ v_0,
    float* __restrict__ reward_sum,
    float* __restrict__ W_T,
    float* __restrict__ E_T,
    const float* __restrict__ pos_src_arr,
    const float* __restrict__ w_fl_T_arr,
    const float* __restrict__ k_mid_T_arr,
    const float* __restrict__ w_S_arr,
    const float* __restrict__ w_M_arr,
    const float* __restrict__ inv_d_arr,
    const unsigned int* __restrict__ adj_mask_arr,
    const int* __restrict__ eps_id_arr,
    const float* __restrict__ sigma_0_arr,
    const float* __restrict__ a_0_arr,
    const float* __restrict__ lr_0_arr,
    const float* __restrict__ gamma_inh_arr,
    const float* __restrict__ rho_0_arr,
    const float* __restrict__ nu_arr,
    const float* __restrict__ mu_v_arr,
    const float* __restrict__ c_s_arr,
    const float* __restrict__ eta_f_arr,
    const float* __restrict__ g_valve_arr,
    const float* __restrict__ a_rho_arr,
    const float* __restrict__ a_omega_arr,
    const float* __restrict__ l_rho_arr,
    const float* __restrict__ gamma_rho_arr,
    const float* __restrict__ flow_mix_arr,
    const float* __restrict__ w_cap_arr,
    long long* __restrict__ out_action,
    float* __restrict__ out_logits,
    float* __restrict__ out_value,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht,
    float* __restrict__ diag_h_abs_sum,
    float* __restrict__ diag_h_e0,
    float* __restrict__ diag_h_e1,
    float* __restrict__ diag_h_abs_e0,
    float* __restrict__ diag_h_abs_e1,
    float* __restrict__ diag_mass_drift_max,
    float* __restrict__ diag_min_rho,
    float* __restrict__ diag_drho_std_sum,
    float* __restrict__ diag_corr_x_drho_sum,
    float* __restrict__ diag_v_norm_sum,
    float* __restrict__ diag_vx_mean_sum,
    float* __restrict__ diag_omega_sq_sum,
    float* __restrict__ diag_div_sq_sum
) {
    int b = (int)blockIdx.x;
    if (b >= B) {
        return;
    }
    int tid = (int)threadIdx.x;
    int w_id = b % b_unit;
    int active_tis = (tid < N_tis);
    int active_src = (tid < N_src);
    int is_mid = (tid < N_mid);
    int is_out = (tid >= N_mid && tid < N_tis);

    float inv_dt_f = 1.0f / (float)D_ticks;
    float tau_h = tau_slow * inv_dt_f;
    float keep_h = 1.0f - tau_h;

    __shared__ float sh_px[MAX_N_SRC];
    __shared__ float sh_py[MAX_N_SRC];
#if DIM == 3
    __shared__ float sh_pz[MAX_N_SRC];
#endif
    __shared__ float sh_src[MAX_N_SRC];
    __shared__ float sh_hema[MAX_N_SRC];
    __shared__ float sh_flat[MAX_N_TIS];
    __shared__ float sh_out_u[A_CAP];
    __shared__ float sh_sort_s[BLK_T * P_CAP];

#if USE_FLUID
    __shared__ float sh_ws[MAX_N_TIS];
    __shared__ float sh_rho[MAX_N_TIS];
    __shared__ float sh_vx[MAX_N_TIS];
    __shared__ float sh_vy[MAX_N_TIS];
#if DIM == 3
    __shared__ float sh_vz[MAX_N_TIS];
#endif
    __shared__ float sh_sink[MAX_N_TIS];
    __shared__ float sh_m_p[A_CAP];
    __shared__ float sh_Q;
    __shared__ float sh_diag_buf[MAX_N_TIS];
    __shared__ float sh_diag_aux[MAX_N_TIS];
    __shared__ float sh_diag_aux2[MAX_N_TIS];
#endif

#if !USE_NP
    __shared__ float sh_unet[MAX_N_TIS];
#endif

    __shared__ float sh_v0_cur;
    __shared__ float sh_r_sum;
    __shared__ float sh_delta;
    __shared__ int sh_tgt;
    __shared__ int sh_rdy;
    __shared__ int sh_best_m;

    float sig0_b = sigma_0_arr[b];
    float a0_b = a_0_arr[b];
    float lr0_b = lr_0_arr[b];
    float ginh_b = gamma_inh_arr[b];
    float rho0_b = rho_0_arr[b];
    float w_cap_b = w_cap_arr[b];

#if USE_FLUID
    float nu_b = nu_arr[b];
    float muv_b = mu_v_arr[b];
    float cs_b = c_s_arr[b];
    float etaf_b = eta_f_arr[b];
    float gvalve_b = g_valve_arr[b];
    float arho_b = a_rho_arr[b];
    float aom_b = a_omega_arr[b];
    float lrho_b = l_rho_arr[b];
    float grho_b = gamma_rho_arr[b];
    float mfl_b = flow_mix_arr[b];
#endif

    if (tid == 0) {
        sh_v0_cur = v_0[b];
        sh_r_sum = reward_sum[b];
    }

    int idx_tis = b * N_tis + tid;
    int idx_src = b * N_src + tid;

    if (active_src) {
        int pbase = (b * N_src + tid) * DIM;
        sh_px[tid] = pos_src_arr[pbase + 0];
        sh_py[tid] = pos_src_arr[pbase + 1];
#if DIM == 3
        sh_pz[tid] = pos_src_arr[pbase + 2];
#endif
        sh_hema[tid] = h_ema[idx_src];
    }
    float hema_src = (active_src) ? sh_hema[tid] : 0.0f;

    float u_i = 0.0f;
    float h_i = 0.0f;
    float b_i = 0.0f;
    float inv_d_i = 0.0f;
    float k_mid_den_i = 1.0f;
    float self_px = 0.0f;
    float self_py = 0.0f;
#if DIM == 3
    float self_pz = 0.0f;
#endif
    int eid_i = tid;

#if USE_FLUID
    float rho_i = 1.0f;
    float vx_i = 0.0f;
    float vy_i = 0.0f;
#if DIM == 3
    float vz_i = 0.0f;
#endif
    const float* w_M_b = w_M_arr + (size_t)b * (size_t)A * (size_t)N_tis;
#endif

    unsigned int mw0 = 0u, mw1 = 0u, mw2 = 0u;
#if W_CNT >= 4
    unsigned int mw3 = 0u;
#endif
#if W_CNT >= 5
    unsigned int mw4 = 0u;
#endif

    if (active_tis) {
        u_i = u_mem[idx_tis];
        h_i = h[idx_tis];
        b_i = b_vec[idx_tis];
        inv_d_i = inv_d_arr[idx_tis];
        eid_i = eps_id_arr[idx_tis];
        sh_src[P + tid] = h_i;

        int abase = idx_tis * W_CNT;
        mw0 = adj_mask_arr[abase + 0];
        mw1 = adj_mask_arr[abase + 1];
        mw2 = adj_mask_arr[abase + 2];
#if W_CNT >= 4
        mw3 = adj_mask_arr[abase + 3];
#endif
#if W_CNT >= 5
        mw4 = adj_mask_arr[abase + 4];
#endif

#if USE_FLUID
        sh_ws[tid] = w_S_arr[idx_tis];
        rho_i = rho[idx_tis];
        sh_rho[tid] = rho_i;
        int vbase = idx_tis * DIM;
        vx_i = vel[vbase + 0];
        vy_i = vel[vbase + 1];
        sh_vx[tid] = vx_i;
        sh_vy[tid] = vy_i;
#if DIM == 3
        vz_i = vel[vbase + 2];
        sh_vz[tid] = vz_i;
#endif
#endif
    }

    float* W_T_b = W_T + (size_t)b * (size_t)N_src * (size_t)N_tis;
    float* E_T_b = E_T + (size_t)b * (size_t)N_src * (size_t)N_tis;
    const float* k_mid_T_b = k_mid_T_arr + (size_t)b * (size_t)N_mid * (size_t)N_mid;
#if USE_FLUID
    const float* w_fl_T_b = w_fl_T_arr + (size_t)b * (size_t)N_tis * (size_t)N_tis;
#endif

    __syncthreads();

    if (active_tis) {
        self_px = sh_px[P + tid];
        self_py = sh_py[P + tid];
#if DIM == 3
        self_pz = sh_pz[P + tid];
#endif
        if (is_mid) {
            float kd = 0.0f;
            for (int j = 0; j < N_mid; ++j) {
                kd += k_mid_T_b[j * N_mid + tid];
            }
            k_mid_den_i = fmaxf(kd, 1e-8f);
        }
    }

    int row_pl = active_tis && plastic && (!freeze_mid || is_out);
    int sort_s_off = tid * P_CAP;
    unsigned int mask_s_bits = (P < 32) ? ((1u << P) - 1u) : 0xFFFFFFFFu;
    float d_curl_f = (DIM == 2) ? 1.0f : 3.0f;
    float inv_sqrt_dcurl = rsqrtf(d_curl_f);

    float eps_i = 0.0f;
    float eb_i = 0.0f;

    int t_start = k_start * D_ticks;
    int t_end = k_end * D_ticks;

    for (int t_idx = t_start; t_idx < t_end; ++t_idx) {
        int k = t_idx / D_ticks;
        int tau = t_idx - k * D_ticks;
        int is_commit = (tau == D_ticks - 1);

        if (tau == 0) {
            if (tid == 0) {
                int r_idx = k * b_unit + w_id;
                sh_tgt = (int)tgt_unit[r_idx];
                sh_rdy = (int)rdy_unit[r_idx];
            }
            if (tid < P) {
                sh_src[tid] = (omit_sensory) ? 0.0f : obs_unit[(k * b_unit + w_id) * P + tid];
            }
            if (active_tis) {
                if (!det_noise && sig0_b != 0.0f) {
                    eps_i = rademacher_trial(noise_seed, b, k, eid_i);
                } else {
                    eps_i = 0.0f;
                }
                eb_i = 0.0f;
            }
            __syncthreads();
        }

        // Step A: Fluid invariants & velocity/pressure gradients from (rho_old, v_old)
        float drho_i = 0.0f;
        float alpha_i = 0.0f;
#if USE_FLUID
        float dvx_i = 0.0f, dvy_i = 0.0f, gpx_i = 0.0f, gpy_i = 0.0f;
#if DIM == 3
        float dvz_i = 0.0f, gpz_i = 0.0f;
#endif
        float div_i = 0.0f;
        float curl_norm_sq_i = 0.0f;

        if (active_tis) {
            drho_i = rho_i - 1.0f;

            float dvx_mid = 0.0f, dvy_mid = 0.0f;
            float gpx_mid = 0.0f, gpy_mid = 0.0f;
            float div_mid = 0.0f;
            float curlz_mid = 0.0f;
#if DIM == 3
            float dvz_mid = 0.0f, gpz_mid = 0.0f;
            float curlx_mid = 0.0f, curly_mid = 0.0f;
#endif

#pragma unroll 1
            for (int j = 0; j < N_mid; ++j) {
                float w_ij = w_fl_T_b[j * N_tis + tid];
                float dx = sh_px[P + j] - self_px;
                float dy = wrap_period(sh_py[P + j] - self_py);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(sh_pz[P + j] - self_pz);
                d2 += dz * dz;
#endif
                float inv_dist = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float ux = dx * inv_dist;
                float uy = dy * inv_dist;
                float dvx = sh_vx[j] - vx_i;
                float dvy = sh_vy[j] - vy_i;
                float dr = sh_rho[j] - rho_i;

                dvx_mid += w_ij * dvx;
                dvy_mid += w_ij * dvy;
                gpx_mid += w_ij * dr * ux;
                gpy_mid += w_ij * dr * uy;
#if DIM == 2
                div_mid += w_ij * (dvx * ux + dvy * uy);
                curlz_mid += w_ij * (ux * dvy - uy * dvx);
#else
                float uz = dz * inv_dist;
                float dvz = sh_vz[j] - vz_i;
                dvz_mid += w_ij * dvz;
                gpz_mid += w_ij * dr * uz;
                div_mid += w_ij * (dvx * ux + dvy * uy + dvz * uz);
                curlx_mid += w_ij * (uy * dvz - uz * dvy);
                curly_mid += w_ij * (uz * dvx - ux * dvz);
                curlz_mid += w_ij * (ux * dvy - uy * dvx);
#endif
            }

            // Motor tail (only A<=4 nodes): stage (w_ij, ux, uy, uz) in free sh_sort_s slots [0..15]
#pragma unroll 1
            for (int m = 0; m < A; ++m) {
                int base_m = sort_s_off + m * 4;
                int j = N_mid + m;
                if (j == tid) {
                    sh_sort_s[base_m + 0] = 0.0f;
                    sh_sort_s[base_m + 1] = 0.0f;
                    sh_sort_s[base_m + 2] = 0.0f;
                    sh_sort_s[base_m + 3] = 0.0f;
                    continue;
                }
                float w_ij = w_fl_T_b[j * N_tis + tid];
                float dx = sh_px[P + j] - self_px;
                float dy = wrap_period(sh_py[P + j] - self_py);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(sh_pz[P + j] - self_pz);
                d2 += dz * dz;
#endif
                float inv_dist = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                sh_sort_s[base_m + 0] = w_ij;
                sh_sort_s[base_m + 1] = dx * inv_dist;
                sh_sort_s[base_m + 2] = dy * inv_dist;
#if DIM == 3
                sh_sort_s[base_m + 3] = dz * inv_dist;
#else
                sh_sort_s[base_m + 3] = 0.0f;
#endif
            }
            float vx_0 = (0 < A && N_mid + 0 != tid) ? (sh_vx[N_mid + 0] - vx_i) : 0.0f;
            float vx_1 = (1 < A && N_mid + 1 != tid) ? (sh_vx[N_mid + 1] - vx_i) : 0.0f;
            float vx_2 = (2 < A && N_mid + 2 != tid) ? (sh_vx[N_mid + 2] - vx_i) : 0.0f;
            float vx_3 = (3 < A && N_mid + 3 != tid) ? (sh_vx[N_mid + 3] - vx_i) : 0.0f;
            dvx_i = dvx_mid + sorted_sum4(
                sh_sort_s[sort_s_off + 0] * vx_0,
                sh_sort_s[sort_s_off + 4] * vx_1,
                sh_sort_s[sort_s_off + 8] * vx_2,
                sh_sort_s[sort_s_off + 12] * vx_3
            );
            float vy_0 = (0 < A && N_mid + 0 != tid) ? (sh_vy[N_mid + 0] - vy_i) : 0.0f;
            float vy_1 = (1 < A && N_mid + 1 != tid) ? (sh_vy[N_mid + 1] - vy_i) : 0.0f;
            float vy_2 = (2 < A && N_mid + 2 != tid) ? (sh_vy[N_mid + 2] - vy_i) : 0.0f;
            float vy_3 = (3 < A && N_mid + 3 != tid) ? (sh_vy[N_mid + 3] - vy_i) : 0.0f;
            dvy_i = dvy_mid + sorted_sum4(
                sh_sort_s[sort_s_off + 0] * vy_0,
                sh_sort_s[sort_s_off + 4] * vy_1,
                sh_sort_s[sort_s_off + 8] * vy_2,
                sh_sort_s[sort_s_off + 12] * vy_3
            );
            float dr_0 = (0 < A && N_mid + 0 != tid) ? (sh_rho[N_mid + 0] - rho_i) : 0.0f;
            float dr_1 = (1 < A && N_mid + 1 != tid) ? (sh_rho[N_mid + 1] - rho_i) : 0.0f;
            float dr_2 = (2 < A && N_mid + 2 != tid) ? (sh_rho[N_mid + 2] - rho_i) : 0.0f;
            float dr_3 = (3 < A && N_mid + 3 != tid) ? (sh_rho[N_mid + 3] - rho_i) : 0.0f;
            gpx_i = gpx_mid + sorted_sum4(
                sh_sort_s[sort_s_off + 0] * dr_0 * sh_sort_s[sort_s_off + 1],
                sh_sort_s[sort_s_off + 4] * dr_1 * sh_sort_s[sort_s_off + 5],
                sh_sort_s[sort_s_off + 8] * dr_2 * sh_sort_s[sort_s_off + 9],
                sh_sort_s[sort_s_off + 12] * dr_3 * sh_sort_s[sort_s_off + 13]
            );
            gpy_i = gpy_mid + sorted_sum4(
                sh_sort_s[sort_s_off + 0] * dr_0 * sh_sort_s[sort_s_off + 2],
                sh_sort_s[sort_s_off + 4] * dr_1 * sh_sort_s[sort_s_off + 6],
                sh_sort_s[sort_s_off + 8] * dr_2 * sh_sort_s[sort_s_off + 10],
                sh_sort_s[sort_s_off + 12] * dr_3 * sh_sort_s[sort_s_off + 14]
            );
            float curlz = curlz_mid + sorted_sum4(
                sh_sort_s[sort_s_off + 0] * (sh_sort_s[sort_s_off + 1] * vy_0 - sh_sort_s[sort_s_off + 2] * vx_0),
                sh_sort_s[sort_s_off + 4] * (sh_sort_s[sort_s_off + 5] * vy_1 - sh_sort_s[sort_s_off + 6] * vx_1),
                sh_sort_s[sort_s_off + 8] * (sh_sort_s[sort_s_off + 9] * vy_2 - sh_sort_s[sort_s_off + 10] * vx_2),
                sh_sort_s[sort_s_off + 12] * (sh_sort_s[sort_s_off + 13] * vy_3 - sh_sort_s[sort_s_off + 14] * vx_3)
            );
#if DIM == 2
            div_i = div_mid + sorted_sum4(
                sh_sort_s[sort_s_off + 0] * (vx_0 * sh_sort_s[sort_s_off + 1] + vy_0 * sh_sort_s[sort_s_off + 2]),
                sh_sort_s[sort_s_off + 4] * (vx_1 * sh_sort_s[sort_s_off + 5] + vy_1 * sh_sort_s[sort_s_off + 6]),
                sh_sort_s[sort_s_off + 8] * (vx_2 * sh_sort_s[sort_s_off + 9] + vy_2 * sh_sort_s[sort_s_off + 10]),
                sh_sort_s[sort_s_off + 12] * (vx_3 * sh_sort_s[sort_s_off + 13] + vy_3 * sh_sort_s[sort_s_off + 14])
            );
            curl_norm_sq_i = curlz * curlz;
#else
            float vz_0 = (0 < A && N_mid + 0 != tid) ? (sh_vz[N_mid + 0] - vz_i) : 0.0f;
            float vz_1 = (1 < A && N_mid + 1 != tid) ? (sh_vz[N_mid + 1] - vz_i) : 0.0f;
            float vz_2 = (2 < A && N_mid + 2 != tid) ? (sh_vz[N_mid + 2] - vz_i) : 0.0f;
            float vz_3 = (3 < A && N_mid + 3 != tid) ? (sh_vz[N_mid + 3] - vz_i) : 0.0f;
            dvz_i = dvz_mid + sorted_sum4(
                sh_sort_s[sort_s_off + 0] * vz_0,
                sh_sort_s[sort_s_off + 4] * vz_1,
                sh_sort_s[sort_s_off + 8] * vz_2,
                sh_sort_s[sort_s_off + 12] * vz_3
            );
            gpz_i = gpz_mid + sorted_sum4(
                sh_sort_s[sort_s_off + 0] * dr_0 * sh_sort_s[sort_s_off + 3],
                sh_sort_s[sort_s_off + 4] * dr_1 * sh_sort_s[sort_s_off + 7],
                sh_sort_s[sort_s_off + 8] * dr_2 * sh_sort_s[sort_s_off + 11],
                sh_sort_s[sort_s_off + 12] * dr_3 * sh_sort_s[sort_s_off + 15]
            );
            div_i = div_mid + sorted_sum4(
                sh_sort_s[sort_s_off + 0] * (vx_0 * sh_sort_s[sort_s_off + 1] + vy_0 * sh_sort_s[sort_s_off + 2] + vz_0 * sh_sort_s[sort_s_off + 3]),
                sh_sort_s[sort_s_off + 4] * (vx_1 * sh_sort_s[sort_s_off + 5] + vy_1 * sh_sort_s[sort_s_off + 6] + vz_1 * sh_sort_s[sort_s_off + 7]),
                sh_sort_s[sort_s_off + 8] * (vx_2 * sh_sort_s[sort_s_off + 9] + vy_2 * sh_sort_s[sort_s_off + 10] + vz_2 * sh_sort_s[sort_s_off + 11]),
                sh_sort_s[sort_s_off + 12] * (vx_3 * sh_sort_s[sort_s_off + 13] + vy_3 * sh_sort_s[sort_s_off + 14] + vz_3 * sh_sort_s[sort_s_off + 15])
            );
            float curlx = curlx_mid + sorted_sum4(
                sh_sort_s[sort_s_off + 0] * (sh_sort_s[sort_s_off + 2] * vz_0 - sh_sort_s[sort_s_off + 3] * vy_0),
                sh_sort_s[sort_s_off + 4] * (sh_sort_s[sort_s_off + 6] * vz_1 - sh_sort_s[sort_s_off + 7] * vy_1),
                sh_sort_s[sort_s_off + 8] * (sh_sort_s[sort_s_off + 10] * vz_2 - sh_sort_s[sort_s_off + 11] * vy_2),
                sh_sort_s[sort_s_off + 12] * (sh_sort_s[sort_s_off + 14] * vz_3 - sh_sort_s[sort_s_off + 15] * vy_3)
            );
            float curly = curly_mid + sorted_sum4(
                sh_sort_s[sort_s_off + 0] * (sh_sort_s[sort_s_off + 3] * vx_0 - sh_sort_s[sort_s_off + 1] * vz_0),
                sh_sort_s[sort_s_off + 4] * (sh_sort_s[sort_s_off + 7] * vx_1 - sh_sort_s[sort_s_off + 5] * vz_1),
                sh_sort_s[sort_s_off + 8] * (sh_sort_s[sort_s_off + 11] * vx_2 - sh_sort_s[sort_s_off + 9] * vz_2),
                sh_sort_s[sort_s_off + 12] * (sh_sort_s[sort_s_off + 15] * vx_3 - sh_sort_s[sort_s_off + 13] * vz_3)
            );
            curl_norm_sq_i = curlx * curlx + curly * curly + curlz * curlz;
#endif
            float omega_i = sqrtf(curl_norm_sq_i) * inv_sqrt_dcurl;
            float a_lin = a0_b + arho_b * drho_i + aom_b * omega_i;
            alpha_i = alpha_min + (1.0f - alpha_min) / (1.0f + expf(-a_lin));
        }
#else
        if (active_tis) {
            alpha_i = alpha_min + (1.0f - alpha_min) / (1.0f + expf(-a0_b));
        }
#endif

        // Step B: Uniform membrane integration across mid and M
        if (active_tis) {
            // S slice: j in [0, P)
            int cnt_s = 0;
            unsigned int ms = mw0 & mask_s_bits;
            while (ms) {
                int bit = __ffs((int)ms) - 1;
                ms &= ms - 1u;
                sh_sort_s[sort_s_off + cnt_s] = W_T_b[bit * N_tis + tid] * sh_src[bit];
                ++cnt_s;
            }
            float syn_s = sorted_sum_buf(&sh_sort_s[sort_s_off], cnt_s);

            // Merged mid + motor slices in a single pass over W_CNT
            float syn_mid = 0.0f;
            float syn_m0 = 0.0f, syn_m1 = 0.0f, syn_m2 = 0.0f, syn_m3 = 0.0f;
            int mid_end = P + N_mid;
            for (int w = 0; w < W_CNT; ++w) {
                unsigned int mw = (w == 0) ? (mw0 & ~mask_s_bits) : ((w == 1) ? mw1 : ((w == 2) ? mw2 :
#if W_CNT >= 4
                    ((w == 3) ? mw3 :
#if W_CNT >= 5
                    mw4
#else
                    0u
#endif
                    )
#else
                    0u
#endif
                ));
                int base_j = w * 32;
                while (mw) {
                    int bit = __ffs((int)mw) - 1;
                    mw &= mw - 1u;
                    int j = base_j + bit;
                    if (j < N_src) {
                        float wh = W_T_b[j * N_tis + tid] * sh_src[j];
                        if (j < mid_end) {
                            syn_mid += wh;
                        } else {
                            int m = j - mid_end;
                            if (m == 0) syn_m0 = wh;
                            else if (m == 1) syn_m1 = wh;
                            else if (m == 2) syn_m2 = wh;
                            else if (m == 3) syn_m3 = wh;
                        }
                    }
                }
            }
            float syn_m = sorted_sum4(syn_m0, syn_m1, syn_m2, syn_m3);
            float syn_i = (syn_s + syn_mid) + syn_m;

            float drive_i = syn_i + b_i + sig0_b * eps_i;
#if USE_FLUID
            drive_i += grho_b * drho_i;
#endif
            u_i = (1.0f - alpha_i) * u_i + alpha_i * drive_i;
            sh_flat[tid] = fmaxf(0.0f, tanhf(u_i));
        }
        __syncthreads();

        // Step C: Unified bounded firing-mean lateral competition & PosTanh
        float u_net_i = 0.0f;
        float h_new_i = 0.0f;
        if (active_tis) {
            float lat_i = 0.0f;
            if (is_mid) {
                float num = 0.0f;
                for (int j = 0; j < N_mid; ++j) {
                    num = fmaf(k_mid_T_b[j * N_mid + tid], sh_flat[j], num);
                }
                lat_i = num / k_mid_den_i;
            } else {
                int m_self = tid - N_mid;
                float lm0 = (0 < A && m_self != 0) ? sh_flat[N_mid + 0] : 0.0f;
                float lm1 = (1 < A && m_self != 1) ? sh_flat[N_mid + 1] : 0.0f;
                float lm2 = (2 < A && m_self != 2) ? sh_flat[N_mid + 2] : 0.0f;
                float lm3 = (3 < A && m_self != 3) ? sh_flat[N_mid + 3] : 0.0f;
                if (A > 1) {
                    lat_i = sorted_sum4(lm0, lm1, lm2, lm3) / (float)(A - 1);
                }
            }
            u_net_i = u_i - ginh_b * lat_i;
            h_new_i = fmaxf(0.0f, tanhf(u_net_i));
#if !USE_NP
            sh_unet[tid] = u_net_i;
#endif
            if (is_out) {
                int m_out = tid - N_mid;
                sh_out_u[m_out] = u_net_i;
                if (is_commit && t_idx == t_end - 1) {
                    out_logits[b * A + m_out] = u_net_i;
                }
            }
        }
        __syncthreads();

        // Action selection, reward / delta, and fluid motor weights p_m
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
            sh_best_m = best_m;
#if USE_FLUID
            if (is_commit) {
                for (int m = 0; m < A; ++m) {
                    sh_m_p[m] = (m == best_m) ? 1.0f : 0.0f;
                }
            } else {
                float ex0 = (0 < A) ? expf(sh_out_u[0] - best_sc) : 0.0f;
                float ex1 = (1 < A) ? expf(sh_out_u[1] - best_sc) : 0.0f;
                float ex2 = (2 < A) ? expf(sh_out_u[2] - best_sc) : 0.0f;
                float ex3 = (3 < A) ? expf(sh_out_u[3] - best_sc) : 0.0f;
                float z_ex = fmaxf(sorted_sum4(ex0, ex1, ex2, ex3), 1e-8f);
                if (0 < A) sh_m_p[0] = ex0 / z_ex;
                if (1 < A) sh_m_p[1] = ex1 / z_ex;
                if (2 < A) sh_m_p[2] = ex2 / z_ex;
                if (3 < A) sh_m_p[3] = ex3 / z_ex;
            }
#endif
            float d = 0.0f;
            if (is_commit) {
                float rew_t = r_off;
                int hit_flag = 0;
                if (sh_rdy) {
                    hit_flag = (best_m == sh_tgt) ? 1 : 0;
                    rew_t = hit_flag ? r_hit : r_miss;
                }
                sh_r_sum += rew_t;
                float r_mod = (has_shuffled) ? shuffled_rewards[k * B + b] : rew_t;
                if (record_metrics) {
                    int ridx = k * B + b;
                    rec_rew[ridx] = rew_t;
                    rec_cm[ridx] = (unsigned char)sh_rdy;
                    rec_ht[ridx] = (unsigned char)hit_flag;
                }
                if (plastic) {
                    d = clip_f(r_mod - sh_v0_cur, -3.0f, 3.0f);
                    sh_v0_cur = clip_f(sh_v0_cur + v_lr * d, -4.0f, 4.0f);
                }
                if (t_idx == t_end - 1) {
                    out_action[b] = (long long)best_m;
                    out_value[b] = sh_v0_cur;
                }
            }
            sh_delta = d;
        }
        __syncthreads();

        // Step D: 1-Step Symplectic Kernel Fluid
#if USE_FLUID
        float vx_new = 0.0f, vy_new = 0.0f;
#if DIM == 3
        float vz_new = 0.0f;
#endif
        if (active_tis) {
            // Causal push f_i over active edges j -> i
            int cnt_fs = 0;
            unsigned int ms = mw0 & mask_s_bits;
            while (ms) {
                int bit = __ffs((int)ms) - 1;
                ms &= ms - 1u;
                float dx = self_px - sh_px[bit];
                float dy = wrap_period(self_py - sh_py[bit]);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(self_pz - sh_pz[bit]);
                d2 += dz * dz;
#endif
                float inv_dist = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                sh_sort_s[sort_s_off + cnt_fs] = (W_T_b[bit * N_tis + tid] * sh_src[bit]) * (dx * inv_dist);
                ++cnt_fs;
            }
            float fx_s = sorted_sum_buf(&sh_sort_s[sort_s_off], cnt_fs);

            cnt_fs = 0;
            ms = mw0 & mask_s_bits;
            while (ms) {
                int bit = __ffs((int)ms) - 1;
                ms &= ms - 1u;
                float dx = self_px - sh_px[bit];
                float dy = wrap_period(self_py - sh_py[bit]);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(self_pz - sh_pz[bit]);
                d2 += dz * dz;
#endif
                float inv_dist = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                sh_sort_s[sort_s_off + cnt_fs] = (W_T_b[bit * N_tis + tid] * sh_src[bit]) * (dy * inv_dist);
                ++cnt_fs;
            }
            float fy_s = sorted_sum_buf(&sh_sort_s[sort_s_off], cnt_fs);

#if DIM == 3
            cnt_fs = 0;
            ms = mw0 & mask_s_bits;
            while (ms) {
                int bit = __ffs((int)ms) - 1;
                ms &= ms - 1u;
                float dx = self_px - sh_px[bit];
                float dy = wrap_period(self_py - sh_py[bit]);
                float dz = wrap_period(self_pz - sh_pz[bit]);
                float d2 = dx * dx + dy * dy + dz * dz;
                float inv_dist = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                sh_sort_s[sort_s_off + cnt_fs] = (W_T_b[bit * N_tis + tid] * sh_src[bit]) * (dz * inv_dist);
                ++cnt_fs;
            }
            float fz_s = sorted_sum_buf(&sh_sort_s[sort_s_off], cnt_fs);
#endif

            float fx_mid = 0.0f, fy_mid = 0.0f;
            float fx_m0 = 0.0f, fx_m1 = 0.0f, fx_m2 = 0.0f, fx_m3 = 0.0f;
            float fy_m0 = 0.0f, fy_m1 = 0.0f, fy_m2 = 0.0f, fy_m3 = 0.0f;
#if DIM == 3
            float fz_mid = 0.0f;
            float fz_m0 = 0.0f, fz_m1 = 0.0f, fz_m2 = 0.0f, fz_m3 = 0.0f;
#endif
            int mid_end = P + N_mid;
            for (int w = 0; w < W_CNT; ++w) {
                unsigned int mw = (w == 0) ? mw0 : ((w == 1) ? mw1 : ((w == 2) ? mw2 :
#if W_CNT >= 4
                    ((w == 3) ? mw3 :
#if W_CNT >= 5
                    mw4
#else
                    0u
#endif
                    )
#else
                    0u
#endif
                ));
                int base_j = w * 32;
                while (mw) {
                    int bit = __ffs((int)mw) - 1;
                    mw &= mw - 1u;
                    int j = base_j + bit;
                    if (j >= P && j < N_src) {
                        float dx = self_px - sh_px[j];
                        float dy = wrap_period(self_py - sh_py[j]);
                        float d2 = dx * dx + dy * dy;
#if DIM == 3
                        float dz = wrap_period(self_pz - sh_pz[j]);
                        d2 += dz * dz;
#endif
                        float inv_dist = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                        float wh = W_T_b[j * N_tis + tid] * sh_src[j];
                        float vx_t = wh * (dx * inv_dist);
                        float vy_t = wh * (dy * inv_dist);
#if DIM == 3
                        float vz_t = wh * (dz * inv_dist);
#endif
                        if (j < mid_end) {
                            fx_mid += vx_t;
                            fy_mid += vy_t;
#if DIM == 3
                            fz_mid += vz_t;
#endif
                        } else {
                            int m = j - mid_end;
                            if (m == 0) { fx_m0 = vx_t; fy_m0 = vy_t;
#if DIM == 3
                                fz_m0 = vz_t;
#endif
                            } else if (m == 1) { fx_m1 = vx_t; fy_m1 = vy_t;
#if DIM == 3
                                fz_m1 = vz_t;
#endif
                            } else if (m == 2) { fx_m2 = vx_t; fy_m2 = vy_t;
#if DIM == 3
                                fz_m2 = vz_t;
#endif
                            } else if (m == 3) { fx_m3 = vx_t; fy_m3 = vy_t;
#if DIM == 3
                                fz_m3 = vz_t;
#endif
                            }
                        }
                    }
                }
            }
            float fscale = h_new_i * inv_d_i;
            float fx_i = fscale * ((fx_s + fx_mid) + sorted_sum4(fx_m0, fx_m1, fx_m2, fx_m3));
            float fy_i = fscale * ((fy_s + fy_mid) + sorted_sum4(fy_m0, fy_m1, fy_m2, fy_m3));
            float vxs = (1.0f - nu_b) * (vx_i + muv_b * dvx_i) - cs_b * gpx_i + etaf_b * fx_i;
            float vys = (1.0f - nu_b) * (vy_i + muv_b * dvy_i) - cs_b * gpy_i + etaf_b * fy_i;
#if DIM == 3
            float fz_i = fscale * ((fz_s + fz_mid) + sorted_sum4(fz_m0, fz_m1, fz_m2, fz_m3));
            float vzs = (1.0f - nu_b) * (vz_i + muv_b * dvz_i) - cs_b * gpz_i + etaf_b * fz_i;
            float vs_n = sqrtf(vxs * vxs + vys * vys + vzs * vzs);
            float vgain = tanhf(vs_n) / (vs_n + 1e-6f);
            vx_new = vxs * vgain;
            vy_new = vys * vgain;
            vz_new = vzs * vgain;
            sh_vx[tid] = vx_new;
            sh_vy[tid] = vy_new;
            sh_vz[tid] = vz_new;
#else
            float vs_n = sqrtf(vxs * vxs + vys * vys);
            float vgain = tanhf(vs_n) / (vs_n + 1e-6f);
            vx_new = vxs * vgain;
            vy_new = vys * vgain;
            sh_vx[tid] = vx_new;
            sh_vy[tid] = vy_new;
#endif
        }
        __syncthreads();

        // Step D2: Symplectic mass transport + mirror suction/return
        float in_flux_i = 0.0f, out_flux_i = 0.0f, sink_i = 0.0f;
        if (active_tis) {
            float out_mid = 0.0f, in_mid = 0.0f;
#pragma unroll 1
            for (int j = 0; j < N_mid; ++j) {
                float w_ij = w_fl_T_b[j * N_tis + tid];
                float dx = sh_px[P + j] - self_px;
                float dy = wrap_period(sh_py[P + j] - self_py);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(sh_pz[P + j] - self_pz);
                d2 += dz * dz;
#endif
                float inv_dist = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float ux = dx * inv_dist;
                float uy = dy * inv_dist;
#if DIM == 3
                float uz = dz * inv_dist;
                float dot_out = vx_new * ux + vy_new * uy + vz_new * uz;
                float dot_in = sh_vx[j] * (-ux) + sh_vy[j] * (-uy) + sh_vz[j] * (-uz);
#else
                float dot_out = vx_new * ux + vy_new * uy;
                float dot_in = sh_vx[j] * (-ux) + sh_vy[j] * (-uy);
#endif
                out_mid += w_ij * (1.0f + tanhf(dot_out));
                in_mid += sh_rho[j] * w_ij * (1.0f + tanhf(dot_in));
            }
            out_mid *= (rho_i * 0.25f);
            in_mid *= 0.25f;
            float out_m0 = 0.0f, out_m1 = 0.0f, out_m2 = 0.0f, out_m3 = 0.0f;
            float in_m0 = 0.0f, in_m1 = 0.0f, in_m2 = 0.0f, in_m3 = 0.0f;
#pragma unroll 1
            for (int m = 0; m < A; ++m) {
                int j = N_mid + m;
                if (j == tid) continue;
                float w_ij = w_fl_T_b[j * N_tis + tid];
                float dx = sh_px[P + j] - self_px;
                float dy = wrap_period(sh_py[P + j] - self_py);
                float d2 = dx * dx + dy * dy;
#if DIM == 3
                float dz = wrap_period(sh_pz[P + j] - self_pz);
                d2 += dz * dz;
#endif
                float inv_dist = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                float ux = dx * inv_dist;
                float uy = dy * inv_dist;
#if DIM == 3
                float uz = dz * inv_dist;
                float dot_out = vx_new * ux + vy_new * uy + vz_new * uz;
                float dot_in = sh_vx[j] * (-ux) + sh_vy[j] * (-uy) + sh_vz[j] * (-uz);
#else
                float dot_out = vx_new * ux + vy_new * uy;
                float dot_in = sh_vx[j] * (-ux) + sh_vy[j] * (-uy);
#endif
                float t_out = rho_i * 0.25f * w_ij * (1.0f + tanhf(dot_out));
                float t_in = sh_rho[j] * 0.25f * w_ij * (1.0f + tanhf(dot_in));
                if (m == 0) { out_m0 = t_out; in_m0 = t_in; }
                else if (m == 1) { out_m1 = t_out; in_m1 = t_in; }
                else if (m == 2) { out_m2 = t_out; in_m2 = t_in; }
                else if (m == 3) { out_m3 = t_out; in_m3 = t_in; }
            }
            out_flux_i = out_mid + sorted_sum4(out_m0, out_m1, out_m2, out_m3);
            in_flux_i = in_mid + sorted_sum4(in_m0, in_m1, in_m2, in_m3);

            float sm0 = (0 < A) ? sh_m_p[0] * w_M_b[0 * N_tis + tid] : 0.0f;
            float sm1 = (1 < A) ? sh_m_p[1] * w_M_b[1 * N_tis + tid] : 0.0f;
            float sm2 = (2 < A) ? sh_m_p[2] * w_M_b[2 * N_tis + tid] : 0.0f;
            float sm3 = (3 < A) ? sh_m_p[3] * w_M_b[3 * N_tis + tid] : 0.0f;
            float s_m_i = sorted_sum4(sm0, sm1, sm2, sm3);
            float g_eff = fminf(sink_cap, gvalve_b * (float)N_tis * s_m_i);
            sink_i = g_eff * rho_i;
            sh_sink[tid] = sink_i;
        }
        __syncthreads();

        if (tid == 0) {
            float q_mid = 0.0f;
            for (int j = 0; j < N_mid; ++j) {
                q_mid += sh_sink[j];
            }
            float qm0 = (0 < A) ? sh_sink[N_mid + 0] : 0.0f;
            float qm1 = (1 < A) ? sh_sink[N_mid + 1] : 0.0f;
            float qm2 = (2 < A) ? sh_sink[N_mid + 2] : 0.0f;
            float qm3 = (3 < A) ? sh_sink[N_mid + 3] : 0.0f;
            sh_Q = q_mid + sorted_sum4(qm0, qm1, qm2, qm3);
        }
        __syncthreads();

        float rho_new_i = 1.0f;
        if (active_tis) {
            rho_new_i = rho_i + in_flux_i - out_flux_i - sink_i + sh_Q * sh_ws[tid];
            sh_rho[tid] = rho_new_i;
        }
        __syncthreads();
#endif

        // Step E (+ fused Step F on commit): Per-trial trace & plasticity
        if (plastic && active_tis) {
            float post_i = 0.0f;
#if USE_NP
            float fp_i = (is_out) ? 1.0f : ((u_net_i > 0.0f) ? (1.0f - h_new_i * h_new_i) : 0.0f);
            post_i = eps_i * fp_i;
#else
            float ubar_i = 0.0f;
            if (is_mid) {
                float unum = 0.0f;
                for (int j = 0; j < N_mid; ++j) {
                    unum = fmaf(k_mid_T_b[j * N_mid + tid], sh_unet[j], unum);
                }
                ubar_i = unum / k_mid_den_i;
            } else {
                float um0 = (0 < A) ? sh_unet[N_mid + 0] : 0.0f;
                float um1 = (1 < A) ? sh_unet[N_mid + 1] : 0.0f;
                float um2 = (2 < A) ? sh_unet[N_mid + 2] : 0.0f;
                float um3 = (3 < A) ? sh_unet[N_mid + 3] : 0.0f;
                ubar_i = sorted_sum4(um0, um1, um2, um3) / (float)A;
            }
            post_i = tanhf(u_net_i - ubar_i);
#endif

#if USE_FLUID
#if DIM == 3
            float vnorm_i = sqrtf(vx_new * vx_new + vy_new * vy_new + vz_new * vz_new);
#else
            float vnorm_i = sqrtf(vx_new * vx_new + vy_new * vy_new);
#endif
            float inv_vn = 1.0f / (vnorm_i + v_eps);
            float g_bi = (1.0f - mfl_b) + mfl_b * (vnorm_i * inv_vn);
            float lr_i = lr0_b * clip_f(1.0f + lrho_b * drho_i, 0.1f, 3.0f);
#else
            float g_bi = 1.0f;
            float lr_i = lr0_b;
#endif

            eb_i += inv_dt_f * g_bi * post_i;
            float step_i = lr_i * inv_d_i * sh_delta;
            if (is_commit && row_pl) {
                float keep_b = fmaxf(0.05f, 1.0f - rho0_b * g_bi);
                b_i = clip_f(keep_b * b_i + step_i * eb_i, -w_cap_b, w_cap_b);
            }

            float p_scale = inv_dt_f * post_i;
            for (int w = 0; w < W_CNT; ++w) {
                unsigned int mw = (w == 0) ? mw0 : ((w == 1) ? mw1 : ((w == 2) ? mw2 :
#if W_CNT >= 4
                    ((w == 3) ? mw3 :
#if W_CNT >= 5
                    mw4
#else
                    0u
#endif
                    )
#else
                    0u
#endif
                ));
                int base_j = w * 32;
                while (mw) {
                    int bit = __ffs((int)mw) - 1;
                    mw &= mw - 1u;
                    int j = base_j + bit;
                    if (j < N_src) {
                        int idx = j * N_tis + tid;
                        float pre_j = sh_src[j] - sh_hema[j];
#if USE_FLUID
                        float dx = self_px - sh_px[j];
                        float dy = wrap_period(self_py - sh_py[j]);
                        float d2 = dx * dx + dy * dy;
#if DIM == 3
                        float dz = wrap_period(self_pz - sh_pz[j]);
                        d2 += dz * dz;
                        float dot_v = vx_new * dx + vy_new * dy + vz_new * dz;
#else
                        float dot_v = vx_new * dx + vy_new * dy;
#endif
                        float inv_dist = (d2 > 1e-12f) ? rsqrtf(d2) : 0.0f;
                        float align = fmaxf(0.0f, (dot_v * inv_dist) * inv_vn);
                        float g_ij = (1.0f - mfl_b) + mfl_b * align;
#else
                        float g_ij = 1.0f;
#endif
                        float ew = ((tau == 0) ? 0.0f : E_T_b[idx]) + p_scale * g_ij * pre_j;
                        if (is_commit) {
                            if (row_pl) {
                                float keep_w = fmaxf(0.05f, 1.0f - rho0_b * g_ij);
                                W_T_b[idx] = clip_f(keep_w * W_T_b[idx] + step_i * ew, -w_cap_b, w_cap_b);
                            }
                        } else {
                            E_T_b[idx] = ew;
                        }
                    }
                }
            }
        }

        // Sync BEFORE mutating sh_src[P..] -> sh_hema, and update fluid state
        __syncthreads();
        if (active_tis) {
            h_i = h_new_i;
            sh_src[P + tid] = h_new_i;
#if USE_FLUID
            rho_i = rho_new_i;
            vx_i = vx_new;
            vy_i = vy_new;
#if DIM == 3
            vz_i = vz_new;
#endif
#endif
            if (collect_diagnostics && is_commit) {
                float ah = fabsf(h_new_i);
                diag_h_abs_sum[idx_tis] += ah;
                if (k >= win_e0_start && k < win_e0_end) {
                    diag_h_e0[idx_tis] += h_new_i;
                    diag_h_abs_e0[idx_tis] += ah;
                }
                if (k >= win_e1_start && k < win_e1_end) {
                    diag_h_e1[idx_tis] += h_new_i;
                    diag_h_abs_e1[idx_tis] += ah;
                }
#if USE_FLUID
                sh_diag_buf[tid] = curl_norm_sq_i;
                sh_diag_aux[tid] = div_i * div_i;
#if DIM == 3
                sh_diag_aux2[tid] = sqrtf(vx_new * vx_new + vy_new * vy_new + vz_new * vz_new);
#else
                sh_diag_aux2[tid] = sqrtf(vx_new * vx_new + vy_new * vy_new);
#endif
#endif
            }
        }
        __syncthreads();

#if USE_FLUID
        if (collect_diagnostics && is_commit && tid == 0) {
            float rsum_mid = 0.0f, rmin = 1e9f;
            float vx_s = 0.0f, vn_s = 0.0f, om_s = 0.0f, dv_s = 0.0f;
            float x_s = 0.0f, dr_s = 0.0f;
            for (int j = 0; j < N_mid; ++j) {
                rsum_mid += sh_rho[j];
            }
            float rm0 = (0 < A) ? sh_rho[N_mid + 0] : 0.0f;
            float rm1 = (1 < A) ? sh_rho[N_mid + 1] : 0.0f;
            float rm2 = (2 < A) ? sh_rho[N_mid + 2] : 0.0f;
            float rm3 = (3 < A) ? sh_rho[N_mid + 3] : 0.0f;
            float rho_mean = (rsum_mid + sorted_sum4(rm0, rm1, rm2, rm3)) / (float)N_tis;
            float drift = fabsf(rho_mean - 1.0f);
            if (drift > diag_mass_drift_max[b]) diag_mass_drift_max[b] = drift;

            for (int j = 0; j < N_tis; ++j) {
                float rj = sh_rho[j];
                if (rj < rmin) rmin = rj;
                dr_s += (rj - 1.0f);
                x_s += sh_px[P + j];
                vx_s += sh_vx[j];
                vn_s += sh_diag_aux2[j];
                om_s += sh_diag_buf[j];
                dv_s += sh_diag_aux[j];
            }
            if (rmin < diag_min_rho[b]) diag_min_rho[b] = rmin;
            float inv_n = 1.0f / (float)N_tis;
            float xm = x_s * inv_n;
            float drm = dr_s * inv_n;
            float xvar = 0.0f, drvar = 0.0f, cov = 0.0f;
            for (int j = 0; j < N_tis; ++j) {
                float dx = sh_px[P + j] - xm;
                float dd = (sh_rho[j] - 1.0f) - drm;
                xvar += dx * dx;
                drvar += dd * dd;
                cov += dx * dd;
            }
            float dr_std = sqrtf(drvar * inv_n);
            float sx_std = sqrtf(xvar * inv_n);
            float corr_x = (cov * inv_n) / (fmaxf(sx_std, 1e-8f) * fmaxf(dr_std, 1e-8f));
            diag_drho_std_sum[b] += dr_std;
            diag_corr_x_drho_sum[b] += corr_x;
            diag_v_norm_sum[b] += vn_s * inv_n;
            diag_vx_mean_sum[b] += vx_s * inv_n;
            diag_omega_sq_sum[b] += om_s * inv_n;
            diag_div_sq_sum[b] += dv_s * inv_n;
        }
#endif

        if (active_src) {
            hema_src = keep_h * hema_src + tau_h * sh_src[tid];
            sh_hema[tid] = hema_src;
        }
        __syncthreads();
    }

    if (tid == 0) {
        v_0[b] = sh_v0_cur;
        reward_sum[b] = sh_r_sum;
    }
    if (active_tis) {
        u_mem[idx_tis] = u_i;
        h[idx_tis] = h_i;
        b_vec[idx_tis] = b_i;
#if USE_FLUID
        rho[idx_tis] = rho_i;
        int vbase = idx_tis * DIM;
        vel[vbase + 0] = vx_i;
        vel[vbase + 1] = vy_i;
#if DIM == 3
        vel[vbase + 2] = vz_i;
#endif
#endif
    }
    if (active_src) {
        h_ema[idx_src] = hema_src;
    }
}
"""


_KF_ROLLOUT_MODULES: dict[tuple[int, int, int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}


def _get_kernel_fluid_rollout_fn(
    device: torch.device,
    space_dim: int,
    n_words: int,
    action_dim: int,
    port_dim: int,
    use_fluid: bool,
    use_np: bool,
) -> tuple[Any, ctypes.c_void_p, int]:
    backend = get_minimal_nvrtc_backend()
    dev_idx = 0 if device.index is None else int(device.index)
    a_cap = int(MAX_A)
    p_cap = 16 if int(port_dim) <= 16 else 32
    uf = 1 if use_fluid else 0
    un = 1 if use_np else 0
    blk_t = int(n_words) * 32
    key = (dev_idx, int(space_dim), int(n_words), int(a_cap), int(p_cap), uf, un)
    if key not in _KF_ROLLOUT_MODULES:
        src = _make_kernel_fluid_rollout_src(space_dim, n_words, a_cap, p_cap, uf, un).encode("ascii")
        unit = f"kf_d{space_dim}_w{n_words}_a{a_cap}_p{p_cap}_f{uf}_n{un}.cu".encode("ascii")
        _KF_ROLLOUT_MODULES[key] = backend._compile_and_load(
            dev_idx, src, unit, b"kernel_fluid_rollout_fused_kernel"
        )
    return backend, _KF_ROLLOUT_MODULES[key][1], blk_t


def query_kernel_fluid_attrs(
    device: torch.device,
    *,
    space_dim: int = 3,
    n_words: int = 4,
    action_dim: int = 4,
    port_dim: int = 16,
    use_fluid: bool = True,
    use_np: bool = False,
) -> dict[str, int]:
    """Inspect compiled register, shared-memory, and local-spill attributes via `cuFuncGetAttribute`."""
    backend, fn, _ = _get_kernel_fluid_rollout_fn(
        device, space_dim, n_words, action_dim, port_dim, use_fluid=use_fluid, use_np=use_np
    )
    c_int = ctypes.c_int(0)
    out: dict[str, int] = {}
    for attr_name, attr_id in (("num_regs", 4), ("shared_bytes", 1), ("local_spill_bytes", 3)):
        rc = backend.nvcuda.cuFuncGetAttribute(ctypes.byref(c_int), ctypes.c_int(attr_id), fn)
        out[attr_name] = int(c_int.value) if rc == 0 else -1
    return out


def kernel_fluid_nvrtc_rollout(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    n_ticks_per_trial: int = 8,
    plastic: bool = True,
    freeze_mid: bool = False,
    omit_sensory: bool = False,
    deterministic_noise: bool = False,
    r_hit: float = 1.0,
    r_miss: float = -1.0,
    r_off: float = 0.0,
    obs_unit: torch.Tensor,
    tgt_unit: torch.Tensor,
    rdy_unit: torch.Tensor,
    shuffled_rewards: torch.Tensor | None,
    state_bufs: dict[str, Any],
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
    """Launch fused CUDA rollout across `[k_start, k_end)` trials for kernel fluid tissue."""
    dev = obs_unit.device
    b_unit = int(obs_unit.shape[1])
    space_dim = int(param_bufs["space_dim"])
    port_dim = int(param_bufs["port_dim"])
    n_mid = int(param_bufs["n_mid"])
    action_dim = int(param_bufs["action_dim"])
    n_tis = int(param_bufs["n_tis"])
    n_src = int(param_bufs["n_src"])
    n_words = int(param_bufs["n_words"])
    use_fluid = bool(param_bufs["use_fluid"])
    use_np = bool(param_bufs["use_np"])

    backend, fn, block_threads = _get_kernel_fluid_rollout_fn(
        dev, space_dim, n_words, action_dim, port_dim, use_fluid=use_fluid, use_np=use_np
    )

    def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(0 if t is None else int(t.data_ptr()))

    obs_unit = obs_unit.contiguous()
    tgt_unit = tgt_unit.contiguous()
    rdy_unit = rdy_unit.contiguous()
    if shuffled_rewards is not None:
        shuffled_rewards = shuffled_rewards.contiguous()

    record_metrics = 1 if (rec_rew is not None and rec_cm is not None and rec_ht is not None) else 0
    collect_diag = 1 if diag_bufs is not None else 0

    args = [
        ctypes.c_int(int(b_size)),
        ctypes.c_int(int(b_unit)),
        ctypes.c_int(int(port_dim)),
        ctypes.c_int(int(n_mid)),
        ctypes.c_int(int(action_dim)),
        ctypes.c_int(int(n_tis)),
        ctypes.c_int(int(n_src)),
        ctypes.c_int(int(n_ticks_per_trial)),
        ctypes.c_int(int(k_start)),
        ctypes.c_int(int(k_end)),
        ctypes.c_int(1 if plastic else 0),
        ctypes.c_int(1 if freeze_mid else 0),
        ctypes.c_int(1 if omit_sensory else 0),
        ctypes.c_int(1 if deterministic_noise else 0),
        ctypes.c_int(1 if shuffled_rewards is not None else 0),
        ctypes.c_int(record_metrics),
        ctypes.c_int(collect_diag),
        ctypes.c_int(int(win_e0_start)),
        ctypes.c_int(int(win_e0_end)),
        ctypes.c_int(int(win_e1_start)),
        ctypes.c_int(int(win_e1_end)),
        ctypes.c_uint32(int(param_bufs["noise_seed"]) & U32_MASK),
        ctypes.c_float(float(param_bufs["tau_slow"])),
        ctypes.c_float(float(param_bufs["v_lr"])),
        ctypes.c_float(float(param_bufs["v_eps"])),
        ctypes.c_float(float(param_bufs["alpha_min"])),
        ctypes.c_float(float(param_bufs["sink_cap"])),
        ctypes.c_float(float(r_hit)),
        ctypes.c_float(float(r_miss)),
        ctypes.c_float(float(r_off)),
        _ptr(obs_unit),
        _ptr(tgt_unit),
        _ptr(rdy_unit),
        _ptr(shuffled_rewards),
        _ptr(state_bufs["u"]),
        _ptr(state_bufs["h"]),
        _ptr(state_bufs["b"]),
        _ptr(state_bufs["h_ema"]),
        _ptr(state_bufs["rho"]),
        _ptr(state_bufs["v"]),
        _ptr(state_bufs["v_0"]),
        _ptr(state_bufs["reward_sum"]),
        _ptr(state_bufs["W_T"]),
        _ptr(state_bufs["E_T"]),
        _ptr(param_bufs["pos_src"]),
        _ptr(param_bufs["w_fl_T"]),
        _ptr(param_bufs["k_mid_T"]),
        _ptr(param_bufs["w_S"]),
        _ptr(param_bufs["w_M"]),
        _ptr(param_bufs["inv_d"]),
        _ptr(param_bufs["adj_mask"]),
        _ptr(param_bufs["eps_id"]),
        _ptr(param_bufs["sigma_0"]),
        _ptr(param_bufs["a_0"]),
        _ptr(param_bufs["lr_0"]),
        _ptr(param_bufs["gamma_inh"]),
        _ptr(param_bufs["rho_0"]),
        _ptr(param_bufs["nu"]),
        _ptr(param_bufs["mu_v"]),
        _ptr(param_bufs["c_s"]),
        _ptr(param_bufs["eta_f"]),
        _ptr(param_bufs["g_valve"]),
        _ptr(param_bufs["a_rho"]),
        _ptr(param_bufs["a_omega"]),
        _ptr(param_bufs["l_rho"]),
        _ptr(param_bufs["gamma_rho"]),
        _ptr(param_bufs["flow_gate_mix"]),
        _ptr(param_bufs["w_cap"]),
        _ptr(out_bufs["action"]),
        _ptr(out_bufs["logits"]),
        _ptr(out_bufs["value"]),
        _ptr(rec_rew),
        _ptr(rec_cm),
        _ptr(rec_ht),
        _ptr(None if diag_bufs is None else diag_bufs["h_abs_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["h_e0"]),
        _ptr(None if diag_bufs is None else diag_bufs["h_e1"]),
        _ptr(None if diag_bufs is None else diag_bufs["h_abs_e0"]),
        _ptr(None if diag_bufs is None else diag_bufs["h_abs_e1"]),
        _ptr(None if diag_bufs is None else diag_bufs["mass_drift_max"]),
        _ptr(None if diag_bufs is None else diag_bufs["min_rho"]),
        _ptr(None if diag_bufs is None else diag_bufs["drho_std_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["corr_x_drho_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["v_norm_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["vx_mean_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["omega_sq_sum"]),
        _ptr(None if diag_bufs is None else diag_bufs["div_sq_sum"]),
    ]
    arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    rc = backend.nvcuda.cuLaunchKernel(
        fn, int(b_size), 1, 1, block_threads, 1, 1, 0, stream_ptr, arg_ptrs, None
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(kernel_fluid_rollout_fused_kernel) failed: rc={rc}")


def make_diag_bufs(b_size: int, n_tis: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Allocate diagnostic accumulators for neural & fluid telemetry."""
    return {
        "h_abs_sum": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h_e0": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h_e1": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h_abs_e0": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h_abs_e1": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "mass_drift_max": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "min_rho": torch.full((b_size,), 1e9, dtype=torch.float32, device=device),
        "drho_std_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "corr_x_drho_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "v_norm_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "vx_mean_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "omega_sq_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "div_sq_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }


def run_verify(device: torch.device) -> dict[str, Any]:
    """Verify zero banned tokens, FP32 parity, 3-chunk parity, invariants, zero spills, and throughput."""
    assert_zero_banned_tokens(__file__, is_path=True)
    gen_cpu = torch.Generator(device="cpu").manual_seed(2026)

    results: dict[str, Any] = {
        "zero_banned_hits": True,
        "rollout_vs_pytorch": {},
        "invariants": {},
        "kernel_attrs": {},
        "throughput_B330_T3600": {},
    }

    # 1. Exact FP32 PyTorch vs CUDA parity across 6 cases
    cases = (
        ("3D_Fluid_LocalHebb", 3, 16, 96, 4, 8, True, False, False, False),
        ("3D_Fluid_CoherentNP", 3, 16, 96, 4, 8, True, True, False, False),
        ("3D_NoFluid_LocalHebb", 3, 16, 96, 4, 8, False, False, False, False),
        ("3D_NoFluid_CoherentNP", 3, 16, 96, 4, 8, False, True, False, False),
        ("2D_Fluid_LocalHebb", 2, 16, 96, 4, 8, True, False, False, False),
        ("3D_Fluid_N128_Shuf_Omit", 3, 16, 128, 4, 4, True, False, True, True),
    )
    for cname, sdim, p_d, n_m, a_d, d_t, u_fl, u_np, u_shuf, u_omit in cases:
        b_sz = 6
        b_unit = 3
        k_tot = 24
        n_tis = n_m + a_d

        sb_r1, pb_r1 = init_kernel_fluid_batch(
            b_size=b_sz,
            space_dim=sdim,
            port_dim=p_d,
            n_mid=n_m,
            action_dim=a_d,
            birth_seeds=[100 + i for i in range(b_sz)],
            device=device,
            use_fluid=u_fl,
            use_np=u_np,
            r_conn_u=0.45,
            is_w=0.55,
            is_b=0.25,
            sigma_0=0.22,
            a_0=-0.1,
            lr_0=0.35,
            gamma_inh=0.85,
            rho_0=0.03,
            nu=0.20,
            mu_v=0.25,
            c_s=0.35,
            eta_f=0.25,
            g_valve=0.015,
            a_rho=-1.2,
            a_omega=0.8,
            l_rho=-0.6,
            gamma_rho=0.35,
            flow_gate_mix=0.70,
            compact_only=False,
        )
        sb_r3 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sb_r1.items()}
        pb_r3 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in pb_r1.items()}
        sb_p = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sb_r1.items()}
        pb_p = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in pb_r1.items()}

        ob_r1 = {
            "action": torch.zeros((b_sz,), dtype=torch.int64, device=device),
            "logits": torch.zeros((b_sz, a_d), dtype=torch.float32, device=device),
            "value": torch.zeros((b_sz,), dtype=torch.float32, device=device),
        }
        ob_r3 = {k: v.clone() for k, v in ob_r1.items()}
        ob_p = {k: v.clone() for k, v in ob_r1.items()}

        obs_unit = (torch.randint(0, 2, (k_tot, b_unit, p_d), generator=gen_cpu) * 2 - 1).to(torch.float32).to(device)
        tgt_unit = torch.randint(0, a_d, (k_tot, b_unit), generator=gen_cpu, dtype=torch.long).to(device)
        rdy_unit = (torch.rand((k_tot, b_unit), generator=gen_cpu) > 0.2).to(device)
        shuf_rew = torch.randn((k_tot, b_sz), generator=gen_cpu, dtype=torch.float32).to(device) if u_shuf else None

        obs_rep = obs_unit.repeat(1, b_sz // b_unit, 1)
        tgt_rep = tgt_unit.repeat(1, b_sz // b_unit)
        rdy_rep = rdy_unit.repeat(1, b_sz // b_unit)

        diag_p = make_diag_bufs(b_sz, n_tis, device)
        diag_r1 = make_diag_bufs(b_sz, n_tis, device)
        diag_r3 = make_diag_bufs(b_sz, n_tis, device)

        for k in range(k_tot):
            step_kernel_fluid_trial_pytorch(
                b_size=b_sz,
                trial_k=k,
                n_ticks_per_trial=d_t,
                plastic=True,
                freeze_mid=False,
                omit_sensory=u_omit,
                deterministic_noise=False,
                x_trial=obs_rep[k],
                tgt_k=tgt_rep[k],
                rdy_k=rdy_rep[k],
                shuf_r_k=None if shuf_rew is None else shuf_rew[k],
                state_bufs=sb_p,
                param_bufs=pb_p,
                out_bufs=ob_p,
                diag_accum=diag_p,
                win_e0_start=4,
                win_e0_end=10,
                win_e1_start=14,
                win_e1_end=20,
            )

        rec_rew_r1 = torch.zeros((k_tot, b_sz), dtype=torch.float32, device=device)
        rec_cm_r1 = torch.zeros((k_tot, b_sz), dtype=torch.bool, device=device)
        rec_ht_r1 = torch.zeros((k_tot, b_sz), dtype=torch.bool, device=device)
        kernel_fluid_nvrtc_rollout(
            b_size=b_sz,
            k_start=0,
            k_end=k_tot,
            n_ticks_per_trial=d_t,
            plastic=True,
            freeze_mid=False,
            omit_sensory=u_omit,
            deterministic_noise=False,
            obs_unit=obs_unit,
            tgt_unit=tgt_unit,
            rdy_unit=rdy_unit,
            shuffled_rewards=shuf_rew,
            state_bufs=sb_r1,
            param_bufs=pb_r1,
            out_bufs=ob_r1,
            rec_rew=rec_rew_r1,
            rec_cm=rec_cm_r1,
            rec_ht=rec_ht_r1,
            diag_bufs=diag_r1,
            win_e0_start=4,
            win_e0_end=10,
            win_e1_start=14,
            win_e1_end=20,
        )

        rec_rew_r3 = torch.zeros_like(rec_rew_r1)
        rec_cm_r3 = torch.zeros_like(rec_cm_r1)
        rec_ht_r3 = torch.zeros_like(rec_ht_r1)
        for ks, ke in ((0, 8), (8, 16), (16, k_tot)):
            kernel_fluid_nvrtc_rollout(
                b_size=b_sz,
                k_start=ks,
                k_end=ke,
                n_ticks_per_trial=d_t,
                plastic=True,
                freeze_mid=False,
                omit_sensory=u_omit,
                deterministic_noise=False,
                obs_unit=obs_unit,
                tgt_unit=tgt_unit,
                rdy_unit=rdy_unit,
                shuffled_rewards=shuf_rew,
                state_bufs=sb_r3,
                param_bufs=pb_r3,
                out_bufs=ob_r3,
                rec_rew=rec_rew_r3,
                rec_cm=rec_cm_r3,
                rec_ht=rec_ht_r3,
                diag_bufs=diag_r3,
                win_e0_start=4,
                win_e0_end=10,
                win_e1_start=14,
                win_e1_end=20,
            )

        w_ref_T = sb_p["W"].transpose(1, 2)
        chunk_diff = max(
            float((sb_r1["W_T"] - sb_r3["W_T"]).abs().max().item()),
            float((sb_r1["b"] - sb_r3["b"]).abs().max().item()),
            float((sb_r1["h"] - sb_r3["h"]).abs().max().item()),
            float((sb_r1["rho"] - sb_r3["rho"]).abs().max().item()),
            float((sb_r1["v"] - sb_r3["v"]).abs().max().item()),
            float((ob_r1["logits"] - ob_r3["logits"]).abs().max().item()),
            float((diag_r1["corr_x_drho_sum"] - diag_r3["corr_x_drho_sum"]).abs().max().item()),
        )
        logits_diff = float((ob_r1["logits"] - ob_p["logits"]).abs().max().item())
        val_diff = float((ob_r1["value"] - ob_p["value"]).abs().max().item())
        w_diff = float((sb_r1["W_T"] - w_ref_T).abs().max().item())
        b_diff = float((sb_r1["b"] - sb_p["b"]).abs().max().item())
        rho_diff = float((sb_r1["rho"] - sb_p["rho"]).abs().max().item())
        v_diff = float((sb_r1["v"] - sb_p["v"]).abs().max().item())
        hema_diff = float((sb_r1["h_ema"] - sb_p["h_ema"]).abs().max().item())
        rew_diff = float((sb_r1["reward_sum"] - sb_p["reward_sum"]).abs().max().item())
        act_mis = int((ob_r1["action"] != ob_p["action"]).sum().item())

        assert (
            logits_diff < 1e-5
            and val_diff < 1e-5
            and w_diff < 1e-4
            and b_diff < 1e-5
            and rho_diff < 1e-5
            and v_diff < 1e-5
            and hema_diff < 1e-5
            and rew_diff == 0.0
            and act_mis == 0
            and chunk_diff == 0.0
        ), (
            f"Parity fail ({cname}): logits={logits_diff}, val={val_diff}, w={w_diff}, "
            f"b={b_diff}, rho={rho_diff}, v={v_diff}, hema={hema_diff}, rew={rew_diff}, "
            f"mis={act_mis}, chk={chunk_diff}"
        )
        row_res: dict[str, Any] = {
            "logits_diff": logits_diff,
            "val_diff": val_diff,
            "w_diff": w_diff,
            "b_diff": b_diff,
            "rho_diff": rho_diff,
            "v_diff": v_diff,
            "hema_diff": hema_diff,
            "rew_diff": rew_diff,
            "chunk3_vs_chunk1_diff": chunk_diff,
            "act_mis": act_mis,
        }
        if u_fl:
            mass_drift = float(diag_r1["mass_drift_max"].max().item())
            min_r = float(diag_r1["min_rho"].min().item())
            assert mass_drift < 1e-5 and min_r > 0.1, f"Fluid invariant fail ({cname}): drift={mass_drift}, min_r={min_r}"
            row_res["mass_drift_max"] = mass_drift
            row_res["min_rho"] = min_r
        results["rollout_vs_pytorch"][cname] = row_res

    # 2. Exact invariants: dual_perm == 0.0 (with active fluid + stochastic eps), tax_neg005, freeze_mid, zero 1-hop / dead ports
    obs_inv = (torch.randint(0, 2, (48, 4, 16), generator=gen_cpu) * 2 - 1).to(torch.float32).to(device)
    tgt_inv = torch.randint(0, 4, (48, 4), generator=gen_cpu, dtype=torch.long).to(device)
    rdy_inv = torch.ones((48, 4), dtype=torch.bool, device=device)

    inv_res: dict[str, Any] = {}
    for sdim, u_np in ((3, False), (3, True), (2, False)):
        sb_d0, pb_d0 = init_kernel_fluid_batch(
            b_size=4, space_dim=sdim, port_dim=16, n_mid=96, action_dim=4,
            birth_seeds=[301, 302, 303, 304], device=device, use_fluid=True, use_np=u_np,
            r_conn_u=0.5, is_w=0.6, is_b=0.3, sigma_0=0.25, lr_0=0.4, gamma_inh=0.9,
            rho_0=0.02, nu=0.2, mu_v=0.25, c_s=0.35, eta_f=0.25, g_valve=0.015,
            a_rho=-1.0, a_omega=0.6, l_rho=-0.5, gamma_rho=0.3, flow_gate_mix=0.65,
            compact_only=False,
        )
        pp = torch.randperm(16, generator=gen_cpu).to(device)
        ap = torch.randperm(4, generator=gen_cpu).to(device)
        inv_ap = torch.argsort(ap)
        sb_dp, pb_dp = permute_kernel_fluid_batch(sb_d0, pb_d0, port_perm=pp, action_perm=ap)

        ob_d0 = {"action": torch.zeros((4,), dtype=torch.int64, device=device), "logits": torch.zeros((4, 4), dtype=torch.float32, device=device), "value": torch.zeros((4,), dtype=torch.float32, device=device)}
        ob_dp = {k: v.clone() for k, v in ob_d0.items()}

        kernel_fluid_nvrtc_rollout(
            b_size=4, k_start=0, k_end=48, n_ticks_per_trial=8, plastic=True,
            obs_unit=obs_inv, tgt_unit=tgt_inv, rdy_unit=rdy_inv, shuffled_rewards=None,
            state_bufs=sb_d0, param_bufs=pb_d0, out_bufs=ob_d0,
        )
        kernel_fluid_nvrtc_rollout(
            b_size=4, k_start=0, k_end=48, n_ticks_per_trial=8, plastic=True,
            obs_unit=obs_inv[:, :, pp].contiguous(), tgt_unit=inv_ap[tgt_inv].contiguous(), rdy_unit=rdy_inv,
            shuffled_rewards=None, state_bufs=sb_dp, param_bufs=pb_dp, out_bufs=ob_dp,
        )
        dp_logits = float((ob_d0["logits"][:, ap] - ob_dp["logits"]).abs().max().item())
        dp_rew = float((sb_d0["reward_sum"] - sb_dp["reward_sum"]).abs().max().item())
        dp_rho = float((sb_d0["rho"][:, 96 + ap] - sb_dp["rho"][:, 96:]).abs().max().item())
        dp_mid = float((sb_d0["h"][:, :96] - sb_dp["h"][:, :96]).abs().max().item())
        dp_max = max(dp_logits, dp_rew, dp_rho, dp_mid)
        tag = f"D{sdim}_{'NP' if u_np else 'Hebb'}"
        assert dp_max == 0.0, f"dual_perm_max_diff != 0 ({tag}): logits={dp_logits}, rew={dp_rew}, rho={dp_rho}, mid={dp_mid}"
        inv_res[f"dual_perm_max_diff_{tag}"] = dp_max

    # Tax shift invariance (exact with shifted initial v_0)
    sb_t0, pb_t0 = init_kernel_fluid_batch(
        b_size=4, space_dim=3, port_dim=16, n_mid=96, action_dim=4,
        birth_seeds=[401, 402, 403, 404], device=device, use_fluid=True, use_np=False, compact_only=False,
    )
    sb_tt = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sb_t0.items()}
    pb_tt = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in pb_t0.items()}
    sb_tt["v_0"].fill_(-0.05)
    ob_t0 = {"action": torch.zeros((4,), dtype=torch.int64, device=device), "logits": torch.zeros((4, 4), dtype=torch.float32, device=device), "value": torch.zeros((4,), dtype=torch.float32, device=device)}
    ob_tt = {k: v.clone() for k, v in ob_t0.items()}
    kernel_fluid_nvrtc_rollout(
        b_size=4, k_start=0, k_end=48, n_ticks_per_trial=8, plastic=True,
        r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=obs_inv, tgt_unit=tgt_inv, rdy_unit=rdy_inv,
        shuffled_rewards=None, state_bufs=sb_t0, param_bufs=pb_t0, out_bufs=ob_t0,
    )
    kernel_fluid_nvrtc_rollout(
        b_size=4, k_start=0, k_end=48, n_ticks_per_trial=8, plastic=True,
        r_hit=0.95, r_miss=-1.05, r_off=-0.05, obs_unit=obs_inv, tgt_unit=tgt_inv, rdy_unit=rdy_inv,
        shuffled_rewards=None, state_bufs=sb_tt, param_bufs=pb_tt, out_bufs=ob_tt,
    )
    tax_diff = float((ob_tt["logits"] - ob_t0["logits"]).abs().max().item())
    assert tax_diff < 1e-6, f"tax_neg005 diff too large: {tax_diff}"
    inv_res["tax_neg005_diff"] = tax_diff

    # Connectivity checks: zero 1-hop S->M, zero self-loops, deadS == 0, deadM == 0
    adj_b = pb_t0["adj_bool"]
    one_hop_sm = int(adj_b[:, 96:, :16].sum().item())
    dead_s = int((adj_b[:, :96, :16].sum(dim=1) == 0).sum().item())
    dead_m = int((adj_b[:, 96:, 16:112].sum(dim=2) == 0).sum().item())
    tis_i = torch.arange(100, device=device)
    self_e = int(adj_b[:, tis_i, 16 + tis_i].sum().item())
    assert one_hop_sm == 0 and dead_s == 0 and dead_m == 0 and self_e == 0
    inv_res["one_hop_sm"] = one_hop_sm
    inv_res["deadS"] = dead_s
    inv_res["deadM"] = dead_m
    inv_res["self_loops"] = self_e

    # freeze_mid check
    w_before = sb_t0["W_T"].clone()
    b_before = sb_t0["b"].clone()
    kernel_fluid_nvrtc_rollout(
        b_size=4, k_start=0, k_end=48, n_ticks_per_trial=8, plastic=True, freeze_mid=True,
        obs_unit=obs_inv, tgt_unit=tgt_inv, rdy_unit=rdy_inv,
        shuffled_rewards=None, state_bufs=sb_t0, param_bufs=pb_t0, out_bufs=ob_t0,
    )
    mid_w_d = float((sb_t0["W_T"][:, :, :96] - w_before[:, :, :96]).abs().max().item())
    mid_b_d = float((sb_t0["b"][:, :96] - b_before[:, :96]).abs().max().item())
    ro_w_d = float((sb_t0["W_T"][:, :, 96:] - w_before[:, :, 96:]).abs().max().item())
    assert mid_w_d == 0.0 and mid_b_d == 0.0 and ro_w_d > 0.0
    inv_res["freeze_mid_delta"] = max(mid_w_d, mid_b_d)
    inv_res["freeze_mid_ro_w_delta"] = ro_w_d
    max_a_rejected = False
    try:
        init_kernel_fluid_batch(
            b_size=1, space_dim=3, port_dim=16, n_mid=64, action_dim=MAX_A + 1, birth_seeds=[1], device=device
        )
    except ValueError:
        max_a_rejected = True
    assert max_a_rejected, f"Expected ValueError for action_dim={MAX_A + 1}"
    inv_res["max_a_rejected"] = max_a_rejected
    results["invariants"] = inv_res

    # 3. Zero-spill check across compiled variants (2D/3D x W3/W4/W5 x Fluid/NoFluid x Hebb/NP)
    for tag, sd_k, nw_k, uf_k, un_k in (
        ("3D_W3_Fluid_Hebb", 3, 3, True, False),
        ("3D_W3_Fluid_NP", 3, 3, True, True),
        ("3D_W3_NoFluid_Hebb", 3, 3, False, False),
        ("3D_W3_NoFluid_NP", 3, 3, False, True),
        ("2D_W3_Fluid_Hebb", 2, 3, True, False),
        ("2D_W3_Fluid_NP", 2, 3, True, True),
        ("3D_W4_Fluid_Hebb", 3, 4, True, False),
        ("3D_W4_Fluid_NP", 3, 4, True, True),
        ("3D_W4_NoFluid_Hebb", 3, 4, False, False),
        ("3D_W5_Fluid_Hebb", 3, 5, True, False),
    ):
        attrs = query_kernel_fluid_attrs(
            device, space_dim=sd_k, n_words=nw_k, action_dim=4, port_dim=16, use_fluid=uf_k, use_np=un_k
        )
        assert attrs["local_spill_bytes"] == 0, f"Register spill in {tag}: {attrs}"
        results["kernel_attrs"][tag] = attrs

    # 4. Throughput benchmark for B=330, T=3600, D=8 at N_mid=64 (primary) & N_mid=96
    b_bench = 330
    k_bench = 3600
    obs_b = (torch.randint(0, 2, (k_bench, 5, 16), generator=gen_cpu) * 2 - 1).to(torch.float32).to(device)
    tgt_b = torch.randint(0, 4, (k_bench, 5), generator=gen_cpu, dtype=torch.long).to(device)
    rdy_b = torch.ones((k_bench, 5), dtype=torch.bool, device=device)
    b_seeds_b = [1000 + (i % 2) for i in range(b_bench)]
    for mode_tag, nm_b, sd_b, uf_b, un_b in (
        ("3D_Fluid_Hebb_N64_D8", 64, 3, True, False),
        ("3D_Fluid_NP_N64_D8", 64, 3, True, True),
        ("3D_NoFluid_Hebb_N64_D8", 64, 3, False, False),
        ("2D_Fluid_Hebb_N64_D8", 64, 2, True, False),
        ("3D_Fluid_Hebb_N96_D8", 96, 3, True, False),
    ):
        sb_w, pb_w = init_kernel_fluid_batch(
            b_size=165, space_dim=sd_b, port_dim=16, n_mid=nm_b, action_dim=4,
            birth_seeds=b_seeds_b[:165], device=device, use_fluid=uf_b, use_np=un_b, compact_only=True,
        )
        ob_w = {"action": torch.zeros((165,), dtype=torch.int64, device=device), "logits": torch.zeros((165, 4), dtype=torch.float32, device=device), "value": torch.zeros((165,), dtype=torch.float32, device=device)}
        kernel_fluid_nvrtc_rollout(
            b_size=165, k_start=0, k_end=40, n_ticks_per_trial=8, plastic=True,
            obs_unit=obs_b, tgt_unit=tgt_b, rdy_unit=rdy_b, shuffled_rewards=None,
            state_bufs=sb_w, param_bufs=pb_w, out_bufs=ob_w,
        )
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for st, ed in ((0, 165), (165, 330)):
            b_sub = ed - st
            sb_s, pb_s = init_kernel_fluid_batch(
                b_size=b_sub, space_dim=sd_b, port_dim=16, n_mid=nm_b, action_dim=4,
                birth_seeds=b_seeds_b[st:ed], device=device, use_fluid=uf_b, use_np=un_b, compact_only=True,
            )
            ob_s = {"action": torch.zeros((b_sub,), dtype=torch.int64, device=device), "logits": torch.zeros((b_sub, 4), dtype=torch.float32, device=device), "value": torch.zeros((b_sub,), dtype=torch.float32, device=device)}
            kernel_fluid_nvrtc_rollout(
                b_size=b_sub, k_start=0, k_end=k_bench, n_ticks_per_trial=8, plastic=True,
                obs_unit=obs_b, tgt_unit=tgt_b, rdy_unit=rdy_b, shuffled_rewards=None,
                state_bufs=sb_s, param_bufs=pb_s, out_bufs=ob_s,
            )
        torch.cuda.synchronize(device)
        results["throughput_B330_T3600"][mode_tag] = round(time.perf_counter() - t0, 4)

    return results


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Verify Kernel Fluid NVRTC Kernel.")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    if args.verify:
        dev = torch.device(args.device)
        res = run_verify(dev)
        print("KERNEL FLUID VERIFY PASSED:")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
