"""Fused pure-FP32 NVRTC & PyTorch kernel for the minimal leaky directed graph (`minimal-graph-v2`).

Implements the 5-step single-pass causal tick with Zero-Bias Action-Value Q-TD and
Edge-Local Surprise-Gated Adaptive Metaplasticity (`M / (sqrt(V) + eps)`):
  1. Pure linear-leaky `W + b + tanh` forward state integration (self-loops enabled,
     scalar leak `alpha`, bounded previous TD feedback `tanh(prev_delta)`, zero
     `h_ema`, zero `|s_sum|` clock-stopping gate).
  2. Pre-update Zero-Bias Action-Value Q-TD: `q_cur = (1/N) * W_d[M<-I] @ h_new`,
     `pi_cur = softmax(q_cur / temp)`, `v_cur = sorted_sum(pi_cur * q_cur) + v_0`,
     `q_pa = sorted_sum(prev_a * prev_q) + v_0`, `delta = clip(prev_r + gamma*v_cur - q_pa, -3, 3)`,
     `em = delta * prev_a`, and `O(1)` sorted 1-hop readout credit `m_i = sorted_sum_m(W_d[m, i] * em[m])`.
  3. Strictly causal end-of-`(t-1)` updates for `v_0`, bias `b_d`, `W_d[I<-*]` (via 0-extra-param
     forward analytic trace `E`), and `W_d[M<-I]` using optional surprise-gated
     edge-local adaptive metaplasticity (`beta_1, beta_2`) under uniform muP cap `w_cap`.
  4. Post-update Zero-Bias Action Readout `q_after` (`out_logits`), temperature `temp`-scaled
     log-softmax + Gumbel action sampling, and `v_after` (`out_value`).
  5. End-of-tick 0-param forward analytic trace `E`, `E_b` update and history rotation.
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
ADAPT_EPS = 1e-5


def init_minimal_v2_batch(
    *,
    b_size: int,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    birth_seeds: list[int],
    p_conn: float | torch.Tensor,
    init_std_blocks: tuple[float, float, float] | torch.Tensor,
    init_std_b: float | torch.Tensor,
    lr_blocks: tuple[float, float, float, float] | torch.Tensor,
    lr_b: float | torch.Tensor,
    alpha: float | torch.Tensor,
    gamma: float | torch.Tensor,
    v_lr: float | torch.Tensor,
    rho_0: float | torch.Tensor,
    temp: float | torch.Tensor = 0.05,
    beta_1: float | torch.Tensor = 0.85,
    beta_2: float | torch.Tensor = 0.98,
    w_delta_std: float | torch.Tensor = 0.0,
    w_cap: float | torch.Tensor = 64.0,
    decay_init: bool = False,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Construct `(state_bufs, param_bufs)` with explicit muP scaling and birth-fixed `inv_d`."""
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")
    if port_dim <= 0 or port_dim > MAX_P:
        raise ValueError(f"port_dim={port_dim} must be in [1, {MAX_P}]")
    if num_neurons <= 0 or num_neurons > MAX_N:
        raise ValueError(f"num_neurons={num_neurons} must be in [1, {MAX_N}]")
    if action_dim <= 0 or action_dim > MAX_A:
        raise ValueError(f"action_dim={action_dim} must be in [1, {MAX_A}]")

    v_tot = port_dim + num_neurons + action_dim
    s_sl = slice(0, port_dim)
    i_sl = slice(port_dim, port_dim + num_neurons)
    m_sl = slice(port_dim + num_neurons, v_tot)

    def _vec(val: float | torch.Tensor) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            t = val.to(device=device, dtype=torch.float32)
            return t.expand(b_size).contiguous() if t.ndim == 0 else t.contiguous()
        return torch.full((b_size,), float(val), dtype=torch.float32, device=device)

    def _mat_blk(val: tuple[float, ...] | torch.Tensor, width: int) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            t = val.to(device=device, dtype=torch.float32)
            if t.ndim == 1:
                t = t.unsqueeze(0).expand(b_size, width)
            return t.contiguous()
        return torch.tensor(val, dtype=torch.float32, device=device).unsqueeze(0).expand(b_size, width).contiguous()

    p_conn_v = _vec(p_conn)
    is_blk = _mat_blk(init_std_blocks, 3)  # (B, 3): I<-S, I<-I, I<-M
    is_b_v = _vec(init_std_b)
    lr_blk = _mat_blk(lr_blocks, 4)        # (B, 4): I<-S, I<-I, I<-M, M<-I
    w_d_std_v = _vec(w_delta_std)
    w_cap_v = _vec(w_cap)

    seed_draws: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    u_list, gw_list, gb_list, gd_list = [], [], [], []
    for raw_seed in birth_seeds:
        s_key = int(raw_seed)
        if s_key not in seed_draws:
            gen = torch.Generator(device="cpu").manual_seed(s_key)
            ub = torch.rand((v_tot, v_tot), generator=gen, dtype=torch.float32)
            gwb = torch.randn((v_tot, v_tot), generator=gen, dtype=torch.float32)
            gbb = torch.randn((num_neurons,), generator=gen, dtype=torch.float32)
            gdb = torch.randn((num_neurons,), generator=gen, dtype=torch.float32)
            seed_draws[s_key] = (ub, gwb, gbb, gdb)
        ub, gwb, gbb, gdb = seed_draws[s_key]
        u_list.append(ub)
        gw_list.append(gwb)
        gb_list.append(gbb)
        gd_list.append(gdb)

    u_edge = torch.stack(u_list, dim=0).to(device=device)
    g_w = torch.stack(gw_list, dim=0).to(device=device)
    g_b = torch.stack(gb_list, dim=0).to(device=device)
    g_delta = torch.stack(gd_list, dim=0).to(device=device)

    # Self-loops enabled in I<-I!
    p_ii = p_conn_v[:, None, None].expand(b_size, num_neurons, num_neurons)
    valid = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
    valid[:, i_sl, s_sl] = 1.0
    valid[:, i_sl, i_sl] = (u_edge[:, i_sl, i_sl] < p_ii).to(torch.float32)
    valid[:, i_sl, m_sl] = 1.0
    valid[:, m_sl, i_sl] = 1.0

    # Birth-fixed expected degree per incoming block (never recomputed on lesion)
    exp_deg = torch.ones((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
    exp_deg[:, i_sl, s_sl] = float(port_dim)
    exp_deg[:, i_sl, i_sl] = (p_conn_v * float(num_neurons)).clamp_min(1.0)[:, None, None]
    exp_deg[:, i_sl, m_sl] = float(action_dim)
    exp_deg[:, m_sl, i_sl] = float(num_neurons)
    inv_d = (1.0 / exp_deg) * valid

    init_std_mat = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
    init_std_mat[:, i_sl, s_sl] = is_blk[:, 0:1, None]
    init_std_mat[:, i_sl, i_sl] = is_blk[:, 1:2, None]
    init_std_mat[:, i_sl, m_sl] = is_blk[:, 2:3, None]

    # Explicit muP: W_init scaled by 1/sqrt(d_exp), plastic W_d scaled outside by 1/d_exp
    w_init_raw = (g_w * valid * init_std_mat) * torch.rsqrt(exp_deg)
    if decay_init:
        w_init = torch.zeros_like(w_init_raw)
        w_d_init = (w_init_raw * exp_deg).clamp(-w_cap_v[:, None, None], w_cap_v[:, None, None]) * valid
    else:
        w_init = w_init_raw
        w_d_init = torch.zeros_like(w_init_raw)

    lr_mat = torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device)
    for blk_idx, (r_sl, c_sl) in enumerate(((i_sl, s_sl), (i_sl, i_sl), (i_sl, m_sl), (m_sl, i_sl))):
        lr_mat[:, r_sl, c_sl] = lr_blk[:, blk_idx : blk_idx + 1, None]
    lr_mat = lr_mat * valid

    param_bufs = {
        "W_init": w_init.contiguous(),
        "valid": valid.contiguous(),
        "inv_d": inv_d.contiguous(),
        "lr_mat": lr_mat.contiguous(),
        "b_init": (g_b * is_b_v[:, None]).contiguous(),
        "w_delta": (g_delta * w_d_std_v[:, None]).contiguous(),
        "alpha": _vec(alpha).contiguous(),
        "lr_b": _vec(lr_b).contiguous(),
        "v_lr": _vec(v_lr).contiguous(),
        "gamma": _vec(gamma).contiguous(),
        "rho_0": _vec(rho_0).contiguous(),
        "temp": _vec(temp).contiguous(),
        "beta_1": _vec(beta_1).contiguous(),
        "beta_2": _vec(beta_2).contiguous(),
        "w_cap": w_cap_v.contiguous(),
    }
    state_bufs = {
        "h": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "prev_h": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "prev_a": torch.zeros((b_size, action_dim), dtype=torch.float32, device=device),
        "prev_q": torch.zeros((b_size, action_dim), dtype=torch.float32, device=device),
        "prev_delta": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "v_0": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "b_d": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "E_b": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "M_b": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "V_b": torch.zeros((b_size, num_neurons), dtype=torch.float32, device=device),
        "W_d": w_d_init.contiguous(),
        "E": torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device),
        "M_tr": torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device),
        "V_sq": torch.zeros((b_size, v_tot, v_tot), dtype=torch.float32, device=device),
    }
    return state_bufs, param_bufs


def permute_v2_state_and_params(
    state_bufs: dict[str, torch.Tensor],
    param_bufs: dict[str, torch.Tensor],
    port_perm: torch.Tensor,
    action_perm: torch.Tensor,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Permute sensory (S) and motor (M) graph indices identically across all matrices."""
    dev = param_bufs["valid"].device
    pp_dev = port_perm.to(dev)
    ap_dev = action_perm.to(dev)
    v_tot = port_dim + num_neurons + action_dim
    v_perm = torch.arange(v_tot, dtype=torch.long, device=dev)
    v_perm[:port_dim] = pp_dev
    v_perm[port_dim + num_neurons : port_dim + num_neurons + action_dim] = port_dim + num_neurons + ap_dev

    def _pmat(t: torch.Tensor) -> torch.Tensor:
        return t[:, v_perm][:, :, v_perm].contiguous()

    new_state = {
        "h": state_bufs["h"].clone(),
        "prev_h": state_bufs["prev_h"].clone(),
        "prev_a": state_bufs["prev_a"][:, ap_dev].contiguous(),
        "prev_q": state_bufs["prev_q"][:, ap_dev].contiguous(),
        "prev_delta": state_bufs["prev_delta"].clone(),
        "v_0": state_bufs["v_0"].clone(),
        "b_d": state_bufs["b_d"].clone(),
        "E_b": state_bufs["E_b"].clone(),
        "M_b": state_bufs["M_b"].clone(),
        "V_b": state_bufs["V_b"].clone(),
        "W_d": _pmat(state_bufs["W_d"]),
        "E": _pmat(state_bufs["E"]),
        "M_tr": _pmat(state_bufs["M_tr"]),
        "V_sq": _pmat(state_bufs["V_sq"]),
    }
    new_param = {
        **param_bufs,
        "W_init": _pmat(param_bufs["W_init"]),
        "valid": _pmat(param_bufs["valid"]),
        "inv_d": _pmat(param_bufs["inv_d"]),
        "lr_mat": _pmat(param_bufs["lr_mat"]),
        "b_init": param_bufs["b_init"].clone(),
        "w_delta": param_bufs["w_delta"].clone(),
    }
    return new_state, new_param


def step_minimal_v2_pytorch(
    *,
    b_size: int,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    t_step: int,
    plastic: bool,
    use_trace: bool,
    use_delta_fb: bool,
    use_adapt: bool = True,
    use_dgate: bool = True,
    deterministic: bool,
    x_t: torch.Tensor,
    prev_reward: torch.Tensor,
    gumbel_noise: torch.Tensor | None,
    lesion_mask: torch.Tensor | None,
    state_bufs: dict[str, torch.Tensor],
    param_bufs: dict[str, torch.Tensor],
    out_bufs: dict[str, torch.Tensor],
) -> None:
    """Exact pure-FP32 PyTorch reference matching `minimal_v2_nvrtc_step`."""
    if not deterministic and gumbel_noise is None:
        raise ValueError("gumbel_noise must be provided when deterministic=False")

    s_sl = slice(0, port_dim)
    i_sl = slice(port_dim, port_dim + num_neurons)
    m_sl = slice(port_dim + num_neurons, port_dim + num_neurons + action_dim)

    w_init = param_bufs["W_init"]
    valid = param_bufs["valid"]
    inv_d = param_bufs["inv_d"]
    lr_mat = param_bufs["lr_mat"]
    alpha = param_bufs["alpha"][:, None]
    beta_1 = param_bufs["beta_1"]
    beta_2 = param_bufs["beta_2"]
    w_cap = param_bufs["w_cap"]

    h = state_bufs["h"]
    prev_h = state_bufs["prev_h"]
    prev_a = state_bufs["prev_a"]
    prev_q = state_bufs["prev_q"]
    prev_delta = state_bufs["prev_delta"]
    v_0 = state_bufs["v_0"]
    b_d = state_bufs["b_d"]
    e_b = state_bufs["E_b"]
    m_b = state_bufs["M_b"]
    v_b = state_bufs["V_b"]
    w_d = state_bufs["W_d"]
    e_mat = state_bufs["E"]
    m_tr = state_bufs["M_tr"]
    v_sq = state_bufs["V_sq"]

    # Step 1: Forward integration (pure W + b + tanh + scalar leak + delta_{t-1})
    w_eff = w_init + w_d * inv_d
    s_sum = _sorted_sum_last(w_eff[:, i_sl, s_sl] * x_t[:, None, :])
    i_sum = (w_eff[:, i_sl, i_sl] * prev_h[:, None, :]).sum(dim=-1)
    m_sum = _sorted_sum_last(w_eff[:, i_sl, m_sl] * prev_a[:, None, :])
    d_fb = torch.tanh(prev_delta)[:, None] if use_delta_fb else torch.zeros((b_size, 1), dtype=torch.float32, device=h.device)
    u = ((s_sum + i_sum) + m_sum) + param_bufs["w_delta"] * d_fb + (param_bufs["b_init"] + b_d)

    lm = torch.ones_like(h) if lesion_mask is None else lesion_mask
    th = torch.tanh(u)
    h_new = ((1.0 - alpha) * h + alpha * th) * lm
    dact = (1.0 - th * th) * lm
    h.copy_(h_new)

    # Step 2: Pre-update Zero-Bias Action-Value Q-TD & O(1) sorted 1-hop readout credit
    if t_step > 0 and plastic:
        q_cur = (w_eff[:, m_sl, i_sl] * h_new[:, None, :]).sum(dim=-1)
        sc_cur = q_cur / param_bufs["temp"][:, None]
        max_sc = sc_cur.max(dim=-1, keepdim=True).values
        ex_cur = torch.exp(sc_cur - max_sc)
        pi_cur = ex_cur / _sorted_sum_last(ex_cur)[:, None]
        v_cur = _sorted_sum_last(pi_cur * q_cur) + v_0
        q_pa = _sorted_sum_last(prev_a * prev_q) + v_0

        delta = torch.clamp(prev_reward + param_bufs["gamma"] * v_cur - q_pa, -3.0, 3.0)
        d_mag = torch.abs(torch.tanh(delta))
        keep_w = 1.0 - torch.clamp(param_bufs["rho_0"] * d_mag, max=0.99)
        sg = d_mag if use_dgate else torch.ones_like(d_mag)

        em = delta[:, None] * prev_a
        w_mi_t = w_d[:, m_sl, i_sl].transpose(1, 2)  # (B, N, A)
        m_i = _sorted_sum_last(w_mi_t * em[:, None, :])  # O(1) width-invariant!
        v_0.copy_(torch.clamp(v_0 + param_bufs["v_lr"] * delta, -3.0, 3.0))

        # Step 3: Edge-local surprise-gated adaptive metaplasticity updates
        inv_bc1 = torch.where(
            beta_1 > 0.0,
            1.0 / torch.clamp_min(1.0 - torch.pow(beta_1, float(t_step)), 1e-6),
            torch.ones_like(beta_1),
        )
        inv_bc2 = 1.0 / torch.clamp_min(1.0 - torch.pow(beta_2, float(t_step)), 1e-6)

        g_b = m_i * e_b
        if use_adapt:
            mb_upd = torch.where(
                beta_1[:, None] > 0.0,
                beta_1[:, None] * m_b + (1.0 - beta_1[:, None]) * g_b,
                g_b,
            )
            vb_upd = beta_2[:, None] * v_b + (1.0 - beta_2[:, None]) * (g_b * g_b)
            m_b.copy_(mb_upd)
            v_b.copy_(vb_upd)
            step_b = (m_b * inv_bc1[:, None]) / (torch.sqrt(v_b * inv_bc2[:, None]) + ADAPT_EPS)
        else:
            step_b = g_b
        b_d.copy_(torch.clamp(keep_w[:, None] * b_d + (param_bufs["lr_b"] * sg)[:, None] * step_b, -8.0, 8.0) * lm)

        mod_mat = torch.zeros_like(w_d)
        mod_mat[:, i_sl, :] = m_i[:, :, None]
        mod_mat[:, m_sl, i_sl] = em[:, :, None]

        tr_eff = e_mat.clone()
        tr_eff[:, m_sl, i_sl] = prev_h[:, None, :].expand(b_size, action_dim, num_neurons)
        g_mat = mod_mat * tr_eff
        if use_adapt:
            b1_3 = beta_1[:, None, None]
            b2_3 = beta_2[:, None, None]
            m_upd = torch.where(b1_3 > 0.0, b1_3 * m_tr + (1.0 - b1_3) * g_mat, g_mat)
            v_upd = b2_3 * v_sq + (1.0 - b2_3) * (g_mat * g_mat)
            m_tr.copy_(torch.where(valid > 0.0, m_upd, m_tr))
            v_sq.copy_(torch.where(valid > 0.0, v_upd, v_sq))
            step_mat = (m_tr * inv_bc1[:, None, None]) / (torch.sqrt(v_sq * inv_bc2[:, None, None]) + ADAPT_EPS)
        else:
            step_mat = g_mat

        cap_b2 = w_cap[:, None, None]
        wd_upd = torch.clamp(keep_w[:, None, None] * w_d + (lr_mat * sg[:, None, None]) * step_mat, -cap_b2, cap_b2)
        w_d.copy_(torch.where(valid > 0.0, wd_upd, w_d))
    else:
        delta = torch.zeros_like(v_0)

    # Step 4: Post-update zero-bias Q_after, log-softmax action choice, and V_after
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

    # Step 5: End-of-tick 0-param forward analytic trace update & history rotation
    keep_tr = (1.0 - alpha) if use_trace else torch.zeros_like(alpha)
    e_b.copy_((keep_tr * e_b + alpha * dact) * lm)

    keep_tr_m = keep_tr[:, None]
    alpha_m = alpha[:, None]
    e_is = keep_tr_m * e_mat[:, i_sl, s_sl] + alpha_m * (dact[:, :, None] * x_t[:, None, :])
    e_ii = keep_tr_m * e_mat[:, i_sl, i_sl] + alpha_m * (dact[:, :, None] * prev_h[:, None, :])
    e_im = keep_tr_m * e_mat[:, i_sl, m_sl] + alpha_m * (dact[:, :, None] * prev_a[:, None, :])

    e_new = e_mat.clone()
    e_new[:, i_sl, s_sl] = e_is * valid[:, i_sl, s_sl]
    e_new[:, i_sl, i_sl] = e_ii * valid[:, i_sl, i_sl]
    e_new[:, i_sl, m_sl] = e_im * valid[:, i_sl, m_sl]
    e_mat.copy_(e_new)

    prev_h.copy_(h_new)
    prev_a.copy_(a_new)
    prev_q.copy_(q_after)
    prev_delta.copy_(delta)


_V2_STEP_KERNEL_SRC = r"""
#define MAX_P 64
#define MAX_N 128
#define MAX_A 8
#define ADAPT_EPS 1e-5f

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
    float g,
    float* m_ptr,
    float* v_ptr,
    int use_adapt,
    float beta1,
    float beta2,
    float inv_bc1,
    float inv_bc2
) {
    if (!use_adapt) {
        return g;
    }
    float m_new = (beta1 > 0.0f) ? (beta1 * (*m_ptr) + (1.0f - beta1) * g) : g;
    float v_new = beta2 * (*v_ptr) + (1.0f - beta2) * (g * g);
    *m_ptr = m_new;
    *v_ptr = v_new;
    return (m_new * inv_bc1) / (sqrtf(v_new * inv_bc2) + ADAPT_EPS);
}

extern "C" __global__ void minimal_v2_step_fused_kernel(
    int B,
    int P,
    int N,
    int A,
    int V,
    int t_step,
    int plastic,
    int use_trace,
    int use_delta_fb,
    int use_adapt,
    int use_dgate,
    int deterministic,
    int has_gumbel,
    int has_lesion,
    const float* __restrict__ x_t,
    const float* __restrict__ prev_reward,
    const float* __restrict__ gumbel_noise,
    const float* __restrict__ lesion_mask,
    float* __restrict__ h,
    float* __restrict__ prev_h,
    float* __restrict__ prev_a,
    float* __restrict__ prev_q,
    float* __restrict__ prev_delta,
    float* __restrict__ v_0,
    float* __restrict__ b_d,
    float* __restrict__ E_b,
    float* __restrict__ M_b_arr,
    float* __restrict__ V_b_arr,
    const float* __restrict__ W_init,
    float* __restrict__ W_d,
    float* __restrict__ E,
    float* __restrict__ M_tr,
    float* __restrict__ V_sq,
    const float* __restrict__ valid,
    const float* __restrict__ inv_d,
    const float* __restrict__ lr_mat,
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
    float* __restrict__ out_value
) {
    int b = (int)blockIdx.x;
    if (b >= B) {
        return;
    }
    int tid = (int)threadIdx.x;

    __shared__ float sh_x[MAX_P];
    __shared__ float sm_ph[MAX_N];
    __shared__ float sm_pa[MAX_A];
    __shared__ float sm_pq[MAX_A];
    __shared__ float sh_h_new[MAX_N];
    __shared__ float sh_dact[MAX_N];
    __shared__ float sh_em[MAX_A];
    __shared__ float sh_q[MAX_A];
    __shared__ float sh_sc[MAX_A];
    __shared__ float sh_a_new[MAX_A];
    __shared__ float sh_delta;
    __shared__ float sh_sg;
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
        sm_ph[i] = prev_h[b * N + i];
    }
    __syncthreads();

    const float* W_init_b = W_init + (size_t)b * (size_t)V * (size_t)V;
    float* W_d_b = W_d + (size_t)b * (size_t)V * (size_t)V;
    float* E_mat_cur = E + (size_t)b * (size_t)V * (size_t)V;
    float* M_tr_b = M_tr + (size_t)b * (size_t)V * (size_t)V;
    float* V_sq_b = V_sq + (size_t)b * (size_t)V * (size_t)V;
    const float* valid_b = valid + (size_t)b * (size_t)V * (size_t)V;
    const float* inv_d_b = inv_d + (size_t)b * (size_t)V * (size_t)V;
    const float* lr_mat_b = lr_mat + (size_t)b * (size_t)V * (size_t)V;

    float alpha_b = alpha_arr[b];
    float lr_b_b = lr_b_arr[b];
    float v_lr_b = v_lr_arr[b];
    float gamma_b = gamma_arr[b];
    float rho0_b = rho_0_arr[b];
    float temp_b = temp_arr[b];
    float beta1_b = beta1_arr[b];
    float beta2_b = beta2_arr[b];
    float w_cap_b = w_cap_arr[b];
    float d_fb_b = (use_delta_fb) ? tanhf(prev_delta[b]) : 0.0f;

    // Step 1: Forward integration
    for (int i = tid; i < N; i += blockDim.x) {
        int row = P + i;
        float vals_s[MAX_P];
        for (int s = 0; s < P; ++s) {
            int idx = row * V + s;
            float we = W_init_b[idx] + W_d_b[idx] * inv_d_b[idx];
            vals_s[s] = we * sh_x[s];
        }
        float s_sum = sorted_sum(vals_s, P);

        float i_sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            int idx = row * V + (P + j);
            float we = W_init_b[idx] + W_d_b[idx] * inv_d_b[idx];
            i_sum += we * sm_ph[j];
        }

        float vals_m[MAX_A];
        for (int m = 0; m < A; ++m) {
            int idx = row * V + (P + N + m);
            float we = W_init_b[idx] + W_d_b[idx] * inv_d_b[idx];
            vals_m[m] = we * sm_pa[m];
        }
        float m_sum = sorted_sum(vals_m, A);

        float u = ((s_sum + i_sum) + m_sum) + w_delta[b * N + i] * d_fb_b + (b_init[b * N + i] + b_d[b * N + i]);
        float th = tanhf(u);
        float lm = (has_lesion) ? lesion_mask[b * N + i] : 1.0f;
        float h_new = ((1.0f - alpha_b) * h[b * N + i] + alpha_b * th) * lm;
        h[b * N + i] = h_new;
        sh_h_new[i] = h_new;
        sh_dact[i] = (1.0f - th * th) * lm;
    }
    __syncthreads();

    // Step 2a: Pre-update q_cur
    if (t_step > 0 && plastic && tid < A) {
        int m_row = P + N + tid;
        float acc = 0.0f;
        for (int i = 0; i < N; ++i) {
            int idx = m_row * V + (P + i);
            acc += (W_init_b[idx] + W_d_b[idx] * inv_d_b[idx]) * sh_h_new[i];
        }
        sh_q[tid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float v0_cur = v_0[b];
        float delta = 0.0f;
        float sg = 1.0f;
        float keep_w = 1.0f;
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
            float d_mag = fabsf(tanhf(delta));
            keep_w = 1.0f - fminf(0.99f, rho0_b * d_mag);
            sg = (use_dgate) ? d_mag : 1.0f;
            v0_cur = clip_f(v0_cur + v_lr_b * delta, -3.0f, 3.0f);
            v_0[b] = v0_cur;
            for (int m = 0; m < A; ++m) {
                sh_em[m] = delta * sm_pa[m];
            }
        } else {
            for (int m = 0; m < A; ++m) {
                sh_em[m] = 0.0f;
            }
        }
        sh_delta = delta;
        sh_sg = sg;
        sh_keep_w = keep_w;
        sh_v0_cur = v0_cur;
    }
    __syncthreads();

    // Step 2b & 3: O(1) sorted 1-hop credit m_i & edge-local adaptive metaplasticity updates
    if (t_step > 0 && plastic) {
        float sg = sh_sg;
        float keep_w = sh_keep_w;
        float inv_bc1 = (use_adapt && beta1_b > 0.0f) ? (1.0f / fmaxf(1e-6f, 1.0f - powf(beta1_b, (float)t_step))) : 1.0f;
        float inv_bc2 = (use_adapt) ? (1.0f / fmaxf(1e-6f, 1.0f - powf(beta2_b, (float)t_step))) : 1.0f;

        for (int i = tid; i < N; i += blockDim.x) {
            float lm = (has_lesion) ? lesion_mask[b * N + i] : 1.0f;
            float ph_i = sm_ph[i];

            float vals_fb[MAX_A];
            for (int m = 0; m < A; ++m) {
                int idx_mi = (P + N + m) * V + (P + i);
                vals_fb[m] = W_d_b[idx_mi] * sh_em[m];
            }
            float mi = sorted_sum(vals_fb, A);

            int idx_b = b * N + i;
            float step_b = adapt_step(mi * E_b[idx_b], &M_b_arr[idx_b], &V_b_arr[idx_b], use_adapt, beta1_b, beta2_b, inv_bc1, inv_bc2);
            b_d[idx_b] = clip_f(keep_w * b_d[idx_b] + (lr_b_b * sg) * step_b, -8.0f, 8.0f) * lm;

            int row = P + i;
            for (int s = 0; s < P; ++s) {
                int idx = row * V + s;
                if (valid_b[idx] > 0.0f) {
                    float st = adapt_step(mi * E_mat_cur[idx], &M_tr_b[idx], &V_sq_b[idx], use_adapt, beta1_b, beta2_b, inv_bc1, inv_bc2);
                    W_d_b[idx] = clip_f(keep_w * W_d_b[idx] + (lr_mat_b[idx] * sg) * st, -w_cap_b, w_cap_b);
                }
            }
            for (int j = 0; j < N; ++j) {
                int idx = row * V + (P + j);
                if (valid_b[idx] > 0.0f) {
                    float st = adapt_step(mi * E_mat_cur[idx], &M_tr_b[idx], &V_sq_b[idx], use_adapt, beta1_b, beta2_b, inv_bc1, inv_bc2);
                    W_d_b[idx] = clip_f(keep_w * W_d_b[idx] + (lr_mat_b[idx] * sg) * st, -w_cap_b, w_cap_b);
                }
            }
            for (int m = 0; m < A; ++m) {
                int idx = row * V + (P + N + m);
                if (valid_b[idx] > 0.0f) {
                    float st = adapt_step(mi * E_mat_cur[idx], &M_tr_b[idx], &V_sq_b[idx], use_adapt, beta1_b, beta2_b, inv_bc1, inv_bc2);
                    W_d_b[idx] = clip_f(keep_w * W_d_b[idx] + (lr_mat_b[idx] * sg) * st, -w_cap_b, w_cap_b);
                }
            }
            for (int m = 0; m < A; ++m) {
                int idx_mi = (P + N + m) * V + (P + i);
                if (valid_b[idx_mi] > 0.0f) {
                    float st = adapt_step(sh_em[m] * ph_i, &M_tr_b[idx_mi], &V_sq_b[idx_mi], use_adapt, beta1_b, beta2_b, inv_bc1, inv_bc2);
                    W_d_b[idx_mi] = clip_f(keep_w * W_d_b[idx_mi] + (lr_mat_b[idx_mi] * sg) * st, -w_cap_b, w_cap_b);
                }
            }
        }
    }
    __syncthreads();

    // Step 4: Post-update Q_after, log-softmax, action choice, and V_after
    if (tid < A) {
        int m_row = P + N + tid;
        float acc = 0.0f;
        for (int i = 0; i < N; ++i) {
            int idx = m_row * V + (P + i);
            acc += (W_init_b[idx] + W_d_b[idx] * inv_d_b[idx]) * sh_h_new[i];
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

    // Step 5: End-of-tick 0-param forward analytic trace update & rotation
    float keep_tr = (use_trace) ? (1.0f - alpha_b) : 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        int row = P + i;
        float lm = (has_lesion) ? lesion_mask[b * N + i] : 1.0f;
        float dact_i = sh_dact[i];
        E_b[b * N + i] = (keep_tr * E_b[b * N + i] + alpha_b * dact_i) * lm;

        for (int s = 0; s < P; ++s) {
            int idx = row * V + s;
            if (valid_b[idx] > 0.0f) {
                E_mat_cur[idx] = keep_tr * E_mat_cur[idx] + alpha_b * dact_i * sh_x[s];
            }
        }
        for (int j = 0; j < N; ++j) {
            int idx = row * V + (P + j);
            if (valid_b[idx] > 0.0f) {
                E_mat_cur[idx] = keep_tr * E_mat_cur[idx] + alpha_b * dact_i * sm_ph[j];
            }
        }
        for (int m = 0; m < A; ++m) {
            int idx = row * V + (P + N + m);
            if (valid_b[idx] > 0.0f) {
                E_mat_cur[idx] = keep_tr * E_mat_cur[idx] + alpha_b * dact_i * sm_pa[m];
            }
        }
        prev_h[b * N + i] = sh_h_new[i];
    }
    if (tid < A) {
        prev_a[b * A + tid] = sh_a_new[tid];
        prev_q[b * A + tid] = sh_q[tid];
    }
}
"""

_V2_STEP_MODULES: dict[int, tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}


def _get_v2_step_fn(device: torch.device) -> tuple[Any, ctypes.c_void_p]:
    backend = get_minimal_nvrtc_backend()
    dev_idx = 0 if device.index is None else int(device.index)
    if dev_idx not in _V2_STEP_MODULES:
        src = _V2_STEP_KERNEL_SRC.encode("ascii")
        _V2_STEP_MODULES[dev_idx] = backend._compile_and_load(
            dev_idx, src, b"minimal_v2_step_fused_qad.cu", b"minimal_v2_step_fused_kernel"
        )
    return backend, _V2_STEP_MODULES[dev_idx][1]


def minimal_v2_nvrtc_step(
    *,
    b_size: int,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    t_step: int,
    plastic: bool,
    use_trace: bool,
    use_delta_fb: bool,
    use_adapt: bool = True,
    use_dgate: bool = True,
    deterministic: bool,
    x_t: torch.Tensor,
    prev_reward: torch.Tensor,
    gumbel_noise: torch.Tensor | None,
    lesion_mask: torch.Tensor | None,
    state_bufs: dict[str, torch.Tensor],
    param_bufs: dict[str, torch.Tensor],
    out_bufs: dict[str, torch.Tensor],
) -> None:
    """Launch the single-pass fused NVRTC kernel for `minimal-graph-v2`."""
    if not deterministic and gumbel_noise is None:
        raise ValueError("gumbel_noise must be provided when deterministic=False")
    if port_dim <= 0 or port_dim > MAX_P:
        raise ValueError(f"port_dim={port_dim} must be in [1, {MAX_P}]")
    if num_neurons <= 0 or num_neurons > MAX_N:
        raise ValueError(f"num_neurons={num_neurons} must be in [1, {MAX_N}]")
    if action_dim <= 0 or action_dim > MAX_A:
        raise ValueError(f"action_dim={action_dim} must be in [1, {MAX_A}]")

    dev = x_t.device
    if dev.type != "cuda":
        raise ValueError(f"minimal_v2_nvrtc_step requires a CUDA device, got {dev}")

    v_tot = port_dim + num_neurons + action_dim
    x_t = x_t.contiguous()
    prev_reward = prev_reward.contiguous()
    if gumbel_noise is not None:
        gumbel_noise = gumbel_noise.contiguous()
    if lesion_mask is not None:
        lesion_mask = lesion_mask.contiguous()

    backend, fn = _get_v2_step_fn(dev)

    def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(0 if t is None else int(t.data_ptr()))

    args = [
        ctypes.c_int(int(b_size)),
        ctypes.c_int(int(port_dim)),
        ctypes.c_int(int(num_neurons)),
        ctypes.c_int(int(action_dim)),
        ctypes.c_int(int(v_tot)),
        ctypes.c_int(int(t_step)),
        ctypes.c_int(1 if plastic else 0),
        ctypes.c_int(1 if use_trace else 0),
        ctypes.c_int(1 if use_delta_fb else 0),
        ctypes.c_int(1 if use_adapt else 0),
        ctypes.c_int(1 if use_dgate else 0),
        ctypes.c_int(1 if deterministic else 0),
        ctypes.c_int(1 if gumbel_noise is not None else 0),
        ctypes.c_int(1 if lesion_mask is not None else 0),
        _ptr(x_t),
        _ptr(prev_reward),
        _ptr(gumbel_noise),
        _ptr(lesion_mask),
        _ptr(state_bufs["h"]),
        _ptr(state_bufs["prev_h"]),
        _ptr(state_bufs["prev_a"]),
        _ptr(state_bufs["prev_q"]),
        _ptr(state_bufs["prev_delta"]),
        _ptr(state_bufs["v_0"]),
        _ptr(state_bufs["b_d"]),
        _ptr(state_bufs["E_b"]),
        _ptr(state_bufs["M_b"]),
        _ptr(state_bufs["V_b"]),
        _ptr(param_bufs["W_init"]),
        _ptr(state_bufs["W_d"]),
        _ptr(state_bufs["E"]),
        _ptr(state_bufs["M_tr"]),
        _ptr(state_bufs["V_sq"]),
        _ptr(param_bufs["valid"]),
        _ptr(param_bufs["inv_d"]),
        _ptr(param_bufs["lr_mat"]),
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
    ]
    arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    rc = backend.nvcuda.cuLaunchKernel(
        fn,
        int(b_size), 1, 1,
        128, 1, 1,
        0,
        stream_ptr,
        arg_ptrs,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(minimal_v2_step_fused_kernel) failed: rc={rc}")


def run_verify(device: torch.device) -> dict[str, Any]:
    """Verify NVRTC equivalence, 0.0 dual-perm, brain-dead, tax invariance, muP O(1) width & speed."""
    import json
    from experiments.genomic_agent.litmus_worlds import (
        SubspaceDriftConfig,
        SubspaceDriftWorld,
        TemporalXORDistractorConfig,
        TemporalXORDistractorWorld,
    )
    from experiments.genomic_agent.world import DEV_WORLD_SEEDS

    gen_cpu = torch.Generator(device="cpu").manual_seed(404)
    results: dict[str, Any] = {}

    # 1. NVRTC vs PyTorch equivalence across (P, N, A, trace, dfb, adapt, dgate, beta_1, decay_init, lesion)
    parity_cases = (
        (12, 64, 4, True, True, True, True, 0.85, False, True),
        (16, 64, 4, False, True, True, True, 0.0, True, False),
        (12, 128, 4, True, False, False, False, 0.0, False, True),
    )
    early_state_err = early_wd_err = max_log = max_val = max_wd = max_e = 0.0
    act_mis = 0
    for p_dim, n_neu, a_dim, use_tr, use_dfb, use_adp, use_dg, b1_v, dec_init, use_les in parity_cases:
        b_sz = 4
        sb_c, pb_c = init_minimal_v2_batch(
            b_size=b_sz, port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim,
            birth_seeds=[10 + k for k in range(b_sz)],
            p_conn=0.45, init_std_blocks=(1.6, 1.1, 0.3), init_std_b=0.5,
            lr_blocks=(0.6, 0.5, 0.2, 0.45), lr_b=0.05,
            alpha=0.45, gamma=0.65, v_lr=0.1, rho_0=0.01, temp=0.12,
            beta_1=b1_v, beta_2=0.98, w_delta_std=0.4, w_cap=64.0,
            decay_init=dec_init, device=device,
        )
        sb_p = {k: v.clone() for k, v in sb_c.items()}
        pb_p = {k: v.clone() for k, v in pb_c.items()}
        ob_c = {
            "action": torch.zeros((b_sz,), dtype=torch.int64, device=device),
            "logits": torch.zeros((b_sz, a_dim), dtype=torch.float32, device=device),
            "value": torch.zeros((b_sz,), dtype=torch.float32, device=device),
        }
        ob_p = {k: v.clone() for k, v in ob_c.items()}
        les = None
        if use_les:
            les = torch.ones((b_sz, n_neu), dtype=torch.float32, device=device)
            les[:, : n_neu // 4] = 0.0
        gumbels = sample_gumbel_stream(25, b_sz, a_dim, seed=555, device=device)
        prev_r = torch.zeros((b_sz,), dtype=torch.float32, device=device)
        for t in range(25):
            xt = torch.randn((b_sz, p_dim), generator=gen_cpu, dtype=torch.float32).to(device)
            kw = dict(
                b_size=b_sz, port_dim=p_dim, num_neurons=n_neu, action_dim=a_dim, t_step=t,
                plastic=True, use_trace=use_tr, use_delta_fb=use_dfb, use_adapt=use_adp,
                use_dgate=use_dg, deterministic=False,
                x_t=xt, prev_reward=prev_r, gumbel_noise=gumbels[t], lesion_mask=les,
            )
            minimal_v2_nvrtc_step(**kw, state_bufs=sb_c, param_bufs=pb_c, out_bufs=ob_c)
            step_minimal_v2_pytorch(**kw, state_bufs=sb_p, param_bufs=pb_p, out_bufs=ob_p)
            dl = float((ob_c["logits"] - ob_p["logits"]).abs().max().item())
            dv = float((ob_c["value"] - ob_p["value"]).abs().max().item())
            dw = float((sb_c["W_d"] - sb_p["W_d"]).abs().max().item())
            de = float((sb_c["E"] - sb_p["E"]).abs().max().item())
            max_log = max(max_log, dl)
            max_val = max(max_val, dv)
            max_wd = max(max_wd, dw)
            max_e = max(max_e, de)
            if t <= 2:
                early_state_err = max(early_state_err, dl, dv, de)
                early_wd_err = max(early_wd_err, dw)
            act_mis += int((ob_c["action"] != ob_p["action"]).sum().item())
            prev_r = torch.randn((b_sz,), generator=gen_cpu, dtype=torch.float32).to(device)

    assert early_state_err < 1e-5, f"Early state parity mismatch: {early_state_err}"
    assert early_wd_err < 5e-5, f"Early W_d parity mismatch: {early_wd_err}"
    assert max(max_log, max_val) < 1e-4 and max(max_wd, max_e) < 5e-4, (
        f"25-step parity fail: log={max_log}, val={max_val}, wd={max_wd}, e={max_e}"
    )
    assert act_mis == 0, f"Action mismatches: {act_mis}"
    results["nvrtc_vs_pytorch"] = {
        "early_3step_state_diff": early_state_err,
        "early_3step_wd_diff": early_wd_err,
        "max_logit_diff": max_log,
        "max_value_diff": max_val,
        "max_wd_diff": max_wd,
        "max_e_diff": max_e,
        "action_mismatches": act_mis,
    }

    # 2. Exact 0.0 pure-FP32 dual permutation equivariance on Mirror A & Mirror B (P=16 & P=32)
    dual_perm_res: dict[str, float] = {}
    for w_name, w_cls, w_cfg in (
        ("MirrorA_P12_A4", TemporalXORDistractorWorld, TemporalXORDistractorConfig()),
        ("MirrorB_P16_A4", SubspaceDriftWorld, SubspaceDriftConfig(port_dim=16, action_dim=4, task_mode="xor2_4act")),
        ("MirrorB_P32_A4", SubspaceDriftWorld, SubspaceDriftConfig(port_dim=32, action_dim=4, task_mode="xor2_4act")),
    ):
        p_d, a_d = w_cfg.port_dim, w_cfg.action_dim
        pp = torch.randperm(p_d, generator=gen_cpu)
        ap = torch.randperm(a_d, generator=gen_cpu)
        ap_dev = ap.to(device)
        b_sz = len(DEV_WORLD_SEEDS)
        sb_o, pb_o = init_minimal_v2_batch(
            b_size=b_sz, port_dim=p_d, num_neurons=64, action_dim=a_d,
            birth_seeds=[100 + k for k in range(b_sz)],
            p_conn=0.4, init_std_blocks=(1.4, 1.0, 0.3), init_std_b=0.5,
            lr_blocks=(0.6, 0.5, 0.2, 0.45), lr_b=0.05,
            alpha=0.5, gamma=0.65, v_lr=0.1, rho_0=0.004, temp=0.12,
            beta_1=0.85, beta_2=0.98, w_delta_std=0.3, w_cap=64.0, decay_init=False, device=device,
        )
        sb_p, pb_p = permute_v2_state_and_params(sb_o, pb_o, pp, ap, p_d, 64, a_d)
        w_o = w_cls(list(DEV_WORLD_SEEDS), split="dev", config=w_cfg, device=device)
        w_p = w_o.clone_with_permutations(port_perm=pp.to(device), action_perm=ap.to(device))
        x_o, x_p = w_o.reset(), w_p.reset()
        g_eq = sample_gumbel_stream(25, b_sz, a_d, seed=909, device=device)
        g_eq_p = g_eq[:, :, ap_dev].contiguous()
        ob_o = {
            "action": torch.zeros((b_sz,), dtype=torch.int64, device=device),
            "logits": torch.zeros((b_sz, a_d), dtype=torch.float32, device=device),
            "value": torch.zeros((b_sz,), dtype=torch.float32, device=device),
        }
        ob_p = {k: v.clone() for k, v in ob_o.items()}
        r_o = torch.zeros((b_sz,), dtype=torch.float32, device=device)
        r_p = torch.zeros((b_sz,), dtype=torch.float32, device=device)
        dmax = 0.0
        dmis = 0
        for t in range(25):
            minimal_v2_nvrtc_step(
                b_size=b_sz, port_dim=p_d, num_neurons=64, action_dim=a_d, t_step=t,
                plastic=True, use_trace=True, use_delta_fb=True, use_adapt=True, use_dgate=True,
                deterministic=False, x_t=x_o, prev_reward=r_o, gumbel_noise=g_eq[t], lesion_mask=None,
                state_bufs=sb_o, param_bufs=pb_o, out_bufs=ob_o,
            )
            minimal_v2_nvrtc_step(
                b_size=b_sz, port_dim=p_d, num_neurons=64, action_dim=a_d, t_step=t,
                plastic=True, use_trace=True, use_delta_fb=True, use_adapt=True, use_dgate=True,
                deterministic=False, x_t=x_p, prev_reward=r_p, gumbel_noise=g_eq_p[t], lesion_mask=None,
                state_bufs=sb_p, param_bufs=pb_p, out_bufs=ob_p,
            )
            dmax = max(
                dmax,
                float((ob_p["logits"] - ob_o["logits"][:, ap_dev]).abs().max().item()),
                float((ob_p["value"] - ob_o["value"]).abs().max().item()),
            )
            dmis += int((ap_dev[ob_p["action"]] != ob_o["action"]).sum().item())
            x_o, r_o, _ = w_o.step(ob_o["action"])
            x_p, r_p, _ = w_p.step(ob_p["action"])
        assert dmax == 0.0 and dmis == 0, f"Dual perm fail on {w_name}: diff={dmax}, mis={dmis}"
        dual_perm_res[w_name] = dmax
    results["dual_perm_max_diff"] = dual_perm_res

    # 3. Brain-dead, -0.05 metabolic tax v_0 convergence, LIVE network -0.05 shift invariance & 25% lesion inv_d/lr shift
    sb_bd, pb_bd = init_minimal_v2_batch(
        b_size=2, port_dim=12, num_neurons=64, action_dim=4, birth_seeds=[301, 302],
        p_conn=0.4, init_std_blocks=(1.4, 1.0, 0.3), init_std_b=0.5,
        lr_blocks=(0.6, 0.5, 0.2, 0.45), lr_b=0.05,
        alpha=0.5, gamma=0.80, v_lr=0.2, rho_0=0.004, temp=0.12,
        beta_1=0.85, beta_2=0.98, w_delta_std=0.4, w_cap=64.0, device=device,
    )
    ob_bd = {
        "action": torch.zeros((2,), dtype=torch.int64, device=device),
        "logits": torch.zeros((2, 4), dtype=torch.float32, device=device),
        "value": torch.zeros((2,), dtype=torch.float32, device=device),
    }
    les_z = torch.zeros((2, 64), dtype=torch.float32, device=device)
    xr = torch.randn((2, 12), generator=gen_cpu, dtype=torch.float32).to(device)
    cr = torch.full((2,), -0.05, dtype=torch.float32, device=device)
    bd_max = 0.0
    for t in range(400):
        minimal_v2_nvrtc_step(
            b_size=2, port_dim=12, num_neurons=64, action_dim=4, t_step=t,
            plastic=True, use_trace=True, use_delta_fb=True, use_adapt=True, use_dgate=True, deterministic=True,
            x_t=xr, prev_reward=cr, gumbel_noise=None, lesion_mask=les_z, state_bufs=sb_bd, param_bufs=pb_bd, out_bufs=ob_bd,
        )
        bd_max = max(bd_max, float(ob_bd["logits"].abs().max().item()))
    tax_err = float((sb_bd["v_0"] - (-0.25)).abs().max().item())
    assert bd_max == 0.0 and tax_err < 1e-5, f"bd={bd_max}, tax_err={tax_err}"

    # Live network metabolic tax invariance check: v_0(0)=0, r_t vs v_0(0)=-0.25, r_t-0.05
    sb_l0, pb_l0 = init_minimal_v2_batch(
        b_size=4, port_dim=12, num_neurons=64, action_dim=4, birth_seeds=[401, 402, 403, 404],
        p_conn=0.4, init_std_blocks=(1.4, 1.0, 0.3), init_std_b=0.5,
        lr_blocks=(0.6, 0.5, 0.2, 0.45), lr_b=0.05,
        alpha=0.5, gamma=0.80, v_lr=0.1, rho_0=0.004, temp=0.12,
        beta_1=0.85, beta_2=0.98, w_delta_std=0.4, w_cap=64.0, device=device,
    )
    sb_lt = {k: v.clone() for k, v in sb_l0.items()}
    pb_lt = {k: v.clone() for k, v in pb_l0.items()}
    sb_lt["v_0"].fill_(-0.25)
    ob_l0 = {
        "action": torch.zeros((4,), dtype=torch.int64, device=device),
        "logits": torch.zeros((4, 4), dtype=torch.float32, device=device),
        "value": torch.zeros((4,), dtype=torch.float32, device=device),
    }
    ob_lt = {k: v.clone() for k, v in ob_l0.items()}
    g_tax = sample_gumbel_stream(40, 4, 4, seed=616, device=device)
    r_base = torch.zeros((4,), dtype=torch.float32, device=device)
    live_tax_delta_diff = 0.0
    for t in range(40):
        xt = torch.randn((4, 12), generator=gen_cpu, dtype=torch.float32).to(device)
        minimal_v2_nvrtc_step(
            b_size=4, port_dim=12, num_neurons=64, action_dim=4, t_step=t,
            plastic=True, use_trace=True, use_delta_fb=True, use_adapt=True, use_dgate=True, deterministic=False,
            x_t=xt, prev_reward=r_base, gumbel_noise=g_tax[t], lesion_mask=None, state_bufs=sb_l0, param_bufs=pb_l0, out_bufs=ob_l0,
        )
        minimal_v2_nvrtc_step(
            b_size=4, port_dim=12, num_neurons=64, action_dim=4, t_step=t,
            plastic=True, use_trace=True, use_delta_fb=True, use_adapt=True, use_dgate=True, deterministic=False,
            x_t=xt, prev_reward=(r_base - 0.05 if t > 0 else r_base), gumbel_noise=g_tax[t], lesion_mask=None,
            state_bufs=sb_lt, param_bufs=pb_lt, out_bufs=ob_lt,
        )
        live_tax_delta_diff = max(live_tax_delta_diff, float((sb_lt["prev_delta"] - sb_l0["prev_delta"]).abs().max().item()))
        assert float((ob_lt["logits"] - ob_l0["logits"]).abs().max().item()) < 1e-5
        r_base = torch.randn((4,), generator=gen_cpu, dtype=torch.float32).to(device)
    assert live_tax_delta_diff < 1e-5, f"Live tax invariance failed: {live_tax_delta_diff}"

    invd_before = pb_l0["inv_d"].clone()
    lr_before = pb_l0["lr_mat"].clone()
    les25 = torch.ones((4, 64), dtype=torch.float32, device=device)
    les25[:, :16] = 0.0
    minimal_v2_nvrtc_step(
        b_size=4, port_dim=12, num_neurons=64, action_dim=4, t_step=0,
        plastic=True, use_trace=True, use_delta_fb=True, use_adapt=True, use_dgate=True, deterministic=True,
        x_t=torch.zeros((4, 12), dtype=torch.float32, device=device),
        prev_reward=torch.zeros((4,), dtype=torch.float32, device=device),
        gumbel_noise=None, lesion_mask=les25, state_bufs=sb_l0, param_bufs=pb_l0, out_bufs=ob_l0,
    )
    les_shift = max(
        float((pb_l0["inv_d"] - invd_before).abs().max().item()),
        float((pb_l0["lr_mat"] - lr_before).abs().max().item()),
    )
    assert les_shift == 0.0
    results["invariants"] = {
        "brain_dead_max_logits": bd_max,
        "tax_neg005_v0_err": tax_err,
        "live_tax_delta_shift_max": live_tax_delta_diff,
        "lesion_25pct_param_shift": les_shift,
    }

    # 4. Explicit muP width invariance check across N in {32, 64, 128}
    mup_stats: dict[str, dict[str, float]] = {}
    batch_w = 32
    g_mu = sample_gumbel_stream(40, batch_w, 4, seed=818, device=device)
    x_mu_seq = [torch.randn((batch_w, 12), generator=gen_cpu, dtype=torch.float32).to(device) for _ in range(40)]
    r_mu_seq = [torch.randn((batch_w,), generator=gen_cpu, dtype=torch.float32).to(device) for _ in range(40)]
    for n_neu in (32, 64, 128):
        sb_u, pb_u = init_minimal_v2_batch(
            b_size=batch_w, port_dim=12, num_neurons=n_neu, action_dim=4,
            birth_seeds=[700 + k for k in range(batch_w)],
            p_conn=0.45, init_std_blocks=(1.4, 0.9, 0.3), init_std_b=0.4,
            lr_blocks=(0.6, 0.5, 0.2, 0.45), lr_b=0.05,
            alpha=0.5, gamma=0.65, v_lr=0.1, rho_0=0.004, temp=0.12,
            beta_1=0.85, beta_2=0.98, w_delta_std=0.3, w_cap=64.0, decay_init=False, device=device,
        )
        ob_u = {
            "action": torch.zeros((batch_w,), dtype=torch.int64, device=device),
            "logits": torch.zeros((batch_w, 4), dtype=torch.float32, device=device),
            "value": torch.zeros((batch_w,), dtype=torch.float32, device=device),
        }
        q_rms_acc = []
        v_rms_acc = []
        for t in range(40):
            minimal_v2_nvrtc_step(
                b_size=batch_w, port_dim=12, num_neurons=n_neu, action_dim=4, t_step=t,
                plastic=True, use_trace=True, use_delta_fb=True, use_adapt=True, use_dgate=True, deterministic=False,
                x_t=x_mu_seq[t], prev_reward=(r_mu_seq[t - 1] if t > 0 else torch.zeros_like(r_mu_seq[0])),
                gumbel_noise=g_mu[t], lesion_mask=None, state_bufs=sb_u, param_bufs=pb_u, out_bufs=ob_u,
            )
            if t >= 10:
                q_rms_acc.append(float(torch.sqrt((ob_u["logits"] ** 2).mean()).item()))
                v_rms_acc.append(float(torch.sqrt((ob_u["value"] ** 2).mean()).item()))
        m_sl = slice(12 + n_neu, 12 + n_neu + 4)
        i_sl = slice(12, 12 + n_neu)
        wd_mi_rms = float(torch.sqrt((sb_u["W_d"][:, m_sl, i_sl] ** 2).mean()).item())
        wd_ii_rms = float(torch.sqrt(((sb_u["W_d"][:, i_sl, i_sl] ** 2) * pb_u["valid"][:, i_sl, i_sl]).sum() / pb_u["valid"][:, i_sl, i_sl].sum()).item())
        mup_stats[str(n_neu)] = {
            "Q_rms": round(sum(q_rms_acc) / len(q_rms_acc), 4),
            "V_rms": round(sum(v_rms_acc) / len(v_rms_acc), 4),
            "wd_MI_rms": round(wd_mi_rms, 4),
            "wd_II_rms": round(wd_ii_rms, 4),
        }
    for metric in ("Q_rms", "V_rms", "wd_MI_rms", "wd_II_rms"):
        vals = [mup_stats[str(n)][metric] for n in (32, 64, 128)]
        ratio = max(vals) / max(1e-6, min(vals))
        assert ratio < 2.0, f"muP width invariance violated on {metric}: {vals} (ratio={ratio:.2f})"
    results["mup_width_invariance"] = mup_stats

    # 5. Throughput benchmark (B=330, T=2160 Mirror A & T=1800 Mirror B P=16)
    bench: dict[str, Any] = {}
    for label, p_b, n_b, a_b, t_b in (
        ("MirrorA_P12_N64_T2160", 12, 64, 4, 2160),
        ("MirrorB_P16_N64_T1800", 16, 64, 4, 1800),
    ):
        b_sz = 330
        sb_t, pb_t = init_minimal_v2_batch(
            b_size=b_sz, port_dim=p_b, num_neurons=n_b, action_dim=a_b,
            birth_seeds=[5000 + (k % 10) for k in range(b_sz)],
            p_conn=0.45, init_std_blocks=(1.4, 0.9, 0.3), init_std_b=0.4,
            lr_blocks=(0.6, 0.5, 0.2, 0.45), lr_b=0.05,
            alpha=0.5, gamma=0.65, v_lr=0.1, rho_0=0.004, temp=0.12,
            beta_1=0.85, beta_2=0.98, w_delta_std=0.3, w_cap=64.0, device=device,
        )
        ob_t = {
            "action": torch.zeros((b_sz,), dtype=torch.int64, device=device),
            "logits": torch.zeros((b_sz, a_b), dtype=torch.float32, device=device),
            "value": torch.zeros((b_sz,), dtype=torch.float32, device=device),
        }
        x_b = torch.randn((b_sz, p_b), generator=gen_cpu, dtype=torch.float32).to(device)
        r_b = torch.zeros((b_sz,), dtype=torch.float32, device=device)
        g_b = torch.zeros((b_sz, a_b), dtype=torch.float32, device=device)
        for _w in range(2):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for t in range(t_b):
                minimal_v2_nvrtc_step(
                    b_size=b_sz, port_dim=p_b, num_neurons=n_b, action_dim=a_b, t_step=t,
                    plastic=True, use_trace=True, use_delta_fb=True, use_adapt=True, use_dgate=True, deterministic=False,
                    x_t=x_b, prev_reward=r_b, gumbel_noise=g_b, lesion_mask=None,
                    state_bufs=sb_t, param_bufs=pb_t, out_bufs=ob_t,
                )
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
        bench[label] = {"batch_B": b_sz, "ticks_T": t_b, "sec_per_gen": round(dt, 4)}
    results["throughput"] = bench
    print("MINIMAL V2 KERNEL VERIFY PASSED:")
    print(json.dumps(results, indent=2), flush=True)
    return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Minimal leaky directed graph NVRTC kernel self-check.")
    parser.add_argument("--verify", action="store_true", help="Run parity, perm, tax, lesion, muP & throughput checks.")
    parser.add_argument("--device", type=str, default="cuda", help="Compute device (default: cuda).")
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
