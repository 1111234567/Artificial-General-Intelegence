"""Fused pure-FP32 NVRTC & PyTorch kernels for Ultra-Minimal True-Step `act(W h + b)` Tissue.

Zero-crutch dense tissue (`N_src = P + N_tis`, `N_tis = N_mid + A`):
  - Direct simplest form `u = W @ [x, h] + b + sigma_0 * eps`:
      * No tonic `1.0` column hacks, no `alpha` leak parameter, no spatial topology mask,
        no `g_in`, no `W_init/W_d` split, no `shadow` universe, no privileged output rule.
      * Dense all-to-all except self-loops (`W[i, P + i] == 0.0` permanently); both `W` rows
        and `b` entries share uniform `inv_d = 1 / N_src` scaling.
  - True complete brain steps across ticks `t in [k_start * D, k_end * D)`:
      * Every brain tick runs the exact same micro-physics: fresh per-tick PCG Rademacher
        perturbation `eps_t`, `h = act(W @ [x, h] + b + sigma_0 * eps_t)` (`PosTanh` `max(0, tanh)`
        or bipolar `tanh`; voltage readout `u` with `f'=1` on `[N_mid, N_tis)`), continuous
        per-tick `h_ema` (`tau_h = tau_slow / D`) and continuous cross-trial eligibility `E_w, E_b`.
      * Supports `all_tick=True` (100% flat step: reward/plasticity executes on EVERY tick with
        `r_step = r_off` on non-commit ticks and `tau_v = tau_slow / D`) vs `all_tick=False`
        (continuous `h/eps/h_ema/E` every tick, reward/plasticity gated on commit ticks).
      * Compile-time `#if NO_TRACE` elides all `E_T`/`E_b` memory traffic for `D=1` (`lam_e = 1.0`).
"""

from __future__ import annotations

import ctypes
import time
from typing import Any

import torch

from experiments.genomic_agent.minimal_cuda_kernel import get_minimal_nvrtc_backend
from experiments.genomic_agent.spatial_local_kernel import _broadcast_vec

U32_MASK = 0xFFFFFFFF
MAX_P = 16
MAX_A = 8
DEFAULT_N_MID = 64
DEFAULT_W_CAP = 4.0
TAU_SLOW = 0.05

# Legacy shortcuts or banned naming patterns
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
    """Scan source code for legacy/shortcut identifiers or magic constants."""
    import re

    pattern = re.compile("|".join(_BANNED_PARTS))
    text = open(path_or_src, "r", encoding="utf-8").read() if is_path else path_or_src
    hits = pattern.findall(text)
    if hits:
        raise AssertionError(f"Banned tokens detected: {hits}")
    return 0


def n_words_for_src(n_src: int) -> int:
    """Return block thread group size word count (`W=3` <=96, `W=4` <=128, `W=5` <=160)."""
    if n_src <= 96:
        return 3
    if n_src <= 128:
        return 4
    if n_src <= 160:
        return 5
    raise ValueError(f"N_src={n_src} exceeds compile cap 160")


def rademacher_tick_pytorch(
    noise_seed: int,
    b_size: int,
    tick_t: int,
    n_tis: int,
    device: torch.device,
) -> torch.Tensor:
    """Bit-exact 32-bit unsigned PCG hash matching CUDA `rademacher_tick` -> {-1.0, +1.0}."""
    s0 = int(noise_seed) & U32_MASK
    b_idx = torch.arange(b_size, dtype=torch.int64, device=device)[:, None]
    i_idx = torch.arange(n_tis, dtype=torch.int64, device=device)[None, :]
    t_u = int(tick_t) & U32_MASK

    h = torch.full(
        (b_size, n_tis),
        (s0 * 747796405 + 2891336453) & U32_MASK,
        dtype=torch.int64,
        device=device,
    )
    mix_b = (b_idx * 1664525) & U32_MASK
    mix_t = (t_u * 1013904223) & U32_MASK
    mix_i = (i_idx * 374761393) & U32_MASK
    h = (h ^ mix_b ^ mix_t ^ mix_i) & U32_MASK
    sh = (h >> 28) + 4
    h = (((h >> sh) ^ h) * 277803737) & U32_MASK
    h = ((h >> 22) ^ h) & U32_MASK
    bit = (h >> 31) & 1
    return torch.where(bit > 0, 1.0, -1.0).to(torch.float32)


def init_true_step_tissue_batch(
    *,
    b_size: int,
    port_dim: int,
    n_mid: int,
    action_dim: int,
    birth_seeds: list[int],
    device: torch.device,
    pos_tanh: bool = True,
    all_tick: bool = False,
    no_trace: bool = False,
    is_w: float | torch.Tensor = 0.40,
    sigma_0: float | torch.Tensor = 0.25,
    lr: float | torch.Tensor = 0.25,
    lam_e: float | torch.Tensor = 0.60,
    w_cap: float | torch.Tensor = DEFAULT_W_CAP,
    noise_seed: int = 12345,
    compact_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct ultra-lean `(state_bufs, param_bufs)` for true-step `act(W [x, h] + b)` tissue."""
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")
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

    # Deduplicate birth seeds
    uniq_map: dict[int, int] = {}
    uniq_seeds: list[int] = []
    seed_idx_list: list[int] = []
    for raw_seed in birth_seeds:
        sk = int(raw_seed)
        if sk not in uniq_map:
            uniq_map[sk] = len(uniq_seeds)
            uniq_seeds.append(sk)
        seed_idx_list.append(uniq_map[sk])

    gw_l, gb_l = [], []
    for sk in uniq_seeds:
        gen = torch.Generator(device="cpu").manual_seed(sk)
        gw_l.append(torch.randn((n_tis, n_src), generator=gen, dtype=torch.float32))
        gb_l.append(torch.randn((n_tis,), generator=gen, dtype=torch.float32))

    seed_idx_dev = torch.tensor(seed_idx_list, dtype=torch.long, device=device)
    g_w = torch.stack(gw_l, dim=0).to(device)[seed_idx_dev]
    g_b = torch.stack(gb_l, dim=0).to(device)[seed_idx_dev]

    tis_idx = torch.arange(n_tis, dtype=torch.long, device=device)
    non_self = torch.ones((n_tis, n_src), dtype=torch.float32, device=device)
    non_self[tis_idx, p_dim + tis_idx] = 0.0

    # Degree includes (N_src - 1) incoming weights + 1 bias = N_src
    deg_val = float(n_src)
    inv_d_val = 1.0 / deg_val
    is_w_v = _broadcast_vec(is_w, 0.40, b_size, device).clamp(0.05, 4.0)
    scale_v = is_w_v / (deg_val ** 0.5)

    w_rows = (g_w * non_self[None, :, :] * scale_v[:, None, None]).contiguous()
    w_T = w_rows.transpose(1, 2).contiguous()  # (B, N_src, N_tis): col j * N_tis + row i
    b_vec = (g_b * scale_v[:, None]).contiguous()

    lam_e_eff = torch.ones((b_size,), dtype=torch.float32, device=device) if no_trace else _broadcast_vec(lam_e, 0.60, b_size, device).clamp(0.02, 1.0).contiguous()

    param_bufs: dict[str, Any] = {
        "sigma_0": _broadcast_vec(sigma_0, 0.25, b_size, device).clamp(0.0, 1.5).contiguous(),
        "lr": _broadcast_vec(lr, 0.25, b_size, device).clamp(0.0, 8.0).contiguous(),
        "lam_e": lam_e_eff,
        "w_cap": _broadcast_vec(w_cap, DEFAULT_W_CAP, b_size, device).clamp(1.0, 32.0).contiguous(),
        "tau_slow": float(TAU_SLOW),
        "inv_d": float(inv_d_val),
        "pos_tanh": 1 if pos_tanh else 0,
        "all_tick": 1 if all_tick else 0,
        "no_trace": 1 if no_trace else 0,
        "noise_seed": int(noise_seed) & U32_MASK,
        "port_dim": p_dim,
        "n_mid": n_m,
        "action_dim": a_dim,
        "n_tis": n_tis,
        "n_src": n_src,
        "n_words": n_words,
    }
    if not compact_only:
        param_bufs["non_self"] = non_self.contiguous()

    state_bufs: dict[str, Any] = {
        "h": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "b": b_vec,
        "h_ema": torch.zeros((b_size, n_src), dtype=torch.float32, device=device),
        "v_0": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "W_T": w_T,
        "E_b": None if no_trace else torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "E_T": None if no_trace else torch.zeros((b_size, n_src, n_tis), dtype=torch.float32, device=device),
    }
    if not compact_only:
        state_bufs["W"] = w_rows.clone()
        state_bufs["E_w"] = None if no_trace else torch.zeros((b_size, n_tis, n_src), dtype=torch.float32, device=device)
    return state_bufs, param_bufs


def step_true_tick_pytorch(
    *,
    b_size: int,
    port_dim: int,
    n_mid: int,
    action_dim: int,
    trial_k: int,
    n_ticks_per_trial: int = 4,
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
) -> torch.Tensor:
    """Exact pure-FP32 PyTorch reference for `D` true complete ticks of 1 stimulus trial."""
    p_dim = int(param_bufs["port_dim"])
    out_off = int(n_mid)
    a_dim = int(action_dim)
    n_tis = out_off + a_dim
    d_ticks = int(n_ticks_per_trial)
    pos_tanh = bool(param_bufs["pos_tanh"])
    all_tick = bool(param_bufs["all_tick"])
    no_trace = bool(param_bufs["no_trace"])
    noise_seed = int(param_bufs["noise_seed"])
    tau_slow = float(param_bufs["tau_slow"])
    inv_d = float(param_bufs["inv_d"])
    tau_h = tau_slow / float(d_ticks)
    keep_h = 1.0 - tau_h
    tau_v = (tau_slow / float(d_ticks)) if all_tick else tau_slow
    dev = state_bufs["h"].device

    non_self = param_bufs["non_self"]
    sigma_0 = param_bufs["sigma_0"]
    lr = param_bufs["lr"]
    lam_e = param_bufs["lam_e"]
    w_cap = param_bufs["w_cap"]

    h = state_bufs["h"]
    b_vec = state_bufs["b"]
    h_ema = state_bufs["h_ema"]
    v_0 = state_bufs["v_0"]
    reward_sum = state_bufs["reward_sum"]
    w_mat = state_bufs["W"]
    e_b = state_bufs["E_b"]
    e_w = state_bufs["E_w"]

    x_in = torch.zeros((b_size, p_dim), dtype=torch.float32, device=dev) if omit_sensory else x_trial
    sig_2 = sigma_0[:, None]
    lam_e_2 = lam_e[:, None]
    keep_e_2 = 1.0 - lam_e_2
    lam_e_3 = lam_e_2[:, :, None]
    keep_e_3 = keep_e_2[:, :, None]
    cap_2 = w_cap[:, None]
    cap_3 = cap_2[:, :, None]

    pl_row = torch.ones((b_size, n_tis), dtype=torch.bool, device=dev)
    if freeze_mid:
        pl_row[:, :out_off] = False
    pl_3 = (non_self[None, :, :] > 0.0) & pl_row[:, :, None]

    rew_trial = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    for tau in range(d_ticks):
        tick_t = int(trial_k) * d_ticks + tau
        is_commit = (tau == d_ticks - 1)
        h_src = torch.cat([x_in, h], dim=1)  # (B, N_src)

        if deterministic_noise:
            eps = torch.zeros((b_size, n_tis), dtype=torch.float32, device=dev)
        else:
            eps_raw = rademacher_tick_pytorch(noise_seed, b_size, tick_t, n_tis, dev)
            eps = torch.where(sig_2 == 0.0, 0.0, eps_raw)

        u_val = (w_mat * h_src[:, None, :]).sum(dim=-1) + b_vec + sig_2 * eps
        th = torch.tanh(u_val)
        h_new = torch.clamp_min(th, 0.0) if pos_tanh else th
        fp_bi = 1.0 - th * th
        fp_base = torch.where(u_val > 0.0, fp_bi, torch.zeros_like(fp_bi)) if pos_tanh else fp_bi
        fp = torch.cat([fp_base[:, :out_off], torch.ones((b_size, a_dim), dtype=torch.float32, device=dev)], dim=1)
        post = eps * fp

        if is_commit:
            u_out_last = u_val[:, out_off:n_tis]
            act_id = torch.argmax(u_out_last, dim=-1).to(torch.int64)
            out_bufs["logits"].copy_(u_out_last)
            out_bufs["action"].copy_(act_id)
            rew_trial = torch.where(
                rdy_k,
                torch.where(act_id == tgt_k, float(r_hit), float(r_miss)),
                float(r_off),
            )
            reward_sum.add_(rew_trial)
            r_step = rew_trial if shuf_r_k is None else shuf_r_k
        else:
            r_step = torch.full((b_size,), float(r_off), dtype=torch.float32, device=dev)

        do_mod = plastic and (all_tick or is_commit)
        if do_mod:
            delta = torch.clamp(r_step - v_0, -3.0, 3.0)
            v_0.copy_(torch.clamp(v_0 + tau_v * delta, -3.0, 3.0))
        else:
            delta = torch.zeros((b_size,), dtype=torch.float32, device=dev)

        if plastic:
            pre = h_src - h_ema
            do_w = all_tick or is_commit
            step_2 = (lr * delta * inv_d)[:, None]
            if no_trace:
                if do_w:
                    b_upd = torch.clamp(b_vec + step_2 * post, -cap_2, cap_2)
                    b_vec.copy_(torch.where(pl_row, b_upd, b_vec))
                    w_upd = torch.clamp(w_mat + step_2[:, :, None] * (post[:, :, None] * pre[:, None, :]), -cap_3, cap_3)
                    w_mat.copy_(torch.where(pl_3, w_upd, w_mat))
            else:
                assert e_b is not None and e_w is not None
                e_b.copy_(keep_e_2 * e_b + lam_e_2 * post)
                e_w.copy_(keep_e_3 * e_w + lam_e_3 * (post[:, :, None] * pre[:, None, :]))
                if do_w:
                    b_upd = torch.clamp(b_vec + step_2 * e_b, -cap_2, cap_2)
                    b_vec.copy_(torch.where(pl_row, b_upd, b_vec))
                    w_upd = torch.clamp(w_mat + step_2[:, :, None] * e_w, -cap_3, cap_3)
                    w_mat.copy_(torch.where(pl_3, w_upd, w_mat))

        h.copy_(h_new)
        h_src_nxt = torch.cat([x_in, h], dim=1)
        h_ema.copy_(keep_h * h_ema + tau_h * h_src_nxt)

    out_bufs["value"].copy_(v_0)
    return rew_trial


def _make_true_step_rollout_src(
    n_words: int,
    blk_t: int,
    max_n_src: int,
    a_cap: int,
    pos_tanh: int,
    no_trace: int,
) -> str:
    min_blk = 6 if int(blk_t) <= 128 else 4
    return f"""
#define W_CNT {int(n_words)}
#define BLK_T {int(blk_t)}
#define MIN_BLK {int(min_blk)}
#define MAX_N_SRC {int(max_n_src)}
#define A_CAP {int(a_cap)}
#define POS_TANH {int(pos_tanh)}
#define NO_TRACE {int(no_trace)}
""" + r"""
__device__ __forceinline__ float clip_f(float x, float lo, float hi) {
    return fminf(hi, fmaxf(lo, x));
}

__device__ __forceinline__ float rademacher_tick(unsigned int seed, int b, int t_idx, int tid) {
    unsigned int h = seed * 747796405u + 2891336453u;
    h ^= ((unsigned int)b * 1664525u) ^ ((unsigned int)t_idx * 1013904223u) ^ ((unsigned int)tid * 374761393u);
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return ((h >> 31u) & 1u) ? 1.0f : -1.0f;
}

extern "C" __global__ void __launch_bounds__(BLK_T, MIN_BLK) true_step_rollout_fused_kernel(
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
    int all_tick,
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
    float inv_d,
    float r_hit,
    float r_miss,
    float r_off,
    const float* __restrict__ obs_unit,
    const long long* __restrict__ tgt_unit,
    const unsigned char* __restrict__ rdy_unit,
    const float* __restrict__ shuffled_rewards,
    float* __restrict__ h,
    float* __restrict__ b_vec,
    float* __restrict__ h_ema,
    float* __restrict__ v_0,
    float* __restrict__ reward_sum,
    float* __restrict__ W_T,
    float* __restrict__ E_b,
    float* __restrict__ E_T,
    const float* __restrict__ sigma_0_arr,
    const float* __restrict__ lr_arr,
    const float* __restrict__ lam_e_arr,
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
    float* __restrict__ diag_h_abs_e1
) {
    int b = (int)blockIdx.x;
    if (b >= B) {
        return;
    }
    int tid = (int)threadIdx.x;
    int w_id = b % b_unit;
    int active_tis = (tid < N_tis);
    int active_src = (tid < N_src);
    int is_out = (tid >= N_mid && tid < N_tis);

    float tau_h = tau_slow / (float)D_ticks;
    float keep_h = 1.0f - tau_h;
    float tau_v = (all_tick) ? tau_h : tau_slow;

    __shared__ float sh_src[MAX_N_SRC];
    __shared__ float sh_hema[MAX_N_SRC];
    __shared__ float sh_out_u[A_CAP];
    __shared__ float sh_v0_cur;
    __shared__ float sh_r_sum;
    __shared__ float sh_delta;
    __shared__ int sh_tgt;
    __shared__ int sh_rdy;

    float sig0_b = sigma_0_arr[b];
    float lr_b = lr_arr[b];
    float w_cap_b = w_cap_arr[b];
#if !NO_TRACE
    float lam_e_b = lam_e_arr[b];
    float keep_e_b = 1.0f - lam_e_b;
#endif

    if (tid == 0) {
        sh_v0_cur = v_0[b];
        sh_r_sum = reward_sum[b];
    }

    int idx_tis = b * N_tis + tid;
    int idx_src = b * N_src + tid;

    float h_i = 0.0f;
    float b_i = 0.0f;
#if !NO_TRACE
    float eb_i = 0.0f;
#endif
    if (active_tis) {
        h_i = h[idx_tis];
        b_i = b_vec[idx_tis];
        sh_src[P + tid] = h_i;
#if !NO_TRACE
        eb_i = E_b[idx_tis];
#endif
    }

    float hema_src = 0.0f;
    if (active_src) {
        hema_src = h_ema[idx_src];
        sh_hema[tid] = hema_src;
    }

    float* W_T_b = W_T + (size_t)b * (size_t)N_src * (size_t)N_tis;
#if !NO_TRACE
    float* E_T_b = E_T + (size_t)b * (size_t)N_src * (size_t)N_tis;
#endif

    float h_abs_acc = 0.0f;
    float he0_acc = 0.0f;
    float he1_acc = 0.0f;
    float habe0_acc = 0.0f;
    float habe1_acc = 0.0f;
    if (collect_diagnostics && active_tis) {
        h_abs_acc = diag_h_abs_sum[idx_tis];
        he0_acc = diag_h_e0[idx_tis];
        he1_acc = diag_h_e1[idx_tis];
        habe0_acc = diag_h_abs_e0[idx_tis];
        habe1_acc = diag_h_abs_e1[idx_tis];
    }

    __syncthreads();

    int t_start = k_start * D_ticks;
    int t_end = k_end * D_ticks;
    int row_pl = active_tis && plastic && (!freeze_mid || is_out);
    int self_col = P + tid;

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
            __syncthreads();
        }

        float eps_i = 0.0f;
        float h_new_i = 0.0f;
        float post_i = 0.0f;
        if (active_tis) {
            if (!det_noise && sig0_b != 0.0f) {
                eps_i = rademacher_tick(noise_seed, b, t_idx, tid);
            }
            float acc = b_i + sig0_b * eps_i;
            for (int j = 0; j < N_src; ++j) {
                acc = fmaf(W_T_b[j * N_tis + tid], sh_src[j], acc);
            }
            float th = tanhf(acc);
#if POS_TANH
            h_new_i = fmaxf(0.0f, th);
            float fp_base = (acc > 0.0f) ? (1.0f - th * th) : 0.0f;
#else
            h_new_i = th;
            float fp_base = 1.0f - th * th;
#endif
            float fp_i = (is_out) ? 1.0f : fp_base;
            post_i = eps_i * fp_i;

            if (is_commit && is_out) {
                int m_out = tid - N_mid;
                sh_out_u[m_out] = acc;
                if (t_idx == t_end - 1) {
                    out_logits[b * A + m_out] = acc;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            float r_step = r_off;
            int best_m = 0;
            if (is_commit) {
                float best_sc = sh_out_u[0];
                for (int m = 1; m < A; ++m) {
                    float sc = sh_out_u[m];
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_m = m;
                    }
                }
                float rew_t = r_off;
                int hit_flag = 0;
                if (sh_rdy) {
                    hit_flag = (best_m == sh_tgt) ? 1 : 0;
                    rew_t = hit_flag ? r_hit : r_miss;
                }
                sh_r_sum += rew_t;
                r_step = (has_shuffled) ? shuffled_rewards[k * B + b] : rew_t;
                if (record_metrics) {
                    int ridx = k * B + b;
                    rec_rew[ridx] = rew_t;
                    rec_cm[ridx] = (unsigned char)sh_rdy;
                    rec_ht[ridx] = (unsigned char)hit_flag;
                }
            }
            float d = 0.0f;
            if (plastic && (all_tick || is_commit)) {
                d = clip_f(r_step - sh_v0_cur, -3.0f, 3.0f);
                sh_v0_cur = clip_f(sh_v0_cur + tau_v * d, -3.0f, 3.0f);
            }
            sh_delta = d;
            if (t_idx == t_end - 1) {
                out_action[b] = (long long)best_m;
                out_value[b] = sh_v0_cur;
            }
        }
        __syncthreads();

        int do_w = (all_tick || is_commit);
        float step_i = lr_b * sh_delta * inv_d;

#if NO_TRACE
        if (row_pl && do_w) {
            b_i = clip_f(b_i + step_i * post_i, -w_cap_b, w_cap_b);
            for (int j = 0; j < N_src; ++j) {
                if (j == self_col) {
                    continue;
                }
                int idx = j * N_tis + tid;
                float g_ij = post_i * (sh_src[j] - sh_hema[j]);
                W_T_b[idx] = clip_f(W_T_b[idx] + step_i * g_ij, -w_cap_b, w_cap_b);
            }
        }
#else
        if (plastic && active_tis) {
            eb_i = keep_e_b * eb_i + lam_e_b * post_i;
            if (do_w && (!freeze_mid || is_out)) {
                b_i = clip_f(b_i + step_i * eb_i, -w_cap_b, w_cap_b);
            }
            for (int j = 0; j < N_src; ++j) {
                if (j == self_col) {
                    continue;
                }
                int idx = j * N_tis + tid;
                float g_ij = post_i * (sh_src[j] - sh_hema[j]);
                float e_val = keep_e_b * E_T_b[idx] + lam_e_b * g_ij;
                E_T_b[idx] = e_val;
                if (do_w && (!freeze_mid || is_out)) {
                    W_T_b[idx] = clip_f(W_T_b[idx] + step_i * e_val, -w_cap_b, w_cap_b);
                }
            }
        }
#endif

        // Sync BEFORE mutating sh_src[P..] -> sh_hema!
        __syncthreads();
        if (active_tis) {
            h_i = h_new_i;
            sh_src[P + tid] = h_new_i;
            if (collect_diagnostics && is_commit) {
                float ah = fabsf(h_new_i);
                h_abs_acc += ah;
                if (k >= win_e0_start && k < win_e0_end) {
                    he0_acc += h_new_i;
                    habe0_acc += ah;
                }
                if (k >= win_e1_start && k < win_e1_end) {
                    he1_acc += h_new_i;
                    habe1_acc += ah;
                }
            }
        }
        __syncthreads();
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
        h[idx_tis] = h_i;
        b_vec[idx_tis] = b_i;
#if !NO_TRACE
        E_b[idx_tis] = eb_i;
#endif
        if (collect_diagnostics) {
            diag_h_abs_sum[idx_tis] = h_abs_acc;
            diag_h_e0[idx_tis] = he0_acc;
            diag_h_e1[idx_tis] = he1_acc;
            diag_h_abs_e0[idx_tis] = habe0_acc;
            diag_h_abs_e1[idx_tis] = habe1_acc;
        }
    }
    if (active_src) {
        h_ema[idx_src] = hema_src;
    }
}
"""


_TS_ROLLOUT_MODULES: dict[tuple[int, int, int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}


def _get_true_step_rollout_fn(
    device: torch.device,
    n_words: int,
    action_dim: int,
    pos_tanh: bool = True,
    no_trace: bool = False,
) -> tuple[Any, ctypes.c_void_p, int]:
    backend = get_minimal_nvrtc_backend()
    dev_idx = 0 if device.index is None else int(device.index)
    max_n_src = int(n_words) * 32
    blk_t = max_n_src
    a_cap = 4 if int(action_dim) <= 4 else 8
    pos_t = 1 if pos_tanh else 0
    no_tr = 1 if no_trace else 0
    key = (dev_idx, int(n_words), int(blk_t), int(max_n_src), int(a_cap), pos_t, no_tr)
    if key not in _TS_ROLLOUT_MODULES:
        src = _make_true_step_rollout_src(n_words, blk_t, max_n_src, a_cap, pos_t, no_tr).encode("ascii")
        unit = f"ts_w{n_words}_t{blk_t}_a{a_cap}_p{pos_t}_nt{no_tr}.cu".encode("ascii")
        _TS_ROLLOUT_MODULES[key] = backend._compile_and_load(
            dev_idx, src, unit, b"true_step_rollout_fused_kernel"
        )
    return backend, _TS_ROLLOUT_MODULES[key][1], blk_t


def query_true_step_kernel_attrs(
    device: torch.device,
    n_words: int = 3,
    action_dim: int = 4,
    pos_tanh: bool = True,
    no_trace: bool = False,
) -> dict[str, int]:
    """Inspect compiled register, shared-memory, and spill attributes via `cuFuncGetAttribute`."""
    backend, fn, _ = _get_true_step_rollout_fn(
        device, n_words, action_dim, pos_tanh=pos_tanh, no_trace=no_trace
    )
    c_int = ctypes.c_int(0)
    out: dict[str, int] = {}
    for attr_name, attr_id in (("num_regs", 4), ("shared_bytes", 1), ("local_spill_bytes", 3)):
        rc = backend.nvcuda.cuFuncGetAttribute(ctypes.byref(c_int), ctypes.c_int(attr_id), fn)
        out[attr_name] = int(c_int.value) if rc == 0 else -1
    return out


def true_step_nvrtc_rollout(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    n_ticks_per_trial: int = 4,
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
    """Launch whole-chunk `[k_start, k_end)` true-step `act(W h + b)` rollout on CUDA."""
    dev = obs_unit.device
    b_unit = int(obs_unit.shape[1])
    port_dim = int(param_bufs["port_dim"])
    n_mid = int(param_bufs["n_mid"])
    action_dim = int(param_bufs["action_dim"])
    n_tis = int(param_bufs["n_tis"])
    n_src = int(param_bufs["n_src"])
    n_words = int(param_bufs["n_words"])
    pos_tanh = bool(param_bufs["pos_tanh"])
    all_tick = int(param_bufs["all_tick"])
    no_trace = bool(param_bufs["no_trace"])
    tau_slow = float(param_bufs["tau_slow"])
    inv_d = float(param_bufs["inv_d"])

    backend, fn, block_threads = _get_true_step_rollout_fn(
        dev, n_words, action_dim, pos_tanh=pos_tanh, no_trace=no_trace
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
        ctypes.c_int(all_tick),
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
        ctypes.c_float(float(tau_slow)),
        ctypes.c_float(float(inv_d)),
        ctypes.c_float(float(r_hit)),
        ctypes.c_float(float(r_miss)),
        ctypes.c_float(float(r_off)),
        _ptr(obs_unit),
        _ptr(tgt_unit),
        _ptr(rdy_unit),
        _ptr(shuffled_rewards),
        _ptr(state_bufs["h"]),
        _ptr(state_bufs["b"]),
        _ptr(state_bufs["h_ema"]),
        _ptr(state_bufs["v_0"]),
        _ptr(state_bufs["reward_sum"]),
        _ptr(state_bufs["W_T"]),
        _ptr(state_bufs.get("E_b")),
        _ptr(state_bufs.get("E_T")),
        _ptr(param_bufs["sigma_0"]),
        _ptr(param_bufs["lr"]),
        _ptr(param_bufs["lam_e"]),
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
    ]
    arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    rc = backend.nvcuda.cuLaunchKernel(
        fn, int(b_size), 1, 1, block_threads, 1, 1, 0, stream_ptr, arg_ptrs, None
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(true_step_rollout_fused_kernel) failed: rc={rc}")


def run_verify(device: torch.device) -> dict[str, Any]:
    """Verify PyTorch vs NVRTC parity, 3-chunk parity, invariants, zero spills, and throughput."""
    assert_zero_banned_tokens(__file__, is_path=True)
    gen_cpu = torch.Generator(device="cpu").manual_seed(2026)

    results: dict[str, Any] = {
        "zero_banned_hits": True,
        "rollout_vs_pytorch": {},
        "invariants": {},
        "kernel_attrs": {},
        "throughput_B330_T3600": {},
    }

    # 1. Exact FP32 PyTorch vs CUDA parity across 6 cases (including N_mid=128 / W5)
    cases = (
        ("Pos_D1_NoTrace_N64", 16, 64, 4, 1, True, False, True, False, False),
        ("Pos_D4_AllTick_N64", 16, 64, 4, 4, True, True, False, False, False),
        ("Pos_D4_RewTick_N64", 16, 64, 4, 4, True, False, False, False, False),
        ("Pos_D8_AllTick_N64", 16, 64, 4, 8, True, True, False, False, False),
        ("Bi_D4_RewTick_N64_Shuf_Omit", 16, 64, 4, 4, False, False, False, True, True),
        ("Pos_D4_RewTick_N128", 16, 128, 4, 4, True, False, False, False, False),
    )
    for cname, p_d, n_m, a_d, d_t, u_pos, u_all, u_ntr, u_shuf, u_omit in cases:
        b_sz = 6
        b_unit = 3
        k_tot = 24
        n_tis = n_m + a_d

        sb_r1, pb_r1 = init_true_step_tissue_batch(
            b_size=b_sz,
            port_dim=p_d,
            n_mid=n_m,
            action_dim=a_d,
            birth_seeds=[10 + i for i in range(b_sz)],
            device=device,
            pos_tanh=u_pos,
            all_tick=u_all,
            no_trace=u_ntr,
            is_w=0.45,
            sigma_0=0.25,
            lr=0.30,
            lam_e=0.60,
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

        for k in range(k_tot):
            step_true_tick_pytorch(
                b_size=b_sz,
                port_dim=p_d,
                n_mid=n_m,
                action_dim=a_d,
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
            )

        rec_rew_r1 = torch.zeros((k_tot, b_sz), dtype=torch.float32, device=device)
        rec_cm_r1 = torch.zeros((k_tot, b_sz), dtype=torch.bool, device=device)
        rec_ht_r1 = torch.zeros((k_tot, b_sz), dtype=torch.bool, device=device)
        diag_r1 = {k: torch.zeros((b_sz, n_tis), dtype=torch.float32, device=device) for k in ("h_abs_sum", "h_e0", "h_e1", "h_abs_e0", "h_abs_e1")}
        true_step_nvrtc_rollout(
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
        diag_r3 = {k: torch.zeros_like(v) for k, v in diag_r1.items()}
        for ks, ke in ((0, 8), (8, 16), (16, k_tot)):
            true_step_nvrtc_rollout(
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
            float((sb_r1["h_ema"] - sb_r3["h_ema"]).abs().max().item()),
            float((ob_r1["logits"] - ob_r3["logits"]).abs().max().item()),
            float((rec_rew_r1 - rec_rew_r3).abs().max().item()),
            float((diag_r1["h_abs_sum"] - diag_r3["h_abs_sum"]).abs().max().item()),
        )
        logits_diff = float((ob_r1["logits"] - ob_p["logits"]).abs().max().item())
        val_diff = float((ob_r1["value"] - ob_p["value"]).abs().max().item())
        w_diff = float((sb_r1["W_T"] - w_ref_T).abs().max().item())
        b_diff = float((sb_r1["b"] - sb_p["b"]).abs().max().item())
        hema_diff = float((sb_r1["h_ema"] - sb_p["h_ema"]).abs().max().item())
        rew_diff = float((sb_r1["reward_sum"] - sb_p["reward_sum"]).abs().max().item())
        act_mis = int((ob_r1["action"] != ob_p["action"]).sum().item())

        assert (
            logits_diff < 1e-5
            and val_diff < 1e-5
            and w_diff < 1e-4
            and b_diff < 1e-5
            and hema_diff < 1e-5
            and rew_diff == 0.0
            and act_mis == 0
            and chunk_diff == 0.0
        ), (
            f"Parity fail ({cname}): logits={logits_diff}, val={val_diff}, w={w_diff}, "
            f"b={b_diff}, hema={hema_diff}, rew={rew_diff}, mis={act_mis}, chk={chunk_diff}"
        )
        results["rollout_vs_pytorch"][cname] = {
            "logits_diff": logits_diff,
            "val_diff": val_diff,
            "w_diff": w_diff,
            "b_diff": b_diff,
            "hema_diff": hema_diff,
            "rew_diff": rew_diff,
            "chunk3_vs_chunk1_diff": chunk_diff,
            "act_mis": act_mis,
        }

    # 2. Invariants: tax shift invariance (AllTick & RewTick), freeze_mid, zero self-loops
    obs_l = (torch.randint(0, 2, (40, 4, 16), generator=gen_cpu) * 2 - 1).to(torch.float32).to(device)
    tgt_l = torch.randint(0, 4, (40, 4), generator=gen_cpu, dtype=torch.long).to(device)
    rdy_l = torch.ones((40, 4), dtype=torch.bool, device=device)

    inv_res: dict[str, Any] = {}
    for at_flag in (False, True):
        sb_l0, pb_l0 = init_true_step_tissue_batch(
            b_size=4, port_dim=16, n_mid=64, action_dim=4, birth_seeds=[301, 302, 303, 304], device=device,
            pos_tanh=True, all_tick=at_flag, no_trace=False, compact_only=True,
        )
        sb_lt = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in sb_l0.items()}
        pb_lt = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in pb_l0.items()}
        sb_lt["v_0"].fill_(-0.05)
        ob_l0 = {"action": torch.zeros((4,), dtype=torch.int64, device=device), "logits": torch.zeros((4, 4), dtype=torch.float32, device=device), "value": torch.zeros((4,), dtype=torch.float32, device=device)}
        ob_lt = {k: v.clone() for k, v in ob_l0.items()}
        true_step_nvrtc_rollout(
            b_size=4, k_start=0, k_end=40, n_ticks_per_trial=4, plastic=True,
            r_hit=1.0, r_miss=-1.0, r_off=0.0, obs_unit=obs_l, tgt_unit=tgt_l, rdy_unit=rdy_l,
            shuffled_rewards=None, state_bufs=sb_l0, param_bufs=pb_l0, out_bufs=ob_l0,
        )
        true_step_nvrtc_rollout(
            b_size=4, k_start=0, k_end=40, n_ticks_per_trial=4, plastic=True,
            r_hit=0.95, r_miss=-1.05, r_off=-0.05, obs_unit=obs_l, tgt_unit=tgt_l, rdy_unit=rdy_l,
            shuffled_rewards=None, state_bufs=sb_lt, param_bufs=pb_lt, out_bufs=ob_lt,
        )
        live_tax = float((ob_lt["logits"] - ob_l0["logits"]).abs().max().item())
        w_rows = sb_l0["W_T"].transpose(1, 2)
        tis_i = torch.arange(68, device=device)
        self_w_max = float(w_rows[:, tis_i, 16 + tis_i].abs().max().item())
        assert live_tax < 1e-5 and self_w_max == 0.0, (
            f"Tax/self fail (all_tick={at_flag}): live_tax={live_tax}, self_w_max={self_w_max}"
        )
        tag = "alltick" if at_flag else "rewtick"
        inv_res[f"live_tax_{tag}"] = live_tax
        inv_res[f"self_w_max_{tag}"] = self_w_max

    sb_fm, pb_fm = init_true_step_tissue_batch(
        b_size=4, port_dim=16, n_mid=64, action_dim=4, birth_seeds=[201, 202, 203, 204], device=device,
        pos_tanh=True, all_tick=False, no_trace=False, compact_only=True,
    )
    w_before = sb_fm["W_T"].clone()
    b_before = sb_fm["b"].clone()
    ob_fm = {"action": torch.zeros((4,), dtype=torch.int64, device=device), "logits": torch.zeros((4, 4), dtype=torch.float32, device=device), "value": torch.zeros((4,), dtype=torch.float32, device=device)}
    true_step_nvrtc_rollout(
        b_size=4, k_start=0, k_end=40, n_ticks_per_trial=4, plastic=True, freeze_mid=True,
        obs_unit=obs_l, tgt_unit=tgt_l, rdy_unit=rdy_l,
        shuffled_rewards=None, state_bufs=sb_fm, param_bufs=pb_fm, out_bufs=ob_fm,
    )
    mid_w_delta = float((sb_fm["W_T"][:, :, :64] - w_before[:, :, :64]).abs().max().item())
    mid_b_delta = float((sb_fm["b"][:, :64] - b_before[:, :64]).abs().max().item())
    ro_w_delta = float((sb_fm["W_T"][:, :, 64:] - w_before[:, :, 64:]).abs().max().item())
    ro_b_delta = float((sb_fm["b"][:, 64:] - b_before[:, 64:]).abs().max().item())
    assert mid_w_delta == 0.0 and mid_b_delta == 0.0 and ro_w_delta > 0.0 and ro_b_delta > 0.0, (
        f"freeze_mid fail: mid_w={mid_w_delta}, mid_b={mid_b_delta}, ro_w={ro_w_delta}, ro_b={ro_b_delta}"
    )
    inv_res["freeze_mid_w_delta"] = mid_w_delta
    inv_res["freeze_mid_b_delta"] = mid_b_delta
    inv_res["freeze_mid_ro_w_delta"] = ro_w_delta
    inv_res["freeze_mid_ro_b_delta"] = ro_b_delta
    results["invariants"] = inv_res

    # 3. Zero-spill check across W3/W4/W5 x Pos/Bi x NoTrace/WithTrace
    for tag, nw, pt_k, ntr_k in (
        ("W3_Pos_NoTrace", 3, True, True),
        ("W3_Pos_WithTrace", 3, True, False),
        ("W3_Bi_WithTrace", 3, False, False),
        ("W4_Pos_WithTrace", 4, True, False),
        ("W5_Pos_NoTrace", 5, True, True),
        ("W5_Pos_WithTrace", 5, True, False),
        ("W5_Bi_WithTrace", 5, False, False),
    ):
        attrs = query_true_step_kernel_attrs(
            device, n_words=nw, action_dim=4, pos_tanh=pt_k, no_trace=ntr_k
        )
        assert attrs["local_spill_bytes"] == 0, f"Register spill in {tag}: {attrs}"
        results["kernel_attrs"][tag] = attrs

    # 4. Real B=330, T=3600 throughput
    b_bench = 330
    k_bench = 3600
    obs_b = (torch.randint(0, 2, (k_bench, 5, 16), generator=gen_cpu) * 2 - 1).to(torch.float32).to(device)
    tgt_b = torch.randint(0, 4, (k_bench, 5), generator=gen_cpu, dtype=torch.long).to(device)
    rdy_b = torch.ones((k_bench, 5), dtype=torch.bool, device=device)
    b_seeds_b = [1000 + (i % 2) for i in range(b_bench)]
    for mode_tag, dt_b, all_b, ntr_b in (
        ("D1_NoTrace", 1, False, True),
        ("D4_RewTick", 4, False, False),
        ("D4_AllTick", 4, True, False),
        ("D8_RewTick", 8, False, False),
        ("D8_AllTick", 8, True, False),
    ):
        sb_w, pb_w = init_true_step_tissue_batch(
            b_size=170, port_dim=16, n_mid=64, action_dim=4, birth_seeds=b_seeds_b[:170], device=device,
            pos_tanh=True, all_tick=all_b, no_trace=ntr_b, compact_only=True,
        )
        ob_w = {"action": torch.zeros((170,), dtype=torch.int64, device=device), "logits": torch.zeros((170, 4), dtype=torch.float32, device=device), "value": torch.zeros((170,), dtype=torch.float32, device=device)}
        true_step_nvrtc_rollout(
            b_size=170, k_start=0, k_end=100, n_ticks_per_trial=dt_b, plastic=True,
            obs_unit=obs_b, tgt_unit=tgt_b, rdy_unit=rdy_b, shuffled_rewards=None,
            state_bufs=sb_w, param_bufs=pb_w, out_bufs=ob_w,
        )
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for st, ed in ((0, 170), (170, 330)):
            b_sub = ed - st
            sb_s, pb_s = init_true_step_tissue_batch(
                b_size=b_sub, port_dim=16, n_mid=64, action_dim=4, birth_seeds=b_seeds_b[st:ed], device=device,
                pos_tanh=True, all_tick=all_b, no_trace=ntr_b, compact_only=True,
            )
            ob_s = {"action": torch.zeros((b_sub,), dtype=torch.int64, device=device), "logits": torch.zeros((b_sub, 4), dtype=torch.float32, device=device), "value": torch.zeros((b_sub,), dtype=torch.float32, device=device)}
            true_step_nvrtc_rollout(
                b_size=b_sub, k_start=0, k_end=k_bench, n_ticks_per_trial=dt_b, plastic=True,
                obs_unit=obs_b, tgt_unit=tgt_b, rdy_unit=rdy_b, shuffled_rewards=None,
                state_bufs=sb_s, param_bufs=pb_s, out_bufs=ob_s,
            )
        torch.cuda.synchronize(device)
        results["throughput_B330_T3600"][mode_tag] = round(time.perf_counter() - t0, 4)

    return results


def main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Verify True-Step act(Wh+b) NVRTC Kernel.")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    if args.verify:
        dev = torch.device(args.device)
        res = run_verify(dev)
        print("TRUE-STEP ACT(WH+B) KERNEL VERIFY PASSED:")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
