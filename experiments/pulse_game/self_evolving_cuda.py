"""Zero-dependency NVRTC register-resident CUDA kernels & GPU evolution engines for `self_evolving_graph`.

Compiles directly at runtime using PyTorch's bundled `nvrtc64_*.dll` plus the
NVIDIA driver's `nvcuda.dll` — no external CUDA Toolkit, `nvcc`, Visual Studio,
or Triton installation required. Works cleanly across Ada (`sm_89`) and
Blackwell (`sm_120`).

Stage 4 architecture highlights:
- Compile-time specialization per `(n_dim, key_is_relu, plastic, dopamine_gated, with_dual, efference_dim)`.
- Register-resident `wrow[N_DIM]` (zero shared-memory bank conflicts and zero `LDS`
  inside tick loops), with conflict-free `sW_T` fallback only on `WITH_DUAL && !DOPAMINE_GATED && N_DIM > 16`.
- Algebraically exact rank-`EFFERENCE_DIM` fast-weight state (`f_act[EFFERENCE_DIM]`)
  in dopamine-gated mode, replacing `N^2` matrix storage and `N`-shuffle loops
  with `EFFERENCE_DIM` warp reductions and keeping `0` bytes local memory spill.
- Single-shuffle + broadcast `sKey` path in free-plastic mode.
- Direct zero-copy `life_indices` indexing for `two-site` minibatches.
- Fused Philox-4x32-10 GPU kernels for `FusedTwoSiteNESRunner` (antithetic scatter+cache
  and tie-stable rank-Adam step) and `FusedMultiEraEvolutionEngine` (episode sampler,
  structural/continuous spawn+cache, and commit/revert selection with zero CPU syncs).
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import tempfile

import torch

EPS = 1e-4
ETA_MAX = 4.0
LOGIT_CAP = 6.0
PORTS = 10


_PHILOX_HEADER = r"""
__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, unsigned int k0, unsigned int k1) {
    const unsigned int M0 = 0xD2511F53u;
    const unsigned int M1 = 0xCD9E8D57u;
    const unsigned int W0 = 0x9E3779B9u;
    const unsigned int W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        unsigned int hi0 = __umulhi(M0, ctr.x);
        unsigned int lo0 = M0 * ctr.x;
        unsigned int hi1 = __umulhi(M1, ctr.z);
        unsigned int lo1 = M1 * ctr.z;
        ctr = make_uint4(hi1 ^ ctr.y ^ k0, lo1, hi0 ^ ctr.w ^ k1, lo0);
        k0 += W0;
        k1 += W1;
    }
    return ctr;
}

__device__ __forceinline__ float u32_to_u01(unsigned int x) {
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float2 u32pair_to_norm2(unsigned int a, unsigned int b) {
    float u1 = ((float)(a >> 8) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)(b >> 8) * (1.0f / 16777216.0f)) * 6.283185307179586f;
    float r = sqrtf(-2.0f * logf(u1));
    float s, c;
    sincosf(u2, &s, &c);
    return make_float2(r * c, r * s);
}

__device__ __forceinline__ float philox_normal_at(
    unsigned int seed, unsigned int step, unsigned int tag, unsigned int idx
) {
    uint4 ctr = make_uint4(idx >> 1, tag, step, 0xA5A55A5Au);
    uint4 out = philox4x32_10(ctr, seed, seed ^ 0x9E3779B9u);
    float2 z = u32pair_to_norm2(out.x, out.y);
    return (idx & 1u) ? z.y : z.x;
}

__device__ __forceinline__ float philox_uniform_at(
    unsigned int seed, unsigned int step, unsigned int tag, unsigned int idx
) {
    uint4 ctr = make_uint4(idx >> 2, tag, step, 0x3C6EF372u);
    uint4 out = philox4x32_10(ctr, seed, seed ^ 0xBB67AE85u);
    unsigned int lane = idx & 3u;
    unsigned int v = (lane == 0u) ? out.x : ((lane == 1u) ? out.y : ((lane == 2u) ? out.z : out.w));
    return u32_to_u01(v);
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}
"""


def _rollout_kernel_source(
    n_dim: int,
    key_is_relu: int,
    plastic: int,
    dopamine_gated: int,
    with_dual: int,
    efference_dim: int = 2,
    efference_mode: int = 0,
) -> bytes:
    if not 2 <= n_dim <= 32:
        raise ValueError(f"n_dim must satisfy 2 <= n_dim <= 32, got {n_dim}")
    w_lanes = 16 if n_dim <= 16 else 32
    blk_threads = 128
    subwarps = blk_threads // w_lanes  # 8 for N<=16, 4 for N<=32
    # Keep zero register spill across all modes while eliminating bank conflicts
    use_w_reg = 0 if (with_dual and plastic and (not dopamine_gated) and n_dim > 16) else 1

    header = f"""
#define N_DIM {int(n_dim)}
#define W_LANES {w_lanes}
#define BLK_THREADS {blk_threads}
#define SUBWARPS {subwarps}
#define LIVES_PER_BLK {subwarps}
#define KEY_IS_RELU {int(key_is_relu)}
#define PLASTIC {int(plastic)}
#define DOPAMINE_GATED {int(dopamine_gated)}
#define WITH_DUAL {int(with_dual)}
#define EFFERENCE_DIM {int(efference_dim)}
#define EFFERENCE_MODE {int(efference_mode)}
#define USE_W_REG {use_w_reg}
#define EPS_VAL 1e-4f
#define LOGIT_CAP_VAL 6.0f
#define EXP_CLAMP_EPS 1e-12f

__device__ __forceinline__ float dev_sigmoid(float x) {{
    return 1.0f / (1.0f + expf(-x));
}}

__device__ __forceinline__ float subwarp_sum(unsigned mask, float v) {{
#if W_LANES == 32
    v += __shfl_xor_sync(mask, v, 16, 32);
#endif
    v += __shfl_xor_sync(mask, v, 8, W_LANES);
    v += __shfl_xor_sync(mask, v, 4, W_LANES);
    v += __shfl_xor_sync(mask, v, 2, W_LANES);
    v += __shfl_xor_sync(mask, v, 1, W_LANES);
    return v;
}}
"""

    shared_loader = r"""
#if USE_W_REG == 0
    __shared__ float sW_T[N_DIM][W_LANES + 1];
#endif
#if PLASTIC && !DOPAMINE_GATED
    __shared__ float sKey[SUBWARPS][W_LANES];
    __shared__ float slam[W_LANES];
    __shared__ float some_lam[W_LANES];
    __shared__ float salpha[W_LANES];
    __shared__ float some_alpha[W_LANES];
    __shared__ float swmh[W_LANES];
    __shared__ float swgx_raw[10];
    __shared__ float swmx_raw[10];
    __shared__ float s_bmod;
#endif
#if PLASTIC && DOPAMINE_GATED
    __shared__ float slam[W_LANES];
    __shared__ float some_lam[W_LANES];
    __shared__ float sgamma_e[EFFERENCE_DIM];
    __shared__ float snm_eff[EFFERENCE_DIM];
#endif
#if PLASTIC
    __shared__ float swgh[W_LANES];
    __shared__ float s_eta;
    __shared__ float s_bgate;
#endif
    __shared__ float sU_raw[W_LANES][10];
    __shared__ float sb[W_LANES];
    __shared__ float stau[W_LANES];
    __shared__ float some_tau[W_LANES];
    __shared__ float snm[W_LANES];
    __shared__ float s_gain;
    __shared__ int s_perm[10];

    int life_in_blk = threadIdx.x / W_LANES;
    int i = threadIdx.x % W_LANES;
    int k = blockIdx.x;
    int l = blockIdx.y * LIVES_PER_BLK + life_in_blk;

    if (threadIdx.x < 10) {
        s_perm[threadIdx.x] = port_perm ? port_perm[threadIdx.x] : threadIdx.x;
    }
    if (threadIdx.x == 0) {
        s_gain = gain[k];
#if PLASTIC
        s_eta = eta[k];
        s_bgate = b_gate[k];
#endif
#if PLASTIC && !DOPAMINE_GATED
        s_bmod = b_mod[k];
#endif
    }
    __syncthreads();

#if USE_W_REG == 0
    for (int idx = threadIdx.x; idx < N_DIM * W_LANES; idx += blockDim.x) {
        int j = idx / W_LANES;
        int r = idx % W_LANES;
        sW_T[j][r] = (r < N_DIM) ? w_eff[(k * N_DIM + r) * N_DIM + j] : 0.0f;
    }
#endif
    for (int idx = threadIdx.x; idx < W_LANES * 10; idx += blockDim.x) {
        int r = idx / 10;
        int q = idx % 10;
        int raw_p = s_perm[q];
        sU_raw[r][raw_p] = (r < N_DIM) ? u_eff[(k * N_DIM + r) * 10 + q] : 0.0f;
    }
#if PLASTIC && !DOPAMINE_GATED
    if (threadIdx.x < 10) {
        int raw_p = s_perm[threadIdx.x];
        swgx_raw[raw_p] = w_gate_x[k * 10 + threadIdx.x];
        swmx_raw[raw_p] = w_mod_x[k * 10 + threadIdx.x];
    }
#endif
    if (threadIdx.x < W_LANES) {
        int ii = threadIdx.x;
        if (ii < N_DIM) {
            int ok = k * N_DIM + ii;
            float t_v = tau[ok];
            sb[ii] = b[ok];
            stau[ii] = t_v;
            some_tau[ii] = 1.0f - t_v;
            snm[ii] = nm[ok];
#if PLASTIC
            float l_v = lam[ok];
            slam[ii] = l_v;
            some_lam[ii] = 1.0f - l_v;
            swgh[ii] = w_gate_h[ok];
#endif
#if PLASTIC && DOPAMINE_GATED
            if (ii < EFFERENCE_DIM) {
                sgamma_e[ii] = 0.5f + 0.49f * alpha[ok];
                snm_eff[ii] = nm[ok];
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a_v = alpha[ok];
            salpha[ii] = a_v;
            some_alpha[ii] = 1.0f - a_v;
            swmh[ii] = w_mod_h[ok];
#endif
        } else {
            sb[ii] = 0.0f;
            stau[ii] = 0.0f;
            some_tau[ii] = 0.0f;
            snm[ii] = 0.0f;
#if PLASTIC
            slam[ii] = 0.0f;
            some_lam[ii] = 0.0f;
            swgh[ii] = 0.0f;
#endif
#if PLASTIC && !DOPAMINE_GATED
            salpha[ii] = 0.0f;
            some_alpha[ii] = 0.0f;
            swmh[ii] = 0.0f;
#endif
        }
    }
"""

    two_site_kernel = r"""
extern "C" __global__ void fused_two_site_rollout(
    const float* __restrict__ w_eff,      // (K, N, N)
    const float* __restrict__ u_eff,      // (K, N, 10)
    const float* __restrict__ b,          // (K, N)
    const float* __restrict__ tau,        // (K, N)
    const float* __restrict__ lam,        // (K, N)
    const float* __restrict__ alpha,      // (K, N)
    const float* __restrict__ eta,        // (K,)
    const float* __restrict__ gain,       // (K,)
    const float* __restrict__ nm,         // (K, N)
    const float* __restrict__ w_gate_h,   // (K, N)
    const float* __restrict__ w_gate_x,   // (K, 10)
    const float* __restrict__ b_gate,     // (K,)
    const float* __restrict__ w_mod_h,    // (K, N)
    const float* __restrict__ w_mod_x,    // (K, 10)
    const float* __restrict__ b_mod,      // (K,)
    const int*   __restrict__ port_perm,  // (10,) or nullptr
    const int*   __restrict__ sites,      // (L_all, V)
    const int*   __restrict__ best,       // (L_all, V, 2)
    const int*   __restrict__ shown,      // (L_all, V, 2)
    const int*   __restrict__ starts,     // (L_all, V, 2)
    const float* __restrict__ draws,      // (L_all, V, 2)
    const float* __restrict__ goal_vec,   // (L_all, 3)
    const int*   __restrict__ site_flip,  // (L_all,)
    const int*   __restrict__ room_flip,  // (L_all,)
    const int*   __restrict__ dual_mask,  // (L_all, V) or nullptr
    const int*   __restrict__ life_idx,   // (L,) or nullptr
    float*       __restrict__ out_mean_reward, // (K,) zero-init
    float*       __restrict__ out_mean_g,      // (K,) zero-init
    float*       __restrict__ out_mean_msq,    // (K,) zero-init
    float*       __restrict__ out_mean_fnorm,  // (K,) zero-init
    float*       __restrict__ out_paid,        // (K, L, V) or nullptr
    float*       __restrict__ out_expected,    // (K, L, V) or nullptr
    float*       __restrict__ out_dual,        // (L, V, 3) or nullptr
    int L, int V, int window, float exploration, int collect_stats, int write_per_visit, int ablate_mode
) {
""" + shared_loader + r"""
    __syncthreads();
    if (l >= L) return;

#if W_LANES == 16
    unsigned mask = (life_in_blk & 1) ? 0xffff0000u : 0x0000ffffu;
    int lane_base = (threadIdx.x & 16);
#else
    unsigned mask = 0xffffffffu;
    int lane_base = 0;
#endif

#if USE_W_REG
    float wrow[N_DIM];
    #pragma unroll
    for (int j = 0; j < N_DIM; ++j) {
        wrow[j] = (i < N_DIM) ? w_eff[(k * N_DIM + i) * N_DIM + j] : 0.0f;
    }
#endif

    float h = 0.0f;
#if PLASTIC && DOPAMINE_GATED
    float h_bar = 0.0f;
    float ke = 0.0f;
    float f_act[EFFERENCE_DIM];
    float ep_val[EFFERENCE_DIM];
    #pragma unroll
    for (int m = 0; m < EFFERENCE_DIM; ++m) {
        f_act[m] = 0.0f;
        ep_val[m] = 0.0f;
    }
#elif PLASTIC && !DOPAMINE_GATED
    float h_bar = 0.0f;
    float frow[N_DIM];
    #pragma unroll
    for (int j = 0; j < N_DIM; ++j) frow[j] = 0.0f;
#endif

    int l_src = life_idx ? life_idx[l] : l;
    float gv0 = goal_vec[l_src * 3 + 0];
    float gv1 = goal_vec[l_src * 3 + 1];
    float gv2 = goal_vec[l_src * 3 + 2];
    int sflip = site_flip[l_src];
    int rflip = room_flip[l_src];

    int ep_good = 0;
    float best_gv = gv0;
    if (gv1 > best_gv) { best_gv = gv1; ep_good = 1; }
    if (gv2 > best_gv) { ep_good = 2; }

    int ep_bad = 0;
    float worst_gv = gv0;
    if (gv1 < worst_gv) { worst_gv = gv1; ep_bad = 1; }
    if (gv2 < worst_gv) { ep_bad = 2; }

    float ux_goal = gv0 * sU_raw[i][4] + gv1 * sU_raw[i][5] + gv2 * sU_raw[i][6] + sU_raw[i][7];
#if PLASTIC && !DOPAMINE_GATED
    float gx_goal = gv0 * swgx_raw[4] + gv1 * swgx_raw[5] + gv2 * swgx_raw[6] + swgx_raw[7];
    float mx_goal = gv0 * swmx_raw[4] + gv1 * swmx_raw[5] + gv2 * swmx_raw[6] + swmx_raw[7];
#endif

    float l_paid_sum = 0.0f;
    float l_g_sum = 0.0f;
    float l_msq_sum = 0.0f;
    int t_len = 6 + window;
    float my_tau = stau[i], my_om_tau = some_tau[i], my_nm = snm[i], my_b = sb[i];
#if PLASTIC
    float my_lam = slam[i], my_om_lam = some_lam[i], my_wgh = swgh[i];
#endif
#if PLASTIC && !DOPAMINE_GATED
    float my_alpha = salpha[i], my_om_alpha = some_alpha[i], my_wmh = swmh[i];
#endif

    for (int visit = 0; visit < V; ++visit) {
        int lv = l_src * V + visit;
        int lv_out = l * V + visit;
        int site_t = sites[lv];
        int vis_port = 2 + (site_t ^ sflip);
        float ux_p0 = sU_raw[i][vis_port];
#if PLASTIC && !DOPAMINE_GATED
        float gx_p0 = swgx_raw[vis_port];
        float mx_p0 = swmx_raw[vis_port];
        float gp_acc = 0.0f, mp_acc = 0.0f;
#endif

        for (int tp = 0; tp < 15; ++tp) {
            float ux = (tp < 2) ? ux_p0 : ((tp < 5) ? ux_goal : 0.0f);
            float wh = 0.0f, fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = subwarp_sum(mask, a * a);
            float inv = rsqrtf(nsq + EPS_VAL);
#if EFFERENCE_DIM == 2
            float fc0 = subwarp_sum(mask, f_act[0] * a) * inv;
            float fc1 = subwarp_sum(mask, f_act[1] * a) * inv;
            if (i == 0) fast_cur = fc0;
            else if (i == 1) fast_cur = fc1;
#else
            #pragma unroll
            for (int m = 0; m < EFFERENCE_DIM; ++m) {
                float fcm = subwarp_sum(mask, f_act[m] * a) * inv;
                if (i == m) fast_cur = fcm;
            }
#endif
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
#if USE_W_REG
                wh = fmaf(wrow[j], hj, wh);
#else
                wh = fmaf(sW_T[j][i], hj, wh);
#endif
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = subwarp_sum(mask, a * a);
            float inv = rsqrtf(nsq + EPS_VAL);
            sKey[life_in_blk][i] = a * inv;
            __syncwarp(mask);
            float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
                float aj = KEY_IS_RELU ? fmaxf(hj, 0.0f) : hj;
#if USE_W_REG
                wh = fmaf(wrow[j], hj, wh);
#else
                wh = fmaf(sW_T[j][i], hj, wh);
#endif
                fast_cur = fmaf(frow[j], aj, fast_cur);
            }
            fast_cur *= inv;
#else
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
#if USE_W_REG
                wh = fmaf(wrow[j], hj, wh);
#else
                wh = fmaf(sW_T[j][i], hj, wh);
#endif
            }
#endif

            float pre_act = wh + fast_cur + ux + my_b;
            h = (my_om_tau * h + my_tau * tanhf(pre_act)) * my_nm;
#if PLASTIC && DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
#elif PLASTIC && !DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
            float gx = (tp < 2) ? gx_p0 : ((tp < 5) ? gx_goal : 0.0f);
            float mx = (tp < 2) ? mx_p0 : ((tp < 5) ? mx_goal : 0.0f);
            float gh_dot = subwarp_sum(mask, h * my_wgh);
            float mh_dot = subwarp_sum(mask, h * my_wmh);
            float gate = dev_sigmoid(gh_dot + gx + s_bgate);
            float mod = tanhf(mh_dot + mx + s_bmod);
            float post = my_alpha * h + my_om_alpha * h_bar;
            float target = comp_c * s_eta * mod * post;
            float err = gate * (target - fast_cur);
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                frow[j] = fmaf(err, sKey[life_in_blk][j], frow[j]);
            }
            if (collect_stats) { gp_acc += gate; mp_acc += mod * mod; }
#endif
        }

        float h0 = __shfl_sync(mask, h, lane_base + 0, 32);
        float h1 = __shfl_sync(mask, h, lane_base + 1, 32);
#if EFFERENCE_MODE >= 1
        float z0 = LOGIT_CAP_VAL * tanhf((s_gain * h0) / LOGIT_CAP_VAL);
        float z1 = LOGIT_CAP_VAL * tanhf((s_gain * h1) / LOGIT_CAP_VAL);
        float p_raw = dev_sigmoid(z1 - z0);
#else
        float logit = LOGIT_CAP_VAL * tanhf((s_gain * (h1 - h0)) / LOGIT_CAP_VAL);
        float p_raw = dev_sigmoid(logit);
#endif
        float p_exec = (exploration > 0.0f) ? ((1.0f - exploration) * p_raw + 0.5f * exploration) : p_raw;
        int door = (draws[lv * 2 + 1] < p_exec) ? 1 : 0;

        int true_best = best[lv * 2 + site_t];
        int vis_best = shown[lv * 2 + site_t];
        float paid = (door == true_best) ? 1.0f : -1.0f;
        l_paid_sum += paid;
        if (write_per_visit && i == 0) {
            float exp_val = (true_best != 0) ? p_exec : (1.0f - p_exec);
            int out_idx = (k * L + l) * V + visit;
            out_paid[out_idx] = paid;
            out_expected[out_idx] = exp_val;
        }

#if PLASTIC && DOPAMINE_GATED
        float ahb = KEY_IS_RELU ? fmaxf(h_bar, 0.0f) : h_bar;
        float hb_nsq = subwarp_sum(mask, ahb * ahb);
        ke = ahb * rsqrtf(hb_nsq + EPS_VAL);
#if EFFERENCE_MODE == 1
        float p0 = 1.0f - p_raw;
        float p1 = p_raw;
        float escale = (float)EFFERENCE_DIM / (float)(EFFERENCE_DIM - 1);
#if EFFERENCE_DIM == 2
        ep_val[0] = escale * (((door == 0) ? 1.0f : 0.0f) - p0) * snm_eff[0];
        ep_val[1] = escale * (((door == 1) ? 1.0f : 0.0f) - p1) * snm_eff[1];
#else
        #pragma unroll
        for (int m = 0; m < EFFERENCE_DIM; ++m) {
            float pm = (m == 0) ? p0 : ((m == 1) ? p1 : 0.0f);
            ep_val[m] = escale * (((m == door) ? 1.0f : 0.0f) - pm) * snm_eff[m];
        }
#endif
#elif EFFERENCE_MODE == 2
        float escale = (float)EFFERENCE_DIM / (float)(EFFERENCE_DIM - 1);
        float center_inv = 1.0f / (float)EFFERENCE_DIM;
        #pragma unroll
        for (int m = 0; m < EFFERENCE_DIM; ++m) {
            ep_val[m] = escale * (((m == door) ? 1.0f : 0.0f) - center_inv) * snm_eff[m];
        }
#else
        float sgn = 2.0f * (float)door - 1.0f;
#if EFFERENCE_DIM == 2
        ep_val[0] = -sgn * snm_eff[0];
        ep_val[1] =  sgn * snm_eff[1];
#else
        #pragma unroll
        for (int m = 0; m < EFFERENCE_DIM; ++m) {
            ep_val[m] = (m == door ? 1.0f : -1.0f / (float)(EFFERENCE_DIM - 1)) * snm_eff[m];
        }
#endif
#endif
#endif

        int room = door ^ rflip;
        int endpoint = (door == vis_best) ? ep_good : ep_bad;
        int e_tick = 6 + starts[lv * 2 + 0];
        int r_tick = 6 + starts[lv * 2 + 1];
        int taste_port = (paid > 0.0f) ? 8 : 9;

        float ux_door = sU_raw[i][door];
        float ux_room = sU_raw[i][2 + room];
        float ux_ep = sU_raw[i][4 + endpoint];
        float ux_taste = sU_raw[i][taste_port];
#if PLASTIC && !DOPAMINE_GATED
        float gx_door = swgx_raw[door], mx_door = swmx_raw[door];
        float gx_room = swgx_raw[2 + room], mx_room = swmx_raw[2 + room];
        float gx_ep = swgx_raw[4 + endpoint], mx_ep = swmx_raw[4 + endpoint];
        float gx_taste = swgx_raw[taste_port], mx_taste = swmx_raw[taste_port];
#endif
#if PLASTIC
        float gf_acc = 0.0f, mf_acc = 0.0f, r_den = 0.0f;
#endif

        for (int tf = 0; tf < t_len; ++tf) {
            float ux = 0.0f;
#if PLASTIC && !DOPAMINE_GATED
            float gx = 0.0f, mx = 0.0f;
#endif
            if (tf == 0) {
                ux += ux_door;
#if PLASTIC && !DOPAMINE_GATED
                gx += gx_door; mx += mx_door;
#endif
            }
            if (tf == 1 || tf == 2 || tf == e_tick || tf == e_tick + 1) {
                ux += ux_room;
#if PLASTIC && !DOPAMINE_GATED
                gx += gx_room; mx += mx_room;
#endif
            }
            if (tf == e_tick || tf == e_tick + 1) {
                ux += ux_ep;
#if PLASTIC && !DOPAMINE_GATED
                gx += gx_ep; mx += mx_ep;
#endif
            }
            bool is_dop = (tf == r_tick || tf == r_tick + 1);
            if (is_dop) {
                ux += ux_taste;
#if PLASTIC && !DOPAMINE_GATED
                gx += gx_taste; mx += mx_taste;
#endif
            }

            float wh = 0.0f, fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = subwarp_sum(mask, a * a);
            float inv = rsqrtf(nsq + EPS_VAL);
#if EFFERENCE_DIM == 2
            float fc0 = subwarp_sum(mask, f_act[0] * a) * inv;
            float fc1 = subwarp_sum(mask, f_act[1] * a) * inv;
            if (i == 0) fast_cur = fc0;
            else if (i == 1) fast_cur = fc1;
#else
            #pragma unroll
            for (int m = 0; m < EFFERENCE_DIM; ++m) {
                float fcm = subwarp_sum(mask, f_act[m] * a) * inv;
                if (i == m) fast_cur = fcm;
            }
#endif
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
#if USE_W_REG
                wh = fmaf(wrow[j], hj, wh);
#else
                wh = fmaf(sW_T[j][i], hj, wh);
#endif
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = subwarp_sum(mask, a * a);
            float inv = rsqrtf(nsq + EPS_VAL);
            sKey[life_in_blk][i] = a * inv;
            __syncwarp(mask);
            float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
                float aj = KEY_IS_RELU ? fmaxf(hj, 0.0f) : hj;
#if USE_W_REG
                wh = fmaf(wrow[j], hj, wh);
#else
                wh = fmaf(sW_T[j][i], hj, wh);
#endif
                fast_cur = fmaf(frow[j], aj, fast_cur);
            }
            fast_cur *= inv;
#else
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
#if USE_W_REG
                wh = fmaf(wrow[j], hj, wh);
#else
                wh = fmaf(sW_T[j][i], hj, wh);
#endif
            }
#endif

            float pre_act = wh + fast_cur + ux + my_b;
            h = (my_om_tau * h + my_tau * tanhf(pre_act)) * my_nm;
#if PLASTIC && DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
            #pragma unroll
            for (int m = 0; m < EFFERENCE_DIM; ++m) ep_val[m] *= sgamma_e[m];
            if (is_dop) {
                float gh_dot = subwarp_sum(mask, h * my_wgh);
                float r_abs = fabsf(paid);
                float gate = r_abs * dev_sigmoid(gh_dot + s_bgate);
                #pragma unroll
                for (int m = 0; m < EFFERENCE_DIM; ++m) {
                    float fke_m = subwarp_sum(mask, f_act[m] * ke);
                    float err_m = gate * (s_eta * paid * ep_val[m] - fke_m);
                    f_act[m] = fmaf(err_m, ke, f_act[m]);
                    ep_val[m] *= (1.0f - gate);
                }
                if (collect_stats) { gf_acc += gate; mf_acc += paid * paid; r_den += r_abs; }
            }
#elif PLASTIC && !DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
            float gh_dot = subwarp_sum(mask, h * my_wgh);
            float mh_dot = subwarp_sum(mask, h * my_wmh);
            float gate = dev_sigmoid(gh_dot + gx + s_bgate);
            float mod = tanhf(mh_dot + mx + s_bmod);
            float post = my_alpha * h + my_om_alpha * h_bar;
            float target = comp_c * s_eta * mod * post;
            float err = gate * (target - fast_cur);
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                frow[j] = fmaf(err, sKey[life_in_blk][j], frow[j]);
            }
            if (collect_stats) { gf_acc += gate; mf_acc += mod * mod; }
#endif
        }

#if PLASTIC
        if (collect_stats) {
#if DOPAMINE_GATED
            float denom = fmaxf(r_den, 1e-6f);
            l_g_sum += gf_acc / denom;
            l_msq_sum += mf_acc / denom;
#else
            l_g_sum += 0.5f * (gp_acc / 15.0f + gf_acc / (float)t_len);
            l_msq_sum += 0.5f * (mp_acc / 15.0f + mf_acc / (float)t_len);
#endif
        }
#endif

#if WITH_DUAL
        if (dual_mask && dual_mask[lv] != 0) {
            float p_pair[2];
            for (int side = 0; side < 2; ++side) {
                int p_site = (side == 0) ? site_t : (1 - site_t);
                int p_vis = 2 + (p_site ^ sflip);
                float p_ux0 = sU_raw[i][p_vis];
                float hp = (ablate_mode == 2) ? 0.0f : h;
#if PLASTIC && DOPAMINE_GATED
                float fp_act[EFFERENCE_DIM];
                #pragma unroll
                for (int m = 0; m < EFFERENCE_DIM; ++m) fp_act[m] = (ablate_mode == 1) ? 0.0f : f_act[m];
#elif PLASTIC && !DOPAMINE_GATED
                float p_gx0 = swgx_raw[p_vis], p_mx0 = swmx_raw[p_vis];
                float hbp = (ablate_mode == 2) ? 0.0f : h_bar;
                float fp[N_DIM];
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) fp[j] = (ablate_mode == 1) ? 0.0f : frow[j];
#endif

                for (int tp = 0; tp < 15; ++tp) {
                    float ux = (tp < 2) ? p_ux0 : ((tp < 5) ? ux_goal : 0.0f);
                    float wh = 0.0f, fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
                    float a = KEY_IS_RELU ? fmaxf(hp, 0.0f) : hp;
                    float nsq = subwarp_sum(mask, a * a);
                    float inv = rsqrtf(nsq + EPS_VAL);
                    #pragma unroll
                    for (int m = 0; m < EFFERENCE_DIM; ++m) {
                        float fcm = subwarp_sum(mask, fp_act[m] * a) * inv;
                        if (i == m) fast_cur = fcm;
                    }
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) {
                        float hj = __shfl_sync(mask, hp, lane_base + j, 32);
#if USE_W_REG
                        wh = fmaf(wrow[j], hj, wh);
#else
                        wh = fmaf(sW_T[j][i], hj, wh);
#endif
                    }
#elif PLASTIC && !DOPAMINE_GATED
                    float a = KEY_IS_RELU ? fmaxf(hp, 0.0f) : hp;
                    float nsq = subwarp_sum(mask, a * a);
                    float inv = rsqrtf(nsq + EPS_VAL);
                    sKey[life_in_blk][i] = a * inv;
                    __syncwarp(mask);
                    float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) {
                        float hj = __shfl_sync(mask, hp, lane_base + j, 32);
                        float aj = KEY_IS_RELU ? fmaxf(hj, 0.0f) : hj;
#if USE_W_REG
                        wh = fmaf(wrow[j], hj, wh);
#else
                        wh = fmaf(sW_T[j][i], hj, wh);
#endif
                        fast_cur = fmaf(fp[j], aj, fast_cur);
                    }
                    fast_cur *= inv;
#else
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) {
                        float hj = __shfl_sync(mask, hp, lane_base + j, 32);
#if USE_W_REG
                        wh = fmaf(wrow[j], hj, wh);
#else
                        wh = fmaf(sW_T[j][i], hj, wh);
#endif
                    }
#endif
                    float pre_act = wh + fast_cur + ux + my_b;
                    hp = (my_om_tau * hp + my_tau * tanhf(pre_act)) * my_nm;
#if PLASTIC && !DOPAMINE_GATED
                    hbp = (my_lam * hbp + my_om_lam * hp) * my_nm;
                    float gx = (tp < 2) ? p_gx0 : ((tp < 5) ? gx_goal : 0.0f);
                    float mx = (tp < 2) ? p_mx0 : ((tp < 5) ? mx_goal : 0.0f);
                    float gate = dev_sigmoid(subwarp_sum(mask, hp * my_wgh) + gx + s_bgate);
                    float mod = tanhf(subwarp_sum(mask, hp * my_wmh) + mx + s_bmod);
                    float target = comp_c * s_eta * mod * (my_alpha * hp + my_om_alpha * hbp);
                    float err = gate * (target - fast_cur);
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) fp[j] = fmaf(err, sKey[life_in_blk][j], fp[j]);
#endif
                }
                float hp0 = __shfl_sync(mask, hp, lane_base + 0, 32);
                float hp1 = __shfl_sync(mask, hp, lane_base + 1, 32);
#if EFFERENCE_MODE >= 1
                float zp0 = LOGIT_CAP_VAL * tanhf((s_gain * hp0) / LOGIT_CAP_VAL);
                float zp1 = LOGIT_CAP_VAL * tanhf((s_gain * hp1) / LOGIT_CAP_VAL);
                float pr = dev_sigmoid(zp1 - zp0);
#else
                float pr = dev_sigmoid(LOGIT_CAP_VAL * tanhf((s_gain * (hp1 - hp0)) / LOGIT_CAP_VAL));
#endif
                int g_best = best[lv * 2 + p_site];
                p_pair[side] = (g_best != 0) ? pr : (1.0f - pr);
            }
            if (k == 0 && i == 0 && out_dual) {
                out_dual[lv_out * 3 + 0] = p_pair[0];
                out_dual[lv_out * 3 + 1] = p_pair[1];
                out_dual[lv_out * 3 + 2] = p_pair[0] * p_pair[1];
            }
        }
#endif
    }

#if PLASTIC
    float f_row_sq = 0.0f;
    if (collect_stats) {
#if DOPAMINE_GATED
        #pragma unroll
        for (int m = 0; m < EFFERENCE_DIM; ++m) f_row_sq = fmaf(f_act[m], f_act[m], f_row_sq);
#else
        #pragma unroll
        for (int j = 0; j < N_DIM; ++j) f_row_sq = fmaf(frow[j], frow[j], f_row_sq);
#endif
        f_row_sq = subwarp_sum(mask, f_row_sq);
    }
#endif

    if (i == 0) {
        float lv_inv = 1.0f / (float)(L * V);
        atomicAdd(&out_mean_reward[k], l_paid_sum * lv_inv);
#if PLASTIC
        if (collect_stats) {
            float l_inv = 1.0f / (float)L;
            atomicAdd(&out_mean_g[k], l_g_sum * lv_inv);
            atomicAdd(&out_mean_msq[k], l_msq_sum * lv_inv);
            atomicAdd(&out_mean_fnorm[k], sqrtf(fmaxf(f_row_sq, 0.0f)) * l_inv);
        }
#endif
    }
}
"""

    multi_era_kernel = r"""
extern "C" __global__ void fused_multi_era_rollout(
    const float* __restrict__ w_eff,      // (K, N, N)
    const float* __restrict__ u_eff,      // (K, N, 10)
    const float* __restrict__ b,          // (K, N)
    const float* __restrict__ tau,        // (K, N)
    const float* __restrict__ lam,        // (K, N)
    const float* __restrict__ alpha,      // (K, N)
    const float* __restrict__ eta,        // (K,)
    const float* __restrict__ gain,       // (K,)
    const float* __restrict__ nm,         // (K, N)
    const float* __restrict__ w_gate_h,   // (K, N)
    const float* __restrict__ w_gate_x,   // (K, 10)
    const float* __restrict__ b_gate,     // (K,)
    const float* __restrict__ w_mod_h,    // (K, N)
    const float* __restrict__ w_mod_x,    // (K, 10)
    const float* __restrict__ b_mod,      // (K,)
    const int*   __restrict__ port_perm,  // (10,) or nullptr
    const float* __restrict__ cue_bank,   // (2, 8)
    const float* __restrict__ action_echo,// (2, 8)
    const int*   __restrict__ cues_idx,   // (L, V)
    const int*   __restrict__ best,       // (L, V, 2)
    const int*   __restrict__ dist_dir,   // (L, V)
    const float* __restrict__ draws,      // (L, V)
    const float* __restrict__ rand_payoff,// (L, V)
    float*       __restrict__ out_mean_reward, // (K,) zero-init
    float*       __restrict__ out_h_abs,       // (N,) zero-init or nullptr
    float*       __restrict__ out_x_abs,       // (10,) zero-init or nullptr
    float*       __restrict__ out_opp_stats,   // (2,) [hits, cnt] zero-init
    float*       __restrict__ out_core_stats,  // (3,) [g_sum, m_sq_sum, f_norm_sum] zero-init
    float*       __restrict__ out_cov_x,       // (10, 10) zero-init or nullptr
    float*       __restrict__ out_cov_h,       // (N+1, N+1) zero-init or nullptr
    float dist_scale, float use_shuffled,
    int L, int V, int return_core_activity, int collect_stats
) {
""" + shared_loader + r"""
    __shared__ float sCueRaw[2][8];
    __shared__ float sEchoRaw[2][8];
    __shared__ float sCueU[2][W_LANES];
    __shared__ float sEchoU[2][W_LANES];
    __shared__ float sTasteU[2][W_LANES];
    __shared__ float s_x_raw[10];
    __shared__ float s_cov_x[10][10];
    __shared__ float s_cov_h[N_DIM][N_DIM];
#if PLASTIC && !DOPAMINE_GATED
    __shared__ float sCueGx[2], sCueMx[2], sEchoGx[2], sEchoMx[2], sTasteGx[2], sTasteMx[2];
#endif

    if (threadIdx.x < 10) s_x_raw[threadIdx.x] = 0.0f;
    if (k == 0 && return_core_activity) {
        if (out_cov_x && threadIdx.x < 100) {
            s_cov_x[threadIdx.x / 10][threadIdx.x % 10] = 0.0f;
        }
        if (out_cov_h) {
            for (int idx = threadIdx.x; idx < N_DIM * N_DIM; idx += 128) {
                s_cov_h[idx / N_DIM][idx % N_DIM] = 0.0f;
            }
        }
    }
    if (threadIdx.x < 16) {
        int r = threadIdx.x / 8;
        int p = threadIdx.x % 8;
        sCueRaw[r][p] = cue_bank[r * 8 + p];
        sEchoRaw[r][p] = action_echo[r * 8 + p];
    }
    __syncthreads();

    if (threadIdx.x < W_LANES) {
        int ii = threadIdx.x;
        for (int c = 0; c < 2; ++c) {
            float cu = 0.0f, eu = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                cu = fmaf(sCueRaw[c][p], sU_raw[ii][p], cu);
                eu = fmaf(sEchoRaw[c][p], sU_raw[ii][p], eu);
            }
            sCueU[c][ii] = cu;
            sEchoU[c][ii] = eu;
        }
        sTasteU[0][ii] = sU_raw[ii][9];
        sTasteU[1][ii] = sU_raw[ii][8];
    }
#if PLASTIC && !DOPAMINE_GATED
    if (threadIdx.x < 2) {
        int c = threadIdx.x;
        float cg = 0.0f, cm = 0.0f, eg = 0.0f, em = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            cg = fmaf(sCueRaw[c][p], swgx_raw[p], cg);
            cm = fmaf(sCueRaw[c][p], swmx_raw[p], cm);
            eg = fmaf(sEchoRaw[c][p], swgx_raw[p], eg);
            em = fmaf(sEchoRaw[c][p], swmx_raw[p], em);
        }
        sCueGx[c] = cg; sCueMx[c] = cm;
        sEchoGx[c] = eg; sEchoMx[c] = em;
        if (c == 0) {
            sTasteGx[0] = swgx_raw[9]; sTasteMx[0] = swmx_raw[9];
            sTasteGx[1] = swgx_raw[8]; sTasteMx[1] = swmx_raw[8];
        }
    }
#endif
    __syncthreads();

    // No early return before final __syncthreads() so block-0 shared flush stays safe
    if (l < L) {
#if W_LANES == 16
        unsigned mask = (life_in_blk & 1) ? 0xffff0000u : 0x0000ffffu;
        int lane_base = (threadIdx.x & 16);
#else
        unsigned mask = 0xffffffffu;
        int lane_base = 0;
#endif

#if USE_W_REG
        float wrow[N_DIM];
        #pragma unroll
        for (int j = 0; j < N_DIM; ++j) {
            wrow[j] = (i < N_DIM) ? w_eff[(k * N_DIM + i) * N_DIM + j] : 0.0f;
        }
#endif

        float h = 0.0f;
#if PLASTIC && DOPAMINE_GATED
        float h_bar = 0.0f, ke = 0.0f;
        float f_act[EFFERENCE_DIM];
        float ep_val[EFFERENCE_DIM];
        #pragma unroll
        for (int m = 0; m < EFFERENCE_DIM; ++m) { f_act[m] = 0.0f; ep_val[m] = 0.0f; }
#elif PLASTIC && !DOPAMINE_GATED
        float h_bar = 0.0f;
        float frow[N_DIM];
        #pragma unroll
        for (int j = 0; j < N_DIM; ++j) frow[j] = 0.0f;
#endif

        float my_tau = stau[i], my_om_tau = some_tau[i], my_nm = snm[i], my_b = sb[i];
#if PLASTIC
        float my_lam = slam[i], my_om_lam = some_lam[i], my_wgh = swgh[i];
#endif
#if PLASTIC && !DOPAMINE_GATED
        float my_alpha = salpha[i], my_om_alpha = some_alpha[i], my_wmh = swmh[i];
#endif

        float l_paid_sum = 0.0f, l_h_abs = 0.0f, l_h_sum = 0.0f;
        float l_opp_hits = 0.0f, l_opp_cnt = 0.0f;
        float l_g_sum = 0.0f, l_msq_sum = 0.0f;

        for (int visit = 0; visit < V; ++visit) {
            int lv = l * V + visit;
            int c_idx = cues_idx[lv];
            int d_dir = dist_dir[lv];

            float ux_p = sCueU[c_idx][i] + dist_scale * sEchoU[d_dir][i];
#if PLASTIC && !DOPAMINE_GATED
            float gx_p = sCueGx[c_idx] + dist_scale * sEchoGx[d_dir];
            float mx_p = sCueMx[c_idx] + dist_scale * sEchoMx[d_dir];
            float gp_acc = 0.0f, mp_acc = 0.0f;
#endif

            if (return_core_activity && k == 0 && i == 0) {
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    atomicAdd(&s_x_raw[p], 2.0f * fabsf(sCueRaw[c_idx][p] + dist_scale * sEchoRaw[d_dir][p]));
                }
            }
            if (return_core_activity && k == 0 && out_cov_x) {
                float xq = 0.0f;
                if (i < 10) {
                    int raw_q = s_perm[i];
                    if (raw_q < 8) xq = sCueRaw[c_idx][raw_q] + dist_scale * sEchoRaw[d_dir][raw_q];
                }
                #pragma unroll
                for (int q2 = 0; q2 < 10; ++q2) {
                    float xq2 = __shfl_sync(mask, xq, lane_base + q2, 32);
                    if (i < 10) atomicAdd(&s_cov_x[i][q2], 2.0f * (xq * xq2));
                }
            }

            for (int tp = 0; tp < 8; ++tp) {
                if (return_core_activity && k == 0 && out_cov_h) {
                    if (i < N_DIM) l_h_sum += h;
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) {
                        float hj = __shfl_sync(mask, h, lane_base + j, 32);
                        if (i < N_DIM) atomicAdd(&s_cov_h[i][j], h * hj);
                    }
                }
                float ux = (tp < 2) ? ux_p : 0.0f;
                float wh = 0.0f, fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
#if EFFERENCE_DIM == 2
                float fc0 = subwarp_sum(mask, f_act[0] * a) * inv;
                float fc1 = subwarp_sum(mask, f_act[1] * a) * inv;
                if (i == 0) fast_cur = fc0;
                else if (i == 1) fast_cur = fc1;
#else
                #pragma unroll
                for (int m = 0; m < EFFERENCE_DIM; ++m) {
                    float fcm = subwarp_sum(mask, f_act[m] * a) * inv;
                    if (i == m) fast_cur = fcm;
                }
#endif
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
#if USE_W_REG
                    wh = fmaf(wrow[j], hj, wh);
#else
                    wh = fmaf(sW_T[j][i], hj, wh);
#endif
                }
#elif PLASTIC && !DOPAMINE_GATED
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                sKey[life_in_blk][i] = a * inv;
                __syncwarp(mask);
                float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
                    float aj = KEY_IS_RELU ? fmaxf(hj, 0.0f) : hj;
#if USE_W_REG
                    wh = fmaf(wrow[j], hj, wh);
#else
                    wh = fmaf(sW_T[j][i], hj, wh);
#endif
                    fast_cur = fmaf(frow[j], aj, fast_cur);
                }
                fast_cur *= inv;
#else
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
#if USE_W_REG
                    wh = fmaf(wrow[j], hj, wh);
#else
                    wh = fmaf(sW_T[j][i], hj, wh);
#endif
                }
#endif
                float pre_act = wh + fast_cur + ux + my_b;
                h = (my_om_tau * h + my_tau * tanhf(pre_act)) * my_nm;
#if PLASTIC && DOPAMINE_GATED
                h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
#elif PLASTIC && !DOPAMINE_GATED
                h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
                float gx = (tp < 2) ? gx_p : 0.0f;
                float mx = (tp < 2) ? mx_p : 0.0f;
                float gh_dot = subwarp_sum(mask, h * my_wgh);
                float mh_dot = subwarp_sum(mask, h * my_wmh);
                float gate = dev_sigmoid(gh_dot + gx + s_bgate);
                float mod = tanhf(mh_dot + mx + s_bmod);
                float post = my_alpha * h + my_om_alpha * h_bar;
                float target = comp_c * s_eta * mod * post;
                float err = gate * (target - fast_cur);
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) {
                    frow[j] = fmaf(err, sKey[life_in_blk][j], frow[j]);
                }
                if (collect_stats && k == 0) { gp_acc += gate; mp_acc += mod * mod; }
#endif
            }

            if (return_core_activity && k == 0) {
                if (i < N_DIM) l_h_abs += fabsf(h);
            }

            float h0 = __shfl_sync(mask, h, lane_base + 0, 32);
            float h1 = __shfl_sync(mask, h, lane_base + 1, 32);
            float logit = LOGIT_CAP_VAL * tanhf((s_gain * (h1 - h0)) / LOGIT_CAP_VAL);
            float p_right = dev_sigmoid(logit);
            int door = (draws[lv] < p_right) ? 1 : 0;

#if PLASTIC && DOPAMINE_GATED
            float ahb = KEY_IS_RELU ? fmaxf(h_bar, 0.0f) : h_bar;
            float hb_nsq = subwarp_sum(mask, ahb * ahb);
            ke = ahb * rsqrtf(hb_nsq + EPS_VAL);
            float sgn = 2.0f * (float)door - 1.0f;
#if EFFERENCE_DIM == 2
            ep_val[0] = -sgn * snm_eff[0];
            ep_val[1] =  sgn * snm_eff[1];
#else
            #pragma unroll
            for (int m = 0; m < EFFERENCE_DIM; ++m) {
                ep_val[m] = (m == door ? 1.0f : -1.0f / (float)(EFFERENCE_DIM - 1)) * snm_eff[m];
            }
#endif
#endif

            int b0 = best[lv * 2 + 0];
            int b1 = best[lv * 2 + 1];
            int tbest = (c_idx == 0) ? b0 : b1;
            float paid_true = (door == tbest) ? 1.0f : -1.0f;
            if (k == 0 && visit >= 2 && b0 != b1) {
                l_opp_cnt += 1.0f;
                if (paid_true > 0.0f) l_opp_hits += 1.0f;
            }
            float paid_obs = use_shuffled * rand_payoff[lv] + (1.0f - use_shuffled) * paid_true;
            l_paid_sum += paid_obs;

            int paid_pos = (paid_obs > 0.0f) ? 1 : 0;
            if (return_core_activity && k == 0 && i == 0) {
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    atomicAdd(&s_x_raw[p], 2.0f * fabsf(sEchoRaw[door][p]));
                }
                atomicAdd(&s_x_raw[paid_pos ? 8 : 9], 2.0f);
            }
            if (return_core_activity && k == 0 && out_cov_x) {
                float xe = 0.0f;
                int raw_q = (i < 10) ? s_perm[i] : -1;
                if (raw_q >= 0 && raw_q < 8) xe = sEchoRaw[door][raw_q];
                #pragma unroll
                for (int q2 = 0; q2 < 10; ++q2) {
                    float xe2 = __shfl_sync(mask, xe, lane_base + q2, 32);
                    if (i < 10) atomicAdd(&s_cov_x[i][q2], 2.0f * (xe * xe2));
                }
                if (i < 10 && raw_q == (paid_pos ? 8 : 9)) {
                    atomicAdd(&s_cov_x[i][i], 2.0f);
                }
            }

            float ux_e = sEchoU[door][i];
            float ux_t = sTasteU[paid_pos][i];
#if PLASTIC && !DOPAMINE_GATED
            float gx_e = sEchoGx[door], mx_e = sEchoMx[door];
            float gx_t = sTasteGx[paid_pos], mx_t = sTasteMx[paid_pos];
#endif
#if PLASTIC
            float gf_acc = 0.0f, mf_acc = 0.0f, r_den = 0.0f;
#endif

            for (int tf = 0; tf < 6; ++tf) {
                if (return_core_activity && k == 0 && out_cov_h) {
                    if (i < N_DIM) l_h_sum += h;
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) {
                        float hj = __shfl_sync(mask, h, lane_base + j, 32);
                        if (i < N_DIM) atomicAdd(&s_cov_h[i][j], h * hj);
                    }
                }
                bool is_dop = (tf == 2 || tf == 3);
                float ux = (tf < 2) ? ux_e : (is_dop ? ux_t : 0.0f);
                float wh = 0.0f, fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
#if EFFERENCE_DIM == 2
                float fc0 = subwarp_sum(mask, f_act[0] * a) * inv;
                float fc1 = subwarp_sum(mask, f_act[1] * a) * inv;
                if (i == 0) fast_cur = fc0;
                else if (i == 1) fast_cur = fc1;
#else
                #pragma unroll
                for (int m = 0; m < EFFERENCE_DIM; ++m) {
                    float fcm = subwarp_sum(mask, f_act[m] * a) * inv;
                    if (i == m) fast_cur = fcm;
                }
#endif
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
#if USE_W_REG
                    wh = fmaf(wrow[j], hj, wh);
#else
                    wh = fmaf(sW_T[j][i], hj, wh);
#endif
                }
#elif PLASTIC && !DOPAMINE_GATED
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                sKey[life_in_blk][i] = a * inv;
                __syncwarp(mask);
                float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
                    float aj = KEY_IS_RELU ? fmaxf(hj, 0.0f) : hj;
#if USE_W_REG
                    wh = fmaf(wrow[j], hj, wh);
#else
                    wh = fmaf(sW_T[j][i], hj, wh);
#endif
                    fast_cur = fmaf(frow[j], aj, fast_cur);
                }
                fast_cur *= inv;
#else
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
#if USE_W_REG
                    wh = fmaf(wrow[j], hj, wh);
#else
                    wh = fmaf(sW_T[j][i], hj, wh);
#endif
                }
#endif
                float pre_act = wh + fast_cur + ux + my_b;
                h = (my_om_tau * h + my_tau * tanhf(pre_act)) * my_nm;
#if PLASTIC && DOPAMINE_GATED
                h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
                #pragma unroll
                for (int m = 0; m < EFFERENCE_DIM; ++m) ep_val[m] *= sgamma_e[m];
                if (is_dop) {
                    float gh_dot = subwarp_sum(mask, h * my_wgh);
                    float r_abs = fabsf(paid_obs);
                    float gate = r_abs * dev_sigmoid(gh_dot + s_bgate);
                    #pragma unroll
                    for (int m = 0; m < EFFERENCE_DIM; ++m) {
                        float fke_m = subwarp_sum(mask, f_act[m] * ke);
                        float err_m = gate * (s_eta * paid_obs * ep_val[m] - fke_m);
                        f_act[m] = fmaf(err_m, ke, f_act[m]);
                        ep_val[m] *= (1.0f - gate);
                    }
                    if (collect_stats && k == 0) {
                        gf_acc += gate; mf_acc += paid_obs * paid_obs; r_den += r_abs;
                    }
                }
#elif PLASTIC && !DOPAMINE_GATED
                h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
                float gx = (tf < 2) ? gx_e : (is_dop ? gx_t : 0.0f);
                float mx = (tf < 2) ? mx_e : (is_dop ? mx_t : 0.0f);
                float gh_dot = subwarp_sum(mask, h * my_wgh);
                float mh_dot = subwarp_sum(mask, h * my_wmh);
                float gate = dev_sigmoid(gh_dot + gx + s_bgate);
                float mod = tanhf(mh_dot + mx + s_bmod);
                float post = my_alpha * h + my_om_alpha * h_bar;
                float target = comp_c * s_eta * mod * post;
                float err = gate * (target - fast_cur);
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) {
                    frow[j] = fmaf(err, sKey[life_in_blk][j], frow[j]);
                }
                if (collect_stats && k == 0) { gf_acc += gate; mf_acc += mod * mod; }
#endif
            }

#if PLASTIC
            if (collect_stats && k == 0) {
#if DOPAMINE_GATED
                float denom = fmaxf(r_den, 1e-6f);
                l_g_sum += gf_acc / denom;
                l_msq_sum += mf_acc / denom;
#else
                l_g_sum += 0.5f * (gp_acc / 8.0f + gf_acc / 6.0f);
                l_msq_sum += 0.5f * (mp_acc / 8.0f + mf_acc / 6.0f);
#endif
            }
#endif
        }

        if (k == 0 && return_core_activity && i < N_DIM) {
            atomicAdd(&out_h_abs[i], l_h_abs / (float)(L * V));
        }

#if PLASTIC
        if (k == 0 && collect_stats) {
            float f_row_sq = 0.0f;
#if DOPAMINE_GATED
            #pragma unroll
            for (int m = 0; m < EFFERENCE_DIM; ++m) f_row_sq = fmaf(f_act[m], f_act[m], f_row_sq);
#else
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) f_row_sq = fmaf(frow[j], frow[j], f_row_sq);
#endif
            f_row_sq = subwarp_sum(mask, f_row_sq);
            if (i == 0) {
                float lv_inv = 1.0f / (float)(L * V);
                atomicAdd(&out_core_stats[0], l_g_sum * lv_inv);
                atomicAdd(&out_core_stats[1], l_msq_sum * lv_inv);
                atomicAdd(&out_core_stats[2], sqrtf(fmaxf(f_row_sq, 0.0f)) / (float)L);
            }
        }
#endif

        if (k == 0 && return_core_activity && out_cov_h) {
            float inv_lv14 = 1.0f / (float)(L * V * 14);
            if (i < N_DIM) {
                float hs = l_h_sum * inv_lv14;
                atomicAdd(&out_cov_h[i * (N_DIM + 1) + N_DIM], hs);
                atomicAdd(&out_cov_h[N_DIM * (N_DIM + 1) + i], hs);
            }
            if (i == 0) {
                atomicAdd(&out_cov_h[N_DIM * (N_DIM + 1) + N_DIM], 1.0f / (float)L);
            }
        }

        if (i == 0) {
            if (k == 0) {
                atomicAdd(&out_opp_stats[0], l_opp_hits);
                atomicAdd(&out_opp_stats[1], l_opp_cnt);
            }
            atomicAdd(&out_mean_reward[k], l_paid_sum / (float)(L * V));
        }
    }

    __syncthreads();
    if (k == 0 && return_core_activity) {
        if (threadIdx.x < 10) {
            float x_den = 1.0f / (float)(L * V * 14);
            atomicAdd(&out_x_abs[threadIdx.x], s_x_raw[s_perm[threadIdx.x]] * x_den);
        }
        if (out_cov_x && threadIdx.x < 100) {
            int r = threadIdx.x / 10;
            int c = threadIdx.x % 10;
            atomicAdd(&out_cov_x[threadIdx.x], s_cov_x[r][c] / (float)(L * V * 6));
        }
        if (out_cov_h) {
            float inv_lv14 = 1.0f / (float)(L * V * 14);
            for (int idx = threadIdx.x; idx < N_DIM * N_DIM; idx += 128) {
                int r = idx / N_DIM;
                int c = idx % N_DIM;
                atomicAdd(&out_cov_h[r * (N_DIM + 1) + c], s_cov_h[r][c] * inv_lv14);
            }
        }
    }
}
"""
    return (header + two_site_kernel + multi_era_kernel).encode("utf8")


def _evo_and_nes_kernel_source(max_n: int, plastic: int, dopamine_gated: int) -> bytes:
    header = f"""
#define N_DIM {int(max_n)}
#define P_PORTS 10
#define PLASTIC {int(plastic)}
#define DOPAMINE_GATED {int(dopamine_gated)}
#define ETA_SCALE (DOPAMINE_GATED ? 3.0f : 4.0f)
""" + _PHILOX_HEADER

    sampler_kernel = r"""
extern "C" __global__ void sample_multi_era_episodes_kernel(
    int*   __restrict__ cues_idx,    // (L, V)
    int*   __restrict__ best,        // (L, V, 2)
    int*   __restrict__ dist_dir,    // (L, V)
    float* __restrict__ draws,       // (L, V)
    float* __restrict__ rand_payoff, // (L, V)
    int L, int V, int era_code, unsigned int seed, unsigned int step_ctr
) {
    int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= L) return;

    int arr[16];
    for (int t = 0; t < V; ++t) arr[t] = (t & 1);
    for (int t = V - 1; t > 0; --t) {
        uint4 c = philox4x32_10(make_uint4(l, t, step_ctr, 0x11111111u), seed, seed ^ 0x22222222u);
        int j = (int)(c.x % (unsigned int)(t + 1));
        int tmp = arr[t];
        arr[t] = arr[j];
        arr[j] = tmp;
    }

    uint4 meta_u = philox4x32_10(make_uint4(l, 0, step_ctr, 0x33333333u), seed, seed ^ 0x44444444u);
    int init0 = (era_code == 0) ? 0 : (int)(meta_u.x & 1u);
    int init1 = (era_code == 0) ? 1 : (int)(meta_u.y & 1u);
    int flip_visit = (era_code == 0) ? 999 : (7 + (int)(meta_u.z % 4u));
    int flip_ctx = (int)(meta_u.w & 1u);

    for (int t = 0; t < V; ++t) {
        int lv = l * V + t;
        cues_idx[lv] = arr[t];
        uint4 tu = philox4x32_10(make_uint4(l, t, step_ctr, 0x55555555u), seed, seed ^ 0x66666666u);
        if (era_code == 0) {
            best[lv * 2 + 0] = 0;
            best[lv * 2 + 1] = 1;
            dist_dir[lv] = 0;
        } else {
            int f0 = (t >= flip_visit && flip_ctx == 0) ? 1 : 0;
            int f1 = (t >= flip_visit && flip_ctx == 1) ? 1 : 0;
            best[lv * 2 + 0] = init0 ^ f0;
            best[lv * 2 + 1] = init1 ^ f1;
            dist_dir[lv] = (int)(tu.x & 1u);
        }
        draws[lv] = u32_to_u01(tu.y);
        rand_payoff[lv] = (tu.z & 1u) ? 1.0f : -1.0f;
    }
}
"""

    spawn_kernel = r"""
extern "C" __global__ void lineage_spawn_and_cache_kernel(
    // Core genome + stability + state
    const float* __restrict__ core_w,    // (N, N)
    const float* __restrict__ core_u,    // (N, 10)
    const float* __restrict__ core_b,    // (N,)
    const float* __restrict__ core_lt,   // (N,)
    const float* __restrict__ core_wgh,  // (N,)
    const float* __restrict__ core_wgx,  // (10,)
    const float* __restrict__ core_bg,   // (1,)
    const float* __restrict__ core_wmh,  // (N,)
    const float* __restrict__ core_wmx,  // (10,)
    const float* __restrict__ core_bm,   // (1,)
    const float* __restrict__ core_le,   // (1,)
    const float* __restrict__ core_ll,   // (N,)
    const float* __restrict__ core_la,   // (N,)
    const float* __restrict__ core_rg,   // (1,)
    const float* __restrict__ core_m,    // (N, N)
    const float* __restrict__ core_nm,   // (N,)
    const float* __restrict__ stab_w,    // (N, N)
    const float* __restrict__ stab_u,    // (N, 10)
    float*       __restrict__ state_f,   // [log_sigma, ema_reward, peak_reward, 0]
    const int*   __restrict__ state_i,   // [active_n, stagnant_steps, has_eval, steps, commits, births]
    // Population output buffers
    float*       __restrict__ pop_w,     // (K, N, N)
    float*       __restrict__ pop_u,     // (K, N, 10)
    float*       __restrict__ pop_b,     // (K, N)
    float*       __restrict__ pop_lt,    // (K, N)
    float*       __restrict__ pop_wgh,   // (K, N)
    float*       __restrict__ pop_wgx,   // (K, 10)
    float*       __restrict__ pop_bg,    // (K, 1)
    float*       __restrict__ pop_wmh,   // (K, N)
    float*       __restrict__ pop_wmx,   // (K, 10)
    float*       __restrict__ pop_bm,    // (K, 1)
    float*       __restrict__ pop_le,    // (K, 1)
    float*       __restrict__ pop_ll,    // (K, N)
    float*       __restrict__ pop_la,    // (K, N)
    float*       __restrict__ pop_rg,    // (K, 1)
    float*       __restrict__ pop_m,     // (K, N, N)
    float*       __restrict__ pop_nm,    // (K, N)
    float*       __restrict__ log_sigmas,// (K,)
    // Cached tensors for rollout
    float*       __restrict__ c_weff,
    float*       __restrict__ c_ueff,
    float*       __restrict__ c_b,
    float*       __restrict__ c_tau,
    float*       __restrict__ c_lam,
    float*       __restrict__ c_alpha,
    float*       __restrict__ c_eta,
    float*       __restrict__ c_gain,
    float*       __restrict__ c_nm,
    float*       __restrict__ c_wgh,
    float*       __restrict__ c_wgx,
    float*       __restrict__ c_bg,
    float*       __restrict__ c_wmh,
    float*       __restrict__ c_wmx,
    float*       __restrict__ c_bm,
    // Output accumulator buffers to zero-init for upcoming rollout
    float*       __restrict__ out_mean_reward, // (K,)
    float*       __restrict__ out_h_abs,       // (N,)
    float*       __restrict__ out_x_abs,       // (10,)
    float*       __restrict__ out_opp_stats,   // (2,)
    float*       __restrict__ out_core_stats,  // (3,)
    int K, int enable_growth, int blind_mode, float stab_strength, unsigned int seed, unsigned int step_ctr
) {
    int k = blockIdx.x;
    if (k >= K) return;

    __shared__ float s_sig_k;
    __shared__ int s_active_n;
    __shared__ int s_surprise;

    if (threadIdx.x == 0) {
        out_mean_reward[k] = 0.0f;
        if (k == 0) {
            out_opp_stats[0] = 0.0f;
            out_opp_stats[1] = 0.0f;
            out_core_stats[0] = 0.0f;
            out_core_stats[1] = 0.0f;
            out_core_stats[2] = 0.0f;
            for (int q = 0; q < 10; ++q) out_x_abs[q] = 0.0f;
            for (int r = 0; r < N_DIM; ++r) out_h_abs[r] = 0.0f;
        }
        int active_n = state_i[0];
        int stagnant = state_i[1];
        float ls = state_f[0];
        float ema = state_f[1];
        float peak = state_f[2];
        bool shock = (ema < peak - 0.12f);
        bool stuck_low = (stagnant >= 15) && (ema < 0.65f);
        bool surprise = shock || stuck_low;
        if (shock && !blind_mode) {
            ls = fmaxf(ls, logf(0.12f));
            if (k == 0) state_f[0] = ls;
        }
        float lk = ls;
        if (k > 0) {
            float zn = philox_normal_at(seed, step_ctr, (unsigned int)k, 0u);
            lk = fminf(fmaxf(ls + 0.15f * zn, logf(0.02f)), logf(0.35f));
        }
        log_sigmas[k] = lk;
        s_sig_k = expf(lk);
        s_active_n = active_n;
        s_surprise = surprise ? 1 : 0;
    }
    __syncthreads();

    int active_n = s_active_n;
    int surprise = s_surprise;
    float sig_k = s_sig_k;
    int n_sq = N_DIM * N_DIM;
    int k_w_base = k * n_sq;
    int k_u_base = k * N_DIM * P_PORTS;
    int k_n_base = k * N_DIM;

    // 1. Copy core -> pop[k]
    for (int idx = threadIdx.x; idx < n_sq; idx += blockDim.x) {
        pop_w[k_w_base + idx] = core_w[idx];
        pop_m[k_w_base + idx] = core_m[idx];
    }
    for (int idx = threadIdx.x; idx < N_DIM * P_PORTS; idx += blockDim.x) {
        pop_u[k_u_base + idx] = core_u[idx];
    }
    if (threadIdx.x < N_DIM) {
        int r = threadIdx.x;
        pop_nm[k_n_base + r] = core_nm[r];
        pop_b[k_n_base + r] = core_b[r];
        pop_lt[k_n_base + r] = core_lt[r];
        pop_ll[k_n_base + r] = core_ll[r];
        pop_la[k_n_base + r] = core_la[r];
        pop_wgh[k_n_base + r] = core_wgh[r];
        pop_wmh[k_n_base + r] = core_wmh[r];
    }
    if (threadIdx.x == 0) {
        pop_bg[k] = core_bg[0];
        pop_bm[k] = core_bm[0];
        pop_le[k] = core_le[0];
        pop_rg[k] = core_rg[0];
    }
    if (threadIdx.x < 10) {
        pop_wgx[k * 10 + threadIdx.x] = core_wgx[threadIdx.x];
        pop_wmx[k * 10 + threadIdx.x] = core_wmx[threadIdx.x];
    }
    __syncthreads();

    // 2. Structural mutations on k >= 1
    if (k >= 1 && enable_growth) {
        bool try_recruit = (surprise != 0) && (active_n < N_DIM);
        int m_rec = K / 2;
        if (try_recruit && k <= m_rec) {
            if (threadIdx.x == 0) {
                int new_idx = active_n;
                pop_nm[k_n_base + new_idx] = 1.0f;
                int k_sub = (4 < (new_idx + 1)) ? 4 : (new_idx + 1);
                int perm[32];
                for (int j = 0; j <= new_idx; ++j) perm[j] = j;
                for (int s = 0; s < k_sub; ++s) {
                    int rem = (new_idx + 1) - s;
                    float u = philox_uniform_at(seed, step_ctr, (unsigned int)k, (unsigned int)(100 + s));
                    int pick = s + min((int)(u * (float)rem), rem - 1);
                    int v = perm[pick]; perm[pick] = perm[s]; perm[s] = v;
                    pop_m[k_w_base + new_idx * N_DIM + v] = 1.0f;
                    pop_w[k_w_base + new_idx * N_DIM + v] = 0.08f * philox_normal_at(seed, step_ctr, (unsigned int)k, (unsigned int)(200 + s));
                }
                for (int j = 0; j <= new_idx; ++j) perm[j] = j;
                for (int s = 0; s < k_sub; ++s) {
                    int rem = (new_idx + 1) - s;
                    float u = philox_uniform_at(seed, step_ctr, (unsigned int)k, (unsigned int)(150 + s));
                    int pick = s + min((int)(u * (float)rem), rem - 1);
                    int v = perm[pick]; perm[pick] = perm[s]; perm[s] = v;
                    pop_m[k_w_base + v * N_DIM + new_idx] = 1.0f;
                    pop_w[k_w_base + v * N_DIM + new_idx] = 0.05f * philox_normal_at(seed, step_ctr, (unsigned int)k, (unsigned int)(250 + s));
                }
                for (int p = 0; p < P_PORTS; ++p) {
                    pop_u[k_u_base + new_idx * P_PORTS + p] = 0.25f * philox_normal_at(seed, step_ctr, (unsigned int)k, (unsigned int)(300 + p));
                }
                pop_lt[k_n_base + new_idx] = philox_uniform_at(seed, step_ctr, (unsigned int)k, 400u) * 3.0f - 2.0f;
                pop_ll[k_n_base + new_idx] = philox_uniform_at(seed, step_ctr, (unsigned int)k, 401u) * 2.5f - 0.5f;
                pop_wgh[k_n_base + new_idx] = 0.05f * philox_normal_at(seed, step_ctr, (unsigned int)k, 402u);
                pop_wmh[k_n_base + new_idx] = 0.05f * philox_normal_at(seed, step_ctr, (unsigned int)k, 403u);
            }
        } else if (active_n >= 2) {
            if (threadIdx.x == 0) {
                float u_do = philox_uniform_at(seed, step_ctr, (unsigned int)k, 500u);
                if (u_do < 0.25f) {
                    int u_idx = min((int)(philox_uniform_at(seed, step_ctr, (unsigned int)k, 501u) * (float)active_n), active_n - 1);
                    int v_idx = min((int)(philox_uniform_at(seed, step_ctr, (unsigned int)k, 502u) * (float)active_n), active_n - 1);
                    int uv_off = k_w_base + u_idx * N_DIM + v_idx;
                    float cur_m = pop_m[uv_off];
                    if (cur_m < 0.5f) {
                        pop_m[uv_off] = 1.0f;
                        pop_w[uv_off] = 0.05f * philox_normal_at(seed, step_ctr, (unsigned int)k, 503u);
                    } else {
                        float out_d = 0.0f, in_d = 0.0f;
                        for (int c = 0; c < N_DIM; ++c) out_d += pop_m[k_w_base + u_idx * N_DIM + c];
                        for (int r = 0; r < N_DIM; ++r) in_d += pop_m[k_w_base + r * N_DIM + v_idx];
                        if (out_d > 2.0f && in_d > 2.0f) {
                            pop_m[uv_off] = 0.0f;
                            pop_w[uv_off] = 0.0f;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    // 3. Continuous mutations on k >= 1 and simultaneous refresh_cache for ALL k
    for (int idx = threadIdx.x; idx < n_sq; idx += blockDim.x) {
        int r = idx / N_DIM;
        int c = idx % N_DIM;
        float act_mask = pop_m[k_w_base + idx] * pop_nm[k_n_base + r] * pop_nm[k_n_base + c];
        float wv = pop_w[k_w_base + idx];
        if (k >= 1) {
            float w_scale = rsqrtf(1.0f + stab_strength * stab_w[idx]);
            float zn = philox_normal_at(seed, step_ctr, (unsigned int)k, (unsigned int)(1000 + idx));
            wv += sig_k * w_scale * zn * act_mask;
            pop_w[k_w_base + idx] = wv;
        }
        c_weff[k_w_base + idx] = wv * act_mask;
    }

    for (int idx = threadIdx.x; idx < N_DIM * P_PORTS; idx += blockDim.x) {
        int r = idx / P_PORTS;
        float nm_r = pop_nm[k_n_base + r];
        float uv = pop_u[k_u_base + idx];
        if (k >= 1) {
            float u_scale = rsqrtf(1.0f + stab_strength * stab_u[idx]);
            float zn = philox_normal_at(seed, step_ctr, (unsigned int)k, (unsigned int)(3000 + idx));
            uv += sig_k * u_scale * zn * nm_r;
            pop_u[k_u_base + idx] = uv;
        }
        c_ueff[k_u_base + idx] = uv * nm_r;
    }

    if (threadIdx.x < N_DIM) {
        int r = threadIdx.x;
        float nm_r = pop_nm[k_n_base + r];
        c_nm[k_n_base + r] = nm_r;

        float bv = pop_b[k_n_base + r];
        float ltv = pop_lt[k_n_base + r];
        float llv = pop_ll[k_n_base + r];
        float lav = pop_la[k_n_base + r];
        float wghv = pop_wgh[k_n_base + r];
        float wmhv = pop_wmh[k_n_base + r];
        if (k >= 1) {
            bv   += sig_k * philox_normal_at(seed, step_ctr, (unsigned int)k, (unsigned int)(4000 + r)) * nm_r;
            ltv  += sig_k * philox_normal_at(seed, step_ctr, (unsigned int)k, (unsigned int)(4100 + r)) * nm_r;
            llv  += sig_k * philox_normal_at(seed, step_ctr, (unsigned int)k, (unsigned int)(4200 + r)) * nm_r;
            lav  += sig_k * philox_normal_at(seed, step_ctr, (unsigned int)k, (unsigned int)(4300 + r)) * nm_r;
            wghv += sig_k * philox_normal_at(seed, step_ctr, (unsigned int)k, (unsigned int)(4400 + r)) * nm_r;
            wmhv += sig_k * philox_normal_at(seed, step_ctr, (unsigned int)k, (unsigned int)(4500 + r)) * nm_r;
            pop_b[k_n_base + r] = bv;
            pop_lt[k_n_base + r] = ltv;
            pop_ll[k_n_base + r] = llv;
            pop_la[k_n_base + r] = lav;
            pop_wgh[k_n_base + r] = wghv;
            pop_wmh[k_n_base + r] = wmhv;
        }
        c_b[k_n_base + r] = bv * nm_r;
        c_tau[k_n_base + r] = dev_sigmoid(ltv);
        c_lam[k_n_base + r] = dev_sigmoid(llv);
        c_alpha[k_n_base + r] = dev_sigmoid(lav);
        c_wgh[k_n_base + r] = wghv * nm_r;
        c_wmh[k_n_base + r] = wmhv * nm_r;
    }

    if (threadIdx.x < 10) {
        int q = threadIdx.x;
        float gx = pop_wgx[k * 10 + q];
        float mx = pop_wmx[k * 10 + q];
        if (k >= 1) {
            gx += sig_k * philox_normal_at(seed, step_ctr, (unsigned int)k, (unsigned int)(5000 + q));
            mx += sig_k * philox_normal_at(seed, step_ctr, (unsigned int)k, (unsigned int)(5100 + q));
            pop_wgx[k * 10 + q] = gx;
            pop_wmx[k * 10 + q] = mx;
        }
        c_wgx[k * 10 + q] = gx;
        c_wmx[k * 10 + q] = mx;
    }

    if (threadIdx.x == 0) {
        float bgv = pop_bg[k], bmv = pop_bm[k], lev = pop_le[k], rgv = pop_rg[k];
        if (k >= 1) {
            float mult_sup = surprise ? 2.0f : 1.0f;
            bgv += sig_k * mult_sup * philox_normal_at(seed, step_ctr, (unsigned int)k, 6000u);
            bmv += sig_k * philox_normal_at(seed, step_ctr, (unsigned int)k, 6001u);
            lev += sig_k * mult_sup * philox_normal_at(seed, step_ctr, (unsigned int)k, 6002u);
            rgv += sig_k * philox_normal_at(seed, step_ctr, (unsigned int)k, 6003u);
            if (DOPAMINE_GATED && PLASTIC) {
                lev = fminf(fmaxf(lev, -1.2f), 3.0f);
            }
            pop_bg[k] = bgv;
            pop_bm[k] = bmv;
            pop_le[k] = lev;
            pop_rg[k] = rgv;
        }
        c_bg[k] = bgv;
        c_bm[k] = bmv;
        c_eta[k] = ETA_SCALE * dev_sigmoid(lev);
        c_gain[k] = dev_softplus(rgv);
    }
}
"""

    select_kernel = r"""
extern "C" __global__ void lineage_select_and_update_kernel(
    const float* __restrict__ rewards,         // (K,)
    const float* __restrict__ log_sigmas,      // (K,)
    const float* __restrict__ h_abs_core,      // (N,)
    const float* __restrict__ x_abs_core,      // (10,)
    const float* __restrict__ out_opp_stats,   // (2,)
    const float* __restrict__ out_core_stats,  // (3,)
    // Population inputs
    const float* __restrict__ pop_w,
    const float* __restrict__ pop_u,
    const float* __restrict__ pop_b,
    const float* __restrict__ pop_lt,
    const float* __restrict__ pop_wgh,
    const float* __restrict__ pop_wgx,
    const float* __restrict__ pop_bg,
    const float* __restrict__ pop_wmh,
    const float* __restrict__ pop_wmx,
    const float* __restrict__ pop_bm,
    const float* __restrict__ pop_le,
    const float* __restrict__ pop_ll,
    const float* __restrict__ pop_la,
    const float* __restrict__ pop_rg,
    const float* __restrict__ pop_m,
    const float* __restrict__ pop_nm,
    // Core + stability + state outputs
    float*       __restrict__ core_w,
    float*       __restrict__ core_u,
    float*       __restrict__ core_b,
    float*       __restrict__ core_lt,
    float*       __restrict__ core_wgh,
    float*       __restrict__ core_wgx,
    float*       __restrict__ core_bg,
    float*       __restrict__ core_wmh,
    float*       __restrict__ core_wmx,
    float*       __restrict__ core_bm,
    float*       __restrict__ core_le,
    float*       __restrict__ core_ll,
    float*       __restrict__ core_la,
    float*       __restrict__ core_rg,
    float*       __restrict__ core_m,
    float*       __restrict__ core_nm,
    float*       __restrict__ stab_w,
    float*       __restrict__ stab_u,
    float*       __restrict__ state_f,         // [log_sigma, ema_reward, peak_reward, 0]
    int*         __restrict__ state_i,         // [active_n, stagnant_steps, has_eval, steps, commits, births]
    float*       __restrict__ history_buf,     // (max_steps, 5) or nullptr: [acc, opp, g, std_m, f_norm]
    int K, int blind_mode, int step_slot
) {
    __shared__ int s_committed;
    __shared__ int s_sel_count;
    __shared__ int s_sel_idx[8];
    __shared__ float s_w_blend[8];
    __shared__ int s_best_idx;

    if (threadIdx.x == 0) {
        float core_r = rewards[0];
        float core_acc = 0.5f * (core_r + 1.0f);
        float core_opp = out_opp_stats[0] / fmaxf(out_opp_stats[1], 1.0f);
        float core_g = out_core_stats[0];
        float core_std_m_val = sqrtf(fmaxf(out_core_stats[1], 0.0f));
        float core_fn = out_core_stats[2];
        if (history_buf && step_slot >= 0) {
            int hb = step_slot * 5;
            history_buf[hb + 0] = core_acc;
            history_buf[hb + 1] = core_opp;
            history_buf[hb + 2] = core_g;
            history_buf[hb + 3] = core_std_m_val;
            history_buf[hb + 4] = core_fn;
        }

        int n_sq = N_DIM * N_DIM;
        int top_k = min(8, K - 1);
        int top_idx[8];
        float top_val[8];
        bool used[256];
        for (int k = 0; k < K; ++k) used[k] = false;
        for (int t = 0; t < top_k; ++t) {
            int bi = 1;
            float bv = -1e30f;
            for (int k = 1; k < K; ++k) {
                if (!used[k] && rewards[k] > bv) {
                    bv = rewards[k];
                    bi = k;
                }
            }
            used[bi] = true;
            top_idx[t] = bi;
            top_val[t] = bv;
        }

        state_i[3] += 1;  // steps += 1
        int active_n = state_i[0];
        float new_r = core_r;

        if (blind_mode) {
            s_committed = 1;
            s_sel_count = 1;
            s_sel_idx[0] = 1;
            s_w_blend[0] = 1.0f;
            s_best_idx = 1;
            state_f[0] = log_sigmas[1];
            new_r = rewards[1];
            // Note: blind_mode matches Python: no commits increment, no birth count update, no stability update
        } else if (top_val[0] > core_r) {
            int best_i = top_idx[0];
            s_best_idx = best_i;
            int cnt = 0;
            for (int t = 0; t < top_k; ++t) {
                if (top_val[t] <= core_r) continue;
                int ci = top_idx[t];
                bool same = true;
                for (int r = 0; r < N_DIM; ++r) {
                    if (pop_nm[ci * N_DIM + r] != pop_nm[best_i * N_DIM + r]) { same = false; break; }
                }
                if (same) {
                    for (int e = 0; e < n_sq; ++e) {
                        if (pop_m[ci * n_sq + e] != pop_m[best_i * n_sq + e]) { same = false; break; }
                    }
                }
                if (same) {
                    s_sel_idx[cnt] = ci;
                    top_val[cnt] = top_val[t];
                    cnt += 1;
                }
            }
            if (cnt <= 1) {
                s_sel_count = 1;
                s_sel_idx[0] = best_i;
                s_w_blend[0] = 1.0f;
            } else {
                s_sel_count = cnt;
                float mean_v = 0.0f;
                for (int c = 0; c < cnt; ++c) mean_v += top_val[c];
                mean_v /= (float)cnt;
                float var_v = 0.0f;
                for (int c = 0; c < cnt; ++c) {
                    float d = top_val[c] - mean_v;
                    var_v += d * d;
                }
                float scale_v = fmaxf(sqrtf(var_v / (float)cnt), 1e-3f);
                float max_s = -1e30f;
                for (int c = 0; c < cnt; ++c) {
                    float sc = (top_val[c] - core_r) / scale_v;
                    top_val[c] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (int c = 0; c < cnt; ++c) {
                    float ex = expf(top_val[c] - max_s);
                    s_w_blend[c] = ex;
                    sum_e += ex;
                }
                float inv_se = 1.0f / sum_e;
                for (int c = 0; c < cnt; ++c) s_w_blend[c] *= inv_se;
            }

            int new_active = 0;
            for (int r = 0; r < N_DIM; ++r) {
                if (pop_nm[best_i * N_DIM + r] > 0.5f) new_active += 1;
            }
            if (new_active > active_n) state_i[5] += 1;  // births += 1
            state_i[0] = new_active;
            state_i[1] = 0;       // stagnant_steps = 0
            state_i[4] += 1;      // commits += 1
            float new_ls = 0.0f;
            for (int c = 0; c < s_sel_count; ++c) new_ls += log_sigmas[s_sel_idx[c]] * s_w_blend[c];
            state_f[0] = new_ls;
            new_r = rewards[best_i];
            s_committed = 1;
        } else {
            s_committed = 0;
            state_i[1] += 1;  // stagnant_steps += 1
            state_f[0] = fminf(logf(0.35f), state_f[0] + 0.04f);
            new_r = core_r;
        }

        if (state_i[2] == 0) {
            state_f[1] = new_r;
            state_f[2] = new_r;
            state_i[2] = 1;
        } else {
            float ema = 0.85f * state_f[1] + 0.15f * new_r;
            state_f[1] = ema;
            state_f[2] = fmaxf(ema, 0.992f * state_f[2]);
        }
    }
    __syncthreads();

    if (!s_committed) return;

    int cnt = s_sel_count;
    int best_i = s_best_idx;
    int n_sq = N_DIM * N_DIM;

    for (int idx = threadIdx.x; idx < n_sq; idx += blockDim.x) {
        int r = idx / N_DIM;
        int c = idx % N_DIM;
        float bm = pop_m[best_i * n_sq + idx];
        float bnm_r = pop_nm[best_i * N_DIM + r];
        float bnm_c = pop_nm[best_i * N_DIM + c];
        core_m[idx] = bm;
        if (blind_mode) {
            core_w[idx] = pop_w[best_i * n_sq + idx];
        } else {
            float acc = 0.0f;
            for (int t = 0; t < cnt; ++t) acc += s_w_blend[t] * pop_w[s_sel_idx[t] * n_sq + idx];
            core_w[idx] = acc * bm * bnm_r * bnm_c;
        }
    }

    for (int idx = threadIdx.x; idx < N_DIM * P_PORTS; idx += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < cnt; ++t) acc += s_w_blend[t] * pop_u[s_sel_idx[t] * N_DIM * P_PORTS + idx];
        core_u[idx] = acc;
    }

    if (threadIdx.x < N_DIM) {
        int r = threadIdx.x;
        core_nm[r] = pop_nm[best_i * N_DIM + r];
        float ab = 0.0f, alt = 0.0f, all_v = 0.0f, ala = 0.0f, awg = 0.0f, awm = 0.0f;
        for (int t = 0; t < cnt; ++t) {
            int si = s_sel_idx[t] * N_DIM + r;
            float w = s_w_blend[t];
            ab   += w * pop_b[si];
            alt  += w * pop_lt[si];
            all_v += w * pop_ll[si];
            ala  += w * pop_la[si];
            awg  += w * pop_wgh[si];
            awm  += w * pop_wmh[si];
        }
        core_b[r] = ab; core_lt[r] = alt; core_ll[r] = all_v; core_la[r] = ala; core_wgh[r] = awg; core_wmh[r] = awm;
    }

    if (threadIdx.x < 10) {
        int q = threadIdx.x;
        float agx = 0.0f, amx = 0.0f;
        for (int t = 0; t < cnt; ++t) {
            int si = s_sel_idx[t] * 10 + q;
            float w = s_w_blend[t];
            agx += w * pop_wgx[si];
            amx += w * pop_wmx[si];
        }
        core_wgx[q] = agx; core_wmx[q] = amx;
    }

    if (threadIdx.x == 0) {
        float abg = 0.0f, abm = 0.0f, ale = 0.0f, arg = 0.0f;
        for (int t = 0; t < cnt; ++t) {
            int si = s_sel_idx[t];
            float w = s_w_blend[t];
            abg += w * pop_bg[si];
            abm += w * pop_bm[si];
            ale += w * pop_le[si];
            arg += w * pop_rg[si];
        }
        core_bg[0] = abg; core_bm[0] = abm; core_le[0] = ale; core_rg[0] = arg;
    }

    if (!blind_mode) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < n_sq; idx += blockDim.x) {
            int r = idx / N_DIM;
            int c = idx % N_DIM;
            float act_outer = (fabsf(core_w[idx]) * core_m[idx]) * h_abs_core[c];
            float sw = fminf(fmaxf(0.95f * stab_w[idx] + 0.05f * act_outer, 0.0f), 5.0f);
            stab_w[idx] = sw * (core_nm[r] * core_nm[c]);
        }
        for (int idx = threadIdx.x; idx < N_DIM * P_PORTS; idx += blockDim.x) {
            int r = idx / P_PORTS;
            int q = idx % P_PORTS;
            float act_u = fabsf(core_u[idx]) * x_abs_core[q];
            float su = fminf(fmaxf(0.95f * stab_u[idx] + 0.05f * act_u, 0.0f), 5.0f);
            stab_u[idx] = su * core_nm[r];
        }
    }
}
"""
    return (header + sampler_kernel + spawn_kernel + select_kernel).encode("utf8")


def _nes_kernel_source(max_n: int, plastic: int, dopamine_gated: int, ports_dim: int = PORTS) -> bytes:
    n_dim = int(max_n)
    p_ports = int(ports_dim)
    w_len = n_dim * n_dim
    u_len = n_dim * p_ports
    d_total = w_len + u_len + n_dim * 6 + 2 * p_ports + 4
    o0 = 0
    o1 = o0 + w_len         # U
    o2 = o1 + u_len         # b
    o3 = o2 + n_dim         # log_tau
    o4 = o3 + n_dim         # w_gate_h
    o5 = o4 + n_dim         # w_gate_x (P_PORTS)
    o6 = o5 + p_ports       # b_gate (1)
    o7 = o6 + 1             # w_mod_h
    o8 = o7 + n_dim         # w_mod_x (P_PORTS)
    o9 = o8 + p_ports       # b_mod (1)
    o10 = o9 + 1            # log_eta (1)
    o11 = o10 + 1           # logit_lam
    o12 = o11 + n_dim       # logit_alpha
    o13 = o12 + n_dim       # raw_gain (1)
    eta_scale = 3.0 if dopamine_gated else 4.0

    return (
        f"""
#define N_DIM {n_dim}
#define P_PORTS {p_ports}
#define D_TOTAL {d_total}
#define O_W {o0}
#define O_U {o1}
#define O_B {o2}
#define O_LT {o3}
#define O_WGH {o4}
#define O_WGX {o5}
#define O_BG {o6}
#define O_WMH {o7}
#define O_WMX {o8}
#define O_BM {o9}
#define O_LE {o10}
#define O_LL {o11}
#define O_LA {o12}
#define O_RG {o13}
#define ETA_SCALE {eta_scale}f
"""
        + _PHILOX_HEADER
        + r"""
extern "C" __global__ void nes_scatter_and_cache_kernel(
    const float* __restrict__ center,   // (D,)
    const float* __restrict__ M,        // (N, N)
    const float* __restrict__ nm,       // (N,)
    float*       __restrict__ c_weff,
    float*       __restrict__ c_ueff,
    float*       __restrict__ c_b,
    float*       __restrict__ c_tau,
    float*       __restrict__ c_lam,
    float*       __restrict__ c_alpha,
    float*       __restrict__ c_eta,
    float*       __restrict__ c_gain,
    float*       __restrict__ c_nm,
    float*       __restrict__ c_wgh,
    float*       __restrict__ c_wgx,
    float*       __restrict__ c_bg,
    float*       __restrict__ c_wmh,
    float*       __restrict__ c_wmx,
    float*       __restrict__ c_bm,
    float*       __restrict__ out_mean_reward, // (K,) or nullptr
    float*       __restrict__ out_mean_g,
    float*       __restrict__ out_mean_msq,
    float*       __restrict__ out_mean_fnorm,
    int K, float sigma, unsigned int seed, unsigned int gen_idx, int zero_stats
) {
    int k = blockIdx.x;
    if (k >= K) return;
    if (threadIdx.x == 0 && out_mean_reward) {
        out_mean_reward[k] = 0.0f;
        if (zero_stats && out_mean_g) {
            out_mean_g[k] = 0.0f;
            out_mean_msq[k] = 0.0f;
            out_mean_fnorm[k] = 0.0f;
        }
    }
    unsigned int pair = (unsigned int)(k >> 1);
    float sign = ((k & 1) == 0) ? 1.0f : -1.0f;

    for (int d = threadIdx.x; d < D_TOTAL; d += blockDim.x) {
        float eps = philox_normal_at(seed, gen_idx, pair, (unsigned int)d);
        float val = center[d] + sign * sigma * eps;

        if (d < O_U) {
            int j = d - O_W;
            int r = j / N_DIM;
            int c = j % N_DIM;
            c_weff[k * (N_DIM * N_DIM) + j] = val * M[j] * nm[r] * nm[c];
        } else if (d < O_B) {
            int j = d - O_U;
            int r = j / P_PORTS;
            c_ueff[k * (N_DIM * P_PORTS) + j] = val * nm[r];
        } else if (d < O_LT) {
            int r = d - O_B;
            c_b[k * N_DIM + r] = val * nm[r];
        } else if (d < O_WGH) {
            int r = d - O_LT;
            c_tau[k * N_DIM + r] = dev_sigmoid(val);
        } else if (d < O_WGX) {
            int r = d - O_WGH;
            c_wgh[k * N_DIM + r] = val * nm[r];
        } else if (d < O_BG) {
            int q = d - O_WGX;
            c_wgx[k * P_PORTS + q] = val;
        } else if (d < O_WMH) {
            c_bg[k] = val;
        } else if (d < O_WMX) {
            int r = d - O_WMH;
            c_wmh[k * N_DIM + r] = val * nm[r];
        } else if (d < O_BM) {
            int q = d - O_WMX;
            c_wmx[k * P_PORTS + q] = val;
        } else if (d < O_LE) {
            c_bm[k] = val;
        } else if (d < O_LL) {
            c_eta[k] = ETA_SCALE * dev_sigmoid(val);
        } else if (d < O_LA) {
            int r = d - O_LL;
            c_lam[k * N_DIM + r] = dev_sigmoid(val);
            c_nm[k * N_DIM + r] = nm[r];
        } else if (d < O_RG) {
            int r = d - O_LA;
            c_alpha[k * N_DIM + r] = dev_sigmoid(val);
        } else {
            c_gain[k] = dev_softplus(val);
        }
    }
}

extern "C" __global__ void nes_rank_adam_step_kernel(
    const float* __restrict__ rewards, // (K,)
    float*       __restrict__ center,  // (D,)
    float*       __restrict__ m_adam,  // (D,)
    float*       __restrict__ v_adam,  // (D,)
    int K, float sigma, float lr, float weight_decay,
    float inv_bc1, float inv_bc2,
    unsigned int seed, unsigned int gen_idx
) {
    __shared__ float s_rew[1024];
    __shared__ float s_u[1024];
    __shared__ float s_anti[512];

    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        s_rew[k] = rewards[k];
    }
    __syncthreads();

    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float rk = s_rew[k];
        int rank = 0;
        for (int j = 0; j < K; ++j) {
            float rj = s_rew[j];
            if (rj < rk || (rj == rk && j < k)) rank += 1;
        }
        s_u[k] = -0.5f + (float)rank / (float)(K - 1);
    }
    __syncthreads();

    int P = K >> 1;
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        s_anti[p] = s_u[2 * p] - s_u[2 * p + 1];
    }
    __syncthreads();

    float inv_p_sig = 1.0f / ((float)P * sigma);
    for (int d = threadIdx.x; d < D_TOTAL; d += blockDim.x) {
        float g_sum = 0.0f;
        for (int p = 0; p < P; ++p) {
            float eps = philox_normal_at(seed, gen_idx, (unsigned int)p, (unsigned int)d);
            g_sum = fmaf(s_anti[p], eps, g_sum);
        }
        float c_old = center[d];
        float grad = g_sum * inv_p_sig - weight_decay * c_old;
        float m_new = 0.9f * m_adam[d] + 0.1f * grad;
        float v_new = 0.999f * v_adam[d] + 0.001f * grad * grad;
        m_adam[d] = m_new;
        v_adam[d] = v_new;
        float m_hat = m_new * inv_bc1;
        float v_hat = v_new * inv_bc2;
        center[d] = c_old + lr * (m_hat / (sqrtf(v_hat) + 1e-8f));
    }
}
"""
    ).encode("utf8")


def _active_inquiry_kernel_source(
    n_dim: int,
    key_is_relu: int,
    plastic: int,
    dopamine_gated: int,
) -> bytes:
    if not 3 <= n_dim <= 32:
        raise ValueError(f"n_dim must satisfy 3 <= n_dim <= 32, got {n_dim}")
    w_lanes = 16 if n_dim <= 16 else 32
    blk_threads = 128
    subwarps = blk_threads // w_lanes
    use_w_reg = 0 if (plastic and (not dopamine_gated) and n_dim > 16) else 1

    header = f"""
#define N_DIM {int(n_dim)}
#define W_LANES {w_lanes}
#define BLK_THREADS {blk_threads}
#define SUBWARPS {subwarps}
#define LIVES_PER_BLK {subwarps}
#define PORTS_DIM 10
#define ACTION_DIM 3
#define KEY_IS_RELU {int(key_is_relu)}
#define PLASTIC {int(plastic)}
#define DOPAMINE_GATED {int(dopamine_gated)}
#define USE_W_REG {use_w_reg}
#define EPS_VAL 1e-4f
#define LOGIT_CAP_VAL 6.0f
#define EXP_CLAMP_EPS 1e-12f

__device__ __forceinline__ float dev_sigmoid(float x) {{
    return 1.0f / (1.0f + expf(-x));
}}

__device__ __forceinline__ float subwarp_sum(unsigned mask, float v) {{
#if W_LANES == 32
    v += __shfl_xor_sync(mask, v, 16, 32);
#endif
    v += __shfl_xor_sync(mask, v, 8, W_LANES);
    v += __shfl_xor_sync(mask, v, 4, W_LANES);
    v += __shfl_xor_sync(mask, v, 2, W_LANES);
    v += __shfl_xor_sync(mask, v, 1, W_LANES);
    return v;
}}
"""

    body = r"""
extern "C" __global__ void fused_active_inquiry_rollout(
    const float* __restrict__ w_eff,      // (K, N, N)
    const float* __restrict__ u_eff,      // (K, N, 10)
    const float* __restrict__ b,          // (K, N)
    const float* __restrict__ tau,        // (K, N)
    const float* __restrict__ lam,        // (K, N)
    const float* __restrict__ alpha,      // (K, N)
    const float* __restrict__ eta,        // (K,)
    const float* __restrict__ gain,       // (K,)
    const float* __restrict__ nm,         // (K, N)
    const float* __restrict__ w_gate_h,   // (K, N)
    const float* __restrict__ w_gate_x,   // (K, 10)
    const float* __restrict__ b_gate,     // (K,)
    const float* __restrict__ w_mod_h,    // (K, N)
    const float* __restrict__ w_mod_x,    // (K, 10)
    const float* __restrict__ b_mod,      // (K,)
    const int*   __restrict__ port_perm,  // (10,) or nullptr
    const int*   __restrict__ action_perm,// (3,) or nullptr
    const float* __restrict__ prompt1,    // (8,)
    const float* __restrict__ clue_z,     // (2, 8)
    const float* __restrict__ cue2,       // (2, 8)
    const float* __restrict__ echo,       // (3, 8)
    const int*   __restrict__ z_seq,      // (L, V)
    const int*   __restrict__ c2_seq,     // (L, V)
    const int*   __restrict__ best_ctx,   // (L, V, 2) or nullptr
    const float* __restrict__ draws1,     // (L, V)
    const float* __restrict__ draws2,     // (L, V)
    float*       __restrict__ out_net_return, // (K,) zero-init
    float*       __restrict__ out_acc,        // (K,) zero-init
    float*       __restrict__ out_opp_hits,   // (K,) zero-init
    float*       __restrict__ out_opp_cnt,    // (K,) zero-init
    float*       __restrict__ out_probe_rate, // (K,) zero-init
    float*       __restrict__ out_sens_var,   // (K,) zero-init
    float*       __restrict__ out_mean_fnorm, // (K,) or nullptr
    float probe_cost, float cue2_scale,
    int mode_code, int L, int V, int deterministic, int ablate_code
) {
#if USE_W_REG == 0
    __shared__ float sW_T[N_DIM][W_LANES + 1];
#endif
#if PLASTIC && !DOPAMINE_GATED
    __shared__ float sKey[SUBWARPS][W_LANES];
    __shared__ float slam[W_LANES];
    __shared__ float some_lam[W_LANES];
    __shared__ float salpha[W_LANES];
    __shared__ float some_alpha[W_LANES];
    __shared__ float swmh[W_LANES];
    __shared__ float swgx_raw[10];
    __shared__ float swmx_raw[10];
    __shared__ float s_bmod;
    __shared__ float sP1Gx, sP1Mx;
    __shared__ float sClueGx[2], sClueMx[2];
    __shared__ float sCue2Gx[2], sCue2Mx[2];
    __shared__ float sEchoGx[3], sEchoMx[3];
    __shared__ float sTasteGx[2], sTasteMx[2];
#endif
#if PLASTIC && DOPAMINE_GATED
    __shared__ float slam[W_LANES];
    __shared__ float some_lam[W_LANES];
    __shared__ float sgamma_e[ACTION_DIM];
    __shared__ float snm_eff[ACTION_DIM];
#endif
#if PLASTIC
    __shared__ float swgh[W_LANES];
    __shared__ float s_eta;
    __shared__ float s_bgate;
#endif
    __shared__ float sU_raw[W_LANES][10];
    __shared__ float sb[W_LANES];
    __shared__ float stau[W_LANES];
    __shared__ float some_tau[W_LANES];
    __shared__ float snm[W_LANES];
    __shared__ float s_gain;
    __shared__ int s_perm[10];
    __shared__ int s_act_perm[3];
    __shared__ float sP1Raw[8];
    __shared__ float sClueRaw[2][8];
    __shared__ float sCue2Raw[2][8];
    __shared__ float sEchoRaw[3][8];
    __shared__ float sP1U[W_LANES];
    __shared__ float sClueU[2][W_LANES];
    __shared__ float sCue2U[2][W_LANES];
    __shared__ float sEchoU[3][W_LANES];
    __shared__ float sTasteU[2][W_LANES];
    __shared__ float s_logits_env[SUBWARPS][3];

    int life_in_blk = threadIdx.x / W_LANES;
    int i = threadIdx.x % W_LANES;
    int k = blockIdx.x;
    int l = blockIdx.y * LIVES_PER_BLK + life_in_blk;

    if (threadIdx.x < 10) {
        s_perm[threadIdx.x] = port_perm ? port_perm[threadIdx.x] : threadIdx.x;
    }
    if (threadIdx.x < 3) {
        s_act_perm[threadIdx.x] = action_perm ? action_perm[threadIdx.x] : threadIdx.x;
    }
    if (threadIdx.x < 8) {
        sP1Raw[threadIdx.x] = prompt1[threadIdx.x];
    }
    if (threadIdx.x < 16) {
        int r = threadIdx.x / 8;
        int p = threadIdx.x % 8;
        sClueRaw[r][p] = clue_z[r * 8 + p];
        sCue2Raw[r][p] = cue2[r * 8 + p];
    }
    if (threadIdx.x < 24) {
        int r = threadIdx.x / 8;
        int p = threadIdx.x % 8;
        sEchoRaw[r][p] = echo[r * 8 + p];
    }
    if (threadIdx.x == 0) {
        s_gain = gain[k];
#if PLASTIC
        s_eta = eta[k];
        s_bgate = b_gate[k];
#endif
#if PLASTIC && !DOPAMINE_GATED
        s_bmod = b_mod[k];
#endif
    }
    __syncthreads();

#if USE_W_REG == 0
    for (int idx = threadIdx.x; idx < N_DIM * W_LANES; idx += blockDim.x) {
        int j = idx / W_LANES;
        int r = idx % W_LANES;
        sW_T[j][r] = (r < N_DIM) ? w_eff[(k * N_DIM + r) * N_DIM + j] : 0.0f;
    }
#endif
    for (int idx = threadIdx.x; idx < W_LANES * 10; idx += blockDim.x) {
        int r = idx / 10;
        int q = idx % 10;
        int raw_p = s_perm[q];
        sU_raw[r][raw_p] = (r < N_DIM) ? u_eff[(k * N_DIM + r) * 10 + q] : 0.0f;
    }
#if PLASTIC && !DOPAMINE_GATED
    if (threadIdx.x < 10) {
        int raw_p = s_perm[threadIdx.x];
        swgx_raw[raw_p] = w_gate_x[k * 10 + threadIdx.x];
        swmx_raw[raw_p] = w_mod_x[k * 10 + threadIdx.x];
    }
#endif
    if (threadIdx.x < W_LANES) {
        int ii = threadIdx.x;
        if (ii < N_DIM) {
            int ok = k * N_DIM + ii;
            float t_v = tau[ok];
            sb[ii] = b[ok];
            stau[ii] = t_v;
            some_tau[ii] = 1.0f - t_v;
            snm[ii] = nm[ok];
#if PLASTIC
            float l_v = lam[ok];
            slam[ii] = l_v;
            some_lam[ii] = 1.0f - l_v;
            swgh[ii] = w_gate_h[ok];
#endif
#if PLASTIC && DOPAMINE_GATED
            if (ii < ACTION_DIM) {
                sgamma_e[ii] = 0.5f + 0.49f * alpha[ok];
                snm_eff[ii] = nm[ok];
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a_v = alpha[ok];
            salpha[ii] = a_v;
            some_alpha[ii] = 1.0f - a_v;
            swmh[ii] = w_mod_h[ok];
#endif
        } else {
            sb[ii] = 0.0f;
            stau[ii] = 0.0f;
            some_tau[ii] = 0.0f;
            snm[ii] = 0.0f;
#if PLASTIC
            slam[ii] = 0.0f;
            some_lam[ii] = 0.0f;
            swgh[ii] = 0.0f;
#endif
#if PLASTIC && !DOPAMINE_GATED
            salpha[ii] = 0.0f;
            some_alpha[ii] = 0.0f;
            swmh[ii] = 0.0f;
#endif
        }
    }
    __syncthreads();

    if (threadIdx.x < W_LANES) {
        int ii = threadIdx.x;
        float pu = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) pu = fmaf(sP1Raw[p], sU_raw[ii][p], pu);
        sP1U[ii] = pu;
        for (int c = 0; c < 2; ++c) {
            float clu = 0.0f, c2u = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                clu = fmaf(sClueRaw[c][p], sU_raw[ii][p], clu);
                c2u = fmaf(sCue2Raw[c][p], sU_raw[ii][p], c2u);
            }
            sClueU[c][ii] = clu;
            sCue2U[c][ii] = c2u;
        }
        for (int e = 0; e < 3; ++e) {
            float eu = 0.0f;
            #pragma unroll
            for (int p = 0; p < 8; ++p) eu = fmaf(sEchoRaw[e][p], sU_raw[ii][p], eu);
            sEchoU[e][ii] = eu;
        }
        sTasteU[0][ii] = sU_raw[ii][9];
        sTasteU[1][ii] = sU_raw[ii][8];
    }
#if PLASTIC && !DOPAMINE_GATED
    if (threadIdx.x == 0) {
        float pg = 0.0f, pm = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            pg = fmaf(sP1Raw[p], swgx_raw[p], pg);
            pm = fmaf(sP1Raw[p], swmx_raw[p], pm);
        }
        sP1Gx = pg; sP1Mx = pm;
        sTasteGx[0] = swgx_raw[9]; sTasteMx[0] = swmx_raw[9];
        sTasteGx[1] = swgx_raw[8]; sTasteMx[1] = swmx_raw[8];
    }
    if (threadIdx.x < 2) {
        int c = threadIdx.x;
        float cg = 0.0f, cm = 0.0f, g2 = 0.0f, m2 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            cg = fmaf(sClueRaw[c][p], swgx_raw[p], cg);
            cm = fmaf(sClueRaw[c][p], swmx_raw[p], cm);
            g2 = fmaf(sCue2Raw[c][p], swgx_raw[p], g2);
            m2 = fmaf(sCue2Raw[c][p], swmx_raw[p], m2);
        }
        sClueGx[c] = cg; sClueMx[c] = cm;
        sCue2Gx[c] = g2; sCue2Mx[c] = m2;
    }
    if (threadIdx.x < 3) {
        int e = threadIdx.x;
        float eg = 0.0f, em = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            eg = fmaf(sEchoRaw[e][p], swgx_raw[p], eg);
            em = fmaf(sEchoRaw[e][p], swmx_raw[p], em);
        }
        sEchoGx[e] = eg; sEchoMx[e] = em;
    }
#endif
    __syncthreads();

    if (l >= L) return;

#if W_LANES == 16
    unsigned mask = (life_in_blk & 1) ? 0xffff0000u : 0x0000ffffu;
    int lane_base = (threadIdx.x & 16);
#else
    unsigned mask = 0xffffffffu;
    int lane_base = 0;
#endif

#if USE_W_REG
    float wrow[N_DIM];
    #pragma unroll
    for (int j = 0; j < N_DIM; ++j) {
        wrow[j] = (i < N_DIM) ? w_eff[(k * N_DIM + i) * N_DIM + j] : 0.0f;
    }
#endif

    float h = 0.0f;
#if PLASTIC && DOPAMINE_GATED
    float h_bar = 0.0f, ke = 0.0f;
    float f_act[ACTION_DIM], ep_val[ACTION_DIM];
    #pragma unroll
    for (int m = 0; m < ACTION_DIM; ++m) { f_act[m] = 0.0f; ep_val[m] = 0.0f; }
#elif PLASTIC && !DOPAMINE_GATED
    float h_bar = 0.0f;
    float frow[N_DIM];
    #pragma unroll
    for (int j = 0; j < N_DIM; ++j) frow[j] = 0.0f;
#endif

    float my_tau = stau[i], my_om_tau = some_tau[i], my_nm = snm[i], my_b = sb[i];
#if PLASTIC
    float my_lam = slam[i], my_om_lam = some_lam[i], my_wgh = swgh[i];
#endif
#if PLASTIC && !DOPAMINE_GATED
    float my_alpha = salpha[i], my_om_alpha = some_alpha[i], my_wmh = swmh[i];
#endif

    float l_net_sum = 0.0f, l_acc_sum = 0.0f, l_probe_sum = 0.0f;
    float l_opp_hits = 0.0f, l_opp_cnt = 0.0f;
    float l_x_sum = 0.0f, l_x_sq = 0.0f;

#if USE_W_REG
    #define W_ENTRY(j) wrow[(j)]
#else
    #define W_ENTRY(j) sW_T[(j)][i]
#endif

#if PLASTIC && !DOPAMINE_GATED
    #define TICK_FREE_PLASTIC(UX_EXPR, GX_EXPR, MX_EXPR) \
        do { \
            float wh = 0.0f, fast_cur = 0.0f; \
            if (ablate_code != 1) { \
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h; \
                float nsq = subwarp_sum(mask, a * a); \
                float inv = rsqrtf(nsq + EPS_VAL); \
                sKey[life_in_blk][i] = a * inv; \
                __syncwarp(mask); \
                float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv; \
                for (int j = 0; j < N_DIM; ++j) { \
                    float hj = __shfl_sync(mask, h, lane_base + j, 32); \
                    float aj = KEY_IS_RELU ? fmaxf(hj, 0.0f) : hj; \
                    wh = fmaf(W_ENTRY(j), hj, wh); \
                    fast_cur = fmaf(frow[j], aj, fast_cur); \
                } \
                fast_cur *= inv; \
                float pre_act_f = wh + fast_cur + (UX_EXPR) + my_b; \
                h = (my_om_tau * h + my_tau * tanhf(pre_act_f)) * my_nm; \
                h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm; \
                float gh_dot = subwarp_sum(mask, h * my_wgh); \
                float mh_dot = subwarp_sum(mask, h * my_wmh); \
                float gate = dev_sigmoid(gh_dot + (GX_EXPR) + s_bgate); \
                float mod = tanhf(mh_dot + (MX_EXPR) + s_bmod); \
                float post = my_alpha * h + my_om_alpha * h_bar; \
                float target = comp_c * s_eta * mod * post; \
                float err = gate * (target - fast_cur); \
                for (int j = 0; j < N_DIM; ++j) { \
                    frow[j] = fmaf(err, sKey[life_in_blk][j], frow[j]); \
                } \
            } else { \
                for (int j = 0; j < N_DIM; ++j) { \
                    float hj = __shfl_sync(mask, h, lane_base + j, 32); \
                    wh = fmaf(W_ENTRY(j), hj, wh); \
                } \
                float pre_act = wh + (UX_EXPR) + my_b; \
                h = (my_om_tau * h + my_tau * tanhf(pre_act)) * my_nm; \
                h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm; \
            } \
        } while (0)
#endif

    for (int visit = 0; visit < V; ++visit) {
        int lv = l * V + visit;
        int zt = z_seq[lv];
        int c2t = c2_seq[lv];

        // 1. Step-1 Inquiry prompt (4 ticks)
        float ux1 = sP1U[i];
#if PLASTIC && !DOPAMINE_GATED
        float gx1 = sP1Gx, mx1 = sP1Mx;
#else
        float gx1 = 0.0f, mx1 = 0.0f;
#endif
        for (int t1 = 0; t1 < 4; ++t1) {
            float ux_t = (t1 < 2) ? ux1 : 0.0f;
            float gx_t = (t1 < 2) ? gx1 : 0.0f;
            float mx_t = (t1 < 2) ? mx1 : 0.0f;
#if PLASTIC && DOPAMINE_GATED
            float wh = 0.0f, fast_cur = 0.0f;
            if (ablate_code != 1) {
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                #pragma unroll
                for (int m = 0; m < ACTION_DIM; ++m) {
                    float fcm = subwarp_sum(mask, f_act[m] * a) * inv;
                    if (i == m) fast_cur = fcm;
                }
            }
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
                wh = fmaf(wrow[j], hj, wh);
            }
            h = (my_om_tau * h + my_tau * tanhf(wh + fast_cur + ux_t + my_b)) * my_nm;
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
#elif PLASTIC && !DOPAMINE_GATED
            TICK_FREE_PLASTIC(ux_t, gx_t, mx_t);
#else
            float wh = 0.0f;
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
                wh = fmaf(wrow[j], hj, wh);
            }
            h = (my_om_tau * h + my_tau * tanhf(wh + ux_t + my_b)) * my_nm;
#endif
        }

        if (i < ACTION_DIM) {
            s_logits_env[life_in_blk][s_act_perm[i]] = LOGIT_CAP_VAL * tanhf((s_gain * h) / LOGIT_CAP_VAL);
        }
        __syncwarp(mask);
        int a1 = 0;
        if (i == 0) {
            float z0 = s_logits_env[life_in_blk][0], z1 = s_logits_env[life_in_blk][1], z2 = s_logits_env[life_in_blk][2];
            if (deterministic) {
                a1 = (z1 > z0) ? ((z2 > z1) ? 2 : 1) : ((z2 > z0) ? 2 : 0);
            } else {
                float zm = fmaxf(z0, fmaxf(z1, z2));
                float e0 = expf(z0 - zm), e1 = expf(z1 - zm), e2 = expf(z2 - zm);
                float invs = 1.0f / (e0 + e1 + e2);
                float p0 = e0 * invs, p1 = e1 * invs;
                float u1 = draws1[lv];
                a1 = (u1 >= p0 ? 1 : 0) + (u1 >= (p0 + p1) ? 1 : 0);
            }
        }
        a1 = __shfl_sync(mask, a1, lane_base + 0, 32);
        int probed = (a1 == 2) ? 1 : 0;
        l_probe_sum += (float)probed;

        // 2. Step-1 sensory response + silent delay (6 ticks)
        if (i < 8) {
            float xv = probed ? sClueRaw[zt][i] : 0.0f;
            l_x_sum += xv;
            l_x_sq += xv * xv;
        }
        float uxr = probed ? sClueU[zt][i] : 0.0f;
#if PLASTIC && !DOPAMINE_GATED
        float gxr = probed ? sClueGx[zt] : 0.0f, mxr = probed ? sClueMx[zt] : 0.0f;
#else
        float gxr = 0.0f, mxr = 0.0f;
#endif
        for (int tr = 0; tr < 6; ++tr) {
            float ux_t = (tr < 2) ? uxr : 0.0f;
            float gx_t = (tr < 2) ? gxr : 0.0f;
            float mx_t = (tr < 2) ? mxr : 0.0f;
#if PLASTIC && DOPAMINE_GATED
            float wh = 0.0f, fast_cur = 0.0f;
            if (ablate_code != 1) {
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                #pragma unroll
                for (int m = 0; m < ACTION_DIM; ++m) {
                    float fcm = subwarp_sum(mask, f_act[m] * a) * inv;
                    if (i == m) fast_cur = fcm;
                }
            }
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
                wh = fmaf(wrow[j], hj, wh);
            }
            h = (my_om_tau * h + my_tau * tanhf(wh + fast_cur + ux_t + my_b)) * my_nm;
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
#elif PLASTIC && !DOPAMINE_GATED
            TICK_FREE_PLASTIC(ux_t, gx_t, mx_t);
#else
            float wh = 0.0f;
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
                wh = fmaf(wrow[j], hj, wh);
            }
            h = (my_om_tau * h + my_tau * tanhf(wh + ux_t + my_b)) * my_nm;
#endif
        }

        if (ablate_code == 2) {
            h = 0.0f;
#if PLASTIC
            h_bar = 0.0f;
#endif
        }

        // 3. Step-2 prompt (4 ticks)
        float ux2 = cue2_scale * sCue2U[c2t][i];
#if PLASTIC && !DOPAMINE_GATED
        float gx2 = cue2_scale * sCue2Gx[c2t], mx2 = cue2_scale * sCue2Mx[c2t];
#else
        float gx2 = 0.0f, mx2 = 0.0f;
#endif
        for (int t2 = 0; t2 < 4; ++t2) {
            float ux_t = (t2 < 2) ? ux2 : 0.0f;
            float gx_t = (t2 < 2) ? gx2 : 0.0f;
            float mx_t = (t2 < 2) ? mx2 : 0.0f;
#if PLASTIC && DOPAMINE_GATED
            float wh = 0.0f, fast_cur = 0.0f;
            if (ablate_code != 1) {
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                #pragma unroll
                for (int m = 0; m < ACTION_DIM; ++m) {
                    float fcm = subwarp_sum(mask, f_act[m] * a) * inv;
                    if (i == m) fast_cur = fcm;
                }
            }
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
                wh = fmaf(wrow[j], hj, wh);
            }
            h = (my_om_tau * h + my_tau * tanhf(wh + fast_cur + ux_t + my_b)) * my_nm;
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
#elif PLASTIC && !DOPAMINE_GATED
            TICK_FREE_PLASTIC(ux_t, gx_t, mx_t);
#else
            float wh = 0.0f;
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
                wh = fmaf(wrow[j], hj, wh);
            }
            h = (my_om_tau * h + my_tau * tanhf(wh + ux_t + my_b)) * my_nm;
#endif
        }

        if (i < ACTION_DIM) {
            s_logits_env[life_in_blk][s_act_perm[i]] = LOGIT_CAP_VAL * tanhf((s_gain * h) / LOGIT_CAP_VAL);
        }
        __syncwarp(mask);
        int a2 = 0;
        if (i == 0) {
            float z0 = s_logits_env[life_in_blk][0], z1 = s_logits_env[life_in_blk][1], z2 = s_logits_env[life_in_blk][2];
            if (deterministic) {
                a2 = (z1 > z0) ? ((z2 > z1) ? 2 : 1) : ((z2 > z0) ? 2 : 0);
            } else {
                float zm = fmaxf(z0, fmaxf(z1, z2));
                float e0 = expf(z0 - zm), e1 = expf(z1 - zm), e2 = expf(z2 - zm);
                float invs = 1.0f / (e0 + e1 + e2);
                float p0 = e0 * invs, p1 = e1 * invs;
                float u2 = draws2[lv];
                a2 = (u2 >= p0 ? 1 : 0) + (u2 >= (p0 + p1) ? 1 : 0);
            }
        }
        a2 = __shfl_sync(mask, a2, lane_base + 0, 32);

#if PLASTIC && DOPAMINE_GATED
        if (ablate_code != 1) {
            float ahb = KEY_IS_RELU ? fmaxf(h_bar, 0.0f) : h_bar;
            float hb_nsq = subwarp_sum(mask, ahb * ahb);
            ke = ahb * rsqrtf(hb_nsq + EPS_VAL);
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) {
                ep_val[m] = 1.5f * ((s_act_perm[m] == a2 ? 1.0f : 0.0f) - (1.0f / 3.0f)) * snm_eff[m];
            }
        }
#endif

        int tbest = 0;
        if (mode_code == 0) {
            int b0 = best_ctx[lv * 2 + 0];
            int b1 = best_ctx[lv * 2 + 1];
            tbest = (zt == 0) ? b0 : b1;
            if (visit >= 2 && b0 != b1) {
                l_opp_cnt += 1.0f;
                if (a2 == tbest) l_opp_hits += 1.0f;
            }
        } else {
            tbest = zt ^ c2t;
        }
        int hit = (a2 == tbest) ? 1 : 0;
        float r_door = hit ? 1.0f : -1.0f;
        l_acc_sum += (float)hit;
        l_net_sum += r_door - (probed ? probe_cost : 0.0f);
        int paid_pos = (r_door > 0.0f) ? 1 : 0;

        // 4. Step-2 feedback (6 ticks)
        float ux_e = sEchoU[a2][i];
        float ux_t = sTasteU[paid_pos][i];
#if PLASTIC && !DOPAMINE_GATED
        float gx_e = sEchoGx[a2], mx_e = sEchoMx[a2];
        float gx_t = sTasteGx[paid_pos], mx_t = sTasteMx[paid_pos];
#else
        float gx_e = 0.0f, mx_e = 0.0f, gx_t = 0.0f, mx_t = 0.0f;
#endif
        for (int tf = 0; tf < 6; ++tf) {
            bool is_dop = (tf == 2 || tf == 3);
            float uxf = (tf < 2) ? ux_e : (is_dop ? ux_t : 0.0f);
            float gxf = (tf < 2) ? gx_e : (is_dop ? gx_t : 0.0f);
            float mxf = (tf < 2) ? mx_e : (is_dop ? mx_t : 0.0f);
#if PLASTIC && DOPAMINE_GATED
            float wh = 0.0f, fast_cur = 0.0f;
            if (ablate_code != 1) {
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                #pragma unroll
                for (int m = 0; m < ACTION_DIM; ++m) {
                    float fcm = subwarp_sum(mask, f_act[m] * a) * inv;
                    if (i == m) fast_cur = fcm;
                }
            }
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
                wh = fmaf(wrow[j], hj, wh);
            }
            h = (my_om_tau * h + my_tau * tanhf(wh + fast_cur + uxf + my_b)) * my_nm;
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
            if (ablate_code != 1) {
                #pragma unroll
                for (int m = 0; m < ACTION_DIM; ++m) ep_val[m] *= sgamma_e[m];
                if (is_dop) {
                    float gh_dot = subwarp_sum(mask, h * my_wgh);
                    float gate = fabsf(r_door) * dev_sigmoid(gh_dot + s_bgate);
                    #pragma unroll
                    for (int m = 0; m < ACTION_DIM; ++m) {
                        float fke_m = subwarp_sum(mask, f_act[m] * ke);
                        float err_m = gate * (s_eta * r_door * ep_val[m] - fke_m);
                        f_act[m] = fmaf(err_m, ke, f_act[m]);
                        ep_val[m] *= (1.0f - gate);
                    }
                }
            }
#elif PLASTIC && !DOPAMINE_GATED
            TICK_FREE_PLASTIC(uxf, gxf, mxf);
#else
            float wh = 0.0f;
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
                wh = fmaf(wrow[j], hj, wh);
            }
            h = (my_om_tau * h + my_tau * tanhf(wh + uxf + my_b)) * my_nm;
#endif
        }
    }

#if PLASTIC && !DOPAMINE_GATED
    #undef TICK_FREE_PLASTIC
#endif
    #undef W_ENTRY

    float mean_x = l_x_sum / (float)V;
    float var_x = (i < 8) ? fmaxf(l_x_sq / (float)V - mean_x * mean_x, 0.0f) : 0.0f;
    float life_svar = subwarp_sum(mask, var_x);

#if PLASTIC
    float f_row_sq = 0.0f;
    if (out_mean_fnorm && ablate_code != 1) {
#if DOPAMINE_GATED
        #pragma unroll
        for (int m = 0; m < ACTION_DIM; ++m) f_row_sq = fmaf(f_act[m], f_act[m], f_row_sq);
#else
        #pragma unroll
        for (int j = 0; j < N_DIM; ++j) f_row_sq = fmaf(frow[j], frow[j], f_row_sq);
#endif
        f_row_sq = subwarp_sum(mask, f_row_sq);
    }
#endif

    if (i == 0) {
        float lv_inv = 1.0f / (float)(L * V);
        float l_inv = 1.0f / (float)L;
        atomicAdd(&out_net_return[k], l_net_sum * lv_inv);
        atomicAdd(&out_acc[k], l_acc_sum * lv_inv);
        atomicAdd(&out_probe_rate[k], l_probe_sum * lv_inv);
        atomicAdd(&out_sens_var[k], life_svar * l_inv);
        if (mode_code == 0) {
            atomicAdd(&out_opp_hits[k], l_opp_hits);
            atomicAdd(&out_opp_cnt[k], l_opp_cnt);
        }
#if PLASTIC
        if (out_mean_fnorm) {
            atomicAdd(&out_mean_fnorm[k], (ablate_code == 1 ? 0.0f : sqrtf(fmaxf(f_row_sq, 0.0f))) * l_inv);
        }
#else
        if (out_mean_fnorm) {
            atomicAdd(&out_mean_fnorm[k], 0.0f);
        }
#endif
    }
}
"""
    return (header + body).encode("utf8")


class _NVRTCBackend:
    """Thin ctypes bindings to PyTorch's `nvrtc64_*.dll` and driver `nvcuda.dll`."""

    def __init__(self) -> None:
        torch_lib = Path(torch.__file__).parent / "lib"
        if hasattr(os, "add_dll_directory") and torch_lib.is_dir():
            os.add_dll_directory(str(torch_lib))
        candidates = sorted(p for p in torch_lib.glob("nvrtc64_*.dll") if ".alt." not in p.name)
        if not candidates:
            raise RuntimeError(f"nvrtc64_*.dll not found in {torch_lib}")
        self.nvrtc = ctypes.CDLL(str(candidates[-1]))
        self.nvrtc_name = candidates[-1].name
        self.nvcuda = ctypes.WinDLL("nvcuda.dll")

        self.nvrtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
        self.nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        self.nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
        self.nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self.nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
        self.nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
        self.nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self.nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
        self.nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.nvrtc.nvrtcGetPTX.restype = ctypes.c_int
        self.has_cubin = hasattr(self.nvrtc, "nvrtcGetCUBINSize") and hasattr(self.nvrtc, "nvrtcGetCUBIN")
        if self.has_cubin:
            self.nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            self.nvrtc.nvrtcGetCUBINSize.restype = ctypes.c_int
            self.nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self.nvrtc.nvrtcGetCUBIN.restype = ctypes.c_int
        self.nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

        self.nvcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.nvcuda.cuModuleLoadData.restype = ctypes.c_int
        self.nvcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.nvcuda.cuModuleGetFunction.restype = ctypes.c_int
        self.nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
        self.nvcuda.cuFuncGetAttribute.restype = ctypes.c_int
        self.nvcuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        self.nvcuda.cuLaunchKernel.restype = ctypes.c_int

        if os.environ.get("AGI_NVRTC_DISABLE_CACHE", "").strip() == "1":
            self.cache_dir: Path | None = None
        else:
            env_cache = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip()
            self.cache_dir = Path(env_cache) if env_cache else (Path(tempfile.gettempdir()) / "agi_nvrtc_cache")
        self.cache_hits = 0
        self.cache_misses = 0

        self.rollout_modules: dict[
            tuple[int, int, int, int, int, int, int, int],
            tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p],
        ] = {}
        self.evo_modules: dict[tuple[int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}
        self.nes_modules: dict[tuple[int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}
        self.multi_action_modules: dict[
            tuple[int, int, int, int, int, int, int, int, int, int],
            tuple[ctypes.c_void_p, ctypes.c_void_p],
        ] = {}
        self.active_inquiry_modules: dict[tuple[int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}

    def _active_cache_dir(self) -> Path | None:
        if os.environ.get("AGI_NVRTC_DISABLE_CACHE", "").strip() == "1":
            return None
        env_cache = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip()
        if env_cache:
            return Path(env_cache)
        return self.cache_dir

    def _load_image_and_functions(self, raw_bytes: bytes, fn_names: tuple[bytes, ...]):
        buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        mod = ctypes.c_void_p()
        rc_mod = self.nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
        if rc_mod != 0:
            raise RuntimeError(f"cuModuleLoadData failed: rc={rc_mod}")
        fns = []
        for fname in fn_names:
            fn = ctypes.c_void_p()
            if self.nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, fname) != 0:
                raise RuntimeError(f"cuModuleGetFunction({fname!r}) failed")
            fns.append(fn)
        return mod, *fns

    def _nvrtc_compile_bytes(self, src: bytes, unit_name: bytes, arch_flag: str, *, use_cubin: bool) -> bytes:
        prog = ctypes.c_void_p()
        rc = self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, unit_name, 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: rc={rc}")
        opts = (ctypes.c_char_p * 1)(arch_flag.encode("ascii"))
        rc_comp = self.nvrtc.nvrtcCompileProgram(prog, 1, opts)
        if rc_comp != 0:
            log_sz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
            self.nvrtc.nvrtcGetProgramLog(prog, log_buf)
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"nvrtcCompileProgram failed (rc={rc_comp}):\n{log_buf.value.decode(errors='replace')}")
        try:
            sz = ctypes.c_size_t()
            if use_cubin:
                rc_sz = self.nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz))
                if rc_sz != 0 or sz.value == 0:
                    raise RuntimeError(f"nvrtcGetCUBINSize failed: rc={rc_sz}, size={sz.value}")
                out_buf = ctypes.create_string_buffer(sz.value)
                rc_get = self.nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(out_buf, ctypes.c_void_p))
            else:
                rc_sz = self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz))
                if rc_sz != 0 or sz.value == 0:
                    raise RuntimeError(f"nvrtcGetPTXSize failed: rc={rc_sz}, size={sz.value}")
                out_buf = ctypes.create_string_buffer(sz.value)
                rc_get = self.nvrtc.nvrtcGetPTX(prog, ctypes.cast(out_buf, ctypes.c_void_p))
            if rc_get != 0:
                raise RuntimeError(f"nvrtc extract binary failed: rc={rc_get}")
            return bytes(out_buf.raw)
        finally:
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

    def _compile_and_load(self, dev_idx: int, src: bytes, unit_name: bytes, fn_names: tuple[bytes, ...]):
        with torch.cuda.device(dev_idx):
            torch.empty(1, device=torch.device("cuda", dev_idx))
            props = torch.cuda.get_device_properties(dev_idx)
            sm_tag = f"sm_{props.major}{props.minor}"
            cuda_ver = str(torch.version.cuda or "unknown")
            cache_dir = self._active_cache_dir()
            cache_key = None
            if cache_dir is not None:
                h = hashlib.sha256(f"{self.nvrtc_name}|{cuda_ver}|{sm_tag}|".encode("ascii") + src).hexdigest()[:32]
                cache_key = h
                for ext in (".cubin", ".ptx"):
                    cpath = cache_dir / f"{cache_key}{ext}"
                    if cpath.is_file():
                        try:
                            raw_cached = cpath.read_bytes()
                            if raw_cached:
                                loaded = self._load_image_and_functions(raw_cached, fn_names)
                                self.cache_hits += 1
                                return loaded
                        except Exception:
                            try:
                                cpath.unlink(missing_ok=True)
                            except OSError:
                                pass

            self.cache_misses += 1
            raw_bytes: bytes | None = None
            compiled_ext = ".ptx"
            if self.has_cubin:
                try:
                    raw_bytes = self._nvrtc_compile_bytes(src, unit_name, f"--gpu-architecture={sm_tag}", use_cubin=True)
                    compiled_ext = ".cubin"
                except Exception:
                    raw_bytes = None
            if raw_bytes is None:
                raw_bytes = self._nvrtc_compile_bytes(
                    src, unit_name, f"--gpu-architecture=compute_{props.major}{props.minor}", use_cubin=False
                )
                compiled_ext = ".ptx"

            loaded = self._load_image_and_functions(raw_bytes, fn_names)
            if cache_dir is not None and cache_key is not None:
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    target_path = cache_dir / f"{cache_key}{compiled_ext}"
                    fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_{cache_key}_", dir=str(cache_dir))
                    try:
                        with os.fdopen(fd, "wb") as f:
                            f.write(raw_bytes)
                        os.replace(tmp_name, target_path)
                    except Exception:
                        try:
                            os.unlink(tmp_name)
                        except OSError:
                            pass
                except Exception:
                    pass
            return loaded

    def get_functions(
        self,
        device: torch.device,
        n_dim: int,
        key_is_relu: int = 1,
        plastic: int = 1,
        dopamine_gated: int = 1,
        with_dual: int = 0,
        efference_dim: int = 2,
        efference_mode: int = 0,
    ):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (
            dev_idx,
            int(n_dim),
            int(key_is_relu),
            int(plastic),
            int(dopamine_gated),
            int(with_dual),
            int(efference_dim),
            int(efference_mode),
        )
        cached = self.rollout_modules.get(key)
        if cached is not None:
            return cached
        src = _rollout_kernel_source(n_dim, key_is_relu, plastic, dopamine_gated, with_dual, efference_dim, efference_mode)
        res = self._compile_and_load(
            dev_idx, src, b"self_evolving_rollouts.cu", (b"fused_two_site_rollout", b"fused_multi_era_rollout")
        )
        self.rollout_modules[key] = res
        return res

    def get_evo_functions(self, device: torch.device, max_n: int, plastic: int, dopamine_gated: int):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (dev_idx, int(max_n), int(plastic), int(dopamine_gated))
        cached = self.evo_modules.get(key)
        if cached is not None:
            return cached
        src = _evo_and_nes_kernel_source(max_n, plastic, dopamine_gated)
        res = self._compile_and_load(
            dev_idx,
            src,
            b"self_evolving_evo.cu",
            (b"sample_multi_era_episodes_kernel", b"lineage_spawn_and_cache_kernel", b"lineage_select_and_update_kernel"),
        )
        self.evo_modules[key] = res
        return res

    def get_nes_functions(self, device: torch.device, width: int, plastic: int, dopamine_gated: int, ports_dim: int = PORTS):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (dev_idx, int(width), int(plastic), int(dopamine_gated), int(ports_dim))
        cached = self.nes_modules.get(key)
        if cached is not None:
            return cached
        src = _nes_kernel_source(width, plastic, dopamine_gated, ports_dim=ports_dim)
        res = self._compile_and_load(
            dev_idx,
            src,
            b"self_evolving_nes.cu",
            (b"nes_scatter_and_cache_kernel", b"nes_rank_adam_step_kernel"),
        )
        self.nes_modules[key] = res
        return res

    def get_multi_action_function(
        self,
        device: torch.device,
        n_dim: int,
        ports_dim: int,
        action_dim: int,
        key_is_relu: int = 1,
        plastic: int = 1,
        dopamine_gated: int = 1,
        continuous_mode: int = 0,
        with_probe: int = 0,
        efference_rule: int = 0,
    ):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (
            dev_idx,
            int(n_dim),
            int(ports_dim),
            int(action_dim),
            int(key_is_relu),
            int(plastic),
            int(dopamine_gated),
            int(continuous_mode),
            int(with_probe),
            int(efference_rule),
        )
        cached = self.multi_action_modules.get(key)
        if cached is not None:
            return cached
        src = _multi_action_kernel_source(
            n_dim, ports_dim, action_dim, key_is_relu, plastic, dopamine_gated, continuous_mode, with_probe, efference_rule
        )
        res = self._compile_and_load(dev_idx, src, b"self_evolving_multi_action.cu", (b"fused_multi_action_rollout",))
        self.multi_action_modules[key] = res
        return res

    def get_active_inquiry_function(
        self,
        device: torch.device,
        n_dim: int,
        key_is_relu: int = 1,
        plastic: int = 1,
        dopamine_gated: int = 1,
    ):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (dev_idx, int(n_dim), int(key_is_relu), int(plastic), int(dopamine_gated))
        cached = self.active_inquiry_modules.get(key)
        if cached is not None:
            return cached
        src = _active_inquiry_kernel_source(n_dim, key_is_relu, plastic, dopamine_gated)
        res = self._compile_and_load(
            dev_idx, src, b"self_evolving_active_inquiry.cu", (b"fused_active_inquiry_rollout",)
        )
        self.active_inquiry_modules[key] = res
        return res

    def kernel_attributes(self, fn: ctypes.c_void_p) -> dict[str, int]:
        attrs = {}
        for name, attr_id in (("max_threads", 0), ("shared_bytes", 1), ("local_spill_bytes", 3), ("num_regs", 4)):
            v = ctypes.c_int()
            self.nvcuda.cuFuncGetAttribute(ctypes.byref(v), attr_id, fn)
            attrs[name] = int(v.value)
        return attrs


@lru_cache(maxsize=1)
def _get_nvrtc_backend() -> _NVRTCBackend:
    return _NVRTCBackend()


def cuda_fused_available(device: torch.device | str | None = None, width: int = 16) -> bool:
    """Return True if CUDA NVRTC fused kernels can be compiled and launched on `device`."""
    if not torch.cuda.is_available() or int(width) > 32 or int(width) < 2:
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    try:
        _get_nvrtc_backend().get_functions(dev, int(width), 1, 1, 1, 0, 2)
        return True
    except Exception:
        return False


def _launch(
    backend: _NVRTCBackend,
    fn: ctypes.c_void_p,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    c_args: list,
    device: torch.device,
) -> None:
    arr = (ctypes.c_void_p * len(c_args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in c_args))
    stream = ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))
    rc = backend.nvcuda.cuLaunchKernel(
        fn,
        int(grid[0]), int(grid[1]), int(grid[2]),
        int(block[0]), int(block[1]), int(block[2]),
        0,
        stream,
        arr,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel failed: rc={rc}")


def _unpack_cached(cached: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    """Ensure every cached organism parameter is contiguous FP32 on CUDA for raw pointer launch."""
    (
        w_eff, u_eff, b, tau, lam, alpha, eta, gain,
        nm, w_gate_h, w_gate_x, b_gate, w_mod_h, w_mod_x, b_mod,
    ) = cached
    return (
        w_eff.contiguous(),
        u_eff.contiguous(),
        b.contiguous(),
        tau.contiguous(),
        lam.contiguous(),
        alpha.contiguous(),
        eta.reshape(-1).contiguous(),
        gain.reshape(-1).contiguous(),
        nm.contiguous(),
        w_gate_h.contiguous(),
        w_gate_x.contiguous(),
        b_gate.reshape(-1).contiguous(),
        w_mod_h.contiguous(),
        w_mod_x.contiguous(),
        b_mod.reshape(-1).contiguous(),
    )


class FusedTwoSiteRunner:
    """Specialized register-resident NVRTC runner for `two-site-v1` rollouts and optional dual probes."""

    def __init__(
        self,
        width: int,
        k_pop: int,
        *,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        with_dual: bool = False,
        efference_dim: int = 2,
        efference_mode: str = "binary",
        device: torch.device,
    ):
        if width > 32 or width < 2:
            raise ValueError(f"FusedTwoSiteRunner supports 2 <= width <= 32, got {width}")
        eff_map = {"binary": 0, "softmax_residual": 1, "simplex_centered": 2}
        if efference_mode not in eff_map:
            raise ValueError(
                f"FusedTwoSiteRunner supports 'binary', 'softmax_residual', or 'simplex_centered', got {efference_mode!r}"
            )
        self.width = int(width)
        self.max_n = 16 if self.width <= 16 else 32
        self.lives_per_blk = 128 // self.max_n
        self.k_pop = int(k_pop)
        self.key_is_relu = 1 if key_mode == "relu" else 0
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.with_dual = 1 if with_dual else 0
        self.efference_dim = int(efference_dim)
        self.efference_mode_str = efference_mode
        self.efference_mode = eff_map[efference_mode]
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_ts, _ = self.backend.get_functions(
            self.device,
            self.width,
            self.key_is_relu,
            self.plastic,
            self.dopamine_gated,
            self.with_dual,
            self.efference_dim,
            self.efference_mode,
        )

        self.out_mean_reward = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_mean_g = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_mean_msq = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_mean_fnorm = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self._batch_cache: dict[int, tuple[torch.Tensor, ...]] = {}

    def _prepare_batch(self, batch_data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        key = id(batch_data["site"])
        entry = self._batch_cache.get(key)
        if entry is not None and entry[0].shape[0] == batch_data["site"].shape[0] and entry[0].device == self.device:
            return entry
        prep = (
            batch_data["site"].to(device=self.device, dtype=torch.int32).contiguous(),
            batch_data["best"].to(device=self.device, dtype=torch.int32).contiguous(),
            batch_data["shown"].to(device=self.device, dtype=torch.int32).contiguous(),
            batch_data["starts"].to(device=self.device, dtype=torch.int32).contiguous(),
            batch_data["draws"].to(device=self.device, dtype=torch.float32).contiguous(),
            batch_data["goal_vec"].to(device=self.device, dtype=torch.float32).contiguous(),
            batch_data["site_flip"].to(device=self.device, dtype=torch.int32).contiguous(),
            batch_data["room_flip"].to(device=self.device, dtype=torch.int32).contiguous(),
        )
        if len(self._batch_cache) < 16:
            self._batch_cache[key] = prep
        return prep

    @torch.no_grad()
    def run(
        self,
        cached: tuple[torch.Tensor, ...],
        batch_data: dict[str, torch.Tensor],
        *,
        window: int,
        port_perm: torch.Tensor | None = None,
        exploration: float = 0.0,
        collect_stats: bool = True,
        write_per_visit: bool = False,
        dual_mask_t: torch.Tensor | None = None,
        ablate: str | None = None,
        life_indices: torch.Tensor | None = None,
        zero_outputs: bool = True,
    ) -> dict[str, torch.Tensor]:
        dev = self.device
        params = _unpack_cached(cached)
        sites, best, shown, starts, draws, goal_vec, site_flip, room_flip = self._prepare_batch(batch_data)
        perm_i32 = port_perm.to(device=dev, dtype=torch.int32).contiguous() if port_perm is not None else None
        lidx_i32 = life_indices.to(device=dev, dtype=torch.int32).contiguous() if life_indices is not None else None

        lives = int(lidx_i32.numel()) if lidx_i32 is not None else int(sites.shape[0])
        visits = int(sites.shape[1])
        cur_k = int(params[0].shape[0])
        if cur_k > int(self.out_mean_reward.numel()):
            self.k_pop = cur_k
            self.out_mean_reward = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_mean_g = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_mean_msq = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_mean_fnorm = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
        rew_buf = self.out_mean_reward[:cur_k]
        g_buf = self.out_mean_g[:cur_k]
        msq_buf = self.out_mean_msq[:cur_k]
        fn_buf = self.out_mean_fnorm[:cur_k]
        if zero_outputs:
            rew_buf.zero_()
            if collect_stats:
                g_buf.zero_()
                msq_buf.zero_()
                fn_buf.zero_()

        out_paid = torch.empty((cur_k, lives, visits), device=dev, dtype=torch.float32) if write_per_visit else None
        out_expected = torch.empty((cur_k, lives, visits), device=dev, dtype=torch.float32) if write_per_visit else None

        dm_i32 = None
        out_dual = None
        if dual_mask_t is not None:
            if not self.with_dual:
                raise RuntimeError("FusedTwoSiteRunner was constructed with with_dual=False")
            dm_i32 = dual_mask_t.to(device=dev, dtype=torch.int32).contiguous()
            out_dual = torch.zeros((lives, visits, 3), device=dev, dtype=torch.float32)

        ablate_code = 0 if ablate is None else (1 if ablate == "zero_F" else 2)

        c_args = [
            *[ctypes.c_uint64(t.data_ptr()) for t in params],
            ctypes.c_uint64(perm_i32.data_ptr() if perm_i32 is not None else 0),
            ctypes.c_uint64(sites.data_ptr()),
            ctypes.c_uint64(best.data_ptr()),
            ctypes.c_uint64(shown.data_ptr()),
            ctypes.c_uint64(starts.data_ptr()),
            ctypes.c_uint64(draws.data_ptr()),
            ctypes.c_uint64(goal_vec.data_ptr()),
            ctypes.c_uint64(site_flip.data_ptr()),
            ctypes.c_uint64(room_flip.data_ptr()),
            ctypes.c_uint64(dm_i32.data_ptr() if dm_i32 is not None else 0),
            ctypes.c_uint64(lidx_i32.data_ptr() if lidx_i32 is not None else 0),
            ctypes.c_uint64(rew_buf.data_ptr()),
            ctypes.c_uint64(g_buf.data_ptr()),
            ctypes.c_uint64(msq_buf.data_ptr()),
            ctypes.c_uint64(fn_buf.data_ptr()),
            ctypes.c_uint64(out_paid.data_ptr() if out_paid is not None else 0),
            ctypes.c_uint64(out_expected.data_ptr() if out_expected is not None else 0),
            ctypes.c_uint64(out_dual.data_ptr() if out_dual is not None else 0),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_int(int(window)),
            ctypes.c_float(float(exploration)),
            ctypes.c_int(1 if collect_stats else 0),
            ctypes.c_int(1 if write_per_visit else 0),
            ctypes.c_int(ablate_code),
        ]
        grid_y = (lives + self.lives_per_blk - 1) // self.lives_per_blk
        _launch(self.backend, self.fn_ts, (cur_k, grid_y, 1), (128, 1, 1), c_args, dev)

        out: dict[str, torch.Tensor] = {"mean_reward": rew_buf}
        if collect_stats:
            out["mean_g"] = g_buf
            out["std_m"] = torch.sqrt(msq_buf.clamp_min(0.0)) if self.plastic else torch.zeros_like(msq_buf)
            out["mean_F_norm"] = fn_buf
        if write_per_visit:
            out["paid"] = out_paid  # type: ignore[assignment]
            out["expected"] = out_expected  # type: ignore[assignment]
        if out_dual is not None:
            out["dual"] = out_dual
        return out


class FusedMultiEraRunner:
    """Specialized register-resident NVRTC runner for `ContinuousEvolutionWorld` rollouts across any `L`."""

    def __init__(
        self,
        width: int,
        k_pop: int,
        *,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        efference_dim: int = 2,
        device: torch.device,
    ):
        if width > 32 or width < 2:
            raise ValueError(f"FusedMultiEraRunner supports 2 <= width <= 32, got {width}")
        self.width = int(width)
        self.max_n = 16 if self.width <= 16 else 32
        self.lives_per_blk = 128 // self.max_n
        self.k_pop = int(k_pop)
        self.key_is_relu = 1 if key_mode == "relu" else 0
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.efference_dim = int(efference_dim)
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, _, self.fn_me = self.backend.get_functions(
            self.device,
            self.width,
            self.key_is_relu,
            self.plastic,
            self.dopamine_gated,
            0,
            self.efference_dim,
        )

        self.out_mean_reward = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_h_abs = torch.zeros((self.width,), device=self.device, dtype=torch.float32)
        self.out_x_abs = torch.zeros((10,), device=self.device, dtype=torch.float32)
        self.out_opp_stats = torch.zeros((2,), device=self.device, dtype=torch.float32)
        self.out_core_stats = torch.zeros((3,), device=self.device, dtype=torch.float32)
        self.out_cov_x = torch.zeros((10, 10), device=self.device, dtype=torch.float32)
        self.out_cov_h = torch.zeros((self.width + 1, self.width + 1), device=self.device, dtype=torch.float32)
        self.last_cov_x: torch.Tensor | None = None
        self.last_cov_h: torch.Tensor | None = None

    @torch.no_grad()
    def run(
        self,
        cached: tuple[torch.Tensor, ...],
        *,
        cue_bank: torch.Tensor,
        action_echo: torch.Tensor,
        perm: torch.Tensor | None,
        cues_idx: torch.Tensor,
        best: torch.Tensor,
        distractor_dir: torch.Tensor,
        distractor_scale: float,
        draws: torch.Tensor,
        rand_payoff: torch.Tensor,
        use_shuffled: bool,
        return_core_activity: bool = True,
        collect_stats: bool = True,
        zero_outputs: bool = True,
        return_cov: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        dev = self.device
        params = _unpack_cached(cached)
        perm_i32 = perm.to(device=dev, dtype=torch.int32).contiguous() if perm is not None else None

        cue_c = cue_bank.to(device=dev, dtype=torch.float32).contiguous()
        echo_c = action_echo.to(device=dev, dtype=torch.float32).contiguous()
        cues_i32 = cues_idx.to(device=dev, dtype=torch.int32).contiguous()
        best_i32 = best.to(device=dev, dtype=torch.int32).contiguous()
        dist_i32 = distractor_dir.to(device=dev, dtype=torch.int32).contiguous()
        draws_f = draws.to(device=dev, dtype=torch.float32).contiguous()
        rand_f = rand_payoff.to(device=dev, dtype=torch.float32).contiguous()

        lives, visits = int(cues_i32.shape[0]), int(cues_i32.shape[1])
        cur_k = int(params[0].shape[0])
        if cur_k > int(self.out_mean_reward.numel()):
            self.k_pop = cur_k
            self.out_mean_reward = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
        rew_buf = self.out_mean_reward[:cur_k]
        use_cov = bool(return_cov and return_core_activity)
        if zero_outputs:
            rew_buf.zero_()
            self.out_opp_stats.zero_()
            if return_core_activity:
                self.out_h_abs.zero_()
                self.out_x_abs.zero_()
            if collect_stats:
                self.out_core_stats.zero_()
        if use_cov:
            self.out_cov_x.zero_()
            self.out_cov_h.zero_()

        c_args = [
            *[ctypes.c_uint64(t.data_ptr()) for t in params],
            ctypes.c_uint64(perm_i32.data_ptr() if perm_i32 is not None else 0),
            ctypes.c_uint64(cue_c.data_ptr()),
            ctypes.c_uint64(echo_c.data_ptr()),
            ctypes.c_uint64(cues_i32.data_ptr()),
            ctypes.c_uint64(best_i32.data_ptr()),
            ctypes.c_uint64(dist_i32.data_ptr()),
            ctypes.c_uint64(draws_f.data_ptr()),
            ctypes.c_uint64(rand_f.data_ptr()),
            ctypes.c_uint64(rew_buf.data_ptr()),
            ctypes.c_uint64(self.out_h_abs.data_ptr() if return_core_activity else 0),
            ctypes.c_uint64(self.out_x_abs.data_ptr() if return_core_activity else 0),
            ctypes.c_uint64(self.out_opp_stats.data_ptr()),
            ctypes.c_uint64(self.out_core_stats.data_ptr()),
            ctypes.c_uint64(self.out_cov_x.data_ptr() if use_cov else 0),
            ctypes.c_uint64(self.out_cov_h.data_ptr() if use_cov else 0),
            ctypes.c_float(float(distractor_scale)),
            ctypes.c_float(1.0 if use_shuffled else 0.0),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_int(1 if return_core_activity else 0),
            ctypes.c_int(1 if collect_stats else 0),
        ]
        grid_y = (lives + self.lives_per_blk - 1) // self.lives_per_blk
        _launch(self.backend, self.fn_me, (cur_k, grid_y, 1), (128, 1, 1), c_args, dev)

        self.last_cov_x = self.out_cov_x if use_cov else None
        self.last_cov_h = self.out_cov_h if use_cov else None
        opp_acc = self.out_opp_stats[0] / self.out_opp_stats[1].clamp_min(1.0)
        core_g = self.out_core_stats[0]
        core_std_m = torch.sqrt(self.out_core_stats[1].clamp_min(0.0)) if self.plastic else torch.zeros_like(core_g)
        core_f_norm = self.out_core_stats[2]
        return (
            rew_buf,
            self.out_h_abs if return_core_activity else None,
            self.out_x_abs if return_core_activity else None,
            opp_acc,
            core_g,
            core_std_m,
            core_f_norm,
        )


class FusedTwoSiteNESRunner:
    """Zero-allocation, zero-sync Rank-NES + Adam engine fused with `FusedTwoSiteRunner`."""

    def __init__(
        self,
        width: int,
        k_pop: int,
        *,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        efference_mode: str = "binary",
        seed: int = 0,
        device: torch.device,
    ):
        if k_pop > 1024 or k_pop % 2 != 0:
            raise ValueError(f"FusedTwoSiteNESRunner requires even k_pop <= 1024, got {k_pop}")
        self.width = int(width)
        self.k_pop = int(k_pop)
        self.key_is_relu = 1 if key_mode == "relu" else 0
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.efference_mode = efference_mode
        self.seed = int(seed) & 0xFFFFFFFF
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_scatter, self.fn_step = self.backend.get_nes_functions(
            self.device, self.width, self.plastic, self.dopamine_gated
        )
        self.rollout = FusedTwoSiteRunner(
            self.width,
            self.k_pop,
            key_mode=key_mode,
            plastic=plastic,
            dopamine_gated=dopamine_gated,
            with_dual=False,
            efference_mode=efference_mode,
            device=self.device,
        )
        dev = self.device
        n = self.width
        k = self.k_pop
        # 15 cached tensors sized `(k, ...)` matching `_unpack_cached` order
        self.cached: tuple[torch.Tensor, ...] = (
            torch.empty((k, n, n), device=dev, dtype=torch.float32),
            torch.empty((k, n, PORTS), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, PORTS), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, PORTS), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
        )

    @torch.no_grad()
    def scatter_and_cache(
        self,
        center: torch.Tensor,
        m_mask: torch.Tensor,
        node_mask: torch.Tensor,
        *,
        sigma: float,
        gen_idx: int,
        zero_outputs: bool = True,
        zero_stats: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        out_rew = self.rollout.out_mean_reward if zero_outputs else None
        out_g = self.rollout.out_mean_g if (zero_outputs and zero_stats) else None
        out_msq = self.rollout.out_mean_msq if (zero_outputs and zero_stats) else None
        out_fn = self.rollout.out_mean_fnorm if (zero_outputs and zero_stats) else None
        c_args = [
            ctypes.c_uint64(center.data_ptr()),
            ctypes.c_uint64(m_mask.data_ptr()),
            ctypes.c_uint64(node_mask.data_ptr()),
            *[ctypes.c_uint64(t.data_ptr()) for t in self.cached],
            ctypes.c_uint64(out_rew.data_ptr() if out_rew is not None else 0),
            ctypes.c_uint64(out_g.data_ptr() if out_g is not None else 0),
            ctypes.c_uint64(out_msq.data_ptr() if out_msq is not None else 0),
            ctypes.c_uint64(out_fn.data_ptr() if out_fn is not None else 0),
            ctypes.c_int(self.k_pop),
            ctypes.c_float(float(sigma)),
            ctypes.c_uint32(self.seed),
            ctypes.c_uint32(int(gen_idx)),
            ctypes.c_int(1 if zero_stats else 0),
        ]
        _launch(self.backend, self.fn_scatter, (self.k_pop, 1, 1), (128, 1, 1), c_args, self.device)
        return self.cached

    @torch.no_grad()
    def rank_adam_step(
        self,
        rewards: torch.Tensor,
        center: torch.Tensor,
        m_adam: torch.Tensor,
        v_adam: torch.Tensor,
        *,
        sigma: float,
        lr: float,
        weight_decay: float,
        gen_idx: int,
    ) -> None:
        inv_bc1 = 1.0 / (1.0 - 0.9 ** int(gen_idx))
        inv_bc2 = 1.0 / (1.0 - 0.999 ** int(gen_idx))
        c_args = [
            ctypes.c_uint64(rewards.data_ptr()),
            ctypes.c_uint64(center.data_ptr()),
            ctypes.c_uint64(m_adam.data_ptr()),
            ctypes.c_uint64(v_adam.data_ptr()),
            ctypes.c_int(self.k_pop),
            ctypes.c_float(float(sigma)),
            ctypes.c_float(float(lr)),
            ctypes.c_float(float(weight_decay)),
            ctypes.c_float(float(inv_bc1)),
            ctypes.c_float(float(inv_bc2)),
            ctypes.c_uint32(self.seed),
            ctypes.c_uint32(int(gen_idx)),
        ]
        _launch(self.backend, self.fn_step, (1, 1, 1), (256, 1, 1), c_args, self.device)

    @torch.no_grad()
    def step_generation(
        self,
        center: torch.Tensor,
        m_adam: torch.Tensor,
        v_adam: torch.Tensor,
        m_mask: torch.Tensor,
        node_mask: torch.Tensor,
        train_all: dict[str, torch.Tensor],
        life_indices: torch.Tensor,
        *,
        window: int,
        port_perm: torch.Tensor | None,
        sigma: float,
        lr: float,
        weight_decay: float,
        gen_idx: int,
        collect_stats: bool = False,
    ) -> dict[str, torch.Tensor]:
        cached = self.scatter_and_cache(
            center,
            m_mask,
            node_mask,
            sigma=sigma,
            gen_idx=gen_idx,
            zero_outputs=True,
            zero_stats=collect_stats,
        )
        out = self.rollout.run(
            cached,
            train_all,
            window=window,
            port_perm=port_perm,
            collect_stats=collect_stats,
            life_indices=life_indices,
            zero_outputs=False,
        )
        self.rank_adam_step(
            out["mean_reward"],
            center,
            m_adam,
            v_adam,
            sigma=sigma,
            lr=lr,
            weight_decay=weight_decay,
            gen_idx=gen_idx,
        )
        return out


class FusedMultiEraEvolutionEngine:
    """Zero-sync GPU engine fusing episode sampling, lineage spawn+cache, rollout, and commit/revert."""

    def __init__(
        self,
        max_nodes: int,
        clone_count: int,
        batch_lives: int,
        *,
        visits: int = 16,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        device: torch.device,
    ):
        if clone_count > 256:
            raise ValueError(f"FusedMultiEraEvolutionEngine supports clone_count <= 256, got {clone_count}")
        self.max_nodes = int(max_nodes)
        self.clone_count = int(clone_count)
        self.batch_lives = int(batch_lives)
        self.visits = int(visits)
        self.key_mode = key_mode
        self.plastic = bool(plastic)
        self.dopamine_gated = bool(dopamine_gated)
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_sample, self.fn_spawn, self.fn_select = self.backend.get_evo_functions(
            self.device, self.max_nodes, 1 if plastic else 0, 1 if dopamine_gated else 0
        )
        self.rollout = FusedMultiEraRunner(
            self.max_nodes,
            self.clone_count,
            key_mode=key_mode,
            plastic=plastic,
            dopamine_gated=dopamine_gated,
            device=self.device,
        )
        dev = self.device
        n, k, l, v = self.max_nodes, self.clone_count, self.batch_lives, self.visits

        # Preallocated episode buffers for zero-H2D sampling
        self.ep_cues_idx = torch.empty((l, v), device=dev, dtype=torch.int32)
        self.ep_best = torch.empty((l, v, 2), device=dev, dtype=torch.int32)
        self.ep_dist_dir = torch.empty((l, v), device=dev, dtype=torch.int32)
        self.ep_draws = torch.empty((l, v), device=dev, dtype=torch.float32)
        self.ep_rand_payoff = torch.empty((l, v), device=dev, dtype=torch.float32)

        # Core, stability, state buffers (resident on GPU)
        self.core_bufs: dict[str, torch.Tensor] = {
            "W": torch.empty((n, n), device=dev, dtype=torch.float32),
            "U": torch.empty((n, PORTS), device=dev, dtype=torch.float32),
            "b": torch.empty((n,), device=dev, dtype=torch.float32),
            "log_tau": torch.empty((n,), device=dev, dtype=torch.float32),
            "w_gate_h": torch.empty((n,), device=dev, dtype=torch.float32),
            "w_gate_x": torch.empty((PORTS,), device=dev, dtype=torch.float32),
            "b_gate": torch.empty((1,), device=dev, dtype=torch.float32),
            "w_mod_h": torch.empty((n,), device=dev, dtype=torch.float32),
            "w_mod_x": torch.empty((PORTS,), device=dev, dtype=torch.float32),
            "b_mod": torch.empty((1,), device=dev, dtype=torch.float32),
            "log_eta": torch.empty((1,), device=dev, dtype=torch.float32),
            "logit_lam": torch.empty((n,), device=dev, dtype=torch.float32),
            "logit_alpha": torch.empty((n,), device=dev, dtype=torch.float32),
            "raw_gain": torch.empty((1,), device=dev, dtype=torch.float32),
            "M": torch.empty((n, n), device=dev, dtype=torch.float32),
            "node_mask": torch.empty((n,), device=dev, dtype=torch.float32),
        }
        self.stab_w = torch.empty((n, n), device=dev, dtype=torch.float32)
        self.stab_u = torch.empty((n, PORTS), device=dev, dtype=torch.float32)
        self.state_f = torch.empty((4,), device=dev, dtype=torch.float32)
        self.state_i = torch.empty((6,), device=dev, dtype=torch.int32)

        # Population mutation buffers
        self.pop_bufs: dict[str, torch.Tensor] = {
            name: torch.empty((k,) + t.shape, device=dev, dtype=torch.float32) for name, t in self.core_bufs.items()
        }
        self.log_sigmas = torch.empty((k,), device=dev, dtype=torch.float32)

        # Rollout cached tensors matching `_unpack_cached`
        self.cached: tuple[torch.Tensor, ...] = (
            torch.empty((k, n, n), device=dev, dtype=torch.float32),
            torch.empty((k, n, PORTS), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, PORTS), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, PORTS), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
        )
        self.history_buf = torch.empty((512, 5), device=dev, dtype=torch.float32)

    @torch.no_grad()
    def sample_episodes(self, era: str, lives: int, *, seed: int, step_ctr: int) -> dict[str, torch.Tensor]:
        if lives > self.batch_lives:
            cues_idx = torch.empty((lives, self.visits), device=self.device, dtype=torch.int32)
            best = torch.empty((lives, self.visits, 2), device=self.device, dtype=torch.int32)
            dist_dir = torch.empty((lives, self.visits), device=self.device, dtype=torch.int32)
            draws = torch.empty((lives, self.visits), device=self.device, dtype=torch.float32)
            rand_payoff = torch.empty((lives, self.visits), device=self.device, dtype=torch.float32)
        else:
            cues_idx = self.ep_cues_idx[:lives]
            best = self.ep_best[:lives]
            dist_dir = self.ep_dist_dir[:lives]
            draws = self.ep_draws[:lives]
            rand_payoff = self.ep_rand_payoff[:lives]

        era_code = 0 if era == "era1" else 1
        c_args = [
            ctypes.c_uint64(cues_idx.data_ptr()),
            ctypes.c_uint64(best.data_ptr()),
            ctypes.c_uint64(dist_dir.data_ptr()),
            ctypes.c_uint64(draws.data_ptr()),
            ctypes.c_uint64(rand_payoff.data_ptr()),
            ctypes.c_int(int(lives)),
            ctypes.c_int(self.visits),
            ctypes.c_int(era_code),
            ctypes.c_uint32(int(seed) & 0xFFFFFFFF),
            ctypes.c_uint32(int(step_ctr) & 0xFFFFFFFF),
        ]
        grid_x = (int(lives) + 63) // 64
        _launch(self.backend, self.fn_sample, (grid_x, 1, 1), (64, 1, 1), c_args, self.device)
        return {
            "cues_idx": cues_idx,
            "best": best,
            "distractor_dir": dist_dir,
            "distractor_scale": 0.0 if era == "era1" else 0.45,
            "draws": draws,
            "rand_payoff": rand_payoff,
        }

    def _ordered_core_ptrs(self) -> list[ctypes.c_uint64]:
        order = (
            "W", "U", "b", "log_tau", "w_gate_h", "w_gate_x", "b_gate",
            "w_mod_h", "w_mod_x", "b_mod", "log_eta", "logit_lam", "logit_alpha", "raw_gain",
            "M", "node_mask",
        )
        return [ctypes.c_uint64(self.core_bufs[k].data_ptr()) for k in order]

    def _ordered_pop_ptrs(self) -> list[ctypes.c_uint64]:
        order = (
            "W", "U", "b", "log_tau", "w_gate_h", "w_gate_x", "b_gate",
            "w_mod_h", "w_mod_x", "b_mod", "log_eta", "logit_lam", "logit_alpha", "raw_gain",
            "M", "node_mask",
        )
        return [ctypes.c_uint64(self.pop_bufs[k].data_ptr()) for k in order]

    @torch.no_grad()
    def load_from_lineage(self, lineage) -> None:
        for name, buf in self.core_bufs.items():
            buf.copy_(lineage.core[name].reshape(buf.shape))
        self.stab_w.copy_(lineage.stability_w)
        self.stab_u.copy_(lineage.stability_u)
        self.state_f[0] = float(lineage.log_sigma)
        self.state_f[1] = float(lineage.ema_reward)
        self.state_f[2] = float(lineage.peak_reward)
        self.state_f[3] = 0.0
        self.state_i[0] = int(lineage.active_node_count())
        self.state_i[1] = int(lineage.stagnant_steps)
        self.state_i[2] = 1 if lineage.has_eval else 0
        self.state_i[3] = int(lineage.steps)
        self.state_i[4] = int(lineage.commits)
        self.state_i[5] = int(lineage.births)

    @torch.no_grad()
    def sync_to_lineage(self, lineage) -> None:
        for name, buf in self.core_bufs.items():
            lineage.core[name].copy_(buf.reshape(lineage.core[name].shape))
        lineage.stability_w.copy_(self.stab_w)
        lineage.stability_u.copy_(self.stab_u)
        sf = self.state_f.tolist()
        si = self.state_i.tolist()
        lineage.log_sigma = float(sf[0])
        lineage.ema_reward = float(sf[1])
        lineage.peak_reward = float(sf[2])
        lineage.stagnant_steps = int(si[1])
        lineage.has_eval = bool(si[2])
        lineage.steps = int(si[3])
        lineage.commits = int(si[4])
        lineage.births = int(si[5])

    @torch.no_grad()
    def _launch_step_kernels(
        self,
        cue_bank: torch.Tensor,
        action_echo: torch.Tensor,
        perm: torch.Tensor,
        cues_idx: torch.Tensor,
        best: torch.Tensor,
        dist_dir: torch.Tensor,
        distractor_scale: float,
        draws: torch.Tensor,
        rand_payoff: torch.Tensor,
        use_shuffled: bool,
        *,
        enable_growth: bool,
        blind_mode: bool,
        stability_strength: float,
        rng_seed: int,
        step_ctr: int,
        step_slot: int,
    ) -> None:
        c_spawn = [
            *self._ordered_core_ptrs(),
            ctypes.c_uint64(self.stab_w.data_ptr()),
            ctypes.c_uint64(self.stab_u.data_ptr()),
            ctypes.c_uint64(self.state_f.data_ptr()),
            ctypes.c_uint64(self.state_i.data_ptr()),
            *self._ordered_pop_ptrs(),
            ctypes.c_uint64(self.log_sigmas.data_ptr()),
            *[ctypes.c_uint64(t.data_ptr()) for t in self.cached],
            ctypes.c_uint64(self.rollout.out_mean_reward.data_ptr()),
            ctypes.c_uint64(self.rollout.out_h_abs.data_ptr()),
            ctypes.c_uint64(self.rollout.out_x_abs.data_ptr()),
            ctypes.c_uint64(self.rollout.out_opp_stats.data_ptr()),
            ctypes.c_uint64(self.rollout.out_core_stats.data_ptr()),
            ctypes.c_int(self.clone_count),
            ctypes.c_int(1 if enable_growth else 0),
            ctypes.c_int(1 if blind_mode else 0),
            ctypes.c_float(float(stability_strength)),
            ctypes.c_uint32(int(rng_seed) & 0xFFFFFFFF),
            ctypes.c_uint32(int(step_ctr) & 0xFFFFFFFF),
        ]
        _launch(self.backend, self.fn_spawn, (self.clone_count, 1, 1), (128, 1, 1), c_spawn, self.device)

        self.rollout.run(
            self.cached,
            cue_bank=cue_bank,
            action_echo=action_echo,
            perm=perm,
            cues_idx=cues_idx,
            best=best,
            distractor_dir=dist_dir,
            distractor_scale=distractor_scale,
            draws=draws,
            rand_payoff=rand_payoff,
            use_shuffled=use_shuffled,
            return_core_activity=True,
            collect_stats=True,
            zero_outputs=False,
        )

        hist_ptr = self.history_buf.data_ptr() if step_slot >= 0 else 0
        c_sel = [
            ctypes.c_uint64(self.rollout.out_mean_reward.data_ptr()),
            ctypes.c_uint64(self.log_sigmas.data_ptr()),
            ctypes.c_uint64(self.rollout.out_h_abs.data_ptr()),
            ctypes.c_uint64(self.rollout.out_x_abs.data_ptr()),
            ctypes.c_uint64(self.rollout.out_opp_stats.data_ptr()),
            ctypes.c_uint64(self.rollout.out_core_stats.data_ptr()),
            *self._ordered_pop_ptrs(),
            *self._ordered_core_ptrs(),
            ctypes.c_uint64(self.stab_w.data_ptr()),
            ctypes.c_uint64(self.stab_u.data_ptr()),
            ctypes.c_uint64(self.state_f.data_ptr()),
            ctypes.c_uint64(self.state_i.data_ptr()),
            ctypes.c_uint64(hist_ptr),
            ctypes.c_int(self.clone_count),
            ctypes.c_int(1 if blind_mode else 0),
            ctypes.c_int(int(step_slot)),
        ]
        _launch(self.backend, self.fn_select, (1, 1, 1), (128, 1, 1), c_sel, self.device)

    @torch.no_grad()
    def step_once(self, lineage, world, ep: dict) -> dict:
        prev_commits = int(lineage.commits)
        self.load_from_lineage(lineage)
        era = str(ep["era"])
        perm = world.perm_era3b if (era == "era3b" and world.perm_era3b is not None) else world.identity_perm
        step_id = int(lineage.steps)
        mut_seed = int(getattr(lineage, "_cuda_mut_seed", 0x9E3779B9))
        self._launch_step_kernels(
            world.cues[era],
            world.action_echo,
            perm,
            ep["cues_idx"],
            ep["best"],
            ep["distractor_dir"],
            float(ep["distractor_scale"]),
            ep["draws"],
            ep["rand_payoff"],
            bool(ep["shuffled_reward"]),
            enable_growth=lineage.enable_growth,
            blind_mode=lineage.blind_mode,
            stability_strength=lineage.stability_strength,
            rng_seed=mut_seed,
            step_ctr=step_id,
            step_slot=0,
        )
        self.sync_to_lineage(lineage)
        row = self.history_buf[0].tolist()
        core_acc = float(row[0])
        core_r = 2.0 * core_acc - 1.0
        committed = bool(lineage.blind_mode or (lineage.commits > prev_commits))
        if committed:
            post_r = float(
                self.rollout.out_mean_reward[1].item()
                if lineage.blind_mode
                else self.rollout.out_mean_reward[1:].max().item()
            )
        else:
            post_r = core_r
        active_n = lineage.active_node_count()
        nm = lineage.core["node_mask"] > 0.5
        active_edges = int(((lineage.core["M"] > 0.5) & (nm[:, None] & nm[None, :])).sum().item())
        ports = int(lineage.core["U"].shape[-1])
        params = active_edges + active_n * (ports + 6) + 2 * ports + 4
        return {
            "core_reward": core_r,
            "accuracy": core_acc,
            "opp_acc": float(row[1]),
            "post_reward": post_r,
            "committed": committed,
            "sigma": float(torch.exp(self.state_f[0]).item()),
            "active_nodes": active_n,
            "active_edges": active_edges,
            "params": params,
            "core_mean_g": float(row[2]),
            "core_std_m": float(row[3]),
            "core_F_norm": float(row[4]),
        }

    @torch.no_grad()
    def run_phase(
        self,
        lineage,
        world,
        era: str,
        gens: int,
        *,
        shuffled_reward: bool = False,
        ep_seed: int = 10000,
    ) -> tuple[list[float], list[float], dict]:
        """Execute an entire era (`gens` generations) asynchronously on GPU with ONE sync at the end."""
        if gens <= 0:
            return [], [], {}
        if gens > int(self.history_buf.shape[0]):
            self.history_buf = torch.empty((gens, 5), device=self.device, dtype=torch.float32)

        self.load_from_lineage(lineage)
        perm = (world.perm_era3b if (era == "era3b" and world.perm_era3b is not None) else world.identity_perm).to(
            device=self.device, dtype=torch.int32
        ).contiguous()
        cue_bank = world.cues[era].to(device=self.device, dtype=torch.float32).contiguous()
        action_echo = world.action_echo.to(device=self.device, dtype=torch.float32).contiguous()
        mut_seed = int(getattr(lineage, "_cuda_mut_seed", 0x9E3779B9))
        base_step = int(lineage.steps)
        era_off = {"era1": 0, "era2": 10000, "era3": 20000, "era3b": 30000}.get(era, 40000)

        for g in range(gens):
            step_id = base_step + g
            ep = self.sample_episodes(era, self.batch_lives, seed=ep_seed + era_off, step_ctr=step_id)
            self._launch_step_kernels(
                cue_bank,
                action_echo,
                perm,
                ep["cues_idx"],
                ep["best"],
                ep["distractor_dir"],
                float(ep["distractor_scale"]),
                ep["draws"],
                ep["rand_payoff"],
                bool(shuffled_reward),
                enable_growth=lineage.enable_growth,
                blind_mode=lineage.blind_mode,
                stability_strength=lineage.stability_strength,
                rng_seed=mut_seed,
                step_ctr=step_id,
                step_slot=g,
            )

        self.sync_to_lineage(lineage)
        hist_np = self.history_buf[:gens].cpu().numpy()
        acc_curve = hist_np[:, 0].astype(float).tolist()
        opp_curve = hist_np[:, 1].astype(float).tolist()
        last = hist_np[-1]
        active_n = lineage.active_node_count()
        nm = lineage.core["node_mask"] > 0.5
        active_edges = int(((lineage.core["M"] > 0.5) & (nm[:, None] & nm[None, :])).sum().item())
        ports = int(lineage.core["U"].shape[-1])
        params = active_edges + active_n * (ports + 6) + 2 * ports + 4
        last_info = {
            "core_reward": 2.0 * float(last[0]) - 1.0,
            "accuracy": float(last[0]),
            "opp_acc": float(last[1]),
            "core_mean_g": float(last[2]),
            "core_std_m": float(last[3]),
            "core_F_norm": float(last[4]),
            "active_nodes": active_n,
            "active_edges": active_edges,
            "params": params,
            "commits": lineage.commits,
            "births": lineage.births,
            "sigma": float(torch.exp(self.state_f[0]).item()),
        }
        return acc_curve, opp_curve, last_info


def _multi_action_kernel_source(
    n_dim: int,
    ports_dim: int,
    action_dim: int,
    key_is_relu: int,
    plastic: int,
    dopamine_gated: int,
    continuous_mode: int,
    with_probe: int = 0,
    efference_rule: int = 0,
) -> bytes:
    if not 2 <= n_dim <= 32:
        raise ValueError(f"n_dim must satisfy 2 <= n_dim <= 32, got {n_dim}")
    if not 2 <= ports_dim <= 16:
        raise ValueError(f"ports_dim must satisfy 2 <= ports_dim <= 16, got {ports_dim}")
    if not 2 <= action_dim <= min(8, n_dim):
        raise ValueError(f"action_dim must satisfy 2 <= action_dim <= min(8, {n_dim}), got {action_dim}")
    if continuous_mode and action_dim != 2:
        raise ValueError(f"continuous_mode requires action_dim=2, got {action_dim}")
    w_lanes = 16 if n_dim <= 16 else 32
    blk_threads = 128
    subwarps = blk_threads // w_lanes
    use_w_reg = 0 if (with_probe and plastic and (not dopamine_gated) and n_dim > 16) else 1

    header = f"""
#define N_DIM {int(n_dim)}
#define PORTS_DIM {int(ports_dim)}
#define ACTION_DIM {int(action_dim)}
#define W_LANES {w_lanes}
#define BLK_THREADS {blk_threads}
#define SUBWARPS {subwarps}
#define LIVES_PER_BLK {subwarps}
#define KEY_IS_RELU {int(key_is_relu)}
#define PLASTIC {int(plastic)}
#define DOPAMINE_GATED {int(dopamine_gated)}
#define CONT_MODE {int(continuous_mode)}
#define WITH_PROBE {int(with_probe)}
#define EFF_RULE {int(efference_rule)}
#define USE_W_REG {use_w_reg}
#define PROMPT_TICKS 8
#define FB_TICKS 16
#define EPS_VAL 1e-4f
#define LOGIT_CAP_VAL 6.0f
#define EXP_CLAMP_EPS 1e-12f

__device__ __forceinline__ float dev_sigmoid(float x) {{
    return 1.0f / (1.0f + expf(-x));
}}

__device__ __forceinline__ float subwarp_sum(unsigned mask, float v) {{
#if W_LANES == 32
    v += __shfl_xor_sync(mask, v, 16, 32);
#endif
    v += __shfl_xor_sync(mask, v, 8, W_LANES);
    v += __shfl_xor_sync(mask, v, 4, W_LANES);
    v += __shfl_xor_sync(mask, v, 2, W_LANES);
    v += __shfl_xor_sync(mask, v, 1, W_LANES);
    return v;
}}
"""

    body = r"""
extern "C" __global__ void fused_multi_action_rollout(
    const float* __restrict__ w_eff,      // (K, N, N)
    const float* __restrict__ u_eff,      // (K, N, P)
    const float* __restrict__ b,          // (K, N)
    const float* __restrict__ tau,        // (K, N)
    const float* __restrict__ lam,        // (K, N)
    const float* __restrict__ alpha,      // (K, N)
    const float* __restrict__ eta,        // (K,)
    const float* __restrict__ gain,       // (K,)
    const float* __restrict__ nm,         // (K, N)
    const float* __restrict__ w_gate_h,   // (K, N)
    const float* __restrict__ w_gate_x,   // (K, P)
    const float* __restrict__ b_gate,     // (K,)
    const float* __restrict__ w_mod_h,    // (K, N)
    const float* __restrict__ w_mod_x,    // (K, P)
    const float* __restrict__ b_mod,      // (K,)
    const int*   __restrict__ port_perm,  // (P,) or nullptr
    const int*   __restrict__ action_perm,// (A,) or nullptr
    const float* __restrict__ prompt_x,   // (L_all, V, 8, P)
    const float* __restrict__ fb_base_x,  // (L_all, V, 16, P)
    const int*   __restrict__ e_ticks,    // (L_all, V)
    const int*   __restrict__ best_act,   // (L_all, V) or nullptr
    const float* __restrict__ target_vec, // (L_all, V, 2) or nullptr
    const float* __restrict__ draws,      // (L_all, V, 2)
    const int*   __restrict__ life_idx,   // (L,) or nullptr
    float*       __restrict__ out_mean_reward, // (K,) zero-init
    float*       __restrict__ out_mean_g,      // (K,) zero-init
    float*       __restrict__ out_mean_msq,    // (K,) zero-init
    float*       __restrict__ out_mean_fnorm,  // (K,) zero-init
    float*       __restrict__ out_paid,        // (K, L, V) or nullptr
    float*       __restrict__ out_expected,    // (K, L, V) or nullptr
    float*       __restrict__ out_probe,       // (K, 3) or nullptr
    int L, int V, float exploration, int collect_stats, int write_per_visit, int collect_probe
) {
#if USE_W_REG == 0
    __shared__ float sW_T[N_DIM][W_LANES + 1];
#endif
#if PLASTIC && !DOPAMINE_GATED
    __shared__ float sKey[SUBWARPS][W_LANES];
    __shared__ float slam[W_LANES];
    __shared__ float some_lam[W_LANES];
    __shared__ float salpha[W_LANES];
    __shared__ float some_alpha[W_LANES];
    __shared__ float swmh[W_LANES];
    __shared__ float swgx_raw[PORTS_DIM];
    __shared__ float swmx_raw[PORTS_DIM];
    __shared__ float s_bmod;
#endif
#if PLASTIC && DOPAMINE_GATED
    __shared__ float slam[W_LANES];
    __shared__ float some_lam[W_LANES];
    __shared__ float sgamma_e[ACTION_DIM];
    __shared__ float snm_eff[ACTION_DIM];
#endif
#if PLASTIC
    __shared__ float swgh[W_LANES];
    __shared__ float s_eta;
    __shared__ float s_bgate;
#endif
    __shared__ float sU_raw[W_LANES][PORTS_DIM];
    __shared__ float sb[W_LANES];
    __shared__ float stau[W_LANES];
    __shared__ float some_tau[W_LANES];
    __shared__ float snm[W_LANES];
    __shared__ float s_gain;
    __shared__ int s_perm[PORTS_DIM];
    __shared__ int s_act_perm[ACTION_DIM];
    __shared__ float s_x_raw[SUBWARPS][PORTS_DIM];
    __shared__ float s_logits_env[SUBWARPS][ACTION_DIM];
    __shared__ float s_probs_env[SUBWARPS][ACTION_DIM];

    int life_in_blk = threadIdx.x / W_LANES;
    int i = threadIdx.x % W_LANES;
    int k = blockIdx.x;
    int l = blockIdx.y * LIVES_PER_BLK + life_in_blk;

    if (threadIdx.x < PORTS_DIM) {
        s_perm[threadIdx.x] = port_perm ? port_perm[threadIdx.x] : threadIdx.x;
    }
    if (threadIdx.x < ACTION_DIM) {
        s_act_perm[threadIdx.x] = action_perm ? action_perm[threadIdx.x] : threadIdx.x;
    }
    if (threadIdx.x == 0) {
        s_gain = gain[k];
#if PLASTIC
        s_eta = eta[k];
        s_bgate = b_gate[k];
#endif
#if PLASTIC && !DOPAMINE_GATED
        s_bmod = b_mod[k];
#endif
    }
    __syncthreads();

#if USE_W_REG == 0
    for (int idx = threadIdx.x; idx < N_DIM * W_LANES; idx += blockDim.x) {
        int j = idx / W_LANES;
        int r = idx % W_LANES;
        sW_T[j][r] = (r < N_DIM) ? w_eff[(k * N_DIM + r) * N_DIM + j] : 0.0f;
    }
#endif
    for (int idx = threadIdx.x; idx < W_LANES * PORTS_DIM; idx += blockDim.x) {
        int r = idx / PORTS_DIM;
        int q = idx % PORTS_DIM;
        int raw_p = s_perm[q];
        sU_raw[r][raw_p] = (r < N_DIM) ? u_eff[(k * N_DIM + r) * PORTS_DIM + q] : 0.0f;
    }
#if PLASTIC && !DOPAMINE_GATED
    if (threadIdx.x < PORTS_DIM) {
        int raw_p = s_perm[threadIdx.x];
        swgx_raw[raw_p] = w_gate_x[k * PORTS_DIM + threadIdx.x];
        swmx_raw[raw_p] = w_mod_x[k * PORTS_DIM + threadIdx.x];
    }
#endif
    if (threadIdx.x < W_LANES) {
        int ii = threadIdx.x;
        if (ii < N_DIM) {
            int ok = k * N_DIM + ii;
            float t_v = tau[ok];
            sb[ii] = b[ok];
            stau[ii] = t_v;
            some_tau[ii] = 1.0f - t_v;
            snm[ii] = nm[ok];
#if PLASTIC
            float l_v = lam[ok];
            slam[ii] = l_v;
            some_lam[ii] = 1.0f - l_v;
            swgh[ii] = w_gate_h[ok];
#endif
#if PLASTIC && DOPAMINE_GATED
            if (ii < ACTION_DIM) {
                sgamma_e[ii] = 0.5f + 0.49f * alpha[ok];
                snm_eff[ii] = nm[ok];
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a_v = alpha[ok];
            salpha[ii] = a_v;
            some_alpha[ii] = 1.0f - a_v;
            swmh[ii] = w_mod_h[ok];
#endif
        } else {
            sb[ii] = 0.0f;
            stau[ii] = 0.0f;
            some_tau[ii] = 0.0f;
            snm[ii] = 0.0f;
#if PLASTIC
            slam[ii] = 0.0f;
            some_lam[ii] = 0.0f;
            swgh[ii] = 0.0f;
#endif
#if PLASTIC && !DOPAMINE_GATED
            salpha[ii] = 0.0f;
            some_alpha[ii] = 0.0f;
            swmh[ii] = 0.0f;
#endif
        }
    }
    __syncthreads();
    if (l >= L) return;

#if W_LANES == 16
    unsigned mask = (life_in_blk & 1) ? 0xffff0000u : 0x0000ffffu;
    int lane_base = (threadIdx.x & 16);
#else
    unsigned mask = 0xffffffffu;
    int lane_base = 0;
#endif

#if USE_W_REG
    float wrow[N_DIM];
    #pragma unroll
    for (int j = 0; j < N_DIM; ++j) {
        wrow[j] = (i < N_DIM) ? w_eff[(k * N_DIM + i) * N_DIM + j] : 0.0f;
    }
#endif

    float h = 0.0f;
#if PLASTIC && DOPAMINE_GATED
    float h_bar = 0.0f;
    float ke = 0.0f;
    float f_act[ACTION_DIM];
    float ep_val[ACTION_DIM];
    #pragma unroll
    for (int m = 0; m < ACTION_DIM; ++m) {
        f_act[m] = 0.0f;
        ep_val[m] = 0.0f;
    }
#elif PLASTIC && !DOPAMINE_GATED
    float h_bar = 0.0f;
    float frow[N_DIM];
    #pragma unroll
    for (int j = 0; j < N_DIM; ++j) frow[j] = 0.0f;
#endif

    int l_src = life_idx ? life_idx[l] : l;
    float l_paid_sum = 0.0f;
    float l_g_sum = 0.0f;
    float l_msq_sum = 0.0f;
    float my_tau = stau[i], my_om_tau = some_tau[i], my_nm = snm[i], my_b = sb[i];
#if PLASTIC
    float my_lam = slam[i], my_om_lam = some_lam[i], my_wgh = swgh[i];
#endif
#if PLASTIC && !DOPAMINE_GATED
    float my_alpha = salpha[i], my_om_alpha = some_alpha[i], my_wmh = swmh[i];
#endif

    for (int visit = 0; visit < V; ++visit) {
        int lv = l_src * V + visit;
        int lv_out = l * V + visit;
#if PLASTIC && !DOPAMINE_GATED
        float gp_acc = 0.0f, mp_acc = 0.0f;
#endif

        for (int tp = 0; tp < PROMPT_TICKS; ++tp) {
            if (i < PORTS_DIM) {
                s_x_raw[life_in_blk][i] = prompt_x[((size_t)lv * PROMPT_TICKS + tp) * PORTS_DIM + i];
            }
            __syncwarp(mask);

            float ux = 0.0f;
            #pragma unroll
            for (int p = 0; p < PORTS_DIM; ++p) {
                ux = fmaf(sU_raw[i][p], s_x_raw[life_in_blk][p], ux);
            }
            float wh = 0.0f, fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = subwarp_sum(mask, a * a);
            float inv = rsqrtf(nsq + EPS_VAL);
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) {
                float fcm = subwarp_sum(mask, f_act[m] * a) * inv;
                if (i == m) fast_cur = fcm;
            }
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
#if USE_W_REG
                wh = fmaf(wrow[j], hj, wh);
#else
                wh = fmaf(sW_T[j][i], hj, wh);
#endif
            }
#elif PLASTIC && !DOPAMINE_GATED
            float gx = 0.0f, mx = 0.0f;
            #pragma unroll
            for (int p = 0; p < PORTS_DIM; ++p) {
                float xp = s_x_raw[life_in_blk][p];
                gx = fmaf(swgx_raw[p], xp, gx);
                mx = fmaf(swmx_raw[p], xp, mx);
            }
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = subwarp_sum(mask, a * a);
            float inv = rsqrtf(nsq + EPS_VAL);
            sKey[life_in_blk][i] = a * inv;
            __syncwarp(mask);
            float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
                float aj = KEY_IS_RELU ? fmaxf(hj, 0.0f) : hj;
#if USE_W_REG
                wh = fmaf(wrow[j], hj, wh);
#else
                wh = fmaf(sW_T[j][i], hj, wh);
#endif
                fast_cur = fmaf(frow[j], aj, fast_cur);
            }
            fast_cur *= inv;
#else
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
#if USE_W_REG
                wh = fmaf(wrow[j], hj, wh);
#else
                wh = fmaf(sW_T[j][i], hj, wh);
#endif
            }
#endif
            float pre_act = wh + fast_cur + ux + my_b;
            h = (my_om_tau * h + my_tau * tanhf(pre_act)) * my_nm;
#if PLASTIC && DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
#elif PLASTIC && !DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
            float gh_dot = subwarp_sum(mask, h * my_wgh);
            float mh_dot = subwarp_sum(mask, h * my_wmh);
            float gate = dev_sigmoid(gh_dot + gx + s_bgate);
            float mod = tanhf(mh_dot + mx + s_bmod);
            float post = my_alpha * h + my_om_alpha * h_bar;
            float target = comp_c * s_eta * mod * post;
            float err = gate * (target - fast_cur);
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                frow[j] = fmaf(err, sKey[life_in_blk][j], frow[j]);
            }
            if (collect_stats) { gp_acc += gate; mp_acc += mod * mod; }
#endif
        }

        if (i < ACTION_DIM) {
#if CONT_MODE == 0
            float zc = LOGIT_CAP_VAL * tanhf((s_gain * h) / LOGIT_CAP_VAL);
#else
            float zc = tanhf(s_gain * h);
#endif
            s_logits_env[life_in_blk][s_act_perm[i]] = zc;
        }
        __syncwarp(mask);

        float paid = 0.0f;
        float expected_val = 0.0f;
        if (i == 0) {
#if CONT_MODE == 0
            float zmax = -1e30f;
            for (int a_idx = 0; a_idx < ACTION_DIM; ++a_idx) {
                zmax = fmaxf(zmax, s_logits_env[life_in_blk][a_idx]);
            }
            float expsum = 0.0f;
            for (int a_idx = 0; a_idx < ACTION_DIM; ++a_idx) {
                float e = expf(s_logits_env[life_in_blk][a_idx] - zmax);
                s_probs_env[life_in_blk][a_idx] = e;
                expsum += e;
            }
            float inv_sum = 1.0f / expsum;
            for (int a_idx = 0; a_idx < ACTION_DIM; ++a_idx) {
                s_probs_env[life_in_blk][a_idx] *= inv_sum;
            }
            float uni = exploration / (float)ACTION_DIM;
            float keep = 1.0f - exploration;
            float cdf = 0.0f;
            float u_draw = draws[lv * 2 + 0];
            int act_env = ACTION_DIM - 1;
            for (int a_idx = 0; a_idx < ACTION_DIM - 1; ++a_idx) {
                cdf += keep * s_probs_env[life_in_blk][a_idx] + uni;
                if (u_draw < cdf) {
                    act_env = a_idx;
                    break;
                }
            }
            int true_best = best_act[lv];
            paid = (act_env == true_best) ? 1.0f : -1.0f;
            expected_val = keep * s_probs_env[life_in_blk][true_best] + uni;
            float escale = (float)ACTION_DIM / (float)(ACTION_DIM - 1);
#if EFF_RULE == 1
            float cinv = 1.0f / (float)ACTION_DIM;
            for (int a_idx = 0; a_idx < ACTION_DIM; ++a_idx) {
                float ind = (a_idx == act_env) ? 1.0f : 0.0f;
                s_probs_env[life_in_blk][a_idx] = escale * (ind - cinv);
            }
#else
            for (int a_idx = 0; a_idx < ACTION_DIM; ++a_idx) {
                float ind = (a_idx == act_env) ? 1.0f : 0.0f;
                float p_ex_a = keep * s_probs_env[life_in_blk][a_idx] + uni;
                s_probs_env[life_in_blk][a_idx] = escale * (ind - p_ex_a);
            }
#endif
#else
            float mu0 = s_logits_env[life_in_blk][0];
            float mu1 = s_logits_env[life_in_blk][1];
            float d0 = exploration * draws[lv * 2 + 0];
            float d1 = exploration * draws[lv * 2 + 1];
            float u0 = mu0 + d0;
            float u1 = mu1 + d1;
            float inv_nu = rsqrtf(u0 * u0 + u1 * u1 + 1e-4f);
            float inv_nmu = rsqrtf(mu0 * mu0 + mu1 * mu1 + 1e-4f);
            float tx = target_vec[lv * 2 + 0];
            float ty = target_vec[lv * 2 + 1];
            paid = (u0 * tx + u1 * ty) * inv_nu;
            expected_val = (mu0 * tx + mu1 * ty) * inv_nmu;
#if EFF_RULE == 1
            s_probs_env[life_in_blk][0] = u0 * inv_nu;
            s_probs_env[life_in_blk][1] = u1 * inv_nu;
#else
            float inv_sig = (exploration > 1e-4f) ? (1.0f / exploration) : 0.0f;
            s_probs_env[life_in_blk][0] = d0 * inv_sig;
            s_probs_env[life_in_blk][1] = d1 * inv_sig;
#endif
#endif
            if (write_per_visit) {
                int out_idx = (k * L + l) * V + visit;
                out_paid[out_idx] = paid;
                out_expected[out_idx] = expected_val;
            }
        }
        __syncwarp(mask);
        paid = __shfl_sync(mask, paid, lane_base + 0, 32);
        l_paid_sum += paid;

#if PLASTIC && DOPAMINE_GATED
        float ahb = KEY_IS_RELU ? fmaxf(h_bar, 0.0f) : h_bar;
        float hb_nsq = subwarp_sum(mask, ahb * ahb);
        ke = ahb * rsqrtf(hb_nsq + EPS_VAL);
        #pragma unroll
        for (int c = 0; c < ACTION_DIM; ++c) {
            ep_val[c] = s_probs_env[life_in_blk][s_act_perm[c]] * snm_eff[c];
        }
#endif

        int e_tk = e_ticks[lv];
#if PLASTIC
        float gf_acc = 0.0f, mf_acc = 0.0f;
#if DOPAMINE_GATED
        float r_den = 0.0f;
#endif
#endif

        for (int tp = 0; tp < FB_TICKS; ++tp) {
            int is_dop = (tp == e_tk || tp == e_tk + 1) ? 1 : 0;
            if (i < PORTS_DIM) {
                float x_val = fb_base_x[((size_t)lv * FB_TICKS + tp) * PORTS_DIM + i];
                if (is_dop) {
                    if (i == 2 && paid > 0.0f) x_val += paid;
                    if (i == 3 && paid < 0.0f) x_val += -paid;
                }
                s_x_raw[life_in_blk][i] = x_val;
            }
            __syncwarp(mask);

            float ux = 0.0f;
            #pragma unroll
            for (int p = 0; p < PORTS_DIM; ++p) {
                ux = fmaf(sU_raw[i][p], s_x_raw[life_in_blk][p], ux);
            }
            float wh = 0.0f, fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = subwarp_sum(mask, a * a);
            float inv = rsqrtf(nsq + EPS_VAL);
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) {
                float fcm = subwarp_sum(mask, f_act[m] * a) * inv;
                if (i == m) fast_cur = fcm;
            }
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
#if USE_W_REG
                wh = fmaf(wrow[j], hj, wh);
#else
                wh = fmaf(sW_T[j][i], hj, wh);
#endif
            }
#elif PLASTIC && !DOPAMINE_GATED
            float gx = 0.0f, mx = 0.0f;
            #pragma unroll
            for (int p = 0; p < PORTS_DIM; ++p) {
                float xp = s_x_raw[life_in_blk][p];
                gx = fmaf(swgx_raw[p], xp, gx);
                mx = fmaf(swmx_raw[p], xp, mx);
            }
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = subwarp_sum(mask, a * a);
            float inv = rsqrtf(nsq + EPS_VAL);
            sKey[life_in_blk][i] = a * inv;
            __syncwarp(mask);
            float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
                float aj = KEY_IS_RELU ? fmaxf(hj, 0.0f) : hj;
#if USE_W_REG
                wh = fmaf(wrow[j], hj, wh);
#else
                wh = fmaf(sW_T[j][i], hj, wh);
#endif
                fast_cur = fmaf(frow[j], aj, fast_cur);
            }
            fast_cur *= inv;
#else
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                float hj = __shfl_sync(mask, h, lane_base + j, 32);
#if USE_W_REG
                wh = fmaf(wrow[j], hj, wh);
#else
                wh = fmaf(sW_T[j][i], hj, wh);
#endif
            }
#endif
            float pre_act = wh + fast_cur + ux + my_b;
            h = (my_om_tau * h + my_tau * tanhf(pre_act)) * my_nm;
#if PLASTIC && DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) ep_val[m] *= sgamma_e[m];
            if (is_dop) {
                float gh_dot = subwarp_sum(mask, h * my_wgh);
                float r_abs = fabsf(paid);
                float gate = r_abs * dev_sigmoid(gh_dot + s_bgate);
                #pragma unroll
                for (int m = 0; m < ACTION_DIM; ++m) {
                    float fke_m = subwarp_sum(mask, f_act[m] * ke);
                    float err_m = gate * (s_eta * paid * ep_val[m] - fke_m);
                    f_act[m] = fmaf(err_m, ke, f_act[m]);
                    ep_val[m] *= (1.0f - gate);
                }
                if (collect_stats) { gf_acc += gate; mf_acc += paid * paid; r_den += r_abs; }
            }
#elif PLASTIC && !DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
            float gh_dot = subwarp_sum(mask, h * my_wgh);
            float mh_dot = subwarp_sum(mask, h * my_wmh);
            float gate = dev_sigmoid(gh_dot + gx + s_bgate);
            float mod = tanhf(mh_dot + mx + s_bmod);
            float post = my_alpha * h + my_om_alpha * h_bar;
            float target = comp_c * s_eta * mod * post;
            float err = gate * (target - fast_cur);
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) {
                frow[j] = fmaf(err, sKey[life_in_blk][j], frow[j]);
            }
            if (collect_stats) { gf_acc += gate; mf_acc += mod * mod; }
#endif
        }

#if PLASTIC
        if (collect_stats) {
#if DOPAMINE_GATED
            float denom = fmaxf(r_den, 1e-6f);
            l_g_sum += gf_acc / denom;
            l_msq_sum += mf_acc / denom;
#else
            l_g_sum += 0.5f * (gp_acc / (float)PROMPT_TICKS + gf_acc / (float)FB_TICKS);
            l_msq_sum += 0.5f * (mp_acc / (float)PROMPT_TICKS + mf_acc / (float)FB_TICKS);
#endif
        }
#endif
    }

#if PLASTIC
    float f_row_sq = 0.0f;
    if (collect_stats) {
#if DOPAMINE_GATED
        #pragma unroll
        for (int m = 0; m < ACTION_DIM; ++m) f_row_sq = fmaf(f_act[m], f_act[m], f_row_sq);
#else
        #pragma unroll
        for (int j = 0; j < N_DIM; ++j) f_row_sq = fmaf(frow[j], frow[j], f_row_sq);
#endif
        f_row_sq = subwarp_sum(mask, f_row_sq);
    }
#endif

    if (i == 0) {
        float lv_inv = 1.0f / (float)(L * V);
        atomicAdd(&out_mean_reward[k], l_paid_sum * lv_inv);
#if PLASTIC
        if (collect_stats) {
            float l_inv = 1.0f / (float)L;
            atomicAdd(&out_mean_g[k], l_g_sum * (1.0f / (float)(L * V)));
            atomicAdd(&out_mean_msq[k], l_msq_sum * (1.0f / (float)(L * V)));
            atomicAdd(&out_mean_fnorm[k], sqrtf(fmaxf(f_row_sq, 0.0f)) * l_inv);
        }
#endif
    }

#if WITH_PROBE
    if (collect_probe && out_probe) {
        int lv_last = l_src * V + (V - 1);
        for (int side = 0; side < 3; ++side) {
            float hp = (side == 2) ? 0.0f : h;
#if PLASTIC && DOPAMINE_GATED
            float fp_act[ACTION_DIM];
            #pragma unroll
            for (int m = 0; m < ACTION_DIM; ++m) fp_act[m] = (side == 1) ? 0.0f : f_act[m];
#elif PLASTIC && !DOPAMINE_GATED
            float hbp = (side == 2) ? 0.0f : h_bar;
            float fp[N_DIM];
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) fp[j] = (side == 1) ? 0.0f : frow[j];
#endif
            for (int tp = 0; tp < PROMPT_TICKS; ++tp) {
                if (i < PORTS_DIM) {
                    s_x_raw[life_in_blk][i] = prompt_x[((size_t)lv_last * PROMPT_TICKS + tp) * PORTS_DIM + i];
                }
                __syncwarp(mask);
                float ux = 0.0f;
                #pragma unroll
                for (int p = 0; p < PORTS_DIM; ++p) ux = fmaf(sU_raw[i][p], s_x_raw[life_in_blk][p], ux);
                float wh = 0.0f, fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
                float a = KEY_IS_RELU ? fmaxf(hp, 0.0f) : hp;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                #pragma unroll
                for (int m = 0; m < ACTION_DIM; ++m) {
                    float fcm = subwarp_sum(mask, fp_act[m] * a) * inv;
                    if (i == m) fast_cur = fcm;
                }
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) {
                    float hj = __shfl_sync(mask, hp, lane_base + j, 32);
#if USE_W_REG
                    wh = fmaf(wrow[j], hj, wh);
#else
                    wh = fmaf(sW_T[j][i], hj, wh);
#endif
                }
#elif PLASTIC && !DOPAMINE_GATED
                float gx = 0.0f, mx = 0.0f;
                #pragma unroll
                for (int p = 0; p < PORTS_DIM; ++p) {
                    float xp = s_x_raw[life_in_blk][p];
                    gx = fmaf(swgx_raw[p], xp, gx);
                    mx = fmaf(swmx_raw[p], xp, mx);
                }
                float a = KEY_IS_RELU ? fmaxf(hp, 0.0f) : hp;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                sKey[life_in_blk][i] = a * inv;
                __syncwarp(mask);
                float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) {
                    float hj = __shfl_sync(mask, hp, lane_base + j, 32);
                    float aj = KEY_IS_RELU ? fmaxf(hj, 0.0f) : hj;
#if USE_W_REG
                    wh = fmaf(wrow[j], hj, wh);
#else
                    wh = fmaf(sW_T[j][i], hj, wh);
#endif
                    fast_cur = fmaf(fp[j], aj, fast_cur);
                }
                fast_cur *= inv;
#else
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) {
                    float hj = __shfl_sync(mask, hp, lane_base + j, 32);
#if USE_W_REG
                    wh = fmaf(wrow[j], hj, wh);
#else
                    wh = fmaf(sW_T[j][i], hj, wh);
#endif
                }
#endif
                hp = (my_om_tau * hp + my_tau * tanhf(wh + fast_cur + ux + my_b)) * my_nm;
#if PLASTIC && !DOPAMINE_GATED
                hbp = (my_lam * hbp + my_om_lam * hp) * my_nm;
                float gate = dev_sigmoid(subwarp_sum(mask, hp * my_wgh) + gx + s_bgate);
                float mod = tanhf(subwarp_sum(mask, hp * my_wmh) + mx + s_bmod);
                float target = comp_c * s_eta * mod * (my_alpha * hp + my_om_alpha * hbp);
                float err = gate * (target - fast_cur);
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) fp[j] = fmaf(err, sKey[life_in_blk][j], fp[j]);
#endif
            }
            if (i < ACTION_DIM) {
#if CONT_MODE == 0
                s_logits_env[life_in_blk][s_act_perm[i]] = LOGIT_CAP_VAL * tanhf((s_gain * hp) / LOGIT_CAP_VAL);
#else
                s_logits_env[life_in_blk][s_act_perm[i]] = tanhf(s_gain * hp);
#endif
            }
            __syncwarp(mask);
            if (i == 0) {
#if CONT_MODE == 0
                float zmax = -1e30f;
                for (int a_idx = 0; a_idx < ACTION_DIM; ++a_idx) zmax = fmaxf(zmax, s_logits_env[life_in_blk][a_idx]);
                float expsum = 0.0f;
                for (int a_idx = 0; a_idx < ACTION_DIM; ++a_idx) {
                    float e = expf(s_logits_env[life_in_blk][a_idx] - zmax);
                    s_probs_env[life_in_blk][a_idx] = e;
                    expsum += e;
                }
                float p_best = s_probs_env[life_in_blk][best_act[lv_last]] / expsum;
                atomicAdd(&out_probe[k * 3 + side], p_best / (float)L);
#else
                float mu0 = s_logits_env[life_in_blk][0];
                float mu1 = s_logits_env[life_in_blk][1];
                float inv_nmu = rsqrtf(mu0 * mu0 + mu1 * mu1 + 1e-4f);
                float align = (mu0 * target_vec[lv_last * 2 + 0] + mu1 * target_vec[lv_last * 2 + 1]) * inv_nmu;
                atomicAdd(&out_probe[k * 3 + side], align / (float)L);
#endif
            }
            __syncwarp(mask);
        }
    }
#endif
}
"""
    return (header + body).encode("utf8")


def cuda_multi_action_available(
    device: torch.device | str | None = None,
    width: int = 16,
    ports_dim: int = 16,
    action_dim: int = 4,
    continuous_mode: bool = False,
) -> bool:
    """Return True if Stage 2 general multi-action NVRTC kernels can compile on `device`."""
    if not torch.cuda.is_available() or int(width) > 32 or int(width) < 2:
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    try:
        _get_nvrtc_backend().get_multi_action_function(
            dev, int(width), int(ports_dim), int(action_dim), 1, 1, 1, 1 if continuous_mode else 0, 0
        )
        return True
    except Exception:
        return False


class FusedMultiActionRunner:
    """NVRTC register-resident runner for discrete A-action & 2D continuous worlds."""

    def __init__(
        self,
        width: int,
        ports_dim: int,
        action_dim: int,
        k_pop: int,
        *,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        continuous_mode: bool = False,
        with_probe: bool = False,
        efference_rule: str = "residual",
        device: torch.device,
    ):
        if efference_rule not in ("residual", "executed"):
            raise ValueError(f"Unsupported efference_rule {efference_rule!r}")
        self.width = int(width)
        self.ports_dim = int(ports_dim)
        self.action_dim = int(action_dim)
        self.max_n = 16 if self.width <= 16 else 32
        self.lives_per_blk = 128 // self.max_n
        self.k_pop = int(k_pop)
        self.key_is_relu = 1 if key_mode == "relu" else 0
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.continuous_mode = 1 if continuous_mode else 0
        self.with_probe = 1 if with_probe else 0
        self.efference_rule = 1 if efference_rule == "executed" else 0
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_ma = self.backend.get_multi_action_function(
            self.device,
            self.width,
            self.ports_dim,
            self.action_dim,
            self.key_is_relu,
            self.plastic,
            self.dopamine_gated,
            self.continuous_mode,
            self.with_probe,
            self.efference_rule,
        )
        self.out_mean_reward = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_mean_g = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_mean_msq = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_mean_fnorm = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self._batch_cache: dict[int, tuple[torch.Tensor, ...]] = {}

    def _prepare_batch(self, batch_data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        key = id(batch_data["prompt_x"])
        entry = self._batch_cache.get(key)
        if entry is not None and entry[0].shape[0] == batch_data["prompt_x"].shape[0] and entry[0].device == self.device:
            return entry
        prep = (
            batch_data["prompt_x"].to(device=self.device, dtype=torch.float32).contiguous(),
            batch_data["fb_base_x"].to(device=self.device, dtype=torch.float32).contiguous(),
            batch_data["e_ticks"].to(device=self.device, dtype=torch.int32).contiguous(),
            batch_data["best_act"].to(device=self.device, dtype=torch.int32).contiguous()
            if "best_act" in batch_data
            else torch.empty(0, device=self.device, dtype=torch.int32),
            batch_data["target_vec"].to(device=self.device, dtype=torch.float32).contiguous()
            if "target_vec" in batch_data
            else torch.empty(0, device=self.device, dtype=torch.float32),
            batch_data["draws"].to(device=self.device, dtype=torch.float32).contiguous(),
        )
        if len(self._batch_cache) < 16:
            self._batch_cache[key] = prep
        return prep

    @torch.no_grad()
    def run(
        self,
        cached: tuple[torch.Tensor, ...],
        batch_data: dict[str, torch.Tensor],
        *,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        exploration: float = 0.0,
        collect_stats: bool = True,
        write_per_visit: bool = False,
        collect_probe: bool = False,
        life_indices: torch.Tensor | None = None,
        zero_outputs: bool = True,
    ) -> dict[str, torch.Tensor]:
        dev = self.device
        params = _unpack_cached(cached)
        prompt_x, fb_base_x, e_ticks, best_act, target_vec, draws = self._prepare_batch(batch_data)
        perm_p = port_perm.to(device=dev, dtype=torch.int32).contiguous() if port_perm is not None else None
        perm_a = action_perm.to(device=dev, dtype=torch.int32).contiguous() if action_perm is not None else None
        lidx_i32 = life_indices.to(device=dev, dtype=torch.int32).contiguous() if life_indices is not None else None

        lives = int(lidx_i32.numel()) if lidx_i32 is not None else int(prompt_x.shape[0])
        visits = int(prompt_x.shape[1])
        cur_k = int(params[0].shape[0])
        if cur_k > int(self.out_mean_reward.numel()):
            self.k_pop = cur_k
            self.out_mean_reward = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_mean_g = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_mean_msq = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_mean_fnorm = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
        rew_buf = self.out_mean_reward[:cur_k]
        g_buf = self.out_mean_g[:cur_k]
        msq_buf = self.out_mean_msq[:cur_k]
        fn_buf = self.out_mean_fnorm[:cur_k]
        if zero_outputs:
            rew_buf.zero_()
            if collect_stats:
                g_buf.zero_()
                msq_buf.zero_()
                fn_buf.zero_()

        out_paid = torch.empty((cur_k, lives, visits), device=dev, dtype=torch.float32) if write_per_visit else None
        out_expected = torch.empty((cur_k, lives, visits), device=dev, dtype=torch.float32) if write_per_visit else None
        out_probe = None
        if collect_probe:
            if not self.with_probe:
                raise RuntimeError("FusedMultiActionRunner was constructed with with_probe=False")
            out_probe = torch.zeros((cur_k, 3), device=dev, dtype=torch.float32)

        c_args = [
            *[ctypes.c_uint64(t.data_ptr()) for t in params],
            ctypes.c_uint64(perm_p.data_ptr() if perm_p is not None else 0),
            ctypes.c_uint64(perm_a.data_ptr() if perm_a is not None else 0),
            ctypes.c_uint64(prompt_x.data_ptr()),
            ctypes.c_uint64(fb_base_x.data_ptr()),
            ctypes.c_uint64(e_ticks.data_ptr()),
            ctypes.c_uint64(best_act.data_ptr() if best_act.numel() > 0 else 0),
            ctypes.c_uint64(target_vec.data_ptr() if target_vec.numel() > 0 else 0),
            ctypes.c_uint64(draws.data_ptr()),
            ctypes.c_uint64(lidx_i32.data_ptr() if lidx_i32 is not None else 0),
            ctypes.c_uint64(rew_buf.data_ptr()),
            ctypes.c_uint64(g_buf.data_ptr()),
            ctypes.c_uint64(msq_buf.data_ptr()),
            ctypes.c_uint64(fn_buf.data_ptr()),
            ctypes.c_uint64(out_paid.data_ptr() if out_paid is not None else 0),
            ctypes.c_uint64(out_expected.data_ptr() if out_expected is not None else 0),
            ctypes.c_uint64(out_probe.data_ptr() if out_probe is not None else 0),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_float(float(exploration)),
            ctypes.c_int(1 if collect_stats else 0),
            ctypes.c_int(1 if write_per_visit else 0),
            ctypes.c_int(1 if collect_probe else 0),
        ]
        grid_y = (lives + self.lives_per_blk - 1) // self.lives_per_blk
        _launch(self.backend, self.fn_ma, (cur_k, grid_y, 1), (128, 1, 1), c_args, dev)

        out: dict[str, torch.Tensor] = {"mean_reward": rew_buf}
        if collect_stats:
            out["mean_g"] = g_buf
            out["std_m"] = torch.sqrt(msq_buf.clamp_min(0.0)) if self.plastic else torch.zeros_like(msq_buf)
            out["mean_F_norm"] = fn_buf
        if write_per_visit:
            out["paid"] = out_paid  # type: ignore[assignment]
            out["expected"] = out_expected  # type: ignore[assignment]
        if out_probe is not None:
            out["probe"] = out_probe
        return out


class FusedGeneralNESRunner:
    """Zero-allocation, zero-sync Rank-NES + Adam engine for Stage 2 discrete & continuous worlds."""

    def __init__(
        self,
        width: int,
        ports_dim: int,
        action_dim: int,
        k_pop: int,
        *,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        continuous_mode: bool = False,
        efference_rule: str = "residual",
        seed: int = 0,
        device: torch.device,
    ):
        if k_pop > 1024 or k_pop % 2 != 0:
            raise ValueError(f"FusedGeneralNESRunner requires even k_pop <= 1024, got {k_pop}")
        self.width = int(width)
        self.ports_dim = int(ports_dim)
        self.action_dim = int(action_dim)
        self.k_pop = int(k_pop)
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.seed = int(seed) & 0xFFFFFFFF
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_scatter, self.fn_step = self.backend.get_nes_functions(
            self.device, self.width, self.plastic, self.dopamine_gated, ports_dim=self.ports_dim
        )
        self.rollout = FusedMultiActionRunner(
            self.width,
            self.ports_dim,
            self.action_dim,
            self.k_pop,
            key_mode=key_mode,
            plastic=plastic,
            dopamine_gated=dopamine_gated,
            continuous_mode=continuous_mode,
            with_probe=False,
            efference_rule=efference_rule,
            device=self.device,
        )
        dev = self.device
        n = self.width
        p = self.ports_dim
        k = self.k_pop
        self.cached: tuple[torch.Tensor, ...] = (
            torch.empty((k, n, n), device=dev, dtype=torch.float32),
            torch.empty((k, n, p), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, p), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, p), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
        )

    @torch.no_grad()
    def step_generation(
        self,
        center: torch.Tensor,
        m_adam: torch.Tensor,
        v_adam: torch.Tensor,
        m_mask: torch.Tensor,
        node_mask: torch.Tensor,
        train_all: dict[str, torch.Tensor],
        life_indices: torch.Tensor | None,
        *,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        exploration: float = 0.0,
        sigma: float,
        lr: float,
        weight_decay: float,
        gen_idx: int,
        collect_stats: bool = False,
    ) -> dict[str, torch.Tensor]:
        c_scatter = [
            ctypes.c_uint64(center.data_ptr()),
            ctypes.c_uint64(m_mask.data_ptr()),
            ctypes.c_uint64(node_mask.data_ptr()),
            *[ctypes.c_uint64(t.data_ptr()) for t in self.cached],
            ctypes.c_uint64(self.rollout.out_mean_reward.data_ptr()),
            ctypes.c_uint64(self.rollout.out_mean_g.data_ptr() if collect_stats else 0),
            ctypes.c_uint64(self.rollout.out_mean_msq.data_ptr() if collect_stats else 0),
            ctypes.c_uint64(self.rollout.out_mean_fnorm.data_ptr() if collect_stats else 0),
            ctypes.c_int(self.k_pop),
            ctypes.c_float(float(sigma)),
            ctypes.c_uint32(self.seed),
            ctypes.c_uint32(int(gen_idx)),
            ctypes.c_int(1 if collect_stats else 0),
        ]
        _launch(self.backend, self.fn_scatter, (self.k_pop, 1, 1), (128, 1, 1), c_scatter, self.device)
        out = self.rollout.run(
            self.cached,
            train_all,
            port_perm=port_perm,
            action_perm=action_perm,
            exploration=exploration,
            collect_stats=collect_stats,
            life_indices=life_indices,
            zero_outputs=False,
        )
        inv_bc1 = 1.0 / (1.0 - 0.9 ** int(gen_idx))
        inv_bc2 = 1.0 / (1.0 - 0.999 ** int(gen_idx))
        c_step = [
            ctypes.c_uint64(out["mean_reward"].data_ptr()),
            ctypes.c_uint64(center.data_ptr()),
            ctypes.c_uint64(m_adam.data_ptr()),
            ctypes.c_uint64(v_adam.data_ptr()),
            ctypes.c_int(self.k_pop),
            ctypes.c_float(float(sigma)),
            ctypes.c_float(float(lr)),
            ctypes.c_float(float(weight_decay)),
            ctypes.c_float(float(inv_bc1)),
            ctypes.c_float(float(inv_bc2)),
            ctypes.c_uint32(self.seed),
            ctypes.c_uint32(int(gen_idx)),
        ]
        _launch(self.backend, self.fn_step, (1, 1, 1), (256, 1, 1), c_step, self.device)
        return out


def cuda_active_inquiry_available(device: torch.device | str | None = None, width: int = 16) -> bool:
    """Return True if Stage 3 active-inquiry NVRTC kernel can compile on `device`."""
    if not torch.cuda.is_available() or int(width) > 32 or int(width) < 3:
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    try:
        _get_nvrtc_backend().get_active_inquiry_function(dev, int(width), 1, 1, 1)
        return True
    except Exception:
        return False


class FusedActiveInquiryRunner:
    """Register-resident NVRTC runner for Stage 3 2-step active inquiry & delayed causal tasks."""

    def __init__(
        self,
        width: int,
        k_pop: int,
        *,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        device: torch.device,
    ):
        if width < 3 or width > 32:
            raise ValueError(f"FusedActiveInquiryRunner supports 3 <= width <= 32, got {width}")
        self.width = int(width)
        self.max_n = 16 if self.width <= 16 else 32
        self.lives_per_blk = 128 // self.max_n
        self.k_pop = int(k_pop)
        self.key_is_relu = 1 if key_mode == "relu" else 0
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_ai = self.backend.get_active_inquiry_function(
            self.device, self.width, self.key_is_relu, self.plastic, self.dopamine_gated
        )
        self.out_net_return = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_acc = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_opp_hits = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_opp_cnt = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_probe_rate = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_sens_var = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_mean_fnorm = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)

    def zero_buffers(self, cur_k: int) -> None:
        self.out_net_return[:cur_k].zero_()
        self.out_acc[:cur_k].zero_()
        self.out_opp_hits[:cur_k].zero_()
        self.out_opp_cnt[:cur_k].zero_()
        self.out_probe_rate[:cur_k].zero_()
        self.out_sens_var[:cur_k].zero_()
        self.out_mean_fnorm[:cur_k].zero_()

    @torch.no_grad()
    def run(
        self,
        cached: tuple[torch.Tensor, ...],
        *,
        prompt1: torch.Tensor,
        clue_z: torch.Tensor,
        cue2: torch.Tensor,
        echo: torch.Tensor,
        z_seq: torch.Tensor,
        c2_seq: torch.Tensor,
        best_ctx: torch.Tensor | None,
        draws1: torch.Tensor,
        draws2: torch.Tensor,
        probe_cost: float,
        cue2_scale: float,
        mode: str,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        deterministic: bool = False,
        ablate: str | None = None,
        collect_fnorm: bool = True,
        zero_outputs: bool = True,
    ) -> dict[str, torch.Tensor]:
        if mode not in ("context_reversal", "delayed_xor"):
            raise ValueError(f"Unsupported mode {mode!r}")
        if ablate not in (None, "zero_F", "zero_h_delay"):
            raise ValueError(f"Unsupported ablation {ablate!r}")
        dev = self.device
        params = _unpack_cached(cached)
        cur_k = int(params[0].shape[0])
        if cur_k > int(self.out_net_return.numel()):
            self.k_pop = cur_k
            self.out_net_return = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_acc = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_opp_hits = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_opp_cnt = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_probe_rate = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_sens_var = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_mean_fnorm = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
        if zero_outputs:
            self.zero_buffers(cur_k)

        perm_p = port_perm.to(device=dev, dtype=torch.int32).contiguous() if port_perm is not None else None
        perm_a = action_perm.to(device=dev, dtype=torch.int32).contiguous() if action_perm is not None else None
        p1_c = prompt1.reshape(-1).to(device=dev, dtype=torch.float32).contiguous()
        cz_c = clue_z.to(device=dev, dtype=torch.float32).contiguous()
        c2_c = cue2.to(device=dev, dtype=torch.float32).contiguous()
        ec_c = echo.to(device=dev, dtype=torch.float32).contiguous()
        z_i32 = z_seq.to(device=dev, dtype=torch.int32).contiguous()
        c2_i32 = c2_seq.to(device=dev, dtype=torch.int32).contiguous()
        b_i32 = best_ctx.to(device=dev, dtype=torch.int32).contiguous() if best_ctx is not None else None
        d1_f = draws1.to(device=dev, dtype=torch.float32).contiguous()
        d2_f = draws2.to(device=dev, dtype=torch.float32).contiguous()

        lives, visits = int(z_i32.shape[0]), int(z_i32.shape[1])
        mode_code = 0 if mode == "context_reversal" else 1
        ablate_code = 0 if ablate is None else (1 if ablate == "zero_F" else 2)

        c_args = [
            *[ctypes.c_uint64(t.data_ptr()) for t in params],
            ctypes.c_uint64(perm_p.data_ptr() if perm_p is not None else 0),
            ctypes.c_uint64(perm_a.data_ptr() if perm_a is not None else 0),
            ctypes.c_uint64(p1_c.data_ptr()),
            ctypes.c_uint64(cz_c.data_ptr()),
            ctypes.c_uint64(c2_c.data_ptr()),
            ctypes.c_uint64(ec_c.data_ptr()),
            ctypes.c_uint64(z_i32.data_ptr()),
            ctypes.c_uint64(c2_i32.data_ptr()),
            ctypes.c_uint64(b_i32.data_ptr() if b_i32 is not None else 0),
            ctypes.c_uint64(d1_f.data_ptr()),
            ctypes.c_uint64(d2_f.data_ptr()),
            ctypes.c_uint64(self.out_net_return.data_ptr()),
            ctypes.c_uint64(self.out_acc.data_ptr()),
            ctypes.c_uint64(self.out_opp_hits.data_ptr()),
            ctypes.c_uint64(self.out_opp_cnt.data_ptr()),
            ctypes.c_uint64(self.out_probe_rate.data_ptr()),
            ctypes.c_uint64(self.out_sens_var.data_ptr()),
            ctypes.c_uint64(self.out_mean_fnorm.data_ptr() if collect_fnorm else 0),
            ctypes.c_float(float(probe_cost)),
            ctypes.c_float(float(cue2_scale)),
            ctypes.c_int(mode_code),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_int(1 if deterministic else 0),
            ctypes.c_int(ablate_code),
        ]
        grid_y = (lives + self.lives_per_blk - 1) // self.lives_per_blk
        _launch(self.backend, self.fn_ai, (cur_k, grid_y, 1), (128, 1, 1), c_args, dev)

        opp_acc = self.out_opp_hits[:cur_k] / self.out_opp_cnt[:cur_k].clamp_min(1.0)
        out = {
            "net_return": self.out_net_return[:cur_k],
            "acc": self.out_acc[:cur_k],
            "opp_acc": opp_acc,
            "probe_rate": self.out_probe_rate[:cur_k],
            "sens_var": self.out_sens_var[:cur_k],
        }
        if collect_fnorm:
            out["mean_F_norm"] = self.out_mean_fnorm[:cur_k]
        return out


class FusedActiveInquiryNESRunner:
    """Zero-sync GPU Rank-NES engine pairing `scatter` + `FusedActiveInquiryRunner` + `rank_adam_step`."""

    def __init__(
        self,
        width: int,
        k_pop: int,
        *,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        seed: int = 0,
        device: torch.device,
    ):
        if k_pop > 1024 or k_pop % 2 != 0:
            raise ValueError(f"FusedActiveInquiryNESRunner requires even k_pop <= 1024, got {k_pop}")
        self.width = int(width)
        self.k_pop = int(k_pop)
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.seed = int(seed) & 0xFFFFFFFF
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_scatter, self.fn_step = self.backend.get_nes_functions(
            self.device, self.width, self.plastic, self.dopamine_gated, ports_dim=10
        )
        self.rollout = FusedActiveInquiryRunner(
            self.width,
            self.k_pop,
            key_mode=key_mode,
            plastic=plastic,
            dopamine_gated=dopamine_gated,
            device=self.device,
        )
        dev = self.device
        n = self.width
        k = self.k_pop
        self.cached: tuple[torch.Tensor, ...] = (
            torch.empty((k, n, n), device=dev, dtype=torch.float32),
            torch.empty((k, n, 10), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, 10), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
            torch.empty((k, n), device=dev, dtype=torch.float32),
            torch.empty((k, 10), device=dev, dtype=torch.float32),
            torch.empty((k,), device=dev, dtype=torch.float32),
        )

    @torch.no_grad()
    def scatter_and_cache(
        self,
        center: torch.Tensor,
        m_mask: torch.Tensor,
        node_mask: torch.Tensor,
        *,
        sigma: float,
        gen_idx: int,
    ) -> tuple[torch.Tensor, ...]:
        self.rollout.zero_buffers(self.k_pop)
        c_scatter = [
            ctypes.c_uint64(center.data_ptr()),
            ctypes.c_uint64(m_mask.data_ptr()),
            ctypes.c_uint64(node_mask.data_ptr()),
            *[ctypes.c_uint64(t.data_ptr()) for t in self.cached],
            ctypes.c_uint64(0),
            ctypes.c_uint64(0),
            ctypes.c_uint64(0),
            ctypes.c_uint64(0),
            ctypes.c_int(self.k_pop),
            ctypes.c_float(float(sigma)),
            ctypes.c_uint32(self.seed),
            ctypes.c_uint32(int(gen_idx)),
            ctypes.c_int(0),
        ]
        _launch(self.backend, self.fn_scatter, (self.k_pop, 1, 1), (128, 1, 1), c_scatter, self.device)
        return self.cached

    @torch.no_grad()
    def rank_adam_step(
        self,
        fitness: torch.Tensor,
        center: torch.Tensor,
        m_adam: torch.Tensor,
        v_adam: torch.Tensor,
        *,
        sigma: float,
        lr: float,
        weight_decay: float,
        gen_idx: int,
    ) -> None:
        inv_bc1 = 1.0 / (1.0 - 0.9 ** int(gen_idx))
        inv_bc2 = 1.0 / (1.0 - 0.999 ** int(gen_idx))
        c_step = [
            ctypes.c_uint64(fitness.data_ptr()),
            ctypes.c_uint64(center.data_ptr()),
            ctypes.c_uint64(m_adam.data_ptr()),
            ctypes.c_uint64(v_adam.data_ptr()),
            ctypes.c_int(self.k_pop),
            ctypes.c_float(float(sigma)),
            ctypes.c_float(float(lr)),
            ctypes.c_float(float(weight_decay)),
            ctypes.c_float(float(inv_bc1)),
            ctypes.c_float(float(inv_bc2)),
            ctypes.c_uint32(self.seed),
            ctypes.c_uint32(int(gen_idx)),
        ]
        _launch(self.backend, self.fn_step, (1, 1, 1), (256, 1, 1), c_step, self.device)


