"""Zero-dependency NVRTC register-resident fused CUDA kernels for `self_evolving_graph`.

Compiles directly at runtime using PyTorch's bundled `nvrtc64_*.dll` plus the
NVIDIA driver's `nvcuda.dll` — no external CUDA Toolkit, `nvcc`, Visual Studio,
or Triton installation required. Works cleanly across Turing/Ada (`sm_89`) and
Blackwell (`sm_120`).

Each CUDA block executes one organism `k` across multiple lives in parallel,
keeping `W` and permuted input projections `U_raw, w_gate_x_raw, w_mod_x_raw`
in shared memory and holding each neuron's state `(h, h_bar, e_post, k_elig)`
plus its entire row `F[i, :]` (`16` or `32` floats) resident in registers with
single-cycle warp-shuffle (`__shfl_sync`) communication.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path

import torch

EPS = 1e-4
LOGIT_CAP = 6.0


def _kernel_source(max_n: int, with_dual: int) -> bytes:
    if max_n not in (16, 32):
        raise ValueError(f"max_n must be 16 or 32, got {max_n}")
    w_lanes = max_n
    lives_per_blk = 128 // w_lanes  # 8 for N<=16, 4 for N<=32

    header = f"""
#define W_LANES {w_lanes}
#define LIVES_PER_BLK {lives_per_blk}
#define WITH_DUAL {int(with_dual)}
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
    __shared__ float sW[W_LANES][W_LANES];
    __shared__ float sU_raw[W_LANES][10];
    __shared__ float sb[W_LANES];
    __shared__ float stau[W_LANES];
    __shared__ float some_tau[W_LANES];
    __shared__ float slam[W_LANES];
    __shared__ float some_lam[W_LANES];
    __shared__ float salpha[W_LANES];
    __shared__ float some_alpha[W_LANES];
    __shared__ float sgamma_e[W_LANES];
    __shared__ float snm[W_LANES];
    __shared__ float swgh[W_LANES];
    __shared__ float swmh[W_LANES];
    __shared__ float swgx_raw[10];
    __shared__ float swmx_raw[10];
    __shared__ float s_eta;
    __shared__ float s_gain;
    __shared__ float s_bgate;
    __shared__ float s_bmod;
    __shared__ int s_perm[10];

    int life_in_blk = threadIdx.x / W_LANES;
    int i = threadIdx.x % W_LANES;
    int k = blockIdx.x;
    int l = blockIdx.y * LIVES_PER_BLK + life_in_blk;

    if (threadIdx.x < 10) {
        s_perm[threadIdx.x] = port_perm ? port_perm[threadIdx.x] : threadIdx.x;
    }
    if (threadIdx.x == 0) {
        s_eta = eta[k];
        s_gain = gain[k];
        s_bgate = b_gate[k];
        s_bmod = b_mod[k];
    }
    __syncthreads();

    if (threadIdx.x < 10) {
        int raw_p = s_perm[threadIdx.x];
        swgx_raw[raw_p] = w_gate_x[k * 10 + threadIdx.x];
        swmx_raw[raw_p] = w_mod_x[k * 10 + threadIdx.x];
    }
    for (int idx = threadIdx.x; idx < W_LANES * W_LANES; idx += blockDim.x) {
        int r = idx / W_LANES;
        int c = idx % W_LANES;
        sW[r][c] = (r < N && c < N) ? w_eff[(k * N + r) * N + c] : 0.0f;
    }
    for (int idx = threadIdx.x; idx < W_LANES * 10; idx += blockDim.x) {
        int r = idx / 10;
        int q = idx % 10;
        int raw_p = s_perm[q];
        sU_raw[r][raw_p] = (r < N) ? u_eff[(k * N + r) * 10 + q] : 0.0f;
    }
    if (threadIdx.x < W_LANES) {
        int ii = threadIdx.x;
        if (ii < N) {
            int ok = k * N + ii;
            float t_v = tau[ok];
            float l_v = lam[ok];
            float a_v = alpha[ok];
            sb[ii] = b[ok];
            stau[ii] = t_v;
            some_tau[ii] = 1.0f - t_v;
            slam[ii] = l_v;
            some_lam[ii] = 1.0f - l_v;
            salpha[ii] = a_v;
            some_alpha[ii] = 1.0f - a_v;
            sgamma_e[ii] = 0.5f + 0.49f * a_v;
            snm[ii] = nm[ok];
            swgh[ii] = w_gate_h[ok];
            swmh[ii] = w_mod_h[ok];
        } else {
            sb[ii] = 0.0f;
            stau[ii] = 0.0f;
            some_tau[ii] = 0.0f;
            slam[ii] = 0.0f;
            some_lam[ii] = 0.0f;
            salpha[ii] = 0.0f;
            some_alpha[ii] = 0.0f;
            sgamma_e[ii] = 0.0f;
            snm[ii] = 0.0f;
            swgh[ii] = 0.0f;
            swmh[ii] = 0.0f;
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
    const int*   __restrict__ sites,      // (L, V)
    const int*   __restrict__ best,       // (L, V, 2)
    const int*   __restrict__ shown,      // (L, V, 2)
    const int*   __restrict__ starts,     // (L, V, 2)
    const float* __restrict__ draws,      // (L, V, 2)
    const float* __restrict__ goal_vec,   // (L, 3)
    const int*   __restrict__ site_flip,  // (L,)
    const int*   __restrict__ room_flip,  // (L,)
    const int*   __restrict__ dual_mask,  // (L, V) or nullptr
    float*       __restrict__ out_mean_reward, // (K,) atomic zero-init
    float*       __restrict__ out_mean_g,      // (K,) atomic zero-init
    float*       __restrict__ out_mean_msq,    // (K,) atomic zero-init
    float*       __restrict__ out_mean_fnorm,  // (K,) atomic zero-init
    float*       __restrict__ out_paid,        // (K, L, V) or nullptr
    float*       __restrict__ out_expected,    // (K, L, V) or nullptr
    float*       __restrict__ out_dual,        // (L, V, 3) or nullptr
    int N, int L, int V, int window,
    int key_is_relu, int plastic, int dopamine_gated,
    float exploration, int collect_stats, int write_per_visit, int ablate_mode
) {
""" + shared_loader + r"""
    __shared__ float s_blk_rew[LIVES_PER_BLK];
    __shared__ float s_blk_g[LIVES_PER_BLK];
    __shared__ float s_blk_msq[LIVES_PER_BLK];
    __shared__ float s_blk_fn[LIVES_PER_BLK];
    if (threadIdx.x < LIVES_PER_BLK) {
        s_blk_rew[threadIdx.x] = 0.0f;
        s_blk_g[threadIdx.x] = 0.0f;
        s_blk_msq[threadIdx.x] = 0.0f;
        s_blk_fn[threadIdx.x] = 0.0f;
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

    float frow[W_LANES];
    #pragma unroll
    for (int j = 0; j < W_LANES; ++j) frow[j] = 0.0f;
    float h = 0.0f;
    float h_bar = 0.0f;
    float ep = 0.0f;
    float ke = 0.0f;

    float gv0 = goal_vec[l * 3 + 0];
    float gv1 = goal_vec[l * 3 + 1];
    float gv2 = goal_vec[l * 3 + 2];
    int sflip = site_flip[l];
    int rflip = room_flip[l];

    int ep_good = 0;
    float best_gv = gv0;
    if (gv1 > best_gv) { best_gv = gv1; ep_good = 1; }
    if (gv2 > best_gv) { ep_good = 2; }

    int ep_bad = 0;
    float worst_gv = gv0;
    if (gv1 < worst_gv) { worst_gv = gv1; ep_bad = 1; }
    if (gv2 < worst_gv) { ep_bad = 2; }

    // Goal portion (ticks 2..4 of prompt) invariant across visits for a given life `l`
    float ux_goal = gv0 * sU_raw[i][4] + gv1 * sU_raw[i][5] + gv2 * sU_raw[i][6] + sU_raw[i][7];
    float gx_goal = gv0 * swgx_raw[4] + gv1 * swgx_raw[5] + gv2 * swgx_raw[6] + swgx_raw[7];
    float mx_goal = gv0 * swmx_raw[4] + gv1 * swmx_raw[5] + gv2 * swmx_raw[6] + swmx_raw[7];

    float l_paid_sum = 0.0f;
    float l_g_sum = 0.0f;
    float l_msq_sum = 0.0f;
    int t_len = 6 + window;
    float my_tau = stau[i];
    float my_om_tau = some_tau[i];
    float my_lam = slam[i];
    float my_om_lam = some_lam[i];
    float my_alpha = salpha[i];
    float my_om_alpha = some_alpha[i];
    float my_gamma_e = sgamma_e[i];
    float my_nm = snm[i];
    float my_b = sb[i];
    float my_wgh = swgh[i];
    float my_wmh = swmh[i];

    for (int visit = 0; visit < V; ++visit) {
        int lv = l * V + visit;
        int site_t = sites[lv];
        int visible = site_t ^ sflip;
        int vis_port = 2 + visible;

        float ux_p0 = sU_raw[i][vis_port];
        float gx_p0 = swgx_raw[vis_port];
        float mx_p0 = swmx_raw[vis_port];

        float gp_acc = 0.0f;
        float mp_acc = 0.0f;

        // 15-tick prompt
        for (int tp = 0; tp < 15; ++tp) {
            float ux = (tp < 2) ? ux_p0 : ((tp < 5) ? ux_goal : 0.0f);
            float fast_cur = 0.0f;
            float key_i = 0.0f;
            float comp_c = 0.0f;
            float wh = 0.0f;

            if (plastic) {
                float a = key_is_relu ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                key_i = a * inv;
                comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
                #pragma unroll
                for (int j = 0; j < W_LANES; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
                    float kj = __shfl_sync(mask, key_i, lane_base + j, 32);
                    wh = fmaf(sW[i][j], hj, wh);
                    fast_cur = fmaf(frow[j], kj, fast_cur);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < W_LANES; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
                    wh = fmaf(sW[i][j], hj, wh);
                }
            }

            float pre_act = wh + fast_cur + ux + my_b;
            h = (my_om_tau * h + my_tau * tanhf(pre_act)) * my_nm;
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;

            if (plastic && !dopamine_gated) {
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
                for (int j = 0; j < W_LANES; ++j) {
                    float kj = __shfl_sync(mask, key_i, lane_base + j, 32);
                    frow[j] = fmaf(err, kj, frow[j]);
                }
                if (collect_stats) {
                    gp_acc += gate;
                    mp_acc += mod * mod;
                }
            }
        }

        // Native motor decision on nodes 0 and 1
        float h0 = __shfl_sync(mask, h, lane_base + 0, 32);
        float h1 = __shfl_sync(mask, h, lane_base + 1, 32);
        float raw_l = s_gain * (h1 - h0);
        float logit = LOGIT_CAP_VAL * tanhf(raw_l / LOGIT_CAP_VAL);
        float p_raw = dev_sigmoid(logit);
        float p_exec = (exploration > 0.0f) ? ((1.0f - exploration) * p_raw + 0.5f * exploration) : p_raw;
        float draw1 = draws[lv * 2 + 1];
        int door = (draw1 < p_exec) ? 1 : 0;

        int true_best = best[lv * 2 + site_t];
        int vis_best = shown[lv * 2 + site_t];
        float paid = (door == true_best) ? 1.0f : -1.0f;
        l_paid_sum += paid;
        if (write_per_visit) {
            if (i == 0) {
                float exp_val = (true_best != 0) ? p_exec : (1.0f - p_exec);
                int out_idx = (k * L + l) * V + visit;
                out_paid[out_idx] = paid;
                out_expected[out_idx] = exp_val;
            }
        }

        if (plastic && dopamine_gated) {
            float ahb = key_is_relu ? fmaxf(h_bar, 0.0f) : h_bar;
            float hb_nsq = subwarp_sum(mask, ahb * ahb);
            ke = ahb * rsqrtf(hb_nsq + EPS_VAL);
            float sgn = 2.0f * (float)door - 1.0f;
            float e0 = (i == 0) ? -sgn : ((i == 1) ? sgn : 0.0f);
            ep = e0 * my_nm;
        }

        int room = door ^ rflip;
        int endpoint = (door == vis_best) ? ep_good : ep_bad;
        int e_tick = 6 + starts[lv * 2 + 0];
        int r_tick = 6 + starts[lv * 2 + 1];
        int taste_port = (paid > 0.0f) ? 8 : 9;

        int p_room = 2 + room;
        int p_ep = 4 + endpoint;
        float ux_door = sU_raw[i][door];
        float ux_room = sU_raw[i][p_room];
        float ux_ep = sU_raw[i][p_ep];
        float ux_taste = sU_raw[i][taste_port];
        float gx_door = swgx_raw[door], mx_door = swmx_raw[door];
        float gx_room = swgx_raw[p_room], mx_room = swmx_raw[p_room];
        float gx_ep = swgx_raw[p_ep], mx_ep = swmx_raw[p_ep];
        float gx_taste = swgx_raw[taste_port], mx_taste = swmx_raw[taste_port];

        float gf_acc = 0.0f;
        float mf_acc = 0.0f;
        float r_den = 0.0f;

        // (6 + window)-tick feedback segment
        for (int tf = 0; tf < t_len; ++tf) {
            float ux = 0.0f, gx = 0.0f, mx = 0.0f;
            if (tf == 0) { ux += ux_door; gx += gx_door; mx += mx_door; }
            if (tf == 1 || tf == 2 || tf == e_tick || tf == e_tick + 1) {
                ux += ux_room; gx += gx_room; mx += mx_room;
            }
            if (tf == e_tick || tf == e_tick + 1) {
                ux += ux_ep; gx += gx_ep; mx += mx_ep;
            }
            bool is_dop = (tf == r_tick || tf == r_tick + 1);
            if (is_dop) {
                ux += ux_taste; gx += gx_taste; mx += mx_taste;
            }

            float fast_cur = 0.0f;
            float key_i = 0.0f;
            float comp_c = 0.0f;
            float wh = 0.0f;

            if (plastic) {
                float a = key_is_relu ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                key_i = a * inv;
                comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
                #pragma unroll
                for (int j = 0; j < W_LANES; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
                    float kj = __shfl_sync(mask, key_i, lane_base + j, 32);
                    wh = fmaf(sW[i][j], hj, wh);
                    fast_cur = fmaf(frow[j], kj, fast_cur);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < W_LANES; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
                    wh = fmaf(sW[i][j], hj, wh);
                }
            }

            float pre_act = wh + fast_cur + ux + my_b;
            h = (my_om_tau * h + my_tau * tanhf(pre_act)) * my_nm;
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;

            if (plastic && dopamine_gated) {
                ep *= my_gamma_e;
                if (is_dop) {
                    float gh_dot = subwarp_sum(mask, h * my_wgh);
                    float r_abs = fabsf(paid);  // 1.0f
                    float gate = r_abs * dev_sigmoid(gh_dot + s_bgate);
                    float f_ke = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < W_LANES; ++j) {
                        float kej = __shfl_sync(mask, ke, lane_base + j, 32);
                        f_ke = fmaf(frow[j], kej, f_ke);
                    }
                    float target = s_eta * paid * ep;
                    float err = gate * (target - f_ke);
                    #pragma unroll
                    for (int j = 0; j < W_LANES; ++j) {
                        float kej = __shfl_sync(mask, ke, lane_base + j, 32);
                        frow[j] = fmaf(err, kej, frow[j]);
                    }
                    ep *= (1.0f - gate);
                    if (collect_stats) {
                        gf_acc += gate;
                        mf_acc += paid * paid;
                        r_den += r_abs;
                    }
                }
            } else if (plastic && !dopamine_gated) {
                float gh_dot = subwarp_sum(mask, h * my_wgh);
                float mh_dot = subwarp_sum(mask, h * my_wmh);
                float gate = dev_sigmoid(gh_dot + gx + s_bgate);
                float mod = tanhf(mh_dot + mx + s_bmod);
                float post = my_alpha * h + my_om_alpha * h_bar;
                float target = comp_c * s_eta * mod * post;
                float err = gate * (target - fast_cur);
                #pragma unroll
                for (int j = 0; j < W_LANES; ++j) {
                    float kj = __shfl_sync(mask, key_i, lane_base + j, 32);
                    frow[j] = fmaf(err, kj, frow[j]);
                }
                if (collect_stats) {
                    gf_acc += gate;
                    mf_acc += mod * mod;
                }
            }
        }

        if (collect_stats && plastic) {
            if (dopamine_gated) {
                float denom = fmaxf(r_den, 1e-6f);
                l_g_sum += gf_acc / denom;
                l_msq_sum += mf_acc / denom;
            } else {
                float gs_p = gp_acc / 15.0f;
                float ms_p = mp_acc / 15.0f;
                float gs_f = gf_acc / (float)t_len;
                float ms_f = mf_acc / (float)t_len;
                l_g_sum += 0.5f * (gs_p + gs_f);
                l_msq_sum += 0.5f * (ms_p + ms_f);
            }
        }

#if WITH_DUAL
        if (dual_mask && dual_mask[lv] != 0) {
            float p_pair[2];
            for (int side = 0; side < 2; ++side) {
                int p_site = (side == 0) ? site_t : (1 - site_t);
                int p_vis = 2 + (p_site ^ sflip);
                float p_ux0 = sU_raw[i][p_vis];
                float p_gx0 = swgx_raw[p_vis];
                float p_mx0 = swmx_raw[p_vis];

                float hp = (ablate_mode == 2) ? 0.0f : h;
                float hbp = (ablate_mode == 2) ? 0.0f : h_bar;
                float fp[W_LANES];
                #pragma unroll
                for (int j = 0; j < W_LANES; ++j) {
                    fp[j] = (ablate_mode == 1) ? 0.0f : frow[j];
                }

                for (int tp = 0; tp < 15; ++tp) {
                    float ux = (tp < 2) ? p_ux0 : ((tp < 5) ? ux_goal : 0.0f);
                    float fast_cur = 0.0f, key_i = 0.0f, comp_c = 0.0f, wh = 0.0f;
                    if (plastic) {
                        float a = key_is_relu ? fmaxf(hp, 0.0f) : hp;
                        float nsq = subwarp_sum(mask, a * a);
                        float inv = rsqrtf(nsq + EPS_VAL);
                        key_i = a * inv;
                        comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
                        #pragma unroll
                        for (int j = 0; j < W_LANES; ++j) {
                            float hj = __shfl_sync(mask, hp, lane_base + j, 32);
                            float kj = __shfl_sync(mask, key_i, lane_base + j, 32);
                            wh = fmaf(sW[i][j], hj, wh);
                            fast_cur = fmaf(fp[j], kj, fast_cur);
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < W_LANES; ++j) {
                            float hj = __shfl_sync(mask, hp, lane_base + j, 32);
                            wh = fmaf(sW[i][j], hj, wh);
                        }
                    }
                    float pre_act = wh + fast_cur + ux + my_b;
                    hp = (my_om_tau * hp + my_tau * tanhf(pre_act)) * my_nm;
                    hbp = (my_lam * hbp + my_om_lam * hp) * my_nm;

                    if (plastic && !dopamine_gated) {
                        float gx = (tp < 2) ? p_gx0 : ((tp < 5) ? gx_goal : 0.0f);
                        float mx = (tp < 2) ? p_mx0 : ((tp < 5) ? mx_goal : 0.0f);
                        float gh_dot = subwarp_sum(mask, hp * my_wgh);
                        float mh_dot = subwarp_sum(mask, hp * my_wmh);
                        float gate = dev_sigmoid(gh_dot + gx + s_bgate);
                        float mod = tanhf(mh_dot + mx + s_bmod);
                        float post = my_alpha * hp + my_om_alpha * hbp;
                        float target = comp_c * s_eta * mod * post;
                        float err = gate * (target - fast_cur);
                        #pragma unroll
                        for (int j = 0; j < W_LANES; ++j) {
                            float kj = __shfl_sync(mask, key_i, lane_base + j, 32);
                            fp[j] = fmaf(err, kj, fp[j]);
                        }
                    }
                }
                float hp0 = __shfl_sync(mask, hp, lane_base + 0, 32);
                float hp1 = __shfl_sync(mask, hp, lane_base + 1, 32);
                float pr = dev_sigmoid(LOGIT_CAP_VAL * tanhf((s_gain * (hp1 - hp0)) / LOGIT_CAP_VAL));
                int g_best = best[lv * 2 + p_site];
                p_pair[side] = (g_best != 0) ? pr : (1.0f - pr);
            }
            if (i == 0 && out_dual) {
                out_dual[lv * 3 + 0] = p_pair[0];
                out_dual[lv * 3 + 1] = p_pair[1];
                out_dual[lv * 3 + 2] = p_pair[0] * p_pair[1];
            }
        }
#endif
    }

    float f_row_sq = 0.0f;
    if (collect_stats && plastic) {
        #pragma unroll
        for (int j = 0; j < W_LANES; ++j) f_row_sq += frow[j] * frow[j];
        f_row_sq = subwarp_sum(mask, f_row_sq);
    }

    if (i == 0) {
        float lv_inv = 1.0f / (float)(L * V);
        float l_inv = 1.0f / (float)L;
        atomicAdd(&out_mean_reward[k], l_paid_sum * lv_inv);
        if (collect_stats && plastic) {
            atomicAdd(&out_mean_g[k], l_g_sum * lv_inv);
            atomicAdd(&out_mean_msq[k], l_msq_sum * lv_inv);
            atomicAdd(&out_mean_fnorm[k], sqrtf(fmaxf(f_row_sq, 0.0f)) * l_inv);
        }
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
    float dist_scale, float use_shuffled,
    int N, int L, int V, int key_is_relu, int plastic, int dopamine_gated,
    int return_core_activity, int collect_stats
) {
""" + shared_loader + r"""
    __shared__ float sCueRaw[2][8];
    __shared__ float sEchoRaw[2][8];
    __shared__ float sCueU[2][W_LANES];
    __shared__ float sEchoU[2][W_LANES];
    __shared__ float sTasteU[2][W_LANES];
    __shared__ float sCueGx[2], sCueMx[2], sEchoGx[2], sEchoMx[2], sTasteGx[2], sTasteMx[2];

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
        // paid_pos == 0 -> port 9, paid_pos == 1 -> port 8
        sTasteU[0][ii] = sU_raw[ii][9];
        sTasteU[1][ii] = sU_raw[ii][8];
    }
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
        sTasteGx[0] = swgx_raw[9]; sTasteMx[0] = swmx_raw[9];
        sTasteGx[1] = swgx_raw[8]; sTasteMx[1] = swmx_raw[8];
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

    float frow[W_LANES];
    #pragma unroll
    for (int j = 0; j < W_LANES; ++j) frow[j] = 0.0f;
    float h = 0.0f, h_bar = 0.0f, ep = 0.0f, ke = 0.0f;

    float my_tau = stau[i], my_om_tau = some_tau[i];
    float my_lam = slam[i], my_om_lam = some_lam[i];
    float my_alpha = salpha[i], my_om_alpha = some_alpha[i];
    float my_gamma_e = sgamma_e[i], my_nm = snm[i], my_b = sb[i];
    float my_wgh = swgh[i], my_wmh = swmh[i];

    float l_paid_sum = 0.0f;
    float l_h_abs = 0.0f;
    float l_x_raw[10];
    #pragma unroll
    for (int p = 0; p < 10; ++p) l_x_raw[p] = 0.0f;

    float l_opp_hits = 0.0f, l_opp_cnt = 0.0f;
    float l_g_sum = 0.0f, l_msq_sum = 0.0f;

    for (int visit = 0; visit < V; ++visit) {
        int lv = l * V + visit;
        int c_idx = cues_idx[lv];
        int d_dir = dist_dir[lv];

        float ux_p = sCueU[c_idx][i] + dist_scale * sEchoU[d_dir][i];
        float gx_p = sCueGx[c_idx] + dist_scale * sEchoGx[d_dir];
        float mx_p = sCueMx[c_idx] + dist_scale * sEchoMx[d_dir];

        if (return_core_activity && k == 0 && i == 0) {
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                l_x_raw[p] += 2.0f * fabsf(sCueRaw[c_idx][p] + dist_scale * sEchoRaw[d_dir][p]);
            }
        }

        float gp_acc = 0.0f, mp_acc = 0.0f;

        // 8-tick prompt (2 ticks cue + 6 ticks silence)
        for (int tp = 0; tp < 8; ++tp) {
            float ux = (tp < 2) ? ux_p : 0.0f;
            float fast_cur = 0.0f, key_i = 0.0f, comp_c = 0.0f, wh = 0.0f;
            if (plastic) {
                float a = key_is_relu ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                key_i = a * inv;
                comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
                #pragma unroll
                for (int j = 0; j < W_LANES; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
                    float kj = __shfl_sync(mask, key_i, lane_base + j, 32);
                    wh = fmaf(sW[i][j], hj, wh);
                    fast_cur = fmaf(frow[j], kj, fast_cur);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < W_LANES; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
                    wh = fmaf(sW[i][j], hj, wh);
                }
            }
            float pre_act = wh + fast_cur + ux + my_b;
            h = (my_om_tau * h + my_tau * tanhf(pre_act)) * my_nm;
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;

            if (plastic && !dopamine_gated) {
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
                for (int j = 0; j < W_LANES; ++j) {
                    float kj = __shfl_sync(mask, key_i, lane_base + j, 32);
                    frow[j] = fmaf(err, kj, frow[j]);
                }
                if (collect_stats && k == 0) {
                    gp_acc += gate;
                    mp_acc += mod * mod;
                }
            }
        }

        if (return_core_activity && k == 0 && i < N) {
            l_h_abs += fabsf(h);
        }

        float h0 = __shfl_sync(mask, h, lane_base + 0, 32);
        float h1 = __shfl_sync(mask, h, lane_base + 1, 32);
        float logit = LOGIT_CAP_VAL * tanhf((s_gain * (h1 - h0)) / LOGIT_CAP_VAL);
        float p_right = dev_sigmoid(logit);
        int door = (draws[lv] < p_right) ? 1 : 0;

        if (plastic && dopamine_gated) {
            float ahb = key_is_relu ? fmaxf(h_bar, 0.0f) : h_bar;
            float hb_nsq = subwarp_sum(mask, ahb * ahb);
            ke = ahb * rsqrtf(hb_nsq + EPS_VAL);
            float sgn = 2.0f * (float)door - 1.0f;
            float e0 = (i == 0) ? -sgn : ((i == 1) ? sgn : 0.0f);
            ep = e0 * my_nm;
        }

        int b0 = best[lv * 2 + 0];
        int b1 = best[lv * 2 + 1];
        int tbest = (c_idx == 0) ? b0 : b1;
        float paid_true = (door == tbest) ? 1.0f : -1.0f;
        if (k == 0 && visit >= 2 && b0 != b1) {
            l_opp_cnt += 1.0f;
            if (paid_true > 0.0f) l_opp_hits += 1.0f;
        }
        float rand_p = rand_payoff[lv];
        float paid_obs = use_shuffled * rand_p + (1.0f - use_shuffled) * paid_true;
        l_paid_sum += paid_obs;

        int paid_pos = (paid_obs > 0.0f) ? 1 : 0;
        if (return_core_activity && k == 0 && i == 0) {
            #pragma unroll
            for (int p = 0; p < 8; ++p) l_x_raw[p] += 2.0f * fabsf(sEchoRaw[door][p]);
            l_x_raw[paid_pos ? 8 : 9] += 2.0f;
        }

        float ux_e = sEchoU[door][i], gx_e = sEchoGx[door], mx_e = sEchoMx[door];
        float ux_t = sTasteU[paid_pos][i], gx_t = sTasteGx[paid_pos], mx_t = sTasteMx[paid_pos];
        float gf_acc = 0.0f, mf_acc = 0.0f, r_den = 0.0f;

        // 6-tick feedback (2 ticks echo + 2 ticks taste/dopamine + 2 blank)
        for (int tf = 0; tf < 6; ++tf) {
            bool is_dop = (tf == 2 || tf == 3);
            float ux = (tf < 2) ? ux_e : (is_dop ? ux_t : 0.0f);
            float fast_cur = 0.0f, key_i = 0.0f, comp_c = 0.0f, wh = 0.0f;
            if (plastic) {
                float a = key_is_relu ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum(mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                key_i = a * inv;
                comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
                #pragma unroll
                for (int j = 0; j < W_LANES; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
                    float kj = __shfl_sync(mask, key_i, lane_base + j, 32);
                    wh = fmaf(sW[i][j], hj, wh);
                    fast_cur = fmaf(frow[j], kj, fast_cur);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < W_LANES; ++j) {
                    float hj = __shfl_sync(mask, h, lane_base + j, 32);
                    wh = fmaf(sW[i][j], hj, wh);
                }
            }
            float pre_act = wh + fast_cur + ux + my_b;
            h = (my_om_tau * h + my_tau * tanhf(pre_act)) * my_nm;
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;

            if (plastic && dopamine_gated) {
                ep *= my_gamma_e;
                if (is_dop) {
                    float gh_dot = subwarp_sum(mask, h * my_wgh);
                    float r_abs = fabsf(paid_obs);
                    float gate = r_abs * dev_sigmoid(gh_dot + s_bgate);
                    float f_ke = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < W_LANES; ++j) {
                        float kej = __shfl_sync(mask, ke, lane_base + j, 32);
                        f_ke = fmaf(frow[j], kej, f_ke);
                    }
                    float target = s_eta * paid_obs * ep;
                    float err = gate * (target - f_ke);
                    #pragma unroll
                    for (int j = 0; j < W_LANES; ++j) {
                        float kej = __shfl_sync(mask, ke, lane_base + j, 32);
                        frow[j] = fmaf(err, kej, frow[j]);
                    }
                    ep *= (1.0f - gate);
                    if (collect_stats && k == 0) {
                        gf_acc += gate;
                        mf_acc += paid_obs * paid_obs;
                        r_den += r_abs;
                    }
                }
            } else if (plastic && !dopamine_gated) {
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
                for (int j = 0; j < W_LANES; ++j) {
                    float kj = __shfl_sync(mask, key_i, lane_base + j, 32);
                    frow[j] = fmaf(err, kj, frow[j]);
                }
                if (collect_stats && k == 0) {
                    gf_acc += gate;
                    mf_acc += mod * mod;
                }
            }
        }

        if (collect_stats && k == 0 && plastic) {
            if (dopamine_gated) {
                float denom = fmaxf(r_den, 1e-6f);
                l_g_sum += gf_acc / denom;
                l_msq_sum += mf_acc / denom;
            } else {
                float gs_p = gp_acc / 8.0f;
                float ms_p = mp_acc / 8.0f;
                float gs_f = gf_acc / 6.0f;
                float ms_f = mf_acc / 6.0f;
                l_g_sum += 0.5f * (gs_p + gs_f);
                l_msq_sum += 0.5f * (ms_p + ms_f);
            }
        }
    }

    if (k == 0 && return_core_activity) {
        if (i < N) {
            atomicAdd(&out_h_abs[i], l_h_abs / (float)(L * V));
        }
        if (i == 0) {
            float x_den = 1.0f / (float)(L * V * 14);
            for (int q = 0; q < 10; ++q) {
                atomicAdd(&out_x_abs[q], l_x_raw[s_perm[q]] * x_den);
            }
        }
    }

    if (k == 0 && collect_stats && plastic) {
        float f_row_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < W_LANES; ++j) f_row_sq += frow[j] * frow[j];
        f_row_sq = subwarp_sum(mask, f_row_sq);
        if (i == 0) {
            float lv_inv = 1.0f / (float)(L * V);
            atomicAdd(&out_core_stats[0], l_g_sum * lv_inv);
            atomicAdd(&out_core_stats[1], l_msq_sum * lv_inv);
            atomicAdd(&out_core_stats[2], sqrtf(fmaxf(f_row_sq, 0.0f)) / (float)L);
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
"""
    return (header + two_site_kernel + multi_era_kernel).encode("utf8")


class _NVRTCBackend:
    """Thin ctypes bindings to PyTorch's `nvrtc64_*.dll` and driver `nvcuda.dll`."""

    def __init__(self) -> None:
        torch_lib = Path(torch.__file__).parent / "lib"
        if hasattr(os, "add_dll_directory") and torch_lib.is_dir():
            os.add_dll_directory(str(torch_lib))
        candidates = sorted(
            p for p in torch_lib.glob("nvrtc64_*.dll") if ".alt." not in p.name
        )
        if not candidates:
            raise RuntimeError(f"nvrtc64_*.dll not found in {torch_lib}")
        self.nvrtc = ctypes.CDLL(str(candidates[-1]))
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
        self.nvrtc.nvrtcCompileProgram.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        self.nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
        self.nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self.nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
        self.nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
        self.nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        self.nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
        self.nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.nvrtc.nvrtcGetPTX.restype = ctypes.c_int
        self.nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

        self.nvcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        self.nvcuda.cuModuleLoadData.restype = ctypes.c_int
        self.nvcuda.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.nvcuda.cuModuleGetFunction.restype = ctypes.c_int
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
        self.modules: dict[tuple[int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}

    def get_functions(self, device: torch.device, max_n: int, with_dual: int):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (dev_idx, max_n, int(with_dual))
        cached = self.modules.get(key)
        if cached is not None:
            return cached

        with torch.cuda.device(dev_idx):
            torch.empty(1, device=device)  # ensure primary CUDA context is active
            props = torch.cuda.get_device_properties(dev_idx)
            arch = f"--gpu-architecture=compute_{props.major}{props.minor}".encode("ascii")
            src = _kernel_source(max_n, with_dual)

            prog = ctypes.c_void_p()
            rc = self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"self_evolving_kernels.cu", 0, None, None)
            if rc != 0:
                raise RuntimeError(f"nvrtcCreateProgram failed: rc={rc}")
            opts = (ctypes.c_char_p * 1)(arch)
            rc_comp = self.nvrtc.nvrtcCompileProgram(prog, 1, opts)
            if rc_comp != 0:
                log_sz = ctypes.c_size_t()
                self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
                self.nvrtc.nvrtcGetProgramLog(prog, log_buf)
                self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"nvrtcCompileProgram failed (rc={rc_comp}):\n{log_buf.value.decode(errors='replace')}")

            ptx_sz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
            ptx = ctypes.create_string_buffer(ptx_sz.value)
            self.nvrtc.nvrtcGetPTX(prog, ptx)
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

            mod = ctypes.c_void_p()
            rc_mod = self.nvcuda.cuModuleLoadData(ctypes.byref(mod), ptx)
            if rc_mod != 0:
                raise RuntimeError(f"cuModuleLoadData failed: rc={rc_mod}")

            fn_ts = ctypes.c_void_p()
            fn_me = ctypes.c_void_p()
            if self.nvcuda.cuModuleGetFunction(ctypes.byref(fn_ts), mod, b"fused_two_site_rollout") != 0:
                raise RuntimeError("cuModuleGetFunction(fused_two_site_rollout) failed")
            if self.nvcuda.cuModuleGetFunction(ctypes.byref(fn_me), mod, b"fused_multi_era_rollout") != 0:
                raise RuntimeError("cuModuleGetFunction(fused_multi_era_rollout) failed")

            self.modules[key] = (mod, fn_ts, fn_me)
            return mod, fn_ts, fn_me


@lru_cache(maxsize=1)
def _get_nvrtc_backend() -> _NVRTCBackend:
    return _NVRTCBackend()


def cuda_fused_available(device: torch.device | str | None = None, width: int = 16) -> bool:
    """Return True if CUDA NVRTC fused kernels can be compiled and launched on `device`."""
    if not torch.cuda.is_available() or int(width) > 32:
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    try:
        max_n = 16 if int(width) <= 16 else 32
        _get_nvrtc_backend().get_functions(dev, max_n, 0)
        return True
    except Exception:
        return False


def _launch(backend: _NVRTCBackend, fn: ctypes.c_void_p, grid: tuple[int, int, int], block: tuple[int, int, int], c_args: list, device: torch.device) -> None:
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
    """Register-resident NVRTC runner for `two-site-v1` rollouts and optional dual probes."""

    def __init__(
        self,
        width: int,
        k_pop: int,
        *,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        with_dual: bool = False,
        device: torch.device,
    ):
        if width > 32:
            raise ValueError(f"FusedTwoSiteRunner supports width <= 32, got {width}")
        self.width = int(width)
        self.max_n = 16 if self.width <= 16 else 32
        self.lives_per_blk = 128 // self.max_n
        self.k_pop = int(k_pop)
        self.key_is_relu = 1 if key_mode == "relu" else 0
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.with_dual = 1 if with_dual else 0
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_ts, _ = self.backend.get_functions(self.device, self.max_n, self.with_dual)

        self.out_mean_reward = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_mean_g = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_mean_msq = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_mean_fnorm = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)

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
    ) -> dict[str, torch.Tensor]:
        dev = self.device
        params = _unpack_cached(cached)

        sites = batch_data["site"].to(dtype=torch.int32).contiguous()
        best = batch_data["best"].to(dtype=torch.int32).contiguous()
        shown = batch_data["shown"].to(dtype=torch.int32).contiguous()
        starts = batch_data["starts"].to(dtype=torch.int32).contiguous()
        draws = batch_data["draws"].to(dtype=torch.float32).contiguous()
        goal_vec = batch_data["goal_vec"].to(dtype=torch.float32).contiguous()
        site_flip = batch_data["site_flip"].to(dtype=torch.int32).contiguous()
        room_flip = batch_data["room_flip"].to(dtype=torch.int32).contiguous()
        perm_i32 = port_perm.to(device=dev, dtype=torch.int32).contiguous() if port_perm is not None else None

        lives, visits = int(sites.shape[0]), int(sites.shape[1])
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
        rew_buf.zero_()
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
            ctypes.c_uint64(rew_buf.data_ptr()),
            ctypes.c_uint64(g_buf.data_ptr()),
            ctypes.c_uint64(msq_buf.data_ptr()),
            ctypes.c_uint64(fn_buf.data_ptr()),
            ctypes.c_uint64(out_paid.data_ptr() if out_paid is not None else 0),
            ctypes.c_uint64(out_expected.data_ptr() if out_expected is not None else 0),
            ctypes.c_uint64(out_dual.data_ptr() if out_dual is not None else 0),
            ctypes.c_int(self.width),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_int(int(window)),
            ctypes.c_int(self.key_is_relu),
            ctypes.c_int(self.plastic),
            ctypes.c_int(self.dopamine_gated),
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
            out["std_m"] = torch.sqrt(msq_buf.clamp_min(0.0))
            out["mean_F_norm"] = fn_buf
        if write_per_visit:
            out["paid"] = out_paid  # type: ignore[assignment]
            out["expected"] = out_expected  # type: ignore[assignment]
        if out_dual is not None:
            out["dual"] = out_dual
        return out


class FusedMultiEraRunner:
    """Register-resident NVRTC runner for `ContinuousEvolutionWorld` rollouts across any `L`."""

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
        if width > 32:
            raise ValueError(f"FusedMultiEraRunner supports width <= 32, got {width}")
        self.width = int(width)
        self.max_n = 16 if self.width <= 16 else 32
        self.lives_per_blk = 128 // self.max_n
        self.k_pop = int(k_pop)
        self.key_is_relu = 1 if key_mode == "relu" else 0
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, _, self.fn_me = self.backend.get_functions(self.device, self.max_n, 0)

        self.out_mean_reward = torch.zeros((self.k_pop,), device=self.device, dtype=torch.float32)
        self.out_h_abs = torch.zeros((self.width,), device=self.device, dtype=torch.float32)
        self.out_x_abs = torch.zeros((10,), device=self.device, dtype=torch.float32)
        self.out_opp_stats = torch.zeros((2,), device=self.device, dtype=torch.float32)
        self.out_core_stats = torch.zeros((3,), device=self.device, dtype=torch.float32)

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
        rew_buf.zero_()
        self.out_opp_stats.zero_()
        if return_core_activity:
            self.out_h_abs.zero_()
            self.out_x_abs.zero_()
        if collect_stats:
            self.out_core_stats.zero_()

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
            ctypes.c_float(float(distractor_scale)),
            ctypes.c_float(1.0 if use_shuffled else 0.0),
            ctypes.c_int(self.width),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_int(self.key_is_relu),
            ctypes.c_int(self.plastic),
            ctypes.c_int(self.dopamine_gated),
            ctypes.c_int(1 if return_core_activity else 0),
            ctypes.c_int(1 if collect_stats else 0),
        ]
        grid_y = (lives + self.lives_per_blk - 1) // self.lives_per_blk
        _launch(self.backend, self.fn_me, (cur_k, grid_y, 1), (128, 1, 1), c_args, dev)

        opp_acc = self.out_opp_stats[0] / self.out_opp_stats[1].clamp_min(1.0)
        core_g = self.out_core_stats[0]
        core_std_m = torch.sqrt(self.out_core_stats[1].clamp_min(0.0))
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
