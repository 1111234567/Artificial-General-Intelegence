"""High-Speed Fused Pure-FP32 NVRTC & PyTorch Kernels for High-Resolution Sparse Spatial Fluid Tissue.

Coordinate-free dual-scale manifold `[0, 1]_x x S^1` (2D) or `[0, 1]_x x T^2` (3D) with:
  - Deduplicated L2-resident static geometry tables indexed by `geom_id[b] in [0, U)` (`U = unique birth seeds`),
    using `int16` neighbor lists (`K_SYN = 32`, `K_FL = 32`), precomputed unit vectors (`syn_u`, `fl_u`),
    and precomputed squared fluid distances (`fl_d2`) — eliminating all per-tick `wrap_period` / `rsqrtf` calls.
  - Interleaved `float2` `(c, e)` eligibility trace layout (`ce_mat_T`) halving plasticity global memory transactions.
  - 224-thread (7-warp, zero wasted warp) block geometry with `3 blocks/SM` (2D) / `2 blocks/SM` (3D) occupancy,
    `0B` register spill, fused `syn_forward + force`, 1-pass online softmax, and hardware SFU `__expf()`.
  - Pure 3-equation physics with ZERO artificial parameter bounds, ZERO spatial mean subtraction,
    and per-organism unbounded evolved `d_ticks_b[b] >= 1`.
"""

from __future__ import annotations

from collections import OrderedDict
import ctypes
import glob
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any, Callable

import torch

from experiments.genomic_agent.kernel_fluid_kernel import (
    _wrap_diff,
    default_motor_coords,
    default_sensory_coords,
    rademacher_trial_pytorch,
)
from experiments.genomic_agent.spatial_local_kernel import _broadcast_vec

U32_MASK = 0xFFFFFFFF
K_SYN = 32
K_FL = 32
MAX_P = 16
MAX_A = 4
MAX_TIS = 224
MAX_SRC = 224
BLOCK_THREADS = 224
DEFAULT_N_MID = 192

_NVRTC_DLL: ctypes.CDLL | None = None
_CUDA_DLL: ctypes.CDLL | None = None
_NVRTC_NAME: str = "unknown"
_KERNEL_CACHE: dict[tuple[int, int, int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, int]]] = {}
_GEOM_CACHE: OrderedDict[
    tuple[int, int, int, int, int],
    tuple[
        torch.Tensor,  # pos_mid_1 (N_mid, d)
        torch.Tensor,  # zw_1 (N_tis, K_SYN)
        torch.Tensor,  # syn_nb_1_i16 (N_tis, K_SYN)
        torch.Tensor,  # syn_d2_1 (N_tis, K_SYN)
        torch.Tensor,  # syn_u_1 (N_tis, K_SYN, d)
        torch.Tensor,  # fl_nb_1_i16 (N_tis, K_FL)
        torch.Tensor,  # fl_deg_1_i16 (N_tis,)
        torch.Tensor,  # fl_d2_1 (N_tis, K_FL)
        torch.Tensor,  # fl_u_1 (N_tis, K_FL, d)
        int,           # s_to_m_shortcuts
    ],
] = OrderedDict()
MAX_GEOM_CACHE = 256


_HIGHRES_CUDA_TEMPLATE = r"""
#define SPACE_DIM __SPACE_DIM__
#define USE_FLUID __USE_FLUID__
#define USE_SCALAR_RHO __USE_SCALAR_RHO__
#define PLASTIC __PLASTIC__
#define USE_NOISE __USE_NOISE__
#define K_SYN 32
#define K_FL 32
#define BLOCK_THREADS 224
#define MAX_TIS 224
#define MAX_SRC 224
#if SPACE_DIM == 3
#define MIN_BLOCKS_PER_SM 2
#else
#define MIN_BLOCKS_PER_SM 3
#endif

__device__ __forceinline__ float rademacher_trial_dev(
    unsigned int noise_seed, int b, int trial_k, unsigned int eps_id
) {
    unsigned int h = noise_seed * 747796405u + 2891336453u;
    h ^= ((unsigned int)b * 1664525u);
    h ^= ((unsigned int)trial_k * 1013904223u);
    h ^= (eps_id * 374761393u);
    unsigned int sh = (h >> 28) + 4u;
    h = ((h >> sh) ^ h) * 277803737u;
    h = (h >> 22) ^ h;
    return ((h >> 31) & 1u) ? 1.0f : -1.0f;
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS_PER_SM) highres_fluid_chunk(
    int k_start,
    int k_end,
    int B,
    int n_mid,
    int n_tis,
    int n_src,
    int p_dim,
    int a_dim,
    const int* __restrict__ d_ticks_b,
    int omit_sensory,
    int shuf_mode,
    int det_noise,
    unsigned int noise_seed,
    float r_hit,
    float r_miss,
    float r_off,
    const float* __restrict__ obs_unit,
    const int* __restrict__ tgt_unit,
    const unsigned char* __restrict__ rdy_unit,
    int b_unit,
    const float* __restrict__ shuf_r,
    const int* __restrict__ geom_id_b,
    const short* __restrict__ syn_nb_uT,
    const float* __restrict__ k_syn_hat_T,
    const float* __restrict__ lam_u_v,
    const float* __restrict__ lam_e_v,
    const float* __restrict__ lam_bar_v,
    const float* __restrict__ cov_mix_v,
    const float* __restrict__ eta_w_v,
    const float* __restrict__ w_scale_v,
    const float* __restrict__ h_target_v,
    const float* __restrict__ eta_th_v,
    const float* __restrict__ lam_r_b,
    const float* __restrict__ r_floor_b,
#if USE_FLUID
    const float* __restrict__ syn_ux_uT,
    const float* __restrict__ syn_uy_uT,
#if SPACE_DIM == 3
    const float* __restrict__ syn_uz_uT,
#endif
    const short* __restrict__ fl_nb_uT,
    const short* __restrict__ fl_deg_u,
#if USE_SCALAR_RHO
    const float* __restrict__ fl_d2_uT,
    const float* __restrict__ fl_ux_uT,
    const float* __restrict__ fl_uy_uT,
#if SPACE_DIM == 3
    const float* __restrict__ fl_uz_uT,
#endif
#endif
    const float* __restrict__ k_fl_tilde_T,
#if USE_SCALAR_RHO
    const float* __restrict__ inv_two_l2_fl_b,
#endif
    const float* __restrict__ nu_v,
    const float* __restrict__ c_f_v,
#if USE_SCALAR_RHO
    const float* __restrict__ c_p_b,
    const float* __restrict__ c_dam_b,
#endif
    const float* __restrict__ c_alpha_b,
#if USE_SCALAR_RHO
    const float* __restrict__ c_rho_b,
#endif
#endif
#if USE_NOISE
    const unsigned int* __restrict__ eps_id_v,
    const float* __restrict__ sigma_eps_b,
    const float* __restrict__ np_mix_b,
#endif
    float* __restrict__ W_T,
    float2* __restrict__ ce_mat_T,
    float* __restrict__ g_u,
    float* __restrict__ g_h,
    float* __restrict__ g_theta,
    float* __restrict__ g_h_bar,
#if USE_FLUID
#if USE_SCALAR_RHO
    float* __restrict__ g_rho,
#endif
    float* __restrict__ g_vel_x,
    float* __restrict__ g_vel_y,
#if SPACE_DIM == 3
    float* __restrict__ g_vel_z,
#endif
#endif
    float* __restrict__ g_r_bar,
    float* __restrict__ g_reward_sum,
    float* __restrict__ g_dead_cnt,
    float* __restrict__ g_act_cnt,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht,
    double* __restrict__ diag_acc,
    float* __restrict__ diag_extrema
) {
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;
    int i = tid;
    bool active = (i < n_tis);

    int g = geom_id_b[b];
    int g_syn_base = g * (K_SYN * n_tis);
    int base_edge = b * (K_SYN * n_tis);
    int w_world = b % b_unit;
    int my_d_ticks = d_ticks_b[b];

    __shared__ float sh_src[MAX_SRC];
    __shared__ float sh_u_eff[MAX_TIS];
    __shared__ float sh_r_bar;
    __shared__ float sh_delta;
    __shared__ float sh_r_sum;
    __shared__ int sh_dead_sum;
    __shared__ int sh_act_sum;
#if USE_FLUID
#if USE_SCALAR_RHO
    __shared__ float sh_log_r[MAX_TIS];
#endif
    __shared__ float sh_vel_x[MAX_TIS];
    __shared__ float sh_vel_y[MAX_TIS];
#if SPACE_DIM == 3
    __shared__ float sh_vel_z[MAX_TIS];
#endif
#if USE_SCALAR_RHO
    __shared__ float sh_rho[MAX_TIS];
    __shared__ float sh_dam[MAX_TIS];
    __shared__ float sh_vhnx[MAX_TIS];
    __shared__ float sh_vhny[MAX_TIS];
#if SPACE_DIM == 3
    __shared__ float sh_vhnz[MAX_TIS];
#endif
    __shared__ float sh_col_max[MAX_TIS];
    __shared__ float sh_col_inv_sum[MAX_TIS];
#endif
    __shared__ float sh_r0[BLOCK_THREADS];
    __shared__ float sh_r1[BLOCK_THREADS];
#if USE_SCALAR_RHO
    __shared__ float sh_r2[BLOCK_THREADS];
    __shared__ float sh_r3[BLOCK_THREADS];
#endif
#endif

    float u_i = 0.0f, h_i = 0.0f, theta_i = 0.0f, h_bar_i = 0.0f;
    float p_lu = 0.5f, p_le = 0.30f, p_lb = 0.008f, p_cmix = 0.5f;
    float p_ew = 0.2f, p_ws = 2.5f, p_htgt = 0.06f, p_eth = 0.006f, p_lth = 0.0015f;
    float lam_r = lam_r_b[b];
    float r_floor = r_floor_b[b];
#if USE_NOISE
    unsigned int my_eps_id = 0u;
    float sig_eps = sigma_eps_b[b];
    float np_mix = np_mix_b[b];
#endif
#if USE_FLUID
    int g_fl_base = g * (K_FL * n_tis);
    int fl_base = b * (K_FL * n_tis);
    int deg_i = 1;
    float vx_i = 0.0f, vy_i = 0.0f;
#if SPACE_DIM == 3
    float vz_i = 0.0f;
#endif
    float p_nu = 0.28f, p_cf = 0.8f;
    float p_calpha = c_alpha_b[b];
    double acc_vx = 0.0, acc_vn = 0.0;
#if USE_SCALAR_RHO
    float rho_i = 1.0f;
    float inv_2l2_fl = inv_two_l2_fl_b[b];
    float p_cp = c_p_b[b], p_cdam = c_dam_b[b], p_crho = c_rho_b[b];
    float min_rho_blk = diag_extrema[b * 3 + 0];
    float mdrift_blk = diag_extrema[b * 3 + 1];
#endif
#endif
    float max_w_blk = diag_extrema[b * 3 + 2];

    if (active) {
        int bt = b * n_tis + i;
        u_i = g_u[bt];
        h_i = g_h[bt];
        theta_i = g_theta[bt];
        h_bar_i = g_h_bar[bt];
        p_lu = lam_u_v[bt];
        p_le = lam_e_v[bt];
        p_lb = lam_bar_v[bt];
        p_cmix = cov_mix_v[bt];
        p_ew = eta_w_v[bt];
        p_ws = w_scale_v[bt];
        p_htgt = h_target_v[bt];
        p_eth = eta_th_v[bt];
        p_lth = 0.25f * p_eth;
#if USE_NOISE
        my_eps_id = eps_id_v[bt];
#endif
#if USE_FLUID
        deg_i = (int)fl_deg_u[g * n_tis + i];
#if USE_SCALAR_RHO
        rho_i = g_rho[bt];
#endif
        vx_i = g_vel_x[bt];
        vy_i = g_vel_y[bt];
#if SPACE_DIM == 3
        vz_i = g_vel_z[bt];
#endif
        p_nu = nu_v[bt];
        p_cf = c_f_v[bt];
#endif
    }
    if (tid == 0) {
        sh_r_bar = g_r_bar[b];
        sh_r_sum = g_reward_sum[b];
        sh_dead_sum = 0;
        sh_act_sum = 0;
    }
    __syncthreads();

    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
#if USE_NOISE
        float eps_i = (active && !det_noise) ? rademacher_trial_dev(noise_seed, b, k, my_eps_id) : 0.0f;
#endif
        #pragma unroll 1
        for (int tau = 0; tau < my_d_ticks; ++tau) {
            if (tid < p_dim) {
                sh_src[tid] = omit_sensory ? 0.0f : obs_unit[(k * b_unit + w_world) * p_dim + tid];
            }
            if (active) {
                sh_src[p_dim + i] = h_i;
            }
            __syncthreads();

            float syn_i = 0.0f;
#if USE_FLUID
            float vhx = 0.0f, vhy = 0.0f;
            float fix_num = 0.0f, fiy_num = 0.0f;
#if SPACE_DIM == 3
            float vhz = 0.0f;
            float fiz_num = 0.0f;
#endif
            if (active) {
#if SPACE_DIM == 3
                float inv_v = rsqrtf(vx_i * vx_i + vy_i * vy_i + vz_i * vz_i + 1.0f);
                vhx = vx_i * inv_v; vhy = vy_i * inv_v; vhz = vz_i * inv_v;
#else
                float inv_v = rsqrtf(vx_i * vx_i + vy_i * vy_i + 1.0f);
                vhx = vx_i * inv_v; vhy = vy_i * inv_v;
#endif
                #pragma unroll 4
                for (int m = 0; m < K_SYN; ++m) {
                    int off = m * n_tis + i;
                    int g_idx = g_syn_base + off;
                    int b_idx = base_edge + off;
                    int j = (int)syn_nb_uT[g_idx];
                    float ks = k_syn_hat_T[b_idx];
                    float wv = W_T[b_idx];
                    float ux = syn_ux_uT[g_idx];
                    float uy = syn_uy_uT[g_idx];
#if SPACE_DIM == 3
                    float uz = syn_uz_uT[g_idx];
                    float dot_v = vhx * ux + vhy * uy + vhz * uz;
#else
                    float dot_v = vhx * ux + vhy * uy;
#endif
                    float alpha = fmaxf(0.05f, 1.0f + p_calpha * dot_v);
                    float ks_a_src = ks * alpha * sh_src[j];
                    syn_i += ks_a_src * wv;
                    float mag = ks_a_src * fabsf(wv);
                    fix_num += mag * ux;
                    fiy_num += mag * uy;
#if SPACE_DIM == 3
                    fiz_num += mag * uz;
#endif
                }
#if USE_SCALAR_RHO
                float gain_i = fmaxf(0.05f, 1.0f + p_crho * (rho_i - 1.0f));
                syn_i *= gain_i;
#endif
            }
#else
            if (active) {
                #pragma unroll 4
                for (int m = 0; m < K_SYN; ++m) {
                    int off = m * n_tis + i;
                    int j = (int)syn_nb_uT[g_syn_base + off];
                    int b_idx = base_edge + off;
                    syn_i += k_syn_hat_T[b_idx] * W_T[b_idx] * sh_src[j];
                }
            }
#endif

            float tu_i = 0.0f;
            float h_post_i = 0.0f;
            if (active) {
                u_i = (1.0f - p_lu) * u_i + p_lu * syn_i;
                float u_eff_i = u_i + theta_i;
#if USE_NOISE
                u_eff_i += sig_eps * eps_i;
#endif
                tu_i = tanhf(u_eff_i);
                h_i = fmaxf(tu_i, 0.0f);
                sh_u_eff[i] = u_eff_i;

                theta_i = (1.0f - p_lth) * theta_i + p_eth * (p_htgt - h_i);

                h_bar_i = (1.0f - p_lb) * h_bar_i + p_lb * h_i;
                float h_cov_i = h_i - p_cmix * h_bar_i;
#if USE_NOISE
                float deriv_i = (u_eff_i > 0.0f || i >= n_mid) ? (1.0f - tu_i * tu_i) : 0.0f;
                h_post_i = (1.0f - np_mix) * h_cov_i + np_mix * (eps_i * deriv_i);
#else
                h_post_i = h_cov_i;
#endif
            }
#if USE_FLUID
            if (active) {
#if USE_SCALAR_RHO
                sh_log_r[i] = logf(rho_i + 1e-30f);
#endif
                sh_vel_x[i] = vx_i;
                sh_vel_y[i] = vy_i;
#if SPACE_DIM == 3
                sh_vel_z[i] = vz_i;
#endif
#if USE_SCALAR_RHO
                sh_rho[i] = rho_i;
                sh_dam[i] = -p_cdam * fmaxf(-tu_i, 0.0f);
#endif
            }
#endif
            __syncthreads();

#if USE_FLUID
            if (active) {
                float f_mul = p_cf * h_i;
                float fix = f_mul * fix_num;
                float fiy = f_mul * fiy_num;
#if SPACE_DIM == 3
                float fiz = f_mul * fiz_num;
#endif

                float kvx = 0.0f, kvy = 0.0f;
#if SPACE_DIM == 3
                float kvz = 0.0f;
#endif
#if USE_SCALAR_RHO
                float rpx = 0.0f, rpy = 0.0f;
#if SPACE_DIM == 3
                float rpz = 0.0f;
#endif
                float lri = sh_log_r[i];
#endif
                #pragma unroll 1
                for (int m = 0; m < deg_i; ++m) {
                    int off = m * n_tis + i;
                    int gf_idx = g_fl_base + off;
                    int kn = (int)fl_nb_uT[gf_idx];
                    float wfl = k_fl_tilde_T[fl_base + off];
#if USE_SCALAR_RHO
                    float rep = wfl * (lri - sh_log_r[kn]);
                    rpx += rep * fl_ux_uT[gf_idx];
                    rpy += rep * fl_uy_uT[gf_idx];
#endif
                    kvx += wfl * sh_vel_x[kn];
                    kvy += wfl * sh_vel_y[kn];
#if SPACE_DIM == 3
#if USE_SCALAR_RHO
                    rpz += rep * fl_uz_uT[gf_idx];
#endif
                    kvz += wfl * sh_vel_z[kn];
#endif
                }
#if USE_SCALAR_RHO
                vx_i = (1.0f - p_nu) * kvx + fix + p_cp * rpx;
                vy_i = (1.0f - p_nu) * kvy + fiy + p_cp * rpy;
#if SPACE_DIM == 3
                vz_i = (1.0f - p_nu) * kvz + fiz + p_cp * rpz;
                float inv_vn = rsqrtf(vx_i * vx_i + vy_i * vy_i + vz_i * vz_i + 1.0f);
                sh_vhnx[i] = vx_i * inv_vn; sh_vhny[i] = vy_i * inv_vn; sh_vhnz[i] = vz_i * inv_vn;
#else
                float inv_vn = rsqrtf(vx_i * vx_i + vy_i * vy_i + 1.0f);
                sh_vhnx[i] = vx_i * inv_vn; sh_vhny[i] = vy_i * inv_vn;
#endif
#else
                vx_i = (1.0f - p_nu) * kvx + fix;
                vy_i = (1.0f - p_nu) * kvy + fiy;
#if SPACE_DIM == 3
                vz_i = (1.0f - p_nu) * kvz + fiz;
#endif
#endif
            }
#if USE_SCALAR_RHO
            __syncthreads();

            // 1-pass online softmax + pull advection using precomputed symmetric unit vectors & SFU __expf
            if (active) {
                float vkx = sh_vhnx[i], vky = sh_vhny[i];
#if SPACE_DIM == 3
                float vkz = sh_vhnz[i];
#endif
                float max_s = -1e30f;
                float sum_e = 0.0f;
                #pragma unroll 1
                for (int m = 0; m < deg_i; ++m) {
                    int gf_idx = g_fl_base + m * n_tis + i;
                    int jn = (int)fl_nb_uT[gf_idx];
#if SPACE_DIM == 3
                    float dot_v = vkx * fl_ux_uT[gf_idx] + vky * fl_uy_uT[gf_idx] + vkz * fl_uz_uT[gf_idx];
#else
                    float dot_v = vkx * fl_ux_uT[gf_idx] + vky * fl_uy_uT[gf_idx];
#endif
                    float s = -fl_d2_uT[gf_idx] * inv_2l2_fl + dot_v + sh_dam[jn];
                    if (m == 0) {
                        max_s = s;
                        sum_e = 1.0f;
                    } else if (s > max_s) {
                        sum_e = sum_e * __expf(max_s - s) + 1.0f;
                        max_s = s;
                    } else {
                        sum_e += __expf(s - max_s);
                    }
                }
                sh_col_max[i] = max_s;
                sh_col_inv_sum[i] = 1.0f / sum_e;
            }
            __syncthreads();
            if (active) {
                float d_i = sh_dam[i];
                float r_new = 0.0f;
                #pragma unroll 1
                for (int m = 0; m < deg_i; ++m) {
                    int gf_idx = g_fl_base + m * n_tis + i;
                    int kn = (int)fl_nb_uT[gf_idx];
#if SPACE_DIM == 3
                    float dot_v = -(sh_vhnx[kn] * fl_ux_uT[gf_idx] + sh_vhny[kn] * fl_uy_uT[gf_idx] + sh_vhnz[kn] * fl_uz_uT[gf_idx]);
#else
                    float dot_v = -(sh_vhnx[kn] * fl_ux_uT[gf_idx] + sh_vhny[kn] * fl_uy_uT[gf_idx]);
#endif
                    float s = -fl_d2_uT[gf_idx] * inv_2l2_fl + dot_v + d_i;
                    r_new += __expf(s - sh_col_max[kn]) * sh_col_inv_sum[kn] * sh_rho[kn];
                }
                rho_i = r_new;
            }
#endif

            sh_r0[tid] = active ? vx_i : 0.0f;
#if SPACE_DIM == 3
            sh_r1[tid] = active ? sqrtf(vx_i * vx_i + vy_i * vy_i + vz_i * vz_i) : 0.0f;
#else
            sh_r1[tid] = active ? sqrtf(vx_i * vx_i + vy_i * vy_i) : 0.0f;
#endif
#if USE_SCALAR_RHO
            sh_r2[tid] = active ? rho_i : 0.0f;
            sh_r3[tid] = active ? rho_i : 1e30f;
#endif
            __syncthreads();
            if (tid < 96) {
                sh_r0[tid] += sh_r0[tid + 128];
                sh_r1[tid] += sh_r1[tid + 128];
#if USE_SCALAR_RHO
                sh_r2[tid] += sh_r2[tid + 128];
                sh_r3[tid] = fminf(sh_r3[tid], sh_r3[tid + 128]);
#endif
            }
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) {
                if (tid < s) {
                    sh_r0[tid] += sh_r0[tid + s];
                    sh_r1[tid] += sh_r1[tid + s];
#if USE_SCALAR_RHO
                    sh_r2[tid] += sh_r2[tid + s];
                    sh_r3[tid] = fminf(sh_r3[tid], sh_r3[tid + s]);
#endif
                }
                __syncthreads();
            }
            if (tid == 0) {
                float inv_n = 1.0f / (float)n_tis;
                acc_vx += (double)(sh_r0[0] * inv_n);
                acc_vn += (double)(sh_r1[0] * inv_n);
#if USE_SCALAR_RHO
                min_rho_blk = fminf(min_rho_blk, sh_r3[0]);
                mdrift_blk = fmaxf(mdrift_blk, fabsf(sh_r2[0] * inv_n - 1.0f));
#endif
            }
#endif

            int is_commit = (tau == my_d_ticks - 1);
            if (tid == 0) {
                sh_delta = 0.0f;
                if (is_commit) {
                    int rdy = (int)rdy_unit[k * b_unit + w_world];
                    int best_a = 0;
                    float best_v = sh_u_eff[n_mid];
                    int pos_cnt = (best_v > 0.0f) ? 1 : 0;
                    for (int a = 1; a < a_dim; ++a) {
                        float val = sh_u_eff[n_mid + a];
                        if (val > 0.0f) ++pos_cnt;
                        if (val > best_v) {
                            best_v = val;
                            best_a = a;
                        }
                    }
                    int hit = (rdy && (best_a == tgt_unit[k * b_unit + w_world])) ? 1 : 0;
                    float r_env = rdy ? (hit ? r_hit : r_miss) : r_off;
                    sh_r_sum += r_env;
                    if (rdy) {
                        if (best_v <= 0.0f) ++sh_dead_sum;
                        sh_act_sum += pos_cnt;
                    }
                    if (rec_rew) rec_rew[k * B + b] = r_env;
                    if (rec_cm) rec_cm[k * B + b] = (unsigned char)(rdy ? 1 : 0);
                    if (rec_ht) rec_ht[k * B + b] = (unsigned char)hit;

                    if (PLASTIC && rdy) {
                        float r_eff = shuf_mode ? shuf_r[k * B + b] : r_env;
                        sh_delta = r_eff - fmaxf(r_floor, sh_r_bar);
                        sh_r_bar = (1.0f - lam_r) * sh_r_bar + lam_r * r_eff;
                    }
                }
            }
            __syncthreads();

            if (PLASTIC) {
                float one_minus_le = 1.0f - p_le;
                float dl = sh_delta;
                int do_w = (is_commit && dl != 0.0f) ? 1 : 0;
                float row_max_w = 0.0f;
                if (active) {
                    #pragma unroll 4
                    for (int m = 0; m < K_SYN; ++m) {
                        int off = m * n_tis + i;
                        int g_idx = g_syn_base + off;
                        int b_idx = base_edge + off;
                        int j = (int)syn_nb_uT[g_idx];
#if USE_FLUID
#if SPACE_DIM == 3
                        float dot_v = vhx * syn_ux_uT[g_idx] + vhy * syn_uy_uT[g_idx] + vhz * syn_uz_uT[g_idx];
#else
                        float dot_v = vhx * syn_ux_uT[g_idx] + vhy * syn_uy_uT[g_idx];
#endif
                        float q_ij = fmaxf(0.05f, 1.0f + p_calpha * dot_v) * sh_src[j];
#else
                        float q_ij = sh_src[j];
#endif
                        float2 ce = ce_mat_T[b_idx];
                        ce.x = one_minus_le * ce.x + p_le * (h_post_i * q_ij);
                        ce.y = one_minus_le * ce.y + p_le * ce.x;
                        ce_mat_T[b_idx] = ce;
                        if (do_w) {
                            float d_rew = dl * ce.y;
                            float gamma = p_ew * fabsf(d_rew);
                            float exp_g = __expf(-gamma);
                            float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
                            float w_new = W_T[b_idx] * exp_g + p_ws * sgn * (1.0f - exp_g);
                            W_T[b_idx] = w_new;
                            row_max_w = fmaxf(row_max_w, fabsf(w_new));
                        }
                    }
                }
                if (do_w) {
#if USE_FLUID
                    sh_r0[tid] = active ? row_max_w : 0.0f;
                    __syncthreads();
                    if (tid < 96) sh_r0[tid] = fmaxf(sh_r0[tid], sh_r0[tid + 128]);
                    __syncthreads();
                    for (int s = 64; s > 0; s >>= 1) {
                        if (tid < s) sh_r0[tid] = fmaxf(sh_r0[tid], sh_r0[tid + s]);
                        __syncthreads();
                    }
                    if (tid == 0) max_w_blk = fmaxf(max_w_blk, sh_r0[0]);
#else
                    if (active) sh_u_eff[i] = row_max_w;
                    __syncthreads();
                    if (tid == 0) {
                        for (int q = 0; q < n_tis; ++q) max_w_blk = fmaxf(max_w_blk, sh_u_eff[q]);
                    }
#endif
                }
            }
            __syncthreads();
        }
    }

    if (active) {
        int bt = b * n_tis + i;
        g_u[bt] = u_i;
        g_h[bt] = h_i;
        g_theta[bt] = theta_i;
        g_h_bar[bt] = h_bar_i;
#if USE_FLUID
#if USE_SCALAR_RHO
        g_rho[bt] = rho_i;
#endif
        g_vel_x[bt] = vx_i;
        g_vel_y[bt] = vy_i;
#if SPACE_DIM == 3
        g_vel_z[bt] = vz_i;
#endif
#endif
    }
    if (tid == 0) {
        g_r_bar[b] = sh_r_bar;
        g_reward_sum[b] = sh_r_sum;
        g_dead_cnt[b] += (float)sh_dead_sum;
        g_act_cnt[b] += (float)sh_act_sum;
#if USE_FLUID
        diag_acc[b * 2 + 0] += acc_vx;
        diag_acc[b * 2 + 1] += acc_vn;
#if USE_SCALAR_RHO
        diag_extrema[b * 3 + 0] = min_rho_blk;
        diag_extrema[b * 3 + 1] = mdrift_blk;
#endif
#endif
        diag_extrema[b * 3 + 2] = max_w_blk;
    }
}
"""


def _init_nvrtc() -> tuple[ctypes.CDLL, ctypes.CDLL, str]:
    global _NVRTC_DLL, _CUDA_DLL, _NVRTC_NAME
    if _NVRTC_DLL is not None and _CUDA_DLL is not None:
        return _NVRTC_DLL, _CUDA_DLL, _NVRTC_NAME

    torch.zeros(1, device="cuda").item()
    lib_dir = Path(torch.__file__).parent / "lib"
    if hasattr(os, "add_dll_directory") and lib_dir.is_dir():
        os.add_dll_directory(str(lib_dir))
    nvrtc_cands = sorted(p for p in glob.glob(str(lib_dir / "nvrtc64_*.dll")) if ".alt." not in p)
    if not nvrtc_cands:
        raise RuntimeError(f"nvrtc64_*.dll not found in {lib_dir}")
    nvrtc_path = Path(nvrtc_cands[-1])
    nvrtc = ctypes.CDLL(str(nvrtc_path))
    nvcuda = ctypes.CDLL("nvcuda.dll")

    nvrtc.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    nvcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    nvcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
    nvcuda.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
    ]

    _NVRTC_DLL = nvrtc
    _CUDA_DLL = nvcuda
    _NVRTC_NAME = nvrtc_path.name
    return nvrtc, nvcuda, _NVRTC_NAME


def _get_highres_kernel(
    *, space_dim: int, use_fluid: bool, plastic: bool, use_noise: bool, device: torch.device, use_scalar_rho: bool = True
) -> tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, int]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    sd, uf, pl, un = int(space_dim), int(use_fluid), int(plastic), int(use_noise)
    usr = int(bool(use_scalar_rho)) if use_fluid else 0
    key = (maj, min_, sd, uf, usr, pl, un)
    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    if key in _KERNEL_CACHE:
        _, fn, attrs = _KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    src = (
        _HIGHRES_CUDA_TEMPLATE.replace("__SPACE_DIM__", str(sd))
        .replace("__USE_FLUID__", str(uf))
        .replace("__USE_SCALAR_RHO__", str(usr))
        .replace("__PLASTIC__", str(pl))
        .replace("__USE_NOISE__", str(un))
    )
    cuda_ver = str(torch.version.cuda or "unknown")
    digest = hashlib.sha256(f"v2fast|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|sd={sd}|uf={uf}|usr={usr}|pl={pl}|un={un}|{src}".encode("utf-8")).hexdigest()[:32]

    cache_dir_str = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip()
    cache_dir: Path | None = None
    if os.environ.get("AGI_NVRTC_DISABLE_CACHE", "").strip() != "1":
        cache_dir = Path(cache_dir_str) if cache_dir_str else (Path(tempfile.gettempdir()) / "agi_nvrtc_cache")

    raw_bytes: bytes | None = None
    if cache_dir is not None:
        for ext in (".cubin", ".ptx"):
            cpath = cache_dir / f"highres_{digest}{ext}"
            if cpath.is_file():
                raw_bytes = cpath.read_bytes()
                break

    if not raw_bytes:
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"highres_fluid_v2.cu", 0, None, None)
        assert rc == 0, f"nvrtcCreateProgram failed: {rc}"
        opts = (ctypes.c_char_p * 1)(f"--gpu-architecture=sm_{maj}{min_}".encode("utf-8"))
        rc_comp = nvrtc.nvrtcCompileProgram(prog, 1, opts)
        ext = ".cubin"
        if rc_comp == 0:
            sz = ctypes.c_size_t()
            if nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                buf = ctypes.create_string_buffer(sz.value)
                assert nvrtc.nvrtcGetCUBIN(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
                raw_bytes = buf.raw
        if not raw_bytes:
            ext = ".ptx"
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            prog = ctypes.c_void_p()
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"highres_fluid_v2.cu", 0, None, None) == 0
            opts_p = (ctypes.c_char_p * 1)(f"--gpu-architecture=compute_{maj}{min_}".encode("utf-8"))
            if nvrtc.nvrtcCompileProgram(prog, 1, opts_p) != 0:
                lsz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsz))
                lbuf = ctypes.create_string_buffer(max(1, lsz.value))
                nvrtc.nvrtcGetProgramLog(prog, ctypes.cast(lbuf, ctypes.c_void_p))
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"NVRTC compile failed:\n{lbuf.value.decode('utf-8', errors='replace')}")
            sz = ctypes.c_size_t()
            assert nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
            buf = ctypes.create_string_buffer(sz.value)
            assert nvrtc.nvrtcGetPTX(prog, ctypes.cast(buf, ctypes.c_void_p)) == 0
            raw_bytes = buf.raw
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_hr_{digest}_", dir=str(cache_dir))
            with os.fdopen(fd, "wb") as f:
                f.write(raw_bytes)
            os.replace(tmp_name, cache_dir / f"highres_{digest}{ext}")

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"highres_fluid_chunk") == 0
    shm, loc, regs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    nvcuda.cuFuncGetAttribute(ctypes.byref(shm), 1, fn)   # CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
    nvcuda.cuFuncGetAttribute(ctypes.byref(loc), 3, fn)   # CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
    nvcuda.cuFuncGetAttribute(ctypes.byref(regs), 4, fn)  # CU_FUNC_ATTRIBUTE_NUM_REGS = 4
    attrs = {"shared_bytes": int(shm.value), "local_spill_bytes": int(loc.value), "num_regs": int(regs.value)}
    assert attrs["local_spill_bytes"] == 0, f"Register spill in highres_fluid(sd={sd},uf={uf},usr={usr},pl={pl},un={un}): {attrs}"
    _KERNEL_CACHE[key] = (mod, fn, attrs)
    return nvcuda, fn, attrs


def query_highres_kernel_attrs(
    device: torch.device, *, space_dim: int, use_fluid: bool, plastic: bool, use_noise: bool, use_scalar_rho: bool = True
) -> dict[str, int]:
    _, _, attrs = _get_highres_kernel(
        space_dim=space_dim, use_fluid=use_fluid, plastic=plastic, use_noise=use_noise, device=device, use_scalar_rho=use_scalar_rho
    )
    return dict(attrs)


def _expand_node_param(
    val: float | torch.Tensor,
    b_size: int,
    n_tis: int,
    device: torch.device,
    min_val: float | None = None,
) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=torch.float32)
        if t.ndim == 0:
            t = t.view(1, 1).expand(b_size, n_tis)
        elif t.ndim == 1:
            t = t[:, None].expand(b_size, n_tis)
        elif t.ndim == 2:
            if t.shape != (b_size, n_tis):
                raise ValueError(f"Expected ({b_size}, {n_tis}), got {tuple(t.shape)}")
        else:
            raise ValueError(f"Unsupported tensor ndim={t.ndim}")
        return (t.clamp_min(min_val) if min_val is not None else t).contiguous()
    t = torch.full((b_size, n_tis), float(val), dtype=torch.float32, device=device)
    return (t.clamp_min(min_val) if min_val is not None else t).contiguous()


def _build_sparse_geometry(
    *,
    pos_s_u: torch.Tensor,     # (U, P, d)
    pos_mid_u: torch.Tensor,   # (U, N_mid, d)
    pos_m_u: torch.Tensor,     # (U, A, d)
    port_dim: int,
    n_mid: int,
    action_dim: int,
) -> dict[str, Any]:
    """Build deterministic zero-shortcut `K_SYN=32` & symmetric `K_FL=32` tables + static unit vectors."""
    u_cnt = int(pos_mid_u.shape[0])
    n_tis = n_mid + action_dim
    dev = pos_mid_u.device

    pos_tis_u = torch.cat([pos_mid_u, pos_m_u], dim=1)  # (U, N_tis, d)
    pos_src_u = torch.cat([pos_s_u, pos_tis_u], dim=1)  # (U, N_src, d)

    # 1. Synaptic sparse neighbor list + unit vectors u_{j->i}
    d_ts = _wrap_diff(pos_tis_u[:, :, None, :], pos_src_u[:, None, :, :])  # pos_i - pos_j
    d2_ts = (d_ts * d_ts).sum(dim=-1)  # (U, N_tis, N_src)
    ti = torch.arange(n_tis, dtype=torch.long, device=dev)
    d2_ts[:, ti, port_dim + ti] = float("inf")
    syn_d2_u, syn_nb_raw = torch.topk(d2_ts, K_SYN, dim=-1, largest=False, sorted=True)  # (U, N_tis, K_SYN)
    u_idx_3 = torch.arange(u_cnt, dtype=torch.long, device=dev)[:, None, None]
    d_ji_u = d_ts[u_idx_3, ti[None, :, None], syn_nb_raw]  # (U, N_tis, K_SYN, d)
    inv_d_ji_u = torch.where(syn_d2_u > 1e-12, torch.rsqrt(syn_d2_u.clamp_min(1e-12)), 0.0)
    syn_u_u = (d_ji_u * inv_d_ji_u[..., None]).contiguous()
    syn_nb_u = syn_nb_raw.to(torch.int16).contiguous()

    # 2. Exact symmetric fluid neighbor list + unit vectors u_{i->k} & d2
    d_tt = _wrap_diff(pos_tis_u[:, None, :, :], pos_tis_u[:, :, None, :])  # [u, i, k] = pos_k - pos_i
    d2_tt = (d_tt * d_tt).sum(dim=-1)  # (U, N_tis, N_tis)
    d2_tt_ns = d2_tt.clone()
    d2_tt_ns[:, ti, ti] = float("inf")
    _, base_nb = torch.topk(d2_tt_ns, 16, dim=-1, largest=False, sorted=True)

    fl_nb_l: list[torch.Tensor] = []
    fl_deg_l: list[torch.Tensor] = []
    d2_tt_cpu = d2_tt.detach().cpu()
    base_nb_cpu = base_nb.detach().cpu()
    for u_i in range(u_cnt):
        adj = torch.zeros((n_tis, n_tis), dtype=torch.bool)
        row_idx = torch.arange(n_tis)[:, None]
        adj[row_idx, base_nb_cpu[u_i]] = True
        adj = adj | adj.T
        adj.fill_diagonal_(False)
        d2_mat = d2_tt_cpu[u_i]
        while int(adj.sum(dim=-1).max().item()) > (K_FL - 1):
            degs = adj.sum(dim=-1)
            u_node = int(torch.argmax(degs).item())
            nbrs = torch.nonzero(adj[u_node], as_tuple=False).squeeze(-1)
            far_pos = int(torch.argmax(d2_mat[u_node, nbrs]).item())
            v_node = int(nbrs[far_pos].item())
            adj[u_node, v_node] = False
            adj[v_node, u_node] = False
        assert bool((adj == adj.T).all().item())
        assert not bool(adj.diagonal().any().item())
        assert int(adj.sum(dim=-1).max().item()) <= K_FL - 1

        nb_mat = torch.full((n_tis, K_FL), -1, dtype=torch.int16)
        deg_vec = torch.zeros((n_tis,), dtype=torch.int16)
        for ni in range(n_tis):
            nbrs = torch.nonzero(adj[ni], as_tuple=False).squeeze(-1)
            if nbrs.numel() > 0:
                dists = d2_mat[ni, nbrs]
                order = torch.argsort(dists)
                nbrs_sorted = nbrs[order].to(torch.int16)
                nb_mat[ni, 0] = ni
                nb_mat[ni, 1 : 1 + nbrs_sorted.numel()] = nbrs_sorted
                deg_vec[ni] = 1 + int(nbrs_sorted.numel())
            else:
                nb_mat[ni, 0] = ni
                deg_vec[ni] = 1
        fl_nb_l.append(nb_mat)
        fl_deg_l.append(deg_vec)

    fl_nb_u = torch.stack(fl_nb_l, dim=0).to(device=dev)
    fl_deg_u = torch.stack(fl_deg_l, dim=0).to(device=dev)
    fl_mask_u = fl_nb_u >= 0
    fl_nb_c_u = fl_nb_u.clamp_min(0).long()
    pos_fl_u = pos_tis_u[u_idx_3, fl_nb_c_u]
    d_ik_u = _wrap_diff(pos_fl_u, pos_tis_u[:, :, None, :])  # pos_k - pos_i
    fl_d2_u = torch.where(fl_mask_u, (d_ik_u * d_ik_u).sum(dim=-1), 0.0).contiguous()
    inv_d_ik_u = torch.where((fl_d2_u > 1e-12) & fl_mask_u, torch.rsqrt(fl_d2_u.clamp_min(1e-12)), 0.0)
    fl_u_u = (d_ik_u * inv_d_ik_u[..., None]).contiguous()

    return {
        "syn_nb_u": syn_nb_u,
        "syn_d2_u": syn_d2_u.contiguous(),
        "syn_u_u": syn_u_u,
        "fl_nb_u": fl_nb_u.contiguous(),
        "fl_deg_u": fl_deg_u.contiguous(),
        "fl_d2_u": fl_d2_u,
        "fl_u_u": fl_u_u,
    }


def init_highres_fluid_batch(
    *,
    b_size: int,
    space_dim: int,
    port_dim: int,
    n_mid: int,
    action_dim: int,
    birth_seeds: list[int],
    device: torch.device,
    use_fluid: bool,
    use_noise: bool,
    use_scalar_rho: bool = True,
    z_init_std: float | torch.Tensor = 0.55,
    lam_u: float | torch.Tensor = 0.50,
    lam_e: float | torch.Tensor = 0.30,
    lam_bar: float | torch.Tensor = 0.008,
    cov_mix: float | torch.Tensor = 0.50,
    eta_w: float | torch.Tensor = 0.20,
    w_scale: float | torch.Tensor = 2.50,
    h_target: float | torch.Tensor = 0.06,
    eta_th: float | torch.Tensor = 0.006,
    l_syn: float | torch.Tensor = 0.14,
    lam_r: float | torch.Tensor = 0.05,
    r_floor: float | torch.Tensor = -0.15,
    l_field: float | torch.Tensor = 0.14,
    nu: float | torch.Tensor = 0.28,
    c_f: float | torch.Tensor = 0.80,
    c_p: float | torch.Tensor = 0.80,
    c_dam: float | torch.Tensor = 0.60,
    c_alpha: float | torch.Tensor = 0.60,
    c_rho: float | torch.Tensor = 0.60,
    sigma_eps: float | torch.Tensor = 0.0,
    np_mix: float | torch.Tensor = 0.0,
    d_ticks: int | torch.Tensor = 20,
    noise_seed: int = 12345,
    node_param_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize `(state_bufs, param_bufs)` with L2-resident deduplicated geometry & `float2` traces."""
    if len(birth_seeds) != b_size:
        raise ValueError(f"Expected {b_size} birth_seeds, got {len(birth_seeds)}")
    p_dim, n_m, a_dim = int(port_dim), int(n_mid), int(action_dim)
    n_tis = n_m + a_dim
    n_src = p_dim + n_tis
    if n_tis > MAX_TIS or n_src > MAX_SRC:
        raise ValueError(f"Tissue size ({n_tis}, {n_src}) exceeds compile caps ({MAX_TIS}, {MAX_SRC})")

    uniq_map: dict[int, int] = {}
    uniq_seeds: list[int] = []
    seed_idx_list: list[int] = []
    for rs in birth_seeds:
        sk = int(rs)
        if sk not in uniq_map:
            uniq_map[sk] = len(uniq_seeds)
            uniq_seeds.append(sk)
        seed_idx_list.append(uniq_map[sk])

    cpu_dev = torch.device("cpu")
    uncached_seeds: list[int] = []
    for sk in uniq_seeds:
        ckey = (int(space_dim), p_dim, n_m, a_dim, sk)
        if ckey in _GEOM_CACHE:
            _GEOM_CACHE.move_to_end(ckey)
        else:
            uncached_seeds.append(sk)

    if uncached_seeds:
        pos_mid_new_l, zw_new_l = [], []
        for sk in uncached_seeds:
            g = torch.Generator(device="cpu").manual_seed(sk)
            pos_mid_new_l.append(torch.rand((n_m, space_dim), generator=g, dtype=torch.float32))
            zw_new_l.append(torch.randn((n_tis, K_SYN), generator=g, dtype=torch.float32))
        pos_mid_new_u = torch.stack(pos_mid_new_l, dim=0)
        zw_new_u = torch.stack(zw_new_l, dim=0)
        ps_cpu = default_sensory_coords(p_dim, space_dim, cpu_dev)
        pm_cpu = default_motor_coords(a_dim, space_dim, cpu_dev)
        pos_s_new_u = ps_cpu[None, :, :].expand(len(uncached_seeds), p_dim, space_dim).contiguous()
        pos_m_new_u = pm_cpu[None, :, :].expand(len(uncached_seeds), a_dim, space_dim).contiguous()
        topo_new = _build_sparse_geometry(
            pos_s_u=pos_s_new_u, pos_mid_u=pos_mid_new_u, pos_m_u=pos_m_new_u,
            port_dim=p_dim, n_mid=n_m, action_dim=a_dim,
        )
        for idx_u, sk in enumerate(uncached_seeds):
            ckey = (int(space_dim), p_dim, n_m, a_dim, sk)
            syn_nb_1 = topo_new["syn_nb_u"][idx_u].contiguous()
            sc_1 = int((syn_nb_1[n_m:, :] < p_dim).sum().item())
            _GEOM_CACHE[ckey] = (
                pos_mid_new_u[idx_u].contiguous(),
                zw_new_u[idx_u].contiguous(),
                syn_nb_1,
                topo_new["syn_d2_u"][idx_u].contiguous(),
                topo_new["syn_u_u"][idx_u].contiguous(),
                topo_new["fl_nb_u"][idx_u].contiguous(),
                topo_new["fl_deg_u"][idx_u].contiguous(),
                topo_new["fl_d2_u"][idx_u].contiguous(),
                topo_new["fl_u_u"][idx_u].contiguous(),
                sc_1,
            )
            _GEOM_CACHE.move_to_end(ckey)
            while len(_GEOM_CACHE) > MAX_GEOM_CACHE:
                _GEOM_CACHE.popitem(last=False)

    ps_base = default_sensory_coords(p_dim, space_dim, device)
    pm_base = default_motor_coords(a_dim, space_dim, device)
    u_len = len(uniq_seeds)
    pos_s_u = ps_base[None, :, :].expand(u_len, p_dim, space_dim).contiguous()
    pos_m_u = pm_base[None, :, :].expand(u_len, a_dim, space_dim).contiguous()

    entries = [_GEOM_CACHE[(int(space_dim), p_dim, n_m, a_dim, sk)] for sk in uniq_seeds]
    pos_mid_u = torch.stack([e[0] for e in entries], dim=0).to(device)
    zw_u = torch.stack([e[1] for e in entries], dim=0).to(device)
    syn_nb_u = torch.stack([e[2] for e in entries], dim=0).to(device)    # (U, N_tis, 32) int16
    syn_d2_u = torch.stack([e[3] for e in entries], dim=0).to(device)    # (U, N_tis, 32)
    syn_u_u = torch.stack([e[4] for e in entries], dim=0).to(device)     # (U, N_tis, 32, d)
    fl_nb_u = torch.stack([e[5] for e in entries], dim=0).to(device)     # (U, N_tis, 32) int16
    fl_deg_u = torch.stack([e[6] for e in entries], dim=0).to(device)    # (U, N_tis) int16
    fl_d2_u = torch.stack([e[7] for e in entries], dim=0).to(device)     # (U, N_tis, 32)
    fl_u_u = torch.stack([e[8] for e in entries], dim=0).to(device)      # (U, N_tis, 32, d)
    s_to_m_shortcuts = sum(e[9] for e in entries)
    pos_src_u = torch.cat([pos_s_u, pos_mid_u, pos_m_u], dim=1).contiguous()  # (U, N_src, d)

    gather_idx = torch.tensor(seed_idx_list, dtype=torch.long, device=device)
    geom_id_b = gather_idx.to(torch.int32).contiguous()

    syn_d2 = syn_d2_u.index_select(0, gather_idx)  # (B, N_tis, 32)
    zw_b = zw_u.index_select(0, gather_idx)        # (B, N_tis, 32)

    if node_param_fn is not None:
        pos_tis_b = pos_src_u[:, p_dim:, :].index_select(0, gather_idx)
        overrides = node_param_fn(pos_tis_b)
        if "lam_u" in overrides:
            lam_u = overrides["lam_u"]
        if "lam_e" in overrides:
            lam_e = overrides["lam_e"]
        if "lam_bar" in overrides:
            lam_bar = overrides["lam_bar"]
        if "cov_mix" in overrides:
            cov_mix = overrides["cov_mix"]
        if "eta_w" in overrides:
            eta_w = overrides["eta_w"]
        if "w_scale" in overrides:
            w_scale = overrides["w_scale"]
        if "h_target" in overrides:
            h_target = overrides["h_target"]
        if "eta_th" in overrides:
            eta_th = overrides["eta_th"]
        if "l_syn" in overrides:
            l_syn = overrides["l_syn"]
        if "nu" in overrides:
            nu = overrides["nu"]
        if "c_f" in overrides:
            c_f = overrides["c_f"]

    z_std_v = _broadcast_vec(z_init_std, 0.55, b_size, device).contiguous()
    lam_u_t = _expand_node_param(lam_u, b_size, n_tis, device)
    lam_e_t = _expand_node_param(lam_e, b_size, n_tis, device)
    lam_bar_t = _expand_node_param(lam_bar, b_size, n_tis, device)
    cov_mix_t = _expand_node_param(cov_mix, b_size, n_tis, device)
    eta_w_t = _expand_node_param(eta_w, b_size, n_tis, device)
    w_scale_t = _expand_node_param(w_scale, b_size, n_tis, device)
    h_target_t = _expand_node_param(h_target, b_size, n_tis, device)
    eta_th_t = _expand_node_param(eta_th, b_size, n_tis, device)
    l_syn_t = _expand_node_param(l_syn, b_size, n_tis, device, min_val=1e-6)

    k_syn_raw = torch.exp(-syn_d2 / (2.0 * l_syn_t[:, :, None] ** 2))
    k_syn_hat = k_syn_raw * torch.rsqrt((k_syn_raw * k_syn_raw).sum(dim=-1, keepdim=True) + 1e-8)

    w_init = (w_scale_t[:, :, None] * torch.tanh(zw_b * z_std_v[:, None, None])).contiguous()
    w_T = w_init.transpose(1, 2).contiguous()

    l_field_b = _broadcast_vec(l_field, 0.14, b_size, device).clamp_min(1e-6)
    inv_two_l2_fl_b = (1.0 / (2.0 * l_field_b * l_field_b)).contiguous()
    if isinstance(d_ticks, torch.Tensor):
        d_ticks_t = d_ticks.to(device=device, dtype=torch.int32).reshape(b_size).clamp_min(1).contiguous()
    else:
        d_ticks_t = torch.full((b_size,), max(1, int(d_ticks)), dtype=torch.int32, device=device)

    if use_fluid:
        fl_d2_b = fl_d2_u.index_select(0, gather_idx)
        fl_mask_b = (fl_nb_u >= 0).index_select(0, gather_idx)
        k_fl_raw = torch.where(fl_mask_b, torch.exp(-fl_d2_b * inv_two_l2_fl_b[:, None, None]), 0.0)
        k_fl_tilde = k_fl_raw / k_fl_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        k_fl_tilde_T = k_fl_tilde.transpose(1, 2).contiguous()
    else:
        k_fl_tilde_T = None

    param_bufs: dict[str, Any] = {
        "space_dim": int(space_dim),
        "use_fluid": bool(use_fluid),
        "use_scalar_rho": bool(use_scalar_rho) if use_fluid else False,
        "use_noise": bool(use_noise),
        "port_dim": p_dim,
        "n_mid": n_m,
        "action_dim": a_dim,
        "n_tis": n_tis,
        "n_src": n_src,
        "d_ticks": d_ticks_t,
        "noise_seed": int(noise_seed) & U32_MASK,
        "s_to_m_shortcuts": int(s_to_m_shortcuts),
        "geom_id_b": geom_id_b,
        "pos_src_u": pos_src_u,
        "syn_nb_uT": syn_nb_u.transpose(1, 2).contiguous(),
        "syn_ux_uT": syn_u_u[..., 0].transpose(1, 2).contiguous(),
        "syn_uy_uT": syn_u_u[..., 1].transpose(1, 2).contiguous(),
        "syn_uz_uT": syn_u_u[..., 2].transpose(1, 2).contiguous() if space_dim == 3 else None,
        "k_syn_hat_T": k_syn_hat.transpose(1, 2).contiguous(),
        "fl_nb_uT": fl_nb_u.transpose(1, 2).contiguous(),
        "fl_deg_u": fl_deg_u.contiguous(),
        "fl_d2_uT": fl_d2_u.transpose(1, 2).contiguous(),
        "fl_ux_uT": fl_u_u[..., 0].transpose(1, 2).contiguous(),
        "fl_uy_uT": fl_u_u[..., 1].transpose(1, 2).contiguous(),
        "fl_uz_uT": fl_u_u[..., 2].transpose(1, 2).contiguous() if space_dim == 3 else None,
        "k_fl_tilde_T": k_fl_tilde_T,
        "lam_u": lam_u_t,
        "lam_e": lam_e_t,
        "lam_bar": lam_bar_t,
        "cov_mix": cov_mix_t,
        "eta_w": eta_w_t,
        "w_scale": w_scale_t,
        "h_target": h_target_t,
        "eta_th": eta_th_t,
        "lam_r": _broadcast_vec(lam_r, 0.05, b_size, device).contiguous(),
        "r_floor": _broadcast_vec(r_floor, 0.0, b_size, device).contiguous(),
        "inv_two_l2_fl": inv_two_l2_fl_b,
        "nu": _expand_node_param(nu, b_size, n_tis, device),
        "c_f": _expand_node_param(c_f, b_size, n_tis, device),
        "c_p": _broadcast_vec(c_p, 1.0, b_size, device).contiguous(),
        "c_dam": _broadcast_vec(c_dam, 1.0, b_size, device).contiguous(),
        "c_alpha": _broadcast_vec(c_alpha, 1.0, b_size, device).contiguous(),
        "c_rho": _broadcast_vec(c_rho, 1.0, b_size, device).contiguous(),
        "eps_id": torch.arange(n_tis, dtype=torch.int32, device=device)[None, :].expand(b_size, n_tis).contiguous(),
        "sigma_eps": _broadcast_vec(sigma_eps, 0.0, b_size, device).contiguous(),
        "np_mix": _broadcast_vec(np_mix, 0.0, b_size, device).contiguous(),
    }

    state_bufs: dict[str, Any] = {
        "W_T": w_T,
        "ce_mat_T": torch.zeros((b_size, K_SYN, n_tis, 2), dtype=torch.float32, device=device),
        "u": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "theta": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h_bar": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "rho": torch.ones((b_size, n_tis), dtype=torch.float32, device=device),
        "vel_x": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "vel_y": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "vel_z": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device) if space_dim == 3 else None,
        "r_bar": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "dead_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "act_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }
    return state_bufs, param_bufs


def permute_highres_state_and_params(
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Permute sensory `S` & motor `M` channels simultaneously while preserving exact sparse edge-slot order."""
    dev = state_bufs["h"].device
    p_dim = int(param_bufs["port_dim"])
    n_mid = int(param_bufs["n_mid"])
    a_dim = int(param_bufs["action_dim"])

    pp = torch.arange(p_dim, dtype=torch.long, device=dev) if port_perm is None else port_perm.to(device=dev, dtype=torch.long)
    ap = torch.arange(a_dim, dtype=torch.long, device=dev) if action_perm is None else action_perm.to(device=dev, dtype=torch.long)
    tis_perm = torch.cat([torch.arange(n_mid, dtype=torch.long, device=dev), n_mid + ap], dim=0)
    src_perm = torch.cat([pp, p_dim + tis_perm], dim=0)
    inv_tis = torch.argsort(tis_perm).to(torch.int16)
    inv_src = torch.argsort(src_perm).to(torch.int16)

    sb_out: dict[str, Any] = {}
    for k, v in state_bufs.items():
        if v is None or not isinstance(v, torch.Tensor):
            sb_out[k] = v
        elif k == "W_T":
            sb_out[k] = v[:, :, tis_perm].contiguous()
        elif k == "ce_mat_T":
            sb_out[k] = v[:, :, tis_perm, :].contiguous()
        elif k in ("u", "h", "theta", "h_bar", "rho", "vel_x", "vel_y", "vel_z"):
            sb_out[k] = v[:, tis_perm].contiguous()
        else:
            sb_out[k] = v.clone()

    pb_out: dict[str, Any] = {}
    for k, v in param_bufs.items():
        if v is None or not isinstance(v, torch.Tensor):
            pb_out[k] = v
        elif k == "pos_src_u":
            pb_out[k] = v[:, src_perm, :].contiguous()
        elif k in ("k_syn_hat_T", "k_fl_tilde_T", "syn_ux_uT", "syn_uy_uT", "syn_uz_uT", "fl_d2_uT", "fl_ux_uT", "fl_uy_uT", "fl_uz_uT"):
            pb_out[k] = v[:, :, tis_perm].contiguous()
        elif k == "syn_nb_uT":
            remapped = inv_src[v.long()]
            pb_out[k] = remapped[:, :, tis_perm].contiguous()
        elif k == "fl_nb_uT":
            v_l = v.long()
            remapped_fl = torch.where(v_l >= 0, inv_tis[v_l.clamp_min(0)], torch.full_like(v, -1))
            pb_out[k] = remapped_fl[:, :, tis_perm].contiguous()
        elif k in ("fl_deg_u", "lam_u", "lam_e", "lam_bar", "cov_mix", "eta_w", "w_scale", "h_target", "eta_th", "nu", "c_f", "eps_id"):
            pb_out[k] = v[:, tis_perm].contiguous()
        else:
            pb_out[k] = v.clone()
    return sb_out, pb_out


@torch.no_grad()
def highres_fluid_rollout(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    n_ticks_per_trial: int | None = None,
    plastic: bool,
    omit_sensory: bool,
    deterministic_noise: bool,
    r_hit: float,
    r_miss: float,
    r_off: float,
    obs_unit: torch.Tensor,
    tgt_unit: torch.Tensor,
    rdy_unit: torch.Tensor,
    shuffled_rewards: torch.Tensor | None,
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    rec_rew: torch.Tensor | None = None,
    rec_cm: torch.Tensor | None = None,
    rec_ht: torch.Tensor | None = None,
    diag_acc: torch.Tensor | None = None,
    diag_extrema: torch.Tensor | None = None,
    chunk_trials: int = 150,
) -> None:
    """Execute `[k_start, k_end)` trials in NVRTC `sm_XX` CUDA kernel with dynamic WDDM-safe chunking."""
    dev = state_bufs["h"].device
    space_dim = int(param_bufs["space_dim"])
    use_fluid = bool(param_bufs["use_fluid"])
    use_scalar_rho = bool(param_bufs.get("use_scalar_rho", use_fluid)) if use_fluid else False
    use_noise = bool(param_bufs["use_noise"])
    nvcuda, fn, _ = _get_highres_kernel(
        space_dim=space_dim, use_fluid=use_fluid, plastic=plastic, use_noise=use_noise, device=dev, use_scalar_rho=use_scalar_rho
    )
    b_unit = int(obs_unit.shape[1])
    n_mid = int(param_bufs["n_mid"])
    n_tis = int(param_bufs["n_tis"])
    n_src = int(param_bufs["n_src"])
    p_dim = int(param_bufs["port_dim"])
    a_dim = int(param_bufs["action_dim"])
    d_ticks_t = (
        param_bufs["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size).contiguous()
        if param_bufs.get("d_ticks") is not None
        else torch.full((b_size,), int(n_ticks_per_trial or 20), dtype=torch.int32, device=dev)
    )

    if diag_acc is None:
        diag_acc = torch.zeros((b_size, 2), dtype=torch.float64, device=dev)
    if diag_extrema is None:
        diag_extrema = torch.zeros((b_size, 3), dtype=torch.float32, device=dev)
        diag_extrema[:, 0].fill_(1e9)
        diag_extrema[:, 2] = state_bufs["W_T"].abs().amax(dim=(1, 2))

    obs_c = obs_unit.contiguous()
    tgt_c = tgt_unit.to(torch.int32).contiguous()
    rdy_c = rdy_unit.to(torch.uint8).contiguous()
    shuf_ptr = shuffled_rewards.contiguous().data_ptr() if shuffled_rewards is not None else 0
    shuf_mode = 1 if shuffled_rewards is not None else 0
    rec_rew_ptr = rec_rew.data_ptr() if rec_rew is not None else 0
    rec_cm_ptr = rec_cm.data_ptr() if rec_cm is not None else 0
    rec_ht_ptr = rec_ht.data_ptr() if rec_ht is not None else 0

    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    eff_chunk = max(1, min(int(chunk_trials), 4800 // max(1, int(d_ticks_t.max().item()))))
    for ks in range(int(k_start), int(k_end), eff_chunk):
        ke = min(int(k_end), ks + eff_chunk)
        c_args: list[Any] = [
            ctypes.c_int(ks),
            ctypes.c_int(ke),
            ctypes.c_int(b_size),
            ctypes.c_int(n_mid),
            ctypes.c_int(n_tis),
            ctypes.c_int(n_src),
            ctypes.c_int(p_dim),
            ctypes.c_int(a_dim),
            ctypes.c_void_p(d_ticks_t.data_ptr()),
            ctypes.c_int(int(omit_sensory)),
            ctypes.c_int(shuf_mode),
            ctypes.c_int(int(deterministic_noise)),
            ctypes.c_uint(int(param_bufs["noise_seed"]) & U32_MASK),
            ctypes.c_float(float(r_hit)),
            ctypes.c_float(float(r_miss)),
            ctypes.c_float(float(r_off)),
            ctypes.c_void_p(obs_c.data_ptr()),
            ctypes.c_void_p(tgt_c.data_ptr()),
            ctypes.c_void_p(rdy_c.data_ptr()),
            ctypes.c_int(b_unit),
            ctypes.c_void_p(shuf_ptr),
            ctypes.c_void_p(param_bufs["geom_id_b"].data_ptr()),
            ctypes.c_void_p(param_bufs["syn_nb_uT"].data_ptr()),
            ctypes.c_void_p(param_bufs["k_syn_hat_T"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_u"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_e"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_bar"].data_ptr()),
            ctypes.c_void_p(param_bufs["cov_mix"].data_ptr()),
            ctypes.c_void_p(param_bufs["eta_w"].data_ptr()),
            ctypes.c_void_p(param_bufs["w_scale"].data_ptr()),
            ctypes.c_void_p(param_bufs["h_target"].data_ptr()),
            ctypes.c_void_p(param_bufs["eta_th"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_r"].data_ptr()),
            ctypes.c_void_p(param_bufs["r_floor"].data_ptr()),
        ]
        if use_fluid:
            c_args.extend([
                ctypes.c_void_p(param_bufs["syn_ux_uT"].data_ptr()),
                ctypes.c_void_p(param_bufs["syn_uy_uT"].data_ptr()),
            ])
            if space_dim == 3:
                c_args.append(ctypes.c_void_p(param_bufs["syn_uz_uT"].data_ptr()))
            c_args.extend([
                ctypes.c_void_p(param_bufs["fl_nb_uT"].data_ptr()),
                ctypes.c_void_p(param_bufs["fl_deg_u"].data_ptr()),
            ])
            if use_scalar_rho:
                c_args.extend([
                    ctypes.c_void_p(param_bufs["fl_d2_uT"].data_ptr()),
                    ctypes.c_void_p(param_bufs["fl_ux_uT"].data_ptr()),
                    ctypes.c_void_p(param_bufs["fl_uy_uT"].data_ptr()),
                ])
                if space_dim == 3:
                    c_args.append(ctypes.c_void_p(param_bufs["fl_uz_uT"].data_ptr()))
            c_args.append(ctypes.c_void_p(param_bufs["k_fl_tilde_T"].data_ptr()))
            if use_scalar_rho:
                c_args.append(ctypes.c_void_p(param_bufs["inv_two_l2_fl"].data_ptr()))
            c_args.extend([
                ctypes.c_void_p(param_bufs["nu"].data_ptr()),
                ctypes.c_void_p(param_bufs["c_f"].data_ptr()),
            ])
            if use_scalar_rho:
                c_args.extend([
                    ctypes.c_void_p(param_bufs["c_p"].data_ptr()),
                    ctypes.c_void_p(param_bufs["c_dam"].data_ptr()),
                ])
            c_args.append(ctypes.c_void_p(param_bufs["c_alpha"].data_ptr()))
            if use_scalar_rho:
                c_args.append(ctypes.c_void_p(param_bufs["c_rho"].data_ptr()))
        if use_noise:
            c_args.extend([
                ctypes.c_void_p(param_bufs["eps_id"].data_ptr()),
                ctypes.c_void_p(param_bufs["sigma_eps"].data_ptr()),
                ctypes.c_void_p(param_bufs["np_mix"].data_ptr()),
            ])
        c_args.extend([
            ctypes.c_void_p(state_bufs["W_T"].data_ptr()),
            ctypes.c_void_p(state_bufs["ce_mat_T"].data_ptr()),
            ctypes.c_void_p(state_bufs["u"].data_ptr()),
            ctypes.c_void_p(state_bufs["h"].data_ptr()),
            ctypes.c_void_p(state_bufs["theta"].data_ptr()),
            ctypes.c_void_p(state_bufs["h_bar"].data_ptr()),
        ])
        if use_fluid:
            if use_scalar_rho:
                c_args.append(ctypes.c_void_p(state_bufs["rho"].data_ptr()))
            c_args.extend([
                ctypes.c_void_p(state_bufs["vel_x"].data_ptr()),
                ctypes.c_void_p(state_bufs["vel_y"].data_ptr()),
            ])
            if space_dim == 3:
                c_args.append(ctypes.c_void_p(state_bufs["vel_z"].data_ptr()))
        c_args.extend([
            ctypes.c_void_p(state_bufs["r_bar"].data_ptr()),
            ctypes.c_void_p(state_bufs["reward_sum"].data_ptr()),
            ctypes.c_void_p(state_bufs["dead_cnt"].data_ptr()),
            ctypes.c_void_p(state_bufs["act_cnt"].data_ptr()),
            ctypes.c_void_p(rec_rew_ptr),
            ctypes.c_void_p(rec_cm_ptr),
            ctypes.c_void_p(rec_ht_ptr),
            ctypes.c_void_p(diag_acc.data_ptr()),
            ctypes.c_void_p(diag_extrema.data_ptr()),
        ])
        params = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
        rc = nvcuda.cuLaunchKernel(fn, b_size, 1, 1, BLOCK_THREADS, 1, 1, 0, stream, params, None)
        assert rc == 0, f"cuLaunchKernel failed: rc={rc}"


@torch.no_grad()
def rollout_highres_pytorch(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    n_ticks_per_trial: int | None = None,
    plastic: bool,
    omit_sensory: bool,
    deterministic_noise: bool,
    r_hit: float,
    r_miss: float,
    r_off: float,
    obs_unit: torch.Tensor,
    tgt_unit: torch.Tensor,
    rdy_unit: torch.Tensor,
    shuffled_rewards: torch.Tensor | None,
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    rec_rew: torch.Tensor | None = None,
    rec_cm: torch.Tensor | None = None,
    rec_ht: torch.Tensor | None = None,
    diag_acc: torch.Tensor | None = None,
    diag_extrema: torch.Tensor | None = None,
) -> None:
    """Independent pure-FP32 PyTorch reference recomputing geometry from `pos_src_u` directly."""
    dev = state_bufs["h"].device
    sd = int(param_bufs["space_dim"])
    use_fluid = bool(param_bufs["use_fluid"])
    use_scalar_rho = bool(param_bufs.get("use_scalar_rho", use_fluid)) if use_fluid else False
    use_noise = bool(param_bufs["use_noise"])
    n_mid = int(param_bufs["n_mid"])
    n_tis = int(param_bufs["n_tis"])
    p_dim = int(param_bufs["port_dim"])

    g_idx = param_bufs["geom_id_b"].long()
    pos_src = param_bufs["pos_src_u"].index_select(0, g_idx)  # (B, N_src, d)
    pos_tis = pos_src[:, p_dim:, :]                           # (B, N_tis, d)
    syn_nb = param_bufs["syn_nb_uT"].index_select(0, g_idx).transpose(1, 2).long()  # (B, N_tis, 32)
    k_syn_hat = param_bufs["k_syn_hat_T"].transpose(1, 2)                           # (B, N_tis, 32)
    b_idx = torch.arange(b_size, device=dev)[:, None, None]
    pos_nb = pos_src[b_idx, syn_nb]  # (B, N_tis, 32, d)
    d_ji = _wrap_diff(pos_tis[:, :, None, :], pos_nb)
    d2_ji = (d_ji * d_ji).sum(dim=-1)
    inv_d_ji = torch.where(d2_ji > 1e-12, torch.rsqrt(d2_ji.clamp_min(1e-12)), 0.0)
    u_ji = d_ji * inv_d_ji[..., None]  # (B, N_tis, 32, d)

    if use_fluid:
        fl_nb = param_bufs["fl_nb_uT"].index_select(0, g_idx).transpose(1, 2).long()  # (B, N_tis, 32)
        fl_mask = fl_nb >= 0
        fl_nb_c = fl_nb.clamp_min(0)
        pos_fl = pos_tis[b_idx, fl_nb_c]  # (B, N_tis, 32, d)
        d_ik = _wrap_diff(pos_fl, pos_tis[:, :, None, :])  # pos_k - pos_i
        d2_ik = (d_ik * d_ik).sum(dim=-1)
        inv_2l2 = param_bufs["inv_two_l2_fl"][:, None, None]
        k_fl = torch.where(fl_mask, torch.exp(-d2_ik * inv_2l2), 0.0)
        k_fl_tilde = k_fl / k_fl.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        if use_scalar_rho:
            inv_d_ik = torch.where((d2_ik > 1e-12) & fl_mask, torch.rsqrt(d2_ik.clamp_min(1e-12)), 0.0)
            u_ik = d_ik * inv_d_ik[..., None]

            d_tt = _wrap_diff(pos_tis[:, None, :, :], pos_tis[:, :, None, :])
            d2_tt = (d_tt * d_tt).sum(dim=-1)
            inv_d_tt = torch.where(d2_tt > 1e-12, torch.rsqrt(d2_tt.clamp_min(1e-12)), 0.0)
            u_kj_dense = d_tt * inv_d_tt[..., None]  # (B, k, j, d)
            adj_i = torch.zeros((b_size, n_tis, n_tis), dtype=torch.int32, device=dev)
            adj_i.scatter_add_(2, fl_nb_c, fl_mask.to(torch.int32))
            adj_dense = adj_i > 0

    W = state_bufs["W_T"].transpose(1, 2).clone()
    c_mat = state_bufs["ce_mat_T"][..., 0].transpose(1, 2).clone()
    e_mat = state_bufs["ce_mat_T"][..., 1].transpose(1, 2).clone()
    u = state_bufs["u"].clone()
    h = state_bufs["h"].clone()
    theta = state_bufs["theta"].clone()
    h_bar = state_bufs["h_bar"].clone()
    rho = state_bufs["rho"].clone()
    vel = torch.stack(
        [state_bufs["vel_x"], state_bufs["vel_y"]] + ([state_bufs["vel_z"]] if sd == 3 else []),
        dim=-1,
    )
    r_bar = state_bufs["r_bar"].clone()
    reward_sum = state_bufs["reward_sum"].clone()
    dead_cnt = state_bufs["dead_cnt"].clone()
    act_cnt = state_bufs["act_cnt"].clone()

    lam_u = param_bufs["lam_u"]
    lam_e = param_bufs["lam_e"]
    lam_bar = param_bufs["lam_bar"]
    cov_mix = param_bufs["cov_mix"]
    eta_w = param_bufs["eta_w"]
    w_scale = param_bufs["w_scale"]
    h_target = param_bufs["h_target"]
    eta_th = param_bufs["eta_th"]
    lam_th = 0.25 * eta_th
    lam_r = param_bufs["lam_r"]
    r_floor = param_bufs["r_floor"]
    nu = param_bufs["nu"]
    c_f = param_bufs["c_f"]
    c_p = param_bufs["c_p"][:, None, None]
    c_dam = param_bufs["c_dam"][:, None]
    c_alpha = param_bufs["c_alpha"][:, None, None]
    c_rho = param_bufs["c_rho"][:, None]
    sig_eps = param_bufs["sigma_eps"][:, None]
    np_mix = param_bufs["np_mix"][:, None]

    acc_vx = torch.zeros((b_size,), dtype=torch.float64, device=dev)
    acc_vn = torch.zeros((b_size,), dtype=torch.float64, device=dev)
    min_rho_v = torch.full((b_size,), 1e9, dtype=torch.float32, device=dev) if diag_extrema is None else diag_extrema[:, 0].clone()
    mdrift_v = torch.zeros((b_size,), dtype=torch.float32, device=dev) if diag_extrema is None else diag_extrema[:, 1].clone()
    max_w_v = W.abs().amax(dim=(1, 2)) if diag_extrema is None else diag_extrema[:, 2].clone()

    d_ticks_t = (
        param_bufs["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size)
        if param_bufs.get("d_ticks") is not None
        else torch.full((b_size,), int(n_ticks_per_trial or 20), dtype=torch.int32, device=dev)
    )
    max_d = int(d_ticks_t.max().item())

    b_world_idx = torch.arange(b_size, device=dev) % int(obs_unit.shape[1])
    for k in range(int(k_start), int(k_end)):
        x_k = torch.zeros((b_size, p_dim), device=dev) if omit_sensory else obs_unit[k, b_world_idx]
        tgt_k = tgt_unit[k, b_world_idx].to(torch.int64)
        rdy_k = rdy_unit[k, b_world_idx].bool()
        if use_noise and not deterministic_noise:
            eps_k = rademacher_trial_pytorch(int(param_bufs["noise_seed"]), b_size, k, param_bufs["eps_id"])
        else:
            eps_k = torch.zeros((b_size, n_tis), device=dev)

        for tau in range(max_d):
            active_b = tau < d_ticks_t
            act2 = active_b[:, None]
            act3 = active_b[:, None, None]
            is_commit_b = tau == (d_ticks_t - 1)

            src = torch.cat([x_k, h], dim=1)  # (B, N_src)
            src_nb = src[b_idx, syn_nb]       # (B, N_tis, 32)
            if use_fluid:
                vh = vel * torch.rsqrt((vel * vel).sum(dim=-1, keepdim=True) + 1.0)
                alpha = torch.clamp_min(1.0 + c_alpha * (vh[:, :, None, :] * u_ji).sum(dim=-1), 0.05)
                if use_scalar_rho:
                    gain = torch.clamp_min(1.0 + c_rho * (rho - 1.0), 0.05)
                    syn = gain * (k_syn_hat * alpha * W * src_nb).sum(dim=-1)
                else:
                    syn = (k_syn_hat * alpha * W * src_nb).sum(dim=-1)
            else:
                alpha = 1.0
                syn = (k_syn_hat * W * src_nb).sum(dim=-1)

            u = torch.where(act2, (1.0 - lam_u) * u + lam_u * syn, u)
            u_eff = u + theta + (sig_eps * eps_k if use_noise else 0.0)
            tu = torch.tanh(u_eff)
            h = torch.where(act2, torch.clamp_min(tu, 0.0), h)
            theta = torch.where(act2, (1.0 - lam_th) * theta + eta_th * (h_target - h), theta)
            h_bar = torch.where(act2, (1.0 - lam_bar) * h_bar + lam_bar * h, h_bar)
            h_cov = h - cov_mix * h_bar
            if use_noise:
                act_mask = (u_eff > 0.0)
                act_mask[:, n_mid:] = True
                deriv = torch.where(act_mask, 1.0 - tu * tu, 0.0)
                h_post = (1.0 - np_mix) * h_cov + np_mix * (eps_k * deriv)
            else:
                h_post = h_cov

            if use_fluid:
                f_i = (c_f * h)[:, :, None] * ((k_syn_hat * alpha * W.abs() * src_nb)[..., None] * u_ji).sum(dim=2)
                vel_fl = vel[b_idx, fl_nb_c]
                kv = (k_fl_tilde[..., None] * vel_fl).sum(dim=2)
                if use_scalar_rho:
                    log_r = torch.log(rho + 1e-30)
                    log_r_fl = log_r[b_idx, fl_nb_c]
                    rep_p = c_p * ((k_fl_tilde * (log_r[:, :, None] - log_r_fl))[..., None] * u_ik).sum(dim=2)
                    vel = torch.where(act3, (1.0 - nu[:, :, None]) * kv + f_i + rep_p, vel)

                    vhn = vel * torch.rsqrt((vel * vel).sum(dim=-1, keepdim=True) + 1.0)
                    dam = -c_dam * torch.clamp_min(-tu, 0.0)
                    sc_dense = -d2_tt * inv_2l2 + (vhn[:, :, None, :] * u_kj_dense).sum(dim=-1) + dam[:, None, :]
                    sc_dense = sc_dense.masked_fill(~adj_dense, -1e30)
                    P_kj = torch.softmax(sc_dense, dim=2)
                    rho = torch.where(act2, torch.bmm(P_kj.transpose(1, 2), rho[:, :, None]).squeeze(-1), rho)
                else:
                    vel = torch.where(act3, (1.0 - nu[:, :, None]) * kv + f_i, vel)

                acc_vx = torch.where(active_b, acc_vx + vel[:, :, 0].mean(dim=-1).to(torch.float64), acc_vx)
                acc_vn = torch.where(active_b, acc_vn + vel.norm(dim=-1).mean(dim=-1).to(torch.float64), acc_vn)
                if use_scalar_rho:
                    min_rho_v = torch.where(active_b, torch.minimum(min_rho_v, rho.amin(dim=-1)), min_rho_v)
                    mdrift_v = torch.where(active_b, torch.maximum(mdrift_v, (rho.mean(dim=-1) - 1.0).abs()), mdrift_v)

            delta = torch.zeros((b_size,), device=dev)
            if bool(is_commit_b.any().item()):
                m_log = u_eff[:, n_mid:]
                act = torch.argmax(m_log, dim=-1)
                hit = rdy_k & (act == tgt_k)
                r_env = torch.where(rdy_k, torch.where(hit, float(r_hit), float(r_miss)), float(r_off))
                reward_sum = torch.where(is_commit_b, reward_sum + r_env, reward_sum)
                dead_cnt = torch.where(is_commit_b & rdy_k & (m_log.amax(dim=-1) <= 0.0), dead_cnt + 1.0, dead_cnt)
                act_cnt = torch.where(is_commit_b & rdy_k, act_cnt + (m_log > 0.0).float().sum(dim=-1), act_cnt)
                if rec_rew is not None:
                    rec_rew[k] = torch.where(is_commit_b, r_env, rec_rew[k])
                if rec_cm is not None:
                    rec_cm[k] = torch.where(is_commit_b, rdy_k, rec_cm[k])
                if rec_ht is not None:
                    rec_ht[k] = torch.where(is_commit_b, hit, rec_ht[k])
                if plastic:
                    r_eff = shuffled_rewards[k] if shuffled_rewards is not None else r_env
                    commit_rdy = is_commit_b & rdy_k
                    delta = torch.where(commit_rdy, r_eff - torch.maximum(r_floor, r_bar), 0.0)
                    r_bar = torch.where(commit_rdy, (1.0 - lam_r) * r_bar + lam_r * r_eff, r_bar)

            if plastic:
                q_mat = (alpha * src_nb) if use_fluid else src_nb
                c_mat = torch.where(act3, (1.0 - lam_e[:, :, None]) * c_mat + lam_e[:, :, None] * (h_post[:, :, None] * q_mat), c_mat)
                e_mat = torch.where(act3, (1.0 - lam_e[:, :, None]) * e_mat + lam_e[:, :, None] * c_mat, e_mat)
                do_w_b = is_commit_b & (delta != 0.0)
                if bool(do_w_b.any().item()):
                    d_rew = delta[:, None, None] * e_mat
                    gamma = eta_w[:, :, None] * d_rew.abs()
                    exp_g = torch.exp(-gamma)
                    w_new = W * exp_g + w_scale[:, :, None] * torch.sign(d_rew) * (1.0 - exp_g)
                    W = torch.where(do_w_b[:, None, None], w_new, W)
                    max_w_v = torch.where(do_w_b, torch.maximum(max_w_v, W.abs().amax(dim=(1, 2))), max_w_v)

    state_bufs["W_T"].copy_(W.transpose(1, 2))
    state_bufs["ce_mat_T"][..., 0].copy_(c_mat.transpose(1, 2))
    state_bufs["ce_mat_T"][..., 1].copy_(e_mat.transpose(1, 2))
    state_bufs["u"].copy_(u)
    state_bufs["h"].copy_(h)
    state_bufs["theta"].copy_(theta)
    state_bufs["h_bar"].copy_(h_bar)
    state_bufs["rho"].copy_(rho)
    state_bufs["vel_x"].copy_(vel[..., 0])
    state_bufs["vel_y"].copy_(vel[..., 1])
    if sd == 3:
        state_bufs["vel_z"].copy_(vel[..., 2])
    state_bufs["r_bar"].copy_(r_bar)
    state_bufs["reward_sum"].copy_(reward_sum)
    state_bufs["dead_cnt"].copy_(dead_cnt)
    state_bufs["act_cnt"].copy_(act_cnt)
    if diag_acc is not None:
        diag_acc[:, 0] += acc_vx
        diag_acc[:, 1] += acc_vn
    if diag_extrema is not None:
        diag_extrema[:, 0] = min_rho_v
        diag_extrema[:, 1] = mdrift_v
        diag_extrema[:, 2] = max_w_v
