"""Fused Pure-FP32 NVRTC & PyTorch Kernels for Asymmetric 3D Laminar Spatial Fluid Tissue.

Stripped-down 3D laminar coordinate-free tissue (`[0, 1]_x x T^2`) removing all redundant scalar/symmetric
machinery (`rho`, mass conservation, pressure gradients, `adj | adj.T` symmetric fluid graph, `l_field`,
`h_bar`, `lam_bar`, `cov_mix`, `r_floor`, and `0.05` hard gain clamp):
  - Single directed sparse neighborhood graph `syn_nb` (`K_SYN = 32`, `s_to_m_shortcuts = 0`) with unified
    Gaussian scale `l_syn`, edge weight `k_syn_hat`, and self weight `k_syn_inv_z = 1 / Z_i`.
  - Pure laminar vector field `v_i in R^3`: viscous laminar neighbor average over `syn_nb` + independent
    unbounded signed drive parameters `c_f_pos in R` (active `h^+`) and `c_f_neg in R` (inhibited `h^-`),
    where positive values push along incoming active flux, negative values damp velocity, and `0` is neutral.
  - Unidirectional axonal output `h^+ = max(0, tanh(u_eff))` paired with bipolar somatic trace
    `tilde_h = tanh(u_eff)` for inhibitory negative-logic credit assignment, modulated directly by local
    flow speed `||v_i||` (`gamma_ij = eta_w * ||v_i|| * |delta * e_ij|`).
"""

from __future__ import annotations

from collections import OrderedDict
import ctypes
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any, Callable

import torch

from experiments.genomic_agent.highres_fluid_kernel import (
    BLOCK_THREADS,
    DEFAULT_N_MID,
    K_SYN,
    MAX_SRC,
    MAX_TIS,
    U32_MASK,
    _expand_node_param,
    _init_nvrtc,
)
from experiments.genomic_agent.kernel_fluid_kernel import (
    _wrap_diff,
    default_motor_coords,
    default_sensory_coords,
)
from experiments.genomic_agent.spatial_local_kernel import _broadcast_vec

_LAMINAR_KERNEL_CACHE: dict[tuple[int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, dict[str, int]]] = {}
_LAMINAR_GEOM_CACHE: OrderedDict[
    tuple[int, int, int, int, int],
    tuple[
        torch.Tensor,  # pos_mid_1 (N_mid, 3)
        torch.Tensor,  # zw_1 (N_tis, K_SYN)
        torch.Tensor,  # syn_nb_1_i16 (N_tis, K_SYN)
        torch.Tensor,  # syn_d2_1 (N_tis, K_SYN)
        torch.Tensor,  # syn_u_1 (N_tis, K_SYN, 3)
        int,           # s_to_m_shortcuts
    ],
] = OrderedDict()
MAX_LAMINAR_GEOM_CACHE = 256


_LAMINAR_CUDA_TEMPLATE = r"""
#define PLASTIC __PLASTIC__
#define COLLECT_DIAG __DIAG__
#define K_SYN 32
#define EDGES_PER_T 8
#define BLOCK_THREADS __BTHREADS__
#define MAX_TIS 224
#define MAX_SRC 224
#define INV_S16 (1.0f / 32767.0f)

__device__ __forceinline__ short f2s16(float x) {
    float c = fminf(1.0f, fmaxf(-1.0f, x));
    return (short)__float2int_rn(c * 32767.0f);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS, 1) laminar_fluid_chunk(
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
    const float* __restrict__ syn_ux_uT,
    const float* __restrict__ syn_uy_uT,
    const float* __restrict__ syn_uz_uT,
    const float* __restrict__ k_syn_hat_T,
    const float* __restrict__ mu_visc_v,
    const float* __restrict__ lam_u_v,
    const float* __restrict__ lam_c_v,
    const float* __restrict__ lam_e_v,
    const float* __restrict__ eta_w_v,
    const float* __restrict__ w_scale_v,
    const float* __restrict__ beta_neg_v,
    const float* __restrict__ h_target_v,
    const float* __restrict__ eta_th_v,
    const float* __restrict__ lam_th_v,
    const float* __restrict__ lam_r_b,
    const float* __restrict__ nu_v,
    const float* __restrict__ c_f_pos_v,
    const float* __restrict__ c_f_neg_v,
    const float* __restrict__ c_alpha_b,
    float* __restrict__ W_T,
    float2* __restrict__ ce_mat_T,
    float* __restrict__ g_u,
    float* __restrict__ g_h,
    float* __restrict__ g_theta,
    float* __restrict__ g_vel_x,
    float* __restrict__ g_vel_y,
    float* __restrict__ g_vel_z,
    float* __restrict__ g_r_bar,
    float* __restrict__ g_reward_sum,
    float* __restrict__ g_dead_cnt,
    float* __restrict__ g_act_cnt,
    float* __restrict__ rec_rew,
    unsigned char* __restrict__ rec_cm,
    unsigned char* __restrict__ rec_ht,
    float* __restrict__ diag_acc,
    float* __restrict__ diag_max_w
) {
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;
    int i = tid >> 2;
    int lane4 = tid & 3;
    bool active = (i < n_tis);

    int g = geom_id_b[b];
    int g_syn_base = g * (K_SYN * n_tis);
    int base_edge = b * (K_SYN * n_tis);
    int w_world = b % b_unit;
    int my_d_ticks = d_ticks_b[b];

    __shared__ float4 sh_node[2][MAX_SRC];
    __shared__ float sh_u[MAX_TIS];
    __shared__ float sh_theta[MAX_TIS];
    __shared__ float sh_u_eff[MAX_TIS];
    __shared__ float sh_self_v[MAX_TIS];
    __shared__ float sh_nb_v[MAX_TIS];
    __shared__ float sh_p_lu[MAX_TIS];
    __shared__ float sh_p_lc[MAX_TIS];
    __shared__ float sh_p_le[MAX_TIS];
    __shared__ float sh_p_ew[MAX_TIS];
    __shared__ float sh_p_ws[MAX_TIS];
    __shared__ float sh_p_bneg[MAX_TIS];
    __shared__ float sh_p_htgt[MAX_TIS];
    __shared__ float sh_p_eth[MAX_TIS];
    __shared__ float sh_p_lth[MAX_TIS];
    __shared__ float sh_p_nu[MAX_TIS];
    __shared__ float sh_p_cfp[MAX_TIS];
    __shared__ float sh_p_cfn[MAX_TIS];
    __shared__ float sh_r_bar;
    __shared__ float sh_delta;
    __shared__ float sh_r_sum;
    __shared__ int sh_dead_sum;
    __shared__ int sh_act_sum;
#if COLLECT_DIAG
    __shared__ float sh_wred[2][32];
    __shared__ float sh_wred2[2][32];
    __shared__ float sh_wmax[32];
    __shared__ double sh_acc_vx;
    __shared__ double sh_acc_vn;
    __shared__ float sh_max_w_blk;
#endif
    extern __shared__ short4 dyn_u4[];

    float w_r[EDGES_PER_T];
    float ks_r[EDGES_PER_T];
#if PLASTIC
    float cx_r[EDGES_PER_T];
    float cy_r[EDGES_PER_T];
#endif

    float lam_r = lam_r_b[b];
    float p_calpha = c_alpha_b[b];

    if (active && lane4 == 0) {
        int bt = b * n_tis + i;
        sh_u[i] = g_u[bt];
        sh_theta[i] = g_theta[bt];
        sh_node[0][p_dim + i] = make_float4(g_vel_x[bt], g_vel_y[bt], g_vel_z[bt], g_h[bt]);
        sh_self_v[i] = mu_visc_v[bt];
        sh_p_lu[i] = lam_u_v[bt];
        sh_p_lc[i] = lam_c_v[bt];
        sh_p_le[i] = lam_e_v[bt];
        sh_p_ew[i] = eta_w_v[bt];
        sh_p_ws[i] = w_scale_v[bt];
        sh_p_bneg[i] = beta_neg_v[bt];
        sh_p_htgt[i] = h_target_v[bt];
        sh_p_eth[i] = eta_th_v[bt];
        sh_p_lth[i] = lam_th_v[bt];
        sh_p_nu[i] = nu_v[bt];
        sh_p_cfp[i] = c_f_pos_v[bt];
        sh_p_cfn[i] = c_f_neg_v[bt];
    }
    if (tid == 0) {
        sh_r_bar = g_r_bar[b];
        sh_r_sum = g_reward_sum[b];
        sh_dead_sum = 0;
        sh_act_sum = 0;
        sh_delta = 0.0f;
#if COLLECT_DIAG
        sh_acc_vx = 0.0;
        sh_acc_vn = 0.0;
        sh_max_w_blk = diag_max_w ? diag_max_w[b] : 0.0f;
#endif
    }

    float kw_init = 0.0f;
    if (active) {
        #pragma unroll
        for (int r = 0; r < EDGES_PER_T; ++r) {
            int m = lane4 * EDGES_PER_T + r;
            int off = m * n_tis + i;
            int g_idx = g_syn_base + off;
            int b_idx = base_edge + off;
            int j = (int)syn_nb_uT[g_idx];
            float ks = k_syn_hat_T[b_idx];
            w_r[r] = W_T[b_idx];
            ks_r[r] = ks;
            if (j >= p_dim) kw_init += ks;
#if PLASTIC
            float2 ce = ce_mat_T[b_idx];
            cx_r[r] = ce.x;
            cy_r[r] = ce.y;
#endif
            dyn_u4[r * BLOCK_THREADS + tid] = make_short4(
                f2s16(syn_ux_uT[g_idx]),
                f2s16(syn_uy_uT[g_idx]),
                f2s16(syn_uz_uT[g_idx]),
                (short)j
            );
        }
    }
    kw_init += __shfl_xor_sync(0xffffffffu, kw_init, 1);
    kw_init += __shfl_xor_sync(0xffffffffu, kw_init, 2);
    __syncthreads();
    if (active && lane4 == 0) {
        float mu_i = sh_self_v[i];
        if (kw_init > 1e-12f) {
            sh_self_v[i] = 1.0f - mu_i;
            sh_nb_v[i] = mu_i / kw_init;
        } else {
            sh_self_v[i] = 1.0f;
            sh_nb_v[i] = 0.0f;
        }
    }
    __syncthreads();

    int cur = 0;
    #pragma unroll 1
    for (int k = k_start; k < k_end; ++k) {
        if (tid < p_dim) {
            float sv = omit_sensory ? 0.0f : obs_unit[(k * b_unit + w_world) * p_dim + tid];
            float4 s4 = make_float4(0.0f, 0.0f, 0.0f, sv);
            sh_node[0][tid] = s4;
            sh_node[1][tid] = s4;
        }
        __syncthreads();

        #pragma unroll 1
        for (int tau = 0; tau < my_d_ticks; ++tau) {
            int nxt = cur ^ 1;
            float syn_p = 0.0f;
            float dx_p = 0.0f, dy_p = 0.0f, dz_p = 0.0f;
            float kvx_p = 0.0f, kvy_p = 0.0f, kvz_p = 0.0f;
            float4 v_old = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#if PLASTIC
            float q_r[EDGES_PER_T];
#endif

            if (active) {
                v_old = sh_node[cur][p_dim + i];
                float inv_v = rsqrtf(v_old.x * v_old.x + v_old.y * v_old.y + v_old.z * v_old.z + 1.0f);
                float sc_v = inv_v * (p_calpha * INV_S16);
                float vhx = v_old.x * sc_v;
                float vhy = v_old.y * sc_v;
                float vhz = v_old.z * sc_v;

                #pragma unroll
                for (int r = 0; r < EDGES_PER_T; ++r) {
                    short4 u4 = dyn_u4[r * BLOCK_THREADS + tid];
                    int j = (int)u4.w;
                    float ux = (float)u4.x;
                    float uy = (float)u4.y;
                    float uz = (float)u4.z;
                    float4 nd = sh_node[cur][j];
                    float alpha = __expf(vhx * ux + vhy * uy + vhz * uz);
                    float src_val = nd.w;
                    float q_ij = alpha * src_val;
                    float ks = ks_r[r];

                    syn_p += ks * w_r[r] * q_ij;
#if PLASTIC
                    q_r[r] = q_ij;
#endif
                    float asrc = ks * fabsf(src_val);
                    dx_p += asrc * ux;
                    dy_p += asrc * uy;
                    dz_p += asrc * uz;

                    kvx_p += ks * nd.x;
                    kvy_p += ks * nd.y;
                    kvz_p += ks * nd.z;
                }
            }

            syn_p += __shfl_xor_sync(0xffffffffu, syn_p, 1);
            syn_p += __shfl_xor_sync(0xffffffffu, syn_p, 2);
            dx_p  += __shfl_xor_sync(0xffffffffu, dx_p, 1);
            dx_p  += __shfl_xor_sync(0xffffffffu, dx_p, 2);
            dy_p  += __shfl_xor_sync(0xffffffffu, dy_p, 1);
            dy_p  += __shfl_xor_sync(0xffffffffu, dy_p, 2);
            dz_p  += __shfl_xor_sync(0xffffffffu, dz_p, 1);
            dz_p  += __shfl_xor_sync(0xffffffffu, dz_p, 2);
            kvx_p += __shfl_xor_sync(0xffffffffu, kvx_p, 1);
            kvx_p += __shfl_xor_sync(0xffffffffu, kvx_p, 2);
            kvy_p += __shfl_xor_sync(0xffffffffu, kvy_p, 1);
            kvy_p += __shfl_xor_sync(0xffffffffu, kvy_p, 2);
            kvz_p += __shfl_xor_sync(0xffffffffu, kvz_p, 1);
            kvz_p += __shfl_xor_sync(0xffffffffu, kvz_p, 2);

            float s_trace_i = 0.0f;
            float vnorm_i = 0.0f;
            float vx_new = 0.0f;
            if (active) {
                float p_lu = sh_p_lu[i];
                float u_i = (1.0f - p_lu) * sh_u[i] + p_lu * syn_p;
                float th_i = sh_theta[i];
                float u_eff_i = u_i + th_i;
                float tu_i = tanhf(u_eff_i);
                float hp_i = fmaxf(tu_i, 0.0f);
                float hn_i = fmaxf(-tu_i, 0.0f);
                s_trace_i = hp_i - sh_p_bneg[i] * hn_i;

                float th_new = (1.0f - sh_p_lth[i]) * th_i + sh_p_eth[i] * (sh_p_htgt[i] - hp_i);

                float sv_i = sh_self_v[i];
                float nv_i = sh_nb_v[i];
                float vlam_x = sv_i * v_old.x + nv_i * kvx_p;
                float vlam_y = sv_i * v_old.y + nv_i * kvy_p;
                float vlam_z = sv_i * v_old.z + nv_i * kvz_p;

                float p_cfp = sh_p_cfp[i];
                float p_cfn = sh_p_cfn[i];
                float push_i = (fmaxf(0.0f, p_cfp) * hp_i + fmaxf(0.0f, p_cfn) * hn_i) * INV_S16;
                float damp_i = fmaxf(0.0f, -p_cfp) * hp_i + fmaxf(0.0f, -p_cfn) * hn_i;
                float decay_i = (1.0f - sh_p_nu[i]) * __expf(-damp_i);

                vx_new = decay_i * vlam_x + push_i * dx_p;
                float vy_new = decay_i * vlam_y + push_i * dy_p;
                float vz_new = decay_i * vlam_z + push_i * dz_p;
                vnorm_i = sqrtf(vx_new * vx_new + vy_new * vy_new + vz_new * vz_new);

                if (lane4 == 0) {
                    sh_u[i] = u_i;
                    sh_theta[i] = th_new;
                    sh_u_eff[i] = u_eff_i;
                    sh_node[nxt][p_dim + i] = make_float4(vx_new, vy_new, vz_new, hp_i);
                }
            }

#if PLASTIC
            if (active) {
                float p_lc = sh_p_lc[i];
                float om_lc = 1.0f - p_lc;
                float lc_st = p_lc * s_trace_i;
                float p_le = sh_p_le[i];
                float om_le = 1.0f - p_le;
                #pragma unroll
                for (int r = 0; r < EDGES_PER_T; ++r) {
                    float cx = om_lc * cx_r[r] + lc_st * q_r[r];
                    float cy = om_le * cy_r[r] + p_le * cx;
                    cx_r[r] = cx;
                    cy_r[r] = cy;
                }
            }
#endif

#if COLLECT_DIAG
            {
                float dvx = (active && lane4 == 0) ? vx_new : 0.0f;
                float dvn = (active && lane4 == 0) ? vnorm_i : 0.0f;
                for (int off_w = 16; off_w > 0; off_w >>= 1) {
                    dvx += __shfl_down_sync(0xffffffffu, dvx, off_w);
                    dvn += __shfl_down_sync(0xffffffffu, dvn, off_w);
                }
                if ((tid & 31) == 0) {
                    sh_wred[nxt][tid >> 5] = dvx;
                    sh_wred2[nxt][tid >> 5] = dvn;
                }
            }
#endif

            __syncthreads();
            cur = nxt;

#if COLLECT_DIAG
            if (tid == 0) {
                float svx = 0.0f, svn = 0.0f;
                int n_warps = BLOCK_THREADS >> 5;
                for (int w = 0; w < n_warps; ++w) {
                    svx += sh_wred[cur][w];
                    svn += sh_wred2[cur][w];
                }
                float inv_n = 1.0f / (float)n_tis;
                sh_acc_vx += (double)(svx * inv_n);
                sh_acc_vn += (double)(svn * inv_n);
            }
#endif

            if (tau == my_d_ticks - 1) {
                if (tid == 0) {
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
                    sh_delta = 0.0f;
                    if (PLASTIC && rdy) {
                        float r_eff = shuf_mode ? shuf_r[k * B + b] : r_env;
                        sh_delta = r_eff - sh_r_bar;
                        sh_r_bar = (1.0f - lam_r) * sh_r_bar + lam_r * r_eff;
                    }
                }
#if PLASTIC
                __syncthreads();
                float dl = sh_delta;
                if (dl != 0.0f) {
                    float local_mw = 0.0f;
                    if (active) {
                        float ew_flow = sh_p_ew[i] * vnorm_i;
                        float p_ws = sh_p_ws[i];
                        #pragma unroll
                        for (int r = 0; r < EDGES_PER_T; ++r) {
                            float d_rew = dl * cy_r[r];
                            float gamma = ew_flow * fabsf(d_rew);
                            float exp_g = __expf(-gamma);
                            float sgn = (d_rew > 0.0f) ? 1.0f : ((d_rew < 0.0f) ? -1.0f : 0.0f);
                            float w_new = w_r[r] * exp_g + p_ws * sgn * (1.0f - exp_g);
                            w_r[r] = w_new;
#if COLLECT_DIAG
                            local_mw = fmaxf(local_mw, fabsf(w_new));
#endif
                        }
                    }
#if COLLECT_DIAG
                    for (int off_w = 16; off_w > 0; off_w >>= 1) {
                        local_mw = fmaxf(local_mw, __shfl_down_sync(0xffffffffu, local_mw, off_w));
                    }
                    if ((tid & 31) == 0) sh_wmax[tid >> 5] = local_mw;
                    __syncthreads();
                    if (tid == 0) {
                        int n_warps = BLOCK_THREADS >> 5;
                        float mw = sh_max_w_blk;
                        for (int w = 0; w < n_warps; ++w) mw = fmaxf(mw, sh_wmax[w]);
                        sh_max_w_blk = mw;
                    }
#endif
                }
#endif
            }
        }
    }

    if (active) {
        #pragma unroll
        for (int r = 0; r < EDGES_PER_T; ++r) {
            int m = lane4 * EDGES_PER_T + r;
            int b_idx = base_edge + m * n_tis + i;
            W_T[b_idx] = w_r[r];
#if PLASTIC
            ce_mat_T[b_idx] = make_float2(cx_r[r], cy_r[r]);
#endif
        }
        if (lane4 == 0) {
            int bt = b * n_tis + i;
            float4 nf = sh_node[cur][p_dim + i];
            g_u[bt] = sh_u[i];
            g_h[bt] = nf.w;
            g_theta[bt] = sh_theta[i];
            g_vel_x[bt] = nf.x;
            g_vel_y[bt] = nf.y;
            g_vel_z[bt] = nf.z;
        }
    }
    if (tid == 0) {
        g_r_bar[b] = sh_r_bar;
        g_reward_sum[b] = sh_r_sum;
        g_dead_cnt[b] += (float)sh_dead_sum;
        g_act_cnt[b] += (float)sh_act_sum;
#if COLLECT_DIAG
        if (diag_acc) {
            diag_acc[b * 2 + 0] += (float)sh_acc_vx;
            diag_acc[b * 2 + 1] += (float)sh_acc_vn;
        }
        if (diag_max_w) diag_max_w[b] = sh_max_w_blk;
#endif
    }
}
"""


def _get_laminar_kernel(
    *,
    plastic: bool,
    collect_diag: bool = False,
    n_tis: int = DEFAULT_N_MID + 4,
    device: torch.device,
) -> tuple[ctypes.CDLL, ctypes.c_void_p, dict[str, int]]:
    dev_idx = 0 if device.index is None else int(device.index)
    props = torch.cuda.get_device_properties(dev_idx)
    maj, min_ = int(props.major), int(props.minor)
    pl = int(bool(plastic))
    dg = int(bool(collect_diag))
    if int(n_tis) > MAX_TIS:
        raise ValueError(f"n_tis={n_tis} exceeds MAX_TIS={MAX_TIS}")
    bthreads = max(32, ((int(n_tis) * 4 + 31) // 32) * 32)
    dyn_bytes = 8 * bthreads * 8  # 8 short4 per thread * 8 bytes each
    key = (maj, min_, pl, dg, bthreads)
    nvrtc, nvcuda, nvrtc_name = _init_nvrtc()
    nvcuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    nvcuda.cuFuncSetAttribute.restype = ctypes.c_int
    if key in _LAMINAR_KERNEL_CACHE:
        _, fn, attrs = _LAMINAR_KERNEL_CACHE[key]
        return nvcuda, fn, attrs

    src = (
        _LAMINAR_CUDA_TEMPLATE.replace("__PLASTIC__", str(pl))
        .replace("__DIAG__", str(dg))
        .replace("__BTHREADS__", str(bthreads))
    )
    cuda_ver = str(torch.version.cuda or "unknown")
    digest = hashlib.sha256(
        f"laminar3d_tpn4_18d|{nvrtc_name}|{cuda_ver}|sm_{maj}{min_}|pl={pl}|dg={dg}|bt={bthreads}|{src}".encode("utf-8")
    ).hexdigest()[:32]

    cache_dir_str = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip()
    cache_dir: Path | None = None
    if os.environ.get("AGI_NVRTC_DISABLE_CACHE", "").strip() != "1":
        cache_dir = Path(cache_dir_str) if cache_dir_str else (Path(tempfile.gettempdir()) / "agi_nvrtc_cache")

    raw_bytes: bytes | None = None
    if cache_dir is not None:
        for ext in (".cubin", ".ptx"):
            cpath = cache_dir / f"laminar_{digest}{ext}"
            if cpath.is_file():
                raw_bytes = cpath.read_bytes()
                break

    if not raw_bytes:
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"laminar_fluid.cu", 0, None, None)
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
            assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode("utf-8"), b"laminar_fluid.cu", 0, None, None) == 0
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
            fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_lam_{digest}_", dir=str(cache_dir))
            with os.fdopen(fd, "wb") as f:
                f.write(raw_bytes)
            os.replace(tmp_name, cache_dir / f"laminar_{digest}{ext}")

    img = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    assert nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(img, ctypes.c_void_p)) == 0
    assert nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"laminar_fluid_chunk") == 0
    assert nvcuda.cuFuncSetAttribute(fn, 8, dyn_bytes) == 0  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
    shm, loc, regs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    nvcuda.cuFuncGetAttribute(ctypes.byref(shm), 1, fn)   # CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
    nvcuda.cuFuncGetAttribute(ctypes.byref(loc), 3, fn)   # CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3
    nvcuda.cuFuncGetAttribute(ctypes.byref(regs), 4, fn)  # CU_FUNC_ATTRIBUTE_NUM_REGS = 4
    attrs = {
        "shared_bytes": int(shm.value),
        "dyn_shared_bytes": int(dyn_bytes),
        "local_spill_bytes": int(loc.value),
        "num_regs": int(regs.value),
        "block_threads": int(bthreads),
    }
    assert attrs["local_spill_bytes"] == 0, f"Register spill in laminar_fluid(pl={pl}, dg={dg}, bt={bthreads}): {attrs}"
    _LAMINAR_KERNEL_CACHE[key] = (mod, fn, attrs)
    return nvcuda, fn, attrs


def query_laminar_kernel_attrs(
    device: torch.device,
    *,
    plastic: bool,
    collect_diag: bool = False,
    n_tis: int = DEFAULT_N_MID + 4,
) -> dict[str, int]:
    _, _, attrs = _get_laminar_kernel(
        plastic=plastic, collect_diag=collect_diag, n_tis=n_tis, device=device
    )
    return dict(attrs)


def _build_directed_syn_geometry(
    *,
    pos_s_u: torch.Tensor,    # (U, P, 3)
    pos_mid_u: torch.Tensor,  # (U, N_mid, 3)
    pos_m_u: torch.Tensor,    # (U, A, 3)
    port_dim: int,
    n_mid: int,
    action_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build single directed sparse neighborhood table `K_SYN = 32` (excluding self-loops)."""
    u_cnt = int(pos_mid_u.shape[0])
    n_tis = n_mid + action_dim
    dev = pos_mid_u.device

    pos_tis_u = torch.cat([pos_mid_u, pos_m_u], dim=1)  # (U, N_tis, 3)
    pos_src_u = torch.cat([pos_s_u, pos_tis_u], dim=1)  # (U, N_src, 3)

    d_ts = _wrap_diff(pos_tis_u[:, :, None, :], pos_src_u[:, None, :, :])  # pos_i - pos_j
    d2_ts = (d_ts * d_ts).sum(dim=-1)
    ti = torch.arange(n_tis, dtype=torch.long, device=dev)
    d2_ts[:, ti, port_dim + ti] = float("inf")
    syn_d2_u, syn_nb_raw = torch.topk(d2_ts, K_SYN, dim=-1, largest=False, sorted=True)

    u_idx_3 = torch.arange(u_cnt, dtype=torch.long, device=dev)[:, None, None]
    d_ji_u = d_ts[u_idx_3, ti[None, :, None], syn_nb_raw]
    inv_d_ji_u = torch.where(syn_d2_u > 1e-12, torch.rsqrt(syn_d2_u.clamp_min(1e-12)), 0.0)
    syn_u_u = (d_ji_u * inv_d_ji_u[..., None]).contiguous()
    syn_nb_u = syn_nb_raw.to(torch.int16).contiguous()
    return syn_nb_u, syn_d2_u.contiguous(), syn_u_u


def init_laminar_fluid_batch(
    *,
    b_size: int,
    space_dim: int = 3,
    port_dim: int,
    n_mid: int,
    action_dim: int,
    birth_seeds: list[int],
    device: torch.device,
    z_init_std: float | torch.Tensor = 0.55,
    lam_u: float | torch.Tensor = 0.50,
    lam_c: float | torch.Tensor | None = None,
    lam_e: float | torch.Tensor = 0.30,
    eta_w: float | torch.Tensor = 0.20,
    w_scale: float | torch.Tensor = 2.50,
    beta_neg: float | torch.Tensor = 1.0,
    h_target: float | torch.Tensor = 0.06,
    eta_th: float | torch.Tensor = 0.006,
    lam_th: float | torch.Tensor | None = None,
    l_syn: float | torch.Tensor = 0.60,
    lam_r: float | torch.Tensor = 0.05,
    nu: float | torch.Tensor = 0.28,
    mu_visc: float | torch.Tensor = 0.50,
    c_f_pos: float | torch.Tensor = 0.50,
    c_f_neg: float | torch.Tensor = 0.0,
    c_alpha: float | torch.Tensor = 0.60,
    d_ticks: int | torch.Tensor = 20,
    node_param_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Initialize `(state_bufs, param_bufs)` for asymmetric 3D laminar fluid tissue."""
    if int(space_dim) != 3:
        raise ValueError(f"Laminar fluid kernel requires space_dim=3, got {space_dim}")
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
        ckey = (3, p_dim, n_m, a_dim, sk)
        if ckey in _LAMINAR_GEOM_CACHE:
            _LAMINAR_GEOM_CACHE.move_to_end(ckey)
        else:
            uncached_seeds.append(sk)

    if uncached_seeds:
        pos_mid_new_l, zw_new_l = [], []
        for sk in uncached_seeds:
            g = torch.Generator(device="cpu").manual_seed(sk)
            pos_mid_new_l.append(torch.rand((n_m, 3), generator=g, dtype=torch.float32))
            zw_new_l.append(torch.randn((n_tis, K_SYN), generator=g, dtype=torch.float32))
        pos_mid_new_u = torch.stack(pos_mid_new_l, dim=0)
        zw_new_u = torch.stack(zw_new_l, dim=0)
        ps_cpu = default_sensory_coords(p_dim, 3, cpu_dev)
        pm_cpu = default_motor_coords(a_dim, 3, cpu_dev)
        pos_s_new_u = ps_cpu[None, :, :].expand(len(uncached_seeds), p_dim, 3).contiguous()
        pos_m_new_u = pm_cpu[None, :, :].expand(len(uncached_seeds), a_dim, 3).contiguous()
        syn_nb_u_new, syn_d2_u_new, syn_u_u_new = _build_directed_syn_geometry(
            pos_s_u=pos_s_new_u, pos_mid_u=pos_mid_new_u, pos_m_u=pos_m_new_u,
            port_dim=p_dim, n_mid=n_m, action_dim=a_dim,
        )
        for idx_u, sk in enumerate(uncached_seeds):
            ckey = (3, p_dim, n_m, a_dim, sk)
            syn_nb_1 = syn_nb_u_new[idx_u].contiguous()
            sc_1 = int((syn_nb_1[n_m:, :] < p_dim).sum().item())
            _LAMINAR_GEOM_CACHE[ckey] = (
                pos_mid_new_u[idx_u].contiguous(),
                zw_new_u[idx_u].contiguous(),
                syn_nb_1,
                syn_d2_u_new[idx_u].contiguous(),
                syn_u_u_new[idx_u].contiguous(),
                sc_1,
            )
            _LAMINAR_GEOM_CACHE.move_to_end(ckey)
            while len(_LAMINAR_GEOM_CACHE) > MAX_LAMINAR_GEOM_CACHE:
                _LAMINAR_GEOM_CACHE.popitem(last=False)

    ps_base = default_sensory_coords(p_dim, 3, device)
    pm_base = default_motor_coords(a_dim, 3, device)
    u_len = len(uniq_seeds)
    pos_s_u = ps_base[None, :, :].expand(u_len, p_dim, 3).contiguous()
    pos_m_u = pm_base[None, :, :].expand(u_len, a_dim, 3).contiguous()

    entries = [_LAMINAR_GEOM_CACHE[(3, p_dim, n_m, a_dim, sk)] for sk in uniq_seeds]
    pos_mid_u = torch.stack([e[0] for e in entries], dim=0).to(device)
    zw_u = torch.stack([e[1] for e in entries], dim=0).to(device)
    syn_nb_u = torch.stack([e[2] for e in entries], dim=0).to(device)
    syn_d2_u = torch.stack([e[3] for e in entries], dim=0).to(device)
    syn_u_u = torch.stack([e[4] for e in entries], dim=0).to(device)
    s_to_m_shortcuts = sum(e[5] for e in entries)
    pos_src_u = torch.cat([pos_s_u, pos_mid_u, pos_m_u], dim=1).contiguous()

    gather_idx = torch.tensor(seed_idx_list, dtype=torch.long, device=device)
    geom_id_b = gather_idx.to(torch.int32).contiguous()

    syn_d2 = syn_d2_u.index_select(0, gather_idx)
    zw_b = zw_u.index_select(0, gather_idx)

    if node_param_fn is not None:
        pos_tis_b = pos_src_u[:, p_dim:, :].index_select(0, gather_idx)
        overrides = node_param_fn(pos_tis_b)
        lam_u = overrides.get("lam_u", lam_u)
        lam_c = overrides.get("lam_c", lam_c)
        lam_e = overrides.get("lam_e", lam_e)
        eta_w = overrides.get("eta_w", eta_w)
        w_scale = overrides.get("w_scale", w_scale)
        beta_neg = overrides.get("beta_neg", beta_neg)
        h_target = overrides.get("h_target", h_target)
        eta_th = overrides.get("eta_th", eta_th)
        lam_th = overrides.get("lam_th", lam_th)
        l_syn = overrides.get("l_syn", l_syn)
        nu = overrides.get("nu", nu)
        mu_visc = overrides.get("mu_visc", mu_visc)
        c_f_pos = overrides.get("c_f_pos", c_f_pos)
        c_f_neg = overrides.get("c_f_neg", c_f_neg)

    z_std_v = _broadcast_vec(z_init_std, 0.55, b_size, device).contiguous()
    lam_u_t = _expand_node_param(lam_u, b_size, n_tis, device)
    lam_e_t = _expand_node_param(lam_e, b_size, n_tis, device)
    lam_c_t = lam_e_t.clone() if lam_c is None else _expand_node_param(lam_c, b_size, n_tis, device)
    eta_w_t = _expand_node_param(eta_w, b_size, n_tis, device)
    w_scale_t = _expand_node_param(w_scale, b_size, n_tis, device)
    beta_neg_t = _expand_node_param(beta_neg, b_size, n_tis, device)
    h_target_t = _expand_node_param(h_target, b_size, n_tis, device)
    eta_th_t = _expand_node_param(eta_th, b_size, n_tis, device)
    lam_th_t = (0.25 * eta_th_t).contiguous() if lam_th is None else _expand_node_param(lam_th, b_size, n_tis, device)
    mu_visc_t = _expand_node_param(mu_visc, b_size, n_tis, device)
    l_syn_t = _expand_node_param(l_syn, b_size, n_tis, device, min_val=1e-6)

    k_syn_raw = torch.exp(-syn_d2 / (2.0 * l_syn_t[:, :, None] ** 2))
    k_syn_inv_z = torch.rsqrt((k_syn_raw * k_syn_raw).sum(dim=-1) + 1e-8).contiguous()
    k_syn_hat = k_syn_raw * k_syn_inv_z[:, :, None]

    w_init = (w_scale_t[:, :, None] * torch.tanh(zw_b * z_std_v[:, None, None])).contiguous()
    w_T = w_init.transpose(1, 2).contiguous()

    if isinstance(d_ticks, torch.Tensor):
        d_ticks_t = d_ticks.to(device=device, dtype=torch.int32).reshape(b_size).clamp_min(1).contiguous()
    else:
        d_ticks_t = torch.full((b_size,), max(1, int(d_ticks)), dtype=torch.int32, device=device)

    param_bufs: dict[str, Any] = {
        "space_dim": 3,
        "port_dim": p_dim,
        "n_mid": n_m,
        "action_dim": a_dim,
        "n_tis": n_tis,
        "n_src": n_src,
        "d_ticks": d_ticks_t,
        "s_to_m_shortcuts": int(s_to_m_shortcuts),
        "geom_id_b": geom_id_b,
        "pos_src_u": pos_src_u,
        "syn_nb_uT": syn_nb_u.transpose(1, 2).contiguous(),
        "syn_ux_uT": syn_u_u[..., 0].transpose(1, 2).contiguous(),
        "syn_uy_uT": syn_u_u[..., 1].transpose(1, 2).contiguous(),
        "syn_uz_uT": syn_u_u[..., 2].transpose(1, 2).contiguous(),
        "k_syn_hat_T": k_syn_hat.transpose(1, 2).contiguous(),
        "k_syn_inv_z": k_syn_inv_z,
        "mu_visc": mu_visc_t,
        "lam_u": lam_u_t,
        "lam_c": lam_c_t,
        "lam_e": lam_e_t,
        "eta_w": eta_w_t,
        "w_scale": w_scale_t,
        "beta_neg": beta_neg_t,
        "h_target": h_target_t,
        "eta_th": eta_th_t,
        "lam_th": lam_th_t,
        "lam_r": _broadcast_vec(lam_r, 0.05, b_size, device).contiguous(),
        "nu": _expand_node_param(nu, b_size, n_tis, device),
        "c_f_pos": _expand_node_param(c_f_pos, b_size, n_tis, device),
        "c_f_neg": _expand_node_param(c_f_neg, b_size, n_tis, device),
        "c_alpha": _broadcast_vec(c_alpha, 0.60, b_size, device).contiguous(),
    }

    state_bufs: dict[str, Any] = {
        "W_T": w_T,
        "ce_mat_T": torch.zeros((b_size, K_SYN, n_tis, 2), dtype=torch.float32, device=device),
        "u": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "h": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "theta": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "vel_x": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "vel_y": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "vel_z": torch.zeros((b_size, n_tis), dtype=torch.float32, device=device),
        "r_bar": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "reward_sum": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "dead_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
        "act_cnt": torch.zeros((b_size,), dtype=torch.float32, device=device),
    }
    return state_bufs, param_bufs


def permute_laminar_state_and_params(
    state_bufs: dict[str, Any],
    param_bufs: dict[str, Any],
    *,
    port_perm: torch.Tensor | None = None,
    action_perm: torch.Tensor | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Permute sensory `S` & motor `M` channels simultaneously while preserving exact directed edge order."""
    dev = state_bufs["h"].device
    p_dim = int(param_bufs["port_dim"])
    n_mid = int(param_bufs["n_mid"])
    a_dim = int(param_bufs["action_dim"])

    pp = torch.arange(p_dim, dtype=torch.long, device=dev) if port_perm is None else port_perm.to(device=dev, dtype=torch.long)
    ap = torch.arange(a_dim, dtype=torch.long, device=dev) if action_perm is None else action_perm.to(device=dev, dtype=torch.long)
    tis_perm = torch.cat([torch.arange(n_mid, dtype=torch.long, device=dev), n_mid + ap], dim=0)
    src_perm = torch.cat([pp, p_dim + tis_perm], dim=0)
    inv_src = torch.argsort(src_perm).to(torch.int16)

    sb_out: dict[str, Any] = {}
    for k, v in state_bufs.items():
        if v is None or not isinstance(v, torch.Tensor):
            sb_out[k] = v
        elif k == "W_T":
            sb_out[k] = v[:, :, tis_perm].contiguous()
        elif k == "ce_mat_T":
            sb_out[k] = v[:, :, tis_perm, :].contiguous()
        elif k in ("u", "h", "theta", "vel_x", "vel_y", "vel_z"):
            sb_out[k] = v[:, tis_perm].contiguous()
        else:
            sb_out[k] = v.clone()

    pb_out: dict[str, Any] = {}
    for k, v in param_bufs.items():
        if v is None or not isinstance(v, torch.Tensor):
            pb_out[k] = v
        elif k == "pos_src_u":
            pb_out[k] = v[:, src_perm, :].contiguous()
        elif k in ("k_syn_hat_T", "syn_ux_uT", "syn_uy_uT", "syn_uz_uT"):
            pb_out[k] = v[:, :, tis_perm].contiguous()
        elif k == "syn_nb_uT":
            remapped = inv_src[v.long()]
            pb_out[k] = remapped[:, :, tis_perm].contiguous()
        elif k in (
            "k_syn_inv_z",
            "mu_visc",
            "lam_u",
            "lam_c",
            "lam_e",
            "eta_w",
            "w_scale",
            "beta_neg",
            "h_target",
            "eta_th",
            "lam_th",
            "nu",
            "c_f_pos",
            "c_f_neg",
        ):
            pb_out[k] = v[:, tis_perm].contiguous()
        else:
            pb_out[k] = v.clone()
    return sb_out, pb_out


@torch.no_grad()
def laminar_fluid_rollout(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    n_ticks_per_trial: int | None = None,
    plastic: bool,
    omit_sensory: bool,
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
    diag_max_w: torch.Tensor | None = None,
    chunk_trials: int = 150,
) -> None:
    """Execute `[k_start, k_end)` trials in fused FP32 NVRTC laminar fluid kernel with WDDM-safe chunking."""
    dev = state_bufs["h"].device
    b_unit = int(obs_unit.shape[1])
    n_mid = int(param_bufs["n_mid"])
    n_tis = int(param_bufs["n_tis"])
    n_src = int(param_bufs["n_src"])
    p_dim = int(param_bufs["port_dim"])
    a_dim = int(param_bufs["action_dim"])
    if n_tis > MAX_TIS:
        raise ValueError(f"n_tis={n_tis} exceeds MAX_TIS={MAX_TIS}")

    collect_diag = (diag_acc is not None) or (diag_max_w is not None)
    nvcuda, fn, attrs = _get_laminar_kernel(
        plastic=plastic, collect_diag=collect_diag, n_tis=n_tis, device=dev
    )
    bthreads = int(attrs["block_threads"])
    dyn_bytes = int(attrs["dyn_shared_bytes"])

    d_ticks_t = (
        param_bufs["d_ticks"].to(device=dev, dtype=torch.int32).reshape(b_size).contiguous()
        if param_bufs.get("d_ticks") is not None
        else torch.full((b_size,), int(n_ticks_per_trial or 20), dtype=torch.int32, device=dev)
    )

    obs_c = obs_unit.contiguous()
    tgt_c = tgt_unit.to(torch.int32).contiguous()
    rdy_c = rdy_unit.to(torch.uint8).contiguous()
    shuf_ptr = shuffled_rewards.contiguous().data_ptr() if shuffled_rewards is not None else 0
    shuf_mode = 1 if shuffled_rewards is not None else 0
    rec_rew_ptr = rec_rew.data_ptr() if rec_rew is not None else 0
    rec_cm_ptr = rec_cm.data_ptr() if rec_cm is not None else 0
    rec_ht_ptr = rec_ht.data_ptr() if rec_ht is not None else 0
    diag_acc_ptr = diag_acc.contiguous().data_ptr() if diag_acc is not None else 0
    diag_mw_ptr = diag_max_w.contiguous().data_ptr() if diag_max_w is not None else 0

    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    d_mean_est = max(1.0, float(d_ticks_t.to(torch.float32).mean().item()))
    d_max_est = max(1, int(d_ticks_t.max().item()))
    wddm_by_total = max(1, int(4_500_000 // max(1, int(b_size * d_mean_est))))
    wddm_by_single = max(1, int(60_000 // d_max_est))
    eff_chunk = max(1, min(int(chunk_trials), wddm_by_total, wddm_by_single))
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
            ctypes.c_void_p(param_bufs["syn_ux_uT"].data_ptr()),
            ctypes.c_void_p(param_bufs["syn_uy_uT"].data_ptr()),
            ctypes.c_void_p(param_bufs["syn_uz_uT"].data_ptr()),
            ctypes.c_void_p(param_bufs["k_syn_hat_T"].data_ptr()),
            ctypes.c_void_p(param_bufs["mu_visc"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_u"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_c"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_e"].data_ptr()),
            ctypes.c_void_p(param_bufs["eta_w"].data_ptr()),
            ctypes.c_void_p(param_bufs["w_scale"].data_ptr()),
            ctypes.c_void_p(param_bufs["beta_neg"].data_ptr()),
            ctypes.c_void_p(param_bufs["h_target"].data_ptr()),
            ctypes.c_void_p(param_bufs["eta_th"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_th"].data_ptr()),
            ctypes.c_void_p(param_bufs["lam_r"].data_ptr()),
            ctypes.c_void_p(param_bufs["nu"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_f_pos"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_f_neg"].data_ptr()),
            ctypes.c_void_p(param_bufs["c_alpha"].data_ptr()),
            ctypes.c_void_p(state_bufs["W_T"].data_ptr()),
            ctypes.c_void_p(state_bufs["ce_mat_T"].data_ptr()),
            ctypes.c_void_p(state_bufs["u"].data_ptr()),
            ctypes.c_void_p(state_bufs["h"].data_ptr()),
            ctypes.c_void_p(state_bufs["theta"].data_ptr()),
            ctypes.c_void_p(state_bufs["vel_x"].data_ptr()),
            ctypes.c_void_p(state_bufs["vel_y"].data_ptr()),
            ctypes.c_void_p(state_bufs["vel_z"].data_ptr()),
            ctypes.c_void_p(state_bufs["r_bar"].data_ptr()),
            ctypes.c_void_p(state_bufs["reward_sum"].data_ptr()),
            ctypes.c_void_p(state_bufs["dead_cnt"].data_ptr()),
            ctypes.c_void_p(state_bufs["act_cnt"].data_ptr()),
            ctypes.c_void_p(rec_rew_ptr),
            ctypes.c_void_p(rec_cm_ptr),
            ctypes.c_void_p(rec_ht_ptr),
            ctypes.c_void_p(diag_acc_ptr),
            ctypes.c_void_p(diag_mw_ptr),
        ]
        params = (ctypes.c_void_p * len(c_args))(*(ctypes.addressof(a) for a in c_args))
        rc = nvcuda.cuLaunchKernel(fn, b_size, 1, 1, bthreads, 1, 1, dyn_bytes, stream, params, None)
        assert rc == 0, f"cuLaunchKernel failed: rc={rc}"


@torch.no_grad()
def rollout_laminar_pytorch(
    *,
    b_size: int,
    k_start: int,
    k_end: int,
    n_ticks_per_trial: int | None = None,
    plastic: bool,
    omit_sensory: bool,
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
    diag_max_w: torch.Tensor | None = None,
) -> None:
    """Independent pure-FP32 PyTorch reference recomputing geometry from `pos_src_u` directly."""
    dev = state_bufs["h"].device
    n_mid = int(param_bufs["n_mid"])
    n_tis = int(param_bufs["n_tis"])
    p_dim = int(param_bufs["port_dim"])

    g_idx = param_bufs["geom_id_b"].long()
    pos_src = param_bufs["pos_src_u"].index_select(0, g_idx)                    # (B, N_src, 3)
    pos_tis = pos_src[:, p_dim:, :]                                             # (B, N_tis, 3)
    syn_nb = param_bufs["syn_nb_uT"].index_select(0, g_idx).transpose(1, 2).long()  # (B, N_tis, 32)
    k_syn_hat = param_bufs["k_syn_hat_T"].transpose(1, 2)                       # (B, N_tis, 32)
    mu_visc = param_bufs["mu_visc"]                                             # (B, N_tis)

    b_idx = torch.arange(b_size, device=dev)[:, None, None]
    pos_nb = pos_src[b_idx, syn_nb]                                             # (B, N_tis, 32, 3)
    d_ji = _wrap_diff(pos_tis[:, :, None, :], pos_nb)
    d2_ji = (d_ji * d_ji).sum(dim=-1)
    inv_d_ji = torch.where(d2_ji > 1e-12, torch.rsqrt(d2_ji.clamp_min(1e-12)), 0.0)
    u_ji = d_ji * inv_d_ji[..., None]                                           # (B, N_tis, 32, 3)

    tis_mask = syn_nb >= p_dim                                                  # (B, N_tis, 32)
    syn_tis_c = (syn_nb - p_dim).clamp_min(0)
    tis_k_w = torch.where(tis_mask, k_syn_hat, 0.0)                             # (B, N_tis, 32)
    kw_sum = tis_k_w.sum(dim=-1)                                                # (B, N_tis)
    has_nb = kw_sum > 1e-12
    self_v = torch.where(has_nb, 1.0 - mu_visc, 1.0)
    nb_v = torch.where(has_nb, mu_visc / kw_sum.clamp_min(1e-12), 0.0)

    W = state_bufs["W_T"].transpose(1, 2).clone()
    c_mat = state_bufs["ce_mat_T"][..., 0].transpose(1, 2).clone()
    e_mat = state_bufs["ce_mat_T"][..., 1].transpose(1, 2).clone()
    u = state_bufs["u"].clone()
    h = state_bufs["h"].clone()
    theta = state_bufs["theta"].clone()
    vel = torch.stack([state_bufs["vel_x"], state_bufs["vel_y"], state_bufs["vel_z"]], dim=-1)
    r_bar = state_bufs["r_bar"].clone()
    reward_sum = state_bufs["reward_sum"].clone()
    dead_cnt = state_bufs["dead_cnt"].clone()
    act_cnt = state_bufs["act_cnt"].clone()

    lam_u = param_bufs["lam_u"]
    lam_c = param_bufs["lam_c"]
    lam_e = param_bufs["lam_e"]
    eta_w = param_bufs["eta_w"]
    w_scale = param_bufs["w_scale"]
    beta_neg = param_bufs["beta_neg"]
    h_target = param_bufs["h_target"]
    eta_th = param_bufs["eta_th"]
    lam_th = param_bufs["lam_th"]
    lam_r = param_bufs["lam_r"]
    nu = param_bufs["nu"]
    c_f_pos = param_bufs["c_f_pos"]
    c_f_neg = param_bufs["c_f_neg"]
    c_alpha = param_bufs["c_alpha"][:, None, None]

    acc_vx = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    acc_vn = torch.zeros((b_size,), dtype=torch.float32, device=dev)
    max_w_v = W.abs().amax(dim=(1, 2)) if diag_max_w is None else diag_max_w.clone()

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

        for tau in range(max_d):
            active_b = tau < d_ticks_t
            act2 = active_b[:, None]
            act3 = active_b[:, None, None]
            is_commit_b = tau == (d_ticks_t - 1)

            src = torch.cat([x_k, h], dim=1)                                    # (B, N_src)
            src_nb = src[b_idx, syn_nb]                                         # (B, N_tis, 32)
            vh = vel * torch.rsqrt((vel * vel).sum(dim=-1, keepdim=True) + 1.0)
            alpha = torch.exp(c_alpha * (vh[:, :, None, :] * u_ji).sum(dim=-1))
            syn = (k_syn_hat * alpha * W * src_nb).sum(dim=-1)
            d_vec = ((k_syn_hat * src_nb.abs())[..., None] * u_ji).sum(dim=2)   # (B, N_tis, 3)

            vel_nb = vel[b_idx, syn_tis_c]                                      # (B, N_tis, 32, 3)
            kv = (tis_k_w[..., None] * vel_nb).sum(dim=2)
            v_lam = self_v[:, :, None] * vel + nb_v[:, :, None] * kv

            u = torch.where(act2, (1.0 - lam_u) * u + lam_u * syn, u)
            u_eff = u + theta
            tu = torch.tanh(u_eff)
            hp = torch.clamp_min(tu, 0.0)
            hn = torch.clamp_min(-tu, 0.0)
            s_trace = hp - beta_neg * hn
            h = torch.where(act2, hp, h)
            theta = torch.where(act2, (1.0 - lam_th) * theta + eta_th * (h_target - hp), theta)

            push = torch.clamp_min(c_f_pos, 0.0) * hp + torch.clamp_min(c_f_neg, 0.0) * hn
            damp = torch.clamp_min(-c_f_pos, 0.0) * hp + torch.clamp_min(-c_f_neg, 0.0) * hn
            decay = (1.0 - nu) * torch.exp(-damp)
            vel_new = decay[:, :, None] * v_lam + push[:, :, None] * d_vec
            vel = torch.where(act3, vel_new, vel)
            vnorm = torch.sqrt((vel * vel).sum(dim=-1))

            acc_vx = torch.where(active_b, acc_vx + vel[:, :, 0].mean(dim=-1), acc_vx)
            acc_vn = torch.where(active_b, acc_vn + vnorm.mean(dim=-1), acc_vn)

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
                    delta = torch.where(commit_rdy, r_eff - r_bar, 0.0)
                    r_bar = torch.where(commit_rdy, (1.0 - lam_r) * r_bar + lam_r * r_eff, r_bar)

            if plastic:
                q_mat = alpha * src_nb
                c_mat = torch.where(act3, (1.0 - lam_c[:, :, None]) * c_mat + lam_c[:, :, None] * (s_trace[:, :, None] * q_mat), c_mat)
                e_mat = torch.where(act3, (1.0 - lam_e[:, :, None]) * e_mat + lam_e[:, :, None] * c_mat, e_mat)
                do_w_b = is_commit_b & (delta != 0.0)
                if bool(do_w_b.any().item()):
                    d_rew = delta[:, None, None] * e_mat
                    gamma = (eta_w * vnorm)[:, :, None] * d_rew.abs()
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
    state_bufs["vel_x"].copy_(vel[..., 0])
    state_bufs["vel_y"].copy_(vel[..., 1])
    state_bufs["vel_z"].copy_(vel[..., 2])
    state_bufs["r_bar"].copy_(r_bar)
    state_bufs["reward_sum"].copy_(reward_sum)
    state_bufs["dead_cnt"].copy_(dead_cnt)
    state_bufs["act_cnt"].copy_(act_cnt)
    if diag_acc is not None:
        diag_acc[:, 0] += acc_vx
        diag_acc[:, 1] += acc_vn
    if diag_max_w is not None:
        diag_max_w.copy_(max_w_v)
